import torch
import numpy as np
import time
from .base import Compressor
import os

# ============ 优化的 Fast Walsh-Hadamard Transform (FWHT) ============
def fwht(x):
    """
    优化的 Fast Walsh-Hadamard Transform - O(n log n)
    使用 reshape 和切片操作,避免高级索引
    x: tensor of shape [..., n] where n is power of 2
    """
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "Length must be power of 2"
    
    # 克隆以避免修改原始数据
    x = x.clone()
    
    h = 1
    while h < n:
        # 重塑为便于批处理的形状
        batch_shape = x.shape[:-1]
        x_reshaped = x.view(*batch_shape, n // (2 * h), 2 * h)
        
        # 分离前后两半
        left = x_reshaped[..., :h].clone()
        right = x_reshaped[..., h:2*h].clone()
        
        # 蝴蝶操作
        x_reshaped[..., :h] = left + right
        x_reshaped[..., h:2*h] = left - right
        
        # 恢复形状
        x = x_reshaped.view(*batch_shape, n)
        h *= 2
    
    # GPU加速：使用torch.sqrt替代np.sqrt
    sqrt_n = torch.sqrt(torch.tensor(n, device=x.device, dtype=x.dtype))
    return x / sqrt_n


def fwht_optimized(x):
    """
    更激进的优化版本 - 减少 clone 操作
    适用于大规模数据
    """
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "Length must be power of 2"
    
    x = x.clone()
    h = 1
    
    while h < n:
        # 重塑张量以利用批量操作
        batch_shape = x.shape[:-1]
        x_reshaped = x.view(*batch_shape, n // (2 * h), 2 * h)
        
        # 分离前半部分和后半部分(使用切片视图)
        x_first = x_reshaped[..., :h]
        x_second = x_reshaped[..., h:2*h]
        
        # 保存左边的副本
        temp = x_first.clone()
        
        # 批量计算(原地操作)
        x_first.add_(x_second)  # x_first = x_first + x_second
        x_second.copy_(temp).sub_(x_second)  # x_second = temp - x_second
        
        x = x_reshaped.view(*batch_shape, n)
        h *= 2
    
    # GPU加速：使用torch.sqrt替代np.sqrt
    sqrt_n = torch.sqrt(torch.tensor(n, device=x.device, dtype=x.dtype))
    return x / sqrt_n


# ============ Rademacher Diagonal Matrices ============
class RademacherDiagonal:
    """
    生成稀疏 Rademacher 对角矩阵 (±1)
    优化：预计算索引，使用稀疏张量表示
    """
    def __init__(self, dim, sparsity=0.9, block_size=16, seed=42, device='cuda'):
        self.dim = dim
        self.sparsity = sparsity
        self.block_size = block_size
        self.seed = seed
        self.device = device
        
        # 生成固定随机矩阵以保证可重复性
        torch.manual_seed(seed)
        self._generate_matrices()
    
    def _generate_matrices(self):
        """生成具有块对角稀疏模式的 D1 和 D2"""
        # 计算非零元素数量（总数的10%）
        nnz = int(self.dim * (1 - self.sparsity))
        
        # 对齐到块边界
        num_blocks = (nnz + self.block_size - 1) // self.block_size
        nnz_aligned = num_blocks * self.block_size
        
        # 预先计算非零元素的索引
        self.nonzero_indices = []
        for i in range(0, min(nnz_aligned, self.dim), self.block_size):
            end_idx = min(i + self.block_size, self.dim)
            self.nonzero_indices.extend(range(i, end_idx))
        
        self.nonzero_indices = torch.tensor(self.nonzero_indices, device=self.device, dtype=torch.long)
        
        # 只存储非零值（大幅减少内存使用）
        block_len = len(self.nonzero_indices)
        self.D1_values = torch.randint(0, 2, (block_len,), device=self.device, dtype=torch.float16) * 2 - 1
        self.D2_values = torch.randint(0, 2, (block_len,), device=self.device, dtype=torch.float16) * 2 - 1
    
    def apply(self, x, matrix='D1'):
        """应用对角矩阵乘法 - 优化版本"""
        values = self.D1_values if matrix == 'D1' else self.D2_values
        
        # 只在非零位置进行乘法
        result = x.clone()
        result[self.nonzero_indices] *= values.to(x.dtype)
        
        return result


# ============ Bilateral Hadamard Transform ============
class BilateralHadamardTransform:
    """
    实现 y = D1·H·D2·x
    优化：缓存中间结果，使用混合精度计算
    支持Tensor Cores加速的矩阵乘法模式
    """
    def __init__(self, dim, seed=42, device='cuda', sparsity=0.9, use_int8=False, 
                 use_optimized_fwht=True, use_tensor_core_matmul=None, 
                 tensor_core_threshold=4096):
        self.dim = dim
        self.device = device
        self.seed = seed
        self.use_int8 = use_int8
        self.use_optimized_fwht = use_optimized_fwht
        self.tensor_core_threshold = tensor_core_threshold
        
        # 找到下一个2的幂次用于 FWHT - GPU加速版本
        # 使用torch操作替代numpy，保持在GPU上计算
        log2_dim = torch.log2(torch.tensor(dim, dtype=torch.float32))
        ceil_log2 = torch.ceil(log2_dim).int().item()
        self.n_pad = 1 << ceil_log2
        self.pad_size = self.n_pad - dim
        
        # 矩阵乘法模式的最大尺寸限制（避免显存溢出）
        # 对于n×n的Hadamard矩阵，内存需求是O(n²)
        # 默认限制为8192，可以根据显存调整
        self.max_matmul_size = 8192
        
        # 自动选择或手动指定Tensor Core模式
        if use_tensor_core_matmul is None:
            # 自动选择：大数据使用矩阵乘法，小数据使用FWHT
            self.use_tensor_core_matmul = (self.n_pad >= self.tensor_core_threshold)
        else:
            self.use_tensor_core_matmul = use_tensor_core_matmul
        
        # 初始化 Rademacher 对角矩阵
        self.rademacher = RademacherDiagonal(
            self.n_pad, 
            sparsity=sparsity, 
            seed=seed, 
            device=device
        )
        
        # 混合精度的数据类型
        self.dtype = torch.int8 if use_int8 else torch.float16
        
        # 预分配缓冲区以减少内存分配开销
        self.buffer = None
        
        # Hadamard矩阵缓存（按需构造，避免浪费显存）
        self.H_matrix = None
    
    def _get_buffer(self, size, dtype):
        """获取或创建缓冲区"""
        if self.buffer is None or self.buffer.numel() != size or self.buffer.dtype != dtype:
            self.buffer = torch.zeros(size, device=self.device, dtype=dtype)
        return self.buffer
    
    
    def _hadamard_transform_matmul(self, x):
        """
        使用矩阵乘法实现Hadamard变换（Tensor Cores加速）
        x: 1D tensor of length n_pad
        
        FWHT的矩阵形式：y = H @ x，其中H是n×n的Hadamard矩阵
        这等价于FWHT的O(n log n)算法，但可以利用Tensor Cores加速
        """
        n = x.numel()
        
        # 确保n是2的幂次（应该已经是，因为n_pad是2的幂次）
        assert (n & (n - 1)) == 0, f"n must be power of 2, got {n}"
        
        # 如果n太大，Hadamard矩阵会占用过多内存，回退到FWHT
        # 阈值可以根据显存调整（例如：n <= 8192）
        max_matmul_size = min(8192, self.n_pad)  # 限制最大矩阵大小
        
        if n <= max_matmul_size:
            # 构造完整的Hadamard矩阵（如果还没有或尺寸不匹配）
            if self.H_matrix is None or self.H_matrix.shape[0] != n:
                # 动态构造n×n的Hadamard矩阵
                H = torch.tensor([[1.0]], device=self.device, dtype=self.dtype)
                log2_n = torch.log2(torch.tensor(n, dtype=torch.float32)).int().item()
                
                for i in range(log2_n):
                    H = torch.cat([
                        torch.cat([H, H], dim=1), 
                        torch.cat([H, -H], dim=1)
                    ], dim=0)
                
                sqrt_n = torch.sqrt(torch.tensor(n, device=self.device, dtype=self.dtype))
                H_matrix_n = H / sqrt_n
                
                # 缓存矩阵（如果尺寸合理）
                if n <= 4096:  # 只缓存中等大小的矩阵
                    self.H_matrix = H_matrix_n
            else:
                H_matrix_n = self.H_matrix
            
            # 重塑x为列向量（如果需要）
            x_vec = x.view(n, 1).to(self.dtype)
            
            # 矩阵乘法：H @ x（Tensor Cores加速！）
            y = torch.matmul(H_matrix_n, x_vec)
            
            return y.flatten()
        else:
            # 对于超大矩阵，回退到FWHT（内存高效）
            if self.use_optimized_fwht:
                return fwht_optimized(x)
            else:
                return fwht(x)
    
    def forward(self, x):
        """
        前向变换: y = D1·H·D2·x
        优化版本，支持Tensor Cores加速
        """
        orig_len = x.numel()
        orig_dtype = x.dtype
        
        # 填充到2的幂次
        if orig_len < self.n_pad:
            x_pad = torch.zeros(self.n_pad, device=self.device, dtype=orig_dtype)
            x_pad[:orig_len] = x.view(-1)
            x = x_pad
        else:
            x = x.view(-1)
        
        # 转换为 fp16/int8 以加速
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        
        # Step 1: 应用 D2（逐元素乘法）
        x = self.rademacher.apply(x, matrix='D2')
        
        # Step 2: 应用 Hadamard 变换 H
        if self.use_tensor_core_matmul:
            # 使用矩阵乘法形式（Tensor Cores加速）
            x = self._hadamard_transform_matmul(x)
        else:
            # 使用FWHT形式（内存高效）
            if self.use_optimized_fwht:
                x = fwht_optimized(x)
            else:
                x = fwht(x)
        
        # Step 3: 应用 D1（逐元素乘法）
        x = self.rademacher.apply(x, matrix='D1')
        
        # 截断到原始长度并恢复数据类型
        return x[:orig_len].to(orig_dtype)
    
    def inverse(self, y):
        """
        逆变换: x = D2^{-1}·H^{-1}·D1^{-1}·y
        由于 D_i 是对角矩阵且元素为 ±1, D_i^{-1} = D_i
        由于 H 是自逆的（除了缩放）, H^{-1} = H
        支持Tensor Cores加速
        """
        orig_len = y.numel()
        orig_dtype = y.dtype
        
        # 填充到2的幂次
        if orig_len < self.n_pad:
            y_pad = torch.zeros(self.n_pad, device=self.device, dtype=orig_dtype)
            y_pad[:orig_len] = y.view(-1)
            y = y_pad
        else:
            y = y.view(-1)
        
        # 转换为 fp16/int8
        if y.dtype != self.dtype:
            y = y.to(self.dtype)
        
        # Step 1: 应用 D1^{-1} = D1
        y = self.rademacher.apply(y, matrix='D1')
        
        # Step 2: 应用 H^{-1} = H
        if self.use_tensor_core_matmul:
            # 使用矩阵乘法形式（Tensor Cores加速）
            y = self._hadamard_transform_matmul(y)
        else:
            # 使用FWHT形式（内存高效）
            if self.use_optimized_fwht:
                y = fwht_optimized(y)
            else:
                y = fwht(y)
        
        # Step 3: 应用 D2^{-1} = D2
        y = self.rademacher.apply(y, matrix='D2')
        
        # 截断并恢复数据类型
        return y[:orig_len].to(orig_dtype)


# ============ 加载量化表函数 ============
def load_quantization_tables(table_dir, device):
    """加载预计算的量化表"""
    sender_table_X = torch.load(os.path.join(table_dir, "sender_table_X.pt"), map_location=device)
    sender_table_p = torch.load(os.path.join(table_dir, "sender_table_p.pt"), map_location=device)
    recv_table = torch.load(os.path.join(table_dir, "recv_table.pt"), map_location=device)
    data_txt = os.path.join(table_dir, "data.txt")
    
    with open(data_txt, "r") as f:
        data = eval(f.read())
    
    return sender_table_X, sender_table_p, recv_table, data


# ============ 增强版 BHT Compressor ============
class EnhancedBHTCompressor(Compressor):
    """
    增强版双边Hadamard变换压缩器
    包含滑动窗口统计、溢出检测、多客户端支持等高级特性
    优化：减少内存分配、使用批处理、添加早期退出机制
    """
    def __init__(self, params):
        # 基础参数
        self.device = params.get('device', 'cuda')
        self.d = params['d']
        self.seed = params.get('seed', 42)
        self.ef = params.get('ef', True)
        self.quantization_levels = params.get('quantization_levels', 64) # 降低到64以提升性能
        self.sparsity = params.get('sparsity', 0.9)
        self.use_int8 = params.get('use_int8', False)
        self.use_optimized_fwht = params.get('use_optimized_fwht', True)
        
        # 滑动窗口参数
        self.window_size = params.get('window_size', 100)
        self.overflow_prob = params.get('overflow_prob', 0.01)
        
        # 多客户端支持
        self.nclients = params.get('nclients', 1)
        
        # 预加载量化表支持
        self.table_dir = params.get('table_dir', None)
        self.smaxval = params.get('max_val', 16)
        
        # Tensor Core加速选项
        self.use_tensor_core_matmul = params.get('use_tensor_core_matmul', None)
        self.tensor_core_threshold = params.get('tensor_core_threshold', 4096)
        
        # 初始化BHT
        self.bht = BilateralHadamardTransform(
            self.d, 
            seed=self.seed, 
            device=self.device,
            sparsity=self.sparsity,
            use_int8=self.use_int8,
            use_optimized_fwht=self.use_optimized_fwht,
            use_tensor_core_matmul=self.use_tensor_core_matmul,
            tensor_core_threshold=self.tensor_core_threshold
        )
        
        # 误差反馈
        self.errors = {} if self.ef else None
        
        # 滑动窗口统计
        self.min_max_window = {}
        self.overflow_count = {}
        self.total_count = {}
        
        # 性能统计
        self.compression_time = 0.0
        self.decompression_time = 0.0
        self.communication_overhead = 0.0
        self.communication_time = 0.0
        
        # 预加载量化表
        if self.table_dir is not None:
            self.sender_table_X, self.sender_table_p, self.recv_table, self.data = load_quantization_tables(
                self.table_dir, self.device
            )
            self.half_table_size = (self.sender_table_X.numel() - 1) // 2
        else:
            self.sender_table_X = self.sender_table_p = self.recv_table = self.data = None
            self.half_table_size = 0

    def _update_window(self, name, min_val, max_val):
        """更新滑动窗口统计"""
        if name not in self.min_max_window:
            self.min_max_window[name] = []
        
        window = self.min_max_window[name]
        window.append((min_val, max_val))
        
        if len(window) > self.window_size:
            window.pop(0)

    def _get_window_min_max(self, name):
        """获取滑动窗口中的最小最大值"""
        window = self.min_max_window.get(name, None)
        if not window or len(window) == 0:
            return 0.0, 1.0
        
        min_vals, max_vals = zip(*window)
        return float(min(min_vals)), float(max(max_vals))

    def compress(self, tensor, name, info=None):
        start_time = time.time()
        
        # 展平张量
        original_shape = tensor.shape
        tensor = tensor.view(-1)
        dim = tensor.numel()
        
        # 早期退出：处理零范数情况
        if info is not None and info.get('max_norm', 1.0) == 0.0:
            quantized = torch.zeros_like(tensor, dtype=torch.int8)
            ctx = {
                'name': name,
                'scale': 1.0,
                'max_norm': 0.0,
                'dim': dim,
                'shape': original_shape,
                'use_precomputed_tables': False,
                'is_zero': True
            }
            self.compression_time += time.time() - start_time
            return quantized, ctx
        
        # 误差反馈
        if self.ef:
            if name not in self.errors or self.errors[name].numel() != tensor.numel():
                self.errors[name] = torch.zeros_like(tensor)
            tensor = tensor + self.errors[name]
        
        scale = 1.0
        
        # 应用BHT变换
        tensor_transformed = self.bht.forward(tensor)
        
        # 如果使用预加载量化表
        if self.sender_table_X is not None:
            max_norm = info['max_norm'] if info and 'max_norm' in info else tensor.norm().item()
            # GPU加速：使用torch.sqrt替代np.sqrt
            sqrt_dim = torch.sqrt(torch.tensor(dim, device=tensor.device, dtype=tensor.dtype)).item()
            scale = sqrt_dim / max_norm if max_norm > 0 else 1.0
            tensor_transformed = tensor_transformed * scale
            tensor_transformed = torch.clamp(tensor_transformed, -self.smaxval, self.smaxval)
            
            # 量化
            tensor_q = torch.round(tensor_transformed).long() + self.half_table_size
            tensor_q = torch.clamp(tensor_q, 0, self.sender_table_X.numel() - 1)
            quantized = torch.take(self.sender_table_X, tensor_q)
        else:
            # 动态量化
            min_val = tensor_transformed.min().item()
            max_val = tensor_transformed.max().item()
            
            # 更新滑动窗口
            self._update_window(name, min_val, max_val)
            
            # 获取窗口中的最小最大值
            qmin, qmax = self._get_window_min_max(name)
            
            if qmax - qmin < 1e-8:
                scale_val = 1.0
                qmin = 0.0
            else:
                scale_val = (qmax - qmin) / (self.quantization_levels - 1)
            
            # 执行量化
            if scale_val == 0:
                quantized = torch.zeros_like(tensor_transformed, dtype=torch.int8)
            else:
                quantized = torch.clamp(
                    torch.round((tensor_transformed - qmin) / scale_val),
                    0, self.quantization_levels - 1
                ).to(torch.int8)
            
            # 溢出检测（采样以减少计算）- 进一步减少采样率
            if tensor_transformed.numel() > 1000:
                sample_size = min(500, tensor_transformed.numel())
                sample_indices = torch.randperm(tensor_transformed.numel(), device=self.device)[:sample_size]
                sample = tensor_transformed[sample_indices]
                overflow = ((sample < qmin) | (sample > qmax)).sum().item()
                
                self.overflow_count[name] = self.overflow_count.get(name, 0) + overflow
                self.total_count[name] = self.total_count.get(name, 0) + sample_size
        
        # 构建上下文信息
        ctx = {
            'name': name,
            'scale': scale,
            'max_norm': info['max_norm'] if info and 'max_norm' in info else 1.0,
            'dim': dim,
            'shape': original_shape,
            'use_precomputed_tables': self.sender_table_X is not None,
            'is_zero': False
        }
        
        # 如果不是使用预加载表，添加量化参数
        if self.sender_table_X is None:
            ctx.update({
                'qmin': qmin,
                'qmax': qmax,
                'scale_val': scale_val
            })
        
        # 计算压缩率
        original_size = tensor.numel() * 4  # fp32
        compressed_size = quantized.numel() * (1 if quantized.dtype == torch.int8 else 2)
        self.communication_overhead = compressed_size / original_size
        
        self.compression_time += time.time() - start_time
        return quantized, ctx
    
    def decompress(self, quantized, ctx):
        start_time = time.time()
        
        # 获取上下文信息
        name = ctx['name']
        dim = ctx['dim']
        original_shape = ctx['shape']
        
        # 早期退出：处理零张量
        if ctx.get('is_zero', False):
            tensor = torch.zeros(dim, device=self.device)
            if original_shape is not None:
                tensor = tensor.view(original_shape)
            self.decompression_time += time.time() - start_time
            return tensor
        
        scale = ctx['scale']
        use_precomputed_tables = ctx.get('use_precomputed_tables', False)
        
        # 反量化
        if use_precomputed_tables:
            tensor_transformed = (quantized.float() / self.nclients) - self.smaxval / 2
            tensor_transformed = tensor_transformed / scale
        else:
            qmin = ctx['qmin']
            scale_val = ctx.get('scale_val', 1.0)
            tensor_transformed = quantized.float() * scale_val + qmin
        
        # 应用逆BHT变换
        tensor = self.bht.inverse(tensor_transformed)
        
        # 安全地恢复形状
        tensor = tensor[:dim]
        if original_shape is not None:
            try:
                tensor = tensor.view(original_shape)
            except RuntimeError:
                pass
        
        # 更新误差反馈
        if self.ef and name in self.errors:
            flattened_tensor = tensor.view(-1)
            if self.errors[name].numel() == flattened_tensor.numel():
                self.errors[name] = self.errors[name] - flattened_tensor
            else:
                self.errors[name] = -flattened_tensor
        
        self.decompression_time += time.time() - start_time
        return tensor
    
    def get_stats(self):
        """返回性能统计"""
        return {
            'compression_time': self.compression_time,
            'decompression_time': self.decompression_time,
            'communication_overhead': self.communication_overhead,
            'compression_ratio': 1 / self.communication_overhead if self.communication_overhead > 0 else 0
        }
    
    def get_communication_time(self):
        """获取累计通信时间"""
        return self.communication_time

    def record_communication_time(self, comm_time):
        """记录通信时间"""
        self.communication_time += comm_time


# ============ 兼容性别名 ============
NewINCACompressor = EnhancedBHTCompressor