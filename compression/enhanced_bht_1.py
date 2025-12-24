import torch
import numpy as np
import time
from .base import Compressor
import os

# ============ 优化的 Fast Walsh-Hadamard Transform (FWHT) ============
def fwht(x):
    """
    优化的 Fast Walsh-Hadamard Transform - O(n log n)
    使用原地操作和向量化来提升性能
    x: tensor of shape [..., n] where n is power of 2
    """
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "Length must be power of 2"
    
    # 克隆以避免修改原始数据
    x = x.clone()
    
    h = 1
    while h < n:
        # 使用向量化操作替代嵌套循环
        # 创建索引张量（一次性创建，避免重复计算）
        idx_a = torch.arange(0, n, h * 2, device=x.device).unsqueeze(1) + torch.arange(h, device=x.device)
        idx_a = idx_a.flatten()
        idx_b = idx_a + h
        
        # 批量获取数据
        a = x[..., idx_a]
        b = x[..., idx_b]
        
        # 批量更新（原地操作）
        x[..., idx_a] = a + b
        x[..., idx_b] = a - b
        
        h *= 2
    
    # GPU加速：使用torch.sqrt替代np.sqrt
    sqrt_n = torch.sqrt(torch.tensor(n, device=x.device, dtype=x.dtype))
    return x / sqrt_n


def fwht_optimized(x):
    """
    更激进的优化版本 - 使用 torch 内置操作
    适用于大规模数据
    """
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "Length must be power of 2"
    
    x = x.clone()
    h = 1
    
    while h < n:
        # 重塑张量以利用批量操作
        x_reshaped = x.view(*x.shape[:-1], n // (2 * h), 2 * h)
        
        # 分离前半部分和后半部分
        x_first = x_reshaped[..., :h]
        x_second = x_reshaped[..., h:2*h]
        
        # 批量计算
        x_reshaped[..., :h] = x_first + x_second
        x_reshaped[..., h:2*h] = x_first - x_second
        
        x = x_reshaped.view(*x.shape[:-1], n)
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
        result[self.nonzero_indices] *= values
        
        return result


# ============ Bilateral Hadamard Transform ============
class BilateralHadamardTransform:
    """
    实现 y = D1·H·D2·x
    优化：缓存中间结果，使用混合精度计算
    """
    def __init__(self, dim, seed=42, device='cuda', sparsity=0.9, use_int8=False, use_optimized_fwht=True):
        self.dim = dim
        self.device = device
        self.seed = seed
        self.use_int8 = use_int8
        self.use_optimized_fwht = use_optimized_fwht
        
        # 找到下一个2的幂次用于 FWHT - GPU加速版本
        # 使用torch操作替代numpy，保持在GPU上计算
        log2_dim = torch.log2(torch.tensor(dim, dtype=torch.float32))
        ceil_log2 = torch.ceil(log2_dim).int().item()
        self.n_pad = 1 << ceil_log2
        self.pad_size = self.n_pad - dim
        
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
    
    def _get_buffer(self, size, dtype):
        """获取或创建缓冲区"""
        if self.buffer is None or self.buffer.numel() != size or self.buffer.dtype != dtype:
            self.buffer = torch.zeros(size, device=self.device, dtype=dtype)
        return self.buffer
    
    def forward(self, x):
        """
        前向变换: y = D1·H·D2·x
        优化版本
        """
        orig_len = x.numel()
        orig_dtype = x.dtype
        
        # 填充到2的幂次
        if orig_len < self.n_pad:
            x_pad = self._get_buffer(self.n_pad, orig_dtype)
            x_pad.zero_()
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
        """
        orig_len = y.numel()
        orig_dtype = y.dtype
        
        # 填充到2的幂次
        if orig_len < self.n_pad:
            y_pad = self._get_buffer(self.n_pad, orig_dtype)
            y_pad.zero_()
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
        self.quantization_levels = params.get('quantization_levels', 256)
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
        
        # 初始化BHT
        self.bht = BilateralHadamardTransform(
            self.d, 
            seed=self.seed, 
            device=self.device,
            sparsity=self.sparsity,
            use_int8=self.use_int8,
            use_optimized_fwht=self.use_optimized_fwht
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
            
            # 溢出检测（采样以减少计算）- GPU加速版本
            sample_size = min(1000, tensor_transformed.numel())
            # 确保randperm在正确的设备上执行
            sample_indices = torch.randperm(tensor_transformed.numel(), device=tensor_transformed.device)[:sample_size]
            sample = tensor_transformed[sample_indices]
            # 在GPU上完成比较和求和，最后再取item()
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