import torch
import numpy as np
import time
from .base import Compressor
import os

# ============ Fast Walsh-Hadamard Transform (FWHT) ============
def fwht(x):
    """
    Fast Walsh-Hadamard Transform - O(n log n)
    x: tensor of shape [..., n] where n is power of 2
    """
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "Length must be power of 2"
    
    h = 1
    while h < n:
        # Butterfly operation
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a = x[..., j]
                b = x[..., j + h]
                x[..., j] = a + b
                x[..., j + h] = a - b
        h *= 2
    
    # GPU加速：使用torch.sqrt替代np.sqrt
    sqrt_n = torch.sqrt(torch.tensor(n, device=x.device, dtype=x.dtype))
    return x / sqrt_n

# ============ Rademacher Diagonal Matrices ============
class RademacherDiagonal:
    """
    Generates sparse Rademacher diagonal matrices (±1)
    with 90% sparsity and 16×16 block-diagonal structure
    """
    def __init__(self, dim, sparsity=0.9, block_size=16, seed=42, device='cuda'):
        self.dim = dim
        self.sparsity = sparsity
        self.block_size = block_size
        self.seed = seed
        self.device = device
        
        # Generate fixed random matrices for reproducibility
        torch.manual_seed(seed)
        self._generate_matrices()
    
    def _generate_matrices(self):
        """Generate D1 and D2 with block-diagonal sparsity pattern"""
        # Initialize with zeros
        self.D1 = torch.zeros(self.dim, device=self.device, dtype=torch.float16)
        self.D2 = torch.zeros(self.dim, device=self.device, dtype=torch.float16)
        
        # Calculate number of non-zero elements (10% of total)
        nnz = int(self.dim * (1 - self.sparsity))
        
        # Align to block boundaries
        num_blocks = (nnz + self.block_size - 1) // self.block_size
        nnz_aligned = num_blocks * self.block_size
        
        # Generate block-diagonal pattern
        for i in range(0, min(nnz_aligned, self.dim), self.block_size):
            end_idx = min(i + self.block_size, self.dim)
            block_len = end_idx - i
            
            # Rademacher distribution: ±1 with equal probability
            self.D1[i:end_idx] = torch.randint(0, 2, (block_len,), 
                                               device=self.device, 
                                               dtype=torch.float16) * 2 - 1
            self.D2[i:end_idx] = torch.randint(0, 2, (block_len,), 
                                               device=self.device, 
                                               dtype=torch.float16) * 2 - 1
    
    def apply(self, x, matrix='D1'):
        """Apply diagonal matrix multiplication"""
        D = self.D1 if matrix == 'D1' else self.D2
        return x * D

# ============ Bilateral Hadamard Transform ============
class BilateralHadamardTransform:
    """
    Implements y = D1·H·D2·x as described in the paper
    """
    def __init__(self, dim, seed=42, device='cuda', sparsity=0.9, use_int8=False):
        self.dim = dim
        self.device = device
        self.seed = seed
        self.use_int8 = use_int8
        
        # Find next power of 2 for FWHT - GPU accelerated version
        # Use torch operations instead of numpy to keep computation on GPU
        log2_dim = torch.log2(torch.tensor(dim, dtype=torch.float32))
        ceil_log2 = torch.ceil(log2_dim).int().item()
        self.n_pad = 1 << ceil_log2
        self.pad_size = self.n_pad - dim
        
        # Initialize Rademacher diagonal matrices
        self.rademacher = RademacherDiagonal(
            self.n_pad, 
            sparsity=sparsity, 
            seed=seed, 
            device=device
        )
        
        # Data type for mixed precision
        self.dtype = torch.int8 if use_int8 else torch.float16
    
    def forward(self, x):
        """
        Forward transform: y = D1·H·D2·x
        """
        orig_len = x.numel()
        orig_dtype = x.dtype
        
        # Pad to power of 2
        if orig_len < self.n_pad:
            x_pad = torch.zeros(self.n_pad, device=self.device, dtype=orig_dtype)
            x_pad[:orig_len] = x.view(-1)
            x = x_pad
        
        # Convert to fp16/int8 for acceleration
        x = x.to(self.dtype)
        
        # Step 1: Apply D2 (element-wise multiplication)
        x = self.rademacher.apply(x, matrix='D2')
        
        # Step 2: Apply Hadamard transform H
        x = fwht(x)
        
        # Step 3: Apply D1 (element-wise multiplication)
        x = self.rademacher.apply(x, matrix='D1')
        
        # Truncate to original length and restore dtype
        return x[:orig_len].to(orig_dtype)
    
    def inverse(self, y):
        """
        Inverse transform: x = D2^{-1}·H^{-1}·D1^{-1}·y
        Since D_i are diagonal with ±1, D_i^{-1} = D_i
        Since H is self-inverse (up to scaling), H^{-1} = H
        """
        orig_len = y.numel()
        orig_dtype = y.dtype
        
        # Pad to power of 2
        if orig_len < self.n_pad:
            y_pad = torch.zeros(self.n_pad, device=self.device, dtype=orig_dtype)
            y_pad[:orig_len] = y.view(-1)
            y = y_pad
        
        # Convert to fp16/int8
        y = y.to(self.dtype)
        
        # Step 1: Apply D1^{-1} = D1
        y = self.rademacher.apply(y, matrix='D1')
        
        # Step 2: Apply H^{-1} = H
        y = fwht(y)
        
        # Step 3: Apply D2^{-1} = D2
        y = self.rademacher.apply(y, matrix='D2')
        
        # Truncate and restore dtype
      
        return y[:orig_len].to(orig_dtype)

# ============ 加载量化表函数 ============
def load_quantization_tables(table_dir, device):
    """
    加载预计算的量化表
    """
    # 加载发送方量化表X（用于压缩时的量化映射）
    sender_table_X = torch.load(os.path.join(table_dir, "sender_table_X.pt"), map_location=device)
    # 加载发送方概率表p（用于量化概率计算）
    sender_table_p = torch.load(os.path.join(table_dir, "sender_table_p.pt"), map_location=device)
    # 加载接收方量化表（用于解压缩时的反量化映射）
    recv_table = torch.load(os.path.join(table_dir, "recv_table.pt"), map_location=device)
    # 构建数据文件的完整路径
    data_txt = os.path.join(table_dir, "data.txt")
    # 读取并解析数据文件内容
    with open(data_txt, "r") as f:
        data = eval(f.read())
    # 返回所有加载的量化表和参数
    return sender_table_X, sender_table_p, recv_table, data

# ============ 增强版 BHT Compressor ============
class EnhancedBHTCompressor(Compressor):
    """
    增强版双边Hadamard变换压缩器
    包含滑动窗口统计、溢出检测、多客户端支持等高级特性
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
            use_int8=self.use_int8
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
        
        self.min_max_window[name] = window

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
        
        # 误差反馈
        if self.ef:
            if name not in self.errors:
                self.errors[name] = torch.zeros_like(tensor)
            else:
            # 检查误差张量和当前张量尺寸是否匹配
               if self.errors[name].numel() != tensor.numel():
                # 如果尺寸不匹配，重新创建适当尺寸的误差张量
                   self.errors[name] = torch.zeros_like(tensor)
            tensor = tensor + self.errors[name]
        
        # 处理零范数情况
        if info is not None and info.get('max_norm', 1.0) == 0.0:
            tensor.zero_()
            scale = 1.0
            quantized = torch.zeros_like(tensor, dtype=torch.int8)
        else:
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
                
                # 溢出检测
                overflow = ((tensor_transformed < qmin) | (tensor_transformed > qmax)).sum().item()
                self.overflow_count[name] = self.overflow_count.get(name, 0) + overflow
                self.total_count[name] = self.total_count.get(name, 0) + tensor_transformed.numel()
                
                # 溢出警告
                overflow_prob = self.overflow_count[name] / max(1, self.total_count[name])
                if overflow_prob > self.overflow_prob:
                    print(f"[EnhancedBHTCompressor][{name}] Overflow prob={overflow_prob:.4f} (>{self.overflow_prob}), consider increasing window_size or quantization_levels.")
        
        # 构建上下文信息
        ctx = {
            'name': name,
            'scale': scale,
            'max_norm': info['max_norm'] if info and 'max_norm' in info else 1.0,
            'dim': dim,
            'shape': original_shape,
            'use_precomputed_tables': self.sender_table_X is not None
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
        scale = ctx['scale']
        dim = ctx['dim']
        original_shape = ctx['shape']
        use_precomputed_tables = ctx.get('use_precomputed_tables', False)
        
        # 反量化
        if use_precomputed_tables:
            # 使用预加载表进行反量化
            tensor_transformed = (quantized.float() / self.nclients) - self.smaxval / 2
            tensor_transformed = tensor_transformed / scale
        else:
            # 动态反量化
            qmin = ctx['qmin']
            scale_val = ctx.get('scale_val', 1.0)
            tensor_transformed = quantized.float() * scale_val + qmin
        
        # 应用逆BHT变换
        tensor = self.bht.inverse(tensor_transformed)
        
        # 恢复形状
        #tensor = tensor[:dim].view(original_shape)
         # 安全地恢复形状
        tensor = tensor[:dim]
        if original_shape is not None:
            try:
                tensor = tensor.view(original_shape)
            except RuntimeError:
            # 如果形状不匹配，尝试推断正确的形状
                try:
                    total_elements = tensor.numel()
                    expected_elements = 1
                    for s in original_shape:
                        expected_elements *= s
                    if total_elements == expected_elements:
                        tensor = tensor.view(original_shape)
                except:
                # 如果所有方法都失败，保持当前形状
                    pass
        
        # 更新误差反馈
        if self.ef:
            if name in self.errors:
                 # 检查误差张量和当前张量尺寸是否匹配
                current_error = self.errors[name]
                flattened_tensor = tensor.view(-1)
                if current_error.numel() == flattened_tensor.numel():
                # 计算并更新误差：原误差减去当前解压缩结果
                   self.errors[name] = current_error - flattened_tensor
                else:
                  # 如果尺寸不匹配，重新创建适当尺寸的误差张量
                   self.errors[name] = -flattened_tensor
                   #self.errors[name] = self.errors[name] - tensor.view(-1)
        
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
# 为了保持与原有代码的兼容性，提供NewINCACompressor作为EnhancedBHTCompressor的别名
NewINCACompressor = EnhancedBHTCompressor