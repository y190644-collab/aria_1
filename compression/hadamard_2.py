import torch  # 导入PyTorch深度学习框架
import numpy as np  # 导入NumPy数值计算库
import time  # 导入时间模块，用于性能统计
from .base import Compressor  # 从当前包的base模块导入Compressor基类
import os  # 导入操作系统接口模块

# 生成Hadamard矩阵（n必须为2的幂）
def hadamard_matrix(n, device, dtype):
    # 断言检查：n必须是2的幂且不为0
    assert (n & (n - 1) == 0) and n != 0
    # 初始化1x1的Hadamard矩阵作为基础
    H = torch.tensor([[1.0]], device=device, dtype=dtype)
    # 通过迭代构造更大的Hadamard矩阵
    # GPU加速：使用torch.log2替代np.log2
    log2_n = torch.log2(torch.tensor(n, dtype=torch.float32)).int().item()
    for i in range(log2_n):
        # 使用Hadamard矩阵的构造性质：H_2n = [[H_n, H_n], [H_n, -H_n]]
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    # 返回归一化的Hadamard矩阵（除以sqrt(n)使其成为正交矩阵）
    # GPU加速：使用torch.sqrt替代np.sqrt
    sqrt_n = torch.sqrt(torch.tensor(n, device=device, dtype=dtype))
    return H / sqrt_n

# 双边Hadamard变换（H X H^T）
def double_sided_hadamard(vec, N, device, dtype):
    # vec: [N*N] or [N, N] - 输入向量可以是1维或2维张量
    # 如果输入是1维张量，重塑为NxN矩阵
    if vec.dim() == 1:
        X = vec.view(N, N)
    else:
        # 如果已经是2维张量，直接使用
        X = vec
    # 生成NxN的Hadamard矩阵
    H = hadamard_matrix(N, device, dtype)
    # 转换为float16数据类型以加速计算
    X = X.to(dtype)
    H = H.to(dtype)
    # 执行双边Hadamard变换：H * X * H^T
    return torch.matmul(H, torch.matmul(X, H))

def double_sided_hadamard_inv(vec, N, device, dtype):
    # Hadamard变换是自逆的，逆变换就是再次应用变换
    return double_sided_hadamard(vec, N, device, dtype)

class Hadamard:
    def __init__(self, dim, seed, device):
        # 存储原始维度
        self.d = dim
        # 存储计算设备（CPU或GPU）
        self.device = device
        # 存储随机种子
        self.seed = seed
        # 计算N，使得N*N>=dim且N为2的幂（使用位运算优化）- GPU加速版本
        # 使用torch操作替代numpy，保持在GPU上计算
        sqrt_dim = torch.sqrt(torch.tensor(dim, dtype=torch.float32))
        log2_sqrt = torch.log2(sqrt_dim)
        ceil_log2 = torch.ceil(log2_sqrt).int().item()
        self.N = 1 << ceil_log2
        # 计算需要填充的零元素数量
        self.pad = self.N * self.N - dim

    def rht(self, vec):
        # 随机Hadamard变换（Random Hadamard Transform），使用TensorCores加速
        # 记录原始向量长度
        orig_len = vec.numel()
        # 获取Hadamard矩阵维度
        N = self.N
        # 获取计算设备
        device = self.device
        # 使用float16数据类型以利用TensorCores加速
        dtype = torch.float16
        # 如果向量长度小于N*N，需要零填充
        if orig_len < N*N:
            # 创建零填充的张量
            padded = torch.zeros(N*N, device=device, dtype=vec.dtype)
            # 将原始数据复制到填充张量的前orig_len个位置
            padded[:orig_len] = vec
            vec = padded
        # 将向量重塑为NxN矩阵
        X = vec.view(N, N)
        # 执行双边Hadamard变换
        X_h = double_sided_hadamard(X, N, device, dtype)
        # 展平并截取到原始长度
        return X_h.flatten()[:orig_len]

    def irht(self, vec):
        # 逆随机Hadamard变换（Inverse Random Hadamard Transform）
        # 记录原始向量长度
        orig_len = vec.numel()
        # 获取Hadamard矩阵维度
        N = self.N
        # 获取计算设备
        device = self.device
        # 使用float16数据类型以利用TensorCores加速
        dtype = torch.float16
        # 如果向量长度小于N*N，需要零填充
        if orig_len < N*N:
            # 创建零填充的张量
            padded = torch.zeros(N*N, device=device, dtype=vec.dtype)
            # 将原始数据复制到填充张量的前orig_len个位置
            padded[:orig_len] = vec
            vec = padded
        # 将向量重塑为NxN矩阵
        X = vec.view(N, N)
        # 执行双边Hadamard逆变换
        X_h = double_sided_hadamard_inv(X, N, device, dtype)
        # 展平并截取到原始长度
        return X_h.flatten()[:orig_len]

def load_quantization_tables(table_dir, device):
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

class NewINCACompressor(Compressor):
    def __init__(self, params):
        # 获取计算设备，默认为CUDA
        self.device = params.get('device', 'cuda')
        # 获取向量维度
        self.d = params['d']
        # 获取随机种子，默认为42
        self.seed = params.get('seed', 42)
        # 是否启用误差反馈机制
        self.ef = params.get('ef', True)
        # 是否启用动态量化
        self.dynamic_quantization = params.get('dynamic_quantization', True)
        # 量化级别数量
        self.quantization_levels = params.get('quantization_levels', 8)
        # 溢出检测频率
        self.overflow_frequency = params.get('overflow_frequency', 32)
        # 最大量化值
        self.smaxval = params.get('max_val', 16)
        # 量化表大小
        self.table_size = params.get('table_size', 1001)
        # 客户端数量
        self.nclients = params.get('nclients', 10)
        # 初始化Hadamard变换器
        self.hadamard = Hadamard(self.d, self.seed, self.device)
        # 初始化误差反馈字典（如果启用误差反馈）
        self.errors = {} if self.ef else None
        
        # 添加时间统计变量（用于性能分析）
        self.compression_time = 0.0  # 累计压缩时间
        self.decompression_time = 0.0  # 累计解压缩时间
        self.communication_time = 0.0  # 累计通信时间
        
        # 获取量化表目录路径
        table_dir = params.get('table_dir', None)
        # 如果提供了量化表目录，加载量化表
        if table_dir is not None:
            # 加载所有量化表和参数
            self.sender_table_X, self.sender_table_p, self.recv_table, self.data = load_quantization_tables(table_dir, self.device)
            # 计算量化表的一半大小（用于中心化量化）
            self.half_table_size = (self.sender_table_X.numel() - 1) // 2
        else:
            # 如果没有提供量化表目录，将所有表设为None
            self.sender_table_X = self.sender_table_p = self.recv_table = self.data = None
            # 半表大小设为0
            self.half_table_size = 0

    def compress(self, tensor, name, info=None):
        # 记录压缩开始时间（用于性能统计）
        start_time = time.time()
        
        # 保存原始形状
        original_shape = tensor.shape
        # 将张量展平为1维向量
        tensor = tensor.view(-1)
        # 记录张量维度
        dim = tensor.numel()
        # 如果启用误差反馈机制
        if self.ef:
            # 如果该张量名称的误差不存在，初始化为零
            if name not in self.errors:
                self.errors[name] = torch.zeros_like(tensor)
            else:
            # 检查误差张量和当前张量尺寸是否匹配
                if self.errors[name].numel() != tensor.numel():
                # 如果尺寸不匹配，重新创建适当尺寸的误差张量
                    self.errors[name] = torch.zeros_like(tensor)
            # 将误差添加到当前张量
            tensor = tensor + self.errors[name]
            
        # 检查是否为零范数张量
        if info is not None and info.get('max_norm', 1.0) == 0.0:
            # 如果范数为0，将张量置零
            tensor.zero_()
            scale = 1.0
        else:
            # 初始化缩放因子
            scale = 1.0
            # 如果存在量化表，使用量化表压缩
            if self.sender_table_X is not None:
                # 获取最大范数
                max_norm = info['max_norm'] if info and 'max_norm' in info else tensor.norm().item()
                # 计算缩放因子 - GPU加速版本
                # 使用torch.sqrt替代np.sqrt
                sqrt_dim = torch.sqrt(torch.tensor(dim, device=tensor.device, dtype=tensor.dtype)).item()
                scale = sqrt_dim / max_norm if max_norm > 0 else 1.0
                # 应用缩放
                tensor = tensor * scale
                # 将张量值限制在[-smaxval, smaxval]范围内
                tensor = torch.clamp(tensor, -self.smaxval, self.smaxval)
                # 量化：四舍五入并加上半表大小进行中心化
                tensor_q = torch.round(tensor).long() + self.half_table_size
                # 确保量化索引在有效范围内
                tensor_q = torch.clamp(tensor_q, 0, self.sender_table_X.numel() - 1)
                # 使用量化表进行压缩
                tensor_c = torch.take(self.sender_table_X, tensor_q)
                tensor = tensor_c
            else:
                # 如果没有量化表，只进行Hadamard变换
                tensor = self.hadamard.rht(tensor)
                
        # 构建压缩上下文信息
        ctx = {
            'name': name, 
            'scale': scale, 
            'max_norm': info['max_norm'] if info and 'max_norm' in info else 1.0, 
            'dim': dim, 
            'shape': info['shape'] if info and 'shape' in info else original_shape,
            'original_shape': original_shape  # 添加原始形状信息
        }
        
        # 记录压缩时间（累计到总压缩时间）
        self.compression_time += time.time() - start_time
        
        # 返回压缩后的张量和上下文信息
        return tensor.float(), ctx

    def decompress(self, tensor, ctx):
        # 记录解压缩开始时间（用于性能统计）
        start_time = time.time()
        
        # 将张量转换为float32并展平
        tensor = tensor.float().view(-1)
        # 从上下文获取原始维度
        dim = ctx['dim']
        # 从上下文获取缩放因子
        scale = ctx['scale']
        
        # 如果存在发送方和接收方量化表
        if self.sender_table_X is not None and self.recv_table is not None:
            # 平均化多客户端结果并去中心化
            tensor = (tensor / self.nclients) - self.smaxval / 2
            # 应用逆Hadamard变换（需要先除以缩放因子）
            tensor = self.hadamard.irht(tensor / scale)
        else:
            # 如果没有量化表，直接应用逆Hadamard变换
            tensor = self.hadamard.irht(tensor)
            
        # 截取到原始维度
        tensor = tensor[:dim]
        # 如果上下文中有形状信息，重塑张量
        if ctx.get('shape', None) is not None:
        #    tensor = tensor.view(ctx['shape'])
            try:
                tensor = tensor.view(ctx['shape'])
            except RuntimeError:
                # 如果形状不匹配，尝试使用原始形状
                original_shape = ctx.get('original_shape', None)
                if original_shape is not None:
                    try:
                        tensor = tensor.view(original_shape)
                    except RuntimeError:
                        # 最后回退到一维
                        pass
                # 如果所有尝试都失败，保持当前形状
        else:
            # 如果没有shape信息，尝试使用original_shape
            original_shape = ctx.get('original_shape', None)
            if original_shape is not None:
                try:
                    tensor = tensor.view(original_shape)
                except RuntimeError:
                # 如果形状不匹配，保持当前形状
                    pass
            
        # 如果启用误差反馈机制
        if self.ef:
            # 更新误差反馈
            name = ctx['name']
            if name in self.errors:
                # 计算并更新误差：原误差减去当前解压缩结果
                #self.errors[name] = self.errors[name] - tensor.view(-1)
                # 检查误差张量和当前张量尺寸是否匹配
               current_error = self.errors[name]
               flattened_tensor = tensor.view(-1)
               if current_error.numel() == flattened_tensor.numel():
                # 计算并更新误差：原误差减去当前解压缩结果
                   self.errors[name] = current_error - flattened_tensor
               else:
                # 如果尺寸不匹配，重新创建适当尺寸的误差张量
                   self.errors[name] = -flattened_tensor
        
        # 记录解压缩时间（累计到总解压缩时间）
        self.decompression_time += time.time() - start_time
        
        # 返回解压缩后的张量
        return tensor
    def get_communication_time(self):
        # 获取累计通信时间（需要在通信前后调用以记录通信时间）
        return self.communication_time

    def record_communication_time(self, comm_time):
        # 记录通信时间（累计到总通信时间）
        self.communication_time += comm_time
class BHTQuantizer(Compressor):
    """
    双边Hadamard变换 + 动态量化 + 误差反馈
    支持滑动窗口min/max、溢出概率统计、误差反馈。
    """
    def __init__(self, params):
        # 获取计算设备，默认为CUDA
        self.device = params.get('device', 'cuda')
        # 获取向量维度
        self.d = params['d']
        # 获取随机种子，默认为42
        self.seed = params.get('seed', 42)
        # 是否启用误差反馈机制
        self.ef = params.get('ef', True)
        # 量化级别数量
        self.quantization_levels = params.get('quantization_levels', 8)
        # 滑动窗口大小
        self.window_size = params.get('window_size', 100)
        # 溢出概率阈值
        self.overflow_prob = params.get('overflow_prob', 0.01)
        # 初始化Hadamard变换器
        self.hadamard = Hadamard(self.d, self.seed, self.device)
        # 初始化误差反馈字典（如果启用误差反馈）
        self.errors = {} if self.ef else None
        # 存储每个张量的最小最大值滑动窗口：name -> list of (min, max)
        self.min_max_window = {}
        # 存储每个张量的溢出计数：name -> int
        self.overflow_count = {}
        # 存储每个张量的总元素计数：name -> int
        self.total_count = {}

    def _update_window(self, name, min_val, max_val):
        # 如果该张量名称的窗口不存在，创建新窗口
        if name not in self.min_max_window:
            self.min_max_window[name] = []
        # 获取该张量的窗口
        window = self.min_max_window[name]
        # 添加新的最小最大值对
        window.append((min_val, max_val))
        # 如果窗口超过指定大小，移除最旧的元素
        if len(window) > self.window_size:
            window.pop(0)
        # 更新窗口
        self.min_max_window[name] = window

    def _get_window_min_max(self, name):
        # 获取指定张量的滑动窗口
        window = self.min_max_window.get(name, None)
        # 如果窗口不存在或为空，返回默认值
        if not window or len(window) == 0:
            return 0.0, 1.0
        # 解包所有最小最大值对
        min_vals, max_vals = zip(*window)
        # 返回窗口中的全局最小值和最大值
        return float(min(min_vals)), float(max(max_vals))

    def compress(self, tensor, name, info=None):
        # 将张量展平为1维向量
        tensor = tensor.view(-1)
        # 记录张量维度
        dim = tensor.numel()
        # 如果启用误差反馈机制
        if self.ef:
            # 如果该张量名称的误差不存在，初始化为零
            if name not in self.errors:
                self.errors[name] = torch.zeros_like(tensor)
            # 将误差添加到当前张量
            tensor = tensor + self.errors[name]
        # 应用Hadamard变换
        tensor_h = self.hadamard.rht(tensor)
        # 动态量化：计算当前张量的最小最大值
        min_val = tensor_h.min().item()
        max_val = tensor_h.max().item()
        # 更新滑动窗口
        self._update_window(name, min_val, max_val)
        # 获取窗口中的全局最小最大值
        qmin, qmax = self._get_window_min_max(name)
        # 计算量化缩放因子
        if qmax - qmin < 1e-8:
            # 如果范围太小，使用默认缩放
            scale = 1.0
            qmin = 0.0
        else:
            # 根据量化级别计算缩放因子
            scale = (qmax - qmin) / (self.quantization_levels - 1)
        # 执行量化
        if scale == 0:
            # 如果缩放因子为0，创建零张量
            quantized = torch.zeros_like(tensor_h, dtype=torch.int8)
        else:
            # 量化：减去最小值，除以缩放因子，四舍五入，限制在有效范围内
            quantized = torch.clamp(torch.round((tensor_h - qmin) / scale), 0, self.quantization_levels - 1).to(torch.int8)
        # 统计溢出情况
        overflow = ((tensor_h < qmin) | (tensor_h > qmax)).sum().item()
        # 更新溢出计数
        self.overflow_count[name] = self.overflow_count.get(name, 0) + overflow
        # 更新总元素计数
        self.total_count[name] = self.total_count.get(name, 0) + tensor_h.numel()
        # 计算溢出概率
        overflow_prob = self.overflow_count[name] / max(1, self.total_count[name])
        # 如果溢出概率超过阈值，输出警告信息
        if overflow_prob > self.overflow_prob:
            print(f"[BHTQuantizer][{name}] Overflow prob={overflow_prob:.4f} (>{self.overflow_prob}), consider increasing window_size or quantization_levels.")
        # 构建压缩上下文信息
        ctx = {
            'name': name,
            'qmin': qmin,
            'scale': scale,
            'dim': dim,
            'shape': info['shape'] if info and 'shape' in info else None
        }
        # 返回量化后的张量和上下文信息
        return quantized, ctx

    def decompress(self, quantized, ctx):
        # 将量化张量展平并转换为float32
        quantized = quantized.view(-1).to(torch.float32)
        # 从上下文获取量化最小值
        qmin = ctx['qmin']
        # 从上下文获取缩放因子
        scale = ctx['scale']
        # 从上下文获取原始维度
        dim = ctx['dim']
        # 执行反量化：乘以缩放因子并加上最小值
        tensor_h = quantized * scale + qmin
        # 应用逆Hadamard变换
        tensor = self.hadamard.irht(tensor_h)
        # 截取到原始维度
        tensor = tensor[:dim]
        # 如果上下文中有形状信息，重塑张量
        if ctx.get('shape', None) is not None:
            tensor = tensor.view(ctx['shape'])
        # 如果启用误差反馈机制
        if self.ef:
            # 更新误差反馈
            name = ctx['name']
            if name in self.errors:
                # 计算并更新误差：原误差减去当前解压缩结果
                self.errors[name] = self.errors[name] - tensor.view(-1)
        # 返回解压缩后的张量
        return tensor
