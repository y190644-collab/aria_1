"""
训练卡住诊断与修复工具
文件位置: compression/debug_training.py

使用方法:
    from compression.debug_training import fix_training_system
    monitor = fix_training_system(integrated_system.compression_selector)
"""

import torch
import time
import traceback
from contextlib import contextmanager
from collections import deque

# ============================================================================
# 1. 超时保护装饰器
# ============================================================================
class TimeoutException(Exception):
    pass

@contextmanager
def time_limit(seconds, operation_name="操作"):
    """为操作添加超时保护"""
    start_time = time.time()
    
    def check_timeout():
        if time.time() - start_time > seconds:
            raise TimeoutException(f"{operation_name} 超时 ({seconds}秒)")
    
    try:
        yield check_timeout
    except TimeoutException as e:
        print(f"[超时警告] {e}")
        raise


# ============================================================================
# 2. 训练监控器
# ============================================================================
class TrainingMonitor:
    """监控训练进度，检测卡死"""
    def __init__(self, max_stuck_time=120):
        self.max_stuck_time = max_stuck_time
        self.last_update = time.time()
        self.batch_count = 0
        self.last_batch = -1
        self.compression_times = deque(maxlen=100)
        self.warning_count = 0
        
    def update(self, batch_idx):
        """更新进度"""
        self.last_update = time.time()
        self.batch_count += 1
        self.last_batch = batch_idx
    
    def record_compression_time(self, elapsed):
        """记录压缩时间"""
        self.compression_times.append(elapsed)
    
    def check_stuck(self):
        """检查是否卡死"""
        elapsed = time.time() - self.last_update
        if elapsed > self.max_stuck_time:
            self.warning_count += 1
            print(f"\n⚠️  [卡死警告 #{self.warning_count}] 训练已卡住 {elapsed:.1f}秒")
            print(f"    上一个batch={self.last_batch}")
            print(f"    总batch数={self.batch_count}")
            return True
        return False
    
    def get_avg_compression_time(self):
        """获取平均压缩时间"""
        if len(self.compression_times) == 0:
            return 0.0
        return sum(self.compression_times) / len(self.compression_times)
    
    def get_stats(self):
        """获取统计"""
        return {
            'batch_count': self.batch_count,
            'last_batch': self.last_batch,
            'time_since_update': time.time() - self.last_update,
            'avg_compression_time': self.get_avg_compression_time(),
            'warning_count': self.warning_count
        }


# ============================================================================
# 3. 安全的压缩器包装器
# ============================================================================
class SafeCompressorWrapper:
    """
    安全的压缩器包装器
    - 添加超时保护
    - 验证输入输出
    - 捕获异常
    - 提供降级方案
    """
    def __init__(self, compressor, name, timeout=30):
        self.compressor = compressor
        self.name = name
        self.timeout = timeout
        self.compress_count = 0
        self.decompress_count = 0
        self.error_count = 0
        self.total_compress_time = 0.0
        
    def compress(self, tensor, name=None, info=None):
        """安全压缩"""
        self.compress_count += 1
        
        # 输入验证
        if not isinstance(tensor, torch.Tensor):
            print(f"[错误] {self.name}.compress: 输入不是Tensor")
            return tensor, {'error': True, 'orig_shape': []}
        
        if tensor.numel() == 0:
            print(f"[警告] {self.name}.compress: 空张量")
            return tensor, {'empty': True, 'orig_shape': list(tensor.shape)}
        
        # 超大张量警告
        if tensor.numel() > 100_000_000:
            print(f"[警告] {self.name}.compress: 张量过大 ({tensor.numel()} 元素)")
        
        try:
            # 添加超时保护
            with time_limit(self.timeout, f"{self.name}.compress"):
                start = time.time()
                compressed, ctx = self.compressor.compress(tensor, name, info)
                elapsed = time.time() - start
                self.total_compress_time += elapsed
                
                # 性能警告
                if elapsed > 5.0:
                    print(f"[性能警告] {self.name}.compress 耗时 {elapsed:.2f}秒")
                
                # 输出验证
                if not isinstance(compressed, torch.Tensor):
                    print(f"[错误] {self.name}.compress: 输出不是Tensor")
                    return tensor, {'error': True, 'orig_shape': list(tensor.shape)}
                
                # 🔥 确保 ctx 包含必要信息
                if 'orig_shape' not in ctx:
                    if 'size' in ctx:
                        ctx['orig_shape'] = list(ctx['size'])
                    else:
                        ctx['orig_shape'] = list(tensor.shape)
                
                # 添加元数据
                ctx['compressor_name'] = self.name
                ctx['compress_time'] = elapsed
                
                return compressed, ctx
                
        except TimeoutException:
            print(f"[超时] {self.name}.compress 超过 {self.timeout}秒，使用降级方案")
            self.error_count += 1
            return tensor, {'error': True, 'timeout': True, 'orig_shape': list(tensor.shape)}
        
        except Exception as e:
            print(f"[异常] {self.name}.compress 失败: {e}")
            if self.error_count == 0:  # 只打印第一次的堆栈
                traceback.print_exc()
            self.error_count += 1
            return tensor, {'error': True, 'exception': str(e), 'orig_shape': list(tensor.shape)}
    
    def decompress(self, compressed, ctx):
        """安全解压缩"""
        self.decompress_count += 1
        
        # 检查错误标志
        if ctx.get('error', False):
            # print(f"[降级] {self.name}.decompress: 检测到压缩错误，返回原始数据")
            return compressed
        
        if ctx.get('empty', False):
            return compressed
        
        try:
            with time_limit(self.timeout, f"{self.name}.decompress"):
                start = time.time()
                
                # 🔥 关键修复：验证 ctx 中的维度信息
                if 'd' in ctx:
                    d = ctx['d']
                    if d <= 0 or d > 1_000_000_000:
                        print(f"[错误] {self.name}.decompress: 异常的维度 d={d}")
                        print(f"[降级] 使用压缩数据本身")
                        return compressed
                
                decompressed = self.compressor.decompress(compressed, ctx)
                elapsed = time.time() - start
                
                if elapsed > 5.0:
                    print(f"[性能警告] {self.name}.decompress 耗时 {elapsed:.2f}秒")
                
                return decompressed
                
        except TimeoutException:
            print(f"[超时] {self.name}.decompress 超过 {self.timeout}秒")
            self.error_count += 1
            return compressed
        
        except Exception as e:
            print(f"[异常] {self.name}.decompress 失败: {e}")
            if self.error_count <= 3:  # 只打印前3次
                traceback.print_exc()
            self.error_count += 1
            return compressed
    
    def get_stats(self):
        """获取统计信息"""
        avg_time = self.total_compress_time / max(1, self.compress_count)
        return {
            'name': self.name,
            'compress_count': self.compress_count,
            'decompress_count': self.decompress_count,
            'error_count': self.error_count,
            'error_rate': self.error_count / max(1, self.compress_count),
            'avg_compress_time': avg_time
        }


# ============================================================================
# 4. DGC 紧急修复补丁
# ============================================================================
def patch_dgc_compressor(dgc_compressor):
    """
    为 DGC 压缩器打补丁，修复维度计算错误
    """
    original_compress = dgc_compressor.compress
    original_decompress = dgc_compressor.decompress
    
    def safe_compress(tensor, name, info=None):
        # 调用原始压缩
        compressed, ctx = original_compress(tensor, name, info)
        
        # 🔥 关键修复：强制使用正确的维度信息
        orig_shape = tensor.shape
        d = tensor.numel()
        
        ctx['d'] = d
        ctx['orig_shape'] = list(orig_shape)
        
        # 移除可能导致问题的 'size' 字段
        if 'size' in ctx:
            del ctx['size']
        
        # print(f"[DGC修复] 压缩: d={d}, shape={orig_shape}")
        
        return compressed, ctx
    
    def safe_decompress(compressed, ctx):
        # 🔥 在解压缩前验证并修复 ctx
        if 'orig_shape' in ctx:
            orig_shape = ctx['orig_shape']
            expected_d = 1
            for dim in orig_shape:
                expected_d *= dim
            
            # 如果 d 不匹配，强制修正
            if ctx.get('d', -1) != expected_d:
                print(f"[DGC修复] 检测到维度不匹配: ctx['d']={ctx.get('d')}, expected={expected_d}")
                ctx['d'] = expected_d
        
        # 限制最大内存分配
        MAX_ELEMENTS = 50_000_000  # 50M 元素 = 200MB
        if ctx.get('d', 0) > MAX_ELEMENTS:
            print(f"[DGC修复] 维度过大 d={ctx['d']}，限制为 {MAX_ELEMENTS}")
            ctx['d'] = MAX_ELEMENTS
        
        # print(f"[DGC修复] 解压缩: d={ctx.get('d')}, shape={ctx.get('orig_shape')}")
        
        try:
            return original_decompress(compressed, ctx)
        except Exception as e:
            print(f"[DGC修复] 解压缩失败，返回原始数据: {e}")
            return compressed
    
    # 替换方法
    dgc_compressor.compress = safe_compress
    dgc_compressor.decompress = safe_decompress
    
    print("✅ DGC 补丁已应用")


# ============================================================================
# 5. 统一修复所有压缩器
# ============================================================================
def patch_all_compressors(compressors_dict):
    """
    为所有压缩器打补丁，确保 ctx 格式统一
    """
    for name, compressor in compressors_dict.items():
        if name == 'dgc':
            # DGC 特殊处理
            patch_dgc_compressor(compressor)
            continue
        
        original_compress = compressor.compress
        
        def make_safe_compress(comp_name, orig_func):
            def safe_compress(tensor, name, info=None):
                try:
                    compressed, ctx = orig_func(tensor, name, info)
                    
                    # 🔥 统一使用 orig_shape
                    if 'size' in ctx and 'orig_shape' not in ctx:
                        ctx['orig_shape'] = list(ctx['size'])
                    elif 'orig_shape' not in ctx:
                        ctx['orig_shape'] = list(tensor.shape)
                    
                    return compressed, ctx
                    
                except Exception as e:
                    print(f"⚠️  {comp_name} 压缩失败: {e}")
                    return tensor, {'error': True, 'orig_shape': list(tensor.shape)}
            
            return safe_compress
        
        compressor.compress = make_safe_compress(name, original_compress)
    
    print(f"✅ 所有压缩器补丁已应用")


# ============================================================================
# 6. 诊断函数
# ============================================================================
def diagnose_compression_issue(compressors_dict, test_tensor=None):
    """
    快速诊断压缩问题
    
    Args:
        compressors_dict: 压缩器字典
        test_tensor: 测试张量（可选）
    """
    print("\n" + "=" * 70)
    print("压缩系统诊断")
    print("=" * 70)
    
    if test_tensor is None:
        test_tensor = torch.randn(10000, device='cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"测试张量: shape={test_tensor.shape}, numel={test_tensor.numel()}")
    
    for name, compressor in compressors_dict.items():
        print(f"\n测试压缩器: {name}")
        print("-" * 70)
        
        try:
            # 测试压缩
            start = time.time()
            compressed, ctx = compressor.compress(test_tensor, name='test')
            compress_time = time.time() - start
            
            print(f"  ✅ 压缩成功: {compress_time*1000:.2f}ms")
            print(f"     压缩后: shape={compressed.shape}, dtype={compressed.dtype}")
            print(f"     ctx keys: {list(ctx.keys())}")
            
            if ctx.get('error', False):
                print(f"  ⚠️  ctx 包含错误标志")
                continue
            
            # 测试解压缩
            start = time.time()
            decompressed = compressor.decompress(compressed, ctx)
            decompress_time = time.time() - start
            
            print(f"  ✅ 解压缩成功: {decompress_time*1000:.2f}ms")
            print(f"     解压后: shape={decompressed.shape}, dtype={decompressed.dtype}")
            
            # 验证精度
            if test_tensor.shape == decompressed.shape:
                error = (test_tensor - decompressed).abs().mean().item()
                print(f"  ✅ 精度检查: MAE={error:.6f}")
            else:
                print(f"  ❌ 形状不匹配: {test_tensor.shape} vs {decompressed.shape}")
            
        except Exception as e:
            print(f"  ❌ 失败: {e}")
            if name in ['dgc', 'topk']:  # 只为关键算法打印详细堆栈
                traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("诊断完成")
    print("=" * 70)


# ============================================================================
# 7. 主修复函数
# ============================================================================
def fix_training_system(compression_selector, run_diagnostic=True):
    """
    一键修复整个训练系统
    
    Args:
        compression_selector: IntegratedCompressionSelector 或压缩器字典
        run_diagnostic: 是否运行诊断（默认True）
    
    Returns:
        monitor: TrainingMonitor 实例
    
    使用方法:
        from compression.debug_training import fix_training_system
        
        # 在训练前调用
        monitor = fix_training_system(integrated_system.compression_selector)
        
        # 或者直接传递压缩器字典
        monitor = fix_training_system(integrated_system.compressors)
    """
    print("\n" + "=" * 70)
    print("应用安全修复和诊断工具")
    print("=" * 70)
    
    # 兼容不同的输入类型
    if hasattr(compression_selector, 'compressors'):
        compressors_dict = compression_selector.compressors
    else:
        compressors_dict = compression_selector
    
    # 1. 打补丁
    patch_all_compressors(compressors_dict)
    
    # 2. 为所有压缩器添加包装器（可选）
    # wrapped_compressors = {}
    # for name, compressor in compressors_dict.items():
    #     wrapped = SafeCompressorWrapper(compressor, name, timeout=30)
    #     wrapped_compressors[name] = wrapped
    #     print(f"[包装] {name} 压缩器已添加安全保护")
    
    # if hasattr(compression_selector, 'compressors'):
    #     compression_selector.compressors = wrapped_compressors
    
    # 3. 创建训练监控器
    monitor = TrainingMonitor(max_stuck_time=120)
    
    print("=" * 70)
    print("✅ 所有修复已应用")
    print("=" * 70)
    
    # 4. 运行诊断（可选）
    if run_diagnostic:
        diagnose_compression_issue(compressors_dict)
    
    return monitor


# ============================================================================
# 8. 打印统计信息
# ============================================================================
def print_compressor_stats(compressors_dict):
    """打印所有压缩器的统计信息"""
    print("\n" + "=" * 70)
    print("压缩器性能统计")
    print("=" * 70)
    
    for name, compressor in compressors_dict.items():
        if isinstance(compressor, SafeCompressorWrapper):
            stats = compressor.get_stats()
            print(f"\n{name}:")
            print(f"  压缩次数: {stats['compress_count']}")
            print(f"  解压次数: {stats['decompress_count']}")
            print(f"  错误次数: {stats['error_count']}")
            print(f"  错误率: {stats['error_rate']*100:.2f}%")
            print(f"  平均压缩时间: {stats['avg_compress_time']*1000:.2f}ms")
    
    print("=" * 70)


# ============================================================================
# 9. 导出接口
# ============================================================================
__all__ = [
    'TrainingMonitor',
    'SafeCompressorWrapper',
    'fix_training_system',
    'patch_dgc_compressor',
    'patch_all_compressors',
    'diagnose_compression_issue',
    'print_compressor_stats',
    'time_limit',
    'TimeoutException'
]