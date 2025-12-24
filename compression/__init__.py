"""
compression模块初始化文件
使所有压缩算法和集成系统可以方便导入
"""

# ========== 基础类 ==========
from .base import Compressor

# ========== 基础压缩算法 ==========
try:
    from .dithering import (
        NoneCompressor,
        DGCCompressor,
        TopKCompressor,
        TerngradCompressor,
        FP16Compressor,
        DitheringCompressor
    )
except ImportError as e:
    print(f"警告：无法导入dithering模块 - {e}")
    NoneCompressor = None
    DGCCompressor = None
    TopKCompressor = None
    TerngradCompressor = None
    FP16Compressor = None

# ========== Hadamard变换相关算法 ==========
try:
    from .hadamard_2 import (
        NewINCACompressor,
        BHTQuantizer
    )
except ImportError as e:
    print(f"警告：无法导入hadamard_2模块 - {e}")
    NewINCACompressor = None
    BHTQuantizer = None

# ========== 增强版BHT ==========
try:
    from .enhanced_bht_0 import EnhancedBHTCompressor
except ImportError as e:
    print(f"警告：无法导入enhanced_bht模块 - {e}")
    EnhancedBHTCompressor = None

# ========== INFER模块 ==========
try:
    from .infer_module_0 import (
        INFERPipeline,
        UFCFeatureExtractor,
        DatasetPartitioner,
        MixUpAugmenter,
        UFCFeatureGenerator
    )
except ImportError as e:
    print(f"警告：无法导入infer_module - {e}")
    INFERPipeline = None

# ========== 集成系统 ==========
try:
    from .integrated_infer_compression_0 import (
        IntegratedContext,
        CompressionAwareINFEROptimizer,
        INFERAwareCompressionSelector,
        IntegratedINFERCompressionSystem
    )
except ImportError as e:
    print(f"警告：无法导入integrated_infer_compression - {e}")
    IntegratedINFERCompressionSystem = None

# ========== 自定义算法整合 ==========
try:
    from .integrated_custom_compressors import (
        EnhancedCompressionAlgorithmFactory,
        EnhancedINFERAwareCompressionSelector,
        CustomIntegratedINFERCompressionSystem
    )
except ImportError as e:
    print(f"警告：无法导入integrated_custom_compressors - {e}")
    CustomIntegratedINFERCompressionSystem = None

# ========== 版本信息 ==========
__version__ = '1.0.0'
__author__ = 'Your Name'

# ========== 便捷导入列表 ==========
__all__ = [
    # 基础类
    'Compressor',
    
    # 基础压缩算法
    'NoneCompressor',
    'DGCCompressor',
    'TopKCompressor',
    'TerngradCompressor',
    'FP16Compressor',
    
    # Hadamard算法
    'NewINCACompressor',
    'BHTQuantizer',
    'EnhancedBHTCompressor',
    
    # INFER模块
    'INFERPipeline',
    'UFCFeatureExtractor',
    'DatasetPartitioner',
    'MixUpAugmenter',
    
    # 集成系统
    'IntegratedContext',
    'IntegratedINFERCompressionSystem',
    
    # 自定义算法整合
    'EnhancedCompressionAlgorithmFactory',
    'CustomIntegratedINFERCompressionSystem',
]

# ========== 模块健康检查 ==========
def check_module_health():
    """检查所有模块是否成功导入"""
    modules = {
        '基础压缩算法': NoneCompressor is not None,
        'Hadamard算法': BHTQuantizer is not None,
        '增强版BHT': EnhancedBHTCompressor is not None,
        'INFER模块': INFERPipeline is not None,
        '集成系统': IntegratedINFERCompressionSystem is not None,
        '自定义整合': CustomIntegratedINFERCompressionSystem is not None,
    }
    
    print("="*60)
    print("compression模块健康检查")
    print("="*60)
    for name, status in modules.items():
        status_str = "✅ 正常" if status else "❌ 失败"
        print(f"  {name:15s}: {status_str}")
    print("="*60)
    
    return all(modules.values())

# 如果作为脚本运行，执行健康检查
if __name__ == '__main__':
    check_module_health()
