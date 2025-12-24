"""
将您的自定义压缩算法集成到INFER+DualLinUCB系统（改进版）
核心：保留所有现有压缩算法，通过映射表连接到集成系统

【改进版本说明 - 修改日期: 2025-12-02】
本文件实现了4个核心理论创新点：
1. 非平稳自适应LinUCB：自适应折扣率，检测分布变化
2. 异方差/方差感知UCB：每个动作独立方差估计
3. 自适应Alpha + 访问感知：基于访问计数的动态探索
4. 改进的置信半径：访问奖励机制

所有修改都标注了【创新点X - 修改日期: 2025-12-02】标记
"""
# 导入所有自定义压缩器


# 如果有BHTQuantizer类，也需要导入
# from .some_file import BHTQuantizer
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import random
import time
from collections import defaultdict

TensorCoreMonitor = None
HardwareAwareIntegratedContext = None

# 改进 TensorCoreMonitor 的导入方式
_tensor_core_import_success = False
 #改进 TensorCoreMonitor 的导入方式
try:
    # 尝试相对导入
    from .tensor_core_dual_linucb import TensorCoreMonitor as _TensorCoreMonitor, \
                                         HardwareAwareIntegratedContext as _HardwareAwareIntegratedContext
    TensorCoreMonitor = _TensorCoreMonitor
    HardwareAwareIntegratedContext = _HardwareAwareIntegratedContext
    _tensor_core_import_success = True
    print("成功从相对路径导入 TensorCoreMonitor")
except ImportError:
    try:
        # 尝试绝对导入
        from compression.tensor_core_dual_linucb import TensorCoreMonitor as _TensorCoreMonitor, \
                                                      HardwareAwareIntegratedContext as _HardwareAwareIntegratedContext
        TensorCoreMonitor = _TensorCoreMonitor
        HardwareAwareIntegratedContext = _HardwareAwareIntegratedContext
        _tensor_core_import_success = True
        print("成功从绝对路径导入 TensorCoreMonitor")
    except ImportError:
        print("警告：无法导入 TensorCoreMonitor，将使用 None 替代")
        # 这里不需要再赋值为None，因为已经在文件开头初始化了


# ========== 导入您的压缩算法 ==========
# 假设这些文件在同一目录或可导入路径
try:
    from .dithering import (
        NoneCompressor, 
        DGCCompressor, 
        TopKCompressor, 
        TerngradCompressor, 
        FP16Compressor
    )
    from .hadamard_2 import BHTQuantizer
    from .enhanced_bht_0 import EnhancedBHTCompressor, NewINCACompressor
except ImportError:
    print("警告：无法导入压缩算法，使用占位符")
    # 如果导入失败，定义占位符类
    class NoneCompressor:
        def compress(self, tensor, name=None, info=None):
            return tensor, {'comp_name': 'none', 'original_dtype': str(tensor.dtype), 'original_shape': tensor.shape}
        def decompress(self, tensor, ctx):
            return tensor
    
    # 其他算法类似...

# 导入集成系统
from compression.integrated_infer_compression_0 import (
    IntegratedContext,
    CompressionAwareINFEROptimizer,
    INFERAwareCompressionSelector,
    IntegratedINFERCompressionSystem
)
from compression.infer_module_0 import INFERPipeline


# ========== 1. 压缩算法工厂 ==========
class EnhancedCompressionAlgorithmFactory:
    """
    管理您的所有压缩算法
    自动初始化并提供统一接口
    """
    
    @staticmethod
    def create_all_compressors(d: int, device: torch.device) -> Dict:
        """
        创建所有可用的压缩算法实例
        
        参数：
        - d: 参数维度（某些算法需要）
        - device: 计算设备
        
        返回：
        - 压缩算法字典 {name: compressor_instance}
        """
        compressors = {}
        
        # 1. None压缩（无压缩）
        compressors['none'] = NoneCompressor()
        
        # 2. FP16压缩
        compressors['fp16'] = FP16Compressor()
        
        # 3. TopK压缩 - 多种稀疏度配置
        # 3. TopK压缩 - 🔥 只保留一个配置
        try:
         compressors['topk'] = TopKCompressor({
            'kp': 0.01,  # 保留1%的元素
            'd': d,
            'ef': True,  # 启用误差反馈
            'use_bps_server': False
        })
        except Exception as e:
           print(f"警告：TopK初始化失败 - {e}")
    
    # 4. DGC压缩 - 🔥 只保留一个配置
        try:
          compressors['dgc'] = DGCCompressor({
            'kp': 0.001,  # 保留0.1%的元素
            'd': d,
            'momentum': 0.9,
            'use_bps_server': False
        })
        except Exception as e:
          print(f"警告：DGC初始化失败 - {e}")
    
    # 5. Terngrad压缩
        try:
           compressors['terngrad'] = TerngradCompressor({
            'd': d,
            'ef': True,
            'use_bps_server': False
        })
        except Exception as e:
          print(f"警告：Terngrad初始化失败 - {e}")
    
    # 6. BHT压缩（原版）- 🔥 只保留一个配置
        try:
          compressors['bht'] = BHTQuantizer({
            'd': d,
            'device': device,
            'seed': 42,
            'ef': True,
            'quantization_levels': 256,
            'window_size': 100
        })
        except Exception as e:
          print(f"警告：BHT初始化失败 - {e}")
    
    # 7. 增强版BHT压缩 - 🔥 只保留一个配置
        try:
           compressors['enhanced_bht'] = EnhancedBHTCompressor({
            'd': d,
            'device': device,
            'seed': 42,
            'ef': True,
            'quantization_levels': 256,
            'sparsity': 0.9,
            'use_int8': False,
            'window_size': 100
        })
        except Exception as e:
          print(f"警告：EnhancedBHT初始化失败 - {e}")
    
    # 8. NewINCA压缩（如果有量化表）
        try:
           compressors['newinca'] = NewINCACompressor({
            'd': d,
            'device': device,
            'seed': 42,
            'ef': True,
            'table_dir': None,  # 如果有量化表目录，在此指定
            'quantization_levels': 8
        })
        except Exception as e:
          print(f"警告：NewINCA初始化失败 - {e}")
    
        print(f"[工厂] 成功创建 {len(compressors)} 种压缩算法配置")
        return compressors
    
    @staticmethod
    def create_compressors(compressor_type: str, d: int, device: torch.device, context=None) -> object:
        """
        根据类型和上下文动态创建压缩器
        """
        # 安全获取上下文特征
        feature_sparsity = getattr(context, 'feature_sparsity', 0.1) if context else 0.1
        infer_sigma = getattr(context, 'infer_sigma', 0.1) if context else 0.1
    
        try:
         if compressor_type == 'topk':
            # 根据稀疏度动态调整 kp 参数
            if feature_sparsity > 0.5:
                kp = 0.001
            elif feature_sparsity > 0.3:
                kp = 0.005
            else:
                kp = 0.01
            
            return TopKCompressor({
                'kp': kp,
                'd': d,
                'ef': True,
                'use_bps_server': False
            })
        
         elif compressor_type == 'dgc':
            # 根据稀疏度调整 DGC 参数
            if feature_sparsity > 0.5:
                kp = 0.0005
            elif feature_sparsity > 0.3:
                kp = 0.001
            else:
                kp = 0.002
            
            momentum = 0.9
            if infer_sigma > 0.5:
                momentum = 0.95
            elif infer_sigma < 0.2:
                momentum = 0.8
            
            return DGCCompressor({
                'kp': kp,
                'd': d,
                'momentum': momentum,
                'use_bps_server': False
            })
        
         elif compressor_type == 'terngrad':
            terngrad_ef = True
            if infer_sigma > 0.5:
                terngrad_ef = False
            
            return TerngradCompressor({
                'd': d,
                'ef': terngrad_ef,
                'use_bps_server': False
            })
        
         elif compressor_type == 'bht':
            quantization_levels = 256
            if feature_sparsity > 0.4:
                quantization_levels = 128
            elif feature_sparsity < 0.1:
                quantization_levels = 512
            
            return BHTQuantizer({
                'd': d,
                'device': device,
                'seed': 42,
                'ef': True,
                'quantization_levels': quantization_levels,
                'window_size': 100
            })
        
         elif compressor_type == 'enhanced_bht':
            sparsity = 0.9
            if feature_sparsity > 0.5:
                sparsity = 0.95
            elif feature_sparsity < 0.2:
                sparsity = 0.8
            
            quantization_levels = 256
            if infer_sigma > 0.4:
                quantization_levels = 128
            
            return EnhancedBHTCompressor({
                'd': d,
                'device': device,
                'seed': 42,
                'ef': True,
                'quantization_levels': quantization_levels,
                'sparsity': sparsity,
                'use_int8': False,
                'window_size': 100
            })
        
         elif compressor_type == 'newinca':
            quantization_levels = 8
            if infer_sigma > 0.5:
                quantization_levels = 4
            elif infer_sigma < 0.2:
                quantization_levels = 16
            
            return NewINCACompressor({
                'd': d,
                'device': device,
                'seed': 42,
                'ef': True,
                'table_dir': None,
                'quantization_levels': quantization_levels
            })
        
         elif compressor_type == 'fp16':
            return FP16Compressor()
        
         else:
            return NoneCompressor()
    
        except Exception as e:
         print(f"警告：{compressor_type}动态初始化失败 - {e}")
         return NoneCompressor()


# ========== 2. 增强的压缩选择器（感知INFER + 使用您的算法）==========
class EnhancedINFERAwareCompressionSelector:
    """
    基于INFER特征选择压缩算法
    使用您的实际压缩算法（TopK, DGC, BHT等）
    """
    
    def __init__(self,
                 compressors: Dict,  # 您的压缩算法字典
                 integrated_context,
                 alpha: float = 0.5,
                 discount_gamma: float = 0.98,
                 exploration_strategy: str = "adaptive_epsilon",
                 device: torch.device = None,
                 # 【创新点1 - 修改日期: 2025-12-02】非平稳自适应折扣参数
                 use_adaptive_discount: bool = True,
                 change_detection_window: int = 50,
                 change_sensitivity: float = 0.3,
                 # 【创新点2 - 修改日期: 2025-12-02】异方差UCB参数
                 use_heteroscedastic: bool = True,
                 variance_ema_lambda: float = 0.1,
                 # 【创新点3 - 修改日期: 2025-12-02】自适应Alpha参数
                 use_adaptive_alpha: bool = True,
                 min_alpha: float = 0.1,
                 max_alpha: float = 2.0,
                 # 【创新点3 - 修改日期: 2025-12-02】访问奖励参数
                 use_visit_bonus: bool = True,
                 visit_bonus_weight: float = 0.5):
        
        self.compressors = compressors
        self.compressor_names = list(compressors.keys())
        self.context = integrated_context
        self.alpha = alpha  # 基础alpha
        self.discount_gamma = discount_gamma  # 基础折扣率
        self.exploration_strategy = exploration_strategy
        
        # 【创新点1 - 修改日期: 2025-12-02】非平稳自适应折扣初始化
        self.use_adaptive_discount = use_adaptive_discount
        self.change_detection_window = change_detection_window
        self.change_sensitivity = change_sensitivity
        self.reward_history = []  # 用于变化检测的奖励历史
        
        # 【创新点2 - 修改日期: 2025-12-02】异方差UCB初始化
        self.use_heteroscedastic = use_heteroscedastic
        self.variance_ema_lambda = variance_ema_lambda
        
        # 【创新点3 - 修改日期: 2025-12-02】自适应Alpha初始化
        self.use_adaptive_alpha = use_adaptive_alpha
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        
        # 【创新点3 - 修改日期: 2025-12-02】访问奖励初始化
        self.use_visit_bonus = use_visit_bonus
        self.visit_bonus_weight = visit_bonus_weight
        # 🔥 获取设备信息，用于过滤慢速压缩器
        if device is None:
            # 尝试从context获取设备
            if hasattr(integrated_context, 'device'):
                self.device = integrated_context.device
            else:
                self.device = torch.device('cpu')
        else:
            self.device = device
        
        # 增强的探索参数
        self.epsilon = 0.1  # 初始探索率
        self.epsilon_decay = 0.99  # 探索率衰减
        self.epsilon_min = 0.01  # 最小探索率
        self.visit_counts = defaultdict(int)  # 访问计数
        self.total_steps = 0
        
        # 定义动作空间（映射DualLinUCB决策到实际算法）
        self.actions = self._build_action_space()
        
        # 添加性能历史记录（就是这里！）
        self.performance_history = defaultdict(list)  # 记录每个算法的性能历史
        self.timeout_threshold = 3.0  # 超时阈值(秒)
        self.performance_weight = 0.3  # 性能在决策中的权重
        
        # LinUCB状态
        dim = self.context.to_compression_feature_vector().numel()
        self.A = [torch.eye(dim) for _ in self.actions]
        self.b = [torch.zeros(dim) for _ in self.actions]
        
        # 【创新点2 - 修改日期: 2025-12-02】异方差UCB：为每个动作维护方差估计
        if self.use_heteroscedastic:
            self.sigma_squared = [1.0] * len(self.actions)  # 初始方差为1.0
            self.theta_estimates = [torch.zeros(dim) for _ in self.actions]  # 保存theta用于方差更新
        
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
        
        
        print(f"[选择器] 初始化完成，动作空间: {len(self.actions)} 种配置")
        if self.use_adaptive_discount:
            print(f"  [创新点1] 非平稳自适应折扣: 启用 (窗口={self.change_detection_window})")
        if self.use_heteroscedastic:
            print(f"  [创新点2] 异方差UCB: 启用 (EMA λ={self.variance_ema_lambda})")
        if self.use_adaptive_alpha:
            print(f"  [创新点3] 自适应Alpha: 启用 (范围=[{self.min_alpha}, {self.max_alpha}])")
        if self.use_visit_bonus:
            print(f"  [创新点3] 访问奖励: 启用 (权重={self.visit_bonus_weight})")
        
    def _get_feature_dimension(self) -> int:
        """安全获取特征维度"""
        try:
            feature_vector = self.context.to_compression_feature_vector()
            return feature_vector.numel()
        except:
            # 默认特征维度
            return 6  # [sigma, sparsity, diversity, tc_util, mem_util, step]
    
    def _build_action_space(self) -> List[Dict]:
        """
        构建动作空间：为每个可用的压缩算法定义特性
        """
        actions = []
        
        # 为每个压缩算法定义其特性
        compressor_properties = {
            'none': {
                'compression_ratio': 1.0,
                'accuracy_preservation': 1.0,
                'computational_cost': 1.0,
                'good_for_high_variance': True,
                'good_for_sparse': True,
                'good_for_dense': True,
                'hardware_friendly': True
            },
            'fp16': {
                'compression_ratio': 0.5,
                'accuracy_preservation': 0.95,
                'computational_cost': 0.8,
                'good_for_high_variance': True,
                'good_for_sparse': False,
                'good_for_dense': True,
                'hardware_friendly': True
            },
            # TopK系列
            'topk': {
            'compression_ratio': 0.01,
            'accuracy_preservation': 0.92,
            'computational_cost': 0.7,
            'good_for_high_variance': True,
            'good_for_sparse': True,
            'good_for_dense': True,
            'hardware_friendly': True
            },
            'dgc': {
            'compression_ratio': 0.001,
            'accuracy_preservation': 0.88,
            'computational_cost': 0.6,
            'good_for_high_variance': False,
            'good_for_sparse': True,
            'good_for_dense': False,
            'hardware_friendly': True
            },
            'terngrad': {
            'compression_ratio': 0.25,
            'accuracy_preservation': 0.9,
            'computational_cost': 0.7,
            'good_for_high_variance': False,
            'good_for_sparse': False,
            'good_for_dense': True,
            'hardware_friendly': True
            },
            'bht': {
            'compression_ratio': 0.125,
            'accuracy_preservation': 0.92,
            'computational_cost': 0.8,
            'good_for_high_variance': True,
            'good_for_sparse': False,
            'good_for_dense': True,
            'hardware_friendly': True
            },
            'enhanced_bht': {
            'compression_ratio': 0.125,
            'accuracy_preservation': 0.88,
            'computational_cost': 0.6,
            'good_for_high_variance': True,
            'good_for_sparse': True,
            'good_for_dense': True,
            'hardware_friendly': True
             },
            'newinca': {
            'compression_ratio': 0.0625,
            'accuracy_preservation': 0.87,
            'computational_cost': 0.5,
            'good_for_high_variance': True,
            'good_for_sparse': False,
            'good_for_dense': True,
            'hardware_friendly': True
             }
    
        }
        
        # 🔥 CPU模式：过滤慢速压缩器（避免训练卡死）
        slow_compressors_cpu = {'enhanced_bht', 'bht', 'newinca'}  # CPU上非常慢的压缩器
        is_cpu = self.device.type == 'cpu'
        if is_cpu:
            print(f"[选择器] CPU模式：将过滤慢速压缩器 {slow_compressors_cpu}")
        
        # 为每个可用的压缩算法创建动作
        for comp_name in self.compressor_names:
            # CPU模式下跳过慢速压缩器
            if is_cpu and comp_name in slow_compressors_cpu:
                print(f"  → 跳过 {comp_name}（CPU模式下过慢）")
                continue
                
            base_name = comp_name.split('_')[0] if '_' in comp_name else comp_name
            props = compressor_properties.get(comp_name, compressor_properties.get(base_name, {
                'compression_ratio': 0.5,
                'accuracy_preservation': 0.8,
                'computational_cost': 0.7,
                'good_for_high_variance': False,
                'good_for_sparse': False,
                'good_for_dense': True,
                'hardware_friendly': True
            }))
            
            actions.append({
                'type': comp_name,
                'base_type': comp_name,
                **props
            })
        
        if is_cpu:
            print(f"[选择器] CPU模式：可用压缩算法 {len(actions)} 种")
        
        return actions
    
    def _get_enhanced_context_features(self) -> torch.Tensor:
        """获取增强的上下文特征"""
        try:
            base_features = self.context.to_compression_feature_vector()
        except:
            base_features = torch.zeros(self._get_feature_dimension())
        
        # 安全获取上下文属性
        infer_sigma = getattr(self.context, 'infer_sigma', 0.1)
        feature_sparsity = getattr(self.context, 'feature_sparsity', 0.1)
        infer_diversity = getattr(self.context, 'infer_diversity', 0.5)
        tensor_core_utilization = getattr(self.context, 'tensor_core_utilization', 0.0)
        memory_utilization = getattr(self.context, 'memory_utilization', 0.0)
        
        # 构建增强特征向量
        enhanced_features = torch.tensor([
            infer_sigma,
            feature_sparsity,
            infer_diversity,
            tensor_core_utilization,
            memory_utilization,
            self.total_steps / 1000.0  # 时间步特征
        ], dtype=torch.float32)
        
        # 如果基础特征维度匹配，使用基础特征
        if base_features.numel() >= enhanced_features.numel():
            try:
                base_features[:enhanced_features.numel()] = enhanced_features
                return base_features
            except:
                return enhanced_features
        else:
            return enhanced_features
    
    # ========== 【创新点1 - 修改日期: 2025-12-02】非平稳自适应折扣方法 ==========
    def _detect_change(self) -> float:
        """
        检测分布变化（基于奖励历史）
        返回变化分数 [0, 1]，0表示无变化，1表示剧烈变化
        
        理论依据：通过比较最近窗口和之前窗口的统计量来检测分布变化
        公式：change_score = |μ_recent - μ_older| / (σ_recent + ε)
        """
        if len(self.reward_history) < self.change_detection_window:
            return 0.0  # 数据不足，假设无变化
        
        # 获取最近窗口和之前窗口的奖励
        recent = self.reward_history[-self.change_detection_window:]
        if len(self.reward_history) >= 2 * self.change_detection_window:
            older = self.reward_history[-2*self.change_detection_window:-self.change_detection_window]
        else:
            older = recent  # 如果历史不足，使用相同窗口
        
        # 计算统计量
        mean_recent = np.mean(recent)
        mean_older = np.mean(older)
        var_recent = np.var(recent)
        std_recent = np.sqrt(var_recent) if var_recent > 0 else 1e-6
        
        # 变化分数：均值差异归一化
        change_score = abs(mean_recent - mean_older) / (std_recent + 1e-6)
        return min(change_score, 1.0)  # 限制在[0, 1]
    
    def _get_adaptive_gamma(self) -> float:
        """
        计算自适应折扣率
        
        理论依据：在变化点检测后，降低折扣率以快速适应新分布
        公式：γ_t = γ₀ * (1 - α * change_score_t)
        
        返回：自适应折扣率 [γ_min, γ_max]
        """
        if not self.use_adaptive_discount:
            return self.discount_gamma
        
        change_score = self._detect_change()
        # 变化大时降低γ（更重视新数据），稳定时提高γ（保留历史信息）
        adaptive_gamma = self.discount_gamma * (1.0 - self.change_sensitivity * change_score)
        
        # 边界约束：保留至少10%历史信息，最多99%
        gamma_min = 0.9
        gamma_max = 0.99
        return max(gamma_min, min(gamma_max, adaptive_gamma))
    
    # ========== 【创新点2 - 修改日期: 2025-12-02】异方差UCB方法 ==========
    def _update_variance_estimate(self, action_idx: int, reward: float, predicted_reward: float):
        """
        更新动作的方差估计（EMA方法）
        
        理论依据：异方差假设，每个动作有独立方差
        公式：σ²_a^{(t+1)} = (1-λ) * σ²_a^{(t)} + λ * (r - θ^T x)²
        """
        if not self.use_heteroscedastic:
            return
        
        # 计算残差
        residual = reward - predicted_reward
        residual_squared = residual ** 2
        
        # EMA更新方差
        self.sigma_squared[action_idx] = (
            (1 - self.variance_ema_lambda) * self.sigma_squared[action_idx] +
            self.variance_ema_lambda * residual_squared
        )
        
        # 防止方差过小（数值稳定性）
        self.sigma_squared[action_idx] = max(self.sigma_squared[action_idx], 0.01)
    
    # ========== 【创新点3 - 修改日期: 2025-12-02】自适应Alpha方法 ==========
    def _get_adaptive_alpha(self, action_idx: int) -> float:
        """
        计算自适应Alpha值（基于访问计数）
        
        理论依据：未充分探索的动作需要更高的探索强度
        方法1（对数公式）：α_a = α₀ * sqrt(log(t) / max(visit_count[a], 1))
        方法2（比例公式）：基于访问比例动态调整
        
        返回：自适应Alpha [min_alpha, max_alpha]
        """
        if not self.use_adaptive_alpha:
            return self.alpha
        
        visits = self.visit_counts.get(action_idx, 0)
        total_visits = sum(self.visit_counts.values())
        
        if total_visits == 0:
            return self.max_alpha  # 初始阶段，高探索
        
        # 方法1：基于对数公式（更理论化）
        # alpha = self.alpha * np.sqrt(np.log(self.total_steps + 1) / max(visits, 1))
        
        # 方法2：基于访问比例（更实用）
        visit_ratio = visits / max(total_visits, 1)
        avg_ratio = 1.0 / len(self.actions)
        
        if visit_ratio < 0.5 * avg_ratio:
            # 未充分探索，增加α
            alpha = self.alpha * (1.0 + 2.0 * (avg_ratio - visit_ratio) / avg_ratio)
        else:
            # 充分探索，降低α
            alpha = self.alpha * (1.0 - 0.3 * (visit_ratio - avg_ratio) / max(1.0 - avg_ratio, 0.1))
        
        return max(self.min_alpha, min(self.max_alpha, alpha))
    
    def _get_visit_bonus(self, action_idx: int) -> float:
        """
        计算访问奖励（鼓励探索未充分访问的动作）
        
        理论依据：确保所有动作充分探索，减少冷启动成本
        公式：visit_bonus(a) = max(0, (avg_visits - visit_count[a]) / avg_visits)
        
        返回：访问奖励 [0, 1]
        """
        if not self.use_visit_bonus:
            return 0.0
        
        visits = self.visit_counts.get(action_idx, 0)
        total_visits = sum(self.visit_counts.values())
        
        if total_visits == 0:
            return 1.0  # 初始阶段，最大奖励
        
        avg_visits = total_visits / len(self.actions)
        if avg_visits == 0:
            return 1.0
        
        # 访问次数越少，奖励越高
        visit_bonus = max(0.0, (avg_visits - visits) / avg_visits)
        return visit_bonus
    
    def select_action(self) -> Tuple[int, Dict]:
        """
        基于INFER特征选择压缩算法
        """
          # 添加随机探索机制
    # 10% 概率随机选择（增强探索）
        """
        增强的动作选择，解决探索率不足问题
        """
        self.total_steps += 1
        x = self._get_enhanced_context_features()
        
# 获取当前处理的张量大小
        current_size = getattr(self.context, 'current_param_size', 10000)
        # 增强的探索策略
        if self.exploration_strategy == "adaptive_epsilon":
            # 自适应epsilon-greedy
            exploration_prob = self.epsilon
            
            # 基于访问计数的探索奖励
            min_visits = min(self.visit_counts.values()) if self.visit_counts else 0
            for action_idx in range(len(self.actions)):
                visits = self.visit_counts[action_idx]
                if visits == min_visits and min_visits < 5:  # 鼓励探索未充分尝试的动作
                    exploration_prob = max(exploration_prob, 0.4)
            
            if random.random() < exploration_prob:
                # 探索：优先选择访问次数少的动作
                if len(self.visit_counts) < len(self.actions):
                    # 首先尝试所有动作至少一次
                    unexplored = [i for i in range(len(self.actions)) if i not in self.visit_counts]
                    if unexplored:
                        action_idx = random.choice(unexplored)
                    else:
                        # 选择访问次数最少的动作
                        min_visits = min(self.visit_counts.values())
                        candidates = [i for i, v in self.visit_counts.items() if v == min_visits]
                        action_idx = random.choice(candidates)
                else:
                    # 基于访问计数的概率选择
                    visits = [self.visit_counts.get(i, 0) for i in range(len(self.actions))]
                    max_visit = max(visits)
                    weights = [max_visit - v + 1 for v in visits]  # 访问越少权重越高
                    total_weight = sum(weights)
                    if total_weight > 0:
                        probs = [w / total_weight for w in weights]
                        action_idx = np.random.choice(len(self.actions), p=probs)
                    else:
                        action_idx = random.randint(0, len(self.actions) - 1)
                
                self.last_action_idx = action_idx
                self.last_context = x
                self.visit_counts[action_idx] += 1
                
                selected_action = self.actions[action_idx]
                print(f"[探索] 步骤{self.total_steps} ε={self.epsilon:.3f} → 选择 {selected_action['type']}")
                
                # 衰减探索率
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
                return action_idx, selected_action
        
        # 利用：LinUCB选择
        scores = []
        
        # 安全获取上下文信息
        infer_sigma = getattr(self.context, 'infer_sigma', 0.1)
        feature_sparsity = getattr(self.context, 'feature_sparsity', 0.1)
        infer_diversity = getattr(self.context, 'infer_diversity', 0.5)
        tc_util = getattr(self.context, 'tensor_core_utilization', 0.0)
        mem_util = getattr(self.context, 'memory_utilization', 0.0)
        
        # 🔥 获取当前处理的张量大小，用于性能预测
        current_size = getattr(self.context, 'current_param_size', 10000)
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            try:
                A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
                theta = A_inv @ b
                
                # 【创新点2 - 修改日期: 2025-12-02】保存theta用于方差更新
                if self.use_heteroscedastic:
                    self.theta_estimates[i] = theta
                
                mean = (theta @ x).item()
                
                # 【创新点3 - 修改日期: 2025-12-02】使用自适应Alpha
                alpha_i = self._get_adaptive_alpha(i)
                
                # 【创新点2 - 修改日期: 2025-12-02】异方差置信半径
                if self.use_heteroscedastic:
                    sigma_a = np.sqrt(self.sigma_squared[i])
                    ucb = alpha_i * sigma_a * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
                else:
                    ucb = alpha_i * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
                
                # 【创新点3 - 修改日期: 2025-12-02】添加访问奖励
                visit_bonus = self._get_visit_bonus(i)
                ucb = ucb + self.visit_bonus_weight * visit_bonus
                
                # 增强的INFER特征奖励
                infer_bonus = 0.0
                action = self.actions[i]
                
                # 规则1：高方差数据奖励稳健算法
                if infer_sigma > 0.5:
                    if action.get('good_for_high_variance', False):
                        infer_bonus += 0.8 * infer_sigma
                    elif action['base_type'] in ['dgc', 'terngrad']:
                        infer_bonus -= 1.0
                
                # 规则2：高稀疏度奖励稀疏化算法
                if feature_sparsity > 0.4:
                    if action.get('good_for_sparse', False):
                        infer_bonus += 0.6 * feature_sparsity
                    elif not action.get('good_for_sparse', True):
                        infer_bonus -= 0.5
                
                # 规则3：多样性奖励适应性强的算法
                if infer_diversity > 0.6:
                    if action.get('good_for_dense', False) and action.get('good_for_sparse', False):
                        infer_bonus += 0.4 * infer_diversity
                
                # 规则4：硬件利用率奖励硬件友好算法
                if tc_util > 0.7 and action.get('hardware_friendly', False):
                    infer_bonus += 0.3
                if mem_util > 0.8:
                    # 高内存使用率时奖励高压缩比算法
                    cr = action.get('compression_ratio', 0.5)
                    if cr < 0.1:
                        infer_bonus += 0.4
                
                # 规则5：鼓励多样性，惩罚最近频繁使用的算法
                recent_penalty = 0.0
                visits = self.visit_counts.get(i, 0)
                if visits > self.total_steps / len(self.actions):
                    recent_penalty = -0.2
                    
                # 添加性能调整因子
                performance_score = self._get_performance_score(action['type'], current_size)
                # 🔥 如果预测时间超过1秒，大幅惩罚（避免选择慢速算法）
                if performance_score > 1.0:
                    performance_adjustment = -performance_score * 5.0  # 大力惩罚
                elif performance_score == float('inf'):
                    performance_adjustment = -50.0  # 从未成功的算法，强烈避免
                else:
                    # 性能越好，调整值越高（但限制在合理范围）
                    performance_adjustment = -performance_score * 0.5
                
                # 综合评分（平衡质量与性能）
                final_score = mean + ucb + infer_bonus + recent_penalty + \
                         self.performance_weight * performance_adjustment
                scores.append(final_score)
                
            except Exception as e:
                print(f"警告：动作{i}评分失败 - {e}")
                scores.append(0.0)
        
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
        self.visit_counts[action_idx] += 1
        
        selected_action = self.actions[action_idx]
        
        print(f"[利用] 步骤{self.total_steps} → {selected_action['type']} "
              f"(σ={infer_sigma:.3f}, 稀疏度={feature_sparsity:.3f})")
        # 如果选择的算法历史性能较差，给出警告
        perf_score = self._get_performance_score(selected_action['type'], current_size)
        if perf_score > self.timeout_threshold:
           print(f"⚠️  注意：{selected_action['type']} 历史性能较差 (预测时间: {perf_score:.2f}秒)")
        
        return action_idx, selected_action
    
    def compress(self, tensor: torch.Tensor, action_params: Dict) -> Tuple[torch.Tensor, Dict]:
        """
        执行实际的压缩（调用您的压缩算法）
        """
        
        comp_type = action_params['type']
        original_shape = tensor.shape
         #需要动态参数的压缩器列表
        dynamic_compressors = ['topk', 'dgc', 'terngrad', 'bht', 'enhanced_bht', 'newinca']
        
# 记录开始时间
        start_time = time.time()
        

        try:
        # 动态创建压缩器
            if any(comp_type.startswith(base) for base in dynamic_compressors):
               try:
                    dynamic_compressor = EnhancedCompressionAlgorithmFactory.create_compressors(
                    comp_type, tensor.numel(), tensor.device, self.context
                    )
                    if dynamic_compressor is not None:
                       compressor = dynamic_compressor
                    else:
                       compressor = self.compressors.get(comp_type, NoneCompressor())
               except Exception as e:
                    print(f"警告：动态创建压缩器 {comp_type} 失败 - {e}")
                    compressor = self.compressors.get(comp_type, NoneCompressor())
            else:
               compressor = self.compressors.get(comp_type, NoneCompressor())
        
        # 准备info字典
            info = {
               'max_norm': tensor.norm().item(),
               'shape': original_shape,
               'original_dtype': str(tensor.dtype)
            }
        
        # 执行压缩
            compressed, ctx = compressor.compress(tensor, name='temp', info=info)
        
        # 确保上下文包含必要信息
            if 'original_shape' not in ctx:
                ctx['original_shape'] = original_shape
            if 'comp_name' not in ctx:
                ctx['comp_name'] = comp_type
            
        # 记录性能数据
            elapsed_time = time.time() - start_time
            self._record_performance(comp_type, elapsed_time, tensor.numel())
        
            print(f"  {comp_type} 压缩完成 ({elapsed_time:.2f}秒, {tensor.numel():,} 元素)")
        
            return compressed, ctx
        
        except Exception as e:
            elapsed_time = time.time() - start_time
            print(f"警告：{comp_type} 压缩失败 - {e} ({elapsed_time:.2f}秒)")
            self._record_performance(comp_type, elapsed_time, tensor.numel(), success=False)
            return tensor, {'comp_name': 'none', 'original_shape': original_shape}
    
    def _record_performance(self, comp_type, elapsed_time, tensor_size, success=True):
       """记录压缩性能历史"""
       
       self.performance_history[comp_type].append({
        'time': elapsed_time,
        'size': tensor_size,
        'success': success,
        'timestamp': time.time()
       })
    
    # 保持最近100条记录
       if len(self.performance_history[comp_type]) > 100:
            self.performance_history[comp_type] = self.performance_history[comp_type][-100:]
    def _get_performance_score(self, comp_type, tensor_size):
        """获取算法性能评分（越低越好）"""
        history = self.performance_history.get(comp_type, [])
        if not history:
           return 1.0  # 无历史数据，返回默认评分
        
        # 计算平均时间和成功率
        successful_runs = [h for h in history if h['success']]
        if not successful_runs:
           return float('inf')  # 从未成功，避免选择
        
    # 计算平均时间（考虑尺寸缩放）
        avg_time = np.mean([h['time'] for h in successful_runs])
        avg_size = np.mean([h['size'] for h in successful_runs])
    
    # 尺寸缩放因子（预测在当前尺寸下的时间）
        size_factor = tensor_size / avg_size if avg_size > 0 else 1.0
        predicted_time = avg_time * size_factor
    
    # 添加超时惩罚
        if predicted_time > self.timeout_threshold:
           return predicted_time * 2  # 超时的高惩罚
        
        return predicted_time
    def decompress(self, tensor: torch.Tensor, ctx: Dict) -> torch.Tensor:
        """
        执行实际的解压缩
        """
        comp_name = ctx.get('comp_name', 'none')
        original_shape = ctx.get('original_shape')
        compressor = self.compressors.get(comp_name)
        
        if compressor is None:
            # 尝试基础类型
            base_name = comp_name.split('_')[0] if '_' in comp_name else comp_name
            compressor = self.compressors.get(base_name, NoneCompressor())
        
        try:
            decompressed = compressor.decompress(tensor, ctx)
            
            # 强制形状恢复
            if original_shape is not None and decompressed.shape != original_shape:
                try:
                    decompressed = decompressed.reshape(original_shape)
                    print(f"[形状恢复] {decompressed.shape} → {original_shape}")
                except Exception as e:
                    print(f"警告：形状恢复失败 {decompressed.shape} → {original_shape} - {e}")
                    # 尝试其他恢复方法
                    try:
                        if decompressed.numel() >= np.prod(original_shape):
                            decompressed = decompressed[:np.prod(original_shape)].reshape(original_shape)
                        else:
                            # 填充零
                            new_tensor = torch.zeros(original_shape, device=decompressed.device, dtype=decompressed.dtype)
                            flat_decompressed = decompressed.flatten()
                            min_elements = min(flat_decompressed.numel(), new_tensor.numel())
                            new_tensor.view(-1)[:min_elements] = flat_decompressed[:min_elements]
                            decompressed = new_tensor
                    except Exception as e2:
                        print(f"严重错误：无法恢复形状 - {e2}")
            
            return decompressed
            
        except Exception as e:
            print(f"警告：解压缩失败 {comp_name} - {e}")
            # 返回原始tensor，尝试恢复形状
            if original_shape is not None and tensor.shape != original_shape:
                try:
                    return tensor.reshape(original_shape)
                except:
                    return tensor
            return tensor
    
    def update(self, reward: float):
        """
        更新LinUCB模型
        
        【创新点1 - 修改日期: 2025-12-02】使用自适应折扣率
        【创新点2 - 修改日期: 2025-12-02】更新方差估计
        """
        if self.last_action_idx is None or self.last_context is None:
            return
        
        a_idx = self.last_action_idx
        x = self.last_context
        
        # 【创新点1 - 修改日期: 2025-12-02】记录奖励历史用于变化检测
        if self.use_adaptive_discount:
            self.reward_history.append(reward)
            if len(self.reward_history) > 2 * self.change_detection_window:
                self.reward_history.pop(0)  # 保持窗口大小
        
        # 【创新点1 - 修改日期: 2025-12-02】使用自适应折扣率
        gamma = self._get_adaptive_gamma()
        
        # 应用自适应折扣因子
        for i in range(len(self.A)):
            self.A[i] = self.A[i] * gamma
            self.b[i] = self.b[i] * gamma
        
        # 更新选择的动作
        self.A[a_idx] += torch.outer(x, x)
        self.b[a_idx] += x * float(reward)
        
        # 【创新点2 - 修改日期: 2025-12-02】更新方差估计（异方差UCB）
        if self.use_heteroscedastic:
            theta = self.theta_estimates[a_idx]
            predicted_reward = (theta @ x).item()
            self._update_variance_estimate(a_idx, reward, predicted_reward)


# ========== 3. 完整集成系统（使用您的压缩算法）==========
# ========== 3. 增强的完整集成系统 ==========
class CustomIntegratedINFERCompressionSystem:
    """
    增强的集成系统，解决所有 identified issues
    """
    
    def __init__(self,
                 num_classes: int = 10,
                 d: int = 1000000,
                 infer_alpha: float = 0.5,
                 compress_alpha: float = 0.5,
                 device: torch.device = torch.device('cpu'),
                 enable_hardware_monitoring: bool = True,
                 exploration_strategy: str = "adaptive_epsilon",
                 hw_benchmark_interval: int = 50,
                 hw_benchmark_budget_s: float = 0.5,
                 hw_benchmark_iters: int = 5):
        
        self.device = device
        self.d = d
        self.hw_benchmark_interval = max(1, int(hw_benchmark_interval))
        self.hw_benchmark_budget_s = float(hw_benchmark_budget_s)
        self.hw_benchmark_iters = int(hw_benchmark_iters)
        
        # 1. 初始化上下文（支持硬件感知）
        self.context = self._initialize_context(num_classes, device, enable_hardware_monitoring)
        
        # 2. 初始化INFER流程
        self.infer_pipeline = INFERPipeline(
            architecture='resnet18',
            feature_dim=512,
            num_classes=num_classes,
            K=5,
            device=device
        )
        
        # 3. 创建INFER优化器
        self.infer_optimizer = CompressionAwareINFEROptimizer(
            infer_pipeline=self.infer_pipeline,
            integrated_context=self.context,
            alpha=infer_alpha
        )
        
        # 4. 初始化增强的压缩算法
        print(f"[系统] 创建压缩算法，参数维度d={d}...")
        self.compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
        print(f"[系统] 可用压缩算法: {len(self.compressors)} 种配置")
        
        # 5. 创建增强的压缩选择器
        self.compression_selector = EnhancedINFERAwareCompressionSelector(
            compressors=self.compressors,
            integrated_context=self.context,
            alpha=compress_alpha,
            exploration_strategy=exploration_strategy,
            device=device  # 🔥 传递设备信息，用于过滤慢速压缩器
        )
        
        # 6. 增强的性能追踪
        self.history = {
            'infer_actions': [],
            'compress_actions': [],
            'compress_algorithms': [],
            'joint_rewards': [],
            'compression_ratios': [],
            'accuracy_losses': [],
            'hardware_utilization': [],
            'exploration_rates': []
        }
        
        self.batch_count = 0
    
    def _initialize_context(self, num_classes, device, enable_hardware_monitoring):
        """初始化上下文，支持硬件感知"""
        if _tensor_core_import_success and enable_hardware_monitoring:
            try:
                hardware_monitor = None
                if enable_hardware_monitoring:
                    try:
                        if device.type == 'cuda':
                            device_index = device.index if device.index is not None else 0
                            monitor_device = torch.device('cuda', device_index)
                            hardware_monitor = TensorCoreMonitor(
                                monitor_device,
                                benchmark_budget_s=self.hw_benchmark_budget_s,
                                benchmark_iters=self.hw_benchmark_iters,
                            )
                        else:
                            hardware_monitor = TensorCoreMonitor(
                                torch.device('cuda', 0),
                                benchmark_budget_s=self.hw_benchmark_budget_s,
                                benchmark_iters=self.hw_benchmark_iters,
                            )
                    except Exception as e:
                        print(f"警告：TensorCoreMonitor初始化失败：{e}")
                        hardware_monitor = None
                
                context = HardwareAwareIntegratedContext(
                    num_classes=num_classes,
                    device=device,
                    hardware_monitor=hardware_monitor
                )
                print("成功初始化硬件感知上下文")
                return context
            except Exception as e:
                print(f"警告：无法初始化硬件感知上下文，回退到基本上下文: {e}")
                return IntegratedContext(num_classes=num_classes, device=device)
        else:
            print("提示：TensorCoreMonitor 不可用，使用基本上下文")
            return IntegratedContext(num_classes=num_classes, device=device)
    
    def process_batch(self,
                      original_data: torch.Tensor,
                      original_labels: torch.Tensor) -> Dict:
        """
        增强的端到端处理
        """
        self.batch_count += 1
        print(f"\n{'='*70}")
        print(f"批次 {self.batch_count} 端到端处理")
        print('='*70)

        # Step 1: 刷新硬件状态
        print("刷新硬件状态...")
        self._refresh_hardware_state()
        
        # Step 2: INFER 优化层决策
        print("执行INFER层决策...")
        infer_result = self._process_infer_layer(original_data, original_labels)
        infer_action_idx = infer_result['action_idx']
        infer_params = infer_result['params']
        synthetic_features = infer_result['features']
        synthetic_info = infer_result['info']
        
        # Step 3: 确定处理数据
        print("执行压缩层处理...")
        processed_data = synthetic_features if synthetic_features is not None else original_data
        
        # Step 4: 压缩算法选择和执行
        
        compress_result = self._process_compression_layer(processed_data)
        compress_action_idx = compress_result['action_idx']
        compress_params = compress_result['params']
        compressed_data = compress_result['compressed_data']
        compress_ctx = compress_result['context']
        compression_ratio = compress_result['compression_ratio']
        accuracy_loss = compress_result['accuracy_loss']
        
        # Step 5: 性能评估和奖励计算
        performance_info = self._evaluate_performance(processed_data, compressed_data, compress_ctx)
        joint_reward = self._compute_enhanced_reward(synthetic_info, performance_info)
        
        # Step 6: 算法更新
        self._update_algorithms(joint_reward)
        
        # Step 7: 记录历史
        self._record_history(infer_action_idx, compress_action_idx, compress_params, 
                           joint_reward, compression_ratio, accuracy_loss)
        
        
        # Step 8: 返回结果
        result = self._compile_results(infer_action_idx, infer_params, compress_action_idx,
                                       compress_params, synthetic_info, compressed_data, 
                                       compress_ctx, performance_info, joint_reward)
        # 在这里添加处理完成的提示
        print(f"批次 {self.batch_count} 处理完成")
        
        return result
    
    
    def _refresh_hardware_state(self):
        """刷新硬件状态"""
        if hasattr(self.context, 'refresh_hardware_state'):
            try:
                self.context.refresh_hardware_state()
                tc_util = getattr(self.context, 'tensor_core_utilization', 0.0)
                mem_util = getattr(self.context, 'memory_utilization', 0.0)
                supports_fp16 = getattr(self.context, 'supports_fp16', False)
                supports_int8 = getattr(self.context, 'supports_int8', False)
                print(f"[硬件状态] TC利用率={tc_util:.2f}, 显存利用率={mem_util:.2f}, "
                      f"支持精度={['FP16' if supports_fp16 else '', 'INT8' if supports_int8 else '']}")
            except Exception as e:
                print(f"[警告] 刷新硬件状态失败: {e}")
    
    def _process_infer_layer(self, original_data, original_labels):
        """处理INFER层"""
        infer_action_idx = 0
        infer_params = {'K': 5, 'ufc_arch': 'resnet18'}
        synthetic_features = None
        synthetic_info = {'K': 5, 'D': 512, 'sigma': 0.5, 'diversity': 0.5}

        if self.infer_optimizer:
            try:
                # 获取INFER决策
                infer_action_idx, infer_params = self.infer_optimizer.select_action()
                print(f"[INFER决策] 动作{infer_action_idx}: K={infer_params.get('K', 5)}, "
                      f"架构={infer_params.get('ufc_arch', 'unknown')}")
                
                # 更新INFER pipeline参数
                if hasattr(self.infer_pipeline, 'update_parameters'):
                    self.infer_pipeline.update_parameters(infer_params)
                
                # 生成合成数据
                synthetic_features, synthetic_info = self.infer_optimizer.generate_synthetic_data(
                    original_data, original_labels
                )
                
                # 更新上下文
                if hasattr(self.context, 'update_from_infer'):
                    try:
                        self.context.update_from_infer(synthetic_info)
                        print(f"[INFER] 上下文更新成功")
                    except Exception as e:
                        print(f"[错误] 更新INFER上下文失败: {e}")
                        # 手动设置关键属性
                        self.context.infer_sigma = synthetic_info.get('sigma', 0.5)
                        self.context.feature_sparsity = 0.3
                        self.context.infer_diversity = synthetic_info.get('diversity', 0.5)
            except Exception as e:
                print(f"[错误] INFER处理失败: {e}")
                # 兜底逻辑
                synthetic_features = original_data.view(original_data.shape[0], -1)
                synthetic_info['D'] = synthetic_features.shape[1]
        else:
            synthetic_features = original_data.view(original_data.shape[0], -1)
            synthetic_info['D'] = synthetic_features.shape[1]
            print("[INFER] 未使用INFER优化器，使用原始数据作为特征")
        
        return {
            'action_idx': infer_action_idx,
            'params': infer_params,
            'features': synthetic_features,
            'info': synthetic_info
        }
    
    def _process_compression_layer(self, processed_data):
        """处理压缩层"""
        # 设置当前参数大小到上下文
        self.context.current_param_size = processed_data.numel()
        compress_action_idx = 0
        compress_params = {'type': 'none'}
        
        try:
            compress_action_idx, compress_params = self.compression_selector.select_action()
            print(f"[参数信息] 当前处理参数大小: {processed_data.numel():,} 元素")
        except Exception as e:
            print(f"[错误] 压缩算法选择失败: {e}")
        
        # 执行压缩
        compression_ratio = 1.0
        accuracy_loss = 0.0
        compressed_data = processed_data
        compress_ctx = {'comp_name': 'none', 'original_shape': processed_data.shape}
        
        try:
            if compress_params.get('type') != 'none':
                compressed_data, compress_ctx = self.compression_selector.compress(
                    processed_data, compress_params
                )
                
                # 计算真实压缩比
                original_size = processed_data.numel() * processed_data.element_size()
                compressed_size = compressed_data.numel() * compressed_data.element_size()
                compression_ratio = compressed_size / original_size if original_size > 0 else 1.0
                
                # 计算精度损失
                try:
                    decompressed = self.compression_selector.decompress(compressed_data, compress_ctx)
                    if decompressed.shape != processed_data.shape:
                        decompressed = decompressed.view(processed_data.shape)
                    
                    accuracy_loss = torch.nn.functional.mse_loss(
                        processed_data.float(), 
                        decompressed.float()
                    ).item()
                except Exception as e:
                    print(f"[警告] 精度损失计算失败: {e}")
                    accuracy_loss = 0.01
                
                print(f"[压缩执行] 压缩比: {compression_ratio:.4f}, 精度损失: {accuracy_loss:.6f}")
        except Exception as e:
            print(f"[错误] 压缩执行失败: {e}")
        
        return {
            'action_idx': compress_action_idx,
            'params': compress_params,
            'compressed_data': compressed_data,
            'context': compress_ctx,
            'compression_ratio': compression_ratio,
            'accuracy_loss': accuracy_loss
        }
    
    def _evaluate_performance(self, original, compressed, ctx):
        """评估性能"""
        import torch.nn.functional as F
        
        # 硬件性能基准
        fps_info = {'fps': 30.0, 'latency_ms': 33.3, 'utilization': 0.5}
        # 降频调用硬件基准：按可配置的间隔评估一次，避免阻塞
        if (hasattr(self.context, 'hardware_monitor') and 
            self.context.hardware_monitor is not None and 
            self.batch_count % self.hw_benchmark_interval == 0):
            try:
                fps_info = self.context.hardware_monitor.benchmark_compression_throughput(
                    compressed, 
                    dtype=getattr(torch, ctx.get('dtype', 'float32'), torch.float32),
                    sparsity=ctx.get('sparsity', 0.0)
                )
            except Exception as e:
                print(f"[警告] 硬件基准测试失败: {e}")
        
        # 解压缩验证
        try:
            decompressed = self.compression_selector.decompress(compressed, ctx)
            if decompressed.shape != original.shape:
                decompressed = decompressed.view(original.shape)
            
            mse = F.mse_loss(original.float(), decompressed.float()).item()
            psnr = 20 * torch.log10(original.abs().max() / torch.sqrt(torch.tensor(mse))) if mse > 0 else 60
        except Exception as e:
            print(f"[警告] 解压缩验证失败: {e}")
            mse = 0.0
            psnr = 60.0
        
        return {
            'fps': fps_info['fps'],
            'latency_ms': fps_info['latency_ms'],
            'utilization': fps_info['utilization'],
            'mse': mse,
            'psnr': psnr.item() if isinstance(psnr, torch.Tensor) else psnr
        }
    
    def _compute_enhanced_reward(self, synthetic_info, performance_info):
        """计算增强的奖励函数"""
        try:
            # 1. INFER质量得分（更积极的权重）
            infer_quality = (
                0.25 * min(synthetic_info.get('K', 5) / 10.0, 1.0) +
                0.25 * min(synthetic_info.get('D', 512) / 1024.0, 1.0) +
                0.25 * (1.0 - min(synthetic_info.get('sigma', 0.5), 1.0)) +
                0.25 * synthetic_info.get('diversity', 0.5)
            )
            
            # 2. 压缩效果得分（鼓励更高压缩比）
            compression_ratio = performance_info.get('compression_ratio', 1.0)
            accuracy_loss = performance_info.get('mse', 0.0)
            
            # 压缩比奖励：鼓励更高压缩，但避免极端值
            cr_reward = 0.0
            if compression_ratio < 0.9:  # 只有真正压缩了才给奖励
                # 使用对数尺度奖励高压缩比
                cr_reward = min(1.0, 0.8 * (1.0 - np.log10(compression_ratio + 1e-8) / 10))
            
            # 精度损失惩罚（更宽松）
            accuracy_penalty = min(1.0, accuracy_loss * 5)  # 原来的是 *10
            
            compress_quality = 0.7 * cr_reward + 0.3 * (1.0 - accuracy_penalty)
            
            # 3. 硬件效率得分
            hw_quality = 0.5  # 默认值
            if hasattr(self.context, 'tensor_core_utilization'):
                tc_util = getattr(self.context, 'tensor_core_utilization', 0.0)
                mem_util = getattr(self.context, 'memory_utilization', 0.0)
                hw_utilization = 0.6 * min(tc_util, 1.0) + 0.4 * min(mem_util, 1.0)
                hw_quality = hw_utilization
            
            # 4. 性能得分（FPS和延迟）
            fps = performance_info.get('fps', 30.0)
            latency = performance_info.get('latency_ms', 33.3)
            performance_quality = (
                0.6 * min(fps / 60.0, 1.0) +  # 目标60FPS
                0.4 * max(0, 1.0 - latency / 100.0)  # 目标100ms以内
            )
            
            # 综合奖励（更积极的权重分配）
            total_reward = (
                0.3 * infer_quality +      # INFER质量
                0.4 * compress_quality +   # 压缩效果（更高权重）
                0.15 * hw_quality +        # 硬件效率
                0.15 * performance_quality # 性能指标
            )
            
            reward = max(0.0, min(total_reward, 1.0))
            print(f"[奖励计算] 总奖励: {reward:.3f} (INFER: {infer_quality:.3f}, "
                  f"压缩: {compress_quality:.3f}, 硬件: {hw_quality:.3f}, 性能: {performance_quality:.3f})")
            
            return reward
            
        except Exception as e:
            print(f"[警告] 奖励计算出错: {e}")
            return 0.6  # 更积极的默认奖励
    
    def _update_algorithms(self, reward):
        """更新算法"""
        try:
            if self.infer_optimizer:
                self.infer_optimizer.update(reward)
            self.compression_selector.update(reward)
            print("[算法更新] INFER和压缩选择器已更新")
        except Exception as e:
            print(f"[警告] 算法更新失败: {e}")
    
    def _record_history(self, infer_action_idx, compress_action_idx, compress_params, 
                       joint_reward, compression_ratio, accuracy_loss):
        """记录历史数据"""
        self.history['infer_actions'].append(infer_action_idx)
        self.history['compress_actions'].append(compress_action_idx)
        self.history['compress_algorithms'].append(compress_params.get('type', 'none'))
        self.history['joint_rewards'].append(joint_reward)
        self.history['compression_ratios'].append(compression_ratio)
        self.history['accuracy_losses'].append(accuracy_loss)
        self.history['exploration_rates'].append(getattr(self.compression_selector, 'epsilon', 0.1))
        
        # 记录硬件状态
        if hasattr(self, 'context'):
            hw_state = {
                'tensor_core': getattr(self.context, 'tensor_core_utilization', 0.0),
                'memory': getattr(self.context, 'memory_utilization', 0.0)
            }
            self.history['hardware_utilization'].append(hw_state)
    
    def _compile_results(self, infer_action_idx, infer_params, compress_action_idx,
                        compress_params, synthetic_info, compressed_data, compress_ctx,
                        performance_info, joint_reward):
        """编译结果字典"""
        return {
            'infer_action_idx': infer_action_idx,
            'infer_params': infer_params,
            'compress_action_idx': compress_action_idx,
            'compress_params': compress_params,
            'synthetic_info': synthetic_info,
            'compressed_data': compressed_data,
            'compress_context': compress_ctx,
            'hardware_state': {
                'tensor_core_utilization': getattr(self.context, 'tensor_core_utilization', 0.0),
                'memory_utilization': getattr(self.context, 'memory_utilization', 0.0)
            },
            'performance': {
                'compression_ratio': performance_info.get('compression_ratio', 1.0),
                'accuracy_loss': performance_info.get('mse', 0.0),
                'psnr': performance_info.get('psnr', 60.0),
                'fps': performance_info.get('fps', 30.0),
                'latency_ms': performance_info.get('latency_ms', 33.3),
                'joint_reward': joint_reward
            }
        }


# ========== 4. 使用示例 ==========
if __name__ == "__main__":
    # 初始化增强的集成系统
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 指定典型的参数维度
    typical_param_size = 64 * 3 * 7 * 7  # 9408
    
    system = CustomIntegratedINFERCompressionSystem(
        num_classes=10,
        d=typical_param_size,
        infer_alpha=0.5,
        compress_alpha=0.5,
        device=device,
        exploration_strategy="adaptive_epsilon"
    )
    
    # 模拟训练循环
    for batch_idx in range(5):  # 增加批次以观察探索效果
        print(f"\n\n{'#'*70}")
        print(f"批次 {batch_idx + 1}")
        print('#'*70)
        
        # 模拟数据
        batch_size = 32
        original_data = torch.randn(batch_size, 3, 32, 32, device=device)
        original_labels = torch.randint(0, 10, (batch_size,), device=device)
        
        # 端到端处理
        result = system.process_batch(original_data, original_labels)
        
        # 显示结果
        print(f"\n[总结]")
        print(f"  使用算法: {result['compress_params']['type']}")
        print(f"  压缩比: {result['performance']['compression_ratio']:.4f}")
        print(f"  精度损失: {result['performance']['accuracy_loss']:.6f}")
        print(f"  奖励: {result['performance']['joint_reward']:.3f}")
    
    # 打印详细统计
    print(f"\n\n{'='*70}")
    print("训练完成！详细统计:")
    print('='*70)
    
    from collections import Counter
    algo_counts = Counter(system.history['compress_algorithms'])
    print("\n算法使用统计:")
    for algo, count in algo_counts.most_common():
        usage_percent = count / len(system.history['compress_algorithms']) * 100
        print(f"  {algo}: {count}次 ({usage_percent:.1f}%)")
    
    print(f"\n性能统计:")
    print(f"  平均联合奖励: {np.mean(system.history['joint_rewards']):.3f}")
    print(f"  平均压缩比: {np.mean(system.history['compression_ratios']):.4f}")
    print(f"  平均精度损失: {np.mean(system.history['accuracy_losses']):.6f}")
    print(f"  最终探索率: {system.history['exploration_rates'][-1]:.3f}")
    
    # 显示探索过程
    print(f"\n探索统计:")
    unique_algos = len(set(system.history['compress_algorithms']))
    total_algos = len(system.compressors)
    print(f"  尝试过的算法: {unique_algos}/{total_algos}")
    print(f"  探索率变化: {system.history['exploration_rates'][0]:.3f} → {system.history['exploration_rates'][-1]:.3f}")