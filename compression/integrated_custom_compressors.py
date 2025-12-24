"""
将您的自定义压缩算法集成到INFER+DualLinUCB系统
核心：保留所有现有压缩算法，通过映射表连接到集成系统
完整修复版：解决设备不匹配、NoneType崩溃及硬件监控问题
"""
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


# ========== 导入您的压缩算法 ==========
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
    class NoneCompressor:
        def compress(self, tensor, name=None, info=None):
            return tensor, {'comp_name': 'none', 'original_dtype': str(tensor.dtype), 'original_shape': tensor.shape}
        def decompress(self, tensor, ctx):
            return tensor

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
        compressors = {}
        
        # 1. None压缩（无压缩）
        compressors['none'] = NoneCompressor()
        
        # 2. FP16压缩
        compressors['fp16'] = FP16Compressor()
        
        # 3. TopK压缩
        try:
            compressors['topk'] = TopKCompressor({
                'kp': 0.01, 'd': d, 'ef': True, 'use_bps_server': False
            })
        except Exception as e: print(f"警告：TopK初始化失败 - {e}")
    
        # 4. DGC压缩
        try:
            compressors['dgc'] = DGCCompressor({
                'kp': 0.001, 'd': d, 'momentum': 0.9, 'use_bps_server': False
            })
        except Exception as e: print(f"警告：DGC初始化失败 - {e}")
    
        # 5. Terngrad压缩
        try:
            compressors['terngrad'] = TerngradCompressor({
                'd': d, 'ef': True, 'use_bps_server': False
            })
        except Exception as e: print(f"警告：Terngrad初始化失败 - {e}")
    
        # 6. BHT压缩
        try:
            compressors['bht'] = BHTQuantizer({
                'd': d, 'device': device, 'seed': 42, 'ef': True,
                'quantization_levels': 256, 'window_size': 100
            })
            print(f"[工厂] ✅ BHT压缩器初始化成功")
        except Exception as e: 
            print(f"⚠️  警告：BHT初始化失败 - {e}")
            import traceback
            traceback.print_exc()
    
        # 7. 增强版BHT压缩
        try:
            compressors['enhanced_bht'] = EnhancedBHTCompressor({
                'd': d, 'device': device, 'seed': 42, 'ef': True,
                'quantization_levels': 256, 'sparsity': 0.9, 'use_int8': False, 'window_size': 100
            })
            print(f"[工厂] ✅ EnhancedBHT压缩器初始化成功")
        except Exception as e: 
            print(f"⚠️  警告：EnhancedBHT初始化失败 - {e}")
            import traceback
            traceback.print_exc()
    
        # 8. NewINCA压缩
        try:
            compressors['newinca'] = NewINCACompressor({
                'd': d, 'device': device, 'seed': 42, 'ef': True,
                'table_dir': None, 'quantization_levels': 8
            })
        except Exception as e: print(f"警告：NewINCA初始化失败 - {e}")
    
        print(f"[工厂] 成功创建 {len(compressors)} 种压缩算法配置")
        print(f"[工厂] 可用压缩算法: {list(compressors.keys())}")
        # 🔥 检查BHT是否成功初始化
        if 'bht' in compressors:
            print(f"[工厂] ✅ BHT压缩器初始化成功")
        else:
            print(f"[工厂] ⚠️  BHT压缩器初始化失败，未在可用列表中")
        if 'enhanced_bht' in compressors:
            print(f"[工厂] ✅ EnhancedBHT压缩器初始化成功")
        else:
            print(f"[工厂] ⚠️  EnhancedBHT压缩器初始化失败，未在可用列表中")
        return compressors
    
    @staticmethod
    def create_compressors(compressor_type: str, d: int, device: torch.device, context=None) -> object:
        """根据类型和上下文动态创建压缩器"""
        # 🔥 修复：增加 None 值检查
        feature_sparsity = getattr(context, 'feature_sparsity', 0.1) or 0.1
        infer_sigma = getattr(context, 'infer_sigma', 0.1) or 0.1
    
        try:
            if compressor_type == 'topk':
                if feature_sparsity > 0.5: kp = 0.001
                elif feature_sparsity > 0.3: kp = 0.005
                else: kp = 0.01
                return TopKCompressor({'kp': kp, 'd': d, 'ef': True, 'use_bps_server': False})
            
            elif compressor_type == 'dgc':
                if feature_sparsity > 0.5: kp = 0.0005
                elif feature_sparsity > 0.3: kp = 0.001
                else: kp = 0.002
                
                momentum = 0.95 if infer_sigma > 0.5 else (0.8 if infer_sigma < 0.2 else 0.9)
                return DGCCompressor({'kp': kp, 'd': d, 'momentum': momentum, 'use_bps_server': False})
            
            elif compressor_type == 'terngrad':
                return TerngradCompressor({'d': d, 'ef': (infer_sigma <= 0.5), 'use_bps_server': False})
            
            elif compressor_type == 'bht':
                q_levels = 128 if feature_sparsity > 0.4 else (512 if feature_sparsity < 0.1 else 256)
                return BHTQuantizer({'d': d, 'device': device, 'seed': 42, 'ef': True, 'quantization_levels': q_levels, 'window_size': 100})
            
            elif compressor_type == 'enhanced_bht':
                sparsity = 0.95 if feature_sparsity > 0.5 else (0.8 if feature_sparsity < 0.2 else 0.9)
                q_levels = 128 if infer_sigma > 0.4 else 256
                return EnhancedBHTCompressor({'d': d, 'device': device, 'seed': 42, 'ef': True, 'quantization_levels': q_levels, 'sparsity': sparsity, 'use_int8': False, 'window_size': 100})
            
            elif compressor_type == 'newinca':
                q_levels = 4 if infer_sigma > 0.5 else (16 if infer_sigma < 0.2 else 8)
                return NewINCACompressor({'d': d, 'device': device, 'seed': 42, 'ef': True, 'table_dir': None, 'quantization_levels': q_levels})
            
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
                 compressors: Dict,
                 integrated_context,
                 alpha: float = 0.5,
                 discount_gamma: float = 0.98,
                 exploration_strategy: str = "adaptive_epsilon",
                 device: torch.device = None):
        
        self.compressors = compressors
        self.compressor_names = list(compressors.keys())
        self.context = integrated_context
        self.alpha = alpha
        self.discount_gamma = discount_gamma
        self.exploration_strategy = exploration_strategy
        
        # 🔥 获取设备信息，用于过滤慢速压缩器
        if device is None:
            self.device = getattr(integrated_context, 'device', torch.device('cpu'))
        else:
            self.device = device
        
        # 增强的探索参数
        self.epsilon = 0.2  # 🔥 增加初始探索概率，确保BHT有机会被选择
        self.epsilon_decay = 0.995  # 🔥 减慢探索衰减速度
        self.epsilon_min = 0.05  # 🔥 提高最小探索概率
        self.visit_counts = defaultdict(int)
        self.total_steps = 0
        
        # 定义动作空间
        self.actions = self._build_action_space()
        
        # 添加性能历史记录
        self.performance_history = defaultdict(list)
        self.timeout_threshold = 3.0
        self.performance_weight = 0.3
        
        # LinUCB状态 - 🔥 修复：使用实际特征维度
        try:
            # 先尝试获取增强特征维度（实际使用的）
            test_features = self._get_enhanced_context_features()
            dim = test_features.numel()
        except:
            # 如果失败，尝试从上下文获取
            try:
                dim = self.context.to_compression_feature_vector().numel()
            except:
                dim = 6  # 默认维度
            
        # 🔥 确保 LinUCB 计算在 CPU 上进行以避免小矩阵同步开销
        self.A = [torch.eye(dim, device=torch.device('cpu')) for _ in self.actions]
        self.b = [torch.zeros(dim, device=torch.device('cpu')) for _ in self.actions]
        
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
        
        print(f"[选择器] 初始化完成，动作空间: {len(self.actions)} 种配置")
        print(f"[选择器] 动作列表: {[action['type'] for action in self.actions]}")
        # 🔥 检查BHT是否在动作空间中
        bht_actions = [action for action in self.actions if 'bht' in action['type']]
        if bht_actions:
            print(f"[选择器] ✅ BHT系列在动作空间中: {[a['type'] for a in bht_actions]}")
            # 🔥 强制给BHT一个高的初始UCB值，确保它会被探索
            for i, action in enumerate(self.actions):
                if 'bht' in action['type']:
                    # 给BHT的b向量一个初始值，让它的mean不为0
                    self.b[i] = torch.ones(self.b[i].shape, device=self.b[i].device) * 0.5
                    print(f"[选择器] 🔥 给 {action['type']} 设置初始奖励值")
        else:
            print(f"[选择器] ⚠️  BHT系列不在动作空间中！")
            print(f"[选择器] 可用压缩器: {self.compressor_names}")
            print(f"[选择器] 设备类型: {self.device}, is_cpu={self.device.type == 'cpu'}")
        
    def _get_feature_dimension(self) -> int:
        return 6
    
    def _build_action_space(self) -> List[Dict]:
        """构建动作空间：为每个可用的压缩算法定义特性"""
        actions = []
        
        # 🔥 完整定义的压缩器属性字典，防止KeyError
        compressor_properties = {
            'none': {
                'compression_ratio': 1.0, 'accuracy_preservation': 1.0, 'computational_cost': 1.0,
                'good_for_high_variance': True, 'good_for_sparse': True, 'good_for_dense': True, 'hardware_friendly': True
            },
            'fp16': {
                'compression_ratio': 0.5, 'accuracy_preservation': 0.95, 'computational_cost': 0.8,
                'good_for_high_variance': True, 'good_for_sparse': False, 'good_for_dense': True, 'hardware_friendly': True
            },
            'topk': {
                'compression_ratio': 0.01, 'accuracy_preservation': 0.92, 'computational_cost': 0.7,
                'good_for_high_variance': True, 'good_for_sparse': True, 'good_for_dense': True, 'hardware_friendly': True
            },
            'dgc': {
                'compression_ratio': 0.001, 'accuracy_preservation': 0.88, 'computational_cost': 0.6,
                'good_for_high_variance': False, 'good_for_sparse': True, 'good_for_dense': False, 'hardware_friendly': True
            },
            'terngrad': {
                'compression_ratio': 0.25, 'accuracy_preservation': 0.9, 'computational_cost': 0.7,
                'good_for_high_variance': False, 'good_for_sparse': False, 'good_for_dense': True, 'hardware_friendly': True
            },
            'bht': {
                'compression_ratio': 0.125, 'accuracy_preservation': 0.92, 'computational_cost': 0.6,  # 🔥 降低计算成本（GPU上更快）
                'good_for_high_variance': True, 'good_for_sparse': False, 'good_for_dense': True, 'hardware_friendly': True
            },
            'enhanced_bht': {
                'compression_ratio': 0.125, 'accuracy_preservation': 0.88, 'computational_cost': 0.6,
                'good_for_high_variance': True, 'good_for_sparse': True, 'good_for_dense': True, 'hardware_friendly': True
            },
            'newinca': {
                'compression_ratio': 0.0625, 'accuracy_preservation': 0.87, 'computational_cost': 0.5,
                'good_for_high_variance': True, 'good_for_sparse': False, 'good_for_dense': True, 'hardware_friendly': True
            }
        }
        
        # 🔥 修复：只在CPU模式下过滤，GPU模式下保留BHT以充分利用Tensor Cores
        slow_compressors_cpu = {'enhanced_bht', 'bht', 'newinca'}
        is_cpu = self.device.type == 'cpu'
        print(f"[选择器] 设备类型: {self.device}, is_cpu={is_cpu}")
        if is_cpu:
            print(f"[选择器] CPU模式：将过滤慢速压缩器 {slow_compressors_cpu}")
        else:
            print(f"[选择器] GPU模式：保留BHT系列压缩器以利用Tensor Cores加速")
        
        print(f"[选择器] 压缩器名称列表: {self.compressor_names}")
        for comp_name in self.compressor_names:
            if is_cpu and comp_name in slow_compressors_cpu:
                print(f"  → 跳过 {comp_name}（CPU模式下过慢）")
                continue
                
            base_name = comp_name.split('_')[0] if '_' in comp_name else comp_name
            props = compressor_properties.get(comp_name, compressor_properties.get(base_name, {
                'compression_ratio': 0.5, 'accuracy_preservation': 0.8, 'computational_cost': 0.7,
                'good_for_high_variance': False, 'good_for_sparse': False, 'good_for_dense': True, 'hardware_friendly': True
            }))
            
            actions.append({'type': comp_name, 'base_type': comp_name, **props})
        
        return actions
    
    def _get_enhanced_context_features(self) -> torch.Tensor:
        """获取增强的上下文特征"""
        # 🔥 修复: 增加默认值保护，防止 None 参与数学运算
        infer_sigma = getattr(self.context, 'infer_sigma', 0.1) or 0.1
        feature_sparsity = getattr(self.context, 'feature_sparsity', 0.1) or 0.1
        infer_diversity = getattr(self.context, 'infer_diversity', 0.5) or 0.5
        tensor_core_utilization = getattr(self.context, 'tensor_core_utilization', 0.0) or 0.0
        memory_utilization = getattr(self.context, 'memory_utilization', 0.0) or 0.0
        
        # 强制在CPU上创建特征向量
        enhanced_features = torch.tensor([
            infer_sigma,
            feature_sparsity,
            infer_diversity,
            tensor_core_utilization,
            memory_utilization,
            self.total_steps / 1000.0
        ], dtype=torch.float32, device=torch.device('cpu'))
        
        return enhanced_features
    
    def select_action(self) -> Tuple[int, Dict]:
        self.total_steps += 1
        x = self._get_enhanced_context_features()
        current_size = getattr(self.context, 'current_param_size', 10000)
        
        # 探索策略
        if self.exploration_strategy == "adaptive_epsilon":
            exploration_prob = self.epsilon
            # 🔥 修复：在探索阶段，增加BHT被选择的概率（特别是GPU模式下）
            is_cpu = self.device.type == 'cpu'
            if random.random() < exploration_prob:
                # 如果从未探索过BHT，优先选择BHT（GPU模式下）
                bht_action_indices = [i for i, action in enumerate(self.actions) 
                                     if action['type'] in ['bht', 'enhanced_bht'] 
                                     and self.visit_counts.get(i, 0) == 0]
                
                # 🔥 修复：在探索阶段，避免选择None（除非所有其他算法都探索过了）
                non_none_indices = [i for i in range(len(self.actions)) 
                                   if self.actions[i]['type'] != 'none']
                unvisited_non_none = [i for i in non_none_indices 
                                     if self.visit_counts.get(i, 0) == 0]
                
                if not is_cpu and bht_action_indices and random.random() < 0.5:
                    # 50%概率优先选择未探索的BHT
                    action_idx = random.choice(bht_action_indices)
                elif unvisited_non_none:
                    # 优先选择未探索的非None压缩器
                    action_idx = random.choice(unvisited_non_none)
                else:
                    # 如果都探索过了，随机选择（包括None）
                    action_idx = random.randint(0, len(self.actions) - 1)
                
                self.last_action_idx = action_idx
                self.last_context = x
                self.visit_counts[action_idx] += 1
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
                selected_action = self.actions[action_idx]
                print(f"[探索] 步骤{self.total_steps} ε={self.epsilon:.3f} → 选择 {selected_action['type']}")
                return action_idx, selected_action
        
        # 利用：LinUCB选择
        scores = []
        # 🔥 修复: 安全获取上下文信息
        is_cpu = self.device.type == 'cpu'  # 在利用阶段也定义is_cpu
        infer_sigma = getattr(self.context, 'infer_sigma', 0.1) or 0.1
        feature_sparsity = getattr(self.context, 'feature_sparsity', 0.1) or 0.1
        infer_diversity = getattr(self.context, 'infer_diversity', 0.5) or 0.5
        tc_util = getattr(self.context, 'tensor_core_utilization', 0.0) or 0.0
        mem_util = getattr(self.context, 'memory_utilization', 0.0) or 0.0
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            try:
                A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
                theta = A_inv @ b
                mean = (theta @ x).item()
                ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
                
                # 增强的INFER特征奖励
                infer_bonus = 0.0
                action = self.actions[i]
                
                if infer_sigma > 0.5 and action.get('good_for_high_variance', False):
                    infer_bonus += 0.8 * infer_sigma
                if feature_sparsity > 0.4 and action.get('good_for_sparse', False):
                    infer_bonus += 0.6 * feature_sparsity
                if infer_diversity > 0.6 and action.get('good_for_dense', False):
                    infer_bonus += 0.4 * infer_diversity
                if tc_util > 0.7 and action.get('hardware_friendly', False):
                    infer_bonus += 0.3
                
                # 性能调整（降低惩罚，特别是对BHT系列）
                performance_score = self._get_performance_score(action['type'], current_size)
                
                # 🔥 修复：对None压缩器进行惩罚（因为它没有压缩效果）
                if action['type'] == 'none':
                    # None没有压缩效果，应该被惩罚（除非是探索阶段）
                    compression_penalty = -0.3  # 惩罚没有压缩
                    perf_adjustment = -performance_score * 0.1  # None很快，性能惩罚很小
                else:
                    # 🔥 修复：降低BHT的性能惩罚，因为它在GPU上可以利用Tensor Cores
                    is_bht_family = action['type'] in ['bht', 'enhanced_bht']
                    if is_bht_family and not is_cpu:
                        # GPU模式下，BHT可以利用Tensor Cores，降低性能惩罚
                        perf_adjustment = -performance_score * 0.2 if performance_score <= 1.0 else -performance_score * 2.0
                        # 给BHT一个初始探索奖励（如果从未被选择过）
                        if self.visit_counts.get(i, 0) == 0:
                            perf_adjustment += 1.0  # 🔥 增加BHT的初始探索奖励
                    else:
                        perf_adjustment = -performance_score * 0.5 if performance_score <= 1.0 else -performance_score * 5.0
                    compression_penalty = 0.0
                
                scores.append(mean + ucb + infer_bonus + perf_adjustment + compression_penalty)
            except Exception as e:
                print(f"警告：动作{i}评分失败 - {e}")
                scores.append(0.0)
        
        # 🔥 添加调试信息：显示前3个得分最高的动作
        if self.total_steps % 10 == 0 or len(scores) <= 5:
            score_with_idx = [(score, i, self.actions[i]['type']) for i, score in enumerate(scores)]
            score_with_idx.sort(reverse=True)
            print(f"[调试] 前3个得分最高的动作:")
            for rank, (score, idx, comp_type) in enumerate(score_with_idx[:3], 1):
                visit_count = self.visit_counts.get(idx, 0)
                print(f"  {rank}. {comp_type}: score={score:.4f}, visits={visit_count}")
        
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
        self.visit_counts[action_idx] += 1
        
        selected_action = self.actions[action_idx]
        print(f"[利用] 步骤{self.total_steps} → {selected_action['type']} (σ={infer_sigma:.3f}, score={scores[action_idx]:.4f})")
        return action_idx, selected_action
    
    def compress(self, tensor: torch.Tensor, action_params: Dict) -> Tuple[torch.Tensor, Dict]:
        comp_type = action_params['type']
        original_shape = tensor.shape
        start_time = time.time()
        
        try:
            dynamic_compressors = ['topk', 'dgc', 'terngrad', 'bht', 'enhanced_bht', 'newinca']
            if any(comp_type.startswith(base) for base in dynamic_compressors):
                compressor = EnhancedCompressionAlgorithmFactory.create_compressors(
                    comp_type, tensor.numel(), tensor.device, self.context
                )
            else:
                compressor = self.compressors.get(comp_type, NoneCompressor())
                
            if compressor is None: compressor = NoneCompressor()
            
            info = {'max_norm': tensor.norm().item(), 'shape': original_shape, 'original_dtype': str(tensor.dtype)}
            compressed, ctx = compressor.compress(tensor, name='temp', info=info)
            
            ctx.setdefault('original_shape', original_shape)
            ctx.setdefault('comp_name', comp_type)
            
            elapsed_time = time.time() - start_time
            self._record_performance(comp_type, elapsed_time, tensor.numel())
            print(f"  {comp_type} 压缩完成 ({elapsed_time:.3f}s)")
            return compressed, ctx
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            print(f"警告：{comp_type} 压缩失败 - {e}")
            self._record_performance(comp_type, elapsed_time, tensor.numel(), success=False)
            return tensor, {'comp_name': 'none', 'original_shape': original_shape}
    
    def _record_performance(self, comp_type, elapsed_time, tensor_size, success=True):
        self.performance_history[comp_type].append({'time': elapsed_time, 'size': tensor_size, 'success': success})
        if len(self.performance_history[comp_type]) > 100:
            self.performance_history[comp_type].pop(0)
            
    def _get_performance_score(self, comp_type, tensor_size):
        history = self.performance_history.get(comp_type, [])
        successful = [h for h in history if h['success']]
        if not successful: return 1.0
        avg_time = np.mean([h['time'] for h in successful])
        avg_size = np.mean([h['size'] for h in successful])
        size_factor = tensor_size / avg_size if avg_size > 0 else 1.0
        predicted = avg_time * size_factor
        return predicted * 2 if predicted > self.timeout_threshold else predicted

    def decompress(self, tensor: torch.Tensor, ctx: Dict) -> torch.Tensor:
        comp_name = ctx.get('comp_name', 'none')
        original_shape = ctx.get('original_shape')
        compressor = self.compressors.get(comp_name) or self.compressors.get('none', NoneCompressor())
        
        try:
            decompressed = compressor.decompress(tensor, ctx)
            if original_shape is not None and decompressed.shape != original_shape:
                decompressed = decompressed.reshape(original_shape)
            return decompressed
        except Exception as e:
            print(f"警告：解压缩失败 {comp_name} - {e}")
            return tensor

    def update(self, reward: float):
        if self.last_action_idx is not None and self.last_context is not None:
            a, x = self.last_action_idx, self.last_context
            # 🔥 修复：确保维度匹配
            if x.numel() != self.A[a].shape[0]:
                print(f"⚠️  警告：特征维度不匹配 (x={x.numel()}, A={self.A[a].shape[0]})，重新获取特征")
                x = self._get_enhanced_context_features()
                self.last_context = x
            
            for i in range(len(self.A)):
                self.A[i] *= self.discount_gamma
                self.b[i] *= self.discount_gamma
            self.A[a] += torch.outer(x, x)
            self.b[a] += x * float(reward)


# ========== 3. 增强的完整集成系统 ==========
class CustomIntegratedINFERCompressionSystem:
    """增强的集成系统，解决所有 identified issues"""
    
    def __init__(self, num_classes=10, d=1000000, infer_alpha=0.5, compress_alpha=0.5,
                 device=torch.device('cpu'), enable_hardware_monitoring=True,
                 exploration_strategy="adaptive_epsilon", hw_benchmark_interval=50,
                 hw_benchmark_budget_s=0.5, hw_benchmark_iters=5):
        
        self.device = device
        self.d = d
        self.hw_benchmark_interval = hw_benchmark_interval
        self.hw_benchmark_budget_s = hw_benchmark_budget_s
        self.hw_benchmark_iters = hw_benchmark_iters
        
        # 1. 初始化上下文
        self.context = self._initialize_context(num_classes, device, enable_hardware_monitoring)
        
        # 2. 初始化INFER流程
        self.infer_pipeline = INFERPipeline(architecture='resnet18', feature_dim=512, num_classes=num_classes, K=5, device=device)
        
        # 3. 创建INFER优化器
        self.infer_optimizer = CompressionAwareINFEROptimizer(infer_pipeline=self.infer_pipeline, integrated_context=self.context, alpha=infer_alpha)
        
        # 4. 初始化压缩算法
        print(f"[系统] 创建压缩算法，参数维度d={d}...")
        self.compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
        
        # 5. 创建选择器
        self.compression_selector = EnhancedINFERAwareCompressionSelector(
            compressors=self.compressors, integrated_context=self.context,
            alpha=compress_alpha, exploration_strategy=exploration_strategy, device=device
        )
        
        # 6. 性能追踪
        self.history = defaultdict(list)
        self.batch_count = 0
    
    def _initialize_context(self, num_classes, device, enable_hardware_monitoring):
        if _tensor_core_import_success and enable_hardware_monitoring:
            try:
                # 🔥 修复: 确保 TensorCoreMonitor 正确初始化
                monitor_device = device if device.type == 'cuda' else torch.device('cuda', 0)
                hw_monitor = TensorCoreMonitor(monitor_device, 
                                             benchmark_budget_s=self.hw_benchmark_budget_s,
                                             benchmark_iters=self.hw_benchmark_iters)
                print("成功初始化硬件感知上下文")
                return HardwareAwareIntegratedContext(num_classes=num_classes, device=device, hardware_monitor=hw_monitor)
            except Exception as e:
                print(f"警告：硬件上下文初始化失败 ({e})，回退到基本上下文")
        return IntegratedContext(num_classes=num_classes, device=device)
    
    def process_batch(self, original_data: torch.Tensor, original_labels: torch.Tensor) -> Dict:
        self.batch_count += 1
        print(f"\n{'='*70}\n批次 {self.batch_count} 端到端处理\n{'='*70}")
        
        # 刷新硬件状态
        self._refresh_hardware_state()
        
        # INFER 决策
        print("执行INFER层决策...")
        infer_res = self._process_infer_layer(original_data, original_labels)
        
        # 🔥 关键修复: 确保数据在正确的设备上
        processed_data = infer_res['features'] if infer_res['features'] is not None else original_data
        if processed_data.device != self.device:
            processed_data = processed_data.to(self.device)
            
        # 压缩决策
        print("执行压缩层处理...")
        comp_res = self._process_compression_layer(processed_data)
        
        # 评估与奖励
        perf_info = self._evaluate_performance(processed_data, comp_res['compressed_data'], comp_res['context'])
        reward = self._compute_enhanced_reward(infer_res['info'], perf_info)
        
        # 更新与记录
        self._update_algorithms(reward)
        self._record_history(infer_res['action_idx'], comp_res['action_idx'], comp_res['params'], reward, 
                           perf_info.get('compression_ratio', 1.0), perf_info.get('mse', 0.0))
        
        print(f"批次 {self.batch_count} 处理完成")
        return self._compile_results(infer_res, comp_res, infer_res['info'], perf_info, reward)
    
    def _refresh_hardware_state(self):
        if hasattr(self.context, 'refresh_hardware_state'):
            try: 
                self.context.refresh_hardware_state()
                tc = getattr(self.context, 'tensor_core_utilization', 0.0)
                mem = getattr(self.context, 'memory_utilization', 0.0)
                print(f"[硬件状态] TC利用率={tc:.2f}, 显存利用率={mem:.2f}")
            except: pass

    def _process_infer_layer(self, original_data, original_labels):
        try:
            # 🔥 修复: 确保输入数据在 GPU 上
            if original_data.device != self.device: original_data = original_data.to(self.device)
            if original_labels.device != self.device: original_labels = original_labels.to(self.device)
                
            action_idx, params = self.infer_optimizer.select_action()
            print(f"[INFER决策] 动作{action_idx}: {params}")
            
            if hasattr(self.infer_pipeline, 'update_parameters'):
                self.infer_pipeline.update_parameters(params)
                
            features, info = self.infer_optimizer.generate_synthetic_data(original_data, original_labels)
            
            # 🔥 修复: 确保生成的特征在 GPU 上
            if features is not None and features.device != self.device:
                features = features.to(self.device)
                
            if hasattr(self.context, 'update_from_infer'):
                self.context.update_from_infer(info)
                
            return {'action_idx': action_idx, 'params': params, 'features': features, 'info': info}
        except Exception as e:
            print(f"[错误] INFER处理失败: {e}")
            # 🔥 修复: 兜底数据也必须在 GPU 上
            fallback = original_data.view(original_data.shape[0], -1).to(self.device)
            return {'action_idx': 0, 'params': {}, 'features': fallback, 'info': {'D': fallback.shape[1]}}

    def _process_compression_layer(self, data):
        self.context.current_param_size = data.numel()
        try:
            idx, params = self.compression_selector.select_action()
            compressed, ctx = self.compression_selector.compress(data, params)
            
            original_bytes = data.numel() * data.element_size()
            compressed_bytes = compressed.numel() * compressed.element_size()
            ratio = compressed_bytes / original_bytes if original_bytes > 0 else 1.0
            
            print(f"[压缩执行] 压缩比: {ratio:.4f}")
            return {'action_idx': idx, 'params': params, 'compressed_data': compressed, 
                    'context': ctx, 'compression_ratio': ratio, 'accuracy_loss': 0.0}
        except Exception as e:
            print(f"[错误] 压缩层失败: {e}")
            return {'action_idx': 0, 'params': {'type': 'none'}, 'compressed_data': data, 
                    'context': {}, 'compression_ratio': 1.0, 'accuracy_loss': 0.0}

    def _evaluate_performance(self, original, compressed, ctx):
        # 仅按间隔执行硬件评估
        fps_info = {'fps': 30.0, 'latency_ms': 33.3, 'utilization': 0.0}
        if (hasattr(self.context, 'hardware_monitor') and self.context.hardware_monitor is not None and 
            self.batch_count % self.hw_benchmark_interval == 0):
            try:
                fps_info = self.context.hardware_monitor.benchmark_compression_throughput(compressed)
            except: pass
            
        # 简单MSE计算
        mse = 0.0
        try:
            decompressed = self.compression_selector.decompress(compressed, ctx)
            if decompressed.shape != original.shape: decompressed = decompressed.view(original.shape)
            mse = torch.nn.functional.mse_loss(original.float(), decompressed.float()).item()
        except: pass
        
        return {'fps': fps_info['fps'], 'latency_ms': fps_info['latency_ms'], 'mse': mse, 
                'compression_ratio': compressed.numel()/original.numel()}

    def _compute_enhanced_reward(self, syn_info, perf_info):
        try:
            # 简化但稳健的奖励计算
            cr = perf_info.get('compression_ratio', 1.0)
            mse = perf_info.get('mse', 0.0)
            
            r_cr = max(0, 1.0 - cr)  # 压缩率奖励
            r_acc = max(0, 1.0 - mse * 10)  # 精度奖励
            
            total = 0.6 * r_cr + 0.4 * r_acc
            print(f"[奖励计算] 总奖励: {total:.3f}")
            return max(0.0, min(total, 1.0))
        except: return 0.5

    def _update_algorithms(self, reward):
        try:
            if self.infer_optimizer: self.infer_optimizer.update(reward)
            self.compression_selector.update(reward)
            print("[算法更新] 完成")
        except: pass

    def _record_history(self, infer_idx, comp_idx, comp_params, reward, cr, acc_loss):
        self.history['compress_algorithms'].append(comp_params.get('type', 'none'))
        self.history['joint_rewards'].append(reward)
        self.history['compression_ratios'].append(cr)
        self.history['accuracy_losses'].append(acc_loss)

    def _compile_results(self, infer_res, comp_res, syn_info, perf, reward):
        return {
            'infer_params': infer_res['params'],
            'compress_params': comp_res['params'],
            'synthetic_info': syn_info,
            'performance': {'compression_ratio': perf.get('compression_ratio', 1.0), 
                            'accuracy_loss': perf.get('mse', 0.0), 'joint_reward': reward}
        }


# ========== 4. 使用示例 (追加到文件末尾) ==========
if __name__ == "__main__":
    # 初始化增强的集成系统
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"测试设备: {device}")
    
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
    if hasattr(system, 'history') and 'compress_algorithms' in system.history:
        algo_counts = Counter(system.history['compress_algorithms'])
        print("\n算法使用统计:")
        for algo, count in algo_counts.most_common():
            usage_percent = count / len(system.history['compress_algorithms']) * 100
            print(f"  {algo}: {count}次 ({usage_percent:.1f}%)")
        
        print(f"\n性能统计:")
        if system.history['joint_rewards']:
            print(f"  平均联合奖励: {np.mean(system.history['joint_rewards']):.3f}")
        if system.history['compression_ratios']:
            print(f"  平均压缩比: {np.mean(system.history['compression_ratios']):.4f}")