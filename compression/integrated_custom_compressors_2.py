"""
将您的自定义压缩算法集成到INFER+DualLinUCB系统
核心：保留所有现有压缩算法，通过映射表连接到集成系统
"""
# 导入所有自定义压缩器


# 如果有BHTQuantizer类，也需要导入
# from .some_file import BHTQuantizer
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional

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
            return tensor, {'comp_name': 'none', 'original_dtype': str(tensor.dtype)}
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
class CompressionAlgorithmFactory:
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
        
        # 3. TopK压缩
        try:
            compressors['topk'] = TopKCompressor({
                'kp': 0.01,  # 保留1%的元素
                'd': d,
                'ef': True,  # 启用误差反馈
                'use_bps_server': False
            })
        except Exception as e:
            print(f"警告：TopK初始化失败 - {e}")
        
        # 4. DGC压缩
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
        
        # 6. BHT压缩（原版）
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
        
        # 7. 增强版BHT压缩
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
        
        return compressors


# ========== 2. 增强的压缩选择器（感知INFER + 使用您的算法）==========
class CustomINFERAwareCompressionSelector:
    """
    基于INFER特征选择压缩算法
    使用您的实际压缩算法（TopK, DGC, BHT等）
    """
    
    def __init__(self,
                 compressors: Dict,  # 您的压缩算法字典
                 integrated_context,
                 alpha: float = 0.5,
                 discount_gamma: float = 0.98):
        
        self.compressors = compressors
        self.compressor_names = list(compressors.keys())
        self.context = integrated_context
        self.alpha = alpha
        self.discount_gamma = discount_gamma
        
        # 定义动作空间（映射DualLinUCB决策到实际算法）
        self.actions = self._build_action_space()
        
        # LinUCB状态
        dim = self.context.to_compression_feature_vector().numel()
        self.A = [torch.eye(dim) for _ in self.actions]
        self.b = [torch.zeros(dim) for _ in self.actions]
        
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
    
    def _build_action_space(self) -> List[Dict]:
        """
        构建动作空间：为每个可用的压缩算法定义特性
        """
        actions = []
        
        # 为每个压缩算法定义其特性
        compressor_properties = {
            'none': {
                'good_for_high_variance': True,
                'good_for_sparse': True,
                'compression_ratio': 1.0
            },
            'fp16': {
                'good_for_high_variance': True,  # FP16对高方差友好
                'good_for_sparse': False,
                'compression_ratio': 0.5
            },
            'topk': {
                'good_for_high_variance': True,
                'good_for_sparse': True,  # TopK适合稀疏数据
                'compression_ratio': 0.01
            },
            'dgc': {
                'good_for_high_variance': False,
                'good_for_sparse': True,
                'compression_ratio': 0.001
            },
            'terngrad': {
                'good_for_high_variance': False,
                'good_for_sparse': False,
                'compression_ratio': 0.25
            },
            'bht': {
                'good_for_high_variance': True,
                'good_for_sparse': False,
                'compression_ratio': 0.125
            },
            'enhanced_bht': {
                'good_for_high_variance': True,
                'good_for_sparse': True,
                'compression_ratio': 0.125
            },
            'newinca': {
                'good_for_high_variance': True,
                'good_for_sparse': False,
                'compression_ratio': 0.0625
            }
        }
        
        # 为每个可用的压缩算法创建动作
        for comp_name in self.compressor_names:
            props = compressor_properties.get(comp_name, {
                'good_for_high_variance': False,
                'good_for_sparse': False,
                'compression_ratio': 0.5
            })
            actions.append({
                'type': comp_name,
                **props
            })
        
        return actions
    
    def select_action(self) -> Tuple[int, Dict]:
        """
        基于INFER特征选择压缩算法
        """
        x = self.context.to_compression_feature_vector()
        scores = []
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
            theta = A_inv @ b
            
            mean = (theta @ x).item()
            ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
            
            # ⭐ 基于INFER特征动态调整得分
            infer_bonus = 0.0
            action = self.actions[i]
            
            # 安全访问上下文属性，提供默认值
            infer_sigma = getattr(self.context, 'infer_sigma', None)
            if infer_sigma is None:
               infer_sigma = 0.0
            elif not isinstance(infer_sigma, (int, float)):
               infer_sigma = 0.0
            
            feature_sparsity = getattr(self.context, 'feature_sparsity', None)
            if feature_sparsity is None:
               feature_sparsity = 0.0
            elif not isinstance(feature_sparsity, (int, float)):
               feature_sparsity = 0.0
            
            infer_diversity = getattr(self.context, 'infer_diversity', None)
            if infer_diversity is None:
               infer_diversity = 0.0
            elif not isinstance(infer_diversity, (int, float)):
               infer_diversity = 0.0
        
        # 规则1：高方差数据避免激进算法
            if infer_sigma > 0.4:
               if action.get('good_for_high_variance', False):
                  infer_bonus += 0.5
               elif action['type'] in ['dgc', 'terngrad']:
                  infer_bonus -= 1.0  # 惩罚不适合高方差的算法
        
        # 规则2：高稀疏度推荐稀疏化算法
            if feature_sparsity > 0.3:
               if action.get('good_for_sparse', False):
                  infer_bonus += 0.8
        
        # 规则3：低多样性可激进压缩
            if infer_diversity < 0.3:
               if action['type'] in ['dgc', 'newinca']:
                  infer_bonus += 0.3
        
            scores.append(mean + ucb + infer_bonus)
    
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
    
        selected_action = self.actions[action_idx]
    
    # 使用安全的值进行打印
        compressor_type = selected_action.get('type', 'unknown')
        print(f"[压缩选择] 基于INFER特征σ={infer_sigma:.3f}, "
              f"稀疏度={feature_sparsity:.3f} "
              f"→ 选择 {compressor_type}")
    
        return action_idx, selected_action
    
    def compress(self, tensor: torch.Tensor, action_params: Dict) -> Tuple[torch.Tensor, Dict]:
        """
        执行实际的压缩（调用您的压缩算法）
        """
        comp_type = action_params['type']
        compressor = self.compressors.get(comp_type)
        
        if compressor is None:
            print(f"警告：压缩器 {comp_type} 不存在，使用none")
            return tensor, {'comp_name': 'none', 'original_dtype': str(tensor.dtype)}
        
        # 准备info字典（某些算法需要）
        info = {
            'max_norm': tensor.norm().item(),
            'shape': tensor.shape
        }
        
        # 调用实际的压缩算法
        try:
            compressed, ctx = compressor.compress(tensor, name='temp', info=info)
            return compressed, ctx
        except Exception as e:
            print(f"警告：压缩失败 {comp_type} - {e}，使用原始tensor")
            return tensor, {'comp_name': 'none', 'original_dtype': str(tensor.dtype)}
    
    def decompress(self, tensor: torch.Tensor, ctx: Dict) -> torch.Tensor:
        """
        执行实际的解压缩
        """
        comp_name = ctx.get('comp_name', 'none')
        compressor = self.compressors.get(comp_name)
        
        if compressor is None:
            return tensor
        
        try:
            return compressor.decompress(tensor, ctx)
        except Exception as e:
            print(f"警告：解压缩失败 {comp_name} - {e}")
            return tensor
    
    def update(self, reward: float):
        """更新LinUCB"""
        if self.last_action_idx is None:
            return
        
        a_idx = self.last_action_idx
        x = self.last_context
        
        for i in range(len(self.A)):
            self.A[i].mul_(self.discount_gamma)
            self.b[i].mul_(self.discount_gamma)
        
        self.A[a_idx].add_(torch.outer(x, x))
        self.b[a_idx].add_(x * float(reward))


# ========== 3. 完整集成系统（使用您的压缩算法）==========
class CustomIntegratedINFERCompressionSystem:
    """
    完整的INFER + 自定义压缩算法集成系统
    """
    
    def __init__(self,
                 num_classes: int = 10,
                 d: int = 1000000,  # 典型的参数维度
                 infer_alpha: float = 0.5,
                 compress_alpha: float = 0.5,
                 device: torch.device = torch.device('cpu'),
                 enable_hardware_monitoring: bool = True):  # 新增硬件监测开关):
        
       #检查 TensorCoreMonitor 是否可用
        tensor_core_available = _tensor_core_import_success 
        
        if tensor_core_available:
           try:
        # 1. 创建集成上下文
        #self.context = IntegratedContext(num_classes=num_classes, device=device)
         # 2. 初始化Tensor Cores监测器（全局唯一）
              self.hardware_monitor = TensorCoreMonitor(device) if enable_hardware_monitoring else None
        # 3. 替换原有IntegratedContext为HardwareAwareIntegratedContext（从tensor_core_dual_linucb导入）
              
              self.context = HardwareAwareIntegratedContext(
                   num_classes=num_classes,
                   device=device,
                   hardware_monitor=self.hardware_monitor  # 上下文关联硬件监测器
              )
              print("成功初始化硬件感知上下文")
           except Exception as e:
                print(f"警告：无法初始化硬件感知上下文，回退到基本上下文: {e}")
                self.hardware_monitor = None
                self.context = IntegratedContext(num_classes=num_classes, device=device)
        else:
            print("提示：TensorCoreMonitor 不可用，使用基本上下文")
            self.hardware_monitor = None
            self.context = IntegratedContext(num_classes=num_classes, device=device)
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
        
        # 4. ⭐ 初始化您的压缩算法
        print(f"[初始化] 创建压缩算法，参数维度d={d}...")
        self.compressors = CompressionAlgorithmFactory.create_all_compressors(d, device)
        print(f"[初始化] 可用压缩算法: {list(self.compressors.keys())}")
         # 5. 创建压缩选择器（同样处理硬件监控情况）
        if tensor_core_available and self.hardware_monitor is not None:
           try:
            from .tensor_core_dual_linucb import HardwareAwareCompressionSelector
            self.compression_selector = HardwareAwareCompressionSelector(
                compressors=self.compressors,
                integrated_context=self.context,
                alpha=compress_alpha
            )
            print("使用硬件感知压缩选择器")
           except ImportError:
            print("无法导入 HardwareAwareCompressionSelector，使用默认压缩选择器")
            self.compression_selector = CustomINFERAwareCompressionSelector(
                compressors=self.compressors,
                integrated_context=self.context,
                alpha=compress_alpha
            )
        else:
           self.compression_selector = CustomINFERAwareCompressionSelector(
            compressors=self.compressors,
            integrated_context=self.context,
            alpha=compress_alpha)
        
        # 性能追踪
        self.history = {
            'infer_actions': [],
            'compress_actions': [],
            'compress_algorithms': [],  # 记录实际使用的算法
            'joint_rewards': []
        }
        # 如果使用了硬件监控，添加额外的历史记录项
        if self.hardware_monitor is not None:
           self.history['hardware_utilization'] = []
    
    def process_batch(self,
                      original_data: torch.Tensor,
                      original_labels: torch.Tensor) -> Dict:
        """
        端到端处理：INFER生成 → 自定义压缩算法选择 → 执行
        """
        print(f"\n{'='*70}")
        print("开始端到端处理（使用自定义压缩算法）")
        print('='*70)

        # Step 1：新增→刷新硬件状态（每批次更新TC利用率、显存等）
        #self.context.refresh_hardware_state()
        #p#rint(f"[硬件状态] TC利用率={self.context.tensor_core_utilization:.2f}, "
           #   f"显存利用率={self.context.memory_utilization:.2f}, "
           #   f"支持精度={['FP16' if self.context.supports_fp16 else '', 'INT8' if self.context.supports_int8 else '']}")
        # Step 1：新增→刷新硬件状态（有条件地执行）
        if hasattr(self.context, 'refresh_hardware_state'):
           try:
              self.context.refresh_hardware_state()
              print(f"[硬件状态] TC利用率={self.context.tensor_core_utilization:.2f}, "
                    f"显存利用率={self.context.memory_utilization:.2f}, "
                    f"支持精度={['FP16' if self.context.supports_fp16 else '', 'INT8' if self.context.supports_int8 else '']}")
           except Exception as e:
            print(f"[警告] 硬件状态刷新失败: {e}")
        else:
            print("[提示] 硬件监控不可用")
            
        # Step 1: INFER优化层决策
        infer_action_idx, infer_params = self.infer_optimizer.select_action()
        print(f"[INFER决策] 动作{infer_action_idx}: K={infer_params['K']}, "
              f"架构={infer_params['ufc_arch']}"
              f"UFC精度={infer_params.get('ufc_dtype', 'fp32')}")
        
        # 更新INFER pipeline参数
        self.infer_pipeline.update_parameters(infer_params)
        
        # Step 2: 生成合成数据（自动更新上下文）
        synthetic_features, synthetic_info = self.infer_optimizer.generate_synthetic_data(
            original_data, original_labels
        )
        # 🔥 修复：确保正确调用 update_from_infer
        try:
                   # 检查上下文对象的 update_from_infer 方法签名
            import inspect
            sig = inspect.signature(self.context.update_from_infer)
            print(f"[调试] update_from_infer 签名: {sig}")
        
        # 根据方法签名正确调用
            if len(sig.parameters) == 2:  # 只有 self 和一个参数
            # 如果 synthetic_info 是字典，直接传入
               if isinstance(synthetic_info, dict):
                   self.context.update_from_infer(synthetic_info)
               else:
                # 如果是其他类型，尝试转换
                   self.context.update_from_infer({
                    'K': getattr(synthetic_info, 'K', 5),
                    'D': getattr(synthetic_info, 'D', 512),
                    'sigma': getattr(synthetic_info, 'sigma', 0.5),
                    'diversity': getattr(synthetic_info, 'diversity', 0.5)
                   })
            elif len(sig.parameters) == 3:  # self 和两个参数
                 self.context.update_from_infer(synthetic_info, synthetic_features)
            else:
            # 兜底方案：使用关键字参数
                try:
                   self.context.update_from_infer(synthetic_info)
                except:
                   self.context.update_from_infer(synthetic_info, synthetic_features)
                
        except Exception as e:
           print(f"[警告] update_from_infer 调用失败: {e}")
        # 回退到最基本的形式
           try:
             self.context.update_from_infer(synthetic_info)
           except:
             print("[警告] 无法更新上下文信息")
        
        # Step 3: 显示上下文桥梁信息
        print(f"\n[上下文桥梁] INFER → 压缩的数据传递:")
        print(f"  推荐策略: {self.context.get_compression_hint()}")
        
        # Step 4: ⭐ 压缩决策层选择算法（基于INFER特征）
        compress_action_idx, compress_params = self.compression_selector.select_action()
        print(f"[压缩决策] 动作{compress_action_idx}: 算法={compress_params.get('type', 'unknown')}, "
              f"精度={compress_params.get('dtype', 'unknown')}, 稀疏度={compress_params.get('sparsity', 0.0)}")
        
        # Step 5: ⭐ 执行实际的压缩（调用您的算法）
        compressed_features, compress_ctx = self.compression_selector.compress(
            synthetic_features, compress_params
        )
        
        # Step 6: 性能评估
        accuracy_loss, compression_ratio = self._evaluate_performance(
            synthetic_features, compressed_features, compress_ctx
        )
        # 新增：用TensorCoreMonitor基准测试压缩后的FPS
        #fps_info = self.context.hardware_monitor.benchmark_compression_throughput(
           # compressed_features, dtype=compress_params['dtype'], sparsity=compress_params['sparsity']
        #)
        #print(f"[性能] 精度损失={accuracy_loss:.3f}, 压缩比={compression_ratio:.2f}, "
             # f"推理FPS={fps_info['fps']:.1f}, TC利用率={fps_info['utilization']:.2f}")
        # 条件性地执行硬件基准测试
        fps_info = {'fps': 30.0, 'utilization': 0.5}  # 默认值
        if (hasattr(self.context, 'hardware_monitor') and 
            self.context.hardware_monitor is not None and
            hasattr(self.context.hardware_monitor, 'benchmark_compression_throughput')):
            try:
               fps_info = self.context.hardware_monitor.benchmark_compression_throughput(
                    compressed_features, dtype=getattr(torch, compress_params.get('dtype', 'float32'), torch.float32), 
                    sparsity=compress_params.get('sparsity', 0.0)
            )
            except Exception as e:
                print(f"[警告] 硬件基准测试失败: {e}")
    
        print(f"[性能] 精度损失={accuracy_loss:.3f}, 压缩比={compression_ratio:.2f}, "
              f"推理FPS={fps_info['fps']:.1f}, TC利用率={fps_info['utilization']:.2f}")
        # Step 7: 更新上下文（压缩 → INFER的反馈）
        self.context.update_from_compression(compression_ratio, accuracy_loss)
        
        # Step 8: 计算联合奖励
        joint_reward = self._compute_joint_reward(
            synthetic_info, accuracy_loss, compression_ratio
        )
        
        # Step 9: 反馈到双LinUCB
        self.infer_optimizer.update(joint_reward)
        self.compression_selector.update(joint_reward)
        
        # 记录历史
        self.history['infer_actions'].append(infer_action_idx)
        self.history['compress_actions'].append(compress_action_idx)
        self.history['compress_algorithms'].append(compress_params['type'])
        self.history['joint_rewards'].append(joint_reward)
        # 有条件地记录硬件利用情况
        if 'hardware_utilization' in self.history and hasattr(self.context, 'tensor_core_utilization'):
            self.history['hardware_utilization'].append({
                 'tc_util': getattr(self.context, 'tensor_core_utilization', 0.0),
                 'mem_util': getattr(self.context, 'memory_utilization', 0.0),
                 'fps': fps_info['fps']
            })
        
        print(f"\n[性能] 算法={compress_params['type']}, "
              f"精度损失={accuracy_loss:.3f}, "
              f"压缩率={compression_ratio:.2f}, 联合奖励={joint_reward:.3f}")
        
        return {
            'synthetic_features': synthetic_features,
            'compressed_features': compressed_features,
            'compress_context': compress_ctx,
            'infer_params': infer_params,
            'compress_params': compress_params,
            # 原有返回字段不变，新增硬件相关字段
            'hardware_info': fps_info,
            'performance': {
                'accuracy_loss': accuracy_loss,
                'compression_ratio': compression_ratio,
                'joint_reward': joint_reward
            }
        }
    
    def _evaluate_performance(self, 
                               original: torch.Tensor,
                               compressed: torch.Tensor,
                               ctx: Dict) -> Tuple[float, float]:
        """评估压缩性能"""
        import torch.nn.functional as F
        
        # 先解压缩
        decompressed = self.compression_selector.decompress(compressed, ctx)
        
        # 确保形状一致
        if decompressed.shape != original.shape:
            decompressed = decompressed.view(original.shape)
        
        # 计算精度损失（MSE）
        mse = F.mse_loss(original.float(), decompressed.float()).item()
        accuracy_loss = min(mse * 10, 0.15)
        
        # 计算压缩率
        original_size = original.numel() * original.element_size()
        compressed_size = compressed.numel() * compressed.element_size()
        compression_ratio = compressed_size / original_size
        
        return accuracy_loss, compression_ratio
    
    def _compute_joint_reward(self,
                               synthetic_info: Dict,
                               accuracy_loss: float,
                               compression_ratio: float) -> float:
        """计算联合奖励"""
        # INFER质量得分
        infer_quality = (
            0.3 * min(synthetic_info['K'] / 10.0, 1.0) +
            0.3 * min(synthetic_info['D'] / 1024.0, 1.0) +
            0.2 * (1.0 - synthetic_info['sigma']) +
            0.2 * synthetic_info['diversity']
        )

        # 2. 压缩效果得分（精度+压缩比）
        compress_quality = (
            0.6 * max(0, 1.0 - accuracy_loss * 10) +  # 精度损失越小越好
            0.4 * min(1.0 / compression_ratio, 5.0)  # 压缩比越高越好（上限5倍）
        )
        
        # 3. 新增：硬件利用率得分（Tensor Cores+显存）
        hw_utilization = (
            0.6 * min(self.context.tensor_core_utilization, 1.0) +  # TC利用率越高越好
            0.4 * min(self.context.memory_bandwidth_usage, 1.0)  # 带宽利用率越高越好
        )
        
        # 加权总收益
        total_reward = 0.4 * infer_quality + 0.3 * compress_quality + 0.3 * hw_utilization
        return total_reward
        
        # 压缩效果得分
        #compress_quality = (
         #   0.5 * max(0, 1.0 - accuracy_loss * 10) +
         #   0.3 * min(100 / 100, 1.0) +
          #  0.2 * min(compression_ratio / 0.5, 1.0)
        #)
        
        #return 0.6 * infer_quality + 0.4 * compress_quality


# ========== 4. 使用示例 ==========
if __name__ == "__main__":
    # 初始化集成系统
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 指定典型的参数维度（例如ResNet18第一层）
    typical_param_size = 64 * 3 * 7 * 7  # 9408
    
    system = CustomIntegratedINFERCompressionSystem(
        num_classes=10,
        d=typical_param_size,
        infer_alpha=0.5,
        compress_alpha=0.5,
        device=device
    )
    
    # 模拟训练循环
    for batch_idx in range(3):
        print(f"\n\n{'#'*70}")
        print(f"批次 {batch_idx + 1}")
        print('#'*70)
        
        # 模拟数据
        batch_size = 32
        original_data = torch.randn(batch_size, 3, 32, 32, device=device)
        original_labels = torch.randint(0, 10, (batch_size,), device=device)
        
        # 端到端处理
        result = system.process_batch(original_data, original_labels)
        
        # 显示使用的算法
        print(f"\n[总结]")
        print(f"  使用算法: {result['compress_params']['type']}")
        print(f"  压缩上下文: {result['compress_context'].get('comp_name', 'unknown')}")
    
    # 打印统计
    print(f"\n\n{'='*70}")
    print("训练完成！算法使用统计:")
    from collections import Counter
    algo_counts = Counter(system.history['compress_algorithms'])
    for algo, count in algo_counts.items():
        print(f"  {algo}: {count}次")
    print(f"平均联合奖励: {np.mean(system.history['joint_rewards']):.3f}")

