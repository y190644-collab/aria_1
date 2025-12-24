"""
Tensor Core 感知的双 LinUCB 协同优化系统 - 完整集成版
整合到现有的 integrated_custom_compressors.py 系统中
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time


# ========== 第一部分：硬件监测模块 ==========
class TensorCoreMonitor:
    """
    实时监测 Tensor Cores 硬件状态
    提供利用率、吞吐量、内存带宽等关键指标
    """
    
    def __init__(self, device: torch.device, benchmark_budget_s: float = 1.0, benchmark_iters: int = 10):
        self.device = device
        self.is_cuda = device.type == 'cuda'
        self.supports_tensor_cores = self._check_tensor_core_support()
        # 基准测试预算与迭代次数（可调，避免阻塞训练）
        self.benchmark_budget_s = max(0.05, float(benchmark_budget_s))
        self.benchmark_iters = max(1, int(benchmark_iters))
        
        # 性能基准（根据实际硬件校准）
        self.fp32_peak_tflops = 10.0
        self.fp16_peak_tflops = 40.0  # Tensor Cores
        self.int8_peak_tops = 80.0
        
        # 历史性能数据
        self.performance_history = {
            'utilization': [],
            'bandwidth_usage': [],
            'latency_ms': [],
            'throughput_fps': []
        }
    
    def _check_tensor_core_support(self) -> bool:
        """检查设备是否支持 Tensor Cores"""
        if not self.is_cuda:
            return False
        try:
            capability = torch.cuda.get_device_capability(self.device)
            return capability[0] >= 7  # Volta+
        except:
            return False
    
    def get_hardware_context(self) -> Dict:
        """获取当前硬件状态上下文"""
        context = {
            'supports_tensor_cores': self.supports_tensor_cores,
            'supports_fp16': True,
            'supports_int8': self.supports_tensor_cores,
            'supports_structured_sparsity': self.supports_tensor_cores,
        }
        
        if self.is_cuda:
            try:
                mem_info = torch.cuda.mem_get_info(self.device)
                context['free_memory_gb'] = mem_info[0] / (1024**3)
                context['total_memory_gb'] = mem_info[1] / (1024**3)
                context['memory_utilization'] = 1.0 - (mem_info[0] / mem_info[1])
                context['memory_bandwidth_usage'] = self._estimate_bandwidth_usage()
                context['tensor_core_utilization'] = self._measure_tensor_core_utilization()
            except Exception as e:
                print(f"[硬件监测] 警告: {e}")
                context.update({
                    'memory_utilization': 0.5,
                    'memory_bandwidth_usage': 0.5,
                    'tensor_core_utilization': 0.0
                })
        else:
            context.update({
                'memory_utilization': 0.3,
                'memory_bandwidth_usage': 0.3,
                'tensor_core_utilization': 0.0
            })
        
        return context
    
    def _estimate_bandwidth_usage(self) -> float:
        """估算内存带宽使用率"""
        try:
            mem_util = torch.cuda.memory_allocated(self.device) / torch.cuda.max_memory_allocated(self.device)
            return min(mem_util * 1.2, 1.0) if torch.cuda.max_memory_allocated(self.device) > 0 else 0.5
        except:
            return 0.5
    
    def _measure_tensor_core_utilization(self) -> float:
        """通过微基准测试估算 Tensor Core 利用率"""
        if not self.supports_tensor_cores:
            return 0.0
        
        try:
            M, N, K = 1024, 1024, 1024
            a = torch.randn(M, K, dtype=torch.float16, device=self.device)
            b = torch.randn(K, N, dtype=torch.float16, device=self.device)
            
            # 预热
            _ = torch.matmul(a, b)
            torch.cuda.synchronize()
            
            # 测量
            num_iterations = 10
            start = time.time()
            for _ in range(num_iterations):
                _ = torch.matmul(a, b)
            torch.cuda.synchronize()
            elapsed = time.time() - start
            
            flops = 2 * M * N * K * num_iterations
            actual_tflops = (flops / elapsed) / 1e12
            utilization = min(actual_tflops / self.fp16_peak_tflops, 1.0)
            
            return utilization
        except Exception as e:
            print(f"[硬件监测] TC利用率测量失败: {e}")
            return 0.5
    
    def benchmark_compression_throughput(self, 
                                          tensor: torch.Tensor,
                                          dtype: torch.dtype,
                                          sparsity: float = 0.0) -> Dict:
        """基准测试不同压缩配置的实际吞吐量"""
        if not self.is_cuda:
            return {'fps': 30.0, 'latency_ms': 33.3, 'utilization': 0.3}
        
        try:
            test_tensor = tensor.to(dtype=dtype)
            
            if sparsity > 0:
                mask = self._create_structured_sparse_mask(test_tensor.shape, sparsity)
                test_tensor = test_tensor * mask.to(test_tensor.device)
            
            batch_size = test_tensor.shape[0] if test_tensor.dim() == 4 else 32
            conv = nn.Conv2d(3, 64, 3, padding=1).to(device=self.device, dtype=dtype)
            
            # 预热
            if test_tensor.dim() == 4:
                _ = conv(test_tensor)
            torch.cuda.synchronize()
            
            # 测量
            num_iterations = self.benchmark_iters
            start = time.time()
            max_seconds = self.benchmark_budget_s  # 单次基准最多给定秒数
            for i in range(num_iterations):
                if test_tensor.dim() == 4:
                    _ = conv(test_tensor)
                else:
                    linear = nn.Linear(test_tensor.shape[-1], 512).to(device=self.device, dtype=dtype)
                    _ = linear(test_tensor.view(batch_size, -1))
                # 简单超时保护
                if (time.time() - start) > max_seconds:
                    num_iterations = i + 1
                    break
            torch.cuda.synchronize()
            elapsed = time.time() - start
            
            latency_ms = (elapsed / num_iterations) * 1000
            fps = 1000 / latency_ms
            
            self.performance_history['latency_ms'].append(latency_ms)
            self.performance_history['throughput_fps'].append(fps)
            
            return {
                'fps': fps,
                'latency_ms': latency_ms,
                'utilization': self._measure_tensor_core_utilization()
            }
        except Exception as e:
            print(f"[硬件监测] 吞吐量测试失败: {e}")
            return {'fps': 30.0, 'latency_ms': 33.3, 'utilization': 0.5}
    
    def _create_structured_sparse_mask(self, shape: Tuple, sparsity: float) -> torch.Tensor:
        """创建 2:4 结构化稀疏掩码"""
        mask = torch.ones(shape)
        if sparsity == 0.5:  # 2:4 稀疏
            flat_mask = mask.view(-1)
            for i in range(0, flat_mask.numel(), 4):
                if i + 4 <= flat_mask.numel():
                    indices = torch.randperm(4)[:2]
                    flat_mask[i:i+4] = 0
                    flat_mask[i + indices[0]] = 1
                    flat_mask[i + indices[1]] = 1
        return mask


# ========== 第二部分：硬件感知上下文（扩展原有 IntegratedContext）==========
class HardwareAwareIntegratedContext:
    """
    扩展版上下文：整合数据特性、INFER 特征、硬件状态、压缩反馈
    兼容原有的 IntegratedContext 接口
    """
    
    def __init__(self, 
                 num_classes: int,
                 device: torch.device,
                 hardware_monitor: Optional['TensorCoreMonitor'] = None):
        # 数据特性
        self.num_classes = num_classes
        self.device = device
        self.data_complexity = 0.5
        
        # INFER 特征 S' (来自 INFER 生成)
        self.infer_K: Optional[int] = None
        self.infer_D: Optional[int] = None
        self.infer_sigma: Optional[float] = None
        self.infer_diversity: Optional[float] = None
        self.feature_sparsity: float = 0.0
        
        # ⭐ 新增：硬件状态监测
        self.hardware_monitor = hardware_monitor or TensorCoreMonitor(device)
        self.tensor_core_utilization: float = 0.0
        self.memory_utilization: float = 0.5
        self.memory_bandwidth_usage: float = 0.5
        self.supports_fp16: bool = True
        self.supports_int8: bool = False
        self.supports_structured_sparsity: bool = False
        
        # 通信约束
        self.target_compression_ratio: float = 0.1
        self.bandwidth_mbps: float = 100.0
        
        # 压缩反馈（用于闭环）
        self.last_compression_ratio: Optional[float] = None
        self.last_accuracy_loss: Optional[float] = None
        
        # 初始化硬件状态
        self.refresh_hardware_state()
        self.recent_accuracy_losses = []
    
    def refresh_hardware_state(self):
        """刷新硬件状态（定期调用）"""
        hw_context = self.hardware_monitor.get_hardware_context()
        self.tensor_core_utilization = hw_context.get('tensor_core_utilization', 0.0)
        self.memory_utilization = hw_context.get('memory_utilization', 0.5)
        self.memory_bandwidth_usage = hw_context.get('memory_bandwidth_usage', 0.5)
        self.supports_fp16 = hw_context.get('supports_fp16', True)
        self.supports_int8 = hw_context.get('supports_int8', False)
        self.supports_structured_sparsity = hw_context.get('supports_structured_sparsity', False)
    
    def to_infer_feature_vector(self) -> torch.Tensor:
        """转换为 INFER LinUCB 的特征向量（含硬件反馈）"""
        features = [
            self.num_classes / 100.0,
            self.data_complexity,
            self.memory_utilization,
            self.tensor_core_utilization,
            self.bandwidth_mbps / 1000.0,
            self.target_compression_ratio,
            self.last_accuracy_loss if self.last_accuracy_loss else 0.0,
        ]
        return torch.tensor(features, dtype=torch.float32)
    
    def to_compression_feature_vector(self) -> torch.Tensor:
        """转换为压缩 LinUCB 的特征向量（含 INFER 特征 S' + 硬件状态）"""
        features = [
            # INFER 特征 S'
            self.infer_K / 20.0 if self.infer_K else 0.5,
            self.infer_D / 2048.0 if self.infer_D else 0.5,
            self.infer_sigma if self.infer_sigma else 0.5,
            self.infer_diversity if self.infer_diversity else 0.5,
            self.feature_sparsity,
            # 硬件状态
            self.tensor_core_utilization,
            self.memory_utilization,
            self.memory_bandwidth_usage,
            float(self.supports_fp16),
            float(self.supports_int8),
            float(self.supports_structured_sparsity),
            # 通信约束
            self.target_compression_ratio,
        ]
        return torch.tensor(features, dtype=torch.float32)
    
    def update_from_infer(self, synthetic_info: Dict):
        """从 INFER 生成结果更新上下文"""
        self.infer_K = synthetic_info['K']
        self.infer_D = synthetic_info['D']
        self.infer_sigma = synthetic_info['sigma']
        self.infer_diversity = synthetic_info['diversity']
        
        # 估算特征稀疏度（简化版）
        if self.infer_sigma < 0.3:
            self.feature_sparsity = 0.5
        else:
            self.feature_sparsity = 0.2
    
    def update_from_compression(self, compression_ratio: float, accuracy_loss: float):
        """从压缩结果更新上下文（反馈到 INFER）"""
        self.last_compression_ratio = compression_ratio
        self.last_accuracy_loss = accuracy_loss
    
    def get_compression_hint(self) -> str:
        """基于硬件和 INFER 特征生成压缩建议"""
        if self.supports_structured_sparsity and self.tensor_core_utilization < 0.5:
            return f"TC利用率低({self.tensor_core_utilization:.2f})，推荐 FP16+2:4稀疏"
        elif self.infer_sigma and self.infer_sigma > 0.5:
            return f"高方差数据(σ={self.infer_sigma:.2f})，建议保守压缩(FP16)"
        elif self.memory_utilization > 0.8:
            return f"内存压力大({self.memory_utilization:.2f})，建议激进压缩(INT8+稀疏)"
        else:
            return "硬件状态良好，可尝试多种策略"


# ========== 第三部分：硬件感知的压缩选择器（扩展原有类）==========
class HardwareAwareCompressionSelector:
    """
    扩展版压缩选择器：在原有基础上增加硬件优化动作空间
    兼容原有的压缩算法（TopK, DGC, BHT 等）
    """
    
    def __init__(self,
                 compressors: Dict,
                 integrated_context: HardwareAwareIntegratedContext,
                 alpha: float = 0.5,
                 discount_gamma: float = 0.98):
        
        self.compressors = compressors
        self.context = integrated_context
        self.alpha = alpha
        self.discount_gamma = discount_gamma
        
        # 构建硬件感知的动作空间
        self.actions = self._build_hardware_aware_action_space()
        
        # LinUCB 状态
        dim = self.context.to_compression_feature_vector().numel()
        self.A = [torch.eye(dim) for _ in self.actions]
        self.b = [torch.zeros(dim) for _ in self.actions]
        
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
    
    def _build_hardware_aware_action_space(self) -> List[Dict]:
        """构建包含硬件配置的动作空间"""
        actions = []
        
        # 原有压缩算法
        base_compressors = list(self.compressors.keys())
        
        # 硬件加速配置
        hw_configs = [
            {'dtype': 'fp32', 'sparsity': 0.0, 'use_tensor_cores': False},
            {'dtype': 'fp16', 'sparsity': 0.0, 'use_tensor_cores': True},
        ]
        
        # 如果硬件支持，添加高级配置
        if self.context.supports_structured_sparsity:
            hw_configs.append({'dtype': 'fp16', 'sparsity': 0.5, 'use_tensor_cores': True})
        
        if self.context.supports_int8:
            hw_configs.append({'dtype': 'int8', 'sparsity': 0.0, 'use_tensor_cores': True})
            if self.context.supports_structured_sparsity:
                hw_configs.append({'dtype': 'int8', 'sparsity': 0.5, 'use_tensor_cores': True})
        
        # 组合压缩算法和硬件配置
        for comp_name in base_compressors:
            for hw_cfg in hw_configs:
                actions.append({
                    'compressor': comp_name,
                    'dtype': hw_cfg['dtype'],
                    'sparsity': hw_cfg['sparsity'],
                    'use_tensor_cores': hw_cfg['use_tensor_cores']
                })
        
        return actions
    
    def select_action(self) -> Tuple[int, Dict]:
        """基于 LinUCB + 硬件感知规则选择压缩配置"""
        # 刷新硬件状态
        self.context.refresh_hardware_state()
        
        x = self.context.to_compression_feature_vector()
        scores = []
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
            theta = A_inv @ b
            
            mean = (theta @ x).item()
            ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
            
            # ⭐ 硬件感知的奖励调整
            hw_bonus = 0.0
            action = self.actions[i]
            
            # 规则1：Tensor Core 利用率低，优先硬件加速配置
            if self.context.tensor_core_utilization < 0.5 and action['use_tensor_cores']:
                hw_bonus += 0.6
            
            # 规则2：INFER 高方差数据，避免激进压缩
            if self.context.infer_sigma and self.context.infer_sigma > 0.5:
                if action['dtype'] == 'fp16' and action['sparsity'] == 0.0:
                    hw_bonus += 0.4
                elif action['dtype'] == 'int8':
                    hw_bonus -= 0.5
            
            # 规则3：INFER 高多样性，可激进压缩
            if self.context.infer_diversity and self.context.infer_diversity > 0.7:
                if action['sparsity'] > 0:
                    hw_bonus += 0.3
            
            # 规则4：内存压力大，优先高压缩比
            if self.context.memory_utilization > 0.8:
                if action['sparsity'] > 0 or action['dtype'] == 'int8':
                    hw_bonus += 0.5
            
            # 规则5：特征稀疏度高，适合稀疏化算法
            if self.context.feature_sparsity > 0.3 and action['sparsity'] > 0:
                hw_bonus += 0.4
            
            scores.append(mean + ucb + hw_bonus)
        
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
        
        selected_action = self.actions[action_idx]
        print(f"[压缩选择] INFER(σ={self.context.infer_sigma:.3f}, V={self.context.infer_diversity:.3f}) "
              f"| 硬件(TC={self.context.tensor_core_utilization:.2f}, Mem={self.context.memory_utilization:.2f}) "
              f"→ {selected_action['compressor']}({selected_action['dtype']}, 稀疏{selected_action['sparsity']})")
        
        return action_idx, selected_action
    
    def compress(self, tensor: torch.Tensor, action_params: Dict) -> Tuple[torch.Tensor, Dict]:
        """执行压缩（含硬件优化）"""
        comp_name = action_params['compressor']
        compressor = self.compressors.get(comp_name)
        
        if compressor is None:
            print(f"警告：压缩器 {comp_name} 不存在")
            return tensor, {'comp_name': 'none'}
        
        # Step 1: 应用稀疏化
        if action_params['sparsity'] > 0:
            mask = self.context.hardware_monitor._create_structured_sparse_mask(
                tensor.shape, action_params['sparsity']
            )
            tensor = tensor * mask.to(tensor.device)
        
        # Step 2: 调用基础压缩算法
        try:
            info = {'max_norm': tensor.norm().item(), 'shape': tensor.shape}
            compressed, ctx = compressor.compress(tensor, name='temp', info=info)
            
            # Step 3: 数据类型转换
            dtype_map = {'fp32': torch.float32, 'fp16': torch.float16, 'int8': torch.int8}
            target_dtype = dtype_map.get(action_params['dtype'], torch.float32)
            
            if target_dtype != compressed.dtype and target_dtype != torch.int8:  # INT8 需要特殊处理
                compressed = compressed.to(dtype=target_dtype)
            
            # 保存硬件配置到上下文
            ctx['hardware_dtype'] = action_params['dtype']
            ctx['hardware_sparsity'] = action_params['sparsity']
            ctx['use_tensor_cores'] = action_params['use_tensor_cores']
            
            return compressed, ctx
            
        except Exception as e:
            print(f"[压缩] 失败 {comp_name} - {e}")
            return tensor, {'comp_name': 'none'}
    
    def decompress(self, tensor: torch.Tensor, ctx: Dict) -> torch.Tensor:
        """执行解压缩"""
        comp_name = ctx.get('comp_name', 'none')
        compressor = self.compressors.get(comp_name)
        
        if compressor is None:
            return tensor
        
        try:
            return compressor.decompress(tensor, ctx)
        except Exception as e:
            print(f"[解压缩] 失败 {comp_name} - {e}")
            return tensor
    
    def update(self, reward: float):
        """更新 LinUCB"""
        if self.last_action_idx is None:
            return
        
        a_idx = self.last_action_idx
        x = self.last_context
        
        # 应用折扣因子
        for i in range(len(self.A)):
            self.A[i].mul_(self.discount_gamma)
            self.b[i].mul_(self.discount_gamma)
        
        # 更新选中动作
        self.A[a_idx].add_(torch.outer(x, x))
        self.b[a_idx].add_(x * float(reward))


# ========== 第四部分：完整的硬件感知集成系统（替换原有 CustomIntegratedINFERCompressionSystem）==========
class HardwareAwareINFERCompressionSystem:
    """
    完整的硬件感知 INFER + 压缩算法集成系统
    在原有系统基础上增加 Tensor Core 硬件反馈闭环
    """
    
    def __init__(self,
                 num_classes: int = 10,
                 d: int = 1000000,
                 infer_alpha: float = 0.5,
                 compress_alpha: float = 0.5,
                 device: torch.device = torch.device('cpu'),
                 enable_hardware_monitoring: bool = True):
        
        self.device = device
        
        # 1. ⭐ 初始化硬件监测器
        self.hardware_monitor = TensorCoreMonitor(device) if enable_hardware_monitoring else None
        
        # 2. ⭐ 创建硬件感知的集成上下文
        self.context = HardwareAwareIntegratedContext(
            num_classes=num_classes,
            device=device,
            hardware_monitor=self.hardware_monitor
        )
        
        # 3. 初始化 INFER 流程（需要导入原有的 INFERPipeline）
        try:
            from infer_module_0 import INFERPipeline
            self.infer_pipeline = INFERPipeline(
                architecture='resnet18',
                feature_dim=512,
                num_classes=num_classes,
                K=5,
                device=device,
                enable_visualization=False  # 可选
            )
        except ImportError:
            print("[警告] 无法导入 INFERPipeline，使用占位符")
            self.infer_pipeline = None
        
        # 4. 创建 INFER 优化器（使用原有的接口，但上下文已增强）
        try:
            from compression.integrated_infer_compression_0 import CompressionAwareINFEROptimizer
            self.infer_optimizer = CompressionAwareINFEROptimizer(
                infer_pipeline=self.infer_pipeline,
                integrated_context=self.context,
                alpha=infer_alpha
            )
        except ImportError:
            print("[警告] 无法导入 CompressionAwareINFEROptimizer")
            self.infer_optimizer = None
        
        # 5. ⭐ 初始化压缩算法（复用原有工厂）
        print(f"[初始化] 创建压缩算法，参数维度d={d}...")
        try:
            from compression.integrated_custom_compressors import EnhancedCompressionAlgorithmFactory
            self.compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
        except ImportError:
            print("[警告] 使用简化的压缩器集合")
            # 占位符
            class DummyCompressor:
                def compress(self, t, name=None, info=None):
                    return t, {'comp_name': 'dummy'}
                def decompress(self, t, ctx):
                    return t
            self.compressors = {'none': DummyCompressor()}
        
        print(f"[初始化] 可用压缩算法: {list(self.compressors.keys())}")
        
        # 6. ⭐ 创建硬件感知的压缩选择器
        self.compression_selector = HardwareAwareCompressionSelector(
            compressors=self.compressors,
            integrated_context=self.context,
            alpha=compress_alpha
        )
        
        # 7. 性能追踪
        self.history = {
            'infer_actions': [],
            'compress_actions': [],
            'compress_algorithms': [],
            'joint_rewards': [],
            'hardware_utilization': [],  # 新增
            'fps_history': []  # 新增
        }
    
    def process_batch(self,
                      original_data: torch.Tensor,
                      original_labels: torch.Tensor) -> Dict:
        """
        端到端处理：INFER生成 → 硬件感知压缩选择 → 执行 → 硬件反馈
        """
        print(f"\n{'='*70}")
        print("开始硬件感知的端到端处理")
        print('='*70)
        
        # Step 1: 刷新硬件状态
        self.context.refresh_hardware_state()
        print(f"[硬件状态] TC利用率={self.context.tensor_core_utilization:.2f}, "
              f"内存={self.context.memory_utilization:.2f}")
        
        # Step 2: INFER 优化层决策
        if self.infer_optimizer:
            infer_action_idx, infer_params = self.infer_optimizer.select_action()
            print(f"[INFER决策] 动作{infer_action_idx}: K={infer_params['K']}, "
                  f"架构={infer_params['ufc_arch']}")
            
            # 更新 INFER pipeline 参数
            self.infer_pipeline.update_parameters(infer_params)
            
            # 生成合成数据
            synthetic_features, synthetic_info = self.infer_optimizer.generate_synthetic_data(
                original_data, original_labels
            )
            
            # 更新上下文中的 INFER 特征 S'
            self.context.update_from_infer(synthetic_info)
        else:
            # 占位符：直接使用原始数据
            synthetic_features = original_data.view(original_data.shape[0], -1)
            synthetic_info = {'K': 5, 'D': synthetic_features.shape[1], 'sigma': 0.5, 'diversity': 0.5}
            infer_action_idx, infer_params = 0, {'K': 5, 'ufc_arch': 'resnet18'}
        
        # Step 3: 显示上下文桥梁信息
        print(f"\n[上下文桥梁] INFER → 压缩:")
        print(f"  {self.context.get_compression_hint()}")
        
        # Step 4: 硬件感知压缩选择
        compress_action_idx, compress_params = self.compression_selector.select_action()
    
    # Step 5: 返回处理结果
        return {
          'infer_action_idx': infer_action_idx,
          'infer_params': infer_params,
          'compress_action_idx': compress_action_idx,
          'compress_params': compress_params,
          'synthetic_info': synthetic_info,
          'hardware_state': {
             'tensor_core_utilization': self.context.tensor_core_utilization,
             'memory_utilization': self.context.memory_utilization
          },
          'performance': {
              'compression_ratio': 0.5  # 占位符值
          }
        }