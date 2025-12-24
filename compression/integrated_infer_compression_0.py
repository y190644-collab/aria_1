"""
完整集成系统：INFER模块与压缩选择器的深度联结
核心设计：INFER的输出特征S'直接影响压缩决策，形成数据流闭环
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass
import time

# ========== 导入基础模块 ==========
from compression.infer_module_0 import (
    INFERPipeline, 
    UFCFeatureExtractor,
    DatasetPartitioner,
    MixUpAugmenter
)


# ========== 1. SharedContext（INFER与压缩的桥梁）==========
class IntegratedContext:
    """
    集成上下文：连接INFER模块和压缩选择器
    核心创新：INFER的输出特征S'实时传递给压缩层
    """
    
    def __init__(self, 
                 num_classes: int = 10,
                 device: torch.device = torch.device('cpu')):
        # ===== 数据集基础信息 =====
        self.num_classes = num_classes
        self.device = device
        
        # ===== 硬件/通信约束 =====
        self.tensor_cores_util = 0.8
        self.memory_bandwidth = 900.0  # GB/s
        self.target_compression_rate = 0.5
        
        # ===== INFER层输出的合成数据特征S' =====
        self.infer_K: Optional[int] = None          # 数据拆分数量
        self.infer_D: Optional[int] = None          # UFC特征维度
        self.infer_sigma: Optional[float] = None    # 类内方差
        self.infer_diversity: Optional[float] = None  # 类间多样性
        
        # =====  INFER生成的实际特征数据 =====
        self.synthetic_features: Optional[torch.Tensor] = None  # (N, D)
        self.class_centers: Optional[Dict[int, torch.Tensor]] = None  # 类中心特征
        
        # =====  动态计算的数据特性（用于压缩决策）=====
        self.data_complexity: float = 0.7
        self.feature_sparsity: float = 0.0  # 特征稀疏度（影响稀疏化压缩）
        self.inter_class_similarity: float = 0.6  # 类间相似度
        
        # =====  =====
        self.recent_compression_ratios: List[float] = []
        self.recent_accuracy_losses: List[float] = []
    
    def update_from_infer(self, synthetic_info: Dict, synthetic_features: torch.Tensor):
        """
         核心方法1：从INFER模块接收输出并更新上下文
        这是INFER → 压缩的数据流连接点
        """
        # 更新基本特征S'
         # 处理synthetic_info可能是字典或其他类型的情况
        if isinstance(synthetic_info, dict):
           self.infer_K = synthetic_info['K', 5]
           self.infer_D = synthetic_info['D', 512]
           self.infer_sigma = synthetic_info['sigma', 0.1]
           self.infer_diversity = synthetic_info['diversity', 0.5]
        else:
            # 如果synthetic_info是对象，尝试获取其属性
            self.infer_K = getattr(synthetic_info, 'K', 5)
            self.infer_D = getattr(synthetic_info, 'D', 512)
            self.infer_sigma = getattr(synthetic_info, 'sigma', 0.1)
            self.infer_diversity = getattr(synthetic_info, 'diversity', 0.5)
        # 保存实际的合成特征
        # 保存实际的合成特征
        if synthetic_features is not None:
            self.synthetic_features = synthetic_features.detach()
        elif isinstance(synthetic_info, dict) and 'features' in synthetic_info:
            self.synthetic_features = synthetic_info['features'].detach()
        
        #  动态分析特征属性（影响压缩决策），我感觉这些属性的公式还有待提升
        #  动态分析特征属性（影响压缩决策），我感觉这些属性的公式还有待提升
        if self.synthetic_features is not None:
            with torch.no_grad():
                # 1. 计算特征稀疏度（0值比例）
                self.feature_sparsity = (self.synthetic_features.abs() < 1e-3).float().mean().item()
                
                # 2. 更新数据复杂度（基于特征方差）
                self.data_complexity = min(self.synthetic_features.var().item() / 10.0, 1.0)
                
                # 3. 更新类间相似度（使用infer_diversity的补数）
                self.inter_class_similarity = 1.0 - self.infer_diversity
        else:
            # 如果没有特征数据，使用合理的默认值
            self.feature_sparsity = 0.1
            self.data_complexity = 0.5
            self.inter_class_similarity = 1.0 - (self.infer_diversity or 0.5)
        #with torch.no_grad():
            # 1. 计算特征稀疏度（0值比例）
            #self.feature_sparsity = (synthetic_features.abs() < 1e-3).float().mean().item()
            
            # 2. 更新数据复杂度（基于特征方差）
            #self.data_complexity = min(synthetic_features.var().item() / 10.0, 1.0)
            
            # 3. 更新类间相似度（使用infer_diversity的补数）
            #self.inter_class_similarity = 1.0 - self.infer_diversity
        
        print(f"[上下文更新] INFER特征注入:")
        print(f"  - K={self.infer_K}, D={self.infer_D}")
        print(f"  - σ={self.infer_sigma:.3f}, V={self.infer_diversity:.3f}")
        print(f"  - 特征稀疏度={self.feature_sparsity:.3f}")
        print(f"  - 数据复杂度={self.data_complexity:.3f}")
    
    def update_from_compression(self, compression_ratio: float, accuracy_loss: float):
        """
         核心方法2：从压缩层接收性能反馈
        这是压缩 → INFER的反馈连接点
        """
        self.recent_compression_ratios.append(compression_ratio)
        self.recent_accuracy_losses.append(accuracy_loss)
        
        # 保留最近10次记录
        if len(self.recent_compression_ratios) > 10:
            self.recent_compression_ratios.pop(0)
            self.recent_accuracy_losses.pop(0)
    
    def to_infer_feature_vector(self) -> torch.Tensor:
        """为INFER层LinUCB生成特征向量（不包含INFER自身特征）"""
        return torch.tensor([
            1.0,  # bias
            float(self.num_classes),
            self.inter_class_similarity,
            self.data_complexity,
            self.tensor_cores_util,
            self.memory_bandwidth,
            self.target_compression_rate
        ], dtype=torch.float32)
    
    def to_compression_feature_vector(self) -> torch.Tensor:
        """
        为压缩层LinUCB生成特征向量（包含INFER特征S'）
        这是INFER影响压缩决策的关键通道
        """
        base_features = [
            1.0,  # bias
            float(self.num_classes),
            self.inter_class_similarity,
            self.data_complexity,
            self.tensor_cores_util,
            self.memory_bandwidth,
            self.target_compression_rate
        ]
        
        #  添加INFER特征（如果已生成）
        if self.infer_K is not None:
            base_features.extend([
                float(self.infer_K),
                float(self.infer_D),
                self.infer_sigma,
                self.infer_diversity,
                self.feature_sparsity  #  新增：影响稀疏化压缩选择
            ])
        else:
            # INFER未运行时填充默认值
            base_features.extend([5.0, 512.0, 0.3, 0.5, 0.0])
        
        return torch.tensor(base_features, dtype=torch.float32)
    
    def get_compression_hint(self) -> str:
        """
         核心方法3：基于INFER特征给出压缩建议
        体现INFER对压缩决策的直接影响
        """
        if self.infer_sigma is None:
           return "未知"
    
    # 获取当前特征值，使用合理的默认值
        current_sigma = self.infer_sigma or 0.1
        current_sparsity = self.feature_sparsity or 0.0
        current_diversity = self.infer_diversity or 0.5
    
        hints = []
    
    # 根据不同特征组合动态生成建议
        if current_sigma > 0.5:
           hints.append("高方差")
        elif current_sigma < 0.2:
           hints.append("低方差")
        else:
           hints.append("中等方差")
        
        if current_sparsity > 0.4:
          hints.append("高稀疏")
        elif current_sparsity > 0.1:
          hints.append("中等稀疏")
        else:
          hints.append("低稀疏")
        
        if current_diversity < 0.3:
           hints.append("低多样性")
        elif current_diversity > 0.7:
           hints.append("高多样性")
        else:
           hints.append("中等多样性")
    
    # 根据特征组合推荐算法类别
        recommendations = []
        if current_sigma > 0.5:
           recommendations.extend(["FP16", "TernGrad", "BHT"])
        elif current_sparsity > 0.4:
           recommendations.extend(["DGC", "TopK", "2:4稀疏"])
        elif current_diversity < 0.3:
           recommendations.extend(["INT8", "NewINCA", "Enhanced BHT"])
        else:
           recommendations.extend(["FP16", "BHT", "Enhanced BHT"])
    
    # 去重并限制推荐数量
        recommendations = list(dict.fromkeys(recommendations))[:3]
    
        return f"{', '.join(hints)}→推荐{', '.join(recommendations)}"


# ========== 2. 增强的INFEROptimizer（感知压缩层反馈）==========
class CompressionAwareINFEROptimizer:
    """
    压缩感知的INFER优化器
    创新：根据压缩层的性能反馈调整INFER策略
    """
    
    def __init__(self, 
                 infer_pipeline: INFERPipeline,
                 integrated_context: IntegratedContext,
                 alpha: float = 0.5,
                 discount_gamma: float = 0.98):
        
        self.infer_pipeline = infer_pipeline
        self.context = integrated_context
        self.alpha = alpha
        self.discount_gamma = discount_gamma
        
        # INFER动作空间（带压缩友好性标记）
        self.actions = [
            {'K': 5, 'ufc_arch': 'resnet18', 'ufc_alpha': 0.1, 'mixup_beta': 0.2, 'M': 3,
             'compression_friendly': 0.8},  #  对压缩的友好度
            {'K': 10, 'ufc_arch': 'resnet34', 'ufc_alpha': 0.05, 'mixup_beta': 0.4, 'M': 5,
             'compression_friendly': 0.6},  # 更多子集→更复杂→压缩困难
            {'K': 8, 'ufc_arch': 'efficientnet', 'ufc_alpha': 0.08, 'mixup_beta': 0.3, 'M': 4,
             'compression_friendly': 0.7},
        ]
        
        # LinUCB状态
        dim = self.context.to_infer_feature_vector().numel()
        self.A = [torch.eye(dim) for _ in self.actions]
        self.b = [torch.zeros(dim) for _ in self.actions]
        
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
    
    def select_action(self) -> Tuple[int, Dict]:
        """选择INFER动作"""
        x = self.context.to_infer_feature_vector()
        scores = []
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
            theta = A_inv @ b
            
            mean = (theta @ x).item()
            ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
            
            #  考虑动作的压缩友好度
            compression_bonus = self.actions[i]['compression_friendly'] * 0.2
            
            # 如果最近压缩效果差，增加对压缩友好动作的偏好
            if len(self.context.recent_accuracy_losses) > 3:
                avg_loss = np.mean(self.context.recent_accuracy_losses[-3:])
                if avg_loss > 0.05:  # 精度损失超过5%
                    compression_bonus *= 2.0
            
            scores.append(mean + ucb + compression_bonus)
        
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
        
        return action_idx, self.actions[action_idx]
    
    def update(self, reward: float):
        """更新LinUCB（奖励来自联合反馈）"""
        if self.last_action_idx is None:
            return
        
        a_idx = self.last_action_idx
        x = self.last_context
        
        for i in range(len(self.A)):
            self.A[i].mul_(self.discount_gamma)
            self.b[i].mul_(self.discount_gamma)
        
        self.A[a_idx].add_(torch.outer(x, x))
        self.b[a_idx].add_(x * float(reward))
    
    def generate_synthetic_data(self, 
                                 original_data: torch.Tensor,
                                 original_labels: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
         生成合成数据并自动更新上下文
        体现INFER → 压缩的数据流
        """
        # 执行INFER流程
        synthetic_features, synthetic_info = self.infer_pipeline.generate_synthetic_data(
            original_data,
            original_labels,
            n_synthetic_samples=500
        )
        
        # 立即更新集成上下文
        self.context.update_from_infer(synthetic_info)
        
        return synthetic_features, synthetic_info


# ========== 3. 增强的CompressionSelector（感知INFER特征）==========
class INFERAwareCompressionSelector:
    """
    INFER感知的压缩选择器
    创新：基于INFER生成的特征S'动态调整压缩策略
    """
    
    def __init__(self,
                 integrated_context: IntegratedContext,
                 alpha: float = 0.5,
                 discount_gamma: float = 0.98):
        
        self.context = integrated_context
        self.alpha = alpha
        self.discount_gamma = discount_gamma
        
        # 压缩动作空间（带INFER特征适配性标记）
        self.actions = [
            {'type': 'fp16', 'kernel_size': 3, 
             'good_for_high_variance': True,   # 适合高方差数据
             'good_for_sparse': False},
            
            {'type': 'int8', 'kernel_size': 3,
             'good_for_high_variance': False,  # 不适合高方差
             'good_for_sparse': False},
            
            {'type': '2:4_sparse', 'kernel_size': 5,
             'good_for_high_variance': False,
             'good_for_sparse': True},         # 适合稀疏特征
            
            {'type': 'topk', 'sparsity': 0.01,
             'good_for_high_variance': True,
             'good_for_sparse': True},
        ]
        
        # LinUCB状态（特征维度=12，包含INFER特征）
        dim = self.context.to_compression_feature_vector().numel()
        self.A = [torch.eye(dim) for _ in self.actions]
        self.b = [torch.zeros(dim) for _ in self.actions]
        
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
    
    def select_action(self) -> Tuple[int, Dict]:
        """
        基于INFER特征S'选择压缩算法
        体现INFER对压缩决策的直接影响
        """
        x = self.context.to_compression_feature_vector()
        scores = []
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
            theta = A_inv @ b
            
            mean = (theta @ x).item()
            ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
            
            # 基于INFER特征动态调整得分
            infer_bonus = 0.0
            action = self.actions[i]
            
            # 规则1：高方差数据避免激进量化
            if self.context.infer_sigma is not None and self.context.infer_sigma > 0.4:
                if action.get('good_for_high_variance', False):
                    infer_bonus += 0.5
                elif action['type'] == 'int8':
                    infer_bonus -= 1.0  # 强惩罚INT8
            
            # 规则2：高稀疏度推荐稀疏化压缩
            if self.context.feature_sparsity > 0.3:
                if action.get('good_for_sparse', False):
                    infer_bonus += 0.8
            
            # 规则3：低多样性可激进压缩
            if self.context.infer_diversity is not None and self.context.infer_diversity < 0.3:
                if action['type'] == 'int8':
                    infer_bonus += 0.3
            
            scores.append(mean + ucb + infer_bonus)
        
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
        
        print(f"[压缩选择] 基于INFER特征σ={self.context.infer_sigma:.3f}, "
              f"稀疏度={self.context.feature_sparsity:.3f} "
              f"→ 选择 {self.actions[action_idx]['type']}")
        
        return action_idx, self.actions[action_idx]
    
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




# ========== 4. 完整集成系统 ==========
class IntegratedINFERCompressionSystem:
    """
    完整的INFER + 压缩集成系统
    核心特点：INFER与压缩通过IntegratedContext深度联结
    """
    
    def __init__(self,
                 num_classes: int = 10,
                 infer_alpha: float = 0.5,
                 compress_alpha: float = 0.5,
                 device: torch.device = torch.device('cpu')):
        
        # 1. 创建集成上下文（核心连接器）
        self.context = IntegratedContext(num_classes=num_classes, device=device)
        
        # 2. 初始化INFER流程
        self.infer_pipeline = INFERPipeline(
            architecture='resnet18',
            feature_dim=512,
            num_classes=num_classes,
            K=5,
            device=device
        )
        
        # 3. 创建INFER优化器（感知压缩）
        self.infer_optimizer = CompressionAwareINFEROptimizer(
            infer_pipeline=self.infer_pipeline,
            integrated_context=self.context,
            alpha=infer_alpha
        )
        
        # 4. 创建压缩选择器（感知INFER）
        self.compression_selector = INFERAwareCompressionSelector(
            integrated_context=self.context,
            alpha=compress_alpha
        )
        
        # 性能追踪
        self.history = {
            'infer_actions': [],
            'compress_actions': [],
            'joint_rewards': []
        }
    
    def process_batch(self,
                      original_data: torch.Tensor,
                      original_labels: torch.Tensor) -> Dict:
        """
        端到端处理：完整的INFER → 压缩联结流程
        """
        print(f"\n{'='*70}")
        print("开始端到端处理")
        print('='*70)
        
        # Step 1: INFER优化层决策
        infer_action_idx, infer_params = self.infer_optimizer.select_action()
        print(f"[INFER决策] 动作{infer_action_idx}: K={infer_params['K']}, "
              f"架构={infer_params['ufc_arch']}")
        
        # 更新INFER pipeline参数
        self.infer_pipeline.update_parameters(infer_params)
        
        # Step 2: 生成合成数据（自动更新上下文）
        synthetic_features, synthetic_info = self.infer_optimizer.generate_synthetic_data(
            original_data, original_labels
        )
        
        # Step 3: 显示上下文桥梁信息
        print(f"\n[上下文桥梁] INFER → 压缩的数据传递:")
        print(f"  推荐策略: {self.context.get_compression_hint()}")
        
        # Step 4: 压缩决策层决策（基于INFER特征）
        compress_action_idx, compress_params = self.compression_selector.select_action()
        
        # Step 5: 执行压缩（简化示例）
        compressed_features = self._compress(synthetic_features, compress_params)
        
        # Step 6: 模拟性能评估
        accuracy_loss, compression_ratio = self._evaluate_performance(
            synthetic_features, compressed_features
        )
        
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
        self.history['joint_rewards'].append(joint_reward)
        
        print(f"\n[性能] 精度损失={accuracy_loss:.3f}, "
              f"压缩率={compression_ratio:.2f}, 联合奖励={joint_reward:.3f}")
        
        return {
            'synthetic_features': synthetic_features,
            'compressed_features': compressed_features,
            'infer_params': infer_params,
            'compress_params': compress_params,
            'performance': {
                'accuracy_loss': accuracy_loss,
                'compression_ratio': compression_ratio,
                'joint_reward': joint_reward
            }
        }
    
    def _compress(self, features: torch.Tensor, compress_params: Dict) -> torch.Tensor:
        """简化的压缩实现"""
        comp_type = compress_params['type']
        
        if comp_type == 'fp16':
            return features.half().float()
        elif comp_type == 'int8':
            scale = features.abs().max() / 127
            return (features / scale).clamp(-128, 127).round() * scale
        elif '2:4_sparse' in comp_type or comp_type == 'topk':
            # 2:4稀疏化
            mask = torch.rand_like(features) > 0.5
            return features * mask
        
        return features
    
    def _evaluate_performance(self, 
                               original: torch.Tensor,
                               compressed: torch.Tensor) -> Tuple[float, float]:
        """评估压缩性能"""
        # 模拟精度损失（基于MSE）
        mse = F.mse_loss(original, compressed).item()
        accuracy_loss = min(mse * 10, 0.15)  # 映射到[0, 0.15]
        
        # 计算压缩率
        compression_ratio = compressed.numel() / original.numel()
        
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
        
        # 压缩效果得分
        compress_quality = (
            0.5 * max(0, 1.0 - accuracy_loss * 10) +
            0.3 * min(100 / 100, 1.0) +  # 假设FPS=100
            0.2 * min(compression_ratio / 0.5, 1.0)
        )
        
        # 联合奖励
        return 0.6 * infer_quality + 0.4 * compress_quality


# ========== 5. 完整使用示例 ==========
if __name__ == "__main__":
    # 初始化集成系统
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(
        num_classes=10,
        infer_alpha=0.5,
        compress_alpha=0.5,
        device=device
    )
    
    # 模拟训练循环
    for batch_idx in range(5):
        print(f"\n\n{'#'*70}")
        print(f"批次 {batch_idx + 1}")
        print('#'*70)
        
        # 模拟数据
        batch_size = 64
        original_data = torch.randn(batch_size, 3, 32, 32, device=device)
        original_labels = torch.randint(0, 10, (batch_size,), device=device)
        
        # 端到端处理
        result = system.process_batch(original_data, original_labels)
        
        # 显示联结关系
        print(f"\n[联结验证]")
        print(f"  INFER特征维度: {result['synthetic_features'].shape}")
        print(f"  压缩特征维度: {result['compressed_features'].shape}")
        print(f"  上下文桥梁状态:")
        print(f"    - INFER→压缩传递的σ: {system.context.infer_sigma:.3f}")
        print(f"    - 压缩决策依据的稀疏度: {system.context.feature_sparsity:.3f}")
    
    # 打印学习曲线
    print(f"\n\n{'='*70}")
    print("训练完成！系统联结统计:")
    print(f"  平均联合奖励: {np.mean(system.history['joint_rewards']):.3f}")
    print(f"  INFER动作分布: {np.bincount(system.history['infer_actions'])}")
    print(f"  压缩动作分布: {np.bincount(system.history['compress_actions'])}")
