"""
双LinUCB协同优化系统：INFER模块 + 压缩算法选择的端到端实现
核心设计：上下文共享池 → 双层LinUCB决策 → 联合反馈闭环
"""
import os
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time

# ========== 1. 上下文共享池 ==========
@dataclass
class SharedContext:
    """统一的上下文信息池，供双LinUCB共享"""
    # 数据特性
    num_classes: int
    inter_class_similarity: float  # 类间余弦相似度
    data_complexity: float  # 数据复杂度指标
    
    # 硬件/通信约束
    tensor_cores_util: float  # Tensor Cores利用率 [0,1]
    memory_bandwidth: float  # 显存带宽 GB/s
    target_compression_rate: float  # 目标压缩率
    
    # INFER输出的合成数据特征S' (由LinUCB1生成)
    infer_K: Optional[int] = None  # 子集划分数量
    infer_D: Optional[int] = None  # UFC特征维度
    infer_sigma: Optional[float] = None  # 类内特征方差
    infer_diversity: Optional[float] = None  # 过渡特征多样性V
    
    def to_feature_vector(self, for_infer: bool = True) -> torch.Tensor:
        """转换为LinUCB特征向量"""
        base_features = [
            1.0,  # bias
            float(self.num_classes),
            self.inter_class_similarity,
            self.data_complexity,
            self.tensor_cores_util,
            self.memory_bandwidth,
            self.target_compression_rate
        ]
        
        if not for_infer and self.infer_K is not None:
            # 压缩层需要额外的INFER特征
            base_features.extend([
                float(self.infer_K),
                float(self.infer_D),
                self.infer_sigma,
                self.infer_diversity
            ])
        
        return torch.tensor(base_features, dtype=torch.float32)


# ========== 2. INFER优化层 (LinUCB1) ==========
class INFEROptimizer:
    """
    使用LinUCB动态选择INFER参数：
    - 数据集拆分策略K
    - UFC网络架构组合
    - UFC超参数α/学习率
    - MixUp的β值与多架构平均数量M
    """
    
    def __init__(self, alpha: float = 0.5, discount_gamma: float = 0.98):
        self.alpha = alpha
        self.discount_gamma = discount_gamma
        
        # 动作空间定义
        self.actions = [
            {'K': 5, 'ufc_arch': 'resnet18', 'ufc_alpha': 0.1, 'mixup_beta': 0.2, 'M': 3},
            {'K': 10, 'ufc_arch': 'resnet34', 'ufc_alpha': 0.05, 'mixup_beta': 0.4, 'M': 5},
            {'K': 8, 'ufc_arch': 'efficientnet', 'ufc_alpha': 0.08, 'mixup_beta': 0.3, 'M': 4},
            # 可扩展更多动作
        ]
        
        # LinUCB状态：每个动作维护 (A, b)
        dim = 7  # 特征维度（见SharedContext.to_feature_vector(for_infer=True)）
        self.A = [torch.eye(dim) for _ in self.actions]
        self.b = [torch.zeros(dim) for _ in self.actions]
        
        # 跟踪历史选择
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
    
    def select_action(self, context: SharedContext) -> Tuple[int, Dict]:
        """LinUCB动作选择"""
        x = context.to_feature_vector(for_infer=True)
        scores = []
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
            theta = A_inv @ b
            
            # LinUCB得分：预期收益 + 探索奖励
            mean = (theta @ x).item()
            ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
            scores.append(mean + ucb)
        
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
        
        return action_idx, self.actions[action_idx]
    
    def update(self, reward: float):
        """更新LinUCB模型"""
        if self.last_action_idx is None:
            return
        
        a_idx = self.last_action_idx
        x = self.last_context
        
        # 应用折扣因子（处理非平稳性）
        for i in range(len(self.A)):
            self.A[i].mul_(self.discount_gamma)
            self.b[i].mul_(self.discount_gamma)
        
        # 更新选中动作的统计量
        self.A[a_idx].add_(torch.outer(x, x))
        self.b[a_idx].add_(x * float(reward))
    
    def generate_synthetic_data(self, action_params: Dict, 
                                original_data: torch.Tensor,
                                original_labels: torch.Tensor = None) -> Tuple[torch.Tensor, Dict]:
        """
        ⭐ 执行完整的INFER数据合成流程
        集成UFC（Uniform Feature Compression）+ MixUp
        
        参数：
        - action_params: LinUCB选择的INFER参数 {'K', 'ufc_arch', 'ufc_alpha', 'mixup_beta', 'M'}
        - original_data: 原始输入数据 (N, C, H, W)
        - original_labels: 原始标签 (N,)，如果为None则自动生成
        
        返回：
        - synthetic_data: 合成的特征数据 (M, D)
        - synthetic_features: 合成数据特征S' {'K', 'D', 'sigma', 'diversity'}
        """
        # 如果没有提供标签，生成伪标签（用于测试）
        if original_labels is None:
            original_labels = torch.randint(0, 10, (original_data.shape[0],))
        
        # 初始化或更新INFER流程（根据action_params）
        if not hasattr(self, '_infer_pipeline'):
            from compression.infer_module_0 import INFERPipeline
            self._infer_pipeline = INFERPipeline(
                architecture=action_params.get('ufc_arch', 'resnet18'),
                feature_dim=512,
                num_classes=10,  # 需根据实际数据集设置
                K=action_params['K'],
                partition_strategy='class_balanced',
                ufc_alpha=action_params.get('ufc_alpha', 0.1),
                mixup_beta=action_params.get('mixup_beta', 0.2),
                M=action_params.get('M', 3),
                device=original_data.device
            )
        else:
            # 更新现有pipeline的参数
            self._infer_pipeline.update_parameters(action_params)
        
        # 执行完整的INFER流程
        synthetic_data, synthetic_features = self._infer_pipeline.generate_synthetic_data(
            original_data,
            original_labels,
            n_synthetic_samples=500  # 可配置
        )
        
        return synthetic_data, synthetic_features


# ========== 3. 压缩决策层 (LinUCB2) ==========
class CompressionSelector:
    """
    使用LinUCB动态选择压缩算法：
    - FP16/INT8量化
    - 2:4结构化稀疏
    - 配套卷积核尺寸调整
    """
    
    def __init__(self, alpha: float = 0.5, discount_gamma: float = 0.98):
        self.alpha = alpha
        self.discount_gamma = discount_gamma
        
        # 动作空间：压缩算法组合
        self.actions = [
            {'type': 'fp16', 'kernel_size': 3},
            {'type': 'int8', 'kernel_size': 3},
            {'type': '2:4_sparse', 'kernel_size': 5},
            {'type': 'fp16+2:4_sparse', 'kernel_size': 3},
        ]
        
        # LinUCB状态（特征维度=11，包含INFER特征）
        dim = 11
        self.A = [torch.eye(dim) for _ in self.actions]
        self.b = [torch.zeros(dim) for _ in self.actions]
        
        self.last_action_idx: Optional[int] = None
        self.last_context: Optional[torch.Tensor] = None
    
    def select_action(self, context: SharedContext) -> Tuple[int, Dict]:
        """LinUCB压缩算法选择"""
        x = context.to_feature_vector(for_infer=False)  # 包含INFER特征
        scores = []
        
        for i, (A, b) in enumerate(zip(self.A, self.b)):
            A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
            theta = A_inv @ b
            
            mean = (theta @ x).item()
            ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
            
            # 对已知稳定算法的偏好（可选）
            if self.actions[i]['type'] in ['fp16', 'int8']:
                mean += 0.5  # 轻微奖励稳定算法
            
            scores.append(mean + ucb)
        
        action_idx = int(np.argmax(scores))
        self.last_action_idx = action_idx
        self.last_context = x
        
        return action_idx, self.actions[action_idx]
    
    def update(self, reward: float):
        """更新LinUCB模型"""
        if self.last_action_idx is None:
            return
        
        a_idx = self.last_action_idx
        x = self.last_context
        
        for i in range(len(self.A)):
            self.A[i].mul_(self.discount_gamma)
            self.b[i].mul_(self.discount_gamma)
        
        self.A[a_idx].add_(torch.outer(x, x))
        self.b[a_idx].add_(x * float(reward))
    
    def compress_data(self, data: torch.Tensor, action_params: Dict) -> torch.Tensor:
        """执行数据压缩（简化示例）"""
        comp_type = action_params['type']
        
        if comp_type == 'fp16':
            return data.half()
        elif comp_type == 'int8':
            # 简化量化
            scale = data.abs().max() / 127
            return (data / scale).clamp(-128, 127).to(torch.int8)
        elif '2:4_sparse' in comp_type:
            # 简化2:4稀疏化
            mask = torch.rand_like(data) > 0.5
            return data * mask
        
        return data


# ========== 4. 反馈调度器 ==========
class FeedbackScheduler:
    """
    采集性能指标并生成联合收益：
    总收益 = ω₁×INFER质量得分 + ω₂×压缩效果得分
    """
    
    def __init__(self, w1: float = 0.6, w2: float = 0.4):
        self.w1 = w1  # INFER权重
        self.w2 = w2  # 压缩权重
    
    def compute_infer_quality(self, synthetic_features: Dict) -> float:
        """
        评估INFER生成的合成数据质量
        基于S'特性计算（K, D, σ, V）
        """
        K = synthetic_features['K']
        D = synthetic_features['D']
        sigma = synthetic_features['sigma']
        diversity = synthetic_features['diversity']
        
        # 归一化得分：更高的D和diversity，更低的sigma更好
        score = (
            0.3 * min(K / 10.0, 1.0) +  # K适中即可
            0.3 * min(D / 1024.0, 1.0) +  # 特征维度
            0.2 * (1.0 - sigma) +  # 低方差好
            0.2 * diversity  # 高多样性好
        )
        return score
    
    def compute_compression_quality(self, 
                                     accuracy_loss: float,
                                     fps: float,
                                     compression_ratio: float,
                                     target_ratio: float) -> float:
        """
        评估压缩效果：精度-效率-压缩率权衡
        """
        # 精度损失惩罚（假设阈值5%）
        acc_penalty = max(0, (accuracy_loss - 0.05) * 10)
        
        # FPS收益（归一化到[0,1]，假设目标100 FPS）
        fps_score = min(fps / 100.0, 1.0)
        
        # 压缩率达标奖励
        ratio_score = min(compression_ratio / target_ratio, 1.0)
        
        score = (
            0.5 * (1.0 - acc_penalty) +
            0.3 * fps_score +
            0.2 * ratio_score
        )
        return max(score, 0.0)
    
    def generate_joint_reward(self,
                               synthetic_features: Dict,
                               accuracy_loss: float,
                               fps: float,
                               compression_ratio: float,
                               target_ratio: float) -> Tuple[float, float]:
        """
        生成联合收益，分别反馈给两层LinUCB
        返回：(infer_reward, compression_reward)
        """
        infer_quality = self.compute_infer_quality(synthetic_features)
        comp_quality = self.compute_compression_quality(
            accuracy_loss, fps, compression_ratio, target_ratio
        )
        
        # 联合收益
        joint_reward = self.w1 * infer_quality + self.w2 * comp_quality
        
        # 分离反馈：INFER收益同时考虑自身质量和对压缩的影响
        infer_reward = joint_reward  # INFER影响全局
        compression_reward = joint_reward  # 压缩也影响全局
        
        return infer_reward, compression_reward


# ========== 5. 端到端协同系统 ==========
class DualLinUCBSystem:
    """完整的双LinUCB协同优化系统"""
    
    def __init__(self, 
                 infer_alpha: float = 0.5,
                 compress_alpha: float = 0.5,
                 w1: float = 0.6,
                 w2: float = 0.4):
        self.infer_optimizer = INFEROptimizer(alpha=infer_alpha)
        self.compression_selector = CompressionSelector(alpha=compress_alpha)
        self.feedback_scheduler = FeedbackScheduler(w1=w1, w2=w2)
        
        # 性能追踪
        self.history = {
            'infer_rewards': [],
            'compress_rewards': [],
            'joint_rewards': []
        }
    
    def process_batch(self, 
                      original_data: torch.Tensor,
                      context: SharedContext,
                      true_accuracy: float = 0.95) -> Dict:
        """
        端到端处理单批数据的完整流程
        """
        # Step 1: INFER优化层决策
        infer_action_idx, infer_params = self.infer_optimizer.select_action(context)
        print(f"[INFER] 选择动作 {infer_action_idx}: K={infer_params['K']}, "
              f"UFC={infer_params['ufc_arch']}, β={infer_params['mixup_beta']}")
        
        # Step 2: 生成合成数据及特征S'
        synthetic_data, synthetic_features = self.infer_optimizer.generate_synthetic_data(
            infer_params, original_data
        )
        
        # Step 3: 更新上下文池（注入INFER特征）
        context.infer_K = synthetic_features['K']
        context.infer_D = synthetic_features['D']
        context.infer_sigma = synthetic_features['sigma']
        context.infer_diversity = synthetic_features['diversity']
        
        # Step 4: 压缩决策层决策
        compress_action_idx, compress_params = self.compression_selector.select_action(context)
        print(f"[压缩] 选择动作 {compress_action_idx}: {compress_params['type']}")
        
        # Step 5: 执行压缩
        compressed_data = self.compression_selector.compress_data(
            synthetic_data, compress_params
        )
        
        # Step 6: 模拟性能采集（实际应从真实训练获取）
        accuracy_loss = np.random.uniform(0.01, 0.08)  # 模拟精度损失
        fps = np.random.uniform(60, 120)  # 模拟FPS
        compression_ratio = compressed_data.numel() / synthetic_data.numel()
        
        print(f"[性能] 精度损失={accuracy_loss:.3f}, FPS={fps:.1f}, "
              f"压缩率={compression_ratio:.2f}")
        
        # Step 7: 生成联合收益并反馈
        infer_reward, compress_reward = self.feedback_scheduler.generate_joint_reward(
            synthetic_features,
            accuracy_loss,
            fps,
            compression_ratio,
            context.target_compression_rate
        )
        
        # Step 8: 更新两层LinUCB
        self.infer_optimizer.update(infer_reward)
        self.compression_selector.update(compress_reward)
        
        # 记录历史
        self.history['infer_rewards'].append(infer_reward)
        self.history['compress_rewards'].append(compress_reward)
        self.history['joint_rewards'].append(
            self.feedback_scheduler.w1 * infer_reward + 
            self.feedback_scheduler.w2 * compress_reward
        )
        
        return {
            'infer_params': infer_params,
            'compress_params': compress_params,
            'synthetic_features': synthetic_features,
            'performance': {
                'accuracy_loss': accuracy_loss,
                'fps': fps,
                'compression_ratio': compression_ratio
            },
            'rewards': {
                'infer': infer_reward,
                'compress': compress_reward
            }
        }


# ========== 6. 使用示例 ==========
if __name__ == "__main__":
    # 初始化系统
    system = DualLinUCBSystem(
        infer_alpha=0.5,
        compress_alpha=0.5,
        w1=0.6,  # INFER权重
        w2=0.4   # 压缩权重
    )
    
    # 模拟10批数据的训练流程
    for batch_idx in range(10):
        print(f"\n{'='*60}")
        print(f"批次 {batch_idx + 1}")
        print('='*60)
        
        # 模拟原始数据
        original_data = torch.randn(32, 3, 224, 224)  # batch_size=32
        
        # 构造上下文（实际应从系统动态采集）
        context = SharedContext(
            num_classes=10,
            inter_class_similarity=0.6,
            data_complexity=0.7,
            tensor_cores_util=0.8,
            memory_bandwidth=900.0,
            target_compression_rate=0.5
        )
        
        # 执行端到端处理
        result = system.process_batch(original_data, context)
        
        print(f"\n[总结] INFER收益={result['rewards']['infer']:.3f}, "
              f"压缩收益={result['rewards']['compress']:.3f}")
    
    # 打印学习曲线
    print(f"\n{'='*60}")
    print("训练完成！收益趋势：")
    print(f"平均INFER收益: {np.mean(system.history['infer_rewards']):.3f}")
    print(f"平均压缩收益: {np.mean(system.history['compress_rewards']):.3f}")
    print(f"平均联合收益: {np.mean(system.history['joint_rewards']):.3f}")
