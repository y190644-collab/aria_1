"""
INFER模块实现：UFC（Uniform Feature Compression）+ MixUp

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from pic import NeuralLayerVisualizer


# ========== 1. UFC特征提取器 ==========
class UFCFeatureExtractor(nn.Module):
    """
    Uniform Feature Compression：将输入数据映射到统一的特征空间
    支持多种网络架构作为特征提取backbone
    """
    
    def __init__(self, 
                 architecture: str = 'resnet18',
                 feature_dim: int = 512,
                 num_classes: int = 10,
                 pretrained: bool = False):
        """
        参数：
        - architecture: 特征提取backbone：'resnet18', 'resnet34', 'efficientnet'等
        - feature_dim: 输出特征维度D
        - num_classes: 类别数量
        - pretrained: 是否使用预训练权重
        """
        super().__init__()
        self.architecture = architecture
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        # 构建backbone
        if architecture == 'resnet18':
            from torchvision.models import resnet18
            backbone = resnet18(pretrained=pretrained)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()  # 移除分类层
        
        elif architecture == 'resnet34':
            from torchvision.models import resnet34
            backbone = resnet34(pretrained=pretrained)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()
        
        elif architecture == 'efficientnet':
            from torchvision.models import efficientnet_b0
            backbone = efficientnet_b0(pretrained=pretrained)
            in_features = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
        
        else:
            raise ValueError(f"不支持的架构: {architecture}")
        
        self.backbone = backbone
        
        # 特征投影层：将backbone输出映射到统一维度
        self.feature_projector = nn.Sequential(
            nn.Linear(in_features, feature_dim),
            nn.ReLU(),
            nn.BatchNorm1d(feature_dim),
            nn.Dropout(0.3)
        )
        #关键修改：将原来只遍历 self.backbone.modules() 改为遍历 self.modules()，这样也会包括 feature_projector 中的 BatchNorm1d 层。
        #这样修改后，无论是backbone中的BatchNorm层还是feature_projector中的BatchNorm1d层都会被设置为评估模式，从而避免在处理单一样本时出现错误。
       # 冻结BatchNorm层，防止在小批量或单一样本时出错
        for module in self.modules():
           if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
               module.eval()
               module.track_running_stats = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        输入：x (B, C, H, W)
        输出：特征向量 (B, D)
        """
        features = self.backbone(x)
        features = self.feature_projector(features)
        return F.normalize(features, p=2, dim=1)  # L2归一化


# ========== 2. 数据集拆分器 ==========
class DatasetPartitioner:
    """
    将数据集按类别拆分为K个子集
    支持多种拆分策略
    """
    
    def __init__(self, 
                 K: int = 5,
                 strategy: str = 'class_balanced'):
        """
        参数：
        - K: 子集数量
        - strategy: 拆分策略
            - 'class_balanced': 每个子集包含所有类别，类别均衡
            - 'class_disjoint': 每个子集包含不同类别（类别不相交）
            - 'random': 随机拆分
        """
        self.K = K
        self.strategy = strategy
    
    def partition(self, 
                  data: torch.Tensor, 
                  labels: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        执行拆分
        返回：[(subset1_data, subset1_labels), (subset2_data, subset2_labels), ...]
        """
        num_classes = len(torch.unique(labels))
        
        if self.strategy == 'class_balanced':
            return self._partition_class_balanced(data, labels, num_classes)
        elif self.strategy == 'class_disjoint':
            return self._partition_class_disjoint(data, labels, num_classes)
        else:  # random
            return self._partition_random(data, labels)
    
    def _partition_class_balanced(self, data, labels, num_classes):
        """类别均衡拆分：每个子集包含所有类别"""
        subsets = [[] for _ in range(self.K)]
        subset_labels = [[] for _ in range(self.K)]
        
        # 按类别分组
        for c in range(num_classes):
            class_mask = labels == c
            class_data = data[class_mask]
            class_labels = labels[class_mask]
            
            # 将当前类别的数据均匀分配到K个子集
            n_per_subset = len(class_data) // self.K
            for k in range(self.K):
                start_idx = k * n_per_subset
                end_idx = (k + 1) * n_per_subset if k < self.K - 1 else len(class_data)
                
                subsets[k].append(class_data[start_idx:end_idx])
                subset_labels[k].append(class_labels[start_idx:end_idx])
        
        # 合并每个子集的数据
        result = []
        for k in range(self.K):
            subset_data = torch.cat(subsets[k], dim=0)
            subset_label = torch.cat(subset_labels[k], dim=0)
            result.append((subset_data, subset_label))
        
        return result
    
    def _partition_class_disjoint(self, data, labels, num_classes):
        """类别不相交拆分：每个子集包含不同类别"""
        classes_per_subset = num_classes // self.K
        result = []
        
        for k in range(self.K):
            start_class = k * classes_per_subset
            end_class = (k + 1) * classes_per_subset if k < self.K - 1 else num_classes
            
            # 选择当前子集的类别
            mask = torch.zeros_like(labels, dtype=torch.bool)
            for c in range(start_class, end_class):
                mask |= (labels == c)
            
            subset_data = data[mask]
            subset_label = labels[mask]
            result.append((subset_data, subset_label))
        
        return result
    
    def _partition_random(self, data, labels):
        """随机拆分"""
        indices = torch.randperm(len(data))
        n_per_subset = len(data) // self.K
        
        result = []
        for k in range(self.K):
            start_idx = k * n_per_subset
            end_idx = (k + 1) * n_per_subset if k < self.K - 1 else len(data)
            
            subset_indices = indices[start_idx:end_idx]
            subset_data = data[subset_indices]
            subset_label = labels[subset_indices]
            result.append((subset_data, subset_label))
        
        return result


# ========== 3. UFC特征生成器 ==========
class UFCFeatureGenerator:
    """
    使用UFC提取器生成每个类别的统一特征
    并计算类内方差σ和类间多样性V
    """
    
    def __init__(self, 
                 ufc_extractor: UFCFeatureExtractor,
                 alpha: float = 0.1,
                 device: torch.device = torch.device('cpu')):
        """
        参数：
        - ufc_extractor: UFC特征提取器
        - alpha: 特征平滑系数（用于优化类内特征）
        - device: 计算设备
        """
        self.ufc_extractor = ufc_extractor
        self.alpha = alpha
        self.device = device
        self.ufc_extractor.to(device)
        self.ufc_extractor.eval()
    
    def generate_class_features(self, 
                                 subsets: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict:
        """
        为每个子集生成类别特征
        返回：{
            'class_centers': {class_id: feature_vector},  # 类中心
            'class_variance': float,  # 类内方差σ
            'inter_class_diversity': float  # 类间多样性V
        }
        """
        all_class_features = defaultdict(list)
        
        # Step 1: 提取所有样本的特征
        with torch.no_grad():
            for subset_data, subset_labels in subsets:
                subset_data = subset_data.to(self.device)
                subset_labels = subset_labels.to(self.device)
                
                # 提取特征
                features = self.ufc_extractor(subset_data)
                
                # 按类别分组
                for c in torch.unique(subset_labels):
                    class_mask = subset_labels == c
                    class_features = features[class_mask]
                    all_class_features[int(c.item())].append(class_features)
        
        # Step 2: 计算每个类别的中心特征（均值 + α优化）
        class_centers = {}
        class_variances = []
        
        for class_id, feature_list in all_class_features.items():
            # 合并所有子集中该类别的特征
            combined_features = torch.cat(feature_list, dim=0)
            
            # 计算类中心（均值）
            class_center = combined_features.mean(dim=0)
            
            # 应用平滑（降低噪声）
            class_center = class_center * (1 - self.alpha) + \
                          torch.randn_like(class_center) * self.alpha * 0.01
            class_center = F.normalize(class_center, p=2, dim=0)
            
            class_centers[class_id] = class_center
            
            # 计算类内方差σ
            variance = ((combined_features - class_center) ** 2).mean().item()
            class_variances.append(variance)
        
        # Step 3: 计算类间多样性V（类中心的余弦相似度）
        center_vectors = torch.stack(list(class_centers.values()))
        similarity_matrix = torch.mm(center_vectors, center_vectors.t())
        
        # 去除对角线（自身相似度为1）
        mask = torch.eye(len(class_centers), device=self.device).bool()
        inter_class_similarities = similarity_matrix[~mask]
        
        # 多样性 = 1 - 平均相似度
        inter_class_diversity = 1.0 - inter_class_similarities.mean().item()
        
        return {
            'class_centers': class_centers,
            'class_variance': float(np.mean(class_variances)),
            'inter_class_diversity': inter_class_diversity
        }


# ========== 4. MixUp数据增强 ==========
class MixUpAugmenter:
    """
    MixUp数据增强：在特征空间生成过渡样本
    支持多架构平均（M个架构的特征融合）
    """
    
    def __init__(self, 
                 beta: float = 0.2,
                 M: int = 3,
                 device: torch.device = torch.device('cpu')):
        """
        参数：
        - beta: MixUp的Beta分布参数
        - M: 多架构平均数量
        - device: 计算设备
        """
        self.beta = beta
        self.M = M
        self.device = device
    
    def mixup_features(self, 
                       class_centers: Dict[int, torch.Tensor],
                       n_samples_per_pair: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        在类中心之间生成MixUp过渡样本
        
        返回：
        - mixed_features: (N, D) 混合特征
        - mixed_labels: (N,) 混合标签（软标签）
        """
        class_ids = list(class_centers.keys())
        num_classes = len(class_ids)

        if num_classes == 0:
            raise ValueError("MixUpAugmenter: class_centers不能为空")

        if num_classes == 1:
            single_center = F.normalize(class_centers[class_ids[0]], p=2, dim=0)
            mixed_features = single_center.unsqueeze(0)
            soft_label = torch.ones(1, device=self.device)
            return mixed_features, soft_label.unsqueeze(0)

        n_samples_per_pair = max(1, n_samples_per_pair)
        mixed_features_list = []
        mixed_labels_list = []
        
        # 遍历所有类别对
        for i in range(num_classes):
            for j in range(i + 1, num_classes):
                class_i_center = class_centers[class_ids[i]]
                class_j_center = class_centers[class_ids[j]]
                
                # 生成n_samples_per_pair个混合样本
                for _ in range(n_samples_per_pair):
                    # 从Beta分布采样混合系数
                    lam = np.random.beta(self.beta, self.beta)
                    
                    # MixUp公式：x_mixed = λ * x_i + (1 - λ) * x_j
                    mixed_feature = lam * class_i_center + (1 - lam) * class_j_center
                    mixed_feature = F.normalize(mixed_feature, p=2, dim=0)
                    
                    mixed_features_list.append(mixed_feature)
                    
                    # 软标签（one-hot混合）
                    soft_label = torch.zeros(num_classes, device=self.device)
                    soft_label[i] = lam
                    soft_label[j] = 1 - lam
                    mixed_labels_list.append(soft_label)
        
        mixed_features = torch.stack(mixed_features_list)
        mixed_labels = torch.stack(mixed_labels_list)
        
        return mixed_features, mixed_labels
    
    def multi_architecture_average(self, 
                                    features_list: List[torch.Tensor]) -> torch.Tensor:
        """
        多架构特征平均（用于M个不同UFC架构的融合）
        
        参数：
        - features_list: [features_arch1, features_arch2, ..., features_archM]
        
        返回：
        - averaged_features: 平均后的特征
        """
        assert len(features_list) == self.M, f"期望{self.M}个架构，但收到{len(features_list)}个"
        
        # 简单平均（可扩展为加权平均）
        stacked_features = torch.stack(features_list, dim=0)
        averaged_features = stacked_features.mean(dim=0)
        
        return F.normalize(averaged_features, p=2, dim=1)


# ========== 5. 完整INFER流程整合器 ==========
class INFERPipeline:
    """
    完整的INFER流程：整合数据拆分、UFC特征提取、MixUp增强
    """
    
    def __init__(self, 
                 architecture: str = 'resnet18',
                 feature_dim: int = 512,
                 num_classes: int = 10,
                 K: int = 5,
                 partition_strategy: str = 'class_balanced',
                 ufc_alpha: float = 0.1,
                 mixup_beta: float = 0.2,
                 M: int = 3,
                 device: torch.device = torch.device('cpu'),
                 enable_visualization: bool = True,
                 save_path: str = r"D:\data\a.Sin-research\paper\ICDCS2026\pic"):
        """
        初始化INFER流程的所有组件
        """
        self.device = device
        self.num_classes = num_classes
        self.enable_visualization = enable_visualization
        
# 初始化可视化工具
        if enable_visualization:
            self.visualizer = NeuralLayerVisualizer(save_path)
            self.neural_visualizer = NeuralLayerVisualizer(save_path)  # 新增：神经网络层可视化
        
        
        # 1. 数据拆分器
        self.partitioner = DatasetPartitioner(K=K, strategy=partition_strategy)
        
        # 2. UFC特征提取器
        self.ufc_extractor = UFCFeatureExtractor(
            architecture=architecture,
            feature_dim=feature_dim,
            num_classes=num_classes
        )
        
        # 3. UFC特征生成器
        self.feature_generator = UFCFeatureGenerator(
            ufc_extractor=self.ufc_extractor,
            alpha=ufc_alpha,
            device=device
        )
        
        # 4. MixUp增强器
        self.mixup_augmenter = MixUpAugmenter(
            beta=mixup_beta,
            M=M,
            device=device
        )
        # 存储历史数据用于可视化
        self.history = {
            'synthetic_info': [],
            'compression_ratios': [],
            'accuracy_losses': []
        }
    def visualize_neural_layers(self, sample_data: torch.Tensor):
        """执行神经网络层可视化"""
        if not self.enable_visualization:
            return
        
        print("[可视化] 开始神经网络层可视化...")
        
# 只选择卷积层和池化层进行特征图可视化
        conv_layers = []
        for name, module in self.ufc_extractor.named_modules():
            if isinstance(module, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
               conv_layers.append(name)
    
        print(f"[可视化] 找到 {len(conv_layers)} 个卷积/池化层: {conv_layers}")
        
        # 1. 可视化层权重分布
        layer_names = [
            'backbone.conv1',
            'backbone.layer1.0.conv1',
            'backbone.layer1.0.conv2',
            'backbone.layer2.0.conv1',
            'backbone.layer2.0.conv2',
            'feature_projector.0'  # 线性投影层
        ]
        self.neural_visualizer.visualize_layer_weights(self.ufc_extractor, layer_names)
        
        # 2. 可视化卷积滤波器
        self.neural_visualizer.visualize_conv_filters(self.ufc_extractor, 'backbone.conv1')
        
        # 3. 可视化特征图 - 只使用卷积层，避免全连接层
        if conv_layers:
        # 选择前几个卷积层进行特征图可视化
          feature_map_layers = conv_layers[:4]  # 只取前4个卷积层
          print(f"[可视化] 选择以下层进行特征图可视化: {feature_map_layers}")
        
          try:
             self.neural_visualizer.visualize_feature_maps(
                self.ufc_extractor, sample_data, feature_map_layers, max_maps=16
             )
          except Exception as e:
            print(f"[警告] 特征图可视化失败: {e}")
            print("[可视化] 跳过特征图可视化，继续执行其他可视化")
        else:
          print("[可视化] 没有找到卷积层，跳过特征图可视化")
    
    # 4. 可视化批归一化统计
        self.neural_visualizer.visualize_batch_norm_stats(self.ufc_extractor)
    
    # 5. 可视化激活函数
        self.neural_visualizer.visualize_activation_functions(self.ufc_extractor)
    
    # 6. 可视化梯度流（需要训练过程，这里使用模拟数据）
    # 检查是否处于训练模式，如果没有则跳过
        if hasattr(self, 'training_mode') and self.training_mode:
           try:
            # 创建模拟目标和损失函数
              sample_target = torch.randint(0, self.num_classes, (sample_data.shape[0],))
              loss_fn = nn.CrossEntropyLoss()
            
              self.neural_visualizer.visualize_gradient_flow(
                self.ufc_extractor, sample_data, sample_target, loss_fn
              )
           except Exception as e:
            print(f"[警告] 梯度流可视化失败: {e}")
        else:
            print("[可视化] 未处于训练模式，跳过梯度流可视化")
    
        print("[可视化] 神经网络层可视化完成")
    
    def generate_synthetic_data(self, 
                                 original_data: torch.Tensor,
                                 original_labels: torch.Tensor,
                                 n_synthetic_samples: int = 1000) -> Tuple[torch.Tensor, Dict]:
        """
        ⭐ 核心方法：生成合成数据
        
        参数：
        - original_data: 原始数据 (N, C, H, W)
        - original_labels: 原始标签 (N,)
        - n_synthetic_samples: 生成的合成样本数量
        
        返回：
        - synthetic_features: (n_synthetic_samples, D) 合成特征
        - synthetic_info: {'K', 'D', 'sigma', 'diversity'} 合成数据特征S'
        """
        
        # Step 1: 数据集拆分
        subsets = self.partitioner.partition(original_data, original_labels)
        print(f"[INFER] 数据集已拆分为 {len(subsets)} 个子集")
        
        # Step 2: UFC特征提取
        class_feature_info = self.feature_generator.generate_class_features(subsets)
        class_centers = class_feature_info['class_centers']
        print(f"[INFER] UFC特征提取完成，特征维度={list(class_centers.values())[0].shape[0]}")
        
        # Step 3: MixUp生成过渡样本
        n_samples_per_pair = n_synthetic_samples // (self.num_classes * (self.num_classes - 1) // 2)
        synthetic_features, synthetic_labels = self.mixup_augmenter.mixup_features(
            class_centers, n_samples_per_pair=n_samples_per_pair
        )
        print(f"[INFER] MixUp生成 {synthetic_features.shape[0]} 个合成样本")
        
# Step 4: 执行可视化
        if self.enable_visualization:
            # 使用部分样本进行可视化
            sample_data = original_data[:4]  # 使用前4个样本
            
            # 执行神经网络层可视化
            self.visualize_neural_layers(sample_data)
            
            # 原有的INFER可视化
            with torch.no_grad():
                sample_features = self.ufc_extractor(original_data[:100])
                
            print("[可视化] 跳过部分可视化方法（方法未实现）")
            
            #self.visualizer.plot_feature_space_evolution(
            #    sample_features, class_centers, synthetic_features[:100]
           # )
            #self.visualizer.plot_mixup_process(class_centers)
            #self.visualizer.plot_layer_activations(self.ufc_extractor, sample_data)
            #self.visualizer.plot_performance_metrics(class_feature_info, self.history)
        
        # Step 4: 构造返回的特征字典S'
        synthetic_info = {
            'K': len(subsets),
            'D': synthetic_features.shape[1],
            'sigma': class_feature_info['class_variance'],
            'diversity': class_feature_info['inter_class_diversity']
        }
        # 保存历史数据
        self.history['synthetic_info'].append(synthetic_info)
        
        return synthetic_features, synthetic_info
    
    def update_parameters(self, action_params: Dict):
        """
        根据LinUCB的动作更新INFER参数
        
        参数示例：
        action_params = {
            'K': 8,
            'ufc_arch': 'resnet34',
            'ufc_alpha': 0.05,
            'mixup_beta': 0.3,
            'M': 4
        }
        """
        # 更新数据拆分
        if 'K' in action_params:
            self.partitioner.K = action_params['K']
        
        # 更新UFC架构（需重建提取器）
        if 'ufc_arch' in action_params:
            new_arch = action_params['ufc_arch']
            if new_arch != self.ufc_extractor.architecture:
                print(f"[INFER] 切换UFC架构: {self.ufc_extractor.architecture} -> {new_arch}")
                self.ufc_extractor = UFCFeatureExtractor(
                    architecture=new_arch,
                    feature_dim=self.ufc_extractor.feature_dim,
                    num_classes=self.num_classes
                )
                self.feature_generator.ufc_extractor = self.ufc_extractor
        
        # 更新UFC alpha
        if 'ufc_alpha' in action_params:
            self.feature_generator.alpha = action_params['ufc_alpha']
        
        # 更新MixUp beta
        if 'mixup_beta' in action_params:
            self.mixup_augmenter.beta = action_params['mixup_beta']
        
        # 更新多架构数量M
        if 'M' in action_params:
            self.mixup_augmenter.M = action_params['M']


# ========== 6. 使用示例 ==========
if __name__ == "__main__":
    # 模拟CIFAR-10数据
    batch_size = 128
    original_data = torch.randn(batch_size, 3, 32, 32)
    original_labels = torch.randint(0, 10, (batch_size,))
    
    # 初始化INFER流程
    infer_pipeline = INFERPipeline(
        architecture='resnet18',
        feature_dim=512,
        num_classes=10,
        K=5,
        partition_strategy='class_balanced',
        ufc_alpha=0.1,
        mixup_beta=0.2,
        M=3,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        enable_visualization=True,
        save_path=r"D:\data\a.Sin-research\paper\ICDCS2026\pic"
    )
    
    # 生成合成数据
    synthetic_features, synthetic_info = infer_pipeline.generate_synthetic_data(
        original_data, 
        original_labels,
        n_synthetic_samples=500
    )
    
    print("\n[结果]")
    print(f"合成特征shape: {synthetic_features.shape}")
    print(f"合成数据特征S': {synthetic_info}")
    print(f"可视化图片已保存到: {infer_pipeline.visualizer.save_path}")
    
    # 模拟LinUCB动作更新参数
    new_action_params = {
        'K': 8,
        'ufc_arch': 'resnet34',
        'ufc_alpha': 0.05,
        'mixup_beta': 0.3,
        'M': 4
    }
    infer_pipeline.update_parameters(new_action_params)
    
    # 重新生成
    synthetic_features_v2, synthetic_info_v2 = infer_pipeline.generate_synthetic_data(
        original_data, 
        original_labels,
        n_synthetic_samples=500
    )
    print(f"\n更新参数后的合成数据特征S': {synthetic_info_v2}")
    
    # 显示保存的图片文件列表
    import glob
    saved_images = glob.glob(os.path.join(r"D:\data\a.Sin-research\paper\ICDCS2026\pic", "*.png"))
    print(f"\n生成的图片文件:")
    for img_path in sorted(saved_images):
        print(f"  - {os.path.basename(img_path)}")
