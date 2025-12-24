import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from typing import Dict, List, Tuple, Optional
import os

class NeuralLayerVisualizer:
    """神经网络层可视化与分析工具"""
    
    def __init__(self, save_path: str = r"D:\data\a.Sin-research\paper\ICDCS2026\pic"):
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文显示
        plt.rcParams['axes.unicode_minus'] = False
        sns.set_style("whitegrid")
    
    def visualize_layer_weights(self, model: nn.Module, layer_names: List[str]):
        """可视化指定层的权重分布"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, layer_name in enumerate(layer_names[:6]):  # 最多显示6个子图
            try:
                layer = dict(model.named_modules())[layer_name]
                if hasattr(layer, 'weight') and layer.weight is not None:
                    weights = layer.weight.data.cpu().numpy().flatten()
                    
                    # 只显示部分数据点避免过密
                    if len(weights) > 1000:
                        weights = np.random.choice(weights, 1000)
                    
                    axes[idx].hist(weights, bins=50, alpha=0.7, color='skyblue')
                    axes[idx].set_title(f'{layer_name}权重分布', fontsize=10)
                    axes[idx].set_xlabel('权重值')
                    axes[idx].set_ylabel('频数')
                    
                    # 添加统计信息
                    mean_val = np.mean(weights)
                    std_val = np.std(weights)
                    axes[idx].axvline(mean_val, color='red', linestyle='--', 
                                     label=f'均值: {mean_val:.3f}')
                    axes[idx].axvline(mean_val + std_val, color='orange', linestyle=':', 
                                     label=f'±1σ: {std_val:.3f}')
                    axes[idx].axvline(mean_val - std_val, color='orange', linestyle=':')
                    axes[idx].legend(fontsize=8)
                else:
                    axes[idx].text(0.5, 0.5, f'{layer_name}\n无权重参数', 
                                  ha='center', va='center', transform=axes[idx].transAxes)
                    axes[idx].set_title(f'{layer_name}', fontsize=10)
            except KeyError:
                axes[idx].text(0.5, 0.5, f'未找到层: {layer_name}', 
                              ha='center', va='center', transform=axes[idx].transAxes)
                axes[idx].set_title(f'层未找到', fontsize=10)
        
        # 隐藏多余的子图
        for idx in range(len(layer_names), 6):
            axes[idx].set_visible(False)
        
        plt.suptitle('神经网络层权重分布', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_path, '07_layer_weights_distribution.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_conv_filters(self, model: nn.Module, conv_layer_name: str = 'backbone.conv1'):
        """可视化卷积层滤波器"""
        try:
            conv_layer = dict(model.named_modules())[conv_layer_name]
            if not isinstance(conv_layer, nn.Conv2d):
                print(f"警告: {conv_layer_name} 不是卷积层")
                return
            
            filters = conv_layer.weight.data.cpu().numpy()
            num_filters = filters.shape[0]
            
            # 计算合适的网格大小
            grid_size = int(np.ceil(np.sqrt(num_filters)))
            
            fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
            axes = axes.ravel()
            
            for i in range(grid_size * grid_size):
                if i < num_filters:
                    # 获取第i个滤波器
                    filt = filters[i]
                    
                    # 如果是多通道滤波器，取第一个通道或计算平均值
                    if filt.shape[0] > 1:
                        filt = np.mean(filt, axis=0)
                    
                    # 归一化到[0,1]范围
                    filt_min, filt_max = np.min(filt), np.max(filt)
                    if filt_max - filt_min > 0:
                        filt = (filt - filt_min) / (filt_max - filt_min)
                    
                    axes[i].imshow(filt, cmap='viridis')
                    axes[i].set_title(f'Filter {i}', fontsize=8)
                    axes[i].axis('off')
                else:
                    axes[i].set_visible(False)
            
            plt.suptitle(f'{conv_layer_name} 卷积滤波器可视化', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(self.save_path, '08_convolution_filters.png'), 
                       dpi=300, bbox_inches='tight')
            plt.show()
            
        except KeyError:
            print(f"错误: 未找到卷积层 {conv_layer_name}")
    
    def visualize_feature_maps(self, model: nn.Module, input_tensor: torch.Tensor, 
                              layer_names: List[str], max_maps: int = 16):
        """可视化指定层的特征图"""
        # 注册钩子获取特征图
        activations = {}
        
        def get_activation(name):
            def hook(model, input, output):
                activations[name] = output.detach()
            return hook
        
        hooks = []
        for name in layer_names:
            try:
                layer = dict(model.named_modules())[name]
                hook = layer.register_forward_hook(get_activation(name))
                hooks.append(hook)
            except KeyError:
                print(f"警告: 未找到层 {name}")
        
        # 前向传播
        model.eval()
        with torch.no_grad():
            _ = model(input_tensor)
        
        # 移除钩子
        for hook in hooks:
            hook.remove()
        
        # 可视化每个层的特征图
        for layer_name in layer_names:
            if layer_name not in activations:
                continue
                
            activation = activations[layer_name]
            
            # 添加形状检查
            print(f"[调试] 层 {layer_name} 的激活形状: {activation.shape}")
        
        # 检查激活是否为空或形状不正确
            if activation.numel() == 0 or len(activation.shape) < 3:
               print(f"[警告] 跳过层 {layer_name}，无效的激活形状: {activation.shape}")
               continue
            num_maps = activation.shape[1]  # 通道数
            
            # 限制显示的特征图数量
            display_maps = min(num_maps, max_maps)
            
            # 计算合适的网格大小
            grid_size = int(np.ceil(np.sqrt(display_maps)))
            
            fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
            axes = axes.ravel()
            
            # 选择要显示的特征图
            if num_maps > max_maps:
                # 选择激活值方差最大的特征图
                variances = []
                for i in range(num_maps):
                    map_data = activation[0, i].cpu().numpy()
                    variances.append(np.var(map_data))
                
                # 按方差排序并选择前max_maps个
                selected_indices = np.argsort(variances)[-max_maps:]
            else:
                selected_indices = range(num_maps)
            
            for idx, map_idx in enumerate(selected_indices):
                try:
                    feature_map = activation[0, map_idx].cpu().numpy()
        
        # 检查特征图形状
                    if feature_map.ndim < 2:
                       print(f"[警告] 跳过特征图 {map_idx}，形状 {feature_map.shape} 不是二维")
                       continue
            
        # 如果特征图是一维的，尝试重塑为二维
                    if feature_map.ndim == 1:
            # 尝试找到合适的二维形状
                       size = int(np.sqrt(feature_map.size))
                       if size * size == feature_map.size:
                          feature_map = feature_map.reshape(size, size)
                       else:
                         print(f"[警告] 无法将一维特征图 {map_idx} 重塑为二维，大小: {feature_map.size}")
                         continue
        
        # 归一化
                    f_min, f_max = np.min(feature_map), np.max(feature_map)
                    if f_max - f_min > 0:
                       feature_map = (feature_map - f_min) / (f_max - f_min)
        
                    axes[idx].imshow(feature_map, cmap='hot')
                    axes[idx].set_title(f'Map {map_idx}', fontsize=8)
                    axes[idx].axis('off')
                except Exception as e:
                    print(f"[错误] 处理特征图 {map_idx} 时出错: {e}")
                    continue
            
            # 隐藏多余的子图
            for idx in range(len(selected_indices), grid_size * grid_size):
                axes[idx].set_visible(False)
            
            plt.suptitle(f'{layer_name} 特征图可视化', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(self.save_path, f'09_{layer_name}_feature_maps.png'), 
                       dpi=300, bbox_inches='tight')
            plt.show()
    
    def visualize_gradient_flow(self, model: nn.Module, input_tensor: torch.Tensor, 
                               target: torch.Tensor, loss_fn: nn.Module):
        """可视化梯度流（需要先进行反向传播）"""
        # 清零梯度
        model.zero_grad()
        
        # 前向传播
        output = model(input_tensor)
        loss = loss_fn(output, target)
        
        # 反向传播
        loss.backward()
        
        # 收集梯度信息
        gradients = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.data.cpu().numpy().flatten()
        
        # 可视化梯度分布
        plt.figure(figsize=(12, 6))
        
        # 选择前10个层的梯度进行可视化
        layer_names = list(gradients.keys())[:10]
        grad_values = [gradients[name] for name in layer_names]
        
        # 创建箱线图
        plt.boxplot(grad_values, labels=layer_names)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('梯度值')
        plt.title('各层梯度分布箱线图', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_path, '10_gradient_distribution.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # 可视化梯度范数
        grad_norms = {name: np.linalg.norm(grad) for name, grad in gradients.items()}
        
        plt.figure(figsize=(12, 6))
        names = list(grad_norms.keys())[:15]  # 只显示前15个层
        norms = [grad_norms[name] for name in names]
        
        plt.bar(range(len(names)), norms, color='lightcoral')
        plt.xticks(range(len(names)), names, rotation=45, ha='right')
        plt.ylabel('梯度范数')
        plt.title('各层梯度范数', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_path, '11_gradient_norms.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_batch_norm_stats(self, model: nn.Module):
        """可视化批归一化层的统计信息"""
        bn_layers = []
        bn_means = []
        bn_vars = []
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                bn_layers.append(name)
                if module.running_mean is not None:
                    bn_means.append(module.running_mean.mean().item())
                else:
                    bn_means.append(0)
                
                if module.running_var is not None:
                    bn_vars.append(module.running_var.mean().item())
                else:
                    bn_vars.append(0)
        
        if not bn_layers:
            print("模型中没有批归一化层")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 绘制运行均值
        ax1.bar(range(len(bn_layers)), bn_means, color='lightblue')
        ax1.set_xticks(range(len(bn_layers)))
        ax1.set_xticklabels(bn_layers, rotation=45, ha='right')
        ax1.set_ylabel('运行均值')
        ax1.set_title('批归一化层运行均值', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 绘制运行方差
        ax2.bar(range(len(bn_layers)), bn_vars, color='lightcoral')
        ax2.set_xticks(range(len(bn_layers)))
        ax2.set_xticklabels(bn_layers, rotation=45, ha='right')
        ax2.set_ylabel('运行方差')
        ax2.set_title('批归一化层运行方差', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_path, '12_batch_norm_stats.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_activation_functions(self, model: nn.Module, input_range: Tuple[float, float] = (-5, 5)):
        """可视化激活函数"""
        # 收集模型中的激活函数
        activations = {}
        for name, module in model.named_modules():
            if isinstance(module, (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.LeakyReLU, nn.ELU)):
                activations[name] = module
        
        if not activations:
            print("模型中没有激活函数层")
            return
        
        # 生成输入值
        x = np.linspace(input_range[0], input_range[1], 1000)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, (name, activation) in enumerate(list(activations.items())[:6]):
            # 计算激活函数输出
            if isinstance(activation, nn.ReLU):
                y = np.maximum(0, x)
                title = 'ReLU'
            elif isinstance(activation, nn.Sigmoid):
                y = 1 / (1 + np.exp(-x))
                title = 'Sigmoid'
            elif isinstance(activation, nn.Tanh):
                y = np.tanh(x)
                title = 'Tanh'
            elif isinstance(activation, nn.LeakyReLU):
                y = np.where(x > 0, x, 0.01 * x)
                title = 'LeakyReLU (α=0.01)'
            elif isinstance(activation, nn.ELU):
                y = np.where(x > 0, x, np.exp(x) - 1)
                title = 'ELU'
            else:
                y = x
                title = 'Identity'
            
            axes[idx].plot(x, y, linewidth=2)
            axes[idx].set_title(f'{name}\n{title}', fontsize=10)
            axes[idx].set_xlabel('输入')
            axes[idx].set_ylabel('输出')
            axes[idx].grid(True, alpha=0.3)
            axes[idx].axhline(0, color='black', linewidth=0.5)
            axes[idx].axvline(0, color='black', linewidth=0.5)
        
        # 隐藏多余的子图
        for idx in range(len(activations), 6):
            axes[idx].set_visible(False)
        
        plt.suptitle('模型中的激活函数', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_path, '13_activation_functions.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()