"""
集成训练脚本：INFER + 您的自定义压缩算法
文件位置: examples/train_single_gpu_integrated.py
"""

import sys
import os
# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import argparse
import time

# ⭐ 从compression模块导入
from compression import (
    CustomIntegratedINFERCompressionSystem,
    CompressionAlgorithmFactory
)


def get_model(net_name, num_classes=10):
    """获取模型"""
    if net_name == 'SimpleNet':
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    elif net_name == 'ResNet18':
        from torchvision.models import resnet18
        model = resnet18(num_classes=num_classes)
        return model
    elif net_name == 'ResNet50':
        from torchvision.models import resnet50
        model = resnet50(num_classes=num_classes)
        return model
    else:
        raise ValueError(f"不支持的模型: {net_name}")


def get_dataset(dataset_name, batch_size):
    """获取数据集"""
    if dataset_name == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = torchvision.datasets.MNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.MNIST(
            root='./data', train=False, download=True, transform=transform
        )
    elif dataset_name == 'CIFAR10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data/cifar/data/dir', train=True, download=True, transform=transform_train
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data/cifar/data/dir', train=False, download=True, transform=transform_test
        )
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader


def train_epoch(model, train_loader, optimizer, criterion, integrated_system, device, epoch):
    """
    训练一个epoch
    关键：集成INFER生成和梯度压缩
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # ========== INFER处理（可选：每N个batch执行一次）==========
        if batch_idx % 10 == 0:  # 每10个batch执行一次INFER
            try:
                # 使用INFER生成合成数据
                result = integrated_system.process_batch(data, target)
                
                # 可选：使用合成数据进行训练（或混合训练）
                # synthetic_features = result['synthetic_features']
                # 这里简化处理，仍使用原始数据
                
                print(f"\n[Epoch {epoch}, Batch {batch_idx}] "
                      f"INFER算法: {result['infer_params']['ufc_arch']}, "
                      f"压缩算法: {result['compress_params']['type']}, "
                      f"压缩率: {result['performance']['compression_ratio']:.3f}")
            except Exception as e:
                print(f"警告：INFER处理失败 - {e}")
        
        # ========== 标准训练流程 ==========
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        
        # ========== 梯度压缩（使用集成系统）==========
        if batch_idx % 5 == 0:  # 每5个batch压缩一次梯度
            try:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        original_shape = param.grad.shape  # 保存原始形状
                        original_dtype = param.grad.dtype
                        original_device = param.device
                    
                        # 选择压缩算法
                        _, compress_params = integrated_system.compression_selector.select_action()
                        print(f"压缩前类型: {param.grad.dtype}")
                        # 压缩梯度
                        compressed_grad, ctx = integrated_system.compression_selector.compress(
                            param.grad, compress_params
                        )
                         # 解压缩梯度，并确保数据类型和设备一致
                        decompressed_grad = integrated_system.compression_selector.decompress(
                            compressed_grad, ctx
                        )
                         #重要：恢复原始形状
                        decompressed_grad = decompressed_grad.view(original_shape)
                        # # 确保解压缩后的梯度与原始梯度具有相同的数据类型和设备
                        param.grad.data = decompressed_grad.to(
                            device=original_device, 
                            dtype=original_dtype
                        )
                        print(f"压缩后类型: {compressed_grad.dtype}")
            except Exception as e:
                print(f"警告：梯度压缩失败 - {e}")
        
        # 更新参数
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        if batch_idx % 50 == 0:
            print(f'  Batch [{batch_idx}/{len(train_loader)}] '
                  f'Loss: {loss.item():.3f} '
                  f'Acc: {100.*correct/total:.2f}%')
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def test_epoch(model, test_loader, criterion, device):
    """测试epoch"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            test_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description='集成训练：INFER + 自定义压缩算法')
    parser.add_argument('--net', type=str, default='ResNet18', 
                        help='模型架构 (SimpleNet, ResNet18, ResNet50)')
    parser.add_argument('--dataset', type=str, default='CIFAR10', 
                        help='数据集 (MNIST, CIFAR10)')
    parser.add_argument('--epochs', type=int, default=10, 
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=64, 
                        help='批次大小')
    parser.add_argument('--base-lr', type=float, default=0.001, 
                        help='学习率')
    parser.add_argument('--infer-alpha', type=float, default=0.5, 
                        help='INFER的LinUCB探索参数')
    parser.add_argument('--compress-alpha', type=float, default=0.5, 
                        help='压缩的LinUCB探索参数')
    parser.add_argument('--device', type=str, default='cuda', 
                        help='计算设备 (cuda, cpu)')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据集
    print(f"\n加载数据集: {args.dataset}")
    train_loader, test_loader = get_dataset(args.dataset, args.batch_size)
    
    # 创建模型
    print(f"\n创建模型: {args.net}")
    num_classes = 10
    model = get_model(args.net, num_classes=num_classes)
    model = model.to(device)
    
    # 计算典型参数维度（用于初始化压缩算法）
    typical_param_size = 0
    for param in model.parameters():
        typical_param_size = max(typical_param_size, param.numel())
    print(f"最大参数维度: {typical_param_size}")
    
    # ========== 初始化集成系统 ==========
    print(f"\n初始化INFER+压缩集成系统...")
    integrated_system = CustomIntegratedINFERCompressionSystem(
        num_classes=num_classes,
        d=typical_param_size,
        infer_alpha=args.infer_alpha,
        compress_alpha=args.compress_alpha,
        device=device
    )
    
    print(f"可用压缩算法: {list(integrated_system.compressors.keys())}")
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=args.base_lr)
    criterion = nn.CrossEntropyLoss()
    
    # 训练循环
    print(f"\n开始训练 {args.epochs} 个epoch...")
    print("="*70)
    
    best_acc = 0.0
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch}/{args.epochs}")
        print('='*70)
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, 
            integrated_system, device, epoch
        )
        
        # 测试
        test_loss, test_acc = test_epoch(
            model, test_loader, criterion, device
        )
        
        # 打印结果
        print(f"\n[Epoch {epoch}] 训练 - Loss: {train_loss:.3f}, Acc: {train_acc:.2f}%")
        print(f"[Epoch {epoch}] 测试 - Loss: {test_loss:.3f}, Acc: {test_acc:.2f}%")
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), f'best_model_{args.net}_{args.dataset}.pth')
            print(f"✓ 保存最佳模型 (Acc: {best_acc:.2f}%)")
        
        # 打印算法使用统计
        if len(integrated_system.history['compress_algorithms']) > 0:
            from collections import Counter
            algo_counts = Counter(integrated_system.history['compress_algorithms'])
            print(f"\n[压缩算法统计]")
            for algo, count in algo_counts.most_common():
                print(f"  {algo}: {count}次 ({100*count/len(integrated_system.history['compress_algorithms']):.1f}%)")
    
    # 最终统计
    print(f"\n{'='*70}")
    print("训练完成！")
    print('='*70)
    print(f"最佳测试精度: {best_acc:.2f}%")
    print(f"平均联合奖励: {sum(integrated_system.history['joint_rewards'])/len(integrated_system.history['joint_rewards']):.3f}")
    
    # 打印最终算法使用分布
    if len(integrated_system.history['compress_algorithms']) > 0:
        from collections import Counter
        algo_counts = Counter(integrated_system.history['compress_algorithms'])
        print(f"\n[最终压缩算法分布]")
        for algo, count in algo_counts.most_common():
            percentage = 100 * count / len(integrated_system.history['compress_algorithms'])
            print(f"  {algo:15s}: {count:4d}次 ({percentage:5.1f}%)")


if __name__ == '__main__':
    main()

