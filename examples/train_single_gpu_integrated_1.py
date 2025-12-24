"""
集成训练脚本：INFER + 您的自定义压缩算法（修复版）
文件位置: examples/train_single_gpu_integrated.py

主要修复：
1. 添加超时保护和错误处理
2. 修复 DGC 内存溢出问题
3. 添加训练进度监控
4. 优化压缩流程，避免卡死
"""
# 在文件开头添加 Windows 特定配置
import platform
if platform.system() == "Windows":
    # Windows 下的特殊设置
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决 OpenMP 冲突
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"     # 更好的错误调试

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import argparse
import time
import traceback
from collections import deque,Counter
from compression.tensor_core_dual_linucb import TensorCoreMonitor
from compression import (
    CustomIntegratedINFERCompressionSystem,
    CompressionAlgorithmFactory
)

# 🔥 导入诊断工具
from compression.debug_training import (
    fix_training_system,
    TrainingMonitor,
    diagnose_compression_issue,
    print_compressor_stats
)


# ============================================================================
# 训练监控器
# ============================================================================
class TrainingMonitor:
    """监控训练进度，检测卡死"""
    def __init__(self, max_stuck_time=120):
        self.max_stuck_time = max_stuck_time
        self.last_update = time.time()
        self.batch_count = 0
        self.last_batch = -1
        self.compression_times = deque(maxlen=100)
        
    def update(self, batch_idx):
        """更新进度"""
        self.last_update = time.time()
        self.batch_count += 1
        self.last_batch = batch_idx
    
    def record_compression_time(self, elapsed):
        """记录压缩时间"""
        self.compression_times.append(elapsed)
    
    def check_stuck(self):
        """检查是否卡死"""
        elapsed = time.time() - self.last_update
        if elapsed > self.max_stuck_time:
            print(f"\n⚠️  [卡死警告] 训练已卡住 {elapsed:.1f}秒，上一个batch={self.last_batch}")
            return True
        return False
    
    def get_avg_compression_time(self):
        """获取平均压缩时间"""
        if len(self.compression_times) == 0:
            return 0.0
        # 过滤掉 None 值
        valid_times = [t for t in self.compression_times if t is not None]
        if len(valid_times) == 0:
           return 0.0
        return sum(valid_times) / len(valid_times)
    
    def get_stats(self):
        """获取统计"""
        return {
            'batch_count': self.batch_count,
            'last_batch': self.last_batch,
            'time_since_update': time.time() - self.last_update,
            'avg_compression_time': self.get_avg_compression_time()
        }


# ============================================================================
# 修复压缩器
# ============================================================================
def patch_compressors(integrated_system):
    """为压缩器添加安全保护"""
    print("\n" + "="*70)
    print("应用压缩器安全补丁")
    print("="*70)
    
    # 修复 DGC
    if 'dgc' in integrated_system.compressors:
        dgc = integrated_system.compressors['dgc']
        original_compress = dgc.compress
        original_decompress = dgc.decompress
        
        def safe_dgc_compress(tensor, name, info=None):
            compressed, ctx = original_compress(tensor, name, info)
            # 🔥 强制修正维度信息
            ctx['d'] = tensor.numel()
            ctx['orig_shape'] = list(tensor.shape)
            if 'size' in ctx:
                del ctx['size']
            return compressed, ctx
        
        def safe_dgc_decompress(compressed, ctx):
            # 🔥 验证维度
            if 'orig_shape' in ctx:
                expected_d = 1
                for dim in ctx['orig_shape']:
                    expected_d *= dim
                if ctx.get('d', -1) != expected_d or expected_d > 100_000_000:
                    print(f"⚠️  DGC维度异常: d={ctx.get('d')}, expected={expected_d}")
                    ctx['d'] = min(expected_d, 50_000_000)
            
            try:
                return original_decompress(compressed, ctx)
            except Exception as e:
                print(f"⚠️  DGC解压缩失败: {e}")
                return compressed
        
        dgc.compress = safe_dgc_compress
        dgc.decompress = safe_dgc_decompress
        print("✅ DGC 补丁已应用")
    
    # 修复所有压缩器的 ctx
    for name, compressor in integrated_system.compressors.items():
        if name == 'dgc':
            continue
        
        original_compress = compressor.compress
        
        def make_safe_compress(comp_name, orig_func):
            def safe_compress(tensor, name, info=None):
                try:
                    compressed, ctx = orig_func(tensor, name, info)
                    # 统一使用 orig_shape
                    if 'size' in ctx and 'orig_shape' not in ctx:
                        ctx['orig_shape'] = list(ctx['size'])
                    return compressed, ctx
                except Exception as e:
                    print(f"⚠️  {comp_name} 压缩失败: {e}")
                    return tensor, {'error': True, 'orig_shape': list(tensor.shape)}
            return safe_compress
        
        compressor.compress = make_safe_compress(name, original_compress)
    
    print("✅ 所有压缩器补丁已应用")
    print("="*70 + "\n")


# ============================================================================
# 模型和数据集
# ============================================================================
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
            root='./data/cifar/data/dir', train=True, download=False, transform=transform_train
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data/cifar/data/dir', train=False, download=False, transform=transform_test
        )
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    if platform.system() == "Windows":
        num_workers = 0  # Windows 下多进程加载可能有问题
        pin_memory = False
    else:
        num_workers = 2
        pin_memory = True
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=pin_memory  # Windows 下设为 False
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory
	)
    #train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    #test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, test_loader


# ============================================================================
# 训练和测试函数
# ============================================================================
def train_epoch(model, train_loader, optimizer, criterion, integrated_system, 
                device, epoch, monitor, compress_interval=5):
    """
    训练一个epoch（修复版）
    
    主要改进：
    1. 添加超时检测
    2. 安全的梯度压缩流程
    3. 详细的进度显示
    4. 错误恢复机制
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    # 统计信息
    compress_success = 0
    compress_fail = 0
    compress_skip = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        try:
            # 🔥 检查是否卡死
            if monitor.check_stuck():
                print(f"⚠️  强制跳过 batch {batch_idx}")
                monitor.update(batch_idx)
                compress_skip += 1
                continue
            
            data, target = data.to(device), target.to(device)
            
            # ========== INFER处理（可选：每10个batch执行一次）==========
            if batch_idx % 10 == 0:
                try:
                    result = integrated_system.process_batch(data, target)
                    
                    if batch_idx % 50 == 0:  # 减少日志输出
                        print(f"\n[Epoch {epoch}, Batch {batch_idx}] "
                              f"INFER算法: {result['infer_params']['ufc_arch']}, "
                              f"压缩算法: {result['compress_params']['type']}, "
                              f"压缩率: {result['performance']['compression_ratio']:.3f}")
                except Exception as e:
                    if batch_idx % 50 == 0:
                        print(f"⚠️  INFER处理失败 (Batch {batch_idx}): {e}")
            
            # ========== 标准训练流程 ==========
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # ========== 安全的梯度压缩 ==========
            if batch_idx % compress_interval == 0:
                compress_start = time.time()
                compressed_count = 0
                compress_elapsed = None  # 初始化为 None
                
                try:
                    # 选择压缩算法
                    _, compress_params = integrated_system.compression_selector.select_action()
                    compress_algo = compress_params.get('type', 'unknown')
                    
                    # 🔥 添加单层压缩超时（5秒）
                    for name, param in model.named_parameters():
                        if param.grad is None:
                            continue
                        
                        # 单层超时检测
                        layer_start = time.time()
                        if time.time() - compress_start > 10:
                            print(f"⚠️  梯度压缩总时间超过10秒，跳过剩余层")
                            compress_skip += 1
                            break
                        
                        try:
                            # 保存原始信息
                            original_shape = param.grad.shape
                            original_dtype = param.grad.dtype
                            original_device = param.grad.device
                            
                            # 压缩
                            compressed_grad, ctx = integrated_system.compression_selector.compress(
                                param.grad, compress_params
                            )
                            
                            # 解压缩
                            decompressed_grad = integrated_system.compression_selector.decompress(
                                compressed_grad, ctx
                            )
                            
                            # 🔥 安全的形状恢复
                            if decompressed_grad.numel() != param.grad.numel():
                                print(f"⚠️  {name}: 元素数量不匹配 "
                                      f"({decompressed_grad.numel()} vs {param.grad.numel()})")
                                continue
                            
                            decompressed_grad = decompressed_grad.view(original_shape)
                            param.grad.data = decompressed_grad.to(
                                device=original_device, 
                                dtype=original_dtype
                            )
                            
                            compressed_count += 1
                            
                            # 单层超时警告
                            layer_time = time.time() - layer_start
                            if layer_time > 2.0:
                                print(f"⚠️  {name} 压缩耗时 {layer_time:.2f}秒")
                        
                        except Exception as e:
                            print(f"⚠️  压缩 {name} 失败: {e}")
                            compress_fail += 1
                            continue
                    
                    # 记录压缩时间
                    compress_time_end = time.time()
                    compress_elapsed = compress_time_end - compress_start
        
        # 确保 compress_elapsed 不是 None
                    if compress_elapsed is not None:
                       monitor.record_compression_time(compress_elapsed)
                    
                    if compressed_count > 0:
                        compress_success += 1
                    
                    # 详细日志（每50个batch）
                    if batch_idx % 50 == 0 and compressed_count > 0:
                       if compress_elapsed is not None:
                          print(f"  [压缩] 算法={compress_algo}, "
                                f"层数={compressed_count}, "
                                f"耗时={compress_elapsed:.3f}秒")
                       else:
                          print(f"  [压缩] 算法={compress_algo}, "
                                f"层数={compressed_count}, "
                                f"耗时=未知")
                
                except Exception as e:
                    print(f"⚠️  梯度压缩失败 (Batch {batch_idx}): {e}")
                    import traceback
                    traceback.print_exc()  # 打印详细堆栈信息
                    compress_fail += 1
            
            # 🔥 无论压缩是否成功，都要更新参数
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # 🔥 更新监控器
            monitor.update(batch_idx)
            
            # 进度显示（每10个batch）
            if batch_idx % 10 == 0:
                avg_compress_time = monitor.get_avg_compression_time()
                print(f'  ✅ Batch [{batch_idx:4d}/{len(train_loader)}] '
                      f'Loss: {loss.item():.3f} '
                      f'Acc: {100.*correct/total:.2f}% '
                      f'AvgCompTime: {avg_compress_time:.3f}s')
        
        except Exception as e:
            print(f"\n❌ Batch {batch_idx} 失败: {e}")
            traceback.print_exc()
            monitor.update(batch_idx)
            compress_fail += 1
            continue
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    # 打印epoch统计
    print(f"\n{'='*70}")
    print(f"Epoch {epoch} 压缩统计:")
    print(f"  成功: {compress_success}, 失败: {compress_fail}, 跳过: {compress_skip}")
    print(f"  平均压缩时间: {monitor.get_avg_compression_time():.3f}秒")
    print(f"{'='*70}")
    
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


# ============================================================================
# 主函数
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='集成训练：INFER + 自定义压缩算法（Windows 4060 适配版）')
    parser.add_argument('--net', type=str, default='ResNet18', 
                        help='模型架构 (SimpleNet, ResNet18, ResNet50)')
    parser.add_argument('--dataset', type=str, default='CIFAR10', 
                        help='数据集 (MNIST, CIFAR10)')
    parser.add_argument('--epochs', type=int, default=5, 
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=32, 
                        help='批次大小')
    parser.add_argument('--base-lr', type=float, default=0.001, 
                        help='学习率')
    parser.add_argument('--infer-alpha', type=float, default=0.5, 
                        help='INFER的LinUCB探索参数')
    parser.add_argument('--compress-alpha', type=float, default=0.5, 
                        help='压缩的LinUCB探索参数')
    parser.add_argument('--device', type=str, default='cuda', 
                        help='计算设备 (cuda, cpu)')
    parser.add_argument('--compress-interval', type=int, default=10,
                        help='每N个batch压缩一次梯度')
    parser.add_argument('--max-stuck-time', type=int, default=120,
                        help='卡死检测超时时间（秒）')
    
    args = parser.parse_args()
    
    # 智能设备选择
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA 不可用，自动切换到 CPU")
        args.device = 'cpu'
    
    device = torch.device(args.device)
    
    # GPU 信息显示
    if device.type == 'cuda':
        gpu_name = torch.cuda.get_device_name(0)
        print(f"🎮 使用 GPU: {gpu_name}")
        print(f"🎯 CUDA 版本: {torch.version.cuda}")
        
        # 设置 GPU 优化
        torch.backends.cudnn.benchmark = True
        
        # 针对 4060 的特殊优化
        if "4060" in gpu_name:
            print("✅ 应用 RTX 4060 优化配置")
            args.batch_size = min(args.batch_size, 48)  # 限制最大batch size
    
    # 加载数据集
    print(f"\n加载数据集: {args.dataset}")
    train_loader, test_loader = get_dataset(args.dataset, args.batch_size)
    
    # 创建模型
    print(f"\n创建模型: {args.net}")
    num_classes = 10
    model = get_model(args.net, num_classes=num_classes)
    model = model.to(device)
    
    # 计算典型参数维度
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
       device=device,
       enable_hardware_monitoring=False
    )

    # 调试：查看 integrated_system 的结构
    print(f"integrated_system 类型: {type(integrated_system)}")
    print(f"integrated_system 属性: {[attr for attr in dir(integrated_system) if not attr.startswith('_')]}")

    if hasattr(integrated_system, 'compression_selector'):
       print("✅ 使用 compression_selector")
       monitor = fix_training_system(integrated_system.compression_selector)
    elif hasattr(integrated_system, 'compressors'):
        print("✅ 使用 compressors")
        monitor = fix_training_system(integrated_system.compressors)
    else:
        print("⚠️  直接传入 integrated_system")
        monitor = fix_training_system(integrated_system)

    print(f"可用压缩算法: {list(integrated_system.compressors.keys())}")
    
    # 🔥 应用安全补丁
    #patch_compressors(integrated_system)
    
    # 🔥 创建训练监控器
    #monitor = TrainingMonitor(max_stuck_time=args.max_stuck_time)
    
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
        
        epoch_start = time.time()
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, 
            integrated_system, device, epoch, monitor,
            compress_interval=args.compress_interval
        )
        
        # 测试
        test_loss, test_acc = test_epoch(
            model, test_loader, criterion, device
        )
        
        epoch_time = time.time() - epoch_start
        
        # 打印结果
        print(f"\n{'='*70}")
        print(f"[Epoch {epoch}] 训练 - Loss: {train_loss:.3f}, Acc: {train_acc:.2f}%")
        print(f"[Epoch {epoch}] 测试 - Loss: {test_loss:.3f}, Acc: {test_acc:.2f}%")
        print(f"[Epoch {epoch}] 用时: {epoch_time:.2f}秒")
        print(f"{'='*70}")
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), f'best_model_{args.net}_{args.dataset}.pth')
            print(f"✅ 保存最佳模型 (Acc: {best_acc:.2f}%)")
        
        # 打印算法使用统计
        if len(integrated_system.history['compress_algorithms']) > 0:
            algo_counts = Counter(integrated_system.history['compress_algorithms'])
            print(f"\n[压缩算法统计]")
            for algo, count in algo_counts.most_common():
                percentage = 100*count/len(integrated_system.history['compress_algorithms'])
                print(f"  {algo:15s}: {count:4d}次 ({percentage:5.1f}%)")
    
    # 最终统计
    print(f"\n{'='*70}")
    print("训练完成！")
    print('='*70)
    print(f"最佳测试精度: {best_acc:.2f}%")
    
    if len(integrated_system.history['joint_rewards']) > 0:
        avg_reward = sum(integrated_system.history['joint_rewards']) / len(integrated_system.history['joint_rewards'])
        print(f"平均联合奖励: {avg_reward:.3f}")
    
    # 打印最终算法使用分布
    if len(integrated_system.history['compress_algorithms']) > 0:
        algo_counts = Counter(integrated_system.history['compress_algorithms'])
        print(f"\n[最终压缩算法分布]")
        for algo, count in algo_counts.most_common():
            percentage = 100 * count / len(integrated_system.history['compress_algorithms'])
            print(f"  {algo:15s}: {count:4d}次 ({percentage:5.1f}%)")
    
    # 打印监控统计
    stats = monitor.get_stats()
    print(f"\n[训练监控统计]")
    print(f"  总batch数: {stats['batch_count']}")
    print(f"  平均压缩时间: {stats['avg_compression_time']:.3f}秒")


if __name__ == '__main__':
    main()