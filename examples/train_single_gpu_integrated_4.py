"""
集成训练脚本：INFER + 您的自定义压缩算法（修复版）
文件位置: examples/train_single_gpu_integrated.py

主要修复：
1. 添加超时保护和错误处理
2. 修复 DGC 内存溢出问题
3. 添加训练进度监控
4. 优化压缩流程，避免卡死
"""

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

try:
    from compression.integrated_custom_compressors import (
        CustomIntegratedINFERCompressionSystem,
        EnhancedCompressionAlgorithmFactory
    )
    print("成功导入集成压缩系统")
except ImportError as e:
    print(f"导入集成压缩系统失败: {e}")
    # 创建备用系统
    class DummyCompressionSystem:
        def __init__(self, *args, **kwargs):
            self.compressors = {'none': None}
            self.history = {'compress_algorithms': []}
    
    CustomIntegratedINFERCompressionSystem = DummyCompressionSystem
    EnhancedCompressionAlgorithmFactory = None

# 🔥 导入诊断工具
from compression.debug_training import (
    fix_training_system,
    TrainingMonitor,
    diagnose_compression_issue,
    print_compressor_stats
)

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


def get_dataset(dataset_name, batch_size, workers_override=None):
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
    
    # 在部分CUDA环境（集群/容器）下，多进程DataLoader可能在首个epoch卡住
    use_cuda = torch.cuda.is_available()
    if workers_override is not None and workers_override >= 0:
        workers = workers_override
    else:
        # 默认：CUDA 下使用单线程加载（workers=0），CPU 下使用2
        workers = 0 if use_cuda else 2
    pin_mem = use_cuda

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_mem,
    )
    
    return train_loader, test_loader


# ============================================================================
# 训练和测试函数
# ============================================================================
def train_epoch(model, train_loader, optimizer, criterion, integrated_system, 
                device, epoch, monitor, compress_interval=5,
                warmup_batches=0, max_compress_elements=None,
                no_compress_epochs: int = 0,
                grad_clip: float = 0.0):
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
            allow_compress = (epoch > no_compress_epochs)
            if allow_compress and batch_idx >= warmup_batches and batch_idx % compress_interval == 0:
                compress_start = time.time()
                compressed_count = 0
                
                try:
                    # 选择压缩算法
                    _, compress_params = integrated_system.compression_selector.select_action()
                    compress_algo = compress_params.get('type', 'unknown')
                    
                    # 🔥 慢速压缩器黑名单（已知耗时过长）
                    slow_compressors = {'enhanced_bht', 'bht', 'newinca'}
                    if compress_algo in slow_compressors:
                        # 对这些压缩器，只压缩小层
                        if max_compress_elements is None:
                            max_compress_elements = 50000  # 强制限制到50k元素
                        else:
                            max_compress_elements = min(max_compress_elements, 50000)
                    
                    # 🔥 添加单层压缩超时（降低到3秒）
                    for name, param in model.named_parameters():
                        if param.grad is None:
                            continue
                        # 跳过超大张量压缩（避免在GPU上长时间阻塞）
                        if max_compress_elements is not None and param.grad.numel() > max_compress_elements:
                            continue
                        
                        # 单层超时检测（降低到3秒）
                        layer_start = time.time()
                        if time.time() - compress_start > 3:
                            print(f"⚠️  梯度压缩总时间超过3秒，跳过剩余层")
                            compress_skip += 1
                            break
                        
                        try:
                            # 保存原始信息
                            original_shape = param.grad.shape
                            original_dtype = param.grad.dtype
                            original_device = param.grad.device
                            
                            # 压缩（带超时保护）
                            compressed_grad, ctx = integrated_system.compression_selector.compress(
                                param.grad, compress_params
                            )
                            
                            # 检查单层是否超时（每层最多2秒）
                            layer_time = time.time() - layer_start
                            if layer_time > 2.0:
                                print(f"⚠️  {name} 压缩耗时 {layer_time:.2f}秒，跳过解压缩")
                                compress_fail += 1
                                continue
                            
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
                            total_layer_time = time.time() - layer_start
                            if total_layer_time > 1.0:
                                print(f"⚠️  {name} 压缩耗时 {total_layer_time:.2f}秒")
                        
                        except Exception as e:
                            print(f"⚠️  压缩 {name} 失败: {e}")
                            compress_fail += 1
                            continue
                    
                    # 记录压缩时间
                    compress_elapsed = time.time() - compress_start
                    monitor.record_compression_time(compress_elapsed)
                    
                    if compressed_count > 0:
                        compress_success += 1
                    
                    # 详细日志（每50个batch）
                    if batch_idx % 50 == 0 and compressed_count > 0:
                        print(f"  [压缩] 算法={compress_algo}, "
                              f"层数={compressed_count}, "
                              f"耗时={compress_elapsed:.3f}秒")
                
                except Exception as e:
                    print(f"⚠️  梯度压缩失败 (Batch {batch_idx}): {e}")
                    compress_fail += 1
            
            # 🔥 梯度裁剪（提高稳定性）
            if grad_clip and grad_clip > 0:
                try:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                except Exception:
                    pass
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
    parser = argparse.ArgumentParser(description='集成训练：INFER + 自定义压缩算法（修复版）')
    parser.add_argument('--net', type=str, default='ResNet18', 
                        help='模型架构 (SimpleNet, ResNet18, ResNet50)')
    parser.add_argument('--dataset', type=str, default='CIFAR10', 
                        help='数据集 (MNIST, CIFAR10)')
    parser.add_argument('--epochs', type=int, default=5, 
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
    parser.add_argument('--compress-interval', type=int, default=50,
                        help='每N个batch压缩一次梯度（默认50，降低频率以加速训练）')
    parser.add_argument('--max-stuck-time', type=int, default=120,
                        help='卡死检测超时时间（秒）')
    parser.add_argument('--disable-hw-monitor', action='store_true',
                        help='禁用TensorCore硬件监控（GPU上出现卡死时可尝试关闭）')
    parser.add_argument('--warmup-batches', type=int, default=100,
                        help='前N个batch不进行压缩，稳定后再启用（默认100）')
    parser.add_argument('--max-compress-elements', type=int, default=200000,
                        help='单层最大参与压缩的元素数，超过则跳过该层（默认200k）')
    parser.add_argument('--hw-benchmark-interval', type=int, default=50,
                        help='硬件监控基准的调用间隔（每N个batch执行一次）')
    parser.add_argument('--hw-benchmark-budget-s', type=float, default=0.5,
                        help='单次硬件基准的时间预算（秒）')
    parser.add_argument('--hw-benchmark-iters', type=int, default=5,
                        help='单次硬件基准的迭代次数上限')
    parser.add_argument('--loader-workers', type=int, default=-1,
                        help='DataLoader工作线程数；-1为自动（CUDA=0，CPU=2）')
    # 训练提升相关
    parser.add_argument('--opt', type=str, default='sgd', choices=['sgd','adam'],
                        help='优化器类型（sgd/adam）')
    parser.add_argument('--weight-decay', type=float, default=5e-4,
                        help='权重衰减')
    parser.add_argument('--label-smoothing', type=float, default=0.1,
                        help='标签平滑系数')
    parser.add_argument('--grad-clip', type=float, default=0.0,
                        help='梯度裁剪阈值（0禁用）')
    parser.add_argument('--no-compress-epochs', type=int, default=1,
                        help='前N个epoch不启用梯度压缩，保证收敛')
    parser.add_argument('--use-cosine', action='store_true',
                        help='启用Cosine退火学习率')
    parser.add_argument('--warmup-epochs', type=int, default=0,
                        help='LR线性warmup的epoch数')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
    print(f"使用设备: {device}")
    
    # 加载数据集
    print(f"\n加载数据集: {args.dataset}")
    train_loader, test_loader = get_dataset(
        args.dataset, args.batch_size, workers_override=args.loader_workers
    )
    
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
        enable_hardware_monitoring=(not args.disable_hw_monitor),
        hw_benchmark_interval=args.hw_benchmark_interval,
        hw_benchmark_budget_s=args.hw_benchmark_budget_s,
        hw_benchmark_iters=args.hw_benchmark_iters
    )
    
    print(f"可用压缩算法: {list(integrated_system.compressors.keys())}")
    
    # 🔥 应用安全补丁
    patch_compressors(integrated_system)
    
    # 🔥 创建训练监控器
    monitor = TrainingMonitor(max_stuck_time=args.max_stuck_time)
    
    # 优化器和损失函数
    if args.opt == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9,
                              weight_decay=args.weight_decay, nesterov=True)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.base_lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # 学习率调度器（可选：Warmup + Cosine）
    scheduler = None
    if args.use_cosine:
        try:
            from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
            scheds = []
            milestones = []
            if args.warmup_epochs and args.warmup_epochs > 0:
                warm = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=args.warmup_epochs)
                scheds.append(warm)
                milestones.append(args.warmup_epochs)
            cosine = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs))
            scheds.append(cosine)
            if milestones:
                scheduler = SequentialLR(optimizer, scheds, milestones=milestones)
            else:
                scheduler = cosine
        except Exception:
            scheduler = None
    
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
            compress_interval=args.compress_interval,
            warmup_batches=args.warmup_batches,
            max_compress_elements=args.max_compress_elements,
            no_compress_epochs=args.no_compress_epochs,
            grad_clip=args.grad_clip
        )
        
        # 测试
        test_loss, test_acc = test_epoch(
            model, test_loader, criterion, device
        )
        
        epoch_time = time.time() - epoch_start
        
        # 调度器步进
        if scheduler is not None:
            try:
                scheduler.step()
            except Exception:
                pass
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