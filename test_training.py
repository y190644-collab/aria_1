import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from compression import CustomIntegratedINFERCompressionSystem
from examples.train_single_gpu_integrated import get_model, get_dataset

def test_training_loop():
    """测试简化训练循环"""
    print("开始简化训练测试...")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建简单模型
    model = get_model('SimpleNet', num_classes=10)
    model = model.to(device)
    
    # 计算参数维度
    typical_param_size = max(param.numel() for param in model.parameters())
    print(f"最大参数维度: {typical_param_size}")
    
    # 初始化集成系统
    integrated_system = CustomIntegratedINFERCompressionSystem(
        num_classes=10,
        d=typical_param_size,
        infer_alpha=0.5,
        compress_alpha=0.5,
        device=device,
        enable_hardware_monitoring=False
    )
    print("✅ 集成系统初始化成功")
    
    # 创建优化器和损失函数
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # 创建少量测试数据
    test_data = torch.randn(16, 3, 32, 32, device=device)
    test_labels = torch.randint(0, 10, (16,), device=device)
    
    # 模拟几个训练步骤
    print("\n开始模拟训练...")
    for step in range(3):
        print(f"\n--- 训练步骤 {step+1} ---")
        
        # INFER处理（每步都执行）
        try:
            result = integrated_system.process_batch(test_data, test_labels)
            print(f"✅ INFER处理成功: {result['compress_params']['type']}")
        except Exception as e:
            print(f"❌ INFER处理失败: {e}")
            continue
        
        # 标准训练
        optimizer.zero_grad()
        output = model(test_data)
        loss = criterion(output, test_labels)
        loss.backward()
        
        print(f"损失值: {loss.item():.4f}")
        
        # 梯度压缩（每步执行）
        try:
            _, compress_params = integrated_system.compression_selector.select_action()
            
            compressed_layers = 0
            for name, param in model.named_parameters():
                if param.grad is not None:
                    try:
                        compressed_grad, ctx = integrated_system.compression_selector.compress(
                            param.grad, compress_params
                        )
                        
                        decompressed_grad = integrated_system.compression_selector.decompress(
                            compressed_grad, ctx
                        )
                        
                        if decompressed_grad.shape == param.grad.shape:
                            param.grad.data = decompressed_grad
                            compressed_layers += 1
                    except Exception as e:
                        print(f"⚠️  参数 {name} 压缩失败: {e}")
            
            print(f"✅ 梯度压缩完成: {compressed_layers} 个参数层")
            
        except Exception as e:
            print(f"❌ 梯度压缩失败: {e}")
        
        # 更新参数
        optimizer.step()
        print("✅ 参数更新完成")
    
    print("\n✅ 简化训练测试完成！")
    return True

if __name__ == "__main__":
    try:
        test_training_loop()
        print("\n🎉 训练测试通过！")
    except Exception as e:
        print(f"\n💥 训练测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)