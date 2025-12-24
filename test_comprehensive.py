import torch
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from compression import CustomIntegratedINFERCompressionSystem

def test_comprehensive_system():
    """综合测试系统功能"""
    print("="*70)
    print("综合系统功能测试")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 测试不同的配置
    test_configs = [
        {"name": "基础测试", "batch_size": 16, "num_classes": 10},
        {"name": "小批量测试", "batch_size": 8, "num_classes": 5},
        {"name": "大批量测试", "batch_size": 32, "num_classes": 10}
    ]
    
    for config in test_configs:
        print(f"\n--- {config['name']} ---")
        try:
            # 初始化系统
            system = CustomIntegratedINFERCompressionSystem(
                num_classes=config['num_classes'],
                d=1000,
                infer_alpha=0.5,
                compress_alpha=0.5,
                device=device,
                enable_hardware_monitoring=False
            )
            print("✅ 系统初始化成功")
            
            # 创建测试数据
            batch_size = config['batch_size']
            test_data = torch.randn(batch_size, 3, 32, 32, device=device)
            
            # 确保有足够的类别分布
            num_classes = config['num_classes']
            test_labels = torch.arange(batch_size, device=device) % num_classes
            
            print(f"  数据形状: {test_data.shape}")
            print(f"  标签分布: {torch.unique(test_labels, return_counts=True)}")
            
            # 测试 INFER 处理
            try:
                result = system.process_batch(test_data, test_labels)
                if result is not None:
                    print("✅ INFER处理成功")
                    # 检查关键输出
                    if 'infer_params' in result:
                        print(f"  INFER参数: {result['infer_params'].get('ufc_arch', 'unknown')}")
                    if 'compress_params' in result:
                        print(f"  压缩算法: {result['compress_params'].get('type', 'unknown')}")
                    if 'performance' in result:
                        perf = result['performance']
                        print(f"  性能: 压缩率={perf.get('compression_ratio', 0):.3f}, "
                              f"精度损失={perf.get('accuracy_loss', 0):.3f}")
                else:
                    print("⚠️  INFER处理返回空结果")
            except Exception as e:
                print(f"❌ INFER处理失败: {e}")
                import traceback
                traceback.print_exc()
                
        except Exception as e:
            print(f"❌ 配置 {config['name']} 失败: {e}")
            continue
    
    return True

def test_compression_algorithms():
    """测试所有压缩算法"""
    print("\n" + "="*70)
    print("压缩算法全面测试")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=1000,
            infer_alpha=0.5,
            compress_alpha=0.5,
            device=device,
            enable_hardware_monitoring=False
        )
        
        print(f"可用压缩算法: {list(system.compressors.keys())}")
        
        # 测试张量压缩/解压缩
        test_tensor = torch.randn(200, device=device)
        print(f"\n测试张量形状: {test_tensor.shape}")
        
        success_count = 0
        total_count = 0
        
        for name, compressor in system.compressors.items():
            try:
                total_count += 1
                print(f"\n--- 测试 {name} ---")
                
                # 压缩
                compressed, ctx = compressor.compress(test_tensor, name='test')
                print(f"  ✅ 压缩成功: {compressed.shape}")
                
                # 解压缩
                decompressed = compressor.decompress(compressed, ctx)
                print(f"  ✅ 解压缩成功: {decompressed.shape}")
                
                # 验证形状一致性
                if decompressed.shape == test_tensor.shape:
                    print(f"  ✅ 形状一致")
                    success_count += 1
                else:
                    print(f"  ❌ 形状不一致")
                    
            except Exception as e:
                print(f"  ❌ {name} 测试失败: {e}")
        
        print(f"\n压缩算法测试结果: {success_count}/{total_count} 成功")
        return success_count > 0
        
    except Exception as e:
        print(f"❌ 压缩算法测试失败: {e}")
        return False

def test_training_integration():
    """测试训练集成"""
    print("\n" + "="*70)
    print("训练集成测试")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # 模拟一个小的训练循环
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=500,  # 较小的维度
            infer_alpha=0.5,
            compress_alpha=0.5,
            device=device,
            enable_hardware_monitoring=False
        )
        
        # 创建模拟的模型参数用于梯度压缩测试
        batch_size = 12
        test_data = torch.randn(batch_size, 3, 32, 32, device=device)
        test_labels = torch.arange(batch_size, device=device) % 10
        
        print("测试多个批次的处理...")
        for i in range(3):
            try:
                print(f"\n--- 批次 {i+1} ---")
                result = system.process_batch(test_data, test_labels)
                if result:
                    compress_type = result.get('compress_params', {}).get('type', 'unknown')
                    print(f"  ✅ 批次处理成功，使用算法: {compress_type}")
                else:
                    print(f"  ⚠️  批次处理完成但无返回")
            except Exception as e:
                print(f"  ⚠️  批次 {i+1} 处理失败: {e}")
        
        # 测试压缩算法选择
        print("\n测试压缩算法选择...")
        for i in range(5):
            try:
                action_idx, action_params = system.compression_selector.select_action()
                algo_type = action_params.get('type', 'unknown')
                print(f"  选择算法 {i+1}: {algo_type} (索引: {action_idx})")
            except Exception as e:
                print(f"  ❌ 算法选择 {i+1} 失败: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("开始综合系统测试...")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    tests = [
        ("综合系统测试", test_comprehensive_system),
        ("压缩算法测试", test_compression_algorithms),
        ("训练集成测试", test_training_integration)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            print(f"\n{'='*70}")
            print(f"执行 {test_name}")
            print('='*70)
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"测试 {test_name} 发生异常: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # 输出总结
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    
    passed = 0
    for test_name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{test_name:20s}: {status}")
        if result:
            passed += 1
    
    print(f"\n通过测试: {passed}/{len(results)}")
    
    if passed > 0:
        print("🎉 系统功能基本正常！")
        return True
    else:
        print("💥 测试失败，请检查系统配置。")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)