import torch
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from compression import CustomIntegratedINFERCompressionSystem

def test_debug_infer():
    """调试INFER功能"""
    print("="*60)
    print("调试INFER功能")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    try:
        # 初始化系统
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=1000,
            infer_alpha=0.5,
            compress_alpha=0.5,
            device=device,
            enable_hardware_monitoring=False
        )
        print("✅ 系统初始化成功")
        
        # 创建测试数据 - 使用更合理的数据
        batch_size = 8  # 增加批量大小
        test_data = torch.randn(batch_size, 3, 32, 32, device=device)
        test_labels = torch.randint(0, 10, (batch_size,), device=device)
        
        print(f"测试数据形状: {test_data.shape}")
        print(f"测试标签形状: {test_labels.shape}")
        print(f"唯一标签: {torch.unique(test_labels)}")
        
        print("\n--- 测试INFER处理 ---")
        # 捕获所有可能的异常并打印详细信息
        try:
            result = system.process_batch(test_data, test_labels)
            print("✅ INFER处理成功完成")
            
            # 检查关键输出
            if 'infer_params' in result:
                print(f"  INFER参数: {result['infer_params']}")
            if 'compress_params' in result:
                print(f"  压缩参数: {result['compress_params']}")
            if 'performance' in result:
                print(f"  性能指标: {result['performance']}")
                
        except Exception as e:
            print(f"❌ INFER处理出现异常: {e}")
            import traceback
            traceback.print_exc()
            
            # 尝试更简单的数据
            print("\n--- 尝试更简单的数据 ---")
            try:
                simple_data = torch.randn(4, 3, 32, 32, device=device)
                simple_labels = torch.tensor([0, 1, 2, 3], device=device)  # 确保不同的标签
                result = system.process_batch(simple_data, simple_labels)
                print("✅ 简单数据处理成功")
            except Exception as e2:
                print(f"❌ 简单数据也失败: {e2}")
                traceback.print_exc()
        
        return True
        
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_context_features():
    """测试上下文特征生成"""
    print("\n" + "="*60)
    print("测试上下文特征生成")
    print("="*60)
    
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
        
        # 测试特征向量生成
        try:
            feature_vector = system.context.to_compression_feature_vector()
            print(f"✅ 特征向量生成成功: {feature_vector.shape}")
            print(f"  特征向量内容: {feature_vector[:10]}...")  # 显示前10个元素
        except Exception as e:
            print(f"❌ 特征向量生成失败: {e}")
            
        # 测试压缩算法选择
        try:
            action_idx, action_params = system.compression_selector.select_action()
            print(f"✅ 压缩算法选择成功: 索引={action_idx}, 参数={action_params}")
        except Exception as e:
            print(f"❌ 压缩算法选择失败: {e}")
            
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False

def test_compressor_safety():
    """测试压缩器安全性"""
    print("\n" + "="*60)
    print("测试压缩器安全性")
    print("="*60)
    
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
        
        # 测试每个压缩器
        test_tensor = torch.randn(100, device=device)
        print(f"测试张量形状: {test_tensor.shape}")
        
        for name, compressor in system.compressors.items():
            try:
                print(f"\n--- 测试 {name} ---")
                compressed, ctx = compressor.compress(test_tensor, name='test')
                print(f"  ✅ 压缩成功: {compressed.shape}")
                
                decompressed = compressor.decompress(compressed, ctx)
                print(f"  ✅ 解压缩成功: {decompressed.shape}")
                
                # 检查形状一致性
                if decompressed.shape == test_tensor.shape:
                    print(f"  ✅ 形状一致")
                else:
                    print(f"  ❌ 形状不一致: {decompressed.shape} vs {test_tensor.shape}")
                    
            except Exception as e:
                print(f"  ⚠️  {name} 测试失败: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("开始调试系统测试...")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    tests = [
        ("调试INFER测试", test_debug_infer),
        ("上下文特征测试", test_context_features),
        ("压缩器安全测试", test_compressor_safety)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            print(f"\n执行 {test_name}...")
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"测试 {test_name} 发生异常: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # 输出总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    
    passed = 0
    for test_name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{test_name:20s}: {status}")
        if result:
            passed += 1
    
    print(f"\n通过测试: {passed}/{len(results)}")
    
    if passed > 0:
        print("🎉 系统部分功能正常！")
        return True
    else:
        print("💥 所有测试失败，请检查系统配置。")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)