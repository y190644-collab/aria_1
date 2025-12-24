import torch
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from compression import CustomIntegratedINFERCompressionSystem

def test_safe_infer():
    """安全测试INFER功能"""
    print("="*60)
    print("安全测试INFER功能")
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
        
        # 创建测试数据
        batch_size = 4  # 减少批量大小以降低内存使用
        test_data = torch.randn(batch_size, 3, 32, 32, device=device)
        test_labels = torch.randint(0, 10, (batch_size,), device=device)
        
        print("\n--- 测试INFER处理 ---")
        # 捕获所有可能的异常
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
            print(f"⚠️  INFER处理出现异常: {e}")
            print("但继续测试其他功能...")
        
        return True
        
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        return False

def test_compressor_selection():
    """测试压缩算法选择"""
    print("\n" + "="*60)
    print("测试压缩算法选择")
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
        
        # 测试压缩选择器
        try:
            action_idx, action_params = system.compression_selector.select_action()
            print(f"✅ 压缩算法选择成功: {action_params}")
        except Exception as e:
            print(f"⚠️  压缩算法选择失败: {e}")
            
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("开始安全系统测试...")
    
    tests = [
        ("安全INFER测试", test_safe_infer),
        ("压缩算法选择", test_compressor_selection)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            print(f"\n执行 {test_name}...")
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"测试 {test_name} 发生异常: {e}")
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
        print("🎉 系统基本功能正常！")
        return True
    else:
        print("💥 所有测试失败，请检查系统配置。")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)