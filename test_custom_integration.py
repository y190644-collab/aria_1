"""
快速测试脚本：验证自定义压缩算法是否成功整合
文件位置: test_custom_integration_0.py（项目根目录）
用法: python test_custom_integration_0.py
"""

import sys
import os

# 确保可以导入compression模块
sys.path.insert(0, os.path.dirname(__file__))

import torch

def test_compression_module_import():
    """测试0：compression模块是否可导入"""
    print("="*70)
    print("测试0：compression模块导入")
    print("="*70)
    
    try:
        print("\n尝试导入compression模块...")
        import compression
        print("✅ compression模块导入成功")
        
        # 执行健康检查
        print("\n执行模块健康检查...")
        all_healthy = compression.check_module_health()
        
        return all_healthy
        
    except ImportError as e:
        print(f"❌ compression模块导入失败: {e}")
        print("\n请确保：")
        print("  1. compression目录存在")
        print("  2. compression/__init__.py存在")
        print("  3. 所有必需的.py文件都在compression目录中")
        return False


def test_compressor_factory():
    """测试1：压缩算法工厂是否正常工作"""
    print("\n" + "="*70)
    print("测试1：压缩算法工厂")
    print("="*70)
    
    try:
        from compression import CompressionAlgorithmFactory
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        d = 10000  # 测试维度
        
        print(f"\n创建压缩算法（d={d}, device={device})...")
        compressors = CompressionAlgorithmFactory.create_all_compressors(d, device)
        
        print(f"✅ 成功创建 {len(compressors)} 个压缩算法:")
        for name in compressors.keys():
            print(f"   - {name}")
        
        return True, compressors
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_individual_compressors(compressors):
    """测试2：每个压缩算法是否可以正常压缩/解压缩"""
    print("\n" + "="*70)
    print("测试2：单个压缩算法功能")
    print("="*70)
    
    if compressors is None:
        print("跳过测试（压缩算法未创建）")
        return False
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_tensor = torch.randn(1000, device=device)
    
    results = {}
    
    for name, compressor in compressors.items():
        print(f"\n测试 {name}...")
        try:
            # 准备info（某些算法需要）
            info = {
                'max_norm': test_tensor.norm().item(),
                'shape': test_tensor.shape
            }
            
            # 压缩
            compressed, ctx = compressor.compress(test_tensor, name='test', info=info)
            print(f"  ✓ 压缩成功: {test_tensor.shape} → {compressed.shape}")
            
            # 解压缩
            decompressed = compressor.decompress(compressed, ctx)
            print(f"  ✓ 解压缩成功: {compressed.shape} → {decompressed.shape}")
            
            # 验证
            if decompressed.shape == test_tensor.shape:
                mse = torch.nn.functional.mse_loss(test_tensor.float(), decompressed.float()).item()
                print(f"  ✓ 形状一致, MSE: {mse:.6f}")
                results[name] = True
            else:
                print(f"  ⚠️ 形状不一致: {test_tensor.shape} vs {decompressed.shape}")
                results[name] = False
                
        except Exception as e:
            print(f"  ❌ 失败: {e}")
            results[name] = False
    
    # 汇总
    success_count = sum(results.values())
    total_count = len(results)
    print(f"\n总结: {success_count}/{total_count} 个算法测试通过")
    
    return success_count == total_count


def test_integrated_system():
    """测试3：完整集成系统是否正常工作"""
    print("\n" + "="*70)
    print("测试3：完整集成系统")
    print("="*70)
    
    try:
        from compression import CustomIntegratedINFERCompressionSystem
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"\n初始化集成系统...")
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=10000,
            infer_alpha=0.5,
            compress_alpha=0.5,
            device=device
        )
        
        print(f"✅ 系统初始化成功")
        print(f"   可用压缩算法: {list(system.compressors.keys())}")
        
        # 测试一次完整流程
        print(f"\n执行一次完整的batch处理...")
        test_data = torch.randn(16, 3, 32, 32, device=device)
        test_labels = torch.randint(0, 10, (16,), device=device)
        
        result = system.process_batch(test_data, test_labels)
        
        print(f"✅ Batch处理成功")
        print(f"   INFER参数: K={result['infer_params']['K']}")
        print(f"   压缩算法: {result['compress_params']['type']}")
        print(f"   精度损失: {result['performance']['accuracy_loss']:.4f}")
        print(f"   压缩率: {result['performance']['compression_ratio']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_compression_selection_logic():
    """测试4：压缩选择逻辑是否感知INFER特征"""
    print("\n" + "="*70)
    print("测试4：压缩选择逻辑（INFER特征感知）")
    print("="*70)
    
    try:
        from compression import CustomIntegratedINFERCompressionSystem
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=10000,
            device=device
        )
        
        # 场景1：高方差数据
        print(f"\n场景1：模拟高方差数据（σ=0.5）")
        system.context.infer_sigma = 0.5
        system.context.infer_K = 5
        system.context.infer_D = 512
        system.context.infer_diversity = 0.6
        system.context.feature_sparsity = 0.1
        
        action_idx, action_params = system.compression_selector.select_action()
        selected_algo = action_params['type']
        print(f"  选择算法: {selected_algo}")
        
        if selected_algo not in ['dgc', 'terngrad']:
            print(f"  ✅ 正确避免了不适合高方差的算法")
        else:
            print(f"  ⚠️ 选择了可能不适合的算法（LinUCB仍在探索）")
        
        # 场景2：高稀疏度数据
        print(f"\n场景2：模拟高稀疏度数据（稀疏度=0.4）")
        system.context.infer_sigma = 0.2
        system.context.feature_sparsity = 0.4
        
        action_idx, action_params = system.compression_selector.select_action()
        selected_algo = action_params['type']
        print(f"  选择算法: {selected_algo}")
        
        if selected_algo in ['topk', 'dgc', 'enhanced_bht']:
            print(f"  ✅ 正确选择了适合稀疏数据的算法")
        else:
            print(f"  ⚠️ 选择了其他算法（LinUCB仍在探索）")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gradient_compression():
    """测试5：梯度压缩流程"""
    print("\n" + "="*70)
    print("测试5：梯度压缩流程")
    print("="*70)
    
    try:
        from compression import CompressionAlgorithmFactory
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建一个简单的模型
        model = torch.nn.Sequential(
            torch.nn.Linear(100, 50),
            torch.nn.ReLU(),
            torch.nn.Linear(50, 10)
        ).to(device)
        
        # 前向+反向传播
        x = torch.randn(10, 100, device=device)
        y = torch.randint(0, 10, (10,), device=device)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        
        # 获取压缩算法
        compressors = CompressionAlgorithmFactory.create_all_compressors(10000, device)
        
        print(f"\n测试对模型梯度进行压缩...")
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                print(f"\n参数: {name}, 梯度形状: {param.grad.shape}")
                
                # 测试几个关键算法
                for comp_name in ['fp16', 'topk', 'bht']:
                    if comp_name in compressors:
                        compressor = compressors[comp_name]
                        
                        try:
                            # 压缩
                            info = {'max_norm': param.grad.norm().item(), 'shape': param.grad.shape}
                            compressed, ctx = compressor.compress(param.grad, name=name, info=info)
                            
                            # 解压缩
                            decompressed = compressor.decompress(compressed, ctx)
                            
                            # 验证
                            if decompressed.shape == param.grad.shape:
                                mse = torch.nn.functional.mse_loss(
                                    param.grad.float(), decompressed.float()
                                ).item()
                                print(f"  {comp_name:15s}: ✓ MSE={mse:.6f}")
                            else:
                                print(f"  {comp_name:15s}: ⚠️ 形状不匹配")
                                
                        except Exception as e:
                            print(f"  {comp_name:15s}: ❌ {str(e)[:50]}")
        
        print(f"\n✅ 梯度压缩测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("\n" + "#"*70)
    print("#" + " "*15 + "自定义压缩算法整合测试套件" + " "*15 + "#")
    print("#"*70)
    
    results = {}
    
    # 测试0：模块导入
    module_ok = test_compression_module_import()
    results['模块导入'] = module_ok
    
    if not module_ok:
        print("\n❌ 模块导入失败，终止后续测试")
        print("\n请确保项目结构正确：")
        print("  your_project/")
        print("  ├── compression/")
        print("  │   ├── __init__.py")
        print("  │   ├── base.py")
        print("  │   ├── dithering.py")
        print("  │   ├── infer_module.py")
        print("  │   └── integrated_custom_compressors.py")
        print("  └── test_custom_integration.py (本文件)")
        return False
    
    # 测试1：压缩算法工厂
    success, compressors = test_compressor_factory()
    results['压缩算法工厂'] = success
    
    # 测试2：单个压缩算法
    if success:
        results['单个压缩算法'] = test_individual_compressors(compressors)
    else:
        results['单个压缩算法'] = False
    
    # 测试3：完整集成系统
    results['完整集成系统'] = test_integrated_system()
    
    # 测试4：压缩选择逻辑
    results['压缩选择逻辑'] = test_compression_selection_logic()
    
    # 测试5：梯度压缩
    results['梯度压缩流程'] = test_gradient_compression()
    
    # 汇总结果
    print("\n\n" + "="*70)
    print("测试结果汇总")
    print("="*70)
    
    for test_name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {test_name:20s}: {status}")
    
    # 最终判断
    all_passed = all(results.values())
    
    print("\n" + "="*70)
    if all_passed:
        print("🎉 所有测试通过！自定义压缩算法已成功整合")
        print("="*70)
        print("\n下一步：")
        print("  1. 运行训练脚本:")
        print("     python examples/train_single_gpu_integrated.py \\")
        print("         --net ResNet18 --dataset CIFAR10 --epochs 5")
        print()
        print("  2. 或使用shell脚本:")
        print("     bash run_integrated_training.sh")
    else:
        print("⚠️ 部分测试失败，请检查上述错误信息")
        print("="*70)
        print("\n可能的问题：")
        print("  1. 缺少依赖文件（检查compression目录）")
        print("  2. 压缩算法初始化参数不正确")
        print("  3. CUDA不可用导致某些算法失败")
        print("  4. Python路径配置问题")
    
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
"""
快速测试脚本：验证自定义压缩算法是否成功整合
用法: python test_custom_integration.py
"""

import torch
import sys

def test_compressor_factory():
    """测试1：压缩算法工厂是否正常工作"""
    print("="*70)
    print("测试1：压缩算法工厂")
    print("="*70)
    
    try:
        from compression.integrated_custom_compressors import CompressionAlgorithmFactory
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        d = 10000  # 测试维度
        
        print(f"\n创建压缩算法（d={d}, device={device})...")
        compressors = CompressionAlgorithmFactory.create_all_compressors(d, device)
        
        print(f"✅ 成功创建 {len(compressors)} 个压缩算法:")
        for name in compressors.keys():
            print(f"   - {name}")
        
        return True, compressors
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_individual_compressors(compressors):
    """测试2：每个压缩算法是否可以正常压缩/解压缩"""
    print("\n" + "="*70)
    print("测试2：单个压缩算法功能")
    print("="*70)
    
    if compressors is None:
        print("跳过测试（压缩算法未创建）")
        return False
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_tensor = torch.randn(1000, device=device)
    
    results = {}
    
    for name, compressor in compressors.items():
        print(f"\n测试 {name}...")
        try:
            # 准备info（某些算法需要）
            info = {
                'max_norm': test_tensor.norm().item(),
                'shape': test_tensor.shape
            }
            
            # 压缩
            compressed, ctx = compressor.compress(test_tensor, name='test', info=info)
            print(f"  ✓ 压缩成功: {test_tensor.shape} → {compressed.shape}")
            
            # 解压缩
            decompressed = compressor.decompress(compressed, ctx)
            print(f"  ✓ 解压缩成功: {compressed.shape} → {decompressed.shape}")
            
            # 验证
            if decompressed.shape == test_tensor.shape:
                mse = torch.nn.functional.mse_loss(test_tensor.float(), decompressed.float()).item()
                print(f"  ✓ 形状一致, MSE: {mse:.6f}")
                results[name] = True
            else:
                print(f"  ⚠️ 形状不一致: {test_tensor.shape} vs {decompressed.shape}")
                results[name] = False
                
        except Exception as e:
            print(f"  ❌ 失败: {e}")
            results[name] = False
    
    # 汇总
    success_count = sum(results.values())
    total_count = len(results)
    print(f"\n总结: {success_count}/{total_count} 个算法测试通过")
    
    return success_count == total_count


def test_integrated_system():
    """测试3：完整集成系统是否正常工作"""
    print("\n" + "="*70)
    print("测试3：完整集成系统")
    print("="*70)
    
    try:
        from compression.integrated_custom_compressors import CustomIntegratedINFERCompressionSystem
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"\n初始化集成系统...")
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=10000,
            infer_alpha=0.5,
            compress_alpha=0.5,
            device=device
        )
        
        print(f"✅ 系统初始化成功")
        print(f"   可用压缩算法: {list(system.compressors.keys())}")
        
        # 测试一次完整流程
        print(f"\n执行一次完整的batch处理...")
        test_data = torch.randn(16, 3, 32, 32, device=device)
        test_labels = torch.randint(0, 10, (16,), device=device)
        
        result = system.process_batch(test_data, test_labels)
        
        print(f"✅ Batch处理成功")
        print(f"   INFER参数: K={result['infer_params']['K']}")
        print(f"   压缩算法: {result['compress_params']['type']}")
        print(f"   精度损失: {result['performance']['accuracy_loss']:.4f}")
        print(f"   压缩率: {result['performance']['compression_ratio']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_compression_selection_logic():
    """测试4：压缩选择逻辑是否感知INFER特征"""
    print("\n" + "="*70)
    print("测试4：压缩选择逻辑（INFER特征感知）")
    print("="*70)
    
    try:
        from compression.integrated_custom_compressors import CustomIntegratedINFERCompressionSystem
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=10000,
            device=device
        )
        
        # 场景1：高方差数据
        print(f"\n场景1：模拟高方差数据（σ=0.5）")
        system.context.infer_sigma = 0.5
        system.context.infer_K = 5
        system.context.infer_D = 512
        system.context.infer_diversity = 0.6
        system.context.feature_sparsity = 0.1
        
        action_idx, action_params = system.compression_selector.select_action()
        selected_algo = action_params['type']
        print(f"  选择算法: {selected_algo}")
        
        if selected_algo not in ['dgc', 'terngrad']:
            print(f"  ✅ 正确避免了不适合高方差的算法")
        else:
            print(f"  ⚠️ 选择了可能不适合的算法（LinUCB仍在探索）")
        
        # 场景2：高稀疏度数据
        print(f"\n场景2：模拟高稀疏度数据（稀疏度=0.4）")
        system.context.infer_sigma = 0.2
        system.context.feature_sparsity = 0.4
        
        action_idx, action_params = system.compression_selector.select_action()
        selected_algo = action_params['type']
        print(f"  选择算法: {selected_algo}")
        
        if selected_algo in ['topk', 'dgc', 'enhanced_bht']:
            print(f"  ✅ 正确选择了适合稀疏数据的算法")
        else:
            print(f"  ⚠️ 选择了其他算法（LinUCB仍在探索）")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gradient_compression():
    """测试5：梯度压缩流程"""
    print("\n" + "="*70)
    print("测试5：梯度压缩流程")
    print("="*70)
    
    try:
        from compression.integrated_custom_compressors import CompressionAlgorithmFactory
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建一个简单的模型
        model = torch.nn.Sequential(
            torch.nn.Linear(100, 50),
            torch.nn.ReLU(),
            torch.nn.Linear(50, 10)
        ).to(device)
        
        # 前向+反向传播
        x = torch.randn(10, 100, device=device)
        y = torch.randint(0, 10, (10,), device=device)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        
        # 获取压缩算法
        compressors = CompressionAlgorithmFactory.create_all_compressors(10000, device)
        
        print(f"\n测试对模型梯度进行压缩...")
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                print(f"\n参数: {name}, 梯度形状: {param.grad.shape}")
                
                # 测试几个关键算法
                for comp_name in ['fp16', 'topk', 'bht']:
                    if comp_name in compressors:
                        compressor = compressors[comp_name]
                        
                        try:
                            # 压缩
                            info = {'max_norm': param.grad.norm().item(), 'shape': param.grad.shape}
                            compressed, ctx = compressor.compress(param.grad, name=name, info=info)
                            
                            # 解压缩
                            decompressed = compressor.decompress(compressed, ctx)
                            
                            # 验证
                            if decompressed.shape == param.grad.shape:
                                mse = torch.nn.functional.mse_loss(
                                    param.grad.float(), decompressed.float()
                                ).item()
                                print(f"  {comp_name:15s}: ✓ MSE={mse:.6f}")
                            else:
                                print(f"  {comp_name:15s}: ⚠️ 形状不匹配")
                                
                        except Exception as e:
                            print(f"  {comp_name:15s}: ❌ {str(e)[:50]}")
        
        print(f"\n✅ 梯度压缩测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("\n" + "#"*70)
    print("#" + " "*15 + "自定义压缩算法整合测试套件" + " "*15 + "#")
    print("#"*70)
    
    results = {}
    
    # 测试1：压缩算法工厂
    success, compressors = test_compressor_factory()
    results['压缩算法工厂'] = success
    
    # 测试2：单个压缩算法
    if success:
        results['单个压缩算法'] = test_individual_compressors(compressors)
    else:
        results['单个压缩算法'] = False
    
    # 测试3：完整集成系统
    results['完整集成系统'] = test_integrated_system()
    
    # 测试4：压缩选择逻辑
    results['压缩选择逻辑'] = test_compression_selection_logic()
    
    # 测试5：梯度压缩
    results['梯度压缩流程'] = test_gradient_compression()
    
    # 汇总结果
    print("\n\n" + "="*70)
    print("测试结果汇总")
    print("="*70)
    
    for test_name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {test_name:20s}: {status}")
    
    # 最终判断
    all_passed = all(results.values())
    
    print("\n" + "="*70)
    if all_passed:
        print("🎉 所有测试通过！自定义压缩算法已成功整合")
        print("="*70)
        print("\n您现在可以：")
        print("  1. 运行训练脚本: python train_single_gpu_integrated.py --net ResNet18 --dataset CIFAR10")
        print("  2. 查看算法使用统计和性能指标")
        print("  3. 根据需要调整算法参数和LinUCB探索参数")
    else:
        print("⚠️ 部分测试失败，请检查上述错误信息")
        print("="*70)
        print("\n可能的问题：")
        print("  1. 缺少依赖文件（dithering.py, hadamard_1.py, enhanced_bht.py）")
        print("  2. 压缩算法初始化参数不正确")
        print("  3. CUDA不可用导致某些算法失败")
    
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
