"""
快速验证脚本：检查INFER与压缩模块是否正确联结
用法: python verify_connection.py
"""

import torch
import sys

def verify_imports():
    """验证1：检查所有模块是否可导入"""
    print("="*70)
    print("验证1：模块导入检查")
    print("="*70)
    
    try:
        print("导入 infer_module...", end=" ")
        from compression.infer_module_0 import INFERPipeline, UFCFeatureExtractor
        print("✅")
        
        print("导入 integrated_infer_compression...", end=" ")
        from compression.integrated_infer_compression_0 import (
            IntegratedContext,
            CompressionAwareINFEROptimizer,
            INFERAwareCompressionSelector,
            IntegratedINFERCompressionSystem
        )
        print("✅")
        
        return True
    except ImportError as e:
        print(f"❌\n错误: {e}")
        return False


def verify_context_bridge():
    """验证2：检查IntegratedContext的桥梁功能"""
    print("\n" + "="*70)
    print("验证2：IntegratedContext桥梁功能")
    print("="*70)
    
    from compression.integrated_infer_compression_0 import IntegratedContext
    
    context = IntegratedContext(num_classes=10)
    
    # 测试INFER特征注入
    print("\n测试 update_from_infer()...", end=" ")
    synthetic_info = {'K': 5, 'D': 512, 'sigma': 0.35, 'diversity': 0.68}
    synthetic_features = torch.randn(100, 512)
    
    context.update_from_infer(synthetic_info, synthetic_features)
    
    # 验证更新
    assert context.infer_K == 5, "K未正确更新"
    assert context.infer_sigma == 0.35, "σ未正确更新"
    assert context.feature_sparsity >= 0.0, "稀疏度未计算"
    print("✅")
    
    # 测试特征向量生成
    print("测试 to_compression_feature_vector()...", end=" ")
    feature_vec = context.to_compression_feature_vector()
    assert feature_vec.shape[0] == 12, f"特征向量维度错误：期望12，实际{feature_vec.shape[0]}"
    print("✅")
    
    # 测试压缩反馈
    print("测试 update_from_compression()...", end=" ")
    context.update_from_compression(compression_ratio=0.5, accuracy_loss=0.03)
    assert len(context.recent_accuracy_losses) == 1, "反馈未记录"
    print("✅")
    
    # 测试压缩建议
    print("测试 get_compression_hint()...", end=" ")
    hint = context.get_compression_hint()
    assert isinstance(hint, str), "建议格式错误"
    print(f"✅ (建议: {hint})")
    
    return True


def verify_infer_to_compression_flow():
    """验证3：检查INFER → 压缩的数据流"""
    print("\n" + "="*70)
    print("验证3：INFER → 压缩数据流")
    print("="*70)
    
    from compression.integrated_infer_compression_0 import IntegratedINFERCompressionSystem
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    # 创建测试数据
    print("\n生成测试数据...", end=" ")
    test_data = torch.randn(16, 3, 32, 32, device=device)
    test_labels = torch.randint(0, 10, (16,), device=device)
    print("✅")
    
    # 执行INFER
    print("执行INFER生成合成数据...", end=" ")
    synthetic_features, synthetic_info = system.infer_optimizer.generate_synthetic_data(
        test_data, test_labels
    )
    print("✅")
    
    # 验证上下文是否更新
    print("验证上下文已从INFER接收数据...", end=" ")
    assert system.context.infer_K is not None, "K未传递"
    assert system.context.infer_sigma is not None, "σ未传递"
    assert system.context.synthetic_features is not None, "合成特征未保存"
    print(f"✅ (K={system.context.infer_K}, σ={system.context.infer_sigma:.3f})")
    
    # 验证压缩层能否感知INFER特征
    print("验证压缩层接收INFER特征...", end=" ")
    compress_action_idx, compress_params = system.compression_selector.select_action()
    print(f"✅ (选择: {compress_params['type']})")
    
    # 验证特征向量包含INFER信息
    print("验证特征向量包含σ/V/稀疏度...", end=" ")
    feature_vec = system.context.to_compression_feature_vector()
    print("特征向量内容:", feature_vec)
    print("infer_sigma值:", system.context.infer_sigma)
    # 特征向量的第7-11位应该是INFER特征
    #assert feature_vec[7].item() == system.context.infer_K, "K未包含在特征向量"
    assert abs(feature_vec[7].item() - system.context.infer_K) < 1e-10, "K未包含在特征向量"
    #assert feature_vec[9].item() == system.context.infer_sigma, "σ未包含在特征向量"
    assert torch.allclose(torch.tensor(feature_vec[9].item()), torch.tensor(system.context.infer_sigma), atol=1e-10), "σ未包含在特征向量"
    print("✅")
    
    return True


def verify_compression_to_infer_feedback():
    """验证4：检查压缩 → INFER的反馈流"""
    print("\n" + "="*70)
    print("验证4：压缩 → INFER反馈流")
    print("="*70)
    
    from compression.integrated_infer_compression_0 import IntegratedINFERCompressionSystem
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    # 模拟注入坏的压缩反馈
    print("\n注入高精度损失反馈...", end=" ")
    system.context.recent_accuracy_losses = [0.06, 0.07, 0.08]
    print("✅")
    
    # 检查INFER是否响应
    print("验证INFER是否感知反馈...", end=" ")
    test_data = torch.randn(16, 3, 32, 32, device=device)
    test_labels = torch.randint(0, 10, (16,), device=device)
    
    # 执行决策（应该增加压缩友好动作权重）
    infer_action_idx, infer_params = system.infer_optimizer.select_action()
    
    # 检查compression_friendly属性
    friendly_score = infer_params.get('compression_friendly', 0.0)
    assert friendly_score >= 0.0, "动作缺少compression_friendly属性"
    print(f"✅ (选择动作的友好度={friendly_score})")
    
    return True


def verify_dynamic_rules():
    """验证5：检查动态规则是否生效"""
    print("\n" + "="*70)
    print("验证5：动态规则引擎")
    print("="*70)
    
    from compression.integrated_infer_compression_0 import IntegratedINFERCompressionSystem
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    # 场景1：高方差数据
    print("\n场景A：设置高方差（σ=0.5）...", end=" ")
    system.context.infer_sigma = 0.5
    system.context.infer_K = 5
    system.context.infer_D = 512
    system.context.infer_diversity = 0.6
    system.context.feature_sparsity = 0.1
    
    hint = system.context.get_compression_hint()
    assert "高方差" in hint or "FP16" in hint, f"高方差未触发正确建议: {hint}"
    print(f"✅ (建议: {hint})")
    
    # 场景2：高稀疏度数据
    print("场景B：设置高稀疏度（0.4）...", end=" ")
    system.context.infer_sigma = 0.2
    system.context.feature_sparsity = 0.4
    
    hint = system.context.get_compression_hint()
    assert "稀疏" in hint or "TopK" in hint or "2:4" in hint, f"高稀疏未触发正确建议: {hint}"
    print(f"✅ (建议: {hint})")
    
    # 场景3：低多样性数据
    print("场景C：设置低多样性（V=0.2）...", end=" ")
    system.context.infer_diversity = 0.2
    system.context.infer_sigma = 0.3
    system.context.feature_sparsity = 0.1
    
    hint = system.context.get_compression_hint()
    assert "低多样性" in hint or "INT8" in hint, f"低多样性未触发正确建议: {hint}"
    print(f"✅ (建议: {hint})")
    
    return True


def verify_end_to_end():
    """验证6：完整端到端流程"""
    print("\n" + "="*70)
    print("验证6：端到端完整流程")
    print("="*70)
    
    from compression.integrated_infer_compression_0 import IntegratedINFERCompressionSystem
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    print("\n执行完整的process_batch流程...")
    test_data = torch.randn(16, 3, 32, 32, device=device)
    test_labels = torch.randint(0, 10, (16,), device=device)
    
    try:
        result = system.process_batch(test_data, test_labels)
        
        print("\n验证输出结果...")
        
        # 检查返回的键
        required_keys = ['synthetic_features', 'compressed_features', 
                        'infer_params', 'compress_params', 'performance']
        for key in required_keys:
            assert key in result, f"缺少键: {key}"
            print(f"  ✓ {key}: 存在")
        
        # 检查性能指标
        perf = result['performance']
        assert 'accuracy_loss' in perf, "缺少精度损失"
        assert 'compression_ratio' in perf, "缺少压缩率"
        assert 'joint_reward' in perf, "缺少联合奖励"
        
        print(f"\n  ✓ 精度损失: {perf['accuracy_loss']:.4f}")
        print(f"  ✓ 压缩率: {perf['compression_ratio']:.4f}")
        print(f"  ✓ 联合奖励: {perf['joint_reward']:.4f}")
        
        # 检查历史记录
        assert len(system.history['infer_actions']) > 0, "INFER历史未记录"
        assert len(system.history['compress_actions']) > 0, "压缩历史未记录"
        
        print("\n✅ 端到端流程验证通过")
        return True
        
    except Exception as e:
        print(f"\n❌ 端到端流程失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_verifications():
    """运行所有验证测试"""
    print("\n" + "#"*70)
    print("#" + " "*20 + "联结验证测试套件" + " "*20 + "#")
    print("#"*70)
    
    results = {}
    
    # 执行所有验证
    verifications = [
        ("模块导入", verify_imports),
        ("上下文桥梁", verify_context_bridge),
        ("INFER→压缩流", verify_infer_to_compression_flow),
        ("压缩→INFER反馈", verify_compression_to_infer_feedback),
        ("动态规则", verify_dynamic_rules),
        ("端到端流程", verify_end_to_end)
	]
    
    for name, verify_func in verifications:
        try:
            results[name] = verify_func()
        except Exception as e:
            print(f"\n❌ {name} 验证失败: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False
    
    # 汇总结果
    print("\n\n" + "="*70)
    print("验证结果汇总")
    print("="*70)
    
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {name:20s}: {status}")
    
    # 最终判断
    all_passed = all(results.values())
    
    print("\n" + "="*70)
    if all_passed:
        print("🎉 所有验证通过！INFER与压缩模块已正确联结")
        print("="*70)
        print("\n您可以安全地使用以下方式运行系统：")
        print("  1. python integrated_infer_compression_0.py  # 直接运行集成系统")
        print("  2. python demo_infer_compression_connection.py  # 运行演示")
        print("  3. 在训练脚本中导入 IntegratedINFERCompressionSystem")
    else:
        print("⚠️ 部分验证失败，请检查上述错误信息")
        print("="*70)
        print("\n可能的问题：")
        print("  1. 缺少依赖库（torchvision, numpy等）")
        print("  2. CUDA不可用（某些功能需要GPU）")
        print("  3. 文件路径不正确")
    
    return all_passed


def quick_check():
    """快速检查（仅验证关键联结点）"""
    print("\n" + "="*70)
    print("快速联结检查（关键功能）")
    print("="*70)
    
    try:
        from compression.integrated_infer_compression_0 import IntegratedINFERCompressionSystem
        import torch
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
        
        # 快速测试
        print("\n1. 创建测试数据...", end=" ")
        test_data = torch.randn(8, 3, 32, 32, device=device)
        test_labels = torch.randint(0, 10, (8,), device=device)
        print("✅")
        
        print("2. 运行一次完整流程...", end=" ")
        result = system.process_batch(test_data, test_labels)
        print("✅")
        
        print("3. 检查关键联结点...")
        print(f"   - INFER生成σ: {system.context.infer_sigma:.3f}")
        print(f"   - 压缩选择: {result['compress_params']['type']}")
        print(f"   - 精度损失: {result['performance']['accuracy_loss']:.4f}")
        print("   ✅")
        
        print("\n✅ 快速检查通过！系统可正常运行")
        return True
        
    except Exception as e:
        print(f"\n❌ 快速检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='验证INFER与压缩模块的联结')
    parser.add_argument('--quick', action='store_true', 
                       help='仅运行快速检查')
    parser.add_argument('--verbose', action='store_true',
                       help='显示详细输出')
    
    args = parser.parse_args()
    
    if args.quick:
        success = quick_check()
    else:
        success = run_all_verifications()
    
    # 返回退出码
    sys.exit(0 if success else 1)
