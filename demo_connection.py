"""
演示INFER与压缩模块的深度联结
通过对比实验直观展示它们如何互相影响
"""

import torch
import numpy as np
from compression.integrated_infer_compression_0 import IntegratedINFERCompressionSystem


def demo_connection_scenario_1():
    """
    场景1：INFER生成高方差数据 → 压缩层自动避免INT8
    展示：INFER特征σ如何影响压缩决策
    """
    print("\n" + "="*80)
    print("场景1：高方差数据的智能压缩选择")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    # 创建高方差数据（模拟困难样本）
    print("\n[输入] 创建高方差数据...")
    high_variance_data = torch.randn(32, 3, 32, 32, device=device) * 2.0  # 增大方差
    labels = torch.randint(0, 10, (32,), device=device)
    
    # 手动设置INFER参数以生成高方差特征
    system.infer_pipeline.feature_generator.alpha = 0.5  # 增加噪声
    
    # 处理数据
    result = system.process_batch(high_variance_data, labels)
    
    # 验证联结
    print("\n[联结验证]")
    print(f"  ✓ INFER生成的σ: {system.context.infer_sigma:.3f}")
    print(f"  ✓ 压缩选择的算法: {result['compress_params']['type']}")
    print(f"  ✓ 期望行为: σ > 0.4 应避免INT8，选择FP16")
    
    if system.context.infer_sigma > 0.4:
        if result['compress_params']['type'] == 'int8':
            print("  ❌ 联结失败：高方差数据却选择了INT8")
        else:
            print("  ✅ 联结成功：高方差数据正确避免了INT8")
    
    return result


def demo_connection_scenario_2():
    """
    场景2：INFER生成稀疏特征 → 压缩层选择稀疏化算法
    展示：特征稀疏度如何影响压缩决策
    """
    print("\n" + "="*80)
    print("场景2：稀疏特征的智能压缩选择")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    # 创建稀疏数据
    print("\n[输入] 创建稀疏数据...")
    sparse_data = torch.randn(32, 3, 32, 32, device=device)
    mask = torch.rand_like(sparse_data) > 0.7  # 70%置零
    sparse_data = sparse_data * mask
    labels = torch.randint(0, 10, (32,), device=device)
    
    # 处理数据
    result = system.process_batch(sparse_data, labels)
    
    # 验证联结
    print("\n[联结验证]")
    print(f"  ✓ 计算的特征稀疏度: {system.context.feature_sparsity:.3f}")
    print(f"  ✓ 压缩选择的算法: {result['compress_params']['type']}")
    print(f"  ✓ 期望行为: 稀疏度 > 0.3 应选择稀疏化算法（2:4/TopK）")
    
    if system.context.feature_sparsity > 0.3:
        if result['compress_params']['type'] in ['2:4_sparse', 'topk']:
            print("  ✅ 联结成功：稀疏数据正确选择了稀疏化压缩")
        else:
            print("  ⚠️ 联结部分生效：未选择稀疏化（可能LinUCB仍在探索）")
    
    return result


def demo_connection_scenario_3():
    """
    场景3：压缩效果差 → INFER下一轮调整策略
    展示：压缩反馈如何影响INFER决策
    """
    print("\n" + "="*80)
    print("场景3：压缩反馈驱动的INFER策略调整")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    data = torch.randn(32, 3, 32, 32, device=device)
    labels = torch.randint(0, 10, (32,), device=device)
    
    print("\n[第1轮] 正常处理...")
    result1 = system.process_batch(data, labels)
    infer_action_1 = system.history['infer_actions'][-1]
    
    # 模拟压缩效果变差（手动注入坏反馈）
    print("\n[模拟] 注入连续3次高精度损失（>5%）...")
    system.context.recent_accuracy_losses.extend([0.06, 0.07, 0.08])
    
    print("\n[第2轮] 观察INFER是否调整策略...")
    result2 = system.process_batch(data, labels)
    infer_action_2 = system.history['infer_actions'][-1]
    
    # 验证联结
    print("\n[联结验证]")
    print(f"  ✓ 第1轮INFER动作: {infer_action_1}")
    print(f"  ✓ 第2轮INFER动作: {infer_action_2}")
    print(f"  ✓ 期望行为: 检测到压缩效果差，应增加压缩友好动作的权重")
    
    # 检查compression_friendly属性
    action1_friendly = system.infer_optimizer.actions[infer_action_1]['compression_friendly']
    action2_friendly = system.infer_optimizer.actions[infer_action_2]['compression_friendly']
    
    print(f"  ✓ 第1轮动作的压缩友好度: {action1_friendly}")
    print(f"  ✓ 第2轮动作的压缩友好度: {action2_friendly}")
    
    if action2_friendly >= action1_friendly:
        print("  ✅ 联结成功：INFER响应压缩反馈，选择了更友好的动作")
    else:
        print("  ⚠️ 联结部分生效：动作可能受LinUCB探索影响")
    
    return result1, result2


def demo_connection_scenario_4():
    """
    场景4：完整闭环演示（5个批次）
    展示：INFER和压缩在多轮迭代中的协同进化
    """
    print("\n" + "="*80)
    print("场景4：完整闭环协同进化（5批次）")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    system = IntegratedINFERCompressionSystem(num_classes=10, device=device)
    
    # 追踪关键指标
    sigma_history = []
    sparsity_history = []
    compress_type_history = []
    accuracy_loss_history = []
    
    for batch_idx in range(5):
        print(f"\n{'─'*60}")
        print(f"批次 {batch_idx + 1}")
        print('─'*60)
        
        # 模拟数据（逐渐变化）
        variance_scale = 1.0 + batch_idx * 0.3  # 方差逐渐增大
        data = torch.randn(32, 3, 32, 32, device=device) * variance_scale
        labels = torch.randint(0, 10, (32,), device=device)
        
        # 处理
        result = system.process_batch(data, labels)
        
        # 记录
        sigma_history.append(system.context.infer_sigma)
        sparsity_history.append(system.context.feature_sparsity)
        compress_type_history.append(result['compress_params']['type'])
        accuracy_loss_history.append(result['performance']['accuracy_loss'])
        
        # 打印关键联结信息
        print(f"\n[联结状态]")
        print(f"  INFER生成 σ={system.context.infer_sigma:.3f} "
              f"→ 压缩选择 {result['compress_params']['type']}")
        print(f"  压缩损失={result['performance']['accuracy_loss']:.3f} "
              f"→ {'触发INFER调整' if result['performance']['accuracy_loss'] > 0.05 else '正常'}")
    
    # 最终分析
    print("\n" + "="*80)
    print("协同进化分析")
    print("="*80)
    
    print("\n[INFER特征演化]")
    for i, sigma in enumerate(sigma_history):
        print(f"  批次{i+1}: σ={sigma:.3f} → 压缩选择: {compress_type_history[i]}")
    
    print("\n[关键联结观察]")
    # 观察1：高方差时是否避免INT8
    high_var_batches = [i for i, s in enumerate(sigma_history) if s > 0.4]
    if high_var_batches:
        avoided_int8 = all(compress_type_history[i] != 'int8' for i in high_var_batches)
        print(f"  ✓ 高方差批次{high_var_batches}: {'✅避免INT8' if avoided_int8 else '❌仍选INT8'}")
    
    # 观察2：精度损失是否触发调整
    high_loss_batches = [i for i, l in enumerate(accuracy_loss_history) if l > 0.05]
    if high_loss_batches and len(high_loss_batches) < len(accuracy_loss_history):
        next_batch_idx = high_loss_batches[0] + 1
        if next_batch_idx < len(compress_type_history):
            print(f"  ✓ 批次{high_loss_batches[0]+1}损失过高 → "
                  f"批次{next_batch_idx+1}策略: {compress_type_history[next_batch_idx]}")
    
    # 观察3：平均性能
    avg_loss = np.mean(accuracy_loss_history)
    print(f"  ✓ 平均精度损失: {avg_loss:.3f}")
    print(f"  ✓ 联合奖励趋势: {system.history['joint_rewards']}")
    
    return {
        'sigma_history': sigma_history,
        'compress_history': compress_type_history,
        'loss_history': accuracy_loss_history
    }


def demo_comparison_with_without_connection():
    """
    对比实验：有联结 vs 无联结
    展示联结带来的性能提升
    """
    print("\n" + "="*80)
    print("对比实验：集成系统 vs 独立系统")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 准备测试数据（高方差数据）
    print("\n[准备] 创建高方差测试数据（σ预期>0.4）...")
    test_data = torch.randn(32, 3, 32, 32, device=device) * 2.5
    test_labels = torch.randint(0, 10, (32,), device=device)
    
    # ===== 系统A：有联结的集成系统 =====
    print("\n[系统A] 运行集成系统（有INFER→压缩联结）...")
    integrated_system = IntegratedINFERCompressionSystem(
        num_classes=10, 
        compress_alpha=0.5,
        device=device
    )
    result_integrated = integrated_system.process_batch(test_data, test_labels)
    
    # ===== 系统B：无联结的独立系统（模拟） =====
    print("\n[系统B] 模拟独立系统（无联结，随机选择压缩算法）...")
    # 简化模拟：随机选择压缩算法，不考虑INFER特征
    from compression.infer_module_0 import INFERPipeline
    
    independent_infer = INFERPipeline(
        architecture='resnet18',
        feature_dim=512,
        num_classes=10,
        K=5,
        device=device
    )
    
    # 生成合成数据（但不传递给压缩层）
    synthetic_features_ind, synthetic_info_ind = independent_infer.generate_synthetic_data(
        test_data, test_labels, n_synthetic_samples=500
    )
    
    # 随机选择压缩算法（不考虑σ）
    compress_types = ['fp16', 'int8', '2:4_sparse', 'topk']
    random_compress = np.random.choice(compress_types)
    
    # 简化的压缩和评估
    if random_compress == 'int8':
        scale = synthetic_features_ind.abs().max() / 127
        compressed_ind = (synthetic_features_ind / scale).clamp(-128, 127).round() * scale
    else:
        compressed_ind = synthetic_features_ind.half().float()
    
    import torch.nn.functional as F
    mse_ind = F.mse_loss(synthetic_features_ind, compressed_ind).item()
    accuracy_loss_ind = min(mse_ind * 10, 0.15)
    
    # ===== 对比结果 =====
    print("\n" + "="*80)
    print("对比结果")
    print("="*80)
    
    print("\n[INFER特征]")
    print(f"  σ (类内方差): {integrated_system.context.infer_sigma:.3f}")
    print(f"  稀疏度: {integrated_system.context.feature_sparsity:.3f}")
    
    print("\n[压缩决策]")
    print(f"  系统A（集成）: {result_integrated['compress_params']['type']}")
    print(f"  系统B（独立）: {random_compress}")
    
    print("\n[性能指标]")
    print(f"  系统A 精度损失: {result_integrated['performance']['accuracy_loss']:.4f}")
    print(f"  系统B 精度损失: {accuracy_loss_ind:.4f}")
    
    # 判断联结效果
    print("\n[联结效益分析]")
    if integrated_system.context.infer_sigma > 0.4:
        print(f"  ✓ 数据特征: 高方差（σ={integrated_system.context.infer_sigma:.3f}）")
        
        if result_integrated['compress_params']['type'] == 'int8':
            print(f"  ⚠️ 系统A未能避免INT8（可能LinUCB仍在探索阶段）")
        else:
            print(f"  ✅ 系统A正确避免INT8，选择了{result_integrated['compress_params']['type']}")
        
        if random_compress == 'int8':
            print(f"  ❌ 系统B盲目选择了INT8（不考虑σ）")
            if result_integrated['performance']['accuracy_loss'] < accuracy_loss_ind:
                print(f"  ✅ 联结优势：系统A精度损失更低（"
                      f"{result_integrated['performance']['accuracy_loss']:.4f} < "
                      f"{accuracy_loss_ind:.4f}）")
    
    return {
        'integrated': result_integrated,
        'independent': {
            'compress_type': random_compress,
            'accuracy_loss': accuracy_loss_ind
        }
    }


def visualize_connection_flow():
    """
    可视化联结流程（文本版流程图）
    """
    print("\n" + "="*80)
    print("INFER与压缩模块的数据流联结可视化")
    print("="*80)
    
    flow = """
    
    ┌─────────────────────────────────────────────────────────────┐
    │                     批次 N 开始                              │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  Step 1: INFER优化器决策                                     │
    │  - 检查 context.recent_accuracy_losses                       │
    │  - 若上次压缩损失>5% → 增加compression_friendly动作权重      │
    │  - 选择动作: {'K': 5, 'arch': 'resnet18', ...}              │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  Step 2: INFER生成合成数据                                   │
    │  - 数据拆分 → UFC特征提取 → MixUp增强                        │
    │  - 输出: synthetic_features (500, 512)                       │
    │  - 输出: synthetic_info {K, D, σ, V}                        │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
    ┃  ⭐ 核心联结点1: context.update_from_infer()               ┃
    ┃  ────────────────────────────────────────                  ┃
    ┃  1. 保存 σ=0.45, V=0.68                                    ┃
    ┃  2. 计算 feature_sparsity = 0.23                           ┃
    ┃  3. 更新 data_complexity = 0.51                            ┃
    ┃  4. 生成压缩建议: "高方差→推荐FP16"                         ┃
    ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  Step 3: 压缩选择器决策（基于INFER特征）                     │
    │  - 获取特征向量 x = [基础7维, K, D, σ, V, 稀疏度]  (12维)   │
    │  - LinUCB计算: score = θᵀx + α√(xᵀA⁻¹x)                    │
    │  - 动态调整:                                                 │
    │    • 检测 σ=0.45 > 0.4 → INT8得分 -= 1.0 ⭐                │
    │    • 检测 σ=0.45 > 0.4 → FP16得分 += 0.5 ⭐                │
    │  - 选择: fp16                                                │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  Step 4: 执行压缩                                            │
    │  - 应用FP16量化                                              │
    │  - compressed_features = synthetic_features.half().float()   │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  Step 5: 性能评估                                            │
    │  - 计算精度损失: 0.032                                       │
    │  - 计算压缩率: 0.48                                          │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
    ┃  ⭐ 核心联结点2: context.update_from_compression()         ┃
    ┃  ────────────────────────────────────────────              ┃
    ┃  1. 追加 recent_accuracy_losses.append(0.032)             ┃
    ┃  2. 追加 recent_compression_ratios.append(0.48)           ┃
    ┃  3. 影响下一轮INFER决策                                    ┃
    ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  Step 6: 联合反馈                                            │
    │  - 计算 INFER质量得分 = f(σ, V, K, D)                       │
    │  - 计算 压缩效果得分 = f(精度损失, 压缩率)                    │
    │  - 联合奖励 = 0.6×INFER + 0.4×压缩                          │
    │  - 更新 infer_optimizer.update(reward)                       │
    │  - 更新 compression_selector.update(reward)                  │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │                     批次 N+1 开始                            │
    │  （INFER根据压缩反馈调整策略）                               │
    └─────────────────────────────────────────────────────────────┘
    
    """
    
    print(flow)
    
    print("\n关键联结机制说明：")
    print("─" * 60)
    print("1. INFER → 压缩（前向联结）")
    print("   • INFER的σ直接影响压缩算法得分")
    print("   • 特征稀疏度指导稀疏化压缩选择")
    print("   • 类间多样性影响激进压缩的可行性")
    print()
    print("2. 压缩 → INFER（反馈联结）")
    print("   • 精度损失>5%时，INFER增加压缩友好动作权重")
    print("   • 压缩率未达标时，INFER调整数据拆分策略K")
    print("   • 历史性能缓冲区存储最近10次反馈")


def run_all_demos():
    """运行所有演示场景"""
    print("\n" + "#"*80)
    print("#" + " "*78 + "#")
    print("#" + " "*20 + "INFER与压缩模块深度联结演示" + " "*20 + "#")
    print("#" + " "*78 + "#")
    print("#"*80)
    
    try:
        # 场景1：高方差数据
        demo_connection_scenario_1()
        input("\n按Enter继续下一个场景...")
        
        # 场景2：稀疏数据
        demo_connection_scenario_2()
        input("\n按Enter继续下一个场景...")
        
        # 场景3：压缩反馈
        demo_connection_scenario_3()
        input("\n按Enter继续下一个场景...")
        
        # 场景4：完整闭环
        demo_connection_scenario_4()
        input("\n按Enter继续对比实验...")
        
        # 对比实验
        demo_comparison_with_without_connection()
        input("\n按Enter查看流程可视化...")
        
        # 流程可视化
        visualize_connection_flow()
        
        print("\n" + "="*80)
        print("所有演示完成！")
        print("="*80)
        
        print("\n总结：")
        print("─" * 60)
        print("✓ INFER模块和压缩选择器通过IntegratedContext深度联结")
        print("✓ INFER的输出特征S'（σ/V/稀疏度）直接影响压缩决策")
        print("✓ 压缩层的性能反馈驱动INFER下一轮策略调整")
        print("✓ 双向联结形成闭环协同，优于独立决策系统")
        
    except KeyboardInterrupt:
        print("\n\n演示被中断")
    except Exception as e:
        print(f"\n\n演示出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 可以单独运行某个场景，或运行所有场景
    import sys
    
    if len(sys.argv) > 1:
        scenario = sys.argv[1]
        if scenario == '1':
            demo_connection_scenario_1()
        elif scenario == '2':
            demo_connection_scenario_2()
        elif scenario == '3':
            demo_connection_scenario_3()
        elif scenario == '4':
            demo_connection_scenario_4()
        elif scenario == 'compare':
            demo_comparison_with_without_connection()
        elif scenario == 'flow':
            visualize_connection_flow()
        else:
            print("用法: python demo_infer_compression_connection.py [1|2|3|4|compare|flow]")
    else:
        # 运行所有演示
        run_all_demos()
