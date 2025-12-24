"""
单独测试BHT压缩方法是否会被选择
"""
import torch
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compression.integrated_custom_compressors import (
    EnhancedCompressionAlgorithmFactory,
    EnhancedINFERAwareCompressionSelector,
    CustomIntegratedINFERCompressionSystem
)
from compression.integrated_infer_compression_0 import IntegratedContext

def test_bht_initialization():
    """测试BHT是否成功初始化"""
    print("=" * 70)
    print("测试1: BHT压缩器初始化")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    d = 10000  # 测试用的参数维度
    compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
    
    print(f"\n成功初始化的压缩器: {list(compressors.keys())}")
    
    # 检查BHT
    if 'bht' in compressors:
        print("✅ BHT压缩器初始化成功")
        return True
    else:
        print("❌ BHT压缩器初始化失败")
        return False

def test_bht_in_action_space():
    """测试BHT是否在动作空间中"""
    print("\n" + "=" * 70)
    print("测试2: BHT是否在动作空间中")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = 10000
    
    # 创建压缩器
    compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
    
    # 创建上下文
    context = IntegratedContext(num_classes=10, device=device)
    
    # 创建选择器
    selector = EnhancedINFERAwareCompressionSelector(
        compressors=compressors,
        integrated_context=context,
        alpha=0.5,
        device=device
    )
    
    # 检查动作空间
    action_types = [action['type'] for action in selector.actions]
    print(f"动作空间中的压缩器: {action_types}")
    
    bht_in_space = any('bht' in action_type for action_type in action_types)
    if bht_in_space:
        bht_actions = [action for action in selector.actions if 'bht' in action['type']]
        print(f"✅ BHT在动作空间中: {[a['type'] for a in bht_actions]}")
        return True
    else:
        print("❌ BHT不在动作空间中")
        return False

def test_bht_selection():
    """测试BHT是否会被选择"""
    print("\n" + "=" * 70)
    print("测试3: BHT是否会被选择（多次测试）")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = 10000
    
    # 创建完整系统
    system = CustomIntegratedINFERCompressionSystem(
        num_classes=10,
        d=d,
        infer_alpha=0.5,
        compress_alpha=0.5,
        device=device,
        exploration_strategy="adaptive_epsilon"
    )
    
    # 统计选择结果
    selection_count = {}
    total_tests = 50
    
    print(f"进行 {total_tests} 次选择测试...")
    print("-" * 70)
    
    for i in range(total_tests):
        # 模拟数据
        test_data = torch.randn(32, 3, 32, 32, device=device)
        test_labels = torch.randint(0, 10, (32,), device=device)
        
        # 处理批次（会触发压缩选择）
        try:
            result = system.process_batch(test_data, test_labels)
            selected_algo = result['compress_params'].get('type', 'unknown')
            selection_count[selected_algo] = selection_count.get(selected_algo, 0) + 1
            
            if (i + 1) % 10 == 0:
                print(f"  已完成 {i+1}/{total_tests} 次测试...")
        except Exception as e:
            print(f"  测试 {i+1} 失败: {e}")
            continue
    
    print("-" * 70)
    print("\n选择统计:")
    print("-" * 70)
    for algo, count in sorted(selection_count.items(), key=lambda x: x[1], reverse=True):
        percentage = count / total_tests * 100
        print(f"  {algo:20s}: {count:3d} 次 ({percentage:5.1f}%)")
    
    # 检查BHT是否被选择
    bht_selected = any('bht' in algo for algo in selection_count.keys())
    if bht_selected:
        bht_count = sum(count for algo, count in selection_count.items() if 'bht' in algo)
        print(f"\n✅ BHT被选择了 {bht_count} 次")
        return True
    else:
        print(f"\n❌ BHT从未被选择")
        return False

def test_bht_forced_selection():
    """强制测试BHT选择（直接调用选择器）"""
    print("\n" + "=" * 70)
    print("测试4: 强制测试BHT选择（直接调用选择器）")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = 10000
    
    # 创建压缩器
    compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
    
    # 创建上下文
    context = IntegratedContext(num_classes=10, device=device)
    
    # 创建选择器
    selector = EnhancedINFERAwareCompressionSelector(
        compressors=compressors,
        integrated_context=context,
        alpha=0.5,
        device=device,
        exploration_strategy="adaptive_epsilon"
    )
    
    # 检查BHT是否在动作空间中
    bht_indices = [i for i, action in enumerate(selector.actions) if 'bht' in action['type']]
    if not bht_indices:
        print("❌ BHT不在动作空间中，无法测试")
        return False
    
    print(f"BHT动作索引: {bht_indices}")
    print(f"BHT动作: {[selector.actions[i]['type'] for i in bht_indices]}")
    
    # 多次选择
    selection_count = {}
    total_tests = 100
    
    print(f"\n进行 {total_tests} 次直接选择测试...")
    print("-" * 70)
    
    for i in range(total_tests):
        try:
            action_idx, action_params = selector.select_action()
            selected_algo = action_params.get('type', 'unknown')
            selection_count[selected_algo] = selection_count.get(selected_algo, 0) + 1
            
            # 模拟奖励更新（随机奖励，让算法学习）
            reward = torch.rand(1).item() * 0.5 + 0.5  # 0.5-1.0之间的奖励
            selector.update(reward)
            
            if (i + 1) % 20 == 0:
                print(f"  已完成 {i+1}/{total_tests} 次测试...")
        except Exception as e:
            print(f"  测试 {i+1} 失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("-" * 70)
    print("\n选择统计:")
    print("-" * 70)
    for algo, count in sorted(selection_count.items(), key=lambda x: x[1], reverse=True):
        percentage = count / total_tests * 100
        print(f"  {algo:20s}: {count:3d} 次 ({percentage:5.1f}%)")
    
    # 检查BHT是否被选择
    bht_selected = any('bht' in algo for algo in selection_count.keys())
    if bht_selected:
        bht_count = sum(count for algo, count in selection_count.items() if 'bht' in algo)
        print(f"\n✅ BHT被选择了 {bht_count} 次")
        return True
    else:
        print(f"\n❌ BHT从未被选择")
        print(f"\n调试信息:")
        print(f"  动作空间大小: {len(selector.actions)}")
        print(f"  探索概率: {selector.epsilon:.4f}")
        print(f"  总步数: {selector.total_steps}")
        return False

def main():
    """运行所有测试"""
    print("\n" + "=" * 70)
    print("BHT压缩方法选择测试")
    print("=" * 70)
    
    results = {}
    
    # 测试1: BHT初始化
    results['initialization'] = test_bht_initialization()
    
    # 测试2: BHT在动作空间中
    results['in_action_space'] = test_bht_in_action_space()
    
    # 测试3: BHT选择（通过完整系统）
    if results['initialization'] and results['in_action_space']:
        results['selection'] = test_bht_selection()
    else:
        print("\n⚠️  跳过测试3（BHT未初始化或不在动作空间中）")
        results['selection'] = False
    
    # 测试4: 强制测试BHT选择
    if results['initialization'] and results['in_action_space']:
        results['forced_selection'] = test_bht_forced_selection()
    else:
        print("\n⚠️  跳过测试4（BHT未初始化或不在动作空间中）")
        results['forced_selection'] = False
    
    # 总结
    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)
    print(f"  1. BHT初始化:        {'✅ 通过' if results['initialization'] else '❌ 失败'}")
    print(f"  2. BHT在动作空间:    {'✅ 通过' if results['in_action_space'] else '❌ 失败'}")
    print(f"  3. BHT被选择(系统):   {'✅ 通过' if results.get('selection', False) else '❌ 失败'}")
    print(f"  4. BHT被选择(直接):   {'✅ 通过' if results.get('forced_selection', False) else '❌ 失败'}")
    
    if all(results.values()):
        print("\n🎉 所有测试通过！BHT压缩方法可以正常工作。")
    else:
        print("\n⚠️  部分测试失败，请检查上述输出以了解详情。")

if __name__ == "__main__":
    main()

