"""简单测试BHT选择"""
import torch
import sys
import os

# 强制刷新输出
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 70, flush=True)
print("开始测试BHT压缩方法选择", flush=True)
print("=" * 70, flush=True)

try:
    from compression.integrated_custom_compressors import (
        EnhancedCompressionAlgorithmFactory,
        EnhancedINFERAwareCompressionSelector
    )
    from compression.integrated_infer_compression_0 import IntegratedContext
    
    print("\n✅ 导入成功", flush=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}", flush=True)
    
    # 创建压缩器
    print("\n创建压缩器...", flush=True)
    d = 10000
    compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
    print(f"可用压缩器: {list(compressors.keys())}", flush=True)
    
    # 检查BHT
    if 'bht' in compressors:
        print("✅ BHT压缩器存在")
    else:
        print("❌ BHT压缩器不存在")
        sys.exit(1)
    
    # 创建上下文和选择器
    print("\n创建选择器...")
    context = IntegratedContext(num_classes=10, device=device)
    selector = EnhancedINFERAwareCompressionSelector(
        compressors=compressors,
        integrated_context=context,
        alpha=0.5,
        device=device
    )
    
    # 检查动作空间
    action_types = [action['type'] for action in selector.actions]
    print(f"动作空间: {action_types}")
    
    bht_actions = [a for a in selector.actions if 'bht' in a['type']]
    if bht_actions:
        print(f"✅ BHT在动作空间中: {[a['type'] for a in bht_actions]}")
    else:
        print("❌ BHT不在动作空间中")
        sys.exit(1)
    
    # 测试选择
    print("\n进行100次选择测试...")
    selection_count = {}
    for i in range(100):
        action_idx, action_params = selector.select_action()
        algo = action_params.get('type', 'unknown')
        selection_count[algo] = selection_count.get(algo, 0) + 1
        
        # 更新奖励
        reward = 0.7  # 固定奖励
        selector.update(reward)
        
        if (i + 1) % 20 == 0:
            print(f"  已完成 {i+1}/100 次")
    
    print("\n选择统计:")
    for algo, count in sorted(selection_count.items(), key=lambda x: x[1], reverse=True):
        print(f"  {algo}: {count} 次 ({count/100*100:.1f}%)")
    
    # 检查BHT
    bht_count = sum(count for algo, count in selection_count.items() if 'bht' in algo)
    if bht_count > 0:
        print(f"\n✅ 成功！BHT被选择了 {bht_count} 次")
    else:
        print(f"\n❌ 失败！BHT从未被选择")
        print(f"  探索概率: {selector.epsilon:.4f}")
        print(f"  总步数: {selector.total_steps}")
        
except Exception as e:
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 70)
print("测试完成")
print("=" * 70)

