import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 直接测试
print("开始测试...")
sys.stdout.flush()

from compression.integrated_custom_compressors import EnhancedCompressionAlgorithmFactory, EnhancedINFERAwareCompressionSelector
from compression.integrated_infer_compression_0 import IntegratedContext

# 🔥 强制使用GPU测试BHT（如果可用）
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"使用GPU设备: {device}")
else:
    device = torch.device('cpu')
    print(f"⚠️  警告：使用CPU设备，BHT将被过滤。建议使用GPU测试。")
sys.stdout.flush()

d = 10000
compressors = EnhancedCompressionAlgorithmFactory.create_all_compressors(d, device)
print(f"压缩器: {list(compressors.keys())}")
sys.stdout.flush()

if 'bht' not in compressors:
    print("ERROR: BHT not found!")
    sys.exit(1)

context = IntegratedContext(num_classes=10, device=device)
selector = EnhancedINFERAwareCompressionSelector(
    compressors=compressors,
    integrated_context=context,
    alpha=0.5,
    device=device
)

print(f"动作空间: {[a['type'] for a in selector.actions]}")
sys.stdout.flush()

# 检查BHT是否在动作空间中
bht_in_space = any('bht' in a['type'] for a in selector.actions)
if not bht_in_space:
    print("\n❌ BHT不在动作空间中！")
    if device.type == 'cpu':
        print("   原因：CPU模式下BHT被过滤（性能考虑）")
        print("   建议：使用GPU运行测试，或修改代码允许CPU测试BHT")
    sys.exit(1)
else:
    print(f"✅ BHT在动作空间中")
    sys.stdout.flush()

# 测试选择
counts = {}
print("\n开始选择测试...")
sys.stdout.flush()
for i in range(50):
    idx, params = selector.select_action()
    algo = params.get('type', 'unknown')
    counts[algo] = counts.get(algo, 0) + 1
    selector.update(0.7)
    if (i+1) % 10 == 0:
        print(f"Step {i+1}: {algo}")
        sys.stdout.flush()

print("\n结果:")
for algo, cnt in sorted(counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {algo}: {cnt}")

bht_count = sum(cnt for algo, cnt in counts.items() if 'bht' in algo)
print(f"\nBHT被选择: {bht_count} 次")

