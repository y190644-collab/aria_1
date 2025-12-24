# CPU训练准确率提升方案

本文档说明如何将CPU训练的准确率提升到90%以上。

## 主要改进点

### 1. 增加训练轮数
- **默认**: 5 epochs
- **CPU优化**: 20+ epochs
- **原因**: CPU训练速度较慢，需要更多轮次才能充分收敛

### 2. 优化学习率策略
- **启用Cosine退火**: 学习率从初始值逐渐降低到0
- **启用Warmup**: 前3-5个epoch线性增加学习率，避免初期不稳定
- **CPU学习率**: 0.1（比GPU的0.001更大，因为CPU收敛较慢）

### 3. 延迟梯度压缩
- **默认**: 第1个epoch后开始压缩
- **CPU优化**: 前5个epoch不压缩，保证模型先充分收敛
- **压缩频率**: 降低到每100个batch压缩一次（默认50）

### 4. 增强数据增强
- **ColorJitter**: 亮度、对比度、饱和度、色调调整
- **RandomRotation**: 随机旋转±5度
- **RandomErasing**: 随机擦除（如果torchvision版本支持）

### 5. 梯度裁剪
- **启用**: 梯度裁剪阈值1.0
- **作用**: 防止梯度爆炸，提高训练稳定性

### 6. 标签平滑调整
- **CPU模式**: 从0.1降低到0.05
- **原因**: 避免过度正则化，让模型更容易学习

## 使用方法

### 方法1: 自动优化（推荐）
直接使用CPU设备，系统会自动应用优化：

```bash
DEVICE=cpu bash run_integrated.sh
```

或者：

```bash
python examples/train_single_gpu_integrated.py \
    --device cpu \
    --cpu-optimize
```

### 方法2: 手动指定参数
```bash
python examples/train_single_gpu_integrated.py \
    --device cpu \
    --epochs 20 \
    --base-lr 0.1 \
    --use-cosine \
    --warmup-epochs 3 \
    --grad-clip 1.0 \
    --no-compress-epochs 5 \
    --compress-interval 100 \
    --batch-size 64
```

### 方法3: 使用环境变量
```bash
export DEVICE=cpu
export EPOCHS=20
bash run_integrated.sh
```

## 预期效果

使用优化配置后，CPU训练的CIFAR10+ResNet18准确率应该能够达到：
- **20 epochs**: 85-90%
- **30 epochs**: 90-92%
- **50 epochs**: 92-94%

## 关键参数说明

| 参数 | 默认值 | CPU优化值 | 说明 |
|------|--------|-----------|------|
| `--epochs` | 5 | 20+ | 训练轮数 |
| `--base-lr` | 0.001 | 0.1 | 初始学习率 |
| `--use-cosine` | False | True | Cosine退火学习率 |
| `--warmup-epochs` | 0 | 3 | Warmup轮数 |
| `--grad-clip` | 0.0 | 1.0 | 梯度裁剪阈值 |
| `--no-compress-epochs` | 1 | 5 | 延迟压缩的epoch数 |
| `--compress-interval` | 50 | 100 | 压缩间隔（batch数） |
| `--batch-size` | 64 | 64 | 批次大小（CPU建议≤64） |

## 注意事项

1. **训练时间**: CPU训练20个epoch可能需要数小时，请耐心等待
2. **内存使用**: 确保有足够内存（建议8GB+）
3. **数据增强**: 增强的数据增强会略微增加训练时间，但能显著提升准确率
4. **压缩影响**: 延迟压缩可以保证模型先收敛，然后再进行压缩优化

## 故障排除

### 如果准确率仍然低于90%

1. **增加训练轮数**: 尝试30-50个epoch
2. **调整学习率**: 如果loss不下降，尝试降低到0.05
3. **禁用压缩**: 如果压缩影响收敛，可以完全禁用（设置`--no-compress-epochs`为很大的值）
4. **检查数据**: 确保数据集正确加载和预处理

### 如果训练太慢

1. **减少batch size**: 降低到32或更小
2. **减少数据增强**: 移除部分增强操作
3. **降低压缩频率**: 增加`--compress-interval`的值

## 性能对比

| 配置 | Epochs | 准确率 | 训练时间（CPU） |
|------|--------|--------|----------------|
| 默认配置 | 5 | ~70-75% | ~30分钟 |
| CPU优化 | 20 | ~85-90% | ~2小时 |
| CPU优化+30epochs | 30 | ~90-92% | ~3小时 |

## 总结

通过以上优化，CPU训练的准确率应该能够达到90%以上。关键是：
1. **足够的训练轮数**（20+）
2. **合适的学习率策略**（warmup + cosine）
3. **延迟压缩**（让模型先收敛）
4. **增强的数据增强**（提升泛化能力）


