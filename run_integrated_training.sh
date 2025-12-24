#!/bin/bash

# 集成训练运行脚本
# 文件位置: 项目根目录/run_integrated_training.sh
# 用法: bash run_integrated_training.sh

echo "========================================================================"
echo "  INFER + 自定义压缩算法集成训练脚本"
echo "========================================================================"

# 设置日志文件
LOG_FILE="training_integrated_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "训练日志: $LOG_FILE"
echo "开始时间: $(date)"
echo ""

# 检查CUDA
if ! command -v nvidia-smi &> /dev/null; then
    echo "警告: 未检测到NVIDIA GPU，将使用CPU训练"
    DEVICE="cpu"
else
    echo "GPU信息:"
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
    DEVICE="cuda"
fi

# 检查Python环境
echo ""
echo "检查Python环境..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"

if [ $? -ne 0 ]; then
    echo "错误: PyTorch未正确安装"
    exit 1
fi

# 检查compression模块
echo ""
echo "检查compression模块..."
python -c "import compression; compression.check_module_health()"

if [ $? -ne 0 ]; then
    echo "错误: compression模块未正确安装"
    echo "请运行: python test_custom_integration_0.py"
    exit 1
fi

# 创建必要的目录
mkdir -p ./data
mkdir -p ./checkpoints

echo ""
echo "========================================================================"
echo "开始训练..."
echo "========================================================================"

# 测试1: SimpleNet + MNIST (快速验证)
echo ""
echo "=== 测试1: SimpleNet + MNIST (快速验证) ==="
echo "开始时间: $(date)"
python examples/train_single_gpu_integrated.py \
    --net SimpleNet \
    --dataset MNIST \
    --epochs 2 \
    --batch-size 64 \
    --base-lr 0.01 \
    --device $DEVICE \
    --infer-alpha 0.5 \
    --compress-alpha 0.5

if [ $? -ne 0 ]; then
    echo "错误: 测试1失败"
    exit 1
fi

echo "结束时间: $(date)"
if [ "$DEVICE" = "cuda" ]; then
    echo "GPU使用情况:"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -i 0
fi
echo "=== 测试1完成 ==="

# 测试2: ResNet18 + CIFAR10 (标准训练)
echo ""
echo "=== 测试2: ResNet18 + CIFAR10 (标准训练) ==="
echo "开始时间: $(date)"
python examples/train_single_gpu_integrated.py \
    --net ResNet18 \
    --dataset CIFAR10 \
    --epochs 5 \
    --batch-size 64 \
    --base-lr 0.001 \
    --device $DEVICE \
    --infer-alpha 0.5 \
    --compress-alpha 0.5

if [ $? -ne 0 ]; then
    echo "错误: 测试2失败"
    exit 1
fi

echo "结束时间: $(date)"
if [ "$DEVICE" = "cuda" ]; then
    echo "GPU使用情况:"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -i 0
fi
echo "=== 测试2完成 ==="

# 可选：测试3: ResNet50 + CIFAR10 (大模型训练)
# 取消注释以下代码以启用
# echo ""
# echo "=== 测试3: ResNet50 + CIFAR10 (大模型训练) ==="
# echo "开始时间: $(date)"
# python examples/train_single_gpu_integrated.py \
#     --net ResNet50 \
#     --dataset CIFAR10 \
#     --epochs 10 \
#     --batch-size 32 \
#     --base-lr 0.001 \
#     --device $DEVICE \
#     --infer-alpha 0.8 \
#     --compress-alpha 0.8
# 
# if [ $? -ne 0 ]; then
#     echo "错误: 测试3失败"
#     exit 1
# fi
# 
# echo "结束时间: $(date)"
# if [ "$DEVICE" = "cuda" ]; then
#     echo "GPU使用情况:"
#     nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -i 0
# fi
# echo "=== 测试3完成 ==="

# 显示最终状态
echo ""
echo "========================================================================"
echo "所有训练完成！"
echo "========================================================================"
echo "完成时间: $(date)"
echo "训练日志已保存到: $LOG_FILE"

if [ "$DEVICE" = "cuda" ]; then
    echo ""
    echo "最终GPU使用情况:"
    nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits -i 0
fi

echo ""
echo "生成的文件:"
ls -lh best_model_*.pth 2>/dev/null || echo "  (未生成模型文件)"

echo ""
echo "查看训练结果:"
echo "  - 训练日志: $LOG_FILE"
echo "  - 最佳模型: best_model_*.pth"
echo ""
echo "完成！"
