#!/bin/bash
# 日志文件（含时间戳，方便追溯）
LOG_FILE="single_gpu_train_log_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1  # 日志同时输出到终端和文件

# 1. 检查A100 GPU状态（确认1块GPU可用）
echo "===== 单GPU状态检查 ====="
nvidia-smi  # 显示当前GPU信息，确认有1块A100被分配

# 2. 检查Python和PyTorch环境（确保CUDA可用）
echo -e "\n===== 环境兼容性检查 ====="
python -V  # 确认Python版本正确
python -c "import torch; 
print(f'PyTorch版本: {torch.__version__}'); 
print(f'CUDA版本: {torch.version.cuda}'); 
print(f'GPU可用: {torch.cuda.is_available()}, 设备名: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

# 3. 执行你的单GPU训练命令（补全--net参数，例如ResNet18）
echo -e "\n===== 开始单GPU训练 ====="
python examples/train_single_gpu_integrated.py \
    --batch-size 8 \
    --epochs 1 \
    --net ResNet18  # 替换为你的网络名称（如ResNet50等） \
    --device cuda  # 强制使用GPU（可选，确保不默认用CPU）

# 4. 训练结束提示
echo -e "\n===== 训练结束 ====="
echo "训练日志已保存至：$LOG_FILE"
echo "当前GPU状态："
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv