#!/bin/bash

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/home/users/astar/ares/zhangxi1/scratch/dual_linucb}
LOG_DIR=${LOG_DIR:-"$PROJECT_ROOT/logs"}
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/single_gpu_train_log_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== 集成单GPU训练启动 ====="
echo "开始时间: $(date)"
echo "工作目录: $PROJECT_ROOT"

cd "$PROJECT_ROOT"

echo "当前用户: $(whoami)"
echo "当前主机: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "PATH=$PATH"

echo "===== Python/PyTorch 环境检查 ====="
echo "Python 命令: $(which python)"
python - <<'PY'
import os
import platform
import torch

print(f"Python版本: {platform.python_version()}")
print(f"Conda环境: {os.environ.get('CONDA_DEFAULT_ENV', '未激活')}")
print(f"PyTorch版本: {getattr(torch, '__version__', '未知')}")
print(f"CUDA编译版本: {getattr(torch.version, 'cuda', 'N/A')}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU数量: {torch.cuda.device_count()}")
    current = torch.cuda.current_device()
    print(f"当前GPU索引: {current}")
    try:
        print(f"当前GPU名称: {torch.cuda.get_device_name(current)}")
    except Exception as err:
        print(f"无法获取GPU名称: {err}")
else:
    print("⚠️  当前环境CUDA不可用，将回落到CPU")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "===== GPU 状态 (nvidia-smi) ====="
    nvidia-smi
else
    echo "⚠️  未检测到 nvidia-smi，跳过GPU状态输出"
fi

export PYTHONPATH="$PROJECT_ROOT/compression:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

if [[ "${SKIP_DATASET_CHECK:-0}" != "1" ]]; then
    CANDIDATE_DIRS=()
    if [[ -z "${CIFAR_DIR:-}" ]]; then
        CANDIDATE_DIRS=(
            "$PROJECT_ROOT/data/cifar/data/dir"
            "$PROJECT_ROOT/data/cifar"
            "$PROJECT_ROOT/data"
        )
        for candidate in "${CANDIDATE_DIRS[@]}"; do
            if [[ -f "$candidate/data_batch_1" ]]; then
                CIFAR_DIR=$candidate
                break
            elif [[ -f "$candidate/cifar-10-batches-py/data_batch_1" ]]; then
                CIFAR_DIR="$candidate/cifar-10-batches-py"
                break
            fi
        done
    fi

    if [[ -z "${CIFAR_DIR:-}" || ! -f "$CIFAR_DIR/data_batch_1" ]]; then
        echo "❌ 未检测到 CIFAR-10 数据集。已检查路径:"
        if ((${#CANDIDATE_DIRS[@]} > 0)); then
            printf '  - %s\n' "${CANDIDATE_DIRS[@]}"
        else
            echo "  - CIFAR_DIR=${CIFAR_DIR:-<未设置>}"
        fi
        echo "请在登录节点准备数据集，或通过设置 CIFAR_DIR 指向包含 data_batch_1 的目录。"
        cat <<'EOF'
# 登录节点下载示例
python - <<'PY'
from torchvision.datasets import CIFAR10
CIFAR10(root='data/cifar/data/dir', train=True, download=True)
CIFAR10(root='data/cifar/data/dir', train=False, download=True)
PY

# 或者在提交作业前导出自定义路径
export CIFAR_DIR=/path/to/cifar-10-batches-py
EOF
        exit 2
    else
        echo "✓ 检测到 CIFAR-10 数据集: $CIFAR_DIR"
        if [[ "$CIFAR_DIR" != "$PROJECT_ROOT/data/cifar/data/dir" ]]; then
            TARGET_DIR="$PROJECT_ROOT/data/cifar/data/dir"
            mkdir -p "$TARGET_DIR"
            if [[ "$CIFAR_DIR" != "$TARGET_DIR" ]]; then
                LINK_PATH="$TARGET_DIR/cifar-10-batches-py"
                if [[ ! -e "$LINK_PATH" ]]; then
                    echo "创建符号链接 $LINK_PATH -> $CIFAR_DIR"
                    ln -s "$CIFAR_DIR" "$LINK_PATH"
                fi
            fi
        fi
    fi
fi

BATCH_SIZE=${BATCH_SIZE:-64}
EPOCHS=${EPOCHS:-5}
NET=${NET:-ResNet18}
DEVICE=${DEVICE:-cuda}
EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-}

# CPU优化：如果使用CPU，自动应用优化参数
if [[ "$DEVICE" == "cpu" ]] || [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "🔧 检测到CPU模式，应用优化配置以提升准确率"
    if [[ "$EPOCHS" -le 5 ]]; then
        EPOCHS=20
        echo "  → 调整EPOCHS: $EPOCHS"
    fi
    if [[ -z "$EXTRA_TRAIN_ARGS" ]] || [[ "$EXTRA_TRAIN_ARGS" != *"--cpu-optimize"* ]]; then
        EXTRA_TRAIN_ARGS="--cpu-optimize $EXTRA_TRAIN_ARGS"
        echo "  → 添加CPU优化参数"
    fi
fi

echo "===== 训练配置 ====="
echo "BATCH_SIZE=$BATCH_SIZE"
echo "EPOCHS=$EPOCHS"
echo "NET=$NET"
echo "DEVICE=$DEVICE"
echo "附加参数: ${EXTRA_TRAIN_ARGS:-<none>}"

TRAIN_CMD=(
    python -u examples/train_single_gpu_integrated.py
    --batch-size "$BATCH_SIZE"
    --epochs "$EPOCHS"
    --net "$NET"
    --device "$DEVICE"
    --disable-hw-monitor
)

# CPU模式：添加额外优化参数
if [[ "$DEVICE" == "cpu" ]]; then
    TRAIN_CMD+=(
        --use-cosine
        --warmup-epochs 3
        --grad-clip 1.0
        --compress-interval 100
        --no-compress-epochs 5
    )
fi

if [[ -n "$EXTRA_TRAIN_ARGS" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS=($EXTRA_TRAIN_ARGS)
    TRAIN_CMD+=("${EXTRA_ARGS[@]}")
fi

echo "===== 训练命令 ====="
printf ' %q' "${TRAIN_CMD[@]}"
echo

set +e
"${TRAIN_CMD[@]}"
EXIT_CODE=$?
set -e

echo "===== 训练结束 ====="
echo "结束时间: $(date)"
echo "退出代码: $EXIT_CODE"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "===== 训练后GPU状态 ====="
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
fi

echo "训练日志已保存至: $LOG_FILE"

exit $EXIT_CODE