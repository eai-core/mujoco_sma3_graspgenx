#!/usr/bin/env bash
# Verify or prepare the separate GraspGenX conda environment.
set -euo pipefail
# 验收脚本只检查源码、CUDA 和 checkpoint 路径，不启动推理服务。
GRASPGENX_ENV="${GRASPGENX_ENV:-mujoco_sam3_graspgenx}"
GRASPGENX_REPO="${GRASPGENX_REPO:-/home/hzh/GraspGenX}"

if [[ ! -f "$GRASPGENX_REPO/graspgenx/__init__.py" ]]; then
  echo "GraspGenX source not found at $GRASPGENX_REPO" >&2
  echo "Set GRASPGENX_REPO=/path/to/GraspGenX" >&2
  exit 1
fi

printf 'Checking conda environment: %s\n' "$GRASPGENX_ENV"
# 在目标 conda 环境中执行最小导入与设备检查。
conda run --no-capture-output -n "$GRASPGENX_ENV" python - \
  "$GRASPGENX_REPO" <<'PY'
import sys
import torch

repo = sys.argv[1]
sys.path.insert(0, repo)
import graspgenx
from graspgenx import get_checkpoints_version_dir, get_gripper_descriptions_root

print("GraspGenX source:", graspgenx.__file__)
print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))
print("Gripper descriptions:", get_gripper_descriptions_root())
print("Checkpoint root:", get_checkpoints_version_dir())
PY
