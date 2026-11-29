#!/usr/bin/env bash
# Install into the caller's environment; never replace an existing conda environment.
set -euo pipefail
# 隔离用户 site-packages 和外部 PYTHONPATH，避免加载另一套 CUDA/NumPy。
export PYTHONNOUSERSITE=1
unset PYTHONPATH
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_PYTHON="${PYTHON:-}"
# 未显式指定解释器时，优先使用当前 conda 环境。
if [[ -z "$PROJECT_PYTHON" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    PROJECT_PYTHON="$CONDA_PREFIX/bin/python"
  else
    PROJECT_PYTHON="$(command -v python || command -v python3)"
  fi
fi
BASE_ONLY=0
SKIP_CHECKPOINT=0
# 手工解析选项，使基础 RGB-D 模式和完整 SAM 3 模式共用入口。
while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      [[ $# -ge 2 ]] || { echo "--python requires an interpreter path" >&2; exit 2; }
      PROJECT_PYTHON="$2"; shift 2 ;;
    --base-only|--cpu) BASE_ONLY=1; shift ;;
    --skip-checkpoint) SKIP_CHECKPOINT=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/setup_env.sh [--python PATH] [--base-only] [--skip-checkpoint]"
      echo "Default: Python 3.12+, CUDA 12.8 PyTorch + SAM 3; --base-only installs the color diagnostic baseline."
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
printf 'Setup Python: %s\n' "$PROJECT_PYTHON"
cd -- "$PROJECT_ROOT"
# 基础模式只安装 MuJoCo 与 RGB-D 诊断所需依赖。
if [[ "$BASE_ONLY" -eq 1 ]]; then
  "$PROJECT_PYTHON" -I -m pip --isolated install --no-user -r requirements-base.txt -i https://pypi.mirrors.ustc.edu.cn/simple
else
  "$PROJECT_PYTHON" -I -c 'import sys; sys.version_info >= (3, 12) or sys.exit("SAM 3 requires Python 3.12+. Create a new environment, e.g. conda create -n mujoco_sam3 python=3.12 pip")'
  "$PROJECT_PYTHON" -I -m pip --isolated install --no-user -r requirements.txt -i https://pypi.mirrors.ustc.edu.cn/simple
  SAM3_SOURCE="${SAM3_SOURCE:-/home/hzh/sam3}"
  if [[ ! -f "$SAM3_SOURCE/pyproject.toml" && ! -f "$SAM3_SOURCE/setup.py" ]]; then
    echo "SAM 3 source not found at $SAM3_SOURCE; set SAM3_SOURCE=/path/to/sam3" >&2
    exit 1
  fi
  printf 'Installing SAM 3 from local source: %s\n' "$SAM3_SOURCE"
  "$PROJECT_PYTHON" -I -m pip --isolated install --no-user --no-deps -e "$SAM3_SOURCE"
  if [[ "$SKIP_CHECKPOINT" -eq 0 ]]; then
    if "$PROJECT_PYTHON" -I -c 'import sys; sys.path.insert(0, "src"); from panda_pick_place.cli import resolve_checkpoint; sys.exit(resolve_checkpoint(None) is None)'; then
      echo "Reusing local SAM 3 weights in checkpoints/."
    else
      "$PROJECT_PYTHON" -I scripts/download_sam.py
    fi
  fi
fi
# 安装后立即导入关键库，尽早暴露动态库或版本不匹配。
"$PROJECT_PYTHON" -I -c 'import cv2, mujoco, numpy; print("MuJoCo", mujoco.__version__, "NumPy", numpy.__version__, "OpenCV", cv2.__version__)'
if [[ "$BASE_ONLY" -eq 0 ]]; then
  "$PROJECT_PYTHON" -I -c 'import torch; from sam3.model_builder import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor; print("SAM 3 import OK; PyTorch", torch.__version__, "CUDA", torch.version.cuda, "CUDA available", torch.cuda.is_available())'
fi
