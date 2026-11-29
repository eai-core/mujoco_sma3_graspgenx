#!/usr/bin/env bash
# Create one conda environment containing SAM 3, MuJoCo and GraspGenX.
set -euo pipefail

# 默认复用已验证的基础环境，再叠加 GraspGenX 运行依赖。
ENV_NAME="${ENV_NAME:-mujoco_sam3_graspgenx}"
BASE_ENV="${BASE_ENV:-mujoco_sam3}"
GRASPGENX_REPO="${GRASPGENX_REPO:-/home/hzh/GraspGenX}"

conda create -n "$ENV_NAME" --clone "$BASE_ENV" -y
# 以 editable 方式安装本地 GraspGenX，便于 worker 直接使用源码。
conda run --no-capture-output -n "$ENV_NAME" python -m pip install \
  --no-deps -e "$GRASPGENX_REPO"
conda run --no-capture-output -n "$ENV_NAME" python -m pip install --no-deps \
  omegaconf==2.4.0 trimesh==4.5.3 diffusers==0.11.1 addict==2.4.0 \
  pyzmq msgpack msgpack-numpy requests importlib-metadata \
  urllib3 charset-normalizer lazy-importer
# diffusers 0.11.1 requires the pre-1.0 Hugging Face download API.
# SAM 3 loads native checkpoints with this version as well.
conda run --no-capture-output -n "$ENV_NAME" python -m pip install --no-deps \
  huggingface-hub==0.25.2

# 最后做联合导入检查，确认三个模型的依赖处于同一环境。
conda run -n "$ENV_NAME" python -c \
  "import torch, sam3, mujoco, numpy, graspgenx; from sam3.model_builder import build_sam3_image_model; from graspgenx.grasp_server import GraspGenXSampler; print('unified environment OK', torch.__version__, torch.version.cuda, mujoco.__version__, numpy.__version__)"
