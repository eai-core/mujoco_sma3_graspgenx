#!/usr/bin/env bash
# GUI 启动器：自动选择统一环境，并把用户参数原样转发给 run.py。
set -euo pipefail
# 无论从哪个目录调用，都切到项目根目录。
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PANDA_ENV="${PANDA_ENV:-mujoco_sam3_graspgenx}"
# 优先使用显式 PANDA_PYTHON；否则从已激活环境或 conda 环境列表解析解释器。
if [[ -z "${PANDA_PYTHON:-}" ]]; then
  if [[ "${CONDA_DEFAULT_ENV:-}" == "$PANDA_ENV" ]]; then
    PANDA_PYTHON="$CONDA_PREFIX/bin/python"
  elif command -v conda >/dev/null 2>&1; then
    PANDA_PYTHON="$(conda run -n "$PANDA_ENV" python -c 'import sys; print(sys.executable)' | tail -n 1)"
  else
    PANDA_PYTHON="$(command -v python || command -v python3)"
  fi
fi
if [[ ! -x "$PANDA_PYTHON" ]]; then
  printf 'Cannot find Python for conda environment %s; set PANDA_PYTHON explicitly.\n' "$PANDA_ENV" >&2
  exit 1
fi
printf 'GUI Python: %s\n' "$PANDA_PYTHON"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
# --viewer 会启用 GLFW；--keep-open 让演示结束后保留 MuJoCo 窗口。
exec "$PANDA_PYTHON" run.py --viewer --realtime --keep-open "$@"
