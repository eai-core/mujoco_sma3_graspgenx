# 本机 SAM 3 抓放验证记录（2026-11-21）

## 机器与环境

| 项目 | 实际配置 |
|---|---|
| 项目目录 | `/home/hzh/zts_mujoco_sam3` |
| conda 环境 | `mujoco_sam3` |
| Python | 3.12.16 |
| PyTorch / torchvision | `2.10.0+cu128` / `0.25.0+cu128` |
| PyTorch CUDA 运行时 | 12.8 |
| MuJoCo / NumPy / OpenCV | 3.12.0 / 1.26.4 / 4.11.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8GB，`sm_89` |
| NVIDIA 驱动 | 595.99.02 |

RTX 4060 使用与 RTX 50 相同的 cu128 wheel；`sm_89` CUDA kernel 实测可用。

## 权重

| 项目 | 值 |
|---|---|
| 文件 | `checkpoints/sam3-mirror/sam3.safetensors` |
| 大小 | 3,449,860,632 字节 |
| SHA-256 | `127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026` |
| 来源 | `https://hf-mirror.com/AEmotionStudio/sam3/resolve/main/sam3.safetensors` |

`checkpoints/sam3-mirror` 已重建为真实目录，不再是指向 `/var/tmp` 的软链接。下载时使用 8 路 HTTP Range 并行请求后合并，并完成 SHA-256 校验。

## 安装命令

```bash
conda create -n mujoco_sam3 python=3.12 pip -y \
  --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate mujoco_sam3
cd /home/hzh/zts_mujoco_sam3

# uv 在本机比 pip 解析更快
python -m pip install uv -i https://pypi.mirrors.ustc.edu.cn/simple

# 阿里云 PyTorch wheel 镜像
mkdir -p /tmp/wheels
curl -L --fail -o /tmp/wheels/torch.whl \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.10.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl"
curl -L --fail -o /tmp/wheels/torchvision.whl \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torchvision-0.25.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl"

# requirements.txt 中 torch/torchvision 由上面的本地 wheel 提供
sed '/^--extra-index-url/d' requirements.txt > /tmp/requirements-uv.txt
uv pip install --python "$CONDA_PREFIX/bin/python" \
  /tmp/wheels/torch.whl /tmp/wheels/torchvision.whl \
  -r /tmp/requirements-uv.txt \
  --index-url https://pypi.mirrors.ustc.edu.cn/simple

# SAM 3 源码（本地 checkout）
uv pip install --python "$CONDA_PREFIX/bin/python" --no-deps -e /home/hzh/sam3
```

`requirements.txt` 和 `requirements-rtx50.txt` 已移除不可访问的 GitHub zip 源。直连 GitHub 时本机缺少可验证的 CA 链，需要时可用 `-c http.sslVerify=false` 或使用本地 checkout。

## 静态检查与测试

```bash
python -I scripts/check_sam3.py --checkpoint checkpoints/sam3-mirror \
  --sha256 127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026

python -I -m compileall -q src scripts tests run.py
bash -n run_gui.sh scripts/setup_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -I -m pytest -q
```

结果：

- `check_sam3.py`：1156 个 `detector.*` 张量，SHA-256 通过，识别到 RTX 4060 与 7.6 GiB 显存
- `compileall`：通过
- `bash -n`：通过
- pytest：**51 passed**
- `uv pip check`：78 个包全部兼容

## 感知验收

```bash
MUJOCO_GL=egl python -I run.py --backend sam \
  --prompt "blue cube" --basket-prompt "orange basket" \
  --sam-threshold 0.2 --checkpoint checkpoints/sam3-mirror \
  --perception-only --output outputs/sam3_perception_local
```

结果：

| 指标 | 值 |
|---|---|
| `Coor1` 误差 | 1.867 mm |
| `Coor2` 误差 | 1.313 mm |
| cube 分数 / 像素 | 0.8047 / 286 |
| basket 分数 / 像素 | 0.2773 / 6760 |

`orange basket` 在默认阈值 0.5 下被拒绝；当前场景使用 `--sam-threshold 0.2`。

## 完整抓放

```bash
MUJOCO_GL=egl python -I run.py --backend sam \
  --prompt "blue cube" --basket-prompt "orange basket" \
  --sam-threshold 0.2 --checkpoint checkpoints/sam3-mirror \
  --record --output outputs/sam3_full_local
```

`result.json`：

- `success: true`
- `inside_basket_xy: true`
- `resting_on_floor: true`
- 最终方块中心 `[0.4497, 0.1989, 0.0350]`
- 仿真时间 18.1 s
- 阶段 TCP 误差 0.10–0.20 mm

## 多位置验收

```bash
MUJOCO_GL=egl python -I scripts/validate_positions.py --backend sam \
  --prompt "blue cube" --basket-prompt "orange basket" \
  --sam-threshold 0.2 --checkpoint checkpoints/sam3-mirror \
  --positions-file configs/validation_10.json \
  --only default near_center middle far_right far_left \
  --output outputs/sam3_validation_local
```

结果：**5/5 成功**（`default`、`near_center`、`middle`、`far_right`、`far_left`），每个位置均完成抓取、抬升和放入篮子。

## 产物

| 目录 | 内容 |
|---|---|
| `outputs/sam3_perception_local/` | RGB、深度、掩码、分割图、标定、`targets.json`、误差 |
| `outputs/sam3_full_local/` | 完整抓放结果、阶段截图、`overview.mp4` |
| `outputs/sam3_validation_local/` | 5 位置验收汇总与每例产物 |

## 颜色基线回归

```bash
MUJOCO_GL=egl python -I run.py --backend color --output outputs/color_local
```

`success: true`，`inside_basket_xy: true`，`resting_on_floor: true`，原有颜色基线未被破坏。

## GUI 验证

```bash
DISPLAY=:0 python -I run.py --backend sam \
  --prompt "blue cube" --basket-prompt "orange basket" \
  --sam-threshold 0.2 --checkpoint checkpoints/sam3-mirror \
  --viewer --realtime --output outputs/sam3_gui_local
```

任务完成并写出 `success: true`。本机 MuJoCo 3.12 + GLFW 在窗口关闭后的进程退出阶段会发生段错误（用一个只打开/关闭 viewer 的最小脚本也能复现），属于本机 GL/WM 退出清理问题，不影响任务结果和已写出的产物；无头 EGL 运行退出正常。

## 限制

- 仅验证单方块场景；多物体、任意物体抓取属于后续任务。
- GUI 退出阶段存在上述环境相关的段错误，建议演示时使用 `--keep-open`。
- 历史 SAM 1 结果见 `docs/gpu_validation.md`，不作为本次 SAM 3 成功率证明。
