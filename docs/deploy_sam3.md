# SAM 3 单方块项目部署

本版本的 `--backend sam` 只向 SAM 3 提供当前 RGB 和两条文本。没有前景点、候选点、输入框、颜色阈值提示或 Grounding DINO。模型输出掩码结合深度生成机械臂运动目标；不把仿真物体真值送入模型。

## 复制项目和真实权重

复制完整 `zts_mujoco` 项目，包括 `assets`、`src`、`scripts`、`requirements.txt` 和权重。当前本机的 `checkpoints/sam3-mirror` 是真实目录（不是软链接），其中包含 `sam3.safetensors`；复制到另一台机器时必须复制该权重文件本身。

复制时需跟随链接（例如 `rsync -aL`），或单独将实际的 `sam3.safetensors` 放到新机器的 `checkpoints/sam3-mirror/` 中。无需复制旧 conda 环境、验证临时环境和 `outputs`。

已下载的镜像文件为 3,449,860,632 字节，SHA-256：

```text
127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026
```

## 安装

在项目目录执行。创建环境的命令必须整行复制：

```bash
conda create -n mujoco_sam3 python=3.12 pip -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate mujoco_sam3
python -m pip install -r requirements.txt -i https://pypi.mirrors.ustc.edu.cn/simple --timeout 120 --retries 10
python -m pip install --no-deps -e /home/hzh/sam3
```

依赖使用 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、NumPy 1.26.4 和官方固定版本 SAM 3，适配 CUDA 12.8/RTX 50 系列。需要兼容的 NVIDIA 驱动与足够显存。安装后复用本地 `.safetensors`，不需要重新下载模型或进行 Hugging Face 登录。

## 无模型推理检查

下面只检查文件、包导入、API 和设备信息，不加载大模型，不运行图像推理：

```bash
python -I scripts/check_sam3.py --checkpoint checkpoints/sam3-mirror --sha256 127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026
python -I -m compileall -q src scripts tests run.py
bash -n run_gui.sh scripts/setup_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -I -m pytest -q
```

尚未安装完整环境时，可加 `--weights-only` 仅检查本地权重。

## 在目标 GPU 上验收和展示

先检查文本分割与 RGB-D 定位：

```bash
python -I run.py --backend sam --prompt "blue cube" --basket-prompt "orange basket" --checkpoint checkpoints/sam3-mirror --perception-only --output outputs/sam3_perception
```

检查 `segmentation.png`、`targets.json` 和 `perception_evaluation.json`。识别不正确时调整自己的文本或 `--sam-threshold`；无有效目标会明确报错，不会自动回退到颜色分割。

启动完整单方块抓放和 MuJoCo GUI：

```bash
python -I run.py --backend sam --prompt "blue cube" --basket-prompt "orange basket" --checkpoint checkpoints/sam3-mirror --viewer --realtime --keep-open --output outputs/gui_single
```

指定初始方块中心并显示完整抓放：

```bash
python -I scripts/validate_positions.py --backend sam \
  --prompt "blue cube" --basket-prompt "orange basket" \
  --checkpoint checkpoints/sam3-mirror \
  --cube-xyz 0.18 -0.18 0.0205 \
  --viewer --realtime --keep-open \
  --output outputs/single_custom_gui
```

位置仅在场景初始化时设置。感知仍只给 SAM 3 图像和文本，运动目标由输出掩码和深度计算。结果写入 `outputs/single_custom_gui/custom_00/` 和该输出目录的 `summary.json`；窗口关闭后汇总 CSV 完成写出。

也可以使用：

```bash
bash run_gui.sh --prompt "blue cube" --basket-prompt "orange basket"
```

启动脚本使用当前激活的环境。已支持自动查找 `checkpoints/sam3.pt`、`checkpoints/sam3.safetensors`、`checkpoints/sam3-mirror/sam3.pt`、`checkpoints/sam3-mirror/sam3.safetensors`；显式 `--checkpoint` 优先。

GUI 需在有桌面显示的会话中启动。`--keep-open` 会在抓放完成后保持窗口；无窗口运行时去掉 `--viewer --realtime --keep-open` 即可。

本机（RTX 4060 Laptop 8GB）已完成真实 SAM 3 分割、定位和抓放验收：感知误差 1.87 mm / 1.31 mm，单次抓放成功，5 个位置 5/5 成功。详见 [本机验证记录](local_validation_20261121.md)。
