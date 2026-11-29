# MuJoCo：SAM 3 + GraspGenX 不规则物体抓取

课程作业项目。SAM 3 根据文本描述从组合场景中分割目标，深度反投影生成点云，
GraspGenX 输出 6-DoF 抓取，Panda 在 MuJoCo 中完成抓取和入筐。

![组合场景](docs/media/unified_env_gear/overview_initial.png)

## 物体描述

`--prompt` 会直接传给 SAM 3：

| `--prompt` | 自动评估对象 | 形状 |
| --- | --- | --- |
| `green rock` | `rock` | 扁平不规则岩石 |
| `purple gear` | `gear` | 带径向齿的齿轮 |
| `red toy` | `pear` | 梨形物体 |
| `blue L-shaped handle` | `hammer` | L 形手柄 |
| `yellow small bottle` | `bottle` | 窄颈瓶 |

只需提供 `--prompt`，程序会自动选择对应的仿真评估对象，不需要传 `--object`。
SAM 3 默认置信度门限为 `0.05`；该值覆盖当前五种物体的正确高分候选，仍可通过
`--sam-threshold` 显式覆盖。

五种物体均已在组合场景中完成真实 SAM 3 + GraspGenX + MuJoCo 闭环验证：
双指抓取一直保持到主动释放，最终物体完整落在筐内并静置。rock 已改为多瓣、
不对称的扁平石块模型；red toy 因高窄轮廓采用筐上方主动释放。

## 方法

1. SAM 3 使用 RGB 图像和文本提示生成目标掩码。
2. 掩码与深度反投影成机器人 `link0` 坐标系点云。
3. GraspGenX 根据点云和 Panda 夹爪参数生成抓取候选。
4. 控制器执行 IK 预检、接近、闭爪、抬升、转移和释放。
5. MuJoCo 使用真实刚体、接触和摩擦完成抓取。

GraspGenX 只接收点云，不读取物体文本或仿真真值。

## 固定权重

权重已包含在项目内，运行时不需要额外参数：

```text
checkpoints/sam3-mirror/sam3.safetensors
checkpoints/graspgenx/release/gen/epoch_736.pth
checkpoints/graspgenx/release/dis/epoch_1056.pth
```

GraspGenX 官方 Panda 夹爪参数已写入代码：

```text
open width:      0.08 m
half-open width: 0.04 m
fingertip depth: 0.1034 m
```

## 环境

已验证统一 conda 环境：

```text
mujoco_sam3_graspgenx
Python 3.12
PyTorch 2.10.0+cu128
MuJoCo 3.12.0
NumPy 1.26.4
```

```bash
conda activate mujoco_sam3_graspgenx
cd /path/to/zts_mujoco_sam3
```

也可以不激活环境，`run_gui.sh` 会默认选择 `mujoco_sam3_graspgenx`；
如需使用其他解释器，设置 `PANDA_PYTHON=/path/to/python`。

## GUI 运行


```bash
bash run_gui.sh \
  --prompt "purple gear" \
  --basket-prompt "orange basket" \
  --grasp-backend graspgenx
```

窗口会显示五种物体的组合场景，并自动执行抓取。

## 无窗口运行

```bash
python run.py \
  --prompt "purple gear" \
  --basket-prompt "orange basket" \
  --grasp-backend graspgenx \
  --output outputs/gear
```

仅检查感知：

```bash
python run.py \
  --prompt "purple gear" \
  --basket-prompt "orange basket" \
  --perception-only \
  --output outputs/gear_perception
```

## 输出

```text
rgb.png
depth_m.npy
segmentation.png
targets.json
target_points_base.npy
grasps.json
result.json
overview_*.png
```

五种物体的最新验收产物位于
[outputs/final_verification_20261128](outputs/final_verification_20261128/)，
包括 SAM 3 分割、点云、GraspGenX 候选、阶段截图和最终物理评估。

## 验证

```text
63 tests passed
pip check: No broken requirements found
```

真实 RTX 4060 验收：

```text
purple gear           success=true, stable_until_release=true
green rock            success=true, stable_until_release=true
red toy               success=true, stable_until_release=true
blue L-shaped handle  success=true, stable_until_release=true
yellow small bottle   success=true, stable_until_release=true
```

## 文档

- [架构与坐标](docs/architecture.md)
- [SAM 3 部署](docs/deploy_sam3.md)
- [组合场景验证](docs/combined_validation_20261122.md)
- [五物体最终验收（2026-11-28）](docs/five_object_validation_20261128.md)
- [权重说明](checkpoints/README.md)

## 第三方组件

Panda 模型来自 MuJoCo Menagerie，详情见
[assets/THIRD_PARTY.md](assets/THIRD_PARTY.md)。SAM 3 和 GraspGenX
分别遵循其官方许可证。
