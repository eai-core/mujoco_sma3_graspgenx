# 优化前的方块坐标验证（2026-10-17）

本报告记录优化前版本的结果。原控制器快照位于 `outputs/optimization_20261017/before/control.py`；当前算法的验收结果见 [优化报告](optimization_20261017.md)。

结论：当前逻辑能处理多种新位置，但不能保证任意坐标抓取成功，配置范围内也存在失败点。

新建独立 conda 环境 `/home/robot/miniconda3/envs/mujoco`，禁用用户 site-packages 并清空外部 PYTHONPATH。Python 3.10.22、MuJoCo 3.12.0、PyTorch 2.6.0+cpu、torchvision 0.21.0+cpu、SAM ViT-B。依赖检查通过；原有测试 11 passed。模块来源见 [环境检查](../outputs/position_validation_20261017/isolated/environment_check.json)。

## 方法与结果

保持原有相机、筐、Panda、颜色提示、SAM 分割、RGB-D 定位、IK 和接触控制不变，仅在 home 重置后设置方块初始自由关节位姿。此后不改写方块位置。运动目标来自视觉，物体真值仅用于结果评估。

运行 67 组：默认位置 1 组、7×7 网格 49 组、固定种子 20261017 的随机位置 12 组、特殊位置 5 组。网格与默认位置存在一次重复。全部使用 SAM，无颜色回退；颜色诊断另存。

| 类别 | 次数 | 闭爪双指接触 | 成功抬升至 >0.20 m | 完整抓放成功 |
|---|---:|---:|---:|---:|
| reference | 1 | 1 | 1 | 1 |
| grid | 49 | 39 | 38 | 38 |
| random | 12 | 10 | 10 | 10 |
| special | 5 | 1 | 1 | 1 |
| 合计 | 67 | 51 | 50 | 50 |

完整成功要求闭爪、抬升时均有双指接触，抬升高度超过 0.20 m，最终按原 `evaluate_success()` 判定：方块完整位于筐内、底面距筐底 <6 mm、平移速度 <0.03 m/s。失败分类：`{'ik_failed': 7, 'slipped': 1, 'tracking_error': 5, 'workspace_rejected': 3, 'perception_failed': 1}`。

初始穿透超过 1 mm 的 7 组单独标记，涉及方块与筐的重叠；这些测试不能视作合法的空桌面摆放。排除这些组以及全部特殊组后，默认/网格/随机的 55 组中，完整成功 48 组。该比例只描述本次样本，不代表任意位置的统计成功率。

![位置测试结果](../outputs/position_validation_20261017/isolated/positions.png)

## 网格结果

坐标为初始方块**中心**，单位米；网格初始 z=0.0205，桌面 z=0。P=完整成功，I=IK 失败，T=轨迹跟踪误差，S=抬升滑落，V=视觉失败，G=闭爪未夹住，M=最终放置失败；星号表示初始穿透超过 1 mm。

| y / x (m) | 0.18 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.73 |
|---|---|---|---|---|---|---|---|
| 0.42 | P | P | P | P | P | P | I |
| 0.30 | P | P | T* | T* | T* | P | P |
| 0.12 | I | P | S* | T* | P* | P | P |
| 0.00 | I | I | P | P | P | P | P |
| -0.18 | I | P | P | P | P | P | P |
| -0.30 | P | P | P | P | P | P | P |
| -0.42 | P | P | P | P | P | P | I |

## 失败明细

| 用例 | 初始中心 xyz (m) | 类型 | 原始错误 |
|---|---|---|---|
| grid_0_2 | (0.18, -0.18, 0.0205) | ik_failed | IK failed at [ 0.17987434 -0.17944218  0.01999147]: position error 0.0047 m, orientation error 0.0077 rad |
| grid_0_3 | (0.18, 0.0, 0.0205) | ik_failed | IK failed at [0.18110599 0.         0.28      ]: position error 0.0059 m, orientation error 0.0126 rad |
| grid_0_4 | (0.18, 0.12, 0.0205) | ik_failed | IK failed at [0.18115302 0.11941849 0.23418265]: position error 0.0005 m, orientation error 0.0010 rad |
| grid_1_3 | (0.25, 0.0, 0.0205) | ik_failed | IK failed at [0.24982853 0.         0.01999147]: position error 0.0030 m, orientation error 0.0049 rad |
| grid_2_4 | (0.35, 0.12, 0.0205) | slipped | Cube slipped during lift |
| grid_2_5 | (0.35, 0.3, 0.0205) | tracking_error | descend: TCP tracking error 0.0145 m exceeds 0.0080 m |
| grid_3_4 | (0.45, 0.12, 0.0205) | tracking_error | descend: TCP tracking error 0.0285 m exceeds 0.0080 m |
| grid_3_5 | (0.45, 0.3, 0.0205) | tracking_error | descend: TCP tracking error 0.0387 m exceeds 0.0080 m |
| grid_4_5 | (0.55, 0.3, 0.0205) | tracking_error | descend: TCP tracking error 0.0098 m exceeds 0.0080 m |
| grid_6_0 | (0.73, -0.42, 0.0205) | ik_failed | IK failed at [ 0.72961366 -0.41869843  0.28      ]: position error 0.0493 m, orientation error 0.0043 rad |
| grid_6_6 | (0.73, 0.42, 0.0205) | ik_failed | IK failed at [0.72961366 0.41869843 0.28      ]: position error 0.0493 m, orientation error 0.0046 rad |
| random_02 | (0.481964, 0.152325, 0.0205) | tracking_error | descend: TCP tracking error 0.0739 m exceeds 0.0080 m |
| random_07 | (0.204384, 0.008702, 0.0205) | ik_failed | IK failed at [0.20407799 0.0086365  0.27189366]: position error 0.0003 m, orientation error 0.0007 rad |
| outside_x_low | (0.1, -0.18, 0.0205) | workspace_rejected | Detected target is outside the configured tabletop workspace |
| outside_x_high | (0.8, -0.18, 0.0205) | workspace_rejected | Detected target is outside the configured tabletop workspace |
| outside_y | (0.45, -0.48, 0.0205) | workspace_rejected | Detected target is outside the configured tabletop workspace |
| basket_center | (0.45, 0.2, 0.0355) | perception_failed | Basket center is occluded or its floor is not a stable plane |

## 原因与适用范围

- 控制器先限定 `0.15 < x < 0.75`、`abs(y) < 0.45`、`-0.02 < z < 0.16`；这是对视觉目标 Coor1/Coor2 的检查，z 不是方块初始中心高度。通过检查仍需满足固定朝下姿态和整条路径的 IK。
- 当前路径使用固定 0.28 m 安全高度、垂直下降和固定夹爪朝向，没有通用避障、重规划或抓取重试。
- 方块与筐初始重叠时，物理稳定过程可能将它推离原坐标；每组同时保存 requested/settled 坐标，不能只看初始坐标解释结果。
- 高处初始化的方块先受重力下落，再进行感知。这不能证明任意三维悬空位置都能抓取。
- 这次固定方块颜色、尺寸和初始旋转，使用理想仿真 RGB-D。没有验证任意物体姿态、遮挡、运动目标或真实相机噪声。

## 改坐标时的关键帧注意事项

只改 `assets/scene.xml` 的 `blue_cube body pos` 不够：入口会调用 `mj_resetDataKeyframe()`，home 的自由关节 qpos 会覆盖它。实测将 body pos 改成 `(0.60,-0.30,0.0205)` 后，重置 home 又回到 `(0.45,-0.18,0.0205)`。见 [记录](../outputs/position_validation_20261017/isolated/keyframe_check.json)。应同步修改 home qpos，或使用本次脚本在重置后设初始位姿。

## 复现命令

```bash
source /home/robot/miniconda3/etc/profile.d/conda.sh
conda activate mujoco
cd /home/robot/zts_files/zts_mujoco

# 默认位置：原始完整 SAM 流程
python run.py --backend sam --output outputs/manual_sam

# 全部 67 组
python scripts/validate_positions.py --backend sam --output outputs/manual_positions

# 自定义位置：参数是方块初始中心，单位米
python scripts/validate_positions.py --backend sam \
  --cube-xyz 0.45 -0.18 0.0205 \
  --cube-xyz 0.18 -0.18 0.0205 \
  --output outputs/manual_custom

# 项目原有测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest -q
```

自定义命令会依次测试两个指定位置；第一个成功，第二个在优化前是 IK 失败反例；当前算法的结果见优化报告。批量脚本退出 2 表示存在抓放失败用例；初始化异常会抛出错误。逐组错误写入各用例 result.json。只启动一个 SAM 验证进程，避免本机同时加载多个模型造成内存不足。

数据文件：[完整 JSON](../outputs/position_validation_20261017/isolated/sweep/summary.json)、[CSV](../outputs/position_validation_20261017/isolated/sweep/summary.csv)、[日志](../outputs/position_validation_20261017/isolated/sweep.log)、[环境导出](../outputs/position_validation_20261017/isolated/environment.yml)、[依赖版本](../outputs/position_validation_20261017/isolated/requirements.freeze.txt)。每个用例目录包含初始 RGB、深度、标定、目标坐标、阶段和接触记录；完成流程的用例还包含最终 RGB。
