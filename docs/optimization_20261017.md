# 抓取算法优化与 10 次验收（2026-10-17）

结果：在新建的 `mujoco` 隔离 conda 环境中，预先固定的 10 个不同坐标通过完整 SAM 视觉抓放，连续 **10/10 成功**，脚本退出码 0。同一组坐标在优化前的 SAM 扫描中为 **5/10 成功**，5 个原先失败位置全部恢复。项目测试 **17 passed**。

这次固定验收清单包含 5 个近基座失败点和 5 个已成功的对照点，在最终倾斜抓取修改前保存于 `configs/validation_10.json`。所有点均无超过 1 mm 的初始方块穿透。

## 改动

- 在 `control.py` 中根据感知抓取中心选择姿态：XY 半径 <0.30 m 时，绕基座 Y 轴向外倾斜 45°；其余位置保持竖直。靠近、下降和抬升使用同一姿态，转移到筐上方时恢复竖直。
- 原固定竖直抓手在部分近基座路径上会卡在关节限位附近。倾斜改变腕部可达路径，并保留与轴对齐方块相应的夹爪闭合方向。
- 每段运动先在独立 IK 数据中求解全部路点，通过后才驱动物理仿真。中间路点 IK 失败时，该段不启动。每个路点的迭代上限从 180 增至 350。
- 新增固定坐标文件、`--positions-file` 验证入口、5 个近基座真实接触回归测试及中间 IK 失败时不启动动作的测试。
- 更新文档和环境安装默认路径，指向 `/home/robot/miniconda3/envs/mujoco`。

SAM、RGB-D 定位、物体尺寸、接触参数、筐位置和成功判据均保持原值。方块只在测试初始化时设置位置；抓取过程中由接触与摩擦搬运，没有绑定、瞬移或真值坐标驱动抓取。

## 逐次结果

| 用例 | 初始中心 xyz，米 | 优化前 SAM | 优化后 SAM | 抓取倾角 | 最大 TCP 误差，mm |
|---|---|---|---|---|---:|
| default | (0.45, -0.18, 0.0205) | 成功 | 成功 | 0° | 0.20 |
| near_left | (0.18, -0.18, 0.0205) | IK 失败 | 成功 | 45° | 0.20 |
| near_center | (0.18, 0, 0.0205) | IK 失败 | 成功 | 45° | 0.33 |
| near_right | (0.18, 0.12, 0.0205) | IK 失败 | 成功 | 45° | 0.25 |
| inner_center | (0.25, 0, 0.0205) | IK 失败 | 成功 | 45° | 0.32 |
| near_random | (0.204384, 0.008702, 0.0205) | IK 失败 | 成功 | 45° | 0.33 |
| left | (0.25, -0.3, 0.0205) | 成功 | 成功 | 0° | 0.20 |
| middle | (0.35, 0, 0.0205) | 成功 | 成功 | 0° | 1.99 |
| far_right | (0.65, 0.3, 0.0205) | 成功 | 成功 | 0° | 0.35 |
| far_left | (0.73, -0.18, 0.0205) | 成功 | 成功 | 0° | 0.30 |

每次成功都要求闭爪和抬升阶段的双指接触、方块抬升超过 0.20 m，并通过原 `evaluate_success()`：方块完整位于筐内、底面距筐底 <0.006 m、平移速度 <0.03 m/s。

![优化前后对比](../outputs/optimization_20261017/comparison.png)

## 复现

```bash
source /home/robot/miniconda3/etc/profile.d/conda.sh
conda activate mujoco
cd /home/robot/zts_files/zts_mujoco

# 固定 10 个位置的完整 SAM 验收
python scripts/validate_positions.py --backend sam \
  --positions-file configs/validation_10.json \
  --output outputs/validation_10

# 单独验证原先失败的近基座位置（参数为方块初始中心，单位米）
python scripts/validate_positions.py --backend sam \
  --cube-xyz 0.18 -0.18 0.0205 --output outputs/custom_position

# 17 项项目测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest -q
```

一次只运行一个 SAM 进程。`summary.json` 和 `summary.csv` 包含逐次结果，退出 0 表示全部成功、2 表示存在抓放失败；初始化异常会报错。每组保存初始 RGB、深度、分割图、感知目标、阶段接触、最终 RGB 和完整结果。

## 证据和边界

- [SAM 10 次完整结果](../outputs/optimization_20261017/sam_10/summary.json)、[CSV](../outputs/optimization_20261017/sam_10/summary.csv)、[执行日志](../outputs/optimization_20261017/sam_10.log)。
- [前后逐点对比](../outputs/optimization_20261017/comparison.json)、[源文件与初始穿透检查](../outputs/optimization_20261017/acceptance_check.json)、[测试日志](../outputs/optimization_20261017/pytest_final.log)。
- [原控制器快照](../outputs/optimization_20261017/before/control.py)、[控制改动 diff](../outputs/optimization_20261017/control.diff)、[优化前扫描报告](position_validation_20261017.md)。
- 隔离环境和依赖版本沿用 [环境检查](../outputs/position_validation_20261017/isolated/environment_check.json)，SAM 运行元数据保存模型版本与源文件 SHA-256。

10/10 是这份预先固定清单的观测结果，不是任意坐标或真实机器人的百分百保证。本次保持颜色、尺寸和初始旋转不变，使用理想静态仿真；未证明越界、筐边重叠、遮挡、任意姿态或动态目标都能成功。分段 IK 预检不等同于通用碰撞规划。
