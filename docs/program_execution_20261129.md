# SAM 3 + GraspGenX + MuJoCo 程序完整运行说明

本文说明程序从进程启动到最终物理判定的完整执行过程。重点不是命令列表，而是每个
模块为什么被调用、接收什么数据、执行什么计算、把结果交给谁。

## 1. 程序目标

输入只有目标物体的自然语言描述，例如：

```text
黄色小瓶
```

实际项目使用的英文 SAM 3 prompt 为：

```text
yellow small bottle
```

程序需要完成以下闭环：

```text
文本 prompt
  -> SAM 3 图像分割
  -> RGB-D 深度反投影
  -> 目标表面点云
  -> GraspGenX 6-DoF 抓取候选
  -> Panda IK 与可达性筛选
  -> MuJoCo 接近、闭爪、抬升、转移、释放
  -> 物理状态评估
  -> JSON/PNG/NPY/可选 MP4 产物
```

GraspGenX 不接收物体类别、仿真 body 名、真实位姿或真实几何；它只接收点云和 Panda
夹爪参数。仿真真值只在感知结束后用于计算误差，以及最后判断物体是否在筐内静置。

## 2. 进程入口

### 2.1 GUI 入口

主要入口：

```bash
bash run_gui.sh --prompt "red toy" \
  --basket-prompt "orange basket" \
  --grasp-backend graspgenx
```

`run_gui.sh` 的执行过程：

1. 使用 `cd "$(dirname "$BASH_SOURCE")"` 切换到项目根目录。
2. 读取 `PANDA_ENV`，默认值为 `mujoco_sam3_graspgenx`。
3. 如果设置了 `PANDA_PYTHON`，直接使用该解释器。
4. 如果当前已激活目标环境，使用 `$CONDA_PREFIX/bin/python`。
5. 否则调用：

```bash
conda run -n mujoco_sam3_graspgenx python -c \
  "import sys; print(sys.executable)"
```

6. 禁止用户 site-packages，并清空外部 `PYTHONPATH`。
7. 执行：

```bash
<python> run.py \
  --viewer \
  --realtime \
  --keep-open \
  <用户原始参数>
```

`--viewer` 打开 MuJoCo GLFW 窗口；`--realtime` 按真实时间速度播放；`--keep-open`
在任务结束后保留窗口。

### 2.2 无窗口入口

```bash
MUJOCO_GL=egl conda run --no-capture-output \
  -n mujoco_sam3_graspgenx \
  python -I run.py \
  --prompt "purple gear" \
  --basket-prompt "orange basket" \
  --grasp-backend graspgenx
```

`-I` 表示隔离模式，`MUJOCO_GL=egl` 表示使用离屏 EGL 渲染。

### 2.3 `run.py`

`run.py` 首先把项目的 `src/` 插入 `sys.path`：

```python
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
```

然后调用：

```python
from panda_pick_place.cli import main
raise SystemExit(main())
```

因此无论从哪个目录启动，导入的都是当前 checkout 的源码，而不是旧安装版本。

## 3. 总体调用链

```mermaid
flowchart TD
    A[run_gui.sh 或 run.py] --> B[cli.main]
    B --> C[解析并校验参数]
    C --> D[从 prompt 推断 ObjectProfile]
    D --> E[选择 MuJoCo scene]
    E --> F[定位 SAM 3 checkpoint]
    F --> G[构建 SAMSegmenter]
    G --> H[加载 MuJoCo Model/Data]
    H --> I[RGBDCamera.capture]
    I --> J[SAMSegmenter.segment]
    J --> K[mask 反投影为 link0 点云]
    K --> L[定位 Coor1 和 Coor2]
    L --> M[释放 SAM 3 显存]
    M --> N[启动 GraspGenX worker]
    N --> O[生成并重排抓取候选]
    O --> P[IK 可达性与夹爪宽度过滤]
    P --> Q[逐候选接近、下降、闭爪]
    Q --> R[抬升和空中稳定性检查]
    R --> S[转移到筐上方]
    S --> T[下放或在筐上方释放]
    T --> U[MuJoCo 静置评估]
    U --> V[写 result.json 和阶段截图]
```

## 4. 参数解析与任务配置

核心函数：

```text
src/panda_pick_place/cli.py::main()
```

### 4.1 输入参数

正式五物体运行只需要指定目标 prompt；推荐同时指定筐 prompt：

```text
--prompt "yellow small bottle"
--basket-prompt "orange basket"
--grasp-backend graspgenx
```

默认值包括：

| 参数 | 默认值 |
| --- | --- |
| `--backend` | `sam` |
| `--sam-threshold` | `0.05` |
| `--device` | `cuda` |
| `--grasp-backend` | `graspgenx` |
| `--grasp-candidates` | `100` |
| `--grasp-attempts` | `8` |
| `--graspgen-planner` | `graspmoe` |
| `--graspgen-config` | `checkpoints/graspgenx/release` |
| `--graspgen-repo` | 项目上级目录的 `GraspGenX` |

### 4.2 prompt 到评估对象

`infer_object_from_prompt()` 把 prompt 转小写、统一空白和下划线，然后匹配关键词：

| prompt | 内部 profile | MuJoCo body |
| --- | --- | --- |
| `green rock` | `rock` | `rock` |
| `purple gear` | `gear` | `gear` |
| `red toy` | `pear` | `pear` |
| `blue L-shaped handle` | `hammer` | `hammer` |
| `yellow small bottle` | `bottle` | `bottle` |

这里的 `pear`、`hammer` 只是程序内部的评估 body 名称，不会传给 SAM 3。

### 4.3 `ObjectProfile`

每个 profile 包含：

```text
body                 MuJoCo free body
scene                MuJoCo XML
prompt               默认文本
grasp_fraction       优先抓取高度比例
grasp_yaw            优先闭爪方向
release_at_clearance 是否在筐上方主动释放
```

当前先验：

| 对象 | grasp_fraction | grasp_yaw | 释放方式 |
| --- | ---: | ---: | --- |
| rock | 0.20 | π/2 | 正常下放 |
| gear | 0.20 | 0 | 正常下放 |
| pear | 0.70 | 0 | 筐上方主动释放 |
| hammer | 0.05 | π/2 | 正常下放 |
| bottle | 0.75 | 0 | 正常下放 |

### 4.4 参数校验

程序在创建模型之前检查：

- SAM prompt 非空。
- 图像宽高至少 64。
- SAM 门限位于 `(0, 1)`。
- GraspGenX 候选数至少 8。
- 抓取尝试次数至少 1。
- `--keep-open` 必须与 `--viewer` 一起使用。
- 颜色后端和 classic 后端只用于方块诊断。

校验完成后，程序先写入一个临时结果：

```json
{
  "success": false,
  "status": "running"
}
```

这保证一次新运行被中断时，不会残留上一次的 `success=true`。

## 5. MuJoCo 场景初始化

核心函数：

```text
src/panda_pick_place/cli.py::run()
```

### 5.1 加载模型

```python
model = mujoco.MjModel.from_xml_path(str(args.scene))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
```

- `MjModel` 保存机器人连杆、质量、执行器、关节限位、相机和几何。
- `MjData` 保存当前 qpos、qvel、ctrl、接触和世界位姿。
- home keyframe 初始化机器人、夹爪和五个自由物体。

### 5.2 组合场景

默认不使用 `--isolate-task`，场景中同时存在：

```text
rock
gear
pear
hammer
bottle
basket
```

`--isolate-task` 只是诊断手段，会把非目标物体挪离桌面。

### 5.3 渲染环境

无窗口模式使用 EGL：

```text
MUJOCO_GL=egl
```

GUI 模式使用 GLFW：

```text
MUJOCO_GL=glfw
```

程序创建：

- Eye-to-hand 相机 `eye_to_hand`：SAM 3 的输入视角。
- Overview 相机：阶段截图和视频。
- MuJoCo viewer：可选 GUI。

## 6. RGB-D 采集与相机标定

核心文件：

```text
src/panda_pick_place/camera.py
```

### 6.1 `RGBDFrame`

一帧包含：

```text
rgb    HxWx3 uint8 RGB
depth  HxW float，轴向 z 深度，单位米
```

深度不是欧氏射线长度；它是相机前方方向的 z。

### 6.2 相机坐标

内部统一使用 OpenCV 约定：

```text
x 向右
y 向下
z 向前
```

MuJoCo 相机局部约定是：

```text
x 向右
y 向上
视线 -z
```

因此代码执行：

```python
R_world_camera = data.cam_xmat[camera_id] @ diag([1, -1, -1])
```

### 6.3 内参

根据垂直视场角 `fovy` 计算：

```text
f = 0.5 * height / tan(fovy / 2)
fx = fy = f
cx = (width - 1) / 2
cy = (height - 1) / 2
```

### 6.4 外参

程序计算：

```text
R_base_camera = R_world_base^T * R_world_camera
t_base_camera = R_world_base^T * (p_camera - p_base)
```

最终保存 `T_base_camera`。

### 6.5 反投影

给定像素 `(u, v)` 和深度 `z`：

```text
x_cam = (u - cx) * z / fx
y_cam = (v - cy) * z / fy
z_cam = z
```

再变换到 `link0`：

```text
p_base = R_base_camera * p_cam + t_base_camera
```

所有后续目标坐标和点云都在 Panda `link0` 坐标系中。

## 7. SAM 3 文本感知

核心文件：

```text
src/panda_pick_place/vision.py
```

### 7.1 权重定位

`resolve_checkpoint()` 依次检查：

```text
显式 --checkpoint
checkpoints/sam3.pt
checkpoints/sam3.safetensors
checkpoints/sam3-mirror/sam3.pt
checkpoints/sam3-mirror/sam3.safetensors
```

### 7.2 SAM 初始化

`SAMSegmenter.__init__()` 执行：

1. 检查 Python 3.12+。
2. 导入 torch 和 SAM 3 官方 API。
3. 检查 PyTorch 版本和 CUDA。
4. 执行一个小的 CUDA kernel，确认 GPU 架构真的受支持。
5. 选择 BF16；不支持时退回 FP16。
6. 在 CPU 上构造 SAM 3 image model。
7. 加载 native `.safetensors`，或交给官方 builder 加载 `.pt`。
8. 转换计算精度并搬到 GPU。
9. 创建 `Sam3Processor`。

### 7.3 精度处理

不能直接对整个模型调用 `model.to(dtype=...)`，因为会错误转换复数 RoPE buffer。

实际处理：

```text
普通浮点权重 -> BF16/FP16
LayerNorm / LayerNorm2d -> FP32
TransformerDecoderLayer.linear1/linear2 -> FP32
复数 RoPE -> 保持 complex64
```

这样可以兼容 SAM 3 decoder 中关闭 autocast 的 FP32 残差路径。

### 7.4 图像和文本查询

`SAMSegmenter.segment()`：

1. 使用 PIL 包装 RGB。
2. 调用一次 `processor.set_image()`，编码共享图像特征。
3. 对目标 prompt 调用 `reset_all_prompts()` 和 `set_text_prompt()`。
4. 对筐 prompt 重复 reset 和 text query。
5. 不传 bbox、点、mask 或其他几何 prompt。
6. 不调用颜色分割作为 SAM 的回退。

### 7.5 mask 选择

`_select_mask()` 验证：

```text
mask 维度
mask 尺寸
mask 数量 == score 数量
score 有限
score >= sam_threshold
mask 像素 >= 24
```

多个实例满足条件时选择最高 SAM score。

### 7.6 通用点云

`locate_grasp_targets()`：

1. 取目标 mask。
2. 与有效深度和 `depth > 0` 做交集。
3. 将每个像素反投影成三维点。
4. 删除 `z <= table_clearance` 的支撑面污染点。
5. 计算中位中心。
6. 删除半径超过 99.5% 分位的深度尖刺。
7. 点数超过 8000 时等间隔采样。

生成：

```text
target_points_base.npy
```

### 7.7 Coor1

方块经典模式：

```text
Coor1 = 蓝块顶面点云中位数
```

通用模式：

```text
Coor1 = 可见目标表面点云中位数
```

### 7.8 Coor2

筐的 Coor2 不是 mask bbox 中心，而是：

1. 对筐 mask 反投影。
2. 取 95% 高度层作为筐沿。
3. 用三维筐沿估计水平中心。
4. 在图像 bbox 中心采样一个小 depth patch。
5. patch 深度必须处于同一平面。
6. 底板高度必须低于筐沿。

最终：

```text
Coor2.xy = 三维筐沿中心
Coor2.z  = 筐内底板高度
```

## 8. SAM 显存释放

SAM 3 推理结束后立即执行：

```text
processor = None
model = None
torch.cuda.empty_cache()
```

原因是笔记本 8 GB 显存无法长期同时保留 SAM 3 和 GraspGenX。GraspGenX 随后在独立
worker 进程中加载。

## 9. GraspGenX worker

核心文件：

```text
src/panda_pick_place/grasping.py
scripts/graspgenx_worker.py
```

### 9.1 进程隔离

`GraspGenXGenerator` 启动：

```text
<python> scripts/graspgenx_worker.py \
  --config checkpoints/graspgenx/release \
  --repo /home/hzh/GraspGenX \
  --planner graspmoe \
  --num-grasps 100
```

worker 是独立进程，因此 GraspGenX 的 CUDA 上下文、模型缓存和依赖不会污染主进程。

### 9.2 worker 通信协议

stdout 保留给二进制协议：

```text
8 字节大端 JSON 长度 + UTF-8 JSON body
```

NumPy 数组以 `.npy` 二进制编码，再转 base64 放进 JSON。

模型日志和 GraspGenX 配置打印全部重定向到 stderr，避免破坏 stdout 协议帧。

### 9.3 worker 启动

worker：

1. 检查 `gen/config.yaml` 和 `dis/config.yaml`。
2. 加载 generator/discriminator 配置。
3. 只加载一次共享 GraspGenX 模型。
4. 向客户端发送 `{"status": "ready"}`。
5. 等待 `infer_object` 请求。

### 9.4 推理

每个请求包含：

```text
link0 点云
Panda sweep-volume 参数
```

GraspGenX 返回：

```text
4x4 grasp pose
置信度
候选来源 tag
推理耗时
```

默认 planner 是 `graspmoe`，同时生成 diffusion 和 OBB 候选。

## 10. 抓取坐标转换

GraspGenX 约定：

```text
局部 +X = 两指闭爪方向
局部 +Z = 接近方向
```

Panda TCP 约定：

```text
两指沿 TCP 局部 Y 闭合
```

因此代码应用：

```text
R_tcp = R_grasp @ Rz(90°)
```

并且 GraspGenX pose 原点是夹爪基座，不是 TCP。TCP 位置为：

```text
p_tcp = p_grasp + approach * 0.1034 m
```

`0.1034 m` 是指腹相对夹爪基座的前伸深度。

## 11. 抓取候选生成和重排

原始候选按 GraspGenX 分数降序排列。之后执行两个步骤：

```text
refine_candidate_depths()
filter_reachable_candidates()
```

### 11.1 深度重排

`refine_candidate_depths()`：

1. 计算点云高度区间。
2. 对 XY 做 PCA，判断是否是长条物体。
3. 高窄物体把中心对齐到顶部区域。
4. 在每个高度比例生成 top-down 候选。
5. 在候选高度附近取点云切片。
6. 尝试 16 个 yaw，选择投影宽度最小的闭爪方向。
7. 若 profile 指定 `grasp_yaw`，只使用该方向。
8. 用 `grasp_fraction` 给深度层重新赋分。
9. 保留 GraspGenX 原始方向并沿接近轴平移到其他高度的变体。
10. 按最终分数排序。

### 11.2 可达性过滤

每个候选依次检查：

1. 置信度是否高于 `grasp_threshold`。
2. 接近轴是否足够向下。
3. TCP XY 是否落在物体包围盒附近。
4. TCP z 是否位于物体表面范围内。
5. 是否在 Panda 桌面工作空间。
6. 预抓取高度是否安全。
7. 预抓取点是否 IK 可达。
8. 抓取点是否 IK 可达。
9. 局部夹爪跨度是否小于约 7.4 cm。
10. 按高度分桶，保留连续高度层，避免所有候选挤在一个表面。

通过检查的候选写入 `grasps.json`。

## 12. 控制执行

核心文件：

```text
src/panda_pick_place/control.py
```

### 12.1 控制器数据结构

`PandaController` 保存：

```text
7 个机械臂关节
7 个位置执行器
夹爪执行器
TCP site
link0 base
隔离 MjData::ik_data
关节限位
```

真实控制流程只修改执行器目标；物体运动来自 MuJoCo 接触和摩擦。

### 12.2 IK

`solve_ik()` 使用阻尼最小二乘：

```text
位置误差 ep
旋转误差 rotvec
6D 误差 [ep, 0.4 * rotvec]
Panda site Jacobian
```

关节增量：

```text
dq = J^T (J J^T + λ² I)^-1 e
```

每一步限制最大增量，并裁剪到关节限位内侧。

### 12.3 轨迹预演

`move()`：

1. 读取起点 TCP 与旋转。
2. 计算起终点四元数。
3. 选择最短旋转路径。
4. 用五次 smoothstep 生成位置和旋转插值。
5. 每个中间点都做 IK。
6. 全部路点成功后才推进真实物理。

如果任何中间点 IK 失败，真实 `qpos`、`ctrl` 和 `time` 保持不变。

### 12.4 单个候选执行

每个候选：

1. 完全张开夹爪。
2. 到预抓取点。
3. 下降至候选 TCP。
4. 闭爪。
5. 检查左右两指是否都与目标 body 接触。
6. 抬升 0.22 m。
7. 再次检查双指接触。
8. 在抬升高度向筐方向移动 2 cm、向上 2 cm，做动态接触检查。
9. 检查候选能否以同一手腕姿态到达筐上方和释放点。

任一步失败：

```text
记录 failed_attempts
张开夹爪
回到安全高度
尝试下一条候选
```

### 12.5 释放位置

代码从可见点云估计：

```text
可见点云中心
最低可见表面到 TCP 的垂直距离
```

再计算释放 XY 和释放 z。默认至少比筐底高 15 cm，避免夹爪下放时撞到筐沿。

### 12.6 两种释放模式

普通模式：

```text
转移到筐上方
下放到释放点
张开夹爪
手腕旋转尝试
小幅下压脱离
撤回安全高度
```

`release_at_clearance=True`：

```text
转移到筐上方
确认双指仍接触
直接张开
让物体自由落入筐
保持 1.8 s 等待静置
```

red toy 使用第二种模式，因为它在高窄颈部的抓取余量较小，继续下放会被夹爪挤出。

## 13. MuJoCo 物理执行

每次调用：

```python
mujoco.mj_step(model, data)
```

物理过程包括：

- 重力
- 关节执行器
- 夹爪接触
- 物体与桌面/筐壁接触
- 摩擦锥
- 自由joint刚体动力学

控制器只给机械臂加 gravity/Coriolis 偏置补偿：

```python
data.qfrc_applied[arm_dof] = data.qfrc_bias[arm_dof]
```

物体不会被直接设置位姿；它只能被手指、桌面和筐推进。

## 14. GUI、实时时钟和录像

### 14.1 GUI

`mujoco.viewer.launch_passive()` 创建非阻塞窗口。每个物理步调用：

```text
viewer.sync()
```

GUI 刷新限制为 30 Hz。关闭窗口会抛出：

```text
Viewer closed before task completed
```

### 14.2 实时模式

`--realtime` 根据：

```text
wall_origin + (sim_time - sim_origin)
```

计算理论显示时刻，必要时 sleep，单次最多睡 20 ms。

SAM 推理期间仿真暂停，因此推理结束后会重置 wall/sim 时间基准，避免程序试图追赶
推理耗时。

### 14.3 录像

`--record` 创建 `overview.mp4`，每 0.05 秒仿真时间写一帧，即 20 fps。

## 15. 最终成功判定

核心函数：

```text
evaluate_success()
_evaluate_compound_success()
```

### 15.1 原始方块

计算方块世界 AABB：

```text
extent = abs(R) @ geom_size
```

要求：

```text
左侧和右侧都在筐内
前后都在筐内
底面接近筐底上表面
三轴线速度 < 0.03 m/s
```

### 15.2 复合物体

对目标 body 的所有碰撞 geom 计算世界 AABB，再取并集。

支持：

```text
sphere
capsule
cylinder
ellipsoid
box
```

圆柱/胶囊轴投影：

```text
r * sqrt(1 - axis²) + half_length * abs(axis)
```

椭球：

```text
sqrt(sum((R * size)², axis=local_dimensions))
```

要求：

```text
整体 AABB 完整落在筐内
底面在筐底 1.2 cm 容差内
线速度 < 0.05 m/s
```

### 15.3 抓取稳定性

`result.json.control` 还记录：

```text
grasp_contacts
slip_stage
grasp_stable_until_release
failed_attempts
motions
```

真正“稳定抓放”应同时满足：

```text
success=true
inside_basket_xy=true
resting_on_floor=true
grasp_stable_until_release=true
slip_stage=null
```

## 16. 产物生成

输出目录默认 `outputs/latest`。

### 16.1 感知产物

| 文件 | 来源 |
| --- | --- |
| `rgb.png` | RGBDCamera |
| `depth_m.npy` | RGBDCamera |
| `mask_cube.npy` | 目标 SAM mask |
| `mask_basket.npy` | 筐 SAM mask |
| `segmentation.png` | mask + Coor1/Coor2 投影 |
| `target_points_base.npy` | mask + depth 反投影 |
| `calibration.json` | CameraCalibration |
| `targets.json` | prompt、score、bbox、坐标和诊断 |
| `perception_evaluation.json` | 与仿真真值误差 |

### 16.2 控制产物

| 文件 | 来源 |
| --- | --- |
| `grasps.json` | GraspGenX 候选和可达过滤结果 |
| `overview_*.png` | 控制器阶段回调 |
| `overview.mp4` | `--record` |
| `result.json` | 最终物理判定和完整轨迹 |

`result.json` 在每个新任务开始时先写为 `running`，异常时写为 `failed`，正常结束时写
最终结果。这样可区分“旧成功文件”和“新任务尚未完成”。

## 17. 退出码

```text
0  success=true
1  参数/权重/感知/控制/RuntimeError
2  流程执行完成，但最终物理评判失败
```

## 18. GPU 与显存时序

```text
1. 主进程加载 SAM 3 到 GPU
2. SAM 3 对目标文本和筐文本推理
3. 删除 SAM 模型引用并 empty_cache
4. 启动 GraspGenX worker
5. worker 加载 generator/discriminator
6. worker 生成抓取候选
7. MuJoCo 控制与物理执行
```

因此不要并行运行多个完整任务。一个 RTX 4060 Laptop 8 GB 应一次只运行一套。

## 19. 运行时不使用哪些信息

以下信息不会提供给 SAM 3 或 GraspGenX：

- MuJoCo 目标 body 真实位姿。
- 目标 body 几何尺寸。
- 目标颜色阈值。
- 仿真成功判据。
- 物体内部 profile 名。

GraspGenX 看到的只有：

```text
目标可见表面点云 + Panda 夹爪扫掠体参数
```

真实几何只在最后计算物体 AABB、筐内和静置状态。

## 20. 一句话总结执行过程

程序先根据 prompt 选择评估对象和组合场景，用固定相机采集 RGB-D；SAM 3 通过两次
纯文本查询得到目标和筐 mask，将目标 mask 与深度反投影成 `link0` 点云；随后释放
SAM 显存并启动 GraspGenX worker，按物体先验重排候选、用 IK 和夹爪宽度过滤；控制器
逐候选执行接近、闭爪、抬升、空中接触检查、转移和释放；最后 MuJoCo 用真实接触、
重力、摩擦和刚体动力学判断物体是否完整落入筐内并静止；所有中间图像、坐标、候选、
轨迹和最终结果写入输出目录。
