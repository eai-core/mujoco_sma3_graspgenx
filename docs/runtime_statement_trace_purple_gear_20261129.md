# 逐语句运行追踪：一次真实 `purple gear` 任务

本文以
[`outputs/final_verification_20261128/gear`](../outputs/final_verification_20261128/gear/)
中的真实成功产物为基准，把一次任务从 `run_gui.sh` 到 `result.json` 的实际变量变化与
源码语句逐项对应。

这不是只讲“先做 SAM、再做 GraspGenX”的概述。本文会说明：

```text
哪一条语句创建了什么对象
它读取了哪些输入
执行前变量是什么
执行后变量变成什么
该变量下一站交给谁
哪些条件会让流程改走其他分支
```

当前源码函数行号索引：

| 模块 | 函数 | 行号 |
| --- | --- | ---: |
| `cli.py` | `main` | 88-167 |
| `cli.py` | `run` | 170-447 |
| `cli.py` | `evaluate_success` | 450-487 |
| `cli.py` | `_geom_world_extents` | 490-512 |
| `cli.py` | `_evaluate_compound_success` | 515-570 |
| `camera.py` | `CameraCalibration.from_mujoco` | 44-94 |
| `camera.py` | `backproject` | 96-113 |
| `camera.py` | `project` | 115-131 |
| `camera.py` | `RGBDCamera.capture` | 179-196 |
| `vision.py` | `SAMSegmenter.__init__` | 168-258 |
| `vision.py` | `_select_mask` | 317-341 |
| `vision.py` | `segment` | 343-363 |
| `vision.py` | `_locate_basket` | 451-499 |
| `vision.py` | `locate_grasp_targets` | 502-555 |
| `grasping.py` | `GraspCandidate` | 57-114 |
| `grasping.py` | `filter_reachable_candidates` | 141-253 |
| `grasping.py` | `refine_candidate_depths` | 256-412 |
| `grasping.py` | `GraspGenXGenerator.generate` | 611-631 |
| `control.py` | `solve_ik` | 84-126 |
| `control.py` | `move` | 128-180 |
| `control.py` | `execute_grasp_and_place` | 285-550 |
| `graspgenx_worker.py` | `main` | 71-161 |

---

## 1. 本次真实任务的最终状态

实际输入：

```text
prompt        = purple gear
basket-prompt = orange basket
backend       = sam
device        = cuda:0
grasp backend = graspgenx
```

最终成功结果：

```text
success                    = true
object                     = gear
inside_basket_xy           = true
resting_on_floor           = true
object_bottom_z            = 0.014992599208954002
basket_floor_z             = 0.015
object_speed_m_s           = 4.0167666010917025e-07
grasp_stable_until_release = true
slip_stage                 = null
```

后续逐语句追踪都以这些真实值为目标解释程序为何得到该结果。

---

## 2. 语句 1：`run_gui.sh` 选择 Python

### 2.1 进入项目目录

源码：

```bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
```

执行前：

```text
当前 shell 工作目录未知
```

执行后：

```text
cwd = /home/hzh/zts_mujoco_sam3
```

这一步只影响相对路径。后续的 `run.py`、`checkpoints/`、`outputs/` 都相对项目根目录。

### 2.2 读取默认环境名

源码：

```bash
PANDA_ENV="${PANDA_ENV:-mujoco_sam3_graspgenx}"
```

若 shell 没有设置 `PANDA_ENV`：

```text
PANDA_ENV = mujoco_sam3_graspgenx
```

### 2.3 选择解释器

源码：

```bash
if [[ -z "${PANDA_PYTHON:-}" ]]; then
```

本机 shell 当前可能在 `base`，因此进入 `conda run` 分支：

```bash
PANDA_PYTHON="$(
  conda run -n "$PANDA_ENV" \
    python -c 'import sys; print(sys.executable)' |
    tail -n 1
)"
```

执行后：

```text
PANDA_PYTHON =
/home/hzh/miniconda3/envs/mujoco_sam3_graspgenx/bin/python
```

如果直接用了当前 `base` Python，最先出现的错误通常是：

```text
No module named 'cv2'
```

### 2.4 隔离子环境

源码：

```bash
export PYTHONNOUSERSITE=1
unset PYTHONPATH
```

执行后：

```text
用户 site-packages 不参与 import
ROS/Conda 外部 PYTHONPATH 被清除
```

### 2.5 启动主程序

源码：

```bash
exec "$PANDA_PYTHON" run.py \
  --viewer \
  --realtime \
  --keep-open \
  "$@"
```

`exec` 用 Python 替换 shell 进程。最终命令行等价于：

```bash
/home/hzh/miniconda3/envs/mujoco_sam3_graspgenx/bin/python \
  run.py \
  --viewer \
  --realtime \
  --keep-open \
  --prompt "purple gear" \
  --basket-prompt "orange basket" \
  --grasp-backend graspgenx
```

---

## 3. 语句 2：`run.py`

源码：

```python
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
```

执行前：

```text
Python 默认搜索 site-packages
```

执行后：

```text
sys.path[0] = /home/hzh/zts_mujoco_sam3/src
```

随后：

```python
from panda_pick_place.cli import main
```

导入的是当前工作区源码：

```text
/home/hzh/zts_mujoco_sam3/src/panda_pick_place/cli.py
```

然后：

```python
raise SystemExit(main())
```

`main()` 的返回码最终成为 shell 进程退出码。

---

## 4. `cli.main()` 逐语句

### 4.1 解析参数

语句 `cli.py:90`：

```python
args = parser().parse_args(argv)
```

本次 `args` 关键值：

```text
backend        = sam
prompt         = "purple gear"
basket_prompt  = "orange basket"
object         = None
sam_threshold  = 0.05
device         = "cuda"
viewer         = True
realtime       = True
keep_open      = True
grasp_backend  = graspgenx
grasp_candidates = 100
grasp_attempts = 8
output         = outputs/latest
```

这是 `object=None` 的典型输入：用户没有指定仿真评估对象。

### 4.2 检查 prompt

语句 `cli.py:92`：

```python
if args.backend == "sam" and (
    args.prompt is None or not args.prompt.strip()
):
```

本次：

```text
args.prompt = "purple gear"
args.prompt.strip() = "purple gear"
条件 = false
```

因此不进入缺少 prompt 的错误分支。

### 4.3 自动推断评估对象

语句 `cli.py:102-103`：

```python
if args.object is None:
    inferred = infer_object_from_prompt(args.prompt)
```

进入 `objects.py:101`。

标准化：

```python
text = " ".join(
    prompt.lower().replace("_", "-").split()
)
```

执行前：

```text
prompt = "purple gear"
```

执行后：

```text
text = "purple gear"
```

关键词表包含：

```python
"gear": ("gear", "cog")
```

匹配：

```text
("gear", "gear")
```

所以：

```python
inferred = "gear"
```

回到 `cli.py:109`：

```python
args.object = inferred
```

执行后：

```text
args.object = "gear"
```

注意：`"gear"` 只用于选择 MuJoCo body 和 profile，不会进入 SAM 3 文本调用。

### 4.4 读取物体 profile

语句 `cli.py:111`：

```python
target_profile = object_profile(args.object)
```

返回：

```text
key              = gear
body             = gear
scene            = assets/irregular_scene.xml
prompt           = purple gear
grasp_fraction   = 0.20
grasp_yaw        = 0.0
release_at_clearance = false
```

### 4.5 选择场景

语句：

```python
args.scene = (args.scene or target_profile.scene).expanduser()
```

执行后：

```text
args.scene = /home/hzh/zts_mujoco_sam3/assets/irregular_scene.xml
```

### 4.6 校验门限和参数

语句：

```python
if not 0 < args.sam_threshold < 1:
```

本次：

```text
0 < 0.05 < 1
```

通过。

其他检查：

```text
width=640  >= 64
height=480 >= 64
grasp_candidates=100 >= 8
grasp_attempts=8 >= 1
-0.5 < grasp_threshold(0.0) < 1
```

### 4.7 设置 MuJoCo 渲染后端

语句：

```python
os.environ["MUJOCO_GL"] = args.gl or (
    "glfw" if args.viewer else "egl"
)
```

本次 `viewer=True`：

```text
MUJOCO_GL = glfw
```

该环境变量必须在创建 `mujoco.Renderer` 和 viewer 之前设置。

### 4.8 创建输出目录

语句：

```python
args.output.mkdir(parents=True, exist_ok=True)
```

本次如果未传 `--output`：

```text
outputs/latest 被创建
```

如果是正式验收：

```text
outputs/final_verification_20261128/gear
```

### 4.9 记录请求元数据

构造：

```python
request_metadata = {
    "backend": "sam",
    "model": "sam3",
    "object": "gear",
    "target_body": "gear",
    "task_mode": "combined",
    "grasp_backend": "graspgenx",
    "prompts": {
        "cube": "purple gear",
        "basket": "orange basket",
    },
}
```

### 4.10 写运行中状态

语句：

```python
(args.output / "result.json").write_text(
    json.dumps(
        {"success": False, "status": "running", **request_metadata},
        ...
    )
)
```

执行后 `result.json` 暂时为：

```json
{
  "success": false,
  "status": "running",
  "object": "gear",
  "grasp_backend": "graspgenx"
}
```

这是防止旧 `success=true` 残留的语义保护。

### 4.11 进入 `run()`

语句：

```python
return run(args)
```

从这里开始，流程从“命令行配置”切换到“模型与仿真运行”。

---

## 5. `run()` 初始化逐语句

### 5.1 延迟导入

`cli.py:173-184` 导入：

```text
cv2
mujoco
numpy
RGBDCamera
PandaController
execute_grasp_and_place
pick_and_place
GraspGenXGenerator
filter_reachable_candidates
heuristic_top_grasps
refine_candidate_depths
build_segmenter
locate_grasp_targets
locate_targets
```

这些导入发生在正式 `run()` 中，而不是模块加载时。

### 5.2 检查场景

语句：

```python
if not args.scene.is_file():
```

实际文件：

```text
assets/irregular_scene.xml
```

存在，因此继续。

### 5.3 定位 SAM 权重

语句：

```python
checkpoint = resolve_checkpoint(args.checkpoint)
```

用户没有指定 `--checkpoint`，因此 `resolve_checkpoint(None)` 搜索：

```text
checkpoints/sam3.pt
checkpoints/sam3.safetensors
checkpoints/sam3-mirror/sam3.pt
checkpoints/sam3-mirror/sam3.safetensors
```

找到：

```text
/home/hzh/zts_mujoco_sam3/checkpoints/sam3-mirror/sam3.safetensors
```

### 5.4 构建 SAMSegmenter

语句：

```python
segmenter = build_segmenter(
    backend="sam",
    checkpoint=checkpoint,
    device="cuda",
    prompt="purple gear",
    basket_prompt="orange basket",
    confidence_threshold=0.05,
)
```

`build_segmenter()` 最终执行：

```python
return SAMSegmenter(
    checkpoint,
    prompt="purple gear",
    basket_prompt="orange basket",
    device="cuda",
    confidence_threshold=0.05,
)
```

此时内部文本映射为：

```python
self.text_prompts = {
    "cube": "purple gear",
    "basket": "orange basket",
}
```

### 5.5 加载 MuJoCo 模型

语句：

```python
model = mujoco.MjModel.from_xml_path(args.scene)
data = mujoco.MjData(model)
```

`model` 包含：

```text
7 个 Panda 臂关节
夹爪关节
5 个物体 freejoint
筐
桌面
eye_to_hand 相机
overview 相机
执行器
碰撞几何
```

`data` 是动态状态。

### 5.6 恢复 keyframe

语句：

```python
mujoco.mj_resetDataKeyframe(model, data, 0)
```

执行后：

```text
机器人 qpos = home
gear qpos   = 场景初始位姿
其他物体    = 场景初始位姿
夹爪 ctrl   = 255（打开）
```

### 5.7 前向计算

语句：

```python
mujoco.mj_forward(model, data)
```

执行后，MuJoCo 得到：

```text
body xpos/xmat
geom xpos/xmat
site xpos/xmat
camera xpos/xmat
```

这些世界位姿随后用于相机标定。

---

## 6. `SAMSegmenter.__init__()` 逐语句

### 6.1 文本参数

语句：

```python
if not prompt.strip() or not basket_prompt.strip():
```

本次两个字符串均非空。

### 6.2 门限

语句：

```python
if not 0 < confidence_threshold < 1:
```

本次：

```text
0 < 0.05 < 1
```

通过。

### 6.3 权重文件

语句：

```python
checkpoint_path = Path(checkpoint).expanduser()
```

执行后：

```text
checkpoint_path =
/home/hzh/zts_mujoco_sam3/checkpoints/sam3-mirror/sam3.safetensors
```

### 6.4 拒绝 SAM 1

语句：

```python
if checkpoint_path.name.startswith("sam_vit_"):
```

本次文件名是 `sam3.safetensors`，通过。

### 6.5 Python/CUDA 检查

```python
if sys.version_info < (3, 12):
```

本次 Python 3.12.16，通过。

```python
torch_device = torch.device("cuda")
```

随后：

```python
if torch_device.type != "cuda" or not torch.cuda.is_available():
```

真实 GPU 环境中通过。

实际设备确定为：

```text
cuda:0
```

### 6.6 CUDA kernel 自检

语句：

```python
torch.zeros(1, device=self.device).add_(1)
torch.cuda.synchronize(self.device)
```

如果显卡架构不被当前 wheel 支持，会在这里失败，而不是等到 SAM 权重搬上 GPU 后失败。

### 6.7 选择精度

语句：

```python
self._dtype = (
    torch.bfloat16
    if torch.cuda.is_bf16_supported()
    else torch.float16
)
```

RTX 4060 支持 BF16，因此：

```text
self._dtype = torch.bfloat16
```

### 6.8 CPU 构建模型

语句：

```python
self.model = build_sam3_image_model(
    device="cpu",
    checkpoint_path=None,  # native safetensors 分支
    load_from_HF=False,
    enable_inst_interactivity=False,
)
```

`checkpoint_path=None` 的原因：

```text
输入是 native safetensors
官方 builder 不能直接 torch.load safetensors
后续使用项目自己的 _load_safetensors()
```

### 6.9 native safetensors 加载

语句：

```python
if native_safetensors:
    self._load_safetensors(self.model, checkpoint_path)
```

内部：

```python
tensors = load_file(str(checkpoint), device="cpu")
detector = {
    key.removeprefix("detector."): value
    for key, value in tensors.items()
    if key.startswith("detector.")
}
incompatible = model.load_state_dict(detector, strict=False)
```

执行后：

```text
detector.* 权重装入 SAM 3
tracker/其他非 detector 权重不装入
missing_keys 必须为空
```

### 6.10 精度转换

`_prepare_model()`：

```python
model.bfloat16()
```

执行后：

```text
普通浮点层 = BF16
复数 RoPE = complex64
```

随后循环：

```python
for module in model.modules():
    if isinstance(module, torch.nn.LayerNorm) or ...:
        module.float()
    if type(module).__name__ == "TransformerDecoderLayer":
        module.linear1.float()
        module.linear2.float()
```

执行后：

```text
LayerNorm = FP32
decoder FFN 两个 Linear = FP32
其他普通层 = BF16
```

最后：

```python
model.to(device).eval()
```

模型搬到 GPU 并进入推理模式。

---

## 7. 创建 `PandaController`

语句：

```python
controller = PandaController(model, data, on_step=on_step)
```

控制器初始化后：

```text
joints      = Panda joint1..joint7
qadr/dadr   = 对应 qpos/dof 地址
actuators   = actuator1..actuator7
gripper     = actuator8
tcp         = site "tcp"
base        = body "link0"
ik_data     = 一份独立 MjData
limits      = 关节限位
```

语句：

```python
data.ctrl[arm_actuators] = data.qpos[joint_qpos]
data.ctrl[gripper] = 255.0
```

执行后：

```text
机械臂执行器对齐当前关节角
夹爪完全打开
```

随后：

```python
controller.hold(0.5)
```

推进 0.5 秒物理时间，让物体在桌面上静置。

---

## 8. 采集 RGB-D 的逐语句

### 8.1 创建 Renderer

语句：

```python
camera = RGBDCamera(
    model, data, width=640, height=480
)
```

内部：

```python
mujoco.mj_forward(model, data)
```

确保相机和 link0 的世界位姿为当前值。

### 8.2 计算外参

```python
R_world_camera = (
    data.cam_xmat[camera_id].reshape(3, 3)
    @ np.diag([1., -1., -1.])
)
```

执行后相机轴从 MuJoCo 右/上/-前变成 OpenCV 右/下/前。

```python
R_world_base = data.xmat[base_id].reshape(3, 3)
```

得到 link0 的世界旋转。

```python
T[:3, :3] = R_world_base.T @ R_world_camera
T[:3, 3] = R_world_base.T @ (
    data.cam_xpos[camera_id] - data.xpos[base_id]
)
```

执行后：

```text
T_base_camera = 4x4 link0 到 camera 变换
```

### 8.3 渲染 RGB

```python
self.renderer.update_scene(self.data, camera="eye_to_hand")
self.renderer.disable_depth_rendering()
rgb = self.renderer.render().copy()
```

本次得到：

```text
rgb.shape = (480, 640, 3)
rgb.dtype = uint8
```

### 8.4 渲染深度

```python
self.renderer.enable_depth_rendering()
depth = self.renderer.render().copy()
```

本次得到：

```text
depth.shape = (480, 640)
单位 = 米
语义 = 相机轴向 z
```

### 8.5 保存采集产物

```python
calibration.save(output / "calibration.json")
write_rgb("rgb.png", frame.rgb)
write_rgb("overview_initial.png", render_overview())
np.save(output / "depth_m.npy", frame.depth)
```

执行后输出：

```text
calibration.json
rgb.png
overview_initial.png
depth_m.npy
```

---

## 9. 目标感知的逐语句

语句：

```python
targets = locate_grasp_targets(frame, calibration, segmenter)
```

### 9.1 检查图像尺寸

```python
if frame.depth.shape != frame.rgb.shape[:2] or ...:
```

本次：

```text
depth.shape = (480, 640)
rgb.shape[:2] = (480, 640)
calibration = (480, 640)
```

通过。

### 9.2 执行 SAM

```python
segments = segmenter.segment(frame.rgb)
```

### 9.3 图像只编码一次

```python
state = self.processor.set_image(Image.fromarray(rgb))
```

执行后 `state` 保存：

```text
SAM encoder 特征
图像尺寸
prompt 状态
```

### 9.4 目标文本 prompt

迭代第一项：

```python
name = "cube"
text = "purple gear"
```

执行：

```python
self.processor.reset_all_prompts(state)
output = self.processor.set_text_prompt(
    state=state, prompt="purple gear"
)
```

`reset_all_prompts()` 的作用是清除上一轮的 prompt 状态，因此这次只有文本输入。

### 9.5 筐文本 prompt

迭代第二项：

```python
name = "basket"
text = "orange basket"
```

重复：

```python
reset_all_prompts(state)
set_text_prompt(state=state, prompt="orange basket")
```

### 9.6 目标 mask 选择

```python
masks = self._numpy(output["masks"])
scores = self._numpy(output["scores"]).reshape(-1)
```

候选逐项：

```python
mask = mask > 0.5
```

有效性：

```python
np.isfinite(score)
score >= 0.05
mask.sum() >= 24
```

本次选中：

```text
SAM score = 0.94140625
bbox = [266, 193, 295, 223]
mask pixels = 592
prompt = purple gear
```

### 9.7 筐 mask 选择

本次选中：

```text
SAM score = 0.5625
bbox = [382, 67, 476, 162]
mask pixels = 8970
prompt = orange basket
```

### 9.8 目标 mask 反投影

```python
valid = mask & np.isfinite(depth) & (depth > 0)
rows, columns = np.nonzero(valid)
```

本次目标 mask 有 592 像素，但经过深度有效性和后续过滤后最终得到：

```text
target_point_count = 555
```

### 9.9 目标点云过滤

```python
points = points[
    np.isfinite(points).all(axis=1)
    & (points[:, 2] > 0.004)
]
```

作用：删除桌面支撑面点。

若点数不足：

```python
if len(points) < 80:
```

则抛出 `PerceptionError`。

### 9.10 深度尖刺过滤

```python
centre = np.median(points, axis=0)
radii = np.linalg.norm(points - centre, axis=1)
radius_limit = np.quantile(radii, .995)
points = points[radii <= radius_limit]
```

作用：删除离中心最远的 0.5% 深度尖刺。

### 9.11 Coor1

```python
coor1 = np.median(points, axis=0)
```

本次：

```text
Coor1 = [0.302146..., 0.079502..., 0.043992...]
```

这是可见齿轮表面点云中心，不是 gear body 原点。

### 9.12 筐沿

```python
basket_points = _mask_points(...)
rim_height = np.quantile(basket_points[:, 2], .95)
rim_points = basket_points[
    abs(basket_points[:, 2] - rim_height) <= .003
]
```

本次：

```text
basket_rim_height_m = 0.1000001192
basket_rim_plane_pixels = 2102
```

### 9.13 筐 XY 中心

```python
rim_bounds = np.quantile(
    rim_points[:, :2], [.005, .995], axis=0
)
basket_xy = rim_bounds.mean(axis=0)
```

得到筐沿三维点云中心。

### 9.14 筐内底板深度

```python
center_uv = np.array([
    (x0 + x1) / 2,
    (y0 + y1) / 2,
])
```

在图像中心采样：

```python
patch = frame.depth[v-radius:v+radius+1, u-radius:u+radius+1]
floor_depth = np.median(patch)
```

本次：

```text
basket_floor_depth_m = 1.3349997997
basket_floor_depth_spread_m = 0.0
```

### 9.15 筐底 z

```python
floor_height = calibration.backproject(
    center_uv, floor_depth
)[2]
```

本次：

```text
floor_height = 0.01500020027...
```

最终：

```python
coor2 = [basket_xy.x, basket_xy.y, floor_height]
```

本次：

```text
Coor2 = [0.669584..., 0.309657..., 0.015000...]
```

### 9.16 保存目标结果

生成：

```text
mask_cube.npy
mask_basket.npy
segmentation.png
target_points_base.npy
targets.json
perception_evaluation.json
```

其中 `target_points_base.npy` 本次为：

```text
shape = (555, 3)
frame = link0
unit = meter
```

---

## 10. 释放 SAM 的逐语句

源码：

```python
if args.backend == "sam" and hasattr(segmenter, "close"):
    segmenter.close()
```

内部：

```python
self.processor = None
self.model = None
gc.collect()
torch.cuda.empty_cache()
```

执行后：

```text
SAM processor 引用删除
SAM model 引用删除
Python GC 回收对象
CUDA 缓存归还 allocator
```

这一步是 GraspGenX 能在 8 GB 显存上加载的前提。

---

## 11. 启动 GraspGenX 的逐语句

源码：

```python
with GraspGenXGenerator(
    checkpoint_root=args.graspgen_config,
    python=args.graspgen_python,
    repo=args.graspgen_repo,
    planner=args.graspgen_planner,
    num_grasps=args.grasp_candidates,
) as generator:
    candidates = generator.generate(targets.target_points)
```

### 11.1 `__init__`

```python
self.checkpoint_root = discover_checkpoint_root(checkpoint_root)
```

最终：

```text
/home/hzh/zts_mujoco_sam3/checkpoints/graspgenx/release
```

```python
self.repo = Path(repo or ...).resolve()
```

最终：

```text
/home/hzh/GraspGenX
```

```python
python_path = _conda_env_python()
```

最终：

```text
/home/hzh/miniconda3/envs/mujoco_sam3_graspgenx/bin/python
```

### 11.2 `start()`

```python
self.process = subprocess.Popen(...)
```

执行后：

```text
主进程
└── graspgenx_worker.py
```

客户端等待：

```python
response = self._receive(timeout=300)
```

worker ready 消息：

```json
{
  "status": "ready",
  "planner": "graspmoe",
  "num_grasps": 100
}
```

### 11.3 `generate()`

```python
points = np.asarray(points_base, dtype=np.float32)
```

本次：

```text
points.shape = (555, 3)
points.dtype = float32
```

发送：

```python
response = self._request({
    "action": "infer_object",
    "point_cloud": _pack_array(points),
    "sweep_volume_params": PANDA_SWEEP_VOLUME,
})
```

`PANDA_SWEEP_VOLUME`：

```text
夹爪完全张开宽度 = 0.080 m
半开宽度         = 0.040 m
指腹深度         = 0.1034 m
```

### 11.4 worker 加载

worker：

```python
cfg = load_model_cfg(root / "gen", root / "dis")
shared_model = load_grasp_gen_model(cfg)
```

本次加载：

```text
gen/epoch_736.pth
dis/epoch_1056.pth
```

### 11.5 worker 推理

```python
grasps, confidence, tags, _ = run_planner_on_object(...)
```

本次真实日志：

```text
diffusion candidates = 100
OBB candidates       = 50
total candidates     = 150
inference time       ≈ 0.4 s
```

worker 返回后客户端：

```python
grasps = _unpack_array(response["grasps"])
scores = _unpack_array(response["confidences"])
candidates = candidates_from_arrays(
    grasps, scores, response.get("branch_tags", [])
)
```

---

## 12. `GraspCandidate` 坐标转换的逐语句

以原始候选之一为例，GraspGenX pose 可能近似：

```text
R = [
  [1, 0, 0],
  [0, -1, 0],
  [0, 0, -1],
]
t = [x, y, z]
```

### 12.1 接近轴

```python
approach = pose[:3, 2]
```

得到第三列：

```text
[0, 0, -1]
```

即机器人基座坐标中的向下接近。

### 12.2 TCP 旋转

```python
tcp_rotation = pose[:3, :3] @ GRASP_TO_TCP_ROTATION
```

执行后两指闭合轴满足 Panda TCP `local Y` 约定。

### 12.3 TCP 位置

```python
tcp_position = pose[:3, 3] + approach * 0.1034
```

如果 pose 原点 z 为：

```text
0.126699...
```

则：

```text
tcp_z = 0.126699... + (-1) * 0.1034
      = 0.023299...
```

这与本次 `grasps.json` 的 `tcp_position_base.z` 一致。

### 12.4 预抓取点

```python
pre_tcp = tcp_position - approach * 0.10
```

本次：

```text
tcp_z    = 0.023299...
pre_tcp_z = 0.123299...
```

后续第一个运动阶段正是到 `z=0.123299...` 的 approach 点。

---

## 13. 候选重排的逐语句

### 13.1 高度分位

```python
lower, upper = np.quantile(points, [.01, .99], axis=0)
```

本次：

```text
lower ≈ [0.2640, 0.0445, 0.0141]
upper ≈ [0.3377, 0.1156, 0.0510]
```

### 13.2 高度

```python
height = upper[2] - lower[2]
```

本次：

```text
height ≈ 0.0369252 m
```

### 13.3 gear profile

```text
grasp_fraction = 0.20
grasp_yaw      = 0.0
```

目标 TCP z：

```text
0.0140681 + 0.20 * 0.0369252
≈ 0.0214531 m
```

临近的候选深度层会在 refinement 中生成。

### 13.4 yaw

gear 使用：

```python
yaw_angles = [0.0]
```

因此不搜索任意方向，闭合轴固定在：

```text
closing = [1, 0, 0]
```

### 13.5 候选分数

```python
score = base_score + .02 - .10 * abs(fraction - preferred_fraction)
```

最接近 0.20 的高度层得到最高 top-down 分数。

### 13.6 本次候选数量

重排与深度变体生成后：

```text
total_candidates = 49
```

注意这不是 worker 原始的 150；49 是经过 `refine_candidate_depths()` 后的候选集合。

---

## 14. IK 可达性过滤的逐语句

### 14.1 向下检查

```python
if approach[2] > -0.50:
    continue
```

本次 topdown 候选：

```text
approach.z = -1
-1 <= -0.50
```

通过。

### 14.2 XY 包围盒

```python
if not (
    cloud_low[0] - .012 < tcp[0] < cloud_high[0] + .012
    and
    cloud_low[1] - .012 < tcp[1] < cloud_high[1] + .012
):
```

第一个候选：

```text
tcp = [0.302156..., 0.079503...]
```

位于齿轮可见点云中心附近，通过。

### 14.3 抓取高度

```python
if tcp[2] > cloud_high[2] - .003:
    continue
```

```text
tcp.z = 0.023299...
cloud_high.z = 0.050993...
```

低于上表面，通过。

### 14.4 工作空间

```python
if not (
    -0.02 < tcp.z < 0.34
    and .12 < tcp.x < .82
    and abs(tcp.y) < .52
):
```

本次：

```text
0.0233 in (-0.02, 0.34)
0.3022 in (0.12, 0.82)
0.0795 in (-0.52, 0.52)
```

通过。

### 14.5 预抓取 IK

```python
controller.solve_ik(pre_tcp, candidate.tcp_rotation)
```

执行后得到 7 个臂关节角，仅用于验证，不推进物理。

### 14.6 抓取点 IK

```python
controller.solve_ik(tcp, candidate.tcp_rotation)
```

执行后确认抓取点也可达。

### 14.7 最终可达数量

本次 `grasps.json` 保存了 8 个可达候选。第一个为：

```text
score = 0.9722346210
source = graspgenx:topdown
tcp_position_base = [
  0.30215647186,
  0.07950295868,
  0.02329977214
]
```

---

## 15. `execute_grasp_and_place()` 逐语句

### 15.1 初始状态

```python
c = controller
points = np.asarray(object_points, dtype=float)
basket_floor = np.asarray(coor2, dtype=float)
```

本次：

```text
points.shape = (555, 3)
basket_floor = Coor2
```

检查：

```python
len(points) >= 24
len(candidates) > 0
0 < lift_height < .40
.12 < clearance_z < .52
```

通过。

### 15.2 变量初始化

```python
selected = None
contacts = []
selected_tcp = np.zeros(3)
selected_rotation = np.eye(3)
release_tcp = np.zeros(3)
above_basket = np.zeros(3)
failed_attempts = []
```

执行后还没有成功候选。

### 15.3 打开夹爪

```python
c.open()
```

底层：

```python
data.ctrl[gripper] = 255.0
hold(1.0)
```

夹爪完全打开。

### 15.4 候选 0：approach

```python
c.move(
    pre_tcp=[0.302156, 0.079503, 0.123300],
    duration=2.0,
    stage="grasp_0_approach",
    tolerance=.010,
    rotation=...,
)
```

本次实际结果：

```text
TCP = [0.30031, 0.07934, 0.12343]
position error = 0.0002569 m
```

### 15.5 候选 0：descend

```python
c.move(
    grasp_tcp=[0.302156, 0.079503, 0.023300],
    duration=1.8,
    stage="grasp_0_descend",
)
```

本次结果：

```text
position error = 0.00005765 m
```

### 15.6 闭爪

```python
c.close()
```

内部：

```python
data.ctrl[gripper] = 0.0
hold(.8)
```

本次接触：

```json
["left_finger", "right_finger"]
```

双指条件：

```python
len(touching) == 2
```

通过。

### 15.7 抬升

```python
c.move(
    grasp_tcp + [0, 0, .22],
    duration=2.8,
    stage="grasp_0_lift",
)
```

本次抬升 TCP：

```text
[0.302156, 0.079503, 0.243300]
```

跟踪误差：

```text
0.00008535 m
```

再次接触检查，仍为双指。

### 15.8 空中检查目标

```python
probe = _in_air_probe(c.tcp_position(), basket_floor)
```

内部：

```python
basket_direction = basket_floor.xy - probe.xy
basket_direction /= norm(basket_direction)
probe.xy += .02 * basket_direction
probe.z += .02
```

本次目标：

```text
[0.3190767, 0.0901092, 0.2632203]
```

实际检查后仍保持双指接触。

### 15.9 释放位置估计

```python
cloud_low = np.quantile(points, .02, axis=0)
cloud_high = np.quantile(points, .98, axis=0)
cloud_offset = .5 * (cloud_low + cloud_high) - grasp_tcp
```

本次：

```text
object_cloud_offset_base =
[-0.001915, 0.000505, 0.011577]
```

```python
release_xy = basket_floor[:2] - cloud_offset[:2]
```

得到：

```text
release_xy ≈ [0.671499, 0.309153]
```

```python
release_z = max(
    basket_floor.z - bottom_offset + .012,
    basket_floor.z + .150
)
```

本次释放 z：

```text
0.16500020027
```

### 15.10 转移 IK 预检

```python
controller.solve_ik(candidate_above, rotation)
controller.solve_ik(candidate_release, rotation)
```

两者都成功，因此选定候选 0：

```python
selected = candidate
selected_tcp = grasp_tcp
selected_rotation = rotation
release_tcp = candidate_release
above_basket = candidate_above
```

然后：

```python
break
```

不会尝试后面的候选。

---

## 16. `move()` 内部逐语句

以 transfer 为例：

```python
c.move(
    above_basket=[0.671499, 0.309153, 0.3],
    duration=10.0,
    stage="transfer",
)
```

### 16.1 起点

```python
start = self.tcp_position()
```

### 16.2 旋转

```python
start_q = ...
end_q = ...
if dot(start_q, end_q) < 0:
    end_q *= -1
```

### 16.3 路点数量

```python
steps_per_update = round(.02 / timestep)
updates = round(duration / (.02))
```

transfer 持续 10 秒，因此大约 500 个 IK 更新点。

### 16.4 插值

```python
blend = 10*t**3 - 15*t**4 + 6*t**5
desired = start + blend * (target-start)
```

### 16.5 IK 预演

```python
seed = self.solve_ik(desired, rotation, seed=seed)
planned.append(seed)
```

此阶段仍不推进真实物理。

### 16.6 物理执行

```python
for seed in planned:
    data.ctrl[actuators] = seed
    self.step(steps_per_update)
```

每个目标关节角执行约 10 个物理步。

### 16.7 物理步

```python
data.qfrc_applied[arm_dof] = data.qfrc_bias[arm_dof]
mujoco.mj_step(model, data)
```

执行后：

```text
机器人状态更新
夹爪目标保持闭合
齿轮由接触和摩擦一起移动
```

### 16.8 到达误差

```python
error = norm(target - tcp_position())
```

本次 transfer：

```text
error = 0.0001582 m
```

小于 tolerance 0.012 m。

---

## 17. 转移后与释放逐语句

### 17.1 接触复查

```python
if len(c.finger_contacts(target_body)) != 2:
    slip_stage = "transfer"
```

本次仍为双指：

```text
left_finger
right_finger
```

### 17.2 下放

```python
c.move(
    release_tcp,
    duration=4.0,
    stage="lower_into_basket",
    tolerance=.045,
)
```

本次：

```text
target = [0.671499, 0.309153, 0.165000]
error  = 0.00010277 m
```

### 17.3 打开夹爪

```python
c.open()
```

执行后：

```text
data.ctrl[gripper] = 255
```

齿轮不再受到手指夹持。

### 17.4 释放扭转

```python
release_twist = selected_rotation @ Rz(90)
c.move(current_release, 1.0, "release_twist", ...)
```

本次该阶段 IK 失败，代码记录：

```text
release_twist skipped: IK failed ...
```

由于物体已经释放，这不影响任务成功。

### 17.5 release drop

```python
c.move(
    current_release - [0, 0, .05],
    1.0,
    "release_drop",
)
```

本次实际误差：

```text
0.00010472 m
```

### 17.6 retreat

```python
c.move(above_basket, 2.0, "retreat")
```

本次误差：

```text
0.00009498 m
```

### 17.7 等待静置

```python
c.hold(1.8)
```

执行 1.8 秒物理时间，最终：

```text
simulation_time_s ≈ 32.7
```

---

## 18. 成功判定的逐语句

调用：

```python
result = evaluate_success(model, data, "gear")
```

因为 `gear != blue_cube`，进入：

```python
if target_body != "blue_cube":
    return _evaluate_compound_success(...)
```

### 18.1 筐内边界

```python
bounds = [
    [low_wall_x, high_wall_x],
    [low_wall_y, high_wall_y],
]
```

### 18.2 齿轮所有 geom 的 AABB

遍历：

```python
for geom_id in range(start, stop):
```

每个 geom：

```python
half = _geom_world_extents(model, data, geom_id)
low = geom_xpos - half
high = geom_xpos + half
```

合并：

```python
object_low = min(lows, axis=0)
object_high = max(highs, axis=0)
```

本次：

```text
object_low  = [0.6344335, 0.2665441, 0.0149926]
object_high = [0.7105075, 0.3426182, 0.0659934]
```

### 18.3 筐内条件

```python
inside_xy = all(object_low.xy > bounds.low) and
            all(object_high.xy < bounds.high)
```

本次：

```text
inside_basket_xy = true
```

### 18.4 静止条件

```python
bottom = object_low.z
resting = abs(bottom - floor_top) < .012
```

本次：

```text
bottom     = 0.0149925992
floor_top  = 0.015
difference = 0.0000074008 m
```

远小于 12 mm：

```text
resting_on_floor = true
```

### 18.5 速度条件

```python
dof = model.jnt_dofadr[gear_joint]
speed = norm(data.qvel[dof:dof+3])
```

本次：

```text
object_speed_m_s = 4.016766601e-07
```

小于 0.05：

```text
success = true
```

---

## 19. 最终结果组装逐语句

```python
result.update({
    "backend": "sam",
    "device": "cuda:0",
    "object": "gear",
    "grasp_backend": "graspgenx",
    "model": "sam3",
    "prompts": {
        "cube": "purple gear",
        "basket": "orange basket",
    },
    "perception": {
        "coor1_cloud_centre_error_m": 0.04405535,
        "coor2_error_m": 0.00053885,
    },
    "control": motions,
})
```

写：

```python
write_json("result.json", result)
```

最终 `result.json` 中的每个核心值都有明确上游：

| 最终字段 | 上游变量 |
| --- | --- |
| `object_center_world` | `data.xpos[gear]` |
| `object_bounds_low_world` | 所有 gear geom 的 AABB 最小值 |
| `object_bounds_high_world` | 所有 gear geom 的 AABB 最大值 |
| `inside_basket_xy` | 筐壁边界比较 |
| `object_bottom_z` | `object_low.z` |
| `basket_floor_z` | `basket_floor geom z + half thickness` |
| `resting_on_floor` | 底面与筐底差 |
| `object_speed_m_s` | freejoint 三轴线速度 |
| `control.motions` | 每次 `move()` 的 `MotionResult` |
| `control.grasp_contacts` | `finger_contacts("gear")` |
| `control.slip_stage` | 转移/下放阶段接触丢失检查 |

---

## 20. 本次任务的阶段目标与误差表

| 阶段 | TCP 目标 | 实际误差 |
| --- | --- | ---: |
| `grasp_0_approach` | `[0.302156, 0.079503, 0.123300]` | 0.257 mm |
| `grasp_0_descend` | `[0.302156, 0.079503, 0.023300]` | 0.058 mm |
| `grasp_0_lift` | `[0.302156, 0.079503, 0.243300]` | 0.085 mm |
| `grasp_0_in_air_check` | `[0.319077, 0.090109, 0.263220]` | 0.150 mm |
| `transfer` | `[0.671499, 0.309153, 0.300000]` | 0.158 mm |
| `lower_into_basket` | `[0.671499, 0.309153, 0.165000]` | 0.103 mm |
| `release_drop` | `[0.671499, 0.309153, 0.115005]` | 0.105 mm |
| `retreat` | `[0.671499, 0.309153, 0.300000]` | 0.095 mm |

`release_twist` 本次因 IK 姿态不可达被跳过，但物体已经释放，最终物理结果仍由
`evaluate_success()` 决定。

---

## 21. 整条执行链的一句话逐站说明

```text
shell 选择正确 Python
-> run.py 加入 src 路径
-> cli.main 解析 prompt
-> objects.py 把 purple gear 映射到 gear
-> 写 result.json=running
-> cli.run 找到 sam3.safetensors
-> SAMSegmenter 加载模型到 cuda:0
-> MuJoCo 加载 irregular_scene.xml 和 home keyframe
-> RGBDCamera 采集 640x480 RGB/深度
-> SAM 先查询 purple gear，再查询 orange basket
-> 目标 mask 592 像素，分数 0.9414
-> 深度反投影并过滤后得到 555 个目标点
-> Coor1 取 555 点中位数
-> Coor2 取三维筐沿 XY 和底板 z
-> 保存 targets/grasps 所需输入
-> 清空 SAM CUDA 缓存
-> 启动 GraspGenX worker
-> worker 输出 150 个原始候选
-> 转换为 Panda TCP pose
-> 深度重排后剩 49 个候选
-> IK/宽度/方向过滤后保存 8 个可达候选
-> 候选 0 接近、下降、闭爪
-> 左右指都接触
-> 抬升 0.22 m，接触保持
-> 空中移动 2 cm，接触保持
-> 估算筐内释放点
-> 转移到筐上方
-> 下放到 z=0.165
-> 打开夹爪
-> 等待 1.8 s
-> 齿轮 AABB 完整位于筐内
-> 底面与筐底相差 0.0074 mm
-> 速度约 4e-7 m/s
-> success=true
```
