# 程序运行原理：语句级执行说明

本文对应 2026-11-29 当前工作区源码。与
[程序完整运行说明](program_execution_20261129.md) 相比，本文不按概念讲，而是按
实际函数、实际源码行号和实际变量传递逐段说明程序如何从 shell 命令走到 MuJoCo
成功判定。

> 行号是当前工作区快照。修改源码后行号可能漂移，但函数名和调用关系保持稳定。

## 1. 先看完整调用栈

一次正常 GUI 运行的调用层级如下：

```text
run_gui.sh
└── run.py
    └── panda_pick_place.cli.main()
        ├── parser().parse_args()
        ├── infer_object_from_prompt()
        ├── object_profile()
        ├── write initial result.json(status=running)
        └── run()
            ├── resolve_checkpoint()
            ├── build_segmenter()
            │   └── SAMSegmenter.__init__()
            ├── mujoco.MjModel.from_xml_path()
            ├── mujoco.MjData()
            ├── mujoco.mj_resetDataKeyframe()
            ├── RGBDCamera.capture()
            ├── locate_grasp_targets()
            │   ├── SAMSegmenter.segment()
            │   ├── _mask_points()
            │   ├── CameraCalibration.backproject()
            │   └── _locate_basket()
            ├── SAMSegmenter.close()
            ├── GraspGenXGenerator.generate()
            │   ├── GraspGenXGenerator.start()
            │   ├── graspgenx_worker.main()
            │   └── candidates_from_arrays()
            ├── refine_candidate_depths()
            ├── filter_reachable_candidates()
            │   └── PandaController.solve_ik()
            ├── execute_grasp_and_place()
            │   ├── PandaController.move()
            │   │   ├── PandaController.solve_ik()
            │   │   └── PandaController.step()
            │   │       └── mujoco.mj_step()
            │   ├── PandaController.close()
            │   ├── PandaController.finger_contacts()
            │   ├── PandaController.open()
            │   └── evaluate_success()
            └── write final result.json/images
```

## 2. 当前函数与行号索引

| 文件 | 函数/类 | 当前行号 |
| --- | --- | ---: |
| `src/panda_pick_place/cli.py` | `resolve_checkpoint` | 21-40 |
| `src/panda_pick_place/cli.py` | `parser` | 43-85 |
| `src/panda_pick_place/cli.py` | `main` | 88-167 |
| `src/panda_pick_place/cli.py` | `run` | 170-447 |
| `src/panda_pick_place/cli.py` | `evaluate_success` | 450-487 |
| `src/panda_pick_place/cli.py` | `_geom_world_extents` | 490-512 |
| `src/panda_pick_place/cli.py` | `_evaluate_compound_success` | 515-570 |
| `src/panda_pick_place/camera.py` | `CameraCalibration.from_mujoco` | 44-94 |
| `src/panda_pick_place/camera.py` | `CameraCalibration.backproject` | 96-113 |
| `src/panda_pick_place/camera.py` | `CameraCalibration.project` | 115-131 |
| `src/panda_pick_place/camera.py` | `RGBDCamera.capture` | 179-196 |
| `src/panda_pick_place/vision.py` | `SAMSegmenter.__init__` | 168-258 |
| `src/panda_pick_place/vision.py` | `SAMSegmenter._prepare_model` | 261-279 |
| `src/panda_pick_place/vision.py` | `SAMSegmenter._select_mask` | 317-341 |
| `src/panda_pick_place/vision.py` | `SAMSegmenter.segment` | 343-363 |
| `src/panda_pick_place/vision.py` | `locate_grasp_targets` | 502-555 |
| `src/panda_pick_place/grasping.py` | `GraspCandidate` | 57-114 |
| `src/panda_pick_place/grasping.py` | `filter_reachable_candidates` | 141-253 |
| `src/panda_pick_place/grasping.py` | `refine_candidate_depths` | 256-412 |
| `src/panda_pick_place/grasping.py` | `GraspGenXGenerator.generate` | 611-631 |
| `src/panda_pick_place/control.py` | `PandaController.solve_ik` | 84-126 |
| `src/panda_pick_place/control.py` | `PandaController.move` | 128-180 |
| `src/panda_pick_place/control.py` | `execute_grasp_and_place` | 285-550 |
| `scripts/graspgenx_worker.py` | `main` | 71-161 |

## 3. Stage 0：shell 如何变成 Python 进程

### 3.1 `run_gui.sh`

1. `set -euo pipefail`：任一命令失败立即停止，未定义变量直接报错，管道错误也会传播。
2. `cd "$(dirname "$BASH_SOURCE")"`：切到脚本所在的项目根目录。
3. `PANDA_ENV="${PANDA_ENV:-mujoco_sam3_graspgenx}"`：默认环境名。
4. `if [[ -z "${PANDA_PYTHON:-}" ]]`：没有手工指定 Python 时开始自动发现。
5. 如果当前环境就是目标环境：

```bash
PANDA_PYTHON="$CONDA_PREFIX/bin/python"
```

6. 否则执行：

```bash
conda run -n "$PANDA_ENV" python -c 'import sys; print(sys.executable)'
```

7. 检查 `-x "$PANDA_PYTHON"`，防止拿到错误的无执行权限路径。
8. 设置 `PYTHONNOUSERSITE=1`，清空 `PYTHONPATH`。
9. 最终执行：

```bash
exec "$PANDA_PYTHON" run.py \
  --viewer --realtime --keep-open "$@"
```

`exec` 会用 Python 替换当前 shell，不再保留两级父进程。

### 3.2 `run.py`

执行语句：

```python
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
```

作用：确保导入当前 checkout 的 `panda_pick_place`，而不是 site-packages 中的旧版本。

然后：

```python
from panda_pick_place.cli import main
raise SystemExit(main())
```

作用：

- 调用 CLI。
- `main()` 返回 `0/1/2`。
- `SystemExit` 把返回码传给 shell。

## 4. Stage 1：`cli.main()` 如何准备任务

源码：`src/panda_pick_place/cli.py:88-167`

### 4.1 解析参数

语句：

```python
args = parser().parse_args(argv)
```

执行后，`args` 至少包含：

```text
backend
prompt
basket_prompt
object
sam_threshold
viewer
output
grasp_backend
grasp_candidates
grasp_attempts
```

默认核心值：

```text
backend=sam
sam_threshold=0.05
grasp_backend=graspgenx
grasp_candidates=100
grasp_attempts=8
```

### 4.2 检查 prompt

语句：

```python
if args.backend == "sam" and (
    args.prompt is None or not args.prompt.strip()
):
```

分支行为：

- 有 `--object` 但没 prompt：使用 `object_profile(args.object).prompt`。
- 没 object 也没 prompt：`parser().error(...)` 退出。

### 4.3 从 prompt 推断 MuJoCo 评估 body

语句：

```python
inferred = infer_object_from_prompt(args.prompt)
```

`src/panda_pick_place/objects.py:101-116` 中：

```python
text = " ".join(prompt.lower().replace("_", "-").split())
```

把：

```text
Blue_L-shaped   handle
```

标准化为：

```text
blue-l-shaped handle
```

然后匹配 `_PROMPT_KEYWORDS`。多个命中时：

```python
return max(matches, key=lambda item: len(item[0]))[1]
```

取最长关键词对应的对象键。

示例：

```text
yellow small bottle -> bottle
red toy             -> pear
green rock          -> rock
```

### 4.4 读取 `ObjectProfile`

语句：

```python
target_profile = object_profile(args.object)
```

返回对象包含：

```text
body
scene
grasp_fraction
grasp_yaw
release_at_clearance
```

这些字段只影响场景、候选重排和释放策略，不传给 GraspGenX 模型。

### 4.5 确定场景

语句：

```python
args.scene = (args.scene or target_profile.scene).expanduser()
```

如果用户没有传 `--scene`，使用 profile 中的 XML。

### 4.6 设置渲染后端

语句：

```python
os.environ["MUJOCO_GL"] = args.gl or (
    "glfw" if args.viewer else "egl"
)
```

结果：

```text
GUI       -> MUJOCO_GL=glfw
无窗口    -> MUJOCO_GL=egl
显式 --gl -> 使用显式值
```

MuJoCo Renderer 在第一次创建时读取这个环境变量，因此必须在创建 Renderer 前设置。

### 4.7 写 `running` 状态

语句：

```python
(args.output / "result.json").write_text(
    json.dumps({"success": False, "status": "running", ...})
)
```

作用：任务开始立刻覆盖旧结果，防止新任务崩溃后误把旧 `success=true` 当作当前结果。

### 4.8 调用 `run()`

语句：

```python
return run(args)
```

如果抛出 `RuntimeError/ValueError/OSError/ImportError`：

```python
message = {
    "success": False,
    "status": "failed",
    "error": str(exc),
    ...
}
```

写回 `result.json`，返回 `1`。

## 5. Stage 2：`run()` 初始化

源码：`src/panda_pick_place/cli.py:170-447`

### 5.1 延迟导入

语句：

```python
import cv2
import mujoco
import numpy as np
```

以及：

```python
from .camera import RGBDCamera
from .control import PandaController, execute_grasp_and_place, pick_and_place
from .grasping import GraspGenXGenerator, filter_reachable_candidates, ...
from .vision import build_segmenter, locate_grasp_targets, locate_targets
```

目的：`run.py --help` 或参数错误时无需初始化 CUDA 和 MuJoCo。

### 5.2 解析 SAM checkpoint

语句：

```python
checkpoint = resolve_checkpoint(args.checkpoint) if args.backend == "sam" else None
```

`resolve_checkpoint()` 在 `cli.py:21-40`：

1. 显式文件路径直接返回。
2. 显式目录或默认目录中查找 `sam3.pt`。
3. 再查找 `sam3.safetensors`。
4. 默认顺序是：

```text
checkpoints/
checkpoints/sam3-mirror/
```

### 5.3 构建感知器

语句：

```python
segmenter = build_segmenter(
    backend=args.backend,
    checkpoint=checkpoint,
    device=args.device,
    prompt=args.prompt,
    basket_prompt=args.basket_prompt,
    confidence_threshold=args.sam_threshold,
)
```

`build_segmenter()` 在 `vision.py:385-396`：

- `backend=color` 时返回 `ColorSegmenter`。
- `backend=sam` 时要求 prompt 非空。
- 正常返回 `SAMSegmenter`。

### 5.4 加载 MuJoCo

语句：

```python
model = mujoco.MjModel.from_xml_path(str(args.scene))
data = mujoco.MjData(model)
```

变量的职责：

| 变量 | 内容 |
| --- | --- |
| `model` | 机器人、物体、关节、几何、执行器、相机的静态模型 |
| `data` | 当前 qpos/qvel/ctrl/接触/世界位姿 |

### 5.5 恢复 keyframe

语句：

```python
if model.nkey:
    mujoco.mj_resetDataKeyframe(model, data, 0)
```

作用：让机械臂、夹爪和五个自由物体回到场景 XML 规定的初始位姿。

### 5.6 可选隔离物体

语句：

```python
if args.object != "blue_cube" and args.isolate_task:
```

循环中：

```python
joint = model.joint(f"{profile.body}_joint").id
address = int(model.jnt_qposadr[joint])
data.qpos[address:address + 7] = [
    -2.0 - .25 * index, -1.5, .20, 1., 0., 0., 0.
]
```

每个 freejoint 的 qpos 是：

```text
x y z qw qx qy qz
```

最后三个位置和四元数表示把干扰物放到远处并保持单位旋转。

### 5.7 更新世界位姿

语句：

```python
mujoco.mj_forward(model, data)
```

作用：

- 计算所有 body 的 `xpos/xmat`
- 计算所有 geom 的 `geom_xpos/geom_xmat`
- 计算 site 的 `site_xpos/site_xmat`
- 计算相机世界位姿

没有这一步，相机标定和物体世界位置都可能是旧值。

## 6. Stage 3：SAM 3 模型初始化

源码：`src/panda_pick_place/vision.py:168-258`

### 6.1 Python 与权重检查

语句：

```python
if sys.version_info < (3, 12):
    raise RuntimeError(...)
```

SAM 3 官方环境要求 Python 3.12+。

若 checkpoint 文件名以 `sam_vit_` 开头：

```python
raise ValueError("SAM 1 sam_vit_* weights cannot be used by SAM 3")
```

### 6.2 CUDA 设备

语句：

```python
torch_device = torch.device(device)
if torch_device.type != "cuda" or not torch.cuda.is_available():
    raise ValueError(...)
```

`torch.device("cuda")` 没有 index 时，后续使用：

```python
self.device = torch.device(
    "cuda",
    torch_device.index if torch_device.index is not None
    else torch.cuda.current_device(),
)
```

得到明确 `cuda:0` 或 `cuda:1`。

### 6.3 CUDA kernel 自检

语句：

```python
torch.zeros(1, device=self.device).add_(1)
torch.cuda.synchronize(self.device)
```

仅 `is_available()` 不足以证明 PyTorch wheel 支持当前 GPU 架构；这里强制运行一个
真实 kernel。

### 6.4 选择推理精度

语句：

```python
self._dtype = (
    torch.bfloat16
    if torch.cuda.is_bf16_supported()
    else torch.float16
)
```

BF16 可用时优先 BF16，否则 FP16。

### 6.5 构建 SAM 3

语句：

```python
self.model = build_sam3_image_model(
    device="cpu",
    checkpoint_path=...,
    load_from_HF=checkpoint_path is None,
    enable_inst_interactivity=False,
)
```

关键点：

- 先在 CPU 构造，降低 GPU 显存峰值。
- `enable_inst_interactivity=False` 表示只使用图像/文本接口。
- native `.safetensors` 不直接交给官方 builder，而是之后单独加载。

### 6.6 混合精度转换

`_prepare_model()`：

```python
if dtype == torch.bfloat16:
    model.bfloat16()
else:
    model.half()
```

不能使用 `model.to(dtype=...)`，因为复数 RoPE buffer 会丢失虚部。

随后：

```python
if isinstance(module, torch.nn.LayerNorm) or type(module).__name__ == "LayerNorm2d":
    module.float()
```

LayerNorm 保持 FP32。

```python
if type(module).__name__ == "TransformerDecoderLayer":
    module.linear1.float()
    module.linear2.float()
```

decoder FFN 投影也保留 FP32。

最后：

```python
return model.to(device).eval()
```

模型进入 GPU 并切换评估模式。

## 7. Stage 4：采集 RGB-D

源码：`camera.py:162-206`

### 7.1 创建 `RGBDCamera`

```python
mujoco.mj_forward(model, data)
self.calibration = CameraCalibration.from_mujoco(...)
self.renderer = mujoco.Renderer(model, height=height, width=width)
```

先算世界位姿，再读相机内/外参，最后创建离屏 Renderer。

### 7.2 `capture()`

```python
self.renderer.update_scene(self.data, camera=self.camera_name)
```

更新到当前仿真帧和 `eye_to_hand` 相机。

```python
self.renderer.disable_depth_rendering()
rgb = self.renderer.render().copy()
```

得到 RGB，复制防止下一次 render 覆盖。

```python
self.renderer.enable_depth_rendering()
depth = self.renderer.render().copy()
```

同一相机再次渲染，得到米制轴向深度。

### 7.3 相机内外参

`from_mujoco()`：

```python
R_world_camera = data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
```

把 MuJoCo 的右/上/-前坐标转成 OpenCV 右/下/前坐标。

```python
R_world_base = data.xmat[base_id].reshape(3, 3)
T[:3, :3] = R_world_base.T @ R_world_camera
T[:3, 3] = R_world_base.T @ (data.cam_xpos[camera_id] - data.xpos[base_id])
```

最终 `T_base_camera` 可以把相机点变换到 Panda `link0`。

## 8. Stage 5：SAM 3 文本查询

源码：`vision.py:317-363`

### 8.1 一次图像编码

```python
state = self.processor.set_image(Image.fromarray(rgb))
```

`state` 内含：

```text
backbone 特征
原图尺寸
prompt 状态容器
```

### 8.2 目标查询

第一个循环项：

```text
name = "cube"
text = 用户 --prompt
```

执行：

```python
self.processor.reset_all_prompts(state)
output = self.processor.set_text_prompt(state=state, prompt=text)
segments["cube"] = self._select_mask(...)
```

`reset_all_prompts()` 清除上一次几何/文本状态；本程序从头到尾不添加几何 prompt。

### 8.3 筐查询

第二个循环项：

```text
name = "basket"
text = --basket-prompt，推荐 "orange basket"
```

重复 reset 和 text query。

### 8.4 mask 选择

`_select_mask()`：

```python
masks = self._numpy(output["masks"])
scores = self._numpy(output["scores"]).reshape(-1)
```

把 torch tensor 转 NumPy，FP16/BF16 分数先转 FP32。

```python
mask = mask > 0.5
```

概率 mask 二值化。

```python
if score >= self.confidence_threshold and mask.sum() >= 24:
```

有效实例条件：

```text
SAM 分数 >= 0.05
mask 像素 >= 24
```

```python
score, mask = max(valid_instances, key=lambda item: item[0])
```

取最高分实例。

## 9. Stage 6：mask 到点云，点云到目标

源码：`vision.py:437-555`

### 9.1 有效像素

```python
valid = mask & np.isfinite(frame.depth) & (frame.depth > 0)
rows, columns = np.nonzero(valid)
```

`columns` 对应 u，`rows` 对应 v。

### 9.2 像素和深度组合

```python
pixels = np.column_stack((columns, rows))
depths = frame.depth[rows, columns]
```

两者长度相同，每个像素带自己的轴向深度。

### 9.3 反投影

```python
camera_points = np.stack((
    (u - cx) * z / fx,
    (v - cy) * z / fy,
    z,
), axis=-1)

points_base = (
    camera_points @ R_base_camera.T
    + t_base_camera
)
```

得到 `target_points_base.npy` 内容。

### 9.4 去掉桌面

```python
points = points[
    np.isfinite(points).all(axis=1)
    & (points[:, 2] > table_clearance)
]
```

`table_clearance=0.004 m`，防止 mask 边缘把桌面点送进 GraspGenX。

### 9.5 去掉深度尖刺

```python
centre = np.median(points, axis=0)
radii = np.linalg.norm(points - centre, axis=1)
radius_limit = np.quantile(radii, .995)
points = points[radii <= radius_limit]
```

删除半径超过 99.5% 分位的极少数尖刺。

### 9.6 点云上限

```python
if len(points) > max_points:
    indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
```

默认最多 8000 点，固定推理规模。

### 9.7 Coor1

```python
coor1 = np.median(points, axis=0)
```

这是可见表面点云中心，不是仿真 body 原点。

### 9.8 Coor2

`_locate_basket()`：

```python
rim_height = np.quantile(basket_points[:, 2], .95)
```

估计筐沿高度。

```python
rim_bounds = np.quantile(rim_points[:, :2], [.005, .995], axis=0)
basket_xy = rim_bounds.mean(axis=0)
```

用三维筐沿点估计 XY 中心。

```python
floor_depth = np.median(floor_depths)
floor_height = calibration.backproject(center_uv, floor_depth)[2]
```

从内部 patch 获取底板 z。

```python
coor2 = [basket_xy[0], basket_xy[1], floor_height]
```

这就是最终释放目标。

## 10. Stage 7：释放 SAM 显存

源码：`vision.py:365-382`

```python
self.processor = None
self.model = None
gc.collect()
torch.cuda.empty_cache()
```

目的：

1. 删除 Python 对 SAM processor/model 的引用。
2. GC 回收 CPU 对象。
3. CUDA allocator 归还可回收显存。

这时感知产物已经保存，后续 GraspGenX 只需要点云。

## 11. Stage 8：启动 GraspGenX worker

源码：`grasping.py:528-659`

### 11.1 客户端初始化

```python
self.checkpoint_root = discover_checkpoint_root(checkpoint_root)
self.repo = Path(repo or ...).resolve()
self.python = ...
```

检查：

```text
GraspGenX/gen/config.yaml
GraspGenX/dis/config.yaml
GraspGenX/graspgenx/
目标 Python 可执行
```

### 11.2 启动子进程

```python
self.process = subprocess.Popen(
    self._command(),
    cwd=str(self.repo),
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=None,
)
```

- stdin：主进程发送点云请求。
- stdout：worker 返回二进制协议帧。
- stderr：模型日志直接显示在终端。

### 11.3 worker 防止日志污染协议

`graspgenx_worker.py`：

```python
protocol_stdout = os.fdopen(
    os.dup(sys.__stdout__.fileno()), "wb", buffering=0
)
os.dup2(sys.__stderr__.fileno(), sys.__stdout__.fileno())
sys.stdout = sys.stderr
```

原始 stdout 被复制到私有 fd；普通 `print()` 之后全部进入 stderr。

### 11.4 协议帧

发送：

```python
body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
stream.write(struct.pack("!Q", len(body)) + body)
```

读取：

```python
header = stdin.read(8)
length = struct.unpack("!Q", header)[0]
body = stdin.read(length)
```

### 11.5 NumPy 编码

```python
np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
base64.b64encode(buffer.getvalue())
```

数组变成 JSON 安全字符串；读取时 `allow_pickle=False`，不执行任意 Python 对象。

### 11.6 worker 加载模型

```python
cfg = load_model_cfg(root / "gen", root / "dis")
shared_model = load_grasp_gen_model(cfg)
```

加载一次，整个 worker 生命周期复用。

每请求：

```python
sampler = GraspGenXSampler.from_sweep_volume(...)
grasps, confidence, tags, _ = run_planner_on_object(...)
```

返回：

```text
grasps + confidences + branch_tags
```

## 12. Stage 9：候选 pose 约定转换

源码：`grasping.py:57-114`

### 12.1 验证 pose

```python
if pose.shape != (4, 4) or not np.isfinite(pose).all():
    raise ValueError(...)
```

再检查：

```python
R.T @ R ~= I
det(R) ~= +1
```

排除缩放、错切和反射矩阵。

### 12.2 接近轴

```python
approach = pose[:3, 2]
```

GraspGenX pose 的第三列。

### 12.3 闭爪轴

```python
closing = pose[:3, 0]
```

GraspGenX pose 的第一列。

### 12.4 TCP 旋转

```python
tcp_rotation = pose[:3, :3] @ GRASP_TO_TCP_ROTATION
```

其中：

```python
GRASP_TO_TCP_ROTATION = [
    [0, -1, 0],
    [1,  0, 0],
    [0,  0, 1],
]
```

把 GraspGenX 的 X 闭合轴映射成 Panda TCP 的 Y 闭合轴。

### 12.5 TCP 位置

```python
tcp_position = pose.translation + approach * 0.1034
```

沿接近方向前伸指腹深度。

### 12.6 预抓取点

```python
pre_tcp = tcp_position - approach * 0.10
```

从抓取点沿接近反方向后退 10 cm。

## 13. Stage 10：候选深度和 yaw 重排

源码：`grasping.py:256-412`

### 13.1 高度范围

```python
lower, upper = np.quantile(points, [.01, .99], axis=0)
height = upper[2] - lower[2]
```

用高度范围把 `grasp_fraction` 映射到 TCP z。

### 13.2 物体方向和中心

```python
eigenvalues, eigenvectors = np.linalg.eigh(np.cov(centered_xy.T))
```

判断长条物体。

高窄物体：

```python
cloud_center_xy = np.median(top_points[:, :2], axis=0)
```

使用顶部中心，适合 bottle/pear。

长条物体：

```python
principal = eigenvectors[:, -1]
cloud_center_xy = principal * np.quantile(along, .75) + ...
```

向长轴偏置，适合 L 形手柄。

### 13.3 每个高度切片

```python
tcp_z = lower[2] + fraction * height
local = points[abs(points[:, 2] - tcp_z) <= tolerance]
```

局部点云表示该高度附近物体截面。

### 13.4 yaw 选择

关闭 profile yaw 时：

```python
yaw_angles = [np.pi * index / 16 for index in range(16)]
```

对每个 yaw：

```python
projected = local[:, :2] @ closing[:2]
span = quantile(projected, .98) - quantile(projected, .02)
```

选择投影宽度最小的方向。

### 13.5 profile yaw

如果 `preferred_yaw` 不是 None：

```python
yaw_angles = [preferred_yaw]
```

当前：

```text
rock   = pi/2
hammer = pi/2
其他   = 0
```

### 13.6 合成 pose

```python
pose[:3, :3] = best_rotation
pose[:3, 3] = [
    center_xy[0],
    center_xy[1],
    tcp_z + PANDA_GRASP_DEPTH,
]
```

注意 GraspGenX pose 原点是基座，所以要先加 0.1034。

### 13.7 分数

```python
score = max_original_score + .02 - .10 * abs(
    fraction - target_fraction
)
```

越接近 profile 目标高度，分数越高。

## 14. Stage 11：IK 可达性和夹爪宽度过滤

源码：`grasping.py:141-253`

每个候选依次执行：

### 14.1 分数

```python
if candidate.score < score_threshold:
    continue
```

### 14.2 向下接近

```python
if approach[2] > -min_downward_approach:
    continue
```

接近轴必须足够朝下。

### 14.3 物体包围盒

```python
if not (
    cloud_low[0] - margin < tcp[0] < cloud_high[0] + margin
    and cloud_low[1] - margin < tcp[1] < cloud_high[1] + margin
):
    continue
```

TCP 必须在物体 XY 范围附近。

### 14.4 抓取高度

```python
if tcp[2] > cloud_high[2] - .003:
    continue
```

TCP 不能高于物体表面。

### 14.5 Panda 工作空间

```python
if not (
    -0.02 < tcp[2] < 0.34
    and .12 < tcp[0] < .82
    and abs(tcp[1]) < .52
):
    continue
```

### 14.6 预抓取/抓取 IK

```python
controller.solve_ik(pre_tcp, candidate.tcp_rotation)
controller.solve_ik(tcp, candidate.tcp_rotation)
```

两个都成功才继续。

### 14.7 局部开口

```python
projected = local[:, :2] @ candidate.closing[:2]
jaw_span = quantile(projected, .98) - quantile(projected, .02)
if jaw_span > .074:
    continue
```

预留约 6 mm 安全余量给 8 cm 物理夹爪。

### 14.8 高度多样性

```python
key = int(np.floor(candidate.tcp_position[2] / .01))
```

按 1 cm 高度分桶，避免所有候选集中在同一表面。

## 15. Stage 12：`execute_grasp_and_place()`

源码：`control.py:285-550`

### 15.1 变量初始化

```python
selected = None
contacts = []
selected_tcp = np.zeros(3)
selected_rotation = np.eye(3)
release_tcp = np.zeros(3)
above_basket = np.zeros(3)
failed_attempts = []
```

这些变量跨候选循环保留，最终写入 `result.json`。

### 15.2 打开夹爪

```python
c.open()
```

底层：

```python
data.ctrl[gripper] = 255.0
hold(1.0)
```

### 15.3 遍历候选

```python
for attempt, candidate in enumerate(candidates[:max_attempts]):
```

`max_attempts` 默认 8。

### 15.4 候选点

```python
rotation = candidate.tcp_rotation
grasp_tcp = candidate.tcp_position
pre_tcp = candidate.pre_tcp_position(0.10)
```

### 15.5 接近

```python
c.move(pre_tcp, 2.0, "grasp_0_approach",
       tolerance=.010, rotation=rotation)
```

`move()` 内部先做 IK 预演，再推真实物理。

### 15.6 下降

```python
c.move(grasp_tcp, 1.8, "grasp_0_descend",
       tolerance=.012, rotation=rotation)
```

### 15.7 闭爪

```python
c.close()
touching = c.finger_contacts(target_body)
```

`close()`：

```python
data.ctrl[gripper] = 0.0
hold(.8)
```

`finger_contacts()` 遍历 `data.contact`，把接触 geom 转成 body，只保留左右指与目标
body 的接触。

### 15.8 双指条件

```python
if len(touching) != 2:
```

单指或零接触都算失败，写：

```python
failed_attempts.append({
    "candidate": candidate.as_dict(),
    "reason": f"finger contacts={touching}",
})
```

### 15.9 抬升

```python
target = grasp_tcp + [0, 0, 0.22]
c.move(target, 2.8, "grasp_0_lift", ...)
```

抬升后再次检查双指。

### 15.10 空中动态检查

```python
probe = _in_air_probe(c.tcp_position(), basket_floor)
```

`_in_air_probe()`：

```python
basket_direction = basket_floor[:2] - probe[:2]
basket_direction /= norm(basket_direction)
probe[:2] += 0.02 * basket_direction
probe[2] += 0.02
```

从当前抬升位置向筐水平移动 2 cm、向上 2 cm。

### 15.11 转移 IK 预检

```python
controller.solve_ik(candidate_above, rotation)
controller.solve_ik(candidate_release, rotation)
```

确认同一手腕姿态可以完成转移和释放。

### 15.12 选中候选

```python
selected = candidate
selected_tcp = grasp_tcp
selected_rotation = rotation
release_tcp = candidate_release
above_basket = candidate_above
break
```

## 16. Stage 13：`PandaController.solve_ik()`

源码：`control.py:84-126`

### 16.1 隔离状态

```python
d = self.ik_data
d.qpos[:] = self.data.qpos
```

IK 在 `ik_data` 上迭代，不修改真实 `data`。

### 16.2 目标变换

```python
target_p = base_to_world(position)
target_r = R_world_base @ rotation
```

把 link0 目标变到世界坐标。

### 16.3 每次迭代

```python
mujoco.mj_forward(model, ik_data)
```

更新当前 TCP 世界位姿。

位置误差：

```python
ep = target_p - d.site_xpos[tcp]
```

旋转误差：

```python
delta_r = target_r @ current_r.T
mju_mat2Quat(quat, delta_r)
mju_quat2Vel(rotvec, quat, 1.0)
```

### 16.4 收敛条件

```python
if norm(ep) < 0.00015 and norm(rotvec) < 0.001:
    return qpos_joint.copy()
```

位置误差小于 0.15 mm，姿态误差小于 0.001 rad。

### 16.5 阻尼最小二乘

```python
jacobian = [
    position_jacobian,
    0.4 * rotation_jacobian,
]
error = [ep, 0.4 * rotvec]
dq = J.T @ solve(J J.T + damping² I, error)
```

### 16.6 限幅与关节限位

```python
dq *= min(1.0, 0.12 / max(abs(dq)))
qpos_joint = clip(qpos_joint + dq, lower + .002, upper - .002)
```

防止大跳变并保留 0.002 的限位余量。

## 17. Stage 14：`PandaController.move()`

源码：`control.py:128-180`

### 17.1 起点

```python
start = tcp_position()
start_q = quaternion(current TCP rotation)
end_q = quaternion(target rotation)
```

### 17.2 最短旋转

```python
if dot(start_q, end_q) < 0:
    end_q *= -1
```

### 17.3 插值

```python
t = i / updates
blend = 10*t³ - 15*t⁴ + 6*t⁵
desired_position = start + blend * (target - start)
```

五次 smoothstep 让起点/终点速度和加速度连续。

### 17.4 路点 IK

```python
seed = solve_ik(desired_position, desired_rotation, seed=previous_seed)
planned.append(seed)
```

### 17.5 全部预演完成后才执行

```python
for seed in planned:
    data.ctrl[arm_actuators] = seed
    step(steps_per_update)
```

如果任何中间路点 IK 失败，这个循环从未启动，真实仿真状态不改变。

### 17.6 跟踪误差

```python
error = norm(target - tcp_position())
if error > tolerance:
    raise RuntimeError(...)
```

## 18. Stage 15：物理步

源码：`control.py:66-82`

```python
data.qfrc_applied[arm_dof] = data.qfrc_bias[arm_dof]
mujoco.mj_step(model, data)
```

第一句补偿机械臂重力和科氏力。

第二句推进全部动力学：

```text
机械臂速度
夹爪滑轨
物体自由刚体
接触约束
摩擦
积分
```

物体没有直接设置世界位姿。

## 19. Stage 16：转移与释放

源码：`control.py:457-550`

### 19.1 转移到筐

```python
c.move(above_basket, 10.0, "transfer",
       tolerance=.012, rotation=selected_rotation)
```

### 19.2 转移后接触检查

```python
if len(c.finger_contacts(target_body)) != 2:
    slip_stage = "transfer"
```

### 19.3 red toy 的筐上方释放

当 `release_at_clearance=True`：

```python
release_tcp = above_basket.copy()
stage("transfer")
c.open()
c.hold(1.8)
```

### 19.4 普通下放

```python
c.move(release_tcp, 4.0, "lower_into_basket", tolerance=.045, ...)
```

然后再检查双指。

### 19.5 释放

```python
c.open()
```

实际夹爪 ctrl 从 0 变回 255。

### 19.6 普通模式收尾

```python
release_twist = selected_rotation @ Rz(90°)
c.move(current_release, 1.0, "release_twist", ...)
c.move(current_release - [0, 0, .05], 1.0, "release_drop", ...)
c.move(above_basket, 2.0, "retreat", ...)
c.hold(1.8)
```

## 20. Stage 17：最终物理判定

源码：`cli.py:450-570`

### 20.1 方块

```python
extents = abs(R) @ geom_size
```

筐内：

```python
inside_xy = all(position.xy - extents.xy > lower_bound) and
            all(position.xy + extents.xy < upper_bound)
```

离地：

```python
bottom = position.z - extents.z
resting = abs(bottom - floor_top) < .006
```

速度：

```python
speed = norm(data.qvel[dof:dof+3])
success = inside_xy and resting and speed < .03
```

### 20.2 复合物体

遍历目标 body 的所有碰撞 geom：

```python
for geom_id in range(start, stop):
    half = _geom_world_extents(model, data, geom_id)
    lows.append(geom_xpos - half)
    highs.append(geom_xpos + half)
```

合并：

```python
object_low = min(lows, axis=0)
object_high = max(highs, axis=0)
```

最后：

```python
success = inside_xy and resting and speed < .05
```

### 20.3 圆柱/胶囊

```python
axis = rotation[:, 2]
half_extent = radius * sqrt(1 - axis²) + half_length * abs(axis)
```

### 20.4 椭球

```python
half_extent = sqrt(sum((rotation * size)², axis=local_dimension))
```

### 20.5 方块几何

```python
half_extent = abs(rotation) @ size
```

## 21. Stage 18：结果组装

源码：`cli.py:421-447`

```python
result = evaluate_success(model, data, target_profile.body)
```

返回：

```text
success
inside_basket_xy
resting_on_floor
object_center_world
object_bounds_low_world
object_bounds_high_world
object_speed_m_s
```

合并：

```python
result.update({
    "backend": args.backend,
    "device": actual_device,
    "object": args.object,
    "grasp_backend": args.grasp_backend,
    ...perception_metadata,
    "perception": evaluation,
    "control": motions,
})
```

写入：

```python
write_json("result.json", result)
write_rgb("rgb_final.png", camera.capture().rgb)
```

返回：

```python
return 0 if result["success"] else 2
```

## 22. 变量生命周期总表

| 阶段 | 输入变量 | 输出变量 | 文件 |
| --- | --- | --- | --- |
| 参数解析 | `sys.argv` | `args` | `cli.py` |
| 对象推断 | `args.prompt` | `args.object` | `objects.py` |
| 配置 | `args.object` | `target_profile` | `objects.py` |
| 权重定位 | `args.checkpoint` | `checkpoint` | `cli.py` |
| SAM 初始化 | checkpoint/device/prompts | `segmenter` | `vision.py` |
| 场景 | `args.scene` | `model`, `data` | `cli.py` |
| 相机 | `model`, `data` | `calibration`, `frame` | `camera.py` |
| 分割 | `frame.rgb` | `segments` | `vision.py` |
| 点云 | mask + depth + calibration | `target_points_base` | `vision.py` |
| 目标 | 点云 + basket mask | `coor1`, `coor2` | `vision.py` |
| GraspGenX | 点云 | raw poses + scores | `grasping.py` |
| 重排 | raw candidates + profile | `candidates` | `grasping.py` |
| 可达过滤 | candidates + controller | `reachable` | `grasping.py` |
| 执行 | reachable + basket + cloud | `motions` | `control.py` |
| 评估 | model + data + target body | `result` | `cli.py` |
| 落盘 | all metadata | JSON/PNG/NPY/MP4 | `cli.py` |

## 23. 按错误反查源码

| 现象 | 首先查看 |
| --- | --- |
| prompt 未匹配对象 | `objects.py:101-116` |
| 找不到 SAM 权重 | `cli.py:21-40` |
| CUDA 不可用 | `vision.py:168-258` |
| prompt 无 mask | `vision.py:317-341` |
| 点云太少 | `vision.py:502-555` |
| GraspGenX worker 超时 | `grasping.py:564-609` |
| 没有可达候选 | `grasping.py:141-253` |
| IK 失败 | `control.py:84-126` |
| 路点跟踪误差 | `control.py:128-180` |
| 单指接触 | `control.py:192-203` |
| 转移滑脱 | `control.py:457-485` |
| 放错筐外 | `cli.py:450-570` |
| JSON 最终状态 | `cli.py:421-447` |

## 24. 最终执行顺序摘要

```text
1. run_gui.sh 找 Python，运行 run.py
2. run.py 加入 src 路径，调用 cli.main
3. cli.main 解析 prompt，推断 ObjectProfile
4. 写 result.json(status=running)
5. cli.run 定位 SAM checkpoint，构建 SAMSegmenter
6. 加载 MuJoCo MjModel/MjData，恢复 keyframe
7. 创建 RGBDCamera，计算 T_base_camera
8. 渲染 RGB 与深度
9. SAM 3 编码图像一次，文本查询目标和筐
10. 根据 score 和像素数选 mask
11. mask + depth 反投影为 link0 点云
12. 删除桌面点和深度尖刺，估计 Coor1
13. 用筐沿 XY 和底板 z 估计 Coor2
14. 保存感知产物，释放 SAM 3
15. 启动 GraspGenX worker，加载 gen/dis 权重
16. worker 返回 4x4 grasp pose 和 score
17. 转换为 Panda TCP 旋转和位置
18. 按 profile 重排高度和 yaw
19. 过滤向下性、工作空间、夹爪宽度和 IK 可达性
20. 按候选顺序接近、下降、闭爪
21. 检查左右指接触
22. 抬升 0.22 m，复查接触
23. 在抬升高度做 2 cm 动态检查
24. 转移到筐上方
25. 正常下放或高窄物直接释放
26. 张开夹爪，等待 1.8 s
27. MuJoCo 用真实接触和重力决定最终姿态
28. 检查筐内 XY、筐底接触和速度
29. 写 result.json 和 stage images
30. success 返回 0，否则返回 2
```
