"""Application orchestration and reproducible run artifacts.

本模块按“参数校验 -> RGB-D/SAM 3 -> 点云与抓取 -> MuJoCo 执行 ->
物理成功判定 -> 产物落盘”的顺序组织一次完整抓放任务。
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

from .objects import OBJECTS, infer_object_from_prompt, object_profile


ROOT = Path(__file__).resolve().parents[2]


def resolve_checkpoint(checkpoint: Path | None) -> Path | None:
    """Prefer downloaded native weights; accept the mirror directory directly."""
    # 显式文件路径直接返回；显式目录或默认目录会依次寻找 .pt/.safetensors。
    # 没有覆盖参数时，先查 checkpoints/，再查其 sam3-mirror 子目录。
    directories = [checkpoint.expanduser()] if checkpoint is not None else [
        ROOT / "checkpoints", ROOT / "checkpoints/sam3-mirror"]
    # 用户明确传入文件时无需做目录搜索。
    if checkpoint is not None and not directories[0].is_dir():
        return directories[0]
    # 按优先级检查两种官方兼容权重格式。
    for directory in directories:
        for filename in ("sam3.pt", "sam3.safetensors"):
            # 只有存在的普通文件才会成为实际 checkpoint。
            path = directory / filename
            if path.is_file():
                return path
    # 显式目录存在但没有权重时报告具体目录。
    if checkpoint is not None:
        raise FileNotFoundError(f"No sam3.pt or sam3.safetensors in {checkpoint}")
    return None


def parser() -> argparse.ArgumentParser:
    """构造命令行参数；默认值保持为可运行的完整 SAM 3 + GraspGenX 流程。"""
    p = argparse.ArgumentParser(description="Panda: SAM 3 text-prompted RGB-D pick and place")
    p.add_argument("--scene", type=Path,
                   help="MuJoCo scene override; defaults to the scene for --object")
    p.add_argument("--object", choices=sorted(OBJECTS),
                   help="Optional evaluation profile; inferred from --prompt when omitted")
    p.add_argument("--isolate-task", action="store_true",
                   help="Diagnostic option: move all non-target objects away; default keeps the combined scene")
    p.add_argument("--backend", choices=["sam", "color"], default="sam",
                   help="sam uses SAM 3 text prompts; color is an explicit diagnostic baseline")
    p.add_argument("--prompt", help="SAM 3 text description of the object to pick, e.g. 'blue cube'")
    p.add_argument("--basket-prompt", default="basket", help="SAM 3 destination description (default: basket)")
    p.add_argument("--sam-threshold", type=float, default=0.05,
                   help="SAM 3 confidence threshold, strictly between 0 and 1")
    p.add_argument("--checkpoint", type=Path, help="Local native SAM 3 file or directory; automatically checks checkpoints/ and checkpoints/sam3-mirror/")
    p.add_argument("--device", default="cuda", help="SAM 3 CUDA device: cuda (default), cuda:0, cuda:1, ...")
    p.add_argument("--viewer", action="store_true", help="Show an interactive MuJoCo viewer")
    p.add_argument("--realtime", action="store_true", help="Pace physics to wall time")
    p.add_argument("--keep-open", action="store_true", help="Keep viewer open after completion")
    p.add_argument("--gl", choices=["egl", "glfw", "osmesa"], help="Offscreen rendering backend")
    p.add_argument("--perception-only", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/latest")
    p.add_argument("--record", action="store_true", help="Write overview.mp4 at 20 fps")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--grasp-backend", choices=["graspgenx", "heuristic", "classic"],
                   default="graspgenx",
                   help="Use GraspGenX by default; heuristic is diagnostic; classic is the old cube path")
    p.add_argument("--graspgen-config", type=Path,
                   default=ROOT / "checkpoints/graspgenx/release",
                   help="Checkpoint root; defaults to the bundled project weights")
    p.add_argument("--graspgen-python",
                   help="Python executable from the 'graspgenx' conda environment")
    p.add_argument("--graspgen-repo", type=Path, default=ROOT.parent / "GraspGenX")
    p.add_argument("--graspgen-planner", choices=["graspmoe", "diffusion"],
                   default="graspmoe")
    p.add_argument("--grasp-candidates", type=int, default=100,
                   help="Diffusion candidates requested from GraspGenX")
    p.add_argument("--grasp-threshold", type=float, default=0.0,
                   help="Minimum GraspGenX discriminator confidence")
    p.add_argument("--grasp-attempts", type=int, default=8)
    return p


def main(argv: list[str] | None = None) -> int:
    # argparse 负责类型转换、选项互斥之外的语法级校验。
    args = parser().parse_args(argv)
    # 正常使用只需传 --prompt；这里根据提示词补全场景和评估 body。
    if args.backend == "sam" and (args.prompt is None or not args.prompt.strip()):
        # 用户只给 --object 时补默认提示词；两者都缺时才报错。
        if args.object is None:
            parser().error("--backend sam uses SAM 3 and requires --prompt")
        # 从对象配置中取默认 SAM 文本。
        args.prompt = object_profile(args.object).prompt
    # 颜色诊断后端只处理内置方块。
    if args.object is None and args.backend == "color":
        args.object = "blue_cube"
    # SAM 模式未指定评估对象时，从提示词关键词推断 MuJoCo body。
    if args.object is None:
        inferred = infer_object_from_prompt(args.prompt)
        if inferred is None:
            parser().error(
                "Cannot infer the evaluation target from --prompt; pass --object "
                f"with one of: {', '.join(sorted(OBJECTS))}")
        # 推断结果只在内部用于选择场景和成功判定，不传给感知模型。
        args.object = inferred
    # 读取冻结配置，得到 body、场景、抓取先验和释放模式。
    target_profile = object_profile(args.object)
    # 显式 --scene 优先，否则使用该对象的默认组合场景。
    args.scene = (args.scene or target_profile.scene).expanduser()
    # 空 basket prompt 会让 SAM 查询失去意义，因此提前拒绝。
    if not args.basket_prompt.strip():
        parser().error("--basket-prompt must not be empty")
    # SAM 门限严格开区间，0 会接收噪声，1 会拒绝全部候选。
    if not 0 < args.sam_threshold < 1:
        parser().error("--sam-threshold must be strictly between 0 and 1")
    # 无窗口时首选 EGL；GUI 模式必须使用 GLFW。
    os.environ["MUJOCO_GL"] = args.gl or ("glfw" if args.viewer else "egl")
    # 只有打开 viewer 时 keep-open 才有意义。
    if args.keep_open and not args.viewer:
        parser().error("--keep-open requires --viewer")
    # 过小图像无法容纳分割 mask，也无法稳定反投影。
    if args.width < 64 or args.height < 64:
        parser().error("Image dimensions must be at least 64")
    # 颜色规则只针对蓝块/橙筐，不能伪装成通用感知。
    if args.backend == "color" and args.object != "blue_cube":
        parser().error("--backend color only supports the blue_cube diagnostic baseline")
    # classic 控制路径只处理现有方块几何。
    if args.grasp_backend == "classic" and args.object != "blue_cube":
        parser().error("--grasp-backend classic only supports --object blue_cube")
    # GraspGenX 至少需要少量候选才能做重试。
    if args.grasp_candidates < 8:
        parser().error("--grasp-candidates must be at least 8")
    # 执行尝试次数必须至少为 1。
    if args.grasp_attempts < 1:
        parser().error("--grasp-attempts must be positive")
    # 判别器阈值允许轻微负值，但不能低于 -0.5。
    if not -.5 < args.grasp_threshold < 1:
        parser().error("--grasp-threshold must be in (-0.5, 1)")
    args.output.mkdir(parents=True, exist_ok=True)
    # 元数据记录本次任务实际使用的模型、提示词和组合/隔离模式。
    request_metadata = {
        "backend": args.backend,
        "model": "sam3" if args.backend == "sam" else "color",
        "object": args.object,
        "target_body": target_profile.body,
        "task_mode": "isolated" if args.isolate_task else "combined",
        "grasp_backend": args.grasp_backend,
        "prompts": {"cube": args.prompt.strip(), "basket": args.basket_prompt.strip()}
        if args.backend == "sam" else None,
    }
    # 先写 running 状态，失败或被中断时不会残留上一次的 success=true。
    (args.output / "result.json").write_text(
        json.dumps({"success": False, "status": "running", **request_metadata}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    try:
        # 正常完成时由 run() 写最终 result.json 并返回 0/2。
        return run(args)
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        # 捕获可预期运行错误，保留 request_metadata 并写 failed 状态。
        message = {"success": False, "status": "failed", "error": str(exc), **request_metadata}
        (args.output / "result.json").write_text(json.dumps(message, indent=2), encoding="utf-8")
        print(f"ERROR: {exc}", flush=True)
        return 1


def run(args: argparse.Namespace) -> int:
    """执行一次完整任务，并把每个阶段的输入、坐标和评估写入输出目录。"""
    # 依赖重型库延迟导入，保证 --help 和参数错误无需加载 CUDA 模型。
    import cv2
    import mujoco
    import numpy as np
    from .camera import RGBDCamera
    from .control import PandaController, execute_grasp_and_place, pick_and_place
    from .grasping import (
        GraspGenXGenerator,
        filter_reachable_candidates,
        heuristic_top_grasps,
        refine_candidate_depths,
    )
    from .vision import build_segmenter, locate_grasp_targets, locate_targets

    # 直接调用 run(args) 时也补全对象推断，保证与 main() 行为一致。
    if args.object is None:
        if args.backend == "color":
            args.object = "blue_cube"
        else:
            args.object = infer_object_from_prompt(args.prompt)
            if args.object is None:
                raise ValueError("Cannot infer evaluation object from --prompt")
    # 未指定场景时按对象选择原方块场景或五物体组合场景。
    if args.scene is None:
        args.scene = ROOT / ("assets/scene.xml" if args.object == "blue_cube"
                             else "assets/irregular_scene.xml")
    # 场景文件缺失时提供修复建议。
    if not args.scene.is_file():
        raise FileNotFoundError(f"Scene missing: {args.scene}. Run python scripts/download_assets.py")
    # 读取目标 body 与物体级抓取/释放配置。
    target_profile = object_profile(args.object)
    # 在创建 GUI 前检查权重和 SAM 依赖，避免窗口打开后才暴露环境错误。
    # 颜色后端不使用 SAM 权重；SAM 后端必须提前定位 checkpoint。
    checkpoint = resolve_checkpoint(args.checkpoint) if args.backend == "sam" else None
    # SAMSegmenter 初始化会验证 Python、CUDA、权重格式和模型 API。
    segmenter = build_segmenter(backend=args.backend, checkpoint=checkpoint,
                                device=args.device, prompt=args.prompt,
                                basket_prompt=args.basket_prompt, confidence_threshold=args.sam_threshold)
    # 记录实际模型设备，而不是只记录用户输入字符串。
    actual_device = str(segmenter.device) if args.backend == "sam" else "cpu"
    # 这些元数据会同时写入 targets.json 和最终 result.json。
    perception_metadata = {"model": "sam3" if args.backend == "sam" else "color",
                           "prompts": dict(segmenter.text_prompts) if args.backend == "sam" else None,
                           "checkpoint": str(checkpoint.resolve()) if checkpoint is not None else None,
                           "model_inputs": ["rgb_image", "text"] if args.backend == "sam" else ["rgb_image"]}
    # 从 XML 读取 MuJoCo 模型，并创建独立仿真状态。
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    # 有 home keyframe 时恢复机器人、物体和夹爪约定初态。
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    if args.object != "blue_cube" and args.isolate_task:
        # 诊断模式把其他物体移出桌面；默认 combined 模式保留组合场景。
        for index, profile in enumerate(OBJECTS.values()):
            if profile.body == target_profile.body or profile.body == "blue_cube":
                continue
            joint = model.joint(f"{profile.body}_joint").id
            address = int(model.jnt_qposadr[joint])
            data.qpos[address:address + 7] = [
                -2.0 - .25 * index, -1.5, .20, 1., 0., 0., 0.]
            dof = int(model.jnt_dofadr[joint])
            data.qvel[dof:dof + 6] = 0.0
    # 写入自由物体位移后，再统一计算 body/geom/site 世界位姿。
    mujoco.mj_forward(model, data)
    # 提高离屏缓冲上限以容纳用户请求分辨率。
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    # 提前验证评估 body 确实存在于场景中。
    if model.body(target_profile.body).id < 0:
        raise ValueError(f"Scene {args.scene} has no target body {target_profile.body!r}")
    output = args.output

    def write_json(name: str, value: dict) -> None:
        # 统一 UTF-8、缩进和中文保留策略。
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

    def write_rgb(name: str, rgb: np.ndarray) -> None:
        # OpenCV 写盘使用 BGR 顺序，因此从项目内部 RGB 转置。
        if not cv2.imwrite(str(output / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Failed to write {output / name}")

    # ExitStack 统一释放 viewer、相机、渲染器和录像文件，异常路径也一样。
    with ExitStack() as stack:
        viewer = None
        if args.viewer:
            import mujoco.viewer
            # passive viewer 由 on_step 主动 sync，避免阻塞物理线程。
            viewer = stack.enter_context(mujoco.viewer.launch_passive(model, data))
            # 设置统一的观察角度，便于比较不同物体阶段截图。
            viewer.cam.lookat[:] = [.35, 0, .15]
            viewer.cam.distance = 1.65
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -35
        camera = RGBDCamera(model, data, width=args.width, height=args.height)
        # 回调注册后，任何退出路径都会关闭相机。
        stack.callback(camera.close)
        # overview 相机固定 640x480，用于阶段图和可选录像。
        overview = stack.enter_context(mujoco.Renderer(model, height=480, width=640))
        video = None
        if args.record:
            # mp4v 在本机 OpenCV/FFmpeg 环境中兼容性稳定。
            video = cv2.VideoWriter(str(output / "overview.mp4"),
                                    cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
            if not video.isOpened():
                raise RuntimeError("OpenCV cannot open the mp4v video writer")
            stack.callback(video.release)
        # viewer 同步、录像帧率和实时节流都由同一物理步回调驱动。
        next_frame = 0.0
        next_sync = 0.0
        wall_origin, sim_origin = time.monotonic(), data.time

        def render_overview() -> np.ndarray:
            # 每帧读取当前 data，而不是复用任务开始时的场景。
            overview.update_scene(data, camera="overview")
            return overview.render().copy()

        def on_step() -> None:
            nonlocal next_frame, next_sync
            # GUI 最多 30 Hz 同步；物理步频率通常远高于显示刷新率。
            if viewer is not None and data.time >= next_sync:
                if not viewer.is_running():
                    raise RuntimeError("Viewer closed before task completed")
                viewer.sync()
                next_sync = data.time + 1 / 30
            # 录像固定按仿真时间每 0.05 秒写一帧，即 20 fps。
            if video is not None and data.time >= next_frame:
                video.write(cv2.cvtColor(render_overview(), cv2.COLOR_RGB2BGR))
                next_frame += .05
            # 实时模式只睡到理论墙钟时刻，且每次最多睡 20 ms。
            if args.realtime:
                remaining = wall_origin + (data.time - sim_origin) - time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, .02))

        controller = PandaController(model, data, on_step=on_step)
        controller.hold(.5)
        # 采集固定 overhead 视角的 RGB 与轴向深度，并保存无噪声标定。
        # 采集第一帧并保存标定，后续所有检测点均以这一相机模型反投影。
        frame = camera.capture()
        calibration = camera.calibration
        calibration.save(output / "calibration.json")
        write_rgb("rgb.png", frame.rgb)
        write_rgb("overview_initial.png", render_overview())
        np.save(output / "depth_m.npy", frame.depth)
        print(f"Perception backend: {args.backend}; computing masks and RGB-D coordinates...", flush=True)
        # 通用抓取需要完整可见表面点云；经典方块路径只定位顶面中心。
        if args.backend == "sam" and args.grasp_backend != "classic":
            targets = locate_grasp_targets(frame, calibration, segmenter)
        else:
            targets = locate_targets(frame, calibration, segmenter)
        # Coor1 是抓取物体中心，Coor2 是筐内底面中心，二者都在 link0 坐标系。
        coor1, coor2 = targets.coor1, targets.coor2
        # 叠加内容只用于人工检查，不参与抓取计算。
        overlay = frame.rgb.copy()
        # 保存每类 mask 并生成可视化叠加图；原 RGB 保持不变。
        for name, segmentation in targets.segments.items():
            mask = segmentation.mask
            np.save(output / f"mask_{name}.npy", mask)
            tint = np.array([40, 255, 80] if name == "cube" else [255, 40, 180])
            overlay[mask] = (.55 * overlay[mask] + .45 * tint).astype(np.uint8)
        # 将三维坐标重新投影到图像，画出十字标记检查标定。
        for name, point in [("Coor1", coor1), ("Coor2", coor2)]:
            projected, _ = calibration.project(np.asarray(point).reshape(1, 3))
            uv = np.rint(projected[0]).astype(int)
            cv2.drawMarker(overlay, tuple(uv), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(overlay, name, tuple(uv + [10, -10]), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, (255, 255, 255), 1, cv2.LINE_AA)
        write_rgb("segmentation.png", overlay)
        # 通用抓取需要可见表面点云；方块经典路径可以为空。
        if targets.target_points is not None:
            np.save(output / "target_points_base.npy", targets.target_points)
        target_report = {"frame": "link0", "unit": "metre", "backend": args.backend,
                         **perception_metadata,
                         "object": args.object,
                         "Coor1_cloud_centre": coor1.tolist(),
                         "Coor2_basket_floor": coor2.tolist(),
                         "diagnostics": targets.diagnostics,
                         "segmentation": targets.as_dict()["segmentation"]}
        write_json("targets.json", target_report)
        print(f"Coor1 (target cloud centre, base frame): {coor1.round(5)} m", flush=True)
        print(f"Coor2 (basket floor, base frame): {coor2.round(5)} m", flush=True)
        # SAM 和 GraspGenX 共享显存，感知结束后立即释放 SAM 缓存。
        if args.backend == "sam" and hasattr(segmenter, "close"):
            segmenter.close()
        # Ground truth is used only for evaluating the vision result.
        # 仅在感知完成后使用 ground truth 计算误差，不参与坐标生成。
        base_r = data.xmat[model.body("link0").id].reshape(3, 3)
        base_p = data.xpos[model.body("link0").id]
        floor_geom = model.geom("basket_floor").id
        floor_truth = data.geom_xpos[floor_geom] + np.array([0., 0., model.geom_size[floor_geom, 2]])
        target_body = model.body(target_profile.body).id
        target_truth = data.xpos[target_body]
        evaluation = {
            "coor1_cloud_centre_error_m": float(np.linalg.norm(
                coor1 - base_r.T @ (target_truth - base_p))),
            "coor2_error_m": float(np.linalg.norm(coor2 - base_r.T @ (floor_truth - base_p))),
        }
        write_json("perception_evaluation.json", evaluation)
        # 感知模式到此结束，不初始化 GraspGenX 或执行机械臂动作。
        if args.perception_only:
            write_json("result.json", {"success": True, "perception_only": True,
                                      "backend": args.backend, "device": actual_device,
                                      **perception_metadata, "evaluation": evaluation})
            return 0
        # SAM inference is outside simulated time; reset real-time pacing origin.
        wall_origin, sim_origin = time.monotonic(), data.time

        def on_stage(name: str) -> None:
            # 控制器每进入一个阶段，就保存当前 overview 图片。
            write_rgb(f"overview_{name}.png", render_overview())

        if args.grasp_backend == "classic":
            cube_geom = model.geom("blue_cube_geom").id
            motions = pick_and_place(
                controller, coor1, coor2,
                cube_size=float(model.geom_size[cube_geom, 0] * 2),
                on_stage=on_stage)
        else:
            if targets.target_points is None:
                raise RuntimeError("Generic grasp requires the target point cloud")
            if args.grasp_backend == "heuristic":
                # 诊断后端只根据点云生成简单俯视抓取。
                candidates = heuristic_top_grasps(targets.target_points)
            else:
                # 默认后端启动独立 worker，输入只有点云和 Panda 夹爪参数。
                with GraspGenXGenerator(
                        checkpoint_root=args.graspgen_config,
                        python=args.graspgen_python,
                        repo=args.graspgen_repo,
                        planner=args.graspgen_planner,
                        num_grasps=args.grasp_candidates) as generator:
                    candidates = generator.generate(targets.target_points)
            # 按物体高度、闭合 yaw 和局部横截面宽度重排候选。
            candidates = refine_candidate_depths(
                candidates, targets.target_points,
                preferred_fraction=target_profile.grasp_fraction,
                preferred_yaw=target_profile.grasp_yaw)
            # 在推进物理前剔除不可达、过于水平或张开过大的候选。
            reachable = filter_reachable_candidates(
                controller, candidates, score_threshold=args.grasp_threshold,
                max_candidates=args.grasp_attempts,
                object_points=targets.target_points)
            write_json("grasps.json", {
                "frame": "link0", "provider": args.grasp_backend,
                "total_candidates": len(candidates),
                "reachable_candidates": [candidate.as_dict() for candidate in reachable],
            })
            if not reachable:
                raise RuntimeError(
                    f"None of {len(candidates)} grasp candidates is reachable with a "
                    "downward approach")
            # 执行时允许按候选顺序重试，并记录每次接触失败原因。
            motions = execute_grasp_and_place(
                controller, target_profile.body, reachable, coor2,
                targets.target_points, max_attempts=args.grasp_attempts,
                on_stage=on_stage,
                release_at_clearance=target_profile.release_at_clearance)
        # 最终成功必须由仿真接触、包围盒、底面高度和速度共同判定。
        result = evaluate_success(model, data, target_profile.body)
        # 把控制轨迹、感知误差和模型元数据合并到最终结果。
        result.update({"backend": args.backend, "device": actual_device,
                       "object": args.object, "grasp_backend": args.grasp_backend,
                       **perception_metadata, "perception": evaluation,
                       "control": motions})
        write_json("result.json", result)
        # 最终截图在物理静置完成后采集。
        write_rgb("rgb_final.png", camera.capture().rgb)
        final_center = result.get("object_center_world", result.get("cube_center_world"))
        print(f"Success: {result['success']}; final object center={final_center}", flush=True)
        print(f"Artifacts: {output.resolve()}", flush=True)
        if viewer is not None and args.keep_open:
            # keep-open 只维持显示循环，不再推进 task 状态机。
            while viewer.is_running():
                viewer.sync()
                time.sleep(1 / 30)
        return 0 if result["success"] else 2


def evaluate_success(model, data, target_body: str = "blue_cube") -> dict:
    """Require the entire resting object to lie inside the basket interior."""
    import numpy as np
    # 非方块对象按多个碰撞几何合并后的世界包围盒判定。
    if target_body != "blue_cube":
        return _evaluate_compound_success(model, data, target_body)
    # 方块保留原项目的精确轴向包围盒判定。
    cube = model.geom("blue_cube_geom").id
    floor = model.geom("basket_floor").id
    # 方块中心和世界旋转决定它的轴对齐包围盒。
    position = data.geom_xpos[cube]
    rotation = data.geom_xmat[cube].reshape(3, 3)
    extents = np.abs(rotation) @ model.geom_size[cube]
    # 筐底几何中心加上半厚度得到真正可接触的上表面高度。
    floor_top = data.geom_xpos[floor, 2] + model.geom_size[floor, 2]
    bounds = []
    # 从四面筐壁的内表面得到可放置 XY 区间。
    for axis, label in enumerate(["x", "y"]):
        low_wall = model.geom(f"basket_wall_{label}_neg").id
        high_wall = model.geom(f"basket_wall_{label}_pos").id
        bounds.append([data.geom_xpos[low_wall, axis] + model.geom_size[low_wall, axis],
                       data.geom_xpos[high_wall, axis] - model.geom_size[high_wall, axis]])
    bounds = np.asarray(bounds)
    # 方块 X/Y 完整位于筐内才算 inside_xy。
    inside_xy = bool(np.all(position[:2] - extents[:2] > bounds[:, 0]) and
                     np.all(position[:2] + extents[:2] < bounds[:, 1]))
    # 方块最低面与筐底上表面相差小于 6 mm 视为静置。
    bottom = float(position[2] - extents[2])
    resting = bool(abs(bottom - floor_top) < .006)
    joint = model.joint("cube_joint").id
    dof = model.jnt_dofadr[joint]
    # 只取三轴线速度为稳定判据；真正释放后速度应接近 0。
    speed = float(np.linalg.norm(data.qvel[dof:dof + 3]))
    return {"success": inside_xy and resting and speed < .03,
            "cube_center_world": position.tolist(), "inside_basket_xy": inside_xy,
            "cube_bottom_z": bottom, "basket_floor_z": float(floor_top),
            "resting_on_floor": resting, "cube_speed_m_s": speed,
            "simulation_time_s": float(data.time)}


def _geom_world_extents(model, data, geom_id: int) -> np.ndarray:
    """Axis-aligned world half-extents of a primitive geom."""
    import mujoco
    import numpy as np

    size = model.geom_size[geom_id].copy()
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    # 转成 Python int 再比较，避免 numpy 整数对 MuJoCo 枚举成员测试失败。
    geom_type = int(model.geom_type[geom_id])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return np.full(3, size[0])
    if geom_type in (int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                     int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        # 圆柱/胶囊的世界轴投影长度等于半径横向投影加半长轴向投影。
        axis = rotation[:, 2]
        return (size[0] * np.sqrt(np.clip(1.0 - axis**2, 0.0, 1.0)) +
                size[1] * np.abs(axis))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        # 椭球支持函数：各局部半轴在目标世界轴上的平方和开根号。
        return np.sqrt(np.sum((rotation * size[None, :])**2, axis=1))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return np.abs(rotation) @ size
    return np.abs(rotation) @ size


def _evaluate_compound_success(model, data, target_body: str) -> dict:
    """Evaluate a free compound object without assuming a cube geometry."""
    import mujoco
    import numpy as np

    # MuJoCo 将同一 body 的 geom 连续存放，可用起止索引遍历。
    body = model.body(target_body).id
    start = int(model.body_geomadr[body])
    stop = start + int(model.body_geomnum[body])
    if stop <= start:
        raise ValueError(f"Target body {target_body!r} has no collision geometry")
    # 筐底上表面是所有复合物体共同使用的支撑高度。
    floor = model.geom("basket_floor").id
    floor_top = data.geom_xpos[floor, 2] + model.geom_size[floor, 2]
    bounds = []
    # 计算筐内 X/Y 边界。
    for axis, label in enumerate(["x", "y"]):
        low_wall = model.geom(f"basket_wall_{label}_neg").id
        high_wall = model.geom(f"basket_wall_{label}_pos").id
        bounds.append([data.geom_xpos[low_wall, axis] + model.geom_size[low_wall, axis],
                       data.geom_xpos[high_wall, axis] - model.geom_size[high_wall, axis]])
    bounds = np.asarray(bounds)

    # 组合物体可能有多个碰撞几何；合并所有局部 AABB 后再判断筐内静置。
    lows, highs = [], []
    # 每个 primitive geom 生成世界 AABB，再取并集得到整体包围盒。
    for geom_id in range(start, stop):
        centre = data.geom_xpos[geom_id]
        half = _geom_world_extents(model, data, geom_id)
        lows.append(centre - half)
        highs.append(centre + half)
    lows, highs = np.asarray(lows), np.asarray(highs)
    object_low = np.min(lows, axis=0)
    object_high = np.max(highs, axis=0)
    # 2 mm 边界容差只吸收浮点和接触求解误差，不允许明显越出筐外。
    boundary_tolerance = .002
    inside_xy = bool(np.all(object_low[:2] > bounds[:, 0] - boundary_tolerance) and
                     np.all(object_high[:2] < bounds[:, 1] + boundary_tolerance))
    bottom = float(object_low[2])
    resting = bool(abs(bottom - floor_top) < .012)
    # 复合物体通常都有同名 free joint，用其线速度判断是否仍运动。
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                             target_body + "_joint")
    speed = float("inf")
    if joint >= 0:
        dof = model.jnt_dofadr[joint]
        speed = float(np.linalg.norm(data.qvel[dof:dof + 3]))
    centre = data.xpos[body]
    return {"success": inside_xy and resting and speed < .05,
            "object_center_world": centre.tolist(),
            "object_bounds_low_world": object_low.tolist(),
            "object_bounds_high_world": object_high.tolist(),
            "inside_basket_xy": inside_xy,
            "object_bottom_z": bottom, "basket_floor_z": float(floor_top),
            "resting_on_floor": resting, "object_speed_m_s": speed,
            "simulation_time_s": float(data.time)}


if __name__ == "__main__":
    raise SystemExit(main())
