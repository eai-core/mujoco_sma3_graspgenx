"""GraspGenX pose conventions, transport validation, and generic perception."""

from pathlib import Path

import numpy as np
import pytest

from panda_pick_place.camera import CameraCalibration, RGBDFrame
from panda_pick_place.cli import parser
from panda_pick_place.grasping import (
    GRASP_TO_TCP_ROTATION,
    GraspCandidate,
    candidates_from_arrays,
    heuristic_top_grasps,
)
from panda_pick_place.objects import OBJECTS, infer_object_from_prompt
from panda_pick_place.vision import Segmentation, locate_grasp_targets


class StaticSegmenter:
    """测试用分割器：直接返回预设 mask，不加载 SAM。"""
    def __init__(self, segments):
        self.segments = segments

    def segment(self, _rgb):
        return self.segments


def test_graspgenx_to_panda_tcp_frame_convention():
    pose = np.eye(4)
    # 验证 GraspGenX 的 +Z 接近轴和 Panda TCP 的 Y 闭合轴换算。
    pose[:3, :3] = np.diag([1., -1., -1.])
    candidate = GraspCandidate(pose, .9)
    # TCP 旋转必须叠加固定 90 度轴变换。
    np.testing.assert_allclose(candidate.tcp_rotation,
                               pose[:3, :3] @ GRASP_TO_TCP_ROTATION)
    # 原始 pose 的 +Z 是向下接近方向。
    np.testing.assert_allclose(candidate.approach, [0., 0., -1.])
    # TCP 比 pose 原点沿接近轴前伸 10.34 cm。
    np.testing.assert_allclose(candidate.tcp_position, [0., 0., -.1034])


def test_invalid_grasp_pose_is_not_silently_accepted():
    poses = np.stack([np.eye(4), np.eye(4)])
    # 缩放矩阵不是合法旋转，候选解析应跳过它而不是继续执行。
    poses[0, :3, :3] *= 2
    candidates = candidates_from_arrays(poses, np.array([.99, .8]), ["bad", "good"])
    # 只有合法旋转矩阵保留下来。
    assert len(candidates) == 1
    # 保留的是原本第二个合法候选。
    assert candidates[0].source == "good"


def test_heuristic_prefers_narrow_closing_axis():
    x, y = np.meshgrid(np.linspace(-.06, .06, 30), np.linspace(-.015, .015, 10))
    z = np.full(x.size, .03)
    points = np.column_stack([x.ravel(), y.ravel(), z])
    candidate = heuristic_top_grasps(points, yaw_count=8)[0]
    # 窄带沿 y，最优闭合轴应接近世界 Y。
    assert abs(candidate.closing[1]) > .85


def test_generic_locator_returns_segmented_surface_cloud():
    rgb = np.full((120, 160, 3), 90, dtype=np.uint8)
    depth = np.full((120, 160), 1.31)
    target_mask = np.zeros((120, 160), dtype=bool)
    # 合成目标和筐的 mask/深度，验证通用点云路径不依赖物体顶面假设。
    target_mask[45:80, 45:85] = True
    basket_mask = np.zeros_like(target_mask)
    basket_mask[25:56, 95:131] = True
    depth[30:51, 100:126] = 1.335
    calibration = CameraCalibration(
        160, 120,
        np.array([[100., 0, 79.5], [0, 100., 59.5], [0, 0, 1.]]),
        np.array([[1., 0, 0, .4], [0, -1., 0, 0], [0, 0, -1, 1.35],
                  [0, 0, 0, 1.]]))
    segmenter = StaticSegmenter({
        "cube": Segmentation(target_mask, (45, 45, 84, 79), "red pear toy", "sam3"),
        "basket": Segmentation(basket_mask, (95, 25, 130, 55), "basket", "sam3"),
    })
    result = locate_grasp_targets(RGBDFrame(rgb, depth), calibration, segmenter)
    # 点数应接近 mask 像素数，允许表面前景过滤少量损失。
    assert 1300 <= len(result.target_points) <= 35 * 40
    # 点云是 Nx3 结构。
    assert result.target_points.shape[1] == 3
    # 通用定位会过滤桌面支撑面，所有点应在桌面高度以上。
    assert np.all(result.target_points[:, 2] > .004)
    # 该路径不能偷偷使用方块顶面假设。
    assert result.diagnostics["uses_object_top_plane_assumption"] is False


def test_five_irregular_profiles_share_expected_scene():
    keys = {"rock", "gear", "pear", "hammer", "bottle"}
    # 五个 profile 必须全部存在。
    assert keys.issubset(OBJECTS)
    # 它们共享同一组合场景。
    assert all(OBJECTS[key].scene == Path(OBJECTS["rock"].scene) for key in keys)
    # rock 和 pear 的物体级先验用于保证不稳定几何使用正确抓取/释放策略。
    assert OBJECTS["rock"].grasp_yaw == pytest.approx(np.pi / 2)
    # pear 抓取余量小，必须在筐上方主动释放。
    assert OBJECTS["pear"].release_at_clearance
    args = parser().parse_args(["--object", "rock", "--prompt", "green rock",
                                "--grasp-backend", "heuristic"])
    # 显式 object 仍可覆盖自动推断。
    assert args.object == "rock"


def test_irregular_object_supplies_default_prompt(tmp_path, monkeypatch):
    import panda_pick_place.cli as cli

    monkeypatch.setattr(cli, "run", lambda args: 0)
    # 只给 object 时由 profile 自动补默认 prompt。
    assert cli.main(["--object", "bottle", "--output", str(tmp_path)]) == 0


def test_prompt_only_infers_evaluation_object(tmp_path, monkeypatch):
    import panda_pick_place.cli as cli

    # 只提供提示词时，应自动推断评估对象而不要求 --object。
    captured = {}

    def fake_run(args):
        captured["object"] = args.object
        captured["prompt"] = args.prompt
        return 0

    monkeypatch.setattr(cli, "run", fake_run)
    assert cli.main([
        "--prompt", "purple gear",
        "--output", str(tmp_path),
    ]) == 0
    # 主入口把推断结果和原始 prompt 一并传给 run()。
    assert captured == {"object": "gear", "prompt": "purple gear"}
    # 黄色窄颈瓶描述唯一映射到 bottle。
    assert infer_object_from_prompt("yellow small bottle") == "bottle"


def test_prompt_only_uses_inclusive_sam_threshold():
    # 默认门限允许 red toy 这类正确但 SAM 分数较低的候选通过。
    args = parser().parse_args(["--prompt", "red toy"])
    # 默认门限足够低，可接收 red toy 的正确候选。
    assert args.sam_threshold == pytest.approx(.05)
