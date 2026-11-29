"""Real contact regressions, including a changed object/target arrangement."""
from pathlib import Path

import mujoco
import numpy as np
import pytest

from panda_pick_place.cli import _geom_world_extents, evaluate_success
from panda_pick_place.control import PandaController, _in_air_probe, pick_and_place


SCENE = Path(__file__).resolve().parents[1] / "assets/scene.xml"


@pytest.mark.parametrize("cube_xy,basket_xy", [([.45, -.18], [.45, .20]),
                                               ([.42, -.22], [.48, .18]),
                                               ([.18, -.18], [.45, .20]),
                                               ([.18, 0.], [.45, .20]),
                                               ([.18, .12], [.45, .20]),
                                               ([.25, 0.], [.45, .20]),
                                               ([.2043836, .0087016], [.45, .20])])
def test_physical_pick_place(cube_xy, basket_xy):
    # 每个参数组合都从 home keyframe 重置，避免前一个位置影响接触状态。
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    cube_qpos = model.jnt_qposadr[model.joint("cube_joint").id]
    data.qpos[cube_qpos:cube_qpos + 2] = cube_xy
    model.body_pos[model.body("basket").id, :2] = basket_xy
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    controller.hold(.5)
    heights = {}

    def checkpoint(stage):
        heights[stage] = data.body("blue_cube").xpos[2]

    result = pick_and_place(controller, np.array([*cube_xy, .04]),
                            np.array([*basket_xy, .015]), on_stage=checkpoint)
    # 成功必须同时满足双指接触、实际抬升、最终筐内静置和低跟踪误差。
    # 左右指都必须与方块接触。
    assert len(result["grasp_contacts"]) == 2
    # 抬升阶段物体中心必须超过 20 cm。
    assert heights["lift"] > .20
    # 最终物理判据必须为成功。
    assert evaluate_success(model, data)["success"]
    # 所有阶段的 TCP 位置误差应小于 4 mm。
    assert max(item["position_error_m"] for item in result["motions"]) < .004


def test_unreachable_ik_does_not_change_live_state():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    # 不可达 IK 只能在隔离的 ik_data 中失败，真实 qpos/ctrl/time 保持不变。
    qpos = data.qpos.copy()
    # 远在工作空间外的目标必须明确报 IK 失败。
    with pytest.raises(RuntimeError, match="IK failed"):
        controller.solve_ik(np.array([3., 0., .2]))
    # 失败预演不能修改真实 qpos 和时间。
    np.testing.assert_array_equal(data.qpos, qpos)
    assert data.time == 0


def test_intermediate_ik_failure_does_not_start_motion(monkeypatch):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    original = controller.solve_ik
    qpos, ctrl = data.qpos.copy(), data.ctrl.copy()
    calls = 0

    def fail_in_middle(*args, **kwargs):
        nonlocal calls
        calls += 1
        # 预演第三个中间点时注入错误，验证真实物理一步也不会推进。
        if calls == 3:
            raise RuntimeError("IK failed at intermediate pose")
        return original(*args, **kwargs)

    monkeypatch.setattr(controller, "solve_ik", fail_in_middle)
    # 中间路点失败也不能让机械臂已经向目标移动。
    with pytest.raises(RuntimeError, match="intermediate pose"):
        controller.move(np.array([.45, -.18, .28]), 2., "approach")
    # qpos、ctrl 和 time 都必须保持调用前状态。
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.ctrl, ctrl)
    assert data.time == 0


def test_in_air_check_keeps_the_lifted_object_above_the_grasp():
    lifted_tcp = np.array([.49, .16, .334])
    basket = np.array([.67, .31, .015])
    probe = _in_air_probe(lifted_tcp, basket)
    # 空中检查必须从抬升后的 TCP 起算，不能降回原抓取高度。
    # z 必须上升 2 cm。
    assert probe[2] > lifted_tcp[2]
    np.testing.assert_allclose(probe[2], .354)
    # XY 只向筐方向移动 2 cm。
    np.testing.assert_allclose(np.linalg.norm(probe[:2] - lifted_tcp[:2]), .02)


def test_compound_success_uses_exact_primitive_bounds():
    scene = Path(__file__).resolve().parents[1] / "assets/irregular_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    # 竖直圆柱的精确世界半范围应为 (半径, 半径, 半高)。
    body_extent = _geom_world_extents(model, data, model.geom("bottle_body").id)
    # 圆柱半径 2.5 cm、半高 4.1 cm，竖立时 AABB 必须精确。
    np.testing.assert_allclose(body_extent, [.025, .025, .041], atol=1e-7)

    joint = model.joint("bottle_joint").id
    address = int(model.jnt_qposadr[joint])
    data.qpos[address:address + 7] = [.67, .31, .01, 1., 0., 0., 0.]
    data.qvel[model.jnt_dofadr[joint]:model.jnt_dofadr[joint] + 6] = 0.
    mujoco.mj_forward(model, data)
    # 把瓶底放到筐底平面，组合物体判定必须报告成功。
    result = evaluate_success(model, data, "bottle")
    # 瓶底贴筐底、在筐内且速度为零时应判定成功。
    assert result["success"]
    # XY 完整位于筐内壁之间。
    assert result["inside_basket_xy"]
    # 瓶底与筐底距离在容差内。
    assert result["resting_on_floor"]
    np.testing.assert_allclose(result["object_bottom_z"], .015, atol=1e-7)
