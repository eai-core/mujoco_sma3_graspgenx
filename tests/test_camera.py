"""Geometry checks independent of SAM weights and a graphics display."""

import mujoco
import numpy as np
import pytest

from panda_pick_place.camera import CameraCalibration


def test_camera_convention_and_pixel_centers():
    # 90 度视场和 100 像素图像下，像素中心恰好对应标定坐标的整数关系。
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body name="link0" pos="0.1 0.2 0.3"/>
        <camera name="eye_to_hand" pos="0.5 0.2 1.3" fovy="90"/>
        </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    calibration = CameraCalibration.from_mujoco(model, data, 100, 100)
    # 中心像素反投影到相机正下方，对应基座坐标 (0.4, 0, 0)。
    np.testing.assert_allclose(calibration.backproject([49.5, 49.5], 1), [.4, 0, 0], atol=1e-12)
    # 向右下移动 10 像素，对应世界 x 增加、y 减小。
    np.testing.assert_allclose(calibration.backproject([59.5, 59.5], 1), [.6, -.2, 0], atol=1e-12)
    # 相机轴与桌面法向平行，夹角应为 0。
    assert calibration.alignment_report()["angle_from_table_normal_degrees"] == 0


def test_base_rotation_is_applied_and_projection_roundtrips():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body name="link0" quat="0.707106781187 0 0 0.707106781187"/>
        <camera name="eye_to_hand" pos="0.4 0.2 1" fovy="60"/>
        </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    calibration = CameraCalibration.from_mujoco(model, data, 640, 480)
    # 图像中心反投影必须包含 link0 的 90 度旋转。
    # 图像中心反投影必须包含 link0 的 90 度旋转。
    np.testing.assert_allclose(calibration.backproject([319.5, 239.5], 1), [.2, -.4, 0], atol=1e-12)
    uv = np.array([[200., 100.], [319.5, 239.5], [500., 300.]])
    depth = np.array([1.1, .8, 1.3])
    projected, recovered_depth = calibration.project(calibration.backproject(uv, depth))
    # 投影与反投影应精确往返。
    np.testing.assert_allclose(projected, uv, atol=1e-10)
    # 返回的深度应是原轴向深度，不是欧氏距离。
    np.testing.assert_allclose(recovered_depth, depth, atol=1e-10)


def test_invalid_metric_depth_is_rejected():
    calibration = CameraCalibration(100, 100, np.eye(3), np.eye(4))
    for invalid in [0, -1, np.nan, np.inf]:
        # 非有限或非正深度不能产生可执行的三维点。
        with pytest.raises(ValueError):
            calibration.backproject([1, 2], invalid)
