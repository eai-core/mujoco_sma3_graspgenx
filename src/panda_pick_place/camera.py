"""RGB-D acquisition and exact simulator eye-to-hand camera calibration.

Pixel coordinates are ``(u, v)`` at pixel centers. Camera coordinates follow
OpenCV: x right, y down, z forward. Returned 3-D coordinates are in the Panda
``link0`` frame, in meters. MuJoCo's metric depth is axial z, not ray length.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RGBDFrame:
    """同一时刻采集的 RGB 图像与轴向深度图。"""

    # HxWx3 uint8 RGB 彩色图，颜色顺序为红、绿、蓝。
    rgb: np.ndarray
    # HxW 浮点深度图，单位米，表示沿相机光轴的轴向深度。
    depth: np.ndarray


@dataclass(frozen=True)
class CameraCalibration:
    """相机内参以及“机器人基座到相机”的完整外参。"""

    # 输出图像宽度和高度，单位为像素。
    width: int
    height: int
    # 3x3 相机内参：fx/fy 与主点 cx/cy。
    K: np.ndarray
    # 4x4 齐次外参，满足 p_base = T_base_camera @ p_camera。
    T_base_camera: np.ndarray
    # 场景中的相机和机器人基座 body 名称。
    camera_name: str = "eye_to_hand"
    base_body: str = "link0"

    @classmethod
    def from_mujoco(
        cls,
        model: Any,
        data: Any,
        width: int,
        height: int,
        camera_name: str = "eye_to_hand",
        base_body: str = "link0",
    ) -> "CameraCalibration":
        """Read ideal intrinsics/extrinsics after ``mj_forward``.

        This is ground-truth *camera* calibration supplied by the simulator,
        not a noisy image-based calibration or an object pose lookup.
        The scene uses a perspective camera specified by vertical ``fovy``.
        """
        # 延迟导入，使纯几何测试不必初始化 MuJoCo。
        import mujoco

        # 像素尺寸必须能定义有效针孔成像平面。
        if width <= 0 or height <= 0:
            raise ValueError("Camera image dimensions must be positive")
        # 名称转整数 id，后续索引 MuJoCo 数组时更稳定。
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body)
        # 相机或基座缺失时禁止回退到错误的单位变换。
        if camera_id < 0 or base_id < 0:
            raise ValueError(f"Missing camera {camera_name!r} or base body {base_body!r}")
        # 当前反投影公式只适用于透视针孔模型。
        if hasattr(model, "cam_orthographic") and model.cam_orthographic[camera_id]:
            raise ValueError("This calibration requires a perspective camera")
        # 本项目统一从 fovy 生成内参，不支持物理传感器尺寸覆盖。
        if np.any(model.cam_sensorsize[camera_id] > 0):
            raise ValueError("Use the scene's fovy camera; physical sensor intrinsics are unsupported")
        # 场景按垂直视场角 fovy 定义相机，方形像素下 fx=fy。
        focal = 0.5 * height / np.tan(np.deg2rad(float(model.cam_fovy[camera_id])) / 2)
        # 主点使用 width-1/height-1 的半像素中心约定。
        K = np.array([[focal, 0, (width - 1) / 2],
                      [0, focal, (height - 1) / 2], [0, 0, 1]], dtype=float)
        # MuJoCo 相机局部轴为 +x 右、+y 上、视线 -z；
        # 右乘翻转 y/z 后转换为 OpenCV 的右/下/前坐标系。
        R_world_camera = data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
        # 基座旋转把世界方向转回 link0 坐标。
        R_world_base = data.xmat[base_id].reshape(3, 3)
        # 初始化 4x4 齐次矩阵。
        T = np.eye(4)
        # 旋转部分：base 到 world 的转置左乘 world 到 camera 的旋转。
        T[:3, :3] = R_world_base.T @ R_world_camera
        # 平移部分：相机与基座原点差再旋转到 link0。
        T[:3, 3] = R_world_base.T @ (data.cam_xpos[camera_id] - data.xpos[base_id])
        # 所有变换都由当前 MuJoCo 场景精确计算。
        return cls(width, height, K, T, camera_name, base_body)

    def backproject(self, pixels_uv: np.ndarray, depth: np.ndarray | float) -> np.ndarray:
        """Convert pixel centers and their metric z-depth to base-frame points."""
        # 转为浮点，允许 0.5 像素中心等亚像素坐标。
        uv = np.asarray(pixels_uv, dtype=float)
        # 最后一维必须是 (u, v)，前导维度可批量广播。
        if uv.shape[-1:] != (2,):
            raise ValueError("pixels_uv must have shape (..., 2)")
        # 深度可以是标量，也可以逐像素提供。
        z = np.broadcast_to(np.asarray(depth, dtype=float), uv.shape[:-1])
        # 非有限像素和零/负深度没有几何意义。
        if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(z) & (z > 0)):
            raise ValueError("Pixels must be finite and depth must be finite and positive")
        # 使用轴向深度 z 反投影，而不是斜向射线长度。
        # x_cam=(u-cx)z/fx，y_cam=(v-cy)z/fy，z_cam=depth。
        camera_points = np.stack(((uv[..., 0] - self.K[0, 2]) * z / self.K[0, 0],
                                  (uv[..., 1] - self.K[1, 2]) * z / self.K[1, 1], z), axis=-1)
        # 对相机点应用 R_base_camera 和 t_base_camera。
        return camera_points @ self.T_base_camera[:3, :3].T + self.T_base_camera[:3, 3]

    def project(self, points_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return projected ``(u, v)`` and camera-axis depth, including off-image pixels."""
        # 接受单点或批量点云，但最后一维必须为三维。
        points = np.asarray(points_base, dtype=float)
        if points.shape[-1:] != (3,) or not np.all(np.isfinite(points)):
            raise ValueError("points_base must contain finite 3-D points")
        # 先平移到相机原点，再乘以旋转矩阵的转置得到相机坐标。
        camera_points = (points - self.T_base_camera[:3, 3]) @ self.T_base_camera[:3, :3]
        # 只有相机前方 z>0 的点才能做透视除法。
        z = camera_points[..., 2]
        if np.any(z <= 0):
            raise ValueError("Cannot project points behind the camera")
        # 应用针孔投影得到像素坐标。
        uv = np.stack((camera_points[..., 0] / z * self.K[0, 0] + self.K[0, 2],
                       camera_points[..., 1] / z * self.K[1, 1] + self.K[1, 2]), axis=-1)
        # 同时返回像素和轴向深度，便于反投影往返验证。
        return uv, z

    def alignment_report(self) -> dict[str, float]:
        """Check rotation and viewing direction relative to the robot base/table."""
        # 取外参旋转，检查它是否仍是合法 SO(3) 矩阵。
        rotation = self.T_base_camera[:3, :3]
        # 理想工作台法向为世界坐标 -Z。
        downward = np.array([0., 0., -1.])
        # 点积反余弦得到第三个相机轴与垂直方向的夹角。
        angle = np.degrees(np.arccos(np.clip(rotation[:, 2] @ downward, -1., 1.)))
        return {"rotation_orthogonality_error": float(np.linalg.norm(rotation.T @ rotation - np.eye(3))),
                "rotation_determinant": float(np.linalg.det(rotation)),
                "angle_from_table_normal_degrees": float(angle)}

    def as_dict(self) -> dict[str, Any]:
        # 数组转列表后可直接写入 calibration.json。
        return {"width": self.width, "height": self.height, "K": self.K.tolist(),
                "T_base_camera": self.T_base_camera.tolist(), "camera_name": self.camera_name,
                "base_body": self.base_body, "camera_convention": "OpenCV x-right y-down z-forward",
                "depth_convention": "metric axial z", "units": "meters",
                "calibration_source": "exact MuJoCo camera and robot base transforms",
                "alignment": self.alignment_report()}

    def save(self, path: str | Path) -> None:
        # 路径父目录不存在时自动创建。
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        # 使用 UTF-8 和末尾换行，便于跨平台审阅。
        output.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")


class RGBDCamera:
    """A context-managed offscreen renderer for the fixed overhead camera."""

    def __init__(self, model: Any, data: Any, width: int = 640, height: int = 480,
                 camera_name: str = "eye_to_hand", base_body: str = "link0") -> None:
        import mujoco

        # 不复制仿真状态，保证每次 capture 使用最新 qpos。
        self.model, self.data = model, data
        self.camera_name = camera_name
        # 前向计算相机和 body 世界位姿。
        mujoco.mj_forward(model, data)
        # 初始化时固定本任务的分辨率和内外参。
        self.calibration = CameraCalibration.from_mujoco(model, data, width, height, camera_name, base_body)
        # 离屏 Renderer 负责 RGB 与深度帧。
        self.renderer = mujoco.Renderer(model, height=height, width=width)

    def capture(self) -> RGBDFrame:
        """渲染彩色帧和同视角深度帧，并复制底层缓冲区。"""
        # 将场景更新为当前仿真时刻和指定相机。
        self.renderer.update_scene(self.data, camera=self.camera_name)
        # MuJoCo Renderer 的深度开关是状态式的，确保每次采集后都恢复关闭。
        self.renderer.disable_depth_rendering()
        # 复制内部缓冲，防止下一次 render 覆盖返回的 RGB。
        rgb = self.renderer.render().copy()
        # 切换到深度渲染模式。
        self.renderer.enable_depth_rendering()
        try:
            # 深度缓冲同样复制后返回。
            depth = self.renderer.render().copy()
        finally:
            # finally 确保异常时也恢复渲染状态。
            self.renderer.disable_depth_rendering()
        # RGB 与深度共用同一相机位姿，可直接按像素配准。
        return RGBDFrame(rgb=rgb, depth=depth)

    def close(self) -> None:
        # 显式释放 OpenGL/离屏缓冲。
        self.renderer.close()

    def __enter__(self) -> "RGBDCamera":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
