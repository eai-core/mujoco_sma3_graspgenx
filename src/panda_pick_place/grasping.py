"""GraspGenX transport and grasp-pose conventions.

The large model is intentionally run in the separate ``graspgenx`` conda
environment. SAM 3 requires Python 3.12 while the current GraspGenX checkout
uses Python 3.10, so in-process imports are not portable. The small client in
this module exchanges NumPy arrays via a length-prefixed local worker protocol.

关键坐标约定：GraspGenX 抓取 pose 的 +X 为闭爪方向、+Z 为接近方向；
Panda TCP 的两指沿局部 Y 闭合，因此必须应用固定的 90 度旋转换算。
"""

from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import select
import shutil
import struct
import subprocess
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
# GraspGenX pose 原点到 Panda 指腹/ TCP 的固定前伸距离。
PANDA_GRASP_DEPTH = 0.1034
# 默认使用随项目分发的生成器与判别器权重。
DEFAULT_GRASPGENX_CHECKPOINT = ROOT / "checkpoints/graspgenx/release"

# GraspGenX: +X closes, +Z approaches. The Panda tcp's fingers close along
# local Y, so a +90 degree local-Z rotation maps the two conventions.
GRASP_TO_TCP_ROTATION = np.array([[0., -1., 0.],
                                  [1., 0., 0.],
                                  [0., 0., 1.]])

# Conservative swept-volume conditioning for the MuJoCo Panda hand. The
# released GraspGenX checkpoint uses sweep_volume_v2, so no external URDF or
# gripper-description download is needed.
PANDA_SWEEP_VOLUME = {
    # 完全张开时夹爪扫掠体尺寸和相对 TCP 的偏移。
    "extents_open": [0.080, 0.018, 0.018],
    "offset_open": [0.0, 0.0, 0.1034],
    "extents_mid": [0.040, 0.018, 0.018],
    "offset_mid": [0.0, 0.0, 0.1034],
    "gripper_type": 0,
    "fingertip_depth": PANDA_GRASP_DEPTH,
}


@dataclass(frozen=True)
class GraspCandidate:
    """A 6-DoF parallel-jaw grasp in the Panda link0 frame."""

    # pose_base 的原点位于 GraspGenX 夹爪基座，不是 MuJoCo 的 TCP。
    pose_base: np.ndarray
    score: float
    source: str = "graspgenx"
    gripper_depth: float = PANDA_GRASP_DEPTH

    def __post_init__(self) -> None:
        # 将输入复制为 float64，避免外部数组后续被原地修改。
        pose = np.asarray(self.pose_base, dtype=np.float64)
        # 抓取姿态必须是有限 4x4 齐次矩阵。
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Grasp pose must be a finite 4x4 matrix")
        # 检查旋转部分的行列范数和行列式，拒绝缩放/反射矩阵。
        rotation = pose[:3, :3]
        if np.linalg.norm(rotation.T @ rotation - np.eye(3)) > 1e-3:
            raise ValueError("Grasp rotation is not orthonormal")
        if abs(np.linalg.det(rotation) - 1.0) > 1e-3:
            raise ValueError("Grasp rotation determinant is not +1")
        # frozen dataclass 通过 object.__setattr__ 保存标准化副本。
        object.__setattr__(self, "pose_base", pose.copy())
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "gripper_depth", float(self.gripper_depth))

    @property
    def approach(self) -> np.ndarray:
        """GraspGenX 局部 +Z 在 link0 中的接近方向。"""
        return self.pose_base[:3, 2]

    @property
    def closing(self) -> np.ndarray:
        """GraspGenX 局部 +X 在 link0 中的闭爪方向。"""
        return self.pose_base[:3, 0]

    @property
    def tcp_rotation(self) -> np.ndarray:
        """转换为 MuJoCo TCP 旋转，使两指闭合轴与抓取候选一致。"""
        return self.pose_base[:3, :3] @ GRASP_TO_TCP_ROTATION

    @property
    def tcp_position(self) -> np.ndarray:
        # GraspGenX pose 原点在夹爪基座；沿接近轴前进指腹深度后才是 MuJoCo TCP。
        return self.pose_base[:3, 3] + self.approach * self.gripper_depth

    def pre_tcp_position(self, standoff: float = 0.10) -> np.ndarray:
        """沿接近轴退回指定距离，得到预抓取 TCP。"""
        return self.tcp_position - self.approach * float(standoff)

    def as_dict(self) -> dict[str, Any]:
        """生成可直接写入 JSON 的可复现抓取描述。"""
        return {"score": self.score, "source": self.source,
                "pose_base": self.pose_base.tolist(),
                "tcp_position_base": self.tcp_position.tolist(),
                "tcp_rotation_base": self.tcp_rotation.tolist(),
                "approach_base": self.approach.tolist(),
                "closing_base": self.closing.tolist()}


def candidates_from_arrays(grasps: np.ndarray, scores: np.ndarray,
                           tags: list[str] | None = None) -> list[GraspCandidate]:
    """按置信度降序构造候选，并静默丢弃非法旋转矩阵。"""
    # worker 的扁平 pose 数组恢复为 N 个 4x4 矩阵，分数恢复为长度 N。
    poses = np.asarray(grasps, dtype=np.float64).reshape(-1, 4, 4)
    confidence = np.asarray(scores, dtype=np.float64).reshape(-1)
    # pose 和分数必须一一对应。
    if len(poses) != len(confidence):
        raise ValueError(f"Grasp/score count mismatch: {len(poses)} != {len(confidence)}")
    # 缺少 tag 时给所有候选统一来源名。
    tags = list(tags or ["graspgenx"] * len(poses))
    output = []
    # 按置信度降序遍历索引，保持原始 pose 不变。
    for index in np.argsort(-confidence):
        try:
            # 构造时校验旋转；单个坏候选不应破坏其余候选。
            output.append(GraspCandidate(poses[index], confidence[index],
                                         tags[index] if index < len(tags) else "graspgenx"))
        except ValueError:
            # 非法 pose 直接跳过，调用方仍会看到所有合法候选。
            continue
    return output


def filter_reachable_candidates(controller, candidates: list[GraspCandidate],
                                *, score_threshold: float = 0.0,
                                min_downward_approach: float = 0.50,
                                pre_standoff: float = 0.10,
                                max_candidates: int = 24,
                                object_points: np.ndarray | None = None
                                ) -> list[GraspCandidate]:
    """Keep high-scoring, downward approaches with IK-valid tcp poses.

    过滤分三层：桌面抓取的接近方向、物体点云范围/夹持宽度、以及真实
    Panda 的 IK 可达性。只有通过全部检查的候选才会进入物理执行。
    """
    # 只有提供物体点云时才启用包围盒和局部宽度检查。
    cloud_low = cloud_high = None
    if object_points is not None:
        # 统一点云形状并检查有限值。
        cloud = np.asarray(object_points, dtype=float).reshape(-1, 3)
        if len(cloud) < 24 or not np.isfinite(cloud).all():
            raise ValueError("object_points must contain at least 24 finite points")
        # 1%/99% 分位减少深度边缘离群点对物体边界的拉伸。
        cloud_low, cloud_high = np.quantile(cloud, [.01, .99], axis=0)
    # 候选已按 GraspGenX 分数排序，这里保留原顺序并做物理可行性剪枝。
    ranked = []
    for candidate in candidates:
        # 从位姿中提取接近轴、TCP 抓取点和预抓取点。
        approach = candidate.approach
        tcp = candidate.tcp_position
        pre_tcp = candidate.pre_tcp_position(pre_standoff)
        # 先应用模型置信度门限，减少后续昂贵的 IK 调用。
        if candidate.score < score_threshold:
            continue
        # Tabletop parallel-jaw grasps with a strongly horizontal approach
        # collide with the table or drive the wrist into neighbouring clutter.
        # 桌面抓取要求接近轴至少向下 0.5（约 30 度以上向下）。
        if approach[2] > -min_downward_approach:
            continue
        if cloud_low is not None and cloud_high is not None:
            # TCP 必须位于可见物体包围盒内，避免抓空气或抓桌面。
            # 12 mm 边距允许点云宽度估计误差。
            xy_margin = .012
            # TCP 的 XY 必须落在物体点云外包框附近。
            if not (cloud_low[0] - xy_margin < tcp[0] < cloud_high[0] + xy_margin and
                    cloud_low[1] - xy_margin < tcp[1] < cloud_high[1] + xy_margin):
                continue
            # The finger pads begin behind the TCP site. A TCP exactly at the
            # highest observed surface closes above the object.
            # TCP 不能高于物体上表面 3 mm，也不能低于物体底部 10 mm。
            if tcp[2] > cloud_high[2] - .003 or tcp[2] < cloud_low[2] - .01:
                continue
        # 粗筛 Panda 可到达桌面工作空间。
        if not (-0.02 < tcp[2] < 0.34 and .12 < tcp[0] < .82 and abs(tcp[1]) < .52):
            continue
        # 预抓取高度太低会碰桌面，太高则浪费可达范围。
        if pre_tcp[2] < .09 or pre_tcp[2] > .72:
            continue
        try:
            # 分别在预抓取点和抓取点执行完整 6D IK。
            controller.solve_ik(pre_tcp, candidate.tcp_rotation)
            controller.solve_ik(tcp, candidate.tcp_rotation,
                                seed=controller.data.qpos[controller.qadr].copy())
        except RuntimeError:
            # 任一 IK 失败都表示候选不可执行。
            continue
        # OBB 候选额外检查局部闭合宽度，防止两指跨度超过物理开口。
        if (object_points is not None and cloud_low is not None and
                cloud_high is not None and candidate.source != "graspgenx:topdown"):
            # 当前层带宽随物体总高度自适应，但至少 8 mm。
            height = max(float(cloud_high[2] - cloud_low[2]), .01)
            local = cloud[np.abs(cloud[:, 2] - tcp[2]) <= max(.008, .18 * height)]
            if len(local) >= 8:
                # 将局部点投影到闭爪轴，2%/98% 分位差近似所需开口。
                projected = local[:, :2] @ candidate.closing[:2]
                jaw_span = float(np.quantile(projected, .98) -
                                 np.quantile(projected, .02))
                # 7.4 cm 是给 8 cm 夹爪预留安全余量的最大开口。
                if jaw_span > .074:
                    continue
        # 通过全部过滤后才加入按模型分数排序的可执行列表。
        ranked.append(candidate)
        if len(ranked) >= 160:
            break
    if len(ranked) <= max_candidates:
        return ranked
    # Preserve height diversity. A model often assigns similar scores to a
    # dense cluster on one face, which would otherwise hide body/neck grasps
    # that are physically more stable.
    bins: dict[int, list[GraspCandidate]] = {}
    for candidate in ranked:
        # 按 1 cm 高度分桶，避免所有候选集中在同一层。
        key = int(np.floor(candidate.tcp_position[2] / .01))
        bins.setdefault(key, []).append(candidate)

    def diversity_key(candidate: GraspCandidate) -> float:
        if cloud_low is None or cloud_high is None:
            return candidate.score
        height = max(float(cloud_high[2] - cloud_low[2]), .01)
        middle = float((cloud_low[2] + cloud_high[2]) / 2)
        # 在模型分数上增加轻微中心高度奖励，鼓励稳定的中腰部抓取。
        centrality = np.exp(-((candidate.tcp_position[2] - middle) / (height + .02)) ** 2)
        return candidate.score + .25 * float(centrality)

    # 每桶内部先按 diversity_key 排序，再按最佳候选决定桶间顺序。
    ordered_bins = []
    for items in bins.values():
        items.sort(key=diversity_key, reverse=True)
        ordered_bins.append(items)
    ordered_bins.sort(key=lambda items: diversity_key(items[0]), reverse=True)
    # 第一轮每高度桶取一个最高候选，保证高度多样性。
    selected = [items[0] for items in ordered_bins]
    # 第二轮补入其他候选，最后截断到 max_candidates。
    for items in ordered_bins:
        selected.extend(items[1:])
    return selected[:max_candidates]


def refine_candidate_depths(
    candidates: list[GraspCandidate],
    object_points: np.ndarray,
    *,
    max_jaw_span: float = 0.045,
    depth_fractions: tuple[float, ...] = (
        0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.70, 0.75),
    max_variants: int = 80,
    preferred_fraction: float | None = None,
    preferred_yaw: float | None = None,
) -> list[GraspCandidate]:
    """Refine top-down poses to a locally narrow, graspable depth.

    对同一物体高度生成多个候选截面，并结合物体 PCA 主轴、顶部中心和
    物体级先验（高度比例/闭合 yaw）重排，提升窄颈、长柄等不规则物体
    的抓取稳定性。
    """
    points = np.asarray(object_points, dtype=float).reshape(-1, 3)
    # 点云必须非空且全部坐标有限。
    if len(points) < 24 or not np.isfinite(points).all():
        raise ValueError("object_points must contain at least 24 finite points")
    # 使用稳健分位数估计范围，减弱深度边缘离群点的影响。
    lower, upper = np.quantile(points, [.01, .99], axis=0)
    # 高度用于把分数比例映射到实际 TCP 世界 z。
    height = float(upper[2] - lower[2])
    # 对 XY 去均值后做 PCA，识别长条物体的主轴。
    xy = points[:, :2]
    centered_xy = xy - xy.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(centered_xy.T))
    # 默认中心是 XY 中位数，对离群点比均值稳健。
    cloud_center_xy = np.median(xy, axis=0)
    xy_span = float(np.max(upper[:2] - lower[:2]))
    # 顶部 1 cm 点用于高窄物体的抓取中心。
    top_points = points[points[:, 2] >= upper[2] - .01]
    # 高窄物体优先对齐顶部可见中心；长物体则沿 PCA 主轴选取偏置中心。
    if height > 1.8 * max(xy_span, 1e-6) and len(top_points) >= 8:
        cloud_center_xy = np.median(top_points[:, :2], axis=0)
    elif eigenvalues[-1] > max(3.0 * eigenvalues[0], 1e-8):
        # 最大特征值对应的特征向量就是 XY 形状主轴。
        principal = eigenvectors[:, -1]
        # 翻转符号，使主轴始终指向 x 正方向（或 y 正方向的确定分支）。
        if principal[0] < 0 or (abs(principal[0]) < 1e-8 and principal[1] < 0):
            principal = -principal
        # 垂直轴用于测量横向宽度。
        perpendicular = np.array([-principal[1], principal[0]])
        # 沿主轴取 75% 分位，偏向长物体的一端，避免只抓质心空气。
        along = xy @ principal
        across = xy @ perpendicular
        cloud_center_xy = (
            principal * np.quantile(along, .75) +
            perpendicular * np.median(across))
    # 极扁平物体没有足够高度做深度重排，直接返回原候选。
    if height <= .005:
        return candidates
    # 没有原始候选时也无需生成合成候选。
    if not candidates:
        return candidates
    # 合成 top-down 候选以原候选最高分作为分数基线。
    base_score = max(candidate.score for candidate in candidates)
    canonical = []
    center = cloud_center_xy
    # canonical：在每个高度层尝试离散 yaw，选择投影宽度最小的闭合方向。
    for fraction in sorted(depth_fractions):
        # 把高度比例换成实际抓取层 z，并取附近点估计横截面。
        tcp_z = float(lower[2] + fraction * height)
        local = points[np.abs(points[:, 2] - tcp_z) <= max(.008, .18 * height)]
        # 点太少时无法可靠估计局部宽度。
        if len(local) < 8:
            continue
        best = None
        # 物体给出固定 yaw 时只检查该方向；否则搜索 16 个 11.25 度方向。
        yaw_angles = ([preferred_yaw] if preferred_yaw is not None
                      else [np.pi * index / 16 for index in range(16)])
        for angle in yaw_angles:
            # 构造绕世界 Z 的 yaw，再翻转 y/z 得到 Panda 向下抓取姿态。
            c, s = np.cos(angle), np.sin(angle)
            yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            rotation = yaw @ np.diag([1., -1., -1.])
            # closing 是两指闭合轴在 XY 平面上的单位向量。
            closing = rotation[:, 0]
            projected = local[:, :2] @ closing[:2]
            span = float(np.quantile(projected, .98) -
                         np.quantile(projected, .02))
            # 选择所需开口最小的方向。
            if best is None or span < best[0]:
                best = (span, rotation)
        # 自动选择时必须满足 4.5 cm 合成候选开口上限。
        if best is not None and (preferred_yaw is not None or best[0] <= max_jaw_span):
            pose = np.eye(4)
            pose[:3, :3] = best[1]
            # 上部抓取优先把中心对齐到可见顶部区域，减少瓶颈偏移。
            if preferred_fraction is not None and preferred_fraction >= .5:
                top_points = points[points[:, 2] >= upper[2] - .01]
                center_xy = (np.median(top_points[:, :2], axis=0)
                             if len(top_points) >= 8 else np.median(local[:, :2], axis=0))
            else:
                center_xy = center
            # GraspGenX pose 原点需比 TCP 高一个指腹深度。
            pose[:3, 3] = [center_xy[0], center_xy[1], tcp_z + PANDA_GRASP_DEPTH]
            target_fraction = .20 if preferred_fraction is None else preferred_fraction
            canonical.append(GraspCandidate(
                pose, base_score + .02 - .10 * abs(fraction - target_fraction),
                "graspgenx:topdown", PANDA_GRASP_DEPTH))
    # variants：保留 GraspGenX 原始 yaw，仅沿接近轴平移到不同高度层。
    variants: list[GraspCandidate] = []
    # seen 用四舍五入后的 TCP+closing 去重，避免大量等价候选。
    seen = set()
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        approach = candidate.approach
        # 只沿足够竖直向下的原候选平移。
        if approach[2] > -.90:
            continue
        fractions = sorted(depth_fractions)
        # 有高度先验时，优先尝试最接近该比例的深度层。
        if preferred_fraction is not None:
            fractions = sorted(fractions, key=lambda value: abs(value - preferred_fraction))
        for fraction in fractions:
            tcp_z = float(lower[2] + fraction * height)
            # 沿接近轴移动 delta，使 TCP z 等于目标层高度。
            delta = (tcp_z - candidate.tcp_position[2]) / float(approach[2])
            pose = candidate.pose_base.copy()
            pose[:3, 3] += approach * delta
            tcp = pose[:3, 3] + approach * candidate.gripper_depth
            local = points[np.abs(points[:, 2] - tcp_z) <= max(.008, .18 * height)]
            # 局部截面样本不足时不生成变体。
            if len(local) < 8:
                continue
            pose[:3, 3] += np.array([
                cloud_center_xy[0] - tcp[0],
                cloud_center_xy[1] - tcp[1],
                0.0])
            tcp = pose[:3, 3] + approach * candidate.gripper_depth
            projected = local[:, :2] @ candidate.closing[:2]
            jaw_span = float(np.quantile(projected, .98) -
                             np.quantile(projected, .02))
            if jaw_span > max_jaw_span:
                continue
            # 1e-4 精度去重 TCP 位置和闭合方向。
            key = tuple(np.round(np.concatenate([tcp, candidate.closing]), 4))
            if key in seen:
                continue
            seen.add(key)
            variants.append(GraspCandidate(
                pose,
                candidate.score - .35 * abs(fraction - .20),
                f"{candidate.source}:depth",
                candidate.gripper_depth,
            ))
            # Use the lowest cross-section that fits the physical finger
            # aperture. Higher slices are only relevant when the lower body is
            # too wide, as for the pear-shaped object.
            if preferred_fraction is not None:
                break
            if len(variants) >= max_variants:
                return sorted(variants, key=lambda item: item.score, reverse=True)
    return (sorted(canonical, key=lambda item: item.score, reverse=True) +
            sorted(variants, key=lambda item: item.score, reverse=True))


def heuristic_top_grasps(points_base: np.ndarray, *, yaw_count: int = 8) -> list[GraspCandidate]:
    """Diagnostic top-down grasps derived only from the segmented cloud."""
    # 该后端仅用于无模型诊断，不是默认 GraspGenX 路径。
    points = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
    if len(points) < 24:
        raise ValueError("Heuristic grasp generation needs at least 24 object points")
    top_z = float(np.quantile(points[:, 2], .96))
    upper = points[points[:, 2] >= top_z - .008]
    centre_xy = np.median(upper[:, :2], axis=0)
    grasp_heights = sorted({
        round(max(.008, value), 4) for value in (
            top_z - .008, top_z - .018, float(np.quantile(points[:, 2], .55)))
    })
    candidates = []
    for grasp_z in grasp_heights:
        base_z = grasp_z + PANDA_GRASP_DEPTH
        for index in range(yaw_count):
            angle = 2 * np.pi * index / yaw_count
            c, s = np.cos(angle), np.sin(angle)
            yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            rotation = yaw @ np.diag([1., -1., -1.])
            closing_axis = rotation[:, 0]
            projected = (points[:, :2] - centre_xy[None]).dot(closing_axis[:2])
            jaw_span = float(np.quantile(projected, .98) - np.quantile(projected, .02))
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = [centre_xy[0], centre_xy[1], base_z]
            candidates.append(GraspCandidate(
                pose, float(np.exp(-jaw_span / .05)), "heuristic"))
    return sorted(candidates, key=lambda item: item.score, reverse=True)


def _pack_array(array: np.ndarray) -> dict[str, Any]:
    """把 NumPy 数组编码成 base64 的 ``.npy`` JSON 字段。"""
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return {"dtype": "npy", "data": b64encode(buffer.getvalue()).decode("ascii")}


def _unpack_array(value: dict[str, Any]) -> np.ndarray:
    """严格解码 worker 返回的数组，禁止 pickle 反序列化。"""
    if not isinstance(value, dict) or value.get("dtype") != "npy":
        raise ValueError("Expected an encoded NumPy array")
    return np.load(io.BytesIO(b64decode(value["data"])), allow_pickle=False)


class GraspGenXError(RuntimeError):
    """GraspGenX worker 通信、超时或推理错误。"""

    pass


def _conda_env_python(
        env_names: tuple[str, ...] = (
            "mujoco_sam3_graspgenx", "graspgenx")) -> Path | None:
    """在 conda 环境列表中查找可运行的 Python 解释器。"""
    conda = shutil.which("conda")
    if conda is None:
        return None
    try:
        raw = subprocess.check_output([conda, "env", "list", "--json"],
                                      text=True, timeout=20)
        envs = json.loads(raw).get("envs", [])
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    for env_name in env_names:
        for value in envs:
            path = Path(value)
            if path.name == env_name and (path / "bin/python").is_file():
                return path / "bin/python"
    return None


def _checkpoint_root(value: str | Path) -> Path:
    """规范化并验证包含 gen/ 和 dis/ 的 GraspGenX checkpoint 根目录。"""
    path = Path(value).expanduser().resolve()
    if path.is_file() and path.name == "config.yaml" and path.parent.name == "gen":
        path = path.parent.parent
    if not (path / "gen" / "config.yaml").is_file() or not (
            path / "dis" / "config.yaml").is_file():
        raise FileNotFoundError(
            f"GraspGenX checkpoint root must contain gen/ and dis/: {path}")
    return path


def discover_checkpoint_root(explicit: str | Path | None = None) -> Path:
    """按显式参数、环境变量和仓库默认位置依次发现 checkpoint。"""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    else:
        candidates.append(DEFAULT_GRASPGENX_CHECKPOINT)
        env_root = os.environ.get("GRASPGENX_CHECKPOINT_DIR")
        if env_root:
            base = Path(env_root).expanduser()
            candidates.extend((base, base / "release"))
        repo = Path(os.environ.get("GRASPGENX_REPO", "/home/hzh/GraspGenX"))
        project_repo = ROOT.parent / "GraspGenX"
        for root in (repo, project_repo):
            candidates.extend((root / "ext/graspgenx_checkpoints/release",
                               root / "ext/graspgenx_checkpoints"))
    for candidate in candidates:
        try:
            return _checkpoint_root(candidate)
        except FileNotFoundError:
            pass
    shown = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "GraspGenX checkpoints were not found. Pass --graspgen-config "
        "<root-containing-gen-and-dis> or set GRASPGENX_CHECKPOINT_DIR. "
        f"Checked: {shown or '(no candidates)'}")


class GraspGenXGenerator:
    """Persistent local client for the GraspGenX conda worker."""

    def __init__(self, *, checkpoint_root: str | Path | None = None,
                 python: str | Path | None = None, repo: str | Path | None = None,
                 planner: str = "graspmoe", num_grasps: int = 100,
                 startup_timeout_s: float = 300.0,
                 request_timeout_s: float = 180.0) -> None:
        if planner not in ("graspmoe", "diffusion"):
            raise ValueError("planner must be 'graspmoe' or 'diffusion'")
        self.checkpoint_root = discover_checkpoint_root(checkpoint_root)
        self.repo = Path(repo or os.environ.get(
            "GRASPGENX_REPO", str(ROOT.parent / "GraspGenX"))).expanduser().resolve()
        if not (self.repo / "graspgenx").is_dir():
            raise FileNotFoundError(f"GraspGenX source checkout not found: {self.repo}")
        python_value = python or os.environ.get("GRASPGENX_PYTHON")
        python_path = Path(python_value).expanduser() if python_value else _conda_env_python()
        if python_path is None or not python_path.is_file():
            raise FileNotFoundError(
                "GraspGenX Python was not found. Pass --graspgen-python "
                "/path/to/conda/envs/mujoco_sam3_graspgenx/bin/python, set "
                "GRASPGENX_PYTHON, or create the unified "
                "'mujoco_sam3_graspgenx' conda environment.")
        self.python = python_path
        self.planner = planner
        self.num_grasps = int(num_grasps)
        self.startup_timeout_s = float(startup_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.process: subprocess.Popen | None = None

    def _command(self) -> list[str]:
        worker = ROOT / "scripts/graspgenx_worker.py"
        return [str(self.python), str(worker), "--config", str(self.checkpoint_root),
                "--repo", str(self.repo), "--planner", self.planner,
                "--num-grasps", str(self.num_grasps)]

    def start(self) -> None:
        if self.process is not None:
            return
        # worker 是独立进程：模型输出走 stderr，协议数据只在 stdout。
        env = os.environ.copy()
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(self.repo) + (os.pathsep + existing if existing else "")
        self.process = subprocess.Popen(
            self._command(), cwd=str(self.repo), env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=None, bufsize=0)
        response = self._receive(timeout=self.startup_timeout_s)
        if response.get("status") != "ready":
            self.close()
            raise GraspGenXError(f"GraspGenX worker did not become ready: {response}")

    def _receive(self, timeout: float) -> dict[str, Any]:
        """读取长度前缀 JSON 响应，并处理超时/提前退出/截断。"""
        if self.process is None or self.process.stdout is None:
            raise GraspGenXError("GraspGenX worker is not running")
        ready, _, _ = select.select([self.process.stdout], [], [], timeout)
        if not ready:
            self.close()
            raise TimeoutError(f"GraspGenX worker timed out after {timeout:.1f} s")
        header = self.process.stdout.read(8)
        if len(header) != 8:
            code = self.process.poll()
            self.close()
            raise GraspGenXError(f"GraspGenX worker exited unexpectedly (code {code})")
        length = struct.unpack("!Q", header)[0]
        payload = self.process.stdout.read(length)
        if len(payload) != length:
            self.close()
            raise GraspGenXError("Truncated response from GraspGenX worker")
        response = json.loads(payload.decode("utf-8"))
        if "error" in response:
            raise GraspGenXError(str(response["error"]))
        return response

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """发送一次请求，并等待一条完整响应。"""
        self.start()
        assert self.process is not None and self.process.stdin is not None
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.process.stdin.write(struct.pack("!Q", len(body)) + body)
        self.process.stdin.flush()
        return self._receive(self.request_timeout_s)

    def generate(self, points_base: np.ndarray) -> list[GraspCandidate]:
        """把可见物体点云转成按置信度排序的 link0 抓取候选。"""
        points = np.asarray(points_base, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100:
            raise ValueError("GraspGenX requires a non-empty (N, 3) cloud with N >= 100")
        if not np.isfinite(points).all():
            raise ValueError("Object point cloud contains non-finite values")
        started = time.monotonic()
        response = self._request({
            "action": "infer_object",
            "point_cloud": _pack_array(points),
            "sweep_volume_params": PANDA_SWEEP_VOLUME,
        })
        grasps = _unpack_array(response["grasps"])
        scores = _unpack_array(response["confidences"])
        candidates = candidates_from_arrays(grasps, scores, response.get("branch_tags", []))
        if not candidates:
            raise GraspGenXError("GraspGenX returned no finite valid grasp poses")
        print(f"GraspGenX: {len(candidates)} candidates in "
              f"{time.monotonic() - started:.2f} s", flush=True)
        return candidates

    def close(self) -> None:
        """优雅关闭 worker；超时后逐级 terminate/kill，避免残留 GPU 进程。"""
        process, self.process = self.process, None
        if process is None:
            return
        if process.poll() is None and process.stdin is not None:
            try:
                body = b'{"action":"shutdown"}'
                process.stdin.write(struct.pack("!Q", len(body)) + body)
                process.stdin.flush()
                process.wait(timeout=5)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()

    def __enter__(self) -> "GraspGenXGenerator":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
