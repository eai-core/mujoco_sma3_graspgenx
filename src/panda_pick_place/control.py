"""Jacobian IK and smooth position control; the object moves only by contact.

所有 TCP 目标均使用机器人 ``link0`` 坐标系和米制单位。控制器先生成无碰撞
的 IK 轨迹，再通过速度和位置执行器推动真实 MuJoCo 接触，不使用物体位姿作弊。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from .grasping import GraspCandidate


DOWNWARD = np.diag([1.0, -1.0, -1.0])


@dataclass
class MotionResult:
    """单个运动阶段的目标、跟踪误差和阶段名。"""

    stage: str
    target: list[float]
    position_error_m: float


class PandaController:
    """Targets are expressed in link0 coordinates, in metres."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 on_step: Callable[[], None] | None = None):
        # 独立 ik_data 用于预演；规划失败不会污染正在运行的真实仿真状态。
        # 保存模型、实时数据和每个物理步回调。
        self.model, self.data, self.on_step = model, data, on_step
        # 定位 7 个机械臂关节及其 qpos/dof 地址。
        self.joints = np.array([model.joint(f"joint{i}").id for i in range(1, 8)])
        self.qadr = model.jnt_qposadr[self.joints]
        self.dadr = model.jnt_dofadr[self.joints]
        # 定位 7 个位置执行器和第 8 个夹爪执行器。
        self.actuators = np.array([model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self.gripper = model.actuator("actuator8").id
        # TCP site 是 IK 的受控点；link0 是所有输入目标坐标的基座。
        self.tcp = model.site("tcp").id
        self.base = model.body("link0").id
        # 复制初始 qpos 到独立 IK 数据，避免每次重新构造状态。
        self.ik_data = mujoco.MjData(model)
        self.ik_data.qpos[:] = data.qpos
        # 保存关节限位，并在循环中裁剪到限位内侧 2 mm/rad。
        self.limits = model.jnt_range[self.joints]
        self.results: list[MotionResult] = []
        # 执行器初值对齐当前关节角，夹爪初始打开。
        self.data.ctrl[self.actuators] = data.qpos[self.qadr]
        self.data.ctrl[self.gripper] = 255.0

    def base_to_world(self, point: np.ndarray) -> np.ndarray:
        """把 link0 坐标中的点转换到 MuJoCo 世界坐标。"""
        return self.data.xpos[self.base] + self.data.xmat[self.base].reshape(3, 3) @ point

    def tcp_position(self) -> np.ndarray:
        """返回当前 TCP 在 link0 坐标中的位置。"""
        rotation = self.data.xmat[self.base].reshape(3, 3)
        return rotation.T @ (self.data.site_xpos[self.tcp] - self.data.xpos[self.base])

    def step(self, count: int = 1) -> None:
        """推进若干个物理步，并检查数值发散及 GUI/录像回调。"""
        for _ in range(count):
            # Gravity/Coriolis compensation applies only to arm joints.
            # 只给机械臂施加偏置补偿；夹爪继续接受独立的开合目标。
            self.data.qfrc_applied[self.dadr] = self.data.qfrc_bias[self.dadr]
            # 按模型 timestep 推进一次接触动力学。
            mujoco.mj_step(self.model, self.data)
            # 数值发散时立即停止，避免后续输出畸形矩阵。
            if not np.isfinite(self.data.qpos).all():
                raise RuntimeError("Non-finite simulation state")
            if self.on_step is not None:
                self.on_step()

    def hold(self, seconds: float) -> None:
        """保持当前执行器目标一段时间，让接触和速度稳定下来。"""
        self.step(round(seconds / self.model.opt.timestep))

    def solve_ik(self, position: np.ndarray, rotation: np.ndarray = DOWNWARD,
                 seed: np.ndarray | None = None) -> np.ndarray:
        """Damped least squares with joint limits and full orientation error."""
        # 所有迭代都在隔离状态 d 上完成。
        d, m = self.ik_data, self.model
        # 从当前完整 qpos 起步；这样夹爪/物体状态不影响关节地址。
        d.qpos[:] = self.data.qpos
        # 调用方可用上一帧解作为 seed，提高连续性与收敛速度。
        if seed is not None:
            d.qpos[self.qadr] = seed
        # 把 link0 目标位置和姿态旋转到 MuJoCo 世界坐标。
        target_p = self.base_to_world(np.asarray(position, dtype=float))
        target_r = self.data.xmat[self.base].reshape(3, 3) @ rotation
        # 预分配平移/旋转 Jacobian 与四元数临时数组。
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        quat, rotvec = np.empty(4), np.empty(3)
        # 阻尼最小二乘同时最小化位置和姿态误差；姿态权重大于位置。
        for _ in range(350):
            # 更新隔离数据中所有 body/site 世界位姿。
            mujoco.mj_forward(m, d)
            # 位置误差是目标 TCP 减当前 TCP。
            ep = target_p - d.site_xpos[self.tcp]
            # 旋转误差 R_target * R_current^T，再转成轴角。
            delta_r = target_r @ d.site_xmat[self.tcp].reshape(3, 3).T
            mujoco.mju_mat2Quat(quat, delta_r.ravel())
            # 统一四元数符号，避免等价旋转被当成大角度。
            if quat[0] < 0:
                quat *= -1
            mujoco.mju_quat2Vel(rotvec, quat, 1.0)
            if np.linalg.norm(ep) < 0.00015 and np.linalg.norm(rotvec) < 0.001:
                return d.qpos[self.qadr].copy()
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            # 将误差组合成 6D 向量，并计算阻尼最小二乘关节增量。
            jac = np.vstack([jp[:, self.dadr], 0.4 * jr[:, self.dadr]])
            error = np.concatenate([ep, 0.4 * rotvec])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.002**2 * np.eye(6), error)
            # 限制单次关节增量最大 0.12，防止解跳跃。
            dq *= min(1.0, 0.12 / max(np.max(np.abs(dq)), 1e-9))
            # 写入限位内侧并进入下一次迭代。
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + dq,
                                       self.limits[:, 0] + .002, self.limits[:, 1] - .002)
        raise RuntimeError(f"IK failed at {position}: position error {np.linalg.norm(ep):.4f} m, "
                           f"orientation error {np.linalg.norm(rotvec):.4f} rad")

    def move(self, target: np.ndarray, duration: float, stage: str,
             tolerance: float = .008, rotation: np.ndarray = DOWNWARD) -> MotionResult:
        # 将目标统一为浮点 link0 坐标。
        target = np.asarray(target, dtype=float)
        # 读取当前 TCP 位置与基座坐标系姿态。
        start = self.tcp_position()
        base_r = self.data.xmat[self.base].reshape(3, 3)
        start_r = base_r.T @ self.data.site_xmat[self.tcp].reshape(3, 3)
        # 起点/终点旋转转成四元数，用于沿最短弧插值。
        start_q, end_q = np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(start_q, start_r.ravel())
        mujoco.mju_mat2Quat(end_q, rotation.ravel())
        # 四元数 q 与 -q 表示同一旋转，统一符号后再算插值角。
        if start_q @ end_q < 0:
            end_q *= -1
        # 得到起终点旋转夹角；接近零时走线性归一化分支。
        angle = np.arccos(np.clip(start_q @ end_q, -1., 1.))
        seed = self.data.qpos[self.qadr].copy()
        # 先检查终点可达，再做整段轨迹预演。
        self.solve_ik(target, rotation, seed=seed)
        # 约每 20 ms 计算一个 IK 路点，物理内部仍按小 timestep 推进。
        steps_per_update = max(1, round(.02 / self.model.opt.timestep))
        updates = max(1, round(duration / (steps_per_update * self.model.opt.timestep)))
        planned: list[np.ndarray] = []
        for i in range(1, updates + 1):
            # 五次 smoothstep 在端点速度/加速度连续，适合抓取接近和撤离。
            t = i / updates
            blend = 10 * t**3 - 15 * t**4 + 6 * t**5
            # 对位置和四元数使用同一个归一化时间参数。
            desired = start + blend * (target - start)
            if angle < 1e-5:
                quat = (1 - blend) * start_q + blend * end_q
            else:
                quat = (np.sin((1 - blend) * angle) * start_q + np.sin(blend * angle) * end_q) / np.sin(angle)
            # 插值四元数必须重新归一化。
            quat /= np.linalg.norm(quat)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, quat)
            seed = self.solve_ik(desired, rotation.reshape(3, 3), seed=seed)
            planned.append(seed)
        # 每个中间点使用上一帧作为 seed，避免关节解跳变。
        # 预演成功后才推进真实物理，防止失败时机械臂停在危险中间姿态。
        for seed in planned:
            self.data.ctrl[self.actuators] = seed
            self.step(steps_per_update)
        self.hold(.25)
        error = float(np.linalg.norm(target - self.tcp_position()))
        result = MotionResult(stage, target.tolist(), error)
        self.results.append(result)
        print(f"[{stage}] TCP={self.tcp_position().round(4)}, error={error*1000:.2f} mm", flush=True)
        if error > tolerance:
            raise RuntimeError(f"{stage}: TCP tracking error {error:.4f} m exceeds {tolerance:.4f} m")
        return result

    def open(self) -> None:
        """把夹爪执行器目标设为最大开度。"""
        self.data.ctrl[self.gripper] = 255.0
        self.hold(1.0)

    def close(self) -> None:
        """闭合到接触；执行器会在物体表面形成夹持力。"""
        self.data.ctrl[self.gripper] = 0.0
        self.hold(.8)

    def finger_contacts(self, object_body: str = "blue_cube") -> list[str]:
        """Contact diagnostics used to detect missed grasps, never to position them."""
        body = self.model.body(object_body).id
        fingers = {self.model.body(name).id: name for name in ["left_finger", "right_finger"]}
        touching = set()
        for contact in self.data.contact:
            b1, b2 = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if b1 == body and b2 in fingers:
                touching.add(fingers[b2])
            if b2 == body and b1 in fingers:
                touching.add(fingers[b1])
        return sorted(touching)


def pick_and_place(controller: PandaController, coor1: np.ndarray, coor2: np.ndarray,
                   cube_size: float = .04, clearance_z: float = .28,
                   on_stage: Callable[[str], None] | None = None) -> dict:
    """Pick from top-surface Coor1; place above interior-floor Coor2."""
    c = controller
    # 复制输入为数组，避免后续计算修改调用方对象。
    coor1, coor2 = np.asarray(coor1), np.asarray(coor2)
    if not all(np.isfinite(p).all() and .15 < p[0] < .75 and abs(p[1]) < .45
               and -.02 < p[2] < .16 for p in [coor1, coor2]):
        raise ValueError("Detected target is outside the configured tabletop workspace")
    # 方块路径根据顶面中心反推抓取中心，根据筐底反推释放中心。
    # 方块中心由顶面中心下移半个边长得到。
    grasp = coor1 - np.array([0., 0., cube_size / 2])
    # 释放中心由筐底上表面上移半个边长和 3.5 cm 间隙得到。
    release = coor2 + np.array([0., 0., cube_size / 2 + .035])
    above_cube = np.array([grasp[0], grasp[1], clearance_z])
    above_basket = np.array([release[0], release[1], clearance_z])
    # Near the base, a vertical wrist has a disconnected reachable column.
    # Pitch the palm outward while retaining the cube-aligned closing axis.
    # 靠近机器人基座时手腕向外倾斜 45 度，避免垂直腕部进入不可达分支。
    pitch = np.deg2rad(45. if np.linalg.norm(grasp[:2]) < .30 else 0.)
    cp, sp = np.cos(pitch), np.sin(pitch)
    grasp_rotation = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]]) @ DOWNWARD

    def stage(name: str) -> None:
        if on_stage:
            on_stage(name)

    # 阶段顺序固定为接近、下降、闭爪、抬升、转移、释放、撤回。
    # 抓取前完全张开夹爪，避免下降路径已经接触物体。
    c.open()
    # 先到安全高度，再垂直下降到抓取中心。
    c.move(above_cube, 2.0, "approach", rotation=grasp_rotation)
    c.move(grasp, 2.0, "descend", rotation=grasp_rotation)
    # 闭爪后检查左右指是否都与方块接触。
    c.close()
    contacts = c.finger_contacts()
    if len(contacts) != 2:
        raise RuntimeError(f"Grasp failed: expected both finger contacts, got {contacts}")
    # 记录闭爪阶段截图与结果。
    stage("grasp")
    # 抬升 0.20 m 以上，随后再次检查接触，防止表面滑动未被闭爪检查发现。
    c.move(above_cube, 2.0, "lift", rotation=grasp_rotation)
    if len(c.finger_contacts()) != 2:
        raise RuntimeError("Cube slipped during lift")
    stage("lift")
    # 到筐上方后再下降到释放高度，避免沿桌面拖动方块。
    c.move(above_basket, 2.8, "transfer")
    c.move(release, 2.0, "lower")
    # 张开夹爪后撤回安全高度，并等待方块完全静置。
    c.open()
    stage("release")
    c.move(above_basket, 1.8, "retreat")
    c.hold(1.5)
    stage("finished")
    return {"grasp_contacts": contacts, "grasp_tcp_base": grasp.tolist(),
            "grasp_pitch_degrees": float(np.rad2deg(pitch)),
            "release_tcp_base": release.tolist(),
            "motions": [vars(result) for result in c.results]}


def _in_air_probe(tcp_position: np.ndarray, basket_floor: np.ndarray,
                  horizontal_offset: float = .02,
                  vertical_offset: float = .02) -> np.ndarray:
    """Move slightly toward the basket while staying above the lifted grasp.

    该检查必须从“抬升后的当前 TCP”计算。若从原抓取高度计算，会让夹持中的
    物体被反向向下拖动，这是黄色窄颈瓶曾发生滑落的原因。
    """
    probe = np.asarray(tcp_position, dtype=float).copy()
    basket_direction = np.asarray(basket_floor, dtype=float)[:2] - probe[:2]
    direction_norm = float(np.linalg.norm(basket_direction))
    if direction_norm > 1e-6:
        basket_direction /= direction_norm
    probe[:2] += float(horizontal_offset) * basket_direction
    probe[2] += float(vertical_offset)
    return probe


def execute_grasp_and_place(
    controller: PandaController,
    target_body: str,
    candidates: list[GraspCandidate],
    basket_floor: np.ndarray,
    object_points: np.ndarray,
    *,
    pre_standoff: float = 0.10,
    lift_height: float = 0.22,
    clearance_z: float = 0.30,
    max_attempts: int = 8,
    release_at_clearance: bool = False,
    on_stage: Callable[[str], None] | None = None,
) -> dict:
    """Execute a generic 6-DoF parallel-jaw grasp and place into the basket.

    The object cloud is used to compensate the visible cloud centre and lowest
    surface at release. Candidate ranking remains entirely GraspGenX-driven;
    this function only performs reachability/contact execution and falls back
    to the next ranked candidate when both fingers do not contact the object.
    """
    # 将数组输入转成连续二维点云，避免后续 quantile 重排。
    c = controller
    points = np.asarray(object_points, dtype=float)
    basket_floor = np.asarray(basket_floor, dtype=float)
    # 点云至少需要足够样本估计分位数和横截面。
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 24:
        raise ValueError("Object point cloud must be (N, 3) with N >= 24")
    # 没有候选时直接报错，不尝试未经验证的伪抓取。
    if not candidates:
        raise ValueError("No GraspGenX candidates to execute")
    # 抬升/安全高度必须处于机器人工作空间内的安全范围。
    if not (0.0 < lift_height < .40 and .12 < clearance_z < .52):
        raise ValueError("Unsafe lift height or basket clearance")

    def stage(name: str) -> None:
        if on_stage:
            on_stage(name)

    # 成功候选及其执行参数在循环结束后继续用于转移。
    selected: GraspCandidate | None = None
    contacts: list[str] = []
    selected_tcp = np.zeros(3)
    selected_rotation = np.eye(3)
    release_tcp = np.zeros(3)
    above_basket = np.zeros(3)
    failed_attempts = []
    # 按模型分数和可达性排好序，逐个验证接触，避免一次失败终止整个任务。
    # 每个候选尝试前都从张开夹爪开始。
    c.open()
    for attempt, candidate in enumerate(candidates[:max_attempts]):
        # 同时取出 TCP 旋转、抓取点和预抓取点。
        rotation = candidate.tcp_rotation
        grasp_tcp = candidate.tcp_position
        pre_tcp = candidate.pre_tcp_position(pre_standoff)
        label = f"grasp_{attempt}"
        try:
            # 先到预抓取点，再沿候选接近轴下降到抓取点。
            c.move(pre_tcp, 2.0, f"{label}_approach", tolerance=.010, rotation=rotation)
            c.move(grasp_tcp, 1.8, f"{label}_descend", tolerance=.012, rotation=rotation)
            # 闭爪后必须检测两只手指与目标 body 的接触；单指接触不算成功。
            c.close()
            # 单指接触不足以形成可控夹持，必须得到左右指两个名字。
            touching = c.finger_contacts(target_body)
            if len(touching) != 2:
                failed_attempts.append({"candidate": candidate.as_dict(),
                                        "reason": f"finger contacts={touching}"})
                c.open()
                # 失败后退到至少高于当前 TCP 8 cm 的位置再尝试下一个候选。
                retreat = pre_tcp.copy()
                retreat[2] = max(retreat[2], c.tcp_position()[2] + .08)
                c.move(retreat, 1.2, f"{label}_retreat", tolerance=.012,
                       rotation=rotation)
                continue
            # 沿世界 +Z 抬升，距离由 lift_height 指定。
            c.move(grasp_tcp + np.array([0., 0., lift_height]), 2.8,
                   f"{label}_lift", tolerance=.012, rotation=rotation)
            touching = c.finger_contacts(target_body)
            # 抬升后接触数量变化说明物体在夹持中滑动。
            if len(touching) != 2:
                failed_attempts.append({"candidate": candidate.as_dict(),
                                        "reason": f"finger contacts after lift={touching}"})
                c.open()
                current = c.tcp_position()
                safe = np.array([current[0], current[1], max(.28, current[2])])
                try:
                    c.move(safe, 1.5, f"{label}_recover", tolerance=.015,
                           rotation=rotation)
                except RuntimeError:
                    pass
                continue
            # 保持抬升高度做小范围水平运动，验证抓取在动态阶段仍稳定。
            probe = _in_air_probe(c.tcp_position(), basket_floor)
            try:
                c.move(probe, 2.0, f"{label}_in_air_check",
                       tolerance=.012, rotation=rotation)
            except RuntimeError as error:
                failed_attempts.append({
                    "candidate": candidate.as_dict(),
                    "reason": f"in-air check failed: {error}"})
                c.open()
                continue
            if len(c.finger_contacts(target_body)) != 2:
                failed_attempts.append({
                    "candidate": candidate.as_dict(),
                    "reason": "finger contacts lost during in-air check"})
                c.open()
                current = c.tcp_position()
                safe = np.array([current[0], current[1], max(.28, current[2])])
                try:
                    c.move(safe, 1.5, f"{label}_recover", tolerance=.015,
                           rotation=rotation)
                except RuntimeError:
                    pass
                continue
            # 用点云稳健包围盒补偿“可见表面中心”与真实物体中心的差异。
            # 2%/98% 分位得到抗离群点的可见表面包围盒。
            cloud_low = np.quantile(points, .02, axis=0)
            cloud_high = np.quantile(points, .98, axis=0)
            # 抓取点与可见点云中心的偏移用于反推释放时物体应放置的位置。
            cloud_offset = .5 * (cloud_low + cloud_high) - grasp_tcp
            # 最近可见表面到 TCP 的垂直距离用于保证释放时留有空隙。
            bottom_offset = float(np.min(points[:, 2] - grasp_tcp[2]))
            release_xy = basket_floor[:2] - cloud_offset[:2]
            # 至少离筐底 12 mm，同时下放目标不低于固定 15 cm 安全高度。
            release_z = max(basket_floor[2] - bottom_offset + .012,
                            basket_floor[2] + .150)
            candidate_release = np.array(
                [release_xy[0], release_xy[1], release_z])
            candidate_above = np.array(
                [release_xy[0], release_xy[1], clearance_z])
            try:
                # 无法以同一手腕姿态到达筐上方/释放点时，提前淘汰候选。
                controller.solve_ik(candidate_above, rotation)
                controller.solve_ik(candidate_release, rotation)
            except RuntimeError as error:
                failed_attempts.append({"candidate": candidate.as_dict(),
                                        "reason": f"transfer IK failed: {error}"})
                c.open()
                current = c.tcp_position()
                safe = np.array([current[0], current[1], max(.28, current[2])])
                try:
                    c.move(safe, 1.5, f"{label}_recover", tolerance=.015,
                           rotation=rotation)
                except RuntimeError:
                    pass
                continue
            # 记录本轮成功候选，后续不再执行其他朝向。
            selected, contacts = candidate, touching
            selected_tcp, selected_rotation = grasp_tcp, rotation
            release_tcp, above_basket = candidate_release, candidate_above
            stage("grasp")
            stage("lift")
            break
        except RuntimeError as error:
            # IK、跟踪或接触异常均转为候选失败，继续尝试下一项。
            failed_attempts.append({"candidate": candidate.as_dict(),
                                    "reason": str(error)})
            c.open()
            # Return to a safe height before trying another orientation.
            current = c.tcp_position()
            safe = np.array([current[0], current[1], max(.28, current[2])])
            try:
                c.move(safe, 1.5, f"{label}_recover", tolerance=.015,
                       rotation=rotation)
            except RuntimeError:
                pass
    if selected is None:
        raise RuntimeError(
            "All GraspGenX candidates failed reachability or two-finger contact; "
            f"attempts={failed_attempts}")

    # 转移期间保持成功抓取姿态，避免长物体在筐内绕腕旋转。
    c.move(above_basket, 10.0, "transfer", tolerance=.012,
           rotation=selected_rotation)
    # 默认先认为抓取保持稳定，后续接触丢失时才写 slip_stage。
    slip_stage = None
    # 转移后检查两只手指是否仍接触目标 body。
    if len(c.finger_contacts(target_body)) != 2:
        # The object may have left the fingers over the intended basket. The
        # final physics evaluation is authoritative; aborting transport here
        # would misreport an otherwise valid drop.
        slip_stage = "transfer"
    elif release_at_clearance:
        # 高窄物体在筐上方直接松爪，避免继续下降时被夹爪挤出。
        # 记录实际释放 TCP；物体从 clearance_z 落下，不再执行下放阶段。
        release_tcp = above_basket.copy()
        stage("transfer")
    else:
        # 普通路径先下放到更低释放点，再检查接触是否保持。
        stage("transfer")
        try:
            # 下放允许 45 mm 跟踪误差，因为物体可能已经和筐壁接触。
            c.move(release_tcp, 4.0, "lower_into_basket", tolerance=.045,
                   rotation=selected_rotation)
            if len(c.finger_contacts(target_body)) != 2:
                slip_stage = "lower_into_basket"
        except RuntimeError as error:
            # Already above the basket centre. Release from clearance instead
            # of aborting because a contact-constrained wrist cannot lower.
            print(f"[lower_into_basket] releasing at clearance: {error}", flush=True)
    # 主动张开夹爪，之后发生的接触消失不再视为抓取失败。
    c.open()
    stage(f"release_{slip_stage}" if slip_stage else "release")
    if release_at_clearance:
        # 直接释放模式等待物体自由落入筐并进入静置。
        c.hold(1.8)
        stage("finished")
        return {
            "grasp_provider": selected.source,
            "grasp_score": selected.score,
            "selected_grasp": selected.as_dict(),
            "grasp_contacts": contacts,
            "slip_stage": slip_stage,
            "grasp_stable_until_release": slip_stage is None,
            "release_mode": "clearance",
            "release_tcp_base": release_tcp.tolist(),
            "object_cloud_offset_base": (
                .5 * (np.quantile(points, .02, axis=0) +
                      np.quantile(points, .98, axis=0)) - selected_tcp).tolist(),
            "failed_attempts": failed_attempts,
            "motions": [vars(result) for result in c.results],
        }
    # 普通物体先下放，再尝试 90 度松爪扭转并垂直撤离。
    # 读取松爪时的实际 TCP，允许扭转在当前位姿上进行。
    current_release = c.tcp_position()
    # 构造目标手腕姿态：保持接近轴，绕局部 Z 旋转 90 度。
    release_twist = selected_rotation @ np.array([
        [0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    try:
        # 扭转失败不致命，释放动作本身已经完成。
        c.move(current_release, 1.0, "release_twist",
               tolerance=.030, rotation=release_twist)
    except RuntimeError as error:
        print(f"[release_twist] skipped: {error}", flush=True)
        release_twist = selected_rotation
    # 在松爪后小幅下压，帮助手指离开物体上表面。
    current_release = c.tcp_position()
    c.move(current_release - np.array([0., 0., .05]), 1.0, "release_drop",
           tolerance=.020, rotation=release_twist)
    # 最后回到筐上方安全高度；该动作失败同样不覆盖最终物理结果。
    release_retreat = above_basket
    try:
        c.move(release_retreat, 2.0, "retreat", tolerance=.020,
               rotation=release_twist)
    except RuntimeError as error:
        # The object has already been released; the final physics evaluation
        # remains authoritative even if the wrist cannot return to clearance.
        print(f"[retreat] skipped after release: {error}", flush=True)
    c.hold(1.8)
    stage("finished")
    return {
        "grasp_provider": selected.source,
        "grasp_score": selected.score,
        "selected_grasp": selected.as_dict(),
        "grasp_contacts": contacts,
        "slip_stage": slip_stage,
        "grasp_stable_until_release": slip_stage is None,
        "release_mode": "lowered",
        "release_tcp_base": release_tcp.tolist(),
        "object_cloud_offset_base": (
            .5 * (np.quantile(points, .02, axis=0) +
                  np.quantile(points, .98, axis=0)) - selected_tcp).tolist(),
        "failed_attempts": failed_attempts,
        "motions": [vars(result) for result in c.results],
    }
