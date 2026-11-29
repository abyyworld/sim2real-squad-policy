from __future__ import annotations
import math
from typing import Any, Iterator
import numpy as np
from .kinematics import HOME_Q, NUM_JOINTS, PAD_HALF_WIDTH_X, PAD_TIP_BOLT_M16, PAD_TIP_BOLT_M30, PAD_TIP_CLOSED, PAD_TIP_NUT_FLAT, PAD_TIP_WASHER, SAFE_STEP_LIMIT, BoundedDampedIK, closest_hex_yaw, compute_safe_delta, down_mat, fk_pose, nearest_pi_yaw, normalize, quat_to_mat, rot_error, site_rot_from_zx, site_rot_from_zy, slerp_rot, wrap_angle
from .scene_interface import FASTENER_GEOM, FIXTURE_BLOCK_TOP_Z, SEAT_LOCAL_GEOM, TRAY_FLOOR_Z, GoalSpec, PartEstimate, SceneEstimate, TemporalSceneFilter, is_part_in_seat, parse_task_goals, select_target_part
StepCommand = tuple[np.ndarray, float, bool]
EMPTY_GRIPPER_THRESH = 0.135

def _extract_proprio(obs: dict[str, Any]) -> dict[str, Any]:
    raw = obs.get('proprio') if isinstance(obs.get('proprio'), dict) else {}
    jp = np.asarray(raw.get('joint_pos', HOME_Q), dtype=np.float64).reshape(-1)
    if jp.size != NUM_JOINTS or not np.all(np.isfinite(jp)):
        jp = HOME_Q.copy()
    jv = np.asarray(raw.get('joint_vel', np.zeros(NUM_JOINTS)), dtype=np.float64).reshape(-1)
    if jv.size != NUM_JOINTS or not np.all(np.isfinite(jv)):
        jv = np.zeros(NUM_JOINTS, dtype=np.float64)
    try:
        grip = float(raw.get('gripper', 1.0))
        if not math.isfinite(grip):
            grip = 1.0
    except (TypeError, ValueError):
        grip = 1.0
    ee_pos_raw = raw.get('ee_pos')
    ee_quat_raw = raw.get('ee_quat')
    if ee_pos_raw is not None and ee_quat_raw is not None:
        ee_pos = np.asarray(ee_pos_raw, dtype=np.float64).reshape(-1)
        ee_quat = np.asarray(ee_quat_raw, dtype=np.float64).reshape(-1)
        if ee_pos.size == 3 and np.all(np.isfinite(ee_pos)) and (ee_quat.size == 4) and np.all(np.isfinite(ee_quat)):
            ee_rot = quat_to_mat(ee_quat)
        else:
            ee_pos, ee_rot = fk_pose(jp)
    else:
        ee_pos, ee_rot = fk_pose(jp)
    return {'joint_pos': jp, 'joint_vel': jv, 'gripper': grip, 'ee_pos': ee_pos, 'ee_rot': ee_rot}

def _min_grip_for_part(part_model: str) -> float:
    if 'washer' in part_model:
        return 0.34
    if 'nut' in part_model:
        return 0.24
    if 'm30' in part_model:
        return 0.19
    return EMPTY_GRIPPER_THRESH

class EpisodeController:

    def __init__(self, first_obs: dict[str, Any]) -> None:
        self.ik = BoundedDampedIK()
        self.goals: list[GoalSpec] = parse_task_goals(first_obs)
        self.tracker = TemporalSceneFilter(window=7)
        proprio = _extract_proprio(first_obs)
        if float(np.max(np.abs(proprio['joint_pos'] - HOME_Q))) < 0.25:
            self.q_target = HOME_Q.copy()
        else:
            self.q_target = proprio['joint_pos'].copy()
        self.obs: dict[str, Any] = first_obs
        self.proprio: dict[str, Any] = proprio
        self.scene: SceneEstimate | None = None
        self.want_vision: bool = True
        self.step_idx: int = 0
        self._decoy_positions: list[np.ndarray] = []
        self._gen: Iterator[StepCommand] = self._run_episode()

    def step(self, obs: dict[str, Any], scene: SceneEstimate | None) -> tuple[np.ndarray, float]:
        self.obs = obs
        self.proprio = _extract_proprio(obs)
        if scene is not None:
            self.scene = scene
            self.tracker.update_fixture(scene)
            if self.step_idx <= 5:
                for p in scene.parts:
                    if (p.role or '').lower() in ('decoy', 'large_bolt', 'bolt_m24') and p.confidence >= 0.5:
                        if not any((float(np.linalg.norm(p.position[:2] - d[:2])) < 0.04 for d in self._decoy_positions)):
                            self._decoy_positions.append(p.position.copy())
        self.step_idx += 1
        try:
            dq, grip, want_vis = next(self._gen)
        except StopIteration:
            dq = np.zeros(NUM_JOINTS, dtype=np.float64)
            grip = 0.8
            want_vis = False
        self.want_vision = bool(want_vis)
        return (dq, float(np.clip(grip, 0.0, 1.0)))

    def _emit_toward(self, q_goal: np.ndarray, grip: float, *, max_step: float=SAFE_STEP_LIMIT, want_vision: bool=False) -> StepCommand:
        dq, q_next = compute_safe_delta(self.q_target, q_goal, max_step=max_step)
        self.q_target = q_next
        return (dq, float(np.clip(grip, 0.0, 1.0)), want_vision)

    def _emit_hold(self, grip: float, *, want_vision: bool=False) -> StepCommand:
        return (np.zeros(NUM_JOINTS, dtype=np.float64), float(np.clip(grip, 0.0, 1.0)), want_vision)

    def _cur_ee_yaw(self) -> float:
        R = self.proprio['ee_rot']
        return math.atan2(float(R[1, 0]), float(R[0, 0]))

    def _cur_y_yaw(self) -> float:
        R = self.proprio['ee_rot']
        return math.atan2(float(R[1, 1]), float(R[0, 1]))

    def _move_joint(self, q_goal: np.ndarray, grip: float, *, max_step: float=SAFE_STEP_LIMIT, settle: int=2, tol: float=0.01, max_steps: int=180, want_vision: bool=False) -> Iterator[StepCommand]:
        q_goal = np.asarray(q_goal, dtype=np.float64)
        for _ in range(max_steps):
            if float(np.max(np.abs(q_goal - self.q_target))) <= 0.0002:
                break
            yield self._emit_toward(q_goal, grip, max_step=max_step, want_vision=want_vision)
        for _ in range(settle):
            yield self._emit_toward(q_goal, grip, max_step=max_step, want_vision=want_vision)
            err = float(np.max(np.abs(self.proprio['joint_pos'] - q_goal)))
            vel = float(np.max(np.abs(self.proprio['joint_vel'])))
            if err < tol and vel < 0.06:
                break

    def _move_cartesian(self, pos_goal: np.ndarray, rot_goal: np.ndarray, grip: float, *, pos_speed: float=0.018, rot_speed: float=0.14, max_step: float=SAFE_STEP_LIMIT, settle: int=2, tol: float=0.01, wrist_up: bool=False, want_vision: bool=False) -> Iterator[StepCommand]:
        pos_goal = np.asarray(pos_goal, dtype=np.float64)
        rot_goal = np.asarray(rot_goal, dtype=np.float64)
        pos0, rot0 = fk_pose(self.q_target)
        dist = float(np.linalg.norm(pos_goal - pos0))
        ang = float(np.linalg.norm(rot_error(rot0, rot_goal)))
        n_seg = max(1, int(math.ceil(max(dist / pos_speed, ang / rot_speed))))
        q_prev = self.q_target.copy()
        for i in range(1, n_seg + 1):
            t = i / n_seg
            p_t = pos0 + t * (pos_goal - pos0)
            r_t = slerp_rot(rot0, rot_goal, t)
            q_t = self.ik.solve(p_t, r_t, q_prev, wrist_up=wrist_up).q
            q_prev = q_t
            for _ in range(35):
                if float(np.max(np.abs(q_t - self.q_target))) <= 0.0002:
                    break
                yield self._emit_toward(q_t, grip, max_step=max_step, want_vision=want_vision)
        for _ in range(settle):
            yield self._emit_toward(q_prev, grip, max_step=max_step, want_vision=want_vision)
            err = float(np.max(np.abs(self.proprio['joint_pos'] - q_prev)))
            vel = float(np.max(np.abs(self.proprio['joint_vel'])))
            if err < tol and vel < 0.05:
                break

    def _grip_hold(self, grip: float, *, steps: int=14, early_stop: bool=True, want_vision: bool=False) -> Iterator[StepCommand]:
        prev_g = self.proprio['gripper']
        still = 0
        for i in range(steps):
            wv = want_vision and i == steps - 1
            yield self._emit_hold(grip, want_vision=wv)
            cur_g = self.proprio['gripper']
            if early_stop and i >= 6 and (abs(cur_g - prev_g) < 0.0025):
                still += 1
                if still >= 3:
                    break
            else:
                still = 0
            prev_g = cur_g

    def _ensure_safe_height(self, min_z: float, grip: float, *, wrist_up: bool=False) -> Iterator[StepCommand]:
        cur_p, cur_r = fk_pose(self.q_target)
        if cur_p[2] < min_z:
            yield from self._move_cartesian(np.array([cur_p[0], cur_p[1], min_z + 0.02], dtype=np.float64), cur_r, grip, pos_speed=0.024, settle=1, wrist_up=wrist_up)

    def _move_to_vantage(self, grip: float=0.75) -> Iterator[StepCommand]:
        cur_p, _ = fk_pose(self.q_target)
        if cur_p[2] < 0.28:
            yield from self._ensure_safe_height(0.28, grip)
        vantage_pos = np.array([0.62, 0.14, 0.34], dtype=np.float64)
        vantage_rot = down_mat(0.0)
        q_v = self.ik.solve(vantage_pos, vantage_rot, HOME_Q).q
        q_cur = self.q_target.copy()
        if q_cur[4] * q_v[4] < 0.0:
            q_mid = 0.5 * (q_cur + q_v)
            q_mid[1] = min(float(q_mid[1]), -1.55)
            q_mid[2] = min(float(q_mid[2]), 1.75)
            yield from self._move_joint(q_mid, grip, settle=0, want_vision=False)
        yield from self._move_joint(q_v, grip, settle=2, want_vision=False)
        yield self._emit_hold(grip, want_vision=True)

    def _select(self, goal: GoalSpec, *, min_confidence: float=0.25, ignore_seated: bool=True) -> PartEstimate | None:
        if self.scene is None:
            return None
        return select_target_part(self.scene, goal, min_confidence=min_confidence, ignore_seated=ignore_seated, exclude_positions=self._decoy_positions)

    def _observe_target(self, goal: GoalSpec, *, grip: float=0.75, min_samples: int=1, max_wait: int=5) -> Iterator[StepCommand]:
        for _ in range(max_wait):
            cand = self._select(goal)
            if cand is not None:
                self.tracker.update_part(cand)
                if self.tracker.part_count >= min_samples:
                    return
            yield self._emit_hold(grip, want_vision=True)

    def _get_filtered_fixture(self) -> tuple[dict[str, np.ndarray], float, np.ndarray]:
        if self.scene is None:
            from .scene_interface import normalize_scene
            return self.tracker.filtered_fixture(normalize_scene({}))
        return self.tracker.filtered_fixture(self.scene)

    def _clear_table_spot(self, exclude_xy: np.ndarray | None=None) -> np.ndarray:
        others: list[np.ndarray] = []
        if self.scene is not None:
            for p in self.scene.parts:
                if exclude_xy is not None and float(np.linalg.norm(p.position[:2] - exclude_xy)) < 0.03:
                    continue
                others.append(p.position[:2])
        best_xy = np.array([0.66, -0.22], dtype=np.float64)
        best_score = -1000000000.0
        for x in np.linspace(0.56, 0.84, 8):
            for y in np.linspace(-0.34, -0.14, 7):
                p = np.array([x, y], dtype=np.float64)
                if math.hypot(x, y) > 0.95:
                    continue
                d_fix = self.scene.fixture_distance(p) if self.scene is not None else 0.12
                if d_fix < 0.075:
                    continue
                d_oth = min((float(np.linalg.norm(p - o)) for o in others), default=1.0)
                score = min(d_fix, d_oth) - 0.1 * float(np.linalg.norm(p - np.array([0.7, -0.22])))
                if score > best_score:
                    best_score = score
                    best_xy = p
        return best_xy

    def _hover_and_descend_with_nudge_watch(self, goal: GoalSpec, compute_grasp_fn, *, attempt: int=0) -> Iterator[StepCommand]:
        part = self.tracker.filtered_part()
        assert part is not None
        seats, fyaw, _ = self._get_filtered_fixture()
        ref_yaw = self._cur_ee_yaw()
        grasp_pos, grasp_rot, g_open, hover_z, meta = compute_grasp_fn(part, seats, fyaw, ref_yaw)
        retry_offsets = (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -0.002]), np.array([0.004, 0.0, -0.002]), np.array([-0.004, 0.004, -0.002]))
        r_off = retry_offsets[attempt % len(retry_offsets)]
        yield from self._ensure_safe_height(max(0.24, hover_z - 0.02), g_open)
        hover_pos = np.array([grasp_pos[0], grasp_pos[1], hover_z], dtype=np.float64)
        q_hover = self.ik.solve(hover_pos, grasp_rot, self.q_target).q
        yield from self._move_joint(q_hover, g_open, settle=2, want_vision=False)
        yield self._emit_hold(g_open, want_vision=True)
        self.tracker.reset_part()
        yield from self._observe_target(goal, grip=g_open, min_samples=1, max_wait=3)
        refined = self.tracker.filtered_part()
        if refined is not None and refined.confidence >= 0.45:
            if float(np.linalg.norm(refined.position[:2] - part.position[:2])) < 0.08 or refined.confidence >= 0.65:
                part = refined
        seats, fyaw, _ = self._get_filtered_fixture()
        grasp_pos, grasp_rot, g_open, hover_z, meta = compute_grasp_fn(part, seats, fyaw, self._cur_ee_yaw())
        grasp_pos = grasp_pos + r_off
        cur_p, _ = fk_pose(self.q_target)
        if float(np.linalg.norm(grasp_pos[:2] - cur_p[:2])) > 0.004:
            hover_pos = np.array([grasp_pos[0], grasp_pos[1], hover_z], dtype=np.float64)
            yield from self._move_cartesian(hover_pos, grasp_rot, g_open, pos_speed=0.02, settle=2, want_vision=False)
        nudge_recoveries = 0
        while True:
            pos0, rot0 = fk_pose(self.q_target)
            dist = float(np.linalg.norm(grasp_pos - pos0))
            n_seg = max(1, int(math.ceil(dist / 0.014)))
            mid_seg = max(1, n_seg // 3)
            q_prev = self.q_target.copy()
            nudged = False
            checked_mid = False
            for i in range(1, n_seg + 1):
                t = i / n_seg
                p_t = pos0 + t * (grasp_pos - pos0)
                r_t = slerp_rot(rot0, grasp_rot, t)
                q_t = self.ik.solve(p_t, r_t, q_prev).q
                q_prev = q_t
                do_check_now = not checked_mid and i == mid_seg and (p_t[2] > grasp_pos[2] + 0.045) and (nudge_recoveries < 2)
                for k_step in range(25):
                    if float(np.max(np.abs(q_t - self.q_target))) <= 0.0002:
                        break
                    req_vis = do_check_now and k_step == 0
                    yield self._emit_toward(q_t, g_open, max_step=0.042, want_vision=req_vis)
                    if do_check_now and k_step == 1:
                        checked_mid = True
                        live = self._select(goal, min_confidence=0.6)
                        if live is not None:
                            shift = float(np.linalg.norm(live.position[:2] - part.position[:2]))
                            if shift > 0.025 and live.confidence >= 0.65:
                                nudged = True
                                nudge_recoveries += 1
                                break
                if nudged:
                    break
            if not nudged:
                for _ in range(4):
                    yield self._emit_toward(q_prev, g_open, max_step=0.035, want_vision=False)
                    err = float(np.max(np.abs(self.proprio['joint_pos'] - q_prev)))
                    vel = float(np.max(np.abs(self.proprio['joint_vel'])))
                    if err < 0.008 and vel < 0.04:
                        break
                break
            cur_p, cur_r = fk_pose(self.q_target)
            yield from self._move_cartesian(np.array([cur_p[0], cur_p[1], hover_z], dtype=np.float64), cur_r, g_open, pos_speed=0.025, settle=1, want_vision=False)
            yield self._emit_hold(g_open, want_vision=True)
            self.tracker.reset_part()
            yield from self._observe_target(goal, grip=g_open, min_samples=1, max_wait=4)
            updated = self.tracker.filtered_part()
            if updated is not None:
                part = updated
            seats, fyaw, _ = self._get_filtered_fixture()
            grasp_pos, grasp_rot, g_open, hover_z, meta = compute_grasp_fn(part, seats, fyaw, self._cur_ee_yaw())
            hover_pos = np.array([grasp_pos[0], grasp_pos[1], hover_z], dtype=np.float64)
            yield from self._move_cartesian(hover_pos, grasp_rot, g_open, pos_speed=0.022, settle=2, want_vision=False)
        meta = dict(meta)
        meta['part'] = part
        meta['grasp_ee_pos'] = self.proprio['ee_pos'].copy()
        meta['grasp_rot'] = grasp_rot.copy()
        self._last_grasp_meta = meta

    def _compute_tray_grasp(self, goal: GoalSpec, part: PartEstimate, seats: dict[str, np.ndarray], fyaw: float, ref_yaw: float) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
        pos = part.position
        if goal.part_kind == 'washer':
            geom = FASTENER_GEOM['washer_m30']
            grasp_yaw = nearest_pi_yaw(fyaw, ref_yaw)
            z_tip = max(float(pos[2]) - 0.5 * geom['thickness'], 0.0) + PAD_TIP_WASHER + 0.0015
            grasp_pos = np.array([float(pos[0]), float(pos[1]), z_tip], dtype=np.float64)
            return (grasp_pos, down_mat(grasp_yaw), 0.82, 0.24, {'mode': 'washer', 'grasp_yaw': grasp_yaw})
        geom = FASTENER_GEOM.get(goal.part_model, FASTENER_GEOM['bolt_m30x60'])
        mode = part.pose_hint
        if mode == 'standing':
            grasp_yaw = nearest_pi_yaw(fyaw + math.pi / 2.0, ref_yaw)
            z_tip = geom['head_height'] + 0.015 + PAD_TIP_BOLT_M30
            grasp_pos = np.array([float(pos[0]), float(pos[1]), z_tip], dtype=np.float64)
            return (grasp_pos, down_mat(grasp_yaw), 0.65, 0.27, {'mode': 'standing', 'grasp_yaw': grasp_yaw})
        if mode == 'leaning':
            ax_xy = part.axis[:2]
            if float(np.linalg.norm(ax_xy)) > 0.15:
                wall_in = np.array([-math.sin(fyaw), math.cos(fyaw)], dtype=np.float64)
                dir_xy = ax_xy / float(np.linalg.norm(ax_xy))
                if float(np.dot(dir_xy, wall_in)) < 0.0:
                    dir_xy = -dir_xy
                grasp_yaw = math.atan2(float(dir_xy[1]), float(dir_xy[0]))
            else:
                grasp_yaw = math.atan2(math.cos(fyaw), -math.sin(fyaw))
            z_tip = max(float(pos[2]) - 0.01, 0.022) + PAD_TIP_BOLT_M30
            grasp_pos = np.array([float(pos[0]), float(pos[1]), z_tip], dtype=np.float64)
            return (grasp_pos, down_mat(grasp_yaw), 0.65, 0.27, {'mode': 'leaning', 'grasp_yaw': grasp_yaw})
        ax_xy = part.axis[:2]
        if float(np.linalg.norm(ax_xy)) > 0.15:
            bolt_yaw = math.atan2(float(ax_xy[1]), float(ax_xy[0]))
        else:
            bolt_yaw = part.yaw
        grasp_yaw = nearest_pi_yaw(bolt_yaw, ref_yaw)
        p_shank = pos.copy()
        if part.axis_directed:
            p_shank = pos + 0.003 * part.axis
        z_tip = max(float(p_shank[2]) - 0.5 * geom['diameter'], 0.004) + PAD_TIP_BOLT_M30
        grasp_pos = np.array([float(p_shank[0]), float(p_shank[1]), z_tip], dtype=np.float64)
        return (grasp_pos, down_mat(grasp_yaw), 0.65, 0.25, {'mode': 'lying', 'grasp_yaw': grasp_yaw, 'bolt_yaw': bolt_yaw})

    def _execute_tray_goal(self, goal: GoalSpec) -> Iterator[StepCommand]:
        max_attempts = 4
        min_grip = _min_grip_for_part(goal.part_model)
        for attempt in range(max_attempts):
            self.tracker.reset_part()
            if attempt > 0:
                yield from self._move_to_vantage(grip=0.75)
            yield from self._observe_target(goal, grip=0.75, min_samples=1, max_wait=3)
            if self.tracker.filtered_part() is None:
                yield from self._move_to_vantage(grip=0.75)
                yield from self._observe_target(goal, grip=0.75, min_samples=1, max_wait=4)
            part = self.tracker.filtered_part()
            if part is None:
                if self.scene is not None:
                    all_kind = [p for p in self.scene.parts if p.kind == goal.part_kind]
                    if all_kind and all((is_part_in_seat(p, goal.seat_id, self.scene) for p in all_kind)):
                        return
                continue
            yield from self._hover_and_descend_with_nudge_watch(goal, lambda p, s, fy, ry: self._compute_tray_grasp(goal, p, s, fy, ry), attempt=attempt)
            meta = self._last_grasp_meta
            mode = meta['mode']
            close_steps = 16 if goal.part_kind == 'washer' else 14
            yield from self._grip_hold(0.0, steps=close_steps, early_stop=True, want_vision=False)
            cur_p, cur_r = fk_pose(self.q_target)
            lift_z = 0.26 if goal.part_kind == 'washer' else 0.295
            yield from self._move_cartesian(np.array([cur_p[0], cur_p[1], lift_z], dtype=np.float64), cur_r, 0.0, pos_speed=0.026, settle=1)
            g_now = self.proprio['gripper']
            if g_now < min_grip or g_now > 0.78:
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue
            seats, fyaw, _ = self._get_filtered_fixture()
            tray_xyz = seats['tray']
            cur_yaw = self._cur_ee_yaw()
            if goal.part_kind == 'bolt' and mode == 'lying':
                place_yaw = nearest_pi_yaw(fyaw + math.pi / 2.0, cur_yaw)
            else:
                place_yaw = cur_yaw
            place_rot = down_mat(place_yaw)
            above_tray = np.array([float(tray_xyz[0]), float(tray_xyz[1]), lift_z], dtype=np.float64)
            yield from self._move_cartesian(above_tray, place_rot, 0.0, pos_speed=0.028, rot_speed=0.18, settle=2)
            if self.proprio['gripper'] < min_grip:
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue
            if goal.part_kind == 'washer':
                drop_z = TRAY_FLOOR_Z + 0.006 + PAD_TIP_WASHER
            elif mode == 'standing':
                drop_z = TRAY_FLOOR_Z + 0.036 + PAD_TIP_BOLT_M30
            elif mode == 'leaning':
                drop_z = TRAY_FLOOR_Z + 0.032 + PAD_TIP_BOLT_M30
            else:
                drop_z = TRAY_FLOOR_Z + 0.018 + PAD_TIP_BOLT_M30
            lower_pos = np.array([float(tray_xyz[0]), float(tray_xyz[1]), drop_z], dtype=np.float64)
            yield from self._move_cartesian(lower_pos, place_rot, 0.0, pos_speed=0.018, max_step=0.04, settle=2)
            g_rel = 0.82 if goal.part_kind == 'washer' else 0.72
            yield from self._grip_hold(g_rel, steps=10, early_stop=True, want_vision=False)
            retract_pos = np.array([float(tray_xyz[0]), float(tray_xyz[1]), lift_z], dtype=np.float64)
            yield from self._move_cartesian(retract_pos, place_rot, g_rel, pos_speed=0.028, settle=1, want_vision=False)
            for i in range(10):
                yield self._emit_hold(g_rel, want_vision=i == 8)
            still_out = self._select(goal, min_confidence=0.6, ignore_seated=True)
            if still_out is not None:
                continue
            return

    def _unlean_bolt(self, part: PartEstimate, fyaw: float) -> Iterator[StepCommand]:
        pos = part.position
        axis = part.axis.copy()
        w_out = np.array([math.sin(fyaw), -math.cos(fyaw), 0.0], dtype=np.float64)
        if float(axis[2]) > 0.0:
            axis = -axis
        if float(np.linalg.norm(axis)) < 1e-06:
            axis = normalize(np.array([0.5 * w_out[0], 0.5 * w_out[1], -0.866], dtype=np.float64))
        else:
            axis = normalize(axis)
        p_grasp = pos - 0.002 * axis
        x_site = axis
        z_site = normalize(-w_out - float(np.dot(-w_out, x_site)) * x_site)
        y_site = np.cross(z_site, x_site)
        rot_grasp = np.column_stack([x_site, y_site, z_site])
        p_site_grasp = p_grasp - 0.129 * z_site
        p_site_pre = p_site_grasp - 0.075 * z_site + np.array([0.0, 0.0, 0.03], dtype=np.float64)
        grip_open = 0.46
        yield from self._ensure_safe_height(0.24, grip_open)
        q_pre = self.ik.solve(p_site_pre, rot_grasp, self.q_target).q
        yield from self._move_joint(q_pre, grip_open, settle=3)
        yield from self._move_cartesian(p_site_grasp, rot_grasp, grip_open, pos_speed=0.012, settle=3)
        yield from self._grip_hold(0.0, steps=14, early_stop=True)
        p_pull = p_site_grasp - 0.07 * z_site + np.array([0.0, 0.0, 0.095], dtype=np.float64)
        yield from self._move_cartesian(p_pull, rot_grasp, 0.0, pos_speed=0.018, settle=1)
        if self.proprio['gripper'] < EMPTY_GRIPPER_THRESH:
            yield from self._grip_hold(0.55, steps=8, early_stop=True, want_vision=True)
            yield from self._ensure_safe_height(0.26, 0.55)
            return
        drop_xy = self._clear_table_spot(exclude_xy=pos[:2])
        rot_flat = site_rot_from_zx(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        p_above = np.array([float(drop_xy[0]), float(drop_xy[1]), 0.25], dtype=np.float64)
        q_above = self.ik.solve(p_above, rot_flat, self.q_target).q
        yield from self._move_joint(q_above, 0.0, settle=2)
        p_drop = np.array([float(drop_xy[0]), float(drop_xy[1]), 0.146], dtype=np.float64)
        yield from self._move_cartesian(p_drop, rot_flat, 0.0, pos_speed=0.015, settle=3)
        yield from self._grip_hold(0.55, steps=10, early_stop=True)
        yield from self._move_cartesian(p_above, rot_flat, 0.55, pos_speed=0.025, settle=1, want_vision=False)
        yield from self._grip_hold(0.55, steps=6, early_stop=False, want_vision=True)

    def _compute_lying_m16_grasp(self, part: PartEstimate, seats: dict[str, np.ndarray], fyaw: float, ref_yaw: float) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
        pos = part.position
        ax_xy = np.array([float(part.axis[0]), float(part.axis[1]), 0.0], dtype=np.float64)
        if float(np.linalg.norm(ax_xy)) < 0.0001:
            ax_xy = np.array([math.cos(part.yaw), math.sin(part.yaw), 0.0], dtype=np.float64)
        else:
            ax_xy = normalize(ax_xy)
        d_along = 0.004
        p_grasp = pos + d_along * ax_xy
        rot_grasp = site_rot_from_zx(np.array([0.0, 0.0, -1.0]), -ax_xy)
        z_grasp = max(0.002, float(pos[2]) - 0.008) + PAD_TIP_BOLT_M16
        grasp_pos = np.array([float(p_grasp[0]), float(p_grasp[1]), z_grasp], dtype=np.float64)
        hover_z = max(0.27, z_grasp + 0.12)
        return (grasp_pos, rot_grasp, 0.5, hover_z, {'d_along': d_along, 'axis_xy': ax_xy})

    def _contact_descend_bolt(self, s_pre: np.ndarray, s_ins: np.ndarray, rot_insert: np.ndarray) -> Iterator[StepCommand]:
        offsets = ((0.0, 0.0), (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005), (0.006, 0.006), (-0.006, -0.006), (0.006, -0.006), (-0.006, 0.006))
        for idx, (ox, oy) in enumerate(offsets):
            p_start = s_pre + np.array([ox, oy, 0.0], dtype=np.float64)
            p_end = s_ins + np.array([ox, oy, 0.0], dtype=np.float64)
            if idx > 0:
                cur_p, _ = fk_pose(self.q_target)
                p_lift = np.array([cur_p[0], cur_p[1], max(float(cur_p[2]) + 0.014, float(s_pre[2]) - 0.006)])
                yield from self._move_cartesian(p_lift, rot_insert, 0.0, pos_speed=0.016, max_step=0.035, settle=1, wrist_up=True)
                yield from self._move_cartesian(np.array([p_start[0], p_start[1], p_lift[2]]), rot_insert, 0.0, pos_speed=0.016, max_step=0.035, settle=2, wrist_up=True)
            pos0, rot0 = fk_pose(self.q_target)
            dist = float(np.linalg.norm(p_end - pos0))
            n_seg = max(1, int(math.ceil(dist / 0.006)))
            q_prev = self.q_target.copy()
            stall_steps = 0
            stalled = False
            for i in range(1, n_seg + 1):
                t = i / n_seg
                p_t = pos0 + t * (p_end - pos0)
                r_t = slerp_rot(rot0, rot_insert, t)
                q_t = self.ik.solve(p_t, r_t, q_prev, wrist_up=True).q
                q_prev = q_t
                for _ in range(30):
                    if float(np.max(np.abs(q_t - self.q_target))) <= 0.0002:
                        break
                    yield self._emit_toward(q_t, 0.0, max_step=0.03, want_vision=False)
                    cmd_p, _ = fk_pose(self.q_target)
                    z_lag = float(self.proprio['ee_pos'][2] - cmd_p[2])
                    if z_lag > 0.0075 and cmd_p[2] > p_end[2] + 0.008:
                        stall_steps += 1
                        if stall_steps >= 6:
                            stalled = True
                            break
                    else:
                        stall_steps = max(0, stall_steps - 1)
                if stalled:
                    break
            if not stalled:
                for _ in range(5):
                    yield self._emit_toward(q_prev, 0.0, max_step=0.025, want_vision=False)
                    err = float(np.max(np.abs(self.proprio['joint_pos'] - q_prev)))
                    vel = float(np.max(np.abs(self.proprio['joint_vel'])))
                    if err < 0.008 and vel < 0.04:
                        break
                return

    def _execute_bolt_hole_goal(self, goal: GoalSpec) -> Iterator[StepCommand]:
        geom = FASTENER_GEOM.get(goal.part_model, FASTENER_GEOM['bolt_m16x50'])
        seat_geom = SEAT_LOCAL_GEOM.get(goal.seat_id, SEAT_LOCAL_GEOM['bore_m16'])
        min_grip = _min_grip_for_part(goal.part_model)
        for attempt in range(3):
            self.tracker.reset_part()
            if attempt > 0:
                yield from self._move_to_vantage(grip=0.55)
            yield from self._observe_target(goal, grip=0.55, min_samples=1, max_wait=3)
            if self.tracker.filtered_part() is None:
                yield from self._move_to_vantage(grip=0.55)
                yield from self._observe_target(goal, grip=0.55, min_samples=1, max_wait=4)
            part = self.tracker.filtered_part()
            if part is None:
                return
            seats, fyaw, _ = self._get_filtered_fixture()
            if part.pose_hint in ('leaning', 'standing'):
                yield from self._unlean_bolt(part, fyaw)
                self.tracker.reset_part()
                yield from self._observe_target(goal, grip=0.55, min_samples=1, max_wait=4)
                part = self.tracker.filtered_part()
                if part is None:
                    continue
                seats, fyaw, _ = self._get_filtered_fixture()
            yield from self._hover_and_descend_with_nudge_watch(goal, self._compute_lying_m16_grasp, attempt=attempt)
            meta = self._last_grasp_meta
            d_along = float(meta['d_along'])
            ee_at_grasp = meta['grasp_ee_pos']
            yield from self._grip_hold(0.0, steps=14, early_stop=True)
            cur_p, cur_r = fk_pose(self.q_target)
            yield from self._move_cartesian(np.array([cur_p[0], cur_p[1], 0.28], dtype=np.float64), cur_r, 0.0, pos_speed=0.024, settle=2)
            if self.proprio['gripper'] < min_grip or self.proprio['gripper'] > 0.65:
                yield from self._grip_hold(0.55, steps=8, early_stop=True, want_vision=True)
                continue
            seats, fyaw, _ = self._get_filtered_fixture()
            seat_xyz = seats[goal.seat_id]
            top_z = float(seat_geom['top_z'])
            z_s_held = float(np.clip(ee_at_grasp[2] - 0.0103, 0.12, 0.138))
            p_s_b = np.array([d_along, 0.0, z_s_held], dtype=np.float64)
            approach_xy = np.array([math.cos(fyaw), math.sin(fyaw), 0.0], dtype=np.float64)
            rot_insert = site_rot_from_zx(approach_xy, np.array([0.0, 0.0, -1.0]))
            offset_s_to_b = rot_insert @ p_s_b
            pad_z_drop = abs(float(rot_insert[2, 0])) * PAD_HALF_WIDTH_X + abs(float(rot_insert[2, 1])) * 0.012 + max(0.0, -float(rot_insert[2, 2])) * PAD_TIP_BOLT_M16
            min_site_z = top_z + 0.002 + pad_z_drop
            b_pre = np.array([float(seat_xyz[0]), float(seat_xyz[1]), top_z + 0.025 - geom['tip_x']])
            s_pre = b_pre - offset_s_to_b
            corner = geom['across_flats'] / math.sqrt(3.0)
            head_sink = float(np.clip(0.5 * seat_geom['diameter'] + seat_geom['chamfer'] - corner, 0.0, seat_geom['chamfer']))
            b_seated_z = top_z - head_sink - geom['under_head_x']
            s_ins_z = max(min_site_z, b_seated_z - float(offset_s_to_b[2]) + 0.002)
            s_ins = np.array([float(seat_xyz[0]) - float(offset_s_to_b[0]), float(seat_xyz[1]) - float(offset_s_to_b[1]), s_ins_z], dtype=np.float64)
            q_ins_ref = self.ik.solve(s_ins, rot_insert, self.q_target, wrist_up=True).q
            q_pre_ref = self.ik.solve(s_pre, rot_insert, q_ins_ref, wrist_up=True).q
            s_transit = np.array([s_pre[0], s_pre[1], 0.275], dtype=np.float64)
            q_transit = self.ik.solve(s_transit, rot_insert, q_pre_ref, wrist_up=True).q
            q_cur = self.q_target.copy()
            if q_cur[4] * q_transit[4] < 0.0:
                q_mid = 0.5 * (q_cur + q_transit)
                q_mid[1] = min(float(q_mid[1]), -1.55)
                q_mid[2] = min(float(q_mid[2]), 1.75)
                yield from self._move_joint(q_mid, 0.0, settle=0)
            yield from self._move_joint(q_transit, 0.0, settle=2)
            yield from self._move_cartesian(s_pre, rot_insert, 0.0, pos_speed=0.016, settle=3, wrist_up=True)
            yield from self._contact_descend_bolt(s_pre, s_ins, rot_insert)
            yield from self._grip_hold(0.65, steps=12, early_stop=True)
            yield from self._move_cartesian(s_transit, rot_insert, 0.65, pos_speed=0.025, settle=1, wrist_up=True)
            yield from self._move_to_vantage(grip=0.65)
            still_out = self._select(goal, min_confidence=0.6, ignore_seated=True)
            if still_out is not None and float(still_out.position[1]) < 0.05:
                continue
            return

    def _tip_edge_nut(self, part: PartEstimate) -> Iterator[StepCommand]:
        pos = part.position
        n_ax = np.array([float(part.axis[0]), float(part.axis[1]), 0.0], dtype=np.float64)
        if float(np.linalg.norm(n_ax)) < 0.0001:
            n_ax = np.array([math.cos(part.yaw), math.sin(part.yaw), 0.0], dtype=np.float64)
        else:
            n_ax = normalize(n_ax)
        others = []
        if self.scene is not None:
            for p in self.scene.parts:
                if float(np.linalg.norm(p.position[:2] - pos[:2])) > 0.03:
                    others.append(p.position[:2])
        best_dir = -n_ax
        best_score = -1000000000.0
        for sign in (-1.0, 1.0):
            d = sign * n_ax
            cand = pos[:2] + 0.05 * d[:2]
            in_bounds = 0.48 <= cand[0] <= 0.98 and -0.36 <= cand[1] <= -0.08 and (math.hypot(float(cand[0]), float(cand[1])) <= 0.99)
            d_fix = self.scene.fixture_distance(cand) if self.scene is not None else 0.12
            d_oth = min((float(np.linalg.norm(cand - o)) for o in others), default=1.0)
            score = (10.0 if in_bounds else 0.0) + min(d_fix, d_oth) - 0.5 * abs(float(cand[0]) - 0.85)
            if score > best_score:
                best_score = score
                best_dir = d
        rot_push = site_rot_from_zx(np.array([0.0, 0.0, -1.0]), best_dir)
        z_site = 0.036 + PAD_TIP_CLOSED
        p_start = np.array([pos[0] - 0.048 * best_dir[0], pos[1] - 0.048 * best_dir[1], z_site], dtype=np.float64)
        p_end = np.array([pos[0] + 0.038 * best_dir[0], pos[1] + 0.038 * best_dir[1], z_site], dtype=np.float64)
        p_hover = np.array([p_start[0], p_start[1], 0.25], dtype=np.float64)
        yield from self._ensure_safe_height(0.24, 0.0)
        q_hover = self.ik.solve(p_hover, rot_push, self.q_target).q
        yield from self._move_joint(q_hover, 0.0, settle=2)
        yield from self._move_cartesian(p_start, rot_push, 0.0, pos_speed=0.02, settle=2)
        yield from self._move_cartesian(p_end, rot_push, 0.0, pos_speed=0.015, settle=2)
        yield from self._move_cartesian(np.array([p_end[0], p_end[1], 0.26], dtype=np.float64), rot_push, 0.72, pos_speed=0.025, settle=1, want_vision=False)
        yield from self._grip_hold(0.72, steps=10, early_stop=False, want_vision=True)

    def _compute_flat_nut_grasp(self, part: PartEstimate, seats: dict[str, np.ndarray], fyaw: float, ref_yaw: float) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
        pos = part.position
        cur_y_yaw = self._cur_y_yaw()
        grasp_y_yaw = closest_hex_yaw(cur_y_yaw, part.yaw)
        y_site = np.array([math.cos(grasp_y_yaw), math.sin(grasp_y_yaw), 0.0], dtype=np.float64)
        rot_grasp = site_rot_from_zy(np.array([0.0, 0.0, -1.0]), y_site)
        z_grasp = 0.0145 + PAD_TIP_NUT_FLAT
        grasp_pos = np.array([float(pos[0]), float(pos[1]), z_grasp], dtype=np.float64)
        return (grasp_pos, rot_grasp, 0.78, 0.25, {'grasp_y_yaw': grasp_y_yaw})

    def _contact_descend_nut(self, s_pre: np.ndarray, s_place: np.ndarray, des_y_yaw: float) -> Iterator[StepCommand]:
        trials = ((0.0, 0.0, 0.0), (0.0, 0.0, math.radians(7.0)), (0.0, 0.0, math.radians(-7.0)), (0.0035, 0.0, 0.0), (-0.0035, 0.0, 0.0), (0.0, 0.0035, 0.0), (0.0, -0.0035, 0.0), (0.0, 0.0, math.radians(14.0)), (0.0, 0.0, math.radians(-14.0)))
        for idx, (ox, oy, dyaw) in enumerate(trials):
            y_yaw = des_y_yaw + dyaw
            y_site = np.array([math.cos(y_yaw), math.sin(y_yaw), 0.0], dtype=np.float64)
            rot_place = site_rot_from_zy(np.array([0.0, 0.0, -1.0]), y_site)
            p_end = s_place + np.array([ox, oy, 0.0], dtype=np.float64)
            if idx > 0:
                cur_p, _ = fk_pose(self.q_target)
                p_lift = np.array([cur_p[0], cur_p[1], max(float(cur_p[2]) + 0.01, float(s_place[2]) + 0.015)])
                yield from self._move_cartesian(p_lift, rot_place, 0.0, pos_speed=0.016, max_step=0.035, settle=1)
                yield from self._move_cartesian(np.array([p_end[0], p_end[1], p_lift[2]]), rot_place, 0.0, pos_speed=0.016, max_step=0.035, settle=2)
            pos0, rot0 = fk_pose(self.q_target)
            dist = float(np.linalg.norm(p_end - pos0))
            n_seg = max(1, int(math.ceil(dist / 0.006)))
            q_prev = self.q_target.copy()
            stall_steps = 0
            stalled = False
            for i in range(1, n_seg + 1):
                t = i / n_seg
                p_t = pos0 + t * (p_end - pos0)
                r_t = slerp_rot(rot0, rot_place, t)
                q_t = self.ik.solve(p_t, r_t, q_prev).q
                q_prev = q_t
                for _ in range(30):
                    if float(np.max(np.abs(q_t - self.q_target))) <= 0.0002:
                        break
                    yield self._emit_toward(q_t, 0.0, max_step=0.03, want_vision=False)
                    cmd_p, _ = fk_pose(self.q_target)
                    z_lag = float(self.proprio['ee_pos'][2] - cmd_p[2])
                    if z_lag > 0.0055 and cmd_p[2] > p_end[2] + 0.004:
                        stall_steps += 1
                        if stall_steps >= 6:
                            stalled = True
                            break
                    else:
                        stall_steps = max(0, stall_steps - 1)
                if stalled:
                    break
            if not stalled:
                for _ in range(5):
                    yield self._emit_toward(q_prev, 0.0, max_step=0.025, want_vision=False)
                    err = float(np.max(np.abs(self.proprio['joint_pos'] - q_prev)))
                    vel = float(np.max(np.abs(self.proprio['joint_vel'])))
                    if err < 0.008 and vel < 0.04:
                        break
                return

    def _execute_nut_pocket_goal(self, goal: GoalSpec) -> Iterator[StepCommand]:
        seat_geom = SEAT_LOCAL_GEOM.get(goal.seat_id, SEAT_LOCAL_GEOM['hex_m30'])
        min_grip = _min_grip_for_part(goal.part_model)
        for attempt in range(3):
            self.tracker.reset_part()
            if attempt > 0:
                yield from self._move_to_vantage(grip=0.72)
            yield from self._observe_target(goal, grip=0.72, min_samples=1, max_wait=3)
            if self.tracker.filtered_part() is None:
                yield from self._move_to_vantage(grip=0.72)
                yield from self._observe_target(goal, grip=0.72, min_samples=1, max_wait=4)
            part = self.tracker.filtered_part()
            if part is None:
                return
            if part.pose_hint == 'on_edge':
                yield from self._tip_edge_nut(part)
                self.tracker.reset_part()
                yield from self._observe_target(goal, grip=0.72, min_samples=1, max_wait=4)
                part = self.tracker.filtered_part()
                if part is None:
                    continue
            yield from self._hover_and_descend_with_nudge_watch(goal, self._compute_flat_nut_grasp, attempt=attempt)
            yield from self._grip_hold(0.0, steps=14, early_stop=True)
            cur_p, cur_r = fk_pose(self.q_target)
            yield from self._move_cartesian(np.array([cur_p[0], cur_p[1], 0.27], dtype=np.float64), cur_r, 0.0, pos_speed=0.022, settle=2)
            if self.proprio['gripper'] < min_grip or self.proprio['gripper'] > 0.72:
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue
            seats, fyaw, _ = self._get_filtered_fixture()
            seat_xyz = seats[goal.seat_id]
            top_z = float(seat_geom['top_z'])
            flat_normal_yaw = math.pi / 2.0 + fyaw
            des_y_yaw = closest_hex_yaw(self._cur_y_yaw(), flat_normal_yaw)
            y_site = np.array([math.cos(des_y_yaw), math.sin(des_y_yaw), 0.0], dtype=np.float64)
            rot_place = site_rot_from_zy(np.array([0.0, 0.0, -1.0]), y_site)
            s_place_z = top_z + 0.0015 + PAD_TIP_NUT_FLAT
            s_place = np.array([float(seat_xyz[0]), float(seat_xyz[1]), s_place_z], dtype=np.float64)
            s_pre = np.array([float(seat_xyz[0]), float(seat_xyz[1]), top_z + 0.045 + PAD_TIP_NUT_FLAT])
            s_transit = np.array([float(seat_xyz[0]), float(seat_xyz[1]), 0.295], dtype=np.float64)
            yield from self._move_cartesian(s_transit, rot_place, 0.0, pos_speed=0.025, rot_speed=0.16, settle=2)
            yield from self._move_cartesian(s_pre, rot_place, 0.0, pos_speed=0.016, settle=3)
            yield from self._contact_descend_nut(s_pre, s_place, des_y_yaw)
            yield from self._grip_hold(0.8, steps=10, early_stop=True)
            s_clear_top = np.array([float(seat_xyz[0]), float(seat_xyz[1]), top_z + 0.042 + PAD_TIP_CLOSED])
            yield from self._move_cartesian(s_clear_top, rot_place, 0.8, pos_speed=0.024, settle=1)
            yield from self._grip_hold(0.0, steps=10, early_stop=True)
            s_tap = np.array([float(seat_xyz[0]), float(seat_xyz[1]), float(seat_geom['floor_z']) + 0.0265 + PAD_TIP_CLOSED])
            yield from self._move_cartesian(s_tap, rot_place, 0.0, pos_speed=0.01, max_step=0.03, settle=2)
            yield from self._move_cartesian(s_transit, rot_place, 0.8, pos_speed=0.026, settle=1, want_vision=False)
            for i in range(10):
                yield self._emit_hold(0.8, want_vision=i == 8)
            still_out = self._select(goal, min_confidence=0.6, ignore_seated=True)
            if still_out is not None and float(still_out.position[1]) < 0.05:
                continue
            return

    def _run_episode(self) -> Iterator[StepCommand]:
        for goal in self.goals:
            seat_kind = SEAT_LOCAL_GEOM.get(goal.seat_id, {}).get('kind', 'tray')
            if seat_kind == 'tray':
                yield from self._execute_tray_goal(goal)
            elif seat_kind == 'hole_vertical':
                yield from self._execute_bolt_hole_goal(goal)
            elif seat_kind == 'hex_pocket':
                yield from self._execute_nut_pocket_goal(goal)
            else:
                yield from self._execute_tray_goal(goal)
        while True:
            yield self._emit_hold(0.8, want_vision=False)
