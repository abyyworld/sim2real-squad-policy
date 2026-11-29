from __future__ import annotations
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Iterator
import mujoco
import numpy as np
try:
    from . import reach as reachmod
    from . import staging as stagingmod
except ImportError:
    import reach as reachmod
    import staging as stagingmod
STEP_MAX = 0.04
FAST = 0.04
SLOW = 0.015
LIFT = 0.015
RETREAT = 0.022
PAD_DEPTH = 0.062
_RC_LATCH = None

def _rc_real_episode() -> bool:
    global _RC_LATCH
    m = os.environ.get('RC_REAL_MODE', 'off')
    if m in ('', 'off', 'OFF', 'Off'):
        return False
    m = m.strip().lower()
    if m in ('', 'off'):
        return False
    if m == 'on':
        return True
    if _RC_LATCH is None:
        try:
            from perception.real_mode import _LATCH
        except ImportError:
            return False
        _RC_LATCH = _LATCH
    return any(_RC_LATCH.values())

def part_width(part) -> float:
    return max(part.across_flats, getattr(part, 'diameter', 0.0), getattr(part, 'outer_diameter', 0.0))

def pad_depth(width: float) -> float:
    return 0.0485 + 0.0235 * (1.0 - float(np.clip(width / 0.134, 0.0, 1.0)))

def grasp_palm_z(point_z: float, width: float, floor_pad_z: float=0.008, raise_: float | None=None) -> float:
    if point_z <= 0.006:
        width = 0.0
    return max(point_z + (GRASP_RAISE if raise_ is None else raise_), floor_pad_z) + pad_depth(width)
GRASP_RAISE = 0.006
GRIP_STEPS = 14
SAFE_Z = 0.34
CONTACT_LAG = 0.012
SETTLE_TOL = 0.008
APPROACH_DZ = 0.08
DROP_DZ = 0.02
OPEN, CLOSED = (1.0, 0.0)
BOX_BODIES = ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'tool0')
BOX_MARGIN = 0.02
SAFETY_PLANES = ((2, -0.2, 1), (1, 0.45, -1), (1, -0.6, 1), (0, -0.5, 1), (0, 0.95, -1))
J1_RANGE = (math.radians(-258.0 + 3.0), math.radians(-78.0 - 3.0))
J3_RANGE = (math.radians(-160.0 + 3.0), math.radians(-30.0 - 3.0))
WASHER_SWEEP = 0.0
FLANGE_STEP = 0.022
NUT_GRIP_OPENING = {0.036: ((0.0, 5.0, 6.3, 8.6, 11.1, 12.7, 14.4, 20.8, 25.2, 30.0), (0.288, 0.289, 0.2905, 0.2934, 0.2979, 0.2996, 0.3023, 0.3094, 0.3113, 0.3118)), 0.046: ((0.0, 3.4, 6.5, 8.5, 11.6, 14.7, 20.1, 23.4, 27.0, 30.0), (0.3579, 0.3637, 0.3712, 0.3763, 0.382, 0.3867, 0.3943, 0.3971, 0.3989, 0.3997)), 0.055: ((0.0, 3.2, 5.1, 8.6, 12.9, 15.2, 20.4, 23.0, 27.2, 30.0), (0.4186, 0.4261, 0.4335, 0.4436, 0.4537, 0.4585, 0.4663, 0.469, 0.4718, 0.4732))}
NUT_ALIGN_DEG = 6.0

def _nut_twin_align() -> bool:
    return os.environ.get('RC_NUT_TWIN_ALIGN', '0').strip().lower() not in ('', '0', 'off', 'no', 'false')

def nut_offset_deg(across_flats: float, opening: float) -> float | None:
    tab = next((v for k, v in NUT_GRIP_OPENING.items() if abs(k - across_flats) < 0.001), None)
    if tab is None or not tab[1][0] - 0.006 <= opening <= tab[1][-1] + 0.006:
        return None
    return float(np.interp(opening, tab[1], tab[0]))

def _top_down(yaw: float) -> np.ndarray:
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y, z), y, z])

def _ramp(distance: float, speed: float, ramp: int=4) -> list[float]:
    n = max(1, int(math.ceil(distance / speed)))
    r = min(ramp, n // 2)
    total = n + r
    w = np.array([min(1.0, (k + 1) / (r + 1), (total - k) / (r + 1)) for k in range(total)])
    return list(np.cumsum(w) / w.sum())

def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
BOLT_AIM_MM = {0.016: (-0.79, 0.21)}

def _bolt_aim(part) -> np.ndarray:
    if os.environ.get('RC_BOLT_AIM', '1').strip().lower() in ('0', 'off', 'no') or _rc_real_episode():
        return np.zeros(3)
    d = float(getattr(part, 'diameter', 0.0) or 0.0)
    for dia, (dx, dy) in BOLT_AIM_MM.items():
        if abs(d - dia) < 0.001:
            return np.array([dx, dy, 0.0]) / 1000.0
    return np.zeros(3)
FLAT_PRESS_TIP = 0.138

def _flat_press_real() -> bool:
    m = os.environ.get('RC_REAL_MODE', 'off').strip().lower()
    if m in ('', 'off'):
        return False
    if m == 'on':
        return True
    try:
        from perception.real_mode import _LATCH
    except ImportError:
        return False
    return any(_LATCH.values())

def _flat_press_sizes() -> set:
    if _flat_press_real():
        return set()
    v = os.environ.get('RC_FLAT_PRESS', '1').strip().lower()
    if v in ('', '0', 'off', 'no', 'false'):
        return set()
    if v in ('1', 'on', 'yes', 'true'):
        return {16}
    return {int(round(float(x))) for x in v.replace(';', ',').split(',') if x.strip()}

@dataclass
class ExpertParams:
    joint_speed: float = FAST
    slow_joint_speed: float = SLOW
    lift_speed: float = LIFT
    retreat_speed: float = RETREAT
    approach_speed: float = 0.015
    near_speed: float = 0.006
    approach_slow_zone: float = 0.03
    gentle_lift: float = 0.04
    transit_z: float = SAFE_Z
    flange_step: float = FLANGE_STEP
    settle_tol: float = SETTLE_TOL
    contact_lag: float = 0.02
    grasp_raise: float = GRASP_RAISE
    grip_steps: int = GRIP_STEPS
    washer_sweep: float = WASHER_SWEEP
    box_margin: float = BOX_MARGIN
    pre_place_offset: float = 0.07
    release_tray: float = DROP_DZ
    approach_dz: float = APPROACH_DZ
    release_pocket: float = 0.004
    release_part_gap: float = 0.006
    release_hole: tuple = (0.006, 0.014, 0.022, 0.03, 0.04)
    hole_release: str = 'size'
    release_standing: tuple = (0.004, 0.01, 0.018, 0.026, 0.034)
    table_clear: float = 0.0015

    @classmethod
    def load(cls, src=None) -> 'ExpertParams':
        if isinstance(src, ExpertParams):
            return src
        if src is None:
            src = os.environ.get('RC_EXPERT_PARAMS') or None
        if isinstance(src, str):
            src = json.loads(open(src).read() if os.path.exists(src) else src)
        p = cls()
        for k, v in (src or {}).items():
            if not hasattr(p, k):
                raise KeyError(f'unknown expert parameter {k!r}')
            setattr(p, k, tuple(v) if isinstance(v, list) else type(getattr(p, k))(v))
        return p

class Expert:

    def __init__(self, env, scene=None, trust_planned_grasp: bool=False, params=None) -> None:
        try:
            from .scene import PrivilegedScene
        except ImportError:
            from scene import PrivilegedScene
        self.env = env
        self.scene = scene if scene is not None else PrivilegedScene(env)
        self.trust_planned_grasp = trust_planned_grasp
        self.p = ExpertParams.load(params)
        self.held: tuple[str, np.ndarray, np.ndarray] | None = None
        self.m = env.model
        self.d = mujoco.MjData(self.m)
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')
        self._box = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, b) for b in BOX_BODIES])
        self._base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
        self._tool0 = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'tool0')
        self._q_start = np.array(env.target, dtype=float).copy()
        self.lo = env.ctrl_range[:6, 0].copy()
        self.hi = env.ctrl_range[:6, 1].copy()
        self.grip = OPEN
        self.log: list[dict] = []
        self.events: list[tuple[int, str]] = []

    def _sync_scene(self, d) -> None:
        src = self.env.data
        d.qpos[:] = src.qpos
        if self.m.nmocap and getattr(src, 'mocap_pos', None) is not None and (len(src.mocap_pos) == self.m.nmocap):
            d.mocap_pos[:] = src.mocap_pos
            d.mocap_quat[:] = src.mocap_quat

    def mark(self, phase: str) -> None:
        self.events.append((len(self.log), phase))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return (self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy())

    def limits_ok(self, q: np.ndarray) -> bool:
        if not (J1_RANGE[0] <= q[0] <= J1_RANGE[1] and J3_RANGE[0] <= q[2] <= J3_RANGE[1]):
            return False
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        pts = self.d.xpos[self._box] - self.d.xpos[self._base]
        for axis, bound, sign in SAFETY_PLANES:
            v = pts[:, axis]
            worst = float(v.min() if sign > 0 else v.max())
            if sign * (worst - bound) < self.p.box_margin:
                return False
        return True

    def flange(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self._tool0].copy()

    def ik(self, pos: np.ndarray, rot: np.ndarray, q0: np.ndarray, iters: int=200) -> np.ndarray | None:
        q = np.array(q0, dtype=float)
        jp, jr = (np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)))
        for _ in range(iters):
            p, r = self.fk(q)
            e_pos = pos - p
            e_rot = 0.5 * sum((np.cross(r[:, i], rot[:, i]) for i in range(3)))
            err = np.concatenate([e_pos, e_rot])
            if np.linalg.norm(e_pos) < 0.0005 and np.linalg.norm(e_rot) < 0.005:
                return q if self.limits_ok(q) else None
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            j = np.vstack([jp[:, :6], jr[:, :6]])
            dq = j.T @ np.linalg.solve(j @ j.T + 0.0001 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return None

    def _emit(self, delta: np.ndarray, grip: float) -> Iterator[dict]:
        delta = np.asarray(delta, dtype=float)
        q_act = self.env.data.qpos[:6]
        if np.linalg.norm(self.flange(self.env.target) - self.flange(q_act)) > 2 * self.p.flange_step:
            self.log.append(self.snapshot())
            yield {'values': [float(v) for v in np.clip(q_act - self.env.target, -0.05, 0.05)], 'gripper': float(grip)}
        n = 1
        if np.any(delta):
            q0 = self.env.target
            n = max(1, int(math.ceil(np.linalg.norm(self.flange(q0 + delta) - self.flange(q0)) / self.p.flange_step)))
        for _ in range(n):
            self.log.append(self.snapshot())
            yield {'values': [float(v) for v in delta / n], 'gripper': float(grip)}

    def move(self, pos: np.ndarray, rot: np.ndarray, speed: float | None=None) -> Iterator[dict]:
        start = self.env.target.copy()
        goal = self.ik(pos, rot, start)
        for seed in self._seeds()[1:]:
            if goal is not None:
                break
            goal = self.ik(pos, rot, seed)
        if goal is None:
            raise RuntimeError(f'IK failed for {np.round(pos, 3)}')
        if not self.path_clear(start, goal):
            palm, _ = self.fk(start)
            for z in sorted({float(palm[2]), float(self.reachable_z(palm, rot) or palm[2])}, reverse=True):
                for seed in self._seeds():
                    mid = self.ik(np.array([palm[0], palm[1], z]), rot, seed)
                    if mid is None or not self.path_clear(start, mid):
                        continue
                    end = self.ik(pos, rot, mid)
                    if end is not None and self.path_clear(mid, end):
                        self.mark('move: turn the palm first (the direct chord hits the fixture)')
                        yield from self.move_q(mid, speed)
                        yield from self.move_q(end, speed)
                        return
        yield from self.move_q(goal, speed)

    def path_clear(self, q0: np.ndarray, q1: np.ndarray, n: int=24) -> bool:
        q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
        held = self._carried()
        steps = max(2, min(n, int(np.max(np.abs(q1 - q0)) / 0.05) + 2))
        for f in np.linspace(0.0, 1.0, steps)[1:]:
            q = q0 + (q1 - q0) * f
            if not self.limits_ok(q) or not self._fixture_free(q, held=held):
                return False
        return True

    def _carried(self):
        if self.held is None or self.grip > 0.05:
            return None
        name = self.held[0]
        body, adr = (getattr(self.env, 'part_body', {}).get(name), getattr(self.env, 'part_qpos', {}).get(name))
        if body is None or adr is None:
            return None
        r_rel, p_rel = self._held_rel(name)
        return (int(body), int(adr), np.asarray(r_rel, float), np.asarray(p_rel, float))

    def _fixture_free(self, q: np.ndarray, margin: float=0.003, held=None) -> bool:
        d = self.d
        self._sync_scene(d)
        d.qpos[:6] = q
        if held is not None:
            body, adr, r_rel, p_rel = held
            palm, prot = self.fk(q)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (prot @ r_rel).reshape(-1))
            d.qpos[adr:adr + 3] = palm + prot @ p_rel
            d.qpos[adr + 3:adr + 7] = quat
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        self._held_geoms()
        robot = self._arm_geoms() | self._grip_g | self._mount_g
        if not hasattr(self, '_upper_arm'):
            names = ('shoulder_collision', 'upper_arm_joint_collision', 'upper_arm_collision', 'forearm_collision')
            self._upper_arm = {mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names} - {-1}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = (c.geom1, c.geom2)
            if c.dist >= margin:
                continue
            h1 = held is not None and self.m.geom_bodyid[g1] == held[0]
            h2 = held is not None and self.m.geom_bodyid[g2] == held[0]
            if (g1 in self._grip_g or h1) and g2 in self._upper_arm or ((g2 in self._grip_g or h2) and g1 in self._upper_arm):
                return False
            if h1 != h2:
                other = g2 if h1 else g1
                if (self.m.geom(other).name or '').startswith('fixture'):
                    return False
                continue
            if (g1 in robot) == (g2 in robot):
                continue
            other = g2 if g1 in robot else g1
            if (self.m.geom(other).name or '').startswith('fixture'):
                return False
        return True

    def grip_low_z(self, q: np.ndarray) -> float | None:
        self._held_geoms()
        if not self._grip_g:
            return None
        d = self.d
        self._sync_scene(d)
        d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, d)
        low = math.inf
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        for g in self._grip_g:
            c = d.geom_xpos[g]
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                r = d.geom_xmat[g].reshape(3, 3)
                low = min(low, float(np.min(c[2] + signs * self.m.geom_size[g] @ r[2])))
            else:
                low = min(low, float(c[2] - self.m.geom_rbound[g]))
        return low

    def _clear_table(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        if self.p.table_clear < 0 or getattr(self, '_table_press_ok', False):
            return pos
        q = self.ik(pos, rot, self.env.target)
        low = None if q is None else self.grip_low_z(q)
        if low is None or low >= self.p.table_clear:
            return pos
        self.mark(f'descent raised {1000 * (self.p.table_clear - low):.1f} mm: pads off the table')
        return pos + np.array([0.0, 0.0, self.p.table_clear - low])

    def approach(self, pos: np.ndarray, rot: np.ndarray, contact_stop: bool=True, slow_zone: float | None=None) -> Iterator[dict]:
        if getattr(self, '_table_press_ok', False):
            p0, _ = self.fk(self.env.target)
            mid = pos + (p0 - pos) * min(1.0, self.p.approach_slow_zone / max(1e-06, float(np.linalg.norm(p0 - pos))))
            yield from self.line(mid, rot, self.p.approach_speed)
            lag, self.p.contact_lag = (self.p.contact_lag, CONTACT_LAG)
            try:
                yield from self.line(pos, rot, self.p.near_speed, stop_on_contact=contact_stop)
            finally:
                self.p.contact_lag = lag
            return
        pos = self._clear_table(np.asarray(pos, float), rot)
        zone = self.p.approach_slow_zone if slow_zone is None else slow_zone
        p0, _ = self.fk(self.env.target)
        mid = pos + (p0 - pos) * min(1.0, zone / max(1e-06, float(np.linalg.norm(p0 - pos))))
        yield from self.line(mid, rot, self.p.approach_speed)
        if contact_stop:
            prev, flat = (math.inf, 0)
            for _ in range(25):
                lag = float(np.max(np.abs(self.env.data.qpos[:6] - self.env.target)))
                if lag < 0.6 * self.p.contact_lag:
                    break
                flat = flat + 1 if lag > prev - 0.0001 else 0
                if flat >= 2:
                    if lag > self.p.contact_lag:
                        self.mark('contact stop')
                        yield from self._emit(self.env.data.qpos[:6] - self.env.target, self.grip)
                        return
                    break
                prev = lag
                yield from self._emit(np.zeros(6), self.grip)
        yield from self.line(pos, rot, self.p.near_speed, stop_on_contact=contact_stop)

    def lift(self, xy: np.ndarray, rot: np.ndarray) -> Iterator[dict]:
        p0, _ = self.fk(self.env.target)
        yield from self.line(np.array([xy[0], xy[1], p0[2] + self.p.gentle_lift]), rot, self.p.near_speed)
        yield from self.line(np.array([xy[0], xy[1], self.reachable_z(xy, rot) or p0[2] + 0.04]), rot, self.p.lift_speed)

    def move_q(self, goal: np.ndarray, speed: float | None=None) -> Iterator[dict]:
        speed = self.p.joint_speed if speed is None else speed
        start = self.env.target.copy()
        span = np.asarray(goal) - start
        for f in _ramp(float(np.max(np.abs(span))), speed):
            yield from self._emit(start + span * f - self.env.target, self.grip)

    def line(self, pos: np.ndarray, rot: np.ndarray, speed_m: float=0.006, stop_on_contact: bool=False) -> Iterator[dict]:
        p0, _ = self.fk(self.env.target)
        for f in _ramp(float(np.linalg.norm(pos - p0)), speed_m):
            way = p0 + (pos - p0) * f
            q = self.ik(way, rot, self.env.target)
            if q is None:
                for seed in [self.env.target, *self._seeds()[1:]]:
                    q_end = self.ik(pos, rot, seed)
                    if q_end is not None:
                        self.mark(f'line -> joint move at {np.round(way, 3).tolist()}')
                        yield from self.move_q(q_end, self.p.slow_joint_speed if stop_on_contact else self.p.joint_speed)
                        return
                raise RuntimeError(f'IK failed on line at {np.round(way, 3)}')
            step = q - self.env.target
            k = max(1, int(math.ceil(float(np.max(np.abs(step))) / STEP_MAX)))
            for _ in range(k):
                yield from self._emit(step / k, self.grip)
            if stop_on_contact and np.max(np.abs(self.env.data.qpos[:6] - self.env.target)) > self.p.contact_lag:
                self.mark('contact stop')
                if os.environ.get('RC_CONTACT_DEBUG') == '1':
                    lag = self.env.data.qpos[:6] - self.env.target
                    print(f'[expert] contact stop at action {len(self.log)}: lag {np.round(lag, 4).tolist()}, palm z target {self.fk(self.env.target)[0][2]:.4f} / measured {self.fk(self.env.data.qpos[:6])[0][2]:.4f} / goal {pos[2]:.4f}, f {f:.2f}', file=sys.stderr, flush=True)
                yield from self._emit(self.env.data.qpos[:6] - self.env.target, self.grip)
                return

    def settle(self, max_steps: int=25) -> Iterator[dict]:
        for _ in range(max_steps):
            if np.max(np.abs(self.env.data.qpos[:6] - self.env.target)) < self.p.settle_tol:
                return
            yield from self._emit(np.zeros(6), self.grip)

    def rest(self, name: str, max_steps: int=40) -> Iterator[dict]:
        last = self.scene.part_pose(name)[0].copy()
        for _ in range(max_steps):
            yield from self._emit(np.zeros(6), self.grip)
            now = self.scene.part_pose(name)[0]
            if np.linalg.norm(now - last) < 0.0002:
                return
            last = now.copy()

    def gripper_opening(self) -> float:
        fn = getattr(self.env, 'gripper_opening', None)
        if callable(fn):
            return float(fn())
        e = self.env
        q = float(e.data.qpos[e.grip_qadr])
        return float(np.clip((q - e.grip_closed_q) / (e.grip_open_q - e.grip_closed_q), 0.0, 1.0))

    def gripper(self, value: float, steps: int | None=None) -> Iterator[dict]:
        yield from self.settle()
        steps = self.p.grip_steps if steps is None else steps
        self.grip = value
        last, still = (self.gripper_opening(), 0)
        for i in range(steps + 8):
            yield from self._emit(np.zeros(6), value)
            now = self.gripper_opening()
            still = still + 1 if abs(now - last) < 0.004 else 0
            last = now
            if i >= 3 and still >= 3:
                break
        if value == CLOSED:
            self._finish_grasp()

    def snapshot(self) -> dict:
        env = self.env
        return {'q_target': env.target.tolist(), 'parts': {n: [self.scene.part_pose(n)[0].tolist(), self.scene.part_pose(n)[1].tolist()] for n in self.scene.part_names()}}

    def _yaw_near(self, yaw: float) -> float:
        _, r = self.fk(self.env.target)
        now = math.atan2(r[1, 1], r[0, 1])
        a, b = (_wrap(yaw), _wrap(yaw + math.pi))
        return a if abs(_wrap(a - now)) <= abs(_wrap(b - now)) else b

    def grasp_point(self, name: str) -> tuple[np.ndarray, float]:
        env = self.env
        part = self.scene.part_spec(name)
        pos, rot = self.scene.part_pose(name)
        if part.shape == 'bolt':
            pts = self.scene.bolt_points(name)
            g = pts['under_head'] + (pts['tip'] - pts['under_head']) / 3.0
            axis = pts['axis']
            yaw = math.atan2(axis[1], axis[0]) + math.pi / 2
            return (g, yaw)
        return (pos.copy(), math.atan2(rot[1, 0], rot[0, 0]))

    def _record_grasp(self, name: str | None, palm: np.ndarray, prot: np.ndarray) -> None:
        self._pending = None if name is None else (name, *self.scene.part_pose(name))

    def _finish_grasp(self) -> None:
        pending = getattr(self, '_pending', None)
        if pending is None:
            return
        name, pos, rot = pending
        palm, prot = self.fk(self.env.data.qpos[:6])
        p_rel = prot.T @ (pos - palm)
        p_rel[1] = 0.0
        part = self.scene.part_spec(name)
        if part.shape == 'washer' and abs(float(rot[2, 2])) > 0.7:
            p_rel[2] += self.p.washer_sweep
        self.held = (name, prot.T @ rot, p_rel)
        self._pending = None

    def _held_rel(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if self.trust_planned_grasp and self.held is not None and (self.held[0] == name):
            r_rel, p_rel = (self.held[1], self.held[2])
            if getattr(self, '_nut_aligned', None) == name and abs(float(r_rel[2, 2])) > 0.9:
                th = math.atan2(r_rel[1, 0], r_rel[0, 0])
                d = (math.pi / 2 - th + math.pi / 6) % (math.pi / 3) - math.pi / 6
                r_rel = self._rz(d) @ r_rel
            return (r_rel, p_rel)
        palm, prot = self.fk(self.env.data.qpos[:6])
        pos, rot = self.scene.part_pose(name)
        r_rel = prot.T @ rot
        if getattr(self, '_twin_grip', False) and getattr(self, '_nut_aligned', None) == name and (abs(float(r_rel[2, 2])) > 0.9):
            th = math.atan2(r_rel[1, 0], r_rel[0, 0])
            d = (math.pi / 2 - th + math.pi / 6) % (math.pi / 3) - math.pi / 6
            r_rel = self._rz(d) @ r_rel
        return (r_rel, prot.T @ (pos - palm))

    def fixture_clear(self, q: np.ndarray, margin: float=0.006) -> bool:
        d = self.d
        self._sync_scene(d)
        d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        self._held_geoms()
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = (c.geom1, c.geom2)
            hand = self._grip_g | self._mount_g
            if (g1 in hand) == (g2 in hand) or c.dist >= margin:
                continue
            other = g2 if g1 in hand else g1
            if self.m.geom(other).name.startswith('fixture'):
                return False
        return True

    def clear_yaw(self, xy: np.ndarray, palm_z: float, yaw: float, step: float | None) -> float:
        if step is None:
            return yaw
        ks = [0]
        for k in range(1, int(round(math.pi / step)) + 1):
            ks += [k, -k]
        for k in ks:
            cand = self._yaw_near(yaw + k * step)
            rot = _top_down(cand)
            ok = True
            for z in (palm_z, palm_z + 0.06):
                q = self.ik(np.array([xy[0], xy[1], z]), rot, self.env.target)
                if q is None or not self.fixture_clear(q):
                    ok = False
                    break
            if ok:
                return cand
        return yaw

    def pick(self, name: str) -> Iterator[dict]:
        g, yaw = self.grasp_point(name)
        yaw = self._yaw_near(yaw)
        rot = _top_down(yaw)
        part = self.scene.part_spec(name)
        pad_z = max(float(g[2]) + self.p.grasp_raise, 0.006 if part.shape != 'bolt' else 0.008)
        grip_w = part.diameter if part.shape == 'bolt' else part_width(part)
        palm_z = grasp_palm_z(float(g[2]), grip_w, 0.006 if part.shape != 'bolt' else 0.008, self.p.grasp_raise)
        step = {'washer': math.radians(15), 'nut': math.pi / 3}.get(part.shape)
        rot = _top_down(self.clear_yaw(g, palm_z, yaw, step))
        if not reachmod.top_down_ok(self, g, palm_z, rot):

            def again():
                g2, yaw2 = self.grasp_point(name)
                return (g2, yaw2, grasp_palm_z(float(g2[2]), grip_w, 0.006 if part.shape != 'bolt' else 0.008, self.p.grasp_raise))
            if (yield from reachmod.pick_reachable(self, g, yaw, grip_w, palm_z, name=name, yaw_step=step, regrasp=again, contact_stop=part.thickness > 0.008 or part.shape == 'bolt')):
                return
        above = np.array([g[0], g[1], palm_z + self.p.approach_dz])
        yield from self.gripper(OPEN, 4)
        z_high = self.reachable_z(g, rot) or above[2]
        yield from self.rise()
        yield from self.move(np.array([g[0], g[1], max(z_high, above[2])]), rot)
        yield from self.line(above, rot, self.p.retreat_speed)
        yield from self.approach(np.array([g[0], g[1], palm_z]), rot, contact_stop=part.thickness > 0.008 or part.shape == 'bolt')
        self._record_grasp(name, np.array([g[0], g[1], palm_z]), rot)
        yield from self.gripper(CLOSED)
        yield from self.lift(np.array([g[0], g[1]]), rot)

    def place_lying(self, name: str, target_pos: np.ndarray, target_axis_yaw: float) -> Iterator[dict]:
        env = self.env
        palm, prot = self.fk(env.target)
        r_rel, rel = self._held_rel(name)
        rot = prot @ r_rel
        palm_yaw_now = math.atan2(prot[1, 1], prot[0, 1])
        axis_yaw_now = math.atan2(rot[1, 0], rot[0, 0])
        yaw = self._yaw_near(palm_yaw_now + _wrap(target_axis_yaw - axis_yaw_now))
        rot_t = _top_down(yaw)
        drop_z = float(target_pos[2]) + self.p.release_tray
        palm_target = np.array([target_pos[0], target_pos[1], drop_z]) - rot_t @ rel
        palm_target[2] = drop_z - (rot_t @ rel)[2]
        over = palm_target.copy()
        over[2] = self.p.transit_z
        yield from self.move(over, rot_t)
        yield from self.approach(palm_target, rot_t)
        yield from self.gripper(OPEN)
        yield from self.line(over, rot_t, self.p.retreat_speed)

    def _arm_geoms(self) -> set[int]:
        if not hasattr(self, '_arm'):
            names = ('shoulder_collision', 'upper_arm_joint_collision', 'upper_arm_collision', 'forearm_collision', 'wrist_1_collision', 'wrist_2_collision', 'wrist_3_collision')
            self._arm = {mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names}
        return self._arm

    def _held_geoms(self) -> set[int]:
        if not hasattr(self, '_parts_g'):
            bodies = set(getattr(self.env, 'part_body', {}).values())
            self._parts_g = {i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] in bodies}
            self._grip_g = {i for i in range(self.m.ngeom) if self.m.body(self.m.geom_bodyid[i]).name.startswith('gripper/') and self.m.geom_contype[i]}
            self._mount_g = {i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] == self._tool0 and self.m.geom_contype[i]}
        return self._parts_g

    def arm_clear(self, q: np.ndarray, margin: float=0.015, grip_margin: float=0.002) -> bool:
        d = self.d
        self._sync_scene(d)
        d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        arm, parts = (self._arm_geoms(), self._held_geoms())
        grip, mount = (self._grip_g, self._mount_g)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = (c.geom1, c.geom2)
            if g1 in parts or g2 in parts:
                continue
            if (g1 in arm or g2 in arm) and c.dist < margin:
                self.clash = f'{self.m.geom(g1).name}|{self.m.geom(g2).name}'
                return False
            if (g1 in grip) != (g2 in grip) and c.dist < grip_margin:
                self.clash = f'{self.m.geom(g1).name}|{self.m.geom(g2).name}'
                return False
            if (g1 in mount) != (g2 in mount) and c.dist < grip_margin and (self.m.geom(g2 if g1 in mount else g1).name or '').startswith('fixture'):
                self.clash = f'{self.m.geom(g1).name}|{self.m.geom(g2).name}'
                return False
        return True

    def _release_clear(self, q: np.ndarray, name: str, gap: float) -> bool:
        d = self.d
        self._sync_scene(d)
        d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, d)
        parts = self._held_geoms()
        bodies = getattr(self.env, 'part_body', {}) or {}
        held = bodies.get(name)
        palm = d.site_xpos[self.site]
        seats = getattr(self.env, 'seats', None) or {}
        axes = [np.asarray(s.xy, float)[:2] for s in seats.values() if getattr(s, 'kind', '') in ('hex_pocket', 'hole_vertical')]
        if not axes:
            return True
        seated = {b for b in set((int(x) for x in bodies.values())) if b != held and min((float(np.linalg.norm(d.xpos[b][:2] - c)) for c in axes)) < 0.012}
        others = [g for g in parts if int(self.m.geom_bodyid[g]) in seated and self.m.geom_contype[g] and (float(np.linalg.norm(d.geom_xpos[g] - palm)) < 0.25)]
        if not others:
            return True
        ft = np.zeros(6)
        for g in self._grip_g:
            for o in others:
                if mujoco.mj_geomDistance(self.m, d, g, o, gap, ft) < gap:
                    self.clash = f'{self.m.geom(g).name}|{self.m.geom(o).name}'
                    return False
        return True

    def open_for(self, width: float) -> float:
        return float(np.clip((width + 0.03) / 0.134, 0.25, 1.0))

    def reachable_z(self, xy: np.ndarray, rot: np.ndarray) -> float:
        for z in (self.p.transit_z, 0.31, 0.28, 0.25, 0.22, 0.19):
            for seed in self._seeds():
                if self.ik(np.array([xy[0], xy[1], z]), rot, seed) is not None:
                    return z
        return None

    def pick_at(self, point: np.ndarray, yaw: float, width: float, min_pad_z: float=0.008, name: str | None=None, raise_: float | None=None, yaw_step: float | None=None, slow_zone: float | None=None) -> Iterator[dict]:
        self.mark(f'pick {np.round(point, 3).tolist()}')
        rot = _top_down(self._yaw_near(yaw))
        pad_z = max(float(point[2]) + self.p.grasp_raise, min_pad_z)
        palm_z = grasp_palm_z(float(point[2]), width, min_pad_z, self.p.grasp_raise if raise_ is None else raise_)
        if yaw_step is not None:
            yaw = self.clear_yaw(point, palm_z, yaw, yaw_step)
            rot = _top_down(self._yaw_near(yaw))
        above = np.array([point[0], point[1], palm_z + self.p.approach_dz])
        z_high = None
        for cand in (rot, _top_down(self._yaw_near(yaw) + math.pi)):
            zc = self.reachable_z(point, cand)
            reach = all((any((self.ik(np.array([point[0], point[1], z]), cand, sd) is not None for sd in self._seeds())) for z in (palm_z, palm_z + self.p.approach_dz)))
            if zc is not None and reach:
                rot, z_high = (cand, zc)
                break
            if z_high is None and zc is not None:
                rot, z_high = (cand, zc)
        z_high = z_high or 0.19
        if not reachmod.top_down_ok(self, point, palm_z, rot):
            if (yield from reachmod.pick_reachable(self, point, yaw, width, palm_z, name=name, yaw_step=yaw_step, contact_stop=float(point[2]) > 0.006)):
                return
        high = np.array([point[0], point[1], z_high])
        thin = float(point[2]) <= 0.006
        yield from self.gripper(OPEN if thin else self.open_for(width), 4)
        yield from self.rise()
        yield from self.move(high, rot)
        yield from self.line(above, rot, self.p.retreat_speed)
        yield from self.approach(np.array([point[0], point[1], palm_z]), rot, contact_stop=float(point[2]) > 0.006, slow_zone=slow_zone)
        self._record_grasp(name, np.array([point[0], point[1], palm_z]), rot)
        self._nut_aligned, self._regripped = (None, False)
        yield from self.gripper(CLOSED)
        if name is not None and yaw_step is not None and (self.scene.part_spec(name).shape == 'nut'):
            yield from self._align_nut(name, width)
        yield from self.lift(np.array([point[0], point[1]]), self.fk(self.env.target)[1] if self._regripped else rot)

    def _wrist_turn(self, yaw: float) -> np.ndarray | None:
        palm, _ = self.fk(self.env.target)
        best = None
        for cand in (yaw, yaw + math.pi):
            q = self.ik(palm, _top_down(cand), self.env.target)
            if q is None or float(np.max(np.abs(q[:5] - self.env.target[:5]))) > 0.05 or (not self.fixture_clear(q)):
                continue
            if best is None or abs(q[5] - self.env.target[5]) < abs(best[5] - self.env.target[5]):
                best = q
        return best

    def _regrip(self, q: np.ndarray, width: float) -> Iterator[dict]:
        self._regripped = True
        yield from self.gripper(self.open_for(width), 4)
        yield from self.move_q(q)
        yield from self.gripper(CLOSED)

    def _real_opening(self) -> Iterator:
        if getattr(self, '_twin_grip', False):
            self._meas_grip = None
            yield ('wait', ('grip',))
            if self._meas_grip is not None:
                return float(self._meas_grip)
        return self.gripper_opening()

    def _align_nut(self, name: str, width: float) -> Iterator[dict]:
        self._twin_grip = not self.trust_planned_grasp and _nut_twin_align() and getattr(self, '_wait_grip_ok', False) and (not getattr(self, '_dry', False)) and (not _flat_press_real())
        if not self.trust_planned_grasp and (not self._twin_grip):
            return
        af = self.scene.part_spec(name).across_flats
        d = nut_offset_deg(af, (yield from self._real_opening()))
        if d is None:
            return
        if d > NUT_ALIGN_DEG:
            _, prot = self.fk(self.env.target)
            yaw0 = math.atan2(prot[1, 1], prot[0, 1])
            tried = [(self.gripper_opening(), 0.0)]
            for off in (math.radians(d), -math.radians(d)):
                q = self._wrist_turn(yaw0 + off)
                if q is None:
                    continue
                self.mark(f'nut flats {d:.0f} deg off the pads: regrip {math.degrees(off):+.0f} deg')
                yield from self._regrip(q, width)
                tried.append(((yield from self._real_opening()), off))
                d2 = nut_offset_deg(af, tried[-1][0])
                if d2 is not None and d2 <= NUT_ALIGN_DEG:
                    break
            else:
                best = min(tried)
                if best[1] != tried[-1][1]:
                    q = self._wrist_turn(yaw0 + best[1])
                    if q is not None:
                        yield from self._regrip(q, width)
                return
        self._nut_aligned = name

    def place_pose(self, name: str, target_pos: np.ndarray, targets_r: list[np.ndarray], release_dz: float=0.004, open_width: float=0.05) -> Iterator[dict]:
        yield from self.place_poses(name, [target_pos] * len(targets_r), targets_r, release_dz, open_width)

    @staticmethod
    def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a, b = (a / np.linalg.norm(a), b / np.linalg.norm(b))
        v, c = (np.cross(a, b), float(np.dot(a, b)))
        if c < -0.999999:
            p = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            v = np.cross(a, p)
            v /= np.linalg.norm(v)
            return 2 * np.outer(v, v) - np.eye(3)
        k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + k + k @ k / (1 + c)

    def place_poses(self, name: str, positions: list[np.ndarray], targets_r: list[np.ndarray], release_dz: float=0.004, open_width: float=0.05) -> Iterator[dict]:
        back_off = float(getattr(self, '_back_off', 0.0) or 0.0)
        self.mark(f'place {name}')
        env = self.env
        yield from self.settle()
        r_rel, p_rel = self._held_rel(name)
        best = None
        why: dict[str, int] = {}

        def no(reason: str) -> None:
            why[reason] = why.get(reason, 0) + 1
        dzs = release_dz if isinstance(release_dz, (list, tuple)) else [release_dz]
        blocked = None
        for dz in dzs:
            group = []
            for target_pos, rt in zip(positions, targets_r):
                rp = rt @ r_rel.T
                if rp[2, 2] > 0.2:
                    no('palm up')
                    continue
                pp = np.asarray(target_pos) + np.array([0.0, 0.0, dz]) - rp @ p_rel
                for seed in self._seeds():
                    q = self.ik(pp, rp, seed)
                    if q is None:
                        no('ik release')
                        continue
                    if not self.arm_clear(q, grip_margin=-0.004):
                        no(f'release hits {self.clash}')
                        continue
                    pre = pp + np.array([0.0, 0.0, self.p.pre_place_offset])
                    q_pre = self.ik(pre, rp, q)
                    if q_pre is None:
                        no('ik approach')
                        continue
                    if not self.arm_clear(q_pre):
                        no('collides at approach')
                        continue
                    q_high = high = None
                    for z in (self.p.transit_z, 0.3, 0.26, 0.22):
                        if z <= pre[2]:
                            break
                        h = np.array([pre[0], pre[1], z])
                        qh = self.ik(h, rp, q_pre)
                        if qh is not None and self.arm_clear(qh):
                            q_high, high = (qh, h)
                            break
                    if q_high is None:
                        q_high, high = (q_pre, pre)
                    cost = float(np.sum(np.abs(q_high - env.target)))
                    group.append((cost, pp, rp, pre, high, q_high, dz, q, q_pre))
            group.sort(key=lambda c: c[0])
            best = None
            if self.p.release_part_gap > 0:
                best = next((c for c in group if self.path_clear(env.target, c[5]) and self._release_clear(c[7], name, self.p.release_part_gap)), None)
                if best is None and group:
                    self.mark(f'release: no pose keeps {1000 * self.p.release_part_gap:.0f} mm from the other parts')
            if best is None:
                best = next((c for c in group if self.path_clear(env.target, c[5])), None)
            if best is not None:
                break
            if group:
                no('way to the transfer pose hits the fixture')
                blocked = blocked or group[0]
        if best is None and blocked is not None:
            self.mark("every placement's transfer crosses the fixture: taking the cheapest")
            best = blocked
        if best is None:
            raise RuntimeError(f'no collision-free placement for {name} {why}')
        _, pp, rp, pre, high, q_high, _dz, q_rel, q_pre = best
        yield from self.move_q(q_high)
        yield from self._line_or(pre, rp, 0.012, q_pre)
        yield from self._line_or(pp, rp, 0.004, q_rel)
        yield from self.settle(40)
        yield from self.gripper(self.open_for(open_width))
        if back_off > 0:
            back = pp - rp[:, 2] * back_off
            try:
                yield from self.line(back, rp, 0.012)
                yield from self.line(back + np.array([0.0, 0.0, max(0.0, float(pre[2] - back[2]))]), rp, 0.012)
            except RuntimeError:
                self.mark('back-off failed')
            yield from self._line_or(high, rp, self.p.retreat_speed, q_high)
            return
        yield from self._line_or(pre, rp, 0.012, q_pre)
        yield from self._line_or(high, rp, self.p.retreat_speed, q_high)

    def rise(self) -> Iterator[dict]:
        palm, prot = self.fk(self.env.target)
        z = self.reachable_z(palm, prot)
        if z is None or z < palm[2] + 0.01:
            return
        try:
            yield from self.line(np.array([palm[0], palm[1], z]), prot, self.p.retreat_speed)
        except RuntimeError:
            self.mark('rise cut short')

    def _line_or(self, pos: np.ndarray, rot: np.ndarray, speed_m: float, q_known: np.ndarray) -> Iterator[dict]:
        try:
            yield from self.line(pos, rot, speed_m)
        except RuntimeError:
            self.mark('line failed -> joint move to validated pose')
            yield from self.move_q(q_known, self.p.slow_joint_speed)

    def _seeds(self) -> list[np.ndarray]:
        q = self.env.target.copy()
        seeds = [q]
        for j, turn in ((5, math.pi), (5, -math.pi), (3, math.pi / 2), (3, -math.pi / 2)):
            s = q.copy()
            s[j] += turn
            seeds.append(s)
        q0 = getattr(self, '_q_start', None)
        if q0 is not None and float(np.max(np.abs(q0 - q))) > 0.3:
            seeds.append(q0.copy())
            for turn in (math.pi, -math.pi):
                s = q0.copy()
                s[5] += turn
                seeds.append(s)
        return seeds

    @staticmethod
    def _rz(a: float) -> np.ndarray:
        c, s = (math.cos(a), math.sin(a))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def _quat_mat(self, quat: np.ndarray) -> np.ndarray:
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, np.asarray(quat, dtype=float))
        return r.reshape(3, 3)

    def _fixture_footprint(self) -> list[tuple]:
        d = self.d
        self._sync_scene(d)
        mujoco.mj_kinematics(self.m, d)
        out = []
        for g in range(self.m.ngeom):
            if not (self.m.geom(g).name or '').startswith('fixture') or not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                continue
            r = d.geom_xmat[g].reshape(3, 3)
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and abs(float(r[2, 2])) > 0.99:
                out.append((d.geom_xpos[g][:2].copy(), r[:2, :2].copy(), self.m.geom_size[g][:2].copy()))
            else:
                out.append((d.geom_xpos[g][:2].copy(), None, float(self.m.geom_rbound[g])))
        return out

    @staticmethod
    def _footprint_dist(p: np.ndarray, rects: list[tuple]) -> float:
        best = math.inf
        for c, ax, s in rects:
            if ax is None:
                best = min(best, max(0.0, float(np.linalg.norm(p - c)) - s))
            else:
                loc = np.abs(ax.T @ (p - c)) - s
                best = min(best, float(np.linalg.norm(np.maximum(loc, 0.0))))
        return best

    def _spot_reachable(self, xy: np.ndarray, heights=(0.14, 0.22)) -> int:
        n = 0
        for h in range(0, 180, 30):
            rot = _top_down(math.radians(h))
            ok = True
            for z in heights:
                if not any((self.ik(np.array([xy[0], xy[1], z]), rot, sd) is not None for sd in self._seeds())):
                    ok = False
                    break
            n += ok
        return n

    def free_spot(self, near: np.ndarray, clear: float=0.06, fixture_clear: float=0.1) -> np.ndarray:
        near = np.asarray(near[:2], dtype=float)
        if hasattr(self.scene, 'obstacle_xy'):
            others = [p for p in self.scene.obstacle_xy() if np.linalg.norm(p - near) > 0.001]
        else:
            others = [self.scene.part_pose(n)[0][:2] for n in self.scene.part_names() if np.linalg.norm(self.scene.part_pose(n)[0][:2] - near) > 0.001]
        rects = self._fixture_footprint()
        for r in (0.0, 0.05, 0.08, 0.11):
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                p = near + r * np.array([math.cos(a), math.sin(a)])
                if p[1] > -0.2 or p[1] < -0.45 or (not 0.5 < p[0] < 0.85):
                    continue
                if any((np.linalg.norm(p - o) <= clear for o in others)) or self._footprint_dist(p, rects) < 0.03:
                    continue
                if self._spot_reachable(p) >= 5:
                    return p
        self._sync_scene(self.d)
        mujoco.mj_kinematics(self.m, self.d)
        base = self.d.xpos[self._base][:2].copy()
        best, best_n = (None, -1)
        for r in (0.0, 0.03, 0.06, 0.09, 0.12, 0.16, 0.2, 0.25, 0.3):
            k = max(1, int(round(2 * math.pi * r / 0.03)))
            for a in np.linspace(0, 2 * math.pi, k, endpoint=False):
                p = near + r * np.array([math.cos(a), math.sin(a)])
                rel = p - base
                if not (0.33 <= rel[0] <= 0.9 and -0.55 <= rel[1] <= 0.4):
                    continue
                if self._footprint_dist(p, rects) < fixture_clear or any((np.linalg.norm(p - o) < clear for o in others)):
                    continue
                n = self._spot_reachable(p)
                if n >= 5:
                    return p
                if n > best_n:
                    best, best_n = (p, n)
        return best if best is not None else near

    def lay_down(self, name: str) -> Iterator[dict]:
        env = self.env
        part = self.scene.part_spec(name)
        pts = self.scene.bolt_points(name)
        top, bottom = (pts['tip'], pts['head']) if pts['tip'][2] > pts['head'][2] else (pts['head'], pts['tip'])
        axis = top - bottom
        axis /= np.linalg.norm(axis)
        yaw = math.atan2(axis[1], axis[0]) + math.pi / 2
        grasp = top - axis * 0.012
        span = float(np.linalg.norm(top - bottom))
        rot_g = _top_down(self._yaw_near(yaw))
        for off in (0.012, 0.02, 0.028, 0.036, 0.044):
            if off > 0.7 * span:
                break
            g = top - axis * off
            pz = grasp_palm_z(float(g[2]), part.across_flats, 0.008, self.p.grasp_raise)
            qs = [self.ik(np.array([g[0], g[1], pz + dz]), rot_g, self.env.target) for dz in (0.0, 0.02, 0.04, 0.06, 0.08)]
            if all((q is not None and self.fixture_clear(q) for q in qs)):
                grasp = g
                break
        near_fixture = abs(float(axis[2])) < 0.95
        saved = (self.p.contact_lag, self.p.near_speed)
        if near_fixture:
            self.p.contact_lag, self.p.near_speed = (0.01, 0.5 * self.p.near_speed)
        try:
            yield from self.pick_at(grasp, yaw, part.across_flats, name=name, slow_zone=self.p.approach_dz if near_fixture else None)
        finally:
            self.p.contact_lag, self.p.near_speed = saved
        near = self.scene.part_pose(name)[0].copy()
        near[1] = min(near[1], -0.21 - part.length)
        pos, rot = self.scene.part_pose(name)
        pts = self.scene.bolt_points(name)
        low_is_head = pts['head'][2] < pts['tip'][2]
        d_low = abs(part.head_local_x if low_is_head else part.tip_x)
        standing = axis[2] > 0.9

        def poses(spot):
            targets, centres, ups = ([], [], [])
            for tilt in (math.radians(30), math.radians(45)):
                for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    up = np.array([math.cos(a) * math.cos(tilt), math.sin(a) * math.cos(tilt), math.sin(tilt)])
                    x_new = -up if low_is_head else up
                    targets.append(self._turn(rot[:, 0], x_new) @ rot)
                    centres.append(np.array([spot[0], spot[1], 0.015 + d_low * math.sin(tilt)]))
                    ups.append(up)
            away = reachmod.falls_away(self, spot, ups)
            if any(away) and standing:
                targets = [t for t, k in zip(targets, away) if k]
                centres = [c for c, k in zip(centres, away) if k]
            return (centres, targets)
        self._back_off = 0.06
        try:
            yield from stagingmod.place_near(self, name, near, poses, release_dz=0.0, open_width=part.across_flats)
        finally:
            self._back_off = 0.0

    def bolt_to_hole(self, goal) -> Iterator[dict]:
        env = self.env
        name = goal.part
        part = self.scene.part_spec(name)
        for _ in range(3):
            if abs(self.scene.bolt_points(name)['axis'][2]) <= 0.3:
                break
            yield from self.lay_down(name)
            yield from self.rest(name)
        for attempt in range(2):
            pts = self.scene.bolt_points(name)
            head = pts['head'] - pts['axis'] * 0.25 * part.head_height
            axis = pts['axis']
            yield from self.pick_at(head, math.atan2(axis[1], axis[0]) + math.pi / 2, part.across_flats * 1.2, name=name, raise_=0.0)
            pos, quat = self.scene.seated_pose(goal)
            pos = np.asarray(pos, float) + _bolt_aim(part)
            base = self._quat_mat(quat)
            targets = [self._rz(a) @ base for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
            try:
                yield from self.place_pose(name, pos, targets, release_dz=self._hole_release_dz(goal, pos), open_width=part.across_flats)
                if not goal.on and int(round(1000 * float(getattr(part, 'diameter', 0.0) or 0.0))) in _flat_press_sizes():
                    try:
                        yield from self.flat_press(name, goal)
                    except RuntimeError as exc:
                        self.mark(f'flat press skipped: {exc}')
                return
            except RuntimeError:
                if attempt:
                    raise
                yield from self.set_down_flat(name)
                yield from self.rest(name)

    def flat_press(self, name: str, goal) -> Iterator[dict]:
        part = self.scene.part_spec(name)
        pos, quat = self.scene.seated_pose(goal)
        axis = self._quat_mat(quat)[:, 0]
        top = np.asarray(pos, float) + axis * (float(part.under_head_x) + float(part.head_height))
        depth = float(os.environ.get('RC_FLAT_PRESS_MM', '1.5')) / 1000.0
        hold = int(os.environ.get('RC_FLAT_PRESS_HOLD', '6'))
        try:
            uh = float(self.scene.bolt_points(name)['under_head'][2])
            seated_uh = float((np.asarray(pos, float) + axis * float(part.under_head_x))[2])
            if abs(uh - seated_uh) > 0.003:
                self.mark(f'flat press skipped: {name} is {1000 * (uh - seated_uh):+.1f} mm off its seat')
                return
        except Exception:
            pass
        above = np.array([top[0], top[1], top[2] + FLAT_PRESS_TIP + 0.015])
        q0 = self.env.target.copy()
        along = getattr(self, '_clear_along', None)
        pend = self._deferred() if getattr(self, '_deferred', None) is not None else None
        q_top = None
        if pend is not None:
            q_top = pend[4] if pend[4] is not None else self.ik(pend[1], pend[2], q0)
        cands = []
        for a in np.linspace(0.0, math.pi, 12, endpoint=False):
            rot = _top_down(self._yaw_near(a))
            for seed in [q0, *self._seeds()[1:]]:
                q = self.ik(above, rot, seed)
                if q is not None and self.limits_ok(q) and self.arm_clear(q):
                    cands.append((rot, q))
                    break
        if not cands:
            raise RuntimeError('no top-down pose over the bore')
        cost = lambda qa, qb: float(np.max(np.abs(np.asarray(qb) - np.asarray(qa))))
        plan = None
        for rot, q in sorted(cands, key=lambda c: cost(q0, c[1])):
            if self.path_clear(q0, q) and (along is None or along(q0, q, None)) and (q_top is None or self.path_clear(q_top, q)):
                plan = ('direct', rot, [q])
                break
        if plan is None and q_top is not None:
            for rot, q in sorted(cands, key=lambda c: cost(q_top, c[1])):
                if self.path_clear(q_top, q):
                    plan = ('from the climb', rot, [q])
                    break
        if plan is None:
            start = q_top if q_top is not None else q0
            best = None
            for rot, q in cands:
                for dz in (0.04, 0.08, 0.12):
                    qm = self.ik(above + np.array([0.0, 0.0, dz]), rot, q)
                    if qm is None or not self.limits_ok(qm) or (not self.path_clear(start, qm)) or (not self.path_clear(qm, q)):
                        continue
                    c = cost(start, qm) + cost(qm, q)
                    if best is None or c < best[0]:
                        best = (c, rot, [qm, q])
                    break
            if best is not None:
                plan = ('via a pose over the bore', best[1], best[2])
        self.mark(f"flat press {name}: head top z {top[2]:.4f}, depth {1000 * depth:.1f} mm, hold {hold}, {(plan[0] if plan else 'move()')}")
        self.held = None
        self.grip = CLOSED
        if plan is None:
            rot = cands[0][0]
            yield from self.move(above, rot)
        else:
            kind, rot, qs = plan
            if kind == 'direct' and pend is not None:
                yield from self._merge_into(lambda: self.move_q(qs[0]), None)
            else:
                for qq in qs:
                    yield from self.move_q(qq)
        yield from self.line(np.array([top[0], top[1], top[2] + FLAT_PRESS_TIP + 0.003]), rot, 0.004)
        yield from Expert.settle(self, 8)
        yield from self.line(np.array([top[0], top[1], top[2] + FLAT_PRESS_TIP - depth]), rot, 0.001)
        for _ in range(hold):
            yield from self._emit(np.zeros(6), self.grip)
        yield from self.line(above + np.array([0.0, 0.0, 0.01]), rot, self.p.retreat_speed)

    def _hole_release_dz(self, goal, seated_pos: np.ndarray) -> list[float]:
        low = list(self.p.release_hole)
        if self.p.hole_release == 'low' or goal.on:
            return low
        part = self.scene.part_spec(goal.part)
        top = self.scene.seat(goal.seat).top_z + (self.scene.part_spec(goal.on).thickness if goal.on else 0.0)
        tip_seated = float(seated_pos[2]) + float(part.tip_x)
        entry = top - 0.004 - tip_seated
        if self.p.hole_release == 'entry' or (self.p.hole_release == 'size' and part.length >= 0.06):
            return [entry]
        return [d for d in low if d < 0.02] + [entry]

    def set_down_flat(self, name: str) -> Iterator[dict]:
        part = self.scene.part_spec(name)
        spot = self.free_spot(self.scene.part_pose(name)[0])
        _, rot = self.scene.part_pose(name)
        targets = []
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            x = np.array([math.cos(a), math.sin(a), 0.0])
            targets.append(self._turn(rot[:, 0], x) @ rot)
        yield from self.place_pose(name, np.array([spot[0], spot[1], part.lying_radius]), targets, release_dz=[0.01, 0.02], open_width=part.across_flats)

    def lay_nut_flat(self, name: str) -> Iterator[dict]:
        part = self.scene.part_spec(name)
        pos, rot = self.scene.part_pose(name)
        normal = rot[:, 2]
        span = part.across_flats * 2 / math.sqrt(3.0)
        yield from self.pick_at(pos, math.atan2(normal[1], normal[0]) + math.pi / 2, span, name=name)
        spot = self.free_spot(pos)
        _, rot = self.scene.part_pose(name)
        rho, half = (part.across_flats / math.sqrt(3.0), 0.5 * part.thickness)
        targets, centres = ([], [])
        for e in map(math.radians, (50.0, 65.0, 40.0)):
            z = 0.012 + rho * math.cos(e) + half * math.sin(e)
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                n = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
                targets.append(self._turn(rot[:, 2], n) @ rot)
                centres.append(np.array([spot[0], spot[1], z]))
        self.mark(f'lay flat {name}')
        try:
            yield from self.place_poses(name, centres, targets, release_dz=0.0, open_width=span)
        except RuntimeError:
            if os.environ.get('RC_LAYFLAT_FALLBACK', '1').strip() != '1':
                raise
            self._held_on_edge = name
            self.mark(f'lay flat {name} unreachable: placing it from the on-edge grip')

    def flat_to_seat(self, goal) -> Iterator[dict]:
        name = goal.part
        part = self.scene.part_spec(name)
        for _ in range(2):
            if part.shape != 'nut' or part.across_flats > 0.04 or abs(float(self.scene.part_pose(name)[1][2, 2])) > 0.7 or (getattr(self, '_held_on_edge', None) == name):
                break
            yield from self.lay_nut_flat(name)
            if getattr(self, '_held_on_edge', None) == name:
                break
            yield from self.rest(name)
        pos, rot = self.scene.part_pose(name)
        normal = rot[:, 2]
        width = part_width(part)
        held = getattr(self, '_held_on_edge', None) == name
        self._held_on_edge = None
        if held:
            pass
        elif abs(normal[2]) > 0.7:
            yield from self.pick_at(pos, math.atan2(rot[1, 0], rot[0, 0]), width, min_pad_z=0.006, name=name, yaw_step=math.pi / 3 if part.shape == 'nut' else math.radians(15))
        else:
            span = part.across_flats * 2 / math.sqrt(3.0) if part.shape == 'nut' else width
            yield from self.pick_at(pos, math.atan2(normal[1], normal[0]) + math.pi / 2, span, name=name)
        tpos, quat = self.scene.seated_pose(goal)
        base = self._quat_mat(quat)
        flip = np.diag([1.0, -1.0, -1.0])
        step = 60 if part.shape == 'nut' else 45
        targets = [self._rz(math.radians(a)) @ base @ f for a in range(0, 360, step) for f in (np.eye(3), flip)]
        half = 0.5 * part.thickness
        if not goal.seat:
            tip = self.scene.bolt_points(goal.on)['tip']
            tpos = np.array([tpos[0], tpos[1], tpos[2]])
            dz = [float(tip[2]) + 0.01 + half - float(tpos[2])]
            bolt = self.scene.part_spec(goal.on)
            bearing_width = 0.5 * (bolt.across_flats - part.hole)
            if 0 < bearing_width < part.thickness:
                dz.insert(0, 2 * part.thickness)
        else:
            seat = self.scene.seat(goal.seat)
            if seat.kind == 'hex_pocket':
                dz = [seat.top_z + half + self.p.release_pocket - float(tpos[2])]
            else:
                dz = [0.003, 0.008]
        yield from self.place_pose(name, tpos, targets, release_dz=dz, open_width=width)

    def pick_leaning(self, point: np.ndarray, yaw: float, width: float, toward: np.ndarray, name: str, tilt: float=math.radians(25)) -> Iterator[dict]:
        d = np.array([toward[0], toward[1], 0.0])
        d /= max(1e-09, float(np.linalg.norm(d)))
        pad = np.array([point[0], point[1], max(float(point[2]) + self.p.grasp_raise, 0.008)])
        for cand in (self._yaw_near(yaw), self._yaw_near(yaw) + math.pi):
            r0 = _top_down(cand)
            y = r0[:, 1]
            phi = tilt if float(r0[:, 0] @ d) >= 0 else -tilt
            k = np.array([[0, -y[2], y[1]], [y[2], 0, -y[0]], [-y[1], y[0], 0]])
            rot = (np.eye(3) + math.sin(phi) * k + (1 - math.cos(phi)) * k @ k) @ r0
            palm = pad - rot[:, 2] * pad_depth(width)
            above = palm - rot[:, 2] * self.p.approach_dz
            z_high = self.reachable_z(above, rot)
            if z_high is None or any((self.ik(p_, rot, self.env.target) is None for p_ in (palm, above))):
                continue
            self.mark(f'pick leaning {np.round(point, 3).tolist()}')
            yield from self.gripper(self.open_for(width), 4)
            yield from self.rise()
            yield from self.move(np.array([above[0], above[1], max(z_high, above[2])]), rot)
            yield from self.line(above, rot, self.p.retreat_speed)
            yield from self.approach(palm, rot, contact_stop=True)
            self._record_grasp(name, palm, rot)
            yield from self.gripper(CLOSED)
            yield from self.lift(palm[:2], rot)
            return
        yield from self.pick_at(point, yaw, width, name=name)

    def bolt_standing_in_tray(self, goal) -> Iterator[dict]:
        env = self.env
        name = goal.part
        part = self.scene.part_spec(name)
        pts = self.scene.bolt_points(name)
        axis = pts['axis']
        pos, quat = self.scene.seated_pose(goal)
        base = self._quat_mat(quat)
        upright = [self._rz(a) @ base for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
        self._table_press_ok = True
        top = self.scene.seat(goal.seat).floor_z + part.head_height + part.length
        if abs(float(axis[2])) < 0.3 and top < 0.115:
            grip = pts['tip'] + (pts['head'] - pts['tip']) / np.linalg.norm(pts['head'] - pts['tip']) * 0.025
            yield from self.pick_leaning(grip, math.atan2(axis[1], axis[0]) + math.pi / 2, part.diameter * 1.5, pts['head'] - pts['tip'], name)
        else:
            grip = pts['tip'] + (pts['head'] - pts['tip']) / np.linalg.norm(pts['head'] - pts['tip']) * 0.015
            yield from self.pick_at(grip, math.atan2(axis[1], axis[0]) + math.pi / 2, part.diameter * 1.5, name=name)
        self._table_press_ok = False
        try:
            yield from self.place_pose(name, pos, upright, release_dz=list(self.p.release_standing), open_width=part.diameter * 1.5)
            return
        except RuntimeError:
            pass
        tilted = []
        for tilt in (math.radians(8), math.radians(15)):
            for d in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                axis = np.array([math.cos(d), math.sin(d), 0.0])
                k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                r_tilt = np.eye(3) + math.sin(tilt) * k + (1 - math.cos(tilt)) * k @ k
                tilted += [r_tilt @ self._rz(a) @ base for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        yield from self.place_pose(name, pos, tilted, release_dz=list(self.p.release_standing), open_width=part.diameter * 1.5)

    def actions(self) -> Iterator[dict]:
        env = self.env
        for goal in self.scene.goals:
            if goal.seat == 'tray' and goal.pose == 'standing' and (self.scene.part_spec(goal.part).shape == 'bolt'):
                yield from self.bolt_standing_in_tray(goal)
            elif goal.seat == 'tray':
                yield from self.pick(goal.part)
                pos, quat = self.scene.seated_pose(goal)
                rmat = np.zeros(9)
                mujoco.mju_quat2Mat(rmat, quat)
                ax = rmat.reshape(3, 3)[:, 0]
                yield from self.place_lying(goal.part, pos, math.atan2(ax[1], ax[0]))
            elif goal.seat and self.scene.seat(goal.seat).kind == 'hole_vertical' and (self.scene.part_spec(goal.part).shape == 'bolt'):
                yield from self.bolt_to_hole(goal)
            elif not goal.seat or self.scene.part_spec(goal.part).shape in ('nut', 'washer'):
                yield from self.flat_to_seat(goal)
            else:
                raise NotImplementedError(f'{goal.part} -> {goal.seat}')
        while True:
            yield from self._emit(np.zeros(6), self.grip)
