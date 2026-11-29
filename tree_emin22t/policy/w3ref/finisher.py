from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any, Iterator
import numpy as np
from .classical.kinematics import PAD_HALF_WIDTH_X, PAD_TIP_BOLT_M16, PAD_TIP_BOLT_M24, PAD_TIP_BOLT_M30, PAD_TIP_CLOSED, PAD_TIP_NUT_FLAT, closest_hex_yaw, fk_pose, site_rot_from_zx, site_rot_from_zy, slerp_rot, wrap_angle
from .classical.scene_interface import FASTENER_GEOM, SEAT_LOCAL_GEOM, PartEstimate, is_part_in_seat
StepCommand = tuple

def bolt_pad_tip(model: str) -> float:
    d = FASTENER_GEOM.get(model, FASTENER_GEOM['bolt_m16x50'])['diameter']
    return PAD_TIP_BOLT_M16 if d <= 0.0165 else PAD_TIP_BOLT_M24 if d <= 0.0245 else PAD_TIP_BOLT_M30

def bolt_geom(model: str) -> dict[str, float]:
    return FASTENER_GEOM.get(model, FASTENER_GEOM['bolt_m16x50'])

def bolt_grasp_d_along(model: str) -> float:
    g = bolt_geom(model)
    return float(min(0.004, g['under_head_x'] - PAD_HALF_WIDTH_X - 0.0025))

def bolt_axis_height_when_lying(model: str) -> float:
    g = bolt_geom(model)
    return 0.5 * (0.5 * g['diameter'] + 0.5 * g['across_flats'])

def seat_clearance(model: str, seat_id: str) -> float:
    sg = SEAT_LOCAL_GEOM[seat_id]
    if sg['kind'] == 'hole_vertical':
        return float(sg['diameter'] - bolt_geom(model)['diameter'])
    if sg['kind'] == 'hex_pocket':
        return float(sg['across_flats'] - FASTENER_GEOM.get(model, FASTENER_GEOM['nut_m30'])['across_flats'])
    return 0.02

def search_pattern(clearance: float, chamfer: float, attempt: int=0) -> list[tuple[float, float]]:
    R = float(np.clip(0.5 * (chamfer + clearance), 0.003, 0.0075))
    if attempt == 0:
        return [(0.0, 0.0)] + [(0.5 * R * math.cos(k * math.pi / 2), 0.5 * R * math.sin(k * math.pi / 2)) for k in range(4)]
    if attempt == 1:
        return [(R * math.cos(k * math.pi / 4), R * math.sin(k * math.pi / 4)) for k in range(8)]
    return [(1.4 * R * math.cos(k * math.pi / 2 + math.pi / 4), 1.4 * R * math.sin(k * math.pi / 2 + math.pi / 4)) for k in range(4)]

@dataclass
class HeldPart:
    model: str
    kind: str
    ee_at_grasp: np.ndarray
    d_along: float = 0.0
    axis_height: float = 0.0
    nut_pad_bottom: float = 0.0

@dataclass
class FinishResult:
    ok: bool
    reason: str
    stages: list[dict[str, Any]] = field(default_factory=list)

@dataclass
class Tolerances:
    depth: float = 0.004
    tilt: float = math.radians(3.5)
    yaw: float = math.radians(4.0)
    xy_floor: float = 0.0025

class PlacementFinisher:

    def __init__(self, ctrl: Any, tol: Tolerances | None=None, max_release_tries: int=3) -> None:
        self.c = ctrl
        self.tol = tol or Tolerances()
        self.max_release_tries = max_release_tries

    def finish(self, held: HeldPart, seat_id: str, goal: Any=None) -> Iterator[StepCommand]:
        c = self.c
        sg = SEAT_LOCAL_GEOM[seat_id]
        seats, fyaw, _ = c._get_filtered_fixture()
        seat_xyz = np.asarray(seats[seat_id], float)
        if held.kind == 'bolt':
            plan = self._bolt_plan(held, seat_id, sg, seat_xyz, fyaw)
        else:
            plan = self._nut_plan(held, seat_id, sg, seat_xyz, fyaw)
        plan['seat_id'] = seat_id
        stages: list[dict[str, Any]] = []
        yield from self._approach(plan)
        yield from self._refine_held(plan, held)
        released_ok = False
        for attempt in range(self.max_release_tries):
            yield from self._descend_with_search(plan, attempt)
            chk = self._check_alignment(plan)
            chk['attempt'] = attempt
            stages.append(chk)
            c._log('finisher_align', seat=seat_id, **{k: round(v, 4) if isinstance(v, float) else v for k, v in chk.items()})
            if chk['ok']:
                released_ok = True
                break
            if attempt + 1 < self.max_release_tries:
                yield from self._lift_and_correct(plan, chk)
        yield from c._grip_hold(plan['g_release'], steps=12, early_stop=True)
        yield from self._retreat(plan)
        ok, why = (yield from self._verify(held, seat_id, goal))
        return FinishResult(ok=ok, reason=('aligned_release; ' if released_ok else 'forced_release; ') + why, stages=stages)

    def _bolt_plan(self, held: HeldPart, seat_id: str, sg: dict, seat_xyz: np.ndarray, fyaw: float) -> dict[str, Any]:
        g = bolt_geom(held.model)
        top_z = float(sg['top_z'])
        z_s_held = float(held.ee_at_grasp[2] - held.axis_height)
        p_s_b = np.array([held.d_along, 0.0, z_s_held])
        approach_xy = np.array([math.cos(fyaw), math.sin(fyaw), 0.0])
        rot = site_rot_from_zx(approach_xy, np.array([0.0, 0.0, -1.0]))
        off = rot @ p_s_b
        pad_tip = bolt_pad_tip(held.model)
        pad_z_drop = abs(rot[2, 0]) * PAD_HALF_WIDTH_X + abs(rot[2, 1]) * 0.012 + max(0.0, -rot[2, 2]) * pad_tip
        min_site_z = top_z + 0.002 + pad_z_drop
        b_pre = np.array([seat_xyz[0], seat_xyz[1], top_z + 0.025 - g['tip_x']])
        s_pre = b_pre - off
        corner = g['across_flats'] / math.sqrt(3.0)
        head_sink = float(np.clip(0.5 * sg['diameter'] + sg['chamfer'] - corner, 0.0, sg['chamfer']))
        b_seated_z = top_z - head_sink - g['under_head_x']
        s_ins_z = max(min_site_z, b_seated_z - off[2] + 0.002)
        s_ins = np.array([seat_xyz[0] - off[0], seat_xyz[1] - off[1], s_ins_z])
        clearance = seat_clearance(held.model, seat_id)
        return {'kind': 'bolt', 'rot': rot, 's_pre': s_pre, 's_end': s_ins, 'wrist_up': True, 'grip': 0.0, 's_transit': np.array([s_pre[0], s_pre[1], 0.275]), 'g_release': 0.65, 'clearance': clearance, 'chamfer': float(sg['chamfer']), 'stall_lag': 0.006, 'stall_margin': 0.004, 'seat_xyz': seat_xyz, 'fyaw': fyaw, 'pad_tip': pad_tip, 'xy_tol': max(self.tol.xy_floor, 0.5 * clearance + 0.001)}

    def _nut_plan(self, held: HeldPart, seat_id: str, sg: dict, seat_xyz: np.ndarray, fyaw: float) -> dict[str, Any]:
        c = self.c
        top_z, floor_z = (float(sg['top_z']), float(sg['floor_z']))
        nut = FASTENER_GEOM.get(held.model, FASTENER_GEOM['nut_m30'])
        flat_normal_yaw = math.pi / 2.0 + fyaw
        des_y_yaw = closest_hex_yaw(c._cur_y_yaw(), flat_normal_yaw)
        rot = site_rot_from_zy(np.array([0.0, 0.0, -1.0]), np.array([math.cos(des_y_yaw), math.sin(des_y_yaw), 0.0]))
        s_end_z = max(floor_z + 0.001, top_z - 0.013) + held.nut_pad_bottom + PAD_TIP_NUT_FLAT
        s_pre = np.array([seat_xyz[0], seat_xyz[1], top_z + 0.045 + PAD_TIP_NUT_FLAT])
        clearance = seat_clearance(held.model, seat_id)
        return {'kind': 'nut', 'rot': rot, 'des_y_yaw': des_y_yaw, 'flat_normal_yaw': flat_normal_yaw, 'wrist_up': False, 's_pre': s_pre, 's_end': np.array([seat_xyz[0], seat_xyz[1], s_end_z]), 'grip': 0.0, 's_transit': np.array([seat_xyz[0], seat_xyz[1], 0.295]), 'g_release': 0.8, 'clearance': clearance, 'chamfer': float(sg['chamfer']), 'stall_lag': 0.0055, 'stall_margin': 0.004, 'seat_xyz': seat_xyz, 'fyaw': fyaw, 'pad_tip': PAD_TIP_NUT_FLAT, 'tap_z': floor_z + nut['thickness'] + 0.0009 + PAD_TIP_CLOSED, 'top_z': top_z, 'xy_tol': max(self.tol.xy_floor, 0.5 * clearance + 0.0005)}

    def _approach(self, p: dict) -> Iterator[StepCommand]:
        c = self.c
        if p['kind'] == 'bolt':
            q_ins = c.ik.solve(p['s_end'], p['rot'], c.q_target, wrist_up=True).q
            q_pre = c.ik.solve(p['s_pre'], p['rot'], q_ins, wrist_up=True).q
            q_tr = c.ik.solve(p['s_transit'], p['rot'], q_pre, wrist_up=True).q
            q_cur = c.q_target.copy()
            if q_cur[4] * q_tr[4] < 0.0:
                q_mid = 0.5 * (q_cur + q_tr)
                q_mid[1] = min(float(q_mid[1]), -1.55)
                q_mid[2] = min(float(q_mid[2]), 1.75)
                yield from c._move_joint(q_mid, 0.0, settle=0)
            yield from c._move_joint(q_tr, 0.0, settle=2)
            yield from c._move_cartesian(p['s_pre'], p['rot'], 0.0, pos_speed=0.016, settle=3, wrist_up=True)
        else:
            yield from c._move_cartesian(p['s_transit'], p['rot'], 0.0, pos_speed=0.025, rot_speed=0.16, settle=2)
            yield from c._move_cartesian(p['s_pre'], p['rot'], 0.0, pos_speed=0.016, settle=3)

    def _refine_held(self, p: dict, held: HeldPart) -> Iterator[StepCommand]:
        c = self.c
        exp_c = None
        if p['kind'] == 'bolt':
            g = bolt_geom(held.model)
            z_s_held = float(held.ee_at_grasp[2] - held.axis_height)
            off = p['rot'] @ np.array([held.d_along, 0.0, z_s_held])
            exp_c = p['s_pre'] + off
        else:
            exp_c = p['s_pre'] + np.array([0.0, 0.0, -(PAD_TIP_NUT_FLAT + held.nut_pad_bottom)])
        yield c._emit_hold(0.0, want_vision=True)
        yield c._emit_hold(0.0, want_vision=True)
        yield c._emit_hold(0.0, want_vision=False)
        sc = c.scene
        best = None
        if sc is not None:
            for q in sc.parts:
                if q.kind != held.kind or q.confidence < 0.3:
                    continue
                d = float(np.linalg.norm(q.position[:2] - exp_c[:2]))
                if d < 0.05 and (best is None or d < best[0]):
                    best = (d, q)
        info = {'expected_xy': [round(float(exp_c[0]), 4), round(float(exp_c[1]), 4)]}
        if best is not None:
            q = best[1]
            info.update(seen_xy=[round(float(q.position[0]), 4), round(float(q.position[1]), 4)], seen_z=round(float(q.position[2]), 4), conf=round(float(q.confidence), 2))
            p['held_seen'] = q
        c._log('held_view', **info)

    def _rot_for(self, p: dict, dyaw: float) -> np.ndarray:
        if p['kind'] == 'nut' and abs(dyaw) > 1e-09:
            y = p['des_y_yaw'] + dyaw
            return site_rot_from_zy(np.array([0.0, 0.0, -1.0]), np.array([math.cos(y), math.sin(y), 0.0]))
        return p['rot']

    def _descend_with_search(self, p: dict, attempt: int) -> Iterator[StepCommand]:
        c = self.c
        pts = search_pattern(p['clearance'], p['chamfer'], attempt)
        trials: list[tuple[float, float, float]] = [(ox, oy, 0.0) for ox, oy in pts]
        if p['kind'] == 'nut':
            yaws = [(0.0, 0.0, math.radians(a)) for a in ((6, -6) if attempt == 0 else (12, -12))]
            trials = trials[:1] + yaws + trials[1:] if attempt == 0 else yaws + trials
        s_pre, s_end = (p['s_pre'], p['s_end'])
        for idx, (ox, oy, dyaw) in enumerate(trials):
            rot = self._rot_for(p, dyaw)
            p_start, p_end = (s_pre + [ox, oy, 0.0], s_end + [ox, oy, 0.0])
            if idx > 0:
                cur, _ = fk_pose(c.q_target)
                z = max(float(cur[2]) + 0.012, float(s_pre[2]) - 0.006 if p['kind'] == 'bolt' else float(s_end[2]) + 0.015)
                yield from c._move_cartesian(np.array([cur[0], cur[1], z]), rot, 0.0, pos_speed=0.016, max_step=0.035, settle=1, wrist_up=p['wrist_up'])
                yield from c._move_cartesian(np.array([p_start[0], p_start[1], z]), rot, 0.0, pos_speed=0.016, max_step=0.035, settle=2, wrist_up=p['wrist_up'])
            pos0, rot0 = fk_pose(c.q_target)
            n_seg = max(1, int(math.ceil(float(np.linalg.norm(p_end - pos0)) / 0.006)))
            q_prev = c.q_target.copy()
            stall, stalled = (0, False)
            for i in range(1, n_seg + 1):
                t = i / n_seg
                q_t = c.ik.solve(pos0 + t * (p_end - pos0), slerp_rot(rot0, rot, t), q_prev, wrist_up=p['wrist_up']).q
                q_prev = q_t
                for _ in range(30):
                    if float(np.max(np.abs(q_t - c.q_target))) <= 0.0002:
                        break
                    yield c._emit_toward(q_t, 0.0, max_step=0.03, want_vision=False)
                    cmd_p, _ = fk_pose(c.q_target)
                    lag = float(c.proprio['ee_pos'][2] - cmd_p[2])
                    if lag > p['stall_lag'] and cmd_p[2] > p_end[2] + p['stall_margin']:
                        stall += 1
                        if stall >= 6:
                            stalled = True
                            break
                    else:
                        stall = max(0, stall - 1)
                if stalled:
                    break
            if not stalled:
                for _ in range(8):
                    yield c._emit_toward(q_prev, 0.0, max_step=0.025, want_vision=False)
                    if float(np.max(np.abs(c.proprio['joint_pos'] - q_prev))) < 0.008 and float(np.max(np.abs(c.proprio['joint_vel']))) < 0.04:
                        break
                if float(c.proprio['ee_pos'][2] - p_end[2]) <= self.tol.depth:
                    p['last_offset'] = (ox, oy, dyaw)
                    return
                p['blocked_at'] = float(c.proprio['ee_pos'][2] - p_end[2])
                c._log('trial_blocked', idx=idx, off=[round(ox, 4), round(oy, 4), round(dyaw, 3)], depth_err=round(p['blocked_at'], 4))
        p['last_offset'] = None

    def _check_alignment(self, p: dict) -> dict[str, Any]:
        c = self.c
        ee, R = (c.proprio['ee_pos'], c.proprio['ee_rot'])
        s_end = p['s_end']
        off = p.get('last_offset')
        ox, oy = (off[0], off[1]) if off else (0.0, 0.0)
        xy_err = float(np.linalg.norm(ee[:2] - (s_end[:2] + [ox, oy])))
        depth_err = float(ee[2] - s_end[2])
        out = {'xy_err': xy_err, 'depth_err': depth_err, 'search_offset': [round(ox, 4), round(oy, 4)]}
        if p['kind'] == 'bolt':
            axis = -R[:, 0]
            tilt = float(math.acos(float(np.clip(axis[2], -1, 1))))
            out['tilt'] = tilt
            out['ok'] = bool(off is not None and depth_err <= self.tol.depth and (tilt <= self.tol.tilt) and (xy_err <= p['xy_tol'] + 0.004))
        else:
            cur_y = math.atan2(float(R[1, 1]), float(R[0, 1]))
            yaw_err = abs(wrap_angle(6.0 * (cur_y - p['flat_normal_yaw']))) / 6.0
            out['yaw_err'] = yaw_err
            out['ok'] = bool(off is not None and depth_err <= self.tol.depth and (yaw_err <= self.tol.yaw) and (xy_err <= p['xy_tol'] + 0.004))
        return out

    def _lift_and_correct(self, p: dict, chk: dict) -> Iterator[StepCommand]:
        c = self.c
        cur, _ = fk_pose(c.q_target)
        z_up = max(float(cur[2]) + 0.01, float(p['s_pre'][2]) - 0.01)
        yield from c._move_cartesian(np.array([cur[0], cur[1], z_up]), p['rot'], 0.0, pos_speed=0.014, max_step=0.035, settle=1, wrist_up=p['wrist_up'])
        seats, fyaw, _ = c._get_filtered_fixture()
        seat_xyz = np.asarray(seats[self._seat_id(p)], float)
        shift = np.array([seat_xyz[0] - p['seat_xyz'][0], seat_xyz[1] - p['seat_xyz'][1], 0.0])
        p['s_pre'] = p['s_pre'] + shift
        p['s_end'] = p['s_end'] + shift
        p['seat_xyz'] = seat_xyz
        yield from c._move_cartesian(np.array([p['s_pre'][0], p['s_pre'][1], z_up]), p['rot'], 0.0, pos_speed=0.014, max_step=0.035, settle=2, wrist_up=p['wrist_up'])

    @staticmethod
    def _seat_id(p: dict) -> str:
        return p['seat_id']

    def _retreat(self, p: dict) -> Iterator[StepCommand]:
        c = self.c
        if p['kind'] == 'bolt':
            yield from c._move_cartesian(p['s_transit'], p['rot'], p['g_release'], pos_speed=0.025, settle=1, wrist_up=True)
        else:
            cur, _ = fk_pose(c.q_target)
            s_clear = np.array([p['seat_xyz'][0], p['seat_xyz'][1], p['top_z'] + 0.042 + PAD_TIP_CLOSED])
            yield from c._move_cartesian(s_clear, p['rot'], p['g_release'], pos_speed=0.024, settle=1)
            yield from c._grip_hold(0.0, steps=10, early_stop=True)
            s_tap = np.array([p['seat_xyz'][0], p['seat_xyz'][1], p['tap_z']])
            yield from c._move_cartesian(s_tap, p['rot'], 0.0, pos_speed=0.01, max_step=0.03, settle=2)
            yield from c._move_cartesian(p['s_transit'], p['rot'], p['g_release'], pos_speed=0.026, settle=1)
            for i in range(10):
                yield c._emit_hold(p['g_release'], want_vision=i == 8)

    def _verify(self, held: HeldPart, seat_id: str, goal: Any) -> Iterator[StepCommand]:
        c = self.c
        grip = 0.65 if held.kind == 'bolt' else 0.8
        yield from c._move_to_vantage(grip=grip)
        yield c._emit_hold(grip, want_vision=True)
        scene = c.scene
        if scene is None:
            return (True, 'no_scene')
        seat_xy = np.asarray(scene.seats[seat_id], float)[:2]
        cands = [q for q in scene.parts if q.kind == held.kind and q.confidence >= 0.35]
        near = [q for q in cands if float(np.linalg.norm(q.position[:2] - seat_xy)) < 0.06]
        for q in sorted(near, key=lambda q: float(np.linalg.norm(q.position[:2] - seat_xy))):
            if is_part_in_seat(q, seat_id, scene):
                return (True, 'in_seat')
        if near:
            q = near[0]
            return (False, f'perched d_xy={float(np.linalg.norm(q.position[:2] - seat_xy)):.3f} z={float(q.position[2]):.3f}')
        elsewhere = c._select(goal, min_confidence=0.6, ignore_seated=True) if goal is not None else None
        if elsewhere is not None and float(elsewhere.position[1]) < 0.05:
            return (False, f'fell_out at {np.round(elsewhere.position[:2], 3).tolist()}')
        return (False, 'unverified_not_seen')
