from __future__ import annotations
import dataclasses
import json
import math
import os
import sys
import time
from typing import Iterator
import mujoco
import numpy as np
try:
    from . import expert as _ex
except ImportError:
    import expert as _ex
Expert = _ex.Expert
_top_down, SAFE_Z, RETREAT, OPEN, CLOSED = (_ex._top_down, _ex.SAFE_Z, _ex.RETREAT, _ex.OPEN, _ex.CLOSED)
DT = 0.05
SUBSTEPS = 10
ALPHA = 0.005 / 0.1
RHO = (1.0 - ALPHA) ** SUBSTEPS
KP = np.array((2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0))
KV = np.array((237.0, 232.0, 105.0, 13.0, 11.0, 10.0))
STOP_SPEED = 0.6

@dataclasses.dataclass
class MotionParams:
    cruise: float = 0.45
    accel: float = 3.0
    lat_accel: float = 3.0
    joint_step: float = 0.045
    joint_accel: float = 12.0
    blend: float = 0.05
    descend_speed: float = 0.08
    gentle_speed: float = 0.08
    medium_speed: float = 0.35
    transit_z: float = 0.28
    lift_split: bool = False
    place_rank: int = 0
    place_transit_z: float = 0.34
    lead_gain: float = 1.0
    guard_speed: float = 0.48
    stop_margin: float = 0.55
    close_lead: int = 1
    close_min: int = 3
    close_still: int = 2
    close_still_tol: float = 0.004
    close_max: int = 18
    creep_speed: float = 0.05
    creep_max: int = 16
    thin_z: float = 0.008
    release_steps: int = 2
    settle_tol: float = 0.0025
    settle_max: int = 8
    hold_settle_tol: float = 0.008
    hold_settle_max: int = 3
    contact_settle_max: int = 8
    preopen: bool = False
    contact_lag: float = 0.012
    sample: float = 0.005
    slip_m: float = 0.005
    slip_rad: float = 0.07
    slip_min_scale: float = 0.4
    rollout: bool = True

    @classmethod
    def from_env(cls, overrides: dict | None=None) -> 'MotionParams':
        p = cls()
        for src in (json.loads(os.environ.get('RC_MOTION_PARAMS') or '{}'), overrides or {}):
            for k, v in src.items():
                if not hasattr(p, k):
                    raise KeyError(f'MotionParams has no field {k}')
                setattr(p, k, type(getattr(p, k))(v))
        return p

def _log_rot(r: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    a = math.acos(c)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if a < 1e-09:
        return 0.5 * v
    if a > math.pi - 0.0001:
        k = int(np.argmax(np.diag(r)))
        ax = (r[:, k] + np.eye(3)[k]) / math.sqrt(max(1e-12, 2.0 * (1.0 + r[k, k])))
        return ax / np.linalg.norm(ax) * a
    return v * (a / (2.0 * math.sin(a)))

def _exp_rot(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * kx + (1 - math.cos(a)) * kx @ kx

class _EnvView:

    def __init__(self, env, fx: 'FastExpert') -> None:
        object.__setattr__(self, '_env', env)
        object.__setattr__(self, '_fx', fx)

    @property
    def target(self):
        fx = self._fx
        return fx._cursor_q.copy() if fx._queue else self._env.target

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)

class Plan:

    def __init__(self, targets, grips, contact, info) -> None:
        self.targets, self.grips, self.contact, self.info = (targets, grips, contact, info)

class FastExpert(Expert):

    def __init__(self, env, scene=None, trust_planned_grasp: bool=False, params=None, motion: dict | None=None) -> None:
        super().__init__(env, scene=scene, trust_planned_grasp=trust_planned_grasp, params=params)
        motion = dict(motion or {})
        expert_over = motion.pop('expert', {})
        self.mp = MotionParams.from_env(motion)
        self.p.transit_z = self.mp.transit_z
        for k, v in expert_over.items():
            if not hasattr(self.p, k):
                raise KeyError(f'unknown expert parameter {k!r}')
            setattr(self.p, k, tuple(v) if isinstance(v, list) else type(getattr(self.p, k))(v))
        self.real = env
        self.env = _EnvView(env, self)
        self._queue: list[dict] = []
        self._cursor_q = np.array(env.target, dtype=float)
        self._qc = np.array(getattr(env, 'q_cmd', env.target), dtype=float)
        self._holding = False
        self._contact_stopped = False
        self.plans: list[dict] = []
        self._tool0 = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'tool0')
        _announce(f'fast (FastExpert: planned moves, cruise {self.mp.cruise:g} m/s, joint step {self.mp.joint_step:g} rad)')

    def _push(self, seg: dict) -> None:
        if not self._queue:
            self._cursor_q = np.array(self.real.target, dtype=float)
        self._queue.append(seg)
        self._cursor_q = np.array(seg['q_end'], dtype=float)

    def _speed_of(self, speed_m: float | None, contact: bool) -> float:
        if contact:
            return self.mp.descend_speed
        if speed_m is None:
            return self.mp.cruise
        if speed_m <= 0.0065:
            return self.mp.gentle_speed
        if speed_m <= 0.0155:
            return self.mp.medium_speed
        return self.mp.cruise

    def move(self, pos, rot, speed: float | None=None) -> Iterator[dict]:
        q0 = self.env.target
        goal = self.ik(pos, rot, q0)
        for seed in self._seeds()[1:]:
            if goal is not None:
                break
            goal = self.ik(pos, rot, seed)
        if goal is None:
            raise RuntimeError(f'IK failed for {np.round(pos, 3)}')
        self._push({'kind': 'cart', 'pos': np.array(pos, float), 'rot': np.array(rot, float), 'q_end': goal, 'v': self.mp.cruise, 'contact': False, 'base': ('move_q', speed)})
        return
        yield

    def move_q(self, goal, speed: float | None=None) -> Iterator[dict]:
        self._push({'kind': 'joint', 'q_end': np.array(goal, float), 'v': self.mp.cruise, 'contact': False, 'base': ('move_q', speed)})
        return
        yield

    def line(self, pos, rot, speed_m: float=0.006, stop_on_contact: bool=False) -> Iterator[dict]:
        q0 = self.env.target
        goal = self.ik(pos, rot, q0)
        if goal is None:
            for seed in self._seeds()[1:]:
                goal = self.ik(pos, rot, seed)
                if goal is not None:
                    break
        if goal is None:
            raise RuntimeError(f'IK failed on line at {np.round(pos, 3)}')
        self._push({'kind': 'cart', 'pos': np.array(pos, float), 'rot': np.array(rot, float), 'q_end': goal, 'v': self._speed_of(speed_m, stop_on_contact), 'contact': bool(stop_on_contact), 'base': ('line', speed_m)})
        return
        yield

    def settle(self, max_steps: int=25) -> Iterator[dict]:
        if self._queue and (not self._holding):
            return
        if self._holding and self.mp.lift_split and self._is_lift(self._queue):
            yield from self._flush(count=1)
        else:
            yield from self._flush()
        if self._holding:
            yield from self._settle_to(self.mp.hold_settle_tol, min(max_steps, self.mp.hold_settle_max))
        else:
            yield from self._settle_to(self.mp.settle_tol, min(max_steps, self.mp.settle_max))

    def _is_lift(self, queue: list[dict]) -> bool:
        if len(queue) != 2 or any((seg['kind'] != 'cart' or seg['contact'] for seg in queue)):
            return False
        a, b = (queue[0]['pos'], queue[1]['pos'])
        return bool(queue[0]['v'] <= self.mp.gentle_speed + 1e-09 and np.linalg.norm(a[:2] - b[:2]) < 0.001 and (b[2] > a[2] + 0.01))

    def _settle_to(self, tol: float, n: int) -> Iterator[dict]:
        for _ in range(n):
            if np.max(np.abs(self.real.data.qpos[:6] - self.real.target)) < tol:
                return
            yield from self._step(np.zeros(6), self.grip)

    def _emit(self, delta, grip) -> Iterator[dict]:
        yield from self._flush()
        for a in Expert._emit(self, delta, grip):
            self._track(np.asarray(a['values'], float))
            yield a

    def _step(self, delta, grip) -> Iterator[dict]:
        self.log.append(self.snapshot())
        self._track(np.asarray(delta, float))
        yield {'values': [float(v) for v in delta], 'gripper': float(grip)}

    def _track(self, values: np.ndarray) -> None:
        tgt = np.clip(np.asarray(self.real.target, float) + np.clip(values, -0.05, 0.05), self.lo, self.hi)
        self._qc = tgt + RHO * (self._qc - tgt)

    def snapshot(self) -> dict:
        env = self.real
        return {'q_target': env.target.tolist(), 'parts': {n: [self.scene.part_pose(n)[0].tolist(), self.scene.part_pose(n)[1].tolist()] for n in self.scene.part_names()}}

    def place_poses(self, *args, **kwargs) -> Iterator[dict]:
        low = self.p.transit_z
        self.p.transit_z = max(low, self.mp.place_transit_z)
        try:
            if self.mp.place_rank > 0:
                yield from self._place_ranked(*args, **kwargs)
            else:
                yield from super().place_poses(*args, **kwargs)
        finally:
            self.p.transit_z = low

    def _place_ranked(self, name, positions, targets_r, release_dz=0.004, open_width=0.05) -> Iterator[dict]:
        yield from self.settle()
        q_now = np.asarray(self.env.target, float)
        r_rel, p_rel = self._held_rel(name)
        dz = release_dz[0] if isinstance(release_dz, (list, tuple)) else release_dz
        cost = []
        for i, (pos, rt) in enumerate(zip(positions, targets_r)):
            rp = rt @ r_rel.T
            best = None
            if rp[2, 2] <= 0.2:
                pp = np.asarray(pos, float) + np.array([0.0, 0.0, dz]) - rp @ p_rel
                for seed in self._seeds():
                    q = self.ik(pp, rp, seed)
                    if q is not None:
                        t = float(np.max(np.abs(q - q_now)))
                        best = t if best is None else min(best, t)
            cost.append((best if best is not None else 1000000000.0, i))
        order = [i for c, i in sorted(cost) if c < 1000000000.0]
        groups = [order[:self.mp.place_rank]] if 0 < len(order[:self.mp.place_rank]) < len(positions) else []
        for group in groups:
            try:
                self.mark(f'place ranked: candidates {group} of {len(positions)}, joint travel {[round(c, 2) for c, i in sorted(cost)[:len(group)]]} rad')
                yield from super().place_poses(name, [positions[i] for i in group], [targets_r[i] for i in group], release_dz, open_width)
                return
            except RuntimeError as exc:
                if 'no collision-free placement' not in str(exc):
                    raise
        yield from super().place_poses(name, positions, targets_r, release_dz, open_width)

    def pick(self, name: str) -> Iterator[dict]:
        part = self.scene.part_spec(name)
        g, _ = self.grasp_point(name)
        thin = float(g[2]) <= 0.006
        self._pick_width = None if thin else part.diameter if part.shape == 'bolt' else _ex.part_width(part)
        try:
            yield from super().pick(name)
        finally:
            self._pick_width = None

    def gripper(self, value: float, steps: int | None=None) -> Iterator[dict]:
        p = self.mp
        if value <= _ex.CLOSED + 0.05:
            pend = getattr(self, '_pending', None)
            thin = pend is not None and float(pend[1][2]) < p.thin_z
            lead, cmin, cstill, ctol = (0, 4, 3, 0.004) if thin else (p.close_lead, p.close_min, p.close_still, p.close_still_tol)
            yield from self._flush(close_at=lead, close_value=value)
            self.grip = value
            last, still = (self.gripper_opening(), 0)
            for i in range(p.close_max):
                yield from self._step(np.zeros(6), value)
                now = self.gripper_opening()
                still = still + 1 if abs(now - last) < ctol else 0
                last = now
                if i + 1 >= cmin and still >= cstill:
                    break
            if thin:
                yield from self._creep(value)
            self._holding = True
            if value == _ex.CLOSED:
                self._finish_grasp()
            return
        if not self._holding:
            if p.preopen and value >= _ex.OPEN - 1e-06 and getattr(self, '_pick_width', None):
                value = self.open_for(self._pick_width)
            self.grip = value
            return
        yield from self._flush()
        yield from self._settle_to(p.settle_tol, p.contact_settle_max if self._contact_stopped else p.settle_max)
        self.grip = value
        for _ in range(p.release_steps):
            yield from self._step(np.zeros(6), value)
        self._holding = False

    def _creep(self, grip: float) -> Iterator[dict]:
        p = self.mp
        start = self.gripper_opening()
        palm, rot = self.fk(self.real.target)
        last, still, moved = (start, 0, False)
        for _ in range(p.creep_max):
            palm = palm + np.array([0.0, 0.0, p.creep_speed * DT])
            q = self._ik_exact(palm, rot, self.real.target)
            if q is None:
                return
            yield from self._step(np.clip(q - self.real.target, -0.049, 0.049), grip)
            now = self.gripper_opening()
            moved = moved or abs(now - start) > 0.05
            still = still + 1 if moved and abs(now - last) < 0.004 else 0
            last = now
            if still >= 2:
                return

    def _ik_exact(self, pos, rot, q0, iters: int=60):
        q = np.array(q0, dtype=float)
        jp, jr = (np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)))
        for _ in range(iters):
            p, r = self.fk(q)
            e_pos = pos - p
            e_rot = 0.5 * sum((np.cross(r[:, i], rot[:, i]) for i in range(3)))
            if np.linalg.norm(e_pos) < 2e-05 and np.linalg.norm(e_rot) < 0.0002:
                return q
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            j = np.vstack([jp[:, :6], jr[:, :6]])
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-06 * np.eye(6), np.concatenate([e_pos, e_rot]))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return None

    def _sample_segment(self, seg: dict, q0: np.ndarray) -> list[np.ndarray] | None:
        if seg['kind'] == 'joint':
            if not seg.get('chord'):
                p1, r1 = self.fk(seg['q_end'])
                pts = self._sample_segment({'kind': 'cart', 'pos': p1, 'rot': r1}, q0)
                if pts is not None and float(np.max(np.abs(pts[-1] - seg['q_end']))) < 0.08:
                    pts[-1] = np.array(seg['q_end'], float)
                    return pts
            span = seg['q_end'] - q0
            n = max(1, int(math.ceil(float(np.max(np.abs(span))) / 0.01)))
            pts = [q0 + span * (k / n) for k in range(1, n + 1)]
            z0, z1 = (float(self.fk(q0)[0][2]), float(self.fk(seg['q_end'])[0][2]))
            out, prev = ([], q0)
            for k, qk in enumerate(pts[:-1], start=1):
                pk, rk = self.fk(qk)
                zl = z0 + (z1 - z0) * (k / n)
                if pk[2] < zl - 0.005:
                    qn = self._ik_exact(np.array([pk[0], pk[1], zl]), rk, qk, iters=20)
                    if qn is not None and float(np.max(np.abs(qn - qk))) < 0.6 and self.limits_ok(qn) and (float(np.max(np.abs(qn - prev))) < 0.25):
                        qk = qn
                if not self.limits_ok(qk):
                    qk = self._into_box(qk, prev)
                out.append(qk)
                prev = qk
            return [*out, pts[-1]]
        p0, r0 = self.fk(q0)
        p1, r1 = (seg['pos'], seg['rot'])
        w = _log_rot(r0.T @ r1)
        dist = float(np.linalg.norm(p1 - p0))
        n = max(1, int(math.ceil(max(dist / self.mp.sample, float(np.linalg.norm(w)) / 0.03))))
        out, q = ([], q0)
        for k in range(1, n + 1):
            f = k / n
            qn = self._ik_exact(p0 + (p1 - p0) * f, r0 @ _exp_rot(w * f), q)
            if qn is None or float(np.max(np.abs(qn - q))) > 0.25 or (not self.limits_ok(qn)):
                return None
            out.append(qn)
            q = qn
        return out

    def _into_box(self, q: np.ndarray, prev: np.ndarray) -> np.ndarray:
        need = self.p.box_margin + 0.004
        for _ in range(3):
            pos, rot = self.fk(q)
            pts = self.d.xpos[self._box] - self.d.xpos[self._base]
            shift = np.zeros(3)
            for axis, bound, sign in _ex.SAFETY_PLANES:
                v = pts[:, axis]
                worst = float(v.min() if sign > 0 else v.max())
                short = need - sign * (worst - bound)
                if short > 0:
                    shift[axis] += sign * short
            if not np.any(shift):
                return q
            qn = self._ik_exact(pos + shift, rot, q, iters=20)
            if qn is None or float(np.max(np.abs(qn - prev))) > 0.3:
                return q
            if self.limits_ok(qn):
                return qn
            q = qn
        return q

    def _build_path(self, segs: list[dict], q0: np.ndarray):
        qs, caps, contact, corners = ([np.array(q0, float)], [segs[0]['v']], [False], [])
        q = np.array(q0, float)
        for seg in segs:
            pts = self._sample_segment(seg, q)
            if pts is None:
                self.mark('line -> joint move')
                pts = self._sample_segment({'kind': 'joint', 'q_end': seg['q_end'], 'chord': True}, q)
            corners.append(len(qs) - 1)
            qs += pts
            caps += [seg['v']] * len(pts)
            contact += [seg['contact']] * len(pts)
            q = pts[-1]
        return (np.array(qs), np.array(caps), np.array(contact), corners[1:])

    def _blend(self, qs: np.ndarray, corners: list[int], contact: np.ndarray, on: bool=True) -> np.ndarray:
        if not on or self.mp.blend <= 0 or (not corners):
            return qs
        palm = np.array([self.fk(q)[0] for q in qs])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(palm, axis=0), axis=1))])
        qs = qs.copy()
        bounds = [0, *corners, len(qs) - 1]
        for j, c in enumerate(corners):
            if contact[c + 1] or contact[c]:
                continue
            lo_i, hi_i = (bounds[j], bounds[j + 2])
            d = min(self.mp.blend, 0.5 * (arc[c] - arc[lo_i]), 0.5 * (arc[hi_i] - arc[c]))
            if d < 0.005:
                continue
            a = int(np.searchsorted(arc, arc[c] - d))
            b = int(np.searchsorted(arc, arc[c] + d))
            a, b = (max(lo_i, min(a, c - 1)), min(hi_i, max(b, c + 1)))
            qa, qc, qb = (qs[a].copy(), qs[c].copy(), qs[b].copy())
            orig = qs[a:b + 1].copy()
            n = b - a
            for k in range(1, n):
                t = k / n
                qn = (1 - t) ** 2 * qa + 2 * t * (1 - t) * qc + t * t * qb
                if not self.limits_ok(qn):
                    qs[a:b + 1] = orig
                    break
                qs[a + k] = qn
        return qs

    def _timing(self, qs, caps, scale: float) -> np.ndarray:
        p = self.mp
        palm = np.array([self.fk(q)[0] for q in qs])
        fl = np.array([self.flange(q) for q in qs])
        dq = np.diff(qs, axis=0)
        dpalm = np.linalg.norm(np.diff(palm, axis=0), axis=1)
        dfl = np.linalg.norm(np.diff(fl, axis=0), axis=1)
        dqm = np.max(np.abs(dq), axis=1)
        ds = np.maximum.reduce([dpalm, dfl, 0.1 * dqm, np.full_like(dpalm, 1e-06)])
        s = np.concatenate([[0.0], np.cumsum(ds)])
        cruise = p.cruise * scale * DT
        vint = ds * np.minimum.reduce([p.joint_step / np.maximum(dqm, 1e-09), min(cruise, p.guard_speed * DT) / np.maximum(dfl, 1e-09), caps[1:] * scale * DT / np.maximum(dpalm, 1e-09)])
        n = len(qs)
        vmax = np.empty(n)
        vmax[0], vmax[-1] = (0.0, 0.0)
        vmax[1:-1] = np.minimum(vint[:-1], vint[1:])
        alat = p.lat_accel * scale * DT * DT
        for pts in (palm, fl):
            d = np.diff(pts, axis=0)
            nrm = np.linalg.norm(d, axis=1)
            ok = (nrm[:-1] > 1e-06) & (nrm[1:] > 1e-06)
            u0, u1 = (d[:-1] / np.maximum(nrm[:-1, None], 1e-09), d[1:] / np.maximum(nrm[1:, None], 1e-09))
            ang = np.arccos(np.clip(np.sum(u0 * u1, axis=1), -1.0, 1.0))
            kappa = np.where(ok, ang / np.maximum(0.5 * (nrm[:-1] + nrm[1:]), 1e-06), 0.0)
            vlat = np.sqrt(alat / np.maximum(kappa, 1e-09)) * (0.5 * (ds[:-1] + ds[1:]) / np.maximum(0.5 * (nrm[:-1] + nrm[1:]), 1e-09))
            vmax[1:-1] = np.minimum(vmax[1:-1], np.where(ok, vlat, np.inf))
        dqds = dq / ds[:, None]
        qpp = np.max(np.abs(np.diff(dqds, axis=0)), axis=1) / np.maximum(0.5 * (ds[:-1] + ds[1:]), 1e-09)
        vmax[1:-1] = np.minimum(vmax[1:-1], np.sqrt(p.joint_accel * scale * DT * DT / np.maximum(qpp, 1e-09)))
        a = p.accel * scale * DT * DT
        v = vmax.copy()
        for i in range(n - 1):
            v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * a * ds[i]))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a * ds[i]))
        vv = np.maximum(v[:-1] + v[1:], 1e-09)
        dt = 2 * ds / vv
        t = np.concatenate([[0.0], np.cumsum(dt)])
        total = float(t[-1])
        k = max(1, int(math.ceil(total - 1e-09)))
        tk = np.arange(1, k + 1) * (total / k)
        idx = np.clip(np.searchsorted(t, tk, side='right') - 1, 0, n - 2)
        tau = tk - t[idx]
        acc = (v[idx + 1] - v[idx]) / np.maximum(dt[idx], 1e-09)
        sk = np.minimum(s[idx] + v[idx] * tau + 0.5 * acc * tau * tau, s[idx + 1])
        sk[-1] = s[-1]
        si = np.clip(np.searchsorted(s, sk), 0, n - 1)
        return (np.array([np.interp(sk, s, qs[:, j]) for j in range(6)]).T, si)

    def _lead(self, path: np.ndarray, q_target0: np.ndarray, qc0: np.ndarray):
        g = self.mp.lead_gain * RHO / (1.0 - RHO)
        vmax = self.mp.guard_speed * DT
        tg, qcs = ([], [])
        tgt, qc = (np.array(q_target0, float), np.array(qc0, float))
        f_prev = self.flange(tgt)
        for pk in path:
            lo_, hi_ = (0.0, 1.0)
            step = np.clip(pk + g * (pk - qc) - tgt, -0.049, 0.049)
            if g > 0 and np.linalg.norm(self.flange(tgt + step) - f_prev) > vmax:
                for _ in range(7):
                    mid = 0.5 * (lo_ + hi_)
                    st_ = np.clip(pk + mid * g * (pk - qc) - tgt, -0.049, 0.049)
                    if np.linalg.norm(self.flange(tgt + st_) - f_prev) > vmax:
                        hi_ = mid
                    else:
                        lo_ = mid
                step = np.clip(pk + lo_ * g * (pk - qc) - tgt, -0.049, 0.049)
            tgt = tgt + step
            f_prev = self.flange(tgt)
            qc = tgt + RHO * (qc - tgt)
            tg.append(tgt.copy())
            qcs.append(qc.copy())
        for _ in range(4):
            if np.max(np.abs(qc - path[-1])) < 0.0005:
                break
            step = np.clip(path[-1] - tgt, -0.049, 0.049)
            tgt = tgt + step
            qc = tgt + RHO * (qc - tgt)
            tg.append(tgt.copy())
            qcs.append(qc.copy())
        return (np.array(tg), np.array(qcs))

    def _robot_geoms(self):
        if not hasattr(self, '_rg'):
            m = self.m
            root = int(m.body_rootid[self._base])
            pb = set(getattr(self.real, 'part_body', {}).values())
            self._rg = np.array([int(m.body_rootid[m.geom_bodyid[g]]) == root for g in range(m.ngeom)])
            self._pg = np.array([int(m.geom_bodyid[g]) in pb for g in range(m.ngeom)])
        return (self._rg, self._pg)

    def _collision(self, d, robot, parts) -> str | None:
        n = int(d.ncon)
        if not n:
            return None
        geoms = np.asarray(d.contact.geom[:n])
        dist = np.asarray(d.contact.dist[:n])
        held = set()
        for g1, g2 in geoms:
            if robot[g1] and parts[g2]:
                held.add(int(self.m.geom_bodyid[g2]))
            elif robot[g2] and parts[g1]:
                held.add(int(self.m.geom_bodyid[g1]))
        for (g1, g2), dd in zip(geoms, dist):
            if dd > -0.001:
                continue
            for a, b in ((g1, g2), (g2, g1)):
                if robot[a] and (not robot[b]) and (not (parts[b] and int(self.m.geom_bodyid[b]) in held)):
                    return f'{self.m.geom(a).name}|{self.m.geom(b).name}'
                if parts[a] and int(self.m.geom_bodyid[a]) in held and (not robot[b]) and (not (parts[b] and int(self.m.geom_bodyid[b]) in held)):
                    return f'{self.m.geom(a).name}|{self.m.geom(b).name}'
        return None

    def _held_body(self, d) -> int | None:
        robot, parts = self._robot_geoms()
        n = int(d.ncon)
        if not self._holding or not n:
            return None
        for g1, g2 in np.asarray(d.contact.geom[:n]):
            if robot[g1] and parts[g2]:
                return int(self.m.geom_bodyid[g2])
            if robot[g2] and parts[g1]:
                return int(self.m.geom_bodyid[g1])
        return None

    def _rel(self, d, body: int):
        r = d.site_xmat[self.site].reshape(3, 3)
        return (r.T @ (d.xpos[body] - d.site_xpos[self.site]), r.T @ d.xmat[body].reshape(3, 3))

    def _rollout(self, targets: np.ndarray, grips: np.ndarray, free=None, carry=None) -> dict | None:
        env = self.real
        if not self.mp.rollout or not hasattr(env, 'data') or (not hasattr(env, 'grip_act')):
            return None
        m = env.model
        d = mujoco.MjData(m)
        mujoco.mj_copyData(d, m, env.data)
        qc = np.array(getattr(env, 'q_cmd', self._qc), float)
        prev = np.array(env.target, float)
        lo, hi = (env.ctrl_range[:6, 0], env.ctrl_range[:6, 1])
        v6 = np.zeros(6)
        vmax, worst, hit = (0.0, 1.0, None)
        robot, parts = self._robot_geoms()
        held = self._held_body(d) if carry is not None else None
        rel0 = self._rel(d, held) if held is not None else None
        slip_m, slip_rad = (0.0, 0.0)
        for k, (tgt, g) in enumerate(zip(targets, grips)):
            qd = (tgt - prev) / DT
            prev = tgt
            d.ctrl[env.grip_act] = env.grip_closed_ctrl + g * (env.grip_open_ctrl - env.grip_closed_ctrl)
            for _ in range(SUBSTEPS):
                qc = qc + ALPHA * (tgt - qc)
                d.ctrl[:6] = np.clip(qc + KV / KP * qd, lo, hi)
                mujoco.mj_step(m, d)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self._tool0, v6, 0)
                vmax = max(vmax, float(np.linalg.norm(v6[3:])))
            if hit is None and free is not None and (k < len(free)) and free[k]:
                hit = self._collision(d, robot, parts)
                if hit:
                    hit = f'step {k}: {hit}'
                    break
            if rel0 is not None and k < len(carry) and carry[k]:
                p_rel, r_rel = self._rel(d, held)
                slip_m = max(slip_m, float(np.linalg.norm(p_rel - rel0[0])))
                slip_rad = max(slip_rad, float(np.linalg.norm(_log_rot(rel0[1].T @ r_rel))))
            pts = d.xpos[self._box] - d.xpos[self._base]
            for axis, bound, sign in _ex.SAFETY_PLANES:
                worst = min(worst, float((sign * (pts[:, axis] - bound)).min()))
        return {'flange_max': vmax, 'box_margin': worst, 'hit': hit, 'slip_m': slip_m, 'slip_rad': slip_rad}

    def _guard_speed(self, targets: np.ndarray, start: np.ndarray) -> float:
        prev = self.flange(start)
        top = 0.0
        for t in targets:
            f = self.flange(t)
            top = max(top, float(np.linalg.norm(f - prev)) / DT)
            prev = f
        return top

    def _raised(self, segs: list[dict], dz: float) -> list[dict]:
        if dz <= 0:
            return segs
        out = []
        for seg in segs:
            pos, rot = (seg['pos'], seg['rot']) if seg['kind'] == 'cart' else self.fk(seg['q_end'])
            if pos[2] < self.p.transit_z - 0.012:
                out.append(seg)
                continue
            new = np.array(pos, float) + np.array([0.0, 0.0, dz])
            q = self._ik_exact(new, rot, seg['q_end'])
            if q is None or not self.limits_ok(q):
                out.append(seg)
                continue
            out.append({**seg, 'kind': 'cart' if seg['kind'] == 'cart' else 'joint', 'pos': new, 'rot': rot, 'q_end': q})
        return out

    def _evaluate(self, qs, caps, contact, q0, scale: float, close_at, close_value) -> dict:
        p = self.mp
        path, si = self._timing(qs, caps, scale)
        targets, qcs = self._lead(path, q0, np.array(getattr(self.real, 'q_cmd', self._qc), float))
        grips = np.full(len(targets), float(self.grip))
        if close_at is not None:
            grips[max(0, len(path) - 1 - close_at):] = close_value
        pad = np.zeros(len(targets) - len(si), bool)
        free = np.concatenate([(caps >= p.cruise - 1e-09)[si], pad])
        carry = np.concatenate([((caps >= p.medium_speed - 1e-09) & ~contact)[si], pad])
        gs = self._guard_speed(targets, q0)
        ro = self._rollout(targets, grips, free, carry if self._holding else None)
        fmax = ro['flange_max'] if ro else gs
        slip = max(ro['slip_m'] / p.slip_m, ro['slip_rad'] / p.slip_rad) if ro else 0.0
        hit = ro['hit'] if ro else None
        if ro and hit is None and (ro['box_margin'] < 0.004):
            hit = f"safety box margin {ro['box_margin']:.3f} m"
        info = {'steps': len(targets), 'scale': round(scale, 3), 'guard_speed': round(gs, 3), 'flange_max': round(fmax, 3), 'box_margin': round(ro['box_margin'], 3) if ro else None, 'hit': hit, 'slip_mm': round(1000 * ro['slip_m'], 1) if ro else 0.0, 'slip_deg': round(math.degrees(ro['slip_rad']), 1) if ro else 0.0}
        return {'path': path, 'si': si, 'targets': targets, 'qcs': qcs, 'grips': grips, 'info': info, 'over': max(gs / p.guard_speed, fmax / p.stop_margin), 'slip': slip, 'contact': contact}

    def plan(self, segs: list[dict], close_at: int | None=None, close_value: float=0.0) -> Plan:
        q0 = np.array(self.real.target, float)
        p = self.mp
        top = max(0.0, _ex.SAFE_Z - p.transit_z)
        options = [(0.0, True, False), (0.0, False, False)] + [(z, False, False) for z in (0.04,) if z < top] + ([(top, False, False)] if top > 0 else []) + [(top, False, True)]
        cands, seen = ([], set())
        for lvl, (dz, blend_on, rise) in enumerate(options):
            use = self._raised(segs, dz)
            if rise:
                palm, rot = self.fk(q0)
                up = np.array([palm[0], palm[1], max(float(palm[2]), _ex.SAFE_Z)])
                q_up = self._ik_exact(up, rot, q0)
                if q_up is None or not self.limits_ok(q_up) or up[2] - palm[2] < 0.01:
                    break
                use = [{'kind': 'cart', 'pos': up, 'rot': rot, 'q_end': q_up, 'v': p.cruise, 'contact': False}, *use]
            qs, caps, contact, corners = self._build_path(use, q0)
            qs = self._blend(qs, corners, contact, blend_on)
            sig = (len(qs), np.round(qs, 4).tobytes())
            if sig in seen:
                continue
            seen.add(sig)
            scale, ev = (1.0, None)
            for it in range(6):
                ev = self._evaluate(qs, caps, contact, q0, scale, close_at, close_value)
                if ev['over'] <= 1.0 or ev['info']['hit']:
                    break
                scale *= min(0.95, 0.98 / ev['over'])
            while not ev['info']['hit'] and ev['slip'] > 1.0 and (scale * 0.7 >= p.slip_min_scale):
                slow = self._evaluate(qs, caps, contact, q0, scale * 0.7, close_at, close_value)
                if slow['info']['hit'] or slow['slip'] > 0.75 * ev['slip']:
                    break
                scale, ev = (scale * 0.7, slow)
            ev['info'].update({'replans': it, 'raise': dz, 'blend': blend_on, 'rise': rise, 'path_m': round(float(np.sum(np.linalg.norm(np.diff([self.fk(q)[0] for q in qs], axis=0), axis=1))), 3), 'joint_rad': round(float(np.max(np.sum(np.abs(np.diff(qs, axis=0)), axis=0))), 2)})
            if os.environ.get('RC_MOTION_DEBUG'):
                print(f"[motion] option raise {dz} blend {blend_on} rise {rise}: {ev['info']}", flush=True)
            cands.append(ev)
            if not ev['info']['hit'] and ev['slip'] <= 1.0 and (ev['over'] <= 1.0):
                break
        clean = [c for c in cands if not c['info']['hit'] and c['over'] <= 1.0]
        best = min(clean, key=lambda c: c['slip']) if clean else cands[-1]
        targets, path, si, contact = (best['targets'], best['path'], best['si'], best['contact'])
        cflag = np.zeros(len(targets), bool)
        if contact.any():
            first = int(np.argmax(contact))
            ks = np.nonzero(si >= first)[0]
            if len(ks):
                cflag[int(ks[0]):len(path)] = True
        return Plan(targets, best['grips'], cflag, best['info'] | {'qcs': best['qcs']})

    def _flush(self, close_at: int | None=None, close_value: float=0.0, count: int | None=None) -> Iterator[dict]:
        if not self._queue:
            return
        if count:
            segs, self._queue = (self._queue[:count], self._queue[count:])
        else:
            segs, self._queue = (self._queue, [])
        self._contact_stopped = False
        t0 = time.perf_counter()
        plan = self.plan(segs, close_at, close_value)
        info = {k: v for k, v in plan.info.items() if k != 'qcs'}
        info['ms'] = round(1000 * (time.perf_counter() - t0))
        if info['hit'] or info['flange_max'] > self.mp.stop_margin or info['guard_speed'] > self.mp.guard_speed + 0.02:
            info['fallback'] = True
            segs, self._queue = ([*segs, *self._queue], [])
            self.plans.append(info)
            self.mark(f'plan forecast bad -> expert primitives {info}')
            for seg in segs:
                kind, speed = seg.get('base', ('move_q', None))
                if kind == 'line':
                    yield from Expert.line(self, seg['pos'], seg['rot'], speed, stop_on_contact=seg['contact'])
                else:
                    yield from Expert.move_q(self, seg['q_end'], speed)
                yield from self._flush()
            if close_at is not None:
                self.grip = close_value
            return
        self.plans.append(info)
        self.mark(f'plan {info}')
        qcs = plan.info['qcs']
        for k, (tgt, g) in enumerate(zip(plan.targets, plan.grips)):
            q_meas = np.asarray(self.real.data.qpos[:6], float)
            if k and np.linalg.norm(self.flange(q_meas) - self.flange(qcs[k - 1])) > 0.05:
                self.mark('motion: arm far behind the plan, stopping')
                yield from self._step(np.clip(q_meas - self.real.target, -0.049, 0.049), g)
                return
            if plan.contact[k] and k and (np.max(np.abs(q_meas - qcs[k - 1])) > self.mp.contact_lag):
                self.mark('contact stop')
                self._contact_stopped = True
                qc = np.array(getattr(self.real, 'q_cmd', qcs[k - 1]), float)
                yield from self._step(np.clip(qc - self.real.target, -0.049, 0.049), g)
                p_end, r_end = self.fk(plan.targets[-1])
                p_from = self.fk(segs[-2]['q_end'])[0] if len(segs) > 1 else self.fk(plan.targets[0])[0]
                u = p_end - p_from
                u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-06 else np.array([0.0, 0.0, -1.0])
                p_meas = self.fk(np.asarray(self.real.data.qpos[:6], float))[0]
                depth = min(0.0, float((p_meas - p_end) @ u)) - 0.001
                q_hold = self._ik_exact(p_end + u * depth, r_end, np.asarray(self.real.data.qpos[:6], float))
                if q_hold is None or not self.limits_ok(q_hold):
                    q_hold = np.asarray(self.real.data.qpos[:6], float)
                for f in (0.5, 1.0):
                    want = self.real.target + f * (q_hold - self.real.target)
                    yield from self._step(np.clip(want - self.real.target, -0.049, 0.049), g)
                return
            self.grip = float(g)
            yield from self._step(tgt - np.asarray(self.real.target, float), g)
LEAN_DEFAULTS = {'preopen': True, 'settle_stall': True, 'brisk_lift': False, 'lift_turn': False, 'merge_retreat': False, 'merge_same': True, 'tray_fast': True, 'tray_release': 0.04, 'tray_open_steps': 4, 'pick_fast': False, 'pick_slow_zone': 0.015, 'pick_min_close': 3, 'pick_still': 2, 'pick_lift_speed': 0.02, 'lay_safe': False, 'lay_hang': 30.0, 'lay_max': 60.0, 'lay_spots': 3, 'transit': False, 'transit_fixture_margin': 0.005, 'transit_free_margin': 0.012, 'transit_carry_via': False, 'transit_carry': True, 'transit_pick': True, 'transit_pick_fixture_margin': 0.03, 'transit_carry_dz': 0.0, 'transit2': False, 't2_release': True, 't2_release_speed': 0.015, 't2_release_keep': 0.01, 't2_retreat': True, 't2_retreat_keep': 0.01, 't2_lift': False, 't2_lift_keep': 0.015, 't2_approach': False, 't2_approach_keep': 0.01, 't2_speed': 0.022, 'pick_flip': False, 'free_flange': 0.0, 'fast_close': False, 'open_fast': 0, 'transit_lift_merge': False, 'free_ramp': 4, 'expert': {'joint_speed': 0.046, 'pre_place_offset': 0.05}}
_ANNOUNCED: set = set()

def _announce(line: str) -> None:
    if line not in _ANNOUNCED:
        _ANNOUNCED.add(line)
        print(f'[sim2real] motion: {line}', flush=True)

def lean_banner(lean: dict, p) -> str:
    cuts = [text for text, on in (('fingers open on the way', lean['preopen']), (f"tray fast (release {lean['tray_release']:g} m, open {lean['tray_open_steps']} steps)", lean['tray_fast']), (f"pick fast (slow zone {lean['pick_slow_zone']:g} m, held after {lean['pick_still']} still, lift {lean['pick_lift_speed']:g} m/step)", lean['pick_fast']), (f"hang-safe lay-down ({lean['lay_hang']:g} deg hang, <= {lean['lay_max']:g} deg, {lean['lay_spots']} spots)", lean['lay_safe']), ('free-space transit' + (' from the gentle lift' if lean['transit_lift_merge'] else ''), lean['transit']), (f"joint moves at {lean['free_flange']:g} m/step", lean['free_flange'] > 0), ('close ends when the fingers stop', lean['fast_close']), (f"nut / washer open {lean['open_fast']} steps", lean['open_fast'] > 0), ("contact phases' free parts (" + ', '.join((k[3:] for k in ('t2_release', 't2_retreat', 't2_lift', 't2_approach') if lean[k])) + ')', lean['transit2']), ('settle ends on a stalled lag', lean['settle_stall']), ('brisk lift', lean['brisk_lift']), ('lift merged into the transfer' + ('' if lean['merge_same'] else ' (any pose)'), lean['lift_turn']), ('retreat merged into the next move', lean['merge_retreat'])) if on]
    return f"lean (joint_speed {p.joint_speed:g}, slow zone {p.pre_place_offset:g} m, transfer height {p.transit_z:g} m; {', '.join(cuts) or 'no dead-time cuts'})"

def _parse_lean(src) -> dict:
    if isinstance(src, str):
        text = src.strip()
        return json.loads(text) if text.startswith('{') else {k.strip(): json.loads(v) for k, v in (kv.split('=', 1) for kv in text.split(';') if '=' in kv)}
    return dict(src or {})

def lean_params(src=None) -> dict:
    p = {**LEAN_DEFAULTS, 'expert': dict(LEAN_DEFAULTS['expert'])}
    if src is None:
        src = os.environ.get('RC_LEAN_PARAMS') or {}
    src = _parse_lean(src)
    for k, v in src.items():
        if k == 'expert':
            p['expert'].update(v)
        elif k in LEAN_DEFAULTS:
            p[k] = type(LEAN_DEFAULTS[k])(v)
        else:
            p['expert'][k] = v
    pflag = os.environ.get('RC_PICK_FAST', '').strip().lower()
    if pflag in ('1', 'on', 'yes', 'true'):
        p['pick_fast'] = True
    elif pflag in ('0', 'off', 'no', 'false'):
        p['pick_fast'] = False
    flag = os.environ.get('RC_TRAY_FAST', '').strip().lower()
    if flag in ('1', 'on', 'yes', 'true'):
        p['tray_fast'] = True
    elif flag in ('0', 'off', 'no', 'false'):
        p['tray_fast'] = False
    lflag = os.environ.get('RC_LAY_SAFE', '').strip().lower()
    if lflag in ('1', 'on', 'yes', 'true'):
        p['lay_safe'] = True
    elif lflag in ('0', 'off', 'no', 'false'):
        p['lay_safe'] = False
    t2flag = os.environ.get('RC_TRANSIT2', '').strip().lower()
    if t2flag in ('1', 'on', 'yes', 'true'):
        p['transit2'] = True
    elif t2flag in ('0', 'off', 'no', 'false'):
        p['transit2'] = False
    tflag = os.environ.get('RC_TRANSIT', '').strip().lower()
    if tflag in ('1', 'on', 'yes', 'true'):
        p['transit'] = True
    elif tflag in ('0', 'off', 'no', 'false'):
        p['transit'] = False
    return p
TRAY_DIRECT_DZS = (0.03, 0.06, 0.09, 0.12)
TRAY_LIFT_Z = 0.24
FAST_FREE_FLANGE = 0.04
TRAY_BLEND_LIFT = 0.05
PRECLOSE2_EXTRA = 0.03
TRAY_DIRECT2_DESCENT = 0.035
TRAY_DROP_HIGH_DZ = 0.03

def _env_on(name: str) -> bool:
    return os.environ.get(name, '').strip().lower() in ('1', 'on', 'yes', 'true') and (not _real_transit_cell())

def _real_transit_cell() -> bool:
    if os.environ.get('RC_REAL_TRANSIT_FORCE', '').strip().lower() in ('1', 'on', 'yes', 'true'):
        return True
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

class _Captured(Exception):

    def __init__(self, goal) -> None:
        super().__init__('captured')
        self.goal = np.asarray(goal, float).copy()

class LeanExpert(Expert):

    def __init__(self, env, scene=None, trust_planned_grasp: bool=False, params=None, motion=None) -> None:
        self.lean = lean_params(motion)
        if _real_transit_cell():
            if os.environ.get('RC_REAL_TRANSIT', 'off').strip().lower() == 'margin':
                self.lean['transit_fixture_margin'] = max(float(self.lean.get('transit_fixture_margin', 0.0)), float(os.environ.get('RC_REAL_TRANSIT_MARGIN', '0.03')))
            else:
                for key in ('transit', 'transit2', 'transit_carry_via', 'transit_pick'):
                    if key in self.lean:
                        self.lean[key] = False
        ep = _ex.ExpertParams.load(params)
        if self.lean['expert']:
            ep = dataclasses.replace(ep)
            for k, v in self.lean['expert'].items():
                if not hasattr(ep, k):
                    raise KeyError(f'unknown expert parameter {k!r}')
                setattr(ep, k, tuple(v) if isinstance(v, list) else type(getattr(ep, k))(v))
        if self.lean['pick_fast']:
            ep = dataclasses.replace(ep)
            ep.lift_speed = float(self.lean['pick_lift_speed'])
        super().__init__(env, scene, trust_planned_grasp, ep)
        self._preopened = False
        self._in_pick = 0
        self._dry = False
        self._dry_marks: list = []
        self._armed = False
        self._in_place = False
        self.merges = {'lift': 0, 'retreat': 0, 'kept': 0}
        self._tr_pend = None
        self._t2_retreat_pend = None
        self._t2_flat_goal = self._t2_seat_goal = None
        self.transits = {'carry': 0, 'carry_via': 0, 'pick': 0, 'pick_via': 0, 'kept': 0}
        _announce(lean_banner(self.lean, self.p))

    def settle(self, max_steps: int=25) -> Iterator[dict]:
        if self._dry:
            return
        if not self._armed and (not (self._tr_pend is not None and self._tr_pend[0] in ('lift', 'high'))):
            yield from self._drain()
        yield from self._settle_inner(max_steps)

    def _settle_inner(self, max_steps: int) -> Iterator[dict]:
        if not self.lean['settle_stall']:
            yield from super().settle(max_steps)
            return
        prev, flat = (math.inf, 0)
        for _ in range(max_steps):
            lag = float(np.max(np.abs(self.env.data.qpos[:6] - self.env.target)))
            if lag < self.p.settle_tol:
                return
            flat = flat + 1 if lag > prev - 0.0001 else 0
            if flat >= 2:
                return
            prev = lag
            yield from self._emit(np.zeros(6), self.grip)

    def gripper(self, value: float, steps: int | None=None) -> Iterator[dict]:
        if self.lean['preopen'] and steps == 4 and (value != CLOSED) and (self.grip != CLOSED):
            if _env_on('RC_PRECLOSE') and self._in_pick and getattr(self, '_preclose_width', None) and (value >= OPEN - 1e-06):
                value = self.open_for(self._preclose_width)
            elif _env_on('RC_PRECLOSE15') and self._in_pick and getattr(self, '_preclose_width', None) and (value >= OPEN - 1e-06):
                value = self.open_for(1.5 * self._preclose_width + PRECLOSE2_EXTRA)
            elif _env_on('RC_PRECLOSE2') and self._in_pick and getattr(self, '_preclose_width', None) and (value >= OPEN - 1e-06):
                value = self.open_for(2.0 * self._preclose_width + PRECLOSE2_EXTRA)
            self.grip = float(value)
            self._preopened = True
            return
        yield from self._drain()
        if int(self.lean['open_fast']) > 0 and value != CLOSED and (self.grip <= 0.05) and self._in_place and (getattr(self, '_t2_seat_goal', None) is not None):
            yield from self.settle()
            start = self.gripper_opening()
            self.grip = float(value)
            for _ in range(int(self.lean['open_fast'])):
                yield from self._emit(np.zeros(6), self.grip)
            for _ in range(self.p.grip_steps + 8):
                if self.gripper_opening() - start >= 0.08:
                    break
                yield from self._emit(np.zeros(6), self.grip)
            return
        if value == CLOSED and (self.lean['pick_fast'] or self.lean['fast_close']) and self._in_pick:
            yield from self._fast_close(value, steps)
            return
        if value == CLOSED and self._preopened:
            self._preopened = False
            last = self.gripper_opening()
            for _ in range(10):
                if abs(last - self.grip) <= 0.08:
                    break
                yield from self._emit(np.zeros(6), self.grip)
                now = self.gripper_opening()
                if abs(now - last) < 0.004:
                    break
                last = now
        yield from super().gripper(value, steps)

    def _fast_close(self, value: float, steps: int | None) -> Iterator[dict]:
        if self._preopened:
            self._preopened = False
            last = self.gripper_opening()
            for _ in range(10):
                if abs(last - self.grip) <= 0.08:
                    break
                yield from self._emit(np.zeros(6), self.grip)
                now = self.gripper_opening()
                if abs(now - last) < 0.004:
                    break
                last = now
        yield from self.settle()
        steps = self.p.grip_steps if steps is None else steps
        self.grip = value
        last, still = (self.gripper_opening(), 0)
        first, moved = (last, False)
        lo, need = (int(self.lean['pick_min_close']) - 1, int(self.lean['pick_still']))
        for i in range(steps + 8):
            yield from self._emit(np.zeros(6), value)
            now = self.gripper_opening()
            moved = moved or first - now > 0.02
            still = still + 1 if abs(now - last) < 0.004 and moved else 0
            last = now
            if i >= lo and still >= need:
                break
        self._finish_grasp()

    def _picking(self, routine) -> Iterator[dict]:
        self._in_pick += 1
        try:
            return (yield from routine())
        finally:
            self._in_pick -= 1

    def pick(self, name: str) -> Iterator[dict]:
        self._preclose_width = None
        if _env_on('RC_PRECLOSE') or _env_on('RC_PRECLOSE2') or _env_on('RC_PRECLOSE15'):
            try:
                part = self.scene.part_spec(name)
                g, _ = self.grasp_point(name)
                thin = float(g[2]) <= 0.006
                self._preclose_width = None if thin else part.diameter if part.shape == 'bolt' else _ex.part_width(part)
            except Exception:
                self._preclose_width = None
        try:
            return (yield from self._picking(lambda: Expert.pick(self, name)))
        finally:
            self._preclose_width = None

    def pick_at(self, *args, **kwargs) -> Iterator[dict]:
        if self.lean['pick_flip'] and len(args) >= 2:
            args = (args[0], float(args[1]) + math.pi, *args[2:])
        return (yield from self._picking(lambda: Expert.pick_at(self, *args, **kwargs)))

    def pick_leaning(self, *args, **kwargs) -> Iterator[dict]:
        return (yield from self._picking(lambda: Expert.pick_leaning(self, *args, **kwargs)))
    MERGE_MARGIN = 0.012
    FIXTURE_MARGIN = 0.005

    def _deferred(self):
        pend = getattr(self.env, '_lean_pending', None)
        if pend is None:
            return None
        kind, pos, rot, speed, q_known, stamp = pend
        now = getattr(self.env, 'step_count', None)
        p0, _ = self.fk(self.env.target)
        if now is not None and stamp is not None and (now < stamp) or np.linalg.norm(pos[:2] - p0[:2]) > 0.002 or pos[2] < p0[2] - 0.0001:
            self._set_deferred(None)
            return None
        return (kind, pos, rot, speed, q_known)

    def _set_deferred(self, value) -> None:
        try:
            self.env._lean_pending = None if value is None else (*value, getattr(self.env, 'step_count', None))
        except Exception:
            pass

    def _drain(self) -> Iterator[dict]:
        if getattr(self, '_t2_retreat_pend', None) is not None:
            pre, prot, q_pre = self._t2_retreat_pend
            self._t2_retreat_pend = None
            yield from Expert._line_or(self, pre, prot, 0.012, q_pre)
        yield from self._tr_send()
        pend = self._deferred()
        if pend is None:
            return
        self._set_deferred(None)
        self.merges['kept'] += 1
        _kind, pos, rot, speed, q_known = pend
        if q_known is not None:
            yield from Expert._line_or(self, pos, rot, speed, q_known)
        else:
            yield from Expert.line(self, pos, rot, speed)

    def _flush(self) -> Iterator[dict]:
        yield from self._drain()

    def mark(self, phase: str) -> None:
        if self._dry:
            self._dry_marks.append(phase)
            return
        super().mark(phase)

    def _first_move(self, routine) -> np.ndarray | None:
        self._dry, self._dry_marks = (True, [])
        g = routine()
        try:
            next(g)
            return None
        except StopIteration:
            return None
        except _Captured as cap:
            bad = [m for m in self._dry_marks if 'turn the palm' in m or 'crosses' in m or 'line' in m]
            return None if bad else cap.goal
        except Exception:
            return None
        finally:
            self._dry = False
            g.close()

    def _clear_along(self, q0, q1, held=None) -> bool:
        q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
        n = max(3, int(float(np.max(np.abs(q1 - q0))) / float(getattr(self, '_clear_dq', 0.04))) + 2)
        m, d = (self.m, self.d)
        held_body = held[0] if held is not None else None
        if not hasattr(self, '_robot_all'):
            self._held_geoms()
            coll = lambda i: bool(m.geom_contype[i] or m.geom_conaffinity[i])
            base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
            root = m.body_rootid[base]
            self._robot_all = np.array([i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]] == root and coll(i)], int)
            self._fixture_g = np.array([i for i in range(m.ngeom) if (m.geom(i).name or '').startswith('fixture') and coll(i)], int)
            self._table_g = np.array([i for i in range(m.ngeom) if 'table' in (m.geom(i).name or '').lower() and coll(i)], int)
            if os.environ.get('RC_LEAN_DEBUG'):
                print(f'[lean] merge check: {len(self._robot_all)} robot geoms ({len(self._grip_g)} gripper) vs {len(self._fixture_g)} fixture, {len(self._table_g)} table, {len(self._parts_g)} part geoms', file=sys.stderr, flush=True)
        held_g = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] == held_body], int) if held_body is not None else np.zeros(0, int)
        grip = np.array(sorted(set(self._grip_g)), int)
        hand = np.concatenate([grip, held_g])
        arm = np.array([g for g in self._robot_all if g not in set(grip)], int)
        others = np.array([g for g in sorted(set(self._parts_g)) if held_body is None or m.geom_bodyid[g] != held_body], int)
        free = np.concatenate([self._table_g, others])
        groups = [(np.concatenate([self._robot_all, held_g]), self._fixture_g, self.FIXTURE_MARGIN), (hand, free, self.MERGE_MARGIN), (arm, free, self.FIXTURE_MARGIN)]
        ft = np.zeros(6)

        def near(a, b, margin):
            if not len(a) or not len(b):
                return set()
            gap = np.linalg.norm(d.geom_xpos[a][:, None, :] - d.geom_xpos[b][None, :, :], axis=2) - m.geom_rbound[a][:, None] - m.geom_rbound[b][None, :]
            return {(int(a[ia]), int(b[ib])) for ia, ib in zip(*np.nonzero(gap < margin)) if mujoco.mj_geomDistance(m, d, int(a[ia]), int(b[ib]), margin, ft) < margin}
        self._fixture_free(q0, held=held)
        start = set().union(*(near(a, b, mg) for a, b, mg in groups))
        for f in np.linspace(0.0, 1.0, n)[1:]:
            q = q0 + (q1 - q0) * f
            if not self.limits_ok(q) or not self._fixture_free(q, held=held):
                return False
            for a, b, mg in groups:
                if near(a, b, mg) - start:
                    return False
        return True

    def _merge_into(self, routine, held) -> Iterator[dict]:
        pend = self._deferred()
        goal = self._first_move(routine) if pend is not None else None
        same = True
        if goal is not None and self.lean['merge_same']:
            q_top = self.ik(pend[1], pend[2], np.asarray(self.env.target, float))
            same = False
            if q_top is not None:
                saved = self.env.target
                try:
                    self.env.target = np.asarray(q_top, float)
                    goal_top = self._first_move(routine)
                finally:
                    self.env.target = saved
                same = goal_top is not None and bool(np.allclose(goal_top, goal, atol=0.002))
        ok = goal is not None and same and self._clear_along(self.env.target, goal, held=held)
        if os.environ.get('RC_LEAN_DEBUG') and pend is not None:
            span = None if goal is None else float(np.max(np.abs(goal - np.asarray(self.env.target, float))))
            print(f"[lean] {pend[0]} merge: {('MERGED' if ok else 'kept')} (goal {('none' if goal is None else 'found')}, same {same}, joint span {(span if span is None else round(span, 2))} rad, held {held is not None})", file=sys.stderr, flush=True)
        if ok:
            self._set_deferred(None)
            self.merges[pend[0]] += 1
            self._armed, self._armed_goal, self._armed_pend, self._armed_held = (True, goal, pend, held)
            try:
                yield from routine()
            finally:
                self._armed = False
            return
        yield from self._drain()
        yield from routine()

    def move_q(self, goal, speed: float | None=None) -> Iterator[dict]:
        if self._dry:
            raise _Captured(goal)
        if getattr(self, '_tr_first', False) and self._in_place:
            self._tr_first = False
            lifted = self._tr_pend if self._tr_pend is not None and self._tr_pend[0] == 'lift' else None
            if (self._tr_pend is None or lifted) and self.lean['transit_carry'] and (self._carried() is not None):
                self._tr_pend = ('high', np.asarray(goal, float).copy(), speed, None if lifted is None else (lifted[1], lifted[2]))
                return
        if self._armed:
            self._armed = False
            if not np.allclose(np.asarray(goal, float), self._armed_goal, atol=1e-06) and (not self._clear_along(self.env.target, goal, held=self._armed_held)):
                _kind, pos, rot, spd, q_known = self._armed_pend
                self.merges['kept'] += 1
                if q_known is not None:
                    yield from Expert._line_or(self, pos, rot, spd, q_known)
                else:
                    yield from Expert.line(self, pos, rot, spd)
                if not self.path_clear(self.env.target, goal):
                    raise RuntimeError('merged move: no clear way to the transfer pose')
        else:
            yield from self._drain()
        yield from self._free_mq(goal, speed)

    def move(self, pos, rot, speed: float | None=None) -> Iterator[dict]:
        if self._tr_pend == ('rise',) and self._in_pick and (not self._dry):
            self._tr_pend = ('travel', np.asarray(pos, float).copy(), np.asarray(rot, float).copy(), speed)
            return
        if self._dry or self._deferred() is None:
            yield from super().move(pos, rot, speed)
            return
        yield from self._merge_into(lambda: Expert.move(self, pos, rot, speed), self._carried())

    def lay_down(self, name: str) -> Iterator[dict]:
        self._lay_tries = 0
        yield from Expert.lay_down(self, name)

    def place_poses(self, name, positions, targets_r, release_dz=0.004, open_width=0.05) -> Iterator[dict]:
        if self.lean['lay_safe'] and float(getattr(self, '_back_off', 0.0) or 0.0) > 0:
            self._lay_tries = getattr(self, '_lay_tries', 0) + 1
            if self._lay_tries <= int(self.lean['lay_spots']):
                keep = self._hang_safe(name, targets_r)
                if len(keep) < len(targets_r):
                    last = self._lay_tries == int(self.lean['lay_spots'])
                    self.mark(f'lay-down: {len(keep)}/{len(targets_r)} releases hang-safe (spot {self._lay_tries})')
                    rejection = f'no collision-free placement for {name} (no hang-safe release clear here)'
                    if keep:
                        try:
                            yield from self._place_poses(name, [positions[i] for i in keep], [targets_r[i] for i in keep], release_dz, open_width)
                            return
                        except RuntimeError as exc:
                            if not str(exc).startswith(f'no collision-free placement for {name} '):
                                raise
                    if not last:
                        raise RuntimeError(rejection)
        yield from self._place_poses(name, positions, targets_r, release_dz, open_width)

    def _hang_safe(self, name, targets_r) -> list:
        r_rel, _ = self._held_rel(name)
        a = np.asarray(r_rel, float)[:, 0]
        k = np.cross([0.0, 0.0, 1.0], a)
        n = float(np.linalg.norm(k))
        if n < 1e-06:
            return list(range(len(targets_r)))
        k /= n
        e = -math.radians(float(self.lean['lay_hang']))
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        real = (np.eye(3) + math.sin(e) * K + (1 - math.cos(e)) * K @ K) @ a
        s = math.sin(math.radians(float(self.lean['lay_max']))) + 1e-06
        return [i for i, rt in enumerate(targets_r) if abs(float((np.asarray(rt, float) @ np.asarray(r_rel, float).T @ real)[2])) <= s]

    def _place_poses(self, name, positions, targets_r, release_dz, open_width) -> Iterator[dict]:

        def routine():
            self._in_place = True
            self._tr_first = bool(self.lean['transit'])
            try:
                yield from Expert.place_poses(self, name, positions, targets_r, release_dz, open_width)
            finally:
                self._in_place = False
                self._tr_first = False
        if self._dry or self._deferred() is None:
            yield from routine()
            return
        yield from self._merge_into(routine, self._carried())

    def _line_or(self, pos, rot, speed_m, q_known) -> Iterator[dict]:
        if self._tr_pend is not None and self._tr_pend[0] == 'high' and self._in_place and (not self._dry):
            yield from self._tr_carry(pos, rot, speed_m, q_known)
            return
        if self.lean['transit2'] and self._in_place and (not self._dry):
            if self.lean['t2_release'] and abs(speed_m - 0.004) < 1e-09 and (self.grip <= 0.05) and self.lean['transit2'] and (getattr(self, '_t2_seat_goal', None) is not None):
                yield from self._release_fast(pos, rot, speed_m, q_known)
                return
            if self.lean['t2_retreat'] and self.grip > 0.05:
                p0, _ = self.fk(self.env.target)
                if abs(speed_m - 0.012) < 1e-09 and float(pos[2]) > float(p0[2]) + 0.001 and (self._t2_retreat_pend is None):
                    yield from self._drain()
                    keep = min(float(self.lean['t2_retreat_keep']), float(pos[2] - p0[2]))
                    yield from Expert._line_or(self, np.array([p0[0], p0[1], p0[2] + keep]), rot, speed_m, q_known)
                    self._t2_retreat_pend = (np.asarray(pos, float).copy(), np.asarray(rot, float).copy(), np.asarray(q_known, float).copy())
                    return
                if self._t2_retreat_pend is not None and abs(speed_m - self.p.retreat_speed) < 1e-09:
                    pre, prot, q_pre = self._t2_retreat_pend
                    self._t2_retreat_pend = None
                    if np.linalg.norm(np.asarray(pos, float)[:2] - pre[:2]) < 0.001 and np.abs(np.asarray(rot) - prot).max() < 0.001:
                        try:
                            yield from self._free_line(pos, rot, float(self.lean['t2_speed']))
                            return
                        except RuntimeError:
                            self.mark("t2 retreat: line failed -> the expert's two moves")
                    yield from Expert._line_or(self, pre, prot, 0.012, q_pre)
                    yield from Expert._line_or(self, pos, rot, speed_m, q_known)
                    return
        if self._t2_retreat_pend is not None:
            pre, prot, q_pre = self._t2_retreat_pend
            self._t2_retreat_pend = None
            yield from Expert._line_or(self, pre, prot, 0.012, q_pre)
        if self.lean['merge_retreat'] and self._in_place and (not self._dry) and (self.grip > 0.05) and (abs(speed_m - self.p.retreat_speed) < 1e-09):
            yield from self._drain()
            self._set_deferred(('retreat', np.asarray(pos, float).copy(), np.asarray(rot, float).copy(), speed_m, np.asarray(q_known, float).copy()))
            return
        yield from self._drain()
        yield from super()._line_or(pos, rot, speed_m, q_known)

    def line(self, pos, rot, speed_m: float=0.006, stop_on_contact: bool=False) -> Iterator[dict]:
        if self._tr_pend is not None and self._tr_pend[0] == 'travel' and self._in_pick and (not self._dry) and (not stop_on_contact):
            yield from self._tr_pick(pos, rot, speed_m)
            return
        pend = self._deferred()
        if pend is not None and (not self._dry) and (not stop_on_contact):
            p0, r0 = self.fk(self.env.target)
            pos_a = np.asarray(pos, float)
            if np.linalg.norm(pos_a[:2] - p0[:2]) < 0.001 and pos_a[2] >= p0[2] - 0.0001 and (np.abs(np.asarray(rot, float) - r0).max() < 0.001):
                kind, ppos, prot, pspeed, pq = pend
                if pos_a[2] > ppos[2] + 0.0001:
                    self._set_deferred((kind, np.array([p0[0], p0[1], pos_a[2]]), r0.copy(), pspeed, None))
                return
        if not self._dry:
            yield from self._drain()
        self._in_line = getattr(self, '_in_line', 0) + 1
        try:
            yield from super().line(pos, rot, speed_m, stop_on_contact)
        finally:
            self._in_line -= 1

    def approach(self, pos, rot, contact_stop: bool=True, slow_zone: float | None=None) -> Iterator[dict]:
        yield from self._drain()
        if self.lean['pick_fast'] and self._in_pick and (slow_zone is None):
            slow_zone = float(self.lean['pick_slow_zone'])
        if self.lean['transit2'] and self.lean['t2_approach'] and self._in_pick and (slow_zone is None):
            slow_zone = float(self.lean['t2_approach_keep'])
        yield from super().approach(pos, rot, contact_stop, slow_zone)

    def _tray_bound(self) -> bool:
        try:
            name = self.held[0] if self.held else None
            goals = list(getattr(getattr(self.scene, 'goals', None), 'goals', []) or [])
            return name is not None and any((g.part == name and g.seat == 'tray' for g in goals))
        except Exception:
            return False

    def lift(self, xy: np.ndarray, rot: np.ndarray) -> Iterator[dict]:
        if (_env_on('RC_TRAY_DIRECT') or _env_on('RC_TRAY_DIRECT2')) and (not self._dry) and (self.grip <= 0.05) and self._tray_bound():
            yield from self._drain()
            p0, _ = self.fk(self.env.target)
            gentle = min(self.p.gentle_lift, float(self.lean['t2_lift_keep']))
            yield from Expert.line(self, np.array([xy[0], xy[1], p0[2] + gentle]), rot, self.p.near_speed)
            top = self.reachable_z(xy, rot) or p0[2] + 0.04
            low = min(top, max(p0[2] + gentle, TRAY_LIFT_Z if not _env_on('RC_TRAY_DIRECT2') else p0[2] + TRAY_BLEND_LIFT))
            yield from self._free_line(np.array([xy[0], xy[1], low]), rot, float(self.lean['t2_speed']))
            self._tray_low = (np.array([xy[0], xy[1], top]), np.asarray(rot, float).copy()) if top > low + 0.0001 else None
            return
        if self.lean['transit'] and self.lean['transit_carry'] and self.lean['transit_lift_merge'] and (not self._dry) and (self.grip <= 0.05):
            washer = True
            try:
                washer = self.held is None or self.scene.part_spec(self.held[0]).shape == 'washer'
            except Exception:
                pass
            yield from self._drain()
            p0, _ = self.fk(self.env.target)
            gentle = self.p.gentle_lift
            if not washer and self.lean['transit2'] and self.lean['t2_lift']:
                gentle = min(gentle, float(self.lean['t2_lift_keep']))
            yield from Expert.line(self, np.array([xy[0], xy[1], p0[2] + gentle]), rot, self.p.near_speed)
            top = np.array([xy[0], xy[1], self.reachable_z(xy, rot) or p0[2] + 0.04])
            self._tr_pend = ('lift', top, np.asarray(rot, float).copy())
            return
        if self.lean['transit2'] and self.lean['t2_lift'] and (not self._dry):
            washer = True
            try:
                washer = self.held is None or self.scene.part_spec(self.held[0]).shape == 'washer'
            except Exception:
                pass
            yield from self._drain()
            p0, _ = self.fk(self.env.target)
            gentle = self.p.gentle_lift if washer else min(self.p.gentle_lift, float(self.lean['t2_lift_keep']))
            yield from Expert.line(self, np.array([xy[0], xy[1], p0[2] + gentle]), rot, self.p.near_speed)
            top = self.reachable_z(xy, rot) or p0[2] + 0.04
            yield from self._free_line(np.array([xy[0], xy[1], top]), rot, float(self.lean['t2_speed']))
            return
        if self.lean['lift_turn'] and (not self._dry):
            yield from self._drain()
            p0, _ = self.fk(self.env.target)
            yield from Expert.line(self, np.array([xy[0], xy[1], p0[2] + self.p.gentle_lift]), rot, self.p.near_speed)
            top = np.array([xy[0], xy[1], self.reachable_z(xy, rot) or p0[2] + 0.04])
            self._set_deferred(('lift', top, np.asarray(rot, float).copy(), self.p.lift_speed, None))
            return
        yield from self._lift_plain(xy, rot)

    def place_lying(self, name: str, target_pos: np.ndarray, target_axis_yaw: float) -> Iterator[dict]:
        if not self.lean['tray_fast']:
            yield from super().place_lying(name, target_pos, target_axis_yaw)
            return
        if (_env_on('RC_TRAY_DIRECT') or _env_on('RC_TRAY_DIRECT2')) and (not self._dry):
            done = (yield from self._tray_direct(name, target_pos, target_axis_yaw))
            if done:
                return
            low, self._tray_low = (getattr(self, '_tray_low', None), None)
            if low is not None:
                yield from self._drain()
                yield from self._free_line(low[0], low[1], float(self.lean['t2_speed']))
        yield from self._drain()
        palm, prot = self.fk(self.env.target)
        r_rel, rel = self._held_rel(name)
        rot = prot @ r_rel
        palm_yaw_now = math.atan2(prot[1, 1], prot[0, 1])
        axis_yaw_now = math.atan2(rot[1, 0], rot[0, 0])
        yaw = self._yaw_near(palm_yaw_now + _ex._wrap(target_axis_yaw - axis_yaw_now))
        rot_t = _top_down(yaw)
        drop_z = float(target_pos[2]) + self.lean['tray_release']
        palm_target = np.array([target_pos[0], target_pos[1], drop_z]) - rot_t @ rel
        palm_target[2] = drop_z - (rot_t @ rel)[2]
        over = palm_target.copy()
        over[2] = self.p.transit_z
        self.mark(f'tray fast {name}')
        if _env_on('RC_TRAY_DROP_HIGH'):
            palm_target[2] += TRAY_DROP_HIGH_DZ
        yield from self.move(over, rot_t)
        if _env_on('RC_TRAY_FAST_DESCENT'):
            yield from self._free_line(palm_target, rot_t, max(float(self.lean['t2_speed']), self.p.approach_speed))
        else:
            yield from self.line(palm_target, rot_t, self.p.approach_speed)
        self.grip = OPEN
        for _ in range(int(self.lean['tray_open_steps'])):
            yield from self._emit(np.zeros(6), self.grip)
        yield from self.line(over, rot_t, self.p.retreat_speed)

    def _tray_direct(self, name, target_pos, target_axis_yaw):
        ok = (yield from self._tray_direct_try(name, target_pos, target_axis_yaw))
        return ok

    def _tr_why(self, q0, q1, held) -> str:
        m, d = (self.m, self.d)
        self.FIXTURE_MARGIN, self.MERGE_MARGIN = (float(self.lean['transit_fixture_margin']), float(self.lean['transit_free_margin']))
        try:
            q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
            n = max(3, int(float(np.max(np.abs(q1 - q0))) / 0.02) + 2)
            held_body = held[0] if held is not None else None
            held_g = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] == held_body], int) if held_body is not None else np.zeros(0, int)
            grip = np.array(sorted(set(self._grip_g)), int)
            hand = np.concatenate([grip, held_g])
            arm = np.array([g for g in self._robot_all if g not in set(grip)], int)
            others = np.array([g for g in sorted(set(self._parts_g)) if held_body is None or m.geom_bodyid[g] != held_body], int)
            free = np.concatenate([self._table_g, others])
            groups = [(np.concatenate([self._robot_all, held_g]), self._fixture_g, self.FIXTURE_MARGIN), (hand, free, self.MERGE_MARGIN), (arm, free, self.FIXTURE_MARGIN)]
            ft = np.zeros(6)

            def near(a, b, margin):
                gap = np.linalg.norm(d.geom_xpos[a][:, None, :] - d.geom_xpos[b][None, :, :], axis=2) - m.geom_rbound[a][:, None] - m.geom_rbound[b][None, :]
                return {(int(a[ia]), int(b[ib])) for ia, ib in zip(*np.nonzero(gap < margin)) if mujoco.mj_geomDistance(m, d, int(a[ia]), int(b[ib]), margin, ft) < margin}
            self._fixture_free(q0, held=held)
            start = set().union(*(near(a, b, mg) for a, b, mg in groups))
            for f in np.linspace(0.0, 1.0, n)[1:]:
                q = q0 + (q1 - q0) * f
                if not self.limits_ok(q):
                    return f' [limits at f={f:.2f}]'
                if not self._fixture_free(q, held=held):
                    return f' [fixture_free at f={f:.2f}]'
                for gi, (a, b, mg) in enumerate(groups):
                    new = near(a, b, mg) - start
                    if new:
                        i, j = next(iter(new))
                        nm = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
                        return f' [group {gi} at f={f:.2f}: {nm(i)} ~ {nm(j)}]'
            return ' [clear?]'
        finally:
            del self.FIXTURE_MARGIN, self.MERGE_MARGIN

    def _tray_direct_try(self, name, target_pos, target_axis_yaw):
        pend = self._tr_pend
        why = lambda w: _announce(f'tray direct: kept the normal place ({w})') or False
        if getattr(self, '_t2_retreat_pend', None) is not None or self._deferred() is not None:
            return why('a deferred move is pending')
        if pend is not None and pend[0] not in ('lift', 'high'):
            return why(f'pending {pend[0]}')
        held = self._carried()
        if held is None:
            return why('no carried part')
        q0 = np.asarray(self.env.target, float).copy()
        palm, prot = self.fk(q0)
        r_rel, rel = self._held_rel(name)
        rot = prot @ r_rel
        palm_yaw_now = math.atan2(prot[1, 1], prot[0, 1])
        axis_yaw_now = math.atan2(rot[1, 0], rot[0, 0])
        yaw = self._yaw_near(palm_yaw_now + _ex._wrap(target_axis_yaw - axis_yaw_now))
        rot_t = _top_down(yaw)
        drop_z = float(target_pos[2]) + self.lean['tray_release']
        palm_target = np.array([target_pos[0], target_pos[1], drop_z]) - rot_t @ rel
        palm_target[2] = drop_z - (rot_t @ rel)[2]
        tried = []
        for dz in TRAY_DIRECT_DZS:
            pre = palm_target + np.array([0.0, 0.0, dz])
            z_hi = min(max(float(palm[2]), float(pre[2])), self.p.transit_z)
            mids = [z_hi]
            if _env_on('RC_TRAY_DIRECT2'):
                z_lo = min(z_hi, float(palm[2]))
                mids = [z for z in (z_lo, z_lo + 0.04, z_lo + 0.08) if z < z_hi - 0.001] + [z_hi]
            found = False
            for z_mid in mids:
                mid = np.array([palm[0], palm[1], z_mid])
                q_mid = self._line_q(q0, mid, prot, float(self.lean['t2_speed'])) if z_mid > palm[2] + 0.0001 else q0
                if q_mid is None:
                    tried.append(f'{100 * dz:.0f} cm: no lift line')
                    continue
                q_pre = None
                for seed in (q_mid, *self._seeds()):
                    q_pre = self.ik(pre, rot_t, seed)
                    if q_pre is not None and float(np.max(np.abs(np.asarray(q_pre) - q_mid))) < 2.5:
                        break
                    q_pre = None
                if q_pre is None:
                    tried.append(f'{100 * dz:.0f} cm: no IK')
                    continue
                if not self._tr_clear(q_mid, q_pre, held=held):
                    tried.append(f'{100 * dz:.0f} cm from {z_mid:.3f} m: not clear' + (self._tr_why(q_mid, q_pre, held) if os.environ.get('RC_TRAY_DIRECT_DEBUG') else ''))
                    continue
                found = True
                break
            if found:
                break
        else:
            if os.environ.get('RC_TRAY_DIRECT_DEBUG'):
                print(f'[tray-direct] kept: palm z {palm[2]:.3f}, drop palm z {palm_target[2]:.3f}; ' + '; '.join(tried), file=sys.stderr, flush=True)
            return why('no clear direct move')
        if os.environ.get('RC_TRAY_DIRECT_DEBUG'):
            print(f'[tray-direct] palm z {palm[2]:.3f}, drop palm z {palm_target[2]:.3f}; tried: ' + '; '.join(tried), file=sys.stderr, flush=True)
        self._tr_pend = None
        self._tray_low = None
        self.mark(f'tray direct {name}: lift to {z_mid:.3f} m, then {100 * dz:.0f} cm over the drop')
        if z_mid > palm[2] + 0.0001:
            yield from self._free_line(mid, prot, float(self.lean['t2_speed']))
        yield from self._free_mq(q_pre)
        down = TRAY_DIRECT2_DESCENT if _env_on('RC_TRAY_DIRECT2') else float(self.lean['t2_speed'])
        yield from self._free_line(palm_target, rot_t, max(down, self.p.approach_speed))
        self.grip = OPEN
        for _ in range(int(self.lean['tray_open_steps'])):
            yield from self._emit(np.zeros(6), self.grip)
        yield from self.line(pre, rot_t, self.p.retreat_speed)
        return True

    def rise(self) -> Iterator[dict]:
        if self.lean['transit'] and self.lean['transit_pick'] and self._in_pick and (not self._dry) and (self._tr_pend is None) and (self.grip > 0.05):
            self._tr_pend = ('rise',)
            return
        yield from super().rise()

    def _line_q(self, q0, pos, rot, speed_m):
        p0, _ = self.fk(np.asarray(q0, float))
        pos = np.asarray(pos, float)
        q = np.asarray(q0, float).copy()
        for f in _ex._ramp(float(np.linalg.norm(pos - p0)), speed_m):
            q1 = self.ik(p0 + (pos - p0) * f, rot, q)
            if q1 is None:
                return None
            q = np.asarray(q1, float)
        return q

    def _with_target(self, q, fn):
        saved = self.env.target
        self.env.target = np.asarray(q, float).copy()
        try:
            return fn()
        finally:
            self.env.target = saved

    def flat_to_seat(self, goal) -> Iterator[dict]:
        if not ((self.lean['transit2'] and self.lean['t2_release'] or int(self.lean['open_fast']) > 0) and goal.seat):
            yield from super().flat_to_seat(goal)
            return
        self._t2_flat_goal = goal
        try:
            yield from super().flat_to_seat(goal)
        finally:
            self._t2_flat_goal = None

    def place_pose(self, name, target_pos, targets_r, release_dz=0.004, open_width=0.05) -> Iterator[dict]:
        goal = getattr(self, '_t2_flat_goal', None)
        mark = goal is not None and goal.part == name
        if mark:
            self._t2_seat_goal = goal
        try:
            yield from super().place_pose(name, target_pos, targets_r, release_dz, open_width)
        finally:
            if mark:
                self._t2_seat_goal = None

    def _release_fast(self, pos, rot, speed_m, q_known) -> Iterator[dict]:
        yield from self._drain()
        p0, _ = self.fk(self.env.target)
        pos = np.asarray(pos, float)
        dist = float(np.linalg.norm(pos - p0))
        keep = float(self.lean['t2_release_keep'])
        mid = pos + (p0 - pos) * (keep / max(dist, 1e-09))
        q_mid = self._line_q(self.env.target, mid, rot, float(self.lean['t2_release_speed'])) if dist > keep + 0.005 else None
        if q_mid is None or float(np.max(np.abs(np.asarray(q_mid)[3:] - np.asarray(q_known, float)[3:]))) > 0.3:
            yield from Expert._line_or(self, pos, rot, speed_m, q_known)
            return
        try:
            yield from Expert.line(self, mid, rot, float(self.lean['t2_release_speed']), stop_on_contact=True)
            yield from Expert.line(self, pos, rot, speed_m)
        except RuntimeError:
            self.mark('line failed -> joint move to validated pose')
            yield from self.move_q(q_known, self.p.slow_joint_speed)

    def _free_mq(self, goal, speed=None) -> Iterator[dict]:
        ff = float(self.lean['free_flange'])
        if _env_on('RC_FAST_HELD' if self.grip <= 0.05 else 'RC_FAST_EMPTY'):
            ff = max(ff, FAST_FREE_FLANGE)
        ramp = int(self.lean['free_ramp'])
        contact = getattr(self, '_in_line', 0) > 0 or (speed is not None and speed <= self.p.slow_joint_speed + 1e-09)
        if contact or (ff <= self.p.flange_step and ramp == 4):
            yield from Expert.move_q(self, goal, speed)
            return
        saved = self.p.flange_step
        self.p.flange_step = max(saved, ff)
        try:
            speed = self.p.joint_speed if speed is None else speed
            start = self.env.target.copy()
            span = np.asarray(goal) - start
            for f in _ex._ramp(float(np.max(np.abs(span))), speed, ramp):
                yield from self._emit(start + span * f - self.env.target, self.grip)
        finally:
            self.p.flange_step = saved

    def _free_line(self, pos, rot, speed_m) -> Iterator[dict]:
        saved = self.p.flange_step
        self.p.flange_step = max(saved, float(speed_m))
        self._in_line = getattr(self, '_in_line', 0) + 1
        try:
            yield from Expert.line(self, pos, rot, speed_m)
        finally:
            self.p.flange_step = saved
            self._in_line -= 1

    def _lift_rest_speed(self) -> float:
        return float(self.lean['t2_speed']) if self.lean['transit2'] and self.lean['t2_lift'] else self.p.lift_speed

    def _tr_clear(self, q0, q1, held=None, fixture_margin=None) -> bool:
        self.FIXTURE_MARGIN = float(self.lean['transit_fixture_margin'] if not fixture_margin else fixture_margin)
        self.MERGE_MARGIN = float(self.lean['transit_free_margin'])
        self._clear_dq = 0.02
        try:
            return self._clear_along(q0, q1, held=held)
        finally:
            del self.FIXTURE_MARGIN, self.MERGE_MARGIN, self._clear_dq

    def _tr_send(self) -> Iterator[dict]:
        pend, self._tr_pend = (self._tr_pend, None)
        if pend is None:
            return
        if pend[0] in ('lift', 'high'):
            lift = (pend[1], pend[2]) if pend[0] == 'lift' else pend[3] if len(pend) > 3 else None
            if lift is not None:
                yield from self._free_line(lift[0], lift[1], self._lift_rest_speed())
            if pend[0] == 'high':
                yield from self._free_mq(pend[1], pend[2])
        else:
            yield from Expert.rise(self)
            if pend[0] == 'travel':
                yield from Expert.move(self, pend[1], pend[2], pend[3])

    def _tr_carry(self, pos, rot, speed_m, q_pre) -> Iterator[dict]:
        q_high, speed = (self._tr_pend[1], self._tr_pend[2])
        held = self._carried()
        start = np.asarray(self.env.target, float).copy()
        q_pre = np.asarray(q_pre, float)
        q_line = self._line_q(q_high, pos, rot, speed_m)
        if q_line is None:
            self.transits['kept'] += 1
            yield from self._tr_send()
            yield from Expert._line_or(self, pos, rot, speed_m, q_pre)
            return
        q_pre = q_line
        dz = float(self.lean['transit_carry_dz'])
        if dz > 0:
            q_w = self._line_q(q_pre, np.asarray(pos, float) + np.array([0.0, 0.0, dz]), rot, speed_m)
            if q_w is not None and self._tr_clear(start, q_w, held=held):
                self._tr_pend = None
                self.transits['carry_via'] += 1
                self.mark(f'transit: to {100 * dz:.0f} cm over the pre-place pose')
                yield from self._free_mq(q_w, speed)
                yield from Expert._line_or(self, pos, rot, speed_m, q_pre)
                return
            self.transits['kept'] += 1
            yield from self._tr_send()
            yield from Expert._line_or(self, pos, rot, speed_m, q_pre)
            return
        if self._tr_clear(start, q_pre, held=held):
            self._tr_pend = None
            self.transits['carry'] += 1
            self.mark('transit: straight to the pre-place pose')
            yield from self._free_mq(q_pre, speed)
            return
        for k in (0.04, 0.08, 0.12) if self.lean['transit_carry_via'] else ():
            q_w = self._line_q(q_pre, np.asarray(pos, float) + np.array([0.0, 0.0, k]), rot, speed_m)
            if q_w is not None and self._tr_clear(start, q_w, held=held) and self._tr_clear(q_w, q_pre, held=held):
                self._tr_pend = None
                self.transits['carry_via'] += 1
                self.mark(f'transit: to {100 * k:.0f} cm over the pre-place pose')
                yield from self._free_mq(q_w, speed)
                yield from Expert._line_or(self, pos, rot, speed_m, q_pre)
                return
        self.transits['kept'] += 1
        yield from self._tr_send()
        yield from Expert._line_or(self, pos, rot, speed_m, q_pre)

    def _tr_pick(self, above, rot, speed_m) -> Iterator[dict]:
        _kind, high, hrot, mspeed = self._tr_pend
        start = np.asarray(self.env.target, float).copy()
        palm, prot = self.fk(start)
        z = self.reachable_z(palm, prot)
        risen = start if z is None or z < palm[2] + 0.01 else self._line_q(start, [palm[0], palm[1], z], prot, self.p.retreat_speed)

        def travel():
            q = self.ik(high, hrot, self.env.target)
            for seed in self._seeds()[1:]:
                if q is not None:
                    break
                q = self.ik(high, hrot, seed)
            return q
        q_high = None if risen is None else self._with_target(risen, travel)
        above = np.asarray(above, float)
        q_above = None
        if q_high is not None and self.path_clear(risen, q_high):
            q_above = self._line_q(q_high, above, rot, speed_m)
        if q_above is None:
            self.transits['kept'] += 1
            yield from self._tr_send()
            yield from Expert.line(self, above, rot, speed_m)
            return
        if self._tr_clear(start, q_above, fixture_margin=float(self.lean['transit_pick_fixture_margin'])):
            self._tr_pend = None
            self.transits['pick'] += 1
            self.mark('transit: straight to the hover pose')
            yield from self._free_mq(q_above, mspeed)
            return
        for k in (0.05, 0.1):
            q_w = self.ik(above + np.array([0.0, 0.0, k]), rot, q_above if q_above is not None else q_high if q_high is not None else start)
            if q_w is not None and self._tr_clear(start, q_w, fixture_margin=float(self.lean['transit_pick_fixture_margin'])):
                self._tr_pend = None
                self.transits['pick_via'] += 1
                self.mark(f'transit: to {100 * k:.0f} cm over the hover pose')
                yield from self._free_mq(q_w, mspeed)
                yield from Expert.line(self, above, rot, speed_m)
                return
        self.transits['kept'] += 1
        yield from self._tr_send()
        yield from Expert.line(self, above, rot, speed_m)

    def _lift_plain(self, xy: np.ndarray, rot: np.ndarray) -> Iterator[dict]:
        thin = True
        if self.lean['brisk_lift'] and self.held:
            try:
                thin = self.scene.part_spec(self.held[0]).shape == 'washer'
            except Exception:
                thin = True
        if thin:
            yield from super().lift(xy, rot)
            return
        p0, _ = self.fk(self.env.target)
        yield from self.line(np.array([xy[0], xy[1], p0[2] + 0.01]), rot, self.p.near_speed)
        yield from self.line(np.array([xy[0], xy[1], self.reachable_z(xy, rot) or p0[2] + 0.04]), rot, self.p.lift_speed)

class HybridExpert:

    def __new__(cls, env, scene=None, trust_planned_grasp: bool=False, params=None, motion=None):
        goals = []
        try:
            goals = list(getattr(getattr(scene, 'goals', None), 'goals', []) or [])
            nut = any((scene.part_spec(g.part).shape == 'nut' for g in goals))
        except Exception:
            nut = True
        if nut or not goals:
            ex = LeanExpert(env, scene, trust_planned_grasp, params)
        else:
            ex = _FastExpert(env, scene, trust_planned_grasp, params, motion)
        _announce('hybrid (FastExpert for every goal but a nut; LeanExpert for nuts and surveys)')
        return ex
MIN_PRESET = {'transit': True, 'transit_carry_via': True, 'transit_lift_merge': False, 'free_ramp': 4, 'transit2': True, 't2_lift': True, 't2_approach': True, 't2_speed': 0.024, 'free_flange': 0.024, 'fast_close': True, 'open_fast': 2}

class MinStepExpert(LeanExpert):

    def __init__(self, env, scene=None, trust_planned_grasp: bool=False, params=None, motion=None) -> None:
        src = motion if motion is not None else os.environ.get('RC_LEAN_PARAMS') or {}
        super().__init__(env, scene, trust_planned_grasp, params, {**MIN_PRESET, **_parse_lean(src)})
_FastExpert = FastExpert
_mode = os.environ.get('RC_MOTION', '').strip().lower()
if _mode == 'lean':
    FastExpert = MinStepExpert
elif _mode == 'hybrid':
    FastExpert = HybridExpert
elif _mode == 'min':
    FastExpert = MinStepExpert
