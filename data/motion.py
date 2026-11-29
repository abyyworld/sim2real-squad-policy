"""Motion engine for the scripted expert (coord task 21): time-optimal, blended, lead-compensated moves that
are checked for protective stops BEFORE they are sent.

`FastExpert(env, ...)` is Komiljon's `Expert` (data/expert.py, unchanged: grasp choice, placements, retries)
with only the motion layer replaced. The expert's primitives (`move`, `move_q`, `line`, `approach`, `lift`)
no longer emit steps one move at a time: they queue segments. The queue is planned as ONE trajectory and sent
when something needs the arm to be there (the gripper, a settle, a scene read through `_emit`):

1. Path: Cartesian straight segments (IK per 5 mm sample on one branch, warm-started; J1/J3 and every joint
   origin inside the safety box with margin on every sample), joint-space segments where the expert chose a
   specific branch (or the straight line is infeasible), corners blended in joint space over `blend` m.
2. Timing: forward/backward pass over the samples with the flange cruise speed, per-segment speed caps,
   joint step, joint acceleration, lateral and tangential acceleration limits (a trapezoid / S-ish profile).
3. Lead compensation: the engine low-passes our joint target (servoj lookahead 0.1 s: q_cmd moves 40% of the
   way to the target per 50 ms step). We command target_k = p_k + g * rho/(1-rho) * (p_k - q_cmd_{k-1}), so
   q_cmd (and the arm) lands ON the planned point each step: no corner cutting, no 2-step arrival lag.
4. Predictive check: before sending, the planned steps are forecast (commanded target speed as the policy's
   guard sees it, joint clamp, and, when the env has a MuJoCo model + state, a rollout of the engine's own
   servo law for the measured flange speed and the safety box). Over a limit -> the profile is replanned
   slower. The guard never has to scale a planned step and the plan never trips a stop.
5. Grasp and release timing: the gripper closes `close_lead` steps before the descent ends (pads straddle
   the part), the lift starts as soon as the measured opening stops changing; a release opens, waits
   `release_steps`, and moves away while the 6-step success hold runs.

Settings: `MotionParams` (dataclass), override from a dict / JSON (RC_MOTION_PARAMS env var, a JSON object)
for the task 20 sweep. Usage (drop-in for Expert):

    from data.motion import FastExpert
    exp = FastExpert(env)            # or FastExpert(env, scene=..., trust_planned_grasp=True, params={...})
    for action in exp.actions(): ...

Nothing here imports rc_engine (not in the judged image); MuJoCo and numpy only.
"""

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

try:  # package import (judged image: data.motion) or with data/ on sys.path (scripts)
    from . import expert as _ex
except ImportError:
    import expert as _ex

Expert = _ex.Expert
# Names read from "the expert's module" by code that does sys.modules[type(expert).__module__] (perception/twin.py).
_top_down, SAFE_Z, RETREAT, OPEN, CLOSED = _ex._top_down, _ex.SAFE_Z, _ex.RETREAT, _ex.OPEN, _ex.CLOSED

DT = 0.05  # s per control step
SUBSTEPS = 10
ALPHA = 0.005 / 0.1  # engine: q_cmd += ALPHA * (target - q_cmd) every 5 ms substep (servoj lookahead 0.1 s)
RHO = (1.0 - ALPHA) ** SUBSTEPS  # fraction of the q_cmd error left after one control step (0.599)
KP = np.array((2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0))  # engine ARM_KP / ARM_KV (velocity feed-forward)
KV = np.array((237.0, 232.0, 105.0, 13.0, 11.0, 10.0))
STOP_SPEED = 0.6  # m/s flange: the engine's protective stop


@dataclasses.dataclass
class MotionParams:
    cruise: float = 0.45  # m/s flange speed in free space
    accel: float = 3.0  # m/s^2 along the path
    lat_accel: float = 3.0  # m/s^2 across the path (blends)
    joint_step: float = 0.045  # rad per step on the planned path (engine clamp 0.05)
    joint_accel: float = 12.0  # rad/s^2 per joint
    blend: float = 0.05  # m corner blend length each side
    descend_speed: float = 0.08  # m/s final approach (contact-checked segments)
    # m/s the expert's slow lines (first cm of a lift, final cm of a placement). The expert's own 0.08: at 0.15 a
    # bolt meets a hole that is 1-2 mm off (perception) too fast for the chamfer to guide it in (judged path, M4).
    gentle_speed: float = 0.08
    medium_speed: float = 0.35  # m/s the expert's medium lines (approach to 3 cm, pre-place lines)
    transit_z: float = 0.28  # m palm height for transfers (sets ExpertParams.transit_z, 0.34 there); raised per plan if the forecast hits
    lift_split: bool = False  # re-measure the held part after the gentle start of the lift and blend the rest of it into the transfer
    place_rank: int = 0  # > 0: offer the expert only the N placements with the least single-joint travel first
    place_transit_z: float = 0.34  # m palm height over a seat for 6-D placements (the expert's own)
    lead_gain: float = 1.0  # 1 = exact inverse of the servo low-pass, 0 = off
    guard_speed: float = 0.48  # m/s commanded flange speed (submission/policy/safety.py scales above 0.5)
    stop_margin: float = 0.55  # m/s predicted measured flange speed must stay under this (stop at 0.6)
    close_lead: int = 1  # steps before the end of the descent at which the gripper is told to close
    close_min: int = 3  # steps at least with the gripper closing before lifting
    close_still: int = 2  # consecutive still steps of the measured opening that mean "held"
    close_still_tol: float = 0.004  # opening change per step that counts as still (0..1 opening units)
    close_max: int = 18  # steps at most waiting for the fingers
    creep_speed: float = 0.05  # m/s rise while the fingers sweep a thin part in
    creep_max: int = 16  # steps at most creeping
    thin_z: float = 0.008  # m: a part whose centre is under this is gripped the expert's careful way
    release_steps: int = 2  # steps the gripper opens before the arm moves away
    settle_tol: float = 0.0025  # rad tracking error before a release
    settle_max: int = 8  # steps at most settling before a release
    hold_settle_tol: float = 0.008  # rad, settle before the expert re-measures the part in the hand
    hold_settle_max: int = 3  # steps at most for that (0.0025 / 8 costs 15 steps per fixture episode, same success)
    contact_settle_max: int = 8  # steps at most settling before a release that follows a contact stop
    # Open only to part width + 3 cm before a simple pick (the expert opens fully): -7 steps with the true state,
    # but in the judged path (twin from perception) M16 tray bolts were lost in transit with it: off.
    preopen: bool = False
    contact_lag: float = 0.012  # rad measured behind the modelled command on a contact-checked segment
    sample: float = 0.005  # m path sample spacing
    slip_m: float = 0.005  # m the held part may move in the hand over a forecast carry before it is replanned slower
    slip_rad: float = 0.07  # rad (4 deg), same for its rotation in the hand
    slip_min_scale: float = 0.4  # slowest speed/acceleration scale tried for that
    rollout: bool = True  # forecast the engine servo with MuJoCo when the env has a model and a state

    @classmethod
    def from_env(cls, overrides: dict | None = None) -> "MotionParams":
        p = cls()
        for src in (json.loads(os.environ.get("RC_MOTION_PARAMS") or "{}"), overrides or {}):
            for k, v in src.items():
                if not hasattr(p, k):
                    raise KeyError(f"MotionParams has no field {k}")
                setattr(p, k, type(getattr(p, k))(v))
        return p


# ------------------------------------------------------------------------------------------ rotations
def _log_rot(r: np.ndarray) -> np.ndarray:
    """Axis * angle of rotation matrix r."""
    c = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    a = math.acos(c)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if a < 1e-9:
        return 0.5 * v
    if a > math.pi - 1e-4:  # near pi: axis from the symmetric part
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
    """The env as the expert's high-level code sees it: `target` is where the queued motion will end."""

    def __init__(self, env, fx: "FastExpert") -> None:
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_fx", fx)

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
        self.targets, self.grips, self.contact, self.info = targets, grips, contact, info


class FastExpert(Expert):
    def __init__(self, env, scene=None, trust_planned_grasp: bool = False, params=None,
                 motion: dict | None = None) -> None:
        """`params`: the expert's own ExpertParams (dict / JSON / RC_EXPERT_PARAMS), `motion`: MotionParams
        overrides (dict, on top of RC_MOTION_PARAMS)."""
        super().__init__(env, scene=scene, trust_planned_grasp=trust_planned_grasp, params=params)
        motion = dict(motion or {})
        expert_over = motion.pop("expert", {})  # ExpertParams fields to change with the motion engine (sweeps)
        self.mp = MotionParams.from_env(motion)
        self.p.transit_z = self.mp.transit_z  # the expert's transfer height (0.34 there)
        for k, v in expert_over.items():
            if not hasattr(self.p, k):
                raise KeyError(f"unknown expert parameter {k!r}")
            setattr(self.p, k, tuple(v) if isinstance(v, list) else type(getattr(self.p, k))(v))
        self.real = env
        self.env = _EnvView(env, self)
        self._queue: list[dict] = []
        self._cursor_q = np.array(env.target, dtype=float)
        self._qc = np.array(getattr(env, "q_cmd", env.target), dtype=float)  # model of the engine's q_cmd
        self._holding = False
        self._contact_stopped = False
        self.plans: list[dict] = []  # per flushed plan: steps, speeds, replans (debugging, EXPERIMENTS rows)
        self._tool0 = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "tool0")
        _announce(f"fast (FastExpert: planned moves, cruise {self.mp.cruise:g} m/s, joint step {self.mp.joint_step:g} rad)")

    # ------------------------------------------------------------ queue (the expert's primitives)

    def _push(self, seg: dict) -> None:
        if not self._queue:
            self._cursor_q = np.array(self.real.target, dtype=float)
        self._queue.append(seg)
        self._cursor_q = np.array(seg["q_end"], dtype=float)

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

    def move(self, pos, rot, speed: float | None = None) -> Iterator[dict]:
        """Straight Cartesian move to (pos, rot) (joint-space if the line is infeasible)."""
        q0 = self.env.target
        goal = self.ik(pos, rot, q0)
        for seed in self._seeds()[1:]:
            if goal is not None:
                break
            goal = self.ik(pos, rot, seed)
        if goal is None:
            raise RuntimeError(f"IK failed for {np.round(pos, 3)}")
        self._push({"kind": "cart", "pos": np.array(pos, float), "rot": np.array(rot, float), "q_end": goal,
                    "v": self.mp.cruise, "contact": False, "base": ("move_q", speed)})
        return
        yield

    def move_q(self, goal, speed: float | None = None) -> Iterator[dict]:
        """Joint-space move: the expert chose this branch (collision-free placement), keep it."""
        self._push({"kind": "joint", "q_end": np.array(goal, float), "v": self.mp.cruise, "contact": False,
                    "base": ("move_q", speed)})
        return
        yield

    def line(self, pos, rot, speed_m: float = 0.006, stop_on_contact: bool = False) -> Iterator[dict]:
        q0 = self.env.target
        goal = self.ik(pos, rot, q0)
        if goal is None:
            for seed in self._seeds()[1:]:
                goal = self.ik(pos, rot, seed)
                if goal is not None:
                    break
        if goal is None:
            raise RuntimeError(f"IK failed on line at {np.round(pos, 3)}")
        self._push({"kind": "cart", "pos": np.array(pos, float), "rot": np.array(rot, float), "q_end": goal,
                    "v": self._speed_of(speed_m, stop_on_contact), "contact": bool(stop_on_contact),
                    "base": ("line", speed_m)})
        return
        yield

    def settle(self, max_steps: int = 25) -> Iterator[dict]:
        """Lazy while motion is queued and nothing is held (the plan lands on its end point). Holding a part,
        the expert settles to RE-MEASURE the part in the hand next (place_poses): run the queue first, or the
        placement is computed from the pose at grasp time, before the part shifted in the pads during the lift."""
        if self._queue and not self._holding:
            return
        if self._holding and self.mp.lift_split and self._is_lift(self._queue):
            # A queued lift (gentle first cm, then up to the transfer height): only the gentle part has to be done
            # before the part is re-measured (it has left the table and sits in the pads); the rest of the lift then
            # blends into the transfer instead of stopping at the top.
            yield from self._flush(count=1)
        else:
            yield from self._flush()
        if self._holding:
            yield from self._settle_to(self.mp.hold_settle_tol, min(max_steps, self.mp.hold_settle_max))
        else:
            yield from self._settle_to(self.mp.settle_tol, min(max_steps, self.mp.settle_max))

    def _is_lift(self, queue: list[dict]) -> bool:
        if len(queue) != 2 or any(seg["kind"] != "cart" or seg["contact"] for seg in queue):
            return False
        a, b = queue[0]["pos"], queue[1]["pos"]
        return bool(queue[0]["v"] <= self.mp.gentle_speed + 1e-9 and np.linalg.norm(a[:2] - b[:2]) < 1e-3
                    and b[2] > a[2] + 0.01)

    def _settle_to(self, tol: float, n: int) -> Iterator[dict]:
        for _ in range(n):
            if np.max(np.abs(self.real.data.qpos[:6] - self.real.target)) < tol:
                return
            yield from self._step(np.zeros(6), self.grip)

    def _emit(self, delta, grip) -> Iterator[dict]:
        yield from self._flush()
        for a in Expert._emit(self, delta, grip):
            self._track(np.asarray(a["values"], float))
            yield a

    def _step(self, delta, grip) -> Iterator[dict]:
        self.log.append(self.snapshot())
        self._track(np.asarray(delta, float))
        yield {"values": [float(v) for v in delta], "gripper": float(grip)}

    def _track(self, values: np.ndarray) -> None:
        """Advance the q_cmd model by one control step with this delta (the target the engine will hold)."""
        tgt = np.clip(np.asarray(self.real.target, float) + np.clip(values, -0.05, 0.05), self.lo, self.hi)
        self._qc = tgt + RHO * (self._qc - tgt)

    def snapshot(self) -> dict:
        env = self.real
        return {"q_target": env.target.tolist(),
                "parts": {n: [self.scene.part_pose(n)[0].tolist(), self.scene.part_pose(n)[1].tolist()]
                          for n in self.scene.part_names()}}

    def place_poses(self, *args, **kwargs) -> Iterator[dict]:
        """6-D placements (holes, pockets, standing): the expert's own transfer height over the seat. A bolt held
        by its head hangs up to 0.17 m under the palm, and with the low transfer height the expert's search takes
        the approach pose itself as the transfer pose, so the bolt swings in over the fixture edge."""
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
        """The expert takes the feasible placement nearest in summed joint distance. A move's step count is its
        LARGEST single-joint travel (0.05 rad per step), so offer the expert the `place_rank` candidates with the
        smallest one first; if none of them is feasible, all of them (its own choice, as before)."""
        yield from self.settle()  # run the queued lift: rank from where the hand and the held part really are
        q_now = np.asarray(self.env.target, float)  # where the queued motion ends (the top of a split lift)
        r_rel, p_rel = self._held_rel(name)
        dz = release_dz[0] if isinstance(release_dz, (list, tuple)) else release_dz
        cost = []
        for i, (pos, rt) in enumerate(zip(positions, targets_r)):
            rp = rt @ r_rel.T
            best = None
            if rp[2, 2] <= 0.2:  # (palm up: the expert skips these)
                pp = np.asarray(pos, float) + np.array([0.0, 0.0, dz]) - rp @ p_rel
                for seed in self._seeds():
                    q = self.ik(pp, rp, seed)
                    if q is not None:
                        t = float(np.max(np.abs(q - q_now)))
                        best = t if best is None else min(best, t)
            cost.append((best if best is not None else 1e9, i))
        order = [i for c, i in sorted(cost) if c < 1e9]
        groups = [order[:self.mp.place_rank]] if 0 < len(order[:self.mp.place_rank]) < len(positions) else []
        for group in groups:
            try:
                self.mark(f"place ranked: candidates {group} of {len(positions)}, joint travel "
                          f"{[round(c, 2) for c, i in sorted(cost)[:len(group)]]} rad")
                yield from super().place_poses(name, [positions[i] for i in group], [targets_r[i] for i in group],
                                               release_dz, open_width)
                return
            except RuntimeError as exc:
                if "no collision-free placement" not in str(exc):
                    raise  # failed after it started moving: not a choice problem
        yield from super().place_poses(name, positions, targets_r, release_dz, open_width)

    def pick(self, name: str) -> Iterator[dict]:
        part = self.scene.part_spec(name)
        g, _ = self.grasp_point(name)
        thin = float(g[2]) <= 0.006  # flat washer: the pads sweep in from fully open
        self._pick_width = None if thin else (part.diameter if part.shape == "bolt" else _ex.part_width(part))
        try:
            yield from super().pick(name)
        finally:
            self._pick_width = None

    # ------------------------------------------------------------ gripper

    def gripper(self, value: float, steps: int | None = None) -> Iterator[dict]:
        p = self.mp
        if value <= _ex.CLOSED + 0.05:  # closing on a part (a partial open before a pick is not a grasp)
            # A thin part flat on the table (washer, flat nut): the pads must reach the table before they close and
            # sweep it in, so no early close and the expert's own "held" test (3 still steps, 4 at least).
            pend = getattr(self, "_pending", None)
            thin = pend is not None and float(pend[1][2]) < p.thin_z
            lead, cmin, cstill, ctol = (0, 4, 3, 0.004) if thin else (p.close_lead, p.close_min, p.close_still,
                                                                     p.close_still_tol)
            yield from self._flush(close_at=lead, close_value=value)
            self.grip = value
            last, still = self.gripper_opening(), 0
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
        if not self._holding:  # opening before a pick: open while moving
            if p.preopen and value >= _ex.OPEN - 1e-6 and getattr(self, "_pick_width", None):
                value = self.open_for(self._pick_width)
            self.grip = value
            return
        # Release: arrive, settle to tolerance, open, wait a little; the move away overlaps the success hold.
        yield from self._flush()
        # (releasing with no settling at all after a contact stop tilted parts on the tray rim)
        yield from self._settle_to(p.settle_tol, p.contact_settle_max if self._contact_stopped else p.settle_max)
        self.grip = value
        for _ in range(p.release_steps):
            yield from self._step(np.zeros(6), value)
        self._holding = False

    def _creep(self, grip: float) -> Iterator[dict]:
        """A thin part flat on the table: the closing fingers are pinned on the table until the palm rises, then
        sweep the part in. Rise at `creep_speed` until the measured opening has moved and then stopped (held)."""
        p = self.mp
        start = self.gripper_opening()
        palm, rot = self.fk(self.real.target)
        last, still, moved = start, 0, False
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

    # ------------------------------------------------------------ planning

    def _ik_exact(self, pos, rot, q0, iters: int = 60):
        q = np.array(q0, dtype=float)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, r = self.fk(q)
            e_pos = pos - p
            e_rot = 0.5 * sum(np.cross(r[:, i], rot[:, i]) for i in range(3))
            if np.linalg.norm(e_pos) < 2e-5 and np.linalg.norm(e_rot) < 2e-4:
                return q
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            j = np.vstack([jp[:, :6], jr[:, :6]])
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), np.concatenate([e_pos, e_rot]))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return None

    def _sample_segment(self, seg: dict, q0: np.ndarray) -> list[np.ndarray] | None:
        """Joint samples (excluding q0) along one segment, or None when a Cartesian line is infeasible."""
        if seg["kind"] == "joint":
            # A joint-space chord between two poses sags (the palm dips up to 10 cm while the wrist reorients, a
            # held bolt swings into the fixture): take the straight Cartesian line when it lands on the same
            # IK branch as the configuration the expert chose.
            if not seg.get("chord"):
                p1, r1 = self.fk(seg["q_end"])
                pts = self._sample_segment({"kind": "cart", "pos": p1, "rot": r1}, q0)
                if pts is not None and float(np.max(np.abs(pts[-1] - seg["q_end"]))) < 0.08:
                    pts[-1] = np.array(seg["q_end"], float)
                    return pts
            span = seg["q_end"] - q0
            n = max(1, int(math.ceil(float(np.max(np.abs(span))) / 0.01)))
            pts = [q0 + span * (k / n) for k in range(1, n + 1)]
            # Otherwise keep the chord's branch but take the sag out: every sample's palm is lifted back to the
            # straight line between the end heights (IK seeded at the chord sample, so the correction is small).
            z0, z1 = float(self.fk(q0)[0][2]), float(self.fk(seg["q_end"])[0][2])
            out, prev = [], q0
            for k, qk in enumerate(pts[:-1], start=1):
                pk, rk = self.fk(qk)
                zl = z0 + (z1 - z0) * (k / n)
                if pk[2] < zl - 0.005:
                    qn = self._ik_exact(np.array([pk[0], pk[1], zl]), rk, qk, iters=20)
                    if qn is not None and float(np.max(np.abs(qn - qk))) < 0.6 and self.limits_ok(qn) \
                            and float(np.max(np.abs(qn - prev))) < 0.25:
                        qk = qn
                if not self.limits_ok(qk):
                    qk = self._into_box(qk, prev)
                out.append(qk)
                prev = qk
            return [*out, pts[-1]]
        p0, r0 = self.fk(q0)
        p1, r1 = seg["pos"], seg["rot"]
        w = _log_rot(r0.T @ r1)
        dist = float(np.linalg.norm(p1 - p0))
        n = max(1, int(math.ceil(max(dist / self.mp.sample, float(np.linalg.norm(w)) / 0.03))))
        out, q = [], q0
        for k in range(1, n + 1):
            f = k / n
            qn = self._ik_exact(p0 + (p1 - p0) * f, r0 @ _exp_rot(w * f), q)
            if qn is None or float(np.max(np.abs(qn - q))) > 0.25 or not self.limits_ok(qn):
                return None
            out.append(qn)
            q = qn
        return out

    def _into_box(self, q: np.ndarray, prev: np.ndarray) -> np.ndarray:
        """A chord sample with a joint origin outside the safety box (or within the margin): the same palm
        orientation with the palm moved back inside by the shortfall. Returns q unchanged if that fails."""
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
        """Joint samples of the whole queue, corner indices, per-sample speed cap and contact flag."""
        qs, caps, contact, corners = [np.array(q0, float)], [segs[0]["v"]], [False], []
        q = np.array(q0, float)
        for seg in segs:
            pts = self._sample_segment(seg, q)
            if pts is None:  # straight line crosses a limit: joint-space to its end (the expert's fallback too)
                self.mark("line -> joint move")
                pts = self._sample_segment({"kind": "joint", "q_end": seg["q_end"], "chord": True}, q)
            corners.append(len(qs) - 1)
            qs += pts
            caps += [seg["v"]] * len(pts)
            contact += [seg["contact"]] * len(pts)
            q = pts[-1]
        return np.array(qs), np.array(caps), np.array(contact), corners[1:]

    def _blend(self, qs: np.ndarray, corners: list[int], contact: np.ndarray, on: bool = True) -> np.ndarray:
        """Quadratic Bezier (joint space) over `blend` m of palm path each side of every interior corner."""
        if not on or self.mp.blend <= 0 or not corners:
            return qs
        palm = np.array([self.fk(q)[0] for q in qs])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(palm, axis=0), axis=1))])
        qs = qs.copy()
        bounds = [0, *corners, len(qs) - 1]
        for j, c in enumerate(corners):
            if contact[c + 1] or contact[c]:
                continue
            lo_i, hi_i = bounds[j], bounds[j + 2]
            d = min(self.mp.blend, 0.5 * (arc[c] - arc[lo_i]), 0.5 * (arc[hi_i] - arc[c]))
            if d < 0.005:
                continue
            a = int(np.searchsorted(arc, arc[c] - d))
            b = int(np.searchsorted(arc, arc[c] + d))
            a, b = max(lo_i, min(a, c - 1)), min(hi_i, max(b, c + 1))
            qa, qc, qb = qs[a].copy(), qs[c].copy(), qs[b].copy()
            orig = qs[a:b + 1].copy()
            n = b - a
            for k in range(1, n):
                t = k / n
                qn = (1 - t) ** 2 * qa + 2 * t * (1 - t) * qc + t * t * qb
                if not self.limits_ok(qn):  # the cut corner leaves the box: keep the sharp corner here
                    qs[a:b + 1] = orig
                    break
                qs[a + k] = qn
        return qs

    def _timing(self, qs, caps, scale: float) -> np.ndarray:
        """s(k): path parameter at every control step (forward/backward pass, then resampled to whole steps)."""
        p = self.mp
        palm = np.array([self.fk(q)[0] for q in qs])
        fl = np.array([self.flange(q) for q in qs])
        dq = np.diff(qs, axis=0)
        dpalm = np.linalg.norm(np.diff(palm, axis=0), axis=1)
        dfl = np.linalg.norm(np.diff(fl, axis=0), axis=1)
        dqm = np.max(np.abs(dq), axis=1)
        ds = np.maximum.reduce([dpalm, dfl, 0.1 * dqm, np.full_like(dpalm, 1e-6)])
        s = np.concatenate([[0.0], np.cumsum(ds)])
        cruise = p.cruise * scale * DT
        vint = ds * np.minimum.reduce([
            p.joint_step / np.maximum(dqm, 1e-9),
            min(cruise, p.guard_speed * DT) / np.maximum(dfl, 1e-9),
            caps[1:] * scale * DT / np.maximum(dpalm, 1e-9),
        ])
        n = len(qs)
        vmax = np.empty(n)
        vmax[0], vmax[-1] = 0.0, 0.0
        vmax[1:-1] = np.minimum(vint[:-1], vint[1:])
        # curvature of the palm and flange paths, and joint acceleration along the path
        alat = p.lat_accel * scale * DT * DT
        for pts in (palm, fl):
            d = np.diff(pts, axis=0)
            nrm = np.linalg.norm(d, axis=1)
            ok = (nrm[:-1] > 1e-6) & (nrm[1:] > 1e-6)
            u0, u1 = d[:-1] / np.maximum(nrm[:-1, None], 1e-9), d[1:] / np.maximum(nrm[1:, None], 1e-9)
            ang = np.arccos(np.clip(np.sum(u0 * u1, axis=1), -1.0, 1.0))
            kappa = np.where(ok, ang / np.maximum(0.5 * (nrm[:-1] + nrm[1:]), 1e-6), 0.0)
            vlat = np.sqrt(alat / np.maximum(kappa, 1e-9)) * (0.5 * (ds[:-1] + ds[1:]) / np.maximum(0.5 * (nrm[:-1] + nrm[1:]), 1e-9))
            vmax[1:-1] = np.minimum(vmax[1:-1], np.where(ok, vlat, np.inf))
        dqds = dq / ds[:, None]
        qpp = np.max(np.abs(np.diff(dqds, axis=0)), axis=1) / np.maximum(0.5 * (ds[:-1] + ds[1:]), 1e-9)
        vmax[1:-1] = np.minimum(vmax[1:-1], np.sqrt(p.joint_accel * scale * DT * DT / np.maximum(qpp, 1e-9)))
        a = p.accel * scale * DT * DT
        v = vmax.copy()
        for i in range(n - 1):
            v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * a * ds[i]))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a * ds[i]))
        vv = np.maximum(v[:-1] + v[1:], 1e-9)
        dt = 2 * ds / vv
        t = np.concatenate([[0.0], np.cumsum(dt)])
        total = float(t[-1])
        k = max(1, int(math.ceil(total - 1e-9)))
        tk = np.arange(1, k + 1) * (total / k)
        idx = np.clip(np.searchsorted(t, tk, side="right") - 1, 0, n - 2)
        tau = tk - t[idx]
        acc = (v[idx + 1] - v[idx]) / np.maximum(dt[idx], 1e-9)
        sk = np.minimum(s[idx] + v[idx] * tau + 0.5 * acc * tau * tau, s[idx + 1])
        sk[-1] = s[-1]
        si = np.clip(np.searchsorted(s, sk), 0, n - 1)
        return np.array([np.interp(sk, s, qs[:, j]) for j in range(6)]).T, si

    def _lead(self, path: np.ndarray, q_target0: np.ndarray, qc0: np.ndarray):
        """Targets that make the modelled q_cmd land on `path` each step (clamped), and that q_cmd."""
        g = self.mp.lead_gain * RHO / (1.0 - RHO)
        vmax = self.mp.guard_speed * DT
        tg, qcs = [], []
        tgt, qc = np.array(q_target0, float), np.array(qc0, float)
        f_prev = self.flange(tgt)
        for pk in path:
            # Full lead unless it would push the commanded flange speed over the guard: then the largest lead
            # fraction that stays under it (the model falls a little behind and catches up at cruise / decel).
            lo_, hi_ = 0.0, 1.0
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
        # finish: hold the last target until the model is within 0.5 mrad (usually 0-1 extra step)
        for _ in range(4):
            if np.max(np.abs(qc - path[-1])) < 5e-4:
                break
            step = np.clip(path[-1] - tgt, -0.049, 0.049)
            tgt = tgt + step
            qc = tgt + RHO * (qc - tgt)
            tg.append(tgt.copy())
            qcs.append(qc.copy())
        return np.array(tg), np.array(qcs)

    def _robot_geoms(self):
        if not hasattr(self, "_rg"):
            m = self.m
            root = int(m.body_rootid[self._base])
            pb = set(getattr(self.real, "part_body", {}).values())
            self._rg = np.array([int(m.body_rootid[m.geom_bodyid[g]]) == root for g in range(m.ngeom)])
            self._pg = np.array([int(m.geom_bodyid[g]) in pb for g in range(m.ngeom)])
        return self._rg, self._pg

    def _collision(self, d, robot, parts) -> str | None:
        """A robot geom, or a part the gripper is holding, inside something that is neither (fixture, table,
        tray, another part for the robot) by more than 1 mm."""
        n = int(d.ncon)
        if not n:
            return None
        geoms = np.asarray(d.contact.geom[:n])
        dist = np.asarray(d.contact.dist[:n])
        held = set()
        for (g1, g2) in geoms:
            if robot[g1] and parts[g2]:
                held.add(int(self.m.geom_bodyid[g2]))
            elif robot[g2] and parts[g1]:
                held.add(int(self.m.geom_bodyid[g1]))
        for (g1, g2), dd in zip(geoms, dist):
            if dd > -0.001:
                continue
            for a, b in ((g1, g2), (g2, g1)):
                if robot[a] and not robot[b] and not (parts[b] and int(self.m.geom_bodyid[b]) in held):
                    return f"{self.m.geom(a).name}|{self.m.geom(b).name}"
                if parts[a] and int(self.m.geom_bodyid[a]) in held and not robot[b] \
                        and not (parts[b] and int(self.m.geom_bodyid[b]) in held):  # fixture, table, another part
                    return f"{self.m.geom(a).name}|{self.m.geom(b).name}"
        return None

    def _held_body(self, d) -> int | None:
        """The part body the gripper pads are touching (the held part), from the contacts in `d`."""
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
        return r.T @ (d.xpos[body] - d.site_xpos[self.site]), r.T @ d.xmat[body].reshape(3, 3)

    def _rollout(self, targets: np.ndarray, grips: np.ndarray, free=None, carry=None) -> dict | None:
        """The engine's servo law on a copy of the env state: max flange speed, worst box margin, the first
        collision on free-space steps, and how far the held part moves in the hand on `carry` steps."""
        env = self.real
        if not self.mp.rollout or not hasattr(env, "data") or not hasattr(env, "grip_act"):
            return None
        m = env.model
        d = mujoco.MjData(m)
        mujoco.mj_copyData(d, m, env.data)
        qc = np.array(getattr(env, "q_cmd", self._qc), float)
        prev = np.array(env.target, float)
        lo, hi = env.ctrl_range[:6, 0], env.ctrl_range[:6, 1]
        v6 = np.zeros(6)
        vmax, worst, hit = 0.0, 1.0, None
        robot, parts = self._robot_geoms()
        held = self._held_body(d) if carry is not None else None
        rel0 = self._rel(d, held) if held is not None else None
        slip_m, slip_rad = 0.0, 0.0
        for k, (tgt, g) in enumerate(zip(targets, grips)):
            qd = (tgt - prev) / DT
            prev = tgt
            d.ctrl[env.grip_act] = env.grip_closed_ctrl + g * (env.grip_open_ctrl - env.grip_closed_ctrl)
            for _ in range(SUBSTEPS):
                qc = qc + ALPHA * (tgt - qc)
                d.ctrl[:6] = np.clip(qc + (KV / KP) * qd, lo, hi)
                mujoco.mj_step(m, d)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self._tool0, v6, 0)
                vmax = max(vmax, float(np.linalg.norm(v6[3:])))
            if hit is None and free is not None and k < len(free) and free[k]:
                hit = self._collision(d, robot, parts)
                if hit:
                    hit = f"step {k}: {hit}"
                    break  # this option is out: no need to simulate the rest of it
            if rel0 is not None and k < len(carry) and carry[k]:
                p_rel, r_rel = self._rel(d, held)
                slip_m = max(slip_m, float(np.linalg.norm(p_rel - rel0[0])))
                slip_rad = max(slip_rad, float(np.linalg.norm(_log_rot(rel0[1].T @ r_rel))))
            pts = d.xpos[self._box] - d.xpos[self._base]
            for axis, bound, sign in _ex.SAFETY_PLANES:
                worst = min(worst, float((sign * (pts[:, axis] - bound)).min()))
        return {"flange_max": vmax, "box_margin": worst, "hit": hit, "slip_m": slip_m, "slip_rad": slip_rad}

    def _guard_speed(self, targets: np.ndarray, start: np.ndarray) -> float:
        prev = self.flange(start)
        top = 0.0
        for t in targets:
            f = self.flange(t)
            top = max(top, float(np.linalg.norm(f - prev)) / DT)
            prev = f
        return top

    def _raised(self, segs: list[dict], dz: float) -> list[dict]:
        """The queue with every segment that ends at transfer height lifted by dz (same branch)."""
        if dz <= 0:
            return segs
        out = []
        for seg in segs:
            pos, rot = (seg["pos"], seg["rot"]) if seg["kind"] == "cart" else self.fk(seg["q_end"])
            if pos[2] < self.p.transit_z - 0.012:
                out.append(seg)
                continue
            new = np.array(pos, float) + np.array([0.0, 0.0, dz])
            q = self._ik_exact(new, rot, seg["q_end"])
            if q is None or not self.limits_ok(q):
                out.append(seg)
                continue
            out.append({**seg, "kind": "cart" if seg["kind"] == "cart" else "joint", "pos": new, "rot": rot,
                        "q_end": q})
        return out

    def _evaluate(self, qs, caps, contact, q0, scale: float, close_at, close_value) -> dict:
        """Time the path at `scale`, add the lead, forecast it. Everything a plan needs, plus the forecast."""
        p = self.mp
        path, si = self._timing(qs, caps, scale)
        targets, qcs = self._lead(path, q0, np.array(getattr(self.real, "q_cmd", self._qc), float))
        grips = np.full(len(targets), float(self.grip))
        if close_at is not None:
            grips[max(0, len(path) - 1 - close_at):] = close_value
        pad = np.zeros(len(targets) - len(si), bool)
        free = np.concatenate([(caps >= p.cruise - 1e-9)[si], pad])
        carry = np.concatenate([((caps >= p.medium_speed - 1e-9) & ~contact)[si], pad])  # not the last cm into a seat
        gs = self._guard_speed(targets, q0)
        ro = self._rollout(targets, grips, free, carry if self._holding else None)
        fmax = ro["flange_max"] if ro else gs
        slip = max(ro["slip_m"] / p.slip_m, ro["slip_rad"] / p.slip_rad) if ro else 0.0
        hit = ro["hit"] if ro else None
        if ro and hit is None and ro["box_margin"] < 0.004:
            hit = f"safety box margin {ro['box_margin']:.3f} m"
        info = {"steps": len(targets), "scale": round(scale, 3), "guard_speed": round(gs, 3),
                "flange_max": round(fmax, 3), "box_margin": round(ro["box_margin"], 3) if ro else None,
                "hit": hit,
                "slip_mm": round(1000 * ro["slip_m"], 1) if ro else 0.0,
                "slip_deg": round(math.degrees(ro["slip_rad"]), 1) if ro else 0.0}
        return {"path": path, "si": si, "targets": targets, "qcs": qcs, "grips": grips, "info": info,
                "over": max(gs / p.guard_speed, fmax / p.stop_margin), "slip": slip, "contact": contact}

    def plan(self, segs: list[dict], close_at: int | None = None, close_value: float = 0.0) -> Plan:
        q0 = np.array(self.real.target, float)
        p = self.mp
        top = max(0.0, _ex.SAFE_Z - p.transit_z)
        # Path options, tried in order until one has a clean forecast (no collision, held part still in the hand):
        # blended; the expert's own corners (a cut corner brings a held bolt in diagonally over the fixture edge);
        # transfers raised 4 cm / to 0.34 m; and first straight up to 0.34 m (the hand may already be at the low
        # transfer height with a part hanging under it), then the raised path.
        options = [(0.0, True, False), (0.0, False, False)] + [(z, False, False) for z in (0.04,) if z < top] \
            + ([(top, False, False)] if top > 0 else []) + [(top, False, True)]
        cands, seen = [], set()
        for lvl, (dz, blend_on, rise) in enumerate(options):
            use = self._raised(segs, dz)
            if rise:
                palm, rot = self.fk(q0)
                up = np.array([palm[0], palm[1], max(float(palm[2]), _ex.SAFE_Z)])
                q_up = self._ik_exact(up, rot, q0)
                if q_up is None or not self.limits_ok(q_up) or up[2] - palm[2] < 0.01:
                    break
                use = [{"kind": "cart", "pos": up, "rot": rot, "q_end": q_up, "v": p.cruise, "contact": False}, *use]
            qs, caps, contact, corners = self._build_path(use, q0)
            qs = self._blend(qs, corners, contact, blend_on)
            sig = (len(qs), np.round(qs, 4).tobytes())
            if sig in seen:
                continue  # same path as an option already forecast (a lift has no corner to blend or raise)
            seen.add(sig)
            scale, ev = 1.0, None
            for it in range(6):  # speed: commanded and forecast flange speed under their limits
                ev = self._evaluate(qs, caps, contact, q0, scale, close_at, close_value)
                if ev["over"] <= 1.0 or ev["info"]["hit"]:
                    break  # (a forecast collision is not fixed by going slower: the next option might)
                scale *= min(0.95, 0.98 / ev["over"])
            # In-hand slip: slower only where slower helps (a bolt held near one end turns in the pads while the
            # hand reorients, at any speed: that is the path's doing, so the other options are compared on it).
            while not ev["info"]["hit"] and ev["slip"] > 1.0 and scale * 0.7 >= p.slip_min_scale:
                slow = self._evaluate(qs, caps, contact, q0, scale * 0.7, close_at, close_value)
                if slow["info"]["hit"] or slow["slip"] > 0.75 * ev["slip"]:
                    break
                scale, ev = scale * 0.7, slow
            ev["info"].update({"replans": it, "raise": dz, "blend": blend_on, "rise": rise,
                               "path_m": round(float(np.sum(np.linalg.norm(np.diff([self.fk(q)[0] for q in qs], axis=0), axis=1))), 3),
                               "joint_rad": round(float(np.max(np.sum(np.abs(np.diff(qs, axis=0)), axis=0))), 2)})
            if os.environ.get("RC_MOTION_DEBUG"):
                print(f"[motion] option raise {dz} blend {blend_on} rise {rise}: {ev['info']}", flush=True)
            cands.append(ev)
            if not ev["info"]["hit"] and ev["slip"] <= 1.0 and ev["over"] <= 1.0:
                break
        clean = [c for c in cands if not c["info"]["hit"] and c["over"] <= 1.0]
        best = min(clean, key=lambda c: c["slip"]) if clean else cands[-1]
        targets, path, si, contact = best["targets"], best["path"], best["si"], best["contact"]
        # contact-checked steps: from the first contact-checked sample to the end of the path
        cflag = np.zeros(len(targets), bool)
        if contact.any():
            first = int(np.argmax(contact))
            ks = np.nonzero(si >= first)[0]
            if len(ks):
                cflag[int(ks[0]):len(path)] = True
        return Plan(targets, best["grips"], cflag, best["info"] | {"qcs": best["qcs"]})

    def _flush(self, close_at: int | None = None, close_value: float = 0.0, count: int | None = None) -> Iterator[dict]:
        if not self._queue:
            return
        if count:
            segs, self._queue = self._queue[:count], self._queue[count:]
        else:
            segs, self._queue = self._queue, []
        self._contact_stopped = False
        t0 = time.perf_counter()
        plan = self.plan(segs, close_at, close_value)
        info = {k: v for k, v in plan.info.items() if k != "qcs"}
        info["ms"] = round(1000 * (time.perf_counter() - t0))
        if info["hit"] or info["flange_max"] > self.mp.stop_margin or info["guard_speed"] > self.mp.guard_speed + 0.02:
            # No option has a clean forecast: do these segments the expert's own (slow, reactive) way.
            info["fallback"] = True
            segs, self._queue = [*segs, *self._queue], []  # (a split lift: its second half goes the same way)
            self.plans.append(info)
            self.mark(f"plan forecast bad -> expert primitives {info}")
            for seg in segs:
                kind, speed = seg.get("base", ("move_q", None))
                if kind == "line":
                    yield from Expert.line(self, seg["pos"], seg["rot"], speed, stop_on_contact=seg["contact"])
                else:
                    yield from Expert.move_q(self, seg["q_end"], speed)
                yield from self._flush()  # anything the expert's line queued through our move_q
            if close_at is not None:
                self.grip = close_value
            return
        self.plans.append(info)
        self.mark(f"plan {info}")
        qcs = plan.info["qcs"]
        for k, (tgt, g) in enumerate(zip(plan.targets, plan.grips)):
            q_meas = np.asarray(self.real.data.qpos[:6], float)
            # Blocked (or a model mismatch): stop the plan where the arm is, as the expert's _emit does.
            if k and np.linalg.norm(self.flange(q_meas) - self.flange(qcs[k - 1])) > 0.05:
                self.mark("motion: arm far behind the plan, stopping")
                yield from self._step(np.clip(q_meas - self.real.target, -0.049, 0.049), g)
                return
            if plan.contact[k] and k and np.max(np.abs(q_meas - qcs[k - 1])) > self.mp.contact_lag:
                self.mark("contact stop")
                self._contact_stopped = True
                # Freeze where the servo command is (a jump back to the measured joints is turned into a kick by
                # the engine's velocity feed-forward), then relax to the measured joints over two steps.
                # Then hold ON the planned approach line (the measured joints are deflected sideways by the
                # contact) at the depth reached, backed off 1 mm, with the planned orientation. The line is the
                # last segment's: vertical for top-down grasps, tilted for a leaning one.
                qc = np.array(getattr(self.real, "q_cmd", qcs[k - 1]), float)
                yield from self._step(np.clip(qc - self.real.target, -0.049, 0.049), g)
                p_end, r_end = self.fk(plan.targets[-1])
                p_from = self.fk(segs[-2]["q_end"])[0] if len(segs) > 1 else self.fk(plan.targets[0])[0]
                u = p_end - p_from
                u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([0.0, 0.0, -1.0])
                p_meas = self.fk(np.asarray(self.real.data.qpos[:6], float))[0]
                depth = min(0.0, float((p_meas - p_end) @ u)) - 0.001  # <= 0: how far short of the planned end
                q_hold = self._ik_exact(p_end + u * depth, r_end, np.asarray(self.real.data.qpos[:6], float))
                if q_hold is None or not self.limits_ok(q_hold):
                    q_hold = np.asarray(self.real.data.qpos[:6], float)
                for f in (0.5, 1.0):
                    want = self.real.target + f * (q_hold - self.real.target)
                    yield from self._step(np.clip(want - self.real.target, -0.049, 0.049), g)
                return
            self.grip = float(g)
            yield from self._step(tgt - np.asarray(self.real.target, float), g)


# ------------------------------------------------------------------------------------------ lean expert
LEAN_DEFAULTS = {
    "preopen": True,  # open the fingers on the way to a part instead of standing still until they are open
    "settle_stall": True,  # a settle ends when the tracking error stops shrinking (the arm rests on a contact)
    "brisk_lift": False,  # the 4 cm gentle lift start only for thin parts (washers)
    # Merged moves (Sun 00:52 board): a vertical move the expert makes before a joint move is folded into that joint
    # move when the hand (and the part in it) stays MERGE_MARGIN off the table, the fixture and every other part all
    # along it; otherwise the expert's own two moves, unchanged.
    "lift_turn": False,  # the rest of a lift (above the gentle 4 cm) merges into the transfer that follows
    "merge_retreat": False,  # the rise after a release (above the first pre_place_offset) merges into the next move
    "merge_same": True,  # ... only when the expert, from the top of the vertical move, would choose the same goal
    # ExpertParams overrides. These two are the judged candidate (EXPERIMENTS M10, `lean46p5`: completions 105 = 105,
    # 0 stops, -41 steps at seed 7300): joint moves at 0.046 rad/step (the expert's 0.040; the clamp is 0.05) and the
    # 4 mm/step zone before a release 5 cm long instead of 7. NOT transit_z: 0.30 m drops parts in transit (M10 arm C),
    # 0.27 m and lower trip the 0.6 m/s tool-speed stop.
    "expert": {"joint_speed": 0.046, "pre_place_offset": 0.05},
}


_ANNOUNCED: set = set()


def _announce(line: str) -> None:
    """Once per process, in the policy log: which motion the expert runs with, so a submitted run can be checked
    from its log (the first Expert is built in the warm-up, before /readyz). No line = the plain expert:
    RC_MOTION is off and this module is never imported."""
    if line not in _ANNOUNCED:
        _ANNOUNCED.add(line)
        print(f"[sim2real] motion: {line}", flush=True)


def lean_banner(lean: dict, p) -> str:
    cuts = [text for text, on in (("fingers open on the way", lean["preopen"]),
                                  ("settle ends on a stalled lag", lean["settle_stall"]),
                                  ("brisk lift", lean["brisk_lift"]),
                                  ("lift merged into the transfer" + ("" if lean["merge_same"] else " (any pose)"),
                                   lean["lift_turn"]),
                                  ("retreat merged into the next move", lean["merge_retreat"])) if on]
    return (f"lean (joint_speed {p.joint_speed:g}, slow zone {p.pre_place_offset:g} m, transfer height "
            f"{p.transit_z:g} m; {', '.join(cuts) or 'no dead-time cuts'})")


def lean_params(src=None) -> dict:
    """LEAN_DEFAULTS, overridden by a dict or by RC_LEAN_PARAMS: a JSON object, or `key=value;key=value` (no commas:
    the judge's --env list splits on them); a key that is not a lean setting is an ExpertParams override."""
    p = {**LEAN_DEFAULTS, "expert": dict(LEAN_DEFAULTS["expert"])}
    if src is None:
        src = os.environ.get("RC_LEAN_PARAMS") or {}
    if isinstance(src, str):
        text = src.strip()
        src = json.loads(text) if text.startswith("{") else {
            k.strip(): json.loads(v) for k, v in (kv.split("=", 1) for kv in text.split(";") if "=" in kv)}
    for k, v in src.items():
        if k == "expert":
            p["expert"].update(v)
        elif k in LEAN_DEFAULTS:
            p[k] = bool(v)
        else:
            p["expert"][k] = v
    return p


class _Captured(Exception):
    """A dry run of an expert routine reached its first joint move (LeanExpert._first_move)."""

    def __init__(self, goal) -> None:
        super().__init__("captured")
        self.goal = np.asarray(goal, float).copy()


class LeanExpert(Expert):
    """Komiljon's `Expert` with its dead time removed and nothing else changed: every move, speed, grasp and
    placement is the expert's own (step budget of the shipped path, Sun 00:03: a pick stood still 4-13 steps
    opening the fingers before it moved, and a release onto the tray floor waited out the 25-step settle cap).
    policy.json `"motion": "lean"` (RC_MOTION=lean) selects it in the engine twin; add `"look": "auto"` (any RC_MOTION
    that is on switches the twin's looks to "all"). Its defaults also carry two expert parameters, see LEAN_DEFAULTS;
    RC_LEAN_PARAMS=joint_speed=0.04;pre_place_offset=0.07 gives the dead-time cuts alone."""

    def __init__(self, env, scene=None, trust_planned_grasp: bool = False, params=None, motion=None) -> None:
        self.lean = lean_params(motion)
        ep = _ex.ExpertParams.load(params)
        if self.lean["expert"]:
            ep = dataclasses.replace(ep)
            for k, v in self.lean["expert"].items():
                if not hasattr(ep, k):
                    raise KeyError(f"unknown expert parameter {k!r}")
                setattr(ep, k, tuple(v) if isinstance(v, list) else type(getattr(ep, k))(v))
        super().__init__(env, scene, trust_planned_grasp, ep)
        self._preopened = False
        self._dry = False  # a dry run (no actions): the first joint move raises _Captured
        self._dry_marks: list = []
        self._armed = False  # the next joint move is the merged one (checked): no deferred move is sent first
        self._in_place = False
        self.merges = {"lift": 0, "retreat": 0, "kept": 0}  # merged moves made, and deferred moves sent as they were
        _announce(lean_banner(self.lean, self.p))

    def settle(self, max_steps: int = 25) -> Iterator[dict]:
        """Hold still until the servo catches up, or until it has stopped catching up: a hand resting on a part
        or the tray floor keeps its lag for good, and waiting the cap out changes nothing but the step count."""
        if self._dry:
            return
        if not self._armed:
            yield from self._drain()
        if not self.lean["settle_stall"]:
            yield from super().settle(max_steps)
            return
        prev, flat = math.inf, 0
        for _ in range(max_steps):
            lag = float(np.max(np.abs(self.env.data.qpos[:6] - self.env.target)))
            if lag < self.p.settle_tol:
                return
            flat = flat + 1 if lag > prev - 1e-4 else 0
            if flat >= 2:  # two readings in a row without progress (the test approach() uses)
                return
            prev = lag
            yield from self._emit(np.zeros(6), self.grip)

    def gripper(self, value: float, steps: int | None = None) -> Iterator[dict]:
        """The expert's gripper command. An OPENING of an empty hand with the 4-step floor is what every pick
        starts with, right before it rises and travels to the part: command it and go, the fingers finish on the
        way (the close below checks that they did). A hand that is closed on something (a re-grip) waits as before."""
        if self.lean["preopen"] and steps == 4 and value != CLOSED and self.grip != CLOSED:
            self.grip = float(value)
            self._preopened = True
            return
        yield from self._drain()
        if value == CLOSED and self._preopened:
            self._preopened = False
            last = self.gripper_opening()
            for _ in range(10):  # normally not one step: the fingers had the whole approach
                if abs(last - self.grip) <= 0.08:
                    break
                yield from self._emit(np.zeros(6), self.grip)
                now = self.gripper_opening()
                if abs(now - last) < 0.004:
                    break
                last = now
        yield from super().gripper(value, steps)

    # ------------------------------------------------------------ merged moves
    MERGE_MARGIN = 0.012  # m: hand and held part to the table and every other part, all along a merged move
    FIXTURE_MARGIN = 0.005  # m: every robot geom and the held part to the fixture; the arm to the table and parts

    def _deferred(self):
        """The vertical move this expert (or the one before it, in the engine twin: one Expert per goal, same env)
        has not sent yet: (kind "lift" | "retreat", pos, rot, speed, q_known). None when there is none, or when it
        no longer starts where the hand is (a new episode on the same env, or something else moved the arm)."""
        pend = getattr(self.env, "_lean_pending", None)
        if pend is None:
            return None
        kind, pos, rot, speed, q_known, stamp = pend
        now = getattr(self.env, "step_count", None)
        p0, _ = self.fk(self.env.target)
        if (now is not None and stamp is not None and now < stamp) or np.linalg.norm(pos[:2] - p0[:2]) > 2e-3 \
                or pos[2] < p0[2] - 1e-4:
            self._set_deferred(None)
            return None
        return kind, pos, rot, speed, q_known

    def _set_deferred(self, value) -> None:
        try:
            self.env._lean_pending = None if value is None else (*value, getattr(self.env, "step_count", None))
        except Exception:  # an env that takes no attributes: nothing is ever deferred
            pass

    def _drain(self) -> Iterator[dict]:
        """Send the deferred vertical move now, exactly as the expert would have."""
        pend = self._deferred()
        if pend is None:
            return
        self._set_deferred(None)
        self.merges["kept"] += 1
        _kind, pos, rot, speed, q_known = pend
        if q_known is not None:
            yield from Expert._line_or(self, pos, rot, speed, q_known)
        else:
            yield from Expert.line(self, pos, rot, speed)

    def _flush(self) -> Iterator[dict]:
        """perception/engine_twin.py calls this before it reads where the arm is going (a look, a seat check)."""
        yield from self._drain()

    def mark(self, phase: str) -> None:
        if self._dry:
            self._dry_marks.append(phase)
            return
        super().mark(phase)

    def _first_move(self, routine) -> np.ndarray | None:
        """Run an expert routine without sending anything; the goal of its first joint move, or None when it
        would have done something else first (an action, a turn pose before the move, a transfer the expert
        itself found crossing the fixture)."""
        self._dry, self._dry_marks = True, []
        g = routine()
        try:
            next(g)
            return None  # it wanted to send an action before any joint move
        except StopIteration:
            return None
        except _Captured as cap:
            bad = [m for m in self._dry_marks if "turn the palm" in m or "crosses" in m or "line" in m]
            return None if bad else cap.goal
        except Exception:  # an IK failure etc.: let the real run meet it, the expert's way
            return None
        finally:
            self._dry = False
            g.close()

    def _clear_along(self, q0, q1, held=None) -> bool:
        """The straight joint path q0 -> q1: inside the limits, off the fixture by the expert's own test (with the part
        in the hand), and by distance: EVERY robot geom (the expert's test leaves out the wrist camera and its mount
        plate) and the held part FIXTURE_MARGIN off the fixture; the gripper and held part MERGE_MARGIN off the table
        and every other part; the rest of the arm FIXTURE_MARGIN off them. Pairs already that close where the path
        starts (the base on the table) are not counted."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(3, int(float(np.max(np.abs(q1 - q0))) / 0.04) + 2)
        m, d = self.m, self.d
        held_body = held[0] if held is not None else None
        if not hasattr(self, "_robot_all"):
            self._held_geoms()  # self._grip_g, self._parts_g
            coll = lambda i: bool(m.geom_contype[i] or m.geom_conaffinity[i])  # noqa: E731
            base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            root = m.body_rootid[base]
            self._robot_all = np.array([i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]] == root and coll(i)], int)
            self._fixture_g = np.array([i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("fixture") and coll(i)], int)
            self._table_g = np.array([i for i in range(m.ngeom) if "table" in (m.geom(i).name or "").lower() and coll(i)], int)
            if os.environ.get("RC_LEAN_DEBUG"):
                print(f"[lean] merge check: {len(self._robot_all)} robot geoms ({len(self._grip_g)} gripper) vs "
                      f"{len(self._fixture_g)} fixture, {len(self._table_g)} table, {len(self._parts_g)} part geoms",
                      file=sys.stderr, flush=True)
        held_g = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] == held_body], int) if held_body is not None \
            else np.zeros(0, int)
        grip = np.array(sorted(set(self._grip_g)), int)
        hand = np.concatenate([grip, held_g])
        arm = np.array([g for g in self._robot_all if g not in set(grip)], int)
        others = np.array([g for g in sorted(set(self._parts_g)) if held_body is None or m.geom_bodyid[g] != held_body], int)
        free = np.concatenate([self._table_g, others])
        groups = [(np.concatenate([self._robot_all, held_g]), self._fixture_g, self.FIXTURE_MARGIN),
                  (hand, free, self.MERGE_MARGIN), (arm, free, self.FIXTURE_MARGIN)]
        ft = np.zeros(6)

        def near(a, b, margin):
            """(i, j) index pairs of a x b closer than margin at the current self.d."""
            if not len(a) or not len(b):
                return set()
            gap = (np.linalg.norm(d.geom_xpos[a][:, None, :] - d.geom_xpos[b][None, :, :], axis=2)
                   - m.geom_rbound[a][:, None] - m.geom_rbound[b][None, :])
            return {(int(a[ia]), int(b[ib])) for ia, ib in zip(*np.nonzero(gap < margin))
                    if mujoco.mj_geomDistance(m, d, int(a[ia]), int(b[ib]), margin, ft) < margin}

        self._fixture_free(q0, held=held)  # self.d at the start: what is already that close does not count
        start = set().union(*(near(a, b, mg) for a, b, mg in groups))
        for f in np.linspace(0.0, 1.0, n)[1:]:
            q = q0 + (q1 - q0) * f
            if not self.limits_ok(q) or not self._fixture_free(q, held=held):
                return False  # _fixture_free leaves self.d at q, the held part moved with the hand
            for a, b, mg in groups:
                if near(a, b, mg) - start:
                    return False
        return True

    def _merge_into(self, routine, held) -> Iterator[dict]:
        """`routine` (an expert routine whose first motion is a joint move) with the deferred vertical move folded
        into that joint move when it is clear, else the deferred move first and the routine the expert's way."""
        pend = self._deferred()
        goal = self._first_move(routine) if pend is not None else None
        same = True
        if goal is not None and self.lean["merge_same"]:
            # The routine as the expert would run it from the top of the deferred move must choose the same joint
            # goal: then everything after the merged move (descent, release) is the expert's own, tested path. A
            # different choice (its ranking starts from where the hand is) once put the wrist camera on the fixture.
            q_top = self.ik(pend[1], pend[2], np.asarray(self.env.target, float))
            same = False
            if q_top is not None:
                saved = self.env.target
                try:
                    self.env.target = np.asarray(q_top, float)
                    goal_top = self._first_move(routine)
                finally:
                    self.env.target = saved
                same = goal_top is not None and bool(np.allclose(goal_top, goal, atol=2e-3))
        ok = goal is not None and same and self._clear_along(self.env.target, goal, held=held)
        if os.environ.get("RC_LEAN_DEBUG") and pend is not None:
            span = None if goal is None else float(np.max(np.abs(goal - np.asarray(self.env.target, float))))
            print(f"[lean] {pend[0]} merge: {'MERGED' if ok else 'kept'} (goal {'none' if goal is None else 'found'}, same {same}, "
                  f"joint span {span if span is None else round(span, 2)} rad, held {held is not None})",
                  file=sys.stderr, flush=True)
        if ok:
            self._set_deferred(None)
            self.merges[pend[0]] += 1
            self._armed, self._armed_goal, self._armed_pend, self._armed_held = True, goal, pend, held
            try:
                yield from routine()
            finally:
                self._armed = False
            return
        yield from self._drain()
        yield from routine()

    def move_q(self, goal, speed: float | None = None) -> Iterator[dict]:
        if self._dry:
            raise _Captured(goal)
        if self._armed:
            self._armed = False
            if not np.allclose(np.asarray(goal, float), self._armed_goal, atol=1e-6) and \
                    not self._clear_along(self.env.target, goal, held=self._armed_held):
                # the real run chose another pose than the dry run (it should not): the deferred move first
                _kind, pos, rot, spd, q_known = self._armed_pend
                self.merges["kept"] += 1
                if q_known is not None:
                    yield from Expert._line_or(self, pos, rot, spd, q_known)
                else:
                    yield from Expert.line(self, pos, rot, spd)
                if not self.path_clear(self.env.target, goal):
                    raise RuntimeError("merged move: no clear way to the transfer pose")
        else:
            yield from self._drain()
        yield from super().move_q(goal, speed)

    def move(self, pos, rot, speed: float | None = None) -> Iterator[dict]:
        if self._dry or self._deferred() is None:
            yield from super().move(pos, rot, speed)
            return
        yield from self._merge_into(lambda: Expert.move(self, pos, rot, speed), self._carried())

    def place_poses(self, name, positions, targets_r, release_dz=0.004, open_width=0.05) -> Iterator[dict]:
        def routine():
            self._in_place = True
            try:
                yield from Expert.place_poses(self, name, positions, targets_r, release_dz, open_width)
            finally:
                self._in_place = False
        if self._dry or self._deferred() is None:
            yield from routine()
            return
        yield from self._merge_into(routine, self._carried())

    def _line_or(self, pos, rot, speed_m, q_known) -> Iterator[dict]:
        if (self.lean["merge_retreat"] and self._in_place and not self._dry
                and self.grip > 0.05 and abs(speed_m - self.p.retreat_speed) < 1e-9):  # (the expert keeps self.held set)
            # place_poses' last move: up from pre_place_offset over the released part to the transfer height
            yield from self._drain()
            self._set_deferred(("retreat", np.asarray(pos, float).copy(), np.asarray(rot, float).copy(), speed_m,
                               np.asarray(q_known, float).copy()))
            return
        yield from self._drain()
        yield from super()._line_or(pos, rot, speed_m, q_known)

    def line(self, pos, rot, speed_m: float = 0.006, stop_on_contact: bool = False) -> Iterator[dict]:
        pend = self._deferred()
        if pend is not None and not self._dry and not stop_on_contact:
            p0, r0 = self.fk(self.env.target)
            pos_a = np.asarray(pos, float)
            if (np.linalg.norm(pos_a[:2] - p0[:2]) < 1e-3 and pos_a[2] >= p0[2] - 1e-4
                    and np.abs(np.asarray(rot, float) - r0).max() < 1e-3):
                # a straight rise where the hand is (the engine twin's "up to the transfer height" before a look,
                # rise() before a pick): it goes where the deferred move goes; keep the higher of the two
                kind, ppos, prot, pspeed, pq = pend
                if pos_a[2] > ppos[2] + 1e-4:
                    self._set_deferred((kind, np.array([p0[0], p0[1], pos_a[2]]), r0.copy(), pspeed, None))
                return
        if not self._dry:
            yield from self._drain()
        yield from super().line(pos, rot, speed_m, stop_on_contact)

    def approach(self, pos, rot, contact_stop: bool = True, slow_zone: float | None = None) -> Iterator[dict]:
        yield from self._drain()
        yield from super().approach(pos, rot, contact_stop, slow_zone)

    def lift(self, xy: np.ndarray, rot: np.ndarray) -> Iterator[dict]:
        if self.lean["lift_turn"] and not self._dry:
            yield from self._drain()
            p0, _ = self.fk(self.env.target)
            yield from Expert.line(self, np.array([xy[0], xy[1], p0[2] + self.p.gentle_lift]), rot, self.p.near_speed)
            top = np.array([xy[0], xy[1], self.reachable_z(xy, rot) or p0[2] + 0.04])
            self._set_deferred(("lift", top, np.asarray(rot, float).copy(), self.p.lift_speed, None))
            return
        yield from self._lift_plain(xy, rot)

    def _lift_plain(self, xy: np.ndarray, rot: np.ndarray) -> Iterator[dict]:
        thin = True  # the expert's gentle 4 cm start unless we know the part is not a washer
        if self.lean["brisk_lift"] and self.held:
            try:
                thin = self.scene.part_spec(self.held[0]).shape == "washer"
            except Exception:
                thin = True
        if thin:
            yield from super().lift(xy, rot)
            return
        p0, _ = self.fk(self.env.target)
        yield from self.line(np.array([xy[0], xy[1], p0[2] + 0.01]), rot, self.p.near_speed)  # off the table first
        yield from self.line(np.array([xy[0], xy[1], self.reachable_z(xy, rot) or p0[2] + 0.04]), rot, self.p.lift_speed)


if os.environ.get("RC_MOTION", "").strip().lower() == "lean":
    # perception/engine_twin.py and perception/twin.py import the name FastExpert for any RC_MOTION that is on.
    FastExpert = LeanExpert  # noqa: F811
