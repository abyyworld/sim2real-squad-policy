"""Scripted expert with privileged state for the organisers' MuJoCo engine (task 03).

It imports `rc_engine` in-process, reads the true part and seat poses, and drives the arm
with joint-space moves solved by damped-least-squares IK on the simulator's own model.
It is a data generator for training (tasks 05 and 09), never a submission: the judged
policy only sees cameras.

Usage (from the repo root):

    bash data/run_expert.sh bolt_to_tray 0 19

Interface for tasks 05 and 09:

    exp = Expert(env)          # env: rc_engine TabletopEnv, already reset(seed)
    for action in exp.actions():  # dicts {"values": [6 floats], "gripper": float}
        result = env.step(JointDelta(tuple(action["values"]), action["gripper"]))
        exp.log[-1]            # privileged poses recorded before that action
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Iterator

import mujoco
import numpy as np

try:  # as package data.expert (the judged image) or with data/ on sys.path (scripts here)
    from . import reach as reachmod
    from . import staging as stagingmod
except ImportError:
    import reach as reachmod
    import staging as stagingmod

STEP_MAX = 0.04  # rad per 50 ms step, under the 0.05 clamp
FAST = 0.04
SLOW = 0.015  # for descents and placing
LIFT = 0.015  # m/step lifting a held part (0.3 m/s)
RETREAT = 0.022  # m/step for free-space vertical moves (0.44 m/s)
PAD_DEPTH = 0.062  # palm site to the middle of the finger pads, along the approach axis
def part_width(part) -> float:
    """Gripping width of a nut or washer lying flat (across flats, or a washer's outer diameter)."""
    return max(part.across_flats, getattr(part, "diameter", 0.0), getattr(part, "outer_diameter", 0.0))


def pad_depth(width: float) -> float:
    """Palm site to the gripping point along the approach axis once the fingers close on a part `width`
    across: the 2F-140's fingertips swing ~2.4 cm deeper from fully open (0.134 m) to closed. Fitted from
    the finger-pad body offsets; with it, closing no longer drives the pads into the table."""
    return 0.0485 + 0.0235 * (1.0 - float(np.clip(width / 0.134, 0.0, 1.0)))


def grasp_palm_z(point_z: float, width: float, floor_pad_z: float = 0.008, raise_: float | None = None) -> float:
    """Palm height for a top-down grasp closing on a part `width` across with its grip point at `point_z`.
    A thin washer flat on the table is gripped with the palm as for a closed hand (tested 20/20 in the tray)."""
    if point_z <= 0.006:
        width = 0.0
    return max(point_z + (GRASP_RAISE if raise_ is None else raise_), floor_pad_z) + pad_depth(width)


GRASP_RAISE = 0.006  # grasp this much above the part centre: margin for an uncalibrated real TCP
GRIP_STEPS = 14  # steps for the gripper to close or open
SAFE_Z = 0.34  # transfer height for the palm site (world z): fixture top is 0.115, a held part hangs ~0.17 below
CONTACT_LAG = 0.012  # rad: tracking error on a slow descent that means the hand is pressing on something
SETTLE_TOL = 0.008  # rad: joint tracking error that counts as arrived
APPROACH_DZ = 0.08  # m: hover above a grasp before the slow descent (sweep, task 20)
DROP_DZ = 0.02  # m: tray release above the part's resting height (sweep, task 20)
OPEN, CLOSED = 1.0, 0.0

# The UR12e safety configuration the engine enforces (contestants/SAFETY.md): any violation is a protective stop
# that ends the repetition. Copied here (rc_engine is not in the judged image), with margins.
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
              "tool0")
BOX_MARGIN = 0.02  # m inside every plane
SAFETY_PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))  # base frame
J1_RANGE = (math.radians(-258.0 + 3.0), math.radians(-78.0 - 3.0))
J3_RANGE = (math.radians(-160.0 + 3.0), math.radians(-30.0 - 3.0))
WASHER_SWEEP = 0.0  # m, see _finish_grasp: was 18.5 mm while the pads pressed the table (swept the washer up); since
#   the pads stop 1.5 mm over the table (40b8457) the washer stays where it lay: believed vs true height -18.3 -> +0.2 mm
FLANGE_STEP = 0.022  # m per 50 ms step = 0.44 m/s, under the 0.6 m/s stop with room for servo overshoot


# A flat nut gripped top-down with its flats `d` deg off the pads stays there (pad friction holds a corner grip; it
# turns < 5 deg) and the fingers stop wider: measured opening (proprio.gripper) vs |d| per across-flats size, engine
# 2F-140, 180 grips on Modal (Sat 19:20, expert-owner). Used to find the real yaw when the estimate has none.
NUT_GRIP_OPENING = {
    0.036: ((0.0, 5.0, 6.3, 8.6, 11.1, 12.7, 14.4, 20.8, 25.2, 30.0),
            (0.2880, 0.2890, 0.2905, 0.2934, 0.2979, 0.2996, 0.3023, 0.3094, 0.3113, 0.3118)),
    0.046: ((0.0, 3.4, 6.5, 8.5, 11.6, 14.7, 20.1, 23.4, 27.0, 30.0),
            (0.3579, 0.3637, 0.3712, 0.3763, 0.3820, 0.3867, 0.3943, 0.3971, 0.3989, 0.3997)),
    0.055: ((0.0, 3.2, 5.1, 8.6, 12.9, 15.2, 20.4, 23.0, 27.2, 30.0),
            (0.4186, 0.4261, 0.4335, 0.4436, 0.4537, 0.4585, 0.4663, 0.4690, 0.4718, 0.4732)),
}
NUT_ALIGN_DEG = 6.0  # regrasp a nut whose flats read further than this off the pads


def nut_offset_deg(across_flats: float, opening: float) -> float | None:
    """|flats - pads| in deg from the measured opening, or None (no table for this size, or the reading is not a
    flat nut of this size between the pads)."""
    tab = next((v for k, v in NUT_GRIP_OPENING.items() if abs(k - across_flats) < 0.001), None)
    if tab is None or not tab[1][0] - 0.006 <= opening <= tab[1][-1] + 0.006:
        return None
    return float(np.interp(opening, tab[1], tab[0]))


def _top_down(yaw: float) -> np.ndarray:
    """Palm rotation with the approach axis (+z) pointing down and finger opening (+y) at `yaw`."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y, z), y, z])


def _ramp(distance: float, speed: float, ramp: int = 4) -> list[float]:
    """Fractions 0..1 of a move covering `distance` at up to `speed` per step, with `ramp` steps of
    linear speed-up and slow-down (a trapezoid) instead of jumping to full speed."""
    n = max(1, int(math.ceil(distance / speed)))
    r = min(ramp, n // 2)
    total = n + r
    w = np.array([min(1.0, (k + 1) / (r + 1), (total - k) / (r + 1)) for k in range(total)])
    return list(np.cumsum(w) / w.sum())


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi




@dataclass
class ExpertParams:
    """Every tunable number of the expert, for the task-20 sweep. Defaults reproduce the module constants.
    Override with a dict, a JSON file path, or the RC_EXPERT_PARAMS env var (JSON text or a path)."""

    joint_speed: float = FAST  # rad/step, joint-space moves
    slow_joint_speed: float = SLOW  # rad/step, joint moves that replace a blocked descent
    lift_speed: float = LIFT  # m/step lifting a held part
    retreat_speed: float = RETREAT  # m/step free-space vertical moves
    approach_speed: float = 0.015  # m/step down to the slow zone above a grasp / placement
    near_speed: float = 0.006  # m/step inside the slow zone, and for the gentle lift start
    approach_slow_zone: float = 0.03  # m above the target where the slow descent starts
    gentle_lift: float = 0.04  # m lifted at near_speed before speeding up
    transit_z: float = SAFE_Z  # m, palm height for transfers (capped by reach)
    flange_step: float = FLANGE_STEP  # m per 50 ms step (0.44 m/s; stop at 0.6 m/s)
    settle_tol: float = SETTLE_TOL  # rad tracking error that counts as arrived
    contact_lag: float = 0.02  # rad lag that stops a slow descent (servo lag alone reaches 0.013 near the table)
    grasp_raise: float = GRASP_RAISE  # m above the part centre for grasps
    grip_steps: int = GRIP_STEPS  # gripper wait floor (gated on measured opening)
    washer_sweep: float = WASHER_SWEEP  # m, trust mode in-hand offset of a flat washer
    box_margin: float = BOX_MARGIN  # m inside the safety planes
    pre_place_offset: float = 0.07  # m above a placement where the slow descent starts
    release_tray: float = DROP_DZ  # m above the resting height when dropping into the tray
    approach_dz: float = APPROACH_DZ  # m above a grasp where the descent starts
    release_pocket: float = 0.004  # m between a nut's bottom and the pocket's top face at release
    release_hole: tuple = (0.006, 0.014, 0.022, 0.03, 0.04)  # m above seated, lowest clear one wins
    # "low": the release_hole heights. "entry": let go with the tip 4 mm into the bore's chamfer and let gravity and
    # the 45 deg cone guide it in (a bolt held at its head can't move sideways: it jams on the chamfer and pivots in
    # the fingers). "auto": the low releases under 2 cm when one is clear, else the entry release. "size": entry for
    # bolts 60 mm long or more (they jam), auto for shorter ones (a low release seats them more precisely).
    hole_release: str = "size"
    release_standing: tuple = (0.004, 0.01, 0.018, 0.026, 0.034)  # m, standing bolt in the tray
    table_clear: float = 0.0015  # m: grasp descents stop with the open pads this far above the table (< 0: off)

    @classmethod
    def load(cls, src=None) -> "ExpertParams":
        if isinstance(src, ExpertParams):
            return src
        if src is None:
            src = os.environ.get("RC_EXPERT_PARAMS") or None
        if isinstance(src, str):
            src = json.loads(open(src).read() if os.path.exists(src) else src)
        p = cls()
        for k, v in (src or {}).items():
            if not hasattr(p, k):
                raise KeyError(f"unknown expert parameter {k!r}")
            setattr(p, k, tuple(v) if isinstance(v, list) else type(getattr(p, k))(v))
        return p


class Expert:
    def __init__(self, env, scene=None, trust_planned_grasp: bool = False, params=None) -> None:
        """`env` gives the arm (model, target, joint state); `scene` the parts and seats (default: the
        engine's true state). Task 09's estimate plugs in as `scene`. With `trust_planned_grasp`, placing
        assumes the part sits in the hand where the grasp was planned (the estimate path, where the part
        cannot be re-measured while held); without it, the held part's pose is re-read after the grasp."""
        try:  # as package data.expert (the judged image) or with data/ on sys.path (scripts here)
            from .scene import PrivilegedScene
        except ImportError:
            from scene import PrivilegedScene

        self.env = env
        self.scene = scene if scene is not None else PrivilegedScene(env)
        self.trust_planned_grasp = trust_planned_grasp
        self.p = ExpertParams.load(params)  # tunables (task 20 sweep): defaults = the constants above
        self.held: tuple[str, np.ndarray, np.ndarray] | None = None  # part, rotation and offset in the palm frame
        self.m = env.model
        self.d = mujoco.MjData(self.m)
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._box = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, b) for b in BOX_BODIES])
        self._base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._tool0 = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "tool0")
        self._q_start = np.array(env.target, dtype=float).copy()  # an extra IK seed (see _seeds)
        self.lo = env.ctrl_range[:6, 0].copy()
        self.hi = env.ctrl_range[:6, 1].copy()
        self.grip = OPEN
        self.log: list[dict] = []
        self.events: list[tuple[int, str]] = []  # (step index, phase) for debugging and data labels

    def _sync_scene(self, d) -> None:
        """Copy the env's state into our own MjData before a collision check: joints and parts, and the mocap
        bodies. The engine places the fixture by mocap (its per-episode pose, +-4 cm / +-15 deg); without this every
        fixture check ran against the nominal fixture (a transfer chord swept the gripper through the real one)."""
        src = self.env.data
        d.qpos[:] = src.qpos
        if self.m.nmocap and getattr(src, "mocap_pos", None) is not None and len(src.mocap_pos) == self.m.nmocap:
            d.mocap_pos[:] = src.mocap_pos
            d.mocap_quat[:] = src.mocap_quat

    def mark(self, phase: str) -> None:
        self.events.append((len(self.log), phase))

    # ------------------------------------------------------------ kinematics

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)  # mj_jacSite reads cdof, which this fills
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def limits_ok(self, q: np.ndarray) -> bool:
        """q keeps J1 and J3 in range and every UR joint origin inside the safety box (with margins)."""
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

    def ik(self, pos: np.ndarray, rot: np.ndarray, q0: np.ndarray, iters: int = 200) -> np.ndarray | None:
        q = np.array(q0, dtype=float)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, r = self.fk(q)
            e_pos = pos - p
            e_rot = 0.5 * sum(np.cross(r[:, i], rot[:, i]) for i in range(3))
            err = np.concatenate([e_pos, e_rot])
            if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 5e-3:
                return q if self.limits_ok(q) else None
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            j = np.vstack([jp[:, :6], jr[:, :6]])
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return None

    # ------------------------------------------------------------ primitives

    def _emit(self, delta: np.ndarray, grip: float) -> Iterator[dict]:
        """One commanded step, split into several when it would move the flange faster than self.p.flange_step."""
        delta = np.asarray(delta, dtype=float)
        # If the arm has fallen far behind its target (blocked, or a dropped load), pull the target back to
        # where the arm is first: otherwise the servo snaps to catch up, faster than the 0.6 m/s stop allows.
        # If the arm has fallen behind its target, hold (zero steps) until it catches up; only if it stays stuck
        # (blocked by contact) pull the target back to it. Moving on while it lags makes the servo sprint to catch
        # up, past the 0.6 m/s stop.
        q_act = self.env.data.qpos[:6]
        if np.linalg.norm(self.flange(self.env.target) - self.flange(q_act)) > 2 * self.p.flange_step:
            self.log.append(self.snapshot())
            yield {"values": [float(v) for v in np.clip(q_act - self.env.target, -0.05, 0.05)], "gripper": float(grip)}
        n = 1
        if np.any(delta):
            q0 = self.env.target
            n = max(1, int(math.ceil(np.linalg.norm(self.flange(q0 + delta) - self.flange(q0)) / self.p.flange_step)))
        for _ in range(n):
            self.log.append(self.snapshot())
            yield {"values": [float(v) for v in delta / n], "gripper": float(grip)}

    def move(self, pos: np.ndarray, rot: np.ndarray, speed: float | None = None) -> Iterator[dict]:
        """Joint-space move of the palm site to (pos, rot), all joints arriving together."""
        start = self.env.target.copy()
        goal = self.ik(pos, rot, start)
        for seed in self._seeds()[1:]:
            if goal is not None:
                break
            goal = self.ik(pos, rot, seed)
        if goal is None:
            raise RuntimeError(f"IK failed for {np.round(pos, 3)}")
        if not self.path_clear(start, goal):
            # The joint-space chord sweeps the hand or arm through the fixture (a branch change after a sideways
            # hole placement swung the gripper into it at 390 N, then a 0.603 m/s stop): turn the palm first,
            # where the hand is and as high as it reaches, then travel.
            palm, _ = self.fk(start)
            for z in sorted({float(palm[2]), float(self.reachable_z(palm, rot) or palm[2])}, reverse=True):
                for seed in self._seeds():
                    mid = self.ik(np.array([palm[0], palm[1], z]), rot, seed)
                    if mid is None or not self.path_clear(start, mid):
                        continue
                    end = self.ik(pos, rot, mid)
                    if end is not None and self.path_clear(mid, end):
                        self.mark("move: turn the palm first (the direct chord hits the fixture)")
                        yield from self.move_q(mid, speed)
                        yield from self.move_q(end, speed)
                        return
        yield from self.move_q(goal, speed)

    def path_clear(self, q0: np.ndarray, q1: np.ndarray, n: int = 24) -> bool:
        """The straight joint-space path q0 -> q1 keeps the arm and gripper off the fixture and every joint inside
        the safety box (planes, J1/J3) all the way, not only at its ends: a stand-up transfer that was legal at both
        ends crossed the front plane on the way (plane:front stop, random set r1_001 / r1_015 eval 601). Parts and
        table are not checked: free-space transfers only."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        held = self._carried()
        steps = max(2, min(n, int(np.max(np.abs(q1 - q0)) / 0.05) + 2))
        for f in np.linspace(0.0, 1.0, steps)[1:]:
            q = q0 + (q1 - q0) * f
            if not self.limits_ok(q) or not self._fixture_free(q, held=held):
                return False
        return True

    def _carried(self):
        """(body, qpos address, rotation, offset in the palm frame) of the part in the closed hand, when the model
        has it as a body (engine, engine twin; not the arm-only twin), else None."""
        if self.held is None or self.grip > 0.05:
            return None
        name = self.held[0]
        body, adr = getattr(self.env, "part_body", {}).get(name), getattr(self.env, "part_qpos", {}).get(name)
        if body is None or adr is None:
            return None
        r_rel, p_rel = self._held_rel(name)
        return int(body), int(adr), np.asarray(r_rel, float), np.asarray(p_rel, float)

    def _fixture_free(self, q: np.ndarray, margin: float = 0.003, held=None) -> bool:
        """At joints q: arm and gripper, and with `held` (from _carried) the part in the hand moved with it, all
        off the fixture. A long bolt swung into the fixture on a transfer pivots in the fingers (M30x100, 0.7 rad)."""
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
        if not hasattr(self, "_upper_arm"):  # links the hand can fold back onto (not the wrists next to it)
            names = ("shoulder_collision", "upper_arm_joint_collision", "upper_arm_collision", "forearm_collision")
            self._upper_arm = {mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names} - {-1}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if c.dist >= margin:
                continue
            h1 = held is not None and self.m.geom_bodyid[g1] == held[0]
            h2 = held is not None and self.m.geom_bodyid[g2] == held[0]
            if ((g1 in self._grip_g or h1) and g2 in self._upper_arm) or ((g2 in self._grip_g or h2) and g1 in self._upper_arm):
                return False  # the hand or the part in it against the robot's own arm (200-355 N, then a speed stop)
            if h1 != h2:
                other = g2 if h1 else g1
                if (self.m.geom(other).name or "").startswith("fixture"):
                    return False
                continue
            if (g1 in robot) == (g2 in robot):
                continue
            other = g2 if g1 in robot else g1
            if (self.m.geom(other).name or "").startswith("fixture"):
                return False
        return True

    def grip_low_z(self, q: np.ndarray) -> float | None:
        """Lowest world z of the gripper's collision geoms at arm joints q, fingers as they are now (box corners;
        other shapes by their bounding sphere). None if the model has no gripper geoms."""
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
                low = min(low, float(np.min(c[2] + (signs * self.m.geom_size[g]) @ r[2])))
            else:
                low = min(low, float(c[2] - self.m.geom_rbound[g]))
        return low

    def _clear_table(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """`pos` raised until the open pads at the end of the descent are table_clear above the table (z = 0).
        Pressing the pads on the table gave 150-330 N of TCP force (a real-arm stop at 150 N): the servo is
        stiff enough that the joint-lag contact stop never fires first."""
        if self.p.table_clear < 0 or getattr(self, "_table_press_ok", False):
            return pos
        q = self.ik(pos, rot, self.env.target)
        low = None if q is None else self.grip_low_z(q)
        if low is None or low >= self.p.table_clear:
            return pos
        self.mark(f"descent raised {1000 * (self.p.table_clear - low):.1f} mm: pads off the table")
        return pos + np.array([0.0, 0.0, self.p.table_clear - low])

    def approach(self, pos: np.ndarray, rot: np.ndarray, contact_stop: bool = True,
                 slow_zone: float | None = None) -> Iterator[dict]:
        """Come down fast to `slow_zone` (default approach_slow_zone, 3 cm) above `pos`, then slowly the rest of the
        way (stopping on contact unless the pads must reach the table anyway, as for a thin washer), never with the
        pads on the table."""
        if getattr(self, "_table_press_ok", False):  # bolt_standing_in_tray: the descent as it was (pads on the table)
            p0, _ = self.fk(self.env.target)
            mid = pos + (p0 - pos) * min(1.0, self.p.approach_slow_zone / max(1e-6, float(np.linalg.norm(p0 - pos))))
            yield from self.line(mid, rot, self.p.approach_speed)
            lag, self.p.contact_lag = self.p.contact_lag, CONTACT_LAG
            try:
                yield from self.line(pos, rot, self.p.near_speed, stop_on_contact=contact_stop)
            finally:
                self.p.contact_lag = lag
            return
        pos = self._clear_table(np.asarray(pos, float), rot)
        zone = self.p.approach_slow_zone if slow_zone is None else slow_zone
        p0, _ = self.fk(self.env.target)
        mid = pos + (p0 - pos) * min(1.0, zone / max(1e-6, float(np.linalg.norm(p0 - pos))))
        yield from self.line(mid, rot, self.p.approach_speed)
        if contact_stop:
            # The servo still lags the fast segment, and that lag alone would read as a contact at once: wait while
            # it shrinks. A lag that stops shrinking above contact_lag is a contact: stop there, don't press on.
            # Bounded by the lag itself, not a step count: in the twin path (measured joints one step old) it reads
            # 30-39 mrad here (task 28), as much as a real contact, and needs several steps to come down.
            prev, flat = math.inf, 0
            for _ in range(25):
                lag = float(np.max(np.abs(self.env.data.qpos[:6] - self.env.target)))
                if lag < 0.6 * self.p.contact_lag:  # far enough under the contact threshold to start
                    break
                flat = flat + 1 if lag > prev - 1e-4 else 0
                if flat >= 2:  # stopped shrinking (two readings in a row)
                    if lag > self.p.contact_lag:
                        self.mark("contact stop")
                        yield from self._emit(self.env.data.qpos[:6] - self.env.target, self.grip)
                        return
                    break
                prev = lag
                yield from self._emit(np.zeros(6), self.grip)
        yield from self.line(pos, rot, self.p.near_speed, stop_on_contact=contact_stop)

    def lift(self, xy: np.ndarray, rot: np.ndarray) -> Iterator[dict]:
        """Lift a just-grasped part: the first 4 cm gently (a thin washer slips otherwise), then briskly."""
        p0, _ = self.fk(self.env.target)
        yield from self.line(np.array([xy[0], xy[1], p0[2] + self.p.gentle_lift]), rot, self.p.near_speed)
        yield from self.line(np.array([xy[0], xy[1], self.reachable_z(xy, rot) or p0[2] + 0.04]), rot, self.p.lift_speed)

    def move_q(self, goal: np.ndarray, speed: float | None = None) -> Iterator[dict]:
        """Joint-space move to a given joint configuration, all joints arriving together."""
        speed = self.p.joint_speed if speed is None else speed
        start = self.env.target.copy()
        span = np.asarray(goal) - start
        for f in _ramp(float(np.max(np.abs(span))), speed):
            yield from self._emit(start + span * f - self.env.target, self.grip)

    def line(self, pos: np.ndarray, rot: np.ndarray, speed_m: float = 0.006,
             stop_on_contact: bool = False) -> Iterator[dict]:
        """Straight-line Cartesian move (for descents and lifts), IK per waypoint, eased in and out.
        `stop_on_contact`: end early when the arm lags its target (it is pressing on something)."""
        p0, _ = self.fk(self.env.target)
        for f in _ramp(float(np.linalg.norm(pos - p0)), speed_m):
            way = p0 + (pos - p0) * f
            q = self.ik(way, rot, self.env.target)
            if q is None:
                # The straight line crosses a reach or safety limit: go to its end in joint space instead.
                for seed in [self.env.target, *self._seeds()[1:]]:
                    q_end = self.ik(pos, rot, seed)
                    if q_end is not None:
                        self.mark(f"line -> joint move at {np.round(way, 3).tolist()}")
                        yield from self.move_q(q_end, self.p.slow_joint_speed if stop_on_contact else self.p.joint_speed)
                        return
                raise RuntimeError(f"IK failed on line at {np.round(way, 3)}")
            # Arrive at every waypoint (split, never clip): a clipped step leaves the target behind the line,
            # and chasing the next waypoint from there cuts a joint-space chord that sags below it.
            step = q - self.env.target
            k = max(1, int(math.ceil(float(np.max(np.abs(step))) / STEP_MAX)))
            for _ in range(k):
                yield from self._emit(step / k, self.grip)
            if stop_on_contact and np.max(np.abs(self.env.data.qpos[:6] - self.env.target)) > self.p.contact_lag:
                self.mark("contact stop")
                if os.environ.get("RC_CONTACT_DEBUG") == "1":  # task 28: where and why a slow descent ended
                    lag = self.env.data.qpos[:6] - self.env.target
                    print(f"[expert] contact stop at action {len(self.log)}: lag {np.round(lag, 4).tolist()}, "
                          f"palm z target {self.fk(self.env.target)[0][2]:.4f} / measured "
                          f"{self.fk(self.env.data.qpos[:6])[0][2]:.4f} / goal {pos[2]:.4f}, f {f:.2f}",
                          file=sys.stderr, flush=True)
                yield from self._emit(self.env.data.qpos[:6] - self.env.target, self.grip)  # back off to where it is
                return

    def settle(self, max_steps: int = 25) -> Iterator[dict]:
        """Hold still until the servo catches up with the commanded target."""
        for _ in range(max_steps):
            if np.max(np.abs(self.env.data.qpos[:6] - self.env.target)) < self.p.settle_tol:
                return
            yield from self._emit(np.zeros(6), self.grip)

    def rest(self, name: str, max_steps: int = 40) -> Iterator[dict]:
        """Hold still until a released part stops moving."""
        last = self.scene.part_pose(name)[0].copy()
        for _ in range(max_steps):
            yield from self._emit(np.zeros(6), self.grip)
            now = self.scene.part_pose(name)[0]
            if np.linalg.norm(now - last) < 2e-4:
                return
            last = now.copy()

    def gripper_opening(self) -> float:
        """Measured opening, 0 closed .. 1 open: the policy's `proprio.gripper`, or the engine's joint."""
        fn = getattr(self.env, "gripper_opening", None)
        if callable(fn):
            return float(fn())
        e = self.env
        q = float(e.data.qpos[e.grip_qadr])
        return float(np.clip((q - e.grip_closed_q) / (e.grip_open_q - e.grip_closed_q), 0.0, 1.0))

    def gripper(self, value: float, steps: int | None = None) -> Iterator[dict]:
        """Command the gripper and wait until the measured opening stops changing (closed on the part,
        or reached the target), with `steps` as a floor of 4 and a cap of steps + 8."""
        yield from self.settle()
        steps = self.p.grip_steps if steps is None else steps
        self.grip = value
        last, still = self.gripper_opening(), 0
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
        return {"q_target": env.target.tolist(),
                "parts": {n: [self.scene.part_pose(n)[0].tolist(), self.scene.part_pose(n)[1].tolist()]
                          for n in self.scene.part_names()}}

    # ------------------------------------------------------------ grasps

    def _yaw_near(self, yaw: float) -> float:
        """Pick yaw or yaw+pi, whichever keeps wrist 3 closest to where it is."""
        _, r = self.fk(self.env.target)
        now = math.atan2(r[1, 1], r[0, 1])
        a, b = _wrap(yaw), _wrap(yaw + math.pi)
        return a if abs(_wrap(a - now)) <= abs(_wrap(b - now)) else b

    def grasp_point(self, name: str) -> tuple[np.ndarray, float]:
        """World grasp point and finger-opening yaw for a part as it lies now."""
        env = self.env
        part = self.scene.part_spec(name)
        pos, rot = self.scene.part_pose(name)
        if part.shape == "bolt":
            pts = self.scene.bolt_points(name)
            # On the shank, a third of the way from under the head to the tip: near the centre of mass.
            g = pts["under_head"] + (pts["tip"] - pts["under_head"]) / 3.0
            axis = pts["axis"]
            yaw = math.atan2(axis[1], axis[0]) + math.pi / 2  # fingers close across the shank
            return g, yaw
        # Washer or nut lying flat: close across it, any heading.
        return pos.copy(), math.atan2(rot[1, 0], rot[0, 0])

    def _record_grasp(self, name: str | None, palm: np.ndarray, prot: np.ndarray) -> None:
        """Note the part's pose just before the fingers close; `_finish_grasp` turns it into the hand-to-part
        transform once they have, using the palm where the arm really is (measured joints), not where it was
        sent: the pads stop on the part or table above the planned height."""
        self._pending = None if name is None else (name, *self.scene.part_pose(name))

    def _finish_grasp(self) -> None:
        pending = getattr(self, "_pending", None)
        if pending is None:
            return
        name, pos, rot = pending
        palm, prot = self.fk(self.env.data.qpos[:6])
        p_rel = prot.T @ (pos - palm)
        p_rel[1] = 0.0  # closing parallel fingers centres the part between them
        part = self.scene.part_spec(name)
        if part.shape == "washer" and abs(float(rot[2, 2])) > 0.7:
            # A flat washer swept along the pads as they close (washer_sweep; 0 now that the pads stay off the table).
            p_rel[2] += self.p.washer_sweep
        self.held = (name, prot.T @ rot, p_rel)
        self._pending = None

    def _held_rel(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The held part's rotation and offset in the palm frame: planned, or measured from the scene now."""
        if self.trust_planned_grasp and self.held is not None and self.held[0] == name:
            r_rel, p_rel = self.held[1], self.held[2]
            if getattr(self, "_nut_aligned", None) == name and abs(float(r_rel[2, 2])) > 0.9:
                # The opening read flats-on-pads (_align_nut): the nut's yaw mod 60 deg is the palm's, whatever the
                # estimate said. Applied here, where the grasp is read, so a planner that overwrites `held` with the
                # estimate after each close (perception/twin.py) still gets it. Body x (a flat normal) -> palm y.
                th = math.atan2(r_rel[1, 0], r_rel[0, 0])
                d = (math.pi / 2 - th + math.pi / 6) % (math.pi / 3) - math.pi / 6
                r_rel = self._rz(d) @ r_rel
            return r_rel, p_rel
        palm, prot = self.fk(self.env.data.qpos[:6])
        pos, rot = self.scene.part_pose(name)
        return prot.T @ rot, prot.T @ (pos - palm)

    def fixture_clear(self, q: np.ndarray, margin: float = 0.006) -> bool:
        """At joint config q (gripper as it is now), no gripper geom within `margin` of the fixture."""
        d = self.d
        self._sync_scene(d)
        d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        self._held_geoms()
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            hand = self._grip_g | self._mount_g
            if (g1 in hand) == (g2 in hand) or c.dist >= margin:
                continue
            other = g2 if g1 in hand else g1
            if self.m.geom(other).name.startswith("fixture"):
                return False
        return True

    def clear_yaw(self, xy: np.ndarray, palm_z: float, yaw: float, step: float | None) -> float:
        """For a part that can be gripped at yaw + k*step (washer: any, nut: 60 deg), the candidate nearest `yaw`
        whose open fingers clear the fixture at the grasp and 6 cm above it. step None: yaw as given."""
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
        # Pad centre at the part's centre height, but keep the pads a few mm off the table.
        pad_z = max(float(g[2]) + self.p.grasp_raise, 0.006 if part.shape != "bolt" else 0.008)
        grip_w = part.diameter if part.shape == "bolt" else part_width(part)
        palm_z = grasp_palm_z(float(g[2]), grip_w, 0.006 if part.shape != "bolt" else 0.008, self.p.grasp_raise)
        step = {"washer": math.radians(15), "nut": math.pi / 3}.get(part.shape)
        rot = _top_down(self.clear_yaw(g, palm_z, yaw, step))
        if not reachmod.top_down_ok(self, g, palm_z, rot):  # near the base: tilted grasp, or nudge it out first
            def again():
                g2, yaw2 = self.grasp_point(name)
                return g2, yaw2, grasp_palm_z(float(g2[2]), grip_w, 0.006 if part.shape != "bolt" else 0.008,
                                              self.p.grasp_raise)
            if (yield from reachmod.pick_reachable(self, g, yaw, grip_w, palm_z, name=name, yaw_step=step,
                                                   regrasp=again,
                                                   contact_stop=part.thickness > 0.008 or part.shape == "bolt")):
                return
        above = np.array([g[0], g[1], palm_z + self.p.approach_dz])
        yield from self.gripper(OPEN, 4)
        # Rise, travel at transfer height, come straight down: a direct joint move can sweep through the fixture.
        z_high = self.reachable_z(g, rot) or above[2]
        yield from self.rise()
        yield from self.move(np.array([g[0], g[1], max(z_high, above[2])]), rot)
        yield from self.line(above, rot, self.p.retreat_speed)
        yield from self.approach(np.array([g[0], g[1], palm_z]), rot, contact_stop=part.thickness > 0.008 or part.shape == "bolt")
        self._record_grasp(name, np.array([g[0], g[1], palm_z]), rot)
        yield from self.gripper(CLOSED)
        yield from self.lift(np.array([g[0], g[1]]), rot)

    def place_lying(self, name: str, target_pos: np.ndarray, target_axis_yaw: float) -> Iterator[dict]:
        """Carry the held part so its centre lands over target_pos with its axis at target_axis_yaw."""
        env = self.env
        palm, prot = self.fk(env.target)
        r_rel, rel = self._held_rel(name)  # part rotation and centre in the palm frame
        rot = prot @ r_rel
        # Top-down palm poses differ only by a turn about world z, so turning the palm by
        # (target - now) turns the held part's axis by the same angle. A bolt is symmetric
        # for the tray test, so target or target + pi both work: take the smaller wrist turn.
        palm_yaw_now = math.atan2(prot[1, 1], prot[0, 1])
        axis_yaw_now = math.atan2(rot[1, 0], rot[0, 0])
        yaw = self._yaw_near(palm_yaw_now + _wrap(target_axis_yaw - axis_yaw_now))
        rot_t = _top_down(yaw)
        drop_z = float(target_pos[2]) + self.p.release_tray  # release a little above the resting height
        palm_target = np.array([target_pos[0], target_pos[1], drop_z]) - rot_t @ rel
        palm_target[2] = drop_z - (rot_t @ rel)[2]
        over = palm_target.copy()
        over[2] = self.p.transit_z
        yield from self.move(over, rot_t)
        yield from self.approach(palm_target, rot_t)
        yield from self.gripper(OPEN)
        yield from self.line(over, rot_t, self.p.retreat_speed)

    # ------------------------------------------------------------ 6-D placing (holes, pockets)

    def _arm_geoms(self) -> set[int]:
        if not hasattr(self, "_arm"):
            names = ("shoulder_collision", "upper_arm_joint_collision", "upper_arm_collision",
                     "forearm_collision", "wrist_1_collision", "wrist_2_collision", "wrist_3_collision")
            self._arm = {mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names}
        return self._arm

    def _held_geoms(self) -> set[int]:
        if not hasattr(self, "_parts_g"):
            bodies = set(getattr(self.env, "part_body", {}).values())  # every movable part (none in an arm-only model)
            self._parts_g = {i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] in bodies}
            self._grip_g = {i for i in range(self.m.ngeom) if self.m.body(self.m.geom_bodyid[i]).name.startswith("gripper/")
                            and self.m.geom_contype[i]}
            # The wrist mount / camera on tool0, checked against the fixture only (unchecked before: a sideways palm
            # over a near-base bore set the mount plate on the fixture top, the bolt pivoted in the fingers and
            # toppled; against the table too, it rejected good tilted nut placements).
            self._mount_g = {i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] == self._tool0
                             and self.m.geom_contype[i]}
        return self._parts_g

    def arm_clear(self, q: np.ndarray, margin: float = 0.015, grip_margin: float = 0.002) -> bool:
        """True when the arm capsules (by `margin`) and the gripper (by `grip_margin`) at q touch
        nothing but parts. Parts are ignored: the held one moves with the hand."""
        d = self.d
        self._sync_scene(d)
        d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        arm, parts = self._arm_geoms(), self._held_geoms()
        grip, mount = self._grip_g, self._mount_g
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in parts or g2 in parts:
                continue
            if (g1 in arm or g2 in arm) and c.dist < margin:
                self.clash = f"{self.m.geom(g1).name}|{self.m.geom(g2).name}"
                return False
            if (g1 in grip) != (g2 in grip) and c.dist < grip_margin:
                self.clash = f"{self.m.geom(g1).name}|{self.m.geom(g2).name}"
                return False
            if (g1 in mount) != (g2 in mount) and c.dist < grip_margin \
                    and (self.m.geom(g2 if g1 in mount else g1).name or "").startswith("fixture"):
                self.clash = f"{self.m.geom(g1).name}|{self.m.geom(g2).name}"
                return False
        return True

    def open_for(self, width: float) -> float:
        """Gripper command that opens the fingers to about `width` + 3 cm (full open is ~0.134 m)."""
        return float(np.clip((width + 0.03) / 0.134, 0.25, 1.0))

    def reachable_z(self, xy: np.ndarray, rot: np.ndarray) -> float:
        """The highest transfer height (self.p.transit_z down to 0.22 m) the palm can reach over `xy` with `rot`."""
        for z in (self.p.transit_z, 0.31, 0.28, 0.25, 0.22, 0.19):
            for seed in self._seeds():
                if self.ik(np.array([xy[0], xy[1], z]), rot, seed) is not None:
                    return z
        return None

    def pick_at(self, point: np.ndarray, yaw: float, width: float, min_pad_z: float = 0.008,
                name: str | None = None, raise_: float | None = None,
                yaw_step: float | None = None, slow_zone: float | None = None) -> Iterator[dict]:
        """Top-down grasp with the pad centre at `point`, fingers opening along `yaw`."""
        self.mark(f"pick {np.round(point, 3).tolist()}")
        rot = _top_down(self._yaw_near(yaw))
        pad_z = max(float(point[2]) + self.p.grasp_raise, min_pad_z)
        palm_z = grasp_palm_z(float(point[2]), width, min_pad_z, self.p.grasp_raise if raise_ is None else raise_)
        if yaw_step is not None:
            yaw = self.clear_yaw(point, palm_z, yaw, yaw_step)
            rot = _top_down(self._yaw_near(yaw))
        above = np.array([point[0], point[1], palm_z + self.p.approach_dz])
        # A two-finger grasp works the same at yaw + 180 deg: take the heading whose hover, grasp and transit
        # poses all have a safe IK solution (near the robot base or the box edges one of them often doesn't).
        z_high = None
        for cand in (rot, _top_down(self._yaw_near(yaw) + math.pi)):
            zc = self.reachable_z(point, cand)
            reach = all(any(self.ik(np.array([point[0], point[1], z]), cand, sd) is not None for sd in self._seeds())
                        for z in (palm_z, palm_z + self.p.approach_dz))
            if zc is not None and reach:
                rot, z_high = cand, zc
                break
            if z_high is None and zc is not None:
                rot, z_high = cand, zc
        z_high = z_high or 0.19
        if not reachmod.top_down_ok(self, point, palm_z, rot):  # near the base: tilted grasp instead
            if (yield from reachmod.pick_reachable(self, point, yaw, width, palm_z, name=name, yaw_step=yaw_step,
                                                   contact_stop=float(point[2]) > 0.006)):
                return
        high = np.array([point[0], point[1], z_high])
        thin = float(point[2]) <= 0.006  # a washer flat on the table: open fully so the pads sweep in from above it
        yield from self.gripper(OPEN if thin else self.open_for(width), 4)
        # Rise first (straight up), turn and travel at transfer height, then come straight down.
        yield from self.rise()
        yield from self.move(high, rot)
        yield from self.line(above, rot, self.p.retreat_speed)
        yield from self.approach(np.array([point[0], point[1], palm_z]), rot, contact_stop=float(point[2]) > 0.006,
                                 slow_zone=slow_zone)
        self._record_grasp(name, np.array([point[0], point[1], palm_z]), rot)
        self._nut_aligned, self._regripped = None, False
        yield from self.gripper(CLOSED)
        if name is not None and yaw_step is not None and self.scene.part_spec(name).shape == "nut":
            yield from self._align_nut(name, width)
        yield from self.lift(np.array([point[0], point[1]]), self.fk(self.env.target)[1] if self._regripped else rot)

    def _wrist_turn(self, yaw: float) -> np.ndarray | None:
        """Joints that turn the top-down palm, where it is, to finger heading `yaw` (or yaw + pi, the same grip)
        with wrist 3 alone (another IK branch would swing the arm at table height) and the hand clear of the fixture."""
        palm, _ = self.fk(self.env.target)
        best = None
        for cand in (yaw, yaw + math.pi):
            q = self.ik(palm, _top_down(cand), self.env.target)
            if q is None or float(np.max(np.abs(q[:5] - self.env.target[:5]))) > 0.05 or not self.fixture_clear(q):
                continue
            if best is None or abs(q[5] - self.env.target[5]) < abs(best[5] - self.env.target[5]):
                best = q
        return best

    def _regrip(self, q: np.ndarray, width: float) -> Iterator[dict]:
        self._regripped = True
        yield from self.gripper(self.open_for(width), 4)
        yield from self.move_q(q)
        yield from self.gripper(CLOSED)

    def _align_nut(self, name: str, width: float) -> Iterator[dict]:
        """Trust mode only (the part can't be re-measured in the hand): a flat nut just gripped top-down whose
        measured opening says its flats are |d| > NUT_ALIGN_DEG off the pads (the estimate's yaw was off; classical
        perception has none) is re-gripped with the palm turned +d, then -d, until the opening reads flats-on;
        if neither does, it goes back to the grip with the smallest opening. Once flats-on, `_held_rel` takes the
        nut's yaw from the palm. No table for the size, or an odd reading: unchanged."""
        if not self.trust_planned_grasp:
            return
        af = self.scene.part_spec(name).across_flats
        d = nut_offset_deg(af, self.gripper_opening())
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
                self.mark(f"nut flats {d:.0f} deg off the pads: regrip {math.degrees(off):+.0f} deg")
                yield from self._regrip(q, width)
                tried.append((self.gripper_opening(), off))
                d2 = nut_offset_deg(af, tried[-1][0])
                if d2 is not None and d2 <= NUT_ALIGN_DEG:
                    break
            else:
                best = min(tried)
                if best[1] != tried[-1][1]:  # back to the narrowest grip seen
                    q = self._wrist_turn(yaw0 + best[1])
                    if q is not None:
                        yield from self._regrip(q, width)
                return  # never read flats-on: keep the estimate's yaw
        self._nut_aligned = name

    def place_pose(self, name: str, target_pos: np.ndarray, targets_r: list[np.ndarray],
                   release_dz: float = 0.004, open_width: float = 0.05) -> Iterator[dict]:
        """Put the held part at (target_pos, one of targets_r), using the grasp as it really is."""
        yield from self.place_poses(name, [target_pos] * len(targets_r), targets_r, release_dz, open_width)

    @staticmethod
    def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Smallest rotation taking unit vector a to unit vector b."""
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        v, c = np.cross(a, b), float(np.dot(a, b))
        if c < -0.999999:
            p = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            v = np.cross(a, p)
            v /= np.linalg.norm(v)
            return 2 * np.outer(v, v) - np.eye(3)
        k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + k + k @ k / (1 + c)

    def place_poses(self, name: str, positions: list[np.ndarray], targets_r: list[np.ndarray],
                    release_dz: float = 0.004, open_width: float = 0.05) -> Iterator[dict]:
        """Put the held part at one of (positions[i], targets_r[i]): the feasible one nearest in joints. With
        `self._back_off` > 0 (set by lay_down around its call), the open hand first slides that far back along its
        approach axis (off the part's end) before it rises: straight up from a tilted release, the fingers dragged
        a falling bolt upright again. An attribute, not a keyword: data/motion.py overrides this signature."""
        back_off = float(getattr(self, "_back_off", 0.0) or 0.0)
        self.mark(f"place {name}")
        env = self.env
        yield from self.settle()
        r_rel, p_rel = self._held_rel(name)
        best = None
        why: dict[str, int] = {}

        def no(reason: str) -> None:
            why[reason] = why.get(reason, 0) + 1

        dzs = release_dz if isinstance(release_dz, (list, tuple)) else [release_dz]
        blocked = None  # the cheapest candidate whose way to its transfer pose crosses the fixture (last resort)
        for dz in dzs:  # the lowest release height that works wins
            group = []
            for target_pos, rt in zip(positions, targets_r):
                rp = rt @ r_rel.T
                if rp[2, 2] > 0.2:  # palm approach axis pointing up: unreachable under the fixture
                    no("palm up")
                    continue
                pp = np.asarray(target_pos) + np.array([0.0, 0.0, dz]) - rp @ p_rel
                for seed in self._seeds():
                    q = self.ik(pp, rp, seed)
                    if q is None:
                        no("ik release")
                        continue
                    if not self.arm_clear(q, grip_margin=-0.004):
                        no(f"release hits {self.clash}")
                        continue
                    pre = pp + np.array([0.0, 0.0, self.p.pre_place_offset])
                    q_pre = self.ik(pre, rp, q)
                    if q_pre is None:
                        no("ik approach")
                        continue
                    if not self.arm_clear(q_pre):
                        no("collides at approach")
                        continue
                    # A transfer pose above it, on the same IK branch, as high as reachable.
                    q_high = high = None
                    for z in (self.p.transit_z, 0.30, 0.26, 0.22):
                        if z <= pre[2]:
                            break
                        h = np.array([pre[0], pre[1], z])
                        qh = self.ik(h, rp, q_pre)
                        if qh is not None and self.arm_clear(qh):
                            q_high, high = qh, h
                            break
                    if q_high is None:
                        q_high, high = q_pre, pre
                    cost = float(np.sum(np.abs(q_high - env.target)))
                    group.append((cost, pp, rp, pre, high, q_high, dz, q, q_pre))
            group.sort(key=lambda c: c[0])
            # The cheapest whose joint-space way to its transfer pose stays off the (real) fixture: a cheap low
            # transfer pose over a bore swept the gripper through the fixture at 244 N.
            best = next((c for c in group if self.path_clear(env.target, c[5])), None)
            if best is not None:
                break
            if group:
                no("way to the transfer pose hits the fixture")
                blocked = blocked or group[0]
        if best is None and blocked is not None:
            self.mark("every placement's transfer crosses the fixture: taking the cheapest")
            best = blocked
        if best is None:
            raise RuntimeError(f"no collision-free placement for {name} {why}")
        _, pp, rp, pre, high, q_high, _dz, q_rel, q_pre = best
        yield from self.move_q(q_high)
        # The search validated q_pre and q_rel on one IK branch; if a straight segment can't be solved on the
        # way, go to those configurations in joint space rather than give up.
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
                self.mark("back-off failed")
            yield from self._line_or(high, rp, self.p.retreat_speed, q_high)
            return
        yield from self._line_or(pre, rp, 0.012, q_pre)
        yield from self._line_or(high, rp, self.p.retreat_speed, q_high)

    def rise(self) -> Iterator[dict]:
        """Go straight up from where the hand is, keeping its orientation, as high as that orientation reaches
        (a sideways palm after a hole placement can't go all the way to transit height). Never fails."""
        palm, prot = self.fk(self.env.target)
        z = self.reachable_z(palm, prot)
        if z is None or z < palm[2] + 0.01:
            return
        try:
            yield from self.line(np.array([palm[0], palm[1], z]), prot, self.p.retreat_speed)
        except RuntimeError:
            self.mark("rise cut short")

    def _line_or(self, pos: np.ndarray, rot: np.ndarray, speed_m: float, q_known: np.ndarray) -> Iterator[dict]:
        """A straight line to (pos, rot), or a slow joint move to the already-validated q_known if it fails."""
        try:
            yield from self.line(pos, rot, speed_m)
        except RuntimeError:
            self.mark("line failed -> joint move to validated pose")
            yield from self.move_q(q_known, self.p.slow_joint_speed)

    def _seeds(self) -> list[np.ndarray]:
        """IK starts: the commanded joints and wrist flips of them, then the episode's start pose (and its wrist
        flips). From a twisted arm (a sideways palm after a hole, a lay-down) the solver alone did not converge on
        reachable far-side picks: 'IK failed for [0.834 -0.234 0.19]' at a nut the start pose reaches at once."""
        q = self.env.target.copy()
        seeds = [q]
        for j, turn in ((5, math.pi), (5, -math.pi), (3, math.pi / 2), (3, -math.pi / 2)):
            s = q.copy()
            s[j] += turn
            seeds.append(s)
        q0 = getattr(self, "_q_start", None)
        if q0 is not None and float(np.max(np.abs(q0 - q))) > 0.3:
            seeds.append(q0.copy())
            for turn in (math.pi, -math.pi):
                s = q0.copy()
                s[5] += turn
                seeds.append(s)
        return seeds

    @staticmethod
    def _rz(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def _quat_mat(self, quat: np.ndarray) -> np.ndarray:
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, np.asarray(quat, dtype=float))
        return r.reshape(3, 3)

    def _fixture_footprint(self) -> list[tuple]:
        """The fixture's collision geoms seen from above, where the episode put it: (centre xy, 2x2 axes, half sizes)
        for its upright boxes, (centre xy, None, radius) for the rest. Empty for a model without a fixture."""
        d = self.d
        self._sync_scene(d)
        mujoco.mj_kinematics(self.m, d)
        out = []
        for g in range(self.m.ngeom):
            if not (self.m.geom(g).name or "").startswith("fixture") or not (self.m.geom_contype[g] or
                                                                              self.m.geom_conaffinity[g]):
                continue
            r = d.geom_xmat[g].reshape(3, 3)
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and abs(float(r[2, 2])) > 0.99:
                out.append((d.geom_xpos[g][:2].copy(), r[:2, :2].copy(), self.m.geom_size[g][:2].copy()))
            else:
                out.append((d.geom_xpos[g][:2].copy(), None, float(self.m.geom_rbound[g])))
        return out

    @staticmethod
    def _footprint_dist(p: np.ndarray, rects: list[tuple]) -> float:
        """Horizontal distance from point p to the nearest fixture geom (0 inside one); inf without a fixture."""
        best = math.inf
        for c, ax, s in rects:
            if ax is None:
                best = min(best, max(0.0, float(np.linalg.norm(p - c)) - s))
            else:
                loc = np.abs(ax.T @ (p - c)) - s
                best = min(best, float(np.linalg.norm(np.maximum(loc, 0.0))))
        return best

    def _spot_reachable(self, xy: np.ndarray, heights=(0.14, 0.22)) -> int:
        """How many of six finger headings (0..150 deg) the hand can come straight down on at `xy` (top-down IK
        at each of `heights`: the pads just over the table with today's grasps, and the hover above)."""
        n = 0
        for h in range(0, 180, 30):
            rot = _top_down(math.radians(h))
            ok = True
            for z in heights:
                if not any(self.ik(np.array([xy[0], xy[1], z]), rot, sd) is not None for sd in self._seeds()):
                    ok = False
                    break
            n += ok
        return n

    def free_spot(self, near: np.ndarray, clear: float = 0.06, fixture_clear: float = 0.10) -> np.ndarray:
        """A table point to set a part down and pick it up again, one the hand can come straight down on (top-down
        IK for at least 5 of 6 finger headings) and clear of every other part by `clear`. The rings on the spawn
        side come first (a fully general nearest-first search scored lower: 2733-2745 vs 2762/2820 on the 47 tasks,
        753 vs 755/800 on the random set); if none qualifies, the nearest spot anywhere in the arm's working box that
        is `fixture_clear` from the fixture's real footprint (a dropped part tumbles, the fingers need room)."""
        near = np.asarray(near[:2], dtype=float)
        if hasattr(self.scene, "obstacle_xy"):
            others = [p for p in self.scene.obstacle_xy() if np.linalg.norm(p - near) > 1e-3]
        else:
            others = [self.scene.part_pose(n)[0][:2] for n in self.scene.part_names()
                      if np.linalg.norm(self.scene.part_pose(n)[0][:2] - near) > 1e-3]
        rects = self._fixture_footprint()
        # First the spots the expert has always used (rings around `near` on the spawn side, measured best on the
        # 47 tasks and the random set), now only where the hand can really come down and clear of the real fixture;
        # the general search below only when none of them qualifies.
        for r in (0.0, 0.05, 0.08, 0.11):
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                p = near + r * np.array([math.cos(a), math.sin(a)])
                if p[1] > -0.20 or p[1] < -0.45 or not 0.5 < p[0] < 0.85:
                    continue
                if any(np.linalg.norm(p - o) <= clear for o in others) or self._footprint_dist(p, rects) < 0.03:
                    continue
                if self._spot_reachable(p) >= 5:
                    return p
        self._sync_scene(self.d)
        mujoco.mj_kinematics(self.m, self.d)
        base = self.d.xpos[self._base][:2].copy()
        best, best_n = None, -1
        for r in (0.0, 0.03, 0.06, 0.09, 0.12, 0.16, 0.20, 0.25, 0.30):
            k = max(1, int(round(2 * math.pi * r / 0.03)))
            for a in np.linspace(0, 2 * math.pi, k, endpoint=False):
                p = near + r * np.array([math.cos(a), math.sin(a)])
                rel = p - base
                if not (0.33 <= rel[0] <= 0.90 and -0.55 <= rel[1] <= 0.40):  # table in front of the base, in the box
                    continue
                if self._footprint_dist(p, rects) < fixture_clear or any(np.linalg.norm(p - o) < clear for o in others):
                    continue
                n = self._spot_reachable(p)
                if n >= 5:
                    return p
                if n > best_n:
                    best, best_n = p, n
        return best if best is not None else near

    # ------------------------------------------------------------ fixture goals

    def lay_down(self, name: str) -> Iterator[dict]:
        """A bolt standing or leaning: grasp near its top end, lay it on the table, let go."""
        env = self.env
        part = self.scene.part_spec(name)
        pts = self.scene.bolt_points(name)
        top, bottom = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
        axis = top - bottom
        axis /= np.linalg.norm(axis)
        yaw = math.atan2(axis[1], axis[0]) + math.pi / 2
        # Near its top end, but low enough that the open hand clears the fixture: a bolt leaning on the fixture
        # gripped 12 mm from its top put a finger link on the fixture blocks (190-260 N TCP force, task 13 item 4).
        grasp = top - axis * 0.012
        span = float(np.linalg.norm(top - bottom))
        rot_g = _top_down(self._yaw_near(yaw))
        for off in (0.012, 0.02, 0.028, 0.036, 0.044):
            if off > 0.7 * span:
                break
            g = top - axis * off
            pz = grasp_palm_z(float(g[2]), part.across_flats, 0.008, self.p.grasp_raise)
            qs = [self.ik(np.array([g[0], g[1], pz + dz]), rot_g, self.env.target) for dz in (0.0, 0.02, 0.04, 0.06, 0.08)]
            if all(q is not None and self.fixture_clear(q) for q in qs):  # the whole way down, not just the grasp
                grasp = g
                break
        # leaning against the fixture: the open fingers can meet its blocks on the way down, so all of it slowly
        # (no grasp offset clears it for an M16 propped on the fixture); stop at half the joint lag (0.01 rad, ~60 N
        # at this servo's stiffness instead of 120-170 N), at half the speed so the lag can't overshoot in one step
        near_fixture = abs(float(axis[2])) < 0.95
        saved = (self.p.contact_lag, self.p.near_speed)
        if near_fixture:
            self.p.contact_lag, self.p.near_speed = 0.01, 0.5 * self.p.near_speed
        try:
            yield from self.pick_at(grasp, yaw, part.across_flats, name=name,
                                    slow_zone=self.p.approach_dz if near_fixture else None)
        finally:
            self.p.contact_lag, self.p.near_speed = saved
        # Hold it tilted with its low end just over the table and let go: it falls over flat. Let go a bolt
        # length further from the fixture (-y) than the spawn edge: one that started propped against the
        # fixture wall falls back against it otherwise and stays leaning (seed 107: 'palm up' x60).
        near = self.scene.part_pose(name)[0].copy()
        near[1] = min(near[1], -0.21 - part.length)
        pos, rot = self.scene.part_pose(name)
        pts = self.scene.bolt_points(name)
        low_is_head = pts["head"][2] < pts["tip"][2]
        d_low = abs(part.head_local_x if low_is_head else part.tip_x)  # body origin to the low end
        standing = axis[2] > 0.9

        def poses(spot):
            targets, centres, ups = [], [], []
            for tilt in (math.radians(30), math.radians(45)):
                for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    up = np.array([math.cos(a) * math.cos(tilt), math.sin(a) * math.cos(tilt), math.sin(tilt)])
                    x_new = -up if low_is_head else up  # body +x points at the head
                    targets.append(self._turn(rot[:, 0], x_new) @ rot)
                    centres.append(np.array([spot[0], spot[1], 0.015 + d_low * math.sin(tilt)]))
                    ups.append(up)
            # A standing bolt falls toward its top end: not onto the fixture to lean again (leaning ones: no gain).
            away = reachmod.falls_away(self, spot, ups)
            if any(away) and standing:
                targets = [t for t, k in zip(targets, away) if k]
                centres = [c for c, k in zip(centres, away) if k]
            return centres, targets

        # Task 36: the spot is chosen by testing these TILTED releases (IK + clearance), nearest clear spot first;
        # free_spot's top-down check alone sent far-out standing bolts (x ~0.89) to spots no tilted release reaches.
        self._back_off = 0.06
        try:
            yield from stagingmod.place_near(self, name, near, poses, release_dz=0.0, open_width=part.across_flats)
        finally:
            self._back_off = 0.0

    def bolt_to_hole(self, goal) -> Iterator[dict]:
        env = self.env
        name = goal.part
        part = self.scene.part_spec(name)
        for _ in range(3):  # stand-ups and leaners: lay it flat first (a long bolt can land propped up)
            if abs(self.scene.bolt_points(name)["axis"][2]) <= 0.3:
                break
            yield from self.lay_down(name)
            yield from self.rest(name)
        for attempt in range(2):
            pts = self.scene.bolt_points(name)
            head = pts["head"] - pts["axis"] * 0.25 * part.head_height  # pads on the head, off the shank
            axis = pts["axis"]
            # On the head itself (no raise): a long bolt held higher on its head pivots in the fingers.
            yield from self.pick_at(head, math.atan2(axis[1], axis[0]) + math.pi / 2, part.across_flats * 1.2,
                                    name=name, raise_=0.0)
            pos, quat = self.scene.seated_pose(goal)
            base = self._quat_mat(quat)
            targets = [self._rz(a) @ base for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
            try:
                yield from self.place_pose(name, pos, targets, release_dz=self._hole_release_dz(goal, pos),
                                           open_width=part.across_flats)
                return
            except RuntimeError:
                if attempt:
                    raise
                # It sits in the hand at an angle no hole placement can use: set it down flat and regrasp.
                yield from self.set_down_flat(name)
                yield from self.rest(name)

    def _hole_release_dz(self, goal, seated_pos: np.ndarray) -> list[float]:
        """Release heights above the seated pose for a bolt into a bore (see ExpertParams.hole_release)."""
        low = list(self.p.release_hole)
        if self.p.hole_release == "low" or goal.on:
            # Through a washer: the tip meets the washer's plain hole (no chamfer) before the bore's cone, so an entry
            # release lands it on the washer (bolt-through-washer, plain: 162 -> 136/180): hold it through.
            return low
        part = self.scene.part_spec(goal.part)
        top = self.scene.seat(goal.seat).top_z + (self.scene.part_spec(goal.on).thickness if goal.on else 0.0)
        tip_seated = float(seated_pos[2]) + float(part.tip_x)  # head up: body +x is the axis, the tip at tip_x < 0
        entry = top - 0.004 - tip_seated
        if self.p.hole_release == "entry" or (self.p.hole_release == "size" and part.length >= 0.06):
            return [entry]
        return [d for d in low if d < 0.02] + [entry]

    def set_down_flat(self, name: str) -> Iterator[dict]:
        """Lay the held bolt flat on the table at a free spot, any heading."""
        part = self.scene.part_spec(name)
        spot = self.free_spot(self.scene.part_pose(name)[0])
        _, rot = self.scene.part_pose(name)
        targets = []
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            x = np.array([math.cos(a), math.sin(a), 0.0])
            targets.append(self._turn(rot[:, 0], x) @ rot)
        yield from self.place_pose(name, np.array([spot[0], spot[1], part.lying_radius]), targets,
                                   release_dz=[0.01, 0.02], open_width=part.across_flats)

    def lay_nut_flat(self, name: str) -> Iterator[dict]:
        """An on-edge nut rests on a flat, so a side grip closes on two CORNERS and it rolls ~30 deg onto two
        flats in transit (trust mode then misses the pocket). Side-grip it, tilt its face normal 40-65 deg above
        horizontal, set its lowest corner 1.2 cm over a free spot and open: it falls flat for a normal flat pick."""
        part = self.scene.part_spec(name)
        pos, rot = self.scene.part_pose(name)
        normal = rot[:, 2]
        span = part.across_flats * 2 / math.sqrt(3.0)  # across corners
        yield from self.pick_at(pos, math.atan2(normal[1], normal[0]) + math.pi / 2, span, name=name)
        spot = self.free_spot(pos)
        _, rot = self.scene.part_pose(name)
        rho, half = part.across_flats / math.sqrt(3.0), 0.5 * part.thickness
        targets, centres = [], []
        for e in map(math.radians, (50.0, 65.0, 40.0)):
            z = 0.012 + rho * math.cos(e) + half * math.sin(e)  # lowest corner 1.2 cm over the table
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                n = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
                targets.append(self._turn(rot[:, 2], n) @ rot)
                centres.append(np.array([spot[0], spot[1], z]))
        self.mark(f"lay flat {name}")
        yield from self.place_poses(name, centres, targets, release_dz=0.0, open_width=span)

    def flat_to_seat(self, goal) -> Iterator[dict]:
        """A nut or washer: into a hex pocket, flat over a hole, or dropped over a standing bolt's tip."""
        name = goal.part
        part = self.scene.part_spec(name)
        for _ in range(2):  # an on-edge nut is laid flat first (a drop can land on edge again: one more try)
            # M24 (36 AF) only: it rolls ~30 deg off a corner grip; M30/M36 barely roll and laying them costs time
            if part.shape != "nut" or part.across_flats > 0.04 or abs(float(self.scene.part_pose(name)[1][2, 2])) > 0.7:
                break
            yield from self.lay_nut_flat(name)
            yield from self.rest(name)
        pos, rot = self.scene.part_pose(name)
        normal = rot[:, 2]  # nut and washer faces are normal to body z
        width = part_width(part)
        if abs(normal[2]) > 0.7:  # flat: a nut's fingers go on two opposite flats (body x + k*60 deg)
            yield from self.pick_at(pos, math.atan2(rot[1, 0], rot[0, 0]), width, min_pad_z=0.006, name=name,
                                    yaw_step=math.pi / 3 if part.shape == "nut" else math.radians(15))
        else:  # on edge: fingers across its sides (not its faces), so turning the palm sideways lays it flat
            span = part.across_flats * 2 / math.sqrt(3.0) if part.shape == "nut" else width
            yield from self.pick_at(pos, math.atan2(normal[1], normal[0]) + math.pi / 2, span, name=name)
        tpos, quat = self.scene.seated_pose(goal)
        base = self._quat_mat(quat)
        flip = np.diag([1.0, -1.0, -1.0])
        step = 60 if part.shape == "nut" else 45
        targets = [self._rz(math.radians(a)) @ base @ f for a in range(0, 360, step) for f in (np.eye(3), flip)]
        half = 0.5 * part.thickness
        if not goal.seat:  # over a standing bolt: let go with the washer 1 cm over the tip, centred on its axis
            tip = self.scene.bolt_points(goal.on)["tip"]
            tpos = np.array([tpos[0], tpos[1], tpos[2]])
            dz = [float(tip[2]) + 0.010 + half - float(tpos[2])]
            bolt = self.scene.part_spec(goal.on)
            bearing_width = 0.5 * (bolt.across_flats - part.hole)
            if 0 < bearing_width < part.thickness:
                # A narrow bearing face gives a falling washer little support at impact.
                # Lower it over the shank and open near the head when that pose is reachable.
                dz.insert(0, 2 * part.thickness)
        else:
            seat = self.scene.seat(goal.seat)
            if seat.kind == "hex_pocket":  # nut bottom 4 mm over the top face, flats lined up: it drops in
                dz = [seat.top_z + half + self.p.release_pocket - float(tpos[2])]
            else:  # flat on the top face over a hole
                dz = [0.003, 0.008]
        yield from self.place_pose(name, tpos, targets, release_dz=dz, open_width=width)

    def pick_leaning(self, point: np.ndarray, yaw: float, width: float, toward: np.ndarray, name: str,
                     tilt: float = math.radians(25)) -> Iterator[dict]:
        """Grasp with the pad centre at `point` like pick_at, but the palm turned `tilt` about the finger axis so
        the approach leans toward the horizontal direction `toward`. Falls back to pick_at if unreachable."""
        d = np.array([toward[0], toward[1], 0.0])
        d /= max(1e-9, float(np.linalg.norm(d)))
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
            if z_high is None or any(self.ik(p_, rot, self.env.target) is None for p_ in (palm, above)):
                continue
            self.mark(f"pick leaning {np.round(point, 3).tolist()}")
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
        """A bolt to stand on its head in the tray: grip near the tip, turn it head-down, set it down."""
        env = self.env
        name = goal.part
        part = self.scene.part_spec(name)
        pts = self.scene.bolt_points(name)
        axis = pts["axis"]
        pos, quat = self.scene.seated_pose(goal)
        base = self._quat_mat(quat)
        upright = [self._rz(a) @ base for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
        # Its picks keep the pads on the table as before: a raised (or tilted, pick_leaning) grip holds the bolt
        # higher in the hand and the upright release by the fixture wall then has no clear pose (7/60 lost). Its
        # force was low anyway (4/60 over 150 N for M24, 0/60 for M30, seeds 100-129).
        self._table_press_ok = True
        top = self.scene.seat(goal.seat).floor_z + part.head_height + part.length  # tip height once standing
        if abs(float(axis[2])) < 0.3 and top < 0.115:
            # Lying flat and shorter than the fixture beside the tray (M24, not M30): a top-down grasp holds it
            # square across the fingers, so standing it needs a level palm ~7 cm over the table next to the fixture
            # wall (IK fails, the pads hit fixture_box_18, or plane stops). Grasp 2.5 cm from the tip with the
            # fingertips leaning 25 deg toward the head instead: the standing bolt is then held from above.
            grip = pts["tip"] + (pts["head"] - pts["tip"]) / np.linalg.norm(pts["head"] - pts["tip"]) * 0.025
            yield from self.pick_leaning(grip, math.atan2(axis[1], axis[0]) + math.pi / 2, part.diameter * 1.5,
                                         pts["head"] - pts["tip"], name)
        else:
            # Near the tip, so the fingers stay above the fixture block beside the tray when it stands in it.
            grip = pts["tip"] + (pts["head"] - pts["tip"]) / np.linalg.norm(pts["head"] - pts["tip"]) * 0.015
            yield from self.pick_at(grip, math.atan2(axis[1], axis[0]) + math.pi / 2, part.diameter * 1.5,
                                    name=name)
        self._table_press_ok = False
        try:
            yield from self.place_pose(name, pos, upright, release_dz=list(self.p.release_standing),
                                       open_width=part.diameter * 1.5)
            return
        except RuntimeError:
            pass
        # No clear upright release: let go tilted up to 15 deg (under its tip-over angle), it settles on its head.
        tilted = []
        for tilt in (math.radians(8), math.radians(15)):
            for d in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                axis = np.array([math.cos(d), math.sin(d), 0.0])
                k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                r_tilt = np.eye(3) + math.sin(tilt) * k + (1 - math.cos(tilt)) * k @ k
                tilted += [r_tilt @ self._rz(a) @ base for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        yield from self.place_pose(name, pos, tilted, release_dz=list(self.p.release_standing),
                                   open_width=part.diameter * 1.5)

    # ------------------------------------------------------------ tasks

    def actions(self) -> Iterator[dict]:
        env = self.env
        for goal in self.scene.goals:
            if goal.seat == "tray" and goal.pose == "standing" and self.scene.part_spec(goal.part).shape == "bolt":
                yield from self.bolt_standing_in_tray(goal)
            elif goal.seat == "tray":
                yield from self.pick(goal.part)
                pos, quat = self.scene.seated_pose(goal)
                rmat = np.zeros(9)
                mujoco.mju_quat2Mat(rmat, quat)
                ax = rmat.reshape(3, 3)[:, 0]
                yield from self.place_lying(goal.part, pos, math.atan2(ax[1], ax[0]))
            elif goal.seat and self.scene.seat(goal.seat).kind == "hole_vertical" \
                    and self.scene.part_spec(goal.part).shape == "bolt":
                yield from self.bolt_to_hole(goal)
            elif not goal.seat or self.scene.part_spec(goal.part).shape in ("nut", "washer"):
                yield from self.flat_to_seat(goal)
            else:
                raise NotImplementedError(f"{goal.part} -> {goal.seat}")
        # Park: hold still so the part settles and the success hold completes.
        while True:
            yield from self._emit(np.zeros(6), self.grip)
