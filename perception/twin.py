"""Digital twin for the judged path: a SceneEstimate -> the expert's scene + an arm-only MuJoCo env.

No rc_engine (not in the judged image): the engine facts come from perception/twin_assets/, written by
perception/twin_export.py. MuJoCo 4.0.1 is in the image.

- `EstimatedScene(est)`: data/scene.py's interface (goals, part_names, part_spec, part_pose, bolt_points,
  seat, seated_pose, obstacle_xy) over a SceneEstimate; seats from the estimated fixture pose, seated
  poses by the engine's own rules (tabletop.py seated_pose).
- `ArmEnv(q0, gripper)`: what the expert reads from `env`: model (robot + open 2F-140 + fixture + table,
  collision geoms only), data, target, ctrl_range, gripper_opening(). It is re-synced to the measured
  joints and gripper at every chunk (`sync`), and between syncs the joints follow the target like the
  servo would (`advance`), so the expert's settle and gripper waits behave.
- `TwinPlanner(obs, est)`: Expert(ArmEnv, scene=EstimatedScene, trust_planned_grasp=True), closed loop.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "twin_assets"
_FACTS: dict | None = None
_MODEL = None


def facts() -> dict:
    global _FACTS
    if _FACTS is None:
        _FACTS = json.loads((ASSETS / "facts.json").read_text())
    return _FACTS


def model():
    global _MODEL
    if _MODEL is None:
        import mujoco

        _MODEL = mujoco.MjModel.from_xml_path(str(ASSETS / "arm_scene.xml"))
    return _MODEL


# ------------------------------------------------------------------------------------------ parts, seats
@dataclass
class TwinPart:
    part_id: str
    shape: str
    across_flats: float = 0.0
    thickness: float = 0.0
    hole: float = 0.0
    outer_diameter: float = 0.0
    diameter: float = 0.0
    length: float = 0.0
    head_height: float = 0.0

    @property
    def head_local_x(self) -> float:
        return 0.5 * self.length

    @property
    def under_head_x(self) -> float:
        return 0.5 * (self.length - self.head_height)

    @property
    def tip_x(self) -> float:
        return -0.5 * (self.length + self.head_height)

    @property
    def lying_radius(self) -> float:
        return 0.5 * self.across_flats if self.shape == "bolt" else 0.5 * self.thickness

    @property
    def footprint(self) -> float:
        if self.shape == "bolt":
            return 0.5 * (self.length + self.head_height)
        if self.shape == "nut":
            return self.across_flats / math.sqrt(3.0)
        return 0.5 * self.outer_diameter


def kit_part(kit_id: str) -> TwinPart:
    return TwinPart(kit_id, **facts()["kit"][kit_id])


@dataclass
class TwinSeat:
    seat_id: str
    kind: str
    xy: tuple
    floor_z: float
    top_z: float
    yaw: float
    diameter: float = 0.0
    chamfer: float = 0.0
    across_flats: float = 0.0
    flat_normal_yaw: float = 0.0
    half: tuple = (0.0, 0.0)
    intended_part: str = ""

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def apothem(self) -> float:
        return 0.5 * self.across_flats

    def local(self, world) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(world[0]) - self.xy[0], float(world[1]) - self.xy[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def world(self, local) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.xy[0] + c * local[0] - s * local[1], self.xy[1] + s * local[0] + c * local[1]])

    def in_tray(self, world, margin: float = 0.0) -> bool:
        u, v = self.local(world)
        return abs(u) <= self.half[0] - margin and abs(v) <= self.half[1] - margin


def seats_for(x: float, y: float, yaw: float) -> dict[str, TwinSeat]:
    """The fixture's seats for an engine FixturePose (x, y, yaw), from the seats exported at the origin."""
    c, s = math.cos(yaw), math.sin(yaw)
    out = {}
    for sid, e in facts()["seats_at_origin"].items():
        lx, ly = e["xy"]
        out[sid] = TwinSeat(sid, e["kind"], (x + c * lx - s * ly, y + s * lx + c * ly), e["floor_z"], e["top_z"], yaw,
                            e["diameter"], e["chamfer"], e["across_flats"],
                            e["flat_normal_yaw"] + yaw if e["kind"] == "hex_pocket" else 0.0,
                            tuple(e["half"]), e["intended_part"])
    return out


@dataclass(frozen=True)
class Goal:
    part: str
    seat: str = ""
    on: str = ""
    pose: str = ""


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


_HEAD_UP_QUAT = (math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0)
_HEAD_DOWN_QUAT = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)


def _frame(x: np.ndarray, hint: np.ndarray) -> np.ndarray:
    """Rotation with column 0 along x and column 1 as close to `hint` as possible."""
    x = x / np.linalg.norm(x)
    y = hint - x * (x @ hint)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(x, [0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.cross(x, [1.0, 0.0, 0.0])
    y = y / np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def part_rotation(kit_id: str, axis, keypoints: dict | None = None) -> np.ndarray:
    """Body rotation from an estimated axis: a bolt's body +x is its axis (tip -> head); a nut's or
    washer's body +z is its axis, and a nut's body +x points at its `flat` keypoint (yaw mod 60 deg)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    if kit_id.startswith("bolt"):  # as the engine spawns them: body y horizontal (up x axis), z = x cross y
        y = np.cross([0.0, 0.0, 1.0], a)
        if np.linalg.norm(y) < 1e-6:  # standing: any horizontal y
            y = np.array([0.0, 1.0, 0.0])
        y = y / np.linalg.norm(y)
        return np.column_stack([a, y, np.cross(a, y)])
    keypoints = keypoints or {}
    if "flat" in keypoints and "centre" in keypoints:
        xdir = np.asarray(keypoints["flat"], float) - np.asarray(keypoints["centre"], float)
    else:
        xdir = np.array([1.0, 0.0, 0.0])
    xdir = xdir - a * (a @ xdir)
    if np.linalg.norm(xdir) < 1e-6:
        xdir = np.cross(a, [0.0, 1.0, 0.0])
    xdir = xdir / np.linalg.norm(xdir)
    return np.column_stack([xdir, np.cross(a, xdir), a])


class EstimatedScene:
    """data/scene.py's Scene over a SceneEstimate (perception/scene.py)."""

    def __init__(self, est) -> None:
        fx = est.fixture or {}
        pos, yaw = fx.get("pos", [0.594, 0.009, 0.0]), float(fx.get("yaw", -math.pi / 2))
        self.fixture_pose = (float(pos[0]), float(pos[1]), yaw)
        self.seats = seats_for(*self.fixture_pose)
        self._parts: dict[str, tuple[TwinPart, np.ndarray, np.ndarray]] = {}
        counts: dict[str, int] = {}
        for p in est.parts:
            kit = p.kit_id
            counts[kit] = counts.get(kit, 0) + 1
            name = kit if counts[kit] == 1 else f"{kit}#{counts[kit]}"
            self._parts[name] = (kit_part(kit), np.asarray(p.pos, float), part_rotation(kit, p.axis, p.keypoints))
        goals, used = [], set()
        for t in est.targets:
            cands = [n for n in self._parts if n.split("#")[0] == t["kit_id"] and n not in used]
            if cands and t.get("seat") in self.seats:
                used.add(cands[0])
                goals.append(Goal(part=cands[0], seat=t["seat"]))
        self.goals = tuple(goals)

    def part_names(self) -> list[str]:
        return list(self._parts)

    def part_spec(self, name: str) -> TwinPart:
        return self._parts[name][0]

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        _, pos, rot = self._parts[name]
        return pos.copy(), rot.copy()

    def bolt_points(self, name: str) -> dict[str, np.ndarray]:
        part, pos, rot = self._parts[name]
        axis = rot[:, 0]
        return {"head": pos + axis * part.head_local_x, "under_head": pos + axis * part.under_head_x,
                "tip": pos + axis * part.tip_x, "axis": axis, "centre": pos.copy()}

    def seat(self, seat_id: str) -> TwinSeat:
        return self.seats[seat_id]

    def obstacle_xy(self) -> list[np.ndarray]:
        return [pos[:2].copy() for _, pos, _ in self._parts.values()]

    @staticmethod
    def head_sink(part: TwinPart, seat: TwinSeat) -> float:
        corner = part.across_flats / math.sqrt(3.0)
        return float(np.clip(seat.radius + seat.chamfer - corner, 0.0, seat.chamfer))

    def seated_pose(self, goal, slot: int = 0, slots: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Body position and quaternion of the goal's part in its seat (engine tabletop.py seated_pose)."""
        part = self.part_spec(goal.part)
        if not goal.seat:
            under = self.bolt_points(goal.on)["under_head"]
            return np.array([under[0], under[1], under[2] + 0.5 * part.thickness]), np.array([1.0, 0.0, 0.0, 0.0])
        seat = self.seats[goal.seat]
        if seat.kind == "hole_vertical" and part.shape == "washer":
            return np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness]), _yaw_quat(seat.yaw)
        if seat.kind == "hole_vertical":
            rest = seat.top_z + self.part_spec(goal.on).thickness if goal.on else seat.top_z - self.head_sink(part, seat)
            return np.array([seat.xy[0], seat.xy[1], rest - part.under_head_x]), np.array(_HEAD_UP_QUAT)
        if seat.kind == "hex_pocket":
            yaw = seat.flat_normal_yaw - math.pi / 2 + math.pi / 6
            return np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.5 * part.thickness]), _yaw_quat(yaw)
        v = -seat.half[1] + (slot + 0.5) * 2 * seat.half[1] / slots
        xy = seat.world((0.0, v))
        if goal.pose == "standing":
            z = seat.floor_z + 0.5 * (part.length + part.head_height)
            return np.array([xy[0], xy[1], z]), _quat_mul(_yaw_quat(seat.yaw), np.array(_HEAD_DOWN_QUAT))
        yaw = (math.pi / 2 if part.shape == "bolt" else 0.0) + seat.yaw
        return np.array([xy[0], xy[1], seat.floor_z + part.lying_radius]), _yaw_quat(yaw)


# ------------------------------------------------------------------------------------------ arm env
class ArmEnv:
    """The arm side of the expert's `env`, for the judged policy (no simulator)."""

    TRACK = 0.6  # per step, how far the joints close on the target between syncs (servo stand-in)
    GRIP_RATE = 0.08  # gripper opening change per step between syncs

    def __init__(self, q0, gripper: float, fixture_pose: tuple[float, float, float]) -> None:
        import mujoco

        self.model = model()
        f = facts()
        self.ctrl_range = np.asarray(f["ctrl_range"], float)
        self._place_fixture(*fixture_pose)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = q0
        self.target = np.asarray(q0, float).copy()
        self.grip = float(gripper)
        self.grip_cmd = float(gripper)
        self.grip_floor = 0.0  # opening the fingers stop at while closing on a part (set by TwinPlanner)
        self.part_body: dict = {}
        fp = f.get("finger_poses") or []
        self._fingers = sorted(fp, key=lambda e: e["opening"])
        self._finger_ids = {n: self.model.body(n).id for n in (self._fingers[0]["bodies"] if self._fingers else {})}
        self._finger_at = None
        self._set_fingers()
        mujoco.mj_kinematics(self.model, self.data)

    def _set_fingers(self) -> None:
        """Finger linkage at the exported opening nearest the current one (collision checks see it)."""
        if not self._fingers:
            return
        e = min(self._fingers, key=lambda e: abs(e["opening"] - self.grip))
        if e is self._finger_at:
            return
        for name, (pos, quat) in e["bodies"].items():
            self.model.body_pos[self._finger_ids[name]] = pos
            self.model.body_quat[self._finger_ids[name]] = quat
        self._finger_at = e

    def _place_fixture(self, x: float, y: float, yaw: float) -> None:
        """Move the static fixture body: the export put it at fixture_pose_of_export."""
        f = facts()
        e, b = f["fixture_pose_of_export"], f["fixture_body_of_export"]
        ce, se = math.cos(-e["yaw"]), math.sin(-e["yaw"])
        dx, dy = b["pos"][0] - e["x"], b["pos"][1] - e["y"]
        lx, ly = ce * dx - se * dy, se * dx + ce * dy  # body origin in the fixture frame
        c, s = math.cos(yaw), math.sin(yaw)
        fid = self.model.body("fixture").id
        self.model.body_pos[fid] = [x + c * lx - s * ly, y + s * lx + c * ly, b["pos"][2]]
        self.model.body_quat[fid] = _quat_mul(_yaw_quat(yaw - e["yaw"]), np.asarray(b["quat"], float))

    def gripper_opening(self) -> float:
        return self.grip

    def _gripper_blocked(self) -> bool:
        import mujoco

        if not hasattr(self, "_grip_geoms"):
            m = self.model
            self._grip_geoms = {g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith("gripper/")}
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        gg = self._grip_geoms
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 in gg) != (c.geom2 in gg) and c.dist < -0.001:
                return True
        return False

    def sync(self, joint_pos, gripper: float) -> None:
        import mujoco

        self.data.qpos[:6] = joint_pos
        self.grip = float(gripper)
        self._set_fingers()
        mujoco.mj_kinematics(self.model, self.data)

    def advance(self, values, gripper: float) -> None:
        import mujoco

        values = np.clip(np.asarray(values, float), -0.05, 0.05)
        self.target = np.clip(self.target + values, self.ctrl_range[:, 0], self.ctrl_range[:, 1])
        before = self.data.qpos[:6].copy()
        self.data.qpos[:6] = before + self.TRACK * (self.target - before)
        if os.environ.get("RC_TWIN_BLOCK", "0") == "1" and self._gripper_blocked():  # the table or fixture stops the hand, as on the real arm: the joints lag
            self.data.qpos[:6] = before
        self.grip_cmd = float(gripper)
        self.grip += float(np.clip(self.grip_cmd - self.grip, -self.GRIP_RATE, self.GRIP_RATE))
        if self.grip_cmd < self.grip_floor:
            self.grip = max(self.grip, self.grip_floor)
        self._set_fingers()
        mujoco.mj_kinematics(self.model, self.data)


def _expert_class():
    here = Path(__file__).resolve().parent.parent / "data"
    if (here / "scene.py").is_file() and str(here) not in sys.path:
        sys.path.append(str(here))
    try:
        from data.expert import Expert
    except ImportError as exc:
        raise RuntimeError(f"data/expert.py is not importable: {exc}") from exc
    return Expert


class TwinPlanner:
    """Expert on the twin, closed loop: each chunk starts from the newest measured joints and gripper."""

    closed_loop = True
    # Actions per observation. 1: the expert sees the measured joints and gripper at every step, exactly
    # what it reads in the engine (its contact stops and grasp waits depend on them). More = fewer /act
    # calls, but the steps in between run on ArmEnv.advance's guess of the servo and fingers.
    chunk = int(os.environ.get("RC_TWIN_CHUNK", "1"))

    def __init__(self, obs: dict, est) -> None:
        p = obs["proprio"]
        self.scene = EstimatedScene(est)
        if not self.scene.goals:
            raise RuntimeError(f"no goals from the estimate (targets {est.targets})")
        self.env = ArmEnv(np.asarray(p["joint_pos"], float), float(p.get("gripper", 1.0)), self.scene.fixture_pose)
        self.expert = _expert_class()(self.env, scene=self.scene, trust_planned_grasp=True)
        if os.environ.get("RC_TWIN_MEASURE_GRASP", "1") == "1":
            self._measure_grasps()
        self.gen = self.expert.actions()
        self.done = False
        self._last_grip = float(p.get("gripper", 1.0))

    def _measure_grasps(self) -> None:
        """Re-record each grasp from the palm where the arm really stopped (FK of the joints, measured at
        every chunk), not where it was planned: the pads stop on the table, so the part sits lower in the
        hand than planned, and a nut placed from the planned grasp collides with its pocket. In the engine,
        fixture task seeds 0-3: planned grasp 0/4, measured 3/4 (as without trust_planned_grasp)."""
        ex = self.expert
        closed = getattr(sys.modules[type(ex).__module__], "CLOSED", 0.0)
        orig = ex.gripper

        def gripper(value, *args, **kwargs):
            yield from orig(value, *args, **kwargs)
            if value == closed and ex.held is not None:
                name = ex.held[0]
                palm, prot = ex.fk(ex.env.data.qpos[:6])
                pos, rot = self.scene.part_pose(name)
                ex.held = (name, prot.T @ rot, prot.T @ (pos - palm))

        ex.gripper = gripper

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        if obs is not None:
            self.env.sync(obs["proprio"]["joint_pos"], float(obs["proprio"].get("gripper", self.env.grip)))
            if obs.get("_target") is not None:  # what the policy really commanded (after its safety guard)
                self.env.target = np.asarray(obs["_target"], float).copy()
        out = []
        for _ in range(n):
            a = next(self.gen)
            a = {"values": [float(v) for v in a["values"]], "gripper": float(a["gripper"])}
            self._track_release(a["gripper"])
            if a["gripper"] < self.env.grip - 1e-6 and self.env.grip_floor == 0.0:
                self.env.grip_floor = self._grasp_opening()
            elif a["gripper"] > self.env.grip + 1e-6:
                self.env.grip_floor = 0.0
            self.env.advance(a["values"], a["gripper"])
            out.append(a)
        return out

    # Measured proprio opening with the fingers settled on a part of this width (engine, expert grasps:
    # M16 shank, M16 head, M30 shank, M30 nut across flats, across corners); closed is 0.073.
    _GRIP_W = (0.0, 0.016, 0.024, 0.030, 0.046, 0.0531)
    _GRIP_G = (0.073, 0.147, 0.218, 0.255, 0.357, 0.399)

    @classmethod
    def opening_for(cls, width: float) -> float:
        if width > cls._GRIP_W[-1]:  # extrapolate the last segment
            k = (cls._GRIP_G[-1] - cls._GRIP_G[-2]) / (cls._GRIP_W[-1] - cls._GRIP_W[-2])
            return float(min(1.0, cls._GRIP_G[-1] + k * (width - cls._GRIP_W[-1])))
        return float(np.interp(width, cls._GRIP_W, cls._GRIP_G))

    def _grasp_opening(self) -> float:
        """Opening at which the closing fingers stop on the part the expert just planned to grasp."""
        held = getattr(self.expert, "held", None)
        if held is None:
            return 0.0
        name, _, p_rel = held
        part = self.scene.part_spec(name)
        pos, rot = self.scene.part_pose(name)
        if part.shape == "bolt":
            palm, prot = self.expert.fk(self.env.target)
            pads = palm + prot[:, 2] * 0.062  # PAD_DEPTH in data/expert.py
            bp = self.scene.bolt_points(name)
            on_head = np.linalg.norm(bp["head"] - pads) < np.linalg.norm(pos - pads) and \
                np.linalg.norm(bp["head"] - pads) < 0.5 * part.head_height + 0.01
            return self.opening_for(part.across_flats if on_head else part.diameter)
        if part.shape == "nut":
            flat = abs(rot[2, 2]) > 0.7
            return self.opening_for(part.across_flats if flat else part.across_flats * 2 / math.sqrt(3.0))
        return 0.95 if abs(rot[2, 2]) > 0.7 else self.opening_for(part.thickness)  # washer (engine: 0.95 flat)

    def _track_release(self, grip_cmd: float) -> None:
        """When the expert opens on a held part, put that part where the hand leaves it in the scene: in a
        seat it stays as placed; released above the table (a lay-down) it falls flat, axis kept in plan."""
        held = getattr(self.expert, "held", None)
        if held is None or grip_cmd <= self._last_grip + 1e-6 or grip_cmd < 0.2:
            self._last_grip = grip_cmd
            return
        self._last_grip = grip_cmd
        name, r_rel, p_rel = held
        palm, prot = self.expert.fk(self.env.target)
        rot = prot @ r_rel
        pos = palm + prot @ p_rel
        part = self.scene.part_spec(name)
        in_seat = any(np.hypot(pos[0] - s.xy[0], pos[1] - s.xy[1]) < max(0.03, s.half[0]) and pos[2] > 0.05
                      for s in self.scene.seats.values())
        if not in_seat and part.shape == "bolt" and pos[2] > part.lying_radius + 0.01:
            ax = rot[:, 0].copy()
            ax[2] = 0.0
            ax = ax / max(np.linalg.norm(ax), 1e-9)
            low = pos + rot[:, 0] * (part.tip_x if rot[2, 0] > 0 else part.head_local_x)  # the end nearest the table
            centre_off = (-part.tip_x if rot[2, 0] > 0 else -part.head_local_x)  # low end -> body origin along +x
            pos = np.array([low[0], low[1], part.lying_radius]) + ax * centre_off
            rot = part_rotation(part.part_id, ax)
        self.scene._parts[name] = (part, pos, rot)
        self.expert.held = None
