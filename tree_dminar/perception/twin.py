from __future__ import annotations
import collections
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
ASSETS = Path(__file__).resolve().parent / 'twin_assets'
_FACTS: dict | None = None
_MODEL = None

def facts() -> dict:
    global _FACTS
    if _FACTS is None:
        _FACTS = json.loads((ASSETS / 'facts.json').read_text())
    return _FACTS

def model():
    global _MODEL
    if _MODEL is None:
        import mujoco
        _MODEL = mujoco.MjModel.from_xml_path(str(ASSETS / 'arm_scene.xml'))
    return _MODEL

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
        return 0.5 * self.across_flats if self.shape == 'bolt' else 0.5 * self.thickness

    @property
    def footprint(self) -> float:
        if self.shape == 'bolt':
            return 0.5 * (self.length + self.head_height)
        if self.shape == 'nut':
            return self.across_flats / math.sqrt(3.0)
        return 0.5 * self.outer_diameter

def kit_part(kit_id: str) -> TwinPart:
    return TwinPart(kit_id, **facts()['kit'][kit_id])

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
    intended_part: str = ''

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def apothem(self) -> float:
        return 0.5 * self.across_flats

    def local(self, world) -> np.ndarray:
        c, s = (math.cos(self.yaw), math.sin(self.yaw))
        dx, dy = (float(world[0]) - self.xy[0], float(world[1]) - self.xy[1])
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def world(self, local) -> np.ndarray:
        c, s = (math.cos(self.yaw), math.sin(self.yaw))
        return np.array([self.xy[0] + c * local[0] - s * local[1], self.xy[1] + s * local[0] + c * local[1]])

    def in_tray(self, world, margin: float=0.0) -> bool:
        u, v = self.local(world)
        return abs(u) <= self.half[0] - margin and abs(v) <= self.half[1] - margin

def seats_for(x: float, y: float, yaw: float) -> dict[str, TwinSeat]:
    c, s = (math.cos(yaw), math.sin(yaw))
    out = {}
    for sid, e in facts()['seats_at_origin'].items():
        lx, ly = e['xy']
        out[sid] = TwinSeat(sid, e['kind'], (x + c * lx - s * ly, y + s * lx + c * ly), e['floor_z'], e['top_z'], yaw, e['diameter'], e['chamfer'], e['across_flats'], e['flat_normal_yaw'] + yaw if e['kind'] == 'hex_pocket' else 0.0, tuple(e['half']), e['intended_part'])
    return out

@dataclass(frozen=True)
class Goal:
    part: str
    seat: str = ''
    on: str = ''
    pose: str = ''

def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])

def _quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
_HEAD_UP_QUAT = (math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0)
_HEAD_DOWN_QUAT = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)

def _frame(x: np.ndarray, hint: np.ndarray) -> np.ndarray:
    x = x / np.linalg.norm(x)
    y = hint - x * (x @ hint)
    if np.linalg.norm(y) < 1e-06:
        y = np.cross(x, [0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.cross(x, [1.0, 0.0, 0.0])
    y = y / np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])

def part_rotation(kit_id: str, axis, keypoints: dict | None=None) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    if kit_id.startswith('bolt'):
        y = np.cross([0.0, 0.0, 1.0], a)
        if np.linalg.norm(y) < 1e-06:
            y = np.array([0.0, 1.0, 0.0])
        y = y / np.linalg.norm(y)
        return np.column_stack([a, y, np.cross(a, y)])
    keypoints = keypoints or {}
    if 'flat' in keypoints and 'centre' in keypoints:
        xdir = np.asarray(keypoints['flat'], float) - np.asarray(keypoints['centre'], float)
    elif abs(a[2]) < 0.7:
        xdir = np.array([0.0, 0.0, 1.0])
    else:
        xdir = np.array([1.0, 0.0, 0.0])
    xdir = xdir - a * (a @ xdir)
    if np.linalg.norm(xdir) < 1e-06:
        xdir = np.cross(a, [0.0, 1.0, 0.0])
    xdir = xdir / np.linalg.norm(xdir)
    return np.column_stack([xdir, np.cross(a, xdir), a])

class EstimatedScene:

    def __init__(self, est) -> None:
        fx = est.fixture or {}
        pos, yaw = (fx.get('pos', [0.594, 0.009, 0.0]), float(fx.get('yaw', -math.pi / 2)))
        self.fixture_pose = (float(pos[0]), float(pos[1]), yaw)
        self.seats = seats_for(*self.fixture_pose)
        self._parts: dict[str, tuple[TwinPart, np.ndarray, np.ndarray]] = {}
        self._conf: dict[str, float] = {}
        self._index_names: dict[int, str] = {}
        counts: dict[str, int] = {}
        for i, p in enumerate(est.parts):
            kit = p.kit_id
            if kit not in facts()['kit']:
                continue
            counts[kit] = counts.get(kit, 0) + 1
            name = kit if counts[kit] == 1 else f'{kit}#{counts[kit]}'
            self._index_names[i] = name
            self._parts[name] = (kit_part(kit), np.asarray(p.pos, float), part_rotation(kit, p.axis, p.keypoints))
            self._conf[name] = float(getattr(p, 'conf', 1.0) or 0.0)
        self.set_targets(est.targets)

    def set_targets(self, targets, index_names: dict | None=None) -> None:
        idx = self._index_names if index_names is None else index_names

        def best(kit: str, taken: set, skip: str='') -> str | None:
            cands = [n for n in self._parts if n.split('#')[0] == kit and n not in taken and (n != skip)]
            return max(cands, key=lambda n: self._conf[n]) if cands else None

        def exact(i, kit: str) -> str | None:
            name = idx.get(int(i)) if i is not None else None
            return name if name in self._parts and name.split('#')[0] == kit else None
        picked, used, by_kit = ([], set(), {})
        for t in targets or []:
            seat, kit = (str(t.get('seat') or ''), str(t.get('kit_id')))
            name = exact(t.get('part_index'), kit)
            if name is None or name in used:
                name = best(kit, used)
            if name is None or (seat and seat not in self.seats):
                continue
            used.add(name)
            by_kit.setdefault(kit, name)
            picked.append((name, seat, t))
        goals = []
        for name, seat, t in picked:
            on_kit, on = (str(t.get('on') or ''), '')
            if on_kit:
                on = exact(t.get('on_index'), on_kit)
                if on is None or on == name:
                    on = by_kit.get(on_kit) if by_kit.get(on_kit) != name else None
                on = on or best(on_kit, set(), skip=name) or ''
            if not seat and (not on):
                continue
            goals.append(Goal(part=name, seat=seat, on=on, pose=str(t.get('pose') or '')))
        self.goals = tuple(goals)
        self.targets_wanted = len(list(targets or []))

    def reclassify(self, name: str, kit: str, pos, rot) -> str:
        del self._parts[name]
        self._conf.pop(name, None)
        new, k = (kit, 1)
        while new in self._parts:
            k += 1
            new = f'{kit}#{k}'
        self._parts[new] = (kit_part(kit), np.asarray(pos, float), np.asarray(rot, float))
        self._conf[new] = 0.95
        return new

    def add(self, kit: str, pos, rot, conf: float=0.8) -> str:
        name, k = (kit, 1)
        while name in self._parts:
            k += 1
            name = f'{kit}#{k}'
        self._parts[name] = (kit_part(kit), np.asarray(pos, float), np.asarray(rot, float))
        self._conf[name] = conf
        return name

    def on_table(self, xy, margin: float=0.05) -> bool:
        x0, y0, yaw = self.fixture_pose
        c, s_ = (math.cos(-yaw), math.sin(-yaw))
        dx, dy = (float(xy[0]) - x0, float(xy[1]) - y0)
        fx, fy = (c * dx - s_ * dy, s_ * dx + c * dy)
        seats = facts()['seats_at_origin'].values()
        lo = [min((v['xy'][i] - v['half'][i] for v in seats)) - margin for i in (0, 1)]
        hi = [max((v['xy'][i] + v['half'][i] for v in seats)) + margin for i in (0, 1)]
        on_fixture = lo[0] < fx < hi[0] and lo[1] < fy < hi[1]
        return 0.4 < xy[0] < 0.95 and -0.58 < xy[1] < 0.4 and (not on_fixture)

    def drop(self, name: str) -> None:
        self._parts.pop(name, None)
        self._conf.pop(name, None)

    def part_names(self) -> list[str]:
        return list(self._parts)

    def part_spec(self, name: str) -> TwinPart:
        return self._parts[name][0]

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        _, pos, rot = self._parts[name]
        return (pos.copy(), rot.copy())

    def bolt_points(self, name: str) -> dict[str, np.ndarray]:
        part, pos, rot = self._parts[name]
        axis = rot[:, 0]
        return {'head': pos + axis * part.head_local_x, 'under_head': pos + axis * part.under_head_x, 'tip': pos + axis * part.tip_x, 'axis': axis, 'centre': pos.copy()}

    def seat(self, seat_id: str) -> TwinSeat:
        return self.seats[seat_id]

    def obstacle_xy(self) -> list[np.ndarray]:
        return [pos[:2].copy() for _, pos, _ in self._parts.values()]

    @staticmethod
    def head_sink(part: TwinPart, seat: TwinSeat) -> float:
        corner = part.across_flats / math.sqrt(3.0)
        return float(np.clip(seat.radius + seat.chamfer - corner, 0.0, seat.chamfer))

    def seated_pose(self, goal, slot: int=0, slots: int=1) -> tuple[np.ndarray, np.ndarray]:
        part = self.part_spec(goal.part)
        if not goal.seat:
            under = self.bolt_points(goal.on)['under_head']
            return (np.array([under[0], under[1], under[2] + 0.5 * part.thickness]), np.array([1.0, 0.0, 0.0, 0.0]))
        seat = self.seats[goal.seat]
        if seat.kind == 'hole_vertical' and part.shape == 'washer':
            return (np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness]), _yaw_quat(seat.yaw))
        if seat.kind == 'hole_vertical':
            rest = seat.top_z + self.part_spec(goal.on).thickness if goal.on else seat.top_z - self.head_sink(part, seat)
            return (np.array([seat.xy[0], seat.xy[1], rest - part.under_head_x]), np.array(_HEAD_UP_QUAT))
        if seat.kind == 'hex_pocket':
            yaw = seat.flat_normal_yaw - math.pi / 2 + math.pi / 6
            return (np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.5 * part.thickness]), _yaw_quat(yaw))
        v = -seat.half[1] + (slot + 0.5) * 2 * seat.half[1] / slots
        xy = seat.world((0.0, v))
        if goal.pose == 'standing':
            z = seat.floor_z + 0.5 * (part.length + part.head_height)
            return (np.array([xy[0], xy[1], z]), _quat_mul(_yaw_quat(seat.yaw), np.array(_HEAD_DOWN_QUAT)))
        yaw = (math.pi / 2 if part.shape == 'bolt' else 0.0) + seat.yaw
        return (np.array([xy[0], xy[1], seat.floor_z + part.lying_radius]), _yaw_quat(yaw))

class ArmEnv:
    TRACK = 0.6
    GRIP_RATE = 0.08

    def __init__(self, q0, gripper: float, fixture_pose: tuple[float, float, float]) -> None:
        import mujoco
        self.model = model()
        f = facts()
        self.ctrl_range = np.asarray(f['ctrl_range'], float)
        self._place_fixture(*fixture_pose)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = q0
        self.target = np.asarray(q0, float).copy()
        self.grip = float(gripper)
        self.grip_cmd = float(gripper)
        self.grip_floor = 0.0
        self.part_body: dict = {}
        fp = f.get('finger_poses') or []
        self._fingers = sorted(fp, key=lambda e: e['opening'])
        self._finger_ids = {n: self.model.body(n).id for n in (self._fingers[0]['bodies'] if self._fingers else {})}
        self._finger_at = None
        self._set_fingers()
        mujoco.mj_kinematics(self.model, self.data)

    def _set_fingers(self) -> None:
        if not self._fingers:
            return
        g = float(np.clip(self.grip, self._fingers[0]['opening'], self._fingers[-1]['opening']))
        if self._finger_at is not None and abs(g - self._finger_at) < 0.0001:
            return
        hi = next((i for i, e in enumerate(self._fingers) if e['opening'] >= g), len(self._fingers) - 1)
        lo = max(hi - 1, 0)
        e0, e1 = (self._fingers[lo], self._fingers[hi])
        w = 0.0 if hi == lo else (g - e0['opening']) / max(e1['opening'] - e0['opening'], 1e-09)
        for name, bid in self._finger_ids.items():
            p0, q0 = (np.asarray(v, float) for v in e0['bodies'][name])
            p1, q1 = (np.asarray(v, float) for v in e1['bodies'][name])
            if q0 @ q1 < 0:
                q1 = -q1
            q = (1 - w) * q0 + w * q1
            self.model.body_pos[bid] = (1 - w) * p0 + w * p1
            self.model.body_quat[bid] = q / np.linalg.norm(q)
        self._finger_at = g

    def _place_fixture(self, x: float, y: float, yaw: float) -> None:
        f = facts()
        e, b = (f['fixture_pose_of_export'], f['fixture_body_of_export'])
        ce, se = (math.cos(-e['yaw']), math.sin(-e['yaw']))
        dx, dy = (b['pos'][0] - e['x'], b['pos'][1] - e['y'])
        lx, ly = (ce * dx - se * dy, se * dx + ce * dy)
        c, s = (math.cos(yaw), math.sin(yaw))
        fid = self.model.body('fixture').id
        self.model.body_pos[fid] = [x + c * lx - s * ly, y + s * lx + c * ly, b['pos'][2]]
        self.model.body_quat[fid] = _quat_mul(_yaw_quat(yaw - e['yaw']), np.asarray(b['quat'], float))

    def gripper_opening(self) -> float:
        return self.grip

    def _gripper_blocked(self) -> bool:
        import mujoco
        if not hasattr(self, '_grip_geoms'):
            m = self.model
            self._grip_geoms = {g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('gripper/')}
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
        if os.environ.get('RC_TWIN_BLOCK', '0') == '1' and self._gripper_blocked():
            self.data.qpos[:6] = before
        self.grip_cmd = float(gripper)
        self.grip += float(np.clip(self.grip_cmd - self.grip, -self.GRIP_RATE, self.GRIP_RATE))
        if self.grip_cmd < self.grip_floor:
            self.grip = max(self.grip, self.grip_floor)
        self._set_fingers()
        mujoco.mj_kinematics(self.model, self.data)

def _expert_class():
    here = Path(__file__).resolve().parent.parent / 'data'
    if (here / 'scene.py').is_file() and str(here) not in sys.path:
        sys.path.append(str(here))
    if os.environ.get('RC_MOTION', '0') not in ('0', '', 'off', 'no'):
        try:
            from data.motion import FastExpert
            return FastExpert
        except ImportError as exc:
            _log(f'data/motion.py is not importable ({exc}); using the plain expert')
    try:
        from data.expert import Expert
    except ImportError as exc:
        raise RuntimeError(f'data/expert.py is not importable: {exc}') from exc
    return Expert

def _log(msg: str) -> None:
    print(f'[sim2real] twin: {msg}', flush=True)

class _Feed:

    def __init__(self, goals) -> None:
        self.goals, self.index, self.finished = (list(goals), -1, False)

    def __iter__(self):
        return self

    def __next__(self):
        self.index += 1
        if self.index >= len(self.goals):
            self.finished = True
            raise StopIteration
        return self.goals[self.index]
LOOK, SURVEY, RESCAN, VERIFY, SEARCH = ('LOOK', 'SURVEY', 'RESCAN', 'VERIFY', 'SEARCH')
_ORDER_WORDS = re.compile('\\b(first|firstly|then|before|after|afterwards?|finally|next|once|last|lastly|followed by|start with|begin with|only when|only after)\\b', re.I)

class TwinPlanner:
    closed_loop = True
    chunk = int(os.environ.get('RC_TWIN_CHUNK', '1'))

    def __init__(self, obs: dict, est, resume: bool=False) -> None:
        p = obs['proprio']
        self.scene = EstimatedScene(est)
        self.instruction = str(obs.get('instruction') or '')
        self.image_targets = list(getattr(est, 'image_targets', None) or est.targets or [])
        self._reread = getattr(est, 'reread_goals', None)
        self.ambiguous = any((t.get('ambiguous') for t in est.targets or []))
        if not self.scene._parts:
            raise RuntimeError(f'no parts in the estimate (targets {est.targets})')
        self.env = ArmEnv(np.asarray(p['joint_pos'], float), float(p.get('gripper', 1.0)), self.scene.fixture_pose)
        self.expert = _expert_class()(self.env, scene=self.scene, trust_planned_grasp=True)
        if os.environ.get('RC_TWIN_MEASURE_GRASP', '1') == '1':
            self._measure_grasps()
        self.look = os.environ.get('RC_TWIN_LOOK', 'auto').lower()
        self._goals = list(self.scene.goals)
        self._pending_look: tuple | None = None
        self.looks: list[str] = []
        self.done_goals: list[str] = []
        self.failed_goals: list[str] = []
        if self.look not in ('0', 'off', 'no'):
            self._look_after_lay_down()
            self._look_after_lay_nut()
        self._estimate = getattr(est, 'estimate_again', None)
        self._net = getattr(est, 'estimator', None)
        self._q_home = np.asarray(obs.get('_home') or p['joint_pos'], float).copy()
        self._redo_goals: list | None = None
        self._verdict: str | None = None
        self._look_ok: bool | None = None
        self._seen: dict[str, np.ndarray] = {}
        self._doubtful: set[str] = set()
        self._surveyed: set[str] = set()
        self._placed: set[str] = set()
        self._reclass: tuple | None = None
        self._cut = False
        self._resuming = False
        self.ordered = bool(_ORDER_WORDS.search(self.instruction))
        self._pressed: set[str] = set()
        self._targets0 = [{k: v for k, v in t.items() if k not in ('part_index', 'on_index')} for t in est.targets or []]
        self._wanted = collections.Counter((str(t.get('kit_id')).split('_')[0] for t in est.targets or []))
        self._found: set[str] = set()
        self._views: list | None = None
        self._replans = 0
        self._kinds_before: collections.Counter = collections.Counter()
        self._goals_before: tuple = ()
        if not self.scene.goals and self._reread is not None:
            self._replan_goals()
        self.gen = self._resume() if resume else self._run()
        self.done = False
        self._last_grip = float(p.get('gripper', 1.0))

    def _measure_grasps(self) -> None:
        ex = self.expert
        closed = getattr(sys.modules[type(ex).__module__], 'CLOSED', 0.0)
        orig = ex.gripper

        def gripper(value, *args, **kwargs):
            yield from orig(value, *args, **kwargs)
            if value == closed and ex.held is not None:
                name = ex.held[0]
                palm, prot = ex.fk(ex.env.data.qpos[:6])
                pos, rot = self.scene.part_pose(name)
                ex.held = (name, prot.T @ rot, prot.T @ (pos - palm))
        ex.gripper = gripper
        held_rel = ex._held_rel

        def rolled(name):
            r_rel, p_rel = held_rel(name)
            try:
                part, _, rot = self.scene._parts[name]
                if part.shape == 'nut' and abs(float(rot[2, 2])) < 0.7:
                    g, af = (self.env.grip, part.across_flats)
                    on_flats = abs(g - self.opening_for(af)) < abs(g - self.opening_for(af * 2 / math.sqrt(3.0)))
                    _log(f"{name} on edge in the hand: opening {g:.3f} = across {('flats: rolled 30 deg' if on_flats else 'corners: as gripped')}")
                    if on_flats and os.environ.get('RC_TWIN_NUT_ROLL', '0') == '1':
                        c, s_ = (math.cos(math.pi / 6), math.sin(math.pi / 6))
                        r_rel = r_rel @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
            except Exception as exc:
                _log(f'nut roll check skipped ({exc!r})')
            return (r_rel, p_rel)
        ex._held_rel = rolled

    def _run(self):
        ex = self.expert
        yield from self._survey_uncertain()
        yield from self._complete_goal_set()
        self._goals = list(self.scene.goals)
        yield from self._do_goals(list(self.scene.goals))
        yield from self._redo_unfinished()
        while True:
            yield {'values': [0.0] * 6, 'gripper': ex.grip}

    def _survey_uncertain(self):
        if not self._needs_survey():
            return
        self._kinds_before = collections.Counter((n.split('_')[0] for n in self.scene._parts))
        self._goals_before = tuple(self.scene.goals)
        for name in self._uncertain():
            try:
                yield from self._survey(name)
            except Exception as exc:
                _log(f'survey of {name} skipped ({exc!r})')
        self._replan_goals()

    def _resume(self):
        ex = self.expert
        self._resuming = True
        try:
            yield from self._rescan_from_home(0)
        except Exception as exc:
            _log(f'resume: going back to the start view failed ({exc!r})')
        self._resuming = False
        at_seat = lambda g: g.part in self.scene._parts and self._at_seat(self.scene, g)
        self._placed.update((g.part for g in self.scene.goals if at_seat(g)))
        _log(f"resume: at their seats {sorted(self._placed)}; goals {[(g.part, g.seat or 'on ' + g.on) for g in self.scene.goals]}")
        yield from self._survey_uncertain()
        yield from self._complete_goal_set()
        self._goals = list(self.scene.goals)
        yield from self._do_goals([g for g in self._goals if g.part not in self._placed and (not at_seat(g))])
        yield from self._redo_unfinished()
        while True:
            yield {'values': [0.0] * 6, 'gripper': ex.grip}

    def _do_goals(self, todo: list, strict: bool=False):
        ex = self.expert
        tries: dict = {}
        while todo:
            goal = todo.pop(0)
            feed = _Feed([goal])
            self.scene.goals = feed
            what = f"{goal.part} -> {goal.seat or 'on ' + goal.on}"
            try:
                if goal.on and (not goal.seat) and (self.look not in ('0', 'off', 'no')):
                    if (yield from self._to_look(goal.on)):
                        yield (LOOK, goal.on)
                self._look_ok = None
                self._reclass = None
                if (strict or self._wants_look(goal)) and (yield from self._to_look(goal.part)):
                    yield (LOOK, goal.part)
                if self._reclass is not None and (not strict) and (self._replans < 4):
                    todo[:] = [g for g in self._apply_reclass() if tries.get(g, 0) < 2]
                    continue
                if (strict or goal.part in self._found) and (not self._look_ok):
                    _log(f"{('redo ' if strict else '')}{what}: the close look did not confirm the part; left alone")
                    continue
                yield from self._lay_on_edge_nut(goal.part)
                gen = ex.actions()
                while True:
                    a = next(gen)
                    if feed.finished and (not np.any(np.asarray(a['values'], float))):
                        break
                    yield a
                self.done_goals.append(what)
                self._placed.add(goal.part)
                if self.ordered and todo and (not strict) and self._is_pocket_nut(goal) and (os.environ.get('RC_TWIN_VERIFY', '1') != '0'):
                    try:
                        yield from self._press_nut(goal)
                        self._pressed.add(goal.part)
                    except Exception as exc:
                        _log(f'press {goal.part} before the next goal: {exc!r}')
            except Exception as exc:
                tries[goal] = tries.get(goal, 0) + 1
                again = tries[goal] < 2
                _log(f"goal {what} failed ({exc!r}); {('trying it once more' if again else 'giving it up')}")
                self.failed_goals.append(what)
                yield from self._recover()
                if again:
                    todo.insert(0, goal)

    def _lay_on_edge_nut(self, name: str):
        if os.environ.get('RC_TWIN_LAY_NUTS', '0') != '1':
            return
        ex = self.expert
        for _ in range(2):
            part, _, rot = self.scene._parts[name]
            if part.shape != 'nut' or abs(float(rot[2, 2])) > 0.7 or part.across_flats <= 0.04:
                return
            yield from ex.lay_nut_flat(name)

    def _look_after_lay_nut(self) -> None:
        ex = self.expert
        orig = getattr(ex, 'lay_nut_flat', None)
        if orig is None:
            return

        def lay_nut_flat(name, *args, **kwargs):
            yield from orig(name, *args, **kwargs)
            for _ in range(10):
                yield {'values': [0.0] * 6, 'gripper': ex.grip}
            if (yield from self._to_look(name)):
                yield (LOOK, name)
        ex.lay_nut_flat = lay_nut_flat
    SETTLE_STEPS = 24
    MAX_REDO = 2

    def _redo_unfinished(self):
        ex = self.expert
        if os.environ.get('RC_TWIN_VERIFY', '1') == '0':
            return
        hold = lambda: {'values': [0.0] * 6, 'gripper': ex.grip}
        for round_ in range(self.MAX_REDO):
            for _ in range(self.SETTLE_STEPS):
                yield hold()
            nuts = [g for g in self._goals if g.seat and g.part in self.scene._parts and (self.scene.seats[g.seat].kind == 'hex_pocket') and (self.scene.part_spec(g.part).shape == 'nut')]
            _log(f'verify {round_ + 1}: the episode is still running after the plan; pocket nuts {[g.part for g in nuts]}')
            if round_ == 0 and nuts:
                for g in nuts:
                    if g.part in self._pressed:
                        continue
                    try:
                        yield from self._press_nut(g)
                    except Exception as exc:
                        _log(f'press {g.part}: {exc!r}')
                for _ in range(self.SETTLE_STEPS):
                    yield hold()
            redo = []
            for g in nuts:
                try:
                    self._verdict = None
                    if (yield from self._to_look_at(self.scene.seats[g.seat].xy, None)):
                        yield (VERIFY, g)
                    if self._verdict == 'off':
                        redo.append(g)
                except Exception as exc:
                    _log(f'verify {g.part}: {exc!r}')
            if redo:
                yield from self._do_goals(redo)
                continue
            if os.environ.get('RC_TWIN_REDO', '1') == '0' or self._estimate is None:
                return
            try:
                yield from self._rescan_from_home(round_)
            except Exception as exc:
                _log(f'redo: going back to the start view failed ({exc!r})')
                return
            todo = list(self._redo_goals or [])
            if not todo:
                return
            yield from self._do_goals(todo, strict=True)

    def _rescan_from_home(self, round_: int):
        ex = self.expert
        E = sys.modules[type(ex).__module__]
        yield from ex.gripper(E.OPEN)
        palm, prot = ex.fk(self.env.target)
        if palm[2] < E.SAFE_Z - 0.01:
            yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
        yield from ex.move_q(self._q_home)
        yield from ex.settle()
        flush = getattr(ex, '_flush', None)
        if flush is not None:
            yield from flush()
        for _ in range(4):
            yield {'values': [0.0] * 6, 'gripper': ex.grip}
        self._redo_goals = None
        yield (RESCAN, round_ + 1)

    def _pad_reach(self) -> float:
        import mujoco
        m, d = (self.env.model, self.env.data)
        mujoco.mj_kinematics(m, d)
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')
        palm, R = (d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3))
        reach = 0.0
        for g in range(m.ngeom):
            if 'pad' not in (m.geom(g).name or '') or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            c, Rg, h = (d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g])
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        reach = max(reach, float(R[:, 2] @ (c + Rg @ (h * [sx, sy, sz]) - palm)))
        return reach if reach > 0.03 else 0.095

    def _is_pocket_nut(self, goal) -> bool:
        return bool(goal.seat) and goal.part in self.scene._parts and (goal.seat in self.scene.seats) and (self.scene.seats[goal.seat].kind == 'hex_pocket') and (self.scene.part_spec(goal.part).shape == 'nut')

    def _press_nut(self, goal):
        ex = self.expert
        E = sys.modules[type(ex).__module__]
        part, seat = (self.scene.part_spec(goal.part), self.scene.seats[goal.seat])
        tpos, quat = self.scene.seated_pose(goal)
        yaw = 2.0 * math.atan2(float(quat[3]), float(quat[0])) + math.pi / 6
        rot = E._top_down(ex._yaw_near(yaw))
        width = min(part.hole + 0.006, part.across_flats - 0.014)
        yield from ex.gripper(self.opening_for(width), 4)
        top = seat.floor_z + part.thickness + 0.001
        low = np.array([seat.xy[0], seat.xy[1], top + self._pad_reach()])
        high = low + np.array([0.0, 0.0, 0.06])
        yield from ex.rise()
        yield from ex.move(high, rot)
        yield from ex.line(low, rot, 0.004)
        for _ in range(6):
            yield {'values': [0.0] * 6, 'gripper': ex.grip}
        yield from ex.line(high, rot, 0.012)
        _log(f'press {goal.part}: pads to {1000.0 * top:.1f} mm over {goal.seat}')
        self.looks.append(f'press {goal.part}')

    def _verify_at_seat(self, obs: dict, goal) -> None:
        self._verdict = 'unknown'
        try:
            from .estimator import decode_image
            from .wrist_look import measure_part
            name = goal.part
            part, _, _ = self.scene._parts[name]
            seat = self.scene.seats[goal.seat]
            zc = seat.top_z + 0.5 * part.thickness - 0.004
            dims = dict(shape='nut', across_flats=part.across_flats, thickness=2.0 * zc, length=0.0, head_height=0.0, outer_diameter=0.0)
            why: list = []
            m = measure_part(decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], part.part_id, dims, np.asarray(seat.xy, float), 'flat', why=why)
            if m is None:
                self._verdict = 'missing'
                _log(f"verify {name}: not seen at {goal.seat} ({'; '.join(map(str, why[-2:]))})")
                return
            off = float(np.hypot(m['pos'][0] - seat.xy[0], m['pos'][1] - seat.xy[1]))
            _, quat = self.scene.seated_pose(goal)
            want = 2.0 * math.atan2(float(quat[3]), float(quat[0]))
            step = math.pi / 3
            turn = None if 'flat_yaw' not in m else (m['flat_yaw'] - want + step / 2) % step - step / 2
            bad = off > 0.0045 or (turn is not None and abs(turn) > math.radians(8))
            self._verdict = 'off' if bad else 'seated'
            _log(f'verify {name} at {goal.seat}: {1000.0 * off:.1f} mm from the axis' + ('' if turn is None else f', flats {math.degrees(turn):+.0f} deg') + f' -> {self._verdict}')
            if bad:
                yaw = want + (turn or 0.0)
                c, s_ = (math.cos(yaw), math.sin(yaw))
                self.scene._parts[name] = (part, np.array([m['pos'][0], m['pos'][1], seat.top_z + 0.5 * part.thickness]), np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]))
                self.looks.append(f'verify {name}: off')
        except Exception as exc:
            _log(f'verify {goal.part} failed ({exc!r})')

    def _rescan(self, obs: dict, round_: int) -> None:
        try:
            est = self._estimate(obs)
            if est is None:
                return
            x, y, yaw = self.scene.fixture_pose
            est.fixture = {**(est.fixture or {}), 'pos': [x, y, 0.0], 'yaw': yaw}
            if self._resuming:
                est.targets = [dict(t) for t in self._targets0]
            new = EstimatedScene(est)
            left = [g for g in new.goals if not self._at_seat(new, g) and new._conf.get(g.part, 0.0) >= self.MIN_CONF]
            _log(f"redo {round_}: the episode is still running; parts {[(n, [round(float(v), 3) for v in new._parts[n][1][:2]]) for n in new._parts]}; not at their seats: {[(g.part, g.seat or 'on ' + g.on) for g in left]}")
            if not left and (not self._resuming):
                return
            self.scene = new
            self.expert.scene = new
            self.expert.held = None
            self._seen, self._doubtful, self._surveyed, self._found = ({}, set(), set(), set())
            self.image_targets = list(getattr(est, 'image_targets', None) or est.targets or [])
            self._reread = getattr(est, 'reread_goals', None)
            if self._resuming:
                self.image_targets, self._reread = ([dict(t) for t in self._targets0], None)
            self._redo_goals = left
            self.looks.append(f'redo {round_}: {len(left)} goals')
        except Exception as exc:
            _log(f'redo {round_}: estimate failed ({exc!r})')

    @staticmethod
    def _at_seat(scene, goal) -> bool:
        pos = scene.part_pose(goal.part)[0]
        if not goal.seat:
            return bool(goal.on) and float(np.linalg.norm(pos[:2] - scene.part_pose(goal.on)[0][:2])) < 0.03
        seat = scene.seats[goal.seat]
        if seat.kind == 'tray':
            return bool(seat.in_tray(pos[:2]))
        return float(np.hypot(pos[0] - seat.xy[0], pos[1] - seat.xy[1])) < 0.035

    def _recover(self):
        ex = self.expert
        E = sys.modules[type(ex).__module__]
        try:
            held = ex.held
            if held is not None and self.env.grip < 0.9:
                name, _, p_rel = held
                part = self.scene.part_spec(name)
                palm, prot = ex.fk(self.env.target)
                spot = ex.free_spot((palm + prot @ p_rel)[:2])
                z = ex.reachable_z(spot, prot)
                if z is not None:
                    yield from ex.move(np.array([spot[0], spot[1], z]), prot)
                    low = part.footprint + 0.02 - float((prot @ p_rel)[2])
                    yield from ex.line(np.array([spot[0], spot[1], max(low, 0.08)]), prot, 0.01)
            yield from ex.gripper(E.OPEN)
            palm, prot = ex.fk(self.env.target)
            if palm[2] < E.SAFE_Z - 0.01:
                yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
        except Exception as exc:
            _log(f'recover: {exc!r}; opening where the hand is')
            try:
                ex.grip = E.OPEN
                for _ in range(10):
                    yield {'values': [0.0] * 6, 'gripper': E.OPEN}
            except Exception:
                pass

    def _wants_look(self, goal) -> bool:
        if self.look in ('0', 'off', 'no'):
            return False
        if goal.part in self._found:
            return True
        if self.look == 'all' or not (goal.seat == 'tray' and (not goal.pose)):
            return True
        part = self.scene.part_spec(goal.part)
        _, R = self.scene.part_pose(goal.part)
        resting = abs(R[2, 0]) < 0.3 if part.shape == 'bolt' else abs(R[2, 2]) > 0.7
        same = sum((1 for n in self.scene.part_names() if self.scene.part_spec(n).part_id == part.part_id))
        return not resting or same > 1

    def _look_after_lay_down(self) -> None:
        ex = self.expert
        orig = ex.lay_down

        def lay_down(name, *args, **kwargs):
            yield from orig(name, *args, **kwargs)
            if (yield from self._to_look(name)):
                yield (LOOK, name)
        ex.lay_down = lay_down
    MIN_CONF = 0.8

    def _uncertain(self) -> list[str]:
        return [n for n, c in self.scene._conf.items() if c < self.MIN_CONF]

    def _needs_survey(self) -> bool:
        if os.environ.get('RC_TWIN_SURVEY', '1') == '0' or self.look in ('0', 'off', 'no') or (not self._uncertain()):
            return False
        goals = self.scene.goals
        low = set(self._uncertain())
        return not goals or self.ambiguous or len(goals) < getattr(self.scene, 'targets_wanted', len(goals)) or any((g.part in low or (g.on and g.on in low) for g in goals))
    FIT_OK = 0.1
    SURVEY_SHIFT = 0.06

    @staticmethod
    def _dims(d: dict) -> dict:
        return dict(shape=d['shape'], across_flats=d['across_flats'], thickness=d['thickness'], length=d['length'], head_height=d['head_height'], outer_diameter=d['outer_diameter'])

    def _fits(self, rgb, q, pos, R, why: list | None=None) -> list:
        from .wrist_look import _looks_like, _size_error, measure_part
        out = []
        for kit, d in facts()['kit'].items():
            dims = self._dims(d)
            m = measure_part(rgb, q, kit, dims, pos[:2], '', axis_hint=R[:, 0], why=why if why is not None else [], max_shift=self.SURVEY_SHIFT)
            if m is None or not _looks_like(m, dims):
                continue
            if d['shape'] == 'nut' and m['state'] == 'flat' and (float(m.get('hole', 0.0)) < 0.12):
                continue
            if m['state'] == 'lying' and (not 0.6 * d['across_flats'] <= 0.001 * m['blob_mm'][1] <= 1.5 * d['across_flats']):
                continue
            out.append((float(_size_error(m, dims)), kit, m))
        return sorted(out, key=lambda f: f[0] + float(f[2].get('shift_mm', 0.0)) / 2000.0)

    def _nothing_there(self, rgb, q, name: str) -> bool:
        from . import wrist_look as wl
        from .classical import gripper_mask
        from .fk import wrist_camera
        part, pos, _ = self.scene._parts[name]
        least = part.outer_diameter if part.shape == 'washer' else part.across_flats
        near = 0.02 + 0.5 * (part.length + part.head_height if part.shape == 'bolt' else least)
        cam = wrist_camera(q)
        for b in wl._blob_candidates(wl._mask(rgb, gripper_mask(rgb.shape[:2]), 45.0)):
            if b['edge']:
                continue
            pts = wl._plane_points(cam, b['u'], b['v'], 0.01)
            c = pts.mean(0)
            if float(np.linalg.norm(c - pos[:2])) > near:
                continue
            if any((n != name and n in self.scene._parts and (float(np.linalg.norm(xy - c)) < self.scene._parts[n][0].footprint + 0.01) for n, xy in self._seen.items())):
                continue
            _, _, _, along, across = wl._extent(pts)
            if max(float(np.ptp(along)), float(np.ptp(across))) >= 0.7 * least:
                return False
        return True

    @staticmethod
    def _top_width(part: TwinPart, state: str) -> float:
        if part.shape == 'washer':
            return part.outer_diameter
        return part.thickness if state == 'on_edge' else part.across_flats

    def _same_object(self, name: str, kit: str, m: dict) -> str | None:
        xy, w = (np.asarray(m['pos'][:2], float), self._top_width(kit_part(kit), m['state']))
        for n, at in self._seen.items():
            if n == name or n not in self.scene._parts:
                continue
            other, _, R = self.scene._parts[n]
            state = 'on_edge' if other.shape == 'nut' and abs(R[2, 2]) <= 0.7 else 'flat'
            if float(np.linalg.norm(at - xy)) < 0.45 * (w + self._top_width(other, state)):
                return n
        return None

    @staticmethod
    def _top_extent(part: TwinPart, state: str) -> float:
        if part.shape == 'bolt':
            return part.length + part.head_height if state == 'lying' else 1.155 * part.across_flats
        return part.outer_diameter if part.shape == 'washer' else 1.155 * part.across_flats

    @staticmethod
    def _rot_of(kit: str, m: dict) -> np.ndarray:
        if kit.startswith('bolt') or m['state'] == 'on_edge':
            return part_rotation(kit, m['axis'])
        yaw = m.get('flat_yaw', 0.0)
        c, s_ = (math.cos(yaw), math.sin(yaw))
        return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])

    def _survey_part(self, obs: dict, name: str) -> None:
        try:
            from .estimator import decode_image
            self._surveyed.add(name)
            if name not in self.scene._parts:
                return
            part, pos, R = self.scene._parts[name]
            rgb, q = (decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'])
            why: list = []
            believed = self._top_extent(part, 'lying' if abs(R[2, 0]) <= 0.3 else 'standing')
            sure = self.scene._conf.get(name, 1.0) >= self.MIN_CONF
            fits = []
            for err, kit, m in self._fits(rgb, q, pos, R, why):
                size = self._top_extent(kit_part(kit), m['state'])
                if err > self.FIT_OK or 0.001 * float(m.get('shift_mm', 0.0)) > 0.5 * size + 0.005:
                    continue
                if sure and kit != part.part_id and (size < 0.6 * believed):
                    continue
                fits.append((err, kit, m))
            if not fits:
                if any(('cut by the image border' in str(w) for w in why)) and (not self._cut):
                    self._cut = True
                    _log(f'survey {name}: the blob there is cut by the image border')
                    return
                if self.scene._conf.get(name, 1.0) < self.MIN_CONF and self._nothing_there(rgb, q, name):
                    self._doubtful.add(name)
                    _log(f'survey {name}: nothing there that could be a {part.part_id}; doubtful')
                else:
                    _log(f'survey {name}: no kit class fits the blob there; kept as {part.part_id}')
                return
            err, kit, m = fits[0]
            own = next((f for f in fits if f[1] == part.part_id), None)
            if own is not None and own[0] <= err + 0.03:
                err, kit, m = own
            if part.shape == 'bolt' and (not kit.startswith('bolt')) and (m['state'] != 'flat'):
                _log(f"survey {name}: looks like {kit} ({m['state']}, blob {m['blob_mm']} mm) but kept as {part.part_id}: no hexagon or hole")
                return
            xy = np.asarray(m['pos'][:2], float)
            same = self._same_object(name, kit, m)
            if same is not None:
                self.scene.drop(name)
                _log(f'survey {name}: what is there is {same}, already measured: dropped (one part reported twice)')
                self.looks.append(f'survey {name}: is {same}')
                return
            new = self.scene.reclassify(name, kit, m['pos'], self._rot_of(kit, m))
            self._seen[new] = xy
            _log(f"survey {name}: {kit} ({m['state']}, blob {m['blob_mm']} mm, size {100 * err:.0f}% off) -> {new}")
            self.looks.append(f'survey {name} -> {new}')
        except Exception as exc:
            _log(f'survey of {name} failed ({exc!r}); kept the estimate')

    def _read(self, names: list) -> tuple:
        from types import SimpleNamespace
        from .scene import part_state
        parts = []
        for name in names:
            part, pos, rotation = self.scene._parts[name]
            state = part_state(part.part_id, rotation[:, 0]) if part.shape == 'bolt' else ''
            parts.append(SimpleNamespace(kit_id=part.part_id, pos=pos.tolist(), state=state, conf=self.scene._conf.get(name, 1.0), confirmed=name in self._seen))
        return (self._reread(parts), parts)

    def _replan_goals(self) -> None:
        scene = self.scene
        names = list(scene._parts)
        targets, index_names = (self.image_targets, {})
        try:
            if self._reread is not None:
                targets, parts = self._read(names)
                sure = [n for n in names if n not in self._doubtful]
                if len(sure) < len(names):
                    usable = lambda ts, ps: sum((1 for t in ts if any((p.kit_id == t.get('kit_id') for p in ps))))
                    t2, p2 = self._read(sure)
                    if t2 and usable(t2, p2) >= usable(targets, parts):
                        gone = [n for n in names if n in self._doubtful]
                        _log(f'goals: read without {gone} (nothing where the estimate had them)')
                        for n in gone:
                            scene.drop(n)
                        names, targets, parts = (sure, t2, p2)
                for i, (n, p) in enumerate(zip(names, parts)):
                    if p.kit_id != scene._parts[n][0].part_id and p.kit_id in facts()['kit']:
                        conf = scene._conf.get(n, 1.0)
                        new = scene.reclassify(n, p.kit_id, scene._parts[n][1], scene._parts[n][2])
                        scene._conf[new] = conf
                        n = new
                    index_names[i] = n
        except Exception as exc:
            _log(f'goals after the survey: re-read failed ({exc!r}); goal-view targets')
            targets, index_names = (self.image_targets, {})
        after = collections.Counter((n.split('_')[0] for n in scene._parts))
        lost = [k for k, n in self._kinds_before.items() if after.get(k, 0) < 2 <= n and re.search(f'\\b{k}s\\b', self.instruction.lower())]
        if lost and self._goals_before:
            keep = tuple((g for g in self._goals_before if g.part in scene._parts and (not g.on or g.on in scene._parts)))
            _log(f"goals after the survey: the text compares {lost} and fewer than two are left; keeping {[(g.part, g.seat or 'on ' + g.on) for g in keep]}")
            scene.goals = keep
            return
        scene.set_targets(targets, index_names)
        _log(f"goals after the survey: {[(g.part, g.seat or 'on ' + g.on, g.pose) for g in scene.goals]}")
    LOOK_BACK = 0.06

    def _survey(self, name: str):
        if name not in self.scene._parts:
            return
        self._cut = False
        if (yield from self._to_look_at(self.scene._parts[name][1][:2], None)):
            yield (SURVEY, name)
        if self._cut and name in self.scene._parts:
            if (yield from self._to_look_at(self.scene._parts[name][1][:2], None, back=self.LOOK_BACK)):
                yield (SURVEY, name)
        self._cut = False

    def _missing_kinds(self) -> set:
        named = {k for k in ('bolt', 'nut', 'washer') if re.search(f'\\b{k}s?\\b', self.instruction.lower())}
        have: collections.Counter = collections.Counter()
        for g in self.scene.goals:
            if g.part in self.scene._parts:
                have[self.scene.part_spec(g.part).shape] += 1
            if g.on and g.on in self.scene._parts:
                have[self.scene.part_spec(g.on).shape] += 0 if have[self.scene.part_spec(g.on).shape] else 1
        return {k for k in named if not have[k]} | {k for k in named if have[k] < self._wanted[k]}

    def _complete_goal_set(self):
        if os.environ.get('RC_TWIN_COMPLETE', '1') == '0' or self.look in ('0', 'off', 'no') or self._reread is None:
            return
        for _ in range(6):
            missing = self._missing_kinds()
            if not missing:
                return
            if self._views is None:
                self._views = self._plan_views()
            left = [n for n in self.scene._parts if n not in self._seen and n not in self._surveyed]
            self._kinds_before = collections.Counter((n.split('_')[0] for n in self.scene._parts))
            self._goals_before = tuple(self.scene.goals)
            try:
                if self._views:
                    _log(f'goals are missing for {sorted(missing)}: a wide look over the table')
                    if (yield from self._to_view(*self._views.pop(0))):
                        yield (SEARCH, tuple(sorted(missing)))
                elif left:
                    palm = self.expert.fk(self.env.target)[0]
                    name = min(left, key=lambda n: float(np.linalg.norm(self.scene._parts[n][1][:2] - palm[:2])))
                    _log(f'goals are missing for {sorted(missing)}: looking at {name}')
                    self._surveyed.add(name)
                    yield from self._survey(name)
                else:
                    return
            except Exception as exc:
                _log(f'completing the goals: look skipped ({exc!r})')
                continue
            self._replan_goals()

    def _plan_views(self, n: int=2) -> list:
        ex = self.expert
        from .fk import wrist_camera
        E = sys.modules[type(ex).__module__]
        grid = np.array([[x, y, 0.01] for x in np.arange(0.45, 0.93, 0.04) for y in np.arange(-0.54, -0.04, 0.04)])
        grid = grid[[self.scene.on_table(g[:2], 0.0) for g in grid]]
        cands = []
        for cx in (0.58, 0.7, 0.82):
            for cy in (-0.42, -0.3, -0.18):
                for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                    rot = E._top_down(yaw)
                    z = ex.reachable_z(np.array([cx, cy]), rot)
                    if z is None:
                        continue
                    q = next((q for q in (ex.ik(np.array([cx, cy, z]), rot, sd) for sd in ex._seeds()) if q is not None), None)
                    if q is None:
                        continue
                    uv, ok = wrist_camera(q).project(grid)
                    seen = ok & (uv[:, 0] > 30) & (uv[:, 0] < 610) & (uv[:, 1] > 30) & (uv[:, 1] < 205)
                    cands.append((seen, np.array([cx, cy, z]), rot))
        views, covered = ([], np.zeros(len(grid), bool))
        for _ in range(n):
            if not cands:
                break
            best = max(cands, key=lambda c: int(np.sum(c[0] & ~covered)))
            if int(np.sum(best[0] & ~covered)) < 4:
                break
            views.append((best[1], best[2]))
            covered |= best[0]
        _log(f'wide looks planned: {len(views)}, holding {int(covered.sum())} of {len(grid)} table points')
        return views

    def _to_view(self, target, rot):
        ex, env = (self.expert, self.env)
        E = sys.modules[type(ex).__module__]
        flush = getattr(ex, '_flush', None)
        if flush is not None:
            yield from flush()
        palm, prot = ex.fk(env.target)
        if palm[2] < E.SAFE_Z - 0.01:
            yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
        yield from ex.move(target, rot)
        yield from ex.settle()
        if flush is not None:
            yield from flush()
        return True

    def _search_view(self, obs: dict, kinds: tuple) -> None:
        try:
            from .classical import GOAL_KITS
            from .estimator import decode_image
            from .wrist_look import survey
            scene = self.scene
            kits = {k: self._dims(d) for k, d in facts()['kit'].items() if d['shape'] in kinds and k in GOAL_KITS}
            known = [p[1][:2] for p in scene._parts.values()]
            new = survey(decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], kits, known, inside=scene.on_table)
            for m in new:
                reach = 0.5 * self._top_extent(kit_part(m['kit_id']), m['state']) + 0.005
                for n in [n for n in scene._parts if n not in self._seen and n not in self._found]:
                    if float(np.linalg.norm(scene._parts[n][1][:2] - np.asarray(m['pos'][:2], float))) < reach:
                        _log(f"wide look: {n} lies on the {m['kit_id']} found there: the same object, dropped")
                        scene.drop(n)
                name = scene.add(m['kit_id'], m['pos'], self._rot_of(m['kit_id'], m))
                self._found.add(name)
                self.looks.append(f'found {name}')
            _log(f'wide look for {list(kinds)}: ' + (', '.join((f"{m['kit_id']} ({m['state']}) at {[round(float(v), 3) for v in m['pos'][:2]]}" for m in new)) or 'nothing new'))
        except Exception as exc:
            _log(f'wide look failed ({exc!r})')

    def _apply_reclass(self) -> list:
        name, kit, m = self._reclass
        self._reclass = None
        kinds = collections.Counter((n.split('_')[0] for n in self.scene._parts))
        new = self.scene.reclassify(name, kit, m['pos'], self._rot_of(kit, m))
        self._seen[new] = np.asarray(m['pos'][:2], float)
        self.looks.append(f'{name}: is {new}')
        return self._goals_again(kinds, tuple(self._goals))

    def _goals_again(self, kinds_before, goals_before) -> list:
        self._replans += 1
        self._kinds_before, self._goals_before = (kinds_before, goals_before)
        self._replan_goals()
        self._goals = list(self.scene.goals)
        return [g for g in self._goals if g.part not in self._placed]

    def _to_look_at(self, xy, yaw: float | None, back: float=0.0):
        ex, env = (self.expert, self.env)
        from .fk import wrist_camera
        E = sys.modules[type(ex).__module__]
        xy = np.asarray(xy, float)[:2]
        if yaw is None:
            _, r = ex.fk(env.target)
            yaw = math.atan2(r[1, 1], r[0, 1])
        rot = E._top_down(ex._yaw_near(yaw))
        z = ex.reachable_z(xy, rot)
        if z is None:
            return False
        q1 = next((q for q in (ex.ik(np.array([xy[0], xy[1], z]), rot, sd) for sd in ex._seeds()) if q is not None), None)
        if q1 is None:
            return False
        cam = wrist_camera(q1)
        off = cam.pos[:2] - xy
        if back:
            up = np.asarray(cam.R, float)[:2, 1]
            xy = xy + back * up / max(float(np.linalg.norm(up)), 1e-09)
        target = None
        for frac in (1.0, 0.6, 0.0):
            at = xy - frac * off
            zz = ex.reachable_z(at, rot)
            if zz is not None:
                target = np.array([at[0], at[1], zz])
                break
        if target is None:
            return False
        flush = getattr(ex, '_flush', None)
        if flush is not None:
            yield from flush()
        palm, prot = ex.fk(env.target)
        if palm[2] < E.SAFE_Z - 0.01:
            yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
        yield from ex.move(target, rot)
        yield from ex.settle()
        if flush is not None:
            yield from flush()
        return True

    def _to_look(self, name: str):
        ex, env = (self.expert, self.env)
        try:
            from .fk import wrist_camera
            E = sys.modules[type(ex).__module__]
            part = self.scene.part_spec(name)
            pos, R = self.scene.part_pose(name)
            if pos[2] > 0.08:
                return False
            if part.shape == 'bolt':
                ax = R[:, 0]
                yaw = math.atan2(ax[1], ax[0]) + math.pi / 2 if abs(ax[2]) < 0.95 else 0.0
            else:
                nrm = R[:, 2]
                yaw = math.atan2(R[1, 0], R[0, 0]) if abs(nrm[2]) > 0.7 else math.atan2(nrm[1], nrm[0]) + math.pi / 2
            rot = E._top_down(ex._yaw_near(yaw))
            z = ex.reachable_z(pos[:2], rot)
            if z is None:
                return False
            q1 = next((q for q in (ex.ik(np.array([pos[0], pos[1], z]), rot, sd) for sd in ex._seeds()) if q is not None), None)
            if q1 is None:
                return False
            off = wrist_camera(q1).pos[:2] - pos[:2]
            target = None
            for frac in (1.0, 0.6, 0.0):
                xy = pos[:2] - frac * off
                zz = ex.reachable_z(xy, rot)
                if zz is not None:
                    target = np.array([xy[0], xy[1], zz])
                    break
            if target is None:
                return False
            flush = getattr(ex, '_flush', None)
            if flush is not None:
                yield from flush()
            palm, prot = ex.fk(env.target)
            if palm[2] < E.SAFE_Z - 0.01:
                yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
            yield from ex.move(target, rot)
            yield from ex.settle()
            if flush is not None:
                yield from flush()
            return True
        except Exception as exc:
            _log(f'look at {name} skipped ({exc!r})')
            return False

    def _net_look(self, rgb, q, name: str) -> bool:
        if self._net is None or os.environ.get('RC_TWIN_NET_LOOK', '1') == '0':
            return False
        try:
            from .net_post import look as net_look
            part, pos, R = self.scene._parts[name]
            hint = [float(pos[0]), float(pos[1])]
            got = net_look(self._net, rgb, q, hint_xy=hint, kit_id=part.part_id, max_dist=0.08) or net_look(self._net, rgb, q, hint_xy=hint, kit_id=part.part_id, max_dist=0.15)
            if not got:
                _log(f'look at {name}: the network does not see it within 15 cm either')
                return False
            g = got[0]
            new_pos, state = (np.asarray(g['pos'], float), str(g.get('state') or ''))
            axis = np.asarray(g.get('axis') or [0.0, 0.0, 0.0], float)
            if part.shape == 'bolt':
                if state == 'lying':
                    axis = np.array([axis[0], axis[1], 0.0])
                    if np.linalg.norm(axis) < 1e-06:
                        axis = np.array([R[0, 0], R[1, 0], 0.0])
                elif state == 'standing':
                    axis = np.array([0.0, 0.0, -1.0 if R[2, 0] <= 0 else 1.0])
                elif np.linalg.norm(axis) < 1e-06:
                    axis = R[:, 0]
                rot = part_rotation(part.part_id, axis if np.linalg.norm(axis) > 1e-06 else R[:, 0])
            elif state == 'on_edge' and np.linalg.norm(axis[:2]) > 1e-06:
                rot = part_rotation(part.part_id, np.array([axis[0], axis[1], 0.0]))
            elif state == 'flat' and abs(R[2, 2]) <= 0.7:
                rot = np.eye(3)
            else:
                rot = R
            moved = 1000.0 * float(np.linalg.norm(new_pos[:2] - pos[:2]))
            self.scene._parts[name] = (part, new_pos, rot)
            self._seen[name] = new_pos[:2].copy()
            self._look_ok = True
            _log(f"look at {name}: network: {state}, moved {moved:.1f} mm (seen as {g.get('seen_as')}, conf {g.get('conf', 0):.2f})")
            self.looks.append(f'{name}: net {moved:.1f} mm')
            return True
        except Exception as exc:
            _log(f'look at {name}: network look failed ({exc!r})')
            return False

    def _look_part(self, obs: dict, name: str) -> None:
        try:
            from .estimator import decode_image
            from .wrist_look import measure_part
            part, pos, R = self.scene._parts[name]
            flat = part.shape != 'bolt' and abs(R[2, 2]) > 0.7
            state = ('lying' if abs(R[2, 0]) <= 0.3 else 'standing') if part.shape == 'bolt' else 'flat' if flat else 'on_edge'
            dims = dict(shape=part.shape, across_flats=part.across_flats, thickness=part.thickness, length=part.length, head_height=part.head_height, outer_diameter=part.outer_diameter)
            why: list = []
            rgb, q = (decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'])
            kits = {k: self._dims(d) for k, d in facts()['kit'].items()}
            m = measure_part(rgb, q, part.part_id, dims, pos[:2], state, axis_hint=R[:, 0], why=why, kits=kits)
            if m is not None and m.get('kit_id') not in (None, part.part_id):
                _log(f"look at {name}: its size says {m['kit_id']} (blob {m['blob_mm']} mm, errors {m.get('size_err')})")
                self._reclass, self._look_ok = ((name, m['kit_id'], m), False)
                return
            if m is None and self._net_look(rgb, q, name):
                return
            if m is None and part.shape == 'bolt' and (abs(R[2, 0]) > 0.3):
                h = R[:2, 0] / max(float(np.linalg.norm(R[:2, 0])), 1e-09)
                reach = 0.5 * (part.length + part.head_height)
                for sign in (1.0, -1.0):
                    m = measure_part(rgb, q, part.part_id, dims, pos[:2] + sign * reach * h, 'lying', axis_hint=np.array([h[0], h[1], 0.0]), why=why)
                    if m is not None:
                        break
            if m is None:
                _log(f"look at {name}: kept the estimate ({'; '.join(map(str, why[-2:]))})")
                self.looks.append(f'{name}: kept')
                self._look_ok = False
                return
            self._look_ok = True
            new_pos = np.asarray(m['pos'], float)
            if part.shape == 'bolt' or m['state'] == 'on_edge':
                rot = part_rotation(part.part_id, m['axis'])
            else:
                yaw = math.atan2(R[1, 0], R[0, 0])
                if 'flat_yaw' in m:
                    step = math.pi / 3
                    yaw += (m['flat_yaw'] - yaw + step / 2) % step - step / 2
                c, s_ = (math.cos(yaw), math.sin(yaw))
                rot = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
            self.scene._parts[name] = (part, new_pos, rot)
            self._seen[name] = new_pos[:2].copy()
            _log(f"look at {name}: {m['state']}, moved {m.get('shift_mm')} mm")
            self.looks.append(f"{name}: {m.get('shift_mm')} mm")
        except Exception as exc:
            _log(f'look at {name} failed ({exc!r}); kept the estimate')

    def _marker(self, obs: dict, marker: tuple) -> None:
        self._debug_frame(obs, marker)
        {SURVEY: self._survey_part, RESCAN: self._rescan, VERIFY: self._verify_at_seat, SEARCH: self._search_view}.get(marker[0], self._look_part)(obs, marker[1])

    def _debug_frame(self, obs: dict, marker: tuple) -> None:
        folder = os.environ.get('RC_TWIN_DEBUG_DIR')
        if not folder:
            return
        try:
            import cv2
            from .estimator import decode_image
            self._frames = getattr(self, '_frames', 0) + 1
            what = getattr(marker[1], 'part', marker[1])
            what = '-'.join(map(str, what)) if isinstance(what, tuple) else what
            stem = Path(folder) / f"{self._frames:02d}_{marker[0]}_{str(what).replace('#', '-')}"
            rgb = decode_image(obs['images']['wrist'])
            rgb = rgb if rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(f'{stem}.png', rgb[..., ::-1])
            believed = {n: [v[1].tolist(), v[2].tolist()] for n, v in self.scene._parts.items()}
            Path(f'{stem}.json').write_text(json.dumps({'q': list(obs['proprio']['joint_pos']), 'parts': believed}))
        except Exception as exc:
            _log(f'debug frame not saved ({exc!r})')

    def produce(self, n: int, obs: dict | None=None) -> list[dict]:
        if obs is not None:
            self.env.sync(obs['proprio']['joint_pos'], float(obs['proprio'].get('gripper', self.env.grip)))
            if obs.get('_target') is not None:
                self.env.target = np.asarray(obs['_target'], float).copy()
            if self._pending_look is not None:
                self._marker(obs, self._pending_look)
                self._pending_look = None
        out = []
        while len(out) < n:
            a = next(self.gen)
            if isinstance(a, tuple):
                if obs is not None and (not out):
                    self._marker(obs, a)
                    continue
                self._pending_look = a
                break
            a = {'values': [float(v) for v in a['values']], 'gripper': float(a['gripper'])}
            self._track_release(a['gripper'])
            if a['gripper'] < self.env.grip - 1e-06 and self.env.grip_floor == 0.0:
                self.env.grip_floor = self._grasp_opening()
            elif a['gripper'] > self.env.grip + 1e-06:
                self.env.grip_floor = 0.0
            self.env.advance(a['values'], a['gripper'])
            out.append(a)
        return out
    _GRIP_W = (0.0, 0.016, 0.024, 0.03, 0.046, 0.0531)
    _GRIP_G = (0.073, 0.147, 0.218, 0.255, 0.357, 0.399)

    @classmethod
    def opening_for(cls, width: float) -> float:
        if width > cls._GRIP_W[-1]:
            k = (cls._GRIP_G[-1] - cls._GRIP_G[-2]) / (cls._GRIP_W[-1] - cls._GRIP_W[-2])
            return float(min(1.0, cls._GRIP_G[-1] + k * (width - cls._GRIP_W[-1])))
        return float(np.interp(width, cls._GRIP_W, cls._GRIP_G))

    def _grasp_opening(self) -> float:
        held = getattr(self.expert, 'held', None)
        if held is None:
            return 0.0
        name, _, p_rel = held
        part = self.scene.part_spec(name)
        pos, rot = self.scene.part_pose(name)
        if part.shape == 'bolt':
            palm, prot = self.expert.fk(self.env.target)
            pads = palm + prot[:, 2] * 0.062
            bp = self.scene.bolt_points(name)
            on_head = np.linalg.norm(bp['head'] - pads) < np.linalg.norm(pos - pads) and np.linalg.norm(bp['head'] - pads) < 0.5 * part.head_height + 0.01
            return self.opening_for(part.across_flats if on_head else part.diameter)
        if part.shape == 'nut':
            flat = abs(rot[2, 2]) > 0.7
            return self.opening_for(part.across_flats if flat else part.across_flats * 2 / math.sqrt(3.0))
        return 0.95 if abs(rot[2, 2]) > 0.7 else self.opening_for(part.thickness)

    def _track_release(self, grip_cmd: float) -> None:
        held = getattr(self.expert, 'held', None)
        if held is None or grip_cmd <= self._last_grip + 1e-06 or grip_cmd < 0.2:
            self._last_grip = grip_cmd
            return
        self._last_grip = grip_cmd
        name, r_rel, p_rel = held
        palm, prot = self.expert.fk(self.env.target)
        rot = prot @ r_rel
        pos = palm + prot @ p_rel
        part = self.scene.part_spec(name)
        in_seat = any((np.hypot(pos[0] - s.xy[0], pos[1] - s.xy[1]) < max(0.03, s.half[0]) and pos[2] > 0.05 for s in self.scene.seats.values()))
        if not in_seat and part.shape == 'bolt' and (pos[2] > part.lying_radius + 0.01):
            ax = rot[:, 0].copy()
            ax[2] = 0.0
            ax = ax / max(np.linalg.norm(ax), 1e-09)
            low = pos + rot[:, 0] * (part.tip_x if rot[2, 0] > 0 else part.head_local_x)
            centre_off = -part.tip_x if rot[2, 0] > 0 else -part.head_local_x
            pos = np.array([low[0], low[1], part.lying_radius]) + ax * centre_off
            rot = part_rotation(part.part_id, ax)
        elif not in_seat and part.shape in ('nut', 'washer') and (pos[2] < 0.09) and (abs(rot[2, 2]) < 0.95):
            pos = np.array([pos[0], pos[1], 0.5 * part.thickness])
            rot = np.eye(3)
        self.scene._parts[name] = (part, pos, rot)
        self.expert.held = None
