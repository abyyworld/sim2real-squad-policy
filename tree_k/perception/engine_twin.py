from __future__ import annotations
import math
import re
import os
import re
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
_TT = None

def _log(msg: str) -> None:
    print(f'[engine-twin] {msg}', flush=True)

def tabletop():
    global _TT
    if _TT is None:
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        try:
            from rc_twin_engine.tasks import rooms, tabletop as tt
        except ImportError as exc:
            raise RuntimeError(f'rc_twin_engine is not importable: {exc}') from exc
        rooms.add_rooms = lambda spec, *a, **k: ()
        _TT = tt
    return _TT

def expert_class():
    d = ROOT / 'data'
    if (d / 'scene.py').is_file() and str(d) not in sys.path:
        sys.path.append(str(d))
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

def _quat_of(R: np.ndarray) -> np.ndarray:
    import mujoco
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).ravel())
    return q

def _frame(x: np.ndarray, hint: np.ndarray) -> np.ndarray:
    x = x / np.linalg.norm(x)
    y = hint - x * (x @ hint)
    if np.linalg.norm(y) < 1e-06:
        y = np.cross(x, [0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.cross(x, [1.0, 0.0, 0.0])
    y = y / np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])

def part_start(tt, part, p, fixture) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(p.pos, float)
    axis = np.asarray(p.axis, float)
    n = np.linalg.norm(axis)
    axis = axis / n if n > 1e-09 else np.array([1.0, 0.0, 0.0])
    state = (p.state or '').lower()
    kps = p.keypoints or {}
    if 'quat' in kps:
        return (pos, np.asarray(kps['quat'], float))
    if part.shape == 'bolt':
        yaw = math.atan2(axis[1], axis[0])
        if state in ('standing', 'head_down', 'upright'):
            return (np.array([pos[0], pos[1], 0.5 * (part.length + part.head_height)]), tt._quat_mul(tt._yaw_quat(yaw), np.array(tt._HEAD_DOWN_QUAT)))
        if state == 'leaning':
            spec = tt.FIXTURE_SPEC
            p0, inward, (x0, x1) = tt.lean_face(spec, fixture, 0.0)
            along = tt.lean_face(spec, fixture, 1.0)[0] - p0
            u_raw = float((pos[:2] - p0) @ along)
            off_face = abs(float((pos[:2] - p0) @ inward))
            full = part.length + part.head_height
            if off_face > 0.6 * full + 0.02 or not x0 - 0.02 <= u_raw <= x1 + 0.02:
                p.guess = True
                hx = np.asarray(kps['head'], float)[:2] if 'head' in kps else pos[:2]
                return (np.array([hx[0], hx[1], 0.5 * full]), tt._quat_mul(tt._yaw_quat(yaw), np.array(tt._HEAD_DOWN_QUAT)))
            u = float(np.clip(u_raw, x0 + 0.01, x1 - 0.01))
            lo, hi = tt.LEAN_OVER_DEG
            return tt.lean_pose(part, fixture, spec, u, tt.tip_over_angle(part) + math.radians(0.5 * (lo + hi)))
        R = _frame(np.array([axis[0], axis[1], 0.0]) if abs(axis[2]) < 0.99 else np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        return (np.array([pos[0], pos[1], part.lying_radius]), _quat_of(R))
    if 'flat' in kps and 'centre' in kps:
        fx = np.asarray(kps['flat'], float) - np.asarray(kps['centre'], float)
        yaw = math.atan2(fx[1], fx[0])
    else:
        yaw = float(getattr(p, 'yaw', 0.0) or 0.0)
    if state == 'on_edge' and part.shape == 'nut':
        ax_yaw = math.atan2(axis[1], axis[0])
        quat = tt._quat_mul(tt._yaw_quat(ax_yaw - math.pi / 2), tt._quat_mul(tt._ROLL_OFF_TABLE, tt._yaw_quat(math.pi / 6)))
        return (np.array([pos[0], pos[1], 0.5 * part.across_flats]), quat)
    return (np.array([pos[0], pos[1], part.lying_radius]), tt._yaw_quat(yaw))

def truth_estimate(env):
    from perception.scene import PartEstimate, SceneEstimate, seat_positions
    fp = env.fixture_pose
    fixture = {'pos': [float(fp.x), float(fp.y), 0.0], 'yaw': float(fp.yaw)}
    task_parts = {tp.name for tp in env.task.parts}
    parts, names = ([], {})
    for name in env.part_body:
        spec = env._parts[name].part
        pos, R = env.part_pose(name)
        if name not in task_parts and (pos[2] < -0.005 or abs(pos[0]) > 3 or abs(pos[1]) > 3 or (pos[2] > 0.3)):
            continue
        axis = R[:, 0] if spec.shape == 'bolt' else R[:, 2]
        parts.append(PartEstimate(spec.part_id, pos.tolist(), axis.tolist(), 'truth', 1.0, {'centre': pos.tolist(), 'quat': _quat_of(R).tolist()}))
        names[name] = spec.part_id
    targets = [{'kit_id': names[g.part], 'seat': g.seat, 'on': g.on, 'pose': g.pose, 'conf': 1.0} for g in env.task.goals if g.part in names]
    return SceneEstimate(fixture, parts, seat_positions(fixture), {}, targets)

def on_table(p, fixture) -> bool:
    if 'quat' in (p.keypoints or {}):
        return True
    return float(fixture.distance(p.pos[:2])) > 0.0

def _size_of(kit_or_seat: str) -> int:
    import re
    m = re.search('_m(\\d+)', kit_or_seat or '')
    return int(m.group(1)) if m else 0

def _same_kind(kit_id: str, seat: str, free: list, kit_of: dict) -> str | None:
    kind, want = (str(kit_id).split('_')[0], _size_of(kit_id))
    limit = _size_of(seat) if seat.startswith(('bore_', 'hex_')) else 0
    cands = []
    for n in free:
        k = kit_of[n]
        if k.split('_')[0] != kind:
            continue
        size = _size_of(k)
        fits = {33: 30, 31: 30, 25: 24, 21: 20, 17: 16, 13: 12}.get(size, size) if kind == 'washer' else size
        if limit and fits > limit:
            continue
        cands.append((abs(size - want), n))
    return min(cands)[1] if cands else None

def order_goals(goals: list, shape_of: dict, instruction: str) -> list:
    text = (instruction or '').lower()
    if not text or len(goals) < 2:
        return goals
    first = {k: text.find(k) for k in ('bolt', 'nut', 'washer')}
    key = lambda ig: (first.get(shape_of[ig[1].part], -1) < 0, max(first.get(shape_of[ig[1].part], -1), 0), ig[0])
    return [g for _, g in sorted(enumerate(goals), key=key)]
_QUALIFIED = ('small', 'short', 'large', 'big', 'long', 'middle', 'medium', 'both', 'two', 'all', 'each', 'every', 'nearer', 'closer', 'farther', 'further', 'other')

def text_targets(parts: list, instruction: str, image_targets: list | None=None) -> list[dict]:
    import re
    from perception.goals_text import Part, goals_from_text
    found = []
    for i, p in enumerate(parts):
        m = re.match('(bolt|nut|washer)_m(\\d+)', str(p.kit_id))
        if m:
            found.append(Part(str(i), m.group(1), int(m.group(2)), tuple((float(v) for v in p.pos[:2]))))
    text = (instruction or '').lower()
    if not any((w in text for w in _QUALIFIED)):
        for kind in ('bolt', 'nut', 'washer'):
            kits = {parts[int(f.pid)].kit_id for f in found if f.kind == kind}
            shown = [t['kit_id'] for t in image_targets or [] if t.get('kit_id') in kits]
            if len(kits) > 1 and shown:
                keep = max(set(shown), key=lambda k: sum((float(t.get('conf', 1.0)) for t in image_targets if t.get('kit_id') == k)))
                found = [f for f in found if f.kind != kind or parts[int(f.pid)].kit_id == keep]
    out = []
    for g in goals_from_text(instruction or '', found):
        if not g.seat and (not g.on):
            continue
        t = {'kit_id': parts[int(g.part)].kit_id, 'seat': g.seat, 'pose': g.pose, 'on': '', 'conf': 1.0, 'part_index': int(g.part), 'src': 'text'}
        if g.on:
            t.update(on=parts[int(g.on)].kit_id, on_index=int(g.on))
        out.append(t)
    return out

class EngineTwin:
    SETTLE = 40

    def __init__(self, est, joint_pos, gripper: float=1.0, skip_goals: tuple=(), instruction: str='', done_parts: tuple=()) -> None:
        tt = tabletop()
        import mujoco
        self.tt = tt
        fx = est.fixture or {}
        fpos, fyaw = (fx.get('pos', [0.594, 0.009, 0.0]), float(fx.get('yaw', -math.pi / 2)))
        self.fixture = tt.FixturePose(float(fpos[0]), float(fpos[1]), fyaw)
        parts, counts, self.kit_of = ([], {}, {})
        self.est_parts = {}
        name_of = {}
        for i, p in enumerate(est.parts):
            if p.kit_id not in tt.KIT:
                _log(f'unknown kit part {p.kit_id!r}: left out of the twin')
                continue
            if not on_table(p, self.fixture):
                continue
            counts[p.kit_id] = counts.get(p.kit_id, 0) + 1
            name = f'{p.kit_id}_{counts[p.kit_id]}'
            parts.append(tt.TaskPart(name, tt.KIT[p.kit_id], tt.Spawn(xy=(float(p.pos[0]), float(p.pos[1])))))
            self.kit_of[name] = p.kit_id
            self.est_parts[name] = p
            name_of[i] = name
        self.name_of = name_of
        picked, used = ([], {name_of[i] for i in done_parts if i in name_of})
        self.unmatched: list = []
        self.fallback: list = []
        for t in est.targets:
            seat = t.get('seat') or ''
            if seat and seat not in tt.SEATS:
                continue
            if t.get('part_index') is not None and t.get('part_index') in done_parts:
                continue
            name = name_of.get(t.get('part_index')) if t.get('part_index') is not None else None
            if name is None or name in used:
                name = next((tp.name for tp in parts if self.kit_of[tp.name] == t['kit_id'] and tp.name not in used), None)
            if name is None:
                name = _same_kind(t['kit_id'], seat, [tp.name for tp in parts if tp.name not in used], self.kit_of)
                if name is not None:
                    _log(f"goal {t['kit_id']} -> {seat or t.get('on')}: no such part seen; taking {self.kit_of[name]}")
                    self.fallback.append((dict(t), name))
            if name is None:
                self.unmatched.append(dict(t))
                continue
            used.add(name)
            picked.append((name, seat, t))
        goals = []
        for name, seat, t in picked:
            on = name_of.get(t.get('on_index'), '') if t.get('on_index') is not None else ''
            if not on and t.get('on'):
                on = t['on'] if t['on'] in self.kit_of else next((n for n, k in self.kit_of.items() if k == t['on'] and n != name), '')
            if not seat and (not on):
                continue
            goals.append(tt.Goal(part=name, seat=seat, on=on, pose=t.get('pose', '') or ''))
        goals = [g for g in goals if (g.part, g.seat) not in set(skip_goals)]
        if not any(((t.get('src') or t.get('source')) == 'text' for t in est.targets)):
            goals = order_goals(goals, {tp.name: tp.part.shape for tp in parts}, instruction)
        if not parts:
            raise RuntimeError('no parts in the estimate')
        self.task = tt.TableTask('twin', '', tuple(parts), tuple(goals))
        t0 = time.monotonic()
        env = tt.TabletopEnv(self.task)
        env.render = False
        self.build_s = time.monotonic() - t0
        self.env = env
        self.mj = mujoco
        self._initial_state(np.asarray(joint_pos, float), float(gripper))

    def _initial_state(self, q: np.ndarray, gripper: float) -> None:
        tt, env, mujoco = (self.tt, self.env, self.mj)
        m, d = (env.model, env.data)
        env.fixture_pose = self.fixture
        env.seats = tt.seats_for(tt.FIXTURE_SPEC, self.fixture)
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = q
        d.qpos[env.grip_qadr] = env.grip_open_q
        d.ctrl[:6] = q
        d.ctrl[env.grip_act] = env.grip_open_ctrl
        d.mocap_pos[env.fixture_mocap] = [self.fixture.x, self.fixture.y, 0.0]
        d.mocap_quat[env.fixture_mocap] = self.fixture.quat()
        for tp in self.task.parts:
            pos, quat = part_start(tt, tp.part, self.est_parts[tp.name], self.fixture)
            env._set_part(d, tp.name, pos, quat)
        mujoco.mj_forward(m, d)
        for _ in range(self.SETTLE):
            mujoco.mj_step(m, d)
        env._refresh_scene_kinematics()
        env.target = q.copy()
        env.q_cmd = q.copy()
        env.step_count = 0
        env.hold = 0
        env.protective_stop = None
        env.safety_peaks = dict.fromkeys(tt.SAFETY_LIMITS, 0.0)
        env._first_met = [-1] * len(self.task.goals)
        env._start_xy = {tp.name: env.part_pose(tp.name)[0][:2] for tp in self.task.parts}
        slots = env._tray_slots()
        env._start_dist = [env._goal_distance(g, *slots.get(g.part, (0, 1))) for g in self.task.goals]
        env.last_eval = None

    def step(self, values, gripper: float):
        from rc_twin_engine.schema import JointDelta
        return self.env.step(JointDelta(tuple((float(v) for v in values)), float(gripper)))

    def sync_arm(self, joint_pos, joint_vel=None) -> float:
        d = self.env.data
        q = np.asarray(joint_pos, float)
        err = float(np.max(np.abs(d.qpos[:6] - q)))
        d.qpos[:6] = q
        if joint_vel is not None:
            d.qvel[:6] = np.asarray(joint_vel, float)
        self.mj.mj_forward(self.env.model, d)
        return err

    def gripper_opening(self) -> float:
        e = self.env
        q = float(e.data.qpos[e.grip_qadr])
        return float(np.clip((q - e.grip_closed_q) / (e.grip_open_q - e.grip_closed_q), 0.0, 1.0))

    def goals_met(self) -> list:
        return [g for g in self.task.goals if self.env._goal_ok(g)]

    def move_part(self, name: str, pos, quat=None) -> None:
        e = self.env
        p0, R0 = e.part_pose(name)
        e._set_part(e.data, name, np.asarray(pos, float), _quat_of(R0) if quat is None else np.asarray(quat, float))
        self.mj.mj_forward(e.model, e.data)
        e._refresh_scene_kinematics()
MAX_DELTA = 0.049

def _guard():
    for mod in ('policy.safety', 'submission.policy.safety'):
        try:
            return __import__(mod, fromlist=['Guard']).Guard()
        except ImportError:
            continue
    sub = ROOT / 'submission'
    if (sub / 'policy' / 'safety.py').is_file() and str(sub) not in sys.path:
        sys.path.append(str(sub))
        from policy.safety import Guard
        return Guard()
    raise RuntimeError('policy/safety.py not found')

class _Feed:

    def __init__(self, goals) -> None:
        self.goals = list(goals)
        self.index = -1
        self.finished = False

    def __iter__(self):
        return self

    def __next__(self):
        self.index += 1
        if self.index >= len(self.goals):
            self.finished = True
            raise StopIteration
        return self.goals[self.index]
_VERIFY_CLASS: list = []

def _verify_class():
    if _VERIFY_CLASS:
        return _VERIFY_CLASS[0]
    name = os.environ.get('RC_TWIN_VERIFY', 'MinStepExpert').strip()
    cls = None
    if name and name.lower() not in ('0', 'off', 'no'):
        try:
            import data.motion as _M
            cls = getattr(_M, name)
        except Exception as exc:
            _log(f"RC_TWIN_VERIFY={name}: no such class in data/motion.py ({exc!r}); today's expert only")
    _VERIFY_CLASS.append(cls)
    return cls
_SHARED_ATTRS = ('model', 'renderer', '_renderer', 'viewer', '_sized_renderers', '_free_cam', 'audience_images', '_scenes', '_backdrops', '_sky', '_goal_data', '_camera_base')

def _shareable(k: str, v) -> bool:
    import functools
    import types
    return k in _SHARED_ATTRS or isinstance(v, (types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.BuiltinMethodType, functools.partial, types.ModuleType, type))

def _clone_for_dry_run(obj, memo: dict):
    import copy
    memo = dict(memo)
    attrs = vars(obj) if hasattr(obj, '__dict__') else {}
    for k in _SHARED_ATTRS:
        v = attrs.get(k)
        if v is not None:
            memo.setdefault(id(v), v)
    try:
        return copy.deepcopy(obj, dict(memo))
    except Exception as exc:
        if not getattr(_clone_for_dry_run, '_said', False):
            _clone_for_dry_run._said = True
            _log(f'twin check: deep copy of {type(obj).__name__} failed ({exc!r}); copying attribute by attribute')
    out = copy.copy(obj)
    one = dict(memo)
    one[id(obj)] = out
    d = attrs.get('data')
    if d is not None and hasattr(d, 'qpos'):
        import mujoco
        nd = mujoco.MjData(obj.model)
        mujoco.mj_copyData(nd, obj.model, d)
        one[id(d)] = nd
    for k, v in list(attrs.items()):
        if id(v) in memo:
            continue
        try:
            setattr(out, k, copy.deepcopy(v, one))
        except Exception as exc:
            if _shareable(k, v):
                continue
            if not getattr(_clone_for_dry_run, '_said_attr', False):
                _clone_for_dry_run._said_attr = True
                _log(f'twin check: attribute {k} ({type(v).__name__}) of {type(obj).__name__} does not copy ({exc!r}); checks refused (fail closed)')
            raise RuntimeError(f'attribute {k} ({type(v).__name__}) does not copy') from None
    return out

class _FedScene:

    def __init__(self, env, feed: _Feed) -> None:
        self.env = env
        self.goals = feed

    def part_names(self):
        return [tp.name for tp in self.env.task.parts]

    def part_spec(self, name):
        return self.env.task.part(name).part

    def part_pose(self, name):
        return self.env.part_pose(name)

    def bolt_points(self, name):
        return self.env.bolt_points(name)

    def seat(self, seat_id):
        return self.env.seats[seat_id]

    def seated_pose(self, goal):
        return self.env.seated_pose(goal)

    def obstacle_xy(self):
        d = self.env.data
        return [d.xpos[b][:2].copy() for b in self.env.part_body.values()]

class _Diverged(Exception):
    pass
LOOK = 'look'

class EngineTwinPlanner:
    closed_loop = True
    DRIFT_TOL = 0.003
    LAG_TOL = 0.05
    EMPTY_HAND = 0.12
    GRIP_TOL = 0.08
    MAX_REPLANS = 3
    PARK_STEPS = 40
    LAST_REPLAN_STEP = 850

    def __init__(self, obs: dict, est=None, estimate=None) -> None:
        t0 = time.monotonic()
        if estimate is None:
            from perception.estimator import estimate
        self.estimate = estimate
        if est is None:
            est = estimate(obs)
        t1 = time.monotonic()
        p = obs['proprio']
        self.instruction = str(obs.get('instruction') or '')
        self.fixture = est.fixture
        self.targets = [dict(t) for t in est.targets]
        self._reread = getattr(est, 'reread_goals', None)
        if not any(((t.get('src') or t.get('source')) == 'text' for t in self.targets)) and os.environ.get('RC_TEXT_GOALS', '1') != '0':
            try:
                text = text_targets(est.parts, self.instruction, self.targets)
            except Exception as exc:
                _log(f"text goals failed ({exc!r}); keeping the estimate's targets")
                text = []
            if text:
                _log(f"text goals {[(t['kit_id'], t['seat'] or 'on ' + t['on'], t['pose']) for t in text]} replace targets {[(t['kit_id'], t.get('seat')) for t in est.targets]}")
                self.targets = text
        est.targets = self.targets
        self.twin = EngineTwin(est, p['joint_pos'], float(p.get('gripper', 1.0)), instruction=self.instruction)
        if not self.twin.task.goals:
            raise RuntimeError(f"no goals from the estimate: parts {[(p.kit_id, p.state) for p in est.parts]}, targets {[(t.get('kit_id'), t.get('seat'), t.get('on')) for t in est.targets]}, instruction {self.instruction!r}")
        self.guard = _guard()
        self.q_cmd = np.asarray(p['joint_pos'], float).copy()
        self.home_q = np.asarray(p['joint_pos'], float).copy()
        self.expert = None
        self.todo: list = []
        self.parts_done: set = set()
        self.seats_done: set = set()
        self._measured: set = set()
        self._laid_down: set = set()
        self.verify = os.environ.get('RC_TWIN_VERIFY', '1') not in ('0', 'off', 'no')
        self._reseats: dict = {}
        self._seat_seen = None
        self._surveys = 0
        self._home_cam = None
        self._wrist_xy: list = []
        self._survey_lost = False
        self._nadir_xy: list = []
        self._deferred: set = set()
        self._widened: set = set()
        self._blind: set = set()
        self.safe_pick = os.environ.get('RC_SAFE_PICK', '1') not in ('0', 'off', 'no')
        self._close_looks = 0
        self.survey_when = (os.environ.get('RC_TWIN_SURVEY') or 'missing').lower()
        self._pocket_nuts: list = []
        self._pressed = False
        self._again = None
        self._recentred: dict = {}
        self._look_xy: dict = {}
        self._stood: set = set()
        self._not_it: dict = {}
        self._missed: list = []
        self._delivered: list = []
        self._absent = False
        fast = os.environ.get('RC_MOTION', '0') not in ('0', '', 'off', 'no')
        self.look = os.environ.get('RC_TWIN_LOOK', 'all' if fast else 'auto').lower()
        self.gen = self._plan()
        self.done = False
        self.steps = 0
        self.replans = 0
        self._seen = 0
        self._diverged = 0
        self._waiting = False
        self.max_sync_err = 0.0
        self.grip_err = 0.0
        self.offset = 0
        self.applied = 0
        self.drift_fixes = 0
        self._blocked = 0
        self.q_meas = np.asarray(p['joint_pos'], float).copy()
        self.grip_meas = float(p.get('gripper', 1.0))
        self.hist_q = [self.twin.env.data.qpos[:6].copy()]
        self.hist_g = [self.twin.gripper_opening()]
        self._describe(f'twin ready: perception {t1 - t0:.2f} s, build {self.twin.build_s:.2f} s, total {time.monotonic() - t0:.2f} s')

    def _describe(self, head: str) -> None:
        tw = self.twin
        _log(f"{head}; fixture ({tw.fixture.x:.3f}, {tw.fixture.y:.3f}, {math.degrees(tw.fixture.yaw):.1f} deg), parts {[(k, tw.est_parts[n].state) for n, k in tw.kit_of.items()]}, goals {[(g.part, (g.seat or '') + (' on ' + g.on if g.on else '') + (' ' + g.pose if g.pose else '')) for g in tw.task.goals]}")

    def _hold(self, n: int):
        grip = self.expert.grip if self.expert is not None else 1.0
        for _ in range(n):
            yield {'values': [0.0] * 6, 'gripper': grip}

    def _plan(self):
        Expert = expert_class()
        while True:
            why = 'all goals placed in the twin'
            try:
                self.todo = list(self.twin.task.goals)
                if self.look not in ('0', 'off', 'no') and self.survey_when not in ('0', 'off', 'no'):
                    yield from self._checked(self._identify())
                    lost = self._lost()
                    far = self._unseen_needed() if self.survey_when == 'view' else {}
                    if (lost or far) and self._surveys == 0:
                        self.expert = Expert(self.twin.env, scene=_FedScene(self.twin.env, _Feed([])))
                        _log(f'action {self.steps}: survey first: no part of its own class for {lost}' + (f', outside the step-0 view {sorted(far)}' if far else ''))
                        yield from self._checked(self._survey(points=list(far.values())))
                        yield from self._checked(self._identify())
                while self.todo:
                    goal = self.todo[0]
                    z = float(self.twin.env.part_pose(goal.part)[0][2]) if goal.part in self.twin.kit_of else 0.0
                    if z < -0.02:
                        raise _Diverged(f'{goal.part} is {1000 * -z:.0f} mm below the table in the twin')
                    feed = _Feed([goal])
                    self.expert = Expert(self.twin.env, scene=_FedScene(self.twin.env, feed))
                    self._seen = 0
                    if self.look not in ('0', 'off', 'no'):
                        self._absent = False
                        yield from self._checked(self._lay_down_first(goal))
                        if self._absent:
                            continue
                    if goal.on and self.look not in ('0', 'off', 'no') and (yield from self._to_look(goal.on)):
                        self._absent = False
                        yield (LOOK, goal.on)
                        if self._absent:
                            continue
                    if self._wants_look(goal) and (yield from self._to_look(goal.part)):
                        self._absent = False
                        self._again = None
                        was_up = self._upright(goal.part)
                        yield (LOOK, goal.part)
                        if self._absent:
                            continue
                        for _ in range(2):
                            if self._again != goal.part or self._absent:
                                break
                            self._again = None
                            if not (yield from self._to_look(goal.part, self._look_xy.get(goal.part))):
                                break
                            yield (LOOK, goal.part)
                        self._look_xy.pop(goal.part, None)
                        if self._absent:
                            continue
                        if self.safe_pick and goal.part in self._blind:
                            self._blind.discard(goal.part)
                            if self.replans < self.MAX_REPLANS:
                                raise _Diverged(f'nothing seen where the twin has {goal.part}: estimating again, no blind pick')
                            _log(f'action {self.steps}: {goal.part} -> {goal.seat or goal.on}: nothing seen there; goal left')
                            self.todo.pop(0)
                            continue
                        if not was_up and goal.part in self.twin.kit_of and self._upright(goal.part) and (goal.part not in self._stood):
                            self._stood.add(goal.part)
                            continue
                    if goal.seat and goal.seat != 'tray' and (not goal.on) and (goal.seat in self.seats_done):
                        _log(f'action {self.steps}: {goal.part} -> {goal.seat}: that seat is filled, goal dropped')
                        self.todo.pop(0)
                        continue
                    gen = self.expert.actions()
                    fast = _verify_class()
                    if fast is not None:
                        ok, why, n_dry = self._verify_goal(goal, fast)
                        _log(f"action {self.steps}: twin check of the fast {goal.part} -> {goal.seat or goal.on}: {('taken' if ok else 'refused, today expert')} ({why}; {n_dry} steps)")
                        if ok:
                            try:
                                feed2 = _Feed([goal])
                                ex2 = fast(self.twin.env, scene=_FedScene(self.twin.env, feed2))
                                gen2 = ex2.actions()
                            except Exception as exc:
                                _log(f'action {self.steps}: fast expert not built ({exc!r}); today expert')
                            else:
                                feed, self.expert, gen = (feed2, ex2, gen2)
                    spot = (self.twin.kit_of.get(goal.part), np.asarray(self.twin.env.part_pose(goal.part)[0][:2], float).copy())
                    sent = 0
                    try:
                        while True:
                            a = next(gen)
                            if feed.finished and (not np.any(np.asarray(a['values'], float))):
                                break
                            if self._diverged >= 2:
                                self._missed.append(spot)
                                raise _Diverged(f"measured gripper {self.grip_err:+.2f} off the twin's")
                            if self._blocked >= 1:
                                raise _Diverged(f"arm held back: joints {self.max_sync_err:.3f} rad off the twin's")
                            sent += 1
                            yield a
                    except RuntimeError as exc:
                        text = str(exc)
                        ordered = re.search('\\b(then|first|after|afterwards|before|once|as soon as|starting with|followed by|finally|next|second|last)\\b', (self.instruction or '').lower())
                        if any((k in text for k in ('IK failed', 'unreachable', 'no collision-free'))) and (not ordered) and (len(self.todo) > 1) and (self._held_part() is None) and (goal.part not in self._deferred):
                            self._deferred.add(goal.part)
                            self.todo.append(self.todo.pop(0))
                            _log(f'action {self.steps}: {goal.part} -> {goal.seat or goal.on}: {text[:80]}; the other goals first')
                            yield from self._checked(self._go_up())
                            continue
                        raise
                    kind = self.twin.env.task.part(goal.part).part.shape
                    if self.verify and goal.seat and (goal.seat != 'tray') and (not goal.on) and (kind in ('nut', 'washer')) and (self._reseats.get(goal.seat, 0) < 1):
                        if (yield from self._checked(self._verify_seat(goal))):
                            self._reseats[goal.seat] = self._reseats.get(goal.seat, 0) + 1
                            continue
                    self.parts_done.add(goal.part)
                    self._delivered.append((self.twin.kit_of.get(goal.part), goal.seat or goal.on))
                    if kind == 'nut' and goal.seat.startswith('hex_'):
                        self._pocket_nuts.append((goal.part, goal.seat))
                    if goal.seat and goal.seat != 'tray':
                        self.seats_done.add(goal.seat)
                    self.todo.pop(0)
            except _Diverged as exc:
                why = str(exc)
            except StopIteration:
                pass
            except Exception as exc:
                why = f'expert stopped: {exc!r}'[:200]
            _log(f'action {self.steps}: {why}')
            if why.startswith('all goals'):
                yield from self._hold(self.PARK_STEPS)
                if self.verify and self._pocket_nuts and (not self._pressed):
                    self._pressed = True
                    for part_name, seat_id in list(self._pocket_nuts):
                        try:
                            if part_name in self.twin.kit_of:
                                yield from self._press_nut(part_name, seat_id)
                        except Exception as exc:
                            _log(f'action {self.steps}: press {part_name} failed ({exc!r})')
                    yield from self._hold(20)
                if self.look not in ('0', 'off', 'no'):
                    try:
                        if (yield from self._survey(first_find=True)):
                            continue
                    except Exception as exc:
                        _log(f'action {self.steps}: survey failed ({exc!r})')
            if self.replans >= self.MAX_REPLANS or self.steps + self.offset > self.LAST_REPLAN_STEP:
                break
            self.replans += 1
            self._diverged = 0
            if self._blocked:
                d = self.q_meas - self.q_cmd
                safe_rec = os.environ.get('RC_SAFE_RECOVER', '1') not in ('0', 'off', 'no')
                n = max(1, int(math.ceil(float(np.max(np.abs(d))) / (0.01 if safe_rec else 0.03))))
                for _ in range(n):
                    yield {'values': [float(v) for v in d / n], 'gripper': self.expert.grip}
                self._blocked = 0
                self.max_sync_err = 0.0
                self._slow_rise = safe_rec
            try:
                yield from self._go_home()
            except Exception as exc:
                _log(f'action {self.steps}: going home failed ({exc!r}); re-perceiving from here')
            yield (LOOK, None)
            if not self.twin.task.goals:
                _log(f'action {self.steps}: nothing left to do')
                break
        while True:
            yield from self._hold(1)
    VERIFY_FIXTURE_N = float(os.environ.get('RC_TWIN_VERIFY_FIXTURE_N', '120'))

    def _robot_fixture_force(self, env) -> float:
        import mujoco
        m, d = (env.model, env.data)
        ids = getattr(self, '_rf_ids', None)
        if ids is None:
            robot, fixture = (set(), set())
            for b in range(m.nbody):
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ''
                if name == 'fixture':
                    fixture.add(b)
                elif name and name != 'world' and (not name.startswith('part_')):
                    robot.add(b)
            ids = self._rf_ids = (robot, fixture)
        robot, fixture = ids
        f6, best = (np.zeros(6), 0.0)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = (int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2]))
            if b1 in robot and b2 in fixture or (b2 in robot and b1 in fixture):
                mujoco.mj_contactForce(m, d, i, f6)
                best = max(best, abs(float(f6[0])))
        return best
    VERIFY_BUDGET_S = float(os.environ.get('RC_TWIN_VERIFY_BUDGET_S', '2.5'))
    VERIFY_MAX_STEPS = int(os.environ.get('RC_TWIN_VERIFY_MAX_STEPS', '1500'))
    VERIFY_EPISODE_S = float(os.environ.get('RC_TWIN_VERIFY_EPISODE_S', '8.0'))
    _SNAP_ATTRS = ('protective_stop', 'hold', '_first_met', 'last_eval', '_lean_pending', 'safety_peaks')

    def _verify_goal(self, goal, cls) -> tuple[bool, str, int]:
        key = (goal.part, goal.seat, goal.on)
        seen = self.__dict__.setdefault('_dry_seen', {})
        if key in seen:
            return (False, f"checked before ({seen[key]}): a repeat goes to today's expert", 0)
        if self.replans > 0:
            return (False, "after a replan: today's expert", 0)
        spent = float(self.__dict__.get('_dry_s', 0.0))
        if spent > self.VERIFY_EPISODE_S:
            return (False, f"the episode's checks took {spent:.1f} s already", 0)
        t0 = time.monotonic()
        ok, why, n = self._dry_run(goal, cls)
        self._dry_s = spent + time.monotonic() - t0
        seen[key] = 'taken' if ok else 'refused'
        return (ok, why, n)

    def _dry_run(self, goal, cls) -> tuple[bool, str, int]:
        import copy as _copy
        env = self.twin.env
        d = env.data
        snap = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.act.copy(), d.mocap_pos.copy(), d.mocap_quat.copy(), float(d.time), np.array(env.target, float).copy(), np.array(env.q_cmd, float).copy(), int(env.step_count), np.array(self.q_cmd, float).copy())
        attrs = vars(env)
        orig = {k: attrs[k] for k in self._SNAP_ATTRS if k in attrs}
        kept = {}
        for k, v in orig.items():
            try:
                kept[k] = _copy.deepcopy(v)
            except Exception:
                kept[k] = v
        t0 = time.monotonic()
        try:
            res = self._dry_run_inner(goal, cls, t0)
        except Exception as exc:
            res = (False, f'check failed ({exc!r})'[:120], 0)
        try:
            moved = []
            for k, v in orig.items():
                now = attrs.get(k)
                if now is not v:
                    moved.append(k)
                elif isinstance(v, (list, dict, int, float, str, type(None))):
                    try:
                        if now != kept[k]:
                            moved.append(k)
                    except Exception:
                        moved.append(k)
            changed = moved or not (np.array_equal(d.qpos, snap[0]) and np.array_equal(d.qvel, snap[1]) and np.array_equal(np.array(env.target, float), snap[7]) and (int(env.step_count) == snap[9]) and np.array_equal(np.array(self.q_cmd, float), snap[10]))
            if changed:
                d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:] = (snap[0], snap[1], snap[2], snap[3])
                d.mocap_pos[:], d.mocap_quat[:] = (snap[4], snap[5])
                d.time = snap[6]
                env.target, env.q_cmd, env.step_count = (snap[7].copy(), snap[8].copy(), snap[9])
                self.q_cmd = snap[10].copy()
                for k in moved:
                    setattr(env, k, kept[k])
                self.twin.mj.mj_forward(env.model, d)
                if hasattr(env, '_refresh_scene_kinematics'):
                    env._refresh_scene_kinematics()
                _log(f"action {self.steps}: twin check had changed the live twin{(' (' + ', '.join(moved) + ')' if moved else '')}: restored")
            off = float(np.max(np.abs(np.asarray(d.qpos[:6], float) - np.asarray(self.q_meas, float)[:6]))) if getattr(self, 'q_meas', None) is not None else 0.0
            if off > 0.01:
                _log(f'action {self.steps}: after the twin check, twin vs measured joints {off:.3f} rad')
        except Exception as exc:
            _VERIFY_CLASS[:] = [None]
            _log(f'action {self.steps}: twin check restore failed ({exc!r}); twin checks off for this process')
            return (False, 'restore failed', res[2])
        return res

    def _dry_run_inner(self, goal, cls, t0: float) -> tuple[bool, str, int]:
        from rc_twin_engine.schema import JointDelta
        env = self.twin.env
        memo = {id(env.model): env.model}
        for k in ('renderer', '_renderer', 'viewer'):
            if getattr(env, k, None) is not None:
                memo[id(getattr(env, k))] = getattr(env, k)
        try:
            clone = _clone_for_dry_run(env, memo)
            guard = _clone_for_dry_run(self.guard, {})
        except Exception as exc:
            return (False, f'no copy of the twin ({exc!r})'[:120], 0)
        if getattr(clone, 'protective_stop', None) is not None:
            _log(f'action {self.steps}: the live twin has a latched stop {clone.protective_stop}; cleared in the copy')
            clone.protective_stop = None
        if isinstance(getattr(clone, 'safety_peaks', None), dict):
            clone.safety_peaks = {k: 0.0 for k in clone.safety_peaks}
        if hasattr(clone, 'hold'):
            clone.hold = 0
        budget = self.VERIFY_BUDGET_S
        over = f'over the {budget:.1f} s check budget'
        q_cmd = np.asarray(self.q_cmd, float).copy()
        feed = _Feed([goal])
        n, grip = (0, 1.0)
        try:
            ex = cls(clone, scene=_FedScene(clone, feed))
            for a in ex.actions():
                if time.monotonic() - t0 > budget:
                    return (False, over, n)
                if isinstance(a, tuple):
                    continue
                if feed.finished and (not np.any(np.asarray(a['values'], float))):
                    break
                want = np.asarray(a['values'], float)
                grip = max(0.0, min(1.0, float(a['gripper'])))
                for _ in range(50):
                    clipped = np.clip(want, -MAX_DELTA, MAX_DELTA)
                    safe, carry = guard.step(q_cmd, clipped)
                    q_cmd = q_cmd + safe
                    clone.step(JointDelta(tuple((float(v) for v in safe)), grip))
                    n += 1
                    if clone.protective_stop is not None:
                        return (False, f'protective stop {clone.protective_stop}', n)
                    f = self._robot_fixture_force(clone)
                    if f > self.VERIFY_FIXTURE_N:
                        return (False, f'robot on the fixture {f:.0f} N', n)
                    if time.monotonic() - t0 > budget:
                        return (False, over, n)
                    want = carry + (want - clipped)
                    if np.abs(want).max() <= 0.002:
                        break
                if n > self.VERIFY_MAX_STEPS:
                    return (False, f'no end in {self.VERIFY_MAX_STEPS} steps', n)
            if time.monotonic() - t0 > budget:
                return (False, over, n)
            for _ in range(30):
                clone.step(JointDelta((0.0,) * 6, grip))
            ev = clone.evaluate()
        except Exception as exc:
            return (False, f'expert stopped ({exc!r})'[:120], n)
        st = next((g for g in ev.goals if g.goal.part == goal.part), None)
        if st is None or not st.pose_ok:
            return (False, 'not seated in the twin', n)
        if not (st.released and st.at_rest):
            return (False, 'seated but still held or moving', n)
        return (True, f'seated, Q {st.quality:.2f}', n)

    def _checked(self, gen):
        while True:
            try:
                a = next(gen)
            except StopIteration as stop:
                return stop.value
            if self._diverged >= 2:
                raise _Diverged(f"measured gripper {self.grip_err:+.2f} off the twin's")
            if self._blocked >= 1:
                raise _Diverged(f"arm held back: joints {self.max_sync_err:.3f} rad off the twin's")
            yield a

    def _lay_down_first(self, goal):
        env = self.twin.env
        part = env.task.part(goal.part).part
        if part.shape == 'nut' and part.across_flats <= 0.04 and goal.seat and hasattr(self.expert, 'lay_nut_flat') and (env.seats[goal.seat].kind == 'hex_pocket') and (abs(float(env.part_pose(goal.part)[1][2, 2])) <= 0.7):
            if (yield from self._to_look(goal.part)):
                self._absent = False
                yield (LOOK, goal.part)
                if self._absent:
                    return
            for _ in range(2):
                if abs(float(env.part_pose(goal.part)[1][2, 2])) > 0.7:
                    return
                yield from self.expert.lay_nut_flat(goal.part)
                if getattr(self.expert, '_held_on_edge', None) == goal.part:
                    self._measured.add(goal.part)
                    _log(f'action {self.steps}: lay-flat of {goal.part} unreachable: placing it from the on-edge grip')
                    return
                yield from self.expert.rest(goal.part)
                self._laid_down.add(goal.part)
                self._measured.discard(goal.part)
            return
        if part.shape != 'bolt' or not goal.seat or env.seats[goal.seat].kind != 'hole_vertical':
            return
        if abs(env.bolt_points(goal.part)['axis'][2]) > 0.3 and (yield from self._to_look(goal.part)):
            self._absent = False
            self._again = None
            yield (LOOK, goal.part)
            if self._absent:
                return
            for _ in range(2):
                if self._again != goal.part or self._absent:
                    break
                self._again = None
                if not (yield from self._to_look(goal.part, self._look_xy.get(goal.part))):
                    break
                yield (LOOK, goal.part)
            self._look_xy.pop(goal.part, None)
            if self._absent:
                return
        for _ in range(2):
            if abs(env.bolt_points(goal.part)['axis'][2]) <= 0.3:
                return
            yield from self.expert.lay_down(goal.part)
            yield from self.expert.rest(goal.part)
            self._laid_down.add(goal.part)
            self._measured.discard(goal.part)

    def _wants_look(self, goal) -> bool:
        if self.look in ('0', 'off', 'no'):
            return False
        if goal.part in self._measured:
            self._measured.discard(goal.part)
            return False
        if self.look == 'all' or self.replans:
            return True
        if not (goal.seat == 'tray' and (not goal.pose)):
            return True
        est_p = self.twin.est_parts.get(goal.part)
        try:
            far = not self._home_sees(self.twin.env.part_pose(goal.part)[0][:2])
        except Exception:
            far = False
        if far or getattr(est_p, 'guess', False):
            return True
        env = self.twin.env
        part = env.task.part(goal.part).part
        _, R = env.part_pose(goal.part)
        resting = abs(R[2, 0]) < 0.3 if part.shape == 'bolt' else abs(R[2, 2]) > 0.7
        same = sum((1 for k in self.twin.kit_of.values() if k == self.twin.kit_of[goal.part]))
        return not resting or same > 1

    def _upright(self, name: str) -> bool:
        try:
            env = self.twin.env
            return env.task.part(name).part.shape == 'bolt' and abs(float(env.part_pose(name)[1][2, 0])) > 0.3
        except Exception:
            return False

    def _to_look(self, name: str, xy=None):
        import data.expert as E
        ex, env = (self.expert, self.twin.env)
        try:
            part = env.task.part(name).part
            pos, R = env.part_pose(name)
            if pos[2] > 0.08:
                return False
            if part.shape == 'bolt':
                ax = R[:, 0]
                if 0.3 < abs(ax[2]) < 0.95 and xy is None:
                    return False
                yaw = math.atan2(ax[1], ax[0]) + math.pi / 2 if abs(ax[2]) <= 0.3 else 0.0
            else:
                nrm = R[:, 2]
                yaw = math.atan2(R[1, 0], R[0, 0]) if abs(nrm[2]) > 0.7 else math.atan2(nrm[1], nrm[0]) + math.pi / 2
            long = part.length + part.head_height if part.shape == 'bolt' and abs(R[2, 0]) <= 0.3 else 0.0
            if xy is not None:
                for y in (yaw, 0.0, yaw + math.pi / 2, math.pi / 2):
                    if (yield from self._look_from_above(np.asarray(xy, float)[:2], y, 0.0, strict=True)):
                        return True
                return (yield from self._look_from_above(np.asarray(xy, float)[:2], yaw, 0.0))
            return (yield from self._look_from_above(pos[:2], yaw, long))
        except Exception as exc:
            _log(f'look at {name} skipped ({exc!r})')
            return False

    def _look_from_above(self, xy, yaw: float, long: float=0.0, strict: bool=False):
        import data.expert as E
        from perception.fk import wrist_camera
        ex, env = (self.expert, self.twin.env)
        xy = np.asarray(xy, float)[:2]
        rot = E._top_down(ex._yaw_near(yaw))
        pin = os.environ.get('RC_LOOK_PIN', '1') == '1'
        if pin:
            y0 = E._wrap(yaw)
            y_pin = y0 if -math.pi / 2 <= y0 < math.pi / 2 else E._wrap(y0 + math.pi)
            rot = E._top_down(y_pin)
            if ex.reachable_z(xy, rot) is None:
                rot = E._top_down(E._wrap(y_pin + math.pi))
        if not pin and os.environ.get('RC_YAW_JOINT', '0') == '1':
            best = None
            for cand in (rot, E._top_down(ex._yaw_near(yaw) + math.pi)):
                z = ex.reachable_z(xy, cand)
                q = None if z is None else next((qq for qq in (ex.ik(np.array([xy[0], xy[1], z]), cand, sd) for sd in ex._seeds()) if qq is not None), None)
                if q is not None:
                    c = float(np.max(np.abs(np.asarray(q)[:6] - np.asarray(env.target)[:6])))
                    if best is None or c < best[0] - 1e-06:
                        best = (c, cand)
            if best is not None:
                rot = best[1]
        q1 = None
        for back in (0.0,) if strict else (0.0, 0.01, 0.02, 0.03, 0.04, 0.05):
            r = float(np.linalg.norm(xy))
            p0 = xy * (1.0 - back / r) if r > back + 0.1 else xy
            z = ex.reachable_z(p0, rot)
            if z is None:
                continue
            q1 = next((q for q in (ex.ik(np.array([p0[0], p0[1], z]), rot, sd) for sd in ex._seeds()) if q is not None), None)
            if q1 is not None:
                if back:
                    _log(f'action {self.steps}: look from {1000 * back:.0f} mm nearer the base (reach edge)')
                xy = p0
                break
        if q1 is None:
            return False
        off = wrist_camera(q1).pos[:2] - xy
        target = None
        most = float(np.clip((143.0 - 0.5 * long / 0.00117 - 18.0) / 89.0, 0.3, 1.0))
        for frac in (most,) if strict else (most, 0.6 * most, 0.0):
            p2 = xy - frac * off
            zz = ex.reachable_z(p2, rot)
            if zz is not None:
                target = np.array([p2[0], p2[1], zz])
                self._look_frac = frac
                break
        if target is None:
            return False
        palm, prot = ex.fk(env.target)
        if palm[2] < E.SAFE_Z - 0.01:
            yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
        yield from ex.move(target, rot)
        yield from self._flush_motion()
        return True

    def _verify_seat(self, goal):
        env = self.twin.env
        part = env.task.part(goal.part).part
        seat = env.seats[goal.seat]
        _, rot = self.expert.fk(env.target)
        if not (yield from self._look_from_above(np.asarray(seat.xy, float), math.atan2(rot[1, 1], rot[0, 1]))):
            return False
        self._seat_seen = None
        yield (LOOK, ('seat', goal.part, goal.seat))
        seen = self._seat_seen
        if not seen or not seen['off']:
            return False
        yaw = seen['yaw'] if seen['yaw'] is not None else math.atan2(env.part_pose(goal.part)[1][1, 0], env.part_pose(goal.part)[1][0, 0])
        self.twin.move_part(goal.part, np.array([seen['xy'][0], seen['xy'][1], seat.top_z + 0.5 * part.thickness + 0.001]), self.twin.tt._yaw_quat(yaw))
        return True

    def _look_seat(self, obs: dict, name: str, seat_id: str) -> None:
        self._seat_seen = None
        try:
            from perception.estimator import decode_image
            from perception.wrist_look import measure_part
            tw, env = (self.twin, self.twin.env)
            part = env.task.part(name).part
            seat = env.seats[seat_id]
            dims = dict(shape=part.shape, across_flats=part.across_flats, thickness=part.thickness, length=part.length, head_height=part.head_height, outer_diameter=getattr(part, 'outer_diameter', 0.0), diameter=getattr(part, 'diameter', 0.0))
            why: list = []
            base = seat.floor_z if seat.kind == 'hex_pocket' else seat.top_z
            m = measure_part(decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], tw.kit_of[name], dims, seat.xy, 'flat', why=why, max_shift=0.03, z_base=float(base))
            if m is None or m['state'] != 'flat':
                _log(f"action {self.steps}: seat check {name} in {seat_id}: not seen ({'; '.join(why[-2:])})")
                return
            dxy = float(np.linalg.norm(np.asarray(m['pos'][:2]) - np.asarray(seat.xy, float)))
            turn = 0.0
            if part.shape == 'nut' and seat.kind == 'hex_pocket' and ('flat_yaw' in m):
                step = math.pi / 3
                turn = (m['flat_yaw'] - (seat.flat_normal_yaw - math.pi / 2 + math.pi / 6) + step / 2) % step - step / 2
            limit = 0.004 if seat.kind == 'hex_pocket' else 0.005
            off = dxy > limit or abs(turn) > math.radians(12.0)
            self._seat_seen = {'off': off, 'xy': [float(m['pos'][0]), float(m['pos'][1])], 'yaw': m.get('flat_yaw')}
            _log(f"action {self.steps}: seat check {name} in {seat_id}: {1000 * dxy:.1f} mm off centre, flats {math.degrees(turn):+.0f} deg -> {('NOT seated, placing it again' if off else 'seated')}")
        except Exception as exc:
            _log(f'action {self.steps}: seat check {name} failed ({exc!r})')

    def _flush_motion(self):
        flush = getattr(self.expert, '_flush', None)
        if flush is not None:
            yield from flush()

    def _held_part(self) -> str | None:
        env = self.twin.env
        palm = env.data.site_xpos[env.tip]
        best = None
        for tp in self.twin.task.parts:
            pos = env.part_pose(tp.name)[0]
            d = float(np.linalg.norm(pos - palm))
            if pos[2] > 0.045 and d < 0.22 and (self.twin.fixture.distance(pos[:2]) > 0.0) and (best is None or d < best[0]):
                best = (d, tp.name)
        return None if best is None or self.twin.gripper_opening() > 0.9 else best[1]

    def _set_down(self, name: str):
        import data.expert as E
        ex, env = (self.expert, self.twin.env)
        part = env.task.part(name).part
        pos, rot = ex.fk(env.target)
        z_high = max(float(pos[2]), 0.3)
        yield from ex.line(np.array([pos[0], pos[1], z_high]), rot, E.LIFT)
        spot = ex.free_spot(np.array([0.66, -0.31]))
        yield from ex.move(np.array([spot[0], spot[1], z_high]), rot)
        yield from self._flush_motion()
        extent = part.length + part.head_height if part.shape == 'bolt' else max(part.across_flats * 2 / math.sqrt(3.0), getattr(part, 'outer_diameter', 0.0))
        drop = float(env.part_pose(name)[0][2]) - (0.5 * extent + 0.015)
        if drop > 0.01:
            palm, rot = ex.fk(env.target)
            yield from ex.line(np.array([palm[0], palm[1], palm[2] - drop]), rot, 0.012)
            yield from self._flush_motion()
    _GRIP_W = (0.0, 0.016, 0.024, 0.03, 0.046, 0.0531)
    _GRIP_G = (0.073, 0.147, 0.218, 0.255, 0.357, 0.399)

    def _pad_reach(self) -> float:
        mujoco = self.twin.mj
        m, d = (self.twin.env.model, self.twin.env.data)
        palm, R = (d.site_xpos[self.twin.env.tip], d.site_xmat[self.twin.env.tip].reshape(3, 3))
        reach = 0.0
        for g in range(m.ngeom):
            if 'pad' not in (m.geom(g).name or '') or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            c, Rg, h = (d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g])
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        reach = max(reach, float(R[:, 2] @ (c + Rg @ (h * np.array([sx, sy, sz])) - palm)))
        return reach if reach > 0.03 else 0.095

    def _press_nut(self, name: str, seat_id: str):
        import data.expert as E
        ex, env, tt = (self.expert, self.twin.env, self.twin.tt)
        part, seat = (env.task.part(name).part, env.seats[seat_id])
        _, quat = env.seated_pose(tt.Goal(part=name, seat=seat_id))
        yaw = 2.0 * math.atan2(float(quat[3]), float(quat[0])) + math.pi / 6
        rot = E._top_down(ex._yaw_near(yaw))
        width = min(part.hole + 0.006, part.across_flats - 0.014)
        if width > self._GRIP_W[-1]:
            k = (self._GRIP_G[-1] - self._GRIP_G[-2]) / (self._GRIP_W[-1] - self._GRIP_W[-2])
            grip = float(min(1.0, self._GRIP_G[-1] + k * (width - self._GRIP_W[-1])))
        else:
            grip = float(np.interp(width, self._GRIP_W, self._GRIP_G))
        yield from ex.gripper(grip, 4)
        top = seat.floor_z + part.thickness + 0.001
        low = np.array([seat.xy[0], seat.xy[1], top + self._pad_reach()])
        high = low + np.array([0.0, 0.0, 0.06])
        palm, prot = ex.fk(env.target)
        if palm[2] < high[2] - 0.005:
            yield from ex.line(np.array([palm[0], palm[1], max(high[2], E.SAFE_Z if palm[2] < 0.2 else high[2])]), prot, E.RETREAT)
        yield from ex.move(high, rot)
        yield from ex.line(low, rot, 0.004)
        yield from self._flush_motion()
        yield from self._hold(6)
        yield from ex.line(high, rot, 0.012)
        yield from self._flush_motion()
        _log(f'action {self.steps}: pressed {name} to {1000.0 * (top - seat.floor_z):.1f} mm over the floor of {seat_id}')

    def _lost(self) -> list:
        tw = self.twin
        return [(t['kit_id'], t.get('seat') or t.get('on')) for t in tw.unmatched] + [(t['kit_id'], t.get('seat') or t.get('on')) for t, _ in tw.fallback]

    def _identify(self):
        while self._close_looks < 3:
            tw = self.twin
            kinds = {k.split('_')[0] for k, _ in self._lost()}
            if not kinds:
                return
            taken = {n for _, n in tw.fallback}
            cands = []
            for n, kit in tw.kit_of.items():
                if kit.split('_')[0] not in kinds or n in self.parts_done:
                    continue
                xy = np.asarray(tw.env.part_pose(n)[0][:2], float)
                if any((np.linalg.norm(xy - w) < 0.025 for w in self._nadir_xy)):
                    continue
                cands.append((0 if n in taken else 1 if not self._home_sees(xy) else 2, n))
            if not cands:
                return
            name = min(cands)[1]
            self._close_looks += 1
            self._nadir_xy.append(np.asarray(tw.env.part_pose(name)[0][:2], float).copy())
            self.expert = expert_class()(tw.env, scene=_FedScene(tw.env, _Feed([])))
            if not (yield from self._to_look(name)):
                continue
            self._absent, self._again = (False, None)
            _log(f'action {self.steps}: no part of its own class for {self._lost()}: looking at {name} from above')
            yield (LOOK, name)
            for _ in range(2):
                if self._again != name or self._absent:
                    break
                self._again = None
                if not (yield from self._to_look(name, self._look_xy.get(name))):
                    break
                yield (LOOK, name)
            self._look_xy.pop(name, None)
    SURVEY_CENTRES = ((0.82, -0.35), (0.84, -0.05), (0.67, -0.28))

    def _home_sees(self, xy) -> bool:
        from perception.fk import wrist_camera
        if self._home_cam is None:
            self._home_cam = wrist_camera(self.home_q)
        cam = self._home_cam
        uv, ok = cam.project(np.array([[float(xy[0]), float(xy[1]), 0.01]]))
        return bool(ok[0]) and 40.0 <= uv[0][0] <= cam.width - 40.0 and (40.0 <= uv[0][1] <= cam.height - 40.0)

    def _unseen_needed(self) -> dict:
        out = {}
        tw = self.twin
        for g in tw.task.goals:
            for n in (g.part, g.on):
                if n and n in tw.kit_of and (n not in self.parts_done) and (n not in out):
                    xy = np.asarray(tw.env.part_pose(n)[0][:2], float).copy()
                    if not self._home_sees(xy):
                        out[n] = xy
        return out

    def _survey_views(self) -> list:
        import data.expert as E
        from perception.fk import wrist_camera
        ex = self.expert
        fixture = self.twin.fixture
        grid = np.array([[x, y, 0.01] for x in np.arange(0.4, 0.96, 0.05) for y in np.arange(-0.56, 0.29, 0.05) if fixture.distance(np.array([x, y])) > 0.01 and (not self._home_sees((x, y)))])
        views = []
        for centre in self.SURVEY_CENTRES:
            centre = np.asarray(centre, float)
            best = None
            for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                rot = E._top_down(yaw)
                z = ex.reachable_z(centre, rot)
                if z is None:
                    continue
                q = next((q for q in (ex.ik(np.array([centre[0], centre[1], z]), rot, sd) for sd in ex._seeds()) if q is not None), None)
                if q is None:
                    continue
                cam = wrist_camera(q)
                seen = int(np.sum(self._in_picture(cam, grid))) if len(grid) else 0
                if best is None or seen > best[0]:
                    best = (seen, np.array([centre[0], centre[1], z]), rot, cam)
            if best is not None:
                views.append(best[1:])
        return views

    @staticmethod
    def _in_picture(cam, pts) -> np.ndarray:
        uv, ok = cam.project(np.asarray(pts, float).reshape(-1, 3))
        return ok & (uv[:, 0] > 20) & (uv[:, 0] < cam.width - 20) & (uv[:, 1] > 20) & (uv[:, 1] < 215)

    def _survey(self, points=None, first_find: bool=False):
        import data.expert as E
        if self._surveys >= 2:
            return False
        self._surveys += 1
        rebuilt = False
        try:
            views = self._survey_views()
            yield from self.expert.gripper(1.0, 4)
        except Exception as exc:
            _log(f'action {self.steps}: survey skipped ({exc!r})')
            return False
        todo = [np.array([p[0], p[1], 0.01]) for p in points or []]
        lost = any((not any((bool(self._in_picture(v[2], t)[0]) for v in views)) for t in todo))
        self._survey_lost = False
        while views:
            lost = lost or self._survey_lost
            pick = None
            if todo:
                counts = [int(np.sum(self._in_picture(v[2], np.array(todo)))) for v in views]
                if max(counts) > 0:
                    pick = int(np.argmax(counts))
            if pick is None:
                if not (lost or self.twin.unmatched or self.twin.fallback or first_find):
                    break
                pick, todo = (0, [])
            target, rot, cam = views.pop(pick)
            if todo:
                keep = ~self._in_picture(cam, np.array(todo))
                todo = [t for t, k in zip(todo, keep) if k]
            try:
                ex, env = (self.expert, self.twin.env)
                palm, prot = ex.fk(env.target)
                if palm[2] < E.SAFE_Z - 0.01:
                    yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
                yield from ex.move(target, rot)
                yield from self._flush_motion()
            except Exception as exc:
                _log(f'action {self.steps}: survey pose skipped ({exc!r})')
                continue
            self._absent = False
            yield (LOOK, ('survey',))
            if self._absent:
                rebuilt = True
                self.expert = expert_class()(self.twin.env, scene=_FedScene(self.twin.env, _Feed([])))
                if first_find:
                    break
        self._absent = rebuilt
        return rebuilt

    def _survey_keep(self, targets: list, new: list, parts: list) -> list:
        import re
        key = lambda kit, where: (str(kit), re.sub('_\\d+$', '', str(where or '')))
        delivered = [key(k, w) for k, w in self._delivered]
        keep = []
        for t in self.targets:
            k = key(t['kit_id'], t.get('seat') or t.get('on'))
            if k in delivered:
                delivered.remove(k)
                continue
            if t.get('seat') and t.get('seat') != 'tray' and (not t.get('on')) and (t.get('seat') in self.seats_done):
                continue
            keep.append({kk: v for kk, v in t.items() if kk not in ('part_index', 'on_index')})
        have = {key(t['kit_id'], t.get('seat') or t.get('on')) for t in targets}
        lost = [t for t in keep if key(t['kit_id'], t.get('seat') or t.get('on')) not in have]
        had = set(self.twin.kit_of.values())
        found = {str(m.get('kit_id')) for m in new} - had
        present = {str(p.kit_id) for p in parts}
        if not lost or len(targets) >= len(keep) or (not any((t['kit_id'] in found for t in lost))):
            return targets
        keep = [t for t in keep if t['kit_id'] in present and (not t.get('on') or t['on'] in present)]
        if len(keep) <= len(targets):
            return targets
        _log(f"action {self.steps}: survey: the goals read again lost {[(t['kit_id'], t.get('seat') or t.get('on')) for t in lost]}; keeping the goals read before the survey")
        return keep

    def _look_survey(self, obs: dict) -> None:
        try:
            from perception.estimator import decode_image
            from perception.scene import PartEstimate
            from perception.wrist_look import survey
            tw, env = (self.twin, self.twin.env)
            kits = {k: dict(shape=v.shape, across_flats=v.across_flats, thickness=v.thickness, length=v.length, head_height=v.head_height, outer_diameter=getattr(v, 'outer_diameter', 0.0)) for k, v in tw.tt.KIT.items()}
            names = [tp.name for tp in tw.task.parts]
            at = {n: np.asarray(env.part_pose(n)[0][:2], float).copy() for n in names}
            side = [n for n in names if n not in self.parts_done and (not self._home_sees(at[n])) and (not any((np.linalg.norm(at[n] - w) < 0.025 for w in self._wrist_xy)))]
            inside = lambda xy: 0.4 < xy[0] < 0.95 and -0.58 < xy[1] < 0.4 and (tw.fixture.distance(xy) > 0.01)
            found = survey(decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], kits, [at[n] for n in names if n not in side], inside=inside)
            est = truth_estimate(env)
            done = tuple((i for i, n in enumerate(names) if n in self.parts_done))
            from perception.fk import wrist_camera
            cam = wrist_camera(obs['proprio']['joint_pos'])
            new, fixed, marked, loose = ([], [], [], [])
            same = len(est.parts) == len(names)
            kind = lambda k: str(k).split('_')[0]

            def moved(n, xy):
                q = est.parts[names.index(n)]
                q.pos = [float(xy[0]), float(xy[1]), float(q.pos[2])]
                fixed.append((n, round(1000 * float(np.linalg.norm(xy - at[n])))))
            for m in found:
                xy = np.asarray(m['pos'][:2], float)
                d, n = min(((float(np.linalg.norm(xy - at[n])), n) for n in side), default=(9.0, None))
                if n is not None and d < 0.06 and same:
                    if kind(m['kit_id']) == kind(tw.kit_of[n]):
                        side.remove(n)
                        self._wrist_xy.append(xy)
                        if d > 0.012:
                            moved(n, xy)
                    continue
                loose.append(m)

            def rests(n):
                R = env.part_pose(n)[1]
                return abs(R[2, 0]) < 0.3 if env.task.part(n).part.shape == 'bolt' else abs(R[2, 2]) > 0.7
            for m in loose:
                xy = np.asarray(m['pos'][:2], float)
                self._wrist_xy.append(xy)
                gone = [n for n in side if same and kind(tw.kit_of[n]) == kind(m['kit_id']) and rests(n) and (float(np.linalg.norm(xy - at[n])) < 0.15) and (not inside(at[n]) or bool(self._in_picture(cam, [at[n][0], at[n][1], 0.01])[0]))]
                if gone:
                    side.remove(gone[0])
                    moved(gone[0], xy)
                    continue
                p = PartEstimate(m['kit_id'], list(m['pos']), list(m['axis']), m['state'], 0.5, {})
                if 'flat_yaw' in m:
                    p.yaw = float(m['flat_yaw'])
                p.guess = True
                new.append(m)
                est.parts.append(p)
                marked.append(p)
            needed = {n for g in tw.task.goals for n in (g.part, g.on) if n}
            self._survey_lost = any((n in needed and rests(n) and bool(self._in_picture(cam, [at[n][0], at[n][1], 0.01])[0]) for n in side))
            if not new and (not fixed):
                _log(f'action {self.steps}: survey: nothing new on the table' + (' (a needed part is not where the side views put it)' if self._survey_lost else ''))
                return
            targets = [t for t in self._retarget(est.parts, views=True) if t.get('part_index') not in done and (not (t.get('seat') in self.seats_done and (not t.get('on'))))]
            if os.environ.get('RC_SURVEY_KEEP', '1') == '1':
                targets = self._survey_keep(targets, new, est.parts)
            _log(f"action {self.steps}: survey: new {[(m['kit_id'], m['state']) for m in new]}" + (f', corrected {fixed}' if fixed else '') + f"; goals now {[(t['kit_id'], t.get('seat') or 'on ' + str(t.get('on'))) for t in targets]}")
            if not targets:
                return
            est.targets = targets
            twin = EngineTwin(est, env.data.qpos[:6].copy(), float(obs['proprio'].get('gripper', 1.0)), instruction=self.instruction, done_parts=done)
            if not twin.task.goals:
                return
            twin.env.target = self.q_cmd.copy()
            twin.env.q_cmd = self.q_cmd.copy()
            self.twin = twin
            self.todo = list(twin.task.goals)
            self.parts_done = {twin.name_of[i] for i in done if i in twin.name_of}
            self._measured = set()
            self._absent = True
            self._describe(f'action {self.steps}: survey: twin rebuilt')
        except Exception as exc:
            _log(f'action {self.steps}: survey failed ({exc!r})')

    def _go_up(self):
        ex = self.expert
        try:
            yield from ex.gripper(1.0, 4)
            yield from ex.rise()
        except Exception as exc:
            _log(f'action {self.steps}: rising failed ({exc!r})')

    def _go_home(self):
        ex = self.expert
        try:
            held = self._held_part()
            if held is not None and self.grip_meas > self.EMPTY_HAND:
                _log(f'action {self.steps}: {held} is in the hand: setting it down on the table first')
                yield from self._set_down(held)
        except Exception as exc:
            _log(f'setting the held part down failed ({exc!r}); opening here')
        try:
            yield from ex.gripper(1.0, 4)
            pos, rot = ex.fk(self.twin.env.target)
            if pos[2] < 0.3 and getattr(self, '_slow_rise', False):
                self._slow_rise = False
                yield from ex.line(np.array([pos[0], pos[1], min(0.3, pos[2] + 0.05)]), rot, 0.006)
                pos, rot = ex.fk(self.twin.env.target)
            if pos[2] < 0.3:
                yield from ex.line(np.array([pos[0], pos[1], 0.3]), rot, 0.02)
        except Exception as exc:
            _log(f'rise before going home failed ({exc!r}); moving in joint space')
        yield from ex.move_q(self.home_q)
        yield from self._flush_motion()
        yield from ex.settle()

    def _remaining(self, obs: dict, est) -> list[dict]:
        left = {}
        for p in est.parts:
            if on_table(p, self.twin.fixture):
                left[p.kit_id] = left.get(p.kit_id, 0) + 1
        try:
            from perception.classical import gripper_mask, goal_targets
            from perception.estimator import decode_image
            from perception.fk import wrist_camera
            now = goal_targets(decode_image(obs['images']['wrist']), wrist_camera(obs['proprio']['joint_pos']), self.fixture, exclude=gripper_mask())
            occupied = {t['seat'] for t in now if t.get('seat') and t['seat'] != 'tray'}
            in_tray = sum((1 for t in now if t.get('seat') == 'tray'))
        except Exception as exc:
            _log(f'seat check failed ({exc!r}); going by the parts left on the table')
            occupied, in_tray = (None, None)
        out = []
        tray_targets = [t for t in self.targets if t.get('seat') == 'tray']
        delivered = list(self._delivered)
        for t in self.targets:
            key = (t['kit_id'], t.get('seat') or t.get('on') or '')
            was_placed = key in delivered
            if was_placed:
                delivered.remove(key)
            if not left.get(t['kit_id']):
                family = t['kit_id'].split('_')[0]
                if was_placed or not any((k.split('_')[0] == family for k in left)):
                    continue
            if t.get('seat') == 'tray':
                if in_tray is not None and in_tray >= len(tray_targets):
                    continue
            elif occupied is not None and t.get('seat') in occupied and (not t.get('on')):
                continue
            out.append({k: v for k, v in t.items() if k not in ('part_index', 'on_index')})
        return out

    @staticmethod
    def _network_detector() -> bool:
        for mod in ('policy.sources', 'submission.policy.sources'):
            try:
                est = getattr(__import__(mod, fromlist=['_ESTIMATOR']), '_ESTIMATOR', None)
            except ImportError:
                continue
            return est is not None and hasattr(est, 'model')
        return False

    def _net_look(self, obs: dict, kit_id: str, xy) -> dict | None:
        try:
            est = None
            for mod in ('policy.sources', 'submission.policy.sources'):
                try:
                    est = getattr(__import__(mod, fromlist=['_ESTIMATOR']), '_ESTIMATOR', None)
                    break
                except ImportError:
                    continue
            if est is None or not hasattr(est, 'model'):
                return None
            from perception.estimator import decode_image
            from perception.net_post import look
            found = look(est, decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], hint_xy=[float(xy[0]), float(xy[1])], kit_id=kit_id)
            return found[0] if found else None
        except Exception as exc:
            _log(f'action {self.steps}: network look failed ({exc!r})')
            return None

    def _look_part(self, obs: dict, name: str) -> None:
        t0 = time.monotonic()
        try:
            from perception.estimator import decode_image
            from perception.wrist_look import measure_part
            tw, env = (self.twin, self.twin.env)
            part = env.task.part(name).part
            pos, R = env.part_pose(name)
            flat = part.shape != 'bolt' and abs(R[2, 2]) > 0.7
            if part.shape == 'bolt':
                state = 'lying' if abs(R[2, 0]) <= 0.3 else 'standing'
            else:
                state = 'flat' if flat else 'on_edge'
            dims = dict(shape=part.shape, across_flats=part.across_flats, thickness=part.thickness, length=part.length, head_height=part.head_height, outer_diameter=getattr(part, 'outer_diameter', 0.0), diameter=getattr(part, 'diameter', 0.0))
            why: list = []
            kits = {k: dict(shape=v.shape, across_flats=v.across_flats, thickness=v.thickness, length=v.length, head_height=v.head_height, outer_diameter=getattr(v, 'outer_diameter', 0.0)) for k, v in tw.tt.KIT.items()}
            wide = self.replans > 0 or name in self._laid_down or getattr(tw.est_parts.get(name), 'guess', False)
            hint = self._look_xy.pop(name, None)
            near: list = []
            shift = (0.5 * (part.length + part.head_height) + 0.03 if part.shape == 'bolt' else 0.07) if wide else 0.035
            if hint is not None:
                m = measure_part(decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], tw.kit_of[name], dims, hint, state, axis_hint=R[:, 0], why=why, kits=kits, max_shift=0.03, near=near)
                if m is not None:
                    m['shift_mm'] = round(1000 * float(np.linalg.norm(np.asarray(m['pos'][:2]) - pos[:2])), 1)
            else:
                m = measure_part(decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], tw.kit_of[name], dims, pos[:2], state, axis_hint=R[:, 0], why=why, kits=kits, max_shift=shift, near=near)
            nut_turn = part.shape == 'nut' and m is not None and (m['state'] != state)
            net = self._net_look(obs, tw.kit_of[name], pos[:2]) if m is None or part.shape == 'bolt' or nut_turn else None
            n_axis = np.asarray((net or {}).get('axis') or [0.0, 0.0, 0.0], float)
            n_conf = float((net or {}).get('conf') or 0.0)
            est_p = tw.est_parts.get(name)
            if m is not None and os.environ.get('RC_SIZE_LOCK', '1') == '1':
                m = self._size_lock_look(name, m, kits, why)
            if m is not None and m.get('kit_id') and (m['kit_id'] != tw.kit_of[name]) and self._network_detector():
                other = m['kit_id'].split('_')[0] != tw.kit_of[name].split('_')[0]
                sure = est_p is not None and (not getattr(est_p, 'guess', False)) and (float(getattr(est_p, 'conf', 0.0)) >= 0.93) and self._home_sees(np.asarray(est_p.pos, float)[:2])
                edge = part.shape == 'nut' and m.get('state') == 'on_edge'
                if other or sure or edge:
                    why.append(f"blob says {m['kit_id']}, kept {tw.kit_of[name]} ({('family' if other else 'network sure' if sure else 'nut on edge')})")
                    m.pop('kit_id', None)
            if nut_turn and m is not None and (net is not None) and (n_conf >= 0.9) and (net.get('state') in ('flat', 'on_edge')) and (net.get('state_from') == 'faces') and (net['state'] != m['state']) and (np.linalg.norm(np.asarray(net['pos'][:2]) - np.asarray(m['pos'][:2])) < 0.03):
                m = {'pos': [float(v) for v in net['pos']], 'axis': [float(v) for v in (n_axis if np.linalg.norm(n_axis) > 0.5 else R[:, 2])], 'state': net['state'], 'blob_mm': m.get('blob_mm', [0.0, 0.0]), 'shift_mm': round(1000 * float(np.linalg.norm(np.asarray(net['pos'][:2]) - pos[:2])), 1), 'head_from': 'network state'}
            if net is not None and m is not None and (m['state'] == 'lying') and (n_conf >= 0.8) and (np.linalg.norm(n_axis[:2]) > 0.5) and (float(np.asarray(m['axis'][:2]) @ n_axis[:2]) < 0.0):
                ends = [v for v in m.get('w_ends_loose') or m.get('w_ends') or [] if v]
                keep_head = os.environ.get('RC_LOOK_KEEP_HEAD', '1') == '1' and part.shape == 'bolt' and (n_conf >= 0.85) and (float(R[:2, 0] @ n_axis[:2]) > 0.0) and (float(R[:2, 0] @ np.asarray(m['axis'][:2])) < 0.0)
                ambiguous = m.get('headless') or len(ends) < 2 or max(ends) < 1.25 * min(ends)
                if keep_head and (not ambiguous):
                    _log(f'action {self.steps}: look kept {name} head: network {n_conf:.3f} agrees with pre-look end')
                if keep_head or ambiguous:
                    m['axis'] = [-m['axis'][0], -m['axis'][1], 0.0]
                    m['head_from'] = 'network'
            from perception.fk import wrist_camera
            under = np.asarray(wrist_camera(obs['proprio']['joint_pos']).pos[:2], float)
            if m is not None and m['state'] == 'standing' and (self._recentred.get(name, 0) < 2) and (float(np.linalg.norm(np.asarray(m['pos'][:2], float) - under)) > 0.012):
                from perception.wrist_look import at_height
                self._recentred[name] = self._recentred.get(name, 0) + 1
                m.pop('kit_id', None)
                if m.get('uv'):
                    self._look_xy[name] = at_height(obs['proprio']['joint_pos'], m['uv'], 0.5 * (part.length + part.head_height))
                self._again = name
            if m is not None and m['state'] == 'standing' and (self._again != name) and (float(np.linalg.norm(np.asarray(m['pos'][:2], float) - under)) <= 0.012):
                from perception.wrist_look import _size_error
                err = _size_error(m, kits[m.get('kit_id') or tw.kit_of[name]])
                if err > 0.15:
                    why.append(f"the round blob {m['blob_mm']} mm is {100 * err:.0f} % off a bolt head")
                    self._not_it.setdefault(name, []).append([float(m['pos'][0]), float(m['pos'][1])])
                    m = None
            taken = [np.asarray(env.part_pose(n)[0][:2], float) for n in tw.kit_of if n != name]
            taken += [np.asarray(x, float) for x in self._not_it.get(name, [])]
            near = [c for c in near if c[4] >= 150 and all((np.linalg.norm(np.asarray(c[1]) - o) > 0.03 for o in taken))]
            if m is None and near and (self._recentred.get(name, 0) < 2):
                d, xy, cut, uv, _ = min(near)
                if (cut or d > 0.012) and d < shift + 0.06:
                    if part.shape == 'bolt' and (not cut):
                        from perception.wrist_look import at_height
                        xy = at_height(obs['proprio']['joint_pos'], uv, 0.5 * (part.length + part.head_height))
                    self._recentred[name] = self._recentred.get(name, 0) + 1
                    self._look_xy[name] = xy
                    self._again = name
                    _log(f"action {self.steps}: look at {name}: nothing fits from here ({'; '.join(why[-2:])}); looking again from above the blob {1000 * d:.0f} mm away")
                    return
            if m is None and net is not None and (n_conf >= 0.5) and (net.get('state') in ('lying', 'flat', 'standing', 'on_edge')) and (np.linalg.norm(np.asarray(net['pos'][:2]) - pos[:2]) < 0.08):
                axis = n_axis if np.linalg.norm(n_axis) > 0.5 else np.asarray(R[:, 0] if part.shape == 'bolt' else [0, 0, 1.0])
                m = {'pos': [float(v) for v in net['pos']], 'axis': [float(v) for v in axis], 'state': net['state'], 'blob_mm': [0.0, 0.0], 'shift_mm': round(1000 * float(np.linalg.norm(np.asarray(net['pos'][:2]) - pos[:2])), 1), 'head_from': 'network look'}
            if m is not None and m.get('kit_id') and (m['kit_id'] != tw.kit_of[name]):
                idx = [tp.name for tp in tw.task.parts].index(name)
                if self._resize_part(name, m, obs):
                    if os.environ.get('RC_SIZE_LOCK', '1') == '1' and idx < len(self.twin.task.parts):
                        self.__dict__.setdefault('_size_locks', {})[self.twin.task.parts[idx].name] = m['kit_id']
                    self._absent = True
                    return
                m = None
                why.append('size change not applied')
            if m is None and (not self._home_sees(pos[:2]) or getattr(est_p, 'guess', False)) and (name not in self._widened):
                self._widened.add(name)
                why2: list = []
                m2 = measure_part(decode_image(obs['images']['wrist']), obs['proprio']['joint_pos'], tw.kit_of[name], dims, pos[:2], state, axis_hint=R[:, 0], why=why2, max_shift=0.15)
                others = [np.asarray(env.part_pose(n)[0][:2], float) for n in tw.kit_of if n != name]
                if m2 is not None and (not m2.get('kit_id')) and all((np.linalg.norm(np.asarray(m2['pos'][:2]) - o) > 0.03 for o in others)):
                    _log(f"action {self.steps}: look at {name}: not where it was believed; found {m2['shift_mm']:.0f} mm away (wide search)")
                    m = m2
            if m is None:
                twice = sum((1 for k in tw.kit_of.values() if k == tw.kit_of[name])) > 1
                nothing = bool(why) and all(('no blob' in w for w in why))
                missed = any((k == tw.kit_of[name] and float(np.linalg.norm(xy - pos[:2])) < 0.03 for k, xy in self._missed))
                if (nothing or twice or missed) and self._drop_part(name, obs):
                    self._absent = True
                    return
                if nothing:
                    self._blind.add(name)
                _log(f"action {self.steps}: look at {name}: kept the estimate ({'; '.join(why[-2:])})")
                return
            p = type('Measured', (), {})()
            p.pos, p.axis, p.state, p.keypoints = (m['pos'], m['axis'], m['state'], {})
            p.yaw = math.atan2(R[1, 0], R[0, 0])
            if 'flat_yaw' in m and os.environ.get('RC_TWIN_TEST_NOFLATS') != '1':
                step = math.pi / 3
                p.yaw += (m['flat_yaw'] - p.yaw + step / 2) % step - step / 2
            new_pos, quat = part_start(tw.tt, part, p, tw.fixture)
            tw.move_part(name, new_pos, quat)
            self._measured.add(name)
            self._wrist_xy.append(np.asarray(new_pos[:2], float).copy())
            self._nadir_xy.append(np.asarray(new_pos[:2], float).copy())
            turn = f', flats turned {math.degrees(p.yaw - math.atan2(R[1, 0], R[0, 0])):+.0f} deg' if 'flat_yaw' in m else ''
            if m.get('head_from'):
                turn += f" ({m['head_from']})"
            _log(f"action {self.steps}: look at {name}: {m['state']}, moved {m['shift_mm']} mm in the twin{turn} (blob {m['blob_mm']} mm) in {time.monotonic() - t0:.2f} s")
        except Exception as exc:
            _log(f'action {self.steps}: look at {name} failed ({exc!r}); kept the estimate')

    def _retarget(self, parts: list, views: bool=False) -> list[dict]:
        import re
        targets = self._text_targets(parts, views)
        text = self.instruction.lower()
        out = []
        for t in targets:
            kind = str(t['kit_id']).split('_')[0]
            compared = re.search(f'\\b(small|short|thin|narrow|light|larg|big|long|thick|wide|heav)\\w*\\b[^.,;]{{0,24}}\\b{kind}s?\\b|\\b{kind}s?\\b[^.,;]{{0,6}}\\b(nearer|closer|farther|further)\\b', text)
            if compared and sum((1 for p in parts if str(p.kit_id).startswith(kind + '_'))) < 2:
                _log(f"action {self.steps}: goal {t['kit_id']} -> {t.get('seat') or t.get('on')} not acted on: the text compares two {kind}s and only one is known")
                continue
            out.append(t)
        return out

    def _text_targets(self, parts: list, views: bool=False) -> list[dict]:
        text = None
        for mod in ('policy.sources', 'submission.policy.sources'):
            try:
                text = __import__(mod, fromlist=['text_targets']).text_targets(parts, self.instruction)
                break
            except ImportError:
                continue
        if text is None:
            text = text_targets(parts, self.instruction)
        reread = getattr(self, '_reread', None)
        if views and text and (reread is not None) and (os.environ.get('RC_SURVEY_VIEWS', '1') == '1'):
            try:
                import copy
                trial = [copy.copy(p) for p in parts]
                out = reread(trial)
                if len(out) <= len(text):
                    for p, q in zip(parts, trial):
                        p.kit_id = q.kit_id
                    return out
                _log(f"action {self.steps}: survey: the goal views would add goals to the text's {[(t['kit_id'], t.get('seat') or t.get('on')) for t in text]}; text only")
            except Exception as exc:
                _log(f'action {self.steps}: survey goal re-read with the goal views failed ({exc!r}); text only')
        return text
    SIZE_LOCK_ERR = float(os.environ.get('RC_SIZE_LOCK_ERR', '0.04'))

    def _size_lock_look(self, name: str, m: dict, kits: dict, why: list) -> dict | None:
        from perception.wrist_look import _size_error
        tw = self.twin
        locks = self.__dict__.setdefault('_size_locks', {})
        cur, new = (tw.kit_of[name], m.get('kit_id'))
        try:
            err = float(_size_error(m, kits[new or cur]))
        except Exception:
            return m
        if not new or new == cur:
            if err < self.SIZE_LOCK_ERR and name not in locks:
                locks[name] = cur
                _log(f'action {self.steps}: look at {name}: size locked at {cur} ({100 * err:.1f} % off)')
            return m
        size = lambda k: k.split('_m')[-1].split('x')[0]
        named = set(re.findall('\\bm\\s?(\\d{2})\\b', (self.instruction or '').lower()))
        if name in locks:
            if size(new) in named and size(locks[name]) not in named:
                _log(f'action {self.steps}: look at {name}: locked at {locks[name]}, the instruction names {new}: resized')
                locks.pop(name)
                return m
            why.append(f"blob {m.get('blob_mm')} mm says {new} ({100 * err:.1f} % off), size locked at {locks[name]}")
            return None
        if err >= self.SIZE_LOCK_ERR:
            why.append(f"blob {m.get('blob_mm')} mm says {new} ({100 * err:.1f} % off): not a confident size, kept {cur}")
            return None
        return m

    def _resize_part(self, name: str, m: dict, obs: dict) -> bool:
        tw = self.twin
        try:
            est = truth_estimate(tw.env)
            names = [tp.name for tp in tw.task.parts]
            if len(est.parts) != len(names):
                return False
            p = est.parts[names.index(name)]
            old_kit = p.kit_id
            p.kit_id, p.pos, p.axis, p.state, p.keypoints = (m['kit_id'], list(m['pos']), list(m['axis']), m['state'], {})
            if 'flat_yaw' in m:
                p.yaw = float(m['flat_yaw'])
            done = tuple((i for i, n in enumerate(names) if n in self.parts_done))
            targets = [t for t in self._retarget(est.parts) if t.get('part_index') not in done and (not (t.get('seat') in self.seats_done and (not t.get('on'))))]
            if not targets and (not self._text_targets(est.parts)):

                def seat_for(g):
                    size = m['kit_id'].split('_m')[-1].split('x')[0]
                    own = f"{g.seat.split('_')[0]}_m{size}"
                    return own if g.part == name and g.seat.split('_')[0] in ('hex', 'bore') and (own in tw.tt.SEATS) else g.seat
                targets = [{'kit_id': m['kit_id'] if g.part == name else tw.kit_of[g.part], 'seat': seat_for(g), 'pose': g.pose, 'on': tw.kit_of.get(g.on, ''), 'src': 'text'} for g in self.todo]
            if not targets:
                self.todo = [g for g in self.todo if g.part != name]
                _log(f"action {self.steps}: look at {name}: it is a {m['kit_id']}, not a {old_kit}; no goal is left for it, {len(self.todo)} goal(s) go on")
                return True
            est.targets = targets
            new = EngineTwin(est, tw.env.data.qpos[:6].copy(), float(obs['proprio'].get('gripper', 1.0)), instruction=self.instruction, done_parts=done)
        except Exception as exc:
            _log(f"action {self.steps}: look at {name}: measured as {m.get('kit_id')}, rebuild failed ({exc!r})")
            return False
        if not new.task.goals:
            _log(f"action {self.steps}: look at {name}: measured as {m.get('kit_id')}, but no goal is left for it; kept")
            return False
        new.env.target = self.q_cmd.copy()
        new.env.q_cmd = self.q_cmd.copy()
        self.twin = new
        self.todo = list(new.task.goals)
        self.targets = [{k: v for k, v in t.items() if k not in ('part_index', 'on_index')} for t in targets]
        self.parts_done = {new.name_of[i] for i in done if i in new.name_of}
        self._measured = {n for n, e in new.est_parts.items() if e is p}
        self._wrist_xy.append(np.asarray(m['pos'][:2], float).copy())
        self._nadir_xy.append(np.asarray(m['pos'][:2], float).copy())
        self._describe(f"action {self.steps}: look at {name}: it is a {m['kit_id']}, not a {old_kit} (blob {m['blob_mm']} mm)")
        return True

    def _drop_part(self, name: str, obs: dict) -> bool:
        tw = self.twin
        try:
            est = truth_estimate(tw.env)
            kits = [tw.kit_of[tp.name] for tp in tw.task.parts]
            keep = [i for i, tp in enumerate(tw.task.parts) if tp.name != name]
            est.parts = [p for i, p in enumerate(est.parts) if i in keep] if len(est.parts) == len(kits) else est.parts
            kept = [tp.name for tp in tw.task.parts if tp.name != name]
            done = tuple((i for i, n in enumerate(kept) if n in self.parts_done))
            est.targets = [{'kit_id': tw.kit_of[g.part], 'seat': g.seat, 'pose': g.pose, 'on': tw.kit_of.get(g.on, ''), 'src': 'text'} for g in self.todo]
            q = tw.env.data.qpos[:6].copy()
            new = EngineTwin(est, q, float(obs['proprio'].get('gripper', 1.0)), instruction=self.instruction, done_parts=done)
        except Exception as exc:
            _log(f'action {self.steps}: look at {name}: nothing there, but the rebuild failed ({exc!r})')
            return False
        if not new.task.goals:
            _log(f'action {self.steps}: look at {name}: nothing there, but no other part can take its goal; kept')
            return False
        new.env.target = self.q_cmd.copy()
        new.env.q_cmd = self.q_cmd.copy()
        self.twin = new
        self.todo = list(new.task.goals)
        self.parts_done = {new.name_of[i] for i in done if i in new.name_of}
        self._describe(f'action {self.steps}: look at {name}: nothing there, dropped from the twin')
        return True

    def _relook(self, obs: dict) -> None:
        t0 = time.monotonic()
        old = self.twin
        try:
            est = self.estimate(obs)
            est.fixture = self.fixture
            est.targets = self._remaining(obs, est)
        except Exception as exc:
            _log(f're-estimate failed ({exc!r}); keeping the old twin with no goals')
            old.task = old.tt.TableTask('twin', '', old.task.parts, ())
            return
        pr = obs['proprio']
        if not est.targets:
            old.task = old.tt.TableTask('twin', '', old.task.parts, ())
            return
        try:
            new = EngineTwin(est, pr['joint_pos'], float(pr.get('gripper', 1.0)), instruction=self.instruction)
            if self.safe_pick and new.fallback:
                done_kits: dict = {}
                for k, _ in self._delivered:
                    done_kits[k] = done_kits.get(k, 0) + 1
                bad = {name for _, name in new.fallback if done_kits.get(new.kit_of[name], 0) >= sum((1 for k in new.kit_of.values() if k == new.kit_of[name]))}
                if bad:
                    _log(f'rebuild: no goal for {sorted(bad)}: parts of a class already placed')
                    new.task = new.tt.TableTask('twin', '', new.task.parts, tuple((g for g in new.task.goals if g.part not in bad)))
            if not new.task.goals:
                raise RuntimeError('no goal of the remaining targets can be built')
            self.twin = new
        except Exception as exc:
            _log(f'rebuild failed ({exc!r}); keeping the old twin with no goals')
            old.task = old.tt.TableTask('twin', '', old.task.parts, ())
            return
        self.twin.env.target = self.q_cmd.copy()
        self.twin.env.q_cmd = self.q_cmd.copy()
        self.parts_done, self.seats_done, self._measured = (set(), set(), set())
        self._pocket_nuts, self._pressed = ([], False)
        self._recentred, self._look_xy, self._again, self._not_it = ({}, {}, None, {})
        self._describe(f'action {self.steps}: replan {self.replans} in {time.monotonic() - t0:.2f} s')

    def _sync(self, obs: dict) -> None:
        pr = obs['proprio']
        q = np.asarray(pr['joint_pos'], float)
        step = int(obs.get('step', 0))
        best = None
        if '_applied' in obs:
            i = min(int(obs['_applied']), self.steps)
            best = (float(np.max(np.abs(self.hist_q[i] - q))), step - i, i)
        else:
            cands = []
            for off in range(self.offset, self.offset + 120):
                i = step - off
                if 0 <= i <= self.steps:
                    cands.append((float(np.max(np.abs(self.hist_q[i] - q))), off, i))
            if cands:
                low = min((c[0] for c in cands))
                best = next((c for c in cands if c[0] <= low + 0.0005))
        if best is None:
            return
        err, off, i = best
        self.offset = off
        self.applied = i
        self.q_meas = q
        self.grip_meas = float(pr.get('gripper', self.grip_meas))
        self._blocked = self._blocked + 1 if err > self.LAG_TOL else 0
        self.max_sync_err = max(self.max_sync_err, err)
        if err > self.DRIFT_TOL:
            d = self.twin.env.data
            d.qpos[:6] += q - self.hist_q[i]
            self.twin.mj.mj_forward(self.twin.env.model, d)
            self.drift_fixes += 1
        if 'gripper' in pr:
            self.grip_err = float(pr['gripper']) - self.hist_g[i]
            empty = self.grip_err < -self.GRIP_TOL and float(pr['gripper']) < self.EMPTY_HAND
            lost = self.grip_err > self.GRIP_TOL and self.hist_g[i] < self.EMPTY_HAND and (float(pr['gripper']) > self.EMPTY_HAND)
            self._diverged = self._diverged + 1 if empty or lost else 0
        if (err > 0.02 or abs(self.grip_err) > 0.08) and self._diverged <= 3:
            _log(f'obs step {step} (our action {i}/{self.steps}, {off} holds): twin vs measured: joints {err:.3f} rad, gripper {self.grip_err:+.2f}')

    def produce(self, n: int, obs: dict | None=None) -> list[dict]:
        if obs is not None and self.steps:
            self._sync(obs)
        if self._waiting:
            if obs is None or self.applied < self.steps:
                return []
            what, self._waiting = (self._waiting[1], False)
            if what is None:
                self._relook(obs)
            elif isinstance(what, tuple) and what[0] == 'survey':
                self._look_survey(obs)
            elif isinstance(what, tuple):
                self._look_seat(obs, what[1], what[2])
            else:
                self._look_part(obs, what)
        if self.expert is not None:
            for i, phase in self.expert.events[self._seen:]:
                _log(f'action {self.steps}: expert {phase}')
            self._seen = len(self.expert.events)
        out = []
        while len(out) < n:
            try:
                a = next(self.gen)
            except StopIteration:
                self.done = True
                break
            if isinstance(a, tuple):
                self._waiting = a
                break
            want = np.asarray(a['values'], float)
            grip = max(0.0, min(1.0, float(a['gripper'])))
            for _ in range(50):
                clipped = np.clip(want, -MAX_DELTA, MAX_DELTA)
                safe, carry = self.guard.step(self.q_cmd, clipped)
                self.q_cmd = self.q_cmd + safe
                self.twin.step(safe, grip)
                self.steps += 1
                self.hist_q.append(self.twin.env.data.qpos[:6].copy())
                self.hist_g.append(self.twin.gripper_opening())
                out.append({'values': [float(v) for v in safe], 'gripper': grip})
                want = carry + (want - clipped)
                if np.abs(want).max() <= 0.002:
                    break
        return out
