"""Engine twin (task 18): the organisers' own engine, rebuilt from perception, runs the expert unchanged.

At step 0 the scene estimate (perception/estimator.py: fixture pose, parts with class and pose, targets from
the goal views) becomes a TabletopEnv episode in the vendored engine (`rc_twin_engine`, a renamed byte-identical
copy of rc_engine; perception/vendor_engine.py): the fixture at the perceived pose, every perceived part at its
perceived pose (settled by the engine's physics), the goals from the targets, the arm at proprio.joint_pos.
Komiljon's Expert (data/expert.py) then drives that twin exactly as it drives the real engine with privileged
state: it reads the twin's part poses, the twin's fingers and the twin's held part, so a lay-down, regrasp or
a part pushed by the hand is where the twin's physics put it.

Each action the expert emits is stepped in the twin and sent (through the policy's safety guard) to the judge.
At every chunk the twin's arm joints are overwritten with the measured proprio.joint_pos / joint_vel, so it
can't drift. Before each grasp the target part is re-measured from the wrist camera (close range, FK-exact
camera) and moved in the twin if perception disagrees (RC_TWIN_LOOK=auto|all|0; auto skips tray goals).
When the measured gripper disagrees with the twin's after a grasp, the expert gives up on a goal, or the
twin is done but the episode goes on, the arm returns to the step-0 pose, the scene is re-estimated, seats
already occupied are dropped from the goals and the twin is rebuilt (at most MAX_REPLANS times).

    planner = EngineTwinPlanner(obs)           # obs: the step-0 /act body; estimates the scene itself
    planner = EngineTwinPlanner(obs, est)      # or with a SceneEstimate already made
    acts = planner.produce(16, newest_obs)     # closed loop; planner.done when the expert has finished

Selected in the policy by RC_TWIN=engine (or "twin": "engine" in /weights/policy.json), see sources.py.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_TT = None


def _log(msg: str) -> None:
    print(f"[engine-twin] {msg}", flush=True)


def tabletop():
    """The vendored engine's tabletop module, with the visual-only furnished rooms switched off."""
    global _TT
    if _TT is None:
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        try:
            from rc_twin_engine.tasks import rooms, tabletop as tt
        except ImportError as exc:
            raise RuntimeError(f"rc_twin_engine is not importable: {exc}") from exc
        rooms.add_rooms = lambda spec, *a, **k: ()  # assets/rooms is not vendored (49 MB of visuals)
        _TT = tt
    return _TT


def expert_class():
    """Komiljon's Expert (data/expert.py), or with RC_MOTION=1 the speed session's FastExpert (data/motion.py:
    the same expert with planned, lead-compensated motion). Both are used unchanged."""
    d = ROOT / "data"
    if (d / "scene.py").is_file() and str(d) not in sys.path:
        sys.path.append(str(d))
    if os.environ.get("RC_MOTION", "0") not in ("0", "", "off", "no"):
        try:
            from data.motion import FastExpert

            return FastExpert
        except ImportError as exc:
            _log(f"data/motion.py is not importable ({exc}); using the plain expert")
    try:
        from data.expert import Expert
    except ImportError as exc:
        raise RuntimeError(f"data/expert.py is not importable: {exc}") from exc
    return Expert


# ------------------------------------------------------------------------------------------ geometry
def _quat_of(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).ravel())
    return q


def _frame(x: np.ndarray, hint: np.ndarray) -> np.ndarray:
    x = x / np.linalg.norm(x)
    y = hint - x * (x @ hint)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(x, [0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.cross(x, [1.0, 0.0, 0.0])
    y = y / np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def part_start(tt, part, p, fixture) -> tuple[np.ndarray, np.ndarray]:
    """Body position and quaternion for a perceived part, in the engine's own start-pose conventions
    (tabletop.py _start): lying / standing / leaning bolts, flat / on-edge nuts and washers."""
    pos = np.asarray(p.pos, float)
    axis = np.asarray(p.axis, float)
    n = np.linalg.norm(axis)
    axis = axis / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    state = (p.state or "").lower()
    kps = p.keypoints or {}
    if "quat" in kps:  # an exact body pose (truth_estimate, local testing)
        return pos, np.asarray(kps["quat"], float)
    if part.shape == "bolt":
        yaw = math.atan2(axis[1], axis[0])
        if state in ("standing", "head_down", "upright"):  # a bolt at rest and upright stands on its head
            return (np.array([pos[0], pos[1], 0.5 * (part.length + part.head_height)]),
                    tt._quat_mul(tt._yaw_quat(yaw), np.array(tt._HEAD_DOWN_QUAT)))
        if state == "leaning":
            spec = tt.FIXTURE_SPEC
            p0, inward, (x0, x1) = tt.lean_face(spec, fixture, 0.0)
            along = tt.lean_face(spec, fixture, 1.0)[0] - p0  # world xy per metre of u along the face
            u_raw = float((pos[:2] - p0) @ along)
            off_face = abs(float((pos[:2] - p0) @ inward))
            full = part.length + part.head_height
            if off_face > 0.6 * full + 0.02 or not x0 - 0.02 <= u_raw <= x1 + 0.02:
                # Nowhere near the block's lean face, so it cannot lean: a guess. It is put standing on its
                # head where the head was seen (the one point both a standing and a lying bolt share), and
                # flagged so the look searches a bolt's length around it and settles what it is.
                p.guess = True
                hx = np.asarray(kps["head"], float)[:2] if "head" in kps else pos[:2]
                return (np.array([hx[0], hx[1], 0.5 * full]), tt._quat_mul(tt._yaw_quat(yaw), np.array(tt._HEAD_DOWN_QUAT)))
            u = float(np.clip(u_raw, x0 + 0.01, x1 - 0.01))
            lo, hi = tt.LEAN_OVER_DEG
            return tt.lean_pose(part, fixture, spec, u, tt.tip_over_angle(part) + math.radians(0.5 * (lo + hi)))
        R = _frame(np.array([axis[0], axis[1], 0.0]) if abs(axis[2]) < 0.99 else np.array([1.0, 0.0, 0.0]),
                   np.array([0.0, 0.0, 1.0]))
        return np.array([pos[0], pos[1], part.lying_radius]), _quat_of(R)
    # nut / washer: body +z is the axis, a nut's body +x points at a flat
    if "flat" in kps and "centre" in kps:
        fx = np.asarray(kps["flat"], float) - np.asarray(kps["centre"], float)
        yaw = math.atan2(fx[1], fx[0])
    else:
        yaw = float(getattr(p, "yaw", 0.0) or 0.0)
    if state == "on_edge" and part.shape == "nut":
        ax_yaw = math.atan2(axis[1], axis[0])
        quat = tt._quat_mul(tt._yaw_quat(ax_yaw - math.pi / 2),
                            tt._quat_mul(tt._ROLL_OFF_TABLE, tt._yaw_quat(math.pi / 6)))
        return np.array([pos[0], pos[1], 0.5 * part.across_flats]), quat
    return np.array([pos[0], pos[1], part.lying_radius]), tt._yaw_quat(yaw)


def truth_estimate(env):
    """A SceneEstimate with exact body poses from an engine env's true state (local testing only: the
    upper bound of twin + expert, perception perfect)."""
    from perception.scene import PartEstimate, SceneEstimate, seat_positions

    fp = env.fixture_pose
    fixture = {"pos": [float(fp.x), float(fp.y), 0.0], "yaw": float(fp.yaw)}
    task_parts = {tp.name for tp in env.task.parts}
    parts, names = [], {}
    for name in env.part_body:
        spec = env._parts[name].part
        pos, R = env.part_pose(name)
        if name not in task_parts and (pos[2] < -0.005 or abs(pos[0]) > 3 or abs(pos[1]) > 3 or pos[2] > 0.3):
            continue  # parked clutter
        axis = R[:, 0] if spec.shape == "bolt" else R[:, 2]
        parts.append(PartEstimate(spec.part_id, pos.tolist(), axis.tolist(), "truth", 1.0,
                                  {"centre": pos.tolist(), "quat": _quat_of(R).tolist()}))
        names[name] = spec.part_id
    targets = [{"kit_id": names[g.part], "seat": g.seat, "on": g.on, "pose": g.pose, "conf": 1.0}
               for g in env.task.goals if g.part in names]
    return SceneEstimate(fixture, parts, seat_positions(fixture), {}, targets)


def on_table(p, fixture) -> bool:
    """False for a detection inside the fixture's footprint: a part there sits in or on the fixture (a seat,
    the tray), not on the table where the estimator's resting heights put it. Exact poses always pass."""
    if "quat" in (p.keypoints or {}):
        return True
    return float(fixture.distance(p.pos[:2])) > 0.0


def _size_of(kit_or_seat: str) -> int:
    import re

    m = re.search(r"_m(\d+)", kit_or_seat or "")
    return int(m.group(1)) if m else 0


def _same_kind(kit_id: str, seat: str, free: list, kit_of: dict) -> str | None:
    """The free part of `kit_id`'s kind (bolt / nut / washer) nearest to it in size; for a hole or pocket only
    parts that fit (a bolt or nut no larger than the seat's own size; a washer's bolt size likewise)."""
    kind, want = str(kit_id).split("_")[0], _size_of(kit_id)
    limit = _size_of(seat) if seat.startswith(("bore_", "hex_")) else 0
    cands = []
    for n in free:
        k = kit_of[n]
        if k.split("_")[0] != kind:
            continue
        size = _size_of(k)
        fits = {33: 30, 31: 30, 25: 24, 21: 20, 17: 16, 13: 12}.get(size, size) if kind == "washer" else size
        if limit and fits > limit:
            continue
        cands.append((abs(size - want), n))
    return min(cands)[1] if cands else None


def order_goals(goals: list, shape_of: dict, instruction: str) -> list:
    """Goals in the order the instruction names their part kinds ("... the bolt ..., then ... the nut"):
    ordered tasks count goals in that order, and it costs nothing when the order is free. Goals whose kind
    the sentence doesn't name keep their place at the end; goals of one kind keep their relative order."""
    text = (instruction or "").lower()
    if not text or len(goals) < 2:
        return goals
    first = {k: text.find(k) for k in ("bolt", "nut", "washer")}
    key = lambda ig: (first.get(shape_of[ig[1].part], -1) < 0, max(first.get(shape_of[ig[1].part], -1), 0), ig[0])
    return [g for _, g in sorted(enumerate(goals), key=key)]


_QUALIFIED = ("small", "short", "large", "big", "long", "middle", "medium", "both", "two", "all", "each", "every",
              "nearer", "closer", "farther", "further", "other")


def text_targets(parts: list, instruction: str, image_targets: list | None = None) -> list[dict]:
    """Goals from the instruction text (perception/goals_text.py, task 22) for the estimate's parts, in the
    order the text names them, each tied to ITS part: [{kit_id, seat, pose, on, part_index, on_index, src}].
    `seat` "" with `on` = a washer on that (standing) bolt; a bolt with `seat` and `on` goes through that
    washer. [] when the text names nothing usable (the goal-image targets then stand).
    When the text names a kind plainly ("the bolt") and the estimate holds several parts of that kind (a decoy
    the text would have named, or a phantom detection), the goal images break the tie: the class they show
    in a seat is the one meant; without that the parser's own rule (the smallest) stands."""
    import re

    from perception.goals_text import Part, goals_from_text

    found = []
    for i, p in enumerate(parts):
        m = re.match(r"(bolt|nut|washer)_m(\d+)", str(p.kit_id))
        if m:
            found.append(Part(str(i), m.group(1), int(m.group(2)), tuple(float(v) for v in p.pos[:2])))
    text = (instruction or "").lower()
    if not any(w in text for w in _QUALIFIED):
        for kind in ("bolt", "nut", "washer"):
            kits = {parts[int(f.pid)].kit_id for f in found if f.kind == kind}
            shown = [t["kit_id"] for t in image_targets or [] if t.get("kit_id") in kits]
            if len(kits) > 1 and shown:
                keep = max(set(shown), key=lambda k: sum(float(t.get("conf", 1.0)) for t in image_targets
                                                         if t.get("kit_id") == k))
                found = [f for f in found if f.kind != kind or parts[int(f.pid)].kit_id == keep]
    out = []
    for g in goals_from_text(instruction or "", found):
        if not g.seat and not g.on:
            continue
        t = {"kit_id": parts[int(g.part)].kit_id, "seat": g.seat, "pose": g.pose, "on": "", "conf": 1.0,
             "part_index": int(g.part), "src": "text"}
        if g.on:
            t.update(on=parts[int(g.on)].kit_id, on_index=int(g.on))
        out.append(t)
    return out


# ------------------------------------------------------------------------------------------ the twin
class EngineTwin:
    """A TabletopEnv of the vendored engine holding the perceived scene."""

    SETTLE = 40  # physics steps after placing the parts (the engine's own _initial_state settles 40)

    def __init__(self, est, joint_pos, gripper: float = 1.0, skip_goals: tuple = (), instruction: str = "",
                 done_parts: tuple = ()) -> None:
        tt = tabletop()
        import mujoco

        self.tt = tt
        fx = est.fixture or {}
        fpos, fyaw = fx.get("pos", [0.594, 0.009, 0.0]), float(fx.get("yaw", -math.pi / 2))
        self.fixture = tt.FixturePose(float(fpos[0]), float(fpos[1]), fyaw)
        parts, counts, self.kit_of = [], {}, {}
        self.est_parts = {}
        name_of = {}  # index in est.parts -> the twin's part name
        for i, p in enumerate(est.parts):
            if p.kit_id not in tt.KIT:
                _log(f"unknown kit part {p.kit_id!r}: left out of the twin")
                continue
            if not on_table(p, self.fixture):
                continue
            counts[p.kit_id] = counts.get(p.kit_id, 0) + 1
            name = f"{p.kit_id}_{counts[p.kit_id]}"
            parts.append(tt.TaskPart(name, tt.KIT[p.kit_id], tt.Spawn(xy=(float(p.pos[0]), float(p.pos[1])))))
            self.kit_of[name] = p.kit_id
            self.est_parts[name] = p
            name_of[i] = name
        # A target names its part by index when it comes from the text for THIS estimate (exact), else by kit
        # id (the first unused part of that class). `on` likewise: an index, a twin part name, or a kit id.
        self.name_of = name_of
        picked, used = [], {name_of[i] for i in done_parts if i in name_of}  # parts already placed take no goal
        self.unmatched: list = []  # targets no part on the table could take
        self.fallback: list = []  # (target, part) bound by the family rule: no part of the target's own class was seen
        for t in est.targets:
            seat = t.get("seat") or ""
            if seat and seat not in tt.SEATS:
                continue
            if t.get("part_index") is not None and t.get("part_index") in done_parts:
                continue
            name = name_of.get(t.get("part_index")) if t.get("part_index") is not None else None
            if name is None or name in used:
                name = next((tp.name for tp in parts if self.kit_of[tp.name] == t["kit_id"] and tp.name not in used),
                            None)
            if name is None:
                # No part of that class is on the table: the goal's WHERE stands (a seat read from the goal
                # views carries the class that normally sits there; the part's size may have been read one off),
                # and WHICH is the unused part of the same kind nearest in size that fits the seat.
                name = _same_kind(t["kit_id"], seat, [tp.name for tp in parts if tp.name not in used], self.kit_of)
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
            on = name_of.get(t.get("on_index"), "") if t.get("on_index") is not None else ""
            if not on and t.get("on"):
                on = t["on"] if t["on"] in self.kit_of else \
                    next((n for n, k in self.kit_of.items() if k == t["on"] and n != name), "")
            if not seat and not on:
                continue  # neither a seat nor a base part: nothing to plan
            goals.append(tt.Goal(part=name, seat=seat, on=on, pose=t.get("pose", "") or ""))
        goals = [g for g in goals if (g.part, g.seat) not in set(skip_goals)]
        if not any((t.get("src") or t.get("source")) == "text" for t in est.targets):
            goals = order_goals(goals, {tp.name: tp.part.shape for tp in parts}, instruction)  # text order is kept
        if not parts:
            raise RuntimeError("no parts in the estimate")
        self.task = tt.TableTask("twin", "", tuple(parts), tuple(goals))
        t0 = time.monotonic()
        env = tt.TabletopEnv(self.task)
        env.render = False
        self.build_s = time.monotonic() - t0
        self.env = env
        self.mj = mujoco
        self._initial_state(np.asarray(joint_pos, float), float(gripper))

    def _initial_state(self, q: np.ndarray, gripper: float) -> None:
        tt, env, mujoco = self.tt, self.env, self.mj
        m, d = env.model, env.data
        env.fixture_pose = self.fixture
        env.seats = tt.seats_for(tt.FIXTURE_SPEC, self.fixture)  # as _apply_episode does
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

        return self.env.step(JointDelta(tuple(float(v) for v in values), float(gripper)))

    def sync_arm(self, joint_pos, joint_vel=None) -> float:
        """Overwrite the twin's arm joints with the measured ones; returns the max joint error before."""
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


# ------------------------------------------------------------------------------------------ planner
MAX_DELTA = 0.049  # policy/sim2real.py clips every value to this before its guard


def _guard():
    """The policy's protective-stop guard (policy/safety.py), so the twin steps exactly what is sent."""
    for mod in ("policy.safety", "submission.policy.safety"):
        try:
            return __import__(mod, fromlist=["Guard"]).Guard()
        except ImportError:
            continue
    sub = ROOT / "submission"
    if (sub / "policy" / "safety.py").is_file() and str(sub) not in sys.path:
        sys.path.append(str(sub))
        from policy.safety import Guard

        return Guard()
    raise RuntimeError("policy/safety.py not found")


class _Feed:
    """The goals handed to Expert.actions() one by one: asking for the next goal means the last one is
    finished, and running out means the expert is about to park."""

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


class _FedScene:
    """data/scene.py's PrivilegedScene of the twin, with the goals coming from a _Feed."""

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


LOOK = "look"  # (LOOK, part or None) in the plan: wait for an observation taken after every action so far


class EngineTwinPlanner:
    """Expert on the engine twin, closed loop, with re-perception when the twin and the arm disagree."""

    closed_loop = True
    DRIFT_TOL = 0.003  # rad: below this the twin's arm is left alone (no needless jolts on a held part)
    LAG_TOL = 0.05  # rad: the measured joints this far off the twin's = the arm is blocked (contact phases reach ~0.03)
    EMPTY_HAND = 0.12  # measured opening under this = the fingers are shut on nothing (fully closed reads ~0.07)
    GRIP_TOL = 0.08  # measured vs twin gripper opening that means the hand holds something else than the twin's
    MAX_REPLANS = 3
    PARK_STEPS = 40  # after the last goal: time for the judge's success hold before we go and check
    LAST_REPLAN_STEP = 850  # no new attempt after this many judge steps (our actions + the policy's holds; 1200 in all)

    def __init__(self, obs: dict, est=None, estimate=None) -> None:
        t0 = time.monotonic()
        if estimate is None:
            from perception.estimator import estimate
        self.estimate = estimate
        if est is None:
            est = estimate(obs)
        t1 = time.monotonic()
        p = obs["proprio"]
        self.instruction = str(obs.get("instruction") or "")
        self.fixture = est.fixture
        # Goals come as given: policy/sources.py already replaced the goal-image targets with the text's
        # (each tied to its part, in text order, tie-breaks done there). Only when the estimate carries no
        # text goals at all (used without sources.py) is the text parsed here.
        self.targets = [dict(t) for t in est.targets]
        if not any((t.get("src") or t.get("source")) == "text" for t in self.targets) \
                and os.environ.get("RC_TEXT_GOALS", "1") != "0":
            try:
                text = text_targets(est.parts, self.instruction, self.targets)
            except Exception as exc:  # never lose the episode over the parser
                _log(f"text goals failed ({exc!r}); keeping the estimate's targets")
                text = []
            if text:
                _log(f"text goals {[(t['kit_id'], t['seat'] or 'on ' + t['on'], t['pose']) for t in text]} replace "
                     f"targets {[(t['kit_id'], t.get('seat')) for t in est.targets]}")
                self.targets = text
        est.targets = self.targets
        self.twin = EngineTwin(est, p["joint_pos"], float(p.get("gripper", 1.0)), instruction=self.instruction)
        if not self.twin.task.goals:
            raise RuntimeError(f"no goals from the estimate: parts {[(p.kit_id, p.state) for p in est.parts]}, "
                               f"targets {[(t.get('kit_id'), t.get('seat'), t.get('on')) for t in est.targets]}, "
                               f"instruction {self.instruction!r}")
        # The policy session clips and guards every action before sending; do the same here, so the twin's
        # commanded target stays equal to the judge's (the guard then has nothing left to change).
        self.guard = _guard()
        self.q_cmd = np.asarray(p["joint_pos"], float).copy()
        self.home_q = np.asarray(p["joint_pos"], float).copy()  # the step-0 pose: the view perception knows
        self.expert = None
        self.todo: list = []
        self.parts_done: set = set()  # twin part names whose goal the twin has finished
        self.seats_done: set = set()  # holes / pockets those goals filled
        self._measured: set = set()  # parts a rebuild has just placed from a look: no second look
        self._laid_down: set = set()  # bolts our own lay-down has moved: the look searches wider for them
        self.verify = os.environ.get("RC_TWIN_VERIFY", "1") not in ("0", "off", "no")  # look at a pocket after the release
        self._reseats: dict = {}  # seat -> times a part was placed again after the seat check
        self._seat_seen = None
        self._surveys = 0
        self._home_cam = None  # the step-0 wrist camera: what the first estimate's own view showed
        self._wrist_xy: list = []  # table points of parts a wrist look or survey has measured
        self._survey_lost = False  # the last survey picture showed bare table where a needed part was believed
        self._nadir_xy: list = []  # table points a look from straight above has dealt with (measured or tried)
        self._close_looks = 0
        self.survey_when = (os.environ.get("RC_TWIN_SURVEY") or "missing").lower()  # missing | view | 0
        self._pocket_nuts: list = []  # (part, seat) of nuts this plan put into pockets
        self._pressed = False
        self._again = None  # a part whose look asked for a second one, from straight above where it was found
        self._recentred: dict = {}  # part -> looks repeated from straight above what was seen (two at most)
        self._look_xy: dict = {}  # part -> the table point its next look is taken over (a blob seen off-centre)
        self._stood: set = set()  # bolts a look found standing where they were believed lying
        self._not_it: dict = {}  # part -> table points where a look from straight above found something else
        self._missed: list = []  # (kit, xy) of every pick that came up with an empty hand
        self._delivered: list = []  # (kit, seat or on) of every goal the expert has finished
        self._absent = False
        # RC_TWIN_LOOK: "auto" looks before every goal except "anywhere in the tray" ones (loose tolerance,
        # not worth the steps), "all" before every goal, "0" never. Default auto; all with RC_MOTION=1, whose
        # grasps open the fingers only to the part's width + 3 cm and so need the part to the millimetre.
        fast = os.environ.get("RC_MOTION", "0") not in ("0", "", "off", "no")
        self.look = os.environ.get("RC_TWIN_LOOK", "all" if fast else "auto").lower()
        self.gen = self._plan()
        self.done = False
        self.steps = 0
        self.replans = 0
        self._seen = 0
        self._diverged = 0
        self._waiting = False
        self.max_sync_err = 0.0
        self.grip_err = 0.0
        self.offset = 0  # judge steps that were not our actions (the policy's holds)
        self.applied = 0  # how many of our actions the newest observation reflects
        self.drift_fixes = 0
        self._blocked = 0  # syncs in a row with the measured joints off the twin's (the arm is held back)
        self.q_meas = np.asarray(p["joint_pos"], float).copy()
        self.grip_meas = float(p.get("gripper", 1.0))
        self.hist_q = [self.twin.env.data.qpos[:6].copy()]  # twin arm joints after each produced action
        self.hist_g = [self.twin.gripper_opening()]
        self._describe(f"twin ready: perception {t1 - t0:.2f} s, build {self.twin.build_s:.2f} s, total "
                       f"{time.monotonic() - t0:.2f} s")

    def _describe(self, head: str) -> None:
        tw = self.twin
        _log(f"{head}; fixture ({tw.fixture.x:.3f}, {tw.fixture.y:.3f}, {math.degrees(tw.fixture.yaw):.1f} deg), "
             f"parts {[(k, tw.est_parts[n].state) for n, k in tw.kit_of.items()]}, "
             f"goals {[(g.part, (g.seat or '') + (' on ' + g.on if g.on else '') + (' ' + g.pose if g.pose else '')) for g in tw.task.goals]}")

    # ---------------------------------------------------------------- the plan
    def _hold(self, n: int):
        grip = self.expert.grip if self.expert is not None else 1.0
        for _ in range(n):
            yield {"values": [0.0] * 6, "gripper": grip}

    def _plan(self):
        """Every goal with the expert (after a close look at its part); then check from the home view and
        go again for what is left."""
        Expert = expert_class()
        while True:
            why = "all goals placed in the twin"
            try:
                self.todo = list(self.twin.task.goals)
                if self.look not in ("0", "off", "no") and self.survey_when not in ("0", "off", "no"):
                    # Before a grasp: a goal whose own part was not seen (none at all, or one of the same family
                    # taken in its place by the family rule). A part's class is only sure from straight above, so
                    # first look at the parts of that family no such look has measured; then, once per episode,
                    # look over the table for parts the first estimate never had, and look at those. Only if all
                    # that finds no part of the goal's class does the family rule's choice stand.
                    yield from self._checked(self._identify())
                    lost = self._lost()
                    far = self._unseen_needed() if self.survey_when == "view" else {}
                    if (lost or far) and self._surveys == 0:
                        self.expert = Expert(self.twin.env, scene=_FedScene(self.twin.env, _Feed([])))
                        _log(f"action {self.steps}: survey first: no part of its own class for {lost}"
                             + (f", outside the step-0 view {sorted(far)}" if far else ""))
                        yield from self._checked(self._survey(points=list(far.values())))
                        yield from self._checked(self._identify())
                while self.todo:
                    goal = self.todo[0]
                    feed = _Feed([goal])
                    self.expert = Expert(self.twin.env, scene=_FedScene(self.twin.env, feed))
                    self._seen = 0
                    if self.look not in ("0", "off", "no"):
                        self._absent = False
                        yield from self._checked(self._lay_down_first(goal))
                        if self._absent:  # its look rebuilt the twin
                            continue
                    if goal.on and self.look not in ("0", "off", "no") and (yield from self._to_look(goal.on)):
                        self._absent = False
                        yield (LOOK, goal.on)  # the part it goes on (a standing bolt's tip must be known to ~2 mm)
                        if self._absent:
                            continue
                    if self._wants_look(goal) and (yield from self._to_look(goal.part)):
                        self._absent = False
                        self._again = None
                        was_up = self._upright(goal.part)
                        yield (LOOK, goal.part)  # produce() re-measures the part and moves it in the twin
                        if self._absent:  # nothing there: the twin was rebuilt without it; take what is left
                            continue
                        for _ in range(2):  # seen off-centre: again, from straight above what was seen
                            if self._again != goal.part or self._absent:
                                break
                            self._again = None
                            if not (yield from self._to_look(goal.part, self._look_xy.get(goal.part))):
                                break
                            yield (LOOK, goal.part)
                        self._look_xy.pop(goal.part, None)
                        if self._absent:
                            continue
                        if not was_up and goal.part in self.twin.kit_of and self._upright(goal.part) \
                                and goal.part not in self._stood:
                            self._stood.add(goal.part)
                            continue  # found standing where it was believed lying: the goal starts over (lay-down first)
                    if goal.seat and goal.seat != "tray" and not goal.on and goal.seat in self.seats_done:
                        _log(f"action {self.steps}: {goal.part} -> {goal.seat}: that seat is filled, goal dropped")
                        self.todo.pop(0)  # a second part of the class (a phantom or a duplicate), seen as it is now
                        continue
                    gen = self.expert.actions()
                    spot = (self.twin.kit_of.get(goal.part), np.asarray(self.twin.env.part_pose(goal.part)[0][:2], float).copy())
                    while True:
                        a = next(gen)
                        if feed.finished and not np.any(np.asarray(a["values"], float)):
                            break  # the expert is parked (a FastExpert first sends its queued retreat)
                        if self._diverged >= 2:
                            self._missed.append(spot)  # the hand came up empty from there
                            raise _Diverged(f"measured gripper {self.grip_err:+.2f} off the twin's")
                        if self._blocked >= 1:
                            raise _Diverged(f"arm held back: joints {self.max_sync_err:.3f} rad off the twin's")
                        yield a
                    kind = self.twin.env.task.part(goal.part).part.shape
                    if self.verify and goal.seat and goal.seat != "tray" and not goal.on and kind in ("nut", "washer") \
                            and self._reseats.get(goal.seat, 0) < 1:
                        if (yield from self._checked(self._verify_seat(goal))):
                            self._reseats[goal.seat] = self._reseats.get(goal.seat, 0) + 1
                            continue  # the goal stays first: the expert picks the part off the seat and places it again
                    self.parts_done.add(goal.part)
                    self._delivered.append((self.twin.kit_of.get(goal.part), goal.seat or goal.on))
                    if kind == "nut" and goal.seat.startswith("hex_"):
                        self._pocket_nuts.append((goal.part, goal.seat))
                    if goal.seat and goal.seat != "tray":
                        self.seats_done.add(goal.seat)
                    self.todo.pop(0)
            except _Diverged as exc:
                why = str(exc)
            except StopIteration:
                pass
            except Exception as exc:  # the expert gave up on a goal (IK, no collision-free placement, ...)
                why = f"expert stopped: {exc!r}"[:200]
            _log(f"action {self.steps}: {why}")
            if why.startswith("all goals"):
                yield from self._hold(self.PARK_STEPS)  # the judge ends the episode here when it agrees
                if self.verify and self._pocket_nuts and not self._pressed:
                    self._pressed = True  # still running: a nut jammed a little high goes down under the pads
                    for part_name, seat_id in list(self._pocket_nuts):
                        try:
                            if part_name in self.twin.kit_of:
                                yield from self._press_nut(part_name, seat_id)
                        except Exception as exc:
                            _log(f"action {self.steps}: press {part_name} failed ({exc!r})")
                    yield from self._hold(20)
                if self.look not in ("0", "off", "no"):
                    try:  # still running: is there a part we never saw? (the step-0 view hides some behind the gripper)
                        if (yield from self._survey(first_find=True)):
                            continue
                    except Exception as exc:
                        _log(f"action {self.steps}: survey failed ({exc!r})")
            if self.replans >= self.MAX_REPLANS or self.steps + self.offset > self.LAST_REPLAN_STEP:  # judge steps
                break
            self.replans += 1
            self._diverged = 0
            if self._blocked:
                # First take the push off: bring the commanded target back to where the arm really is, so it
                # cannot spring free faster than the 0.6 m/s stop when whatever holds it lets go.
                d = self.q_meas - self.q_cmd
                n = max(1, int(math.ceil(float(np.max(np.abs(d))) / 0.03)))
                for _ in range(n):
                    yield {"values": [float(v) for v in d / n], "gripper": self.expert.grip}
                self._blocked = 0
                self.max_sync_err = 0.0
            try:
                yield from self._go_home()
            except Exception as exc:  # e.g. no joint path home: look from where the hand is
                _log(f"action {self.steps}: going home failed ({exc!r}); re-perceiving from here")
            yield (LOOK, None)  # produce() rebuilds self.twin from a fresh observation
            if not self.twin.task.goals:
                _log(f"action {self.steps}: nothing left to do")
                break
        while True:
            yield from self._hold(1)

    def _checked(self, gen):
        """Actions of one of our own steps, under the same watch as the expert's goal actions; the step's
        return value is passed on."""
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
        """A leaning or standing bolt that must go into a hole: the expert lays it flat before it grips the
        head (bolt_to_hole). Do that lay-down (the expert's own lay_down + rest) now, so the look that
        follows measures where the bolt really came to lie, which no twin predicts to the millimetre."""
        env = self.twin.env
        part = env.task.part(goal.part).part
        if part.shape == "nut" and part.across_flats <= 0.04 and goal.seat and hasattr(self.expert, "lay_nut_flat") \
                and env.seats[goal.seat].kind == "hex_pocket" and abs(float(env.part_pose(goal.part)[1][2, 2])) <= 0.7:
            # A small nut on edge: the expert lays it flat before the pocket pick (flat_to_seat). Look at it as
            # it stands, do that lay-down now, and let the look that follows measure the flat nut (place + flats).
            if (yield from self._to_look(goal.part)):
                self._absent = False
                yield (LOOK, goal.part)
                if self._absent:
                    return
            for _ in range(2):
                if abs(float(env.part_pose(goal.part)[1][2, 2])) > 0.7:
                    return
                yield from self.expert.lay_nut_flat(goal.part)
                yield from self.expert.rest(goal.part)
                self._laid_down.add(goal.part)
                self._measured.discard(goal.part)
            return
        if part.shape != "bolt" or not goal.seat or env.seats[goal.seat].kind != "hole_vertical":
            return
        if abs(env.bolt_points(goal.part)["axis"][2]) > 0.3 and (yield from self._to_look(goal.part)):
            self._absent = False
            self._again = None
            yield (LOOK, goal.part)  # believed standing: see what is really there before the hand goes for it
            if self._absent:
                return
            for _ in range(2):  # seen off-centre: again, from straight above what was seen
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
            if abs(env.bolt_points(goal.part)["axis"][2]) <= 0.3:
                return
            yield from self.expert.lay_down(goal.part)
            yield from self.expert.rest(goal.part)
            self._laid_down.add(goal.part)
            self._measured.discard(goal.part)

    def _wants_look(self, goal) -> bool:
        """RC_TWIN_LOOK: all = before every goal; 0 = never; auto = before every goal except a plain "into
        the tray" one whose part the step-0 estimate has lying flat and alone in its class (nothing to
        gain there). On a replan every goal gets a look: the first estimate was wrong about something."""
        if self.look in ("0", "off", "no"):
            return False
        if goal.part in self._measured:
            self._measured.discard(goal.part)
            return False
        if self.look == "all" or self.replans:
            return True
        if not (goal.seat == "tray" and not goal.pose):
            return True
        env = self.twin.env
        part = env.task.part(goal.part).part
        _, R = env.part_pose(goal.part)
        resting = abs(R[2, 0]) < 0.3 if part.shape == "bolt" else abs(R[2, 2]) > 0.7
        same = sum(1 for k in self.twin.kit_of.values() if k == self.twin.kit_of[goal.part])
        return not resting or same > 1

    def _upright(self, name: str) -> bool:
        try:
            env = self.twin.env
            return env.task.part(name).part.shape == "bolt" and abs(float(env.part_pose(name)[1][2, 0])) > 0.3
        except Exception:
            return False

    def _to_look(self, name: str, xy=None):
        """Bring the wrist camera straight over the part (a vertical ray: its xy does not depend on the
        part's height), at the transfer height and with the hand already turned for the grasp. Returns
        False (no actions) for a part that is not lying on the table or cannot be reached. `xy`: look
        from straight above that table point instead (a blob seen near the part that fitted nothing)."""
        import data.expert as E

        ex, env = self.expert, self.twin.env
        try:
            part = env.task.part(name).part
            pos, R = env.part_pose(name)
            if pos[2] > 0.08:
                return False
            if part.shape == "bolt":
                ax = R[:, 0]
                if 0.3 < abs(ax[2]) < 0.95 and xy is None:
                    return False  # leaning on the block: the step-0 pose stands
                yaw = math.atan2(ax[1], ax[0]) + math.pi / 2 if abs(ax[2]) <= 0.3 else 0.0
            else:
                nrm = R[:, 2]
                yaw = math.atan2(R[1, 0], R[0, 0]) if abs(nrm[2]) > 0.7 else math.atan2(nrm[1], nrm[0]) + math.pi / 2
            long = part.length + part.head_height if part.shape == "bolt" and abs(R[2, 0]) <= 0.3 else 0.0
            if xy is not None:
                # From straight above, whatever the hand's heading has to be for that; else as near as it gets.
                for y in (yaw, 0.0, yaw + math.pi / 2, math.pi / 2):
                    if (yield from self._look_from_above(np.asarray(xy, float)[:2], y, 0.0, strict=True)):
                        return True
                return (yield from self._look_from_above(np.asarray(xy, float)[:2], yaw, 0.0))
            return (yield from self._look_from_above(pos[:2], yaw, long))
        except Exception as exc:
            _log(f"look at {name} skipped ({exc!r})")
            return False

    def _look_from_above(self, xy, yaw: float, long: float = 0.0, strict: bool = False):
        """The moves that bring the wrist camera straight over table point `xy`, at the transfer height, the
        hand turned to `yaw`. Returns False (no actions) when the point cannot be reached. `long`: the length
        of a part lying there across the fingers: straight under the camera the point is ~54 px from the top
        of the image (palm over it: ~143 px), so a long bolt is looked at from a little short of straight
        above, whole in the frame."""
        import data.expert as E
        from perception.fk import wrist_camera

        ex, env = self.expert, self.twin.env
        xy = np.asarray(xy, float)[:2]
        rot = E._top_down(ex._yaw_near(yaw))
        z = ex.reachable_z(xy, rot)
        if z is None:
            return False
        q1 = next((q for q in (ex.ik(np.array([xy[0], xy[1], z]), rot, sd) for sd in ex._seeds()) if q is not None), None)
        if q1 is None:
            return False
        off = wrist_camera(q1).pos[:2] - xy  # camera relative to the palm, for this hand heading
        target = None
        most = float(np.clip((143.0 - 0.5 * long / 0.00117 - 18.0) / 89.0, 0.3, 1.0))
        for frac in ((most,) if strict else (most, 0.6 * most, 0.0)):  # strict: from straight above or not at all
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

    # ---------------------------------------------------------------- did it really seat?
    def _verify_seat(self, goal):
        """A nut or washer was released into a pocket / over a hole in the twin. Look straight down at the seat:
        when the part is there but off-centre, or a nut's flats are off the pocket's (it sits corner-on on the
        rim, where the judge does not count it), put it in the twin where it really is and return True: the
        expert then picks it off the seat and places it again. Returns False when it looks right or is not seen."""
        env = self.twin.env
        part = env.task.part(goal.part).part
        seat = env.seats[goal.seat]
        _, rot = self.expert.fk(env.target)
        if not (yield from self._look_from_above(np.asarray(seat.xy, float), math.atan2(rot[1, 1], rot[0, 1]))):
            return False
        self._seat_seen = None
        yield (LOOK, ("seat", goal.part, goal.seat))
        seen = self._seat_seen
        if not seen or not seen["off"]:
            return False
        yaw = seen["yaw"] if seen["yaw"] is not None else math.atan2(env.part_pose(goal.part)[1][1, 0],
                                                                      env.part_pose(goal.part)[1][0, 0])
        self.twin.move_part(goal.part, np.array([seen["xy"][0], seen["xy"][1], seat.top_z + 0.5 * part.thickness + 0.001]),
                            self.twin.tt._yaw_quat(yaw))
        return True

    def _look_seat(self, obs: dict, name: str, seat_id: str) -> None:
        self._seat_seen = None
        try:
            from perception.estimator import decode_image
            from perception.wrist_look import measure_part

            tw, env = self.twin, self.twin.env
            part = env.task.part(name).part
            seat = env.seats[seat_id]
            dims = dict(shape=part.shape, across_flats=part.across_flats, thickness=part.thickness, length=part.length,
                        head_height=part.head_height, outer_diameter=getattr(part, "outer_diameter", 0.0))
            why: list = []
            base = seat.floor_z if seat.kind == "hex_pocket" else seat.top_z
            m = measure_part(decode_image(obs["images"]["wrist"]), obs["proprio"]["joint_pos"], tw.kit_of[name], dims,
                             seat.xy, "flat", why=why, max_shift=0.03, z_base=float(base))
            if m is None or m["state"] != "flat":
                _log(f"action {self.steps}: seat check {name} in {seat_id}: not seen ({'; '.join(why[-2:])})")
                return
            dxy = float(np.linalg.norm(np.asarray(m["pos"][:2]) - np.asarray(seat.xy, float)))
            turn = 0.0
            if part.shape == "nut" and seat.kind == "hex_pocket" and "flat_yaw" in m:
                step = math.pi / 3  # seated, a flat's normal lies at flat_normal_yaw - 90 + 30 deg, modulo 60
                turn = (m["flat_yaw"] - (seat.flat_normal_yaw - math.pi / 2 + math.pi / 6) + step / 2) % step - step / 2
            limit = 0.004 if seat.kind == "hex_pocket" else 0.005
            off = dxy > limit or abs(turn) > math.radians(12.0)
            self._seat_seen = {"off": off, "xy": [float(m["pos"][0]), float(m["pos"][1])], "yaw": m.get("flat_yaw")}
            _log(f"action {self.steps}: seat check {name} in {seat_id}: {1000 * dxy:.1f} mm off centre, flats "
                 f"{math.degrees(turn):+.0f} deg -> {'NOT seated, placing it again' if off else 'seated'}")
        except Exception as exc:
            _log(f"action {self.steps}: seat check {name} failed ({exc!r})")

    def _flush_motion(self):
        """FastExpert queues its moves and sends them when something needs the arm there: send them now."""
        flush = getattr(self.expert, "_flush", None)
        if flush is not None:
            yield from flush()

    def _held_part(self) -> str | None:
        """The twin part in the hand (lifted off the table, within reach of the pads), if any."""
        env = self.twin.env
        palm = env.data.site_xpos[env.tip]
        best = None
        for tp in self.twin.task.parts:
            pos = env.part_pose(tp.name)[0]
            d = float(np.linalg.norm(pos - palm))
            if pos[2] > 0.045 and d < 0.22 and self.twin.fixture.distance(pos[:2]) > 0.0 and (best is None or d < best[0]):
                best = (d, tp.name)
        return None if best is None or self.twin.gripper_opening() > 0.9 else best[1]

    def _set_down(self, name: str):
        """Something is in the hand when a plan is given up: take it to a free spot of the table and lower it
        before the fingers open. Opened where the hand is, it can land on the fixture, where it is lost to
        the next estimate (or in a seat, where a wrong part scores nothing)."""
        import data.expert as E

        ex, env = self.expert, self.twin.env
        part = env.task.part(name).part
        pos, rot = ex.fk(env.target)
        z_high = max(float(pos[2]), 0.30)
        yield from ex.line(np.array([pos[0], pos[1], z_high]), rot, E.LIFT)
        # A free spot in the middle of the reachable table, not next to where it was: if the expert gave up
        # because it found no reachable pose there, the next attempt must not meet the same problem again.
        spot = ex.free_spot(np.array([0.66, -0.31]))
        yield from ex.move(np.array([spot[0], spot[1], z_high]), rot)
        yield from self._flush_motion()
        extent = (part.length + part.head_height) if part.shape == "bolt" else \
            max(part.across_flats * 2 / math.sqrt(3.0), getattr(part, "outer_diameter", 0.0))
        drop = float(env.part_pose(name)[0][2]) - (0.5 * extent + 0.015)  # its lowest point ~1.5 cm over the table
        if drop > 0.01:
            palm, rot = ex.fk(env.target)
            yield from ex.line(np.array([palm[0], palm[1], palm[2] - drop]), rot, 0.012)
            yield from self._flush_motion()

    # Finger gap -> gripper command (measured in the engine: the opening the closing fingers stop at on a part
    # that wide), as in perception/twin.py.
    _GRIP_W = (0.0, 0.016, 0.024, 0.030, 0.046, 0.0531)
    _GRIP_G = (0.073, 0.147, 0.218, 0.255, 0.357, 0.399)

    def _pad_reach(self) -> float:
        """How far below the palm site the lowest point of the finger pads is, at the twin's present opening."""
        mujoco = self.twin.mj
        m, d = self.twin.env.model, self.twin.env.data
        palm, R = d.site_xpos[self.twin.env.tip], d.site_xmat[self.twin.env.tip].reshape(3, 3)
        reach = 0.0
        for g in range(m.ngeom):
            if "pad" not in (m.geom(g).name or "") or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            c, Rg, h = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        reach = max(reach, float(R[:, 2] @ (c + Rg @ (h * np.array([sx, sy, sz])) - palm)))
        return reach if reach > 0.03 else 0.095

    def _press_nut(self, name: str, seat_id: str):
        """A nut can jam a few mm high and tilted in its pocket (the arm twin's finding, perception/twin.py
        _press_nut): fingers part-open over the nut's face, straight down until the pads are 1 mm over where the
        top of a seated nut is, a short wait, back up. A seated nut is not touched."""
        import data.expert as E

        ex, env, tt = self.expert, self.twin.env, self.twin.tt
        part, seat = env.task.part(name).part, env.seats[seat_id]
        _, quat = env.seated_pose(tt.Goal(part=name, seat=seat_id))
        yaw = 2.0 * math.atan2(float(quat[3]), float(quat[0])) + math.pi / 6  # pads on two corners: the widest face
        rot = E._top_down(ex._yaw_near(yaw))
        width = min(part.hole + 0.006, part.across_flats - 0.014)  # pads on the ring between hole and flats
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
        _log(f"action {self.steps}: pressed {name} to {1e3 * (top - seat.floor_z):.1f} mm over the floor of {seat_id}")

    def _lost(self) -> list:
        """(kit, where) of the goals that have no part of their own class in the twin."""
        tw = self.twin
        return [(t["kit_id"], t.get("seat") or t.get("on")) for t in tw.unmatched] \
            + [(t["kit_id"], t.get("seat") or t.get("on")) for t, _ in tw.fallback]

    def _identify(self):
        """Goals without a part of their own class: look from straight above at the parts of that family no such
        look has measured yet (the one the family rule took first, then those only the side views or a survey
        placed, then the rest), until every goal has its part or three looks are spent. A look that measures
        another size rebuilds the twin and binds the goals again (_look_part -> _resize_part)."""
        while self._close_looks < 3:
            tw = self.twin
            kinds = {k.split("_")[0] for k, _ in self._lost()}
            if not kinds:
                return
            taken = {n for _, n in tw.fallback}
            cands = []
            for n, kit in tw.kit_of.items():
                if kit.split("_")[0] not in kinds or n in self.parts_done:
                    continue
                xy = np.asarray(tw.env.part_pose(n)[0][:2], float)
                if any(np.linalg.norm(xy - w) < 0.025 for w in self._nadir_xy):
                    continue
                cands.append((0 if n in taken else 1 if not self._home_sees(xy) else 2, n))
            if not cands:
                return
            name = min(cands)[1]
            self._close_looks += 1
            self._nadir_xy.append(np.asarray(tw.env.part_pose(name)[0][:2], float).copy())  # tried, whatever it shows
            self.expert = expert_class()(tw.env, scene=_FedScene(tw.env, _Feed([])))
            if not (yield from self._to_look(name)):
                continue
            self._absent, self._again = False, None
            _log(f"action {self.steps}: no part of its own class for {self._lost()}: looking at {name} from above")
            yield (LOOK, name)
            for _ in range(2):  # seen off-centre: again, from straight above what was seen
                if self._again != name or self._absent:
                    break
                self._again = None
                if not (yield from self._to_look(name, self._look_xy.get(name))):
                    break
                yield (LOOK, name)
            self._look_xy.pop(name, None)

    SURVEY_CENTRES = ((0.82, -0.35), (0.84, -0.05), (0.67, -0.28))  # palm over these: with the step-0 view, the whole table

    def _home_sees(self, xy) -> bool:
        """Whether the step-0 wrist view shows table point `xy` (40 px inside the picture)."""
        from perception.fk import wrist_camera

        if self._home_cam is None:
            self._home_cam = wrist_camera(self.home_q)
        cam = self._home_cam
        uv, ok = cam.project(np.array([[float(xy[0]), float(xy[1]), 0.01]]))
        return bool(ok[0]) and 40.0 <= uv[0][0] <= cam.width - 40.0 and 40.0 <= uv[0][1] <= cam.height - 40.0

    def _unseen_needed(self) -> dict:
        """The parts the goals need (and the bolts washers go on) that lie outside the step-0 wrist view: {name: xy}."""
        out = {}
        tw = self.twin
        for g in tw.task.goals:
            for n in (g.part, g.on):
                if n and n in tw.kit_of and n not in self.parts_done and n not in out:
                    xy = np.asarray(tw.env.part_pose(n)[0][:2], float).copy()
                    if not self._home_sees(xy):
                        out[n] = xy
        return out

    def _survey_views(self) -> list:
        """One hand pose per survey centre: the heading whose picture holds most of the table the step-0 view does
        not show. [(palm target, rot, camera)], reachable ones only."""
        import data.expert as E
        from perception.fk import wrist_camera

        ex = self.expert
        fixture = self.twin.fixture
        grid = np.array([[x, y, 0.01] for x in np.arange(0.40, 0.96, 0.05) for y in np.arange(-0.56, 0.29, 0.05)
                         if fixture.distance(np.array([x, y])) > 0.01 and not self._home_sees((x, y))])
        views = []
        for centre in self.SURVEY_CENTRES:
            centre = np.asarray(centre, float)
            best = None
            for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                rot = E._top_down(yaw)
                z = ex.reachable_z(centre, rot)
                if z is None:
                    continue
                q = next((q for q in (ex.ik(np.array([centre[0], centre[1], z]), rot, sd) for sd in ex._seeds())
                          if q is not None), None)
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
        return ok & (uv[:, 0] > 20) & (uv[:, 0] < cam.width - 20) & (uv[:, 1] > 20) & (uv[:, 1] < 215)  # fingers below

    def _survey(self, points=None, first_find: bool = False):
        """Look down over the table for parts the twin does not have (never seen at step 0: outside the wrist
        view, hidden behind the parked gripper, or lost by the detector) or has only from the side views, add /
        correct them and read the goals again. `points`: table points that must be seen (the poses whose picture
        holds them come first); after those, the other poses for as long as a goal has no part of its own class.
        `first_find`: stop at the first pose that changed the twin. Returns True when the twin was rebuilt with
        at least one goal to do. Two surveys per episode at most."""
        import data.expert as E

        if self._surveys >= 2:
            return False
        self._surveys += 1
        rebuilt = False
        try:
            views = self._survey_views()
            yield from self.expert.gripper(1.0, 4)
        except Exception as exc:
            _log(f"action {self.steps}: survey skipped ({exc!r})")
            return False
        todo = [np.array([p[0], p[1], 0.01]) for p in (points or [])]
        # A needed part believed where no pose can look (off the table: the side views misplaced it) is a lost part.
        lost = any(not any(bool(self._in_picture(v[2], t)[0]) for v in views) for t in todo)
        self._survey_lost = False
        while views:
            lost = lost or self._survey_lost
            pick = None
            if todo:  # the pose that shows most of the points still to be seen
                counts = [int(np.sum(self._in_picture(v[2], np.array(todo)))) for v in views]
                if max(counts) > 0:
                    pick = int(np.argmax(counts))
            if pick is None:
                if not (lost or self.twin.unmatched or self.twin.fallback or first_find):
                    break  # every goal has a part of its own class, and every point was looked at
                pick, todo = 0, []
            target, rot, cam = views.pop(pick)
            if todo:
                keep = ~self._in_picture(cam, np.array(todo))
                todo = [t for t, k in zip(todo, keep) if k]
            try:
                ex, env = self.expert, self.twin.env
                palm, prot = ex.fk(env.target)
                if palm[2] < E.SAFE_Z - 0.01:
                    yield from ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT)
                yield from ex.move(target, rot)
                yield from self._flush_motion()
            except Exception as exc:
                _log(f"action {self.steps}: survey pose skipped ({exc!r})")
                continue
            self._absent = False
            yield (LOOK, ("survey",))
            if self._absent:  # the twin was rebuilt: the next moves are planned on the new one
                rebuilt = True
                self.expert = expert_class()(self.twin.env, scene=_FedScene(self.twin.env, _Feed([])))
                if first_find:
                    break
        self._absent = rebuilt
        return rebuilt

    def _look_survey(self, obs: dict) -> None:
        try:
            from perception.estimator import decode_image
            from perception.scene import PartEstimate
            from perception.wrist_look import survey

            tw, env = self.twin, self.twin.env
            kits = {k: dict(shape=v.shape, across_flats=v.across_flats, thickness=v.thickness, length=v.length,
                            head_height=v.head_height, outer_diameter=getattr(v, "outer_diameter", 0.0))
                    for k, v in tw.tt.KIT.items()}
            names = [tp.name for tp in tw.task.parts]
            at = {n: np.asarray(env.part_pose(n)[0][:2], float).copy() for n in names}
            # Parts only the side views placed (outside the step-0 wrist view, no wrist look yet): what the survey
            # sees at their place replaces them, class and all; the others are known and left alone.
            side = [n for n in names if n not in self.parts_done and not self._home_sees(at[n])
                    and not any(np.linalg.norm(at[n] - w) < 0.025 for w in self._wrist_xy)]
            inside = lambda xy: (0.40 < xy[0] < 0.95 and -0.58 < xy[1] < 0.40  # noqa: E731
                                 and tw.fixture.distance(xy) > 0.01)
            found = survey(decode_image(obs["images"]["wrist"]), obs["proprio"]["joint_pos"], kits,
                           [at[n] for n in names if n not in side], inside=inside)
            est = truth_estimate(env)
            done = tuple(i for i, n in enumerate(names) if n in self.parts_done)
            from perception.fk import wrist_camera

            cam = wrist_camera(obs["proprio"]["joint_pos"])
            new, fixed, marked, loose = [], [], [], []
            same = len(est.parts) == len(names)  # est.parts[i] is names[i]
            kind = lambda k: str(k).split("_")[0]  # noqa: E731

            def moved(n, xy):  # the twin's part n, as it is, at table point xy
                q = est.parts[names.index(n)]
                q.pos = [float(xy[0]), float(xy[1]), float(q.pos[2])]
                fixed.append((n, round(1000 * float(np.linalg.norm(xy - at[n])))))

            # From this far and this slanted a tall part looks longer than it is (a lying M24 bolt passes as an
            # M30, a bolt as a nut on edge, a nut as a washer). So a survey says WHERE things are: it moves a
            # side-view part of the same kind to where it is seen and adds what was unknown as a guess; the
            # class of a part comes from a look from straight above (_identify, the look before a grasp).
            for m in found:
                xy = np.asarray(m["pos"][:2], float)
                d, n = min(((float(np.linalg.norm(xy - at[n])), n) for n in side), default=(9.0, None))
                if n is not None and d < 0.06 and same:
                    if kind(m["kit_id"]) == kind(tw.kit_of[n]):
                        side.remove(n)  # one blob per part
                        self._wrist_xy.append(xy)
                        if d > 0.012:
                            moved(n, xy)
                    continue  # (another kind this near a known part: the same part, misread from here)
                loose.append(m)
            def rests(n):  # lying flat: what a survey picture can tell (a bolt on its head or a nut on edge it cannot)
                R = env.part_pose(n)[1]
                return abs(R[2, 0]) < 0.3 if env.task.part(n).part.shape == "bolt" else abs(R[2, 2]) > 0.7

            for m in loose:
                xy = np.asarray(m["pos"][:2], float)
                self._wrist_xy.append(xy)
                # A part of a kind the side views also reported, lying flat where this picture shows no part (or
                # off the table altogether), and seen again within 15 cm: the same part, misplaced by them. It
                # moves; it is not a second one. (A part this picture could not recognise, e.g. a bolt on its
                # head seen this slanted, is not taken for gone.)
                gone = [n for n in side if same and kind(tw.kit_of[n]) == kind(m["kit_id"]) and rests(n)
                        and float(np.linalg.norm(xy - at[n])) < 0.15
                        and (not inside(at[n]) or bool(self._in_picture(cam, [at[n][0], at[n][1], 0.01])[0]))]
                if gone:
                    side.remove(gone[0])
                    moved(gone[0], xy)
                    continue
                p = PartEstimate(m["kit_id"], list(m["pos"]), list(m["axis"]), m["state"], 0.5, {})
                if "flat_yaw" in m:
                    p.yaw = float(m["flat_yaw"])
                p.guess = True  # its class is this picture's guess: the look searches around it and settles it
                new.append(m)
                est.parts.append(p)
                marked.append(p)
            # A part the goals need, placed by the side views where this picture shows bare table: it is somewhere
            # else (the survey goes on to its other poses).
            needed = {n for g in tw.task.goals for n in (g.part, g.on) if n}
            self._survey_lost = any(n in needed and rests(n) and bool(self._in_picture(cam, [at[n][0], at[n][1], 0.01])[0])
                                    for n in side)
            if not new and not fixed:
                _log(f"action {self.steps}: survey: nothing new on the table"
                     + (" (a needed part is not where the side views put it)" if self._survey_lost else ""))
                return
            targets = [t for t in self._retarget(est.parts)
                       if t.get("part_index") not in done and not (t.get("seat") in self.seats_done and not t.get("on"))]
            _log(f"action {self.steps}: survey: new {[(m['kit_id'], m['state']) for m in new]}"
                 + (f", corrected {fixed}" if fixed else "") + "; goals now "
                 f"{[(t['kit_id'], t.get('seat') or 'on ' + str(t.get('on'))) for t in targets]}")
            if not targets:
                return
            est.targets = targets
            twin = EngineTwin(est, env.data.qpos[:6].copy(), float(obs["proprio"].get("gripper", 1.0)),
                              instruction=self.instruction, done_parts=done)
            if not twin.task.goals:
                return
            twin.env.target = self.q_cmd.copy()
            twin.env.q_cmd = self.q_cmd.copy()
            self.twin = twin
            self.todo = list(twin.task.goals)
            self.parts_done = {twin.name_of[i] for i in done if i in twin.name_of}
            self._measured = set()  # every part still gets its look from straight above before a grasp
            self._absent = True
            self._describe(f"action {self.steps}: survey: twin rebuilt")
        except Exception as exc:
            _log(f"action {self.steps}: survey failed ({exc!r})")

    def _go_home(self):
        """Put down what is in the hand, open, rise straight up, and return to the step-0 pose (the view the
        estimator is built for)."""
        ex = self.expert
        try:
            held = self._held_part()
            if held is not None and self.grip_meas > self.EMPTY_HAND:  # the real fingers hold something too
                _log(f"action {self.steps}: {held} is in the hand: setting it down on the table first")
                yield from self._set_down(held)
        except Exception as exc:
            _log(f"setting the held part down failed ({exc!r}); opening here")
        try:
            yield from ex.gripper(1.0, 4)
            pos, rot = ex.fk(self.twin.env.target)
            if pos[2] < 0.30:
                yield from ex.line(np.array([pos[0], pos[1], 0.30]), rot, 0.02)
        except Exception as exc:
            _log(f"rise before going home failed ({exc!r}); moving in joint space")
        yield from ex.move_q(self.home_q)
        yield from self._flush_motion()
        yield from ex.settle()

    # ---------------------------------------------------------------- re-perception
    def _remaining(self, obs: dict, est) -> list[dict]:
        """Targets not yet done, from the current wrist view (the arm is at the goal views' pose): a hole
        or pocket target is done when its seat is occupied; tray targets by counting what lies in the tray.
        If the check itself fails, a target is still open when a part of its class is left on the table."""
        left = {}
        for p in est.parts:
            if on_table(p, self.twin.fixture):
                left[p.kit_id] = left.get(p.kit_id, 0) + 1
        try:
            from perception.classical import gripper_mask, goal_targets
            from perception.estimator import decode_image
            from perception.fk import wrist_camera

            now = goal_targets(decode_image(obs["images"]["wrist"]), wrist_camera(obs["proprio"]["joint_pos"]),
                               self.fixture, exclude=gripper_mask())
            occupied = {t["seat"] for t in now if t.get("seat") and t["seat"] != "tray"}
            in_tray = sum(1 for t in now if t.get("seat") == "tray")
        except Exception as exc:
            _log(f"seat check failed ({exc!r}); going by the parts left on the table")
            occupied, in_tray = None, None
        out = []
        tray_targets = [t for t in self.targets if t.get("seat") == "tray"]
        delivered = list(self._delivered)
        for t in self.targets:
            key = (t["kit_id"], t.get("seat") or t.get("on") or "")
            was_placed = key in delivered
            if was_placed:
                delivered.remove(key)
            if not left.get(t["kit_id"]):
                # No part of that class on the table any more. If we placed it, it is where it belongs (or out
                # of reach of this check); if we never did, the class was misread somewhere: the goal stays
                # open while a part of the same family is left (the twin's family rule picks it by size).
                family = t["kit_id"].split("_")[0]
                if was_placed or not any(k.split("_")[0] == family for k in left):
                    continue
            if t.get("seat") == "tray":
                if in_tray is not None and in_tray >= len(tray_targets):
                    continue
            elif occupied is not None and t.get("seat") in occupied and not t.get("on"):
                continue
            out.append({k: v for k, v in t.items() if k not in ("part_index", "on_index")})  # indices were the first estimate's
        return out

    @staticmethod
    def _network_detector() -> bool:
        """Whether the policy runs the keypoint network detector (its estimator has a model)."""
        for mod in ("policy.sources", "submission.policy.sources"):
            try:
                est = getattr(__import__(mod, fromlist=["_ESTIMATOR"]), "_ESTIMATOR", None)
            except ImportError:
                continue
            return est is not None and hasattr(est, "model")
        return False

    def _net_look(self, obs: dict, kit_id: str, xy) -> dict | None:
        """The keypoint network's reading of the part nearest `xy` in this wrist frame (perception/net_post.py
        look), when the policy runs the network detector: {pos, state, axis, conf} or None. A second opinion
        for what the blob look cannot tell (a lying bolt's head end) or did not find."""
        try:
            est = None
            for mod in ("policy.sources", "submission.policy.sources"):
                try:
                    est = getattr(__import__(mod, fromlist=["_ESTIMATOR"]), "_ESTIMATOR", None)
                    break
                except ImportError:
                    continue
            if est is None or not hasattr(est, "model"):
                return None
            from perception.estimator import decode_image
            from perception.net_post import look

            found = look(est, decode_image(obs["images"]["wrist"]), obs["proprio"]["joint_pos"],
                         hint_xy=[float(xy[0]), float(xy[1])], kit_id=kit_id)
            return found[0] if found else None
        except Exception as exc:
            _log(f"action {self.steps}: network look failed ({exc!r})")
            return None

    def _look_part(self, obs: dict, name: str) -> None:
        """Re-measure one part in the wrist view the arm is in now and move it in the twin."""
        t0 = time.monotonic()
        try:
            from perception.estimator import decode_image
            from perception.wrist_look import measure_part

            tw, env = self.twin, self.twin.env
            part = env.task.part(name).part
            pos, R = env.part_pose(name)
            flat = part.shape != "bolt" and abs(R[2, 2]) > 0.7
            if part.shape == "bolt":
                state = "lying" if abs(R[2, 0]) <= 0.3 else "standing"
            else:
                state = "flat" if flat else "on_edge"
            dims = dict(shape=part.shape, across_flats=part.across_flats, thickness=part.thickness,
                        length=part.length, head_height=part.head_height,
                        outer_diameter=getattr(part, "outer_diameter", 0.0))
            why: list = []
            kits = {k: dict(shape=v.shape, across_flats=v.across_flats, thickness=v.thickness, length=v.length,
                            head_height=v.head_height, outer_diameter=getattr(v, "outer_diameter", 0.0))
                    for k, v in tw.tt.KIT.items()}
            # How far the part may be from where the twin has it: a step-0 estimate is within ~2 cm; a bolt the
            # hand has just laid down, or anything after a failed attempt, can be further off.
            wide = self.replans > 0 or name in self._laid_down or getattr(tw.est_parts.get(name), "guess", False)
            hint = self._look_xy.pop(name, None)  # this look is taken from straight above a blob seen before
            near: list = []
            shift = (0.5 * (part.length + part.head_height) + 0.03 if part.shape == "bolt" else 0.07) if wide else 0.035
            if hint is not None:
                m = measure_part(decode_image(obs["images"]["wrist"]), obs["proprio"]["joint_pos"], tw.kit_of[name],
                                 dims, hint, state, axis_hint=R[:, 0], why=why, kits=kits, max_shift=0.03, near=near)
                if m is not None:  # how far it is from where the twin has it
                    m["shift_mm"] = round(1000 * float(np.linalg.norm(np.asarray(m["pos"][:2]) - pos[:2])), 1)
            else:
                m = measure_part(decode_image(obs["images"]["wrist"]), obs["proprio"]["joint_pos"], tw.kit_of[name],
                                 dims, pos[:2], state, axis_hint=R[:, 0], why=why, kits=kits, max_shift=shift, near=near)
            # The keypoint network's reading of this frame, as a second opinion where the blob cannot tell (gated):
            # a lying bolt's head end only when the blob's two ends are about as wide; a placement only when the blob
            # look found nothing it can measure and no look from straight above is left to try (below).
            nut_turn = part.shape == "nut" and m is not None and m["state"] != state  # flat <-> on edge from this look
            net = self._net_look(obs, tw.kit_of[name], pos[:2]) if (m is None or part.shape == "bolt" or nut_turn) else None
            n_axis = np.asarray((net or {}).get("axis") or [0.0, 0.0, 0.0], float)
            n_conf = float((net or {}).get("conf") or 0.0)
            est_p = tw.est_parts.get(name)
            if m is not None and m.get("kit_id") and m["kit_id"] != tw.kit_of[name] and self._network_detector():
                # With the network detector, a blob does not overrule the network's class: never another family
                # (a 60 mm ring passes as a 55 mm hexagon), and no other size when the network was sure (v5: 99.4 %
                # right at conf >= 0.93). The blob's place stands.
                other = m["kit_id"].split("_")[0] != tw.kit_of[name].split("_")[0]
                sure = est_p is not None and not getattr(est_p, "guess", False) and float(getattr(est_p, "conf", 0.0)) >= 0.93
                if other or sure:
                    why.append(f"blob says {m['kit_id']}, kept {tw.kit_of[name]} ({'family' if other else 'network sure'})")
                    m.pop("kit_id", None)
            if nut_turn and m is not None and net is not None and n_conf >= 0.9 and net.get("state") in ("flat", "on_edge") \
                    and net["state"] != m["state"] and np.linalg.norm(np.asarray(net["pos"][:2]) - np.asarray(m["pos"][:2])) < 0.03:
                # The blob turns the nut (flat <-> on edge) and the network, sure of itself, does not: its reading wins
                # (a flat nut seen slanted is long and narrow; the blob took ~18 % of flat nuts for on edge).
                m = {"pos": [float(v) for v in net["pos"]], "axis": [float(v) for v in (n_axis if np.linalg.norm(n_axis) > 0.5
                     else R[:, 2])], "state": net["state"], "blob_mm": m.get("blob_mm", [0.0, 0.0]),
                     "shift_mm": round(1000 * float(np.linalg.norm(np.asarray(net["pos"][:2]) - pos[:2])), 1),
                     "head_from": "network state"}
            if net is not None and m is not None and m["state"] == "lying" and n_conf >= 0.8 \
                    and np.linalg.norm(n_axis[:2]) > 0.5 and float(np.asarray(m["axis"][:2]) @ n_axis[:2]) < 0.0:
                ends = [v for v in (m.get("w_ends_loose") or m.get("w_ends") or []) if v]
                if m.get("headless") or len(ends) < 2 or max(ends) < 1.25 * min(ends):
                    m["axis"] = [-m["axis"][0], -m["axis"][1], 0.0]  # the head is at the other end
                    m["head_from"] = "network"
            from perception.fk import wrist_camera

            under = np.asarray(wrist_camera(obs["proprio"]["joint_pos"]).pos[:2], float)  # the point straight below the camera
            if m is not None and m["state"] == "standing" and self._recentred.get(name, 0) < 2 \
                    and float(np.linalg.norm(np.asarray(m["pos"][:2], float) - under)) > 0.012:
                # A bolt on its head seen from off-centre shows its shank and the top of it, not the outline
                # of its head: neither its size nor its place is good. Look again from straight above the
                # middle of what was seen (taken at half the bolt's height: within a fifth of the offset
                # wherever on the bolt that point is); that look may change the size.
                from perception.wrist_look import at_height

                self._recentred[name] = self._recentred.get(name, 0) + 1
                m.pop("kit_id", None)
                if m.get("uv"):
                    self._look_xy[name] = at_height(obs["proprio"]["joint_pos"], m["uv"],
                                                    0.5 * (part.length + part.head_height))
                self._again = name
            if m is not None and m["state"] == "standing" and self._again != name \
                    and float(np.linalg.norm(np.asarray(m["pos"][:2], float) - under)) <= 0.012:
                # From straight above, a bolt on its head is the outline of its head: a round blob of another
                # size is something else (a nut on edge beside it). Not this bolt; look for it elsewhere.
                from perception.wrist_look import _size_error

                err = _size_error(m, kits[m.get("kit_id") or tw.kit_of[name]])
                if err > 0.15:
                    why.append(f"the round blob {m['blob_mm']} mm is {100 * err:.0f} % off a bolt head")
                    self._not_it.setdefault(name, []).append([float(m["pos"][0]), float(m["pos"][1])])
                    m = None
            taken = [np.asarray(env.part_pose(n)[0][:2], float) for n in tw.kit_of if n != name]
            taken += [np.asarray(x, float) for x in self._not_it.get(name, [])]
            near = [c for c in near if c[4] >= 150  # not a speck of the table's grain, not a known neighbour
                    and all(np.linalg.norm(np.asarray(c[1]) - o) > 0.03 for o in taken)]
            if m is None and near and self._recentred.get(name, 0) < 2:
                d, xy, cut, uv, _ = min(near)
                if (cut or d > 0.012) and d < shift + 0.06:
                    # Something is there, but not seen whole or not from above (a bolt on its head looked at
                    # from where it was believed to lie shows its shank and the top of it): look again from
                    # straight above it; for a bolt, above the middle of the blob at half the bolt's height.
                    if part.shape == "bolt" and not cut:
                        from perception.wrist_look import at_height

                        xy = at_height(obs["proprio"]["joint_pos"], uv, 0.5 * (part.length + part.head_height))
                    self._recentred[name] = self._recentred.get(name, 0) + 1
                    self._look_xy[name] = xy
                    self._again = name
                    _log(f"action {self.steps}: look at {name}: nothing fits from here ({'; '.join(why[-2:])}); "
                         f"looking again from above the blob {1000 * d:.0f} mm away")
                    return
            if m is None and net is not None and n_conf >= 0.5 and net.get("state") in ("lying", "flat", "standing", "on_edge") \
                    and np.linalg.norm(np.asarray(net["pos"][:2]) - pos[:2]) < 0.08:
                axis = n_axis if np.linalg.norm(n_axis) > 0.5 else np.asarray(R[:, 0] if part.shape == "bolt" else [0, 0, 1.0])
                m = {"pos": [float(v) for v in net["pos"]], "axis": [float(v) for v in axis], "state": net["state"],
                     "blob_mm": [0.0, 0.0], "shift_mm": round(1000 * float(np.linalg.norm(np.asarray(net["pos"][:2]) - pos[:2])), 1),
                     "head_from": "network look"}
            if m is not None and m.get("kit_id") and m["kit_id"] != tw.kit_of[name]:
                if self._resize_part(name, m, obs):
                    self._absent = True  # the twin was rebuilt: the plan starts over on its goals
                    return
                m = None
                why.append("size change not applied")
            if m is None:
                twice = sum(1 for k in tw.kit_of.values() if k == tw.kit_of[name]) > 1
                nothing = bool(why) and all("no blob" in w for w in why)
                # Nothing there at all, or something that fits no part of this kind while the twin holds a
                # second part of the same class (a phantom or a misclassed neighbour): this one goes.
                # ... or the hand has already come up empty from this very spot and the look still finds no
                # such part there: the same grasp would miss again.
                missed = any(k == tw.kit_of[name] and float(np.linalg.norm(xy - pos[:2])) < 0.03 for k, xy in self._missed)
                if (nothing or twice or missed) and self._drop_part(name, obs):
                    self._absent = True
                    return
                _log(f"action {self.steps}: look at {name}: kept the estimate ({'; '.join(why[-2:])})")
                return
            p = type("Measured", (), {})()
            p.pos, p.axis, p.state, p.keypoints = m["pos"], m["axis"], m["state"], {}
            p.yaw = math.atan2(R[1, 0], R[0, 0])
            if "flat_yaw" in m and os.environ.get("RC_TWIN_TEST_NOFLATS") != "1":  # (test hook: ignore the flats)
                # the hexagon's flats, modulo 60 degrees: the turn nearest to the twin's yaw
                step = math.pi / 3
                p.yaw += (m["flat_yaw"] - p.yaw + step / 2) % step - step / 2
            new_pos, quat = part_start(tw.tt, part, p, tw.fixture)
            tw.move_part(name, new_pos, quat)
            self._measured.add(name)
            self._wrist_xy.append(np.asarray(new_pos[:2], float).copy())
            self._nadir_xy.append(np.asarray(new_pos[:2], float).copy())
            turn = f", flats turned {math.degrees(p.yaw - math.atan2(R[1, 0], R[0, 0])):+.0f} deg" if "flat_yaw" in m else ""
            if m.get("head_from"):
                turn += f" ({m['head_from']})"
            _log(f"action {self.steps}: look at {name}: {m['state']}, moved {m['shift_mm']} mm in the twin{turn} "
                 f"(blob {m['blob_mm']} mm) in {time.monotonic() - t0:.2f} s")
        except Exception as exc:
            _log(f"action {self.steps}: look at {name} failed ({exc!r}); kept the estimate")

    def _retarget(self, parts: list) -> list[dict]:
        """The instruction's goals for a corrected parts list: the policy's own text path when it is there
        (policy/sources.py text_targets), else the same parser here. A goal the text gives by comparison
        ("the smaller nut") is dropped when only one part of that kind is known: the other one is unseen or
        misread, so which one this is cannot be said, and a wrong part in a seat costs the whole episode."""
        import re

        targets = self._text_targets(parts)
        text = self.instruction.lower()
        out = []
        for t in targets:
            kind = str(t["kit_id"]).split("_")[0]
            compared = re.search(  # "the smaller nut", "the smaller of the two nuts", "the nut nearer the tray"
                rf"\b(small|short|thin|narrow|light|larg|big|long|thick|wide|heav)\w*\b[^.,;]{{0,24}}\b{kind}s?\b"
                rf"|\b{kind}s?\b[^.,;]{{0,6}}\b(nearer|closer|farther|further)\b", text)
            if compared and sum(1 for p in parts if str(p.kit_id).startswith(kind + "_")) < 2:
                _log(f"action {self.steps}: goal {t['kit_id']} -> {t.get('seat') or t.get('on')} not acted on: the text "
                     f"compares two {kind}s and only one is known")
                continue
            out.append(t)
        return out

    def _text_targets(self, parts: list) -> list[dict]:
        for mod in ("policy.sources", "submission.policy.sources"):
            try:
                return __import__(mod, fromlist=["text_targets"]).text_targets(parts, self.instruction)
            except ImportError:
                continue
        return text_targets(parts, self.instruction)

    def _resize_part(self, name: str, m: dict, obs: dict) -> bool:
        """The look measured `name` as another size of its kind (a nut or bolt classed one size off at step 0):
        rebuild the twin with the right kit part where it was measured, every other part where the twin has it,
        and the instruction's goals derived again (a hole or pocket follows the part's size)."""
        tw = self.twin
        try:
            est = truth_estimate(tw.env)
            names = [tp.name for tp in tw.task.parts]
            if len(est.parts) != len(names):
                return False
            p = est.parts[names.index(name)]
            old_kit = p.kit_id
            p.kit_id, p.pos, p.axis, p.state, p.keypoints = m["kit_id"], list(m["pos"]), list(m["axis"]), m["state"], {}
            if "flat_yaw" in m:
                p.yaw = float(m["flat_yaw"])
            done = tuple(i for i, n in enumerate(names) if n in self.parts_done)
            targets = [t for t in self._retarget(est.parts)
                       if t.get("part_index") not in done and not (t.get("seat") in self.seats_done and not t.get("on"))]
            if not targets and not self._text_targets(est.parts):  # no text goals at all: keep the goals; the seat follows the size
                def seat_for(g):
                    size = m["kit_id"].split("_m")[-1].split("x")[0]
                    own = f"{g.seat.split('_')[0]}_m{size}"
                    return own if g.part == name and g.seat.split("_")[0] in ("hex", "bore") and own in tw.tt.SEATS else g.seat
                targets = [{"kit_id": m["kit_id"] if g.part == name else tw.kit_of[g.part], "seat": seat_for(g),
                            "pose": g.pose, "on": tw.kit_of.get(g.on, ""), "src": "text"} for g in self.todo]
            if not targets:  # it is not the part the goal meant, and no known part is: that goal is not acted on
                self.todo = [g for g in self.todo if g.part != name]
                _log(f"action {self.steps}: look at {name}: it is a {m['kit_id']}, not a {old_kit}; no goal is left "
                     f"for it, {len(self.todo)} goal(s) go on")
                return True
            est.targets = targets
            new = EngineTwin(est, tw.env.data.qpos[:6].copy(), float(obs["proprio"].get("gripper", 1.0)),
                             instruction=self.instruction, done_parts=done)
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
        self.targets = [{k: v for k, v in t.items() if k not in ("part_index", "on_index")} for t in targets]
        self.parts_done = {new.name_of[i] for i in done if i in new.name_of}
        self._measured = {n for n, e in new.est_parts.items() if e is p}
        self._wrist_xy.append(np.asarray(m["pos"][:2], float).copy())
        self._nadir_xy.append(np.asarray(m["pos"][:2], float).copy())
        self._describe(f"action {self.steps}: look at {name}: it is a {m['kit_id']}, not a {old_kit} "
                       f"(blob {m['blob_mm']} mm)")
        return True

    def _drop_part(self, name: str, obs: dict) -> bool:
        """The look found nothing where the twin has `name`: rebuild the twin without it (every other part
        where the twin has it now), so another part of its class, if any, takes over its goal."""
        tw = self.twin
        try:
            est = truth_estimate(tw.env)
            kits = [tw.kit_of[tp.name] for tp in tw.task.parts]
            keep = [i for i, tp in enumerate(tw.task.parts) if tp.name != name]
            est.parts = [p for i, p in enumerate(est.parts) if i in keep] if len(est.parts) == len(kits) else est.parts
            kept = [tp.name for tp in tw.task.parts if tp.name != name]
            done = tuple(i for i, n in enumerate(kept) if n in self.parts_done)
            est.targets = [{"kit_id": tw.kit_of[g.part], "seat": g.seat, "pose": g.pose, "on": tw.kit_of.get(g.on, ""),
                            "src": "text"} for g in self.todo]  # its goal passes to another part of its class
            q = tw.env.data.qpos[:6].copy()
            new = EngineTwin(est, q, float(obs["proprio"].get("gripper", 1.0)), instruction=self.instruction,
                             done_parts=done)
        except Exception as exc:
            _log(f"action {self.steps}: look at {name}: nothing there, but the rebuild failed ({exc!r})")
            return False
        if not new.task.goals:
            _log(f"action {self.steps}: look at {name}: nothing there, but no other part can take its goal; kept")
            return False
        new.env.target = self.q_cmd.copy()
        new.env.q_cmd = self.q_cmd.copy()
        self.twin = new
        self.todo = list(new.task.goals)
        self.parts_done = {new.name_of[i] for i in done if i in new.name_of}
        self._describe(f"action {self.steps}: look at {name}: nothing there, dropped from the twin")
        return True

    def _relook(self, obs: dict) -> None:
        t0 = time.monotonic()
        old = self.twin
        try:
            est = self.estimate(obs)
            est.fixture = self.fixture  # the fixture has not moved; the first fit saw it unobstructed
            est.targets = self._remaining(obs, est)
        except Exception as exc:
            _log(f"re-estimate failed ({exc!r}); keeping the old twin with no goals")
            old.task = old.tt.TableTask("twin", "", old.task.parts, ())
            return
        pr = obs["proprio"]
        if not est.targets:  # nothing left (or nothing we can see): keep the old twin, with no goals
            old.task = old.tt.TableTask("twin", "", old.task.parts, ())
            return
        try:
            new = EngineTwin(est, pr["joint_pos"], float(pr.get("gripper", 1.0)), instruction=self.instruction)
            if not new.task.goals:  # e.g. the goal's base part is hidden under what we put on it: never step a
                raise RuntimeError("no goal of the remaining targets can be built")  # twin with no goals
            self.twin = new
        except Exception as exc:
            _log(f"rebuild failed ({exc!r}); keeping the old twin with no goals")
            old.task = old.tt.TableTask("twin", "", old.task.parts, ())
            return
        self.twin.env.target = self.q_cmd.copy()
        self.twin.env.q_cmd = self.q_cmd.copy()
        self.parts_done, self.seats_done, self._measured = set(), set(), set()
        self._pocket_nuts, self._pressed = [], False
        self._recentred, self._look_xy, self._again, self._not_it = {}, {}, None, {}
        self._describe(f"action {self.steps}: replan {self.replans} in {time.monotonic() - t0:.2f} s")

    # ---------------------------------------------------------------- sync
    def _sync(self, obs: dict) -> None:
        """Correct the twin's arm with the measured joints. The observation can be older than the actions
        already produced (the policy queues a chunk ahead, and its holds add steps the planner never sees),
        so it is compared with the twin's own joint history at the number of our actions the judge had
        applied when it was taken (obs["_applied"], stamped by the policy session; without the stamp,
        obs.step minus the holds, found by matching). Only the difference (drift) moves the twin."""
        pr = obs["proprio"]
        q = np.asarray(pr["joint_pos"], float)
        step = int(obs.get("step", 0))
        best = None
        if "_applied" in obs:  # stamped by the policy session: exactly how many of our actions were applied
            i = min(int(obs["_applied"]), self.steps)
            best = (float(np.max(np.abs(self.hist_q[i] - q))), step - i, i)
        else:  # no stamp: the smallest number of holds whose history entry matches the measured joints
            cands = []
            for off in range(self.offset, self.offset + 120):  # holds only ever add
                i = step - off
                if 0 <= i <= self.steps:
                    cands.append((float(np.max(np.abs(self.hist_q[i] - q))), off, i))
            if cands:
                low = min(c[0] for c in cands)
                best = next(c for c in cands if c[0] <= low + 5e-4)
        if best is None:
            return
        err, off, i = best
        self.offset = off
        self.applied = i
        self.q_meas = q
        self.grip_meas = float(pr.get("gripper", self.grip_meas))
        self._blocked = self._blocked + 1 if err > self.LAG_TOL else 0
        self.max_sync_err = max(self.max_sync_err, err)
        if err > self.DRIFT_TOL:
            d = self.twin.env.data
            d.qpos[:6] += q - self.hist_q[i]
            self.twin.mj.mj_forward(self.twin.env.model, d)
            self.drift_fixes += 1
        if "gripper" in pr:
            self.grip_err = float(pr["gripper"]) - self.hist_g[i]
            # Only an EMPTY hand is a failed grasp: the fingers closed past where the twin's stopped and are
            # (nearly) shut. Any other difference is a held part of another width than the twin's model (a nut
            # classed one size off): the grasp is good, replanning would only open the hand and repeat it.
            empty = self.grip_err < -self.GRIP_TOL and float(pr["gripper"]) < self.EMPTY_HAND
            self._diverged = self._diverged + 1 if empty else 0
        if (err > 0.02 or abs(self.grip_err) > 0.08) and self._diverged <= 3:
            _log(f"obs step {step} (our action {i}/{self.steps}, {off} holds): twin vs measured: joints "
                 f"{err:.3f} rad, gripper {self.grip_err:+.2f}")

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        if obs is not None and self.steps:
            self._sync(obs)
        if self._waiting:  # a LOOK: only an observation taken after all our actions will do
            if obs is None or self.applied < self.steps:
                return []
            what, self._waiting = self._waiting[1], False
            if what is None:
                self._relook(obs)
            elif isinstance(what, tuple) and what[0] == "survey":
                self._look_survey(obs)
            elif isinstance(what, tuple):
                self._look_seat(obs, what[1], what[2])
            else:
                self._look_part(obs, what)
        if self.expert is not None:
            for i, phase in self.expert.events[self._seen:]:
                _log(f"action {self.steps}: expert {phase}")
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
            want = np.asarray(a["values"], float)
            grip = max(0.0, min(1.0, float(a["gripper"])))
            for _ in range(50):  # the guard may spread one action over several steps
                clipped = np.clip(want, -MAX_DELTA, MAX_DELTA)
                safe, carry = self.guard.step(self.q_cmd, clipped)
                self.q_cmd = self.q_cmd + safe
                self.twin.step(safe, grip)
                self.steps += 1
                self.hist_q.append(self.twin.env.data.qpos[:6].copy())
                self.hist_g.append(self.twin.gripper_opening())
                out.append({"values": [float(v) for v in safe], "gripper": grip})
                want = carry + (want - clipped)
                if np.abs(want).max() <= 2e-3:  # the experts aim at absolute targets: they absorb a remainder this small
                    break
        return out
