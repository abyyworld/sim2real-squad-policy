"""Grasp check and retry for the judged planner (task 19).

A grasp planned on a perception error of 1-2 cm closes on nothing, and the plan then carries an empty hand
to the seat and the repetition times out (< 15 points). This notices it from the MEASURED gripper opening
and grasps again on a fresh look at the part:

1. After a close settles, and again after the lift, the expert yields BARRIER: the planner ends the chunk
   there, so the next chunk starts from an observation taken after every emitted action has been applied.
   `proprio.gripper` near fully closed (engine: 0.073 with nothing between the pads; every kit part keeps
   it >= 0.14, M16 shank 0.145, nuts 0.31-0.47, see EMPTY_* below) means the hand is empty.
2. On a miss: open, rise to a look pose above where the part should be (palm top-down, the part near the
   middle of the wrist image), settle, re-perceive that part with the classical detector's blobs in the
   current wrist view (camera from FK of joint_pos, never ee_pos / ee_quat), update the scene and grasp
   again with the same plan shifted onto the new pose. At most MAX_RETRIES per part; when they are used up
   the plan carries on exactly as it would have without this module.

Pieces (both twins use the same ones; nothing imports rc_engine):
- `RetryExpert(env, scene, ..., observe=..., update_part=...)`: data/expert.py's Expert (unchanged) with
  pick / pick_at / gripper / lift wrapped. `observe()` returns the newest observation dict (after a
  barrier); `update_part(name, pos, rot)` writes a re-perceived pose into the planner's scene.
- `drain(gen, n, apply)`: up to n actions from the generator, stopping at a barrier (for any planner).
- `RetryTwinPlanner(obs, est)`: perception/twin.py's TwinPlanner with RetryExpert (arm-only twin).
- `reperceive_part(obs, kit_id, near)`: the part's new (pos, axis) from the wrist view, or None.

Switch: RC_GRASP_RETRY=1 (policy/sources.py picks RetryTwinPlanner). RC_GRASP_EMPTY overrides the empty
threshold, RC_GRASP_RETRIES the retries per part.
"""

from __future__ import annotations

import inspect
import math
import os
from typing import Callable, Iterator

import numpy as np

BARRIER = {"barrier": True}  # never sent: the planner ends the chunk here

# proprio.gripper with the fingers closed on nothing, in the engine (pads touching): 0.073 (fk.py _PAD_G[0]).
# Closed on a kit part (privileged expert, engine pack a4979fc): M16 shank 0.145, M24 0.278, M30 0.256,
# nut M24 0.31, M30 0.36-0.40, M36 0.42-0.47. The real 2F-140 reads ~0 when empty and ~width / 140 mm on a
# part (16 mm -> ~0.11), so 0.095 sits between both.
EMPTY_CLOSED = 0.073
EMPTY_BELOW = float(os.environ.get("RC_GRASP_EMPTY", "0.095"))
MAX_RETRIES = int(os.environ.get("RC_GRASP_RETRIES", "2"))
LOOK_UV = (320.0, 165.0)  # where the part should land in the wrist image for the look (above the fingers)
LOOK_Z = (0.30, 0.27, 0.33, 0.24)  # palm heights tried for the look (world z; table top 0)
SEARCH_R = 0.07  # m: the re-perceived part must be this close to where we expected it
FRESH_TOL = 0.02  # rad: the look observation must show the arm at the look pose
# The blob-end midpoint of a lying bolt sits this far towards its head (the head's top edge reaches past its
# end face in a near-vertical view): engine looks, M16 +2.9 mm median (n=10, in-run), M16/M24/M30 +1..+5 static.
BOLT_ALONG_BIAS = float(os.environ.get("RC_GRASP_BOLT_BIAS_MM", "3.0")) / 1000.0
DEBUG = os.environ.get("RC_GRASP_DEBUG", "0") == "1"
DEBUG_DIR = os.environ.get("RC_GRASP_DEBUG_DIR", "")


def _log(msg: str) -> None:
    print(f"[grasp] {msg}", flush=True)


class PoseChanged(Exception):
    """The re-perceived part rests differently (a bolt now upright): the goal routine must start over."""


class GraspMissed(Exception):
    def __init__(self, name: str, stage: str, reading: float) -> None:
        super().__init__(f"{name}: empty after {stage} (gripper {reading:.3f})")
        self.name, self.stage, self.reading = name, stage, reading


def is_barrier(a) -> bool:
    return isinstance(a, dict) and bool(a.get("barrier"))


def drain(gen: Iterator[dict], n: int, apply: Callable[[dict], None] | None = None) -> list[dict]:
    """Up to n actions from an expert generator, ending early at a barrier (once at least one action is
    out: a barrier at the start of a chunk is already satisfied by the observation the chunk started from).
    `apply(action)` runs on each one (e.g. advance the twin)."""
    out: list[dict] = []
    while len(out) < n:
        a = next(gen)
        if is_barrier(a):
            if out:
                break
            continue
        a = {"values": [float(v) for v in a["values"]], "gripper": float(a["gripper"])}
        if apply is not None:
            apply(a)
        out.append(a)
    return out


# ------------------------------------------------------------------------------------- re-perception
def reperceive_part(obs: dict, kit_id: str, near, z: float | None = None, old_axis=None,
                    radius: float = SEARCH_R) -> dict | None:
    """The part `kit_id` expected near `near` (world xyz) in the current wrist view: {"pos", "axis",
    "dist", "uv"} or None. Blobs from the classical detector's part mask; the camera is FK of joint_pos.
    The centre is the blob centroid's ray at the part's resting height `z` (default: near[2]); a bolt's
    axis is the blob's head -> tip line on that plane, signed like `old_axis`."""
    from .classical import gripper_mask, start_parts
    from .estimator import decode_image
    from .fk import wrist_camera
    from .geometry import ray_plane

    img = (obs.get("images") or {}).get("wrist")
    if not img:
        return None
    cam = wrist_camera(obs["proprio"]["joint_pos"])
    rgb = decode_image(img)
    near = np.asarray(near, float)
    if z is None:  # a lying / flat part's centre height (an upright estimate's z would misplace a lying blob)
        from .scene import PART_CENTRE_Z

        z = min(PART_CENTRE_Z.get(kit_id, {"": float(near[2])}).values())
    best = None
    for f in start_parts(rgb, cam, exclude=gripper_mask(dilate=6), view="wrist"):
        if f.get("touch") and f["area"] < 150:
            continue  # a sliver cut by the gripper or the image edge
        c = ray_plane(cam, np.array(f["uv"], float), z)
        d = float(np.linalg.norm(c[:2] - near[:2]))
        if d > radius:
            continue
        ll = f["ll"]
        top = max(ll.values())
        # nearest blob that looks like this class (a log-likelihood within 6 of the best class)
        cost = d + (0.0 if ll.get(kit_id, -np.inf) >= top - 6.0 else 0.03)
        if best is None or cost < best[0]:
            best = (cost, c, d, f)
    if DEBUG_DIR:
        _dump(rgb, cam, near, z, best, obs)
    if best is None:
        return None
    _, c, d, f = best
    out = {"pos": c, "dist": d, "uv": f["uv"], "len": f["len"], "wid": f["wid"]}
    if kit_id.startswith("bolt"):
        out.update(_bolt_pose(cam, f, kit_id, old_axis))
    return out


def _bolt_pose(cam, f: dict, kit_id: str, old_axis=None) -> dict:
    """Lying or upright, from the blob's two ends: lying, both ends sit at the lying height and are a bolt
    length apart; upright, one end is a bolt length above the other, straight over it. Upright is taken
    head-down (a bolt pushed up by a finger stands on its flat head face; on its thread end it would fall)."""
    from .geometry import ray_plane
    from .scene import PART_CENTRE_Z
    from .twin import kit_part

    spec = kit_part(kit_id)
    full = spec.length + spec.head_height
    ua, ub = np.array(f["head_uv"], float), np.array(f["tip_uv"], float)
    zl = PART_CENTRE_Z.get(kit_id, {}).get("lying", 0.5 * spec.across_flats)
    a, b = ray_plane(cam, ua, zl), ray_plane(cam, ub, zl)
    lying_err = abs(float(np.linalg.norm(a[:2] - b[:2])) - full)
    ups = [(float(np.linalg.norm(ray_plane(cam, top, full)[:2] - ray_plane(cam, bot, 0.0)[:2])), top, bot)
           for top, bot in ((ua, ub), (ub, ua))]
    up_err, top, bot = min(ups, key=lambda t: t[0])
    errs = (round(up_err, 4), round(lying_err, 4))
    if up_err + 0.008 < lying_err:
        xy = 0.5 * (ray_plane(cam, top, full)[:2] + ray_plane(cam, bot, 0.0)[:2])
        return {"upright": True, "pos": np.array([xy[0], xy[1], 0.5 * full]), "axis": np.array([0.0, 0.0, -1.0]),
                "pose_err": errs}
    ax = a - b
    ax[2] = 0.0
    if np.linalg.norm(ax) <= 0.02:
        return {"pose_err": errs}
    ax = ax / np.linalg.norm(ax)
    if old_axis is not None and np.hypot(old_axis[0], old_axis[1]) > 0.3 \
            and float(np.dot(ax[:2], np.asarray(old_axis, float)[:2])) < 0:
        ax = -ax  # keep the head where the first estimate had it
    # The body origin is the middle of the bolt's full length: the midpoint of the blob's ends (the blob
    # centroid leans ~1 cm towards the wider head, enough to put the pads on the head's end face).
    mid = 0.5 * (a + b) - ax * BOLT_ALONG_BIAS
    return {"axis": ax, "pos": np.array([mid[0], mid[1], zl]), "pose_err": errs}


def _dump(rgb, cam, near, z, best, obs) -> None:
    """RC_GRASP_DEBUG_DIR: the look image with the expected spot (red) and the chosen blob (green)."""
    import cv2

    img = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    uv, ok = cam.project(np.array([[near[0], near[1], z]]))
    if ok[0]:
        cv2.circle(img, tuple(int(x) for x in uv[0]), 6, (0, 0, 255), 2)
    if best is not None:
        cv2.circle(img, tuple(int(x) for x in best[3]["uv"]), 6, (0, 255, 0), 2)
    os.makedirs(DEBUG_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"look_{obs.get('episode_id', 'x')}_{obs.get('step')}.png"), img)


# ------------------------------------------------------------------------------------- the expert
def _expert_base():
    from .twin import _expert_class

    return _expert_class()


def make_retry_expert(base=None):
    """RetryExpert over `base` (default: data/expert.py's Expert)."""
    base = base or _expert_base()
    from data.expert import CLOSED, OPEN, RETREAT, SAFE_Z, _top_down  # noqa: F401  (same module as base)

    class RetryExpert(base):
        def __init__(self, env, scene=None, trust_planned_grasp: bool = False, *,
                     observe: Callable[[], dict | None] | None = None,
                     update_part: Callable[[str, np.ndarray, np.ndarray], None] | None = None,
                     max_retries: int = MAX_RETRIES, empty_below: float = EMPTY_BELOW,
                     relook: Callable[[str], Iterator] | None = None) -> None:
            super().__init__(env, scene=scene, trust_planned_grasp=trust_planned_grasp)
            self.relook = relook  # generator(name) -> True when it looked (the planner then updated the scene)
            self.observe = observe or (lambda: None)
            self.update_part = update_part
            self.max_retries = max_retries
            self.empty_below = empty_below
            self.retries: dict[str, int] = {}
            self.misses: list[dict] = []  # every miss seen, for logs and the bench
            self.checks: list[dict] = []  # RC_GRASP_DEBUG: palm (FK of measured joints) at every check
            self._plan = None  # the pad point of the grasp in progress (debug)
            self.look_steps: list = []  # observation steps the looks were taken at (bench: truth there)
            self._grasp: str | None = None  # the part being picked between the close and the lift check

        # ---- measured state
        def measured_gripper(self) -> float | None:
            obs = self.observe()
            try:
                return float(obs["proprio"]["gripper"])
            except (TypeError, KeyError, ValueError):
                return None

        def _check(self, stage: str) -> Iterator[dict]:
            name = self._grasp
            yield BARRIER  # the next action is computed from an observation after the close / lift
            g = self.measured_gripper()
            obs = self.observe() or {}
            if DEBUG and obs.get("proprio"):
                palm, prot = self.fk(np.asarray(obs["proprio"]["joint_pos"], float))
                self.checks.append({"part": name, "stage": stage, "step": obs.get("step"), "gripper": g,
                                    "palm": [round(float(x), 4) for x in palm],
                                    "open_dir": [round(float(x), 3) for x in prot[:, 1]],
                                    "planned": None if self._plan is None else [round(float(x), 4) for x in self._plan]})
            if DEBUG:
                _log(f"check {stage} {name}: gripper {g}, step {(self.observe() or {}).get('step')}")
            if name is None or g is None or g >= self.empty_below:
                return
            n = self.retries.get(name, 0)
            self.misses.append({"part": name, "stage": stage, "gripper": round(g, 3), "retry": n < self.max_retries,
                                "step": (self.observe() or {}).get("step")})
            self.mark(f"grasp miss {name} {stage} {g:.3f}")
            if n >= self.max_retries:
                _log(f"{name}: empty after {stage} (gripper {g:.3f}); retries used up, carrying on")
                return
            raise GraspMissed(name, stage, g)

        # ---- wrapped primitives (every override passes its arguments through untouched, so new expert
        # arguments keep working)
        def gripper(self, value: float, *args, **kwargs) -> Iterator[dict]:
            yield from super().gripper(value, *args, **kwargs)
            if value == CLOSED and self._grasp is not None:
                yield from self._check("close")

        def lift(self, *args, **kwargs) -> Iterator[dict]:
            yield from super().lift(*args, **kwargs)
            if self._grasp is not None:
                try:
                    yield from self._check("lift")
                finally:
                    self._grasp = None

        def pick(self, name: str, *args, **kwargs) -> Iterator[dict]:
            """The tray path's grasp (grasp point re-read from the scene on every try)."""
            for _ in range(2 * self.max_retries + 2):
                self._grasp = name
                try:
                    yield from super().pick(name, *args, **kwargs)
                    return
                except GraspMissed as miss:
                    self._grasp = None
                    try:
                        yield from self.recover(miss)
                    except PoseChanged:
                        yield from self.lay_down(name)  # stands now: lay it flat (then looked at again)
            yield from super().pick(name, *args, **kwargs)

        def pick_at(self, point, yaw, *args, **kwargs) -> Iterator[dict]:
            name = _PICK_AT_SIG.bind(self, point, yaw, *args, **kwargs).arguments.get("name")
            if name is None:
                yield from super().pick_at(point, yaw, *args, **kwargs)
                return
            point = np.asarray(point, float)
            while True:
                pos0, rot0 = self.scene.part_pose(name)
                self._grasp = name
                self._plan = point
                try:
                    yield from super().pick_at(point, yaw, *args, **kwargs)
                    return
                except GraspMissed as miss:
                    self._grasp = None
                    yield from self.recover(miss)  # raises PoseChanged when the part rests differently now
                    # the caller planned the grasp point on the old pose: move it with the part
                    pos1, rot1 = self.scene.part_pose(name)
                    turn = rot1 @ rot0.T
                    point = pos1 + turn @ (point - pos0)
                    yaw = yaw + math.atan2(turn[1, 0], turn[0, 0])
                    if DEBUG:
                        _log(f"{name}: regrasp at {np.round(point, 4).tolist()} yaw {math.degrees(yaw):.0f}, "
                             f"axis {np.round(rot1[:, 0], 2).tolist()} (was {np.round(rot0[:, 0], 2).tolist()})")

        # ---- goal routines start over when the part now rests differently
        def _restartable(self, routine, goal, *args, **kwargs) -> Iterator[dict]:
            for _ in range(self.max_retries + 1):
                try:
                    yield from routine(goal, *args, **kwargs)
                    return
                except PoseChanged:
                    self.mark(f"restart {goal.part}")
            yield from routine(goal, *args, **kwargs)

        def bolt_to_hole(self, goal, *args, **kwargs) -> Iterator[dict]:
            yield from self._restartable(super().bolt_to_hole, goal, *args, **kwargs)

        def flat_to_seat(self, goal, *args, **kwargs) -> Iterator[dict]:
            yield from self._restartable(super().flat_to_seat, goal, *args, **kwargs)

        def bolt_standing_in_tray(self, goal, *args, **kwargs) -> Iterator[dict]:
            yield from self._restartable(super().bolt_standing_in_tray, goal, *args, **kwargs)

        def free_spot(self, *args, **kwargs) -> np.ndarray:
            self._last_spot = super().free_spot(*args, **kwargs)
            return self._last_spot

        # ---- recovery
        def look_q(self, target: np.ndarray, rot: np.ndarray) -> np.ndarray | None:
            """Joints with the palm top-down at `rot` and `target` near LOOK_UV in the wrist image."""
            from .fk import wrist_camera
            from .geometry import ray_plane

            best = None
            for z in LOOK_Z:
                palm = np.array([target[0], target[1], z])
                q = None
                for _ in range(3):  # the camera rides with the palm: shift the palm by the image error
                    q = None
                    for seed in self._seeds():
                        q = self.ik(palm, rot, seed)
                        if q is not None:
                            break
                    if q is None:
                        break
                    cam = wrist_camera(q)
                    hit = ray_plane(cam, np.array(LOOK_UV), float(target[2]))
                    palm = palm + np.r_[target[:2] - hit[:2], 0.0]
                if q is None:
                    continue
                uv, ok = wrist_camera(q).project(np.asarray(target, float)[None])
                err = float(np.linalg.norm(uv[0] - LOOK_UV))
                if ok[0] and (best is None or err < best[0]):
                    best = (err, q)
                if best is not None and best[0] < 20:
                    break
            return None if best is None else best[1]

        def look_at(self, name: str, near: np.ndarray, radius: float = SEARCH_R) -> Iterator[dict]:
            """Rise, put `near` in the middle of the wrist view, wait for an observation taken there and
            re-perceive the part (the generator's return value: reperceive_part's dict, or None)."""
            part = self.scene.part_spec(name)
            _, rot = self.scene.part_pose(name)
            palm, prot = self.fk(self.env.target)
            if palm[2] < SAFE_Z - 0.01:
                yield from self.line(np.array([palm[0], palm[1], SAFE_Z]), prot, RETREAT)
            yaw = math.atan2(prot[1, 1], prot[0, 1])
            q_look = self.look_q(np.asarray(near, float), _top_down(yaw))
            if q_look is not None:
                yield from self.move_q(q_look)
            yield from self.settle(40)
            for _ in range(6):  # until the observation shows the arm where we sent it
                yield BARRIER
                obs = self.observe()
                if obs is None:
                    return None
                q_obs = np.asarray(obs["proprio"]["joint_pos"], float)
                if np.max(np.abs(q_obs - self.env.target)) < FRESH_TOL:
                    self.look_steps.append(obs.get("step"))
                    return reperceive_part(obs, part.part_id, near, radius=radius,
                                           old_axis=rot[:, 0] if part.shape == "bolt" else None)
                yield from self._emit(np.zeros(6), self.grip)
                yield from self._emit(np.zeros(6), self.grip)
            return None

        def _apply_seen(self, name: str, seen: dict) -> bool:
            """Write a re-perceived pose into the scene; True when the part now rests differently."""
            from .scene import PART_CENTRE_Z
            from .twin import part_rotation

            part = self.scene.part_spec(name)
            pos, rot = self.scene.part_pose(name)
            was_up = part.shape == "bolt" and abs(float(rot[2, 0])) > 0.5
            if seen.get("upright"):
                new_pos, new_rot = np.asarray(seen["pos"], float), part_rotation(part.part_id, seen["axis"])
            else:
                rest = PART_CENTRE_Z.get(part.part_id, {})
                z = rest.get("lying", rest.get("flat", float(pos[2]))) if was_up else float(pos[2])
                new_pos = np.array([seen["pos"][0], seen["pos"][1], z])
                new_rot = part_rotation(part.part_id, seen["axis"]) if "axis" in seen else rot
            _log(f"{name}: re-found {1000 * float(np.linalg.norm(new_pos[:2] - pos[:2])):.0f} mm from the old "
                 f"estimate at {np.round(new_pos, 3).tolist()}{' UPRIGHT' if seen.get('upright') else ''} "
                 f"(pose err up/lying {seen.get('pose_err')})")
            if self.update_part is not None:
                self.update_part(name, new_pos, new_rot)
            return bool(seen.get("upright")) != was_up

        def recover(self, miss: GraspMissed) -> Iterator[dict]:
            """Open, look at where the part should be, re-perceive it, update the scene. Raises PoseChanged
            when it now rests differently (the goal routine starts over). The look is the planner's own
            (`relook`, e.g. TwinPlanner's wrist look) when it has one; otherwise look_at + reperceive_part."""
            name = miss.name
            self.retries[name] = self.retries.get(name, 0) + 1
            self.mark(f"grasp retry {name} #{self.retries[name]}")
            part = self.scene.part_spec(name)
            pos, rot = self.scene.part_pose(name)
            was_up = part.shape == "bolt" and abs(float(rot[2, 0])) > 0.5
            _log(f"{miss}; retry {self.retries[name]}/{self.max_retries}")
            self.held = None  # the hand is empty: nothing to carry, nothing to drop
            yield from super().gripper(OPEN, 4)
            looked = False
            if self.relook is not None:
                looked = yield from self.relook(name)
            if looked:
                pos1, rot1 = self.scene.part_pose(name)
                now_up = part.shape == "bolt" and abs(float(rot1[2, 0])) > 0.5
                if self.misses:
                    self.misses[-1]["refound_mm"] = round(1000 * float(np.linalg.norm(pos1[:2] - pos[:2])), 1)
                    self.misses[-1]["upright"] = now_up
                    self.misses[-1]["seen"] = [round(float(x), 4) for x in pos1]
                if now_up != was_up:
                    raise PoseChanged(name)
                return
            seen = yield from self.look_at(name, pos)
            if self.misses:
                self.misses[-1]["refound_mm"] = None if seen is None else round(
                    1000 * float(np.linalg.norm(np.asarray(seen["pos"])[:2] - pos[:2])), 1)
                self.misses[-1]["upright"] = bool(seen and seen.get("upright"))
                self.misses[-1]["look_step"] = self.look_steps[-1] if self.look_steps else None
                self.misses[-1]["seen"] = None if seen is None else [round(float(x), 4) for x in seen["pos"]]
            if seen is None:
                _log(f"{name}: not re-found near {np.round(pos, 3).tolist()}; grasping the old estimate again")
                return
            if self._apply_seen(name, seen):
                raise PoseChanged(name)

    _PICK_AT_SIG = inspect.signature(base.pick_at)
    RetryExpert.__module__ = base.__module__
    return RetryExpert


# ------------------------------------------------------------------------------------- arm-only twin
def estimated_scene_updater(scene) -> Callable[[str, np.ndarray, np.ndarray], None]:
    """update_part for perception/twin.py's EstimatedScene."""

    def update(name: str, pos: np.ndarray, rot: np.ndarray) -> None:
        spec = scene._parts[name][0]
        scene._parts[name] = (spec, np.asarray(pos, float).copy(), np.asarray(rot, float).copy())

    return update


def hold_at_barriers(gen: Iterator[dict], obs_seq: Callable[[], int], grip: Callable[[], float]) -> Iterator[dict]:
    """For planners whose produce() loop takes a fixed n actions: a barrier becomes zero-motion holds until
    an observation newer than the last real action has arrived (none at all with one action per
    observation, RC_TWIN_CHUNK=1; at most the rest of the chunk otherwise)."""
    seq_at_emit = -1
    for a in gen:
        if is_barrier(a):
            while obs_seq() <= seq_at_emit:
                yield {"values": [0.0] * 6, "gripper": float(grip())}
            continue
        seq_at_emit = obs_seq()
        yield a


_BUILD_LOCK = __import__("threading").Lock()


def _retry_twin_planner():
    from . import twin
    from .twin import TwinPlanner

    class RetryTwinPlanner(TwinPlanner):
        """perception/twin.py's TwinPlanner, unchanged, with RetryExpert as its expert: TwinPlanner builds it
        (twin._expert_class swapped for the duration of __init__) and wires it exactly as the plain expert
        (measured grasps, wrist look before goals and after lay-downs, _run, produce). A miss re-measures
        the part with TwinPlanner's own look (_to_look + LOOK -> _look_part)."""

        def __init__(self, obs: dict, est) -> None:
            self.obs, self.obs_seq = obs, 0
            retry_cls = make_retry_expert()
            with _BUILD_LOCK:
                orig = twin._expert_class
                twin._expert_class = lambda: retry_cls
                try:
                    super().__init__(obs, est)
                finally:
                    twin._expert_class = orig
            ex = self.expert
            ex.observe = lambda: self.obs
            ex.update_part = estimated_scene_updater(self.scene)
            if hasattr(self, "_to_look") and getattr(twin, "LOOK", None) is not None:
                ex.relook = self._relook
            self.gen = hold_at_barriers(self.gen, lambda: self.obs_seq, lambda: self.expert.grip)

        def _relook(self, name: str):
            from .twin import LOOK

            if (yield from self._to_look(name)):
                yield (LOOK, name)  # TwinPlanner.produce runs _look_part on the next observation
                return True
            return False

        def produce(self, n: int, obs: dict | None = None) -> list[dict]:
            if obs is not None:
                self.obs = obs
                self.obs_seq += 1
            return super().produce(n, obs)

    return RetryTwinPlanner


def RetryTwinPlanner(obs: dict, est):  # noqa: N802  (a class factory, used like the class)
    return _retry_twin_planner()(obs, est)


def enabled() -> bool:
    return os.environ.get("RC_GRASP_RETRY", "0").strip().lower() in ("1", "true", "on", "yes")
