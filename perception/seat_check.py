"""Verify every placement + a final audit on the engine twin (task 35; coord/GENERAL_POLICY.md steps 4-5).

After the expert finishes a goal in the twin, look straight down at where the part should now be, measure it
there (perception/wrist_look.measure_part: centre, lying / flat / standing / on edge) and ask the ORGANISERS'
OWN goal test whether it is seated: the measured pose is put into the twin for a moment and
`TabletopEnv.goal_measures(goal)` is evaluated (the vendored engine's tolerances from CAD, per seat type: bolt in
a bore, standing bolt in the tray, inside the tray, washer / nut on a bolt, bolt through a washer). Only what a
view from straight above can tell decides, with a noise margin:
  - untoleranced tests (inside the tray, the right shape, the base bolt untouched) fail -> not seated;
  - a position error over its tolerance + POS_MARGIN -> not seated;
  - a tilt error over its tolerance + TILT_MARGIN (i.e. lying where it should stand, or the other way) -> not
    seated. Heights and a nut's flat alignment are not judged from above (pockets keep `_verify_seat`).
Not seated: the part stays in the twin where it was measured and the goal runs again (the expert picks it up
from there), at most MAX_REDO times per goal. Seated or not seen: the twin is left exactly as it was.

Final audit: once, after the last goal and the twin's usual park (a successful episode ends during the park),
every finished goal is looked at again the same way (pockets with the twin's own `_verify_seat`); the ones not
seated go back on the to-do list, while enough judge steps are left to place them again.

Hooks (perception/engine_twin.py, behind RC_TWIN_VERIFY_ALL=1, default off; coord/patches/35-verify-all.patch):
    _plan:   while self.todo or (yield from seat_check.audit(self)):            # final audit
             ... after `_verify_seat`:  if (yield from self._checked(seat_check.verify(self, goal))): continue
    produce: elif callable(what): what(obs)                                      # a look with its own handler
Nothing here imports rc_engine; the twin's engine is the vendored rc_twin_engine, reached through the planner.
"""

from __future__ import annotations

import dataclasses
import math
import os
from types import SimpleNamespace

import numpy as np

MAX_REDO = int(os.environ.get("RC_TWIN_VERIFY_ALL_MAX", "2"))  # placements again per goal
POS_MARGIN = 0.004  # m over a position tolerance: a nadir look measures a centre to ~1-2 mm
TILT_MARGIN = math.radians(25.0)  # standing vs lying is 90 deg; a few degrees of tilt are not seen from above
AUDIT_LAST_STEP = int(os.environ.get("RC_TWIN_AUDIT_LAST_STEP", "950"))  # judge steps: no audit after this
REDO_LAST_STEP = int(os.environ.get("RC_TWIN_REDO_LAST_STEP", "1000"))  # no placement again after this (of 1200)
WIDE = 0.09  # m: a part not at its seat is looked for this far around it (fell off, bounced, rolled)


def _log(msg: str) -> None:
    print(f"[seat-check] {msg}", flush=True)


def mode() -> str:
    """RC_TWIN_VERIFY_ALL: "1" = check after every placement + final audit; "audit" = the final audit only (the
    per-placement looks cost steps on episodes that succeed anyway); anything else = off."""
    v = os.environ.get("RC_TWIN_VERIFY_ALL", "0").strip().lower()
    return "all" if v in ("1", "true", "on", "yes", "all") else "audit" if v == "audit" else "off"


def enabled() -> bool:
    return mode() != "off"


def _shape(planner, name: str) -> str:
    return planner.twin.env.task.part(name).part.shape


def _pocket_goal(planner, goal) -> bool:
    """The goals the twin's own `_verify_seat` checks: a nut or washer into a pocket / over a hole."""
    return bool(goal.seat and goal.seat != "tray" and not goal.on and _shape(planner, goal.part) in ("nut", "washer"))


def _judge_steps(planner) -> int:
    return int(planner.steps + planner.offset)


def _dims(part) -> dict:
    return dict(shape=part.shape, across_flats=part.across_flats, thickness=part.thickness, length=part.length,
                head_height=part.head_height, outer_diameter=getattr(part, "outer_diameter", 0.0))


def _expected(planner, goal) -> tuple[np.ndarray, float, str]:
    """(where the part's centre should be, the height of the surface under it, the state it should show from
    above: "standing" for a bolt upright in a bore / standing in the tray / through a washer, else "")."""
    env = planner.twin.env
    part = env.task.part(goal.part).part
    if not goal.seat:  # a washer / nut dropped over a standing bolt: on its bearing face
        under = env.bolt_points(goal.on)["under_head"]
        return np.asarray(under, float), float(under[2]), ""
    seat = env.seats[goal.seat]
    if seat.kind == "tray":
        slot, count = env._tray_slots().get(goal.part, (0, 1))
        pos, _q = env.seated_pose(goal, slot, count)
        return np.asarray(pos, float), float(seat.floor_z), "standing" if goal.pose == "standing" else ""
    if part.shape == "bolt":  # in a bore (through a washer or not): the head shows, upright
        return np.array([seat.xy[0], seat.xy[1], seat.top_z]), float(seat.top_z), "standing"
    return np.array([seat.xy[0], seat.xy[1], seat.top_z]), float(seat.top_z), ""


def _measure(planner, obs: dict, goal, at: np.ndarray, z_base: float, state: str) -> dict | None:
    """The part near its seat; failing that, anywhere within WIDE on the table (it fell off). None: not seen."""
    from perception.estimator import decode_image
    from perception.wrist_look import _size_error, measure_part

    env = planner.twin.env
    part = env.task.part(goal.part).part
    dims = _dims(part)
    rgb = decode_image(obs["images"]["wrist"])
    q = obs["proprio"]["joint_pos"]
    why: list = []
    kit = planner.twin.kit_of[goal.part]
    _, rot = env.part_pose(goal.part)
    hint = rot[:, 0] if part.shape == "bolt" else None
    m = measure_part(rgb, q, kit, dims, at[:2], state, axis_hint=hint, why=why, max_shift=0.03, z_base=z_base)
    if m is not None:
        m["where"] = "seat"
        return m
    w = measure_part(rgb, q, kit, dims, at[:2], "", axis_hint=hint, why=why, max_shift=WIDE, z_base=0.0)
    if w is not None and "kit_id" not in w and _size_error(w, dims) <= 0.12:
        w["where"] = "table"
        return w
    _log(f"action {planner.steps}: {goal.part}: not seen ({'; '.join(map(str, why[-2:]))})")
    return None


def _pose_for(planner, goal, m: dict, expect_state: str) -> tuple[np.ndarray, np.ndarray]:
    """Twin body pose (position, quaternion) for a measurement: as seated (with the measured centre) when it
    shows the state the seat wants, else as a part resting on the table in the measured state."""
    env, tw = planner.twin.env, planner.twin
    part = env.task.part(goal.part).part
    xy = np.asarray(m["pos"][:2], float)
    if m.get("where") == "seat" and (m["state"] == expect_state or (not expect_state and m["state"] in ("flat", "lying"))):
        if goal.seat and env.seats[goal.seat].kind == "tray" and not expect_state:
            from perception.engine_twin import part_start  # lying / flat in the tray, at its floor

            pos, quat = part_start(tw.tt, part, SimpleNamespace(pos=list(m["pos"]), axis=list(m["axis"]),
                                                                state=m["state"], keypoints={}), tw.fixture)
            return np.array([xy[0], xy[1], pos[2] + env.seats[goal.seat].floor_z]), np.asarray(quat, float)
        slot, count = env._tray_slots().get(goal.part, (0, 1)) if goal.seat == "tray" else (0, 1)
        pos, quat = env.seated_pose(goal, slot, count)
        return np.array([xy[0], xy[1], float(pos[2])]), np.asarray(quat, float)
    from perception.engine_twin import part_start  # anything else: resting on the table as measured

    pos, quat = part_start(tw.tt, part, SimpleNamespace(pos=list(m["pos"]), axis=list(m["axis"]),
                                                        state=m["state"], keypoints={}), tw.fixture)
    return np.asarray(pos, float), np.asarray(quat, float)


def judge(planner, goal, m: dict, expect_state: str) -> tuple[bool, str, tuple]:
    """(seated?, why, twin pose for the measurement) by the engine's own goal test at the measured pose (the twin
    is restored afterwards; the caller moves the part for good when it is not seated)."""
    env, tw = planner.twin.env, planner.twin
    pos, quat = _pose_for(planner, goal, m, expect_state)
    d = env.data
    saved = (d.qpos.copy(), d.qvel.copy())
    try:
        tw.move_part(goal.part, pos, quat)
        # A bolt through a washer: judge the bolt in its bore only. The washer has its own goal, and its twin pose
        # can be stale (T35-on: 3 seated bolts called "not seated" from a washer the twin had 0.17-0.48 m away).
        measures = env.goal_measures(dataclasses.replace(goal, on="") if goal.seat and goal.on else goal)
    finally:
        d.qpos[:], d.qvel[:] = saved
        tw.mj.mj_forward(env.model, d)
        env._refresh_scene_kinematics()
    if measures is None:
        return False, f"{m['state']} at the {m.get('where')}: fails the untoleranced test (tray / shape / base)", (pos, quat)
    bad = []
    for x in measures:
        what = x.label.rsplit(" ", 1)[-1]  # "<kit part id> <what>"
        if what == "position" and x.err > x.tol + POS_MARGIN:
            bad.append(f"position {1000 * x.err:.1f} mm (tol {1000 * x.tol:.1f})")
        elif what == "tilt" and x.err > x.tol + TILT_MARGIN:
            bad.append(f"tilt {math.degrees(x.err):.0f} deg")
    # (No extra "found away from the expected spot" rule: in the tray any spot inside counts, which the engine's
    # containment test above already judges; T35-on flagged 2 washers lying inside the tray 8 cm from their slot.)
    return (not bad), (", ".join(bad) or f"{m['state']}, within tolerance"), (pos, quat)


def check(planner, goal, why_now: str = "placed"):
    """Generator for the plan: look at the goal's seat and judge it. Returns True when the part is NOT seated
    (it is then in the twin where it was measured, for the expert to place again), False otherwise."""
    from perception.engine_twin import LOOK

    env = planner.twin.env
    counts = planner.__dict__.setdefault("_sc_redo", {})
    if counts.get(goal.part, 0) >= MAX_REDO or _judge_steps(planner) > REDO_LAST_STEP:
        return False
    at, z_base, state = _expected(planner, goal)
    _, rot = planner.expert.fk(env.target)
    if not (yield from planner._look_from_above(at[:2], math.atan2(rot[1, 1], rot[0, 1]))):
        _log(f"action {planner.steps}: {goal.part}: seat not reachable for a look")
        return False
    box: dict = {}
    yield (LOOK, lambda obs: box.update(m=_measure(planner, obs, goal, at, z_base, state)))
    m = box.get("m")
    stats = planner.__dict__.setdefault("_sc_stats", {"looks": 0, "not_seated": 0, "unseen": 0})
    stats["looks"] += 1
    if m is None:
        stats["unseen"] += 1
        return False
    ok, why, (pos, quat) = judge(planner, goal, m, state)
    _log(f"action {planner.steps} ({why_now}): {goal.part} -> {goal.seat or 'on ' + goal.on}: {m['state']} at the "
         f"{m['where']}, {m.get('shift_mm')} mm from the seat: {why} -> {'seated' if ok else 'NOT seated, placing it again'}")
    if ok:
        return False
    stats["not_seated"] += 1
    counts[goal.part] = counts.get(goal.part, 0) + 1
    planner.twin.move_part(goal.part, pos, quat)
    return True


def verify(planner, goal):
    """After the expert placed `goal` in the twin (every seat type the twin's `_verify_seat` does not cover)."""
    if mode() != "all" or _pocket_goal(planner, goal):
        return False
    return (yield from check(planner, goal))


def audit(planner):
    """Once per episode, after the last goal: park (the judge ends a finished episode there), then look at every
    finished goal again; put the ones not seated back on the to-do list. Returns True when it did."""
    if not enabled() or planner.__dict__.get("_sc_audited") or not planner.twin.task.goals:
        return False
    planner._sc_audited = True
    yield from planner._hold(planner.PARK_STEPS)
    if _judge_steps(planner) > AUDIT_LAST_STEP:
        _log(f"action {planner.steps}: audit skipped ({_judge_steps(planner)} judge steps used)")
        return False
    redo = []
    for goal in planner.twin.task.goals:
        if goal.part not in planner.parts_done or _judge_steps(planner) > AUDIT_LAST_STEP:
            continue
        if _pocket_goal(planner, goal):
            if planner.verify and planner._reseats.get(goal.seat, 0) < 2 and \
                    (yield from planner._checked(planner._verify_seat(goal))):
                planner._reseats[goal.seat] = planner._reseats.get(goal.seat, 0) + 1
                redo.append(goal)
        elif (yield from planner._checked(check(planner, goal, "audit"))):
            redo.append(goal)
    for goal in redo:
        planner.parts_done.discard(goal.part)
        if goal.seat and goal.seat != "tray":
            planner.seats_done.discard(goal.seat)
    planner.todo = redo
    _log(f"action {planner.steps}: audit: {len(redo)} goal(s) to place again "
         f"{[g.part for g in redo]}; stats {planner.__dict__.get('_sc_stats')}")
    return bool(redo)
