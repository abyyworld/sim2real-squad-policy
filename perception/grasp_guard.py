"""Did the part come up? A grasp check for the engine twin (task 19's gripper check on the shipped path).

The engine twin grasps in its own physics, so its part always "comes up"; the real hand may close past the part
(a grasp miss) or lose it on the lift. Then the twin carries a part the arm does not have, logs "all goals placed"
and the part never left the table: on current main about half of the failed random-set episodes show it (task 35).
The twin already catches a hand that is SHUT on nothing (measured < EMPTY_HAND 0.12, then a full replan from the
home view); a hand that closed past a nut onto 0.13-0.20 was not caught at all.

Here, while the expert works on a goal:
- detect: the twin holds the goal's part lifted (`_held_part()`), and for SUSTAIN observations in a row the
  measured opening is SLIP (0.15) or more under the twin's at the same action. A part one size off (the twin's
  M24 nut for a real M30, an M16 head vs shank) differs by <= ~0.1, so it does not trigger;
- recover (at most MAX_TRIES per goal): stop the expert, open the hand, rise, put the twin's part back where it last
  rested on the table, look at it there (the twin's own `_to_look` + `_look_part`: re-measured and moved in the
  twin, or dropped from the twin when nothing is there) and start the goal again: the expert grasps it afresh.
  When the tries are used up, the twin's own replan takes over (go home, estimate again).

Hook (perception/engine_twin.py, behind RC_TWIN_GRASP_CHECK=1, default off; coord/patches/38-grasp-guard.patch):
    in the goal's action loop:  if _grasp_guard() and _grasp_guard().slipped(self, goal): break
    after it:                   if _grasp_guard() and _grasp_guard().missed(self, goal):
                                    if (yield from self._checked(_grasp_guard().recover(self, goal))): continue
Nothing here imports rc_engine (the twin's engine is reached through the planner).
"""

from __future__ import annotations

import os

import numpy as np

SLIP = float(os.environ.get("RC_TWIN_GRASP_SLIP", "0.15"))  # measured opening this far under the twin's: not held
SUSTAIN = 2  # observations in a row
MAX_TRIES = int(os.environ.get("RC_TWIN_GRASP_TRIES", "2"))  # re-grasps per goal
LAST_STEP = 1050  # judge steps (of 1200): no re-grasp after this, the twin's own handling stays


def _log(msg: str) -> None:
    print(f"[grasp-guard] {msg}", flush=True)


def enabled() -> bool:
    return os.environ.get("RC_TWIN_GRASP_CHECK", "0").strip().lower() in ("1", "true", "on", "yes")


def _state(planner) -> dict:
    return planner.__dict__.setdefault("_gg", {"rest": {}, "seen_at": -1, "count": 0, "missed": None, "tries": {},
                                               "fired": 0, "recovered_goals": []})


def slipped(planner, goal) -> bool:
    """Called before every expert action of `goal`. Remembers where the part last rested; True when the real hand
    has not had the part for SUSTAIN observations while the twin holds it (the caller stops the expert)."""
    if not enabled():
        return False
    st = _state(planner)
    env = planner.twin.env
    name = goal.part
    try:
        pos, rot = env.part_pose(name)
    except Exception:
        return False
    # Held = the twin has it lifted AND the fingers are commanded shut: while they open at a release the twin's
    # open faster than the real ones, which is not a slip.
    held = planner._held_part() == name and float(getattr(planner.expert, "grip", 1.0)) <= 0.05
    if not held and float(pos[2]) < 0.045:
        st["rest"][name] = (pos.copy(), rot.copy())  # resting on the table (or a seat): the spot to look at again
    if planner.applied == st["seen_at"]:  # no new observation since the last call
        return st["missed"] == name
    st["seen_at"] = planner.applied
    gap = float(planner.hist_g[planner.applied]) - float(planner.grip_meas) if planner.applied < len(planner.hist_g) else 0.0
    if held and gap >= SLIP:
        st["count"] += 1
    else:
        st["count"] = 0
    if st["count"] >= SUSTAIN and st["tries"].get(name, 0) < MAX_TRIES and planner.steps + planner.offset < LAST_STEP:
        st["missed"] = name
        _log(f"action {planner.steps}: {name}: the twin holds it, the hand reads {planner.grip_meas:.2f} vs the twin's "
             f"{planner.hist_g[planner.applied]:.2f} for {st['count']} observations: grasp missed or slipped")
        return True
    return False


def missed(planner, goal) -> bool:
    return enabled() and _state(planner)["missed"] == goal.part


def recover(planner, goal):
    """Open, rise, put the part back where it last rested, look at it there; the caller then starts the goal again.
    Returns True (the goal stays first in the to-do list)."""
    import data.expert as E

    from perception.engine_twin import LOOK

    st = _state(planner)
    name = goal.part
    st["missed"] = None
    st["count"] = 0
    st["tries"][name] = st["tries"].get(name, 0) + 1
    st["fired"] += 1
    ex, tw, env = planner.expert, planner.twin, planner.twin.env
    planner._diverged = 0
    # The twin's part drops from its hand here; the real hand was empty already. Until both hands are open the twin's
    # own empty-hand counter keeps rising, and the caller's _checked() would turn it into a full replan before this
    # recovery could act (G36-on: 14 detections, 0 recoveries): it is expected here, so it is held at 0.
    yield from _quiet(planner, ex.gripper(1.0, 4))
    palm, prot = ex.fk(env.target)
    if palm[2] < E.SAFE_Z - 0.01:
        yield from _quiet(planner, ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT))
    yield from _quiet(planner, planner._flush_motion())
    planner._diverged = 0
    rest = st["rest"].get(name)
    if rest is not None:
        _set_rest(planner, name, rest)
    _log(f"action {planner.steps}: {name}: try {st['tries'][name]}/{MAX_TRIES}: back at "
         f"{np.round(rest[0], 3).tolist() if rest is not None else 'where the twin dropped it'}, looking again")
    planner._absent = False
    if (yield from planner._to_look(name)):
        yield (LOOK, name)  # produce() re-measures it and moves it in the twin (or rebuilds the twin without it)
        planner._measured.add(name)  # the goal's own look would only repeat this one
    st["recovered_goals"].append(name)
    return True


def _quiet(planner, gen):
    """The actions of `gen`, with the twin's gripper-divergence counter held at 0 (the mismatch is expected while the
    hand opens after a miss); the arm-blocked check stays live."""
    while True:
        try:
            a = next(gen)
        except StopIteration as stop:
            return stop.value
        planner._diverged = 0
        yield a


def _set_rest(planner, name: str, rest) -> None:
    """Put the twin's part back at its last resting pose (position and orientation)."""
    from perception.engine_twin import _quat_of

    planner.twin.move_part(name, rest[0], _quat_of(rest[1]))
