"""Reach helpers for data/expert.py (task 25): grasps the expert's top-down pick can't reach, and bolt
lay-downs that fall away from the fixture. Every function takes the Expert instance and uses its own IK,
safety checks (`limits_ok`: J1/J3 ranges and the SAFETY.md planes, with margins) and speed-limited motion
(`line` / `move_q`), so nothing here can command a pose or a speed the expert itself would not.

Near the robot base (part ~0.39 m out or closer) a top-down palm folds the elbow past the J3 limit at mid
heights, so the vertical approach has no IK solution between transit and the grasp. Leaning the approach axis
toward the base (wrist further out) by 10-30 deg keeps J3 inside its range all the way down. In order:

    1. top-down at the given heading, or at the other headings the part allows (yaw + pi, + yaw_step);
    2. the same headings with the approach tilted toward the base by 10..30 deg;
    3. a nudge: with the gripper closed, push the part straight away from the base, then go back to 1.

The expert calls `pick_reachable` in place of its own pick when `top_down_ok` is False
(eval/hidden_probe/fixes/expert.patch).
"""

from __future__ import annotations

import math
import sys
from typing import Iterator

import numpy as np

TILTS = (math.radians(10), math.radians(15), math.radians(20), math.radians(30))
PAD_DEPTH = 0.062  # palm site to the middle of the finger pads, along the approach axis (= expert.PAD_DEPTH)
STEP = 0.01  # m between the IK checks along a straight segment
NUDGE_R = 0.47  # m from the base: where a nudged part ends up
SEATS = ("tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36")


def _x(exp):
    """The expert's own module (data.expert in the judged image, expert in scripts): its constants and helpers."""
    return sys.modules[type(exp).__module__]


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def tilted(exp, yaw: float, tilt: float, xy: np.ndarray) -> np.ndarray:
    """Top-down palm at `yaw`, its approach axis leaned toward the robot base by `tilt` (the wrist moves out)."""
    rot = _x(exp)._top_down(yaw)
    if tilt == 0.0:
        return rot
    out = np.array([xy[0], xy[1], 0.0])
    out /= max(1e-9, float(np.linalg.norm(out)))
    return _axis_angle(np.cross([0.0, 0.0, 1.0], out), tilt) @ rot


def segment_q(exp, a: np.ndarray, b: np.ndarray, rot: np.ndarray, q0: np.ndarray) -> np.ndarray | None:
    """IK along the straight segment a -> b in STEP steps, each seeded by the last (what `line` does).
    Returns the configuration at b, or None if any waypoint has no safe solution."""
    n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / STEP)))
    q = q0
    for k in range(n + 1):
        q = exp.ik(a + (b - a) * (k / n), rot, q)
        if q is None:
            return None
    return q


def _high_z(exp, xy: np.ndarray, rot: np.ndarray, above_z: float) -> tuple[float, np.ndarray] | None:
    for z in (exp.p.transit_z, 0.31, 0.28, 0.25, 0.22, 0.19):
        if z < above_z:
            break
        for seed in exp._seeds():
            q = exp.ik(np.array([xy[0], xy[1], z]), rot, seed)
            if q is not None:
                return z, q
    return None


def plan_grasp(exp, pad: np.ndarray, rot: np.ndarray) -> dict | None:
    """A grasp with the pad centre at `pad` and palm rotation `rot`: transit pose straight above the hover pose,
    hover `approach_dz` back along the approach axis, the grasp. None unless every waypoint of the vertical drop
    and of the approach has a safe IK solution and the hand clears the fixture at hover and grasp (the table is
    left to the approach's contact stop, as in the expert's own pick)."""
    a = rot[:, 2]
    palm = pad - a * PAD_DEPTH
    hover = palm - a * exp.p.approach_dz
    hz = _high_z(exp, hover, rot, float(hover[2]))
    if hz is None:
        return None
    high = np.array([hover[0], hover[1], hz[0]])
    q_hover = segment_q(exp, high, hover, rot, hz[1])
    if q_hover is None:
        return None
    q_grasp = segment_q(exp, hover, palm, rot, q_hover)
    if q_grasp is None or not exp.fixture_clear(q_grasp) or not exp.fixture_clear(q_hover):
        return None
    return {"rot": rot, "palm": palm, "hover": hover, "high": high, "q_high": hz[1], "q_grasp": q_grasp}


def top_down_ok(exp, point: np.ndarray, palm_z: float, rot: np.ndarray) -> bool:
    """Whether the expert's own top-down pick is solvable: IK at every 1 cm of the drop from transit height
    straight down to `palm_z` with `rot` (the same checks `line` makes, nothing stricter)."""
    low = np.array([point[0], point[1], palm_z])
    hz = _high_z(exp, low, rot, palm_z)
    return hz is not None and segment_q(exp, np.array([point[0], point[1], hz[0]]), low, rot, hz[1]) is not None


def find_grasp(exp, point: np.ndarray, yaw: float, palm_z: float, yaw_step: float | None = None) -> dict | None:
    """The first reachable grasp: top-down at the allowed headings, then tilted toward the base."""
    yaws = [yaw, yaw + math.pi]
    if yaw_step:
        yaws += [yaw + k * s for k in range(1, int(round(math.pi / yaw_step)) + 1) for s in (yaw_step, -yaw_step)]
    for tilt in (0.0, *TILTS):
        # A tilted hand's lower pad edge sits lower: raise the pad centre by the finger half-width's drop.
        pad = np.array([point[0], point[1], palm_z - PAD_DEPTH + 0.02 * math.sin(tilt)])
        for y in yaws:
            plan = plan_grasp(exp, pad, tilted(exp, exp._yaw_near(y), tilt, point))
            if plan is not None:
                plan["tilt"] = tilt
                return plan
    return None


def pick_planned(exp, plan: dict, name: str | None, width: float, thin: bool, contact_stop: bool) -> Iterator[dict]:
    """Run a `find_grasp` plan: open, rise, transit, straight down to hover, approach, close, back out, up."""
    X = _x(exp)
    rot = plan["rot"]
    exp.mark(f"reach pick tilt {math.degrees(plan['tilt']):.0f} at {np.round(plan['palm'], 3).tolist()}")
    yield from exp.gripper(X.OPEN if thin else exp.open_for(width), 4)
    yield from exp.rise()
    yield from exp.move_q(plan["q_high"])
    yield from exp.line(plan["hover"], rot, exp.p.retreat_speed)
    yield from exp.approach(plan["palm"], rot, contact_stop=contact_stop)
    exp._record_grasp(name, plan["palm"], rot)
    yield from exp.gripper(X.CLOSED)
    yield from exp.line(plan["hover"], rot, exp.p.near_speed)
    yield from exp.line(plan["high"], rot, exp.p.lift_speed)


def nudge_away(exp, name: str, radius: float) -> Iterator[dict]:
    """Push a part lying too close to the base straight outward to NUDGE_R, with the gripper closed and the
    pads low behind it (base side). Returns False, having moved nothing, when the push can't be planned."""
    X = _x(exp)
    pos = exp.scene.part_pose(name)[0]
    r = float(np.hypot(pos[0], pos[1]))
    out = np.array([pos[0], pos[1], 0.0]) / max(r, 1e-9)
    z = 0.012
    start = np.array([pos[0], pos[1], z]) - out * (radius + 0.025)
    end = start + out * max(0.0, NUDGE_R - r + 0.01)
    yaw = math.atan2(out[1], out[0]) + math.pi / 2  # closed pads face the part broadside
    for tilt in (*TILTS, math.radians(40)):
        rot = tilted(exp, exp._yaw_near(yaw), tilt, pos)
        plan = plan_grasp(exp, start, rot)
        if plan is None or segment_q(exp, plan["palm"], plan["palm"] + (end - start), rot, plan["q_grasp"]) is None:
            continue
        exp.mark(f"reach nudge {name} out {NUDGE_R - r:.3f} m, tilt {math.degrees(tilt):.0f}")
        yield from exp.gripper(X.CLOSED, 4)
        yield from exp.rise()
        yield from exp.move_q(plan["q_high"])
        yield from exp.line(plan["hover"], rot, exp.p.retreat_speed)
        yield from exp.approach(plan["palm"], rot, contact_stop=True)
        yield from exp.line(plan["palm"] + (end - start), rot, exp.p.near_speed)
        yield from exp.line(plan["palm"] + (end - start) - rot[:, 2] * exp.p.approach_dz, rot, exp.p.retreat_speed)
        yield from exp.rest(name)
        return True
    return False


def pick_reachable(exp, point: np.ndarray, yaw: float, width: float, palm_z: float, name: str | None = None,
                   yaw_step: float | None = None, contact_stop: bool = True, regrasp=None) -> Iterator[dict]:
    """The expert's pick, made to reach: a top-down or tilted grasp from `find_grasp`; failing that, nudge the
    part outward and re-plan through `regrasp()` (a callable returning (point, yaw, palm_z) for the moved part).
    Returns True when it picked; False, having moved nothing, when it found neither (the caller's own pick runs)."""
    thin = float(point[2]) <= 0.006
    plan = find_grasp(exp, point, yaw, palm_z, yaw_step)
    if plan is None:
        if name is None or regrasp is None:
            return False
        spec = exp.scene.part_spec(name)
        radius = 0.5 * float(getattr(spec, "across_flats", 0.03) or 0.03)
        if not (yield from nudge_away(exp, name, radius)):
            return False
        point, yaw, palm_z = regrasp()
        plan = find_grasp(exp, point, yaw, palm_z, yaw_step)
        if plan is None:
            raise RuntimeError(f"reach: no grasp for {name} at {np.round(point, 3).tolist()} after the nudge")
    yield from pick_planned(exp, plan, name, width, thin, contact_stop)
    return True


def fixture_xy(exp) -> np.ndarray | None:
    pts = []
    for s in SEATS:
        try:
            pts.append(np.asarray(exp.scene.seat(s).xy, dtype=float)[:2])
        except Exception:  # noqa: BLE001 - a scene without that seat
            continue
    return np.mean(pts, axis=0) if pts else None


def falls_away(exp, spot: np.ndarray, ups: list[np.ndarray], min_cos: float = 0.3) -> list[bool]:
    """For a bolt released tilted at `spot` with its top end toward each `ups[i]` (it falls that way), whether
    it falls away from the fixture (cos of the angle to spot - fixture >= min_cos). All True if no fixture."""
    fx = fixture_xy(exp)
    if fx is None:
        return [True] * len(ups)
    away = np.asarray(spot[:2], dtype=float) - fx
    away /= max(1e-9, float(np.linalg.norm(away)))
    out = []
    for u in ups:
        h = np.asarray(u[:2], dtype=float)
        n = float(np.linalg.norm(h))
        out.append(n > 1e-6 and float(h @ away) / n >= min_cos)
    return out
