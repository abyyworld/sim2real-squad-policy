"""Keep every outgoing joint step clear of the real UR12e's protective stops (contestants/SAFETY.md).

The engine (rc_engine/arm_limits.py) ends a repetition, unsuccessful, on the first 50 ms step where any
UR joint origin (shoulder .. wrist 3, tool0) leaves the safety box, J1 or J3 leaves its range, or the
flange (tool0 origin) moves faster than 0.6 m/s. Nothing is scaled for us, so every delta goes through
`Guard.step(q, delta)` first, with q our commanded target:
  1. J1 and J3 are clamped JOINT_MARGIN inside their ranges (the excess is dropped);
  2. the step is shortened until every joint origin stays BOX_MARGIN inside the planes (or, if the arm
     is already closer, no closer than it is); the rest is dropped;
  3. the step is scaled so the flange moves at most MAX_FLANGE_SPEED (0.5 m/s, under the 0.6 stop);
     that remainder is returned as `carry`, for the caller to send on later steps.
Pure numpy: the arm chain is copied from engine assets/ur12e/ur12e.xml, base frame (UR base_link).
"""

from __future__ import annotations

import math

import numpy as np

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
STEP_S = 0.05
MAX_FLANGE_SPEED = 0.5  # m/s; the stop is 0.6
JOINT_MARGIN = math.radians(2.0)
BOX_MARGIN = 0.02  # m
J_RANGES = {0: (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0)),  # J1
            2: (math.radians(-160.0), math.radians(-30.0))}  # J3
# (axis, bound, +1 lower / -1 upper) in base_link; no top plane
PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))

# (pos, quat wxyz, hinge) from base_link: base_link_inertia, shoulder .. wrist_3, flange, tool0
_ARM = (
    ((0, 0, 0), (0, 0, 0, 1), False),
    ((0, 0, 0.1807), (1, 0, 0, 0), True),
    ((0, 0, 0), (0.707107, 0.707107, 0, 0), True),
    ((-0.6127, 0, 0), (1, 0, 0, 0), True),
    ((-0.57155, 0, 0.17415), (1, 0, 0, 0), True),
    ((0, -0.11985, -2.45816e-11), (0.707107, 0.707107, 0, 0), True),
    ((0, 0.11655, -2.39048e-11), (0.707107, -0.707107, 0, 0), True),
    ((0, 0, 0), (0.5, -0.5, -0.5, -0.5), False),
    ((0, 0, 0), (0.5, 0.5, 0.5, 0.5), False),
)
# indices into the chain's frames of the box bodies: shoulder, upper_arm, forearm, wrist_1..3, tool0
_BOX_IDX = (1, 2, 3, 4, 5, 6, 8)


def _quat_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


_FIXED = [(np.asarray(p, float), _quat_R(q), h) for p, q, h in _ARM]


def joint_origins(q) -> np.ndarray:
    """(7, 3) base-frame origins of shoulder, upper arm, forearm, wrist 1-3 and tool0 (the flange)."""
    R, p = np.eye(3), np.zeros(3)
    pts = []
    i = 0
    for k, (pos, rq, hinge) in enumerate(_FIXED):
        p = p + R @ pos
        R = R @ rq
        if hinge:
            c, s = math.cos(q[i]), math.sin(q[i])
            R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            i += 1
        if k in _BOX_IDX:
            pts.append(p.copy())
    return np.array(pts)


def box_margin(pts: np.ndarray) -> float:
    return min(float((sign * (pts[:, axis] - bound)).min()) for axis, bound, sign in PLANES)


class Guard:
    def __init__(self) -> None:
        self.scaled = self.dropped = 0  # steps changed, for logs

    def step(self, q, delta) -> tuple[np.ndarray, np.ndarray]:
        """(safe delta, carry) for commanded target q and wanted delta; delta = safe + carry + dropped."""
        q = np.asarray(q, float)
        want = np.asarray(delta, float).copy()
        # 1. joint ranges (drop the excess)
        for j, (lo, hi) in J_RANGES.items():
            lo, hi = lo + JOINT_MARGIN, hi - JOINT_MARGIN
            if q[j] + want[j] > hi and want[j] > 0:
                want[j] = max(0.0, hi - q[j])
            elif q[j] + want[j] < lo and want[j] < 0:
                want[j] = min(0.0, lo - q[j])
        pts0 = joint_origins(q)
        # 2. safety box (drop the rest of a step that would leave it)
        floor = min(BOX_MARGIN, box_margin(pts0))
        s = 1.0
        for _ in range(8):
            if box_margin(joint_origins(q + s * want)) >= floor - 1e-9:
                break
            s *= 0.5
        else:
            s = 0.0
        if s < 1.0:
            self.dropped += 1
        want = s * want
        # 3. flange speed (carry the rest)
        safe = want
        for _ in range(3):
            v = float(np.linalg.norm(joint_origins(q + safe)[-1] - pts0[-1])) / STEP_S
            if v <= MAX_FLANGE_SPEED:
                break
            safe = safe * (MAX_FLANGE_SPEED / v) * 0.98
        if safe is not want:
            self.scaled += 1
        return safe, want - safe
