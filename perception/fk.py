"""Forward kinematics of the judged UR12e + bracket + 2F-140, pure numpy (no MuJoCo), engine WORLD frame.

World frame: table top at z = 0, UR base_link at (0, 0, BASE_Z) with BASE_Z = 0.187 (cell.json
table_z_in_base = -0.187). Proprio `ee_pos` is in base_link, so world = ee_pos + (0, 0, BASE_Z).

Every number below is copied from the organisers' engine (rc_engine/assets/ur12e/ur12e.xml,
assets/robotiq_2f140/2f140.xml, rc_engine/embodiment.py) and must change if they change.
Body frames follow MuJoCo: a child body's frame is parent * T(pos) * R(quat) * joint, and a hinge
joint with anchor p rotates about its axis through p.

- `wrist_camera(joint_pos)`: the wrist camera as a perception.geometry.Camera (pos, camera-to-world R,
  fovy 61.1, 640x360), exact: the bracket is fixed and the arm joints are measured.
- `robot_keypoints(joint_pos, gripper=1.0)`: body origins with the names labels.json uses in
  robot_keypoints3d. The pads need the gripper opening (proprio `gripper`, 0 closed .. 1 open) and come
  from a table measured in the engine at rest (see _PAD_G), so they hold while the fingers are still;
  the arm keypoints and the wrist camera are exact.

Verified (perception/test_fk.py): 183 labelled renders (start, goal, look and roll poses) at 7e-13 mm
and 4e-6 deg, and 200 random poses against MuJoCo's own kinematics of the engine's robot model. Pads against the
live engine: <= 0.02 mm with the fingers at rest, 0.4 mm worst while they move.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import WRIST_FOVY, Camera

BASE_Z = 0.187
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)  # engine embodiment.py
# The arm pose of every goal render (engine tasks/tabletop.py GOAL_ARM_Q): the goal wrist view is always from
# goal_wrist_camera(); the side cameras are the same between the start and goal views.
GOAL_Q = HOME_Q  # engine pack a4979fc (Sat 14:52): GOAL_ARM_Q = HOME_Q; it was (-0.5729, -1.8367, 1.9775, ...)

# (name, pos, quat wxyz) per arm body; every arm joint is a hinge about the body's own z at its origin.
_ARM = (
    ("base_link_inertia", (0, 0, 0), (0, 0, 0, 1), False),
    ("shoulder_link", (0, 0, 0.1807), (1, 0, 0, 0), True),
    ("upper_arm_link", (0, 0, 0), (0.707107, 0.707107, 0, 0), True),
    ("forearm_link", (-0.6127, 0, 0), (1, 0, 0, 0), True),
    ("wrist_1_link", (-0.57155, 0, 0.17415), (1, 0, 0, 0), True),
    ("wrist_2_link", (0, -0.11985, -2.45816e-11), (0.707107, 0.707107, 0, 0), True),
    ("wrist_3_link", (0, 0.11655, -2.39048e-11), (0.707107, -0.707107, 0, 0), True),
    ("flange", (0, 0, 0), (0.5, -0.5, -0.5, -0.5), False),
    ("tool0", (0, 0, 0), (0.5, 0.5, 0.5, 0.5), False),
)

# tool0 -> tool_mount: the bracket's dowel pin clocks the whole tool assembly (bracket, wrist camera, 2F-140)
# by Rz(7 pi / 8) about tool0 +z (engine embodiment.py TOOL_MOUNT, pack a4979fc). Everything below is in it.
TOOL_MOUNT_YAW = 7 * math.pi / 8
_TOOL_MOUNT = ((0, 0, 0), (math.cos(TOOL_MOUNT_YAW / 2), 0, 0, math.sin(TOOL_MOUNT_YAW / 2)))
# tool_mount -> gripper: bracket spacer, then the 2F-140's base_mount and base bodies.
GRIPPER_SPACER_M = 0.0244
_BASE_MOUNT = ((0, 0, GRIPPER_SPACER_M + 0.007), (1, 0, 0, 0))
_BASE = ((0, 0, 0.0038), (1, 0, 0, -1))
GRIPPERFRAME = ((0.0, 0.0, 0.100), (0.7071, 0.0, 0.0, -0.7071))  # site on base_mount

# Wrist camera in tool_mount (embodiment.py WRIST_CAMERA_POS / XYAXES).
WRIST_CAMERA_POS = (0.0140, 0.1103, 0.0649)
WRIST_CAMERA_XYAXES = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)

# 2F-140 pads: their origins in the gripper's `base` body (they stay in its x = 0 plane) against the proprio
# gripper opening, at rest in the engine (gripper commanded and settled 2 s, opening and closing, which
# agree to 0.0004 mm). Measured, because the engine's four-bar equality constraints are soft and the
# spring link pulls on them, so the rigid closed form is off by up to 2.7 mm.
_PAD_G = np.array([0.0731, 0.1004, 0.1232, 0.1719, 0.1969, 0.2469, 0.2969, 0.3219, 0.3719, 0.3969, 0.4469, 0.4719, 0.5219, 0.5719, 0.5969, 0.6469, 0.6719, 0.7218, 0.7468, 0.7968, 0.8468, 0.8718, 0.9218, 0.9468, 0.9968])
# columns: left y, left z, right y, right z (m)
_PAD_YZ = np.array([[-0.002716, 0.167989, 0.003685, 0.168065], [-0.002814, 0.167991, 0.003779, 0.168066], [-0.002852, 0.167992, 0.003818, 0.168066], [-0.006361, 0.167922, 0.007315, 0.167965], [-0.008354, 0.167826, 0.0093, 0.167851], [-0.012324, 0.167516, 0.013257, 0.167507], [-0.016271, 0.167048, 0.017189, 0.167006], [-0.018234, 0.166756, 0.019144, 0.166697], [-0.022134, 0.166055, 0.023028, 0.165965], [-0.024069, 0.165648, 0.024956, 0.165542], [-0.027909, 0.164719, 0.02878, 0.164583], [-0.029811, 0.164199, 0.030688, 0.164043], [-0.033636, 0.163027, 0.034501, 0.162839], [-0.037421, 0.161699, 0.038271, 0.16148], [-0.039295, 0.160977, 0.040135, 0.160743], [-0.042997, 0.159421, 0.04382, 0.159158], [-0.044824, 0.158588, 0.045637, 0.15831], [-0.048426, 0.156811, 0.049219, 0.156506], [-0.050199, 0.155868, 0.050982, 0.15555], [-0.053687, 0.153877, 0.054449, 0.153532], [-0.057091, 0.151747, 0.057831, 0.151377], [-0.05876, 0.150631, 0.059489, 0.150249], [-0.062029, 0.148299, 0.062734, 0.147893], [-0.063628, 0.147084, 0.064321, 0.146667], [-0.06675, 0.144559, 0.067418, 0.14412]])

def quat_to_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _rot(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _T(pos, R) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, pos
    return T


def _body(pos, quat, axis: int | None = None, q: float = 0.0, anchor=None) -> np.ndarray:
    """Parent-to-child transform of a MuJoCo body with an optional hinge (about `axis`, through `anchor`)."""
    T = _T(np.asarray(pos, float), quat_to_R(quat))
    if axis is not None:
        J = _T(np.zeros(3), _rot(axis, q))
        if anchor is not None:
            J = _T(anchor, np.eye(3)) @ J @ _T(-np.asarray(anchor, float), np.eye(3))
        T = T @ J
    return T


def arm_frames(joint_pos) -> dict[str, np.ndarray]:
    """World 4x4 pose of base_link, every arm body and tool0."""
    q = np.asarray(joint_pos, float)[:6]
    T = _T(np.array([0.0, 0.0, BASE_Z]), np.eye(3))
    out = {"base_link": T}
    i = 0
    for name, pos, quat, hinge in _ARM:
        if hinge:
            T = T @ _body(pos, quat, 2, q[i])
            i += 1
        else:
            T = T @ _body(pos, quat)
        out[name] = T
    return out


def tool_mount(joint_pos) -> np.ndarray:
    """World pose of the tool_mount frame (tool0 turned by TOOL_MOUNT_YAW), where the bracket, camera and gripper sit."""
    return tool0(joint_pos) @ _body(*_TOOL_MOUNT)


def tool0(joint_pos) -> np.ndarray:
    return arm_frames(joint_pos)["tool0"]


def gripperframe(joint_pos) -> np.ndarray:
    """World pose of the gripperframe TCP site (proprio ee_pos / ee_quat, but in the world frame)."""
    return tool_mount(joint_pos) @ _body(*_BASE_MOUNT) @ _body(*GRIPPERFRAME)


def wrist_camera_pose(joint_pos) -> tuple[np.ndarray, np.ndarray]:
    """(world position, camera-to-world R) of the wrist camera; it looks along its -z."""
    x = np.asarray(WRIST_CAMERA_XYAXES[:3], float)
    y = np.asarray(WRIST_CAMERA_XYAXES[3:], float)
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    Rc = np.stack([x, y, np.cross(x, y)], axis=1)
    T = tool_mount(joint_pos) @ _T(np.asarray(WRIST_CAMERA_POS, float), Rc)
    return T[:3, 3].copy(), T[:3, :3].copy()


def wrist_camera(joint_pos) -> Camera:
    pos, R = wrist_camera_pose(joint_pos)
    return Camera(pos, R, WRIST_FOVY, 640, 360)


def goal_wrist_camera() -> Camera:
    """The wrist camera of the goal views (obs["goal"]["wrist"]): the arm at GOAL_Q in every episode."""
    return wrist_camera(GOAL_Q)


# ------------------------------------------------------------------------------------- gripper
def pad_frames(joint_pos, gripper: float = 1.0) -> dict[str, np.ndarray]:
    """World positions (as 4x4 with the `base` body's rotation) of gripper/left_pad and gripper/right_pad
    for a proprio gripper opening (0 closed .. 1 open), from the measured table above."""
    base = tool_mount(joint_pos) @ _body(*_BASE_MOUNT) @ _body(*_BASE)
    g = float(np.clip(gripper, _PAD_G[0], _PAD_G[-1]))
    yz = [float(np.interp(g, _PAD_G, _PAD_YZ[:, i])) for i in range(4)]
    out = {}
    for name, (y, z) in (("gripper/left_pad", yz[0:2]), ("gripper/right_pad", yz[2:4])):
        T = base.copy()
        T[:3, 3] = base[:3, :3] @ np.array([0.0, y, z]) + base[:3, 3]
        out[name] = T
    return out


ROBOT_KEYPOINTS = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
                   "wrist_3_link", "tool0", "gripper/left_pad", "gripper/right_pad", "gripperframe")


def robot_keypoints(joint_pos, gripper: float | None = 1.0) -> dict[str, np.ndarray]:
    """name -> world xyz, the keys of labels.json robot_keypoints3d (plus base_link).

    gripper=None leaves out the pads (use it when the opening is unknown)."""
    frames = arm_frames(joint_pos)
    kp = {n: frames[n][:3, 3].copy() for n in ("base_link", *ROBOT_KEYPOINTS[:7])}
    kp["gripperframe"] = gripperframe(joint_pos)[:3, 3].copy()
    if gripper is not None:
        kp.update({n: T[:3, 3].copy() for n, T in pad_frames(joint_pos, gripper).items()})
    return kp
