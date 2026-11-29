"""Classical (no training) detector: the same per-view detections as the keypoint network
[(channel, u, v, score)], from colour and the known geometry, so estimator.scene_from_detections runs unchanged.

    from perception.classical import detect
    dets, gdets = detect(images, goal_images, joint_pos)   # images: view -> HxWx3 RGB float [0, 1]

Why it works without training: the wrist camera's pose is exact (FK of joint_pos, fixed bracket), the fixture
is a known cyan solid standing on the table, and a resting part's centre can only be at a few known heights.
1. Fixture: cyan mask in the wrist view; (x, y, yaw) of the fixture model (block + tray boxes) whose projected
   silhouette best matches the mask (grid over yaw, then Nelder-Mead on a soft overlap). Its 15 keypoints are
   then projected through the same camera, so fixture_from_wrist recovers exactly the fitted pose.
2. Parts: bright, unsaturated blobs on the table (not cyan, not the gripper) in the wrist and right views, fused
   by ray-to-ray distance. Kit id = evidence added up: a size model per view (table-plane length, width, hole;
   perception/classical_model.py), how high the part stands in the left (low side) view, optionally a learned
   detector's boxes (kind strongly, size weakly), and the goal evidence: the start parts that MOVED between the
   start and the goal views are the goal parts; a bore that got filled names its bolt's size, a pocket its nut's;
   the other moved parts are of the kinds the instruction names. Parts that stayed put are clutter or decoys
   (a handicap for goal-kit classes; never a goal-kit class when the blob fits no class). Bolts also get head,
   tip and pose (lying / leaning / standing), big nuts flat / on edge with their hole axis (refine_scene).
3. Goal views (perception/classical_goals.py): every occupied bore / pocket in the goal wrist + calibrated right
   views (bolt, nut, washer over a hole, bolt through a washer), tray parts (the start parts that moved),
   standing pose and washer-on-bolt from the instruction, in the instruction's order. The targets go into the
   SceneEstimate directly (refine_scene): [{kit_id, seat, on, pose, conf, order}].
"""

from __future__ import annotations

import collections
import math

import numpy as np

from .fk import GOAL_Q, wrist_camera
from .geometry import Camera, ray_plane
from .scene import FIXTURE_LOCAL, PART_CENTRE_Z, SEATS
from .schema import INDEX

# Fixture solid (engine assets/fixture/fixture_v3.json, metres, fixture frame): block and tray boxes.
BLOCK_BOX = ((-0.026, 0.125), (-0.115, 0.115), (0.0, 0.115))
TRAY_BOX = ((-0.125, -0.026), (-0.115, 0.115), (0.0, 0.022))
FIXTURE_NOMINAL = (0.594, 0.009, math.radians(-90.0))
FIT_BIAS = (-0.0010, 0.0010)  # see fit_fixture_wrist

# The open gripper in the wrist image (identical in every start and goal render: the camera rides on the
# gripper), from the engine's segmentation; masked out of everything.
GRIPPER_POLYS = [
    [[256, 356], [256, 359], [341, 359], [337, 349], [330, 342], [319, 336], [301, 332], [286, 333], [270, 339],
     [259, 349]],
    [[434, 214], [430, 245], [473, 319], [487, 319], [490, 310], [494, 314], [476, 359], [520, 359], [526, 334],
     [528, 332], [539, 334], [541, 336], [546, 359], [613, 359], [590, 305], [584, 298], [576, 293], [566, 290],
     [559, 290], [556, 292], [554, 296], [536, 292], [529, 285], [515, 280], [491, 252], [483, 247], [475, 247],
     [448, 213]],
    [[244, 213], [232, 213], [213, 249], [202, 249], [199, 251], [186, 269], [173, 269], [163, 275], [161, 279],
     [164, 292], [148, 297], [147, 294], [143, 291], [134, 291], [123, 296], [117, 302], [107, 359], [158, 359],
     [158, 337], [171, 333], [175, 335], [186, 359], [242, 359], [216, 321], [220, 320], [247, 247], [247, 234]],
]


def _u8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    return img if img.dtype == np.uint8 else np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def gripper_mask(shape=(360, 640), dilate: int = 4) -> np.ndarray:
    import cv2

    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(p, np.int32) for p in GRIPPER_POLYS], 1)
    if dilate:
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return m.astype(bool)


def cyan_mask(rgb: np.ndarray) -> np.ndarray:
    """The fixture's cyan: hue 80..108 (OpenCV 0..180), clearly saturated, not dark."""
    import cv2

    hsv = cv2.cvtColor(_u8(rgb), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 78) & (h <= 108) & (s >= 70) & (v >= 50)


# ------------------------------------------------------------------ fixture


def _box_corners(box) -> np.ndarray:
    (x0, x1), (y0, y1), (z0, z1) = box
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])


_CORNERS = [_box_corners(BLOCK_BOX), _box_corners(TRAY_BOX)]


def _to_world(local: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * local[:, 0] - s * local[:, 1], y + s * local[:, 0] + c * local[:, 1], local[:, 2]], 1)


def render_fixture(cam: Camera, pose, shape, origin=(0, 0)) -> np.ndarray:
    """Anti-aliased silhouette (float 0..1) of the fixture at pose (x, y, yaw), in an image crop at origin."""
    import cv2

    out = np.zeros(shape, np.uint8)
    for corners in _CORNERS:
        pc = cam.to_cam(_to_world(corners, *pose))
        if np.any(-pc[:, 2] < 0.02):
            continue
        uv, _ = cam.project(_to_world(corners, *pose))
        uv = uv - np.asarray(origin, float)
        hull = cv2.convexHull(np.round(uv * 8).astype(np.int32))
        cv2.fillPoly(out, [hull], 255, lineType=cv2.LINE_AA, shift=3)
    return out.astype(np.float32) / 255.0


def fit_fixture_wrist(rgb: np.ndarray, cam: Camera, init=FIXTURE_NOMINAL, exclude: np.ndarray | None = None,
                      min_pixels: int = 1500) -> dict | None:
    """Fixture (x, y, yaw) whose silhouette through `cam` best matches the cyan mask. None if too little cyan."""
    import cv2
    from scipy.optimize import minimize

    mask = cyan_mask(rgb)
    if exclude is not None:
        mask &= ~exclude
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    # The fixture: the largest cyan region plus any sizeable piece (the gripper can split it).
    big = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(200, 0.05 * stats[big, cv2.CC_STAT_AREA])]
    mask = np.isin(lab, keep)
    if mask.sum() < min_pixels:
        return None
    ys, xs = np.nonzero(mask)
    pad = 60
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(mask.shape[1], xs.max() + pad), min(mask.shape[0], ys.max() + pad)
    target = cv2.GaussianBlur(mask[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.5)
    weight = np.ones_like(target) if exclude is None else (~exclude[y0:y1, x0:x1]).astype(np.float32)
    shape, origin = target.shape, (x0, y0)

    def cost(p):
        r = cv2.GaussianBlur(render_fixture(cam, p, shape, origin), (0, 0), 1.5)
        return float(np.sum(np.abs(r - target) * weight))

    # Start: put the fixture's middle (at half its height) under the mask's centroid, try every yaw.
    centre = ray_plane(cam, np.array([xs.mean(), ys.mean()]), 0.05)
    best = None
    for yaw in np.radians(np.arange(-180, 180, 10)) + init[2]:
        p = np.array([centre[0], centre[1], yaw])
        for _ in range(2):  # move so the rendered silhouette's centroid matches the mask's
            r = render_fixture(cam, p, shape, origin)
            if r.sum() < 10:
                break
            ry, rx = np.nonzero(r > 0.5)
            a = ray_plane(cam, np.array([rx.mean() + x0, ry.mean() + y0]), 0.05)
            p[:2] += centre[:2] - a[:2]
        cst = cost(p)
        if best is None or cst < best[0]:
            best = (cst, p.copy())
    sol = minimize(cost, best[1], method="Nelder-Mead",
                   options={"initial_simplex": best[1] + np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.05]]),
                            "xatol": 1e-4, "fatol": 0.5, "maxiter": 400})
    x, y, yaw = sol.x
    # Silhouette-fit bias, fixture frame (chamfers / lettering the box model lacks): -1.0, +1.0 mm, from
    # 150 new-engine training renders (seeds 800-829), std 0.7 / 1.0 mm.
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = x - (c * FIT_BIAS[0] - s * FIT_BIAS[1]), y - (s * FIT_BIAS[0] + c * FIT_BIAS[1])
    return {"pos": [float(x), float(y), 0.0], "yaw": float((yaw + math.pi) % (2 * math.pi) - math.pi),
            "cost": float(sol.fun), "pixels": int(mask.sum())}


def fixture_detections(fx: dict, cam: Camera) -> list[tuple]:
    """The fitted fixture's 15 keypoints projected through `cam` (score 1)."""
    names = list(FIXTURE_LOCAL)
    w = _to_world(np.array([FIXTURE_LOCAL[n] for n in names]), fx["pos"][0], fx["pos"][1], fx["yaw"])
    uv, _ = cam.project(w)
    return [(INDEX[("fixture", n)], float(u), float(v), 1.0) for n, (u, v) in zip(names, uv)]


def _rotvec(r) -> np.ndarray:
    import cv2

    return cv2.Rodrigues(np.asarray(r, np.float64).reshape(3, 1))[0]


def calibrate_side(rgb: np.ndarray, prior: Camera, fx: dict, min_pixels: int = 800) -> tuple[Camera, float] | None:
    """A side camera's pose from its view of the fixture, whose pose the wrist camera gave: the camera
    (3 position + 3 rotation offsets from `prior`) whose rendered fixture silhouette best matches the cyan
    mask. Returns (camera, cost per mask pixel) or None when the fixture isn't clearly in view."""
    import cv2
    from scipy.optimize import minimize

    pose = (fx["pos"][0], fx["pos"][1], fx["yaw"])
    h, w = rgb.shape[:2]
    prior_sil = render_fixture(prior, pose, (h, w)) > 0.5
    if prior_sil.sum() < 100:
        return None
    near = cv2.dilate(prior_sil.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(bool)
    mask = cv2.morphologyEx((cyan_mask(rgb) & near).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    big = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(150, 0.05 * stats[big, cv2.CC_STAT_AREA])]
    mask = np.isin(lab, keep)
    if mask.sum() < min_pixels:
        return None
    ys, xs = np.nonzero(mask | prior_sil)
    pad = 50
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(w, xs.max() + pad), min(h, ys.max() + pad)
    target = cv2.GaussianBlur(mask[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.5)
    shape, origin = target.shape, (x0, y0)

    def cam_of(p):
        return Camera(prior.pos + p[:3], _rotvec(p[3:]) @ prior.R, prior.fovy, prior.width, prior.height)

    def cost(p):
        r = cv2.GaussianBlur(render_fixture(cam_of(p), pose, shape, origin), (0, 0), 1.5)
        return float(np.sum(np.abs(r - target)))

    step = np.diag([0.01, 0.01, 0.01, 0.015, 0.015, 0.015])
    best = None
    for start in (np.zeros(6),):
        x = start
        for _ in range(3):  # restarts shake Nelder-Mead out of flat spots
            sol = minimize(cost, x, method="Nelder-Mead",
                           options={"initial_simplex": np.vstack([x, x + step]), "xatol": 1e-5, "fatol": 0.2,
                                    "maxiter": 1500})
            x = sol.x
        if best is None or sol.fun < best[0]:
            best = (sol.fun, x)
    return cam_of(best[1]), best[0] / max(1.0, float(mask.sum()))


# ------------------------------------------------------------------ parts

# cell.json table: centre (0.621, 0.0361), yaw 90 deg, size 2.5473 x 1.0639 -> world x and y ranges.
TABLE_X = (0.621 - 1.0639 / 2, 0.621 + 1.0639 / 2)
TABLE_Y = (0.0361 - 2.5473 / 2, 0.0361 + 2.5473 / 2)


def rays_to_plane(cam: Camera, u: np.ndarray, v: np.ndarray, z: float) -> np.ndarray:
    """Vectorised ray_plane: pixels (N,) -> world points (N, 3) on the plane at height z."""
    d = np.stack([(u - cam.width / 2) / cam.f, -(v - cam.height / 2) / cam.f, -np.ones_like(u)], 1) @ cam.R.T
    t = (z - cam.pos[2]) / d[:, 2]
    return cam.pos + t[:, None] * d


_GRID: dict = {}


def table_mask(cam: Camera, shape=(360, 640), margin: float = 0.01) -> np.ndarray:
    """Pixels whose ray meets the table top (z = 0) inside the table, looking down."""
    h, w = shape
    vv, uu = np.mgrid[0:h, 0:w]
    d = np.stack([(uu - w / 2) / cam.f, -(vv - h / 2) / cam.f, -np.ones_like(uu, float)], -1) @ cam.R.T
    t = -cam.pos[2] / np.where(d[..., 2] < -1e-6, d[..., 2], -1e-6)
    x, y = cam.pos[0] + t * d[..., 0], cam.pos[1] + t * d[..., 1]
    return ((d[..., 2] < -1e-3) & (x > TABLE_X[0] + margin) & (x < TABLE_X[1] - margin)
            & (y > TABLE_Y[0] + margin) & (y < TABLE_Y[1] - margin))


def robot_mask(cam: Camera, joint_pos, shape=(360, 640), radius: float = 0.085) -> np.ndarray:
    """The arm in a side view: thick segments between its joint origins (FK, exact), pedestal included."""
    import cv2

    from .fk import robot_keypoints

    kp = robot_keypoints(joint_pos)
    chain = ["shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
             "gripperframe"]
    pts = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.187])] + [np.asarray(kp[k], float) for k in chain if k in kp]
    pts += [np.asarray(kp[k], float) for k in ("left_pad", "right_pad", "gripper/left_pad", "gripper/right_pad") if k in kp]
    m = np.zeros(shape, np.uint8)
    for a, b in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, 8):
            p = a + t * (b - a)
            uv, _ = cam.project(p[None])
            depth = -cam.to_cam(p[None])[0, 2]
            if depth > 0.05:
                cv2.circle(m, (int(round(uv[0, 0])), int(round(uv[0, 1]))), int(radius * cam.f / depth), 1, -1)
    return m.astype(bool)


def part_mask(rgb: np.ndarray, cam: Camera, exclude: np.ndarray | None = None, thresh: float = 25.0,
              smax: float = 70.0, use_cyan: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Part pixels: unsaturated pixels brighter than the local table (median of a 41 px window) by
    `thresh` (parts are light grey PLA, the table dark). On the table, not cyan (dilated: the fixture's bright edges), not the gripper.
    Returns (mask, contrast, saturation, blocked) where blocked = what may hide a part (gripper, fixture, border)."""
    import cv2

    hsv = cv2.cvtColor(_u8(rgb), cv2.COLOR_RGB2HSV)
    v = hsv[..., 2].astype(np.float32)
    sat = hsv[..., 1].astype(np.float32)
    h, w = v.shape
    bg = cv2.resize(cv2.medianBlur(cv2.resize(hsv[..., 2], (w // 2, h // 2)), 21), (w, h)).astype(np.float32)
    dv = v - bg
    cy = cv2.dilate(cyan_mask(rgb).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    blocked = ~table_mask(cam, (h, w))
    if use_cyan:
        blocked |= cy
    if exclude is not None:
        blocked |= exclude
    m = (dv > thresh) & (sat < smax) & ~blocked
    return m, dv, sat, blocked


def blobs(mask: np.ndarray, contrast: np.ndarray, sat: np.ndarray, blocked: np.ndarray | None = None,
          min_area: int = 12) -> list[dict]:
    """Connected part blobs (pieces within 2 px joined), each as a filled boolean mask's pixel coords (v, u)."""
    import cv2

    joined = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(joined)
    near_block = None if blocked is None else cv2.dilate(blocked.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out = []
    for i in range(1, n):
        comp = (lab == i) & mask
        if comp.sum() < min_area:
            continue
        ys, xs = np.nonzero(comp)
        y0, x0 = ys.min(), xs.min()
        crop = np.zeros((ys.max() - y0 + 3, xs.max() - x0 + 3), np.uint8)
        crop[ys - y0 + 1, xs - x0 + 1] = 1
        crop = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(crop)
        cv2.drawContours(filled, cs, -1, 1, -1)
        perim = float(sum(cv2.arcLength(c, True) for c in cs))
        fy, fx = np.nonzero(filled)
        fy, fx = fy + y0 - 1, fx + x0 - 1
        inside = (fy >= 0) & (fy < mask.shape[0]) & (fx >= 0) & (fx < mask.shape[1])
        fy, fx = fy[inside], fx[inside]
        c = contrast[ys, xs]
        out.append({"pix": np.stack([fy, fx], 1), "area": int(comp.sum()), "filled": max(int(len(fy)), 1), "dv": float(c.mean()), "dv_max": float(np.percentile(c, 90)),
                    "bright": float(np.mean(c > 60)), "perim": perim, "tex": float(np.std(c) / max(1.0, c.mean())),
                    "sat": float(sat[ys, xs].mean()),
                    "edge": bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= mask.shape[1] - 2
                                 or ys.max() >= mask.shape[0] - 2),
                    "touch": bool(near_block is not None and near_block[ys, xs].any())
                    or bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= mask.shape[1] - 2 or ys.max() >= mask.shape[0] - 2)})
    return out


def blob_features(b: dict, cam: Camera) -> dict:
    """Blob size on the table plane (mm): length and width along its principal axes, the hole fraction,
    and in the image: centroid and the two ends of the major axis (bolt head / tip candidates)."""
    pix = b["pix"].astype(float)
    u, v = pix[:, 1] + 0.5, pix[:, 0] + 0.5
    w = rays_to_plane(cam, u, v, 0.0)[:, :2]
    c = w.mean(0)
    uc, vc = float(u.mean()), float(v.mean())
    ends = rays_to_plane(cam, np.array([uc, uc + 1.0]), np.array([vc, vc]), 0.0)
    px = float(np.linalg.norm(ends[1, :2] - ends[0, :2]))  # one pixel on the table here: added to the extents
    ev, evec = np.linalg.eigh(np.cov((w - c).T))
    major = evec[:, 1]
    q, qm = (w - c) @ major, (w - c) @ np.array([-major[1], major[0]])
    # Image-space ends of the major axis, and how wide the blob is near each (the head is the wider end).
    iev, ievec = np.linalg.eigh(np.cov(np.stack([u - uc, v - vc])))
    ax = ievec[:, 1]
    t, n = (u - uc) * ax[0] + (v - vc) * ax[1], -(u - uc) * ax[1] + (v - vc) * ax[0]
    lo, hi = np.percentile(t, 2), np.percentile(t, 98)
    span = max(hi - lo, 1e-6)
    wa = np.ptp(n[t < lo + 0.3 * span]) if np.any(t < lo + 0.3 * span) else 0.0
    wb = np.ptp(n[t > hi - 0.3 * span]) if np.any(t > hi - 0.3 * span) else 0.0
    ea, eb = (uc + lo * ax[0], vc + lo * ax[1]), (uc + hi * ax[0], vc + hi * ax[1])
    head, tip = (ea, eb) if wa >= wb else (eb, ea)
    length, width = np.ptp(q) + px, np.ptp(qm) + px
    hole_px = max(b["filled"] - b["area"], 0)
    perim = b.get("perim", 0.0)
    return {"len": length * 1000, "wid": width * 1000, "hole": 1.0 - b["area"] / b["filled"],
            "fill": b["area"] * px * px / max(length * width, 1e-9),
            "dia": math.sqrt(4 * b["filled"] / math.pi) * px * 1000, "hole_dia": math.sqrt(4 * hole_px / math.pi) * px * 1000,
            "circ": 4 * math.pi * b["filled"] / max(perim * perim, 1e-6), "bright": b.get("bright", 0.0), "tex": b.get("tex", 0.0),
            "pix": b["pix"], "major_xy": (float(major[0]), float(major[1])), "minor_len": float(np.ptp(qm) + px) * 1000,
            "uv": (uc, vc), "head_uv": head, "tip_uv": tip, "head_conf": float(abs(wa - wb) / max(wa + wb, 1e-6)), "dv": b["dv"], "dv_max": b["dv_max"], "sat": b["sat"],
            "touch": b["touch"], "edge": b.get("edge", False), "area": b["area"]}


def top_height(pix: np.ndarray, cam: Camera, xy, z_max: float = 0.16) -> float:
    """How high a part standing at table position xy reaches, from its blob in a calibrated view: the
    highest point (x, y, z) whose projection the blob covers, along the image direction of the vertical.
    pix: the blob's (row, col) pixels."""
    zs = np.arange(0.0, z_max, 0.001)
    pts = np.stack([np.full_like(zs, xy[0]), np.full_like(zs, xy[1]), zs], 1)
    uv, _ = cam.project(pts)
    d = uv[-1] - uv[0]
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return float("nan")
    d /= n
    pu = pix[:, 1] + 0.5 - uv[0, 0]
    pv = pix[:, 0] + 0.5 - uv[0, 1]
    top = float(np.max(pu * d[0] + pv * d[1]))  # blob's furthest reach up the vertical line, px
    along = (uv - uv[0]) @ d
    return float(np.interp(top, along, zs)) if along[-1] > along[0] else float("nan")


def measure_heights(parts: list[dict], left_blobs: list[dict], cam_left: Camera, max_px: float = 30.0) -> None:
    """How high each part stands, from the LEFT camera (a low side view: heights show directly, unlike the
    wrist and right views): the part's blob there is the one nearest the projection of its table position
    (each blob used once, nearest pairs first); p["h"] = top_height of that blob at the part's position."""
    pairs = []
    own = {id(p["views"]["left"]): i for i, p in enumerate(parts) if "left" in p["views"]}
    for i, p in enumerate(parts):
        if "left" in p["views"]:  # fused with a left blob already: that one
            j = next((j for j, f in enumerate(left_blobs) if f is p["views"]["left"]), None)
            if j is not None:
                pairs.append((-1.0, i, j))
            continue
        uv, ok = cam_left.project(np.array([[p["xy"][0], p["xy"][1], 0.01]]))
        if not ok[0]:
            continue
        for j, f in enumerate(left_blobs):
            if id(f) in own:
                continue
            d = float(np.hypot(f["uv"][0] - uv[0, 0], f["uv"][1] - uv[0, 1]))
            if d < max_px:
                pairs.append((d, i, j))
    used_i, used_j = set(), set()
    for d, i, j in sorted(pairs):
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        f = left_blobs[j]
        h = top_height(f["pix"], cam_left, parts[i]["xy"])
        if np.isfinite(h):
            parts[i]["h"] = h
            parts[i]["left"] = f
            parts[i]["h_cut"] = bool(f.get("touch"))


HEIGHT_MODEL = {  # (class, pose): (median, spread) of the top height in the left view, m; fit seeds 910-919 + 800-829
    ("bolt_m16x50", "lying"): (0.0235, 0.0043),  # n=232
    ("bolt_m24x70", "lying"): (0.0363, 0.0062),  # n=245
    ("bolt_m30x100", "lying"): (0.0462, 0.0073),  # n=113
    ("nut_m12", "flat"): (0.0136, 0.0041),  # n=90
    ("nut_m16", "flat"): (0.0186, 0.0043),  # n=113
    ("nut_m20", "flat"): (0.0217, 0.0044),  # n=78
    ("nut_m24", "flat"): (0.0275, 0.0030),  # n=149
    ("nut_m24", "on_edge"): (0.0394, 0.0030),  # n=51
    ("nut_m30", "flat"): (0.0327, 0.0030),  # n=167
    ("nut_m30", "on_edge"): (0.0497, 0.0030),  # n=65
    ("nut_m36", "flat"): (0.0387, 0.0030),  # n=180
    ("nut_m36", "on_edge"): (0.0589, 0.0030),  # n=71
    ("washer_m12", "flat"): (0.0051, 0.0030),  # n=92
    ("washer_m16", "flat"): (0.0094, 0.0030),  # n=170
    ("washer_m20", "flat"): (0.0103, 0.0047),  # n=123
    ("washer_m33", "flat"): (0.0165, 0.0032),  # n=58
    # not in the fitting renders (leaning bolts lean on the fixture, out of the left camera's sight; standing
    # bolts only in some tasks): the tip's height (labels) + the 4 mm the measured tops run high
    ("bolt_m16x50", "leaning"): (0.0610, 0.0080),
    ("bolt_m24x70", "leaning"): (0.0840, 0.0080),
    ("bolt_m30x100", "leaning"): (0.1180, 0.0080),
    ("bolt_m16x50", "standing"): (0.0640, 0.0060),
    ("bolt_m24x70", "standing"): (0.0890, 0.0060),
    ("bolt_m30x100", "standing"): (0.1230, 0.0060),
}


HEIGHT_CAP = 6.0


def add_height_votes(parts: list[dict]) -> None:
    """Add each part's height evidence (p["h"], left view) to its class log-likelihoods: per class the best
    pose's Gaussian. Blobs cut by the image edge give no evidence."""
    if not HEIGHT_MODEL:
        return
    for p in parts:
        if "h" not in p or p.get("h_cut"):
            continue
        per: dict[str, float] = {}
        for (cls, _), (m, sd) in HEIGHT_MODEL.items():
            v = -0.5 * ((p["h"] - m) / sd) ** 2 - math.log(sd / 0.003)
            per[cls] = max(per.get(cls, -np.inf), v)
        # Robust: the left blob can be another object (the arm, a neighbour), so a height may lower a class
        # by HEIGHT_CAP at most; it then tips close calls (nut vs washer, flat vs on edge, sizes) but cannot
        # overturn a clear size reading.
        top = max(per.values())
        per = {c: max(v, top - HEIGHT_CAP) for c, v in per.items()}
        floor = min(per.values())
        p["ll"] = {c: v + per.get(c, floor) for c, v in p["ll"].items()}
        p["ll_h"] = per


MAX_PART_WIDTH_MM = 110.0  # short-axis extent on the table plane (wrist, right: the widest kit blob is ~80; the
# low left view smears a lying M30 bolt to ~150, so 2.5x there)


def is_part(f: dict) -> bool:
    """Real parts are strongly brighter than the table and grey; table specks and glare patches are not.
    Warm light or cream-coloured parts (eval profile; the real cell's light is warm too) push a part's
    saturation up to ~50: accepted when it is clearly bright."""
    return (f["dv_max"] > 70 and f["sat"] < 25) or (f["dv_max"] > 100 and f["sat"] < 55)


# (class, pose): (median, spread) of (length mm, width mm, hole fraction) of the blob on the table plane
# (z = 0) in the start wrist view. Fitted on labelled engine renders (perception/classical.py docstring;
# blobs not touching the gripper or fixture); spreads floored at 8 mm / 8 mm / 0.08. n < 4 entries
# (marked) are from fewer samples or scaled from the neighbouring size.
PART_MODEL = {  # wrist view, new engine (pack a4979fc); seeds 800-829, 10 tasks, public + eval profiles

    ("bolt_m16x50", "lying"): ((66.3, 31.0, 0.18), (6.0, 6.0, 0.06)),  # n=192
    ("bolt_m24x70", "leaning"): ((54.5, 47.2, 0.05), (6.0, 6.0, 0.06)),  # n=22
    ("bolt_m24x70", "lying"): ((93.5, 47.1, 0.22), (6.0, 6.0, 0.08)),  # n=193
    ("bolt_m30x100", "leaning"): ((75.1, 57.4, 0.04), (6.0, 6.0, 0.06)),  # n=8
    ("bolt_m30x100", "lying"): ((130.7, 58.8, 0.20), (6.0, 6.0, 0.10)),  # n=58
    ("bolt_m30x100", "standing"): ((130.3, 53.8, 0.07), (6.0, 6.0, 0.06)),  # n=8
    ("nut_m12", "flat"): ((27.4, 22.6, 0.28), (6.0, 6.0, 0.06)),  # n=43
    ("nut_m16", "flat"): ((36.6, 28.0, 0.24), (8.3, 6.0, 0.08)),  # n=62
    ("nut_m20", "flat"): ((50.0, 35.8, 0.23), (7.0, 6.0, 0.07)),  # n=48
    ("nut_m24", "flat"): ((49.2, 43.7, 0.22), (8.6, 6.0, 0.06)),  # n=15
    ("washer_m12", "flat"): ((29.9, 29.3, 0.37), (6.0, 6.0, 0.06)),  # n=87
    ("washer_m16", "flat"): ((36.1, 34.6, 0.37), (6.0, 6.0, 0.06)),  # n=91
    ("washer_m20", "flat"): ((42.8, 41.5, 0.36), (6.0, 6.0, 0.06)),  # n=65
    ("washer_m33", "flat"): ((65.4, 63.0, 0.34), (6.0, 6.0, 0.06)),  # n=22
    # not seen in the new wrist training renders: from the old-engine wrist view (same table-plane units)
    ("nut_m24", "on_edge"): ((55.8, 42.3, 0.18), (8.8, 8.0, 0.08)),
    ("nut_m30", "flat"): ((61.8, 56.9, 0.17), (11.4, 8.0, 0.08)),
    ("nut_m30", "on_edge"): ((65.8, 55.1, 0.15), (8.0, 9.5, 0.08)),
    ("nut_m36", "flat"): ((68.9, 68.6, 0.16), (8.0, 8.0, 0.08)),
    ("nut_m36", "on_edge"): ((83.2, 64.3, 0.13), (8.0, 12.4, 0.08)),
    ("bolt_m16x50", "leaning"): ((42.1, 31.2, 0.10), (8.0, 8.0, 0.08)),
}
# right view (calibrated camera), same renders
PART_MODEL_RIGHT = {
    ("bolt_m16x50", "lying"): ((85.0, 33.3, 0.08), (14.3, 6.0, 0.06)),  # n=194
    ("bolt_m24x70", "lying"): ((114.5, 48.0, 0.06), (14.3, 6.5, 0.06)),  # n=208
    ("bolt_m30x100", "lying"): ((152.5, 61.7, 0.06), (6.7, 7.9, 0.06)),  # n=70
    ("bolt_m30x100", "standing"): ((188.9, 53.6, 0.07), (10.7, 6.0, 0.06)),  # n=8
    ("nut_m12", "flat"): ((39.0, 23.3, 0.15), (6.1, 6.0, 0.06)),  # n=55
    ("nut_m16", "flat"): ((53.0, 29.3, 0.12), (7.6, 6.0, 0.06)),  # n=65
    ("nut_m20", "flat"): ((66.7, 36.6, 0.13), (11.1, 6.0, 0.06)),  # n=53
    ("nut_m24", "flat"): ((66.1, 44.8, 0.12), (12.6, 6.0, 0.06)),  # n=53
    ("nut_m24", "on_edge"): ((67.0, 48.3, 0.07), (6.0, 6.0, 0.06)),  # n=19
    ("nut_m30", "flat"): ((77.6, 57.7, 0.13), (6.0, 6.0, 0.06)),  # n=68
    ("nut_m30", "on_edge"): ((79.6, 59.5, 0.08), (9.6, 6.0, 0.06)),  # n=35
    ("nut_m36", "flat"): ((92.0, 67.4, 0.15), (6.4, 6.0, 0.06)),  # n=64
    ("nut_m36", "on_edge"): ((95.2, 72.1, 0.18), (12.9, 6.0, 0.06)),  # n=36
    ("washer_m12", "flat"): ((35.7, 28.9, 0.31), (6.0, 6.0, 0.06)),  # n=103
    ("washer_m16", "flat"): ((43.8, 35.3, 0.31), (6.0, 6.0, 0.06)),  # n=100
    ("washer_m20", "flat"): ((47.5, 41.5, 0.32), (6.0, 6.0, 0.06)),  # n=67
    ("washer_m33", "flat"): ((73.4, 65.2, 0.30), (6.0, 6.0, 0.06)),  # n=26
}


PART_MODELS = {"wrist": PART_MODEL, "right": PART_MODEL_RIGHT}
_ALL_CLASSES = sorted({c for c, _ in PART_MODEL})


def _load_cov_model() -> dict:
    """perception/classical_model.py: per view, per (class, pose): median, spread and correlation of the
    features (table-plane length, width, hole fraction, equivalent diameter, hole diameter; mm), fitted on
    new-engine renders (seeds 800-829). {} if absent."""
    try:
        from .classical_model import FEATURES, MODELS
    except ImportError:
        return {}
    out = {"features": FEATURES, "models": {}}
    for view, models in MODELS.items():
        out["models"][view] = {}
        for key, (m, sd, corr, _) in models.items():
            c = 0.7 * np.asarray(corr) + 0.3 * np.eye(len(m))  # same shrinkage as the fit
            out["models"][view][tuple(key.split("|"))] = (np.asarray(m), np.asarray(sd), np.linalg.inv(c),
                                                          float(np.linalg.slogdet(c)[1]))
    return out


COV_MODEL = _load_cov_model()


CUT_UNDERSIZE = 0.35  # how much of the usual penalty a cut blob pays for being smaller than a class


def class_loglik(f: dict, view: str = "wrist") -> dict[str, float]:
    """Log-likelihood of each kit class (best pose) for one blob seen in `view`. Classes the view's model
    lacks (never seen there in the fitting renders) get the best modelled value minus 3: no evidence either
    way, the other view decides."""
    out: dict[str, float] = {}
    models = COV_MODEL.get("models", {}).get(view)
    if models:
        feats = COV_MODEL["features"]
        x = np.array([f[k] for k in feats], float)
        cut = bool(f.get("edge"))  # cut by the image border (a blob touching the fixture or gripper is mostly whole)
        size = np.array([k in ("len", "wid", "dia") for k in feats])
        for (cls, _), (m, sd, ci, logdet) in models.items():
            z = (x - m) / sd
            if cut:
                # A blob cut by the image border shows only part of the part: its
                # size is a lower bound (smaller than the class costs little, bigger costs in full) and its
                # hole says nothing.
                z = np.where(size, np.where(z < 0, CUT_UNDERSIZE * z, z), 0.0)
                out[cls] = max(out.get(cls, -np.inf), float(-0.5 * z @ z))
                continue
            out[cls] = max(out.get(cls, -np.inf), float(-0.5 * z @ ci @ z - np.sum(np.log(sd)) - 0.5 * logdet))
    else:
        x = np.array([f["len"], f["wid"], f["hole"]])
        for (cls, _), (m, sd) in PART_MODELS.get(view, PART_MODEL).items():
            m, sd = np.asarray(m), np.asarray(sd)
            out[cls] = max(out.get(cls, -np.inf), float(-0.5 * np.sum(((x - m) / sd) ** 2) - np.sum(np.log(sd))))
    floor = (max(out.values()) - 3.0) if out else 0.0
    for cls in _ALL_CLASSES:
        out.setdefault(cls, floor)
    return out


def _softmax_score(ll: dict[str, float], cls: str) -> float:
    vals = np.array(list(ll.values()))
    return float(np.exp(ll[cls] - vals.max()) / np.exp(vals - vals.max()).sum())


def start_parts(rgb: np.ndarray, cam: Camera, exclude: np.ndarray | None = None, view: str = "wrist") -> list[dict]:
    """Part blobs in a start view with features, class log-likelihoods and table position (z = 1 cm)."""
    m, dv, sat, blocked = part_mask(rgb, cam, exclude)
    out = []
    for b in blobs(m, dv, sat, blocked):
        f = blob_features(b, cam)
        if is_part(f) and f["wid"] <= MAX_PART_WIDTH_MM * (2.5 if view == "left" else 1.0):
            f["ll"] = class_loglik(f, view)
            f["xy"] = ray_plane(cam, np.array(f["uv"]), 0.01)[:2]
            if view == "left":
                # A low side view: the centroid's ray at a fixed height lands far off for a tall part. Use the
                # blob's foot (its lowest pixels, where the part meets the table), half the part's width deeper.
                pix = f["pix"]
                bottom = pix[pix[:, 0] >= pix[:, 0].max() - 1]
                foot = ray_plane(cam, np.array([bottom[:, 1].mean() + 0.5, bottom[:, 0].max() + 1.0]), 0.0)[:2]
                r = foot - cam.pos[:2]
                r /= max(float(np.linalg.norm(r)), 1e-9)
                xy = foot + r * min(f["wid"], 70.0) / 2000.0
                for _ in range(2):  # then: the blob's centroid is about half its height up; height from this xy
                    h = top_height(pix, cam, xy)
                    if not np.isfinite(h):
                        break
                    xy = ray_plane(cam, np.array(f["uv"]), min(max(h, 0.002), 0.13) / 2)[:2]
                f["xy"] = xy
            out.append(f)
    return out


def _ray_gap(cam_a: Camera, uv_a, cam_b: Camera, uv_b) -> tuple[float, np.ndarray]:
    """Closest distance between two pixel rays and the midpoint of their closest approach."""
    oa, da = cam_a.ray(np.asarray(uv_a, float))
    ob, db = cam_b.ray(np.asarray(uv_b, float))
    w = oa - ob
    a, b, c, d, e = da @ da, da @ db, db @ db, da @ w, db @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        return float("inf"), oa
    t, u = (b * e - c * d) / den, (a * e - b * d) / den
    pa, pb = oa + t * da, ob + u * db
    return float(np.linalg.norm(pa - pb)), (pa + pb) / 2


OUTLIER_LL = -15.0  # a blob's best class log-likelihood below this: the blob is not one clean part
LEFT_WEIGHT = 0.3


def best_view(part: dict) -> tuple[str, dict]:
    """The view to read a part's position and ends from: one that shows it whole (not cut by the image edge,
    the gripper or the fixture) if there is one; wrist before right before left."""
    order = sorted(part["views"].items(), key=lambda vf: (bool(vf[1].get("touch")), ("wrist", "right", "left").index(vf[0])
                                                          if vf[0] in ("wrist", "right", "left") else 9))
    return order[0]


def fuse_parts(views: dict[str, list[dict]], cams: dict[str, Camera], max_gap: float = 0.02,
               max_dist: float = 0.04) -> list[dict]:
    """One entry per physical part: blobs of different views are the same part when their centroid rays
    pass within `max_gap` of each other at a plausible height (a standing bolt's centroid is 6 cm up, so
    table positions at a fixed height would disagree), or, failing that, their table positions agree
    within `max_dist`. Greedy, best first; class log-likelihoods add up."""
    fused: list[dict] = []
    for view, parts in views.items():
        pairs = []
        for i, p in enumerate(parts):
            for j, q in enumerate(fused):
                if view in q["views"]:
                    continue
                v0, f0 = next(iter(q["views"].items()))
                gap, mid = _ray_gap(cams[v0], f0["uv"], cams[view], p["uv"])
                dxy = float(np.linalg.norm(p["xy"] - q["xy"]))
                if view == "left":
                    # The low left view: centroid rays of a long or tall part miss each other, its table position
                    # is rough, and big blobs (sun stripes) have rays that pass near everything. Candidates: rays
                    # meet, positions agree, or the part's position projects into the blob's box; among them the
                    # blob whose own position is nearest wins, whole blobs before cut ones.
                    ok = (gap < max_gap and -0.02 < mid[2] < 0.16) or dxy < max_dist
                    if not ok:
                        pix = p["pix"]
                        r0, r1 = pix[:, 0].min() - 6, pix[:, 0].max() + 6
                        c0, c1 = pix[:, 1].min() - 6, pix[:, 1].max() + 6
                        uv, _ = cams[view].project(np.array([[q["xy"][0], q["xy"][1], z] for z in (0.005, 0.02, 0.04)]))
                        ok = bool(((uv[:, 0] >= c0) & (uv[:, 0] <= c1) & (uv[:, 1] >= r0) & (uv[:, 1] <= r1)).any())
                    if ok:
                        tri = mid if (gap < max_gap and -0.02 < mid[2] < 0.16) else None
                        pairs.append((dxy + (0.05 if p.get("touch") else 0.0), i, j, tri))
                    continue
                if gap < max_gap and -0.02 < mid[2] < 0.16:
                    pairs.append((gap, i, j, mid))
                elif dxy < max_dist:
                    pairs.append((max_gap + dxy, i, j, None))
        used_p, used_q = set(), set()
        for _, i, j, mid in sorted(pairs, key=lambda t: t[0]):
            if i in used_p or j in used_q:
                continue
            used_p.add(i)
            used_q.add(j)
            q = fused[j]
            q["views"][view] = parts[i]
            q["ll"] = {c: q["ll"][c] + parts[i]["ll"][c] for c in q["ll"]}
            whole_pair = not parts[i].get("touch") and not any(f.get("touch") for v, f in q["views"].items() if v != view)
            if mid is not None and "xyz" not in q and whole_pair:  # the first whole pair (wrist + right) is best
                q["xyz"], q["xy"] = mid, mid[:2]
            elif mid is not None and "xyz_cut" not in q:
                q["xyz_cut"] = mid
        for i, p in enumerate(parts):
            if i not in used_p:
                fused.append({"views": {view: p}, "ll": dict(p["ll"]), "xy": p["xy"]})
    # A view whose blob fits NO class (merged with a neighbour, a shadow or the fixture: its best class is still
    # far off) says nothing about the class: leave it out when another view explains the part.
    # Likewise a blob cut by the image edge, the gripper or the fixture shows only part of the part (its size is
    # a lower bound): it does not vote when another view shows the part whole.
    # And the low left view smears every part along its line of sight and merges it with neighbours, shadows and
    # sun stripes: when the wrist or right view shows the part whole, the left view only counts LEFT_WEIGHT.
    for q in fused:
        fs = list(q["views"].items())
        good = [(v, f) for v, f in fs if max(f["ll"].values()) >= OUTLIER_LL]
        whole = [(v, f) for v, f in good if not f.get("touch")]
        use = whole or good
        top_down = any(v != "left" for v, _ in use)
        if use and (len(use) < len(fs) or (top_down and any(v == "left" for v, _ in use))):
            q["ll"] = {c: sum(f["ll"][c] * (LEFT_WEIGHT if v == "left" and top_down else 1.0) for v, f in use)
                       for c in q["ll"]}
    for q in fused:  # not triangulated: the position of the best view that shows the part whole; a part cut in
        if "xyz" not in q:  # every view (a bolt leaning on the fixture): where its cut blobs' rays meet
            if "xyz_cut" in q and all(f.get("touch") for f in q["views"].values()):
                q["xyz"], q["xy"] = q["xyz_cut"], q["xyz_cut"][:2]
            else:
                q["xy"] = best_view(q)[1]["xy"]
    for q in fused:  # fits no kit class in any view: a sun stripe, a reflection, a merged or cut blob
        q["unexplained"] = all(max(f["ll"].values()) < OUTLIER_LL for f in q["views"].values())
    # Blobs on the robot itself (base, shoulder: seen in the side view) are not parts. Real parts start no
    # nearer than 0.34 m to the base axis (2991 parts in new-engine renders), phantoms were all within 0.25 m.
    return [q for q in fused if np.hypot(q["xy"][0] - 0.0537, q["xy"][1] + 0.0214) > 0.30]


def part_detections(parts: list[dict], labels: list[str], cams: dict[str, Camera]) -> dict[str, list[tuple]]:
    """Network-style detections for fused parts. estimator.parts_from_wrist makes one part per WRIST centre
    detection, so a part only the side view saw gets a virtual wrist detection: its side-view ray at the
    class's lowest resting height, projected into the wrist camera (it may fall outside the image; the
    estimator only intersects its ray with the table planes). Side detections let it pick the pose."""
    out: dict[str, list[tuple]] = {v: [] for v in cams}
    for p, cls in zip(parts, labels):
        score = 0.5 + 0.5 * _softmax_score(p["ll"], cls)
        names = ("centre", "head", "tip") if cls.startswith("bolt") else ("centre",)
        keys = {"centre": "uv", "head": "head_uv", "tip": "tip_uv"}
        for view, f in p["views"].items():
            for n in names:
                out.setdefault(view, []).append((INDEX[(cls, n)], float(f[keys[n]][0]), float(f[keys[n]][1]), score))
        if "wrist" not in p["views"]:
            view, f = best_view(p)
            z = min(PART_CENTRE_Z.get(cls, {"": 0.01}).values())
            wc = cams["wrist"]
            for n in names:
                w = ray_plane(cams[view], np.array(f[keys[n]], float), z)
                if -wc.to_cam(w[None])[0, 2] <= 0.02:
                    break
                uv, _ = wc.project(w[None])
                out["wrist"].append((INDEX[(cls, n)], float(uv[0, 0]), float(uv[0, 1]), score))
    return out


# Bolt shapes at rest (labels of new-engine renders): head and tip keypoint heights (m) per pose (the head
# always rests on the table: leaning bolts prop their tip up, standing ones stand on the head), the head->tip
# keypoint distance, the centre's fraction along it, and the head height (the blob's head end is the outer
# face, the keypoint is mid-head).
BOLT_SHAPE = {
    "bolt_m16x50": {"lying": (0.0122, 0.0078), "leaning": (0.0106, 0.0567), "standing": (0.0049, 0.0599)},
    "bolt_m24x70": {"lying": (0.0185, 0.0119), "leaning": (0.0162, 0.0802), "standing": (0.0074, 0.0849)},
    "bolt_m30x100": {"lying": (0.0236, 0.0149), "leaning": (0.0197, 0.1136), "standing": (0.0093, 0.1186)},
}
STANDING_CENTRE_Z = {"bolt_m16x50": 0.0299, "bolt_m24x70": 0.0424, "bolt_m30x100": 0.0593}  # labels (random set)
BOLT_LEN = {"bolt_m16x50": 0.0550, "bolt_m24x70": 0.0775, "bolt_m30x100": 0.1093}
BOLT_HEAD_H = {"bolt_m16x50": 0.010, "bolt_m24x70": 0.015, "bolt_m30x100": 0.0187}
BOLT_CENTRE_FRAC = 0.455


def bolt_pose_3d(part: dict, cls: str, cams: dict[str, Camera]) -> dict | None:
    """Pose (lying / leaning / standing), head, tip and centre of one bolt from its blob ends in every view
    that saw it: for each pose the class can rest in, the ends' rays meet that pose's head and tip heights;
    keep the pose whose ends agree across views and whose head-tip length matches the bolt's (one view:
    the length alone). Which blob end is the head may flip per view (the wider end is only a hint)."""
    shapes = BOLT_SHAPE.get(cls)
    views = [(v, f) for v, f in part["views"].items() if v in cams]
    if any(not f.get("touch") for _, f in views):  # ends of a cut blob are not the bolt's ends
        views = [(v, f) for v, f in views if not f.get("touch")]
    if sum(v != "left" for v, _ in views) >= 2:  # blob ends are read best off the wrist + right pair; the low
        views = [(v, f) for v, f in views if v != "left"]  # left view joins when one of them is missing
    if not shapes or not views:
        return None
    L = BOLT_LEN[cls]
    anchor = np.asarray(part["xyz"][:2], float) if "xyz" in part else None
    height = part["h"] if "h" in part and not part.get("h_cut") else None
    best = None
    for pose, (zh, zt) in shapes.items():
        horiz = math.sqrt(max(L * L - (zt - zh) ** 2, 0.0))
        per_view = []
        for v, f in views:
            opts = []
            for swap in (False, True):
                hu, tu = (f["tip_uv"], f["head_uv"]) if swap else (f["head_uv"], f["tip_uv"])
                h = ray_plane(cams[v], np.array(hu, float), zh)
                t = ray_plane(cams[v], np.array(tu, float), zt)
                d = t[:2] - h[:2]
                n = float(np.linalg.norm(d))
                if n > 1e-6:  # the blob's head end is the head's outer face: move to mid-head
                    h = h + np.r_[d / n * BOLT_HEAD_H[cls] / 2, 0.0]
                vote = f.get("head_vote", 0)  # +1 / -1: the learned detector's head keypoint agrees / disagrees
                if vote:
                    opts.append((h, t, 0.05 if (swap == (vote > 0)) else 0.0))
                    continue
                # swapping against the view's own wider-end cue costs more the clearer the cue is
                conf = f.get("head_conf", 0.1) * (0.3 if f.get("touch") else 1.0)
                opts.append((h, t, 0.002 + 0.05 * conf if swap else 0.0))
            per_view.append(opts)
        combos = [[o] for o in per_view[0]]
        for opts in per_view[1:]:
            combos = [c + [o] for c in combos for o in opts]
        for combo in combos:
            hs, ts = np.array([o[0] for o in combo]), np.array([o[1] for o in combo])
            h, t = hs.mean(0), ts.mean(0)
            spread = float(np.mean(np.linalg.norm(hs[:, :2] - h[:2], axis=1) + np.linalg.norm(ts[:, :2] - t[:2], axis=1)))
            length_err = abs(float(np.linalg.norm(t[:2] - h[:2])) - horiz)
            cost = 2.0 * spread + length_err + sum(o[2] for o in combo)
            if height is not None and (cls, pose) in HEIGHT_MODEL:  # how high it stands (left view) is the
                cost += abs(height - HEIGHT_MODEL[(cls, pose)][0])  # clearest sign of lying / leaning / standing
            if anchor is not None:  # the bolt's centre must sit where the views' centroid rays meet
                c_xy = h[:2] + BOLT_CENTRE_FRAC * (t[:2] - h[:2])
                cost += max(0.0, float(np.linalg.norm(c_xy - anchor)) - 0.015)
            if best is None or cost < best[0]:
                best = (cost, pose, h, t)
    _, pose, h, t = best
    d = t[:2] - h[:2]
    horiz = math.sqrt(max(L * L - (shapes[pose][1] - shapes[pose][0]) ** 2, 0.0))
    if np.linalg.norm(d) > 1e-6:  # keep the measured direction, the known length
        t = np.r_[h[:2] + d / np.linalg.norm(d) * horiz, t[2]]
    c = h + BOLT_CENTRE_FRAC * (t - h)
    if anchor is not None and float(np.linalg.norm(c[:2] - anchor)) > 0.02:
        # the ends put the bolt away from where the views' centroid rays meet (a blob cut by the fixture it
        # leans on): keep the direction, move the bolt there
        shift = np.r_[anchor - c[:2], 0.0]
        h, t, c = h + shift, t + shift, c + shift
    return {"kit_id": cls, "state": pose, "head": h, "tip": t, "centre": c, "cost": best[0]}


# Nuts that can rest on a side flat: across flats / corners / thickness (m, engine manifest), and the top-height
# split between flat and on-edge in the LEFT (low side) view: flat tops measured 28 / 34 / 40 mm, on edge 41 /
# 51 / 61 mm (new-engine renders, seeds 800-829), threshold midway.
NUT_DIMS = {"nut_m24": (0.036, 0.0416, 0.0215), "nut_m30": (0.046, 0.0531, 0.0256), "nut_m36": (0.055, 0.0635, 0.031)}
# measured across-sight blob width vs the rectangle model at the true axis (training seeds): width = k * model + b
NUT_WIDTH_GAIN = {"left": (1.0, 0.0), "other": (1.0, 0.0)}
NUT_EDGE_TOP = {"nut_m24": 0.0345, "nut_m30": 0.0425, "nut_m36": 0.0505}
# Every nut's across flats / thickness (engine manifest), for the fallbacks below. On-edge DETECTION stays with the
# big nuts of NUT_DIMS; these only keep an on-edge label on a small nut (from another detector) from crashing.
NUT_AF_T = {"nut_m12": (0.018, 0.0108), "nut_m16": (0.024, 0.0148), "nut_m20": (0.030, 0.018),
            "nut_m24": (0.036, 0.0215), "nut_m30": (0.046, 0.0256), "nut_m36": (0.055, 0.031)}


def nut_centre_z(cls: str, state: str) -> float:
    """Centre height of a nut at rest. scene.PART_CENTRE_Z when it has the row (it has no on_edge row for
    M12 / M16 / M20); else on edge = AF/2 - 0.06 mm (the engine's settled poses: M12 8.94, M16 11.94,
    M20 14.94 mm), flat = half the thickness."""
    row = PART_CENTRE_Z.get(cls, {})
    if state in row:
        return float(row[state])
    af, th = NUT_AF_T.get(cls, (0.03, 0.018))
    return af / 2 - 0.00006 if state == "on_edge" else float(row.get("flat", th / 2))


def _perp_width(f: dict, cam: Camera, xy, z: float) -> tuple[float, np.ndarray]:
    """Blob extent across the camera's line of sight on the plane at height z (sight-line smear doesn't
    widen it), and that across-sight unit direction."""
    pix = f["pix"].astype(float)
    w = rays_to_plane(cam, pix[:, 1] + 0.5, pix[:, 0] + 0.5, z)[:, :2]
    r = np.asarray(xy, float) - cam.pos[:2]
    r /= max(float(np.linalg.norm(r)), 1e-9)
    p = np.array([-r[1], r[0]])
    q = rays_to_plane(cam, np.array([f["uv"][0], f["uv"][0] + 1.0]), np.array([f["uv"][1]] * 2), z)
    px = float(np.linalg.norm(q[1, :2] - q[0, :2]))
    return float(np.ptp(w @ p)) + px, p


def nut_pose_3d(part: dict, cls: str, cams: dict[str, Camera], left: list[dict] | None) -> dict | None:
    """Flat or on edge for the big nuts, from how high the nut stands in the left view; on edge also its
    hole axis (horizontal): the azimuth whose rectangle (thickness along the axis, across-corners across it)
    best explains the blob widths across each view's line of sight."""
    if cls not in NUT_DIMS or not left or "left" not in cams:
        return None
    xy = np.asarray(part["xy"], float)
    cl = cams["left"]
    guess, _ = cl.project(np.array([[xy[0], xy[1], 0.02]]))
    near = [(float(np.hypot(f["uv"][0] - guess[0, 0], f["uv"][1] - guess[0, 1])), f) for f in left]
    near = [nf for nf in near if nf[0] < 30.0]
    if not near:
        return None
    fl = min(near, key=lambda t: t[0])[1]
    top = top_height(fl["pix"], cl, xy)
    if not np.isfinite(top):
        return None
    af, ac, th = NUT_DIMS[cls]
    # flat or on edge: which side of the midpoint between the two poses' usual tops (HEIGHT_MODEL) it is
    split = (0.5 * (HEIGHT_MODEL[(cls, "flat")][0] + HEIGHT_MODEL[(cls, "on_edge")][0])
             if (cls, "flat") in HEIGHT_MODEL and (cls, "on_edge") in HEIGHT_MODEL else NUT_EDGE_TOP[cls])
    if top < split:
        return {"kit_id": cls, "state": "flat", "top": top, "axis": np.array([0.0, 0.0, 1.0]), "xy": xy}
    zc = nut_centre_z(cls, "on_edge")
    meas = []
    for v, f in [("left", fl), *[(v, f) for v, f in part["views"].items() if v in cams and v != "left"]]:
        if f.get("touch"):
            continue
        wv, pv = _perp_width(f, cams[v], xy, zc)
        meas.append((wv, pv, NUT_WIDTH_GAIN["left" if v == "left" else "other"]))
    best = None
    for phi in np.radians(np.arange(0.0, 180.0, 2.0)):
        a = np.array([math.cos(phi), math.sin(phi)])
        err = sum((wv - (k * (th * abs(a @ pv) + ac * math.sqrt(max(0.0, 1 - (a @ pv) ** 2))) + b)) ** 2
                  for wv, pv, (k, b) in meas)
        if best is None or err < best[0]:
            best = (err, a)
    a = best[1] if best else np.array([1.0, 0.0])
    return {"kit_id": cls, "state": "on_edge", "top": top, "axis": np.array([a[0], a[1], 0.0]), "xy": xy,
            "fit_rms": math.sqrt(best[0] / max(len(meas), 1)) if best else float("nan")}


def nut_keypoint_fit(xy, cls: str, cams: dict[str, Camera], boxes: dict[str, list[dict]]) -> dict | None:
    """Fit the learned detector's nut face keypoints (local_x, local_y: AF/2 from the centre in the face
    plane) in every view with a matching box, two ways: on edge (vertical face plane, centre at the on-edge
    height; free: plane azimuth, in-plane turn) and flat (horizontal face, flat height; free: turn).
    Returns {axis (on edge), err_edge, err_flat} in px^2, or None without a box. Axis 2 deg median on renders."""
    half = NUT_AF_T[cls][0] / 2
    ce = np.array([xy[0], xy[1], nut_centre_z(cls, "on_edge")])
    cf = np.array([xy[0], xy[1], nut_centre_z(cls, "flat")])
    psi = np.radians(np.arange(0.0, 180.0, 1.0))[:, None]
    t = np.radians(np.arange(0.0, 360.0, 3.0))[None, :]
    err = np.zeros((psi.shape[0], t.shape[1]))
    err_f = np.zeros(t.shape[1])
    used = 0
    for v, cam in cams.items():
        uv, ok = cam.project(ce[None])
        b = _match_box(uv[0], [b for b in boxes.get(v, []) if b["cls"] == cls and b.get("kpts") is not None])
        if not ok[0] or b is None:
            continue
        used += 1
        for kp, dt in ((b["kpts"][1], 0.0), (b["kpts"][2], math.pi / 2)):
            ex, ey = np.cos(psi), np.sin(psi)
            c_, s_ = np.cos(t + dt), np.sin(t + dt)
            pts = np.stack([ce[0] + half * c_ * ex, ce[1] + half * c_ * ey,
                            ce[2] + half * s_ * np.ones_like(ex)], -1).reshape(-1, 3)
            puv, _ = cam.project(pts)
            err += np.sum((puv - kp) ** 2, axis=1).reshape(err.shape)
            tf = (t + dt)[0]
            pf = np.stack([cf[0] + half * np.cos(tf), cf[1] + half * np.sin(tf), np.full_like(tf, cf[2])], -1)
            puv, _ = cam.project(pf)
            err_f += np.sum((puv - kp) ** 2, axis=1)
    if not used:
        return None
    i = int(np.unravel_index(np.argmin(err), err.shape)[0])
    p = float(psi[i, 0])
    return {"axis": np.array([-math.sin(p), math.cos(p), 0.0]), "err_edge": float(err.min()),
            "err_flat": float(err_f.min()), "views": used}


def refine_scene(scene, info: dict, max_dist: float = 0.05):
    """Write the bolts' 3D poses (detect()'s info["bolts3d"]) into the estimator's parts of the same class
    nearest them: centre, axis (tip -> head), state and keypoints. The estimator alone puts every keypoint
    on one height plane, so it can't represent a leaning or standing bolt."""
    for b in info.get("bolts3d", []):
        cands = [p for p in scene.parts if p.kit_id == b["kit_id"]]
        if not cands:
            continue
        p = min(cands, key=lambda p: float(np.linalg.norm(np.subtract(p.pos[:2], b["centre"][:2]))))
        if float(np.linalg.norm(np.subtract(p.pos[:2], b["centre"][:2]))) > max_dist:
            continue
        axis = b["head"] - b["tip"]
        if b["state"] == "leaning":  # the blob centroid is a poor centre for a tilted bolt; ends fit better
            centre = b["centre"]
        else:  # lying / standing: the estimator's centre (blob centroid at the pose height) is more precise
            centre = np.array(p.pos, float)
            centre[2] = min(PART_CENTRE_Z[b["kit_id"]].get(b["state"], STANDING_CENTRE_Z.get(b["kit_id"], centre[2])
                                                              if b["state"] == "standing" else centre[2]), 1.0)
        shift = centre - b["centre"]
        b = dict(b, head=b["head"] + shift, tip=b["tip"] + shift, centre=centre)
        p.pos = [float(x) for x in b["centre"]]
        p.axis = [float(x) for x in axis / max(float(np.linalg.norm(axis)), 1e-9)]
        p.state = b["state"]
        p.keypoints = {**p.keypoints, "head": [float(x) for x in b["head"]], "tip": [float(x) for x in b["tip"]],
                       "centre": [float(x) for x in b["centre"]]}
    if "targets" in info:  # the classical goal reader's targets (every seat, tray, on, pose, order)
        scene.targets = [{**{k: t[k] for k in ("kit_id", "seat", "on", "pose", "conf", "order") if k in t},
                          **({"pos": [float(x) for x in t["point"][:2]]} if t.get("seat") == "table" else {})}
                         for t in info["targets"]]
    for n in info.get("nuts3d", []):
        cands = [p for p in scene.parts if p.kit_id == n["kit_id"]]
        if not cands:
            continue
        p = min(cands, key=lambda p: float(np.linalg.norm(np.subtract(p.pos[:2], n["xy"]))))
        if float(np.linalg.norm(np.subtract(p.pos[:2], n["xy"]))) > max_dist:
            continue
        z = nut_centre_z(n["kit_id"], n["state"])
        p.pos = [float(p.pos[0]), float(p.pos[1]), float(z)]
        p.state = n["state"]
        p.axis = [float(x) for x in n["axis"]]
        if n["state"] == "on_edge":  # faces: half the thickness either way along the hole axis
            half = NUT_AF_T.get(n["kit_id"], (0.03, 0.018))[1] / 2
            c = np.array(p.pos)
            p.keypoints = {**p.keypoints, "centre": c.tolist(), "face_a": (c + half * n["axis"]).tolist(),
                           "face_b": (c - half * n["axis"]).tolist()}
    return scene


# ------------------------------------------------------------------ goal views

SEAT_CLASS = {"bore_m16": "bolt_m16x50", "bore_m24": "bolt_m24x70", "bore_m30": "bolt_m30x100",
              "hex_m24": "nut_m24", "hex_m30": "nut_m30", "hex_m36": "nut_m36"}
# What shows on a full seat's mouth: a bolt head (across corners) or a nut (across flats), radius in m.
SEAT_RADIUS = {"bore_m16": 0.0138, "bore_m24": 0.0208, "bore_m30": 0.0265,
               "hex_m24": 0.018, "hex_m30": 0.023, "hex_m36": 0.027}
TRAY_LOCAL = ((-0.121, -0.026), (-0.111, 0.111))  # tray floor inside the walls, fixture frame


def _seat_world(fx: dict) -> dict[str, np.ndarray]:
    names = [k for k in FIXTURE_LOCAL if k.startswith("seat_")]
    w = _to_world(np.array([FIXTURE_LOCAL[n] for n in names]), fx["pos"][0], fx["pos"][1], fx["yaw"])
    return {n[len("seat_"):]: p for n, p in zip(names, w)}


_LYING_LEN = {}
for (_c, _pose), (_m, _) in PART_MODEL.items():
    _LYING_LEN[_c] = max(_LYING_LEN.get(_c, 0.0), _m[0])


def tray_candidates(f: dict) -> list[str]:
    """Classes a goal-view tray blob can be. The gripper often hides part of the tray, so the blob's
    length is only a lower bound; a ring (hole) is a washer, a long solid blob as wide as a bolt head a bolt."""
    cands = [c for c, n in _LYING_LEN.items() if n >= 0.8 * f["len"]]
    if f["hole"] > 0.2:
        cands = [c for c in cands if c.startswith("washer")]
    return cands or list(_LYING_LEN)


# Log-likelihood a learned detector's box adds, per view, x its confidence: to every class of the box's KIND (its
# kind is right 99-100% of the time in both views) and on top to its exact class (size right 81% in the wrist
# view, 95% in the right view: nut M24 -> M30, bolt M30 -> M24 when cut by the image edge). Tuned on 24 tasks.
YOLO_KIND_WEIGHT = 25.0
YOLO_SIZE_WEIGHT = 15.0


def _match_box(uv, boxes: list[dict], min_px: float = 10.0) -> dict | None:
    """The part box (not the fixture) whose centre is nearest `uv`, within half its size (>= min_px)."""
    best = None
    for b in boxes:
        if b["cls"] == "fixture":
            continue
        x0, y0, x1, y1 = b["box"]
        d = float(np.hypot(b["centre"][0] - uv[0], b["centre"][1] - uv[1]))
        if d <= max(min_px, 0.5 * max(x1 - x0, y1 - y0)) and (best is None or d < best[0]):
            best = (d, b)
    return None if best is None else best[1]


def add_box_votes(parts: list[dict], boxes: dict[str, list[dict]]) -> None:
    """Learned detector (perception/w3joe_detector.py) as the classifier of the classical blobs: each view's
    matching box votes for its kind and, less, for its exact class. Geometry stays classical."""
    for p in parts:
        for view, f in p["views"].items():
            b = _match_box(f["uv"], boxes.get(view, []))
            if b is not None and b["cls"] in p["ll"]:
                knd = b["cls"].split("_")[0]
                p["ll"] = {c: v + (YOLO_KIND_WEIGHT * b["conf"] if c.split("_")[0] == knd else 0.0)
                           + (YOLO_SIZE_WEIGHT * b["conf"] if c == b["cls"] else 0.0) for c, v in p["ll"].items()}
                p.setdefault("boxes", {})[view] = (b["cls"], b["conf"])


def goal_targets(rgb: np.ndarray, cam: Camera, fx: dict, exclude: np.ndarray | None = None,
                 min_occupied: float = 0.3) -> list[dict]:
    """What is in the fixture in ONE view (used by perception/engine_twin.py to see which targets are done):
    [{kit_id, seat, point, conf}] for EVERY occupied bore / pocket (a washer over a hole and a bolt through it
    are two entries) and one {kit_id: None, seat: "tray", uv, cands, ll} per part blob in the tray.
    The full goal reader (several views, classes, order) is read_goal_targets."""
    from . import classical_goals as G

    seats = {k: v for k, v in _seat_world(fx).items() if k != "tray"}
    ex = {"view": exclude} if exclude is not None else {}
    out = G.read_seats(G.seat_measures({"view": rgb}, {"view": cam}, seats, ex), seats)
    block = G.seat_block_mask(cam, out, np.asarray(rgb).shape[:2])
    if exclude is not None:
        block |= exclude
    for it in G.tray_items(rgb, cam, fx, "wrist", block):
        out.append({"kit_id": None, "seat": "tray", "point": np.r_[it["xy"], 0.015], "uv": it["uv"], "conf": 0.9,
                    "cands": it["cands"], "ll": it["ll"]})
    return out


def read_goal_targets(goal_images: dict[str, np.ndarray], parts: list[dict], cams: dict[str, Camera], fx: dict | None,
                      joint_pos, box_detector=None, instruction: str = "",
                      nominal_side: dict[str, Camera] | None = None) -> tuple[list[dict], dict[int, str], set[int]]:
    """(SceneEstimate targets from the goal views, kit ids the goal evidence decides for start parts, indices
    of the start parts that moved).
    The goal views say which seats got filled (a bore names its bolt's size, a pocket its nut's) and which start
    parts moved; the instruction names the kinds. Together they fix the goal parts' kit ids far better than
    the size model alone. See perception/classical_goals.py."""
    from . import classical_goals as G
    from .estimator import FIXTURE_NOMINAL as FN

    fx = fx or FN
    gcams = {"wrist": wrist_camera(GOAL_Q)}
    if "right" in cams and "right" in goal_images:
        gcams["right"] = cams["right"]  # the side cameras don't move between the start and the goal views
    elif "right" in goal_images and nominal_side and "right" in nominal_side and fx is not FN:
        cal = calibrate_side(goal_images["right"], nominal_side["right"], fx)  # start image failed: try the goal's
        if cal is not None and cal[1] < 0.35:
            gcams["right"] = cal[0]
    ex = {"wrist": gripper_mask()}
    for v in gcams:
        if v != "wrist":
            ex[v] = robot_mask(gcams[v], GOAL_Q)
    seats = {k: v for k, v in _seat_world(fx).items() if k != "tray"}
    imgs = {v: goal_images[v] for v in gcams}
    targets = G.read_seats(G.seat_measures(imgs, gcams, seats, ex), seats)
    # Goal parts are the start parts that are no longer where they started (clutter and decoys stay put).
    goal_table, goal_by_view = [], {}
    table_cams = dict(gcams)
    if "left" in cams and "left" in goal_images:  # start parts only the left camera sees need it to tell if they moved
        table_cams["left"] = cams["left"]
    for v, tc in table_cams.items():
        vex = gripper_mask(dilate=6) if v == "wrist" else robot_mask(tc, GOAL_Q)
        goal_by_view[v] = [f["xy"] for f in start_parts(goal_images[v], tc, exclude=vex, view=v)]
        goal_table += goal_by_view[v]
    # (a blob that fits no kit class is never a goal part: sun stripes and reflections come and go between views)
    moved = {i for i in G.moved_parts(parts, goal_table, goal_by_view=goal_by_view)
             if not parts[i].get("unexplained")}
    counts = G.instruction_kind_counts(instruction)
    forced: dict[int, str] = {}  # start part index -> kit id decided by the goal evidence

    def kind_classes(kind: str) -> list[str]:
        return [k for k in _ALL_CLASSES if k.startswith(kind)]

    # 1. Every filled seat holds one of the parts that moved; which one, and so its kit id, comes from the start
    #    parts' own evidence among the classes that physically fit the seat (any bolt that fits a bore, any nut
    #    that fits a pocket: "the smaller nut in the largest pocket" is a legal task), with a small head start
    #    for the seat's own size. Only parts that moved are candidates (when any moved).
    def seen_whole(i: int) -> bool:
        """Some view shows the part whole. A fragment (cut by the image border in every view, or seen by one
        camera only and touching the border, the robot or the fixture there) can be a piece of another part: it
        may fill a seat the goal views show filled, but it is no evidence for a goal nobody sees ("on a bolt")."""
        f = list(parts[i]["views"].values())
        return not (all(x.get("edge") for x in f) or (len(f) == 1 and f[0].get("touch")))

    def n_distinct(idx) -> int:
        """How many parts these are, at least. A part seen whole counts once. Fragments seen by different
        cameras can be pieces of ONE part: a standing bolt outside the wrist view is one cut blob in each side
        view, and the two don't triangulate."""
        frag = collections.Counter(v for i in idx if not seen_whole(i) for v in parts[i]["views"])
        return sum(1 for i in idx if seen_whole(i)) + max(frag.values(), default=0)

    cand = sorted(moved) if moved else list(range(len(parts)))
    # More parts moved than there are filled seats and tray blobs, and a bolt stayed where it was: one part went
    # ON that bolt, and only a washer can. It joins the assignment as a destination of its own, so the washer
    # is not taken for a nut's pocket (washer M33 and nut M36 look alike from above).
    items = {v: G.tray_items(imgs[v], gcams[v], fx, v, ex.get(v) | G.seat_block_mask(gcams[v], targets, ex[v].shape))
             for v in gcams}
    n_tray = len(G.read_tray(items, []))
    stay_bolt0 = [i for i in range(len(parts)) if i not in moved and not parts[i].get("unexplained")
                  and max(parts[i]["ll"], key=parts[i]["ll"].get).startswith("bolt")]
    seat_targets = list(targets)
    if moved and stay_bolt0 and n_distinct(moved) > len(seat_targets) + n_tray:
        targets = targets + [{"kit_id": "washer_m33", "seat": "", "on": "bolt", "pose": "", "conf": 0.7,
                              "allowed": kind_classes("washer"), "pseudo": True}]
    from scipy.optimize import linear_sum_assignment

    def scores(i, t):
        own = G.SEAT_CLASS.get(t["seat"], "")
        return {c: parts[i]["ll"][c] + (G.SEAT_PRIOR if c == own and not t.get("over") else 0.0)
                - (G.ODD_KIND_PENALTY if t["seat"] in G.HEX_AF and not c.startswith("nut") else 0.0)
                - (G.ODD_KIND_PENALTY if t.get("over") and not c.startswith("washer") else 0.0)
                + (TEXT_KIND_BONUS if c.split("_")[0] in counts else 0.0)
                for c in t["allowed"] if c in parts[i]["ll"]}

    def assign(tgts):
        # Which part for which destination: by what each part LOSES against its own best class (a part seen by
        # three cameras has a lower total than one seen by one; a border-cut fragment fits everything a little),
        # and a fragment only when no whole part fits.
        cost = np.array([[-(max(scores(i, t).values(), default=-1e6) - max(parts[i]["ll"].values()))
                          + (0.0 if seen_whole(i) else FRAGMENT_PENALTY) for t in tgts] for i in cand])
        pairs = [(cand[a_], tgts[j]) for a_, j in zip(*linear_sum_assignment(cost))]
        # a part is only taken for a seat it can plausibly be in (else the seat's part was not seen at the start)
        return [(i, t) for i, t in pairs
                if max(scores(i, t).values()) >= max(parts[i]["ll"].values())
                - (WASHER_ON_BOLT_MARGIN if t.get("pseudo") else SEAT_MAX_LOSS)
                and not (t.get("pseudo") and not seen_whole(i))]

    if targets and cand:
        pairs = assign(targets)
        if len(targets) > len(seat_targets) and not any(t.get("pseudo") for _, t in pairs):
            targets = seat_targets  # no moved part is washer-like enough: the seats alone, undisturbed
            pairs = assign(targets) if targets else []
        if pairs:  # one of each kit part per scene: the assigned parts get distinct classes
            cmat = np.array([[-scores(i, t).get(c, -1e6) for c in _ALL_CLASSES] for i, t in pairs])
            for r_, c_ in zip(*linear_sum_assignment(cmat)):
                i, t = pairs[r_]
                if _ALL_CLASSES[c_] in t["allowed"]:
                    forced[int(i)] = t["kit_id"] = _ALL_CLASSES[c_]
    pseudo = [t for t in targets if t.get("pseudo")]
    targets = [t for t in targets if not t.get("pseudo")]
    for t in pseudo:  # the washer on a bolt: keep it only if a moved part took it; its bolt = the nearest that stayed
        i = next((i for i, c in forced.items() if c == t["kit_id"] and c.startswith("washer")
                  and not any(o["kit_id"] == c for o in targets)), None)
        if i is None:
            continue
        j = min(stay_bolt0, key=lambda j: float(np.linalg.norm(np.asarray(parts[j]["xy"]) - parts[i]["xy"])))
        t["on"] = max(kind_classes("bolt"), key=lambda c: parts[j]["ll"][c])
        t.pop("pseudo")
        targets.append(t)
    for t in targets:  # a bolt through a part lying over the same bore: on = that part
        if t.get("on") == "under":
            t["on"] = next((o["kit_id"] for o in targets if o.get("over") and o["seat"] == t["seat"]), "")
    # 2. The other parts that moved went to the tray, onto another part or elsewhere on the table. Their kit id:
    #    the start part's own evidence, with a tie-break for the kinds the instruction names and the seats (and
    #    the clearly identified stay-put parts) haven't used up.
    left = dict(counts)
    for c in forced.values():
        k = c.split("_")[0]
        if left.get(k, 0) > 0:
            left[k] -= 1
    for i, p in enumerate(parts):  # parts that stayed put and clearly are of a named kind use it up too (a decoy
        if moved and i not in moved and i not in forced:  # bolt, the bolt a washer goes on)
            best = max(p["ll"], key=p["ll"].get)
            k = best.split("_")[0]
            other = max((v for c, v in p["ll"].items() if c.split("_")[0] != k), default=-np.inf)
            if left.get(k, 0) > 0 and p["ll"][best] - other >= 6.0:
                left[k] -= 1
    kinds = {k for k, n in left.items() if n > 0} or set(counts)
    bonus = {c: TEXT_KIND_BONUS for c in _ALL_CLASSES if c.split("_")[0] in kinds}
    rest = [i for i in sorted(moved) if i not in forced] if moved else [i for i in range(len(parts)) if i not in forced]
    on_bolt_part = None
    votes = {}
    if box_detector is not None and any(items.values()):
        for v, its in items.items():
            boxes = box_detector.detect(imgs[v])
            for it in its:
                bx = _match_box(it["uv"], boxes)
                if bx is not None and bx["conf"] >= 0.5:
                    votes[id(it)] = (bx["cls"], bx["conf"])
    tray = G.read_tray(items, [parts[i] for i in rest], bonus, votes, taken=set(forced.values()))
    stay_bolt = [i for i in range(len(parts)) if i not in moved and i not in forced and not parts[i].get("unexplained")
                 and max(parts[i]["ll"], key=parts[i]["ll"].get).startswith("bolt")]
    if moved and len(tray) + sum(1 for i in forced if i in moved) < n_distinct(moved) and rest and stay_bolt:
        # Fewer parts in the tray than parts that moved, and a bolt that stayed where it was: the missing one
        # sits ON that bolt, and only a washer can (a nut does not drop over a thread). Keep the most
        # washer-like moved part out of the tray assignment.
        def washerness(i):
            w = max(parts[i]["ll"][c] for c in kind_classes("washer"))
            return w - max(v for c, v in parts[i]["ll"].items() if not c.startswith("washer"))
        w_i = max(rest, key=washerness)
        if washerness(w_i) > -WASHER_ON_BOLT_MARGIN and seen_whole(w_i):
            keep = [i for i in rest if i != w_i]
            tray = G.read_tray(items, [parts[i] for i in keep], bonus, votes, taken=set(forced.values()))
            for t in tray:
                if t.get("pool_index") is not None:
                    t["pool_index"] = rest.index(keep[t["pool_index"]])
            on_bolt_part = w_i
    for t in tray:
        if t.get("pool_index") is not None:
            forced[rest[t["pool_index"]]] = t["kit_id"]
    targets += tray
    unplaced = [i for i in rest if i not in forced] if moved else []
    for i in unplaced:  # moved, but neither in a seat nor seen in the tray: still a goal part, class by evidence
        free_cls = [c for c in _ALL_CLASSES if c not in forced.values()] or _ALL_CLASSES
        if i == on_bolt_part:
            free_cls = [c for c in free_cls if c.startswith("washer")] or kind_classes("washer")
        forced[i] = max(free_cls, key=lambda c: parts[i]["ll"][c] + bonus.get(c, 0.0))
    pose = G.instruction_pose(instruction)
    for t in targets:
        if t["seat"] == "tray" and t["kit_id"].startswith("bolt") and pose:
            t["pose"] = pose
    # 3. Moved parts with no seat and no tray blob: they sit on another part or somewhere else on the table.
    #    A new blob in the goal views (no start part there) is a table destination; a ring-shaped part (washer,
    #    nut) with a bolt that stayed put went ON that bolt (the instruction breaks the tie when it says so).
    cf, sf = math.cos(fx["yaw"]), math.sin(fx["yaw"])

    def on_fixture(g) -> bool:
        dx, dy = g[0] - fx["pos"][0], g[1] - fx["pos"][1]
        return abs(cf * dx + sf * dy) < 0.14 and abs(-sf * dx + cf * dy) < 0.13

    new_spots = [g for g in goal_table if not on_fixture(g)
                 and all(float(np.linalg.norm(np.asarray(p["xy"]) - g)) > 0.03 for p in parts)]
    # A "moved" part whose blob is still within 6 cm of where it started has not moved: its blob changed because
    # something was put ON it (a washer around a standing bolt). It is the base, not a goal part.
    bases = []
    for i in list(unplaced):
        near = [g for g in new_spots if float(np.linalg.norm(g - np.asarray(parts[i]["xy"]))) < 0.06]
        if near and i != on_bolt_part:
            unplaced.remove(i)
            moved.discard(i)
            forced.pop(i, None)
            bases.append(i)
            new_spots = [g for g in new_spots if not any(g is n for n in near)]
    stay_bolts = [i for i in range(len(parts)) if i not in moved and i not in forced
                  and max(parts[i]["ll"], key=parts[i]["ll"].get).startswith("bolt")]
    for i in unplaced:
        # The engine's goals end in a seat (tray, bore, pocket) or ON a part; a moved part with neither a seat
        # nor a tray blob is a washer on a bolt that stayed put. (A part merely moved elsewhere on the table is
        # not a goal the engine has: no "table" target.)
        cls = forced[i]
        if cls.startswith("washer") and (bases or stay_bolts) and seen_whole(i):
            j = min(bases or stay_bolts, key=lambda j: float(np.linalg.norm(np.asarray(parts[j]["xy"]) - parts[i]["xy"])))
            base_cls = max((c for c in _ALL_CLASSES if c.startswith("bolt")), key=lambda c: parts[j]["ll"][c])
            targets.append({"kit_id": cls, "seat": "", "on": base_cls, "pose": "", "conf": 0.7})
    if not moved and G.washer_on_bolt_asked(instruction) and not any(t["kit_id"].startswith("washer") for t in targets):
        def best(prefix):  # no goal evidence at all (e.g. no goal views): the instruction alone
            c = kind_classes(prefix)
            return max(c, key=lambda k: max((_softmax_score(p["ll"], k) for p in parts), default=0.0))
        targets.append({"kit_id": best("washer"), "seat": "", "on": best("bolt"), "pose": "", "conf": 0.5})
    return G.order_targets(targets, instruction), forced, moved


SEAT_MAX_LOSS = 25.0  # a part may lose this much log-likelihood, at most, by taking a seat's class
FRAGMENT_PENALTY = 4.0  # handicap (log-likelihood) of a border-cut / single-view touching blob for a destination
WASHER_ON_BOLT_MARGIN = 6.0  # how far from washer-like (log-likelihood) the part put on a bolt may be
TEXT_KIND_BONUS = 8.0  # tie-break (log-likelihood) for a moved part's classes of the kinds the instruction names


PROMOTE_MAX_LOSS = 6.0
GOAL_KITS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33")
STAYED_PENALTY = 8.0  # log-likelihood handicap of a goal-kit class for a part that did not move (see label_parts)


def label_parts(parts: list[dict], forced: dict[int, str], instruction: str = "",
                moved: set[int] | None = None) -> list[str]:
    """Kit id per start part: what the goal evidence decided (forced), else its most likely class. A part that
    stayed where it was while others moved is clutter or a decoy: the engine's clutter is the small kit (nuts and
    washers M12-M20), so the goal kit's classes (bolts, nuts M24+, washer M33) carry a handicap for it (a decoy
    bolt is clear enough to keep its class; a nut M20 that only looks a little like a bolt M16 stays a nut).
    Then the instruction's kinds must be there (as many as it implies): the parts that fit a missing kind best
    are relabelled to their best class of that kind (a leaning bolt read as a nut when the text names a bolt)."""
    from . import classical_goals as G

    labels: list[str | None] = [forced.get(i) for i in range(len(parts))]
    adj = {}
    for i, p in enumerate(parts):
        if i in forced:
            continue
        ll = p["ll"]
        if moved and i not in moved and STAYED_PENALTY:
            ll = {c: v - (STAYED_PENALTY if c in GOAL_KITS else 0.0) for c, v in ll.items()}
        if p.get("unexplained"):  # never a goal-kit part: a phantom "bolt_m30x100" would become "the larger bolt"
            ll = {c: v - (1e6 if c in GOAL_KITS else 0.0) for c, v in ll.items()}
        adj[i] = ll
    # The kit has ONE of each part (no scene of 1365 has a kit id twice): the parts that fit some class share
    # the classes one-to-one (Hungarian); blobs that fit nothing (fragments, merged blobs) just take their best.
    clean = [i for i in adj if not parts[i].get("unexplained")]
    free_cls = [c for c in _ALL_CLASSES if c not in forced.values()]
    if clean and free_cls:
        from scipy.optimize import linear_sum_assignment

        cost = np.array([[-adj[i][c] for c in free_cls] for i in clean])
        for r_, c_ in zip(*linear_sum_assignment(cost)):
            labels[clean[r_]] = free_cls[c_]
    for i in adj:
        if labels[i] is None:
            labels[i] = max(adj[i], key=adj[i].get)
    for kind, need in G.instruction_kind_counts(instruction).items():
        have = sum(lab.split("_")[0] == kind for lab in labels)
        classes = [c for c in _ALL_CLASSES if c.startswith(kind)]
        while have < need and classes:
            free = [i for i in range(len(parts)) if i not in forced and labels[i].split("_")[0] != kind]
            if not free:
                break
            # the part that loses least by becoming this kind; with goal views the parts that moved are already
            # dealt with, so only a near-tie may flip (else a clutter nut would turn into "the other bolt")
            loss = lambda i: max(parts[i]["ll"].values()) - max(parts[i]["ll"][c] for c in classes)  # noqa: E731
            i = min(free, key=loss)
            if moved is not None and loss(i) > PROMOTE_MAX_LOSS:
                break
            unused = [c for c in classes if c not in labels] or classes
            labels[i] = max(unused, key=lambda c: parts[i]["ll"][c])
            forced = {**forced, i: labels[i]}
            have += 1
    return labels


# ------------------------------------------------------------------ entry point


def detect(images: dict[str, np.ndarray], goal_images: dict[str, np.ndarray] | None, joint_pos,
           side_cams: dict[str, Camera] | None = None, part_views: tuple[str, ...] = ("wrist", "right", "left"),
           box_detector=None, instruction: str = "") -> tuple[dict[str, list[tuple]], dict[str, list[tuple]], dict]:
    """images / goal_images: view -> HxWx3 RGB (float 0..1 or uint8). Returns (dets, gdets, info) in the
    keypoint network's format for estimator.scene_from_detections.
    - Fixture from the wrist view; side cameras calibrated on it (silhouette fit from the nominal poses in
      side_cams); the fixture's keypoints are emitted in every calibrated view, so the estimator's PnP
      recovers the same side cameras.
    - Parts from the wrist and right views, fused, classes jointly with the goal's needs.
    - Targets from the goal wrist + calibrated side views (perception/classical_goals.py): every occupied
      bore / pocket (bolt, nut, washer over a hole, bolt through a washer), tray parts, standing pose and washer
      on a bolt from the instruction, in the instruction's order; info["targets"], written into the
      SceneEstimate by refine_scene.
    - box_detector (optional, e.g. perception.w3joe_detector.get()): its boxes vote on every blob's class and
      name the tray parts of the goal view."""
    if side_cams is None:
        from .estimator import NOMINAL_SIDE as side_cams  # noqa: N811
    cam = wrist_camera(joint_pos)
    grip = gripper_mask()
    dets: dict[str, list[tuple]] = {v: [] for v in images}
    info: dict = {}
    fx = fit_fixture_wrist(images["wrist"], cam, exclude=grip) if "wrist" in images else None
    info["fixture"] = fx
    cams: dict[str, Camera] = {"wrist": cam}
    used_side = {v: side_cams[v] for v in ("left", "right") if v in side_cams}
    if fx is not None:
        dets["wrist"] += fixture_detections(fx, cam)
        for v in part_views:
            if v == "wrist" or v not in images or v not in side_cams:
                continue
            cal = calibrate_side(images[v], side_cams[v], fx)
            if cal is not None and cal[1] < 0.35:
                cams[v] = used_side[v] = cal[0]
                dets[v] += fixture_detections(fx, cal[0])
    views = {}
    for v in part_views:
        if v in images and v in cams:
            ex = gripper_mask(dilate=6) if v == "wrist" else robot_mask(cams[v], joint_pos)
            views[v] = start_parts(images[v], cams[v], exclude=ex, view=v)
    parts = fuse_parts(views, cams)
    left_blobs: list[dict] | None = views.get("left")
    if left_blobs is None and "left" in images and fx is not None and "left" in side_cams and parts:
        cal = calibrate_side(images["left"], side_cams["left"], fx)
        if cal is not None and cal[1] < 0.35:
            cams["left"] = cal[0]
            left_blobs = start_parts(images["left"], cams["left"], exclude=robot_mask(cams["left"], joint_pos),
                                     view="left")
    if left_blobs is not None and "left" in cams:
        measure_heights(parts, left_blobs, cams["left"])
        add_height_votes(parts)
    boxes_by_view: dict[str, list[dict]] = {}
    if box_detector is not None:
        boxes_by_view = {v: box_detector.detect(images[v]) for v in views}
        add_box_votes(parts, boxes_by_view)
    gdets: dict[str, list[tuple]] = {}  # targets go straight into the SceneEstimate (refine_scene), not via detections
    targets: list[dict] = []
    forced: dict[int, str] = {}
    moved: set[int] | None = None  # None: no goal views to tell
    if goal_images and "wrist" in goal_images:
        targets, forced, moved = read_goal_targets(goal_images, parts, cams, fx, joint_pos, box_detector,
                                                   instruction, side_cams)
    info["targets"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in t.items()
                        if k in ("kit_id", "seat", "on", "pose", "conf", "order", "point")} for t in targets]
    labels = label_parts(parts, forced, instruction, moved)
    info["forced"] = {int(i): c for i, c in forced.items()}
    info["moved"] = None if moved is None else sorted(int(i) for i in moved)
    info["part_ll"] = [{c: round(float(v), 2) for c, v in p["ll"].items()} for p in parts]
    info["part_h"] = [None if "h" not in p or p.get("h_cut") else round(float(p["h"]), 4) for p in parts]
    for v, d in part_detections(parts, labels, cams).items():
        dets.setdefault(v, []).extend(d)
    info["parts"] = [(lab, sorted(p["views"]), [round(float(x), 3) for x in p["xy"]]) for lab, p in zip(labels, parts)]
    big_nuts = [(p, lab) for p, lab in zip(parts, labels) if lab in NUT_DIMS]
    if big_nuts and left_blobs is not None:
        if True:
            left = left_blobs
            info["nuts3d"] = [n for n in (nut_pose_3d(p, lab, cams, left) for p, lab in big_nuts) if n is not None]
            if box_detector is not None and any(n["state"] == "on_edge" for n in info["nuts3d"]):
                kp_boxes = {v: box_detector.detect(images[v]) for v in ("left", "right") if v in cams and v in images}
                for n in info["nuts3d"]:
                    if n["state"] != "on_edge":
                        continue
                    k = nut_keypoint_fit(n["xy"], n["kit_id"], {v: cams[v] for v in kp_boxes}, kp_boxes)
                    if k is None:
                        continue
                    # state stays with the top height (overruling it with err_flat vs err_edge was no better)
                    n.update(axis=k["axis"], axis_from="keypoints")
    for p, lab in zip(parts, labels):  # the detector's bolt keypoints (1 head top, 2 tip) settle head vs tip
        if not lab.startswith("bolt") or not boxes_by_view:
            continue
        for v, f in p["views"].items():
            b = _match_box(f["uv"], [b for b in boxes_by_view.get(v, []) if b["cls"].startswith("bolt")
                                     and b.get("kpts") is not None])
            if b is None:
                continue
            hk = b["kpts"][1]
            dh = float(np.hypot(*(np.asarray(f["head_uv"]) - hk)))
            dt = float(np.hypot(*(np.asarray(f["tip_uv"]) - hk)))
            if abs(dh - dt) > 3.0:
                f["head_vote"] = 1 if dh < dt else -1
    info["bolts3d"] = [b for b in (bolt_pose_3d(p, lab, cams) for p, lab in zip(parts, labels) if lab.startswith("bolt"))
                       if b is not None]
    return dets, gdets, info
