from __future__ import annotations
import math
from dataclasses import asdict, dataclass, field
import numpy as np
from .geometry import Camera, triangulate
from .schema import CHANNELS, PART_CLASSES
FIXTURE_LOCAL = {'block_top0': (-0.026, -0.115, 0.115), 'block_top1': (0.125, -0.115, 0.115), 'block_top2': (-0.026, 0.115, 0.115), 'block_top3': (0.125, 0.115, 0.115), 'tray_top0': (-0.125, -0.115, 0.06), 'tray_top1': (0.125, -0.115, 0.06), 'tray_top2': (-0.125, 0.115, 0.06), 'tray_top3': (0.125, 0.115, 0.06), 'seat_tray': (-0.0735, 0.0, 0.004), 'seat_bore_m24': (0.0072, 0.086, 0.115), 'seat_bore_m16': (0.0072, 0.0035, 0.115), 'seat_bore_m30': (0.0072, -0.0825, 0.115), 'seat_hex_m30': (0.07735, 0.0775, 0.115), 'seat_hex_m36': (0.07735, -0.005, 0.115), 'seat_hex_m24': (0.07735, -0.0825, 0.115)}
SEATS = {k[len('seat_'):]: v for k, v in FIXTURE_LOCAL.items() if k.startswith('seat_')}
PART_CENTRE_Z = {'bolt_m16x50': {'lying': 0.0102, 'leaning': 0.0316}, 'bolt_m24x70': {'lying': 0.0155, 'leaning': 0.0451}, 'bolt_m30x100': {'lying': 0.0196, 'leaning': 0.0624, 'standing': 0.0593}, 'nut_m12': {'flat': 0.0053}, 'nut_m16': {'flat': 0.0073}, 'nut_m20': {'flat': 0.0089}, 'nut_m24': {'flat': 0.0107, 'on_edge': 0.0179}, 'nut_m30': {'flat': 0.0127, 'on_edge': 0.0229}, 'nut_m36': {'flat': 0.0154, 'on_edge': 0.0274}, 'washer_m12': {'flat': 0.0012}, 'washer_m16': {'flat': 0.0015}, 'washer_m20': {'flat': 0.0015}, 'washer_m33': {'flat': 0.0025}}

@dataclass
class PartEstimate:
    kit_id: str
    pos: list[float]
    axis: list[float]
    state: str
    conf: float
    keypoints: dict[str, list[float]] = field(default_factory=dict)

@dataclass
class SceneEstimate:
    fixture: dict | None
    parts: list[PartEstimate]
    seats: dict[str, list[float]]
    cameras: dict[str, dict]
    targets: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

def _mj_to_cv(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    import cv2
    r_cv = cam.R @ np.diag([1.0, -1.0, -1.0])
    r_wc = r_cv.T
    rvec, _ = cv2.Rodrigues(r_wc)
    return (rvec.reshape(3, 1).astype(np.float64), (-r_wc @ cam.pos).reshape(3, 1).astype(np.float64))

def calibrate_camera(prior: Camera, xyz: np.ndarray, uv: np.ndarray, min_points: int=6) -> tuple[Camera, float]:
    import cv2
    xyz, uv = (np.asarray(xyz, np.float64), np.asarray(uv, np.float64))
    if len(xyz) < min_points:
        return (prior, float('nan'))
    rvec, tvec = _mj_to_cv(prior)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(xyz, uv, prior.K, None, rvec.copy(), tvec.copy(), useExtrinsicGuess=True, reprojectionError=4.0, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) < min_points:
        return (prior, float('nan'))
    idx = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(xyz[idx], uv[idx], prior.K, None, rvec, tvec)
    r_wc, _ = cv2.Rodrigues(rvec)
    r_cv = r_wc.T
    cam = Camera(-r_cv @ tvec.ravel(), r_cv @ np.diag([1.0, -1.0, -1.0]), prior.fovy, prior.width, prior.height)
    proj, _ = cam.project(xyz[idx])
    return (cam, float(np.sqrt(np.mean(np.sum((proj - uv[idx]) ** 2, axis=1)))))

def triangulate_views(dets: dict[str, list[tuple]], cams: dict[str, Camera], max_err_px: float=6.0) -> dict[int, list[tuple[np.ndarray, float]]]:
    from scipy.optimize import linear_sum_assignment
    views = [v for v in ('left', 'right', 'wrist') if v in dets and v in cams]
    out: dict[int, list[tuple[np.ndarray, float]]] = {}
    if len(views) < 2:
        return out
    a, b = (views[0], views[1])
    by = {v: {} for v in views}
    for v in views:
        for ch, u, vv, s in dets[v]:
            by[v].setdefault(ch, []).append((np.array([u, vv]), s))
    for ch in set(by[a]) & set(by[b]):
        pa, pb = (by[a][ch], by[b][ch])
        cost = np.full((len(pa), len(pb)), 1000000.0)
        pts = {}
        for i, (ua, sa) in enumerate(pa):
            for j, (ub, sb) in enumerate(pb):
                x = triangulate([cams[a], cams[b]], [ua, ub])
                ea = np.linalg.norm(cams[a].project(x[None])[0][0] - ua)
                eb = np.linalg.norm(cams[b].project(x[None])[0][0] - ub)
                cost[i, j] = max(ea, eb)
                pts[i, j] = (x, min(sa, sb))
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] <= max_err_px:
                out.setdefault(ch, []).append(pts[i, j])
    return out

def fit_fixture(points: dict[str, np.ndarray]) -> dict | None:
    names = [n for n in points if n in FIXTURE_LOCAL]
    if len(names) < 2:
        return None
    local = np.array([FIXTURE_LOCAL[n][:2] for n in names])
    world = np.array([np.asarray(points[n])[:2] for n in names])
    lc, wc = (local.mean(0), world.mean(0))
    h = (local - lc).T @ (world - wc)
    yaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    c, s = (math.cos(yaw), math.sin(yaw))
    rot = np.array([[c, -s], [s, c]])
    t = wc - rot @ lc
    resid = np.linalg.norm(world - (local @ rot.T + t), axis=1)
    return {'pos': [float(t[0]), float(t[1]), 0.0], 'yaw': yaw, 'residual_mm': float(resid.max() * 1000), 'points': len(names)}

def _best_fixture_dets(dets: list[tuple]) -> dict[str, np.ndarray]:
    best: dict[str, tuple[float, np.ndarray]] = {}
    for ch, u, v, s in dets:
        group, name = CHANNELS[ch]
        if group == 'fixture' and (name not in best or s > best[name][0]):
            best[name] = (s, np.array([u, v], float))
    return {k: uv for k, (_, uv) in best.items()}

def fixture_from_wrist(dets: list[tuple], wrist: Camera) -> dict | None:
    from .geometry import ray_plane
    pts = {n: ray_plane(wrist, uv, FIXTURE_LOCAL[n][2]) for n, uv in _best_fixture_dets(dets).items()}
    return fit_fixture(pts)

def _fixture_world(x: float, y: float, yaw: float, names: list[str]) -> np.ndarray:
    c, s = (math.cos(yaw), math.sin(yaw))
    loc = np.array([FIXTURE_LOCAL[n] for n in names])
    return np.stack([x + c * loc[:, 0] - s * loc[:, 1], y + s * loc[:, 0] + c * loc[:, 1], loc[:, 2]], axis=1)

def fit_fixture_views(dets: dict[str, list[tuple]], cams: dict[str, Camera], init: dict | None, f_scale_px: float=3.0) -> dict | None:
    from scipy.optimize import least_squares
    obs = [(cams[v], n, uv) for v in dets if v in cams for n, uv in _best_fixture_dets(dets[v]).items()]
    if init is None or len(obs) < 3:
        return init
    names = [n for _, n, _ in obs]

    def resid(p):
        w = _fixture_world(p[0], p[1], p[2], names)
        r = []
        for i, (cam, _, uv) in enumerate(obs):
            proj, _ = cam.project(w[i:i + 1])
            r.extend(proj[0] - uv)
        return np.asarray(r)
    x0 = np.array([init['pos'][0], init['pos'][1], init['yaw']])
    sol = least_squares(resid, x0, loss='soft_l1', f_scale=f_scale_px, x_scale=[0.01, 0.01, 0.01])
    r = sol.fun.reshape(-1, 2)
    return {'pos': [float(sol.x[0]), float(sol.x[1]), 0.0], 'yaw': float(sol.x[2]), 'reproj_px': float(np.median(np.linalg.norm(r, axis=1))), 'points': len(obs)}

def calibrate_from_fixture(prior: Camera, dets: list[tuple], fixture: dict, extra: tuple[np.ndarray, np.ndarray] | None=None) -> tuple[Camera, float]:
    best = _best_fixture_dets(dets)
    names = list(best)
    if not names:
        return (prior, float('nan'))
    xyz = _fixture_world(fixture['pos'][0], fixture['pos'][1], fixture['yaw'], names)
    uv = np.array([best[n] for n in names])
    if extra is not None and len(extra[0]):
        xyz, uv = (np.vstack([xyz, extra[0]]), np.vstack([uv, extra[1]]))
    return calibrate_camera(prior, xyz, uv, min_points=6)

def parts_from_wrist(dets: dict[str, list[tuple]], cams: dict[str, Camera], max_px: float=10.0) -> list[PartEstimate]:
    from .geometry import ray_plane
    wrist = cams['wrist']
    sides = [v for v in cams if v != 'wrist' and v in dets]
    by_view: dict[str, dict[int, list[np.ndarray]]] = {}
    for v in sides + ['wrist']:
        for ch, u, vv, s in dets.get(v, []):
            by_view.setdefault(v, {}).setdefault(ch, []).append(np.array([u, vv, s]))
    parts = []
    for cls, kps in PART_CLASSES.items():
        heights = PART_CENTRE_Z.get(cls)
        if not heights:
            continue
        ch_c = CHANNELS.index((cls, 'centre'))
        for det in by_view.get('wrist', {}).get(ch_c, []):
            uv, score = (det[:2], float(det[2]))
            best = None
            for pose, z in heights.items():
                p = ray_plane(wrist, uv, z)
                errs = []
                for v in sides:
                    proj, ok = cams[v].project(p[None])
                    cands = by_view.get(v, {}).get(ch_c, [])
                    if ok[0] and cands:
                        errs.append(min((np.linalg.norm(c[:2] - proj[0]) for c in cands)))
                err = float(np.mean([min(e, 3 * max_px) for e in errs])) if errs else max_px
                key = (err, z)
                if best is None or key < best[0]:
                    best = (key, pose, z, p)
            (err, _), pose, z, centre = best
            kp = {'centre': centre}
            for name in kps:
                if name == 'centre':
                    continue
                cands = by_view.get('wrist', {}).get(CHANNELS.index((cls, name)), [])
                near = [c for c in cands if np.linalg.norm(c[:2] - uv) < 80]
                if near:
                    c = min(near, key=lambda c: np.linalg.norm(c[:2] - uv))
                    kp[name] = ray_plane(wrist, c[:2], z)
            if cls.startswith('bolt') and 'head' in kp and ('tip' in kp):
                axis = kp['head'] - kp['tip']
            else:
                axis = np.array([0.0, 0.0, 1.0])
            n = np.linalg.norm(axis)
            parts.append(PartEstimate(cls, centre.tolist(), (axis / n if n > 1e-09 else axis).tolist(), pose, score * (1.0 if err < max_px else 0.5), {k: v.tolist() for k, v in kp.items()}))
    return parts
TRAY_LOCAL = ((-0.125, -0.026), (-0.115, 0.115))

def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-09), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))

def targets_from_goal(gdets: dict[str, list[tuple]], gcams: dict[str, Camera], fixture: dict, max_px: float=10.0, min_score: float=0.5, wrist_alone_score: float=0.8) -> list[dict]:
    from .geometry import ray_plane
    seats = {k: v for k, v in seat_positions(fixture).items() if k != 'tray'}
    votes: dict[tuple[str, str], float] = {}
    views_for: dict[tuple[str, str], set] = {}
    for view, dets in gdets.items():
        cam = gcams.get(view)
        if cam is None:
            continue
        axes = {}
        for seat, xyz in seats.items():
            lo, hi = (np.array([xyz[0], xyz[1], xyz[2] - 0.03]), np.array([xyz[0], xyz[1], xyz[2] + 0.08]))
            (a, b), ok = cam.project(np.stack([lo, hi]))
            if ok.any():
                axes[seat] = (a, b)
        for ch, u, v, s in dets:
            group, _ = CHANNELS[ch]
            if group not in PART_CLASSES or not axes:
                continue
            seat, d = min(((k, _seg_dist(np.array([u, v]), a, b)) for k, (a, b) in axes.items()), key=lambda kd: kd[1])
            if d < max_px:
                votes[group, seat] = votes.get((group, seat), 0.0) + s
                views_for.setdefault((group, seat), set()).add(view)
    out = []
    for seat in sorted({s for _, s in votes}):
        cands = [(c, v) for (c, s), v in votes.items() if s == seat and (len(views_for[c, s]) >= 2 or ('wrist' in views_for[c, s] and v >= wrist_alone_score))]
        if cands:
            cls, score = max(cands, key=lambda cv: cv[1])
            if score >= min_score:
                out.append({'kit_id': cls, 'seat': seat, 'conf': score})
    if 'wrist' in gdets and 'wrist' in gcams:
        c, s_ = (math.cos(fixture['yaw']), math.sin(fixture['yaw']))
        x0, y0 = fixture['pos'][:2]
        (xa, xb), (ya, yb) = TRAY_LOCAL
        for ch, u, v, s in gdets['wrist']:
            group, name = CHANNELS[ch]
            if group not in PART_CLASSES or name != 'centre' or s < min_score:
                continue
            z = SEATS['tray'][2] + min(PART_CENTRE_Z.get(group, {'': 0.01}).values())
            p = ray_plane(gcams['wrist'], np.array([u, v]), z)
            lx = c * (p[0] - x0) + s_ * (p[1] - y0)
            ly = -s_ * (p[0] - x0) + c * (p[1] - y0)
            if xa <= lx <= xb and ya <= ly <= yb:
                out.append({'kit_id': group, 'seat': 'tray', 'conf': float(s)})
    return out

def seat_positions(fixture: dict) -> dict[str, list[float]]:
    c, s = (math.cos(fixture['yaw']), math.sin(fixture['yaw']))
    x0, y0 = fixture['pos'][:2]
    return {k: [x0 + c * v[0] - s * v[1], y0 + s * v[0] + c * v[1], v[2]] for k, v in SEATS.items()}

def part_state(kit_id: str, axis: np.ndarray) -> str:
    tilt = math.degrees(math.acos(min(1.0, abs(float(axis[2])))))
    if kit_id.startswith('bolt'):
        if tilt > 75:
            return 'lying'
        if tilt < 15:
            return 'upright' if axis[2] > 0 else 'head_down'
        return 'leaning'
    return 'lying' if tilt < 15 else 'on_edge' if tilt > 75 else 'tilted'

def parts_from_points(tri: dict[int, list[tuple[np.ndarray, float]]]) -> list[PartEstimate]:
    parts = []
    for cls, kps in PART_CLASSES.items():
        ch = {k: CHANNELS.index((cls, k)) for k in kps}
        centres = tri.get(ch['centre'], [])
        for xyz, score in centres:
            kp = {'centre': xyz}
            for name in kps:
                if name == 'centre':
                    continue
                cands = tri.get(ch[name], [])
                if cands:
                    best = min(cands, key=lambda c: np.linalg.norm(c[0] - xyz))
                    if np.linalg.norm(best[0] - xyz) < 0.08:
                        kp[name] = best[0]
            if cls.startswith('bolt') and 'head' in kp and ('tip' in kp):
                axis = kp['head'] - kp['tip']
            elif 'face_a' in kp and 'face_b' in kp:
                axis = kp['face_a'] - kp['face_b']
            else:
                axis = np.array([0.0, 0.0, 1.0])
            n = np.linalg.norm(axis)
            axis = axis / n if n > 1e-06 else np.array([0.0, 0.0, 1.0])
            parts.append(PartEstimate(cls, xyz.tolist(), axis.tolist(), part_state(cls, axis), float(score), {k: v.tolist() for k, v in kp.items()}))
    return parts

def estimate_scene(dets: dict[str, list[tuple]], cams: dict[str, Camera]) -> SceneEstimate:
    tri = triangulate_views(dets, cams)
    fx_pts = {}
    for ch, found in tri.items():
        group, name = CHANNELS[ch]
        if group == 'fixture' and found:
            fx_pts[name] = max(found, key=lambda f: f[1])[0]
    fixture = fit_fixture(fx_pts)
    return SceneEstimate(fixture, parts_from_points(tri), seat_positions(fixture) if fixture else {}, {k: {'pos': c.pos.tolist(), 'R': c.R.tolist(), 'fovy': c.fovy} for k, c in cams.items()})
