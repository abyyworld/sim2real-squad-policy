from __future__ import annotations
import numpy as np
from .estimator import FIXTURE_NOMINAL, MIN_WRIST_FIXTURE_POINTS, NOMINAL_SIDE
from .fk import wrist_camera
from .geometry import Camera, ray_plane
from .scene import PART_CENTRE_Z, calibrate_from_fixture, fixture_from_wrist
from .schema import CHANNELS, INDEX, PART_CLASSES
CENTRE = {INDEX[c, 'centre']: c for c in PART_CLASSES}

def cameras(dets: dict[str, list[tuple]], joint_pos, real: bool=False) -> dict[str, Camera]:
    wrist = wrist_camera(joint_pos)
    if real:
        from .real_mode import fixture_and_cameras
        return fixture_and_cameras(dets, wrist, NOMINAL_SIDE, FIXTURE_NOMINAL, MIN_WRIST_FIXTURE_POINTS)[1]
    fx = fixture_from_wrist(dets.get('wrist', []), wrist)
    if fx is None or fx.get('points', 0) < MIN_WRIST_FIXTURE_POINTS:
        fx = dict(FIXTURE_NOMINAL)
    cams = {'wrist': wrist}
    for v in ('left', 'right'):
        cams[v], _ = calibrate_from_fixture(NOMINAL_SIDE[v], dets.get(v, []), fx)
    return cams

def _spots(peaks: list[tuple], px: float) -> list[list[tuple]]:
    out: list[list[tuple]] = []
    for p in sorted(peaks, key=lambda p: -p[3]):
        for s in out:
            if (s[0][1] - p[1]) ** 2 + (s[0][2] - p[2]) ** 2 <= px * px:
                s.append(p)
                break
        else:
            out.append([p])
    return out

def _side_support(cls: str, xyz: np.ndarray, views: list[str], cams: dict, dets: dict, px: float, skip: str='') -> float:
    ch = INDEX[cls, 'centre']
    total = 0.0
    for v in views:
        if v == skip or v not in dets:
            continue
        uv, ok = cams[v].project(xyz[None])
        if not ok[0]:
            continue
        best = max((s for c, u, w, s in dets[v] if c == ch and (u - uv[0, 0]) ** 2 + (w - uv[0, 1]) ** 2 <= px * px), default=0.0)
        total += best
    return total
WASHER_DIMS = {'washer_m12': (0.024, 0.013, 0.0025), 'washer_m16': (0.03, 0.017, 0.003), 'washer_m20': (0.037, 0.021, 0.003), 'washer_m33': (0.06, 0.034, 0.005)}

def face_gaps(xyz, dets: dict[str, list[tuple]], cams: dict, reach_m: float=0.045) -> list[dict]:
    c = np.asarray(xyz, float)
    out = []
    for view, d in dets.items():
        cam = cams.get(view)
        if cam is None:
            continue
        pts = np.stack([c, c + [0, 0, 0.005], c - [0, 0, 0.005], c + [0.01, 0, 0], c + [0, 0.01, 0]])
        uv, ok = cam.project(pts)
        if not ok.all():
            continue
        v_px = float(np.linalg.norm(uv[1] - uv[2])) / 10.0
        h_px = 0.5 * float(np.linalg.norm(uv[3] - uv[0]) + np.linalg.norm(uv[4] - uv[0])) / 10.0
        reach = max(1000.0 * reach_m * max(h_px, v_px), 10.0)
        faces: dict[str, dict[str, tuple]] = {}
        for ch, u, w, sc in d:
            cls, name = CHANNELS[ch]
            if name in ('face_a', 'face_b') and cls.split('_')[0] in ('nut', 'washer'):
                dist = float(np.hypot(u - uv[0, 0], w - uv[0, 1]))
                if dist <= reach and (name not in faces.setdefault(cls, {}) or dist < faces[cls][name][3]):
                    faces[cls][name] = (u, w, sc, dist)
        pairs = [(min(f['face_a'][2], f['face_b'][2]), cls, f) for cls, f in faces.items() if len(f) == 2]
        if not pairs:
            continue
        sc, cls, f = max(pairs, key=lambda x: x[0])
        out.append({'view': view, 'cls': cls, 'px': round(float(np.hypot(f['face_a'][0] - f['face_b'][0], f['face_a'][1] - f['face_b'][1])), 2), 'v_px_mm': round(v_px, 4), 'h_px_mm': round(h_px, 4), 'score': round(float(sc), 3)})
    return out

def fit_views(xyz0: np.ndarray, obs: list[tuple], z: float, iters: int=4) -> tuple[np.ndarray, float]:
    p = np.array([float(xyz0[0]), float(xyz0[1]), float(z)])

    def res(q: np.ndarray) -> np.ndarray:
        out = []
        for cam, uv in obs:
            pr, ok = cam.project(q[None])
            out += [pr[0, 0] - uv[0], pr[0, 1] - uv[1]] if ok[0] else [0.0, 0.0]
        return np.asarray(out, float)
    for _ in range(iters):
        r = res(p)
        J = np.stack([(res(p + d) - r) / 0.0001 for d in (np.array([0.0001, 0, 0]), np.array([0, 0.0001, 0]))], axis=1)
        try:
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)) or np.linalg.norm(step) > 0.2:
            break
        p[:2] += step
        if np.linalg.norm(step) < 1e-05:
            break
    r = res(p)
    return (p, float(np.sqrt(np.mean(r ** 2))))

def triangulate(obs: list[tuple], x0: np.ndarray, iters: int=6) -> tuple[np.ndarray, float]:
    p = np.asarray(x0, float).copy()

    def res(q: np.ndarray) -> np.ndarray:
        out = []
        for cam, uv in obs:
            pr, ok = cam.project(q[None])
            out += [pr[0, 0] - uv[0], pr[0, 1] - uv[1]] if ok[0] else [0.0, 0.0]
        return np.asarray(out, float)
    for _ in range(iters):
        r = res(p)
        J = np.stack([(res(p + d) - r) / 0.0001 for d in np.eye(3) * 0.0001], axis=1)
        try:
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)) or np.linalg.norm(step) > 0.3:
            break
        p += step
        if np.linalg.norm(step) < 1e-05:
            break
    r = res(p)
    return (p, float(np.sqrt(np.mean(r ** 2))))

def far_bolt_pose(cls: str, centre: np.ndarray, views: list[str], cams: dict, dets: dict, px: float=8.0, any_class: bool=False) -> dict | None:
    try:
        from .classical import BOLT_CENTRE_FRAC, BOLT_HEAD_H, BOLT_LEN, BOLT_SHAPE
    except Exception:
        return None
    if cls not in BOLT_LEN:
        return None
    L = BOLT_LEN[cls]
    ends: dict[str, list[tuple]] = {'head': [], 'tip': []}
    for v in views:
        cam = cams.get(v)
        if cam is None or v not in dets:
            continue
        pr, ok = cam.project(np.stack([centre, centre + [0.01, 0, 0], centre + [0, 0.01, 0], centre + [0, 0, 0.01]]))
        if not ok.all():
            continue
        scale = max((float(np.linalg.norm(pr[i] - pr[0])) for i in (1, 2, 3))) / 0.01
        reach = 1.3 * L * scale + px
        peaks = {n: [(u, w, sc) for ch, u, w, sc in dets[v] if (CHANNELS[ch] == (cls, n) or (any_class and CHANNELS[ch][1] == n and CHANNELS[ch][0].startswith('bolt'))) and (u - pr[0, 0]) ** 2 + (w - pr[0, 1]) ** 2 <= reach ** 2] for n in ('head', 'tip')}
        best = None
        for h in peaks['head']:
            for t in peaks['tip']:
                mid = np.array(h[:2]) + BOLT_CENTRE_FRAC * (np.array(t[:2]) - np.array(h[:2]))
                d = float(np.linalg.norm(mid - pr[0]))
                if d <= px and (best is None or d < best[0]):
                    best = (d, h, t)
        if best is not None:
            ends['head'].append((cam, best[1][:2]))
            ends['tip'].append((cam, best[2][:2]))
    if not ends['head']:
        return None
    zs = 0.5 * BOLT_HEAD_H[cls]
    shapes = {'standing': (zs, zs + L, 0.0)}
    for st in ('lying', 'leaning'):
        if st in BOLT_SHAPE.get(cls, {}):
            zh, zt = BOLT_SHAPE[cls][st]
            shapes[st] = (zh, zt, float(np.sqrt(max(L ** 2 - (zt - zh) ** 2, 0.0))))

    def ends3(st: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zh, zt, plan = shapes[st]
        return (np.array([q[0], q[1], zh]), np.array([q[0] + plan * np.cos(q[2]), q[1] + plan * np.sin(q[2]), zt]))

    def res(st: str, q: np.ndarray) -> np.ndarray:
        h3, t3 = ends3(st, q)
        out = []
        for (cam, uvh), (_, uvt) in zip(ends['head'], ends['tip']):
            pr, ok = cam.project(np.stack([h3, t3]))
            out += [pr[0, 0] - uvh[0], pr[0, 1] - uvh[1], pr[1, 0] - uvt[0], pr[1, 1] - uvt[1]] if ok.all() else [50.0] * 4
        return np.asarray(out, float)
    fits = {}
    for st, (zh, zt, plan) in shapes.items():
        best = None
        for yaw0 in [0.0] if st == 'standing' else np.arange(8) * np.pi / 4:
            q = np.array([centre[0] - BOLT_CENTRE_FRAC * plan * np.cos(yaw0), centre[1] - BOLT_CENTRE_FRAC * plan * np.sin(yaw0), yaw0])
            nfree = 2 if st == 'standing' else 3
            for _ in range(8):
                r = res(st, q)
                J = np.stack([(res(st, q + d) - r) / 0.0001 for d in (np.eye(3) * 0.0001)[:nfree]], axis=1)
                try:
                    step = np.linalg.lstsq(J, -r, rcond=None)[0]
                except np.linalg.LinAlgError:
                    break
                if not np.all(np.isfinite(step)) or np.linalg.norm(step[:2]) > 0.2:
                    break
                q[:nfree] += step
                if np.linalg.norm(step) < 1e-05:
                    break
            rms = float(np.sqrt(np.mean(res(st, q) ** 2)))
            if best is None or rms < best[0]:
                best = (rms, q.copy())
        fits[st] = best
    order = sorted(fits, key=lambda k: fits[k][0])
    state, (rms, q) = (order[0], fits[order[0]])
    one = len(ends['head']) == 1
    if rms > (0.3 if one else 0.5) * px or (len(order) > 1 and fits[order[1]][0] < (2.5 if one else 1.5) * rms + (1.0 if one else 0.5)):
        return None
    head, tip = ends3(state, q)
    if np.linalg.norm(head[:2] - centre[:2]) > 1.2 * L + 0.03:
        return None
    full = BOLT_HEAD_H[cls] + BOLT_DIMS[cls][0]
    if state == 'standing':
        c, axis = (np.array([head[0], head[1], 0.5 * full]), np.array([0.0, 0.0, -1.0]))
    else:
        c, axis = (head + BOLT_CENTRE_FRAC * (tip - head), head - tip)
        if state == 'lying':
            c[2] = PART_CENTRE_Z.get(cls, {}).get('lying', c[2])
            axis = np.array([axis[0], axis[1], 0.0])
        elif 'leaning' in PART_CENTRE_Z.get(cls, {}):
            c[2] = PART_CENTRE_Z[cls]['leaning']
    n = float(np.linalg.norm(axis))
    if n < 1e-09:
        return None
    return {'state': state, 'head': head, 'tip': tip, 'axis': axis / n, 'centre': c, 'rms': rms}

def bolt_by_length(centre_uv, dets: dict[str, list[tuple]], cams: dict, current: str, mode: str='safe', fit_m: float=0.011, side_px: float=12.0, reach_px: float=150.0) -> tuple[str, tuple, tuple] | None:
    try:
        from .classical import BOLT_CENTRE_FRAC, BOLT_HEAD_H, BOLT_LEN, BOLT_SHAPE
    except Exception:
        return None
    wrist = dets.get('wrist', [])
    cam = cams['wrist']
    c = np.asarray(centre_uv, float)
    is_kp = lambda ch, name: CHANNELS[ch][1] == name and CHANNELS[ch][0].startswith('bolt')
    heads = [(u, v, sc) for ch, u, v, sc in wrist if is_kp(ch, 'head')]
    tips = [(u, v, sc) for ch, u, v, sc in wrist if is_kp(ch, 'tip')]
    pair = None
    for h in heads:
        dh = np.array(h[:2]) - c
        if not 2.0 < np.linalg.norm(dh) <= reach_px:
            continue
        for t in tips:
            dt = np.array(t[:2]) - c
            if not 2.0 < np.linalg.norm(dt) <= reach_px or dh @ dt >= 0:
                continue
            ht = np.array(t[:2]) - np.array(h[:2])
            off = abs(ht[0] * dh[1] - ht[1] * dh[0]) / max(float(np.linalg.norm(ht)), 1e-06)
            if off > 6.0:
                continue
            score = h[2] + t[2] - 0.02 * off
            if pair is None or score > pair[0]:
                pair = (score, h, t)
    if pair is None:
        return None
    _, h, t = pair
    side = {v: {n: [(u, w) for ch, u, w, _ in d if is_kp(ch, n)] for n in ('head', 'tip', 'centre')} for v, d in dets.items() if v != 'wrist' and v in cams}
    fit: dict[tuple[str, str], tuple[float, int]] = {}
    for kit, poses in BOLT_SHAPE.items():
        poses = {'standing': (0.5 * BOLT_HEAD_H[kit], 0.5 * BOLT_HEAD_H[kit] + BOLT_LEN[kit]), **poses}
        for pose, (zh, zt) in poses.items():
            head3, tip3 = (ray_plane(cam, np.array(h[:2]), zh), ray_plane(cam, np.array(t[:2]), zt))
            r = abs(float(np.linalg.norm(head3 - tip3)) - BOLT_LEN[kit])
            if r > fit_m:
                continue
            n = 0
            if mode == 'side':
                pts = {'head': head3, 'tip': tip3, 'centre': head3 + BOLT_CENTRE_FRAC * (tip3 - head3)}
                for v, peaks in side.items():
                    for name, p3 in pts.items():
                        uv, ok = cams[v].project(p3[None])
                        if ok[0] and any(((u - uv[0, 0]) ** 2 + (w - uv[0, 1]) ** 2 <= side_px ** 2 for u, w in peaks[name])):
                            n += 1
            fit[kit, pose] = (r, n)
    if not fit:
        return None
    cur = [v for (k, _), v in fit.items() if k == current]
    if not cur:
        lying = [k for k, pose in fit if pose == 'lying']
        if len(lying) == 1:
            return (lying[0], h, t)
    if mode == 'side':
        best = max(fit, key=lambda k: (fit[k][1], -fit[k][0]))
        if best[0] != current and fit[best][1] >= 3 and (fit[best][1] - max((v[1] for v in cur), default=0) >= 2):
            return (best[0], h, t)
    return None

def refine(dets: dict[str, list[tuple]], joint_pos, spot_px: float=8.0, side_px: float=12.0, min_votes: float=0.5, merge_m: float=0.03, virtual: bool=True, dup_m: float=0.025, real: bool=False, metric: bool | str=False, info: dict | None=None, two_view: bool | None=None, far_pose: bool | None=None, far_class: bool | None=None, wrist_veto: bool | None=None, veto_v_max: float=230.0) -> dict[str, list[tuple]]:
    import os
    if two_view is None:
        two_view = os.environ.get('RC_NET_TWOVIEW', '1') not in ('0', 'off')
    if far_pose is None:
        far_pose = os.environ.get('RC_NET_FARPOSE', '1') not in ('0', 'off')
    if wrist_veto is None:
        wrist_veto = os.environ.get('RC_NET_WRISTVETO', '1') not in ('0', 'off')
    if far_class is None:
        far_class = os.environ.get('RC_NET_FARCLASS', '0') not in ('0', 'off', '')
    far_pose = bool(far_pose and two_view)
    cams = cameras(dets, joint_pos, real)
    if info is not None:
        info['wrist_cam'] = cams['wrist']
    sides = [v for v in ('left', 'right') if v in dets]
    wrist = dets.get('wrist', [])
    keep_other = [p for p in wrist if p[0] not in CENTRE]
    new_wrist: list[tuple] = []
    placed: list[np.ndarray] = []
    for spot in _spots([p for p in wrist if p[0] in CENTRE], spot_px):
        best = None
        for ch, u, v, s in spot:
            cls = CENTRE[ch]
            for z in PART_CENTRE_Z.get(cls, {'': 0.01}).values():
                xyz = ray_plane(cams['wrist'], np.array([u, v]), z)
                votes = s + _side_support(cls, xyz, sides, cams, dets, side_px)
                if best is None or votes > best[0]:
                    best = (votes, (ch, u, v, s), xyz)
        if best[0] >= min_votes:
            ch, u, v, s = best[1]
            if metric and CENTRE[ch].startswith('bolt'):
                fix = bolt_by_length((u, v), dets, cams, CENTRE[ch], mode=metric if isinstance(metric, str) else 'safe', side_px=side_px)
                if fix is not None:
                    kit, h, t = fix
                    if info is not None:
                        info.setdefault('relabelled', []).append((CENTRE[ch], kit))
                    best = (best[0], (INDEX[kit, 'centre'], u, v, s), ray_plane(cams['wrist'], np.array([u, v]), min(PART_CENTRE_Z[kit].values())))
                    keep_other += [(INDEX[kit, 'head'], h[0], h[1], h[2]), (INDEX[kit, 'tip'], t[0], t[1], t[2])]
            new_wrist.append(best[1])
            placed.append(best[2])
    if virtual:
        placed_cls = [CENTRE[p[0]] for p in new_wrist]
        for view in sides:
            other = [v for v in sides if v != view]
            for spot in _spots([p for p in dets[view] if p[0] in CENTRE], spot_px):
                su, sv = (spot[0][1], spot[0][2])
                dup = False
                for xyz, cls in zip(placed, placed_cls):
                    uv, ok = cams[view].project(xyz[None])
                    if ok[0] and (uv[0, 0] - su) ** 2 + (uv[0, 1] - sv) ** 2 <= (2.5 * side_px) ** 2 and any((CENTRE[ch].split('_')[0] == cls.split('_')[0] for ch, *_ in spot)):
                        dup = True
                        break
                if dup:
                    continue
                best = None
                for ch, u, v, s in spot:
                    cls = CENTRE[ch]
                    for z in sorted(PART_CENTRE_Z.get(cls, {'': 0.01}).values()):
                        xyz = ray_plane(cams[view], np.array([u, v]), z)
                        if not (np.all(np.isfinite(xyz)) and 0.0 < -cams['wrist'].to_cam(xyz[None])[0, 2]):
                            continue
                        votes = s + _side_support(cls, xyz, other, cams, dets, side_px)
                        if best is None or votes > best[0] + 1e-06:
                            best = (votes, ch, xyz, (u, v))
                if best is None or best[0] < min_votes:
                    continue
                if wrist_veto:
                    uvw, okw = cams['wrist'].project(np.asarray(best[2], float)[None])
                    fam = CENTRE[best[1]].split('_')[0]
                    if okw[0] and 40.0 <= uvw[0, 0] <= 600.0 and (30.0 <= uvw[0, 1] <= veto_v_max) and (not any((CHANNELS[c][0].split('_')[0] == fam and (u2 - uvw[0, 0]) ** 2 + (v2 - uvw[0, 1]) ** 2 <= 30.0 ** 2 for c, u2, v2, _ in dets.get('wrist', []) if CHANNELS[c][0] in PART_CLASSES))):
                        if info is not None:
                            info.setdefault('vetoed', []).append([float(x) for x in best[2]])
                        continue
                if two_view:
                    cands = []
                    for z in sorted(PART_CENTRE_Z.get(CENTRE[best[1]], {'': float(best[2][2])}).values()):
                        start = ray_plane(cams[view], np.array(best[3]), z)
                        if not np.all(np.isfinite(start)):
                            continue
                        obs = [(cams[view], best[3])]
                        for ov in other:
                            pr, ok = cams[ov].project(start[None])
                            near = [(float((u2 - pr[0, 0]) ** 2 + (v2 - pr[0, 1]) ** 2), (u2, v2)) for c2, u2, v2, _ in dets[ov] if c2 == best[1]] if ok[0] else []
                            near = [x for x in near if x[0] <= (2.0 * side_px) ** 2]
                            if near:
                                obs.append((cams[ov], min(near)[1]))
                        if len(obs) > 1:
                            fit, rms = fit_views(start, obs, z)
                            if np.all(np.isfinite(fit)) and rms <= side_px and (np.linalg.norm(fit[:2] - start[:2]) <= 0.08):
                                cands.append((rms, fit))
                    if cands:
                        best = (best[0], best[1], min(cands, key=lambda c: c[0])[1], best[3])
                    pose = None
                    if far_pose and CENTRE[best[1]].startswith('bolt'):
                        try:
                            pose = far_bolt_pose(CENTRE[best[1]], best[2], [view, *other], cams, dets)
                            if far_class:
                                fits = {k: far_bolt_pose(k, best[2], [view, *other], cams, dets, any_class=True) for k in ('bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100')}
                                fits = {k: f for k, f in fits.items() if f is not None}
                                if fits:
                                    k_best = min(fits, key=lambda k: fits[k]['rms'])
                                    own = fits.get(CENTRE[best[1]])
                                    if k_best != CENTRE[best[1]] and (own is None or own['rms'] > 2.0 * fits[k_best]['rms'] + 1.0):
                                        if info is not None:
                                            info.setdefault('relabelled', []).append((CENTRE[best[1]], k_best))
                                        best = (best[0], INDEX[k_best, 'centre'], best[2], best[3])
                                        pose = fits[k_best]
                        except Exception:
                            pose = None
                        if pose is None or np.linalg.norm(pose['centre'][:2] - best[2][:2]) > 0.05:
                            pose = None
                        else:
                            pose['centre'] = np.array([best[2][0], best[2][1], pose['centre'][2]])
                            best = (best[0], best[1], pose['centre'], best[3])
                    if info is not None and pose is not None:
                        info.setdefault('side_pose', []).append({k: v.tolist() if hasattr(v, 'tolist') else v for k, v in pose.items()})
                if any((np.linalg.norm(best[2][:2] - p[:2]) < merge_m for p in placed)):
                    continue
                uv, _ = cams['wrist'].project(best[2][None])
                if info is not None:
                    info.setdefault('side_only', []).append([float(x) for x in best[2]])
                new_wrist.append((best[1], float(uv[0, 0]), float(uv[0, 1]), min(best[0] / (1 + len(other)), 1.0)))
                placed.append(best[2])
                placed_cls.append(CENTRE[best[1]])
    order = sorted(range(len(new_wrist)), key=lambda i: -new_wrist[i][3])
    kept: list[int] = []
    for i in order:
        fam = CENTRE[new_wrist[i][0]].split('_')[0]
        if any((CENTRE[new_wrist[j][0]].split('_')[0] == fam and np.linalg.norm(placed[i][:2] - placed[j][:2]) < dup_m for j in kept)):
            continue
        kept.append(i)
    return {**dets, 'wrist': keep_other + [new_wrist[i] for i in sorted(kept)]}

def goal_changes(start: dict[str, list[tuple]], goal: dict[str, list[tuple]], px: float=8.0) -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = {}
    for view, gd in goal.items():
        if view not in start:
            out[view] = list(gd)
            continue
        sd = [(CHANNELS[c][0].split('_')[0], CHANNELS[c][1], u, v) for c, u, v, _ in start[view] if CHANNELS[c][0] in PART_CLASSES]
        keep = []
        for d in gd:
            group, name = CHANNELS[d[0]]
            if group in PART_CLASSES:
                fam = group.split('_')[0]
                if any((f == fam and n == name and ((u - d[1]) ** 2 + (v - d[2]) ** 2 <= px * px) for f, n, u, v in sd)):
                    continue
            keep.append(d)
        out[view] = keep
    return out

def classical_targets(images: dict, goal_images: dict, joint_pos, instruction: str='') -> list[dict] | None:
    _CLASSICAL.clear()
    if not goal_images:
        return None
    try:
        from .classical import detect
        cdets, cgdets, info = detect(images, goal_images, joint_pos, NOMINAL_SIDE, instruction=instruction)
    except Exception as exc:
        print(f"[net_post] classical goal reader failed ({exc!r}): keeping the network's targets", flush=True)
        return None
    try:
        from .classical import refine_scene
        from .estimator import scene_from_detections
        _CLASSICAL['parts'] = list(refine_scene(scene_from_detections(cdets, cgdets, joint_pos), info).parts)
    except Exception as exc:
        print(f'[net_post] classical scene not built ({exc!r}): no second opinion on kit ids', flush=True)
    if 'targets' not in info:
        return None
    return [{k: t[k] for k in ('kit_id', 'seat', 'on', 'pose', 'conf', 'order') if k in t} for t in info['targets']]
_CLASSICAL: dict = {}

def _conf_bin(c) -> int:
    return 0 if c is None or c < 0.5 else 1 if c < 0.8 else 2 if c < 0.9 else 3

def fuse_classical(scene, info: dict | None=None, table: str | dict='v3', classical_parts: list | None=None, near_m: float=0.03, margin: float=0.1):
    cparts = _CLASSICAL.get('parts') if classical_parts is None else classical_parts
    if not cparts:
        return scene
    if isinstance(table, str):
        try:
            from .fuse_table import TABLES
            table = TABLES[table]['all']
        except Exception as exc:
            print(f'[net_post] no fusion table {table!r} ({exc!r}): kit ids left as the network read them', flush=True)
            return scene
    cam = (info or {}).get('wrist_cam')
    for p in scene.parts:
        near = [(float(np.hypot(p.pos[0] - q.pos[0], p.pos[1] - q.pos[1])), q) for q in cparts]
        d, q = min(near, key=lambda x: x[0])
        if d > near_m or q.kit_id == p.kit_id or q.kit_id not in PART_CENTRE_Z:
            continue
        pn = table.get(f'n|{p.kit_id}|{_conf_bin(p.conf)}', 0.5)
        pc = table.get(f'c|{q.kit_id}|{_conf_bin(q.conf)}', 0.5)
        if pc <= pn + margin:
            continue
        heights = PART_CENTRE_Z[q.kit_id]
        same_family = q.kit_id.split('_')[0] == p.kit_id.split('_')[0]
        state = p.state if p.state in heights else q.state if q.state in heights else min(heights, key=heights.get)
        z = heights[state]
        if cam is not None:
            r = np.asarray(p.pos, float) - cam.pos
            pos = cam.pos + r * ((z - cam.pos[2]) / r[2])
        else:
            pos = np.array([p.pos[0], p.pos[1], z])
        p.fused_from = p.kit_id
        p.kit_id, p.pos, p.state = (q.kit_id, [float(v) for v in pos], state)
        if not (same_family and p.kit_id.startswith('bolt')):
            p.keypoints = {}
            p.axis = [0.0, 0.0, 1.0] if state == 'flat' else list(q.axis)
    return scene

def standing_or_leaning(p, cam, frac: float=0.45) -> str | None:
    try:
        from .classical import BOLT_HEAD_H, BOLT_LEN, BOLT_SHAPE
    except Exception:
        return None
    kit, kp = (p.kit_id, p.keypoints or {})
    if p.state not in ('leaning', 'standing') or kit not in BOLT_LEN or 'leaning' not in BOLT_SHAPE.get(kit, {}) or ('head' not in kp) or ('tip' not in kp):
        return None

    def at(pt, z: float) -> np.ndarray:
        r = np.asarray(pt, float) - cam.pos
        return cam.pos + r * ((z - cam.pos[2]) / r[2])
    zh = 0.5 * BOLT_HEAD_H[kit]
    head, tip = (at(kp['head'], zh), at(kp['tip'], zh + BOLT_LEN[kit]))
    lh, lt = BOLT_SHAPE[kit]['leaning']
    lean_plan = float(np.sqrt(max(BOLT_LEN[kit] ** 2 - (lt - lh) ** 2, 0.0)))
    state = 'standing' if float(np.hypot(*head[:2] - tip[:2])) <= frac * lean_plan else 'leaning'
    if state == p.state:
        return state
    if state == 'standing':
        c = at(kp.get('centre', p.pos), 0.5 * (BOLT_HEAD_H[kit] + BOLT_DIMS[kit][0]))
        p.pos = [float(c[0]), float(c[1]), float(c[2])]
        p.axis = [0.0, 0.0, -1.0]
    else:
        c = at(kp.get('centre', p.pos), PART_CENTRE_Z.get(kit, {}).get('leaning', p.pos[2]))
        p.pos = [float(c[0]), float(c[1]), float(c[2])]
        a = at(kp['head'], lh) - at(kp['tip'], lt)
        n = float(np.linalg.norm(a))
        if n > 1e-09:
            p.axis = (a / n).tolist()
    p.state = state
    return state

def drop_bolt_echoes(parts: list, near_m: float=0.008) -> list:

    def seg_d(c, a, b) -> float:
        ab = b[:2] - a[:2]
        t = float(np.clip((c[:2] - a[:2]) @ ab / max(float(ab @ ab), 1e-09), 0.0, 1.0))
        return float(np.linalg.norm(c[:2] - (a[:2] + t * ab)))
    bolts = [p for p in parts if p.kit_id.startswith('bolt')]
    drop: set[int] = set()
    for p in bolts:
        for q in bolts:
            if p is q or id(p) in drop or id(q) in drop or (p.kit_id == q.kit_id):
                continue
            kq = q.keypoints or {}
            if 'head' not in kq or 'tip' not in kq:
                continue
            if seg_d(np.asarray(p.pos, float), np.asarray(kq['head'], float), np.asarray(kq['tip'], float)) <= near_m:
                weaker = p if (p.conf, BOLT_DIMS.get(p.kit_id, (0,))[0]) < (q.conf, BOLT_DIMS.get(q.kit_id, (0,))[0]) else q
                drop.add(id(weaker))
    return [p for p in parts if id(p) not in drop]

def finish(scene, info: dict | None, low_conf: float=0.5, near_m: float=0.015, standing: bool | None=None, dedupe_bolts: bool | None=None):
    import os
    side_only = [np.asarray(x, float) for x in (info or {}).get('side_only', [])]
    cam = (info or {}).get('wrist_cam')
    if standing is None:
        standing = os.environ.get('RC_NET_STANDING', '1') not in ('0', 'off')
    if dedupe_bolts is None:
        dedupe_bolts = os.environ.get('RC_NET_BOLTDEDUP', '0') not in ('0', 'off', '')
    if dedupe_bolts:
        scene.parts = drop_bolt_echoes(scene.parts)
    poses = (info or {}).get('side_pose', [])
    for p in scene.parts:
        xy = np.asarray(p.pos[:2], float)
        p.guess = bool(p.conf < low_conf or any((np.linalg.norm(xy - s[:2]) <= near_m for s in side_only)))
        if standing and cam is not None and p.kit_id.startswith('bolt'):
            standing_or_leaning(p, cam)
        if p.guess and p.kit_id.startswith('bolt') and poses:
            near = min(poses, key=lambda q: np.linalg.norm(xy - np.asarray(q['centre'][:2])))
            if np.linalg.norm(xy - np.asarray(near['centre'][:2])) <= 2.0 * near_m:
                p.state, p.axis = (near['state'], [float(v) for v in near['axis']])
                p.pos = [float(v) for v in near['centre']]
                p.keypoints = {**(p.keypoints or {}), 'head': list(near['head']), 'tip': list(near['tip']), 'centre': list(near['centre'])}
    return scene
_GOAL_CACHE: dict = {}

def prepare(found: dict[str, list[tuple]], threshold: float, joint_pos, min_votes: float=0.8, goal_key=None, home_tol: float=0.03) -> tuple[dict[str, list[tuple]], dict[str, list[tuple]]]:
    from .fk import GOAL_Q
    from .model import filter_detections
    scene = {k[2:]: v for k, v in found.items() if k.startswith('s/')}
    goal = {k[2:]: filter_detections(v, threshold) for k, v in found.items() if k.startswith('g/')}
    gdets = _GOAL_CACHE.get(goal_key) if goal_key is not None else None
    if gdets is None and goal:
        at_home = float(np.max(np.abs(np.asarray(joint_pos, float)[:6] - np.asarray(GOAL_Q, float)[:6]))) <= home_tol
        ref = {v: d for v, d in scene.items() if v != 'wrist' or at_home}
        gdets = goal_changes(ref, goal)
        if goal_key is not None:
            if len(_GOAL_CACHE) >= 8:
                _GOAL_CACHE.pop(next(iter(_GOAL_CACHE)))
            _GOAL_CACHE[goal_key] = gdets
    dets = refine({v: filter_detections(d, threshold) for v, d in scene.items()}, joint_pos, min_votes=min_votes)
    return (dets, gdets or {})
NUT_DIMS = {'nut_m12': (0.018, 0.0108), 'nut_m16': (0.024, 0.0148), 'nut_m20': (0.03, 0.018), 'nut_m24': (0.036, 0.0215), 'nut_m30': (0.046, 0.0256), 'nut_m36': (0.055, 0.031)}
BOLT_DIMS = {'bolt_m16x50': (0.05, 0.01, 0.024, 0.016), 'bolt_m24x70': (0.07, 0.015, 0.036, 0.024), 'bolt_m30x100': (0.1, 0.0187, 0.046, 0.03)}

def measure_kit(kit: str, state: str, kp: dict[str, np.ndarray], cam: Camera, nuts: bool=False) -> dict | None:

    def at(pt: np.ndarray, z: float) -> np.ndarray:
        r = np.asarray(pt, float) - cam.pos
        return cam.pos + r * ((z - cam.pos[2]) / r[2])
    res: dict[str, tuple[float, float]] = {}
    if kit.startswith('nut') and nuts:
        for k, (af, th) in NUT_DIMS.items():
            if state == 'flat' and 'centre' in kp and ('flat' in kp):
                d = float(np.linalg.norm(at(kp['flat'], th / 2) - at(kp['centre'], th / 2)))
                res[k] = (abs(d - af / 2), d)
            elif state == 'on_edge' and 'face_a' in kp and ('face_b' in kp):
                d = float(np.linalg.norm(at(kp['face_a'], af / 2) - at(kp['face_b'], af / 2)))
                res[k] = (abs(d - th), d)
    elif kit.startswith('bolt') and state == 'lying' and ('head' in kp) and ('tip' in kp):
        for k, (length, hh, af, dia) in BOLT_DIMS.items():
            d = float(np.linalg.norm(at(kp['head'], af / 2) - at(kp['tip'], dia / 2)))
            res[k] = (abs(d - (length + hh / 2)), d)
    if len(res) < 2:
        return None
    order = sorted(res, key=lambda k: res[k][0])
    return {'kit': order[0], 'err_mm': round(1000 * res[order[0]][0], 2), 'margin_mm': round(1000 * (res[order[1]][0] - res[order[0]][0]), 2), 'mm': round(1000 * res[order[0]][1], 2)}

def look(estimator, image: np.ndarray, joint_pos, hint_xy=None, kit_id: str | None=None, max_dist: float=0.1, min_votes: float=0.5, still_m: float=0.012, face_margin_m: float=0.004) -> list[dict]:
    from .scene import parts_from_wrist
    cam = wrist_camera(joint_pos)
    raw = estimator.detect({'wrist': image})
    dets = refine(raw, joint_pos, min_votes=min_votes, virtual=False)
    out = []
    for p in parts_from_wrist({'wrist': dets['wrist']}, {'wrist': cam}):
        if kit_id and p.kit_id.split('_')[0] != kit_id.split('_')[0]:
            continue
        kit = kit_id or p.kit_id
        c = np.asarray(p.pos, float)
        d = c - cam.pos
        by_state = {st: (cam.pos + d * ((z - cam.pos[2]) / d[2])).tolist() for st, z in sorted(PART_CENTRE_Z.get(kit, {p.state: c[2]}).items(), key=lambda kv: kv[1])}
        state, pos = next(iter(by_state.items()))
        state_known = len(by_state) == 1
        if hint_xy is not None:
            near = min(by_state.items(), key=lambda kv: np.hypot(kv[1][0] - hint_xy[0], kv[1][1] - hint_xy[1]))
            if np.hypot(near[1][0] - hint_xy[0], near[1][1] - hint_xy[1]) <= still_m:
                state, pos = near
                state_known = True
        dist = float(np.hypot(pos[0] - hint_xy[0], pos[1] - hint_xy[1])) if hint_xy is not None else 0.0
        if hint_xy is not None and dist > max_dist:
            continue
        kp = {k: np.asarray(v, float) for k, v in p.keypoints.items()}

        def at(pt: np.ndarray, z: float) -> np.ndarray:
            r = pt - cam.pos
            return cam.pos + r * ((z - cam.pos[2]) / r[2])
        state_from = 'hint' if state_known and len(by_state) > 1 else 'only' if len(by_state) == 1 else 'default'
        state_faces = None
        if kit in NUT_DIMS and 'flat' in by_state and ('on_edge' in by_state) and ('face_a' in kp) and ('face_b' in kp):
            af, th = NUT_DIMS[kit]
            d_flat = min(float(np.linalg.norm((at(kp['face_a'], th) - at(kp['face_b'], 0.0))[:2])), float(np.linalg.norm((at(kp['face_a'], 0.0) - at(kp['face_b'], th))[:2])))
            d_edge = float(np.linalg.norm((at(kp['face_a'], af / 2) - at(kp['face_b'], af / 2))[:2]))
            r_flat, r_edge = (d_flat, abs(d_edge - th))
            if abs(r_flat - r_edge) >= face_margin_m:
                measured = state_faces = 'flat' if r_flat < r_edge else 'on_edge'
                state, pos, state_known, state_from = (measured, by_state[measured], True, 'faces')
        axis_by_state = {st: [0.0, 0.0, 0.0] for st in by_state}
        if kit.startswith('bolt'):
            if 'head' in kp and 'tip' in kp:
                try:
                    from .classical import BOLT_SHAPE
                except Exception:
                    BOLT_SHAPE = {}
                for st in by_state:
                    zh, zt = BOLT_SHAPE.get(kit, {}).get(st, (kp['head'][2], kp['tip'][2]))
                    a = at(kp['head'], zh) - at(kp['tip'], zt)
                    n = float(np.linalg.norm(a))
                    if n > 1e-09:
                        axis_by_state[st] = (a / n).tolist()
        else:
            flat_axis = None
            if 'face_a' in kp and 'face_b' in kp:
                a = kp['face_a'] - kp['face_b']
                a[2] = 0.0
                n = float(np.linalg.norm(a))
                flat_axis = (a / n).tolist() if n > 1e-09 else None
            for st in by_state:
                axis_by_state[st] = [0.0, 0.0, 1.0] if st == 'flat' else flat_axis or [0.0, 0.0, 0.0]
        out.append({'kit_id': kit, 'seen_as': p.kit_id, 'pos': pos, 'state': state, 'state_known': state_known, 'state_from': state_from, 'state_faces': state_faces, 'pos_by_state': by_state, 'conf': min(2.0 * float(p.conf), 1.0), 'axis': axis_by_state.get(state, [0.0, 0.0, 0.0]), 'axis_by_state': axis_by_state, 'dist': dist, 'measured': measure_kit(kit, state, kp, cam)})
    out.sort(key=lambda r: (r['dist'], -r['conf']))
    return out
