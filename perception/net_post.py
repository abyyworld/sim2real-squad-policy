"""Multi-view post-processing of the keypoint network's detections, before estimator.scene_from_detections.

The network fires several part classes at one spot (similar sizes look alike) and the estimator makes one
part per WRIST 'centre' detection, so (a) extra, wrongly sized parts appear and (b) parts the wrist camera
can't see at the start are never placed, even when a side camera sees them. This fixes both, keeping the
estimator untouched:

1. Cameras as the estimator builds them: wrist from FK, fixture from the wrist, side cameras calibrated on it.
2. Class vote per wrist spot: wrist 'centre' peaks of all part classes within `spot_px` form one spot. Each
   candidate class scores its wrist peak plus, in each side view, its best same-class centre peak near the
   projection of the spot's 3D point at one of the class's resting heights (best height). The winner keeps
   its centre peak; the other classes' centre peaks there are dropped. Spots whose winner scores below
   `min_votes` are dropped as noise.
3. Side-only parts: side 'centre' spots whose table point (at the class's lowest resting height) is more than
   `merge_m` from every wrist part get the same vote over the side views and, if they pass, a virtual wrist
   detection: that 3D point projected into the wrist camera (it may lie outside the image: the estimator
   only intersects its ray with the resting planes), as perception/classical.py does for its own blobs.
"""

from __future__ import annotations

import numpy as np

from .estimator import FIXTURE_NOMINAL, MIN_WRIST_FIXTURE_POINTS, NOMINAL_SIDE
from .fk import wrist_camera
from .geometry import Camera, ray_plane
from .scene import PART_CENTRE_Z, calibrate_from_fixture, fixture_from_wrist
from .schema import CHANNELS, INDEX, PART_CLASSES

CENTRE = {INDEX[(c, "centre")]: c for c in PART_CLASSES}


def cameras(dets: dict[str, list[tuple]], joint_pos, real: bool = False) -> dict[str, Camera]:
    wrist = wrist_camera(joint_pos)
    if real:  # real-arm mode (perception/real_mode.py): nominal fixture -> nominal side cameras, no PnP
        return {"wrist": wrist, "left": NOMINAL_SIDE["left"], "right": NOMINAL_SIDE["right"]}
    fx = fixture_from_wrist(dets.get("wrist", []), wrist)
    if fx is None or fx.get("points", 0) < MIN_WRIST_FIXTURE_POINTS:
        fx = dict(FIXTURE_NOMINAL)
    cams = {"wrist": wrist}
    for v in ("left", "right"):
        cams[v], _ = calibrate_from_fixture(NOMINAL_SIDE[v], dets.get(v, []), fx)
    return cams


def _spots(peaks: list[tuple], px: float) -> list[list[tuple]]:
    """Greedy clusters of centre peaks (any class) by pixel distance, strongest first."""
    out: list[list[tuple]] = []
    for p in sorted(peaks, key=lambda p: -p[3]):
        for s in out:
            if (s[0][1] - p[1]) ** 2 + (s[0][2] - p[2]) ** 2 <= px * px:
                s.append(p)
                break
        else:
            out.append([p])
    return out


def _side_support(cls: str, xyz: np.ndarray, views: list[str], cams: dict, dets: dict, px: float,
                  skip: str = "") -> float:
    ch = INDEX[(cls, "centre")]
    total = 0.0
    for v in views:
        if v == skip or v not in dets:
            continue
        uv, ok = cams[v].project(xyz[None])
        if not ok[0]:
            continue
        best = max((s for c, u, w, s in dets[v] if c == ch and (u - uv[0, 0]) ** 2 + (w - uv[0, 1]) ** 2 <= px * px),
                   default=0.0)
        total += best
    return total


def bolt_by_length(centre_uv, dets: dict[str, list[tuple]], cams: dict, current: str, fit_m: float = 0.011,
                   side_px: float = 12.0, reach_px: float = 150.0) -> tuple[str, tuple, tuple] | None:
    """A bolt's kit id from its MEASURED length, when the measurement contradicts the network's class.

    The three bolts differ by 22-32 mm in head-to-tip keypoint distance (55 / 77.5 / 109 mm), far more than the
    keypoints' error, and unlike appearance that does not depend on what else is in the scene (a lone M24 was read
    as M30 on random tasks; our 47 tasks always show bolts in pairs). Head and tip peaks of ANY bolt class on
    opposite sides of the wrist centre are paired. Each (class, pose) hypothesis puts the head and tip rays at that
    pose's keypoint heights (classical.BOLT_SHAPE) and is kept when the 3D distance is within fit_m of the class's
    length. One camera cannot tell a short lying bolt from a longer leaning one, so the side views decide the pose:
    a hypothesis is supported by a `tip` peak (any bolt class) where its 3D tip projects (a leaning or standing
    tip is 6-12 cm above the table: tens of pixels away from the lying one).
    Returns (kit, head peak, tip peak) to relabel the spot, or None to keep the network's class:
    - side views see a tip: the best-supported fitting hypothesis wins if it is another class and clearly better
      supported than every fitting hypothesis of `current`;
    - no side evidence: only if `current` fits in NO pose and exactly one other class fits lying."""
    try:
        from .classical import BOLT_LEN, BOLT_SHAPE
    except Exception:  # noqa: BLE001
        return None
    wrist = dets.get("wrist", [])
    cam = cams["wrist"]
    c = np.asarray(centre_uv, float)
    is_kp = lambda ch, name: CHANNELS[ch][1] == name and CHANNELS[ch][0].startswith("bolt")  # noqa: E731
    heads = [(u, v, sc) for ch, u, v, sc in wrist if is_kp(ch, "head")]
    tips = [(u, v, sc) for ch, u, v, sc in wrist if is_kp(ch, "tip")]
    pair = None
    for h in heads:
        dh = np.array(h[:2]) - c
        if not 2.0 < np.linalg.norm(dh) <= reach_px:
            continue
        for t in tips:
            dt = np.array(t[:2]) - c
            if not 2.0 < np.linalg.norm(dt) <= reach_px or dh @ dt >= 0:
                continue  # the centre lies between head and tip
            ht = np.array(t[:2]) - np.array(h[:2])
            off = abs(ht[0] * dh[1] - ht[1] * dh[0]) / max(float(np.linalg.norm(ht)), 1e-6)  # centre off the line, px
            if off > 6.0:
                continue
            score = h[2] + t[2] - 0.02 * off
            if pair is None or score > pair[0]:
                pair = (score, h, t)
    if pair is None:
        return None
    _, h, t = pair
    side_tips = {v: [(u, w, sc) for ch, u, w, sc in d if is_kp(ch, "tip")] for v, d in dets.items() if v != "wrist"}
    fit: dict[tuple[str, str], tuple[float, float]] = {}  # (kit, pose) -> (length residual, side support of the tip)
    for kit, poses in BOLT_SHAPE.items():
        for pose, (zh, zt) in poses.items():
            tip3 = ray_plane(cam, np.array(t[:2]), zt)
            r = abs(float(np.linalg.norm(ray_plane(cam, np.array(h[:2]), zh) - tip3)) - BOLT_LEN[kit])
            if r > fit_m:
                continue
            sup = 0.0
            for v, peaks in side_tips.items():
                if v not in cams:
                    continue
                uv, ok = cams[v].project(tip3[None])
                if ok[0]:
                    sup += max((sc for u, w, sc in peaks if (u - uv[0, 0]) ** 2 + (w - uv[0, 1]) ** 2 <= side_px ** 2),
                               default=0.0)
            fit[(kit, pose)] = (r, sup)
    if not fit:
        return None
    cur = [v for (k, _), v in fit.items() if k == current]
    if max(v[1] for v in fit.values()) > 0.0:  # a side view sees a tip where some hypothesis puts it
        best = max(fit, key=lambda k: (fit[k][1], -fit[k][0]))
        if best[0] != current and fit[best][1] >= 0.5 and fit[best][1] - max((v[1] for v in cur), default=0.0) >= 0.3:
            return best[0], h, t
        return None
    if cur:
        return None  # wrist only, and the network's class explains the measurement in some pose
    lying = [k for (k, pose) in fit if pose == "lying"]
    return (lying[0], h, t) if len(lying) == 1 else None


def refine(dets: dict[str, list[tuple]], joint_pos, spot_px: float = 8.0, side_px: float = 12.0,
           min_votes: float = 0.5, merge_m: float = 0.03, virtual: bool = True, dup_m: float = 0.025,
           real: bool = False, metric: bool = False) -> dict[str, list[tuple]]:
    cams = cameras(dets, joint_pos, real)
    sides = [v for v in ("left", "right") if v in dets]
    wrist = dets.get("wrist", [])
    keep_other = [p for p in wrist if p[0] not in CENTRE]
    new_wrist: list[tuple] = []
    placed: list[np.ndarray] = []
    for spot in _spots([p for p in wrist if p[0] in CENTRE], spot_px):
        best = None
        for ch, u, v, s in spot:
            cls = CENTRE[ch]
            for z in PART_CENTRE_Z.get(cls, {"": 0.01}).values():
                xyz = ray_plane(cams["wrist"], np.array([u, v]), z)
                votes = s + _side_support(cls, xyz, sides, cams, dets, side_px)
                if best is None or votes > best[0]:
                    best = (votes, (ch, u, v, s), xyz)
        if best[0] >= min_votes:
            ch, u, v, s = best[1]
            if metric and CENTRE[ch].startswith("bolt"):
                fix = bolt_by_length((u, v), dets, cams, CENTRE[ch], side_px=side_px)
                if fix is not None:  # relabel the centre, and give the new class its head and tip peaks
                    kit, h, t = fix
                    best = (best[0], (INDEX[(kit, "centre")], u, v, s),
                            ray_plane(cams["wrist"], np.array([u, v]), min(PART_CENTRE_Z[kit].values())))
                    keep_other += [(INDEX[(kit, "head")], h[0], h[1], h[2]), (INDEX[(kit, "tip")], t[0], t[1], t[2])]
            new_wrist.append(best[1])
            placed.append(best[2])
    if virtual:
        placed_cls = [CENTRE[p[0]] for p in new_wrist]
        for view in sides:
            other = [v for v in sides if v != view]
            for spot in _spots([p for p in dets[view] if p[0] in CENTRE], spot_px):
                # Already placed from the wrist (or an earlier side view)? Compare in THIS view's pixels: the
                # placed part's 3D point projected here. A table-distance test fails for tall poses, because a
                # side ray at the wrong height lands centimetres away (the left camera looks along the table).
                su, sv = spot[0][1], spot[0][2]
                dup = False
                for xyz, cls in zip(placed, placed_cls):
                    uv, ok = cams[view].project(xyz[None])
                    if ok[0] and (uv[0, 0] - su) ** 2 + (uv[0, 1] - sv) ** 2 <= (2.5 * side_px) ** 2 and any(
                            CENTRE[ch].split("_")[0] == cls.split("_")[0] for ch, *_ in spot):
                        dup = True
                        break
                if dup:
                    continue
                best = None
                for ch, u, v, s in spot:
                    cls = CENTRE[ch]
                    # Every height the class can rest at (flat / on edge, lying / leaning / standing): keep the
                    # one the other side view agrees with; with no second view, the lowest (the common case).
                    for z in sorted(PART_CENTRE_Z.get(cls, {"": 0.01}).values()):
                        xyz = ray_plane(cams[view], np.array([u, v]), z)
                        if not (np.all(np.isfinite(xyz)) and 0.0 < -cams["wrist"].to_cam(xyz[None])[0, 2]):
                            continue
                        votes = s + _side_support(cls, xyz, other, cams, dets, side_px)
                        if best is None or votes > best[0] + 1e-6:
                            best = (votes, ch, xyz)
                if best is None or best[0] < min_votes:
                    continue
                if any(np.linalg.norm(best[2][:2] - p[:2]) < merge_m for p in placed):
                    continue
                uv, _ = cams["wrist"].project(best[2][None])
                new_wrist.append((best[1], float(uv[0, 0]), float(uv[0, 1]), min(best[0] / (1 + len(other)), 1.0)))
                placed.append(best[2])
                placed_cls.append(CENTRE[best[1]])
    # Last: two parts of one family cannot rest within 25 mm of each other (an M12 nut alone is 19 mm across),
    # so such a pair is one part seen twice (e.g. an M30 nut also read as M20): keep the stronger detection.
    order = sorted(range(len(new_wrist)), key=lambda i: -new_wrist[i][3])
    kept: list[int] = []
    for i in order:
        fam = CENTRE[new_wrist[i][0]].split("_")[0]
        if any(CENTRE[new_wrist[j][0]].split("_")[0] == fam and np.linalg.norm(placed[i][:2] - placed[j][:2]) < dup_m
               for j in kept):
            continue
        kept.append(i)
    return {**dets, "wrist": keep_other + [new_wrist[i] for i in sorted(kept)]}


def goal_changes(start: dict[str, list[tuple]], goal: dict[str, list[tuple]], px: float = 8.0) -> dict[str, list[tuple]]:
    """Goal-view part detections that were NOT already there at the start: "make the scene match the goal views".

    start / goal: per-view detections [(channel, u, v, score)] of the SAME cameras (the goal wrist view is taken
    at GOAL_Q = HOME_Q, where the episode starts; the side cameras never move), `start` decoded at a LOW
    threshold (0.3) so a weak twin of a goal-view detection is still found.
    A part detection in a goal view is dropped when the start view of that camera has one of the same family
    (bolt / nut / washer) and keypoint name within `px`: it is static. That removes what cannot be a goal:
    parts and clutter that never move, and the network's reading of an EMPTY hole or pocket as the part that fits
    it (random set R1-Lnet: an extra goal in 43 of 80 episodes, e.g. nut_m36 -> hex_m36 x10). Fixture and robot
    channels pass through. Views missing from `start` are returned unfiltered."""
    out: dict[str, list[tuple]] = {}
    for view, gd in goal.items():
        if view not in start:
            out[view] = list(gd)
            continue
        sd = [(CHANNELS[c][0].split("_")[0], CHANNELS[c][1], u, v) for c, u, v, _ in start[view]
              if CHANNELS[c][0] in PART_CLASSES]
        keep = []
        for d in gd:
            group, name = CHANNELS[d[0]]
            if group in PART_CLASSES:
                fam = group.split("_")[0]
                if any(f == fam and n == name and (u - d[1]) ** 2 + (v - d[2]) ** 2 <= px * px for f, n, u, v in sd):
                    continue
            keep.append(d)
        out[view] = keep
    return out


_GOAL_CACHE: dict = {}  # goal-view key -> filtered goal detections of that episode (computed once, at the start)


def prepare(found: dict[str, list[tuple]], threshold: float, joint_pos, min_votes: float = 0.8,
            goal_key=None, home_tol: float = 0.03) -> tuple[dict[str, list[tuple]], dict[str, list[tuple]]]:
    """Everything between the network and estimator.scene_from_detections, in one call.

    found: Estimator.detect output decoded at a LOW threshold (0.3), keys "s/<view>" (scene now) and "g/<view>"
    (goal views). Returns (dets, gdets) for scene_from_detections:
    - dets: the scene detections at `threshold`, refined (multi-view class vote, side-only parts, de-duplication);
    - gdets: the goal-view detections at `threshold` that are NOT static (goal_changes against the scene views).
    The goal change is a property of the episode (start vs goal), so it is computed once per `goal_key` (any
    hashable id of the goal images, e.g. their base64 heads) and reused on later calls, when the arm has moved and
    parts have been carried: differencing against a mid-episode view would be wrong. On the first call the wrist
    view is differenced only if the arm is at GOAL_Q (where the goal wrist view was taken, = the start pose);
    the side cameras always are."""
    from .fk import GOAL_Q
    from .model import filter_detections

    scene = {k[2:]: v for k, v in found.items() if k.startswith("s/")}
    goal = {k[2:]: filter_detections(v, threshold) for k, v in found.items() if k.startswith("g/")}
    gdets = _GOAL_CACHE.get(goal_key) if goal_key is not None else None
    if gdets is None and goal:
        at_home = float(np.max(np.abs(np.asarray(joint_pos, float)[:6] - np.asarray(GOAL_Q, float)[:6]))) <= home_tol
        ref = {v: d for v, d in scene.items() if v != "wrist" or at_home}
        gdets = goal_changes(ref, goal)
        if goal_key is not None:
            if len(_GOAL_CACHE) >= 8:
                _GOAL_CACHE.pop(next(iter(_GOAL_CACHE)))
            _GOAL_CACHE[goal_key] = gdets
    dets = refine({v: filter_detections(d, threshold) for v, d in scene.items()}, joint_pos, min_votes=min_votes)
    return dets, gdets or {}


# Kit dimensions in metres, from the engine's assets/fasteners/manifest.json.
NUT_DIMS = {"nut_m12": (0.018, 0.0108), "nut_m16": (0.024, 0.0148), "nut_m20": (0.030, 0.018),
            "nut_m24": (0.036, 0.0215), "nut_m30": (0.046, 0.0256), "nut_m36": (0.055, 0.031)}  # across flats, thickness
BOLT_DIMS = {"bolt_m16x50": (0.050, 0.010, 0.024, 0.016), "bolt_m24x70": (0.070, 0.015, 0.036, 0.024),
             "bolt_m30x100": (0.100, 0.0187, 0.046, 0.030)}  # length, head height, head across flats, shank diameter


def measure_kit(kit: str, state: str, kp: dict[str, np.ndarray], cam: Camera) -> dict | None:
    """The part's SIZE measured from its keypoints, independent of what the network called it.

    kp: keypoints as world points on any plane (their wrist rays are re-cut at each candidate's own heights).
    - nut lying flat: centre -> `flat` keypoint = half the width across flats (9 / 12 / 15 / 18 / 23 / 27.5 mm for
      M12..M36), both at half the thickness above the table;
    - nut on edge: face_a -> face_b = the thickness (10.8 / 14.8 / 18 / 21.5 / 25.6 / 31 mm), at half the width;
    - bolt lying: head -> tip = length + half the head (55 / 77.5 / 109.35 mm), head at half its width, tip at half
      the shank diameter.
    Returns {kit, err_mm (how far the measurement is from that kit's dimension), margin_mm (how much worse the
    next kit fits), mm (the measured dimension for the winner)} or None when the keypoints or the pose don't
    allow it (washers, leaning / standing bolts). Adjacent nuts differ by 3-5 mm: trust it in a CLOSE look
    (about 1 mm per pixel), not from the home pose (2 mm per pixel)."""
    def at(pt: np.ndarray, z: float) -> np.ndarray:
        r = np.asarray(pt, float) - cam.pos
        return cam.pos + r * ((z - cam.pos[2]) / r[2])

    res: dict[str, tuple[float, float]] = {}
    if kit.startswith("nut"):
        for k, (af, th) in NUT_DIMS.items():
            if state == "flat" and "centre" in kp and "flat" in kp:
                d = float(np.linalg.norm(at(kp["flat"], th / 2) - at(kp["centre"], th / 2)))
                res[k] = (abs(d - af / 2), d)
            elif state == "on_edge" and "face_a" in kp and "face_b" in kp:
                d = float(np.linalg.norm(at(kp["face_a"], af / 2) - at(kp["face_b"], af / 2)))
                res[k] = (abs(d - th), d)
    elif kit.startswith("bolt") and state == "lying" and "head" in kp and "tip" in kp:
        for k, (length, hh, af, dia) in BOLT_DIMS.items():
            d = float(np.linalg.norm(at(kp["head"], af / 2) - at(kp["tip"], dia / 2)))
            res[k] = (abs(d - (length + hh / 2)), d)
    if len(res) < 2:
        return None
    order = sorted(res, key=lambda k: res[k][0])
    return {"kit": order[0], "err_mm": round(1000 * res[order[0]][0], 2),
            "margin_mm": round(1000 * (res[order[1]][0] - res[order[0]][0]), 2), "mm": round(1000 * res[order[0]][1], 2)}


def look(estimator, image: np.ndarray, joint_pos, hint_xy=None, kit_id: str | None = None, max_dist: float = 0.10,
         min_votes: float = 0.5, still_m: float = 0.012) -> list[dict]:
    """Re-detect parts in ONE wrist frame (the twin's "look"), with the network instead of a blob-size test.

    estimator: perception.estimator.Estimator (already loaded); image: float32 HxWx3 in [0, 1] (estimator.decode_image);
    joint_pos: the arm's joints when the frame was taken (the wrist camera comes from FK).
    Returns [{kit_id, seen_as, pos [x, y, z], state, pos_by_state {state: [x, y, z]}, conf, axis, axis_by_state,
    dist}], nearest first: the parts whose centre the wrist sees. `pos` is the body CENTRE keypoint at the state's
    resting height. `axis` is the unit axis of that state in the world: a bolt's tip -> head (a leaning bolt's
    points down towards its head on the table, a standing one's is (0, 0, -1)), an on-edge nut's face_b -> face_a
    (horizontal), (0, 0, 1) for a flat nut or washer, and [0, 0, 0] when the keypoints needed were not seen. With hint_xy only parts within max_dist of it. An empty list means
    "not seen": move the camera, don't keep a stale estimate.

    Pass kit_id (what the scene estimate says the part is): a close-up cannot tell sizes apart (held-out look
    frames: position 1.8 mm median, part found 97%, but the size is right only 81% of the time: bolts 90%, nuts
    70%), so the result keeps YOUR kit_id, filters to its family, and puts the part at that kit's resting heights:
    `measured` is the part's size from its keypoints (measure_kit: {kit, err_mm, margin_mm, mm} or None), which
    does not depend on what the network or the caller called it: compare `measured["kit"]` with the seat before a
    placement that a wrong size would zero, when margin_mm is comfortable (>= 2 mm for nuts).
    `pos_by_state` has every pose the kit can rest in (the wrist ray through the detected centre at that pose's
    height). `pos` / `state`: the pose that lands within still_m of hint_xy if one does (the part has not moved:
    a bolt believed leaning that still leans), else the lowest pose (a fallen bolt lies). `seen_as` is what the
    network called it, for logs only.
    """
    from .scene import parts_from_wrist

    cam = wrist_camera(joint_pos)
    raw = estimator.detect({"wrist": image})
    dets = refine(raw, joint_pos, min_votes=min_votes, virtual=False)
    out = []
    for p in parts_from_wrist({"wrist": dets["wrist"]}, {"wrist": cam}):
        if kit_id and p.kit_id.split("_")[0] != kit_id.split("_")[0]:
            continue
        kit = kit_id or p.kit_id
        c = np.asarray(p.pos, float)
        d = c - cam.pos  # the wrist ray through the detected centre
        by_state = {st: (cam.pos + d * ((z - cam.pos[2]) / d[2])).tolist()
                    for st, z in sorted(PART_CENTRE_Z.get(kit, {p.state: c[2]}).items(), key=lambda kv: kv[1])}
        state, pos = next(iter(by_state.items()))  # lowest pose
        if hint_xy is not None:  # a pose that puts the part where it was believed to be means it has not moved
            near = min(by_state.items(), key=lambda kv: np.hypot(kv[1][0] - hint_xy[0], kv[1][1] - hint_xy[1]))
            if np.hypot(near[1][0] - hint_xy[0], near[1][1] - hint_xy[1]) <= still_m:
                state, pos = near
        dist = float(np.hypot(pos[0] - hint_xy[0], pos[1] - hint_xy[1])) if hint_xy is not None else 0.0
        if hint_xy is not None and dist > max_dist:
            continue
        # Axis per pose, in the world: bolt tip -> head, nut / washer face_b -> face_a. parts_from_wrist puts every
        # keypoint on the lowest pose's plane, so re-intersect the head and tip rays with the heights that pose
        # really has (a leaning bolt's head is on the table, its tip up). [0, 0, 0] = not measured (keypoint
        # missing): the caller keeps the heading it believed.
        kp = {k: np.asarray(v, float) for k, v in p.keypoints.items()}

        def at(pt: np.ndarray, z: float) -> np.ndarray:
            r = pt - cam.pos
            return cam.pos + r * ((z - cam.pos[2]) / r[2])

        axis_by_state = {st: [0.0, 0.0, 0.0] for st in by_state}
        if kit.startswith("bolt"):
            if "head" in kp and "tip" in kp:
                try:
                    from .classical import BOLT_SHAPE  # (head z, tip z) per pose
                except Exception:  # noqa: BLE001
                    BOLT_SHAPE = {}
                for st in by_state:
                    zh, zt = BOLT_SHAPE.get(kit, {}).get(st, (kp["head"][2], kp["tip"][2]))
                    a = at(kp["head"], zh) - at(kp["tip"], zt)
                    n = float(np.linalg.norm(a))
                    if n > 1e-9:
                        axis_by_state[st] = (a / n).tolist()
        else:
            flat_axis = None
            if "face_a" in kp and "face_b" in kp:
                a = kp["face_a"] - kp["face_b"]
                a[2] = 0.0
                n = float(np.linalg.norm(a))
                flat_axis = (a / n).tolist() if n > 1e-9 else None
            for st in by_state:
                axis_by_state[st] = [0.0, 0.0, 1.0] if st == "flat" else (flat_axis or [0.0, 0.0, 0.0])
        out.append({"kit_id": kit, "seen_as": p.kit_id, "pos": pos, "state": state, "pos_by_state": by_state,
                    "conf": float(p.conf), "axis": axis_by_state.get(state, [0.0, 0.0, 0.0]),
                    "axis_by_state": axis_by_state, "dist": dist, "measured": measure_kit(kit, state, kp, cam)})
    out.sort(key=lambda r: (r["dist"], -r["conf"]))
    return out
