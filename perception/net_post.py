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


def cameras(dets: dict[str, list[tuple]], joint_pos) -> dict[str, Camera]:
    wrist = wrist_camera(joint_pos)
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


def refine(dets: dict[str, list[tuple]], joint_pos, spot_px: float = 8.0, side_px: float = 12.0,
           min_votes: float = 0.5, merge_m: float = 0.03, virtual: bool = True, dup_m: float = 0.025) -> dict[str, list[tuple]]:
    cams = cameras(dets, joint_pos)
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


def look(estimator, image: np.ndarray, joint_pos, hint_xy=None, kit_id: str | None = None, max_dist: float = 0.10,
         min_votes: float = 0.5, still_m: float = 0.012) -> list[dict]:
    """Re-detect parts in ONE wrist frame (the twin's "look"), with the network instead of a blob-size test.

    estimator: perception.estimator.Estimator (already loaded); image: float32 HxWx3 in [0, 1] (estimator.decode_image);
    joint_pos: the arm's joints when the frame was taken (the wrist camera comes from FK).
    Returns [{kit_id, seen_as, pos [x, y, z], state, pos_by_state {state: [x, y, z]}, conf, axis, dist}], nearest
    first: the parts whose centre the wrist sees. With hint_xy only parts within max_dist of it. An empty list means
    "not seen": move the camera, don't keep a stale estimate.

    Pass kit_id (what the scene estimate says the part is): a close-up cannot tell sizes apart (held-out look
    frames: position 1.8 mm median, part found 97%, but the size is right only 81% of the time: bolts 90%, nuts
    70%), so the result keeps YOUR kit_id, filters to its family, and puts the part at that kit's resting heights:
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
        out.append({"kit_id": kit, "seen_as": p.kit_id, "pos": pos, "state": state, "pos_by_state": by_state,
                    "conf": float(p.conf), "axis": [float(x) for x in p.axis], "dist": dist})
    out.sort(key=lambda r: (r["dist"], -r["conf"]))
    return out
