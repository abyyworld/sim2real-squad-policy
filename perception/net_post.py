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
from .schema import INDEX, PART_CLASSES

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
           min_votes: float = 0.5, merge_m: float = 0.03, virtual: bool = True) -> dict[str, list[tuple]]:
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
        for view in sides:
            for spot in _spots([p for p in dets[view] if p[0] in CENTRE], spot_px):
                best = None
                for ch, u, v, s in spot:
                    cls = CENTRE[ch]
                    z = min(PART_CENTRE_Z.get(cls, {"": 0.01}).values())
                    xyz = ray_plane(cams[view], np.array([u, v]), z)
                    if not (np.all(np.isfinite(xyz)) and 0.0 < -cams["wrist"].to_cam(xyz[None])[0, 2]):
                        continue
                    votes = s + _side_support(cls, xyz, sides, cams, dets, side_px, skip=view)
                    if best is None or votes > best[0]:
                        best = (votes, ch, xyz)
                if best is None or best[0] < min_votes:
                    continue
                if any(np.linalg.norm(best[2][:2] - p[:2]) < merge_m for p in placed):
                    continue  # the wrist (or an earlier side view) already has this part
                uv, _ = cams["wrist"].project(best[2][None])
                n_views = 1 + sum(1 for v in sides if v != view)
                new_wrist.append((best[1], float(uv[0, 0]), float(uv[0, 1]), min(best[0] / n_views, 1.0)))
                placed.append(best[2])
    return {**dets, "wrist": keep_other + new_wrist}
