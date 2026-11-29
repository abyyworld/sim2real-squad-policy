from __future__ import annotations
import math
from typing import Iterator
import numpy as np

def spots(exp, name: str, near: np.ndarray, limit: int=12) -> Iterator[np.ndarray]:
    near = np.asarray(near, dtype=float)[:2]
    if hasattr(exp.scene, 'obstacle_xy'):
        obstacles = [np.asarray(p, dtype=float)[:2] for p in exp.scene.obstacle_xy()]
        held_xy = np.asarray(exp.scene.part_pose(name)[0], dtype=float)[:2]
        if obstacles:
            i = min(range(len(obstacles)), key=lambda k: np.linalg.norm(obstacles[k] - held_xy))
            if np.linalg.norm(obstacles[i] - held_xy) < 0.001:
                obstacles.pop(i)
    else:
        obstacles = [np.asarray(exp.scene.part_pose(n)[0], dtype=float)[:2] for n in exp.scene.part_names() if n != name]
    candidates = [np.asarray(exp.free_spot(near), dtype=float)[:2]]
    inward = -near / max(1e-09, float(np.linalg.norm(near)))
    candidates += [near + inward * r for r in (0.05, 0.1, 0.15)]
    candidates += [near + r * np.array([math.cos(a), math.sin(a)]) for r in (0.05, 0.08, 0.11, 0.16, 0.22) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    rects = exp._fixture_footprint() if hasattr(exp, '_fixture_footprint') else None
    seen = set()
    count = 0
    for index, xy in enumerate(candidates):
        if count >= limit:
            return
        if not np.all(np.isfinite(xy)):
            continue
        if index and (not (0.5 < xy[0] < 0.85 and -0.45 <= xy[1] <= -0.2)):
            continue
        key = tuple(np.round(xy, 6))
        if key in seen or any((np.linalg.norm(xy - p) <= 0.06 for p in obstacles)):
            continue
        if rects is not None and exp._footprint_dist(xy, rects) < 0.03:
            continue
        if hasattr(exp, '_spot_reachable') and exp._spot_reachable(xy) < 5:
            continue
        seen.add(key)
        count += 1
        yield xy.copy()

def place_near(exp, name: str, near: np.ndarray, poses, *, release_dz=0.0, open_width=0.05):
    rejected = []
    for xy in spots(exp, name, near):
        positions, rotations = poses(xy)
        try:
            yield from exp.place_poses(name, positions, rotations, release_dz=release_dz, open_width=open_width)
            return
        except RuntimeError as exc:
            if not str(exc).startswith(f'no collision-free placement for {name} '):
                raise
            rejected.append(f'{np.round(xy, 3).tolist()}: {exc}')
            exp.mark(f'staging: rejected {np.round(xy, 3).tolist()}')
    raise RuntimeError(f'no reachable clear staging placement for {name}: {rejected}')

def lay_nut_flat(exp, name: str):
    part = exp.scene.part_spec(name)
    pos, rot = exp.scene.part_pose(name)
    normal = rot[:, 2]
    span = part.across_flats * 2 / math.sqrt(3.0)
    yield from exp.pick_at(pos, math.atan2(normal[1], normal[0]) + math.pi / 2, span, name=name)
    _, rot = exp.scene.part_pose(name)
    rho, half = (part.across_flats / math.sqrt(3.0), 0.5 * part.thickness)

    def poses(xy):
        targets, centres = ([], [])
        for e in map(math.radians, (50.0, 65.0, 40.0)):
            z = 0.012 + rho * math.cos(e) + half * math.sin(e)
            for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                n = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
                targets.append(exp._turn(rot[:, 2], n) @ rot)
                centres.append(np.array([xy[0], xy[1], z]))
        return (centres, targets)
    exp.mark(f'lay flat {name}')
    yield from place_near(exp, name, pos, poses, open_width=span)
