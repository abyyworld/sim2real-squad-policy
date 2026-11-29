from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
TABLE_Z_IN_BASE = -0.187
SIDE_FOVY = 54.9
WRIST_FOVY = 61.1
WIDTH, HEIGHT = (640, 360)

@dataclass
class Camera:
    pos: np.ndarray
    R: np.ndarray
    fovy: float
    width: int = WIDTH
    height: int = HEIGHT

    @property
    def f(self) -> float:
        return 0.5 * self.height / math.tan(math.radians(self.fovy) / 2)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.width / 2], [0, self.f, self.height / 2], [0, 0, 1.0]])

    def to_cam(self, pts: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, dtype=np.float64) - self.pos) @ self.R

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = self.to_cam(np.atleast_2d(pts))
        depth = -pc[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = self.width / 2 + self.f * pc[:, 0] / depth
            v = self.height / 2 - self.f * pc[:, 1] / depth
        uv = np.stack([u, v], axis=1)
        ok = (depth > 1e-06) & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return (uv, ok)

    def ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = (uv[0] - self.width / 2) / self.f
        y = -(uv[1] - self.height / 2) / self.f
        d = self.R @ np.array([x, y, -1.0])
        return (self.pos.copy(), d / np.linalg.norm(d))

    @classmethod
    def from_label(cls, cam: dict) -> 'Camera':
        pose = cam.get('pose', cam)
        get = lambda k, default=None: pose.get(k, cam.get(k, default))
        return cls(np.asarray(pose['pos'], float), np.asarray(pose['R'], float), float(get('fovy')), int(get('width', WIDTH)), int(get('height', HEIGHT)))

def triangulate(cams: list[Camera], uvs: list[np.ndarray], weights: list[float] | None=None) -> np.ndarray:
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for i, (cam, uv) in enumerate(zip(cams, uvs)):
        o, d = cam.ray(np.asarray(uv, float))
        w = 1.0 if weights is None else float(weights[i])
        p = np.eye(3) - np.outer(d, d)
        a += w * p
        b += w * p @ o
    return np.linalg.solve(a, b)

def ray_plane(cam: Camera, uv: np.ndarray, z: float) -> np.ndarray:
    o, d = cam.ray(np.asarray(uv, float))
    t = (z - o[2]) / d[2]
    return o + t * d

def _xyaxes_to_R(xyaxes: list[float]) -> np.ndarray:
    x = np.asarray(xyaxes[:3], float)
    y = np.asarray(xyaxes[3:], float)
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)

def nominal_side_cameras(cell_json: str | Path) -> dict[str, Camera]:
    cell = json.loads(Path(cell_json).read_text())
    out = {}
    for name in ('left', 'right'):
        c = cell['cameras'][name]
        pos = np.asarray(c['pos'], float) + np.array([0, 0, -TABLE_Z_IN_BASE])
        w, h = c.get('size', [WIDTH, HEIGHT])
        out[name] = Camera(pos, _xyaxes_to_R(c['xyaxes']), float(c['fovy']), int(w), int(h))
    return out

def yaw_of(R: np.ndarray, axis: int=0) -> float:
    v = np.asarray(R)[:, axis]
    return math.atan2(v[1], v[0])
