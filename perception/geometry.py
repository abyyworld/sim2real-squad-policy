"""Camera geometry for the three judged views: projection, multi-view triangulation, nominal poses.

Conventions (MuJoCo cameras, as the organisers' engine renders them):
- A camera looks along its own -Z axis, +X is image right, +Y is image up.
- `R` is the camera-to-world rotation: its columns are the camera's x, y, z axes in world coordinates.
- Pixels: u right from the left edge, v down from the top edge, (0, 0) at the top-left pixel corner.
- World frame: the engine's world, table top at z = 0; UR base_link is 0.187 m above it
  (docs/api.md: "The tabletop is at z = -0.187 in this frame").
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TABLE_Z_IN_BASE = -0.187
SIDE_FOVY = 54.9
WRIST_FOVY = 61.1
WIDTH, HEIGHT = 640, 360


@dataclass
class Camera:
    pos: np.ndarray  # (3,) world
    R: np.ndarray  # (3, 3) camera-to-world
    fovy: float  # vertical field of view, degrees
    width: int = WIDTH
    height: int = HEIGHT

    @property
    def f(self) -> float:
        """Focal length in pixels (square pixels, principal point at the centre)."""
        return 0.5 * self.height / math.tan(math.radians(self.fovy) / 2)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.width / 2], [0, self.f, self.height / 2], [0, 0, 1.0]])

    def to_cam(self, pts: np.ndarray) -> np.ndarray:
        """World points (N, 3) to camera coordinates (N, 3)."""
        return (np.asarray(pts, dtype=np.float64) - self.pos) @ self.R

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) to pixels (N, 2) and a mask of points in front of the camera and in frame."""
        pc = self.to_cam(np.atleast_2d(pts))
        depth = -pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.width / 2 + self.f * pc[:, 0] / depth
            v = self.height / 2 - self.f * pc[:, 1] / depth
        uv = np.stack([u, v], axis=1)
        ok = (depth > 1e-6) & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return uv, ok

    def ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel (2,) to a world ray (origin, unit direction)."""
        x = (uv[0] - self.width / 2) / self.f
        y = -(uv[1] - self.height / 2) / self.f
        d = self.R @ np.array([x, y, -1.0])
        return self.pos.copy(), d / np.linalg.norm(d)

    @classmethod
    def from_label(cls, cam: dict) -> "Camera":
        """From a labels.json camera entry: {"pose": {"pos", "R", "fovy"?, "width"?, "height"?}, "fovy"?}."""
        pose = cam.get("pose", cam)
        get = lambda k, default=None: pose.get(k, cam.get(k, default))  # noqa: E731
        return cls(np.asarray(pose["pos"], float), np.asarray(pose["R"], float), float(get("fovy")),
                   int(get("width", WIDTH)), int(get("height", HEIGHT)))


def triangulate(cams: list[Camera], uvs: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Least-squares point closest to every pixel's ray (two or more views)."""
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
    """Where a pixel's ray meets the horizontal plane at height z (one view, known height)."""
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
    """The left and right cameras at their calibrated (un-jittered) poses, in the world frame.

    cell.json gives them in UR base_link; the world puts the table top at z = 0, so z shifts by 0.187 m.
    Judged episodes jitter them by up to +/-1.5 cm and +/-1.5 degrees, so treat these as a prior."""
    cell = json.loads(Path(cell_json).read_text())
    out = {}
    for name in ("left", "right"):
        c = cell["cameras"][name]
        pos = np.asarray(c["pos"], float) + np.array([0, 0, -TABLE_Z_IN_BASE])
        w, h = c.get("size", [WIDTH, HEIGHT])
        out[name] = Camera(pos, _xyaxes_to_R(c["xyaxes"]), float(c["fovy"]), int(w), int(h))
    return out


def yaw_of(R: np.ndarray, axis: int = 0) -> float:
    """Heading of a body axis (default +X) projected on the table plane."""
    v = np.asarray(R)[:, axis]
    return math.atan2(v[1], v[0])
