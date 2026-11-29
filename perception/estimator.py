"""The judged-path estimator: one /act observation -> SceneEstimate (fixture, seats, parts, targets).

    from perception.estimator import estimate
    scene = estimate(obs)          # obs = the /act request body (schema v3)

Pipeline (task 09; accuracy from perception/eval_scene.py on labelled engine renders):
1. Keypoint network on the six images (wrist/left/right of the scene and of the goal).
2. Fixture + seats from the WRIST view alone: its pose is exact from FK of proprio.joint_pos (fixed
   bracket) and every fixture keypoint's height is known -> 1.3 mm median seat error. Falls back to the
   real cell's nominal fixture pose when the wrist sees too little (the real-arm final uses it).
3. Side cameras by PnP on the wrist-located fixture (they are jittered per episode; nominal is only a prior).
4. Parts from the wrist at the heights a part can rest at; side views pick the pose (4.5 mm, pose 97%).
5. Targets (part class -> seat) from the goal views: goal wrist camera at the fixed GOAL_Q (fk.py).

Nothing here imports the organisers' engine: the judged image doesn't have it (KSI-019). Constants
below are copied from engine/rc_engine/assets/cell/cell.json.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import threading
from pathlib import Path

import numpy as np

from .fk import GOAL_Q, wrist_camera
from .geometry import TABLE_Z_IN_BASE, Camera, _xyaxes_to_R
from .scene import (SceneEstimate, calibrate_from_fixture, fit_fixture_views, fixture_from_wrist, parts_from_wrist,
                    seat_positions, targets_from_goal)

# cell.json cameras (UR base_link; the world puts the table top at z = 0, so z + 0.187). Provisional on
# the real cell: they may move a few cm after the touch-off, so they're only a PnP prior.
_NOMINAL = {
    "left": ([1.0258, 0.3027, 0.0043], [-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419]),
    "right": ([1.1212, -0.1976, 0.3731], [0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777]),
}
NOMINAL_SIDE = {k: Camera(np.array(p) + [0, 0, -TABLE_Z_IN_BASE], _xyaxes_to_R(xy), 54.9)
                for k, (p, xy) in _NOMINAL.items()}
# cell.json fixture.nominal: where the real fixture stands (the real-arm final uses exactly this pose).
FIXTURE_NOMINAL = {"pos": [0.594, 0.009, 0.0], "yaw": math.radians(-90.0), "nominal": True}
MIN_WRIST_FIXTURE_POINTS = 4


def decode_image(b64: str) -> np.ndarray:
    """Base64 JPEG -> float32 HxWx3 in [0, 1] (the network's input range)."""
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), np.float32) / 255.0


def scene_from_detections(dets: dict[str, list[tuple]], gdets: dict[str, list[tuple]], joint_pos,
                          real: bool = False) -> SceneEstimate:
    """The geometry half, testable without the network: per-view detections [(channel, u, v, score)] of
    the scene and of the goal views -> SceneEstimate. `real` (perception/real_mode.py, off unless RC_REAL_MODE):
    the fixture from the wrist with the yaw locked to -90 deg and side PnP on it (never forced to nominal)."""
    wrist = wrist_camera(joint_pos)
    if real:  # perception/real_mode.py v2: wrist fixture with the yaw locked, side PnP on it, never forced nominal
        from .real_mode import fixture_and_cameras

        fx, cams = fixture_and_cameras(dets, wrist, NOMINAL_SIDE, FIXTURE_NOMINAL, MIN_WRIST_FIXTURE_POINTS)
    else:
        fx = fixture_from_wrist(dets.get("wrist", []), wrist)
        if fx is None or fx.get("points", 0) < MIN_WRIST_FIXTURE_POINTS:
            fx = dict(FIXTURE_NOMINAL)
        cams = {"wrist": wrist}
        for v in ("left", "right"):
            cams[v], _ = calibrate_from_fixture(NOMINAL_SIDE[v], dets.get(v, []), fx)
    if not fx.get("nominal") and not fx.get("real_mode"):  # real mode refines x/y itself, yaw locked
        fx = fit_fixture_views({k: dets[k] for k in dets if k in cams}, cams, init=fx) or fx
    parts = parts_from_wrist(dets, cams)
    gcams = {"wrist": wrist_camera(GOAL_Q), "left": cams["left"], "right": cams["right"]}
    targets = targets_from_goal(gdets, gcams, fx) if gdets else []
    return SceneEstimate(fx, parts, seat_positions(fx),
                         {k: {"pos": c.pos.tolist(), "R": c.R.tolist(), "fovy": c.fovy} for k, c in cams.items()},
                         targets)


def _real(images: dict, obs: dict | None = None) -> bool:
    """Real-arm mode for this observation (perception/real_mode.py); always False unless RC_REAL_MODE is set."""
    if (os.environ.get("RC_REAL_MODE") or "off").strip().lower() == "off":
        return False
    from .real_mode import decide

    obs = obs or {}
    return decide(images, (obs.get("proprio") or {}).get("joint_pos"), obs.get("episode_id"), obs.get("step"))


class Estimator:
    """Keypoint network + geometry. weights_dir holds model.safetensors + config.json (perception/train.py)."""

    def __init__(self, weights_dir: str | Path, device: str | None = None, threshold: float | None = None):
        import torch
        from safetensors.torch import load_file

        from .model import KeypointNet

        weights_dir = Path(weights_dir)
        cfg = json.loads((weights_dir / "config.json").read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = KeypointNet(cfg.get("backbone", "resnet18"), pretrained=False)
        self.model.load_state_dict(load_file(str(weights_dir / "model.safetensors")))
        self.model.to(self.device).eval()
        self.stride = int(cfg.get("stride", 4))
        # kp v3 (task 09, P1 in coord/EXPERIMENTS.md): 0.5 + net_post.refine is the measured operating point
        self.threshold = float(os.environ.get("RC_NET_THRESHOLD", "0.5")) if threshold is None else threshold

    def detect(self, images: dict[str, np.ndarray]) -> dict[str, list[tuple]]:
        import torch

        from .model import decode

        names = list(images)
        x = torch.from_numpy(np.stack([images[n].transpose(2, 0, 1) for n in names])).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
        found = decode(logits.float().cpu(), threshold=self.threshold, stride=self.stride)
        return dict(zip(names, found))

    def estimate(self, obs: dict) -> SceneEstimate:
        imgs = {f"s/{k}": decode_image(v) for k, v in obs["images"].items()}
        imgs.update({f"g/{k}": decode_image(v) for k, v in (obs.get("goal") or {}).items()})
        found = self.detect(imgs)
        dets = {k[2:]: v for k, v in found.items() if k.startswith("s/")}
        gdets = {k[2:]: v for k, v in found.items() if k.startswith("g/")}
        real = _real({k[2:]: v for k, v in imgs.items() if k.startswith("s/")}, obs)
        info: dict = {}
        if os.environ.get("RC_NET_REFINE", "1") != "0":
            # multi-view class vote + virtual wrist detections: without it v3 misses every wrist-hidden part
            # and adds 2-3 spurious parts per episode (goal-kit id 99.2% public / 98.6% eval with it)
            from .net_post import refine

            # RC_NET_METRIC=safe by default (kp-training, main >= 8f1177b): bolt length check; goal parts right on
            # 102 unseen random tasks 78.8/69.1% -> 80.2/70.1% (public/eval), 47 tasks unchanged. "0" turns it off.
            metric = os.environ.get("RC_NET_METRIC", "safe")
            dets = refine(dets, obs["proprio"]["joint_pos"], min_votes=float(os.environ.get("RC_NET_MIN_VOTES", "0.8")),
                          real=real, metric=False if metric in ("", "0", "off") else metric, info=info)
        scene = scene_from_detections(dets, gdets, obs["proprio"]["joint_pos"], real=real)
        from .net_post import classical_targets, finish

        scene = finish(scene, info)  # part.guess = True on side-view-only / low-confidence parts (the twin looks)
        if os.environ.get("RC_NET_GOALS", "classical") == "classical":
            # Hybrid (kp-training, held-out 47 tasks x 920 eps/profile): network scene + the CLASSICAL goal-view
            # reader: goal list exactly right 65.1/57.4% -> 96.7/95.5%, 0 extra seat targets. RC_NET_GOALS=network
            # keeps the network's own goal-view reading.
            t = classical_targets({k[2:]: v for k, v in imgs.items() if k.startswith("s/")},
                                  {k[2:]: v for k, v in imgs.items() if k.startswith("g/")},
                                  obs["proprio"]["joint_pos"], str(obs.get("instruction") or ""))
            if t is not None:
                scene.targets = t
            # kp-training: kit id second opinion from the classical part at the same spot (net_post.fuse_classical).
            # v3 ONLY: unseen random goal parts 80.2/70.1% -> 83.5/75.5%; with v5 it is neutral to -4, so keep it off.
            fuse = os.environ.get("RC_NET_FUSE", "0")
            if fuse not in ("", "0", "off"):
                from .net_post import fuse_classical

                scene = fuse_classical(scene, info, table="v3" if fuse == "1" else fuse)
        return scene


_EST: Estimator | None = None
_LOCK = threading.Lock()


def estimate_classical(obs: dict) -> SceneEstimate:
    """Same output with the no-training detector (perception/classical.py) instead of the network."""
    from .classical import detect

    imgs = {k: decode_image(v) for k, v in obs["images"].items()}
    goal = {k: decode_image(v) for k, v in (obs.get("goal") or {}).items()}
    from .classical import refine_scene

    boxes = None
    if os.environ.get("RC_DETECTOR", "").lower() == "classical+w3joe":
        from .w3joe_detector import get

        boxes = get()  # None (classical classes only) if its weights or ultralytics are missing
    dets, gdets, info = detect(imgs, goal, obs["proprio"]["joint_pos"], NOMINAL_SIDE, box_detector=boxes,
                               instruction=str(obs.get("instruction") or ""))
    return refine_scene(scene_from_detections(dets, gdets, obs["proprio"]["joint_pos"], real=_real(imgs, obs)), info)


def estimate(obs: dict) -> SceneEstimate:
    """Module-level entry point for the policy (policy/sources.py). Weights: $RC_WEIGHTS_DIR or /weights,
    in a `perception/` subfolder if present. RC_DETECTOR=classical uses perception/classical.py (no weights);
    RC_DETECTOR=classical+w3joe adds perception/w3joe_detector.py as its part classifier."""
    global _EST
    if os.environ.get("RC_DETECTOR", "").lower() in ("classical", "classical+w3joe"):
        return estimate_classical(obs)
    with _LOCK:
        if _EST is None:
            root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
            _EST = Estimator(root / "perception" if (root / "perception" / "config.json").exists() else root)
    return _EST.estimate(obs)
