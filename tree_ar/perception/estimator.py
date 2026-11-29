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
from .scene import SceneEstimate, calibrate_from_fixture, fit_fixture_views, fixture_from_wrist, parts_from_wrist, seat_positions, targets_from_goal
_NOMINAL = {'left': ([1.0258, 0.3027, 0.0043], [-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419]), 'right': ([1.1212, -0.1976, 0.3731], [0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777])}
NOMINAL_SIDE = {k: Camera(np.array(p) + [0, 0, -TABLE_Z_IN_BASE], _xyaxes_to_R(xy), 54.9) for k, (p, xy) in _NOMINAL.items()}
FIXTURE_NOMINAL = {'pos': [0.594, 0.009, 0.0], 'yaw': math.radians(-90.0), 'nominal': True}
MIN_WRIST_FIXTURE_POINTS = 4

def decode_image(b64: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB'), np.float32) / 255.0

def scene_from_detections(dets: dict[str, list[tuple]], gdets: dict[str, list[tuple]], joint_pos, real: bool=False) -> SceneEstimate:
    wrist = wrist_camera(joint_pos)
    if real:
        from .real_mode import fixture_and_cameras
        fx, cams = fixture_and_cameras(dets, wrist, NOMINAL_SIDE, FIXTURE_NOMINAL, MIN_WRIST_FIXTURE_POINTS)
    else:
        fx = fixture_from_wrist(dets.get('wrist', []), wrist)
        if fx is None or fx.get('points', 0) < MIN_WRIST_FIXTURE_POINTS:
            fx = dict(FIXTURE_NOMINAL)
        cams = {'wrist': wrist}
        for v in ('left', 'right'):
            cams[v], _ = calibrate_from_fixture(NOMINAL_SIDE[v], dets.get(v, []), fx)
    if not fx.get('nominal') and (not fx.get('real_mode')):
        fx = fit_fixture_views({k: dets[k] for k in dets if k in cams}, cams, init=fx) or fx
    parts = parts_from_wrist(dets, cams)
    if real:
        from .real_mode import plausible_parts
        parts = plausible_parts(parts)
    gcams = {'wrist': wrist_camera(GOAL_Q), 'left': cams['left'], 'right': cams['right']}
    targets = targets_from_goal(gdets, gcams, fx) if gdets else []
    return SceneEstimate(fx, parts, seat_positions(fx), {k: {'pos': c.pos.tolist(), 'R': c.R.tolist(), 'fovy': c.fovy} for k, c in cams.items()}, targets)

def _real(images: dict, obs: dict | None=None) -> bool:
    if (os.environ.get('RC_REAL_MODE') or 'off').strip().lower() == 'off':
        return False
    from .real_mode import decide
    obs = obs or {}
    return decide(images, (obs.get('proprio') or {}).get('joint_pos'), obs.get('episode_id'), obs.get('step'))

class Estimator:

    def __init__(self, weights_dir: str | Path, device: str | None=None, threshold: float | None=None):
        import torch
        from safetensors.torch import load_file
        from .model import KeypointNet
        weights_dir = Path(weights_dir)
        cfg = json.loads((weights_dir / 'config.json').read_text())
        self.device = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.model = KeypointNet(cfg.get('backbone', 'resnet18'), pretrained=False)
        self.model.load_state_dict(load_file(str(weights_dir / 'model.safetensors')))
        self.model.to(self.device).eval()
        self.stride = int(cfg.get('stride', 4))
        self.threshold = float(os.environ.get('RC_NET_THRESHOLD', '0.5')) if threshold is None else threshold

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
        imgs = {f's/{k}': decode_image(v) for k, v in obs['images'].items()}
        imgs.update({f'g/{k}': decode_image(v) for k, v in (obs.get('goal') or {}).items()})
        found = self.detect(imgs)
        dets = {k[2:]: v for k, v in found.items() if k.startswith('s/')}
        gdets = {k[2:]: v for k, v in found.items() if k.startswith('g/')}
        real = _real({k[2:]: v for k, v in imgs.items() if k.startswith('s/')}, obs)
        info: dict = {}
        if os.environ.get('RC_NET_REFINE', '1') != '0':
            from .net_post import refine
            metric = os.environ.get('RC_NET_METRIC', 'safe')
            dets = refine(dets, obs['proprio']['joint_pos'], min_votes=float(os.environ.get('RC_NET_MIN_VOTES', '0.8')), real=real, metric=False if metric in ('', '0', 'off') else metric, info=info)
        scene = scene_from_detections(dets, gdets, obs['proprio']['joint_pos'], real=real)
        from .net_post import classical_targets, finish
        scene = finish(scene, info)
        if os.environ.get('RC_NET_GOALS', 'classical') == 'classical':
            t = classical_targets({k[2:]: v for k, v in imgs.items() if k.startswith('s/')}, {k[2:]: v for k, v in imgs.items() if k.startswith('g/')}, obs['proprio']['joint_pos'], str(obs.get('instruction') or ''))
            if t is not None:
                scene.targets = t
            fuse = os.environ.get('RC_NET_FUSE', '0')
            if fuse not in ('', '0', 'off'):
                from .net_post import fuse_classical
                scene = fuse_classical(scene, info, table='v3' if fuse == '1' else fuse)
        return scene
_EST: Estimator | None = None
_LOCK = threading.Lock()

def estimate_classical(obs: dict) -> SceneEstimate:
    from .classical import detect
    imgs = {k: decode_image(v) for k, v in obs['images'].items()}
    goal = {k: decode_image(v) for k, v in (obs.get('goal') or {}).items()}
    from .classical import refine_scene
    boxes = None
    if os.environ.get('RC_DETECTOR', '').lower() == 'classical+w3joe':
        from .w3joe_detector import get
        boxes = get()
    dets, gdets, info = detect(imgs, goal, obs['proprio']['joint_pos'], NOMINAL_SIDE, box_detector=boxes, instruction=str(obs.get('instruction') or ''))
    return refine_scene(scene_from_detections(dets, gdets, obs['proprio']['joint_pos'], real=_real(imgs, obs)), info)

def estimate(obs: dict) -> SceneEstimate:
    global _EST
    if os.environ.get('RC_DETECTOR', '').lower() in ('classical', 'classical+w3joe'):
        return estimate_classical(obs)
    with _LOCK:
        if _EST is None:
            root = Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')
            _EST = Estimator(root / 'perception' if (root / 'perception' / 'config.json').exists() else root)
    return _EST.estimate(obs)
