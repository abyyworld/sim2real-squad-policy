"""Part classifier for the classical detector: the YOLO11s-pose detector published by w3joe in the Hugging Face
repo w3joe/rc-qwen-visionik-policy (perception/detector.pt + classes.json; repo licence Apache-2.0, the checkpoint
itself is stamped AGPL-3.0 by Ultralytics; see coord/tasks/16 before shipping it). 13 kit classes + fixture.

Loaded without full unpickling: torch.load(weights_only=True) with an allowlist of exactly the classes its pickle
references (torch layers and Ultralytics YOLO11-pose blocks, checked with pickletools). Needs ultralytics (in the
judged image's lock file, 8.4.216).

    det = W3joeDetector("/weights/w3joe/detector.pt")
    det.detect(rgb)  # -> [{"cls": "nut_m30", "conf": 0.93, "box": (x0, y0, x1, y1), "centre": (u, v), "kpts": 6x2}]
    Nut / washer keypoints (classes.json): 0 centre, 1 local_x (+AF/2 along the face's x), 2 local_y (+AF/2 along y).
"""

from __future__ import annotations

import collections
import os
from pathlib import Path

import numpy as np


def _safe_globals() -> list:
    import torch.nn as nn
    import ultralytics.nn.modules.block as B
    import ultralytics.nn.modules.conv as C
    import ultralytics.nn.modules.head as H
    import ultralytics.nn.tasks as T

    return [set, collections.OrderedDict, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d,
            nn.Identity, nn.MaxPool2d, nn.Upsample, B.Attention, B.Bottleneck, B.C2PSA, B.C3k, B.C3k2, B.DFL,
            B.PSABlock, B.SPPF, C.Concat, C.Conv, C.DWConv, H.Pose, T.PoseModel]


class W3joeDetector:
    def __init__(self, path: str | Path, conf: float = 0.25, device: str | None = None):
        os.environ.setdefault("YOLO_OFFLINE", "1")  # no update checks or downloads from the judged container
        import torch
        from ultralytics.models.yolo.pose import PosePredictor

        torch.serialization.add_safe_globals(_safe_globals())
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
        model = (ck.get("ema") or ck["model"]).float().eval()
        self.names = dict(model.names)
        dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.pred = PosePredictor(overrides={"imgsz": 640, "conf": conf, "verbose": False, "device": dev,
                                             "save": False})
        self.pred.setup_model(model)

    def detect(self, rgb: np.ndarray) -> list[dict]:
        img = np.asarray(rgb)
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
        r = self.pred(source=np.ascontiguousarray(img[..., ::-1]))[0]  # Ultralytics wants BGR arrays
        out = []
        kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else [None] * len(r.boxes)
        for c, s, xy, kp in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), kps):
            out.append({"cls": self.names[int(c)], "conf": float(s), "box": tuple(xy),
                        "centre": ((xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2),
                        "kpts": None if kp is None else kp[:, :2].astype(float)})
        return out


_DET: W3joeDetector | None = None


def default_path() -> Path | None:
    """$RC_W3JOE_DETECTOR, else <weights>/w3joe/detector.pt or <weights>/perception/detector.pt
    (weights = $RC_WEIGHTS_DIR or /weights)."""
    if os.environ.get("RC_W3JOE_DETECTOR"):
        return Path(os.environ["RC_W3JOE_DETECTOR"])
    root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
    for p in (root / "w3joe" / "detector.pt", root / "perception" / "detector.pt"):
        if p.exists():
            return p
    return None


def get() -> W3joeDetector | None:
    """The shared detector, or None when its weights or ultralytics are missing (the classical size model
    then classifies alone)."""
    global _DET
    if _DET is None:
        path = default_path()
        if path is None or not path.exists():
            return None
        try:
            _DET = W3joeDetector(path)
        except Exception as e:  # noqa: BLE001 - never take the policy down over the optional classifier
            print(f"[w3joe_detector] not used: {type(e).__name__}: {e}", flush=True)
            return None
    return _DET


def warmup() -> bool:
    """Load the detector and run it once on a blank frame. Call it from the policy's load() (30 min startup
    budget): the first load + inference takes ~15-20 s on CPU, which would otherwise land in the first /act."""
    det = get()
    if det is None:
        return False
    det.detect(np.zeros((360, 640, 3), np.uint8))
    return True
