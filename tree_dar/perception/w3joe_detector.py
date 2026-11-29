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
    return [set, collections.OrderedDict, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.Identity, nn.MaxPool2d, nn.Upsample, B.Attention, B.Bottleneck, B.C2PSA, B.C3k, B.C3k2, B.DFL, B.PSABlock, B.SPPF, C.Concat, C.Conv, C.DWConv, H.Pose, T.PoseModel]

class W3joeDetector:

    def __init__(self, path: str | Path, conf: float=0.25, device: str | None=None):
        os.environ.setdefault('YOLO_OFFLINE', '1')
        import torch
        from ultralytics.models.yolo.pose import PosePredictor
        torch.serialization.add_safe_globals(_safe_globals())
        ck = torch.load(str(path), map_location='cpu', weights_only=True)
        model = (ck.get('ema') or ck['model']).float().eval()
        self.names = dict(model.names)
        dev = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.pred = PosePredictor(overrides={'imgsz': 640, 'conf': conf, 'verbose': False, 'device': dev, 'save': False})
        self.pred.setup_model(model)

    def detect(self, rgb: np.ndarray) -> list[dict]:
        img = np.asarray(rgb)
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
        r = self.pred(source=np.ascontiguousarray(img[..., ::-1]))[0]
        out = []
        kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else [None] * len(r.boxes)
        for c, s, xy, kp in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), kps):
            out.append({'cls': self.names[int(c)], 'conf': float(s), 'box': tuple(xy), 'centre': ((xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2), 'kpts': None if kp is None else kp[:, :2].astype(float)})
        return out
_DET: W3joeDetector | None = None

def default_path() -> Path | None:
    if os.environ.get('RC_W3JOE_DETECTOR'):
        return Path(os.environ['RC_W3JOE_DETECTOR'])
    root = Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')
    for p in (root / 'w3joe' / 'detector.pt', root / 'perception' / 'detector.pt'):
        if p.exists():
            return p
    return None

def get() -> W3joeDetector | None:
    global _DET
    if _DET is None:
        path = default_path()
        if path is None or not path.exists():
            return None
        try:
            _DET = W3joeDetector(path)
        except Exception as e:
            print(f'[w3joe_detector] not used: {type(e).__name__}: {e}', flush=True)
            return None
    return _DET

def warmup() -> bool:
    det = get()
    if det is None:
        return False
    det.detect(np.zeros((360, 640, 3), np.uint8))
    return True
