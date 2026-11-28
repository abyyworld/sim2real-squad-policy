"""Keypoint heatmap network: ResNet backbone + light FPN decoder to 1/4 resolution.

Input: (B, 3, 360, 640) RGB in [0, 1]. Output: (B, C, 90, 160) logits, one channel per
(class, keypoint) in perception.schema.CHANNELS. Runs on all three views with shared weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .schema import NUM_CHANNELS

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class KeypointNet(nn.Module):
    def __init__(self, backbone: str = "resnet18", pretrained: bool = False, width: int = 128,
                 num_channels: int = NUM_CHANNELS):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, backbone)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.l1, self.l2, self.l3, self.l4 = net.layer1, net.layer2, net.layer3, net.layer4
        chans = [m[-1].conv2.out_channels if hasattr(m[-1], "conv2") else m[-1].conv3.out_channels
                 for m in (self.l1, self.l2, self.l3, self.l4)]
        self.lat = nn.ModuleList(nn.Conv2d(c, width, 1) for c in chans)
        self.smooth = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
                                    nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(width, num_channels, 1)
        nn.init.constant_(self.head.bias, -4.0)  # start near "no keypoint here"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        x = (x - MEAN.to(x)) / STD.to(x)
        x = F.pad(x, (0, pw, 0, ph))
        c1 = self.l1(self.stem(x))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        c4 = self.l4(c3)
        p = self.lat[3](c4)
        for lat, c in ((self.lat[2], c3), (self.lat[1], c2), (self.lat[0], c1)):
            p = F.interpolate(p, size=c.shape[-2:], mode="nearest") + lat(c)
        out = self.head(self.smooth(p))
        return out[..., : h // 4, : w // 4]


def heatmap_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, pix: torch.Tensor | None = None,
                 fam: torch.Tensor | None = None, region: torch.Tensor | None = None, part_ch: torch.Tensor | None = None,
                 fam_weight: float = 0.3) -> torch.Tensor:
    """Weighted MSE on sigmoid heatmaps, with extra weight near the peaks (they are a tiny fraction of pixels).

    Weak real labels (perception/real_labels.py), all optional: `pix` (B, 1, H, W) limits the loss of the part
    channels (`part_ch`, bool (C,)) to pixels where it is 1; `fam` (B, C) + `region` (B, 1, H, W): some channel of
    `fam` must fire somewhere inside `region` (max over classes and pixels -> 1)."""
    pred = torch.sigmoid(logits)
    per_pix = (pred - target) ** 2 * (1.0 + 20.0 * target)
    if pix is not None and part_ch is not None:
        per_pix = torch.where(part_ch.view(1, -1, 1, 1), per_pix * pix, per_pix)
    per_ch = per_pix.mean(dim=(-2, -1))  # (B, C)
    num, den = (per_ch * weight).sum(), weight.sum()
    if fam is not None and region is not None:
        has = (fam.sum(1) > 0) & (region.flatten(1).sum(1) > 0)
        if has.any():
            masked = pred * fam.view(fam.shape[0], -1, 1, 1) * region
            best = masked.flatten(1).amax(1)  # (B,)
            num = num + fam_weight * (((1.0 - best) ** 2) * has).sum()
            den = den + has.sum()
    return num / den.clamp(min=1.0)


@torch.no_grad()
def decode(logits: torch.Tensor, threshold: float = 0.3, max_per_channel: int = 4, stride: int = 4) -> list[list[tuple]]:
    """Peaks per image: [(channel, u, v, score)] in input pixels, with 3x3 sub-pixel refinement."""
    heat = torch.sigmoid(logits)
    peaks = (heat == F.max_pool2d(heat, 3, stride=1, padding=1)) & (heat > threshold)
    out = []
    b, c, h, w = heat.shape
    for i in range(b):
        found = []
        for ch in range(c):
            ys, xs = torch.nonzero(peaks[i, ch], as_tuple=True)
            if len(ys) == 0:
                continue
            scores = heat[i, ch, ys, xs]
            order = torch.argsort(scores, descending=True)[:max_per_channel]
            lh = torch.log(heat[i, ch].clamp(min=1e-6))
            for k in order.tolist():
                y, x = int(ys[k]), int(xs[k])
                cx, cy = float(x), float(y)
                # Log-parabola fit through the peak and its neighbours: exact for a Gaussian peak.
                if 0 < x < w - 1:
                    a, b, c_ = float(lh[y, x - 1]), float(lh[y, x]), float(lh[y, x + 1])
                    den = a - 2 * b + c_
                    if den < 0:
                        cx += max(-0.5, min(0.5, 0.5 * (a - c_) / den))
                if 0 < y < h - 1:
                    a, b, c_ = float(lh[y - 1, x]), float(lh[y, x]), float(lh[y + 1, x])
                    den = a - 2 * b + c_
                    if den < 0:
                        cy += max(-0.5, min(0.5, 0.5 * (a - c_) / den))
                found.append((ch, (cx + 0.5) * stride - 0.5, (cy + 0.5) * stride - 0.5, float(scores[k])))
        out.append(found)
    return out


def filter_detections(found: list[tuple], threshold: float = 0.3, xclass_px: float = 0.0) -> list[tuple]:
    """Post-filter one image's peaks [(channel, u, v, score)].

    threshold: drop peaks below this score. xclass_px > 0: cross-class suppression for PART channels: where
    peaks of the same keypoint name (centre, head, face_a, ...) from different part classes lie within
    xclass_px of each other, keep only the highest-scoring one (similar-looking sizes fire in each other's
    class channels; the geometry needs one class per spot)."""
    from .schema import CHANNELS

    kept = [f for f in found if f[3] >= threshold]
    if xclass_px <= 0:
        return kept
    fixed = [f for f in kept if CHANNELS[f[0]][0] in ("fixture", "robot")]
    parts = sorted((f for f in kept if CHANNELS[f[0]][0] not in ("fixture", "robot")), key=lambda f: -f[3])
    out: list[tuple] = []
    for f in parts:
        name = CHANNELS[f[0]][1]
        if any(CHANNELS[g[0]][1] == name and CHANNELS[g[0]][0] != CHANNELS[f[0]][0]
               and (g[1] - f[1]) ** 2 + (g[2] - f[2]) ** 2 <= xclass_px ** 2 for g in out):
            continue
        out.append(f)
    return fixed + out
