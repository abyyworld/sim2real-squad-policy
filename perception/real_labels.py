"""Weak labels from the real kickoff demos, for fine-tuning the keypoint network on real photos (task 13).

    python -m perception.real_labels --data KICKOFF_DIR --weights V3_DIR --out OUT [--frames 10]

Nobody annotated the 90 real episodes, but they carry free labels:
- part: the TCP at the first gripper close = where the grasped part lies on the table (+-1-2 cm; for a bolt it
  can be up to a bolt length from the centre). The part does not move before that, so every earlier frame has it,
  and the wrist camera (exact from FK) sees it from many poses as the arm approaches. Its exact kit id is unknown:
  only the family from the instruction (bolt / nut / any).
- fixture: the fixture never moves. The sim-trained network's own fit at frame 0 is stable on real photos
  (R1: yaw 0.1 deg, +-0.5 mm), so its keypoints projected into every frame are pseudo-labels.
- side cameras: calibrated per episode on that fixture fit (they are static).
- places that are certainly NOT parts: hazard tape, the fixture, glare (eval_real.region_masks).

Per sample folder real__ep<E>__f<F>/: wrist.jpg left.jpg right.jpg + real.json
    {episode, frame, task, family, views: {view: {fixture: {name: [u, v]}, part: [u, v] | null, part_r: px}}}

`RealDataset` turns them into the training tuple of perception/dataset.py (see `KeypointDataset.__getitem__`):
- fixture channels: Gaussian targets, half weight (pseudo-labels); robot channels: no loss;
- part channels: penalised (target 0) only on tape / fixture / glare pixels away from the part: other real objects
  on the table are not labelled, so the rest of the image gives no part loss;
- the part: "some centre channel of the right family fires somewhere within part_r of the label" (a max over
  classes and pixels), which tolerates the unknown size and the label's offset.
Hold out whole episodes for testing (HOLDOUT), never frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .schema import CHANNELS, INDEX, NUM_CHANNELS, PART_CLASSES

VIEWS = ("wrist", "left", "right")
STRIDE = 4
HOLDOUT = tuple(e for e in range(90) if e % 9 in (0, 4))  # 20 real episodes never trained on
PART_CH = np.array([g in PART_CLASSES for g, _ in CHANNELS])
FIXTURE_CH = np.array([g == "fixture" for g, _ in CHANNELS])


def family_of(task: str) -> str:
    t = task.lower()
    return "nut" if "nut" in t else "bolt" if "bolt" in t else "washer" if "washer" in t else "any"


def family_channels(family: str) -> np.ndarray:
    m = np.zeros(NUM_CHANNELS, np.float32)
    for c in PART_CLASSES:
        if family == "any" or c.startswith(family):
            m[INDEX[(c, "centre")]] = 1.0
    return m


def build(data: str, weights: str, out: str, frames: int = 10, part_mm: float = 35.0) -> int:
    from PIL import Image

    from .estimator import NOMINAL_SIDE, Estimator
    from .eval_real import CLOSE_DROP, PART_Z, Kickoff, as_judged, radius_px
    from .fk import wrist_camera
    from .scene import FIXTURE_LOCAL, _fixture_world, calibrate_from_fixture, fixture_from_wrist

    ds = Kickoff(Path(data))
    w = Path(weights)
    est = Estimator(w / "perception" if (w / "perception" / "config.json").exists() else w, threshold=0.5)
    names = list(FIXTURE_LOCAL)
    made = 0
    for ep in range(len(ds.episodes)):
        s = ds.state[ep]
        label = ds.grasp(ep)
        closed = np.nonzero(s[:, 6] < s[0, 6] - CLOSE_DROP)[0]
        if label is None or not len(closed):
            continue
        rgb0 = {v: ds.frame(ep, v, 0) for v in VIEWS}
        dets = est.detect({v: as_judged(rgb0[v]) for v in VIEWS})
        fx = fixture_from_wrist(dets.get("wrist", []), wrist_camera(s[0, :6]))
        if fx is None or fx.get("points", 0) < 6:
            print(f"ep {ep}: no fixture fit, skipped", flush=True)
            continue
        side = {v: calibrate_from_fixture(NOMINAL_SIDE[v], dets.get(v, []), fx)[0] for v in ("left", "right")}
        fx_world = _fixture_world(fx["pos"][0], fx["pos"][1], fx["yaw"], names)
        part = np.array([label[0], label[1], PART_Z])
        last = max(int(closed[0]) - 8, 0)
        for f in sorted({int(x) for x in np.linspace(0, last, frames)}):
            cams = {"wrist": wrist_camera(s[f, :6]), **side}
            folder = Path(out) / f"real__ep{ep:03d}__f{f:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            views = {}
            for v in VIEWS:
                rgb = rgb0[v] if f == 0 else ds.frame(ep, v, f)
                Image.fromarray(rgb).save(folder / f"{v}.jpg", quality=92)
                uv, ok = cams[v].project(fx_world)
                puv, pok = cams[v].project(part[None])
                views[v] = {"fixture": {n: [float(uv[i, 0]), float(uv[i, 1])] for i, n in enumerate(names) if ok[i]},
                            "part": [float(puv[0, 0]), float(puv[0, 1])] if pok[0] else None,
                            "part_r": float(radius_px(cams[v], part, part_mm))}
            (folder / "real.json").write_text(json.dumps({"episode": ep, "frame": f, "task": ds.task(ep),
                                                          "family": family_of(ds.task(ep)), "views": views}))
            made += 1
        print(f"ep {ep}: {made} samples so far", flush=True)
    return made


class RealDataset:
    """(sample, view) items of build()'s folders, in the 6-tuple of KeypointDataset.__getitem__."""

    def __init__(self, root: str | Path, holdout: tuple[int, ...] = HOLDOUT, augment: bool = True, repeat: int = 1):
        items = []
        for p in sorted(Path(root).rglob("real.json")):
            meta = json.loads(p.read_text())
            if meta["episode"] in holdout:
                continue
            items += [(p.parent, v, meta) for v in VIEWS]
        self.items = items * repeat
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        from PIL import Image

        from .eval_real import region_masks

        d, view, meta = self.items[i]
        u8 = np.asarray(Image.open(d / f"{view}.jpg").convert("RGB"))
        h, w = u8.shape[0] // STRIDE, u8.shape[1] // STRIDE
        lab = meta["views"][view]
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        heat = np.zeros((NUM_CHANNELS, h, w), np.float32)
        weight = np.zeros(NUM_CHANNELS, np.float32)
        for n, (u, v) in lab["fixture"].items():
            cu, cv = (u + 0.5) / STRIDE - 0.5, (v + 0.5) / STRIDE - 0.5
            heat[INDEX[("fixture", n)]] = np.exp(-((xs - cu) ** 2 + (ys - cv) ** 2) / (2 * 1.5 ** 2))
        weight[FIXTURE_CH] = 0.5 if lab["fixture"] else 0.0
        weight[PART_CH] = 1.0
        m = region_masks(u8)
        hard = (m["tape"] | m["fixture"] | m["glare"])[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE][:h, :w]
        pix = hard.astype(np.float32)[None]  # part channels: loss only on certain non-part pixels
        region = np.zeros((1, h, w), np.float32)
        fam = np.zeros(NUM_CHANNELS, np.float32)
        if lab["part"] is not None:
            cu, cv = lab["part"][0] / STRIDE, lab["part"][1] / STRIDE
            r = max(lab["part_r"] / STRIDE, 5.0) * (2.0 if meta["family"] == "bolt" else 1.0)  # grasped at one end
            near = ((xs - cu) ** 2 + (ys - cv) ** 2) <= r * r
            if near.any():
                region[0] = near
                pix[0][((xs - cu) ** 2 + (ys - cv) ** 2) <= (1.6 * r) ** 2] = 0.0
                fam = family_channels(meta["family"])
        img = u8.astype(np.float32) / 255.0
        if self.augment:  # light: these are already real photos
            from .augment import augment

            img = augment(img, None, strength=0.4, view=view)
        return img.transpose(2, 0, 1).copy(), heat, weight, pix, fam, region


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=10)
    a = ap.parse_args(argv)
    print("samples:", build(a.data, a.weights, a.out, a.frames))


if __name__ == "__main__":
    main()
