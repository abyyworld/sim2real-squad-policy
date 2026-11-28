"""VLM goal reader (task V, off by default): Qwen3-VL-8B-Instruct reads the instruction + the goal views and picks,
from OUR detected parts (labelled P1..Pn on the current views), which part goes to which seat, in which order.

Prompt and output format adapted from the organisers' reference policy w3joe/rc-qwen-visionik-policy
(vlm_local/llm_planner.py, Apache-2.0, Copyright 2026 w3joe): set-of-mark candidate ids, one JSON plan
{"task", "steps": [{"part": "Pk", "dest": seat | "on:Pk", "pose"?}]}. Changes for the current engine: three goal
views (wrist close-up + left + right) instead of one goal crop, our kit ids and sizes, an optional "pose".

    reader = VLMGoalReader("/weights/qwen3_vl_8b")     # load + warm (in load())
    targets, info = reader.read(scene, obs)            # [{kit_id, seat, pose, on, part_index, conf, source}]

Model: Qwen/Qwen3-VL-8B-Instruct (Apache-2.0), bf16, greedy, ~17 GB of GPU memory.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from typing import Any

import numpy as np

SEATS = ("tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36")
SHORT = {"tray": "T", "bore_m16": "b16", "bore_m24": "b24", "bore_m30": "b30",
         "hex_m24": "h24", "hex_m30": "h30", "hex_m36": "h36"}

SYSTEM = """You are the task planner of a UR12e robot arm with a parallel gripper, working at a table with a printed \
fixture. A tested motion library executes your plan: for every step it picks the chosen part and puts it at the chosen \
destination. You do not output coordinates; you choose, from the labelled candidates, which part goes where and in \
which order. Reply with one JSON object only."""

KNOWLEDGE = """Fixture seats (labels drawn on the pictures in cyan; answer with the full seat id):
- tray (T): open tray; bolts, nuts and washers can all be dropped in it.
- bore_m16 (b16): round vertical hole, 20 mm; bore_m24 (b24): 28 mm; bore_m30 (b30): 35 mm. A bolt is inserted standing \
up (head up) into the hole of ITS size: bolt_m16 -> bore_m16, bolt_m24 -> bore_m24, bolt_m30 -> bore_m30. A bolt \
too fat for a hole cannot enter it; a thin bolt in a wide hole does not count.
- hex_m24 (h24): hex pocket 41 mm across flats; hex_m30 (h30): 51 mm; hex_m36 (h36): 60 mm. A nut is seated flat in the \
pocket of ITS size: nut_m24 -> hex_m24, nut_m30 -> hex_m30, nut_m36 -> hex_m36 ("the pocket that matches its size").
Part sizes: bolts M16 (smallest), M24, M30 (largest); nuts M12 < M16 < M20 < M24 < M30 < M36; washers M12 < M16 < M20 < M33.
Relative destination: "on:P3" = put the part on part P3 (a washer is lowered over the shank of a bolt P3 that stands on \
its head). "pose": "standing" only when the instruction asks for a bolt standing / upright / on its head."""

USER = """Instruction: "{instruction}"
Pictures, in order: 1) GOAL wrist close-up of the fixture, 2) GOAL left camera, 3) GOAL right camera: the FINISHED scene \
(every goal part in place; seat labels in cyan); 4) CURRENT left camera and 5) CURRENT right camera with candidate part ids \
drawn in yellow (P1, P2, ...) and seat labels in cyan.
Detected parts (from the perception module; model names are estimates):
{parts}

How to decide:
- The INSTRUCTION says what to do: move exactly the objects it names, to the kind of destination it names ("tray" -> tray; "hole" -> a \
bore_*; "hex pocket"/"pocket" -> a hex_*; "on the bolt" -> on:Pk). Other parts on the table (clutter, decoys, e.g. extra nuts or the other \
bolt) must NOT be touched: if the instruction names ONE bolt, output exactly ONE bolt step.
- When the instruction leaves a choice (which of two bolts or nuts; which hole/pocket "matches its size"), use the detected sizes and \
tags above and the GOAL pictures (which seat holds which part there).
- Follow the instruction's order if it gives one ("then", "first", "before", "after"); otherwise any order.
{knowledge}

The model names of detected NUTS and WASHERS are less reliable than those of bolts: for a nut, choose the pocket from the instruction \
and the GOAL pictures, not only from the detected size.
Reply with JSON only, no markdown:
{{"task": "<the instruction in your own words>", "steps": [{{"part": "<Pk>", "dest": "<seat id | on:Pk>", "pose": "<standing or empty>"}}]}}
One step per moved object (usually 1 or 2, at most 4); never use a part twice."""


def _decode(b64: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def _msize(kit: str) -> int:
    m = re.search(r"_m(\d+)", kit or "")
    return int(m.group(1)) if m else 0


def _kind(kit: str) -> str:
    return str(kit).split("_")[0]


def parts_table(scene) -> str:
    tray = np.asarray(scene.seats.get("tray", [0.63, 0.1, 0.0]), float)[:2]
    dtray = {i: float(np.linalg.norm(np.asarray(p.pos, float)[:2] - tray)) * 100 for i, p in enumerate(scene.parts)}
    tags: dict[int, list[str]] = {i: [] for i in range(len(scene.parts))}
    for kind in ("bolt", "nut", "washer"):
        grp = [i for i, p in enumerate(scene.parts) if _kind(p.kit_id) == kind]
        if len(grp) < 2:
            continue
        sizes = {i: _msize(scene.parts[i].kit_id) for i in grp}
        if len(set(sizes.values())) > 1:
            tags[min(sizes, key=sizes.get)].append(f"smallest {kind}")
            tags[max(sizes, key=sizes.get)].append(f"largest {kind}")
        tags[min(grp, key=dtray.get)].append(f"nearest the tray among {kind}s")
        tags[max(grp, key=dtray.get)].append(f"farthest from the tray among {kind}s")
    rows = []
    for i, p in enumerate(scene.parts):
        x, y = np.asarray(p.pos, float)[:2]
        rows.append(f"- P{i + 1}: {p.kit_id}, pose {p.state}, at x={x:.2f} y={y:.2f} m, {dtray[i]:.0f} cm from the tray "
                    f"centre" + (f" [{'; '.join(tags[i])}]" if tags[i] else ""))
    return "\n".join(rows) if rows else "- (none detected)"


def _cameras(scene, obs) -> tuple[dict, Any]:
    """Current side cameras (calibrated if the scene has them, else nominal) and the goal wrist camera."""
    from perception.estimator import NOMINAL_SIDE
    from perception.fk import GOAL_Q, wrist_camera
    from perception.geometry import Camera
    cams = dict(NOMINAL_SIDE)
    for k, c in (getattr(scene, "cameras", None) or {}).items():
        try:
            cams[k] = c if isinstance(c, Camera) else Camera.from_label(c)
        except Exception:  # noqa: BLE001
            pass
    return cams, wrist_camera(GOAL_Q)


def annotate(scene, obs) -> list:
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    cams, gwrist = _cameras(scene, obs)

    def label(d, x, y, text, fg):
        w = d.textlength(text, font=font)
        d.rectangle([x - 2, y - 1, x + w + 2, y + 16], fill=(0, 0, 0, 170))
        d.text((x, y), text, fill=fg, font=font)

    def draw(img, cam, parts: bool):
        im = Image.fromarray(img).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        if cam is not None:
            for sid, xyz in (scene.seats or {}).items():
                if sid in SHORT:
                    uv, ok = cam.project(np.asarray(xyz, float)[None, :])
                    if ok[0]:
                        u, v = uv[0]
                        d.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(0, 255, 255, 255))
                        label(d, u + 5, v - 7, SHORT[sid], (0, 255, 255, 255))
            if parts:
                for i, p in enumerate(scene.parts):
                    uv, ok = cam.project(np.asarray(p.pos, float)[None, :])
                    if ok[0]:
                        u, v = uv[0]
                        d.ellipse([u - 13, v - 13, u + 13, v + 13], outline=(255, 230, 0, 255), width=2)
                        label(d, u + 11, v - 22, f"P{i + 1}", (255, 230, 0, 255))
        return Image.alpha_composite(im, ov).convert("RGB")

    goal = obs.get("goal") or {}
    imgs = obs.get("images") or {}
    out = []
    if "wrist" in goal:
        out.append(draw(_decode(goal["wrist"]), gwrist, False))
    for v in ("left", "right"):
        if v in goal:
            out.append(draw(_decode(goal[v]), cams.get(v), False))
    for v in ("left", "right"):
        if v in imgs:
            out.append(draw(_decode(imgs[v]), cams.get(v), True))
    return out


def parse_plan(raw: str) -> dict | None:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", raw, re.S)
    for cand in (raw, m.group(0) if m else None):
        if not cand:
            continue
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except Exception:  # noqa: BLE001
            continue
    return None


def _norm_dest(d: Any) -> str:
    if isinstance(d, dict):
        for k, v in d.items():
            if k == "on":
                return f"on:{v}"
            if k in ("seat", "dest"):
                return _norm_dest(v)
    s = str(d or "").strip().lower().replace(" ", "")
    inv = {v.lower(): k for k, v in SHORT.items()}
    s = inv.get(s, s)
    if s.startswith("on:"):
        return "on:" + s[3:].upper()
    return s


def plan_to_targets(data: dict, scene) -> tuple[list[dict], list[str]]:
    """JSON plan -> scene.targets entries in the text-goal format (kit_id, seat, pose, on, part_index, on_index)."""
    out, problems, used = [], [], set()
    pidx = lambda s: int(s[1:]) - 1 if re.fullmatch(r"P\d+", s) and 0 < int(s[1:]) <= len(scene.parts) else None  # noqa: E731
    for k, s in enumerate(data.get("steps") or []):
        if not isinstance(s, dict) or "part" not in s:
            continue
        i = pidx(str(s["part"]).strip().upper())
        if i is None or i in used:
            problems.append(f"step {k}: bad or repeated part {s.get('part')!r}")
            continue
        dest = _norm_dest(s.get("dest", s.get("destination", "")))
        pose = "standing" if str(s.get("pose") or "").lower() in ("standing", "upright") else ""
        t = {"kit_id": scene.parts[i].kit_id, "seat": "", "pose": pose, "on": "", "part_index": i, "conf": 1.0,
             "source": "vlm"}
        if dest in SEATS:
            t["seat"] = dest
        elif dest.startswith("on:") and pidx(dest[3:]) is not None and pidx(dest[3:]) != i:
            t.update(on=scene.parts[pidx(dest[3:])].kit_id, on_index=pidx(dest[3:]))
        else:
            problems.append(f"step {k}: bad destination {dest!r}")
            continue
        used.add(i)
        out.append(t)
    return out, problems


class VLMGoalReader:
    def __init__(self, path: str, device: str = "cuda", max_new_tokens: int = 320, warm: bool = True) -> None:
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import Qwen3VLForConditionalGeneration as Cls
        except ImportError:
            from transformers import AutoModelForImageTextToText as Cls
        self.torch = torch
        t0 = time.time()
        self.model = Cls.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device).eval()
        self.processor = AutoProcessor.from_pretrained(path)
        self.max_new_tokens = max_new_tokens
        self.load_s = time.time() - t0
        if warm:
            from PIL import Image
            self.chat("", "Reply with the word ok.", [Image.new("RGB", (640, 360), (90, 90, 90))] * 5, 4)

    def chat(self, system: str, text: str, images: list, max_new_tokens: int) -> tuple[str, dict]:
        torch = self.torch
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
        msgs.append({"role": "user", "content": [{"type": "image", "image": im} for im in images]
                     + [{"type": "text", "text": text}]})
        inputs = self.processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                    return_tensors="pt").to(self.model.device)
        n_in = int(inputs["input_ids"].shape[1])
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, n_in:]
        txt = self.processor.batch_decode(gen, skip_special_tokens=True)[0]
        return txt, {"latency_s": round(time.time() - t0, 3), "tokens_in": n_in, "tokens_out": int(gen.shape[1])}

    def read(self, scene, obs: dict) -> tuple[list[dict], dict]:
        """One call (plus one retry on unparseable output). [] on failure: the caller keeps its own goals."""
        images = annotate(scene, obs)
        prompt = USER.format(instruction=obs.get("instruction") or "", parts=parts_table(scene), knowledge=KNOWLEDGE)
        info: dict[str, Any] = {"calls": []}
        data = None
        for _ in range(2):
            raw, st = self.chat(SYSTEM, prompt, images, self.max_new_tokens)
            info["calls"].append(st)
            info["raw"] = raw[:800]
            data = parse_plan(raw)
            if data and isinstance(data.get("steps"), list):
                break
        if not data or not isinstance(data.get("steps"), list):
            info["problems"] = ["unparseable plan"]
            return [], info
        targets, info["problems"] = plan_to_targets(data, scene)
        return targets, info


# ------------------------------------------------------------------------------ judged-path switch (default off)
# Hook (policy/sources.py, owned by the policy session):  in _estimator_load: vlm_goals.load(weights, config);
# in estimate_scene: return vlm_goals.apply(<scene with text goals>, obs).
_READER: VLMGoalReader | None = None
_CACHE: dict[Any, list[dict]] = {}


def _log(msg: str) -> None:
    import sys
    print(f"[policy] vlm goals: {msg}", file=sys.stderr, flush=True)


def load(weights, config: dict | None = None) -> None:
    """policy.json "goals": "vlm" (or env RC_GOALS=vlm) -> load Qwen3-VL from <weights>/qwen3_vl_8b and warm it.
    Any failure is logged LOUDLY and leaves our own goals in charge."""
    global _READER
    import os
    from pathlib import Path
    want = (os.environ.get("RC_GOALS") or str((config or {}).get("goals") or "")).lower()
    if want != "vlm":
        return
    path = Path(os.environ.get("RC_VLM_PATH") or Path(weights) / "qwen3_vl_8b")
    t0 = time.time()
    try:
        _READER = VLMGoalReader(str(path))
        _log(f"loaded + warmed from {path} in {time.time() - t0:.1f} s")
    except Exception as exc:  # noqa: BLE001
        _READER = None
        _log(f"FAILED TO LOAD from {path} ({exc!r}): FALLING BACK TO TEXT GOALS FOR EVERY EPISODE")


def apply(scene, obs: dict):
    """Replace scene.targets with the VLM's goals (one call per episode, cached); our goals on any failure."""
    if _READER is None or scene is None:
        return scene
    key = obs.get("episode_id") or id(obs)
    if key not in _CACHE:
        try:
            targets, info = _READER.read(scene, obs)
            lat = [c.get("latency_s") for c in info.get("calls", [])]
            if not targets:
                _log(f"FAILED (no executable plan: {info.get('problems')}, raw {info.get('raw', '')[:200]!r}): "
                     f"FALLING BACK TO TEXT GOALS")
            else:
                _log(f"{[(t['kit_id'], t['seat'], t['on']) for t in targets]} replace "
                     f"{[(t.get('kit_id'), t.get('seat')) for t in scene.targets]} (latency {lat})")
        except Exception as exc:  # noqa: BLE001
            targets = []
            _log(f"FAILED ({exc!r}): FALLING BACK TO TEXT GOALS")
        _CACHE.clear()
        _CACHE[key] = targets
    if _CACHE[key]:
        scene.vlm_fallback_targets = [dict(t) for t in scene.targets]
        scene.targets = [dict(t) for t in _CACHE[key]]
    return scene
