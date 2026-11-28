"""Scene sources and planners for policy/sim2real.py.

A planner is built from the episode's first observation (`make_planner`, run off the request thread) and
then produces joint_delta dicts ({"values": [6], "gripper": g}) in order:
    planner.produce(n) -> list of up to n actions; [] once the plan is finished (planner.done).

- OraclePlanner (RC_MODE=oracle, local testing only): the organisers' engine in-process, reset to the
  episode's seed (found by matching the step-0 side images against each candidate seed), with
  Komiljon's Expert (data/expert.py) driving that shadow copy. Settings: RC_ENGINE_DIR (folder holding
  rc_engine/), RC_ORACLE_SEEDS (default 0-19), RC_ORACLE_PROFILES (default public), RC_ORACLE_TASKS
  (shadow envs to build at load).
- EstimatePlanner (RC_MODE=estimate, the judged path): perception.estimator.Estimator(weights).estimate(obs)
  -> SceneEstimate (task 09) -> the expert through its env interface (task 11). Holds until both exist.
- SmolVLAPlanner (RC_MODE=smolvla, auto when /weights/config.json says "type": "smolvla"): task 07's
  fine-tuned SmolVLA, closed loop on the newest observation. It predicts ABSOLUTE joint targets
  (50 x 7, 20 Hz); the first CHUNK rows become deltas against our commanded target, clipped to 0.049,
  gripper = row[6] / 0.8. State = joint_pos + [0.8 * gripper]; camera1/2/3 = wrist/left/right.
- HoldPlanner: no motion (the session sends holds).

Every optional import is inside try/except ImportError (the judge's static check, KSI-019). All engine
work runs on one worker thread: MuJoCo's GL contexts belong to the thread that made them.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np

HERE = Path(__file__).resolve().parent


def _log(msg: str) -> None:
    print(f"[sim2real] {msg}", flush=True)


class Planner(Protocol):
    done: bool
    closed_loop: bool  # True: produce(n, obs) needs the newest observation, one chunk at a time

    def produce(self, n: int, obs: dict | None = None) -> list[dict]: ...


class HoldPlanner:
    done = True
    closed_loop = False

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        return []


# ---------------------------------------------------------------------------------------- shared
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim2real-engine")


def _on_worker(fn, *args, **kwargs):
    return _WORKER.submit(fn, *args, **kwargs).result()


def _parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def decode_jpeg(b64: str) -> np.ndarray:
    from PIL import Image  # in the judged image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def prepare(mode: str, config: dict, weights: Path) -> None:
    """Load-time work for the mode (runs in load(), before /readyz flips)."""
    if mode == "oracle":
        _on_worker(_oracle_prepare)
    elif mode == "estimate":
        _estimator_load(weights)
    elif mode == "smolvla":
        _smolvla_load(weights)


def make_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner:
    if mode == "hold":
        return HoldPlanner()
    if mode == "oracle":
        return _on_worker(OraclePlanner.start, obs)
    if mode == "estimate":
        return EstimatePlanner.start(obs, config)
    if mode == "smolvla":
        return SmolVLAPlanner(obs)
    raise ValueError(f"unknown RC_MODE {mode!r}")


# ---------------------------------------------------------------------------------------- oracle
_ENVS: dict[str, Any] = {}


def _engine_dir() -> Path:
    if os.environ.get("RC_ENGINE_DIR"):
        return Path(os.environ["RC_ENGINE_DIR"])
    for root in (HERE.parent.parent, HERE.parent):
        p = root / "third_party" / "reality-check-contestants" / "engine"
        if (p / "rc_engine").is_dir():
            return p
    raise RuntimeError("oracle mode needs the engine: set RC_ENGINE_DIR to the folder holding rc_engine/")


def _oracle_prepare() -> None:
    eng = str(_engine_dir())
    if eng not in sys.path:
        sys.path.insert(0, eng)
    try:
        from rc_engine.tasks import tabletop  # noqa: F401  (local engine only; not in the judged image)
    except ImportError as exc:
        raise RuntimeError(f"oracle mode needs rc_engine from {eng}: {exc}") from exc
    for name in [t for t in os.environ.get("RC_ORACLE_TASKS", "").split(",") if t]:
        _shadow_env(name)
    _log(f"oracle: engine {eng}, shadow envs {sorted(_ENVS)}")


def _shadow_env(task_id: str):
    env = _ENVS.get(task_id)
    if env is None:
        try:
            from rc_engine.tasks.tabletop import TabletopEnv
        except ImportError as exc:
            raise RuntimeError(f"oracle mode needs rc_engine: {exc}") from exc
        t0 = time.monotonic()
        env = TabletopEnv(task_id)
        _ENVS[task_id] = env
        _log(f"oracle: built shadow env {task_id} in {time.monotonic() - t0:.1f} s")
    return env


def _expert_class():
    # data/expert.py imports its sibling as top-level `scene`, so data/ itself goes on the path.
    for root in (HERE.parent, HERE.parent.parent):
        d = root / "data"
        if (d / "scene.py").is_file() and str(d) not in sys.path:
            sys.path.append(str(d))
            break
    try:
        from data.expert import Expert  # Komiljon's expert, unchanged (vendored into the public repo)
    except ImportError as exc:
        raise RuntimeError(f"data/expert.py is not importable: {exc}") from exc
    return Expert


class OraclePlanner:
    """The expert on a shadow engine at the episode's own seed (privileged state; never judged)."""

    closed_loop = False

    def __init__(self, env, seed: int, profile: str) -> None:
        self.env, self.seed, self.profile = env, seed, profile
        self.gen = _expert_class()(env).actions()
        self.done = False
        self.qpos_after: list[np.ndarray] = []  # shadow joints after each produced action, for divergence logs

    @classmethod
    def start(cls, obs: dict[str, Any]) -> "OraclePlanner":
        env = _shadow_env(obs["task_id"])
        want = {v: decode_jpeg(obs["images"][v]).astype(np.int16) for v in ("left", "right")}
        seeds = _parse_range(os.environ.get("RC_ORACLE_SEEDS", "0-19"))
        profiles = [p for p in os.environ.get("RC_ORACLE_PROFILES", "public").split(",") if p]
        best = None
        t0 = time.monotonic()
        env.render = True
        for profile in profiles:
            for seed in seeds:
                raw = env.reset(seed, {"profile": profile})
                err = float(np.mean([np.abs(raw.images[v].astype(np.int16) - want[v]).mean() for v in want]))
                if best is None or err < best[0]:
                    best = (err, seed, profile)
                if err < 2.0:  # JPEG noise only: this is the episode
                    break
            if best and best[0] < 2.0:
                break
        err, seed, profile = best
        if err >= 2.0:
            raise RuntimeError(f"no candidate seed matches the step-0 images (best {seed}/{profile}: {err:.1f})")
        env.reset(seed, {"profile": profile})
        env.render = False  # the expert needs no images; physics are unchanged
        _log(f"oracle: {obs['task_id']} is seed {seed} ({profile}), image error {err:.2f}, "
             f"matched in {time.monotonic() - t0:.1f} s")
        return cls(env, seed, profile)

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        return _on_worker(self._produce, n)

    def _produce(self, n: int) -> list[dict]:
        try:
            from rc_engine.schema import JointDelta
        except ImportError as exc:
            raise RuntimeError(f"oracle mode needs rc_engine: {exc}") from exc
        out = []
        while len(out) < n and not self.done:
            a = next(self.gen)
            a = {"values": [float(v) for v in a["values"]], "gripper": float(a["gripper"])}
            res = self.env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            out.append(a)
            self.qpos_after.append(self.env.data.qpos[:6].copy())
            if res.done:
                self.done = True
                _log(f"oracle: shadow episode done at step {self.env.step_count}, success {res.success}, "
                     f"score {res.score:.2f}")
        return out


# ---------------------------------------------------------------------------------------- estimate
_ESTIMATOR: Any = None


def _estimator_load(weights: Path) -> None:
    """Akbar's estimator (task 09): perception.estimator.Estimator(weights_dir), loaded once."""
    global _ESTIMATOR
    try:
        from perception.estimator import Estimator  # vendored into the public repo
    except ImportError as exc:
        _log(f"estimate: perception.estimator not available ({exc}); episodes will hold")
        return
    t0 = time.monotonic()
    try:
        _ESTIMATOR = Estimator(weights)
    except Exception as exc:  # missing or bad weights: hold rather than fail load() (never ready = no score)
        _log(f"estimate: estimator failed to load from {weights} ({exc!r}); episodes will hold")
        return
    _log(f"estimate: estimator loaded from {weights} in {time.monotonic() - t0:.1f} s")


def estimate_scene(obs: dict[str, Any]):
    """obs -> SceneEstimate (fixture, seats, parts, targets [{kit_id, seat}]), or None without an estimator."""
    return None if _ESTIMATOR is None else _ESTIMATOR.estimate(obs)


class EstimatePlanner:
    """SceneEstimate -> an env-like scene for the expert (task 11 interface) -> actions. Not wired yet.

    The expert reads model, data, ctrl_range, target, task, part_body, part_pose, bolt_points, seated_pose
    and seats from its env. Its commanded target must start at the step-0 proprio.joint_pos (the real arm
    is not exactly at HOME_Q); all geometry from perception.fk on joint_pos, never ee_pos / ee_quat."""

    @classmethod
    def start(cls, obs: dict[str, Any], config: dict) -> Planner:
        t0 = time.monotonic()
        scene = estimate_scene(obs)
        if scene is None:
            return HoldPlanner()
        _log(f"estimate: scene in {time.monotonic() - t0:.2f} s: {scene!r}"[:400])
        raise NotImplementedError("SceneEstimate -> expert scene (task 11 interface) is not wired yet")


# ---------------------------------------------------------------------------------------- smolvla
_VLA: dict[str, Any] = {}
VLA_ROWS = int(os.environ.get("RC_VLA_ROWS", "16"))


def detect_mode(weights: Path) -> str | None:
    """'smolvla' when the mounted snapshot is a SmolVLA checkpoint (config.json "type")."""
    try:
        import json

        return "smolvla" if json.loads((weights / "config.json").read_text()).get("type") == "smolvla" else None
    except Exception:
        return None


def _smolvla_load(weights: Path) -> None:
    """Load task 07's checkpoint from /weights (its SmolVLM2 backbone is inside, in a subfolder)."""
    try:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    except ImportError as exc:
        _log(f"smolvla: lerobot/torch not importable ({exc}); episodes will hold")
        return
    t0 = time.monotonic()
    try:
        cfg = PreTrainedConfig.from_pretrained(str(weights))
        backbone = weights / "SmolVLM2-500M-Video-Instruct"
        if backbone.is_dir():
            cfg.vlm_model_name = str(backbone)
        device = os.environ.get("RC_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg.device = device
        policy = get_policy_class(cfg.type).from_pretrained(str(weights), config=cfg)
        policy.eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(weights),
                                             preprocessor_overrides={"device_processor": {"device": device}})
        pc = policy.config
        visual = [k for k, f in pc.input_features.items() if f.type.name == "VISUAL"]
        state_key = next((k for k, f in pc.input_features.items() if f.type.name == "STATE"), None)
        _VLA.update(policy=policy, pre=pre, post=post, cfg=pc, visual=visual, state_key=state_key,
                    state_dim=pc.input_features[state_key].shape[0] if state_key else 0, device=device)
    except Exception as exc:
        _log(f"smolvla: failed to load from {weights} ({exc!r}); episodes will hold")
        _VLA.clear()
        return
    _log(f"smolvla: loaded on {device}, cameras {visual}, state {state_key} in {time.monotonic() - t0:.1f} s")
    try:  # warm up so the first episode does not pay for kernels and caches
        _on_worker(_smolvla_chunk, _dummy_obs())
    except Exception as exc:
        _log(f"smolvla: warmup failed ({exc!r})")


def _dummy_obs() -> dict:
    import base64 as b64
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (640, 360)).save(buf, format="JPEG")
    jpg = b64.b64encode(buf.getvalue()).decode()
    return {"images": {v: jpg for v in ("wrist", "left", "right")}, "instruction": "warm up",
            "proprio": {"joint_pos": [0.0] * 6, "gripper": 1.0}}


def _smolvla_chunk(obs: dict) -> np.ndarray:
    """One observation -> (rows, 7) absolute targets [q1..q6, gripper opening 0..0.8]."""
    import torch
    import torch.nn.functional as F

    v = _VLA
    pc = v["cfg"]
    images = obs["images"]
    frame: dict[str, Any] = {}
    for key, view in zip(v["visual"], ("wrist", "left", "right")):
        t = torch.from_numpy(np.ascontiguousarray(decode_jpeg(images[view]).astype(np.float32).transpose(2, 0, 1) / 255.0))
        shape = tuple(pc.input_features[key].shape)
        if tuple(t.shape[1:]) != shape[1:]:
            t = F.interpolate(t[None], size=shape[1:], mode="bilinear", align_corners=False)[0]
        frame[key] = t
    if v["state_key"]:
        p = obs["proprio"]
        state = [float(x) for x in p["joint_pos"][:6]] + [0.8 * float(p.get("gripper", 1.0))]
        state = (state + [0.0] * v["state_dim"])[: v["state_dim"]]
        frame[v["state_key"]] = torch.tensor(state, dtype=torch.float32)
    text = obs.get("instruction")
    frame["task"] = text if isinstance(text, str) and text.strip() else "move the arm"
    with torch.inference_mode():
        batch = v["pre"](frame)
        chunk = v["policy"].predict_action_chunk(batch)
        try:
            chunk = v["post"](chunk)
        except Exception:  # some postprocessors take one row at a time
            chunk = torch.stack([torch.as_tensor(v["post"](chunk[:, i])) for i in range(chunk.shape[1])], dim=1)
    arr = torch.as_tensor(chunk).detach().float().cpu().numpy()
    arr = arr.reshape(-1, arr.shape[-1])
    return np.nan_to_num(arr[:, :7])


class SmolVLAPlanner:
    """Task 07's SmolVLA, closed loop: each chunk from the newest observation, absolute -> delta."""

    closed_loop = True

    def __init__(self, obs: dict) -> None:
        if not _VLA:
            raise RuntimeError("smolvla is not loaded")
        self.done = False
        self.target = np.asarray(obs["proprio"]["joint_pos"], float).copy()  # our commanded target

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        if obs is None:
            return []
        rows = _on_worker(_smolvla_chunk, obs)[: min(n, VLA_ROWS)]
        out = []
        for row in rows:
            delta = np.clip(row[:6] - self.target, -0.049, 0.049)
            self.target = self.target + delta
            out.append({"values": delta.tolist(), "gripper": float(np.clip(row[6] / 0.8, 0.0, 1.0))})
        return out
