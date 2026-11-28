"""Scene sources and planners for policy/sim2real.py.

A Planner hands out joint_delta dicts ({"values": [6], "gripper": g}) chunk by chunk:
    planner.next_chunk(obs, n) -> list of up to n actions, from the step of `obs` on.

- OraclePlanner (RC_MODE=oracle, local testing only): the organisers' engine in-process, reset to the
  episode's seed (found by matching the step-0 side images against each candidate seed), with
  Komiljon's Expert (data/expert.py) driving that shadow copy in lockstep. The judged engine is
  deterministic, so the shadow stays on the real episode; each chunk logs how far apart they are.
  Settings: RC_ENGINE_DIR (the engine folder with rc_engine/), RC_ORACLE_SEEDS (default 0-19),
  RC_ORACLE_PROFILES (default public), RC_ORACLE_TASKS (shadow envs to build at load).
- EstimatePlanner (RC_MODE=estimate, the judged path): perception.estimator.estimate(obs) -> SceneEstimate
  (task 09) -> the expert's scene interface (task 11). Holds until both exist.
- HoldPlanner: zero deltas, gripper held.

All engine work (MuJoCo rendering needs one GL thread) runs on one worker thread.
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
    def next_chunk(self, obs: dict[str, Any], n: int) -> list[dict]: ...


class HoldPlanner:
    def __init__(self, grip: float = 1.0) -> None:
        self.grip = float(grip)

    def next_chunk(self, obs: dict[str, Any], n: int) -> list[dict]:
        return [{"values": [0.0] * 6, "gripper": self.grip}] * n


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
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def prepare(mode: str, config: dict) -> None:
    if mode == "oracle":
        _on_worker(_oracle_prepare)


def make_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner:
    grip = float(obs.get("proprio", {}).get("gripper", 1.0))
    if mode == "hold":
        return HoldPlanner(grip)
    if mode == "oracle":
        return _on_worker(OraclePlanner.start, obs)
    if mode == "estimate":
        return EstimatePlanner.start(obs, config)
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
    from rc_engine.tasks import tabletop  # noqa: F401  (fails early if the engine is missing)

    for name in [t for t in os.environ.get("RC_ORACLE_TASKS", "").split(",") if t]:
        _shadow_env(name)
    _log(f"oracle: engine {eng}, shadow envs {sorted(_ENVS)}")


def _shadow_env(task_id: str):
    env = _ENVS.get(task_id)
    if env is None:
        from rc_engine.tasks.tabletop import TabletopEnv

        t0 = time.monotonic()
        env = TabletopEnv(task_id)
        _ENVS[task_id] = env
        _log(f"oracle: built shadow env {task_id} in {time.monotonic() - t0:.1f} s")
    return env


class OraclePlanner:
    """The expert on a shadow engine at the episode's own seed (privileged state; never judged)."""

    def __init__(self, env, seed: int, profile: str) -> None:
        from data.expert import Expert  # Komiljon's expert, unchanged

        self.env, self.seed, self.profile = env, seed, profile
        self.expert = Expert(env)
        self.gen = self.expert.actions()
        self.done = False
        self.grip = 1.0
        self.max_div = 0.0

    @classmethod
    def start(cls, obs: dict[str, Any]) -> "OraclePlanner":
        from rc_engine.schema import JointDelta  # noqa: F401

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

    def next_chunk(self, obs: dict[str, Any], n: int) -> list[dict]:
        return _on_worker(self._next_chunk, obs, n)

    def _next_chunk(self, obs: dict[str, Any], n: int) -> list[dict]:
        from rc_engine.schema import JointDelta

        env = self.env
        step = int(obs.get("step", 0))
        if step != env.step_count:
            raise RuntimeError(f"shadow at step {env.step_count}, request at {step}")
        div = float(np.max(np.abs(np.asarray(obs["proprio"]["joint_pos"]) - env.data.qpos[:6])))
        self.max_div = max(self.max_div, div)
        if div > 1e-3:
            _log(f"oracle: step {step}: shadow is {div:.4f} rad from the real arm")
        out = []
        for _ in range(n):
            if self.done:
                out.append({"values": [0.0] * 6, "gripper": self.grip})
                continue
            a = next(self.gen)
            a = {"values": [float(v) for v in a["values"]], "gripper": float(a["gripper"])}
            res = env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            self.grip = a["gripper"]
            out.append(a)
            if res.done:
                self.done = True
                _log(f"oracle: shadow episode done at step {env.step_count}, success {res.success}, "
                     f"score {res.score:.2f}, max divergence {self.max_div:.2e} rad")
                break  # the real episode ends here too; nothing more to send
        return out


# ---------------------------------------------------------------------------------------- estimate
def estimate_scene(obs: dict[str, Any]):
    """Adapter to Akbar's estimator (task 09): obs -> SceneEstimate. Swaps in when perception/estimator.py lands."""
    from perception.estimator import estimate  # type: ignore[import-not-found]

    return estimate(obs)


class EstimatePlanner:
    """SceneEstimate -> the expert's scene interface (task 11) -> actions. Not wired until both exist."""

    @classmethod
    def start(cls, obs: dict[str, Any], config: dict) -> Planner:
        try:
            scene = estimate_scene(obs)
        except ImportError as exc:
            _log(f"estimate: estimator not available yet ({exc}); holding")
            return HoldPlanner(float(obs["proprio"].get("gripper", 1.0)))
        _log(f"estimate: {scene!r}")
        # Task 11: Expert(scene, arm_model) with scene.part_pose(name), seated_pose(goal), goals.
        raise NotImplementedError("the expert's scene interface (task 11) is not wired yet")
