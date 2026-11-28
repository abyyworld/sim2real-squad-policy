"""Hidden-task dispatcher (task 32, default OFF): RULES.md allows branching on task_id. With policy.json
"hidden_policy": "w3joe" (or env RC_HIDDEN_POLICY=w3joe), episodes whose task_id is NOT a public task id go to the
organisers' reference policy (policy/w3ref = w3joe/rc-qwen-visionik-policy, Apache-2.0: Qwen3-VL-8B goal list +
classical vision + DLS IK + placement-v2); public tasks stay on our pipeline, unchanged.

Hook in sim2real.Sim2RealPolicy (2 lines): load(): hybrid.load(self.config, weights_dir());
act(): `if hybrid.wants(obs): return hybrid.act(obs)` before our session code.
Weights: <weights>/qwen3_vl_8b (Qwen3-VL-8B-Instruct, bf16, ~17 GB). If the VLM can't load, their hard-coded
instruction parser plans instead (their own fallback); if their policy can't even import, every episode stays ours.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

PUBLIC_IDS = {"bolt_to_tray", "bolt_and_nut_to_fixture"}
_POLICY: Any = None
_LOCK = threading.Lock()


def _log(msg: str) -> None:
    print(f"[policy] hybrid: {msg}", file=sys.stderr, flush=True)


def load(config: dict | None, weights: Path) -> None:
    global _POLICY
    want = (os.environ.get("RC_HIDDEN_POLICY") or str((config or {}).get("hidden_policy") or "")).lower()
    if want != "w3joe":
        return
    t0 = time.monotonic()
    try:
        from .w3ref.plan import HardcodedPlanner
        from .w3ref.policy import VLMPolicy
    except Exception as exc:  # noqa: BLE001
        _log(f"!!! reference policy NOT importable ({exc!r}); HIDDEN TASKS STAY ON OUR PIPELINE !!!")
        return
    planner = None
    path = Path(os.environ.get("RC_VLM_PATH") or Path(weights) / "qwen3_vl_8b")
    try:
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"{path}/config.json")
        from PIL import Image

        from .w3ref.backends import HFQwen3VL
        from .w3ref.llm_planner import VLMPlanner

        backend = HFQwen3VL(str(path), quant=os.environ.get("RC_VLM_QUANT", "bf16"))
        backend.chat("", "Reply with the word ok.", [Image.new("RGB", (640, 480), (90, 90, 90))] * 3, 4)  # warm
        planner = VLMPlanner(backend, name="qwen3vl-local")
        _log(f"Qwen3-VL loaded + warmed from {path} in {time.monotonic() - t0:.1f} s")
    except Exception as exc:  # noqa: BLE001
        _log(f"!!! Qwen3-VL FAILED to load from {path} ({exc!r}); hidden tasks use the reference policy's "
             f"HARD-CODED parser !!!")
        planner = HardcodedPlanner()
    _POLICY = VLMPolicy(planner)
    _POLICY.load()
    _log(f"LIVE: hidden task ids -> reference policy ({planner.name}); public ids {sorted(PUBLIC_IDS)} -> ours")


def wants(obs: dict) -> bool:
    return _POLICY is not None and isinstance(obs, dict) and str(obs.get("task_id")) not in PUBLIC_IDS


def act(obs: dict) -> dict:
    with _LOCK:
        action = _POLICY.act(obs)
        if obs.get("step") == 0:
            info = _POLICY.plan_info
            # counters only: nothing about a hidden task's instruction, parts or plan (RULES.md)
            _log(f"{obs.get('episode_id')}: {len(info.get('steps') or [])} plan steps, {len(info.get('goals') or [])} "
                 f"goals, fallback {info.get('used_fallback')}, {len(info.get('problems') or [])} problems, "
                 f"error {bool(info.get('error'))}, VLM latency {[c.get('latency_s') for c in _POLICY.planner_calls]}")
        return action
