"""Sim2Real Squad policy: scene estimate at step 0 -> scripted expert plan -> 16-step action chunks.

Per episode (keyed by episode_id):
  1. a scene source turns the step-0 observation into a planner (policy/sources.py):
       oracle   - local testing only: a shadow copy of the organisers' engine at the same seed, found by
                  matching the step-0 images; Komiljon's expert (data/expert.py) runs on it in lockstep.
       estimate - the judged path: perception.estimator.estimate(obs) -> SceneEstimate -> expert.
                  Until the estimator and the expert's scene interface (tasks 09, 11) land it holds.
       hold     - zero deltas, gripper held where it is.
  2. every /act returns the next CHUNK (16) joint deltas from that planner as one action_chunk.
Any planner failure falls back to holding, so a request never fails.

Mode: env RC_MODE (oracle | estimate | hold), else "mode" in /weights/policy.json, else estimate.
The action contract (rc_engine/schema.py): action_chunk of 1..16 joint_delta {values: 6 rad, |v| <= 0.05,
gripper: 0 closed .. 1 open}. Deltas add to the engine's commanded joint target, which starts at
HOME_Q (rc_engine/embodiment.py), not at docs/api.md's stale pose.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

try:  # inside the judged image, or with the starter's rc_sdk on the path
    from rc_sdk.policy import Policy
except ImportError:  # pragma: no cover - local use without the SDK
    class Policy:  # type: ignore[no-redef]
        def load(self) -> None: ...
        def act(self, obs: dict[str, Any]) -> dict[str, Any]: ...

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# In the team repo the shared code lives one level up (perception/, data/); the public repo carries copies.
for p in (ROOT, ROOT.parent):
    if (p / "perception").is_dir() and str(p) not in sys.path:
        sys.path.append(str(p))

from . import sources  # noqa: E402

CHUNK = int(os.environ.get("RC_CHUNK", "16"))
MAX_DELTA = 0.049  # under the 0.05 rad clamp
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
MAX_SESSIONS = 8


def _log(msg: str) -> None:
    print(f"[sim2real] {msg}", flush=True)


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class Session:
    """One episode: a planner, the step we expect next, and simple timing stats."""

    def __init__(self, episode_id: str, planner: sources.Planner) -> None:
        self.episode_id = episode_id
        self.planner = planner
        self.lock = threading.Lock()
        self.next_step = 0
        self.grip = 1.0
        self.cache: dict[int, dict] = {}  # step -> reply, so a repeated request gets the same answer
        self.calls = 0
        self.act_s = 0.0
        self.created = time.monotonic()


class Sim2RealPolicy(Policy):
    def __init__(self) -> None:
        self.mode = "estimate"
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()
        self.config: dict[str, Any] = {}

    # ------------------------------------------------------------------ lifecycle
    def load(self) -> None:
        cfg = weights_dir() / "policy.json"
        if cfg.is_file():
            self.config = json.loads(cfg.read_text())
        self.mode = os.environ.get("RC_MODE") or self.config.get("mode") or "estimate"
        _log(f"mode {self.mode}, chunk {CHUNK}, weights {weights_dir()}")
        sources.prepare(self.mode, self.config)

    # ------------------------------------------------------------------ act
    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        episode_id, step = str(obs.get("episode_id")), int(obs.get("step", 0))
        session = self._session(episode_id, step, obs)
        with session.lock:
            if step in session.cache:
                return session.cache[step]
            if step != session.next_step:
                _log(f"{episode_id}: step {step}, expected {session.next_step}; planner resyncs")
            try:
                actions = session.planner.next_chunk(obs, CHUNK)
            except Exception as exc:  # never fail a request: hold instead
                _log(f"{episode_id} step {step}: planner failed ({exc!r}); holding from here")
                session.planner = sources.HoldPlanner(session.grip)
                actions = session.planner.next_chunk(obs, CHUNK)
            reply = self._chunk(actions, session)
            session.next_step = step + len(reply["actions"])
            session.cache = {step: reply}
            session.calls += 1
            session.act_s += time.monotonic() - t0
            if session.calls % 10 == 0:
                _log(f"{episode_id}: {session.calls} calls, step {step}, mean act {1e3 * session.act_s / session.calls:.1f} ms")
            return reply

    def _session(self, episode_id: str, step: int, obs: dict[str, Any]) -> Session:
        with self.lock:
            s = self.sessions.get(episode_id)
            if s is not None:
                return s
            if len(self.sessions) >= MAX_SESSIONS:  # drop the oldest episode
                oldest = min(self.sessions.values(), key=lambda x: x.created)
                del self.sessions[oldest.episode_id]
        t0 = time.monotonic()
        try:
            planner = sources.make_planner(self.mode, obs, self.config)
        except Exception as exc:
            _log(f"{episode_id}: no planner ({exc!r}); holding")
            planner = sources.HoldPlanner(float(obs.get("proprio", {}).get("gripper", 1.0)))
        _log(f"{episode_id}: new episode at step {step}, task {obs.get('task_id')!r}, "
             f"planner {type(planner).__name__} in {time.monotonic() - t0:.2f} s")
        s = Session(episode_id, planner)
        s.next_step = step
        with self.lock:
            return self.sessions.setdefault(episode_id, s)

    @staticmethod
    def _chunk(actions: list[dict], session: Session) -> dict[str, Any]:
        out = []
        for a in actions[:CHUNK]:
            values = [max(-MAX_DELTA, min(MAX_DELTA, float(v))) for v in a["values"]]
            grip = max(0.0, min(1.0, float(a["gripper"])))
            session.grip = grip
            out.append({"type": "joint_delta", "values": values, "gripper": grip})
        if not out:
            out = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": session.grip}]
        return {"type": "action_chunk", "actions": out}
