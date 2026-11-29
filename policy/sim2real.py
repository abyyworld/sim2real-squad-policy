from __future__ import annotations
import collections
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
import numpy as np
try:
    from rc_sdk.policy import Policy
except ImportError:

    class Policy:

        def load(self) -> None:
            ...

        def act(self, obs: dict[str, Any]) -> dict[str, Any]:
            ...
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT.parent):
    if (p / 'perception').is_dir() and str(p) not in sys.path:
        sys.path.append(str(p))
from . import safety, sources
try:
    from . import hybrid
except Exception as _exc:
    hybrid = None
    print(f'[sim2real] hybrid dispatcher not importable ({_exc!r}); every task stays on our pipeline', flush=True)
CHUNK = int(os.environ.get('RC_CHUNK', '16'))
WAIT_S = float(os.environ.get('RC_WAIT_MS', '40')) / 1000.0
WAIT_FLOOR_S = 0.04
WAIT_CAP_S = 30.0
AHEAD = 64
MAX_DELTA = 0.049
TRACK_GUARD = 0.15
REBASE_AFTER = 20
MAX_SESSIONS = 8
RESTARTS = int(os.environ.get('RC_PLANNER_RESTARTS', '2'))
MODES = ('estimate', 'oracle', 'smolvla', 'hold')

def _log(msg: str) -> None:
    print(f'[sim2real] {msg}', flush=True)

def weights_dir() -> Path:
    return Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')

def _hold(grip: float) -> dict[str, Any]:
    return {'type': 'action_chunk', 'actions': [{'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': grip}]}
REAL_MODES = ('off', 'auto')

def _is_real_episode(episode_id: str, obs: dict[str, Any]) -> bool:
    if (os.environ.get('RC_REAL_MODE') or 'off').strip().lower() == 'off':
        return False
    try:
        from perception.real_mode import decide
    except ImportError:
        return False
    return decide(None, (obs.get('proprio') or {}).get('joint_pos'), episode_id, obs.get('step'))

class Session:

    def __init__(self, episode_id: str, obs: dict[str, Any], mode: str, config: dict) -> None:
        p = obs['proprio']
        self.episode_id = episode_id
        self.q_cmd = np.asarray(p['joint_pos'], float).copy()
        self.grip = float(p.get('gripper', 1.0))
        self.lock = threading.Lock()
        self.cond = threading.Condition()
        self.queue: collections.deque = collections.deque()
        self.finished = False
        self.stop = False
        self.replies: dict[int, tuple[np.ndarray, dict]] = {}
        self.guard_holds = 0
        self.safety = safety.Guard()
        self.carry = np.zeros(6)
        self.calls = self.holds = self.sent = 0
        self.max_act_ms = 0.0
        self.waited = 0.0
        self.wait_capped = False
        self.real = _is_real_episode(episode_id, obs)
        if self.real:
            _log(f'{episode_id}: REAL ARM (step-0 proprio): fixture from the wrist with the yaw locked, /act wait {1000.0 * WAIT_FLOOR_S:.0f} ms')
        self.latest: tuple[int, dict] = (int(obs.get('step', 0)), {**obs, '_target': self.q_cmd.tolist()})
        self.created = time.monotonic()
        self.thread = threading.Thread(target=self._produce, args=(obs, mode, config), daemon=True, name=f'sim2real-{episode_id[:16]}')
        self.thread.start()

    def _produce(self, obs: dict[str, Any], mode: str, config: dict) -> None:
        failures, used = (0, -1)
        first, home = (obs, [float(v) for v in obs['proprio']['joint_pos']])
        try:
            while not self.stop:
                t0 = time.monotonic()
                try:
                    if not failures:
                        planner = sources.make_planner(mode, obs, config)
                    else:
                        planner = (sources.resume_planner if failures <= RESTARTS else sources.fallback_planner)(mode, obs, config)
                        if planner is None:
                            _log(f'{self.episode_id}: no planner can take over in mode {mode!r}; holding')
                            break
                    _log(f"{self.episode_id}: task {obs.get('task_id')!r}, planner {type(planner).__name__} ready in {time.monotonic() - t0:.2f} s" + (f' (after {failures} failures)' if failures else ''))
                    self._drive(planner, used)
                    break
                except Exception as exc:
                    failures += 1
                    if failures > RESTARTS + 1:
                        _log(f'{self.episode_id}: planner failed ({exc!r}); the fallback failed too: holding')
                        break
                    _log(f'{self.episode_id}: planner failed ({exc!r}); ' + (f'a resuming planner takes over (restart {failures} of {RESTARTS})' if failures <= RESTARTS else 'RESTARTS USED UP: the fallback planner takes over'))
                    fresh = self._fresh_obs()
                    if fresh is None:
                        break
                    used, obs = (fresh[0] - 1, {**first, '_resume': failures, '_home': home, '_now': fresh[1]})
        finally:
            with self.cond:
                self.finished = True
                self.cond.notify_all()

    def _drive(self, planner, used: int) -> None:
        while not self.stop and (not planner.done):
            with self.cond:
                if getattr(planner, 'closed_loop', False):
                    while (self.queue or self.latest[0] <= used) and (not self.stop):
                        self.cond.wait(0.5)
                    used, obs_now = self.latest
                else:
                    while len(self.queue) >= AHEAD and (not self.stop):
                        self.cond.wait(0.5)
                    obs_now = None
            if self.stop:
                break
            batch = planner.produce(getattr(planner, 'chunk', CHUNK), obs_now)
            with self.cond:
                self.queue.extend(batch)
                self.cond.notify_all()

    def _fresh_obs(self) -> tuple[int, dict] | None:
        with self.cond:
            self.queue.clear()
            seen = self.latest[0]
            self.cond.notify_all()
            while self.latest[0] <= seen and (not self.stop):
                self.cond.wait(0.5)
            return None if self.stop else self.latest

    def reply(self, step: int, joint_pos: np.ndarray, obs: dict[str, Any] | None=None) -> dict[str, Any]:
        if obs is not None and step > self.latest[0]:
            with self.cond:
                target = self.q_cmd + self.carry
                for a in self.queue:
                    target = target + np.asarray(a['values'], float)
                self.latest = (step, {**obs, '_target': target.tolist()})
                self.cond.notify_all()
        if step in self.replies:
            before, reply = self.replies[step]
            self.q_cmd = before + sum((np.asarray(a['values']) for a in reply['actions']))
            return reply
        before = self.q_cmd.copy()
        lag = float(np.max(np.abs(self.q_cmd - joint_pos)))
        if lag > TRACK_GUARD:
            self.guard_holds += 1
            if self.guard_holds >= REBASE_AFTER:
                if self.guard_holds == REBASE_AFTER:
                    _log(f'{self.episode_id}: step {step}: lag {lag:.3f} rad did not clear; pulling the target back')
                back, _ = self.safety.step(self.q_cmd, np.clip(joint_pos - self.q_cmd, -MAX_DELTA, MAX_DELTA))
                self.q_cmd = self.q_cmd + back
                self.carry = np.zeros(6)
                reply = {'type': 'action_chunk', 'actions': [{'type': 'joint_delta', 'values': [float(v) for v in back], 'gripper': self.grip}]}
            else:
                reply = _hold(self.grip)
            self.holds += 1
            with self.cond:
                if self.latest[0] == step:
                    self.latest = (step, {**self.latest[1], '_target': (self.q_cmd + self.carry).tolist()})
        else:
            self.guard_holds = 0
            with self.cond:
                if not self.queue and (not self.finished) and (not self.carry.any()):
                    wait_s = WAIT_FLOOR_S if self.real else WAIT_S
                    timeout = wait_s
                    if wait_s > WAIT_FLOOR_S:
                        timeout = max(WAIT_FLOOR_S, min(wait_s, WAIT_CAP_S - self.waited))
                        if self.waited >= WAIT_CAP_S and (not self.wait_capped):
                            self.wait_capped = True
                            _log(f'{self.episode_id}: step {step}: blocked {self.waited:.1f} s for the planner in this episode (cap {WAIT_CAP_S:.0f} s); waiting {1000.0 * WAIT_FLOOR_S:.0f} ms per call from here on')
                    t_wait = time.monotonic()
                    self.cond.wait_for(lambda: self.queue or self.finished, timeout=timeout)
                    self.waited += time.monotonic() - t_wait
                out = []
                while len(out) < CHUNK:
                    if np.abs(self.carry).max() > 1e-06:
                        want, grip = (self.carry, self.grip)
                    elif self.queue:
                        a = self.queue.popleft()
                        want, grip = (np.asarray(a['values'], float), max(0.0, min(1.0, float(a['gripper']))))
                    else:
                        break
                    clipped = np.clip(want, -MAX_DELTA, MAX_DELTA)
                    safe, carry = self.safety.step(self.q_cmd, clipped)
                    self.carry = carry + (want - clipped)
                    self.grip = grip
                    out.append({'type': 'joint_delta', 'values': [float(v) for v in safe], 'gripper': grip})
                    self.q_cmd = self.q_cmd + safe
                if self.latest[0] == step:
                    self.latest = (step, {**self.latest[1], '_target': (self.q_cmd + self.carry).tolist()})
                self.cond.notify_all()
            if not out:
                reply = _hold(self.grip)
                self.holds += 1
            else:
                reply = {'type': 'action_chunk', 'actions': out}
                self.sent += len(out)
        self.replies = {k: v for k, v in self.replies.items() if k >= step - 64}
        self.replies[step] = (before, reply)
        return reply

class Sim2RealPolicy(Policy):

    def __init__(self) -> None:
        self.mode = 'estimate'
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()
        self.config: dict[str, Any] = {}
        self.ours: set[str] = set()

    def load(self) -> None:
        cfg = weights_dir() / 'policy.json'
        if cfg.is_file():
            try:
                self.config = json.loads(cfg.read_text())
                if not isinstance(self.config, dict):
                    raise ValueError('not a JSON object')
            except Exception as exc:
                _log(f'!!! {cfg} is unreadable ({exc!r}); IGNORING IT, defaults apply !!!')
                self.config = {}
        self.mode = os.environ.get('RC_MODE') or self.config.get('mode') or sources.detect_mode(weights_dir()) or 'estimate'
        if self.mode not in MODES:
            _log(f"!!! unknown mode {self.mode!r} (known: {', '.join(MODES)}); USING estimate !!!")
            self.mode = 'estimate'
        global WAIT_S
        if not os.environ.get('RC_WAIT_MS') and self.config.get('wait_ms') is not None:
            try:
                WAIT_S = min(max(float(self.config['wait_ms']), 0.0) / 1000.0, WAIT_CAP_S)
            except (TypeError, ValueError):
                _log(f"policy.json wait_ms {self.config['wait_ms']!r} is not a number; keeping {1000.0 * WAIT_S:.0f} ms")
        if not os.environ.get('RC_REAL_MODE') and self.config.get('real_mode') is not None:
            rm = str(self.config['real_mode']).strip().lower()
            if rm in REAL_MODES:
                os.environ['RC_REAL_MODE'] = rm
            else:
                _log(f"policy.json real_mode {self.config['real_mode']!r} is not one of {REAL_MODES}; real mode off")
        real = (os.environ.get('RC_REAL_MODE') or 'off').strip().lower()
        _log(f'mode {self.mode}, chunk {CHUNK}, wait {1000.0 * WAIT_S:.0f} ms, real mode {real}, weights {weights_dir()}')
        sources.prepare(self.mode, self.config, weights_dir())
        if self.mode == 'smolvla' and (not sources._VLA):
            _log('!!! MODE FALLBACK: smolvla did not load; USING estimate with the classical detector !!!')
            self.mode = 'estimate'
            sources.prepare(self.mode, self.config, weights_dir())
        if self.mode == 'hold':
            _log('!!! mode hold: THE ARM WILL NOT MOVE (pipeline test only) !!!')
        sources.warm_up(self.mode, self.config)
        _log(f'LIVE: mode {self.mode}' + (f', detector {sources.live()}' if self.mode == 'estimate' else ''))
        if hybrid is not None:
            try:
                hybrid.load(self.config, weights_dir())
            except Exception as exc:
                hybrid._POLICY = None
                _log(f'!!! hybrid.load failed ({exc!r}); EVERY TASK STAYS ON OUR PIPELINE !!!')

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        episode_id, step = (str(obs.get('episode_id')), int(obs.get('step', 0)))
        if hybrid is not None and episode_id not in self.ours:
            try:
                if hybrid.wants(obs):
                    return hybrid.act(obs)
            except Exception as exc:
                self.ours.add(episode_id)
                _log(f'!!! {episode_id} step {step}: the reference policy failed ({exc!r}); THIS EPISODE CONTINUES ON OUR PIPELINE !!!')
        try:
            session = self._session(episode_id, obs)
            with session.lock:
                reply = session.reply(step, np.asarray(obs['proprio']['joint_pos'], float), obs)
                ms = 1000.0 * (time.monotonic() - t0)
                session.calls += 1
                session.max_act_ms = max(session.max_act_ms, ms)
                if session.calls % 25 == 0:
                    _log(f'{episode_id}: step {step}, {session.calls} calls, {session.sent} actions sent, {session.holds} holds, {session.safety.scaled} speed-scaled, {session.safety.dropped} box-cut, max act {session.max_act_ms:.0f} ms')
            return reply
        except Exception as exc:
            _log(f'{episode_id} step {step}: act failed ({exc!r}); holding')
            known = self.sessions.get(episode_id)
            if known is not None:
                return _hold(known.grip)
            grip = float(obs.get('proprio', {}).get('gripper', 1.0))
            return _hold(max(0.0, min(1.0, grip)))

    def _session(self, episode_id: str, obs: dict[str, Any]) -> Session:
        with self.lock:
            s = self.sessions.get(episode_id)
            if s is None:
                if len(self.sessions) >= MAX_SESSIONS:
                    old = min(self.sessions.values(), key=lambda x: x.created)
                    old.stop = True
                    with old.cond:
                        old.cond.notify_all()
                    del self.sessions[old.episode_id]
                s = self.sessions[episode_id] = Session(episode_id, obs, self.mode, self.config)
            return s
_reply_before_stamp = Session.reply

def _reply_stamped(self, step, joint_pos, obs=None):
    if obs is not None and '_applied' not in obs:
        obs['_applied'] = self.sent
    return _reply_before_stamp(self, step, joint_pos, obs)
Session.reply = _reply_stamped
_load_before_twin = Sim2RealPolicy.load

def _load_with_wait(self) -> None:
    global WAIT_S
    _load_before_twin(self)
    ms = os.environ.get('RC_WAIT_MS') or self.config.get('wait_ms')
    if ms:
        WAIT_S = float(ms) / 1000.0
        _log(f'/act waits up to {1000.0 * WAIT_S:.0f} ms for the planner')
Sim2RealPolicy.load = _load_with_wait
