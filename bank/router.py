from __future__ import annotations
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
try:
    from rc_sdk.policy import Policy
except ImportError:

    class Policy:

        def load(self) -> None:
            ...

        def act(self, obs: dict[str, Any]) -> dict[str, Any]:
            ...
BANK = Path(__file__).resolve().parent
ROOT = BANK.parent
CONF = json.loads((BANK / 'routes.json').read_text())

def _log(msg: str) -> None:
    print(f'[bank] {msg}', flush=True)
PREWARM = ('numpy', 'scipy.optimize', 'cv2', 'PIL.Image', 'mujoco', 'torch', 'torch.nn.functional', 'torchvision', 'safetensors.torch', 'ultralytics.nn.tasks', 'ultralytics.models.yolo.pose')

def route_for(task_id: Any) -> tuple[str, dict[str, str]]:
    tid = str(task_id)
    tree = CONF['routes'].get(tid, CONF['default'])
    envs = CONF.get('env') or {}
    env = {str(k): str(v) for k, v in {**envs.get(tree, {}), **envs.get(tid, {})}.items()}
    return (tree, env)

def _prewarm() -> None:
    t00 = time.monotonic()
    done, missing = ([], [])
    for m in CONF.get('prewarm', PREWARM):
        try:
            importlib.import_module(m)
            done.append(m)
        except Exception:
            missing.append(m)
    t_imp = time.monotonic() - t00
    t0 = time.monotonic()
    cuda = 'no torch'
    try:
        import torch
        if torch.cuda.is_available():
            torch.zeros(1, device='cuda').sum().item()
            cuda = 'cuda ready'
        else:
            cuda = 'cpu'
    except Exception as exc:
        cuda = f'cuda init failed ({type(exc).__name__})'
    t_cuda = time.monotonic() - t0
    t0 = time.monotonic()
    nbytes = 0
    wdir = Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')
    try:
        for f in sorted(wdir.rglob('*')):
            if f.is_file():
                with open(f, 'rb') as fh:
                    while (chunk := fh.read(1 << 24)):
                        nbytes += len(chunk)
    except Exception as exc:
        _log(f'pre-warm: reading {wdir} stopped ({exc!r})')
    _log(f"pre-warm: {len(done)} imports in {t_imp:.1f} s (missing {missing or 'none'}); {cuda} in {t_cuda:.1f} s; {nbytes / 1000000.0:.0f} MB of {wdir} read in {time.monotonic() - t0:.1f} s")

def _hold(obs: dict[str, Any]) -> dict[str, Any]:
    grip = (obs.get('proprio') or {}).get('gripper')
    grip = float(grip) if isinstance(grip, (int, float)) and 0.0 <= float(grip) <= 1.0 else 1.0
    return {'type': 'action_chunk', 'actions': [{'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': grip}]}

class BankPolicy(Policy):

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.inner: Any = None
        self.tree: str | None = None
        self.seen: set[str] = set()

    def load(self) -> None:
        _prewarm()
        _log('ready: no tree loaded until the first non-warm-up act')

    def _load_tree(self, tid: str) -> None:
        tree, env = route_for(tid)
        t0 = time.monotonic()
        os.environ.update(env)
        sys.path.insert(0, str((ROOT / CONF['trees'][tree]).resolve()))
        module, attr = CONF['entry'].split(':')
        inner = getattr(importlib.import_module(module), attr)()
        t_imp = time.monotonic() - t0
        inner.load()
        self.inner, self.tree = (inner, tree)
        extra = f", env {' '.join((f'{k}={v}' for k, v in sorted(env.items())))}" if env else ''
        _log(f"route: task_id {tid} -> tree {tree} ({CONF['trees'][tree]}{extra}) loaded in {time.monotonic() - t0:.1f} s (import {t_imp:.1f} s, load {time.monotonic() - t0 - t_imp:.1f} s)")

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        tid = str(obs.get('task_id'))
        if self.inner is None:
            if str(obs.get('episode_id') or '').startswith('warmup'):
                return _hold(obs)
            with self.lock:
                if self.inner is None:
                    self._load_tree(tid)
        if tid not in self.seen:
            self.seen.add(tid)
            want = route_for(tid)[0]
            if want != self.tree:
                _log(f'task_id {tid} routes to tree {want}, but this process already runs tree {self.tree}: staying')
        return self.inner.act(obs)
