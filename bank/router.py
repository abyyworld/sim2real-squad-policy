from __future__ import annotations
import importlib
import json
import os
import sys
import threading
import time
import traceback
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
ENV0 = dict(os.environ)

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

def _inside(path: str, d: str) -> bool:
    return path == d or path.startswith(d + os.sep)

def _unload(d: str) -> None:
    for name, mod in list(sys.modules.items()):
        try:
            f = str(getattr(mod, '__file__', None) or '')
            paths = [str(p) for p in getattr(mod, '__path__', None) or []]
        except Exception:
            continue
        if _inside(f, d) or any((_inside(p, d) for p in paths)):
            sys.modules.pop(name, None)
    sys.path[:] = [p for p in sys.path if not _inside(str(p), d)]
    importlib.invalidate_caches()

def fallback_for(task_id: Any) -> str | None:
    fb = CONF.get('fallback')
    if isinstance(fb, dict):
        return fb.get(str(task_id), fb.get('*'))
    return fb

class BankPolicy(Policy):

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.inner: Any = None
        self.tree: str | None = None
        self.tried: set[str] = set()
        self.failed = False
        self.seen: set[str] = set()
        self.act_errors = 0

    def load(self) -> None:
        try:
            _prewarm()
        except Exception:
            _log(f'pre-warm failed (ignored):\n{traceback.format_exc()}')
        _log('ready: no tree loaded until the first non-warm-up act')

    def _try_tree(self, tid: str, tree: str, env: dict[str, str]) -> bool:
        if tree in self.tried or tree not in CONF['trees']:
            return False
        self.tried.add(tree)
        d = str((ROOT / CONF['trees'][tree]).resolve())
        t0 = time.monotonic()
        try:
            os.environ.clear()
            os.environ.update(ENV0)
            os.environ.update(env)
            sys.path.insert(0, d)
            module, attr = CONF['entry'].split(':')
            inner = getattr(importlib.import_module(module), attr)()
            t_imp = time.monotonic() - t0
            inner.load()
        except Exception:
            _log(f'TREE {tree} FAILED TO LOAD for task_id {tid}:\n{traceback.format_exc()}')
            try:
                _unload(d)
            except Exception:
                pass
            os.environ.clear()
            os.environ.update(ENV0)
            return False
        self.inner, self.tree = (inner, tree)
        extra = f", env {' '.join((f'{k}={v}' for k, v in sorted(env.items())))}" if env else ''
        _log(f"route: task_id {tid} -> tree {tree} ({CONF['trees'][tree]}{extra}) loaded in {time.monotonic() - t0:.1f} s (import {t_imp:.1f} s, load {time.monotonic() - t0 - t_imp:.1f} s)")
        return True

    def _load_for(self, tid: str) -> None:
        tree, env = route_for(tid)
        if self._try_tree(tid, tree, env):
            return
        fb = fallback_for(tid)
        if fb and fb != tree:
            _log(f'task_id {tid}: tree {tree} did not load; falling back to tree {fb}')
            fb_env = {str(k): str(v) for k, v in ((CONF.get('env') or {}).get(fb) or {}).items()}
            if self._try_tree(tid, fb, fb_env):
                return
        self.failed = True
        _log(f'task_id {tid}: no tree loaded; this process answers hold actions')

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        try:
            tid = str(obs.get('task_id'))
            if self.inner is None and (not self.failed):
                if str(obs.get('episode_id') or '').startswith('warmup'):
                    return _hold(obs)
                with self.lock:
                    if self.inner is None and (not self.failed):
                        self._load_for(tid)
            if self.inner is None:
                return _hold(obs)
            if tid not in self.seen:
                self.seen.add(tid)
                want = route_for(tid)[0]
                if want != self.tree and want not in self.tried:
                    _log(f'task_id {tid} routes to tree {want}, but this process runs tree {self.tree}: staying')
            return self.inner.act(obs)
        except Exception:
            self.act_errors += 1
            if self.act_errors <= 3:
                _log(f'act error ({self.act_errors}), holding:\n{traceback.format_exc()}')
            return _hold(obs)
