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
CONF = json.loads((BANK / "routes.json").read_text())
ENV0 = dict(os.environ)


def _log(msg: str) -> None:
    print(f"[bank] {msg}", flush=True)


def tree_for(task_id: Any) -> str:
    return CONF["routes"].get(str(task_id), CONF["default"])


class BankPolicy(Policy):

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.tree: str | None = None
        self.dir: Path | None = None
        self.inner: Any = None
        self.seen: set[str] = set()

    def _purge(self) -> None:
        d = str(self.dir)
        for name, mod in list(sys.modules.items()):
            try:
                f = str(getattr(mod, "__file__", None) or "")
                paths = [str(p) for p in (getattr(mod, "__path__", None) or [])]
            except Exception:
                continue
            if f.startswith(d) or any(p.startswith(d) for p in paths):
                del sys.modules[name]
        sys.path[:] = [p for p in sys.path if not str(p).startswith(d)]
        importlib.invalidate_caches()
        os.environ.clear()
        os.environ.update(ENV0)

    def _switch(self, tree: str) -> None:
        t0 = time.monotonic()
        if self.inner is not None:
            end = time.monotonic() + 3.0
            for th in threading.enumerate():
                if th is not threading.current_thread() and th.name.startswith("sim2real-") and th.is_alive():
                    th.join(timeout=max(0.0, end - time.monotonic()))
            self._purge()
            self.inner = None
        self.dir = (ROOT / CONF["trees"][tree]).resolve()
        sys.path.insert(0, str(self.dir))
        module, attr = CONF["entry"].split(":")
        inner = getattr(importlib.import_module(module), attr)()
        inner.load()
        self.inner, self.tree = inner, tree
        _log(f"tree {tree} ({CONF['trees'][tree]}) loaded in {time.monotonic() - t0:.1f} s")

    def load(self) -> None:
        with self.lock:
            self._switch(CONF["default"])

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        tid = str(obs.get("task_id"))
        tree = tree_for(tid)
        if tree != self.tree:
            with self.lock:
                if tree != self.tree:
                    _log(f"route: task_id {tid} -> tree {tree} (switching from tree {self.tree})")
                    try:
                        self._switch(tree)
                    except Exception:
                        _log(f"SWITCH TO TREE {tree} FAILED, holding:\n{traceback.format_exc()}")
                        self.inner, self.tree = None, tree
        if tid not in self.seen:
            self.seen.add(tid)
            _log(f"route: task_id {tid} -> tree {tree}")
        if self.inner is None:
            grip = float((obs.get("proprio") or {}).get("gripper") or 0.0)
            return {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": grip}]}
        return self.inner.act(obs)
