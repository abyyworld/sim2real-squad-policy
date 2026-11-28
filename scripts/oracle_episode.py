"""Run our policy (RC_MODE=oracle) against the engine in-process, no HTTP: a fast check of chunking,
target tracking and the gripper before the practice runner. Needs the engine's venv:

    cd third_party/reality-check-contestants/engine && MUJOCO_GL=cgl PYTHONPATH=. .venv/bin/python \
        <repo>/submission/scripts/oracle_episode.py --task bolt_to_tray --seeds 0-3

Prints one line per episode: success, steps, score, /act calls and mean act time.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

SUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUB))
sys.path.insert(0, str(SUB / "rc_sdk"))
os.environ.setdefault("RC_MODE", "oracle")

from rc_engine.schema import encode_obs, parse_action  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

from policy.sim2real import Sim2RealPolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--profile", default="public")
    args = ap.parse_args()
    from policy.sources import _parse_range

    os.environ.setdefault("RC_ORACLE_PROFILES", args.profile)
    policy = Sim2RealPolicy()
    policy.load()
    env = TabletopEnv(args.task)
    for seed in _parse_range(args.seeds):
        raw = env.reset(seed, {"profile": args.profile})
        obs = encode_obs(env.spec, 0, raw, 90)
        eid = f"local-{args.task}-{seed}"
        calls, act_s, res = 0, 0.0, None
        while True:
            t0 = time.monotonic()
            reply = policy.act({**obs, "episode_id": eid, "step": env.step_count})
            act_s += time.monotonic() - t0
            calls += 1
            for a in parse_action(reply):
                res = env.step(a)
                if res.done:
                    break
            if res.done:
                break
            obs = encode_obs(env.spec, env.step_count, res.obs, 90)
        stop = getattr(env, "protective_stop", None)
        print(f"{args.task} seed {seed}: success {res.success} steps {env.step_count} score {res.score:.2f} "
              f"calls {calls} mean act {1e3 * act_s / calls:.0f} ms (total {act_s:.1f} s) "
              f"protective_stop {stop}", flush=True)


if __name__ == "__main__":
    main()
    # MuJoCo's CGL renderers are freed at exit from a thread that does not own their context and hang
    # (macOS); nothing is left to flush, so leave at once.
    sys.stdout.flush()
    os._exit(0)
