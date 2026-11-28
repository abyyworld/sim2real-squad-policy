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


def load_task(name: str, packs: str | None):
    """A public task id, or one of our variant tasks (data/tasks/<name>.json) as the engine loads a task pack."""
    import json

    from rc_engine.tasks import tabletop

    if name in tabletop.PUBLIC_IDS:
        return name
    if not packs:
        raise SystemExit(f"{name} is not a public task: pass --packs <repo>/data/tasks")
    entry = json.loads((Path(packs) / f"{name}.json").read_text())
    return tabletop.TableTask.from_pack(entry, Path(packs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray", help="one task or a comma-separated list")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--profile", default="public")
    ap.add_argument("--packs", default=None, help="folder of variant task packs (data/tasks)")
    ap.add_argument("--anon", action="store_true",
                    help="send task_id \"1\" for every non-public task, as hidden tasks arrive")
    args = ap.parse_args()
    from policy.sources import _parse_range
    from rc_engine.tasks import tabletop

    os.environ.setdefault("RC_ORACLE_PROFILES", args.profile)
    if args.profile == "eval":  # the wider variation profile ships with our task packs
        from rc_engine.tasks import variation

        if not args.packs or variation.load_eval_profile(Path(args.packs)) is None:
            raise SystemExit("--profile eval needs --packs <repo>/data/tasks (profiles/eval.json)")
    policy = Sim2RealPolicy()
    policy.load()
    for task in [t for t in args.task.split(",") if t]:
        env = TabletopEnv(load_task(task, args.packs))
        for seed in _parse_range(args.seeds):
            raw = env.reset(seed, {"profile": args.profile})
            obs = encode_obs(env.spec, 0, raw, 90)
            wire = "1" if args.anon and task not in tabletop.PUBLIC_IDS else None
            eid = f"local-{task}-{seed}"
            calls, act_s, res = 0, 0.0, None
            while True:
                t0 = time.monotonic()
                reply = policy.act({**obs, **({"task_id": wire} if wire else {}), "episode_id": eid,
                                    "step": env.step_count})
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
            print(f"{task} seed {seed}: success {res.success} steps {env.step_count} score {res.score:.2f} "
                  f"calls {calls} mean act {1e3 * act_s / calls:.0f} ms (total {act_s:.1f} s) "
                  f"protective_stop {stop}", flush=True)


if __name__ == "__main__":
    main()
    # MuJoCo's CGL renderers are freed at exit from a thread that does not own their context and hang
    # (macOS); nothing is left to flush, so leave at once.
    sys.stdout.flush()
    os._exit(0)
