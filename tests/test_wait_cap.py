"""A long reply wait ("wait_ms" in policy.json / RC_WAIT_MS) lets /act block while the planner thinks: free in
steps, paid from the 90 s cumulative /act budget per repetition. A planner that never answers must not be able to
spend more than WAIT_CAP_S of it: after the cap every call waits WAIT_FLOOR_S, as with the default.

    python -m pytest submission/tests/test_wait_cap.py -q   (or run it as a script)
"""
import json
import time

import numpy as np

from submission.policy import sim2real, sources

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])


class Stuck:
    """A closed-loop planner that never produces anything."""
    closed_loop, chunk, done = True, 1, False

    def produce(self, n, obs):
        time.sleep(3600)
        return []


class Slow:
    """A closed-loop planner that needs 0.25 s per chunk (a FastExpert plan): one real action each."""
    closed_loop, chunk, done = True, 1, False

    def produce(self, n, obs):
        time.sleep(0.25)
        return [{"values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01], "gripper": 1.0}]


def _run(planner, calls, wait_s, cap_s, floor_s=0.01):
    old = sim2real.WAIT_S, sim2real.WAIT_CAP_S, sim2real.WAIT_FLOOR_S, sources.make_planner
    sim2real.WAIT_S, sim2real.WAIT_CAP_S, sim2real.WAIT_FLOOR_S = wait_s, cap_s, floor_s
    sources.make_planner = lambda mode, obs, config: planner
    try:
        obs = {"step": 0, "proprio": {"joint_pos": HOME.tolist(), "gripper": 1.0}}
        s = sim2real.Session("wait-cap", obs, "estimate", {})
        q, t0, moved = HOME.copy(), time.monotonic(), 0
        for step in range(calls):
            r = s.reply(step, q, {"step": step, "proprio": {"joint_pos": q.tolist(), "gripper": 1.0}})
            d = sum(np.asarray(a["values"]) for a in r["actions"])
            moved += int(np.any(d))
            q = q + d
        s.stop = True
        return time.monotonic() - t0, s.waited, s.wait_capped, moved, s.holds
    finally:
        sim2real.WAIT_S, sim2real.WAIT_CAP_S, sim2real.WAIT_FLOOR_S, sources.make_planner = old


def test_stuck_planner_cannot_pass_the_cap():
    # 40 calls at up to 0.5 s each would block 20 s; the cap is 1.0 s, then 10 ms per call
    total, waited, capped, moved, holds = _run(Stuck(), calls=40, wait_s=0.5, cap_s=1.0)
    assert capped and moved == 0 and holds == 40
    assert waited <= 1.0 + 40 * 0.01 + 0.3, waited
    assert total < 2.5, total


def test_slow_planner_blocks_instead_of_holding():
    # a 0.25 s planner: with a 1 s wait every reply carries its action (no hold steps), far under the cap
    total, waited, capped, moved, holds = _run(Slow(), calls=8, wait_s=1.0, cap_s=30.0)
    assert not capped and moved == 8 and holds == 0, (moved, holds)


def test_default_wait_is_unchanged():
    # the default 40 ms never uses the cap logic: a 0.25 s planner costs hold steps, as before
    total, waited, capped, moved, holds = _run(Slow(), calls=12, wait_s=0.04, cap_s=0.2, floor_s=0.04)
    assert not capped and holds >= 6 and moved >= 1, (moved, holds)


def test_policy_json_sets_the_wait(tmp_path=None, monkeypatch=None):
    import os
    import tempfile

    d = tempfile.mkdtemp()
    with open(os.path.join(d, "policy.json"), "w") as f:
        json.dump({"mode": "hold", "wait_ms": 2500}, f)
    old_env = {k: os.environ.get(k) for k in ("RC_WEIGHTS_DIR", "RC_WAIT_MS", "RC_MODE")}
    old_wait, old_prepare = sim2real.WAIT_S, sources.prepare
    os.environ["RC_WEIGHTS_DIR"] = d
    os.environ.pop("RC_WAIT_MS", None)
    os.environ.pop("RC_MODE", None)
    sources.prepare = lambda mode, config, weights: None
    try:
        sim2real.Sim2RealPolicy().load()
        assert abs(sim2real.WAIT_S - 2.5) < 1e-9, sim2real.WAIT_S
        os.environ["RC_WAIT_MS"] = "40"  # the env var wins over policy.json
        sim2real.WAIT_S = 0.04
        sim2real.Sim2RealPolicy().load()
        assert abs(sim2real.WAIT_S - 0.04) < 1e-9, sim2real.WAIT_S
    finally:
        sim2real.WAIT_S, sources.prepare = old_wait, old_prepare
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    test_stuck_planner_cannot_pass_the_cap()
    test_slow_planner_blocks_instead_of_holding()
    test_default_wait_is_unchanged()
    test_policy_json_sets_the_wait()
    print("ok")
