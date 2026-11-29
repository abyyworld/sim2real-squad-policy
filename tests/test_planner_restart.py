"""A planner exception must not hold the arm for the rest of the episode (a held episode scores next to nothing):
a planner that can resume takes over (sources.resume_planner), RESTARTS times at most, then the mode's fallback
planner (sources.fallback_planner) gets one try, and only then the arm holds. In estimate mode both are the arm
twin. The resuming planner gets the step-0 observation (the start view the estimator is built for) with
"_resume", "_home" and the newest observation in "_now".

    python -m pytest submission/tests/test_planner_restart.py -q   (or run it as a script)
"""
import numpy as np

from submission.policy import sim2real, sources

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
STEP = {"values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01], "gripper": 1.0}


class Good:
    """A closed-loop planner that always has one action."""
    closed_loop, chunk, done = True, 1, False

    def produce(self, n, obs):
        return [dict(STEP)]


class Boom(Good):
    """Works for `good` chunks, then raises on every call."""

    def __init__(self, good):
        self.good = good

    def produce(self, n, obs):
        if self.good <= 0:
            raise RuntimeError("boom")
        self.good -= 1
        return [dict(STEP)]


def _run(make, fallback=None, calls=40, mode="estimate"):
    """Drive a session for `calls` steps; returns (session, steps that moved, observations make_planner and
    then resume_planner got, observations fallback_planner got). `make(n)` builds the n-th of those planners."""
    old = (sim2real.WAIT_S, sim2real.WAIT_FLOOR_S, sources.make_planner, sources.fallback_planner,
           sources.resume_planner)
    sim2real.WAIT_S = sim2real.WAIT_FLOOR_S = 0.05
    built, fell = [], []

    def make_planner(mode_, obs, config):
        built.append(obs)
        return make(len(built))

    def fallback_planner(mode_, obs, config):
        fell.append(obs)
        return fallback(len(fell))

    sources.make_planner = make_planner
    if fallback is not None:
        sources.fallback_planner = fallback_planner
    if mode == "estimate":  # other modes keep the real resume_planner (None: nothing can take over)
        sources.resume_planner = make_planner
    try:
        s = sim2real.Session("restart", {"step": 0, "proprio": {"joint_pos": HOME.tolist(), "gripper": 1.0}}, mode, {})
        q, moved = HOME.copy(), 0
        for step in range(calls):
            r = s.reply(step, q, {"step": step, "proprio": {"joint_pos": q.tolist(), "gripper": 1.0}})
            d = sum(np.asarray(a["values"]) for a in r["actions"])
            moved += int(np.any(d))
            q = q + d
        s.stop = True
        with s.cond:
            s.cond.notify_all()
        return s, moved, built, fell
    finally:
        (sim2real.WAIT_S, sim2real.WAIT_FLOOR_S, sources.make_planner, sources.fallback_planner,
         sources.resume_planner) = old


def _raise(exc):
    raise exc


def test_exception_in_produce_rebuilds_the_planner():
    s, moved, built, fell = _run(lambda n: Boom(3) if n == 1 else Good())
    assert len(built) == 2 and not fell, (len(built), len(fell))
    assert not s.finished  # still planning: the episode did not turn into a hold
    assert moved >= 20, moved  # 3 steps from the first planner, then the rebuilt one carries on
    first, again = built
    assert "_resume" not in first and again["_resume"] == 1
    assert again["step"] == 0 and again["proprio"] == first["proprio"]  # the start view, as the estimator needs it
    assert np.allclose(again["_home"], HOME)  # the step-0 joints, for a planner that returns to the start view
    now = again["_now"]  # the newest observation, with the target really commanded
    assert now["step"] > 0 and len(now["_target"]) == 6
    assert np.allclose(now["_target"], now["proprio"]["joint_pos"])  # nothing queued was left to be sent twice


def test_two_restarts_then_the_fallback_planner():
    s, moved, built, fell = _run(lambda n: _raise(RuntimeError("no scene")), fallback=lambda n: Good())
    assert len(built) == 1 + sim2real.RESTARTS and len(fell) == 1, (len(built), len(fell))
    assert not s.finished and moved >= 10, moved
    steps = [o["_now"]["step"] for o in built[1:]] + [fell[0]["_now"]["step"]]
    assert steps == sorted(set(steps)) and steps[0] > 0  # every rebuild waits for a newer observation
    assert [o["_resume"] for o in built[1:]] == [1, 2] and fell[0]["_resume"] == 3


def test_everything_fails_then_holds_without_raising():
    s, moved, built, fell = _run(lambda n: _raise(RuntimeError("no scene")),
                                 fallback=lambda n: _raise(RuntimeError("no twin")))
    assert len(built) == 1 + sim2real.RESTARTS and len(fell) == 1
    assert s.finished and moved == 0 and s.holds == 40


def test_failures_are_counted_over_the_episode():
    # every planner works for 2 chunks and dies: 3 from make_planner, then the fallback, then hold
    s, moved, built, fell = _run(lambda n: Boom(2), fallback=lambda n: Boom(2), calls=60)
    assert len(built) == 1 + sim2real.RESTARTS and len(fell) == 1
    assert s.finished and moved == 8, moved


def test_nothing_takes_over_outside_estimate_mode():
    s, moved, built, fell = _run(lambda n: _raise(RuntimeError("no model")), mode="smolvla")
    assert len(built) == 1 and s.finished and moved == 0  # sources.resume_planner -> None: hold, as before


def test_estimate_mode_resumes_on_this_files_arm_twin_start():
    # a build may replace EstimatePlanner.start (the engine twin): resume and fallback keep the original
    old, got = sources._ARM_START, []
    sources._ARM_START = lambda cls, obs, config: got.append((cls, obs)) or "arm twin"
    try:
        assert sources.resume_planner("estimate", {"_resume": 1}, {}) == "arm twin"
        assert sources.fallback_planner("estimate", {"_resume": 3}, {}) == "arm twin"
        assert [o["_resume"] for _, o in got] == [1, 3] and got[0][0] is sources.EstimatePlanner
        assert sources.resume_planner("oracle", {}, {}) is None and sources.fallback_planner("hold", {}, {}) is None
    finally:
        sources._ARM_START = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
