"""data/motion.py lean settings: `"motion": "lean"` alone is the judged candidate (EXPERIMENTS M10), and
RC_LEAN_PARAMS in the comma-free form the judge's --env list can carry overrides it.

    PYTHONPATH=. <a python with mujoco> submission/tests/test_lean_params.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data import motion  # noqa: E402


def test_defaults_are_the_judged_candidate() -> None:
    os.environ.pop("RC_LEAN_PARAMS", None)
    p = motion.lean_params()
    assert p["preopen"] and p["settle_stall"] and not p["brisk_lift"]
    assert not p["lift_turn"] and not p["merge_retreat"] and p["merge_same"]  # merges off until judged
    assert p["expert"] == {"joint_speed": 0.046, "pre_place_offset": 0.05}
    assert "transit_z" not in p["expert"]  # 0.30 m lost completions, lower trips the speed stop


def test_env_override_without_commas() -> None:
    os.environ["RC_LEAN_PARAMS"] = "joint_speed=0.04;pre_place_offset=0.07;preopen=false"
    try:
        p = motion.lean_params()
    finally:
        os.environ.pop("RC_LEAN_PARAMS", None)
    assert p["expert"] == {"joint_speed": 0.04, "pre_place_offset": 0.07} and p["preopen"] is False
    assert motion.lean_params({"expert": {"joint_speed": 0.049}})["expert"]["joint_speed"] == 0.049


def test_one_log_line_names_the_motion() -> None:
    import contextlib
    import io

    os.environ.pop("RC_LEAN_PARAMS", None)
    lean = motion.lean_params()
    p = motion._ex.ExpertParams.load(lean["expert"])
    motion._ANNOUNCED.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for _ in range(3):  # one Expert per goal: the line must not repeat
            motion._announce(motion.lean_banner(lean, p))
    assert buf.getvalue().splitlines() == [
        "[sim2real] motion: lean (joint_speed 0.046, slow zone 0.05 m, transfer height 0.34 m; "
        "fingers open on the way, settle ends on a stalled lag)"]


if __name__ == "__main__":
    test_defaults_are_the_judged_candidate()
    test_env_override_without_commas()
    test_one_log_line_names_the_motion()
    print("ok")
