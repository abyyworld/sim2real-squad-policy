"""A washer laid over a hole named by ANOTHER part's size ("the hole sized for the larger bolt"): that reference
read one size off must not send the washer to the wrong hole when the goal views show it over the right one
(holdout h_separate_holes, classical: the M24 reference bolt read as M30 at public 606 and eval 3112). A washer a
bolt goes through keeps following its bolt.

    python -m submission.tests.test_views_win_washer      (or pytest)
"""
import contextlib
import io
from types import SimpleNamespace as P

from submission.policy import sources

SEPARATE = "Insert the smaller bolt in its matching hole and lay the washer over the hole sized for the larger bolt."
VIEWS = [{"kit_id": "washer_m33", "seat": "bore_m24", "conf": 1.0}, {"kit_id": "bolt_m16x50", "seat": "bore_m16", "conf": 1.0}]


def _parts(reference: str):
    return [P(kit_id="bolt_m16x50", pos=[0.82, -0.24, 0.01]), P(kit_id=reference, pos=[0.46, -0.34, 0.01]),
            P(kit_id="washer_m33", pos=[0.64, -0.47, 0.0])]


def _read(parts, views, instruction):
    with contextlib.redirect_stdout(io.StringIO()):
        return [(t["kit_id"], t["seat"]) for t in sources.read_goals(parts, [dict(v) for v in views], instruction)]


def test_reference_read_one_size_off():
    assert _read(_parts("bolt_m30x100"), VIEWS, SEPARATE) == [("bolt_m16x50", "bore_m16"), ("washer_m33", "bore_m24")]


def test_reference_read_right_is_unchanged():
    assert _read(_parts("bolt_m24x70"), VIEWS, SEPARATE) == [("bolt_m16x50", "bore_m16"), ("washer_m33", "bore_m24")]


def test_no_views_keeps_the_text():
    assert _read(_parts("bolt_m30x100"), [], SEPARATE) == [("bolt_m16x50", "bore_m16"), ("washer_m33", "bore_m30")]


def test_two_washer_bores_in_the_views_keeps_the_text():
    views = VIEWS + [{"kit_id": "washer_m33", "seat": "bore_m30", "conf": 1.0}]
    assert ("washer_m33", "bore_m30") in _read(_parts("bolt_m30x100"), views, SEPARATE)


def test_washer_under_a_bolt_follows_the_bolt():
    old = sources.PLAN_ON_GOALS
    sources.PLAN_ON_GOALS = True
    try:
        ins = "Lay the washer over the hole that matches the bolt before you put the bolt into its matching hole through the washer."
        views = [{"kit_id": "washer_m33", "seat": "bore_m24", "conf": 1.0}, {"kit_id": "bolt_m24x70", "seat": "bore_m24", "conf": 1.0}]
        parts = [P(kit_id="bolt_m30x100", pos=[0.82, -0.24, 0.01]), P(kit_id="washer_m33", pos=[0.64, -0.47, 0.0])]
        assert _read(parts, views, ins) == [("washer_m33", "bore_m24"), ("bolt_m24x70", "bore_m24")]
    finally:
        sources.PLAN_ON_GOALS = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
