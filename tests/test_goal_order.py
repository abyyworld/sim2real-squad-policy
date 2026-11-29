"""The policy's goals must come in the instruction's order: an ordered task counts a goal only if the ones named
before it were met first, for good ("goal 2 before goal 1" can never be undone). The text reader gives that order
when it resolves every part; these tests cover what happens when it does not (a named part the detector missed):
the goals then come from the goal views, whose own order means nothing.

    python -m submission.tests.test_goal_order      (or pytest)
"""
import contextlib
import glob
import io
import json
import os
from types import SimpleNamespace as P

from submission.policy import sources

SETS = [os.path.join(os.path.dirname(__file__), "..", "..", "eval", "random_tasks", d) for d in ("v1", "v2_ranking")]


def _ordered_packs():
    for d in SETS:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            pack = json.load(open(f))
            if pack.get("ordered"):
                kit = {p["id"]: p["part"] for p in pack["parts"]}
                want = [(kit[g["part"]], g["seat"]) for g in pack["goals"] if g.get("seat")]
                if len(want) >= 2:
                    yield pack, want


def _read(pack, instruction, image, hidden=None):
    parts = [P(kit_id=p["part"], pos=[*p.get("spawn", {}).get("xy", [0.7, -0.2]), 0.01], conf=1.0)
             for p in pack["parts"] if p["id"] != hidden]
    with contextlib.redirect_stdout(io.StringIO()):
        got = sources.read_goals(parts, [dict(t) for t in image], instruction)
    return [t.get("seat") for t in got if t.get("seat")]


def _in_order(seats, want):
    wanted = [s for _, s in want]
    idx = [wanted.index(s) for s in dict.fromkeys(s for s in seats if s in wanted)]
    return idx == sorted(idx)


def _texts(pack):
    return [i if isinstance(i, str) else i["text"] for i in pack["instructions"]]


def test_every_part_detected_keeps_the_order():
    n = 0
    for pack, want in _ordered_packs():
        for ins in _texts(pack):
            image = [{"kit_id": k, "seat": s, "conf": 1.0} for k, s in want]
            for views in (image, image[::-1], []):
                assert _in_order(_read(pack, ins, views), want), (pack["task_id"], ins)
                n += 1
    assert n > 300, n


def test_a_goal_part_the_detector_missed_keeps_the_order():
    # the text resolves nothing (or less), the goals come from the goal views: still the instruction's order
    n = 0
    for pack, want in _ordered_packs():
        for ins in _texts(pack):
            for hidden in [g["part"] for g in pack["goals"]]:
                image = [{"kit_id": k, "seat": s, "conf": 1.0} for k, s in want]
                for views in (image, image[::-1]):
                    seats = _read(pack, ins, views, hidden)
                    assert _in_order(seats, want), (pack["task_id"], hidden, ins, seats)
                    n += 1
    assert n > 400, n


def test_views_only_goals_take_the_instruction_order():
    views = [{"kit_id": "nut_m36", "seat": "hex_m36", "conf": 1.0}, {"kit_id": "nut_m30", "seat": "hex_m30", "conf": 1.0}]
    ins = "Press the narrower nut in the hex pocket that matches its size before you seat the larger nut in the hex pocket that matches its size."
    with contextlib.redirect_stdout(io.StringIO()):
        assert [t["seat"] for t in sources._order_like_text(views, ins)] == ["hex_m30", "hex_m36"]
        # goals the instruction does not name keep their place after the named ones; nothing named: unchanged
        assert [t["kit_id"] for t in sources._order_like_text(views, "Tidy the table.")] == ["nut_m36", "nut_m30"]


def test_a_goal_the_views_add_goes_where_the_instruction_names_it():
    # the detector saw the nut only; the views show the bolt seated; the instruction names the bolt first
    parts = [P(kit_id="nut_m24", pos=[0.8, -0.2, 0.01], conf=1.0)]
    text = [{"kit_id": "nut_m24", "seat": "hex_m24", "conf": 1.0, "source": "text", "part_index": 0}]
    for ins, at in (("First seat the bolt into its matching hole, then seat the nut into its matching hex pocket.", 0),
                    ("Seat the nut into its matching hex pocket, then insert the bolt into its matching hole.", 1)):
        with contextlib.redirect_stdout(io.StringIO()):
            assert sources._place_in_text_order(text, "bolt_m24x70", ins, parts) == at, ins


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
