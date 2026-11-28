"""Goals from the instruction text (coord task 22): a second, independent goal source for hidden tasks.

The organisers' instructions are templated ("Insert the smaller bolt into the hole that matches its size, then
seat the nut in its hex pocket"; RULES.md: hidden tasks use the same kit, the same seat kinds and similar
phrasing). Given the instruction and the parts the perception found (kind + size), `goals_from_text` returns
the goals in the order the instruction names them:

    parts = [Part("p0", "bolt", 16), Part("p1", "bolt", 24), Part("p2", "nut", 30)]
    goals_from_text("Insert the smaller bolt into its hole, then seat the nut in its hex pocket.", parts)
    -> [Goal(part="p0", seat="bore_m16"), Goal(part="p2", seat="hex_m30")]

Seats use the engine's ids: "tray", "bore_m16|m24|m30" (holes), "hex_m24|m30|m36" (pockets). A washer on a
standing bolt is seat "" with on=<bolt>; a bolt through a washer into a hole has on=<washer>.
No network, no model: pure text rules, so it runs in the judged image. Parts the text never names (decoys,
clutter) get no goal. Returns [] when the text names nothing it understands.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HOLE_SIZES = (16, 24, 30)
POCKET_SIZES = (24, 30, 36)


@dataclass(frozen=True)
class Part:
    pid: str  # the policy's id for the detected part
    kind: str  # "bolt" | "nut" | "washer"
    size: int  # metric size: 16 for M16x50, 30 for a nut M30, 33 for washer M33 (its bolt size is 30)
    xy: tuple | None = None  # table position, only used for "nearer the tray"


@dataclass(frozen=True)
class Goal:
    part: str
    seat: str = ""
    pose: str = ""  # "standing" for a bolt on its head
    on: str = ""  # washer on this bolt (seat ""), or bolt through this washer
    ambiguous: bool = False  # the text named the kind only ("the bolt") and several parts of that kind are seen


def bolt_size_of_washer(size: int) -> int:
    """DIN 125-A / ISO 7089: the washer for an M30 bolt is the 'M33'-hole one etc.; map to the bolt size."""
    return {33: 30, 31: 30, 25: 24, 17: 16, 13: 12, 21: 20}.get(size, size)


def _hole(size: int) -> str:
    return f"bore_m{min(HOLE_SIZES, key=lambda s: abs(s - size))}"


def _pocket(size: int) -> str:
    return f"hex_m{min(POCKET_SIZES, key=lambda s: abs(s - size))}"


# Token rules, applied left to right on the lowercased text. Destinations that NAME a part ("the hole that
# matches the bolt", "on the bolt") are matched before plain subjects, so that part is not taken as a subject.
_TOKENS = [
    ("HOLE_OF_BOLT", r"(?:the )?(?:hole that (?:matches|fits) the bolt|bolt's (?:matching )?hole)"),
    ("THROUGH_WASHER", r"through (?:the washer|it)\b"),
    ("ON_BOLT", r"(?:on|onto|over|around) the bolt(?!'s (?:matching )?hole)(?:'s shank)?\b|bolt's shank"),
    ("STANDING", r"\b(?:standing|upright|on its head|head[- ]down|stand)\b"),
    ("SEAT_RANK", r"\b(smallest|smaller|middle-sized|middle|medium-sized|medium|largest|larger|biggest|bigger)"
                  r" (?:hex )?(holes?|pockets?)\b"),
    ("TRAY", r"\btray\b"),
    ("POCKET", r"\b(?:hex )?pockets?\b"),
    ("HOLE", r"\bholes?\b"),
    ("OF_TWO", r"\bthe (smaller|smallest|shorter|larger|largest|bigger|longer) (?:one )?of the (?:two )?(?:bolts|nuts|washers)\b"),
    ("ALL", r"\b(?:both|each|all|the two) (bolts?|nuts?|washers?)\b"),
    ("SUBJ", r"\bthe (?:(smaller|smallest|shorter|larger|largest|bigger|longer|middle-sized|middle|medium-sized|medium) )?"
             r"(bolt|nut|washer)s?\b"
             r"(?: (nearer|closer to|farther from|further from) the tray)?"),
]
_RX = re.compile("|".join(f"(?P<{name}>{rx})" for name, rx in _TOKENS))
_SMALL = {"smaller", "smallest", "shorter"}
_LARGE = {"larger", "largest", "bigger", "biggest", "longer"}
_MIDDLE = {"middle-sized", "middle", "medium-sized", "medium"}


def _pick(parts: list[Part], kind: str, qual: str | None, near: str | None) -> list[Part]:
    cands = [p for p in parts if p.kind == kind]
    if not cands:
        return []
    if qual:
        ranked = sorted(cands, key=lambda p: p.size)
        if len(ranked) > (3 if qual in _MIDDLE else 2):  # "the smaller" of more than two: clutter, ask the goal views
            _AMBIG.add((ranked[len(ranked) // 2] if qual in _MIDDLE else ranked[0] if qual in _SMALL else ranked[-1]).pid)
        if qual in _MIDDLE:
            return [ranked[len(ranked) // 2]]
        return [ranked[0] if qual in _SMALL else ranked[-1]]
    if near and all(p.xy is not None for p in cands):
        # The tray is on the fixture's +y side: nearer = larger y (engine world frame).
        far = near.startswith(("farther", "further"))
        return [min(cands, key=lambda p: p.xy[1]) if far else max(cands, key=lambda p: p.xy[1])]
    if len(cands) == 1:
        return cands
    _AMBIG.add(min(cands, key=lambda p: p.size).pid)  # "the bolt" with clutter / a decoy of the same kind
    return [min(cands, key=lambda p: p.size)]


_AMBIG: set[str] = set()


def goals_from_text(instruction: str, parts: list[Part]) -> list[Goal]:
    _AMBIG.clear()
    text = (instruction or "").lower().replace("’", "'")
    pending: list[Part] = []  # subjects waiting for a destination
    last: list[Part] = []  # the most recent subjects (for "... through it" after the destination)
    pose: dict[str, str] = {}
    goals: dict[str, Goal] = {}
    order: list[str] = []

    def assign(targets: list[Part], seat_for) -> None:
        for p in targets:
            g = seat_for(p)
            if g is None:
                continue
            if p.pid not in goals:
                order.append(p.pid)
            goals[p.pid] = g

    for m in _RX.finditer(text):
        kind = m.lastgroup
        if kind == "OF_TWO":
            om = re.match(r"the (\w+) (?:one )?of the (?:two )?(bolt|nut|washer)s", m.group(0))
            picked = _pick(parts, om.group(2), om.group(1), None)
            pending += [p for p in picked if p not in pending]
            last = picked or last
            continue
        if kind == "ALL":
            noun = re.search(r"(bolt|nut|washer)", m.group(0)).group(1)
            alls = [p for p in parts if p.kind == noun]
            if len(alls) > 2:  # "both bolts" with three on the table: clutter, the goal views say which two
                _AMBIG.update(p.pid for p in alls)
            pending += alls
            last = list(pending)
            continue
        if kind == "SUBJ":
            sm = re.match(r"the (?:([\w-]+) )?(bolt|nut|washer)s?(?: (nearer|closer to|farther from|further from) the tray)?",
                          m.group(0))
            qual = sm.group(1) if sm.group(1) in _SMALL | _LARGE | _MIDDLE else None
            picked = _pick(parts, sm.group(2), qual, sm.group(3))
            # "the bolt" right after a destination that already consumed it is a new subject anyway.
            pending += [p for p in picked if p not in pending]
            last = picked or last
            continue
        targets = pending or last
        if kind == "STANDING":
            for p in targets:
                pose[p.pid] = "standing"
                if p.pid in goals:
                    goals[p.pid] = Goal(p.pid, goals[p.pid].seat, "standing", goals[p.pid].on)
            continue
        if kind == "SEAT_RANK":
            rm = re.match(r"([\w-]+) (?:hex )?(hole|pocket)", m.group(0))
            sizes = HOLE_SIZES if rm.group(2) == "hole" else POCKET_SIZES
            q = rm.group(1)
            size = sizes[0] if q in _SMALL else (sizes[-1] if q in _LARGE else sizes[len(sizes) // 2])
            seat = f"{'bore' if rm.group(2) == 'hole' else 'hex'}_m{size}"
            assign(targets, lambda p, seat=seat: Goal(p.pid, seat))
        elif kind == "TRAY":
            assign(targets, lambda p: Goal(p.pid, "tray", pose.get(p.pid, "")))
        elif kind == "POCKET":
            assign(targets, lambda p: Goal(p.pid, _pocket(p.size)) if p.kind == "nut" else None)
        elif kind == "HOLE":
            assign(targets, lambda p: Goal(p.pid, _hole(p.size)) if p.kind == "bolt" else
                   (Goal(p.pid, _hole(bolt_size_of_washer(p.size))) if p.kind == "washer" else None))
        elif kind == "HOLE_OF_BOLT":
            bolts = [p for p in parts if p.kind == "bolt"]
            if bolts:
                b = bolts[0] if len(bolts) == 1 else max(bolts, key=lambda p: p.size)
                assign(targets, lambda p: Goal(p.pid, _hole(b.size)) if p.kind == "washer" else None)
        elif kind == "THROUGH_WASHER":
            washers = [p for p in parts if p.kind == "washer"]
            if washers:
                w = washers[0]
                assign(targets, lambda p: Goal(p.pid, _hole(p.size), "", w.pid) if p.kind == "bolt" else None)
        elif kind == "ON_BOLT":
            if not any(p.kind == "washer" for p in targets):
                continue  # "... the bolt" as a plain subject is handled by SUBJ; this only binds washers
            bolts = [p for p in parts if p.kind == "bolt"]
            if bolts:
                b = bolts[0]
                assign(targets, lambda p: Goal(p.pid, "", "", b.pid) if p.kind == "washer" else None)
        if targets is pending:
            last = list(pending)
            pending = []
    # A bolt "through the washer" whose hole was named earlier keeps that seat and gains on=<washer>.
    return [Goal(g.part, g.seat, g.pose, g.on, g.part in _AMBIG) for g in (goals[pid] for pid in order)]


def is_ordered(instruction: str) -> bool:
    """The text sequences its goals ("..., then ..."). Executing in text order satisfies ordered tasks."""
    return bool(re.search(r"\bthen\b|\bfirst\b|\bafter\b", (instruction or "").lower()))


# ------------------------------------------------------------------ SceneEstimate.targets adapter (task 22 hook)

def _kit_part(i: int, kit_id: str, pos=None) -> Part | None:
    m = re.match(r"(bolt|nut|washer)_m(\d+)", kit_id or "")
    if not m:
        return None
    xy = (float(pos[0]), float(pos[1])) if pos is not None and len(pos) >= 2 else None
    return Part(f"{i}", m.group(1), int(m.group(2)), xy)


def targets_from_text(instruction: str, parts) -> list[dict]:
    """The instruction's goals as SceneEstimate.targets entries: {kit_id, seat, on, pose, conf, src}.
    `parts`: PartEstimate-like objects (kit_id, pos). `on` is the KIT ID of the base part (the washer's bolt,
    or the washer a bolt goes through), like the goal-view reader's."""
    plist, kit_of = [], {}
    for i, p in enumerate(parts or []):
        kp = _kit_part(i, getattr(p, "kit_id", None) or (p.get("kit_id") if isinstance(p, dict) else None),
                       getattr(p, "pos", None) if not isinstance(p, dict) else p.get("pos"))
        if kp is not None:
            plist.append(kp)
            kit_of[kp.pid] = p.kit_id if not isinstance(p, dict) else p["kit_id"]
    return [{"kit_id": kit_of[g.part], "seat": g.seat, "on": kit_of.get(g.on, ""), "pose": g.pose, "conf": 1.0,
             "src": "text", "ambiguous": g.ambiguous} for g in goals_from_text(instruction, plist)]


def merge_targets(image_targets: list[dict], text_targets: list[dict]) -> list[dict]:
    """One goal list from both sources. The text is exact on WHICH part goes to WHICH seat (330/330 phrasings),
    so when it parsed anything it decides the goal set and order; image targets the text never asks for (e.g. a
    spurious (part, tray) for a part seated elsewhere: run #113's two-part failures) are dropped. A text target
    takes the image target's pose/on when the text left them empty. No text goals: image targets unchanged."""
    if not text_targets:
        return list(image_targets or [])
    out = []
    kind = lambda k: (k or "").split("_")[0]
    for t in text_targets:
        img = next((i for i in image_targets or [] if i.get("kit_id") == t["kit_id"] and i.get("seat") == t["seat"]), None)
        m = dict(t)
        if t.get("ambiguous"):
            # The text said "the bolt" but several bolts are seen (clutter): the goal views say which one.
            # Same kind, and the same seat, or for a size-matched seat (hole/pocket) any seat of that type: the
            # text derived it from the size of the part it guessed, the goal views know the real one.
            stype = lambda seat: (seat or "").split("_")[0]
            used = {(o["kit_id"], o["seat"]) for o in out}
            pool = [i for i in image_targets or [] if kind(i.get("kit_id")) == kind(t["kit_id"])
                    and (i.get("kit_id"), i.get("seat")) not in used]
            same = next((i for i in pool if i.get("seat") == t["seat"]), None) or next(
                (i for i in pool if t["seat"][:4] in ("bore", "hex_") and stype(i.get("seat")) == stype(t["seat"])), None)
            if same:
                m["kit_id"], m["seat"], img = same["kit_id"], same["seat"], same
            elif image_targets:
                continue  # an ambiguous text goal the goal views don't confirm (clutter): drop it
        if img:
            m["pose"] = m["pose"] or img.get("pose", "")
            m["on"] = m["on"] or img.get("on", "")
        out.append(m)
    return out
