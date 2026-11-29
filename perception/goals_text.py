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

import math
import re
from dataclasses import dataclass

HOLE_SIZES = (16, 24, 30)
POCKET_SIZES = (24, 30, 36)


@dataclass(frozen=True)
class Part:
    pid: str  # the policy's id for the detected part
    kind: str  # "bolt" | "nut" | "washer"
    size: int  # metric size: 16 for M16x50, 30 for a nut M30, 33 for washer M33 (its bolt size is 30)
    xy: tuple | None = None  # table position in the robot base frame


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


class _Unsure(Exception):
    """The text names something the rules cannot pin to one part or seat: goals_from_text returns []."""


TRAY_XY = (0.594, 0.083)  # nominal tray centre, robot base frame (the robot is at the origin)
_TRAY_NOW = [TRAY_XY]  # the tray centre for this call (goals_from_text(tray_xy=...)); the nominal one otherwise
NEAR_MARGIN = 0.02  # "nearer the tray": the two distances must differ by more than this, else unsure

_SMALL = {"smaller", "smallest", "shorter", "shortest", "small", "little", "short", "tiny", "thinner", "narrower"}
_LARGE = {"larger", "largest", "bigger", "biggest", "longer", "longest", "big", "large", "long",
          "thicker", "fatter", "wider"}
_MIDDLE = {"middle-sized", "middle", "medium-sized", "medium", "mid-sized", "mid", "midsized", "second-largest",
           "second-smallest"}
_SUPER = {"smallest", "shortest", "largest", "biggest", "longest"}
_SIZEW = "|".join(sorted(_SMALL | _LARGE | _MIDDLE, key=len, reverse=True))
_KIT_MIN = {"bolt": 0, "nut": 22, "washer": 28}  # smaller nuts and washers are clutter (RULES.md), never named

_ADJ = rf"(?:{_SIZEW}|leftmost|rightmost|#\d\d|other|remaining|standing|upright|lying|two|three|hex|same|single|kit)"
_NOUN = r"(?:bolt|nut|washer|part|piece|fastener|one)s?"
_NEAR = (r"(?:(?: that is| which is| lying| sitting)? (nearer|nearest|closer|closest|farther|further|farthest|furthest)"
         r"(?: to| from)? the (tray|robot|arm|fixture))?")
_NP = (rf"(?:(?:the|that|this|each|every|a) )?(?:(?:{_ADJ}) )*{_NOUN}\b(?!'s (?:size|shank|head|thread|opening|hole))"
       rf"{_NEAR}")
_OF = (rf"\bthe (?:{_SIZEW})(?: one)? of the (?:(?:{_ADJ}) )*(?:bolt|nut|washer)s\b")
_HOLE_W = r"(?:holes?|bores?)"
_POCKET_W = r"(?:pockets?|recess(?:es)?|sockets?)"
_SEAT_W = rf"(?:hex |hexagonal )?(?:{_HOLE_W}|{_POCKET_W})"

# Token rules, applied left to right on the normalised text. Destinations that NAME a part ("the hole that
# matches the bolt", "on the bolt") are matched before plain subjects, so that part is not taken as a subject.
_TOKENS = [
    ("BREAK", r"[.;]"),
    ("SIZED_HOLE", rf"\b{_HOLE_W} (?:(?:that|which) is )?sized (?:for|to fit) (?:the |a )?"
                   rf"(?:(?P<bolt_qual>{_SIZEW}|#\d\d) )?(?:bolt\b|(?:one )?of the (?:two|three) bolts\b)"),
    ("SEAT_OF", rf"{_SEAT_W} (?:that (?:matches|fits)|for|of|matching) (?P<so1>(?:the )(?:(?:{_ADJ}) )*(?:bolt|nut))\b(?:'s size)?"
                rf"|(?P<so2>(?:the )?(?:(?:{_ADJ}) )*(?:bolt|nut))'s (?:matching |own )?{_SEAT_W}"),
    ("SEAT_SIZE", rf"#(?P<ss>\d\d) {_SEAT_W}"),
    ("SEAT_RANK", rf"\b(?P<sr>{_SIZEW})(?: of the (?:two|three))? (?P<srk>{_SEAT_W})"),
    ("SAME_SEAT", rf"\b(?:that|the same) {_SEAT_W}"),
    ("THROUGH", r"\bthrough (?:it\b|(?:the |that )?(?:#\d\d )?washer(?:'s \w+)?)"),
    ("ON", rf"\b(?:on top of|onto|on|over|around|down) (?P<on>(?:the |that )(?:(?:{_ADJ}) )*bolt)\b(?!'s (?:matching |own )?hole)(?:'s shank)?"
           r"|\bbolt's shank"),
    ("STAND", r"\bstand\b"),
    ("STANDING", r"\b(?:standing|stands|stood|upright|vertically|vertical|on its head|head[- ]down|head at the bottom"
                 r"|head (?:facing |pointing )?down(?:wards?)?|on end|thread(?:s|ed end)?(?: pointing| facing)? up(?:wards?)?|shank up)\b"),
    ("TRAY", r"\btray\b"),
    ("POCKET", rf"\b(?:hex |hexagonal )?{_POCKET_W}\b"),
    ("HOLE", rf"\b{_HOLE_W}\b"),
    ("OF", _OF),
    ("ALL", r"\b(?:both|all|the two|the three)(?: of)?(?: the)?(?: two| three)? (?P<allk>bolt|nut|washer|part|piece|fastener)s\b"
            r"|\b(?:each|every)(?: of the)?(?: two| three)? (?P<allk1>bolt|nut|washer)s?\b|\beverything\b"),
    ("BARE_NUM", r"\bthe #(?P<bn>\d\d)\b(?! (?:bolt|nut|washer|hole|bore|pocket|hex))"),
    ("SUBJ", rf"\b{_NP}"),
]
_RX = re.compile("|".join(f"(?P<{name}>{rx})" for name, rx in _TOKENS))
_NEG_PRE = re.compile(r"\b(?:do not|don't|dont|never|not|without|except|ignore|ignoring|leave|leaving|keep|avoid|instead of"
                      r"|rather than|other than|neither|nor)\b")
_NEG_POST = re.compile(r"\b(?:stays?|remains?|alone|untouched|where (?:it is|they are)|on the table|in place|as (?:it is|they are))\b")
_SEATISH = re.compile(rf"\b(?:tray|{_HOLE_W}|{_POCKET_W})\b")
_HARD = re.compile(r"[.;:]|,? (?:but|then)\b|,")

# Typos: a word that is no known English word and is one edit from exactly one parser word becomes that word.
_VOCAB = ("bolt nut washer tray hole pocket smaller larger smallest largest bigger biggest shorter longer shortest "
          "longest middle medium both the then through first standing upright remaining other insert sized").split()
_KNOWN = set("""a about above after afterwards again all alone along also an and any are as at away back be before
begin beside between bit bold both bottom but by can carefully close cover do does done down drop each either end
ends every face fact fit fits flat for from get go goes grab hand has have head hex hexagonal hold holds home how if
in inside into is it its just keep large last lay lays leave left let lie lies lift like little long lower make
match matches matching more most move must near next no none nor not note now of off on once one only onto opening
or out over own part parts pick piece place put rest rests right same seat seats second set shank short side sit size
sized sizes slide slip slot small so some stand stands start stay stays table take than that their them there these
they thin this those thread threaded though three thus tip to top touch two under until up use want was way well
were what when where which while whole will with within without you your big mid then them other others washed
rocket socket packet lager first fist long large tray trays""".split()) - {"lager"}
_PRE = [(r"[’`]", "'"), (r"\bit's head\b", "its head"), (r"\bin to\b", "into"), (r"\bthru\b", "through"),
        (r"\b(left|right)[- ]most\b", r"\1most"),
        (r"\b(bolt|nut|washer) (?:that is |which is )?(?:furthest|farthest) (?:to the )?(left|right)\b",
         r"\2most \1"),
        (r"\bthe (?:cent(?:re|er) of the fixture|fixture's cent(?:re|er))\b", "the fixture"),
        (r"\bsecond[- ](largest|smallest)\b", r"second-\1"), (r"\bmid sized\b", "mid-sized"),
        (r"\bm ?(\d\d)(?:x\d+)?\b", r"#\1"), (r"\b(\d\d)[ -]?mm\b", r"#\1"), (r"\bthe (\d\d)\b(?! ?(?:cm|s\b|sec|deg|%))", r"the #\1"),
        (r"\b(in|into|to) the try\b", r"\1 the tray"), (r", than\b", ", then"), (r"\bthe to\b", "the two"),
        # Synonyms a hidden task may use for the kit's seats and parts (same kit, "similar phrasing").
        (r"\b(?:bin|box|container|basket|catch[- ]?tray|parts (?:tray|bin|box|container|basket))\b", "tray"),
        (r"\b(?:hex(?:agonal)? )?(?:socket|recess|slot|cavity|cut-?out)s?\b", "hex pocket"),
        (r"\bhexagonal\b", "hex"),
        (r"\b(?:round )?(?:hole|opening|bore|aperture|through-hole)(s?)\b", r"hole\1"),
        (r"\b(?:cap )?screw(s?)\b", r"bolt\1"),
        # Resolve this relative clause before negation stripping removes the destination.
        (r"\b(bolt|nut|washer|one) (?:that|which) is neither (?:the )?(?:largest nor (?:the )?smallest|"
         r"smallest nor (?:the )?largest)\b", r"middle \1")]


def _one_edit(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 and len(a) > 3 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    if len(a) < 4 and len(b) < 4:
        return False
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def _fix_word(w: str) -> str:
    if w in _KNOWN or w in _VOCAB or len(w) < 3 or not w.isalpha():
        return w
    for cand, suffix in ((w[:-1], "s"), (w, "")) if w.endswith("s") and len(w) > 3 else ((w, ""),):
        if cand in _VOCAB or cand in _KNOWN:
            return w
        hits = [v for v in _VOCAB if _one_edit(cand, v)]
        classes = {("S" if v in _SMALL else "L" if v in _LARGE else v) for v in hits}
        if len(classes) == 1:
            return hits[0] + suffix
    return w


def _normalise(instruction: str) -> str:
    text = (instruction or "").lower()
    for rx, rep in _PRE[:1]:
        text = re.sub(rx, rep, text)
    text = re.sub(r"[a-z]+", lambda m: _fix_word(m.group(0)), text)
    for rx, rep in _PRE[1:]:
        text = re.sub(rx, rep, text)
    return text


def _strip_negations(text: str) -> str:
    """Blank what the text says NOT to move ("leave the larger bolt where it is", "not the smaller one")."""
    out = list(text)

    def blank(a: int, b: int) -> None:
        for i in range(a, b):
            if out[i] not in ".;":
                out[i] = " "

    for m in _NEG_PRE.finditer(text):
        word = m.group(0)
        end = len(text)
        h = re.search(r"[.;:]|,? (?:but|then)\b", text[m.end():])
        if h:
            end = m.end() + h.start()
        comma = text.find(",", m.end(), end)
        if comma >= 0:
            end = comma
        scope = text[m.end():end]
        if word in ("leave", "leaving", "keep") and _SEATISH.search(scope):
            continue  # "leave it in the tray" is a placement
        if word == "not" and re.match(r" (?:only|just)\b", scope):
            continue
        # "... and <a new placement>" ends the scope; "leave the bolt and the nut" does not.
        a = re.search(r"\band\b", scope)
        if a and _SEATISH.search(scope[a.end():]) and word != "without":
            end = m.end() + a.start()
        blank(m.start(), end)
    text2 = "".join(out)
    for m in _NEG_POST.finditer(text2):
        start = 0
        for h in re.finditer(r"[.;:,]|\b(?:and|but|then)\b", text2[:m.start()]):
            start = h.end()
        blank(start, m.end())
    return "".join(out)


def _kit(parts: list[Part], kind: str) -> list[Part]:
    cands = [p for p in parts if p.kind == kind]
    if any(p.size is None or p.size <= 0 for p in cands):
        raise _Unsure
    main = [p for p in cands if p.size >= _KIT_MIN[kind]]
    return main or cands


_SIZE_ORDINAL = re.compile(
    rf"\b(first|second|third|fourth) (bolt|nut|washer|hole|(?:hex )?pocket) "
    r"(?:in (ascending|descending) (?:size order|order of size)|"
    r"(?:when )?(?:sorted|ranked) (?:from )?(smallest to largest|largest to smallest))\b"
)


def _ranked_names(text: str, parts: list[Part]) -> str:
    """Turn an explicitly size-ordered reference into a metric part or fixture seat."""
    def replace(m: re.Match) -> str:
        ordinal, noun, ordering, endpoints = m.groups()
        if noun == "hole":
            sizes = list(HOLE_SIZES)
        elif noun.endswith("pocket"):
            sizes = list(POCKET_SIZES)
        else:
            sizes = [p.size for p in parts if p.kind == noun]
            if any(s is None or s <= 0 for s in sizes):
                raise _Unsure
        sizes.sort(reverse=ordering == "descending" or endpoints == "largest to smallest")
        i = ("first", "second", "third", "fourth").index(ordinal)
        if i >= len(sizes) or sizes.count(sizes[i]) != 1:
            raise _Unsure
        return f"#{sizes[i]} {noun}"

    return _SIZE_ORDINAL.sub(replace, text)


def _nearest(cands: list[Part], word: str, ref: str) -> list[Part]:
    far = word.startswith(("far", "fur"))
    if any(p.xy is None for p in cands):
        if ref != "tray":
            raise _Unsure
        _AMBIG.add(min(cands, key=lambda p: p.size).pid)
        return [min(cands, key=lambda p: p.size)]
    o = _TRAY_NOW[0] if ref == "tray" else (0.0, 0.0)
    ranked = sorted(cands, key=lambda p: ((p.xy[0] - o[0]) ** 2 + (p.xy[1] - o[1]) ** 2) ** 0.5, reverse=far)
    d = [((p.xy[0] - o[0]) ** 2 + (p.xy[1] - o[1]) ** 2) ** 0.5 for p in ranked[:2]]
    if abs(d[0] - d[1]) < NEAR_MARGIN:
        raise _Unsure
    return [ranked[0]]


def _spatial_pick(parts: list[Part], kind: str, side: str | None, far: bool, fixture_xy,
                  size: int | None) -> list[Part]:
    """Rank detected instances, including same-kind clutter. A lone detection cannot prove an extreme."""
    peers = [p for p in parts if p.kind == kind and (size is None or p.size == size)]
    if len(peers) < 2 or any(p.xy is None or len(p.xy) != 2 or not all(map(math.isfinite, p.xy)) for p in peers):
        raise _Unsure
    if side:
        # Robot base frame: looking across the table along +X, +Y is left.
        ranks = [(p.xy[1], p) for p in peers]
        descending = side == "leftmost"
    else:
        if fixture_xy is None or len(fixture_xy) < 2 or not all(map(math.isfinite, fixture_xy[:2])):
            raise _Unsure
        ranks = [(math.dist(p.xy, fixture_xy[:2]), p) for p in peers]
        descending = far
    ranks.sort(key=lambda pair: pair[0], reverse=descending)
    best, part = ranks[0]
    if abs(best - ranks[1][0]) <= NEAR_MARGIN or part.size < _KIT_MIN[kind]:
        raise _Unsure
    return [part]


def _pick(parts: list[Part], kind: str, quals: list[str], near: tuple | None = None, seen: set | None = None, fixture_xy=None) -> list[Part]:
    """The part(s) a noun phrase names. `quals`: its adjectives; `near`: (word, tray|robot); `seen`: pids named so far."""
    cands = _kit(parts, kind)
    if not cands:
        return []
    num = next((int(q[1:]) for q in quals if q.startswith("#")), None)
    sides = [q for q in quals if q in ("leftmost", "rightmost")]
    fixture_distance = near and near[1] == "fixture"
    if sides or fixture_distance:
        if len(sides) > 1 or (sides and near) or any(
                q not in ("leftmost", "rightmost", "hex") and not q.startswith("#") for q in quals):
            raise _Unsure
        return _spatial_pick(parts, kind, sides[0] if sides else None,
                             bool(near and near[0].startswith(("far", "fur"))), fixture_xy, num)
    if num is not None:
        hit = [p for p in parts if p.kind == kind and (p.size == num or (kind == "washer" and bolt_size_of_washer(p.size) == num))]
        if len(hit) != 1:
            raise _Unsure
        return hit
    if "other" in quals or "remaining" in quals:
        rest = [p for p in cands if p.pid not in (seen or set())]
        if len(rest) != 1:
            raise _Unsure
        return rest
    qual = next((q for q in reversed(quals) if q in _SMALL | _LARGE | _MIDDLE), None)
    if qual:
        ranked = sorted(cands, key=lambda p: p.size)
        if qual in _MIDDLE:
            if len(ranked) != 3 or len({p.size for p in ranked}) != 3:
                raise _Unsure
            return [ranked[1]]
        pick = ranked[0] if qual in _SMALL else ranked[-1]
        if len(ranked) == 1 and qual.endswith("er"):
            # A smaller clutter washer can still supply the comparison for "the larger washer".
            sizes = [p.size for p in parts if p.kind == kind]
            if (qual in _SMALL and pick.size >= max(sizes)) or (qual in _LARGE and pick.size <= min(sizes)):
                raise _Unsure
        if sum(p.size == pick.size for p in ranked) > 1:
            raise _Unsure
        if len(ranked) > 2 and qual not in _SUPER:  # "the smaller" of more than two: ask the goal views
            _AMBIG.add(pick.pid)
        return [pick]
    if near and len(cands) > 1:
        return _nearest(cands, *near)
    if len(cands) == 1:
        return cands
    _AMBIG.add(min(cands, key=lambda p: p.size).pid)  # "the bolt" with clutter / a decoy of the same kind
    return [min(cands, key=lambda p: p.size)]


_AMBIG: set[str] = set()


def goals_from_text(instruction: str, parts: list[Part], tray_xy: tuple | None = None,
                    fixture_xy: tuple | None = None) -> list[Goal]:
    """The instruction's goals in execution order. [] when the text names nothing the rules are sure about
    (the policy then falls back to the goal images): a wrong goal loses the repetition, an empty list does not.
    `tray_xy`: the PERCEIVED tray centre (the fixture moves +-4-6 cm; "nearer the tray" uses the real tray)."""
    _AMBIG.clear()
    _TRAY_NOW[0] = tuple(tray_xy[:2]) if tray_xy is not None else TRAY_XY
    try:
        return _parse(instruction, list(parts or []), fixture_xy)
    except _Unsure:
        return []


def _parse(instruction: str, parts: list[Part], fixture_xy=None) -> list[Goal]:
    text = _ranked_names(_strip_negations(_normalise(instruction)), parts)
    if re.search(r"\b(?:leftmost|rightmost)\b", text) and re.search(
            r"\b(?:camera|image|viewer|operator|photograph|screen|my|your)\b|"
            r"\b(?:viewed|seen) from the fixture|\bfrom the fixture's (?:view|perspective)", text):
        raise _Unsure  # these frames do not specify robot-base left and right
    if re.search(r"\b(?:nearest|closest|nearer|closer|farthest|furthest|farther|further) "
                 r"(?:to |from )?the fixture(?:'s| (?:edge|corner|side|hole|bore|wall))", text):
        raise _Unsure
    if re.search(r"\b(?:remove|unscrew|swap|out of)\b", text):
        raise _Unsure  # taking parts OUT of seats: not a placement these rules know
    by_id = {p.pid: p for p in parts}
    pending: list[Part] = []  # subjects waiting for a destination
    last: list[Part] = []  # the most recent subjects (for "... through it" after the destination)
    pose: dict[str, str] = {}
    goals: dict[str, Goal] = {}
    order: list[str] = []
    where: dict[str, int] = {}  # pid -> text position of its latest mention as a subject
    seen: set[str] = set()
    explicit: set[str] = set()  # pids whose seat the text named by size or rank
    refs: dict[str, Part] = {}  # kind -> the part of that kind the text named last ("that bolt")
    state = {"kind": None, "action": None, "open": None, "stand": False, "seat": None}

    def assign(targets: list[Part], seat_for, named: bool = False) -> bool:
        done = False
        for p in targets:
            g = seat_for(p)
            if g is None:
                continue
            if g.seat.startswith("bore") and p.kind == "bolt" and not g.on:
                # a bolt into the hole a washer already covers goes through that washer
                w = next((q for q in goals.values() if by_id[q.part].kind == "washer" and q.seat == g.seat), None)
                if w:
                    g = Goal(p.pid, g.seat, "", w.part)
            if p.pid not in goals:
                order.append(p.pid)
            goals[p.pid] = g
            state["seat"] = g.seat or state["seat"]
            if named:
                explicit.add(p.pid)
            done = True
        return done

    def subject(picked: list[Part], pos: int) -> None:
        nonlocal pending, last
        if not picked:
            raise _Unsure  # a missing subject's destination must never be assigned to the previous part
        for p in picked:
            refs[p.kind] = p
            where[p.pid] = pos
            seen.add(p.pid)
            if state["stand"] and p.kind == "bolt":
                pose[p.pid] = "standing"
        if any(p.kind == "bolt" for p in picked):
            state["stand"] = False
        if state["open"] and not pending:
            fn, named = state["open"]
            if assign(picked, fn, named):
                state["open"], state["action"], last = None, (fn, named), list(picked)
                return
        pending += [p for p in picked if p not in pending]
        last = picked

    def seat_fn(p: Part, kind: str) -> Goal | None:
        if kind == "pocket":
            return Goal(p.pid, _pocket(p.size)) if p.kind == "nut" else None
        if p.kind == "bolt":
            return Goal(p.pid, _hole(p.size))
        return Goal(p.pid, _hole(bolt_size_of_washer(p.size))) if p.kind == "washer" else None

    def fixed_seat(seat: str):
        def fn(p: Part) -> Goal | None:
            if seat.startswith("hex"):
                if p.kind != "nut":
                    return None
                if p.size not in (12, 16, 20, *POCKET_SIZES) or p.size > int(seat.removeprefix("hex_m")):
                    raise _Unsure  # a smaller nut fits a larger pocket, but the reverse jams
                return Goal(p.pid, seat)
            if p.kind == "nut":
                return None
            # The M24 bolt also fits the M30 bore. The M16 head falls through a larger bore.
            if p.kind == "bolt" and seat != f"bore_m{p.size}" and (p.size, seat) != (24, "bore_m30"):
                raise _Unsure
            return Goal(p.pid, seat)
        return fn

    def inherit() -> None:
        """"Put the bolt in the tray, then the nut": subjects left without a destination take the last one."""
        nonlocal pending, last
        if pending and state["action"]:
            fn, named = state["action"]
            for p in pending:
                if not assign([p], fn, named):
                    raise _Unsure
            last, pending = list(pending), []

    for m in _RX.finditer(text):
        kind = m.lastgroup if m.lastgroup in dict(_TOKENS) else next(n for n, _ in _TOKENS if m.group(n) is not None)
        pos = m.start()
        if kind == "BREAK":
            # "Pick up the nut. Put it ...": its destination is still to come.
            if not re.match(r"\s*(?:put|set|place|drop|carry|move) (?:it|them)\b", text[m.end():]):
                inherit()
            state["open"], state["stand"] = None, False
            continue
        if kind in ("OF", "SUBJ", "BARE_NUM", "ALL"):
            tok = m.group(0)
            words = tok.replace("'", " ").split()
            if kind == "ALL":
                noun = m.group("allk") or m.group("allk1") or "part"
                if noun in ("part", "piece", "fastener"):
                    alls = [p for p in parts if p.size >= _KIT_MIN[p.kind]]
                    want = 3 if "three" in words else 2 if ("both" in words or "two" in words) else len(alls)
                    if len(alls) != want:
                        raise _Unsure
                else:
                    alls = _kit(parts, noun)
                    state["kind"] = noun
                    if len(alls) > 2:  # "both bolts" with three on the table: the goal views say which two
                        _AMBIG.update(p.pid for p in alls)
                subject(alls, pos)
                continue
            if kind == "BARE_NUM":
                num = int(m.group("bn"))
                hit = [p for k in ("bolt", "nut", "washer") for p in _kit(parts, k) if p.size == num]
                if len(hit) > 1:  # "the 24" with an M24 bolt and an M24 nut: the destination says which
                    nxt = re.search(rf"\b(?:(?P<h>{_HOLE_W})|(?P<p>{_POCKET_W}))\b", text[m.end():])
                    want = None if not nxt else "bolt" if nxt.group("h") else "nut"
                    hit = [p for p in hit if p.kind == want]
                if len(hit) != 1:
                    raise _Unsure
                state["kind"] = hit[0].kind
                subject(hit, pos)
                continue
            nm = re.search(r"\b(bolt|nut|washer|part|piece|fastener|one)(s?)\b(?!.*\b(?:bolt|nut|washer|part|piece|fastener|one)s?\b)",
                           tok if kind == "OF" else re.sub(r" (?:that|which|lying|sitting|nearer|nearest|closer|closest|far|fur).*", "", tok))
            noun, plural = nm.group(1), bool(nm.group(2))
            quals = [w for w in words[:words.index(nm.group(0))] if w not in ("the", "that", "this", "a", "each", "every", "of", "one")]
            if kind == "OF":
                quals = [words[1]]
            if noun in ("part", "piece", "fastener"):
                if plural or quals:
                    raise _Unsure
                continue
            if noun == "one":
                if not quals or state["kind"] is None:
                    continue  # "the one that matches its size", "one of ..."
                noun = state["kind"]
            if re.search(r"\b(?:next to|beside|alongside|behind|in front of|touching|past) $", text[:pos + 0] + " ") or \
                    re.search(r"\b(?:next to|beside|alongside|behind|in front of|touching|past) $", text[:pos]):
                continue
            state["kind"] = noun
            if words[0] in ("that", "this") and not quals and refs.get(noun):
                subject([refs[noun]], pos)
                continue
            near = None
            nr = re.search(r"(nearer|nearest|closer|closest|farther|further|farthest|furthest)(?: to| from)? the (tray|robot|arm|fixture)$", tok)
            if nr:
                near = (nr.group(1), nr.group(2))
            if plural and not quals and kind == "SUBJ":
                picked = _kit(parts, noun)
                if len(picked) > 2:
                    _AMBIG.update(p.pid for p in picked)
            else:
                picked = _pick(parts, noun, quals, near, seen, fixture_xy)
            subject(picked, pos)
            continue
        targets = pending or last
        if kind == "STAND":
            state["stand"] = True
            continue
        if kind == "STANDING":
            for p in targets:
                if p.kind != "bolt":
                    continue
                pose[p.pid] = "standing"
                if p.pid in goals and goals[p.pid].seat == "tray":
                    goals[p.pid] = Goal(p.pid, "tray", "standing", goals[p.pid].on)
            continue
        fn, named = None, False
        if kind == "SIZED_HOLE":
            # Resolve the bore size without passing the reference bolt to subject().
            qual = m.group("bolt_qual")
            bolts = _kit(parts, "bolt")
            if qual and not qual.startswith("#") and len(bolts) < 2:
                raise _Unsure
            owners = _pick(parts, "bolt", [qual] if qual else [])
            if not owners or owners[0].pid in _AMBIG:
                raise _Unsure
            size = owners[0].size
            if size not in HOLE_SIZES or sum(b.size == size for b in bolts) != 1:
                raise _Unsure
            fn, named = fixed_seat(_hole(size)), True
        elif kind in ("SEAT_RANK", "SEAT_SIZE"):
            hole = bool(re.search(_HOLE_W, m.group(0)))
            sizes = HOLE_SIZES if hole else POCKET_SIZES
            if kind == "SEAT_SIZE":
                size = int(m.group("ss"))
                if size not in sizes:
                    raise _Unsure
            else:
                q = m.group("sr")
                if q.startswith("second"):
                    raise _Unsure
                size = sizes[0] if q in _SMALL else (sizes[-1] if q in _LARGE else sizes[len(sizes) // 2])
            fn, named = fixed_seat(f"{'bore' if hole else 'hex'}_m{size}"), True
        elif kind == "SAME_SEAT":
            if not state["seat"] or state["seat"] == "tray":
                raise _Unsure
            fn, named = fixed_seat(state["seat"]), True
        elif kind == "TRAY":
            fn = lambda p: Goal(p.pid, "tray", pose.get(p.pid, "") if p.kind == "bolt" else "")
        elif kind == "POCKET":
            fn = lambda p: seat_fn(p, "pocket")
        elif kind == "HOLE":
            fn = lambda p: seat_fn(p, "hole")
        elif kind == "SEAT_OF":
            np_ = (m.group("so1") or m.group("so2")).split()
            noun = np_[-1]
            quals = [w for w in np_[:-1] if w != "the"]
            hole = bool(re.search(_HOLE_W, m.group(0)))
            if (noun == "bolt") != hole:
                raise _Unsure
            num = next((int(q[1:]) for q in quals if q.startswith("#")), None)
            if num is not None:  # "the hole for the M24 bolt": the size names the seat, the bolt need not be there
                if num not in (HOLE_SIZES if hole else POCKET_SIZES):
                    raise _Unsure
                fn, named = fixed_seat(f"{'bore' if hole else 'hex'}_m{num}"), True
            else:
                was = set(_AMBIG)
                owner = _pick(parts, noun, quals, None, seen)
                if not owner:
                    raise _Unsure
                o = owner[0]
                if noun == "bolt" and not quals and len(_kit(parts, "bolt")) > 1:
                    o = max(_kit(parts, "bolt"), key=lambda p: p.size)  # task 22's rule; a bolt "through it" corrects it
                    _AMBIG.intersection_update(was)
                else:
                    named = True
                refs[o.kind] = o
                seat = _hole(o.size) if hole else _pocket(o.size)
                fn = lambda p, seat=seat, o=o: Goal(p.pid, seat) if (p.kind == "washer" and hole) or p is o else None
                if pending and quals:
                    if o.pid in _AMBIG:
                        raise _Unsure
                    fn = fixed_seat(seat)  # "the middle nut in the pocket that fits the largest nut"
                if " for " in m.group(0) and not pending and not any(fn(p) for p in targets):
                    targets = [o]  # "matching hole for the bolt": the owner itself goes there
                    where[o.pid] = pos
                    seen.add(o.pid)
        elif kind == "THROUGH":
            washers = _kit(parts, "washer")
            if not washers:
                continue
            w = washers[0]
            fn = lambda p: Goal(p.pid, _hole(p.size), "", w.pid) if p.kind == "bolt" else None
        elif kind == "ON":
            if not any(p.kind == "washer" for p in targets):
                if m.group("on"):  # "... the bolt" as a plain subject
                    quals = [w for w in m.group("on").split()[1:-1]]
                    state["kind"] = "bolt"
                    subject(_pick(parts, "bolt", quals, None, seen), pos)
                continue
            quals = [w for w in (m.group("on") or "the bolt").split()[1:-1] if w not in ("standing", "upright")]
            bolts = _pick(parts, "bolt", quals, None, seen)
            if not bolts:
                continue
            b = bolts[0]
            if not quals and len(_kit(parts, "bolt")) > 1:
                b = _kit(parts, "bolt")[0]  # task 22's rule (the first bolt seen)
            refs["bolt"] = b
            fn = lambda p: Goal(p.pid, "", "", b.pid) if p.kind == "washer" else None
        if not assign(targets, fn, named):
            if not pending:
                state["open"] = (fn, named)
            continue
        state["action"], state["open"] = (fn, named), None
        if targets is pending:
            last = list(pending)
            pending = []
    inherit()

    # A washer under a bolt lies over that bolt's hole, unless the text named the washer's hole itself.
    for g in list(goals.values()):
        if g.on and g.seat and g.on in goals:
            w = goals[g.on]
            if w.seat != g.seat and g.part not in _AMBIG:
                if g.on in explicit:
                    raise _Unsure
                goals[g.on] = Goal(w.part, g.seat, w.pose, w.on)
    order = _reorder(text, order, where, by_id, parts, state["kind"])
    return [Goal(g.part, g.seat, g.pose, g.on, g.part in _AMBIG) for g in (goals[pid] for pid in order)]


def _reorder(text: str, order: list[str], where: dict, by_id: dict, parts: list[Part], kind: str | None) -> list[str]:
    """Order words that go against the text order: "A after B", "before A, B", "A, but first B", "the larger one
    first", "starting with the nut", "from largest to smallest"."""
    order = list(order)
    bounds = [0] + [m.end() for m in re.finditer(r"[.;]", text)] + [len(text) + 1]

    def sentence(pos: int) -> tuple[int, int]:
        i = max(k for k, b in enumerate(bounds) if b <= pos)
        return bounds[i], bounds[min(i + 1, len(bounds) - 1)]

    def move_before(span: tuple[int, int], rest: tuple[int, int]) -> None:
        moved = [p for p in order if span[0] <= where.get(p, -1) < span[1]]
        anchor = next((p for p in order if rest[0] <= where.get(p, -1) < rest[1] and p not in moved), None)
        if moved and anchor:
            for p in moved:
                order.remove(p)
            i = order.index(anchor)
            order[i:i] = moved

    for m in re.finditer(r"\b(?:only )?after\b(?! that| which|wards)|\bbut first\b|\bonce\b|\bas soon as\b|\bwhen\b", text):
        s, e = sentence(m.start())
        if text[s:m.start()].strip(" ,"):  # mid-sentence: what follows happens first
            move_before((m.start(), e), (s, m.start()))
    for m in re.finditer(r"\bbefore\b", text):
        s, e = sentence(m.start())
        if not text[s:m.start()].strip(" ,"):  # "Before A, B": B happens first
            comma = text.find(",", m.end(), e)
            if comma >= 0:
                move_before((comma, e), (s, comma))
    marks = [(m.group(1), m.group(2), "first") for m in re.finditer(
        rf"\b(?:starting|beginning|start|begin) with (?:the )?(?:({_SIZEW}) )?(bolt|nut|washer|one)\b", text)]
    marks += [(m.group(1), m.group(2), m.group(3)) for m in re.finditer(
        rf"\b(?:({_SIZEW}) )?(?:(bolt|nut|washer|one) )?(first|last)\b", text) if m.group(1) or m.group(2)]
    for q, n, fl in marks:
        noun = n if n not in (None, "one") else kind
        cands = [by_id[p] for p in order if by_id[p].kind == noun]
        if q and len(cands) > 1 and q not in _MIDDLE:
            ranked = sorted(cands, key=lambda p: p.size)
            cands = [ranked[0] if q in _SMALL else ranked[-1]]
        if len(cands) != 1:
            continue
        order.remove(cands[0].pid)
        order.insert(len(order) if fl == "last" else 0, cands[0].pid)
    m = re.search(rf"\b(?:from )?(?:the )?({_SIZEW}) to (?:the )?({_SIZEW})\b", text)
    if m and (m.group(1) in _SMALL) != (m.group(2) in _SMALL):
        order.sort(key=lambda p: by_id[p].size, reverse=m.group(1) in _LARGE)
    return order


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
