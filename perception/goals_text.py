from __future__ import annotations
import math
import re
from dataclasses import dataclass
HOLE_SIZES = (16, 24, 30)
POCKET_SIZES = (24, 30, 36)

@dataclass(frozen=True)
class Part:
    pid: str
    kind: str
    size: int
    xy: tuple | None = None
    state: str = ''

@dataclass(frozen=True)
class Goal:
    part: str
    seat: str = ''
    pose: str = ''
    on: str = ''
    ambiguous: bool = False

def bolt_size_of_washer(size: int) -> int:
    return {33: 30, 31: 30, 25: 24, 17: 16, 13: 12, 21: 20}.get(size, size)

def _hole(size: int) -> str:
    return f'bore_m{min(HOLE_SIZES, key=lambda s: abs(s - size))}'

def _pocket(size: int) -> str:
    return f'hex_m{min(POCKET_SIZES, key=lambda s: abs(s - size))}'

class _Unsure(Exception):
    pass
TRAY_XY = (0.594, 0.083)
_TRAY_NOW = [TRAY_XY]
NEAR_MARGIN = 0.02
_SMALL = {'smaller', 'smallest', 'shorter', 'shortest', 'small', 'little', 'short', 'tiny', 'thinner', 'narrower'}
_LARGE = {'larger', 'largest', 'bigger', 'biggest', 'longer', 'longest', 'big', 'large', 'long', 'thicker', 'fatter', 'wider'}
_MIDDLE = {'middle-sized', 'middle', 'medium-sized', 'medium', 'mid-sized', 'mid', 'midsized', 'second-largest', 'second-smallest'}
_SUPER = {'smallest', 'shortest', 'largest', 'biggest', 'longest'}
_SIZEW = '|'.join(sorted(_SMALL | _LARGE | _MIDDLE, key=len, reverse=True))
_KIT_MIN = {'bolt': 0, 'nut': 22, 'washer': 28}
_ADJ = f'(?:{_SIZEW}|leftmost|rightmost|#\\d\\d|other|remaining|standing|upright|lying|two|three|hex|same|single|kit)'
_NOUN = '(?:bolt|nut|washer|part|piece|fastener|one)s?'
_NEAR = '(?:(?: that is| which is| lying| sitting)? (nearer|nearest|closer|closest|farther|further|farthest|furthest)(?: to| from)? the (tray|robot|arm|fixture))?'
_NP = f"(?:(?:the|that|this|each|every|a) )?(?:(?:{_ADJ}) )*{_NOUN}\\b(?!'s (?:size|shank|head|thread|opening|hole)){_NEAR}"
_OF = f'\\bthe (?:{_SIZEW})(?: one)? of the (?:(?:{_ADJ}) )*(?:bolt|nut|washer)s\\b'
_HOLE_W = '(?:holes?|bores?)'
_POCKET_W = '(?:pockets?|recess(?:es)?|sockets?)'
_SEAT_W = f'(?:hex |hexagonal )?(?:{_HOLE_W}|{_POCKET_W})'
_TOKENS = [('BREAK', '[.;]'), ('SIZED_HOLE', f'\\b{_HOLE_W} (?:(?:that|which) is )?sized (?:for|to fit) (?:the |a )?(?:(?P<bolt_qual>{_SIZEW}|#\\d\\d) )?(?:bolt\\b|(?:one )?of the (?:two|three) bolts\\b)'), ('SEAT_OF', f"{_SEAT_W} (?:that (?:matches|fits)|for|of|matching) (?P<so1>(?:the )(?:(?:{_ADJ}) )*(?:bolt|nut))\\b(?:'s size)?|(?P<so2>(?:the )?(?:(?:{_ADJ}) )*(?:bolt|nut))'s (?:matching |own )?{_SEAT_W}"), ('SEAT_SIZE', f'#(?P<ss>\\d\\d) {_SEAT_W}'), ('SEAT_RANK', f'\\b(?P<sr>{_SIZEW})(?: of the (?:two|three))? (?P<srk>{_SEAT_W})'), ('SAME_SEAT', f'\\b(?:that|the same) {_SEAT_W}'), ('THROUGH', "\\bthrough (?:it\\b|(?:the |that )?(?:#\\d\\d )?washer(?:'s \\w+)?)"), ('ON', f"\\b(?:on top of|onto|on|over|around|down) (?P<on>(?:the |that )(?:(?:{_ADJ}|vertical) )*bolt)\\b(?!'s (?:matching |own )?hole)(?:'s shank)?(?: (?:that|which) (?:stands(?: upright)?|is (?:standing|upright|vertical)))?|\\bbolt's shank"), ('STAND', '\\bstand\\b'), ('STANDING', '\\b(?:standing|stands|stood|upright|vertically|vertical|on its head|head[- ]down|head at the bottom|head (?:facing |pointing )?down(?:wards?)?|on end|thread(?:s|ed end)?(?: pointing| facing)? up(?:wards?)?|shank up)\\b'), ('TRAY', '\\btray\\b'), ('POCKET', f'\\b(?:hex |hexagonal )?{_POCKET_W}\\b'), ('HOLE', f'\\b{_HOLE_W}\\b'), ('OF', _OF), ('ALL', '\\b(?:both|all|the two|the three)(?: of)?(?: the)?(?: two| three)? (?P<allk>bolt|nut|washer|part|piece|fastener)s\\b|\\b(?:each|every)(?: of the)?(?: two| three)? (?P<allk1>bolt|nut|washer)s?\\b|\\beverything\\b'), ('BARE_NUM', '\\bthe #(?P<bn>\\d\\d)\\b(?! (?:bolt|nut|washer|hole|bore|pocket|hex))'), ('SUBJ', f'\\b{_NP}')]
_RX = re.compile('|'.join((f'(?P<{name}>{rx})' for name, rx in _TOKENS)))
_NEG_PRE = re.compile("\\b(?:do not|don't|dont|never|not|without|except|ignore|ignoring|leave|leaving|keep|avoid|instead of|rather than|other than|neither|nor)\\b")
_NEG_POST = re.compile('\\b(?:stays?|remains?|alone|untouched|where (?:it is|they are)|on the table|in place|as (?:it is|they are))\\b')
_SEATISH = re.compile(f'\\b(?:tray|{_HOLE_W}|{_POCKET_W})\\b')
_HARD = re.compile('[.;:]|,? (?:but|then)\\b|,')
_VOCAB = 'bolt nut washer tray hole pocket smaller larger smallest largest bigger biggest shorter longer shortest longest middle medium both the then through first standing upright remaining other insert sized'.split()
_KNOWN = set('a about above after afterwards again all alone along also an and any are as at away back be before\nbegin beside between bit bold both bottom but by can carefully close cover do does done down drop each either end\nends every face fact fit fits flat for from get go goes grab hand has have head hex hexagonal hold holds home how if\nin inside into is it its just keep large last lay lays leave left let lie lies lift like little long lower make\nmatch matches matching more most move must near next no none nor not note now of off on once one only onto opening\nor out over own part parts pick piece place put rest rests right same seat seats second set shank short side sit size\nsized sizes slide slip slot small so some stand stands start stay stays table take than that their them there these\nthey thin this those thread threaded though three thus tip to top touch two under until up use want was way well\nwere what when where which while whole will with within without you your big mid then them other others washed\nrocket socket packet lager first fist long large tray trays'.split()) - {'lager'}
_PRE = [('[’`]', "'"), ("\\bit's head\\b", 'its head'), ('\\bin to\\b', 'into'), ('\\bthru\\b', 'through'), ('\\b(left|right)[- ]most\\b', '\\1most'), ('\\b(bolt|nut|washer) (?:that is |which is )?(?:furthest|farthest) (?:to the )?(left|right)\\b', '\\2most \\1'), ("\\bthe (?:cent(?:re|er) of the fixture|fixture's cent(?:re|er))\\b", 'the fixture'), ('\\bsecond[- ](largest|smallest)\\b', 'second-\\1'), ('\\bmid sized\\b', 'mid-sized'), ('\\bm ?(\\d\\d)(?:x\\d+)?\\b', '#\\1'), ('\\b(\\d\\d)[ -]?mm\\b', '#\\1'), ('\\bthe (\\d\\d)\\b(?! ?(?:cm|s\\b|sec|deg|%))', 'the #\\1'), ('\\b(in|into|to) the try\\b', '\\1 the tray'), (', than\\b', ', then'), ('\\bthe to\\b', 'the two'), ('\\b(?:bin|box|container|basket|catch[- ]?tray|parts (?:tray|bin|box|container|basket))\\b', 'tray'), ('\\b(?:hex(?:agonal)? )?(?:socket|recess|slot|cavity|cut-?out)s?\\b', 'hex pocket'), ('\\bhexagonal\\b', 'hex'), ('\\b(?:round )?(?:hole|opening|bore|aperture|through-hole)(s?)\\b', 'hole\\1'), ('\\b(?:cap )?screw(s?)\\b', 'bolt\\1'), ('\\b(bolt|nut|washer|one) (?:that|which) is neither (?:the )?(?:largest nor (?:the )?smallest|smallest nor (?:the )?largest)\\b', 'middle \\1')]

def _one_edit(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 and len(a) > 3 or (len(d) == 2 and d[1] == d[0] + 1 and (a[d[0]] == b[d[1]]) and (a[d[1]] == b[d[0]]))
    if len(a) < 4 and len(b) < 4:
        return False
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any((l[:i] + l[i + 1:] == s for i in range(len(l))))

def _fix_word(w: str) -> str:
    if w in _KNOWN or w in _VOCAB or len(w) < 3 or (not w.isalpha()):
        return w
    for cand, suffix in ((w[:-1], 's'), (w, '')) if w.endswith('s') and len(w) > 3 else ((w, ''),):
        if cand in _VOCAB or cand in _KNOWN:
            return w
        hits = [v for v in _VOCAB if _one_edit(cand, v)]
        classes = {'S' if v in _SMALL else 'L' if v in _LARGE else v for v in hits}
        if len(classes) == 1:
            return hits[0] + suffix
    return w

def _normalise(instruction: str) -> str:
    text = (instruction or '').lower()
    for rx, rep in _PRE[:1]:
        text = re.sub(rx, rep, text)
    text = re.sub('[a-z]+', lambda m: _fix_word(m.group(0)), text)
    for rx, rep in _PRE[1:]:
        text = re.sub(rx, rep, text)
    return text

def _strip_negations(text: str) -> str:
    out = list(text)

    def blank(a: int, b: int) -> None:
        for i in range(a, b):
            if out[i] not in '.;':
                out[i] = ' '
    for m in _NEG_PRE.finditer(text):
        word = m.group(0)
        end = len(text)
        h = re.search('[.;:]|,? (?:but|then)\\b', text[m.end():])
        if h:
            end = m.end() + h.start()
        comma = text.find(',', m.end(), end)
        if comma >= 0:
            end = comma
        scope = text[m.end():end]
        if word in ('leave', 'leaving', 'keep') and _SEATISH.search(scope):
            continue
        if word == 'not' and re.match(' (?:only|just)\\b', scope):
            continue
        a = re.search('\\band\\b', scope)
        if a and _SEATISH.search(scope[a.end():]) and (word != 'without'):
            end = m.end() + a.start()
        blank(m.start(), end)
    text2 = ''.join(out)
    for m in _NEG_POST.finditer(text2):
        start = 0
        for h in re.finditer('[.;:,]|\\b(?:and|but|then)\\b', text2[:m.start()]):
            start = h.end()
        blank(start, m.end())
    return ''.join(out)

def _kit(parts: list[Part], kind: str) -> list[Part]:
    cands = [p for p in parts if p.kind == kind]
    if any((p.size is None or p.size <= 0 for p in cands)):
        raise _Unsure
    main = [p for p in cands if p.size >= _KIT_MIN[kind]]
    return main or cands
_SIZE_ORDINAL = re.compile(f'\\b(first|second|third|fourth) (bolt|nut|washer|hole|(?:hex )?pocket) (?:in (ascending|descending) (?:size order|order of size)|(?:when )?(?:sorted|ranked) (?:from )?(smallest to largest|largest to smallest))\\b')

def _ranked_names(text: str, parts: list[Part]) -> str:

    def replace(m: re.Match) -> str:
        ordinal, noun, ordering, endpoints = m.groups()
        if noun == 'hole':
            sizes = list(HOLE_SIZES)
        elif noun.endswith('pocket'):
            sizes = list(POCKET_SIZES)
        else:
            sizes = [p.size for p in parts if p.kind == noun]
            if any((s is None or s <= 0 for s in sizes)):
                raise _Unsure
        sizes.sort(reverse=ordering == 'descending' or endpoints == 'largest to smallest')
        i = ('first', 'second', 'third', 'fourth').index(ordinal)
        if i >= len(sizes) or sizes.count(sizes[i]) != 1:
            raise _Unsure
        return f'#{sizes[i]} {noun}'
    return _SIZE_ORDINAL.sub(replace, text)

def _nearest(cands: list[Part], word: str, ref: str) -> list[Part]:
    far = word.startswith(('far', 'fur'))
    if any((p.xy is None for p in cands)):
        if ref != 'tray':
            raise _Unsure
        _AMBIG.add(min(cands, key=lambda p: p.size).pid)
        return [min(cands, key=lambda p: p.size)]
    o = _TRAY_NOW[0] if ref == 'tray' else (0.0, 0.0)
    ranked = sorted(cands, key=lambda p: ((p.xy[0] - o[0]) ** 2 + (p.xy[1] - o[1]) ** 2) ** 0.5, reverse=far)
    d = [((p.xy[0] - o[0]) ** 2 + (p.xy[1] - o[1]) ** 2) ** 0.5 for p in ranked[:2]]
    if abs(d[0] - d[1]) < NEAR_MARGIN:
        raise _Unsure
    return [ranked[0]]

def _spatial_pick(parts: list[Part], kind: str, side: str | None, far: bool, fixture_xy, size: int | None) -> list[Part]:
    peers = [p for p in parts if p.kind == kind and (size is None or p.size == size)]
    if len(peers) < 2 or any((p.xy is None or len(p.xy) != 2 or (not all(map(math.isfinite, p.xy))) for p in peers)):
        raise _Unsure
    if side:
        ranks = [(p.xy[1], p) for p in peers]
        descending = side == 'leftmost'
    else:
        if fixture_xy is None or len(fixture_xy) < 2 or (not all(map(math.isfinite, fixture_xy[:2]))):
            raise _Unsure
        ranks = [(math.dist(p.xy, fixture_xy[:2]), p) for p in peers]
        descending = far
    ranks.sort(key=lambda pair: pair[0], reverse=descending)
    best, part = ranks[0]
    if abs(best - ranks[1][0]) <= NEAR_MARGIN or part.size < _KIT_MIN[kind]:
        raise _Unsure
    return [part]

def _pick(parts: list[Part], kind: str, quals: list[str], near: tuple | None=None, seen: set | None=None, fixture_xy=None) -> list[Part]:
    cands = _kit(parts, kind)
    if not cands:
        return []
    num = next((int(q[1:]) for q in quals if q.startswith('#')), None)
    sides = [q for q in quals if q in ('leftmost', 'rightmost')]
    fixture_distance = near and near[1] == 'fixture'
    if sides or fixture_distance:
        if len(sides) > 1 or (sides and near) or any((q not in ('leftmost', 'rightmost', 'hex') and (not q.startswith('#')) for q in quals)):
            raise _Unsure
        return _spatial_pick(parts, kind, sides[0] if sides else None, bool(near and near[0].startswith(('far', 'fur'))), fixture_xy, num)
    if num is not None:
        hit = [p for p in parts if p.kind == kind and (p.size == num or (kind == 'washer' and bolt_size_of_washer(p.size) == num))]
        if len(hit) != 1:
            raise _Unsure
        return hit
    if 'other' in quals or 'remaining' in quals:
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
        if len(ranked) == 1 and qual.endswith('er'):
            sizes = [p.size for p in parts if p.kind == kind]
            if qual in _SMALL and pick.size >= max(sizes) or (qual in _LARGE and pick.size <= min(sizes)):
                raise _Unsure
        if sum((p.size == pick.size for p in ranked)) > 1:
            raise _Unsure
        if len(ranked) > 2 and qual not in _SUPER:
            _AMBIG.add(pick.pid)
        return [pick]
    if near and len(cands) > 1:
        return _nearest(cands, *near)
    if len(cands) == 1:
        return cands
    _AMBIG.add(min(cands, key=lambda p: p.size).pid)
    return [min(cands, key=lambda p: p.size)]
_WASHER_SUPPORTS = {12: (), 16: (16,), 20: (16,), 33: (24, 30)}
UNRESOLVED_ON = '?'
_BOLT_KIT = {16: 'bolt_m16x50', 24: 'bolt_m24x70', 30: 'bolt_m30x100'}

def support_guess(washer_size: int) -> str:
    sizes = _WASHER_SUPPORTS.get(washer_size, ())
    return _BOLT_KIT.get(sizes[0], '') if len(sizes) == 1 else ''

def _washer_support(parts: list[Part], targets: list[Part], quals: list[str], seen: set) -> Part | None:
    bolts = _kit(parts, 'bolt')
    if not bolts:
        return None
    size = next((int(q[1:]) for q in quals if q.startswith('#')), None)
    if size is not None:
        bolts = [b for b in bolts if b.size == size]
    elif quals:
        bolts = _pick(parts, 'bolt', quals, seen=seen)
    for washer in targets:
        if washer.kind == 'washer' and washer.size in _WASHER_SUPPORTS:
            bolts = [b for b in bolts if b.size in _WASHER_SUPPORTS[washer.size]]
    if len(bolts) > 1:
        bolts = [b for b in bolts if b.state in ('standing', 'head_down')]
    if len(bolts) != 1:
        raise _Unsure
    return bolts[0]
_AMBIG: set[str] = set()

def goals_from_text(instruction: str, parts: list[Part], tray_xy: tuple | None=None, fixture_xy: tuple | None=None) -> list[Goal]:
    _AMBIG.clear()
    _TRAY_NOW[0] = tuple(tray_xy[:2]) if tray_xy is not None else TRAY_XY
    try:
        return _parse(instruction, list(parts or []), fixture_xy)
    except _Unsure:
        return []

def _parse(instruction: str, parts: list[Part], fixture_xy=None) -> list[Goal]:
    text = _ranked_names(_strip_negations(_normalise(instruction)), parts)
    if re.search('\\b(?:leftmost|rightmost)\\b', text) and re.search("\\b(?:camera|image|viewer|operator|photograph|screen|my|your)\\b|\\b(?:viewed|seen) from the fixture|\\bfrom the fixture's (?:view|perspective)", text):
        raise _Unsure
    if re.search("\\b(?:nearest|closest|nearer|closer|farthest|furthest|farther|further) (?:to |from )?the fixture(?:'s| (?:edge|corner|side|hole|bore|wall))", text):
        raise _Unsure
    if re.search('\\b(?:remove|unscrew|swap|out of)\\b', text):
        raise _Unsure
    by_id = {p.pid: p for p in parts}
    pending: list[Part] = []
    last: list[Part] = []
    pose: dict[str, str] = {}
    goals: dict[str, Goal] = {}
    order: list[str] = []
    where: dict[str, int] = {}
    seen: set[str] = set()
    explicit: set[str] = set()
    refs: dict[str, Part] = {}
    state = {'kind': None, 'action': None, 'open': None, 'stand': False, 'seat': None}

    def assign(targets: list[Part], seat_for, named: bool=False) -> bool:
        done = False
        for p in targets:
            g = seat_for(p)
            if g is None:
                continue
            if g.seat.startswith('bore') and p.kind == 'bolt' and (not g.on):
                w = next((q for q in goals.values() if by_id[q.part].kind == 'washer' and q.seat == g.seat), None)
                if w:
                    g = Goal(p.pid, g.seat, '', w.part)
            if p.pid not in goals:
                order.append(p.pid)
            goals[p.pid] = g
            state['seat'] = g.seat or state['seat']
            if named:
                explicit.add(p.pid)
            done = True
        return done

    def subject(picked: list[Part], pos: int) -> None:
        nonlocal pending, last
        if not picked:
            raise _Unsure
        for p in picked:
            refs[p.kind] = p
            where[p.pid] = pos
            seen.add(p.pid)
            if state['stand'] and p.kind == 'bolt':
                pose[p.pid] = 'standing'
        if any((p.kind == 'bolt' for p in picked)):
            state['stand'] = False
        if state['open'] and (not pending):
            fn, named = state['open']
            if assign(picked, fn, named):
                state['open'], state['action'], last = (None, (fn, named), list(picked))
                return
        pending += [p for p in picked if p not in pending]
        last = picked

    def seat_fn(p: Part, kind: str) -> Goal | None:
        if kind == 'pocket':
            return Goal(p.pid, _pocket(p.size)) if p.kind == 'nut' else None
        if p.kind == 'bolt':
            return Goal(p.pid, _hole(p.size))
        return Goal(p.pid, _hole(bolt_size_of_washer(p.size))) if p.kind == 'washer' else None

    def fixed_seat(seat: str):

        def fn(p: Part) -> Goal | None:
            if seat.startswith('hex'):
                if p.kind != 'nut':
                    return None
                if p.size not in (12, 16, 20, *POCKET_SIZES) or p.size > int(seat.removeprefix('hex_m')):
                    raise _Unsure
                return Goal(p.pid, seat)
            if p.kind == 'nut':
                return None
            if p.kind == 'bolt' and seat != f'bore_m{p.size}' and ((p.size, seat) != (24, 'bore_m30')):
                raise _Unsure
            return Goal(p.pid, seat)
        return fn

    def inherit() -> None:
        nonlocal pending, last
        if pending and state['action']:
            fn, named = state['action']
            for p in pending:
                if not assign([p], fn, named):
                    raise _Unsure
            last, pending = (list(pending), [])
    for m in _RX.finditer(text):
        kind = m.lastgroup if m.lastgroup in dict(_TOKENS) else next((n for n, _ in _TOKENS if m.group(n) is not None))
        pos = m.start()
        if kind == 'BREAK':
            if not re.match('\\s*(?:put|set|place|drop|carry|move) (?:it|them)\\b', text[m.end():]):
                inherit()
            state['open'], state['stand'] = (None, False)
            continue
        if kind in ('OF', 'SUBJ', 'BARE_NUM', 'ALL'):
            tok = m.group(0)
            words = tok.replace("'", ' ').split()
            if kind == 'ALL':
                noun = m.group('allk') or m.group('allk1') or 'part'
                if noun in ('part', 'piece', 'fastener'):
                    alls = [p for p in parts if p.size >= _KIT_MIN[p.kind]]
                    want = 3 if 'three' in words else 2 if 'both' in words or 'two' in words else len(alls)
                    if len(alls) != want:
                        raise _Unsure
                else:
                    alls = _kit(parts, noun)
                    state['kind'] = noun
                    if len(alls) > 2:
                        _AMBIG.update((p.pid for p in alls))
                subject(alls, pos)
                continue
            if kind == 'BARE_NUM':
                num = int(m.group('bn'))
                hit = [p for k in ('bolt', 'nut', 'washer') for p in _kit(parts, k) if p.size == num]
                if len(hit) > 1:
                    nxt = re.search(f'\\b(?:(?P<h>{_HOLE_W})|(?P<p>{_POCKET_W}))\\b', text[m.end():])
                    want = None if not nxt else 'bolt' if nxt.group('h') else 'nut'
                    hit = [p for p in hit if p.kind == want]
                if len(hit) != 1:
                    raise _Unsure
                state['kind'] = hit[0].kind
                subject(hit, pos)
                continue
            nm = re.search('\\b(bolt|nut|washer|part|piece|fastener|one)(s?)\\b(?!.*\\b(?:bolt|nut|washer|part|piece|fastener|one)s?\\b)', tok if kind == 'OF' else re.sub(' (?:that|which|lying|sitting|nearer|nearest|closer|closest|far|fur).*', '', tok))
            noun, plural = (nm.group(1), bool(nm.group(2)))
            quals = [w for w in words[:words.index(nm.group(0))] if w not in ('the', 'that', 'this', 'a', 'each', 'every', 'of', 'one')]
            if kind == 'OF':
                quals = [words[1]]
            if noun in ('part', 'piece', 'fastener'):
                if plural or quals:
                    raise _Unsure
                continue
            if noun == 'one':
                if not quals or state['kind'] is None:
                    continue
                noun = state['kind']
            if re.search('\\b(?:next to|beside|alongside|behind|in front of|touching|past) $', text[:pos + 0] + ' ') or re.search('\\b(?:next to|beside|alongside|behind|in front of|touching|past) $', text[:pos]):
                continue
            state['kind'] = noun
            if words[0] in ('that', 'this') and (not quals) and refs.get(noun):
                subject([refs[noun]], pos)
                continue
            if words[0] == 'the' and (not quals) and refs.get(noun) and (len(_kit(parts, noun)) > 1) and (tok.strip() == f'the {noun}'):
                subject([refs[noun]], pos)
                continue
            near = None
            nr = re.search('(nearer|nearest|closer|closest|farther|further|farthest|furthest)(?: to| from)? the (tray|robot|arm|fixture)$', tok)
            if nr:
                near = (nr.group(1), nr.group(2))
            if plural and (not quals) and (kind == 'SUBJ'):
                picked = _kit(parts, noun)
                if len(picked) > 2:
                    _AMBIG.update((p.pid for p in picked))
            else:
                picked = _pick(parts, noun, quals, near, seen, fixture_xy)
            subject(picked, pos)
            continue
        targets = pending or last
        if kind == 'STAND':
            state['stand'] = True
            continue
        if kind == 'STANDING':
            for p in targets:
                if p.kind != 'bolt':
                    continue
                pose[p.pid] = 'standing'
                if p.pid in goals and goals[p.pid].seat == 'tray':
                    goals[p.pid] = Goal(p.pid, 'tray', 'standing', goals[p.pid].on)
            continue
        fn, named = (None, False)
        if kind == 'SIZED_HOLE':
            qual = m.group('bolt_qual')
            bolts = _kit(parts, 'bolt')
            if qual and (not qual.startswith('#')) and (len(bolts) < 2):
                raise _Unsure
            owners = _pick(parts, 'bolt', [qual] if qual else [])
            if not owners or owners[0].pid in _AMBIG:
                raise _Unsure
            size = owners[0].size
            if size not in HOLE_SIZES or sum((b.size == size for b in bolts)) != 1:
                raise _Unsure
            fn, named = (fixed_seat(_hole(size)), True)
        elif kind in ('SEAT_RANK', 'SEAT_SIZE'):
            hole = bool(re.search(_HOLE_W, m.group(0)))
            sizes = HOLE_SIZES if hole else POCKET_SIZES
            if kind == 'SEAT_SIZE':
                size = int(m.group('ss'))
                if size not in sizes:
                    raise _Unsure
            else:
                q = m.group('sr')
                if q.startswith('second'):
                    raise _Unsure
                size = sizes[0] if q in _SMALL else sizes[-1] if q in _LARGE else sizes[len(sizes) // 2]
            fn, named = (fixed_seat(f"{('bore' if hole else 'hex')}_m{size}"), True)
        elif kind == 'SAME_SEAT':
            if not state['seat'] or state['seat'] == 'tray':
                raise _Unsure
            fn, named = (fixed_seat(state['seat']), True)
        elif kind == 'TRAY':
            fn = lambda p: Goal(p.pid, 'tray', pose.get(p.pid, '') if p.kind == 'bolt' else '')
        elif kind == 'POCKET':
            fn = lambda p: seat_fn(p, 'pocket')
        elif kind == 'HOLE':
            fn = lambda p: seat_fn(p, 'hole')
        elif kind == 'SEAT_OF':
            np_ = (m.group('so1') or m.group('so2')).split()
            noun = np_[-1]
            quals = [w for w in np_[:-1] if w != 'the']
            hole = bool(re.search(_HOLE_W, m.group(0)))
            if (noun == 'bolt') != hole:
                raise _Unsure
            num = next((int(q[1:]) for q in quals if q.startswith('#')), None)
            if num is not None:
                if num not in (HOLE_SIZES if hole else POCKET_SIZES):
                    raise _Unsure
                fn, named = (fixed_seat(f"{('bore' if hole else 'hex')}_m{num}"), True)
            else:
                was = set(_AMBIG)
                owner = _pick(parts, noun, quals, None, seen)
                if not owner:
                    raise _Unsure
                o = owner[0]
                if noun == 'bolt' and (not quals) and (len(_kit(parts, 'bolt')) > 1):
                    o = max(_kit(parts, 'bolt'), key=lambda p: p.size)
                    _AMBIG.intersection_update(was)
                else:
                    named = True
                refs[o.kind] = o
                seat = _hole(o.size) if hole else _pocket(o.size)
                fn = lambda p, seat=seat, o=o: Goal(p.pid, seat) if p.kind == 'washer' and hole or p is o else None
                if pending and quals:
                    if o.pid in _AMBIG:
                        raise _Unsure
                    fn = fixed_seat(seat)
                if ' for ' in m.group(0) and (not pending) and (not any((fn(p) for p in targets))):
                    targets = [o]
                    where[o.pid] = pos
                    seen.add(o.pid)
        elif kind == 'THROUGH':
            washers = _kit(parts, 'washer')
            if not washers:
                continue
            w = washers[0]
            fn = lambda p: Goal(p.pid, _hole(p.size), '', w.pid) if p.kind == 'bolt' else None
        elif kind == 'ON':
            if not any((p.kind == 'washer' for p in targets)):
                if m.group('on'):
                    quals = [w for w in m.group('on').split()[1:-1]]
                    state['kind'] = 'bolt'
                    subject(_pick(parts, 'bolt', quals, None, seen), pos)
                continue
            quals = [q for q in (m.group('on') or 'the bolt').split()[1:-1] if q not in ('standing', 'upright', 'vertical')]
            b = _washer_support(parts, targets, quals, seen)
            if b is None:
                fn = lambda p: Goal(p.pid, '', '', UNRESOLVED_ON) if p.kind == 'washer' else None
            else:
                refs['bolt'] = b
                fn = lambda p: Goal(p.pid, '', '', b.pid) if p.kind == 'washer' else None
        if not assign(targets, fn, named):
            if not pending:
                state['open'] = (fn, named)
            continue
        state['action'], state['open'] = ((fn, named), None)
        if targets is pending:
            last = list(pending)
            pending = []
    inherit()
    for g in list(goals.values()):
        if g.on and g.seat and (g.on in goals):
            w = goals[g.on]
            if w.seat != g.seat and g.part not in _AMBIG:
                if g.on in explicit:
                    raise _Unsure
                goals[g.on] = Goal(w.part, g.seat, w.pose, w.on)
    order = _reorder(text, order, where, by_id, parts, state['kind'])
    return [Goal(g.part, g.seat, g.pose, g.on, g.part in _AMBIG) for g in (goals[pid] for pid in order)]

def _reorder(text: str, order: list[str], where: dict, by_id: dict, parts: list[Part], kind: str | None) -> list[str]:
    order = list(order)
    bounds = [0] + [m.end() for m in re.finditer('[.;]', text)] + [len(text) + 1]

    def sentence(pos: int) -> tuple[int, int]:
        i = max((k for k, b in enumerate(bounds) if b <= pos))
        return (bounds[i], bounds[min(i + 1, len(bounds) - 1)])

    def move_before(span: tuple[int, int], rest: tuple[int, int]) -> None:
        moved = [p for p in order if span[0] <= where.get(p, -1) < span[1]]
        anchor = next((p for p in order if rest[0] <= where.get(p, -1) < rest[1] and p not in moved), None)
        if moved and anchor:
            for p in moved:
                order.remove(p)
            i = order.index(anchor)
            order[i:i] = moved
    for m in re.finditer('\\b(?:only )?after\\b(?! that| which|wards)|\\bbut first\\b|\\bonce\\b|\\bas soon as\\b|\\bwhen\\b', text):
        s, e = sentence(m.start())
        if text[s:m.start()].strip(' ,'):
            move_before((m.start(), e), (s, m.start()))
    for m in re.finditer('\\bbefore\\b', text):
        s, e = sentence(m.start())
        if not text[s:m.start()].strip(' ,'):
            comma = text.find(',', m.end(), e)
            if comma >= 0:
                move_before((comma, e), (s, comma))
    marks = [(m.group(1), m.group(2), 'first') for m in re.finditer(f'\\b(?:starting|beginning|start|begin) with (?:the )?(?:({_SIZEW}) )?(bolt|nut|washer|one)\\b', text)]
    marks += [(m.group(1), m.group(2), m.group(3)) for m in re.finditer(f'\\b(?:({_SIZEW}) )?(?:(bolt|nut|washer|one) )?(first|last)\\b', text) if m.group(1) or m.group(2)]
    for q, n, fl in marks:
        noun = n if n not in (None, 'one') else kind
        cands = [by_id[p] for p in order if by_id[p].kind == noun]
        if q and len(cands) > 1 and (q not in _MIDDLE):
            ranked = sorted(cands, key=lambda p: p.size)
            cands = [ranked[0] if q in _SMALL else ranked[-1]]
        if len(cands) != 1:
            continue
        order.remove(cands[0].pid)
        order.insert(len(order) if fl == 'last' else 0, cands[0].pid)
    m = re.search(f'\\b(?:from )?(?:the )?({_SIZEW}) to (?:the )?({_SIZEW})\\b', text)
    if m and (m.group(1) in _SMALL) != (m.group(2) in _SMALL):
        order.sort(key=lambda p: by_id[p].size, reverse=m.group(1) in _LARGE)
    return order

def is_ordered(instruction: str) -> bool:
    return bool(re.search('\\bthen\\b|\\bfirst\\b|\\bafter\\b', (instruction or '').lower()))

def _kit_part(i: int, kit_id: str, pos=None, state='') -> Part | None:
    m = re.match('(bolt|nut|washer)_m(\\d+)', kit_id or '')
    if not m:
        return None
    xy = (float(pos[0]), float(pos[1])) if pos is not None and len(pos) >= 2 else None
    return Part(f'{i}', m.group(1), int(m.group(2)), xy, state)

def targets_from_text(instruction: str, parts) -> list[dict]:
    plist, kit_of = ([], {})
    for i, p in enumerate(parts or []):
        kp = _kit_part(i, getattr(p, 'kit_id', None) or (p.get('kit_id') if isinstance(p, dict) else None), getattr(p, 'pos', None) if not isinstance(p, dict) else p.get('pos'), getattr(p, 'state', '') if not isinstance(p, dict) else p.get('state', ''))
        if kp is not None:
            plist.append(kp)
            kit_of[kp.pid] = p.kit_id if not isinstance(p, dict) else p['kit_id']
    out = []
    for g in goals_from_text(instruction, plist):
        t = {'kit_id': kit_of[g.part], 'seat': g.seat, 'on': kit_of.get(g.on, ''), 'pose': g.pose, 'conf': 1.0, 'src': 'text', 'ambiguous': g.ambiguous}
        if g.on == UNRESOLVED_ON:
            size = next((p.size for p in plist if p.pid == g.part), 0)
            t.update(on=support_guess(size), on_kind='bolt', on_unresolved=True)
        out.append(t)
    return out

def merge_targets(image_targets: list[dict], text_targets: list[dict]) -> list[dict]:
    if not text_targets:
        return list(image_targets or [])
    out = []
    kind = lambda k: (k or '').split('_')[0]
    for t in text_targets:
        img = next((i for i in image_targets or [] if i.get('kit_id') == t['kit_id'] and i.get('seat') == t['seat']), None)
        m = dict(t)
        if t.get('ambiguous'):
            stype = lambda seat: (seat or '').split('_')[0]
            used = {(o['kit_id'], o['seat']) for o in out}
            pool = [i for i in image_targets or [] if kind(i.get('kit_id')) == kind(t['kit_id']) and (i.get('kit_id'), i.get('seat')) not in used]
            same = next((i for i in pool if i.get('seat') == t['seat']), None) or next((i for i in pool if t['seat'][:4] in ('bore', 'hex_') and stype(i.get('seat')) == stype(t['seat'])), None)
            if same:
                m['kit_id'], m['seat'], img = (same['kit_id'], same['seat'], same)
            elif image_targets:
                continue
        if img:
            m['pose'] = m['pose'] or img.get('pose', '')
            m['on'] = m['on'] or img.get('on', '')
        out.append(m)
    return out
