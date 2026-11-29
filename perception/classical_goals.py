"""Goal reading for the classical detector (coord task 16): which part ends where, from the goal views.

The goal images show the finished scene from the same cameras: the goal wrist camera at GOAL_Q (= HOME_Q, exact
by FK) and the side cameras (same as the start, calibrated on the fixture by perception.classical). Output: the
targets list of SceneEstimate, in execution order:

    [{"kit_id", "seat", "on", "pose", "conf", "order"}]

- seat: a bore / hex pocket name, "tray", or "" (a washer put ON a bolt on the table).
- on: the kit class the part goes on ("washer_m33" for a bolt through a washer, a bolt class for a washer on a
  bolt), else "".
- pose: "standing" for a bolt standing on its head in the tray, else "".
- order: 0, 1, ...: the instruction's order when it states one ("then", "first", "before", "after"), else a
  fixed default (washers under bolts first, then bores, pockets, tray, on-bolt).

Every occupied bore and pocket is a target (several of a kind allowed). A bore holds its own size's bolt
(the fixture's seat spec), a washer laid over it (a grey ring around the mouth, wider than any bolt head), or
both (the bolt through the washer).
"""

from __future__ import annotations

import math
import re

import numpy as np

from .geometry import Camera

BORE_R = {"bore_m16": 0.010, "bore_m24": 0.014, "bore_m30": 0.0175}
HEX_AF = {"hex_m24": 0.041, "hex_m30": 0.051, "hex_m36": 0.060}
SEAT_CLASS = {"bore_m16": "bolt_m16x50", "bore_m24": "bolt_m24x70", "bore_m30": "bolt_m30x100",
              "hex_m24": "nut_m24", "hex_m30": "nut_m30", "hex_m36": "nut_m36"}
WASHER_RING = (0.0245, 0.0290)  # between the largest bolt head's corners (26.5 mm) and washer_m33's rim (30 mm)


def grey_mask(rgb: np.ndarray) -> np.ndarray:
    """Part pixels on the fixture: unsaturated and lit (cyan is saturated, bores and shadows are dark)."""
    import cv2

    from .classical import _u8

    hsv = cv2.cvtColor(_u8(rgb), cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] < 80) & (hsv[..., 2] > 80)


def _poly_mask(cam: Camera, pts3: np.ndarray, shape) -> tuple[np.ndarray, float]:
    """Filled polygon of projected 3D points; also the fraction of the polygon's points inside the image."""
    import cv2

    uv, ok = cam.project(pts3)
    m = np.zeros(shape, np.uint8)
    if np.all(np.isfinite(uv)):
        cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
    return m.astype(bool), float(np.mean(ok))


def disc(cam: Camera, c: np.ndarray, r: float, shape, n: int = 32) -> tuple[np.ndarray, float]:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return _poly_mask(cam, np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, c[2])], 1), shape)


def ring(cam: Camera, c: np.ndarray, r0: float, r1: float, shape) -> tuple[np.ndarray, float]:
    outer, f = disc(cam, c, r1, shape)
    inner, _ = disc(cam, c, r0, shape)
    return outer & ~inner, f


def seat_measures(goal_images: dict[str, np.ndarray], cams: dict[str, Camera], seats: dict[str, np.ndarray],
                  exclude: dict[str, np.ndarray]) -> dict[str, dict[str, dict]]:
    """Per seat, per view: grey fraction on the mouth centre ("centre") and, for bores, on the washer ring
    ("ring"), each with the visible fraction of its area ("vis"). seats: name -> seat point (world)."""
    out: dict[str, dict[str, dict]] = {}
    for v, rgb in goal_images.items():
        cam = cams.get(v)
        if cam is None:
            continue
        g = grey_mask(rgb)
        ex = exclude.get(v)
        for seat, p in seats.items():
            if seat in BORE_R:
                centre, fin = disc(cam, np.r_[p[:2], p[2] + 0.010], 0.6 * BORE_R[seat], g.shape)
                rng, fin2 = ring(cam, np.r_[p[:2], p[2] + 0.001], *WASHER_RING, g.shape)
                midm, fin3 = ring(cam, np.r_[p[:2], p[2] + 0.001], BORE_R[seat] + 0.003, 0.0175, g.shape)
            elif seat in HEX_AF:
                centre, fin = disc(cam, np.r_[p[:2], p[2] + 0.006], 0.3 * HEX_AF[seat], g.shape)
                rng, fin2 = None, 0.0
                midm, fin3 = None, 0.0
            else:
                continue
            m = {}
            for name, mask, f in (("centre", centre, fin), ("ring", rng, fin2), ("mid", midm, fin3)):
                if mask is None or not mask.any():
                    continue
                visible = mask & ~ex if ex is not None else mask
                m[name] = (float(g[visible].mean()) if visible.any() else float("nan"),
                           f * float(visible.sum()) / float(mask.sum()))
            out.setdefault(seat, {})[v] = m
    return out


def _combine(per_view: dict[str, dict], key: str, min_vis: float = 0.5) -> float:
    vals = [m[key][0] for m in per_view.values() if key in m and m[key][1] >= min_vis and np.isfinite(m[key][0])]
    return float(np.mean(vals)) if vals else float("nan")


ORDER_WORDS = re.compile(r"\b(then|first|before|after|followed by|next|finally)\b", re.I)
NOUNS = (("washer", "washer"), ("nut", "nut"), ("bolt", "bolt"), ("tray", "tray"))


def instruction_order(instruction: str) -> list[str] | None:
    """Part kinds (bolt / nut / washer) in the order the instruction asks for, if it states an order."""
    if not instruction or not ORDER_WORDS.search(instruction):
        return None
    text = instruction.lower()
    mentions = []
    for word, kind in NOUNS[:3]:
        for m in re.finditer(rf"\b{word}s?\b", text):
            mentions.append((m.start(), kind))
    mentions.sort()
    seq = []
    for _, k in mentions:
        if k not in seq:
            seq.append(k)
    # "A after B" (not sentence-initial "After ..."): B goes first
    m = re.search(r"(?<!^)\bafter\b", text)
    if m and m.start() > 0 and len(seq) >= 2:
        before = [k for p, k in mentions if p < m.start()]
        after = [k for p, k in mentions if p > m.start()]
        if before and after and before[0] != after[0]:
            seq = [after[0]] + [k for k in seq if k != after[0]]
    return seq or None


def default_rank(t: dict) -> tuple:
    seat = t.get("seat") or ""
    kind = t["kit_id"].split("_")[0]
    if seat in BORE_R and kind == "washer":
        return (0, seat)  # a washer over a hole goes before the bolt through it
    if seat in BORE_R:
        return (1, seat)
    if seat in HEX_AF:
        return (2, seat)
    if seat == "tray":
        return (3, t["kit_id"])
    return (4, t["kit_id"])


def text_sequence(targets: list[dict], instruction: str) -> list[int] | None:
    """Indices of `targets` in the order the instruction names their parts, from the team's instruction parser
    (perception/goals_text.py: sizes, "the smaller bolt", "first ... then", "before", "after"). None if it
    doesn't parse or names none of them."""
    try:
        from .goals_text import Part, goals_from_text

        parts = []
        for i, t in enumerate(targets):
            m = re.match(r"(bolt|nut|washer)_m(\d+)", t["kit_id"])
            if m:
                parts.append(Part(str(i), m.group(1), int(m.group(2)), None))
            b = re.match(r"(bolt)_m(\d+)", t.get("on") or "")
            if b and not any(p.kind == "bolt" and p.size == int(b.group(2)) for p in parts):
                parts.append(Part(f"base{i}", "bolt", int(b.group(2)), None))  # the bolt a washer goes on
        seq = []
        for g in goals_from_text(instruction, parts):
            if g.part.isdigit() and int(g.part) not in seq:
                seq.append(int(g.part))
        return seq or None
    except Exception:  # noqa: BLE001 - the order is a nicety, never a reason to lose the targets
        return None


def order_targets(targets: list[dict], instruction: str = "") -> list[dict]:
    """Deterministic order: the order the instruction names the parts when it states an order (the text parser's
    reading; else its order of part kinds), a fixed default otherwise."""
    out = sorted(targets, key=default_rank)
    seq = instruction_order(instruction)
    named = text_sequence(out, instruction) if seq else None
    if named:
        rank_of = {i: r for r, i in enumerate(named)}
        idx = sorted(range(len(out)), key=lambda i: (rank_of.get(i, len(named)), i))
        out = [out[i] for i in idx]
        # a washer over a hole still goes before the bolt through it
        for t in list(out):
            if t["kit_id"].startswith("bolt") and t.get("on", "").startswith("washer"):
                w = next((o for o in out if o.get("over") and o["seat"] == t["seat"]), None)
                if w is not None and out.index(w) > out.index(t):
                    out.remove(w)
                    out.insert(out.index(t), w)
    elif seq:
        def rank(t):
            kind = t["kit_id"].split("_")[0]
            r = seq.index(kind) if kind in seq else len(seq)
            if kind == "bolt" and t.get("on", "").startswith("washer"):
                r = max(r, seq.index("washer") + 0.5 if "washer" in seq else r)
            return r
        out = sorted(out, key=rank)  # sorted() is stable: default order within a kind
    for i, t in enumerate(out):
        t["order"] = i
    return out


# What physically fits a seat (engine fixture spec + kit manifest, metres): a bolt goes into any bore at least
# as wide as its shank, a nut (or a bolt's head, or a washer) into any pocket at least as wide across flats.
BORE_DIA = {"bore_m16": 0.020, "bore_m24": 0.028, "bore_m30": 0.035}
BOLT_SHANK = {"bolt_m16x50": 0.016, "bolt_m24x70": 0.024, "bolt_m30x100": 0.030}
BOLT_HEAD_AF = {"bolt_m16x50": 0.024, "bolt_m24x70": 0.036, "bolt_m30x100": 0.046}
NUT_AF = {"nut_m12": 0.018, "nut_m16": 0.024, "nut_m20": 0.030, "nut_m24": 0.036, "nut_m30": 0.046, "nut_m36": 0.055}
WASHER_OD = {"washer_m12": 0.024, "washer_m16": 0.030, "washer_m20": 0.037, "washer_m33": 0.060}
import os as _os

# log-likelihood head start of a seat's own size ("its hole", "its pocket": 46 of 48 seat goals of the random
# task set v1), and handicap of an unusual kind in a pocket (a bolt head-down or a washer instead of a nut)
SEAT_PRIOR = float(_os.environ.get("RC_SEAT_PRIOR", "8.0"))
ODD_KIND_PENALTY = float(_os.environ.get("RC_ODD_KIND", "8.0"))


def seat_fits(seat: str, over: bool = False) -> list[str]:
    """Kit classes that can end in this seat: IN it (a bolt in a bore at least as wide as its shank, a nut in a
    pocket at least as wide across flats), or lying OVER a bore's mouth (over=True: washers and nuts). The engine
    has no other goal into a pocket (engine/rc_engine/tasks/tabletop.py: a bolt head or a washer in a pocket is
    never a goal), so a pocket never takes a bolt or a washer: a moved bolt read into a filled pocket sent the
    text's "bolt to the tray" into that pocket (sources._keep_image_seats)."""
    if seat in BORE_DIA:
        if over:
            return list(WASHER_OD) + list(NUT_AF)
        return [c for c, d in BOLT_SHANK.items() if d <= BORE_DIA[seat] + 1e-6]
    af = HEX_AF[seat]
    return [c for c, x in NUT_AF.items() if x < af]


def read_seats(measures: dict[str, dict[str, dict]], seats: dict[str, np.ndarray]) -> list[dict]:
    """Every occupied bore / pocket -> targets, with the classes that can be there ("allowed": whatever
    physically fits; which one it is comes from the start part that moved there) and the seat's own size as
    the default kit_id. Thresholds from new-engine goal renders: a bolt head or nut on the mouth centre ~1.0
    (empty 0); a part lying over a bore (washer, nut) leaves the centre dark and covers the ring around it
    (washer M33: 0.8-0.99; a bolt head reaches 0.36 at most)."""
    out = []
    for seat, pv in measures.items():
        centre, rng, mid = _combine(pv, "centre"), _combine(pv, "ring"), _combine(pv, "mid")
        if seat in HEX_AF:
            if centre > 0.2:
                out.append({"kit_id": SEAT_CLASS[seat], "seat": seat, "on": "", "pose": "", "allowed": seat_fits(seat),
                            "conf": min(1.0, 0.5 + centre), "point": seats[seat]})
            continue
        bolt = np.isfinite(centre) and centre > 0.6
        over = (np.isfinite(rng) and rng > 0.6) or (not bolt and np.isfinite(mid) and mid > 0.5)
        if over:
            big = np.isfinite(rng) and rng > 0.6
            out.append({"kit_id": "washer_m33" if big else "washer_m20", "seat": seat, "on": "", "pose": "",
                        "allowed": seat_fits(seat, over=True), "over": True,
                        "conf": min(1.0, 0.5 + (rng if big else mid)), "point": seats[seat]})
        if bolt:
            out.append({"kit_id": SEAT_CLASS[seat], "seat": seat, "on": "under" if over else "", "pose": "",
                        "allowed": seat_fits(seat), "conf": min(1.0, 0.5 + centre), "point": seats[seat]})
    return out


STANDING_WORDS = re.compile(r"\b(stand|standing|upright|head[- ]down|on its head)\b", re.I)
SEAT_WORDS = re.compile(r"\b(hole|holes|pocket|pockets|tray|fixture|bore)\b", re.I)


def instruction_pose(instruction: str) -> str:
    return "standing" if instruction and STANDING_WORDS.search(instruction) else ""


def washer_on_bolt_asked(instruction: str) -> bool:
    """'Put the washer on the bolt', 'Slide the washer onto the bolt', no hole / pocket / tray named."""
    if not instruction:
        return False
    t = instruction.lower()
    return ("washer" in t and "bolt" in t and not SEAT_WORDS.search(t)
            and re.search(r"\b(on|onto|over)\b", t) is not None)


def seat_block_mask(cam: Camera, targets: list[dict], shape, r: float = 0.035, top: float = 0.14) -> np.ndarray:
    """Image area of the parts sitting in the fixture's seats (a cylinder over each occupied seat), so their
    heads and nuts aren't read as tray parts in the oblique side views."""
    import cv2

    m = np.zeros(shape, np.uint8)
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for t in targets:
        if t.get("seat") in BORE_R or t.get("seat") in HEX_AF:
            p = np.asarray(t["point"], float)
            pts = np.concatenate([np.stack([p[0] + r * np.cos(a), p[1] + r * np.sin(a), np.full(16, z)], 1)
                                  for z in (p[2] - 0.01, top)])
            uv, _ = cam.project(pts)
            if np.all(np.isfinite(uv)):
                cv2.fillPoly(m, [cv2.convexHull(np.round(uv).astype(np.int32))], 1)
    return m.astype(bool)


def tray_items(rgb: np.ndarray, cam: Camera, fx: dict, view: str, exclude: np.ndarray | None = None) -> list[dict]:
    """Part blobs inside the tray in one goal view: grey, not cyan, within the tray's volume (floor to 6 cm,
    taller standing parts stay connected). Each with features, class log-likelihoods (that view's model),
    table position (ray at 1.5 cm) and image centroid."""
    import cv2

    from .classical import (TRAY_LOCAL, _to_world, _u8, blob_features, blobs, class_loglik, cyan_mask,
                            tray_candidates)
    from .geometry import ray_plane

    hsv = cv2.cvtColor(_u8(rgb), cv2.COLOR_RGB2HSV)
    (xa, xb), (ya, yb) = TRAY_LOCAL
    corners = np.array([[x, y, z] for x in (xa, xb) for y in (ya, yb) for z in (0.004, 0.03)])
    uv, _ = cam.project(_to_world(corners, fx["pos"][0], fx["pos"][1], fx["yaw"]))
    region = np.zeros(hsv.shape[:2], np.uint8)
    cv2.fillPoly(region, [cv2.convexHull(np.round(uv).astype(np.int32))], 1)
    m = region.astype(bool) & ~cyan_mask(rgb) & (hsv[..., 1] < 60) & (hsv[..., 2] > 80)
    if exclude is not None:
        m &= ~exclude
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    zero = np.zeros(m.shape, np.float32)
    out = []
    c, s = math.cos(fx["yaw"]), math.sin(fx["yaw"])
    for b in blobs(m, zero + 100, zero, None, min_area=25):
        f = blob_features(b, cam)
        if f["dia"] < 15.0:  # fragments (edges, lettering, specks): every kit part is >= 18 mm across
            continue
        p = ray_plane(cam, np.array(f["uv"]), 0.015)
        lx = c * (p[0] - fx["pos"][0]) + s * (p[1] - fx["pos"][1])
        ly = -s * (p[0] - fx["pos"][0]) + c * (p[1] - fx["pos"][1])
        if not (xa - 0.01 <= lx <= xb + 0.01 and ya - 0.01 <= ly <= yb + 0.01):
            continue
        f.update(view=view, xy=p[:2], ll=class_loglik(f, view), cands=tray_candidates(f))
        out.append(f)
    return out


def instruction_kinds(instruction: str) -> set[str]:
    """Part kinds the instruction names (bolt / nut / washer); empty when it names none."""
    t = (instruction or "").lower()
    return {kind for word, kind in NOUNS[:3] if re.search(rf"\b{word}s?\b", t)}


_PLURAL = re.compile(r"\b(both|two|each|all)\b")
_COMPARE = r"(smaller|smallest|shorter|larger|largest|bigger|biggest|longer|middle-sized|middle|medium-sized|medium)"


def instruction_kind_counts(instruction: str) -> dict[str, int]:
    """How many parts of each kind the instruction implies are in the scene: 1 when it names the kind, 2 when
    it compares or counts them ("the smaller bolt", "both nuts", "the two washers", "bolts")."""
    t = (instruction or "").lower()
    out = {}
    for word, kind in NOUNS[:3]:
        if not re.search(rf"\b{word}s?\b", t):
            continue
        two = (re.search(rf"\b{_COMPARE} (?:one of the (?:two )?)?{word}s?\b", t)
               or re.search(rf"\b(both|two|each|all)(?: of)?(?: the)? {word}s?\b", t)
               or re.search(rf"\b{word}s\b", t))
        out[kind] = 2 if two else 1
    return out


def moved_parts(parts: list[dict], goal_xy: list[np.ndarray], max_dist: float = 0.025,
                goal_by_view: dict[str, list] | None = None, outlier_ll: float = -15.0) -> list[int]:
    """Indices of the start parts no longer at their start place in the goal views: the goal parts.
    (Clutter and decoys stay put.) A part stayed when a goal blob lies at its start position, or when a camera
    that saw it at the start still sees a blob at the same place on the table in its goal image (the fused
    position of a part can be a few cm off when one view's blob is merged or cut; the same camera seeing the
    same blob is not). Views whose blob fits no kit class (a merged blob, a sun stripe) don't count."""
    def stayed(p: dict) -> bool:
        if any(float(np.linalg.norm(np.asarray(p["xy"]) - g)) < max_dist for g in goal_xy):
            return True
        for v, f in (p.get("views") or {}).items():
            if "xy" not in f or max(f.get("ll", {"": -1e9}).values()) < outlier_ll:
                continue
            if any(float(np.linalg.norm(np.asarray(f["xy"]) - g)) < max_dist for g in (goal_by_view or {}).get(v, [])):
                return True
        return False

    return [i for i, p in enumerate(parts) if not stayed(p)]


def read_tray(items_by_view: dict[str, list[dict]], pool: list[dict], bonus: dict[str, float] | None = None,
              box_votes: dict | None = None, max_dist: float = 0.05, taken: set | None = None) -> list[dict]:
    """Tray targets: tray blobs of the goal views merged by position, each matched to a different start part
    of `pool` (the parts that moved; Hungarian), with the class that best explains both the tray blob and
    that start part; `bonus` (class -> log-likelihood) carries the instruction's tie-break for the kinds it
    names. box_votes: optional {id(item): (cls, conf)}."""
    from scipy.optimize import linear_sum_assignment

    # The wrist looks straight down and keeps tray parts apart; in the oblique side views neighbours merge
    # into one blob. So: uncut wrist blobs first, side-view blobs only where the wrist has none (the wrist
    # image cuts part of the tray off), then wrist blobs cut by the image edge where nothing else is.
    merged: list[dict] = []

    def add(it, view):
        if any(float(np.linalg.norm(m["xy"] - it["xy"])) < max_dist for m in merged):
            return
        if it["len"] > 170.0:  # longer than any kit part: several parts in one blob
            return
        merged.append({"views": {view: it}, "ll": dict(it["ll"]), "xy": it["xy"], "cands": list(it["cands"])})

    for it in items_by_view.get("wrist", []):
        if not it.get("touch"):
            add(it, "wrist")
    for view in ("right", "left"):
        for it in items_by_view.get(view, []):
            add(it, view)
    for it in items_by_view.get("wrist", []):
        if it.get("touch"):
            add(it, "wrist")
    if not merged:
        return []
    for m in merged:
        for it in m["views"].values():
            vote = (box_votes or {}).get(id(it))
            if vote and vote[0] in m["ll"]:
                m["ll"][vote[0]] += 30.0 * vote[1]
    classes = sorted({c for m in merged for c in m["ll"]})
    allowed = [c for c in classes if not taken or c not in taken] or classes  # one of each kit part per scene
    bonus = bonus or {}

    def joint(m, part):  # best class for (tray blob, start part) and its score
        def score(c):
            # A part in the tray looks different (cyan around it, often cut by the image edge or a wall), so
            # its own appearance counts a quarter; what the moved start part is counts in full.
            if part is None:
                return m["ll"].get(c, -1e3) - (0.0 if c in m["cands"] else 20.0) + bonus.get(c, 0.0)
            return (0.25 * max(m["ll"].get(c, -1e3), -100.0) + part["ll"].get(c, -1e3) + bonus.get(c, 0.0)
                    - (0.0 if c in m["cands"] else 20.0))  # cands: a ring is a washer, length is a lower bound
        c = max(allowed, key=score)
        return c, score(c)

    pick: dict[int, str] = {}
    which: dict[int, int] = {}
    if pool:
        # WHICH moved part is this tray blob: how well the blob fits each part's own best class (not how sure
        # the part is of itself, which would hand the tray to the clearest part whatever lies in it).
        def own(p_):
            return max(allowed, key=lambda c: p_["ll"].get(c, -1e3) + bonus.get(c, 0.0))

        cost = np.array([[-(max(m["ll"].get(own(p_), -1e3), -100.0) - (0.0 if own(p_) in m["cands"] else 20.0))
                          for p_ in pool] for m in merged])
        rows, cols = linear_sum_assignment(cost)
        which = {int(i): int(j) for i, j in zip(rows, cols)}
        for i in sorted(which, key=lambda i: cost[i, which[i]]):  # surest pair first; classes used once
            pick[i] = joint(merged[i], pool[which[i]])[0]
            if len(allowed) > 1:
                allowed = [c for c in allowed if c != pick[i]]
    out = []
    for i, m in enumerate(merged):
        if pool and i not in pick:
            continue  # more tray blobs than parts that moved: the extra ones are fragments
        cls = pick.get(i) or joint(m, None)[0]
        out.append({"kit_id": cls, "seat": "tray", "on": "", "pose": "", "conf": 0.9, "point": np.r_[m["xy"], 0.015],
                    "uv": next(iter(m["views"].values()))["uv"], "pool_index": which.get(i)})
    return out
