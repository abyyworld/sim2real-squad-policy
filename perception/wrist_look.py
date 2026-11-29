"""Close-range re-measurement of one part from the wrist camera (task 18, the engine twin's "look").

From the pre-grasp pose (palm ~0.3 m over the part, looking down) a pixel is ~1.2 mm on the table and the
wrist camera's pose is exact (FK of the measured joints, perception/fk.py), so a part's blob gives its
centre to about a millimetre: far better than the step-0 view (5 mm median). No network, no weights.

    m = measure_part(rgb, joint_pos, kit_id, dims, believed_xy, state)
    -> None, or {"pos": [x, y, z], "axis": unit 3-vector, "state": "lying" | "flat" | "on_edge", "shift_mm": ...}

`dims`: the kit part's sizes in metres (shape, across_flats, thickness, length, head_height, outer_diameter).
Parts are light grey on a dark table: pixels clearly brighter than the table, unsaturated, outside the
gripper. The blob nearest to where the twin believes the part is, of a plausible size, is taken.
- Lying bolt: its two ends along the blob's long axis; the centre is their midpoint (the body origin is the
  middle of the full length), the head is the wider end.
- Nut / washer lying flat: the filled blob's centroid; for a nut also `flat_yaw`, the direction of a flat's
  normal modulo 60 degrees (the hexagon's 6th harmonic), which the grasp and the pocket need. A nut on edge is a solid rectangle about across-flats
  by thickness with no hole: it is reported as state "on_edge" with its (horizontal) axis along the short side.
- Bolt standing on its head: a round blob the size of the head, seen from straight above; state "standing".
Leaning bolts are not measured (None): their pose comes from the step-0 estimate.
"""

from __future__ import annotations

import math

import numpy as np

from .fk import wrist_camera

MAX_SHIFT = 0.035  # m: a blob further than this from the believed position is another part (default)
MIN_PIXELS = 60


def _mask(rgb: np.ndarray, exclude: np.ndarray | None, level: float = 30.0) -> np.ndarray:
    import cv2

    img = rgb if rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2].astype(np.float32), hsv[..., 1].astype(np.float32)
    table = float(np.median(v[s < 110])) if np.any(s < 110) else float(np.median(v))
    m = ((v > table + max(level, 0.005 * level * (255.0 - table))) & (s < 60)).astype(np.uint8)
    if exclude is not None:
        m &= ~exclude.astype(np.uint8) & 1
    # A threaded shank is striped dark and light: close the stripes (5 px is ~5 mm here; parts start >= 1 cm apart).
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _plane_points(cam, u: np.ndarray, v: np.ndarray, z: float) -> np.ndarray:
    d = np.stack([(u - cam.width / 2) / cam.f, -(v - cam.height / 2) / cam.f, -np.ones_like(u)], 1) @ cam.R.T
    t = (z - cam.pos[2]) / d[:, 2]
    return (cam.pos + t[:, None] * d)[:, :2]


def _blob_candidates(mask: np.ndarray) -> list[dict]:
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    h, w = mask.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_PIXELS:
            continue
        comp = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, cs, -1, 1, -1)
        fy, fx = np.nonzero(filled)
        out.append({"u": fx + x + 0.5, "v": fy + y + 0.5, "area": int(area), "filled": int(len(fy)),
                    "edge": bool(x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3)})
    return out


def _extent(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centroid, major and minor unit axes, and the points' coordinates along them."""
    c = pts.mean(0)
    _, evec = np.linalg.eigh(np.cov((pts - c).T))
    major = evec[:, 1]
    minor = np.array([-major[1], major[0]])
    return c, major, minor, (pts - c) @ major, (pts - c) @ minor


def hex_yaw(pts: np.ndarray) -> tuple[float, float]:
    """(yaw of a flat's normal, modulo 60 degrees, in [0, pi/3); strength 0..1) of a hexagonal outline from
    its filled points on the table plane: the phase of the 6th harmonic of the outline's radius about the
    centroid. The corners are the far points, a flat's normal lies 30 degrees from a corner."""
    c = pts.mean(0)
    d = pts - c
    ang = np.arctan2(d[:, 1], d[:, 0])
    r = np.hypot(d[:, 0], d[:, 1])
    bins = np.floor((ang + math.pi) / (2 * math.pi) * 180).astype(int) % 180
    edge = np.zeros(180)
    np.maximum.at(edge, bins, r)
    if np.count_nonzero(edge) < 170:
        return 0.0, 0.0
    theta = -math.pi + (np.arange(180) + 0.5) * (2 * math.pi / 180)
    z = np.sum((edge - edge.mean()) * np.exp(-6j * theta)) / 180
    corner = -np.angle(z) / 6.0  # r(theta) ~ A cos(6 (theta - corner))
    strength = float(2 * abs(z) / max(edge.mean(), 1e-9) / 0.07)  # a hexagon's 6th harmonic is ~7% of its mean radius
    return float((corner + math.pi / 6) % (math.pi / 3)), min(strength, 1.5)


def _size_error(m: dict, dims: dict) -> float:
    """How far the measured blob is from this kit part's size, as a fraction (0 = exact)."""
    length, width = (0.001 * v for v in m["blob_mm"])
    af = float(dims.get("across_flats", 0.0))
    if dims["shape"] == "bolt":
        if m["state"] == "standing":
            return abs(0.5 * (length + width) - 1.077 * af) / (1.077 * af)
        full = float(dims["length"]) + float(dims["head_height"])
        return abs(length - full) / full
    if dims["shape"] == "nut":
        if m["state"] == "on_edge":
            th = float(dims["thickness"])
            return 0.5 * (abs(length - 1.08 * af) / (1.08 * af) + abs(width - th) / th)
        return abs(0.5 * (length + width) - 1.077 * af) / (1.077 * af)  # mean of across flats and across corners
    od = float(dims.get("outer_diameter", 0.0))
    return abs(0.5 * (length + width) - od) / max(od, 1e-9)


def _z_mid(dims: dict) -> float:
    return 0.5 * float(dims.get("across_flats", 0.0)) if dims["shape"] == "bolt" else 0.5 * float(dims.get("thickness", 0.0))


def _reach(dims: dict) -> float:
    if dims["shape"] == "bolt":
        return float(dims["length"]) + float(dims["head_height"])
    return max(float(dims.get("across_flats", 0.0)) * 2 / math.sqrt(3.0), float(dims.get("outer_diameter", 0.0)))


def _looks_like(m: dict, dims: dict) -> bool:
    """Shape evidence beyond size, seen from straight above: a flat nut is a hexagon with a hole, a washer a
    round ring, a bolt on its head a filled hexagon; a lying bolt and a nut on edge are told by their outline."""
    if m["state"] == "lying":
        return not m.get("headless")  # a bolt shows its head
    if m["state"] != "flat":
        return True
    if dims["shape"] == "nut":
        return "flat_yaw" in m
    return m.get("hex", 0.0) < 0.35 and m.get("hole", 0.0) >= 0.12  # washer


def at_height(joint_pos, uv, z: float) -> list[float]:
    """The table xy of image point `uv` if what it shows is `z` above the table."""
    p = _plane_points(wrist_camera(joint_pos), np.asarray([uv[0]], float), np.asarray([uv[1]], float), float(z))[0]
    return [float(p[0]), float(p[1])]


def measure_part(rgb: np.ndarray, joint_pos, kit_id: str, dims: dict, believed_xy, state: str = "",
                 exclude: np.ndarray | None = None, axis_hint=None, why: list | None = None,
                 kits: dict | None = None, max_shift: float = MAX_SHIFT, z_base: float = 0.0,
                 near: list | None = None) -> dict | None:
    """See the module docstring. `why` (a list) receives the reasons when the result is None. Two brightness
    levels: the strict one keeps neighbours apart, the loose one keeps a dim threaded shank in one piece.
    The blobs are taken nearest first: the part is the nearest blob that passes as a part of this kind.
    `kits` ({kit_id: dims} of what it could be): at this range the SIZE is unambiguous (bolts are 60 / 85 /
    119 mm long, nuts 36 / 46 / 55 mm across flats), so when that blob does not fit `kit_id` (off by more than
    12 %, or is not this kind of part: a ring where a nut was believed) and fits another kit part within 6 %,
    of any kind, the result carries that part's "kit_id".
    `z_base`: the height of the surface the part lies on (0 = the table; a seat's floor or the block's top for
    a part on the fixture), so its blob is scaled at the right distance; flat parts only then.
    `near` (a list) receives (distance, [x, y], cut by the image border, [u, v], pixels) of every blob within reach of the
    believed position, whatever it is: where to look again from straight above when nothing fits from here."""
    why = why if why is not None else []
    state = (state or "").lower()
    if dims["shape"] == "bolt" and state == "leaning":
        why.append("leaning bolt: not measured")
        return None
    cam = wrist_camera(joint_pos)
    if exclude is None:
        try:
            from .classical import gripper_mask

            exclude = gripper_mask(rgb.shape[:2])
        except Exception:
            exclude = None
    believed = np.asarray(believed_xy, float)[:2]
    # Size is re-read within the shape; the KIND only between flat nuts and washers (a hexagon against a ring,
    # the same outer size): a small bolt and a nut on edge have too similar an outline to swap on.
    ring = ("nut", "washer")
    others = [(k, d) for k, d in (kits or {}).items() if k != kit_id and (
        d.get("shape") == dims["shape"] or (dims["shape"] in ring and d.get("shape") in ring))]
    reach = max_shift + 0.5 * max([_reach(dims)] + [_reach(d) for _, d in others])
    seen = False
    import cv2

    img = rgb if rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    value = hsv[..., 2].astype(np.float32)
    table = float(np.median(value[hsv[..., 1] < 110])) if np.any(hsv[..., 1] < 110) else float(np.median(value))
    for level in (45.0, 30.0):
        cands = []
        for b in _blob_candidates(_mask(rgb, exclude, level)):
            b["value"], b["table"] = value, table
            centre = _plane_points(cam, b["u"], b["v"], z_base + _z_mid(dims)).mean(0)
            dist = float(np.linalg.norm(centre - believed))
            if dist < reach:
                cands.append((dist, b))
                if near is not None and level == 45.0:  # the strict level only: the loose one also takes sunlit table
                    near.append((dist, [float(centre[0]), float(centre[1])], bool(b["edge"]),
                                 [float(np.mean(b["u"])), float(np.mean(b["v"]))], int(b["area"])))
        seen = seen or bool(cands)
        for _, b in sorted(cands, key=lambda c: c[0]):
            own = _fit(cam, b, _plane_points(cam, b["u"], b["v"], z_base + _z_mid(dims)), dims, believed,
                       z_base + _z_mid(dims), axis_hint, why, max_shift)
            if own is not None and own["state"] == "standing" and level != 45.0:
                why.append(f"round blob {own['blob_mm']} mm only on the loose level: not metal")
                own = None  # a bolt's head and tip are bright metal; a round patch this dim is sunlit table
            own_err = _size_error(own, dims) if own is not None else 9.9
            if own is not None and own["state"] == "flat" and not _looks_like(own, dims):
                own_err = max(own_err, 0.5)  # the right size but not this kind of part (a ring taken for a nut)
            if own is not None and own_err <= 0.12:
                return own
            best = None
            for kid, d in others:
                m = _fit(cam, b, _plane_points(cam, b["u"], b["v"], z_base + _z_mid(d)), d, believed,
                         z_base + _z_mid(d), axis_hint, [], max_shift)
                if m is not None and m["state"] == "standing" and level != 45.0:
                    continue
                if m is not None and _looks_like(m, d) and (d["shape"] == dims["shape"] or m["state"] == "flat"):
                    err = _size_error(m, d)
                    if best is None or err < best[0]:
                        best = (err, kid, m)
            if best is not None and best[0] < 0.06:
                m = best[2]
                m["kit_id"] = best[1]
                m["size_err"] = [round(own_err, 3) if own is not None else None, round(best[0], 3)]
                return m
            if own is not None:
                return own  # a loose fit, and nothing fits better
    if not seen:
        why.append("no blob near the believed position")
    return None


def _end_widths_loose(cam, b: dict, c, major, minor, lo: float, hi: float, z_mid: float) -> tuple[float, float] | None:
    """Widths across the axis in the end quarters of a lying bolt, from every pixel around the blob that is a
    little brighter than the table (the dim sloping faces of the head included)."""
    value, table = b.get("value"), b.get("table")
    if value is None or table is None:
        return None
    u0, u1 = int(b["u"].min()) - 14, int(b["u"].max()) + 15
    v0, v1 = int(b["v"].min()) - 14, int(b["v"].max()) + 15
    u0, v0 = max(u0, 0), max(v0, 0)
    u1, v1 = min(u1, value.shape[1]), min(v1, value.shape[0])
    vv, uu = np.nonzero(value[v0:v1, u0:u1] > table + 14.0)
    if len(uu) < 30:
        return None
    pts = _plane_points(cam, uu + u0 + 0.5, vv + v0 + 0.5, z_mid)
    q = (pts - c) @ major
    qm = (pts - c) @ minor
    span = hi - lo
    keep = (q >= lo - 0.004) & (q <= hi + 0.004) & (np.abs(qm) < 0.045)
    q, qm = q[keep], qm[keep]
    ends = []
    for sel in (q < lo + 0.25 * span, q > hi - 0.25 * span):
        if sel.sum() < 10:
            return None
        ends.append(float(np.percentile(qm[sel], 97) - np.percentile(qm[sel], 3)))
    return ends[0], ends[1]


def _stripes(b: dict, q: np.ndarray, lo: float, hi: float) -> tuple[float, float] | None:
    """How striped the blob's brightness is along its long axis near each end (low end, high end): the mean
    absolute step between neighbouring ~1.5 mm slices across the axis, over 12-40 % of the length from each
    end (past the head's own length, inside the thread on the shank side)."""
    value = b.get("value")
    if value is None:
        return None
    u = np.clip(b["u"].astype(int), 0, value.shape[1] - 1)
    v = np.clip(b["v"].astype(int), 0, value.shape[0] - 1)
    val = value[v, u]
    span = hi - lo
    out = []
    for a0, a1 in ((lo + 0.12 * span, lo + 0.40 * span), (hi - 0.40 * span, hi - 0.12 * span)):
        sel = (q >= a0) & (q <= a1)
        if sel.sum() < 30:
            return None
        bins = np.floor((q[sel] - a0) / 0.0015).astype(int)
        means = np.array([val[sel][bins == k].mean() for k in range(bins.max() + 1) if np.any(bins == k)])
        if len(means) < 6:
            return None
        out.append(float(np.mean(np.abs(np.diff(means)))))
    return out[0], out[1]


def _fit(cam, b: dict, pts: np.ndarray, dims: dict, believed: np.ndarray, z_mid: float, axis_hint, why: list,
         max_shift: float = MAX_SHIFT) -> dict | None:
    shape = dims["shape"]
    af = float(dims.get("across_flats", 0.0))
    if shape == "bolt":
        full = float(dims["length"]) + float(dims["head_height"])
        expect = full
    else:
        expect = max(af * 2 / math.sqrt(3.0), float(dims.get("outer_diameter", 0.0)))
    c, major, minor, q, qm = _extent(pts)
    length, width = float(np.ptp(q)), float(np.ptp(qm))
    hole = 1.0 - b["area"] / max(b["filled"], 1)
    out: dict = {"blob_mm": [round(1000 * length, 1), round(1000 * width, 1)], "hole": round(hole, 3),
                 "uv": [float(np.mean(b["u"])), float(np.mean(b["v"]))]}
    if b["edge"]:
        why.append(f"blob {out['blob_mm']} mm cut by the image border")
        return None  # its centre would be biased
    if shape == "bolt" and length < 0.75 * full and width > 0.7 * length and 0.75 * af <= length <= 1.45 * af \
            and hole < 0.12:  # no hole: a ring this size is a washer, not a bolt seen end-on
        # A round blob the size of the head: the bolt stands on its head (seen from straight above).
        hh = float(dims["head_height"])  # the outline is the head, at about its own height
        c = _plane_points(cam, b["u"], b["v"], hh).mean(0)
        out.update(pos=[float(c[0]), float(c[1]), 0.5 * full], axis=[0.0, 0.0, -1.0], state="standing")
    elif shape == "bolt":
        if not 0.9 * full <= length <= 1.18 * full:
            why.append(f"blob {out['blob_mm']} mm is not a {1000 * full:.0f} mm bolt")
            return None  # merged with a neighbour, or partly hidden
        if width > 1.25 * 1.1547 * af:
            why.append(f"blob {out['blob_mm']} mm is too wide for a {1000 * af:.0f} mm bolt")
            return None  # no lying bolt is wider than its head: two parts in one blob
        lo, hi = float(q.min()), float(q.max())
        mid = c + major * 0.5 * (lo + hi)
        span = hi - lo
        w_lo = float(np.ptp(qm[q < lo + 0.25 * span])) if np.any(q < lo + 0.25 * span) else 0.0
        w_hi = float(np.ptp(qm[q > hi - 0.25 * span])) if np.any(q > hi - 0.25 * span) else 0.0
        axis = major if w_hi >= w_lo else -major  # tip -> head: the head is the wider end ...
        out["w_ends"] = [round(1000 * w_lo, 1), round(1000 * w_hi, 1)]
        if max(w_lo, w_hi) < 1.3 * max(min(w_lo, w_hi), 1e-6):
            # A lying hex head can show only its top flat (narrower than the shank) when its sloping faces are
            # dim: measure the two ends again on a looser brightness level around the blob.
            loose = _end_widths_loose(cam, b, c, major, minor, lo, hi, z_mid)
            if loose is not None:
                out["w_ends_loose"] = [round(1000 * loose[0], 1), round(1000 * loose[1], 1)]
                if max(loose) >= 1.25 * max(min(loose), 1e-6):
                    w_lo, w_hi = loose
                    axis = major if w_hi >= w_lo else -major
        if max(w_lo, w_hi) < 1.15 * max(min(w_lo, w_hi), 1e-6):
            out["headless"] = True  # no wider end: the head is hidden or the blob is not a whole bolt
            if axis_hint is not None:
                hint = np.asarray(axis_hint, float)[:2]
                axis = major if major @ hint >= 0 else -major
        out.update(pos=[float(mid[0]), float(mid[1]), z_mid], axis=[float(axis[0]), float(axis[1]), 0.0],
                   state="lying")
    else:
        th = float(dims.get("thickness", 0.0))
        on_edge = (shape == "nut" and hole < 0.06 and length > 1.35 * max(width, 1e-6) and width < 0.8 * af
                   and 0.75 * af <= length <= 1.3 * expect and 0.7 * th <= width <= 1.4 * th)
        if on_edge:
            pts = _plane_points(cam, b["u"], b["v"], 0.5 * af)
            c, major, minor, q, qm = _extent(pts)
            out.update(pos=[float(c[0]), float(c[1]), 0.5 * af], axis=[float(minor[0]), float(minor[1]), 0.0],
                       state="on_edge")
        else:
            if not 0.8 * expect <= length <= 1.25 * expect or width < 0.85 * length:
                why.append(f"blob {out['blob_mm']} mm is not a {1000 * expect:.0f} mm {shape} lying flat")
                return None  # a hexagon or a ring from above is as wide as it is long
            out.update(pos=[float(c[0]), float(c[1]), z_mid], axis=[0.0, 0.0, 1.0], state="flat")
            yaw, strength = hex_yaw(pts)
            out["hex"] = round(strength, 2)  # ~1 for a hexagon (a nut), ~0 for a ring (a washer)
            if shape == "nut" and 0.5 <= strength <= 1.5:
                out["flat_yaw"] = yaw
    shift = float(np.linalg.norm(np.asarray(out["pos"][:2]) - believed))
    if shift > max_shift:
        why.append(f"blob {1000 * shift:.0f} mm from the believed position")
        return None
    out["shift_mm"] = round(1000 * shift, 1)
    return out


def survey(rgb: np.ndarray, joint_pos, kits: dict, known_xy: list, exclude: np.ndarray | None = None,
           inside=None, near: float = 0.05) -> list[dict]:
    """Parts in this wrist view that are not at one of `known_xy` (table points of the parts already known):
    every blob is tried as each kit part (`kits`: {kit_id: dims}) and taken as the one it fits best in size and
    shape (hexagon / ring / long with a head), within 8 %. `inside(xy) -> bool` limits the area (on the table,
    off the fixture). Returns [{kit_id, pos, axis, state, flat_yaw?, blob_mm}]; a blob that fits nothing is left out."""
    import cv2

    cam = wrist_camera(joint_pos)
    if exclude is None:
        try:
            from .classical import gripper_mask

            exclude = gripper_mask(rgb.shape[:2])
        except Exception:
            exclude = None
    img = rgb if rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    value = hsv[..., 2].astype(np.float32)
    table = float(np.median(value[hsv[..., 1] < 110])) if np.any(hsv[..., 1] < 110) else float(np.median(value))
    found: list[dict] = []
    taken = [np.asarray(k, float)[:2] for k in known_xy]
    for level in (45.0, 30.0):
        for b in _blob_candidates(_mask(rgb, exclude, level)):
            b["value"], b["table"] = value, table
            xy = _plane_points(cam, b["u"], b["v"], 0.012).mean(0)
            if any(np.linalg.norm(xy - t) < near for t in taken) or (inside is not None and not inside(xy)):
                continue
            best = None
            for kid, d in kits.items():
                m = _fit(cam, b, _plane_points(cam, b["u"], b["v"], _z_mid(d)), d, xy, _z_mid(d), None, [], 0.05)
                if m is None or not _looks_like(m, d) or (m["state"] == "lying" and m.get("headless")):
                    continue
                err = _size_error(m, d)
                if best is None or err < best[0]:
                    best = (err, kid, m)
            if best is not None and best[0] < 0.08:
                m = best[2]
                m["kit_id"] = best[1]
                found.append(m)
                taken.append(np.asarray(m["pos"][:2], float))
    return found
