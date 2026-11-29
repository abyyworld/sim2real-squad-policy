"""Real-arm mode (coord task 13, Phase D): tell the real cell from the simulator from the /act images, and on the
real cell use the fixture's NOMINAL pose (RULES.md: in the real-arm final the fixture is fixed at its nominal pose,
no variation) and the nominal side cameras instead of fitting them to the fixture.

    RC_REAL_MODE=off   (default) never: the judged simulator path is unchanged
    RC_REAL_MODE=auto  decide per observation from the images (is_real)
    RC_REAL_MODE=on    always (a known real run)

Not in any submission until the lead says so. Signals are numpy only (no OpenCV), per view, on the decoded /act
images (float HxWx3 in [0, 1] or uint8). The sim fixture is cyan too (cell.json rgba 0.27/0.79/0.95), so "cyan
present" is NOT a real-vs-sim signal; see coord/tasks/13-sim-to-real.md for what separates them and how it was
measured (eval/real_mode_modal.py: 90 real kickoff episodes vs engine renders in all four rooms, both profiles).

Measured (task 13, RM1-RM3):
- Deciding signal = step-0 proprioception: the engine resets the arm to HOME_Q deterministically (max |q - HOME_Q|
  = 4.41e-7 rad on all 80 sim resets), a real arm never (min 1.24e-5 rad over 90 kickoff episodes). Threshold 3e-6.
- Image cross-check (logged, not deciding): median saturation of the cyan pixels in the side views, max(left, right)
  <= 157 -> real (sim >= 172.5, real <= 142.3 on full views), but NOT robust on a partly visible fixture (half views:
  real up to 165, sim down to 150).
- v1's action (nominal fixture + nominal side cameras) was HARMFUL on the kickoff data: the real fixture sat 50.3 mm
  closer to the robot than cell.json's nominal, and the network's part top-1 hits dropped 19/90 -> 8/90. v2
  (fixture_and_cameras): the wrist estimate with the yaw locked to -90 deg, side PnP on it, never forced nominal, so
  it holds whether or not the final's fixture sits at nominal. Gates and numbers: coord/tasks/13-sim-to-real.md.
"""

from __future__ import annotations

import os

import numpy as np

VIEWS = ("wrist", "left", "right")


def _u8(img) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return a


def hsv(img) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OpenCV-convention HSV of an RGB image: H 0..180, S and V 0..255 (float32)."""
    a = _u8(img).astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    v = np.max(a, axis=-1)
    mn = np.min(a, axis=-1)
    d = v - mn
    s = np.where(v > 0, 255.0 * d / np.maximum(v, 1e-6), 0.0)
    dd = np.maximum(d, 1e-6)
    h = np.where(v == r, (g - b) / dd, np.where(v == g, 2.0 + (b - r) / dd, 4.0 + (r - g) / dd))
    h = np.where(d > 0, (h * 30.0) % 180.0, 0.0)
    return h, s, v


def _stripe_score(mask: np.ndarray) -> float:
    """Share of rows+columns crossed by >= 3 separate runs of `mask` (a striped band, e.g. hazard tape), 0..1."""
    if not mask.any():
        return 0.0
    m = mask.astype(np.int8)
    runs_r = (np.diff(m, axis=1) == 1).sum(axis=1)
    runs_c = (np.diff(m, axis=0) == 1).sum(axis=0)
    return float(((runs_r >= 3).sum() + (runs_c >= 3).sum()) / (m.shape[0] + m.shape[1]))


def noise_sigma(img) -> float:
    """Immerkaer's noise estimate on the grey image (sigma in 0..255 units): renders are cleaner than camera frames."""
    g = _u8(img).astype(np.float32).mean(axis=-1)
    k = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:] - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
         + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    return float(np.sqrt(np.pi / 2.0) / 6.0 * np.mean(np.abs(k)))


def view_signals(img) -> dict:
    h, s, v = hsv(img)
    cyan = (h >= 78) & (h <= 108) & (s >= 70) & (v >= 50)
    yellow = (h >= 12) & (h <= 40) & (s >= 90) & (v >= 90)
    purple = (h >= 125) & (h <= 160) & (s >= 60) & (v >= 40)
    n = cyan.sum()
    return {
        "cyan_frac": float(cyan.mean()),
        "cyan_s": float(np.median(s[cyan])) if n > 50 else None,
        "cyan_v": float(np.median(v[cyan])) if n > 50 else None,
        "cyan_h": float(np.median(h[cyan])) if n > 50 else None,
        "yellow_frac": float(yellow.mean()),
        "tape_stripes": _stripe_score(yellow),
        "purple_frac": float(purple.mean()),
        "noise": noise_sigma(img),
    }


def signals(images: dict) -> dict:
    """{view: view_signals} for the three policy cameras present in `images` (decoded RGB)."""
    return {k: view_signals(images[k]) for k in VIEWS if k in images}


HOME_DQ_REAL = 3e-6  # rad: max |joint_pos - HOME_Q| at step 0 above this = a real arm (sim 4.41e-7, real >= 1.24e-5)
SIDE_CYAN_S_REAL = {"left": 157.0, "right": 145.0}  # image cross-check thresholds (full side views only)


def proprio_is_real(joint_pos) -> bool | None:
    """Step-0 test: None if joint_pos is missing or the arm is far from HOME_Q (then it says nothing)."""
    from .fk import HOME_Q

    if joint_pos is None or len(joint_pos) < 6:
        return None
    dq = float(np.max(np.abs(np.asarray(joint_pos, float)[:6] - np.asarray(HOME_Q))))
    if dq > 0.05:  # not at home: not a step-0 observation, no evidence either way
        return None
    return dq > HOME_DQ_REAL


def image_is_real(images: dict) -> bool | None:
    """Cross-check: every side view with >= 50 cyan pixels has a paler cyan than the engine's fixture. None without one."""
    sig = signals(images)
    seen = [(v, sig[v]["cyan_s"]) for v in ("left", "right") if v in sig and sig[v]["cyan_s"] is not None]
    if not seen:
        return None
    if len(seen) == 2:
        return max(x for _, x in seen) <= SIDE_CYAN_S_REAL["left"]
    v, x = seen[0]
    return x <= SIDE_CYAN_S_REAL[v]


_LATCH: dict[str, bool] = {}  # episode_id -> decision taken at its step-0 observation


def is_real(images: dict, joint_pos=None, episode_id: str | None = None, step: int | None = None) -> bool:
    """True on the real cell. Decided ONCE per episode, at its step-0 observation, by proprioception (never by the
    images), then latched: later observations (arm anywhere, maybe near home again) can't flip it."""
    if episode_id and episode_id in _LATCH:
        return _LATCH[episode_id]
    if step not in (0, None):
        return False  # no step-0 evidence for this episode: stay in the simulator path
    real = bool(proprio_is_real(joint_pos))
    if episode_id:
        _LATCH[episode_id] = real
    return real


# ------------------------------------------------------------------ real-mode fixture (v2)
YAW = -np.pi / 2  # the real-arm final's fixture is square to the table (RULES.md; kickoff: 0.0 deg off, 90 episodes)


def _wrist_points(dets: list[tuple], wrist) -> dict:
    from .geometry import ray_plane
    from .scene import FIXTURE_LOCAL, _best_fixture_dets

    return {n: ray_plane(wrist, uv, FIXTURE_LOCAL[n][2]) for n, uv in _best_fixture_dets(dets).items()
            if n in FIXTURE_LOCAL}


def fit_fixed_yaw(points: dict, yaw: float = YAW) -> dict | None:
    """Fixture xy with the yaw fixed: least squares of world = R(yaw) local + t over the seen keypoints."""
    from .scene import FIXTURE_LOCAL

    names = [n for n in points if n in FIXTURE_LOCAL]
    if not names:
        return None
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    local = np.array([FIXTURE_LOCAL[n][:2] for n in names])
    world = np.array([np.asarray(points[n])[:2] for n in names])
    t = (world - local @ rot.T).mean(axis=0)
    resid = np.linalg.norm(world - (local @ rot.T + t), axis=1)
    return {"pos": [float(t[0]), float(t[1]), 0.0], "yaw": float(yaw), "residual_mm": float(resid.max() * 1000),
            "points": len(names)}


def refine_fixed_yaw(dets: dict, cams: dict, init: dict, yaw: float = YAW, f_scale_px: float = 3.0) -> dict:
    """fit_fixture_views with the yaw held: (x, y) minimising every view's keypoint reprojection error (robust)."""
    from scipy.optimize import least_squares

    from .scene import FIXTURE_LOCAL, _best_fixture_dets, _fixture_world

    obs = [(cams[v], n, uv) for v in dets if v in cams for n, uv in _best_fixture_dets(dets[v]).items()
           if n in FIXTURE_LOCAL]
    if len(obs) < 2:
        return init
    names = [n for _, n, _ in obs]

    def resid(p):
        w = _fixture_world(p[0], p[1], yaw, names)
        out = []
        for i, (cam, _, uv) in enumerate(obs):
            proj, _ = cam.project(w[i:i + 1])
            out.extend(proj[0] - uv)
        return np.asarray(out)

    sol = least_squares(resid, np.array(init["pos"][:2], float), loss="soft_l1", f_scale=f_scale_px, x_scale=[0.01, 0.01])
    r = sol.fun.reshape(-1, 2)
    return {**init, "pos": [float(sol.x[0]), float(sol.x[1]), 0.0], "yaw": float(yaw),
            "reproj_px": float(np.median(np.linalg.norm(r, axis=1))), "points": len(obs)}


def fixture_and_cameras(dets: dict, wrist, nominal_side: dict, nominal_fixture: dict,
                        min_wrist_points: int = 4) -> tuple[dict, dict]:
    """Real mode v2: the fixture from the WRIST view with the yaw locked to -90 deg (never forced to the nominal
    pose: the kickoff's real fixture sat 50 mm from it), the side cameras by PnP on that fixture, then x/y refined
    over every view with the yaw still locked. Too few wrist points: x/y from the side views (nominal cameras, yaw
    locked); nominal only as the last resort, flagged `real_fallback`."""
    from .scene import calibrate_from_fixture

    fx = fit_fixed_yaw(_wrist_points(dets.get("wrist", []), wrist))
    src = "wrist"
    if fx is None or fx.get("points", 0) < min_wrist_points:
        side = {v: dets[v] for v in ("left", "right") if v in dets}
        init = {"pos": list(nominal_fixture["pos"]), "yaw": YAW}
        fx2 = refine_fixed_yaw(side, dict(nominal_side), init)
        if fx2 is not init:
            fx, src = fx2, "side"
        else:
            fx, src = {"pos": list(nominal_fixture["pos"]), "yaw": float(YAW), "real_fallback": True}, "nominal"
    cams = {"wrist": wrist}
    for v in ("left", "right"):
        cams[v], _ = calibrate_from_fixture(nominal_side[v], dets.get(v, []), fx)
    if src != "nominal":
        fx = refine_fixed_yaw(dets, cams, fx)
    return {**fx, "real_mode": True, "real_source": src}, cams


def mode() -> str:
    m = (os.environ.get("RC_REAL_MODE") or "off").strip().lower()
    return m if m in ("off", "auto", "on") else "off"


def decide(images: dict | None, joint_pos=None, episode_id: str | None = None, step: int | None = None) -> bool:
    """Whether this observation is handled in real mode (fixture_and_cameras instead of the free fit)."""
    m = mode()
    if m == "on":
        return True
    if m == "off":
        return False
    try:
        return is_real(images or {}, joint_pos, episode_id, step)
    except Exception:  # noqa: BLE001 - never let the switch break the estimate
        return False
