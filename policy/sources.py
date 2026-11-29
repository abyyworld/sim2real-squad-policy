"""Scene sources and planners for policy/sim2real.py.

A planner is built from the episode's first observation (`make_planner`, run off the request thread) and
then produces joint_delta dicts ({"values": [6], "gripper": g}) in order:
    planner.produce(n) -> list of up to n actions; [] once the plan is finished (planner.done).

- OraclePlanner (RC_MODE=oracle, local testing only): the organisers' engine in-process, reset to the
  episode's seed (found by matching the step-0 side images against each candidate seed), with
  Komiljon's Expert (data/expert.py) driving that shadow copy. Settings: RC_ENGINE_DIR (folder holding
  rc_engine/), RC_ORACLE_SEEDS (default 0-19), RC_ORACLE_PROFILES (default public), RC_ORACLE_TASKS
  (shadow envs to build at load).
- EstimatePlanner (RC_MODE=estimate, the judged path): perception.estimator.Estimator(weights).estimate(obs)
  -> SceneEstimate (task 09) -> the expert through its env interface (task 11). Holds until both exist.
- SmolVLAPlanner (RC_MODE=smolvla, auto when /weights/config.json says "type": "smolvla"): task 07's
  fine-tuned SmolVLA, closed loop on the newest observation. It predicts ABSOLUTE joint targets
  (50 x 7, 20 Hz); the first CHUNK rows become deltas against our commanded target, clipped to 0.049,
  gripper = row[6] / 0.8. State = joint_pos + [0.8 * gripper]; camera1/2/3 = wrist/left/right.
- HoldPlanner: no motion (the session sends holds).

Every optional import is inside try/except ImportError (the judge's static check, KSI-019). All engine
work runs on one worker thread: MuJoCo's GL contexts belong to the thread that made them.
"""

from __future__ import annotations

import base64
import io
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np

HERE = Path(__file__).resolve().parent


def _log(msg: str) -> None:
    print(f"[sim2real] {msg}", flush=True)


class Planner(Protocol):
    done: bool
    closed_loop: bool  # True: produce(n, obs) needs the newest observation, one chunk at a time

    def produce(self, n: int, obs: dict | None = None) -> list[dict]: ...


class HoldPlanner:
    done = True
    closed_loop = False

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        return []


# ---------------------------------------------------------------------------------------- shared
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim2real-engine")


def _on_worker(fn, *args, **kwargs):
    return _WORKER.submit(fn, *args, **kwargs).result()


def _parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def decode_jpeg(b64: str) -> np.ndarray:
    from PIL import Image  # in the judged image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def prepare(mode: str, config: dict, weights: Path) -> None:
    """Load-time work for the mode (runs in load(), before /readyz flips)."""
    if mode == "oracle":
        _on_worker(_oracle_prepare)
    elif mode == "estimate" and os.environ.get("RC_SCENE_SOURCE") in ("truth", "truth_kp"):
        _on_worker(_oracle_prepare)  # local testing: the engine stands in for the estimator
    elif mode == "estimate":
        _estimator_load(weights, config)
    elif mode == "smolvla":
        _smolvla_load(weights)


def make_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner:
    if mode == "hold":
        return HoldPlanner()
    if mode == "oracle":
        return _on_worker(OraclePlanner.start, obs)
    if mode == "estimate":
        return EstimatePlanner.start(obs, config)
    if mode == "smolvla":
        return SmolVLAPlanner(obs)
    raise ValueError(f"unknown RC_MODE {mode!r}")


def fallback_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner | None:
    """The planner of last resort in the middle of an episode (sim2real.Session._produce, after a planner
    exception): in estimate mode the arm-only twin (perception/twin.py) through this file's own start path,
    whatever a build has put in EstimatePlanner.start's place (the engine twin). `obs` is the step-0 observation
    with "_resume", "_home" and "_now": the arm twin resumes from where the arm is (it syncs to "_now" before
    its first action), goes back to the start view and estimates again. None: no planner can take over."""
    if mode != "estimate":
        return None
    return _ARM_START(EstimatePlanner, obs, config)


def resume_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner | None:
    """The planner that takes over after a planner exception, before the fallback's last try. The arm twin too,
    until a build's own planner can resume: it would have to start from the arm as "_now" has it and from what
    has been done since step 0 (the engine twin keeps its own commanded target from the joints it is built
    with, so built again in mid-episode it would offset every move). A build may replace this function."""
    return fallback_planner(mode, obs, config)


# ---------------------------------------------------------------------------------------- oracle
_ENVS: dict[str, Any] = {}


def _engine_dir() -> Path:
    if os.environ.get("RC_ENGINE_DIR"):
        return Path(os.environ["RC_ENGINE_DIR"])
    for root in (HERE.parent.parent, HERE.parent):
        p = root / "third_party" / "reality-check-contestants" / "engine"
        if (p / "rc_engine").is_dir():
            return p
    raise RuntimeError("oracle mode needs the engine: set RC_ENGINE_DIR to the folder holding rc_engine/")


def _oracle_prepare() -> None:
    eng = str(_engine_dir())
    if eng not in sys.path:
        sys.path.insert(0, eng)
    try:
        from rc_engine.tasks import tabletop  # noqa: F401  (local engine only; not in the judged image)
    except ImportError as exc:
        raise RuntimeError(f"oracle mode needs rc_engine from {eng}: {exc}") from exc
    for name in [t for t in os.environ.get("RC_ORACLE_TASKS", "").split(",") if t]:
        _shadow_env(name)
    _log(f"oracle: engine {eng}, shadow envs {sorted(_ENVS)}")


def _shadow_env(task_id: str):
    env = _ENVS.get(task_id)
    if env is None:
        try:
            from rc_engine.tasks.tabletop import TabletopEnv
        except ImportError as exc:
            raise RuntimeError(f"oracle mode needs rc_engine: {exc}") from exc
        t0 = time.monotonic()
        env = TabletopEnv(task_id)
        _ENVS[task_id] = env
        _log(f"oracle: built shadow env {task_id} in {time.monotonic() - t0:.1f} s")
    return env


def _expert_class():
    # data/expert.py imports its sibling as top-level `scene`, so data/ itself goes on the path.
    for root in (HERE.parent, HERE.parent.parent):
        d = root / "data"
        if (d / "scene.py").is_file() and str(d) not in sys.path:
            sys.path.append(str(d))
            break
    try:
        from data.expert import Expert  # Komiljon's expert, unchanged (vendored into the public repo)
    except ImportError as exc:
        raise RuntimeError(f"data/expert.py is not importable: {exc}") from exc
    return Expert


def _match_shadow(obs: dict[str, Any]):
    """(shadow env reset to the episode's seed, seed, profile), found by matching the step-0 side images."""
    hinted = _hinted_shadow()
    if hinted is not None:
        return hinted
    env = _shadow_env(obs["task_id"])
    want = {v: decode_jpeg(obs["images"][v]).astype(np.int16) for v in ("left", "right")}
    seeds = _parse_range(os.environ.get("RC_ORACLE_SEEDS", "0-19"))
    profiles = [p for p in os.environ.get("RC_ORACLE_PROFILES", "public").split(",") if p]
    best = None
    t0 = time.monotonic()
    env.render = True
    for profile in profiles:
        for seed in seeds:
            raw = env.reset(seed, {"profile": profile})
            err = float(np.mean([np.abs(raw.images[v].astype(np.int16) - want[v]).mean() for v in want]))
            if best is None or err < best[0]:
                best = (err, seed, profile)
            if err < 2.0:  # JPEG noise only: this is the episode
                break
        if best and best[0] < 2.0:
            break
    err, seed, profile = best
    if err >= 2.0:
        raise RuntimeError(f"no candidate seed matches the step-0 images (best {seed}/{profile}: {err:.1f})")
    env.reset(seed, {"profile": profile})
    _log(f"oracle: {obs['task_id']} is seed {seed} ({profile}), image error {err:.2f}, "
         f"matched in {time.monotonic() - t0:.1f} s")
    return env, seed, profile


def _hinted_shadow():
    """Local judge (task 17): RC_JUDGE_HINT names a JSON file rewritten before every episode with
    {"task_id", "seed", "profile"} (the real task id: variants arrive as "1".."4" on the wire). With it the
    shadow is built for that task (from RC_TASK_PACKS when it is not a public one) and reset to that seed and
    profile, no image matching. None without a hint (or if it cannot be used: matching takes over)."""
    path = os.environ.get("RC_JUDGE_HINT")
    if not path or not Path(path).is_file():
        return None
    try:
        import json

        hint = json.loads(Path(path).read_text())
        task_id, seed, profile = str(hint["task_id"]), int(hint["seed"]), str(hint.get("profile") or "public")
        env = _ENVS.get(task_id)
        if env is None:
            from rc_engine.tasks import tabletop

            packs = os.environ.get("RC_TASK_PACKS")
            if task_id in tabletop.PUBLIC_IDS or not packs:
                env = _shadow_env(task_id)
            else:
                entry = json.loads((Path(packs) / f"{task_id}.json").read_text())
                env = _ENVS[task_id] = tabletop.TabletopEnv(tabletop.TableTask.from_pack(entry, Path(packs)))
        if profile == "eval" and not _HINT_STATE.get("eval"):
            from rc_engine.tasks import variation

            variation.load_eval_profile(Path(os.environ["RC_TASK_PACKS"]))
            _HINT_STATE["eval"] = True
        env.render = True
        env.reset(seed, {"profile": profile})
        _log(f"oracle: judge hint {task_id} seed {seed} ({profile})")
        return env, seed, profile
    except Exception as exc:
        _log(f"oracle: judge hint unusable ({exc!r}); matching the step-0 images instead")
        return None


_HINT_STATE: dict[str, bool] = {}


def truth_estimate(env):
    """A SceneEstimate from the engine's true state (local testing of the judged path, RC_SCENE_SOURCE=truth)."""
    from perception.scene import PartEstimate, SceneEstimate, seat_positions

    fp = env.fixture_pose
    fixture = {"pos": [float(fp.x), float(fp.y), 0.0], "yaw": float(fp.yaw)}
    task_parts = {tp.name for tp in env.task.parts}
    parts, names = [], {}
    for name, b in env.part_body.items():
        spec = env._parts[name].part
        pos, R = env.part_pose(name)
        if name not in task_parts and (pos[2] < -0.005 or abs(pos[0]) > 3 or abs(pos[1]) > 3):
            continue  # parked clutter
        axis = R[:, 0] if spec.shape == "bolt" else R[:, 2]
        kps = {"centre": pos.tolist()}
        if spec.shape == "nut":
            kps["flat"] = (pos + R[:, 0] * 0.5 * spec.across_flats).tolist()
        parts.append(PartEstimate(spec.part_id, pos.tolist(), axis.tolist(), "truth", 1.0, kps))
        names[name] = spec.part_id
    targets = [{"kit_id": names[g.part], "seat": g.seat, "conf": 1.0} for g in env.task.goals if g.part in names]
    return SceneEstimate(fixture, parts, seat_positions(fixture), {}, targets)


_LABELERS: dict[int, Any] = {}


def truth_keypoint_estimate(env, obs: dict[str, Any]):
    """A SceneEstimate from TRUE keypoints as a perfect detector would report them (local testing,
    RC_SCENE_SOURCE=truth_kp): the label generator's visible keypoints of the start and goal views
    (data/gen_labels.py, occlusion from depth) -> perception.estimator.scene_from_detections, i.e. the whole
    geometry of the judged path, with RC_KP_NOISE px of Gaussian noise (default 0)."""
    import json
    import tempfile

    import data.gen_labels as gl
    from perception.estimator import scene_from_detections
    from perception.eval_scene import detections
    from perception.geometry import Camera

    lab = _LABELERS.get(id(env))
    if lab is None:
        lab = _LABELERS[id(env)] = gl.Labeler(env)
    rng = np.random.default_rng(0)
    noise = float(os.environ.get("RC_KP_NOISE", "0"))
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind, data in (("start", env.data), ("goal", env._goal_data)):
            folder = Path(tmp) / kind
            gl.write_sample(folder, env, data, lab, {"kind": kind})
            labels = json.loads((folder / "labels.json").read_text())
            cams = {v: Camera.from_label(c) for v, c in labels["cameras"].items()}
            dets = detections(labels, cams, rng, noise, noise)
            # a detector sees no robot keypoints through this path today: drop them (fk gives the wrist camera)
            out.append(dets)
    return scene_from_detections(out[0], out[1], obs["proprio"]["joint_pos"])


class OraclePlanner:
    """The expert on a shadow engine at the episode's own seed (privileged state; never judged)."""

    closed_loop = False

    def __init__(self, env, seed: int, profile: str) -> None:
        self.env, self.seed, self.profile = env, seed, profile
        self.gen = _expert_class()(env).actions()
        self.done = False
        self.qpos_after: list[np.ndarray] = []  # shadow joints after each produced action, for divergence logs

    @classmethod
    def start(cls, obs: dict[str, Any]) -> "OraclePlanner":
        env, seed, profile = _match_shadow(obs)
        env.render = False  # the expert needs no images; physics are unchanged
        return cls(env, seed, profile)

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        return _on_worker(self._produce, n)

    def _produce(self, n: int) -> list[dict]:
        try:
            from rc_engine.schema import JointDelta
        except ImportError as exc:
            raise RuntimeError(f"oracle mode needs rc_engine: {exc}") from exc
        out = []
        while len(out) < n and not self.done:
            a = next(self.gen)
            a = {"values": [float(v) for v in a["values"]], "gripper": float(a["gripper"])}
            res = self.env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            out.append(a)
            self.qpos_after.append(self.env.data.qpos[:6].copy())
            if res.done:
                self.done = True
                _log(f"oracle: shadow episode done at step {self.env.step_count}, success {res.success}, "
                     f"score {res.score:.2f}, protective_stop {getattr(self.env, 'protective_stop', None)}")
        return out


# ---------------------------------------------------------------------------------------- estimate
_ESTIMATOR: Any = None
_DETECTOR = "classical"


def _estimator_load(weights: Path, config: dict | None = None) -> None:
    """Pick the detector for estimate mode: env RC_DETECTOR, else "detector" in /weights/policy.json, else the
    keypoint network when its weights are mounted (/weights[/perception]/model.safetensors + config.json),
    else classical+w3joe when /weights/w3joe/detector.pt is mounted, else the classical detector
    (perception/classical.py, no weights)."""
    global _ESTIMATOR, _DETECTOR
    root = weights / "perception" if (weights / "perception" / "config.json").is_file() else weights
    has_net = (root / "config.json").is_file() and (root / "model.safetensors").is_file()
    want = (os.environ.get("RC_DETECTOR") or str((config or {}).get("detector") or "")).lower()
    w3joe = (weights / "w3joe" / "detector.pt").is_file()  # the organisers' detector as class voter (task 16)
    _DETECTOR = want or ("network" if has_net else "classical+w3joe" if w3joe else "classical")
    strict = os.environ.get("RC_STRICT_DETECTOR") == "1" or bool((config or {}).get("strict_detector"))
    if not _DETECTOR.startswith("classical"):
        why = None
        try:
            from perception.estimator import Estimator  # vendored into the public repo

            t0 = time.monotonic()
            _ESTIMATOR = Estimator(root)
            _log(f"estimate: keypoint network loaded from {root} in {time.monotonic() - t0:.1f} s")
            return
        except ImportError as exc:
            why = f"perception.estimator not importable ({exc})"
        except Exception as exc:  # missing or bad weights
            why = f"keypoint network failed to load from {root} ({exc!r})"
        if strict:  # an A/B run must not silently measure the other detector
            raise RuntimeError(f"detector {_DETECTOR!r} requested and strict: {why}")
        _log(f"!!! DETECTOR FALLBACK: {_DETECTOR!r} requested, {why}; using the classical detector instead !!!")
        _DETECTOR = "classical+w3joe" if w3joe else "classical"
    os.environ["RC_DETECTOR"] = _DETECTOR  # perception.estimator.estimate_classical reads the variant from it
    try:
        import perception.classical  # noqa: F401  (vendored into the public repo; needs OpenCV, in the image)
    except ImportError as exc:
        if strict:
            raise RuntimeError(f"classical detector not importable: {exc}") from exc
        _log(f"!!! NO DETECTOR: perception.classical is not importable ({exc}); EVERY EPISODE WILL HOLD !!!")
        _DETECTOR = "none"
        return
    _log(f"estimate: detector {_DETECTOR}")
    if _DETECTOR == "classical+w3joe":  # first load + inference is 15-20 s on CPU: do it here, not in the first /act
        t0 = time.monotonic()
        try:
            from perception.w3joe_detector import warmup

            _log(f"estimate: w3joe detector warm {warmup()} in {time.monotonic() - t0:.1f} s")
        except Exception as exc:
            if strict:
                raise RuntimeError(f"w3joe detector failed to load: {exc!r}") from exc
            _log(f"!!! DETECTOR FALLBACK: w3joe warmup failed ({exc!r}); classical classes only !!!")


def live() -> str:
    """Which detector is really in use (for the load log and the judge's A/B checks)."""
    return _DETECTOR


WARM_OBS = HERE / "warm_obs"  # a stored step-0 observation (the starter's sample frames)


def _warm_obs() -> dict:
    def jpg(name: str) -> str:
        f = WARM_OBS / f"{name}.jpg"
        if f.is_file():
            return base64.b64encode(f.read_bytes()).decode()
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (640, 360), (60, 50, 45)).save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode()

    views = ("wrist", "left", "right")
    return {"schema_version": 3, "episode_id": "load-warm-up", "step": 0, "task_id": "warm-up",
            "instruction": "Set the bolt down in the tray.",
            "images": {v: jpg(v) for v in views}, "goal": {v: jpg(f"goal-{v}") for v in views},
            "proprio": {"joint_pos": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
                        "joint_vel": [0.0] * 6, "gripper": 0.9968, "ee_pos": [0.5254, -0.0664, 0.3974],
                        "ee_quat": [0.0, 0.0, 1.0, 0.0]}}


def warm_up(mode: str, config: dict) -> None:
    """Run one whole first step in load(): decode, scene estimate, twin model, expert, a few planned actions.
    The first episode after a process start otherwise answered /act in 223-314 ms (cold imports under the GIL
    while the scene is estimated); the real arm's runner allows 100 ms. Never raises."""
    if mode != "estimate" or _DETECTOR == "none" or os.environ.get("RC_SCENE_SOURCE") or \
            os.environ.get("RC_WARM_UP", "1") == "0":
        return
    t0 = time.monotonic()
    try:
        obs = _warm_obs()
        scene = estimate_scene(obs)
        n = 0
        if scene is not None:
            from perception.twin import TwinPlanner

            try:
                n = len(TwinPlanner(obs, scene).produce(8, obs))
            except Exception as exc:  # e.g. no goals in the stored frame: the imports and the model are warm anyway
                _log(f"warm-up: no plan for the stored frame ({exc!r})")
        _log(f"warm-up: scene estimate + twin plan ({n} actions) in {time.monotonic() - t0:.1f} s")
    except Exception as exc:
        _log(f"warm-up failed ({exc!r}); the first episode will answer slower")


def estimate_scene(obs: dict[str, Any]):
    """obs -> SceneEstimate (fixture, seats, parts, targets [{kit_id, seat}]), or None without a detector."""
    if _DETECTOR.startswith("classical"):
        try:
            from perception.estimator import estimate_classical
        except ImportError as exc:
            raise RuntimeError(f"perception.estimator is not importable: {exc}") from exc
        return with_text_goals(estimate_classical(obs), obs)
    return None if _ESTIMATOR is None else with_text_goals(_ESTIMATOR.estimate(obs), obs)


PLAN_ON_GOALS = False  # the engine twin sets this: it can plan a washer onto a standing bolt (seat "", on=<bolt>)


def text_targets(parts: list, instruction: str | None, tray_xy=None, fixture_xy=None) -> list[dict]:
    """Task 22: goals from the instruction text (perception/goals_text.py, 330/330 exact on all phrasings) ->
    targets [{kit_id, seat, pose, on, part_index, on_index, conf, source}] in the order the text names them.
    `part_index` / `on_index` point into `parts` (the exact part the text means); `on` is the base part's kit id
    (a bolt through a washer; a washer on a bolt, which has seat "" and is only given when PLAN_ON_GOALS).
    [] when the text names nothing usable."""
    import re

    from perception.goals_text import Part, goals_from_text

    found = []
    for i, p in enumerate(parts):
        m = re.match(r"(bolt|nut|washer)_m(\d+)", str(p.kit_id))
        if m:
            found.append(Part(str(i), m.group(1), int(m.group(2)), tuple(np.asarray(p.pos, float)[:2])))
    out = []
    for g in goals_from_text(instruction or "", found, tray_xy=tray_xy, fixture_xy=fixture_xy):
        if not g.seat and not (g.on and PLAN_ON_GOALS):  # washer-on-bolt: only the engine twin plans it
            continue
        t = {"kit_id": parts[int(g.part)].kit_id, "seat": g.seat, "conf": 1.0, "source": "text", "pose": g.pose,
             "on": "", "part_index": int(g.part)}
        if g.on:
            t.update(on=parts[int(g.on)].kit_id, on_index=int(g.on))
        out.append(t)
    return out


def with_text_goals(scene, obs: dict[str, Any]):
    """The goal images add spurious (part, tray) goals that broke every two-part hidden family (b2650b6), while the
    templated instruction is exact. Text goals win whenever they parse; the goal-image targets stay the fallback.
    RC_TEXT_GOALS=0 turns this off."""
    if scene is None or os.environ.get("RC_TEXT_GOALS", "1") == "0":
        return scene
    instruction = obs.get("instruction") or ""
    image = [dict(t) for t in scene.targets or []]
    try:
        _relabel_missing_kind(scene.parts, instruction)
        tray = (getattr(scene, "seats", None) or {}).get("tray")  # perceived tray centre (fixture pose)
        fixture = getattr(scene, "fixture", None) or {}
        fixture_xy = None if fixture.get("nominal") or fixture.get("real_fallback") else fixture.get("pos")
        text = text_targets(scene.parts, instruction, tray_xy=tray[:2] if tray else None, fixture_xy=fixture_xy)
    except Exception as exc:  # never lose the episode over the parser
        _log(f"text goals failed ({exc!r}); keeping the goal-image targets")
        return scene
    # For the arm twin's survey of uncertain parts (perception/twin.py): the same reading again, on the parts
    # as a close look has corrected them.
    scene.image_targets = image
    scene.reread_goals = lambda parts: read_goals(parts, image, instruction, tray_xy=tray[:2] if tray else None,
                                                  fixture_xy=fixture_xy)
    if not text and os.environ.get("RC_ORDER_VIEWS", "1") != "0":
        scene.targets = _order_like_text(list(scene.targets or []), instruction, scene.parts)  # views' goals, text order
    if text:
        text = _which_part_from_image(text, scene.targets, instruction, scene.parts)
        text = _views_win_where(text, scene.targets, instruction, scene.parts)
        text = _keep_image_seats(text, scene.targets, instruction, scene.parts)
        if os.environ.get("RC_ORDER_VIEWS", "1") != "0":  # a goal moved or added by the views: back in text order
            text = _order_like_text(text, instruction, scene.parts, [t.get("kit_id") for t in scene.targets or []])
        _log(f"text goals {[(t['kit_id'], t['seat']) for t in text]} replace image targets "
             f"{[(t['kit_id'], t['seat']) for t in scene.targets]}")
        scene.targets = text
    return scene


def read_goals(parts: list, image: list[dict], instruction: str, tray_xy=None, fixture_xy=None) -> list[dict]:
    """The targets for `parts` exactly as with_text_goals reads them (relabel, text, goal views); the goal-view
    targets when the text names nothing. `parts`: objects with kit_id and pos (kit_id may be relabelled in place)."""
    _relabel_missing_kind(parts, instruction)
    text = text_targets(parts, instruction, tray_xy=tray_xy, fixture_xy=fixture_xy)
    if not text:
        return _seats_from_views(parts, image, instruction)
    text = _views_win_where(_which_part_from_image(text, image, instruction, parts), image, instruction, parts)
    text = _keep_image_seats(text, image, instruction, parts)
    if os.environ.get("RC_ORDER_VIEWS", "1") != "0":  # a goal moved or added by the views: back in text order
        text = _order_like_text(text, instruction, parts, [t.get("kit_id") for t in image])
    return text


def _seats_from_views(parts: list, image: list[dict], instruction: str) -> list[dict]:
    """The text gave no goal (goals_text returns [] for a seat named by rank: "the largest hole", "the middle hex
    pocket"), so the goal views decide. They are right about WHICH seat is filled, but they name the part by the
    seat's own size, and a seat can take a smaller part (an M24 nut pressed into the M30 pocket: the views say
    nut_m30, no such part exists and nothing was done: random set r1_013 / r1_027). A view goal whose class no
    part has goes to the one part of that kind the instruction names, when exactly one is free."""
    import re

    named = {k for k in ("bolt", "nut", "washer") if re.search(rf"\b{k}s?\b", instruction.lower())}
    kind = lambda k: str(k).split("_")[0]  # noqa: E731
    out = [dict(t) for t in image]
    detected = [p.kit_id for p in parts]
    taken = {str(t.get("kit_id")) for t in out if any(str(p.kit_id) == str(t.get("kit_id")) for p in parts)}
    for t in out:
        kit = str(t.get("kit_id"))
        if kit in taken or kind(kit) not in named:
            continue
        free = [i for i, p in enumerate(parts) if kind(p.kit_id) == kind(kit) and str(p.kit_id) not in taken]
        if len(free) == 1:
            p = parts[free[0]]
            m_part, m_seat = re.search(r"_m(\d+)", str(p.kit_id)), re.search(r"_m(\d+)", str(t.get("seat") or ""))
            if (kind(kit) in ("bolt", "nut") and str(t.get("seat") or "").split("_")[0] in ("bore", "hex")
                    and m_part and m_seat and int(m_part.group(1)) > int(m_seat.group(1))):
                # A part cannot go into a seat SMALLER than itself (an M30 bolt into the M16 bore, an M36 nut into
                # the M30 pocket): the views saw it seated there, so its detected size was wrong. Take the views'
                # class (a smaller part in a bigger seat, the M24 nut in the M30 pocket, keeps its own class).
                _log(f"goal views: {kit} -> {t.get('seat')}; the instruction's {kind(kit)} was read as {p.kit_id}, "
                     f"too big for that seat: relabelled {kit}")
                p.kit_id = kit
            else:
                _log(f"goal views: {kit} -> {t.get('seat')}, no such part: the instruction's {kind(kit)} is "
                     f"{p.kit_id}")
            t.update(kit_id=p.kit_id, part_index=free[0], source="views seat")
            taken.add(str(p.kit_id))
    # (the classes as detected too: a part relabelled above may have been the second of "the two nuts")
    return _order_like_text(out, instruction, parts, [*(t.get("kit_id") for t in image), *detected])


# The instruction names the seat itself ("the M30 pocket", "the largest hole", "the middle hex pocket"): the
# text is exact about WHERE then, and the goal views never move it.
_SEAT_NAMED = __import__("re").compile(
    r"\bm\s*\d+\b|\b(larg|small|big|middle|medium|tin|wid|narrow)\w*\s+(?:\w+\s+)?(hole|bore|pocket|opening|socket)\b",
    __import__("re").I)


def _views_win_where(text: list[dict], image: list[dict], instruction: str, parts: list | None = None) -> list[dict]:
    """"The nut in the hex pocket that fits it": the text derives the pocket from the DETECTED size, and a size
    read one off sends the part to the wrong seat (random set triage #3: 10 failed episodes, e.g. r1_018 an M36
    nut read as M30 -> hex_m30, while the goal views showed nut_m36 -> hex_m36). The goal views see the seat
    itself filled, so on a same-kind disagreement they win on WHERE (coord/GENERAL_POLICY.md step 2); the text
    keeps WHICH part (its part_index) and the goal order. Only when the instruction names no seat by size or
    rank, the views show no part of that kind in the text's seat, and exactly one view seat of the same type
    (hole / pocket) is left that no text goal takes. The part is relabelled to the class the views show there
    when no other part has that class (the engine twin then builds it at the right size). A washer that goes
    under the moved bolt moves with it. RC_VIEWS_WIN_WHERE=0 turns it off."""
    if os.environ.get("RC_VIEWS_WIN_WHERE", "1") == "0" or not text or not image or _SEAT_NAMED.search(instruction or ""):
        return text
    kind = lambda k: str(k).split("_")[0]  # noqa: E731
    out = [dict(t) for t in text]
    views = [i for i in image if float(i.get("conf", 0)) >= 1.0
             and str(i.get("seat") or "").split("_")[0] in ("bore", "hex") and kind(i.get("kit_id")) in ("bolt", "nut")]
    used = set()
    for t in out:
        seat, k = str(t.get("seat") or ""), kind(t.get("kit_id"))
        if k not in ("bolt", "nut") or seat.split("_")[0] not in ("bore", "hex"):
            continue
        if any(kind(v["kit_id"]) == k and v["seat"] == seat for v in views):
            continue  # the views agree (or show this kind there too)
        i0 = t.get("part_index")
        if parts is not None and i0 is not None and 0 <= int(i0) < len(parts) and getattr(parts[int(i0)], "confirmed", False):
            continue  # a close look measured this part's size (the arm twin marks it): its text seat is not "one off"
        taken = {str(o.get("seat")) for o in out}
        cands = [v for v in views if kind(v["kit_id"]) == k and v["seat"].split("_")[0] == seat.split("_")[0]
                 and v["seat"] not in taken and v["seat"] not in used]
        if len(cands) != 1:
            if cands:
                _log(f"goal views: {t['kit_id']} -> {seat} disagrees, {len(cands)} view seats: text kept")
            continue
        v = cands[0]
        used.add(v["seat"])  # consider this suggestion once, including when the evidence below rejects it
        idx = t.get("part_index")
        if parts is not None and idx is not None and 0 <= int(idx) < len(parts):
            kit = parts[int(idx)].kit_id
            if (kit == t["kit_id"] and kit != v["kit_id"]
                    and seat.split("_")[-1] == kit.split("_")[-1].split("x")[0]
                    and any(i.get("kit_id") == kit and i.get("seat") == seat for i in image)):
                continue  # the goal views also show this detected part's text-selected seat
        _log(f"goal views win on where: {t['kit_id']} -> {seat} becomes {v['kit_id']} -> {v['seat']} "
             f"(the instruction names no seat; the detected size was likely one off)")
        for o in out:  # a washer under this bolt follows it
            if o is not t and kind(o.get("kit_id")) == "washer" and str(o.get("seat")) == seat:
                o["seat"] = v["seat"]
        if parts is not None and idx is not None and 0 <= int(idx) < len(parts) \
                and not any(str(p.kit_id) == v["kit_id"] for j, p in enumerate(parts) if j != int(idx)):
            _log(f"part {idx} relabelled {parts[int(idx)].kit_id} -> {v['kit_id']} (the goal views' class there)")
            parts[int(idx)].kit_id = v["kit_id"]
            t["kit_id"] = v["kit_id"]
            for o in out:
                if o.get("on_index") == idx:
                    o["on"] = v["kit_id"]
        t["seat"] = v["seat"]
        t["where"] = "goal views"  # source stays "text": the engine twin re-parses when no goal says "text"
    # A washer laid over a hole of its own: "the hole sized for the larger bolt" takes its size from ANOTHER part,
    # and that reference read one size off sends the washer to the wrong hole (h_separate_holes: the M24 reference
    # bolt read as M30, washer -> bore_m30 while the goal views showed it over bore_m24). Same rule as above: the
    # views win on WHERE when exactly one bore shows a washer that no other washer goal takes. Not for a washer a
    # bolt goes through (that pair moves with the bolt, above) and not for one placed on a bolt (seat "").
    for t in out:
        seat = str(t.get("seat") or "")
        if kind(t.get("kit_id")) != "washer" or t.get("on") or not seat.startswith("bore_"):
            continue
        if any(o is not t and str(o.get("seat")) == seat for o in out):
            continue  # a bolt goes through it here: the bolt's evidence decides
        shown = [i for i in image if float(i.get("conf", 0)) >= 1.0 and kind(i.get("kit_id")) == "washer"
                 and str(i.get("seat") or "").startswith("bore_")]
        if any(v["seat"] == seat for v in shown):
            continue
        taken = {str(o.get("seat")) for o in out if o is not t and kind(o.get("kit_id")) == "washer"}
        cands = [v for v in shown if v["seat"] not in taken and v["seat"] not in used]
        if len(cands) != 1:
            continue
        used.add(cands[0]["seat"])
        _log(f"goal views win on where: {t['kit_id']} -> {seat} becomes -> {cands[0]['seat']} (the hole was "
             f"named by another part's size, likely read one off)")
        t["seat"], t["where"] = cands[0]["seat"], "goal views"
    return out


_TRAY_MOVE = re.compile(
    r"(?:put|place|drop|carry|move|set) (?:the |a )?(bolt|nut|washer) "
    r"(?:over to|to|into|inside|in|onto|on) the tray")
_PICK_THEN_MOVE = re.compile(
    r"\bpick up (?:the |a )?(bolt|nut|washer) and (put|place|drop|carry|move|set) it\b")


def _explicit_tray_moves(goals: list[dict], instruction: str, parts: list) -> bool:
    """Every clause explicitly sends its one uniquely detected mover to the tray."""
    if not goals or any(g.get("seat") != "tray" for g in goals):
        return False
    sentence = " ".join(instruction.lower().split()).rstrip(".")
    # Bind "it" only to the immediately preceding pickup, before splitting goal clauses.
    sentence, pickups = _PICK_THEN_MOVE.subn(r"\2 the \1", sentence)
    clauses = re.split(r"(?:,? (?:and then|and|then) |[.;] )", sentence)
    if len(clauses) != len(goals):
        return False
    for clause, goal in zip(clauses, goals):
        move = _TRAY_MOVE.fullmatch(clause)
        if not move:
            return False
        matches = [p for p in parts if p.kit_id.startswith(move[1] + "_")]
        if len(matches) != 1 or matches[0].kit_id != goal.get("kit_id"):
            return False
        if pickups and getattr(matches[0], "text_relabelled", False):
            return False
    return True


def _keep_image_seats(text: list[dict], image: list[dict], instruction: str = "", parts=None) -> list[dict]:
    """The goal views are precise about holes and pockets (a part seated in the fixture, conf ~2) and noisy about
    the tray (the spurious (part, tray) goals of run #113). L2wt (4abdb03): on a two-goal instruction the parser
    sent the M24 bolt to the tray and dropped the M36 nut, while the views had the bolt in bore_m24. So: an image
    goal into a hole or pocket wins over a text tray goal for the same part, and one the text misses is added
    after the text goals. Tray goals still come from the text only."""
    out = [dict(t) for t in text]
    if parts is not None and _explicit_tray_moves(out, instruction or "", parts):
        return out
    for i in image or []:
        seat, kit = str(i.get("seat") or ""), i.get("kit_id")
        if not seat or seat == "tray" or float(i.get("conf", 0)) < 1.0:
            continue
        if any(t["kit_id"] == kit and t["seat"] == seat for t in out):
            continue
        clash = next((t for t in out if t["kit_id"] == kit and t["seat"] == "tray"), None)
        if clash is not None:
            _log(f"text goal {kit} -> tray overruled by the goal views: {kit} -> {seat}")
            clash["seat"] = seat
        elif not any(t["seat"] == seat for t in out) and not any(t["kit_id"] == kit for t in out) \
                and _text_short_of(out, kit, instruction):
            # Only when the text resolved FEWER goals of this part's kind than the instruction mentions (e.g. "the
            # medium bolt", "the other nut" left unresolved): Shohjahon's DX scoreboard, 12 hidden-like reps lost when
            # 50685c1 blocked all adds. Kinds the instruction never names are never added (R1-Lnet's 43/80 extras
            # were empty seats read as the part that fits them). RC_IMAGE_ADD_GOALS=0 blocks every add, =1 allows all.
            at = _place_in_text_order(out, kit, instruction, parts)
            _log(f"goal views add {kit} -> {seat}, which the text missed (goal {at + 1} of {len(out) + 1})")
            out.insert(at, {"kit_id": kit, "seat": seat, "conf": float(i.get("conf", 1.0)), "source": "image"})
        else:
            _log(f"goal views suggest {kit} -> {seat}, which the text does not name: not added")
    return out


_GOAL_KITS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33")  # as classical.py


def _order_like_text(targets: list[dict], instruction: str, parts=None, shown=()) -> list[dict]:
    """Goals taken from the goal views alone (the text resolved nothing: a named part was not detected) come in
    the views' own order, and an ordered task counts a goal only after the ones the instruction names before
    it. The instruction's order is read by parsing it on the detected parts plus a stand-in part for every
    class the views show (`shown`, and the targets' own) that no part has: "the larger bolt" needs both bolts to
    resolve. When that still reads fewer goals than there are targets (a part neither detected nor shown: "the
    nut that is neither the largest nor the smallest" with the M36 nut unseen), once more with a stand-in for
    every goal-kit class of the kinds the instruction names. A target takes the place of the parsed goal with
    its class and seat, else its seat (the tray too, when one parsed goal goes there: a washer read as a nut,
    sent to the tray by the views), else its class; targets the text does not name follow as they were."""
    if len(targets or []) < 2 or not instruction or os.environ.get("RC_ORDER_VIEWS", "1") == "0":
        return targets
    try:
        import re
        from types import SimpleNamespace

        stand_ins = [SimpleNamespace(kit_id=p.kit_id, pos=list(p.pos)) for p in parts or []]
        have = {str(p.kit_id) for p in stand_ins}

        def add(kits) -> None:
            for kit in kits:
                if kit and str(kit) not in have:
                    have.add(str(kit))
                    stand_ins.append(SimpleNamespace(kit_id=kit, pos=[0.7, -0.2 + 0.05 * len(stand_ins), 0.0]))

        seats = [str(t.get("seat") or "") for t in targets]

        def fits(goals: list) -> bool:
            """At least two goals, each into a seat the targets have: a reading that sends a part anywhere else
            is of other parts than these (a stand-in M24 nut became "the narrower nut", and M30 / M36 swapped)."""
            return len(goals) >= 2 and all(g["seat"] in seats for g in goals)

        add([*shown, *(t.get("kit_id") for t in targets)])
        parsed = text_targets(stand_ins, instruction)
        if not fits(parsed) or len(parsed) < len(targets):
            named = {k for k in ("bolt", "nut", "washer") if re.search(rf"\b{k}s?\b", instruction.lower())}
            add([k for k in _GOAL_KITS if k.split("_")[0] in named])
            again = text_targets(stand_ins, instruction)
            if fits(again) and (not fits(parsed) or len(again) > len(parsed)):
                parsed = again
        if not fits(parsed):
            return targets
        trays = sum(1 for g in parsed if g["seat"] == "tray")

        def place(t: dict) -> int:
            kit, seat = t.get("kit_id"), str(t.get("seat") or "")
            tests = (lambda g: g["kit_id"] == kit and g["seat"] == seat,
                     lambda g: bool(seat) and (seat != "tray" or trays == 1) and g["seat"] == seat,
                     lambda g: g["kit_id"] == kit)
            for test in tests:
                at = next((k for k, g in enumerate(parsed) if test(g)), None)
                if at is not None:
                    return at
            return len(parsed)

        order = sorted(range(len(targets)), key=lambda k: (place(targets[k]), k))
        if order != list(range(len(targets))):
            _log(f"goal views' goals put in the instruction's order: "
                 f"{[(targets[k].get('kit_id'), targets[k].get('seat')) for k in order]}")
        return [targets[k] for k in order]
    except Exception as exc:  # never lose the goals over their order
        _log(f"instruction order not read for the goal views' goals ({exc!r})")
        return targets


def _place_in_text_order(goals: list[dict], kit: str, instruction: str, parts) -> int:
    """Where a goal the views add belongs among the text goals, so that the instruction's order is kept (an
    ordered task counts a goal only after the ones named before it; appended last, "first the bolt, then the
    nut" with the bolt goal missed by the text was done nut first). The instruction is parsed once more with a
    stand-in part of the added class: the place its goal takes among the goals already read is the answer.
    The end of the list when the parser still does not resolve it, as before."""
    if parts is None or not goals or not instruction or os.environ.get("RC_ORDER_VIEWS", "1") == "0":
        return len(goals)
    try:
        from types import SimpleNamespace

        stand_in = SimpleNamespace(kit_id=kit, pos=[0.7, -0.2, 0.0])
        again = text_targets(list(parts) + [stand_in], instruction)
        mine = next((k for k, t in enumerate(again) if t.get("part_index") == len(parts)), None)
        if mine is None:
            return len(goals)
        before = {t.get("part_index") for t in again[:mine]}
        at = 0
        for k, g in enumerate(goals):  # after the last goal already read that the instruction names before it
            if g.get("part_index") is not None and g.get("part_index") in before:
                at = k + 1
        return at
    except Exception as exc:  # the order of an added goal must never cost the goals themselves
        _log(f"order of the added goal not read ({exc!r}); added last")
        return len(goals)


def _text_short_of(goals: list[dict], kit: str, instruction: str) -> bool:
    """True when the instruction mentions more parts of `kit`'s kind than the text goals resolved."""
    mode = os.environ.get("RC_IMAGE_ADD_GOALS", "")
    if mode in ("0", "1"):
        return mode == "1"
    import re

    kind = str(kit).split("_")[0]
    try:
        from perception.goals_text import _normalise, _strip_negations

        text = _strip_negations(_normalise(instruction))
    except Exception:  # noqa: BLE001
        text = (instruction or "").lower()
    if not re.search(rf"\b{kind}s?\b", text):
        return False
    # A selection from a group names one mover. Count any later clause separately.
    text = re.sub(rf"\b(?:smaller|larger|smallest|largest) of (?:the )?(?:two|three) {kind}s\b", kind, text)
    words = {"both": 2, "two": 2, "three": 3, "pair": 2}
    plural = re.findall(rf"\b(both|two|three|pair of|all|every|each)?\s*(?:the\s+|of the\s+)?(?:\w+\s+)?{kind}s\b", text)
    mentioned = len(re.findall(rf"\b{kind}\b", text))
    for q in plural:
        mentioned += words.get(q.split()[0] if q else "", 2)  # a plural without a number: at least two
    resolved = sum(1 for g in goals if str(g.get("kit_id", "")).split("_")[0] == kind)
    return resolved < mentioned


def _relabel_missing_kind(parts: list, instruction: str) -> None:
    """The instruction names a nut but the detector reports none, only a washer the text never mentions (or the
    other way round): the two are rings of nearly the same size from above (nut M36, 55 mm across flats, was read
    as washer M33, 60 mm; nut M24, 36 mm, as washer M20, 37 mm). The text is exact about the kind, so the largest
    such part is relabelled to the named kind's class of the nearest width. Without it no text goal exists for the
    part and the episode is lost. Only nut <-> washer; other kinds keep the detector's class."""
    import re

    text = instruction.lower()
    named = {k for k in ("bolt", "nut", "washer") if re.search(rf"\b{k}s?\b", text)}
    kind = lambda p: str(p.kit_id).split("_")[0]  # noqa: E731
    width = {"nut_m12": 18, "nut_m16": 24, "nut_m20": 30, "nut_m24": 36, "nut_m30": 46, "nut_m36": 55,  # across flats
             "washer_m12": 24, "washer_m16": 30, "washer_m20": 37, "washer_m33": 60}  # outer diameter, mm
    for want, other in (("nut", "washer"), ("washer", "nut")):
        if want not in named or other in named or any(kind(p) == want for p in parts):
            continue
        # (not a part a close look has measured: the arm twin marks those `confirmed`, and a ring is a ring)
        cands = [p for p in parts if kind(p) == other and p.kit_id in width and not getattr(p, "confirmed", False)]
        if not cands:
            continue
        p = max(cands, key=lambda q: width[q.kit_id])
        new = min((k for k in width if k.startswith(want + "_")), key=lambda k: abs(width[k] - width[p.kit_id]))
        _log(f"text names a {want}, the detector saw none: {p.kit_id} relabelled {new}")
        p.kit_id = new
        p.text_relabelled = True  # keep the inference visible to pickup-pronoun checks on re-read


# Words that say WHICH part of a kind the instruction means: with one of them the text is exact and the goal
# views never override it (a misread goal view would otherwise swap a correctly named part).
_QUALIFIED = __import__("re").compile(
    r"\b(small|short|larg|big|long|middle|medium|both|two|all|each|every|nearer|closer|farther|further|other)", __import__("re").I)


def _which_part_from_image(text: list[dict], image: list[dict], instruction: str, parts: list) -> list[dict]:
    """"Set the bolt down in the tray" does not say WHICH bolt, and clutter bolts lie on the table: the text
    parser then took a clutter M16 for the task's M30 (bolt_to_tray seed 500: 0 points). When the instruction
    does not name the text target's size and the goal views show another part of the same kind going to the
    same seat, the goal views decide which part; the text still decides the goal set and its order. No swap
    when the instruction qualifies the part (smaller / larger / both / nearer ...): the text is exact then."""
    import re

    # A view can disambiguate detected movers only if its proposed kit can bind to one.
    here = {str(p.kit_id) for p in parts}
    image = [i for i in image or [] if str(i.get("kit_id")) in here]
    out, used = [], set()
    for t in text:
        m = re.match(r"(bolt|nut|washer)_m(\d+)", str(t["kit_id"]))
        t = dict(t)
        if m and not re.search(rf"\bm\s*{m.group(2)}\b", instruction, re.I) and not _QUALIFIED.search(instruction):
            alt = next((i for i in image or [] if i.get("seat") == t["seat"] and i.get("kit_id") != t["kit_id"]
                        and str(i.get("kit_id", "")).startswith(m.group(1) + "_") and i["kit_id"] not in used), None)
            same = any(i.get("seat") == t["seat"] and i.get("kit_id") == t["kit_id"] for i in image or [])
            if alt is not None and not same:
                _log(f"text goal {t['kit_id']} -> {t['seat']}: size not named, goal views show {alt['kit_id']}")
                t["kit_id"] = alt["kit_id"]
                t.pop("part_index", None)  # it pointed at the part the text first took
        used.add(t["kit_id"])
        out.append(t)
    return out


class EstimatePlanner:
    """The judged path: SceneEstimate -> perception/twin.py (EstimatedScene + arm-only MuJoCo env) -> the
    expert with trust_planned_grasp, closed loop on the measured joints. Its commanded target starts at the
    step-0 proprio.joint_pos; all geometry from FK of joint_pos, never ee_pos / ee_quat.
    RC_SCENE_SOURCE=truth (local only) takes the scene from the engine's true state instead of the estimator."""

    @classmethod
    def start(cls, obs: dict[str, Any], config: dict) -> Planner:
        t0 = time.monotonic()
        source = os.environ.get("RC_SCENE_SOURCE")
        if source in ("truth", "truth_kp"):
            env, _, _ = _on_worker(_match_shadow, obs)
            scene = _on_worker(truth_estimate, env) if source == "truth" else \
                _on_worker(truth_keypoint_estimate, env, obs)
        else:
            scene = estimate_scene(obs)
        if scene is None:
            return HoldPlanner()
        parts = [(p.kit_id, round(float(getattr(p, "conf", 1.0) or 0.0), 2), getattr(p, "state", "")) for p in scene.parts]
        _log(f"estimate: scene in {time.monotonic() - t0:.2f} s: fixture {scene.fixture}, "
             f"parts {parts}, targets {scene.targets}"[:900])
        scene.estimate_again = estimate_scene  # the arm twin re-estimates from the start view to redo unfinished goals
        scene.estimator = _ESTIMATOR  # the keypoint network when it is the detector (the twin's close look uses it)
        try:
            from perception.twin import TwinPlanner
        except ImportError as exc:
            raise RuntimeError(f"perception.twin is not importable: {exc}") from exc
        if os.environ.get("RC_GRASP_RETRY", "0") == "1":  # task 19: notice an empty grasp, look again, retry
            try:
                from perception.grasp_check import RetryTwinPlanner
            except ImportError as exc:
                _log(f"estimate: perception.grasp_check not importable ({exc}); no grasp retry")
            else:
                return RetryTwinPlanner(obs, scene)
        # "_resume": sim2real rebuilt the planner in the middle of an episode (after a planner exception)
        return TwinPlanner(obs, scene, resume=bool(obs.get("_resume")))


_ARM_START = EstimatePlanner.start.__func__  # this file's own start path (the arm twin): see fallback_planner


# ---------------------------------------------------------------------------------------- smolvla
_VLA: dict[str, Any] = {}
VLA_ROWS = int(os.environ.get("RC_VLA_ROWS", "16"))


def detect_mode(weights: Path) -> str | None:
    """'smolvla' when the mounted snapshot is a SmolVLA checkpoint (config.json "type")."""
    try:
        import json

        return "smolvla" if json.loads((weights / "config.json").read_text()).get("type") == "smolvla" else None
    except Exception:
        return None


def _smolvla_load(weights: Path) -> None:
    """Load task 07's checkpoint from /weights (its SmolVLM2 backbone is inside, in a subfolder)."""
    try:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    except ImportError as exc:
        _log(f"smolvla: lerobot/torch not importable ({exc}); episodes will hold")
        return
    t0 = time.monotonic()
    try:
        cfg = PreTrainedConfig.from_pretrained(str(weights))
        backbone = weights / "SmolVLM2-500M-Video-Instruct"
        if backbone.is_dir():
            cfg.vlm_model_name = str(backbone)
        device = os.environ.get("RC_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg.device = device
        policy = get_policy_class(cfg.type).from_pretrained(str(weights), config=cfg)
        policy.eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(weights),
                                             preprocessor_overrides={"device_processor": {"device": device}})
        pc = policy.config
        visual = [k for k, f in pc.input_features.items() if f.type.name == "VISUAL"]
        state_key = next((k for k, f in pc.input_features.items() if f.type.name == "STATE"), None)
        _VLA.update(policy=policy, pre=pre, post=post, cfg=pc, visual=visual, state_key=state_key,
                    state_dim=pc.input_features[state_key].shape[0] if state_key else 0, device=device)
    except Exception as exc:
        _log(f"smolvla: failed to load from {weights} ({exc!r}); episodes will hold")
        _VLA.clear()
        return
    _log(f"smolvla: loaded on {device}, cameras {visual}, state {state_key} in {time.monotonic() - t0:.1f} s")
    try:  # warm up so the first episode does not pay for kernels and caches
        _on_worker(_smolvla_chunk, _dummy_obs())
    except Exception as exc:
        _log(f"smolvla: warmup failed ({exc!r})")


def _dummy_obs() -> dict:
    import base64 as b64
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (640, 360)).save(buf, format="JPEG")
    jpg = b64.b64encode(buf.getvalue()).decode()
    return {"images": {v: jpg for v in ("wrist", "left", "right")}, "instruction": "warm up",
            "proprio": {"joint_pos": [0.0] * 6, "gripper": 1.0}}


def _smolvla_chunk(obs: dict) -> np.ndarray:
    """One observation -> (rows, 7) absolute targets [q1..q6, gripper opening 0..0.8]."""
    import torch
    import torch.nn.functional as F

    v = _VLA
    pc = v["cfg"]
    images = obs["images"]
    frame: dict[str, Any] = {}
    for key, view in zip(v["visual"], ("wrist", "left", "right")):
        t = torch.from_numpy(np.ascontiguousarray(decode_jpeg(images[view]).astype(np.float32).transpose(2, 0, 1) / 255.0))
        shape = tuple(pc.input_features[key].shape)
        if tuple(t.shape[1:]) != shape[1:]:
            t = F.interpolate(t[None], size=shape[1:], mode="bilinear", align_corners=False)[0]
        frame[key] = t
    if v["state_key"]:
        p = obs["proprio"]
        state = [float(x) for x in p["joint_pos"][:6]] + [0.8 * float(p.get("gripper", 1.0))]
        state = (state + [0.0] * v["state_dim"])[: v["state_dim"]]
        frame[v["state_key"]] = torch.tensor(state, dtype=torch.float32)
    text = obs.get("instruction")
    frame["task"] = text if isinstance(text, str) and text.strip() else "move the arm"
    with torch.inference_mode():
        batch = v["pre"](frame)
        chunk = v["policy"].predict_action_chunk(batch)
        try:
            chunk = v["post"](chunk)
        except Exception:  # some postprocessors take one row at a time
            chunk = torch.stack([torch.as_tensor(v["post"](chunk[:, i])) for i in range(chunk.shape[1])], dim=1)
    arr = torch.as_tensor(chunk).detach().float().cpu().numpy()
    arr = arr.reshape(-1, arr.shape[-1])
    return np.nan_to_num(arr[:, :7])


class SmolVLAPlanner:
    """Task 07's SmolVLA, closed loop: each chunk from the newest observation, absolute -> delta."""

    closed_loop = True

    def __init__(self, obs: dict) -> None:
        if not _VLA:
            raise RuntimeError("smolvla is not loaded")
        self.done = False
        self.target = np.asarray(obs["proprio"]["joint_pos"], float).copy()  # our commanded target

    def produce(self, n: int, obs: dict | None = None) -> list[dict]:
        if obs is None:
            return []
        rows = _on_worker(_smolvla_chunk, obs)[: min(n, VLA_ROWS)]
        out = []
        for row in rows:
            delta = np.clip(row[:6] - self.target, -0.049, 0.049)
            self.target = self.target + delta
            out.append({"values": delta.tolist(), "gripper": float(np.clip(row[6] / 0.8, 0.0, 1.0))})
        return out


# ---------------------------------------------------------------------------------------- engine twin
# Appended by perception/build_twin.py (task 18): estimate mode -> EngineTwinPlanner (the organisers' engine,
# vendored as rc_twin_engine, rebuilt from the scene estimate) unless RC_TWIN / policy.json "twin" says "arm".
_start_before_twin = EstimatePlanner.start.__func__


def _twin_start(cls, obs: dict[str, Any], config: dict) -> Planner:
    if (os.environ.get("RC_TWIN") or str((config or {}).get("twin") or "") or "engine").lower() != "engine":
        return _start_before_twin(cls, obs, config)
    for key, env in (("motion", "RC_MOTION"), ("look", "RC_TWIN_LOOK")):  # policy.json can set these too
        if (config or {}).get(key) is not None:
            os.environ.setdefault(env, str(config[key]))
    global PLAN_ON_GOALS
    PLAN_ON_GOALS = True  # text_targets also gives "washer on the bolt" (seat "", on): the engine twin plans it
    t0 = time.monotonic()
    scene = estimate_scene(obs)
    if scene is None:
        return HoldPlanner()
    _log(f"estimate: scene in {time.monotonic() - t0:.2f} s: fixture {scene.fixture}, "
         f"{len(scene.parts)} parts, targets {scene.targets}"[:600])
    try:
        from perception.engine_twin import EngineTwinPlanner

        return EngineTwinPlanner(obs, scene, estimate=estimate_scene)
    except Exception as exc:  # a scene the engine twin cannot build (or it is missing): never hold over it
        _log(f"ENGINE TWIN NOT USED ({exc!r}): falling back to the arm-only twin for this episode")
    try:
        from perception.twin import TwinPlanner

        return TwinPlanner(obs, scene)
    except Exception as exc:
        _log(f"arm-only twin failed too ({exc!r}); its own start path decides")
        return _start_before_twin(cls, obs, config)


EstimatePlanner.start = classmethod(_twin_start)
