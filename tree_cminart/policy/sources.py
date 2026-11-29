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
    print(f'[sim2real] {msg}', flush=True)

class Planner(Protocol):
    done: bool
    closed_loop: bool

    def produce(self, n: int, obs: dict | None=None) -> list[dict]:
        ...

class HoldPlanner:
    done = True
    closed_loop = False

    def produce(self, n: int, obs: dict | None=None) -> list[dict]:
        return []
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='sim2real-engine')

def _on_worker(fn, *args, **kwargs):
    return _WORKER.submit(fn, *args, **kwargs).result()

def _parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out

def decode_jpeg(b64: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB'))

def prepare(mode: str, config: dict, weights: Path) -> None:
    if mode == 'oracle':
        _on_worker(_oracle_prepare)
    elif mode == 'estimate' and os.environ.get('RC_SCENE_SOURCE') in ('truth', 'truth_kp'):
        _on_worker(_oracle_prepare)
    elif mode == 'estimate':
        _estimator_load(weights, config)
    elif mode == 'smolvla':
        _smolvla_load(weights)

def make_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner:
    if mode == 'hold':
        return HoldPlanner()
    if mode == 'oracle':
        return _on_worker(OraclePlanner.start, obs)
    if mode == 'estimate':
        return EstimatePlanner.start(obs, config)
    if mode == 'smolvla':
        return SmolVLAPlanner(obs)
    raise ValueError(f'unknown RC_MODE {mode!r}')

def fallback_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner | None:
    if mode != 'estimate':
        return None
    return _ARM_START(EstimatePlanner, obs, config)

def resume_planner(mode: str, obs: dict[str, Any], config: dict) -> Planner | None:
    return fallback_planner(mode, obs, config)
_ENVS: dict[str, Any] = {}

def _engine_dir() -> Path:
    if os.environ.get('RC_ENGINE_DIR'):
        return Path(os.environ['RC_ENGINE_DIR'])
    for root in (HERE.parent.parent, HERE.parent):
        p = root / 'third_party' / 'reality-check-contestants' / 'engine'
        if (p / 'rc_engine').is_dir():
            return p
    raise RuntimeError('oracle mode needs the engine: set RC_ENGINE_DIR to the folder holding rc_engine/')

def _oracle_prepare() -> None:
    eng = str(_engine_dir())
    if eng not in sys.path:
        sys.path.insert(0, eng)
    try:
        from rc_engine.tasks import tabletop
    except ImportError as exc:
        raise RuntimeError(f'oracle mode needs rc_engine from {eng}: {exc}') from exc
    for name in [t for t in os.environ.get('RC_ORACLE_TASKS', '').split(',') if t]:
        _shadow_env(name)
    _log(f'oracle: engine {eng}, shadow envs {sorted(_ENVS)}')

def _shadow_env(task_id: str):
    env = _ENVS.get(task_id)
    if env is None:
        try:
            from rc_engine.tasks.tabletop import TabletopEnv
        except ImportError as exc:
            raise RuntimeError(f'oracle mode needs rc_engine: {exc}') from exc
        t0 = time.monotonic()
        env = TabletopEnv(task_id)
        _ENVS[task_id] = env
        _log(f'oracle: built shadow env {task_id} in {time.monotonic() - t0:.1f} s')
    return env

def _expert_class():
    for root in (HERE.parent, HERE.parent.parent):
        d = root / 'data'
        if (d / 'scene.py').is_file() and str(d) not in sys.path:
            sys.path.append(str(d))
            break
    try:
        from data.expert import Expert
    except ImportError as exc:
        raise RuntimeError(f'data/expert.py is not importable: {exc}') from exc
    return Expert

def _match_shadow(obs: dict[str, Any]):
    hinted = _hinted_shadow()
    if hinted is not None:
        return hinted
    env = _shadow_env(obs['task_id'])
    want = {v: decode_jpeg(obs['images'][v]).astype(np.int16) for v in ('left', 'right')}
    seeds = _parse_range(os.environ.get('RC_ORACLE_SEEDS', '0-19'))
    profiles = [p for p in os.environ.get('RC_ORACLE_PROFILES', 'public').split(',') if p]
    best = None
    t0 = time.monotonic()
    env.render = True
    for profile in profiles:
        for seed in seeds:
            raw = env.reset(seed, {'profile': profile})
            err = float(np.mean([np.abs(raw.images[v].astype(np.int16) - want[v]).mean() for v in want]))
            if best is None or err < best[0]:
                best = (err, seed, profile)
            if err < 2.0:
                break
        if best and best[0] < 2.0:
            break
    err, seed, profile = best
    if err >= 2.0:
        raise RuntimeError(f'no candidate seed matches the step-0 images (best {seed}/{profile}: {err:.1f})')
    env.reset(seed, {'profile': profile})
    _log(f"oracle: {obs['task_id']} is seed {seed} ({profile}), image error {err:.2f}, matched in {time.monotonic() - t0:.1f} s")
    return (env, seed, profile)

def _hinted_shadow():
    path = os.environ.get('RC_JUDGE_HINT')
    if not path or not Path(path).is_file():
        return None
    try:
        import json
        hint = json.loads(Path(path).read_text())
        task_id, seed, profile = (str(hint['task_id']), int(hint['seed']), str(hint.get('profile') or 'public'))
        env = _ENVS.get(task_id)
        if env is None:
            from rc_engine.tasks import tabletop
            packs = os.environ.get('RC_TASK_PACKS')
            if task_id in tabletop.PUBLIC_IDS or not packs:
                env = _shadow_env(task_id)
            else:
                entry = json.loads((Path(packs) / f'{task_id}.json').read_text())
                env = _ENVS[task_id] = tabletop.TabletopEnv(tabletop.TableTask.from_pack(entry, Path(packs)))
        if profile == 'eval' and (not _HINT_STATE.get('eval')):
            from rc_engine.tasks import variation
            variation.load_eval_profile(Path(os.environ['RC_TASK_PACKS']))
            _HINT_STATE['eval'] = True
        env.render = True
        env.reset(seed, {'profile': profile})
        _log(f'oracle: judge hint {task_id} seed {seed} ({profile})')
        return (env, seed, profile)
    except Exception as exc:
        _log(f'oracle: judge hint unusable ({exc!r}); matching the step-0 images instead')
        return None
_HINT_STATE: dict[str, bool] = {}

def truth_estimate(env):
    from perception.scene import PartEstimate, SceneEstimate, seat_positions
    fp = env.fixture_pose
    fixture = {'pos': [float(fp.x), float(fp.y), 0.0], 'yaw': float(fp.yaw)}
    task_parts = {tp.name for tp in env.task.parts}
    parts, names = ([], {})
    for name, b in env.part_body.items():
        spec = env._parts[name].part
        pos, R = env.part_pose(name)
        if name not in task_parts and (pos[2] < -0.005 or abs(pos[0]) > 3 or abs(pos[1]) > 3):
            continue
        axis = R[:, 0] if spec.shape == 'bolt' else R[:, 2]
        kps = {'centre': pos.tolist()}
        if spec.shape == 'nut':
            kps['flat'] = (pos + R[:, 0] * 0.5 * spec.across_flats).tolist()
        parts.append(PartEstimate(spec.part_id, pos.tolist(), axis.tolist(), 'truth', 1.0, kps))
        names[name] = spec.part_id
    targets = [{'kit_id': names[g.part], 'seat': g.seat, 'conf': 1.0} for g in env.task.goals if g.part in names]
    return SceneEstimate(fixture, parts, seat_positions(fixture), {}, targets)
_LABELERS: dict[int, Any] = {}

def truth_keypoint_estimate(env, obs: dict[str, Any]):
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
    noise = float(os.environ.get('RC_KP_NOISE', '0'))
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind, data in (('start', env.data), ('goal', env._goal_data)):
            folder = Path(tmp) / kind
            gl.write_sample(folder, env, data, lab, {'kind': kind})
            labels = json.loads((folder / 'labels.json').read_text())
            cams = {v: Camera.from_label(c) for v, c in labels['cameras'].items()}
            dets = detections(labels, cams, rng, noise, noise)
            out.append(dets)
    return scene_from_detections(out[0], out[1], obs['proprio']['joint_pos'])

class OraclePlanner:
    closed_loop = False

    def __init__(self, env, seed: int, profile: str) -> None:
        self.env, self.seed, self.profile = (env, seed, profile)
        self.gen = _expert_class()(env).actions()
        self.done = False
        self.qpos_after: list[np.ndarray] = []

    @classmethod
    def start(cls, obs: dict[str, Any]) -> 'OraclePlanner':
        env, seed, profile = _match_shadow(obs)
        env.render = False
        return cls(env, seed, profile)

    def produce(self, n: int, obs: dict | None=None) -> list[dict]:
        return _on_worker(self._produce, n)

    def _produce(self, n: int) -> list[dict]:
        try:
            from rc_engine.schema import JointDelta
        except ImportError as exc:
            raise RuntimeError(f'oracle mode needs rc_engine: {exc}') from exc
        out = []
        while len(out) < n and (not self.done):
            a = next(self.gen)
            a = {'values': [float(v) for v in a['values']], 'gripper': float(a['gripper'])}
            res = self.env.step(JointDelta(tuple(a['values']), a['gripper']))
            out.append(a)
            self.qpos_after.append(self.env.data.qpos[:6].copy())
            if res.done:
                self.done = True
                _log(f"oracle: shadow episode done at step {self.env.step_count}, success {res.success}, score {res.score:.2f}, protective_stop {getattr(self.env, 'protective_stop', None)}")
        return out
_ESTIMATOR: Any = None
_DETECTOR = 'classical'

def _estimator_load(weights: Path, config: dict | None=None) -> None:
    global _ESTIMATOR, _DETECTOR
    root = weights / 'perception' if (weights / 'perception' / 'config.json').is_file() else weights
    has_net = (root / 'config.json').is_file() and (root / 'model.safetensors').is_file()
    want = (os.environ.get('RC_DETECTOR') or str((config or {}).get('detector') or '')).lower()
    w3joe = (weights / 'w3joe' / 'detector.pt').is_file()
    _DETECTOR = want or ('network' if has_net else 'classical+w3joe' if w3joe else 'classical')
    strict = os.environ.get('RC_STRICT_DETECTOR') == '1' or bool((config or {}).get('strict_detector'))
    if not _DETECTOR.startswith('classical'):
        why = None
        try:
            from perception.estimator import Estimator
            t0 = time.monotonic()
            _ESTIMATOR = Estimator(root)
            _log(f'estimate: keypoint network loaded from {root} in {time.monotonic() - t0:.1f} s')
            return
        except ImportError as exc:
            why = f'perception.estimator not importable ({exc})'
        except Exception as exc:
            why = f'keypoint network failed to load from {root} ({exc!r})'
        if strict:
            raise RuntimeError(f'detector {_DETECTOR!r} requested and strict: {why}')
        _log(f'!!! DETECTOR FALLBACK: {_DETECTOR!r} requested, {why}; using the classical detector instead !!!')
        _DETECTOR = 'classical+w3joe' if w3joe else 'classical'
    os.environ['RC_DETECTOR'] = _DETECTOR
    try:
        import perception.classical
    except ImportError as exc:
        if strict:
            raise RuntimeError(f'classical detector not importable: {exc}') from exc
        _log(f'!!! NO DETECTOR: perception.classical is not importable ({exc}); EVERY EPISODE WILL HOLD !!!')
        _DETECTOR = 'none'
        return
    _log(f'estimate: detector {_DETECTOR}')
    if _DETECTOR == 'classical+w3joe':
        t0 = time.monotonic()
        try:
            from perception.w3joe_detector import warmup
            _log(f'estimate: w3joe detector warm {warmup()} in {time.monotonic() - t0:.1f} s')
        except Exception as exc:
            if strict:
                raise RuntimeError(f'w3joe detector failed to load: {exc!r}') from exc
            _log(f'!!! DETECTOR FALLBACK: w3joe warmup failed ({exc!r}); classical classes only !!!')

def live() -> str:
    return _DETECTOR
WARM_OBS = HERE / 'warm_obs'

def _warm_obs() -> dict:

    def jpg(name: str) -> str:
        f = WARM_OBS / f'{name}.jpg'
        if f.is_file():
            return base64.b64encode(f.read_bytes()).decode()
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', (640, 360), (60, 50, 45)).save(buf, format='JPEG')
        return base64.b64encode(buf.getvalue()).decode()
    views = ('wrist', 'left', 'right')
    return {'schema_version': 3, 'episode_id': 'load-warm-up', 'step': 0, 'task_id': 'warm-up', 'instruction': 'Set the bolt down in the tray.', 'images': {v: jpg(v) for v in views}, 'goal': {v: jpg(f'goal-{v}') for v in views}, 'proprio': {'joint_pos': [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307], 'joint_vel': [0.0] * 6, 'gripper': 0.9968, 'ee_pos': [0.5254, -0.0664, 0.3974], 'ee_quat': [0.0, 0.0, 1.0, 0.0]}}

def warm_up(mode: str, config: dict) -> None:
    if mode != 'estimate' or _DETECTOR == 'none' or os.environ.get('RC_SCENE_SOURCE') or (os.environ.get('RC_WARM_UP', '1') == '0'):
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
            except Exception as exc:
                _log(f'warm-up: no plan for the stored frame ({exc!r})')
        _log(f'warm-up: scene estimate + twin plan ({n} actions) in {time.monotonic() - t0:.1f} s')
    except Exception as exc:
        _log(f'warm-up failed ({exc!r}); the first episode will answer slower')

def estimate_scene(obs: dict[str, Any]):
    if _DETECTOR.startswith('classical'):
        try:
            from perception.estimator import estimate_classical
        except ImportError as exc:
            raise RuntimeError(f'perception.estimator is not importable: {exc}') from exc
        return with_text_goals(estimate_classical(obs), obs)
    return None if _ESTIMATOR is None else with_text_goals(_ESTIMATOR.estimate(obs), obs)
PLAN_ON_GOALS = False

def text_targets(parts: list, instruction: str | None, tray_xy=None, fixture_xy=None) -> list[dict]:
    import re
    from perception.goals_text import UNRESOLVED_ON, Part, goals_from_text, support_guess
    found = []
    for i, p in enumerate(parts):
        m = re.match('(bolt|nut|washer)_m(\\d+)', str(p.kit_id))
        if m:
            found.append(Part(str(i), m.group(1), int(m.group(2)), tuple(np.asarray(p.pos, float)[:2]), getattr(p, 'state', '')))
    out = []
    for g in goals_from_text(instruction or '', found, tray_xy=tray_xy, fixture_xy=fixture_xy):
        if not g.seat and (not (g.on and PLAN_ON_GOALS)):
            continue
        t = {'kit_id': parts[int(g.part)].kit_id, 'seat': g.seat, 'conf': 1.0, 'source': 'text', 'pose': g.pose, 'on': '', 'part_index': int(g.part)}
        if g.on == UNRESOLVED_ON:
            t.update(on=support_guess(found[[f.pid for f in found].index(g.part)].size), on_kind='bolt', on_unresolved=True)
        elif g.on:
            t.update(on=parts[int(g.on)].kit_id, on_index=int(g.on))
        out.append(t)
    return out

def with_text_goals(scene, obs: dict[str, Any]):
    if scene is None or os.environ.get('RC_TEXT_GOALS', '1') == '0':
        return scene
    instruction = obs.get('instruction') or ''
    image = [dict(t) for t in scene.targets or []]
    try:
        _relabel_missing_kind(scene.parts, instruction)
        tray = (getattr(scene, 'seats', None) or {}).get('tray')
        fixture = getattr(scene, 'fixture', None) or {}
        fixture_xy = None if fixture.get('nominal') or fixture.get('real_fallback') else fixture.get('pos')
        text = text_targets(scene.parts, instruction, tray_xy=tray[:2] if tray else None, fixture_xy=fixture_xy)
    except Exception as exc:
        _log(f'text goals failed ({exc!r}); keeping the goal-image targets')
        return scene
    scene.image_targets = image
    scene.reread_goals = lambda parts: read_goals(parts, image, instruction, tray_xy=tray[:2] if tray else None, fixture_xy=fixture_xy)
    if not text and os.environ.get('RC_ORDER_VIEWS', '1') != '0':
        scene.targets = _order_like_text(list(scene.targets or []), instruction, scene.parts)
    if text:
        text = _which_part_from_image(text, scene.targets, instruction, scene.parts)
        text = _views_win_where(text, scene.targets, instruction, scene.parts)
        text = _keep_image_seats(text, scene.targets, instruction, scene.parts)
        if os.environ.get('RC_ORDER_VIEWS', '1') != '0':
            text = _order_like_text(text, instruction, scene.parts, [t.get('kit_id') for t in scene.targets or []])
        _log(f"text goals {[(t['kit_id'], t['seat']) for t in text]} replace image targets {[(t['kit_id'], t['seat']) for t in scene.targets]}")
        scene.targets = text
    return scene

def read_goals(parts: list, image: list[dict], instruction: str, tray_xy=None, fixture_xy=None) -> list[dict]:
    _relabel_missing_kind(parts, instruction)
    text = text_targets(parts, instruction, tray_xy=tray_xy, fixture_xy=fixture_xy)
    if not text:
        return _seats_from_views(parts, image, instruction)
    text = _views_win_where(_which_part_from_image(text, image, instruction, parts), image, instruction, parts)
    text = _keep_image_seats(text, image, instruction, parts)
    if os.environ.get('RC_ORDER_VIEWS', '1') != '0':
        text = _order_like_text(text, instruction, parts, [t.get('kit_id') for t in image])
    return text

def _seats_from_views(parts: list, image: list[dict], instruction: str) -> list[dict]:
    import re
    named = {k for k in ('bolt', 'nut', 'washer') if re.search(f'\\b{k}s?\\b', instruction.lower())}
    kind = lambda k: str(k).split('_')[0]
    out = [dict(t) for t in image]
    detected = [p.kit_id for p in parts]
    taken = {str(t.get('kit_id')) for t in out if any((str(p.kit_id) == str(t.get('kit_id')) for p in parts))}
    for t in out:
        kit = str(t.get('kit_id'))
        if kit in taken or kind(kit) not in named:
            continue
        free = [i for i, p in enumerate(parts) if kind(p.kit_id) == kind(kit) and str(p.kit_id) not in taken]
        if len(free) == 1:
            p = parts[free[0]]
            m_part, m_seat = (re.search('_m(\\d+)', str(p.kit_id)), re.search('_m(\\d+)', str(t.get('seat') or '')))
            if kind(kit) in ('bolt', 'nut') and str(t.get('seat') or '').split('_')[0] in ('bore', 'hex') and m_part and m_seat and (int(m_part.group(1)) > int(m_seat.group(1))):
                _log(f"goal views: {kit} -> {t.get('seat')}; the instruction's {kind(kit)} was read as {p.kit_id}, too big for that seat: relabelled {kit}")
                p.kit_id = kit
            else:
                _log(f"goal views: {kit} -> {t.get('seat')}, no such part: the instruction's {kind(kit)} is {p.kit_id}")
            t.update(kit_id=p.kit_id, part_index=free[0], source='views seat')
            taken.add(str(p.kit_id))
    return _order_like_text(out, instruction, parts, [*(t.get('kit_id') for t in image), *detected])
_SEAT_NAMED = __import__('re').compile('\\bm\\s*\\d+\\b|\\b(larg|small|big|middle|medium|tin|wid|narrow)\\w*\\s+(?:\\w+\\s+)?(hole|bore|pocket|opening|socket)\\b', __import__('re').I)

def _views_win_where(text: list[dict], image: list[dict], instruction: str, parts: list | None=None) -> list[dict]:
    if os.environ.get('RC_VIEWS_WIN_WHERE', '1') == '0' or not text or (not image) or _SEAT_NAMED.search(instruction or ''):
        return text
    kind = lambda k: str(k).split('_')[0]
    out = [dict(t) for t in text]
    views = [i for i in image if float(i.get('conf', 0)) >= 1.0 and str(i.get('seat') or '').split('_')[0] in ('bore', 'hex') and (kind(i.get('kit_id')) in ('bolt', 'nut'))]
    used = set()
    for t in out:
        seat, k = (str(t.get('seat') or ''), kind(t.get('kit_id')))
        if k not in ('bolt', 'nut') or seat.split('_')[0] not in ('bore', 'hex'):
            continue
        if any((kind(v['kit_id']) == k and v['seat'] == seat for v in views)):
            continue
        i0 = t.get('part_index')
        if parts is not None and i0 is not None and (0 <= int(i0) < len(parts)) and getattr(parts[int(i0)], 'confirmed', False):
            continue
        taken = {str(o.get('seat')) for o in out}
        cands = [v for v in views if kind(v['kit_id']) == k and v['seat'].split('_')[0] == seat.split('_')[0] and (v['seat'] not in taken) and (v['seat'] not in used)]
        if len(cands) != 1:
            if cands:
                _log(f"goal views: {t['kit_id']} -> {seat} disagrees, {len(cands)} view seats: text kept")
            continue
        v = cands[0]
        used.add(v['seat'])
        idx = t.get('part_index')
        if parts is not None and idx is not None and (0 <= int(idx) < len(parts)):
            kit = parts[int(idx)].kit_id
            if kit == t['kit_id'] and kit != v['kit_id'] and (seat.split('_')[-1] == kit.split('_')[-1].split('x')[0]) and any((i.get('kit_id') == kit and i.get('seat') == seat for i in image)):
                continue
        _log(f"goal views win on where: {t['kit_id']} -> {seat} becomes {v['kit_id']} -> {v['seat']} (the instruction names no seat; the detected size was likely one off)")
        for o in out:
            if o is not t and kind(o.get('kit_id')) == 'washer' and (str(o.get('seat')) == seat):
                o['seat'] = v['seat']
        if parts is not None and idx is not None and (0 <= int(idx) < len(parts)) and (not any((str(p.kit_id) == v['kit_id'] for j, p in enumerate(parts) if j != int(idx)))):
            _log(f"part {idx} relabelled {parts[int(idx)].kit_id} -> {v['kit_id']} (the goal views' class there)")
            parts[int(idx)].kit_id = v['kit_id']
            t['kit_id'] = v['kit_id']
            for o in out:
                if o.get('on_index') == idx:
                    o['on'] = v['kit_id']
        t['seat'] = v['seat']
        t['where'] = 'goal views'
    for t in out:
        seat = str(t.get('seat') or '')
        if kind(t.get('kit_id')) != 'washer' or t.get('on') or (not seat.startswith('bore_')):
            continue
        if any((o is not t and str(o.get('seat')) == seat for o in out)):
            continue
        shown = [i for i in image if float(i.get('conf', 0)) >= 1.0 and kind(i.get('kit_id')) == 'washer' and str(i.get('seat') or '').startswith('bore_')]
        if any((v['seat'] == seat for v in shown)):
            continue
        taken = {str(o.get('seat')) for o in out if o is not t and kind(o.get('kit_id')) == 'washer'}
        cands = [v for v in shown if v['seat'] not in taken and v['seat'] not in used]
        if len(cands) != 1:
            continue
        used.add(cands[0]['seat'])
        _log(f"goal views win on where: {t['kit_id']} -> {seat} becomes -> {cands[0]['seat']} (the hole was named by another part's size, likely read one off)")
        t['seat'], t['where'] = (cands[0]['seat'], 'goal views')
    return out
_TRAY_MOVE = re.compile('(?:put|place|drop|carry|move|set) (?:the |a )?(bolt|nut|washer) (?:over to|to|into|inside|in|onto|on) the tray')
_PICK_THEN_MOVE = re.compile('\\bpick up (?:the |a )?(bolt|nut|washer) and (put|place|drop|carry|move|set) it\\b')

def _explicit_tray_moves(goals: list[dict], instruction: str, parts: list) -> bool:
    if not goals or any((g.get('seat') != 'tray' for g in goals)):
        return False
    sentence = ' '.join(instruction.lower().split()).rstrip('.')
    sentence, pickups = _PICK_THEN_MOVE.subn('\\2 the \\1', sentence)
    clauses = re.split('(?:,? (?:and then|and|then) |[.;] )', sentence)
    if len(clauses) != len(goals):
        return False
    for clause, goal in zip(clauses, goals):
        move = _TRAY_MOVE.fullmatch(clause)
        if not move:
            return False
        matches = [p for p in parts if p.kit_id.startswith(move[1] + '_')]
        if len(matches) != 1 or matches[0].kit_id != goal.get('kit_id'):
            return False
        if pickups and getattr(matches[0], 'text_relabelled', False):
            return False
    return True

def _keep_image_seats(text: list[dict], image: list[dict], instruction: str='', parts=None) -> list[dict]:
    out = [dict(t) for t in text]
    if parts is not None and _explicit_tray_moves(out, instruction or '', parts):
        return out
    for i in image or []:
        seat, kit = (str(i.get('seat') or ''), i.get('kit_id'))
        if not seat or seat == 'tray' or float(i.get('conf', 0)) < 1.0:
            continue
        if any((t['kit_id'] == kit and t['seat'] == seat for t in out)):
            continue
        clash = next((t for t in out if t['kit_id'] == kit and t['seat'] == 'tray'), None)
        if clash is not None:
            _log(f'text goal {kit} -> tray overruled by the goal views: {kit} -> {seat}')
            clash['seat'] = seat
        elif not any((t['seat'] == seat for t in out)) and (not any((t['kit_id'] == kit for t in out))) and _text_short_of(out, kit, instruction):
            at = _place_in_text_order(out, kit, instruction, parts)
            _log(f'goal views add {kit} -> {seat}, which the text missed (goal {at + 1} of {len(out) + 1})')
            out.insert(at, {'kit_id': kit, 'seat': seat, 'conf': float(i.get('conf', 1.0)), 'source': 'image'})
        else:
            _log(f'goal views suggest {kit} -> {seat}, which the text does not name: not added')
    return out
_GOAL_KITS = ('bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100', 'nut_m24', 'nut_m30', 'nut_m36', 'washer_m33')

def _order_like_text(targets: list[dict], instruction: str, parts=None, shown=()) -> list[dict]:
    if len(targets or []) < 2 or not instruction or os.environ.get('RC_ORDER_VIEWS', '1') == '0':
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
        seats = [str(t.get('seat') or '') for t in targets]

        def fits(goals: list) -> bool:
            return len(goals) >= 2 and all((g['seat'] in seats for g in goals))
        add([*shown, *(t.get('kit_id') for t in targets)])
        parsed = text_targets(stand_ins, instruction)
        if not fits(parsed) or len(parsed) < len(targets):
            named = {k for k in ('bolt', 'nut', 'washer') if re.search(f'\\b{k}s?\\b', instruction.lower())}
            add([k for k in _GOAL_KITS if k.split('_')[0] in named])
            again = text_targets(stand_ins, instruction)
            if fits(again) and (not fits(parsed) or len(again) > len(parsed)):
                parsed = again
        if not fits(parsed):
            return targets
        trays = sum((1 for g in parsed if g['seat'] == 'tray'))

        def place(t: dict) -> int:
            kit, seat = (t.get('kit_id'), str(t.get('seat') or ''))
            tests = (lambda g: g['kit_id'] == kit and g['seat'] == seat, lambda g: bool(seat) and (seat != 'tray' or trays == 1) and (g['seat'] == seat), lambda g: g['kit_id'] == kit)
            for test in tests:
                at = next((k for k, g in enumerate(parsed) if test(g)), None)
                if at is not None:
                    return at
            return len(parsed)
        order = sorted(range(len(targets)), key=lambda k: (place(targets[k]), k))
        if order != list(range(len(targets))):
            _log(f"goal views' goals put in the instruction's order: {[(targets[k].get('kit_id'), targets[k].get('seat')) for k in order]}")
        return [targets[k] for k in order]
    except Exception as exc:
        _log(f"instruction order not read for the goal views' goals ({exc!r})")
        return targets

def _place_in_text_order(goals: list[dict], kit: str, instruction: str, parts) -> int:
    if parts is None or not goals or (not instruction) or (os.environ.get('RC_ORDER_VIEWS', '1') == '0'):
        return len(goals)
    try:
        from types import SimpleNamespace
        stand_in = SimpleNamespace(kit_id=kit, pos=[0.7, -0.2, 0.0])
        again = text_targets(list(parts) + [stand_in], instruction)
        mine = next((k for k, t in enumerate(again) if t.get('part_index') == len(parts)), None)
        if mine is None:
            return len(goals)
        before = {t.get('part_index') for t in again[:mine]}
        at = 0
        for k, g in enumerate(goals):
            if g.get('part_index') is not None and g.get('part_index') in before:
                at = k + 1
        return at
    except Exception as exc:
        _log(f'order of the added goal not read ({exc!r}); added last')
        return len(goals)

def _text_short_of(goals: list[dict], kit: str, instruction: str) -> bool:
    mode = os.environ.get('RC_IMAGE_ADD_GOALS', '')
    if mode in ('0', '1'):
        return mode == '1'
    import re
    kind = str(kit).split('_')[0]
    try:
        from perception.goals_text import _normalise, _strip_negations
        text = _strip_negations(_normalise(instruction))
    except Exception:
        text = (instruction or '').lower()
    if not re.search(f'\\b{kind}s?\\b', text):
        return False
    text = re.sub(f'\\b(?:smaller|larger|smallest|largest) of (?:the )?(?:two|three) {kind}s\\b', kind, text)
    words = {'both': 2, 'two': 2, 'three': 3, 'pair': 2}
    plural = re.findall(f'\\b(both|two|three|pair of|all|every|each)?\\s*(?:the\\s+|of the\\s+)?(?:\\w+\\s+)?{kind}s\\b', text)
    mentioned = len(re.findall(f'\\b{kind}\\b', text))
    for q in plural:
        mentioned += words.get(q.split()[0] if q else '', 2)
    resolved = sum((1 for g in goals if str(g.get('kit_id', '')).split('_')[0] == kind))
    return resolved < mentioned

def _relabel_missing_kind(parts: list, instruction: str) -> None:
    import re
    text = instruction.lower()
    named = {k for k in ('bolt', 'nut', 'washer') if re.search(f'\\b{k}s?\\b', text)}
    kind = lambda p: str(p.kit_id).split('_')[0]
    width = {'nut_m12': 18, 'nut_m16': 24, 'nut_m20': 30, 'nut_m24': 36, 'nut_m30': 46, 'nut_m36': 55, 'washer_m12': 24, 'washer_m16': 30, 'washer_m20': 37, 'washer_m33': 60}
    for want, other in (('nut', 'washer'), ('washer', 'nut')):
        if want not in named or other in named or any((kind(p) == want for p in parts)):
            continue
        cands = [p for p in parts if kind(p) == other and p.kit_id in width and (not getattr(p, 'confirmed', False))]
        if not cands:
            continue
        p = max(cands, key=lambda q: width[q.kit_id])
        new = min((k for k in width if k.startswith(want + '_')), key=lambda k: abs(width[k] - width[p.kit_id]))
        _log(f'text names a {want}, the detector saw none: {p.kit_id} relabelled {new}')
        p.kit_id = new
        p.text_relabelled = True
_QUALIFIED = __import__('re').compile('\\b(small|short|larg|big|long|middle|medium|both|two|all|each|every|nearer|closer|farther|further|other)', __import__('re').I)

def _which_part_from_image(text: list[dict], image: list[dict], instruction: str, parts: list) -> list[dict]:
    import re
    here = {str(p.kit_id) for p in parts}
    image = [i for i in image or [] if str(i.get('kit_id')) in here]
    out, used = ([], set())
    for t in text:
        m = re.match('(bolt|nut|washer)_m(\\d+)', str(t['kit_id']))
        t = dict(t)
        if m and (not re.search(f'\\bm\\s*{m.group(2)}\\b', instruction, re.I)) and (not _QUALIFIED.search(instruction)):
            alt = next((i for i in image or [] if i.get('seat') == t['seat'] and i.get('kit_id') != t['kit_id'] and str(i.get('kit_id', '')).startswith(m.group(1) + '_') and (i['kit_id'] not in used)), None)
            same = any((i.get('seat') == t['seat'] and i.get('kit_id') == t['kit_id'] for i in image or []))
            if alt is not None and (not same):
                _log(f"text goal {t['kit_id']} -> {t['seat']}: size not named, goal views show {alt['kit_id']}")
                t['kit_id'] = alt['kit_id']
                t.pop('part_index', None)
        used.add(t['kit_id'])
        out.append(t)
    return out

class EstimatePlanner:

    @classmethod
    def start(cls, obs: dict[str, Any], config: dict) -> Planner:
        t0 = time.monotonic()
        source = os.environ.get('RC_SCENE_SOURCE')
        if source in ('truth', 'truth_kp'):
            env, _, _ = _on_worker(_match_shadow, obs)
            scene = _on_worker(truth_estimate, env) if source == 'truth' else _on_worker(truth_keypoint_estimate, env, obs)
        else:
            scene = estimate_scene(obs)
        if scene is None:
            return HoldPlanner()
        parts = [(p.kit_id, round(float(getattr(p, 'conf', 1.0) or 0.0), 2), getattr(p, 'state', '')) for p in scene.parts]
        _log(f'estimate: scene in {time.monotonic() - t0:.2f} s: fixture {scene.fixture}, parts {parts}, targets {scene.targets}'[:900])
        scene.estimate_again = estimate_scene
        scene.estimator = _ESTIMATOR
        try:
            from perception.twin import TwinPlanner
        except ImportError as exc:
            raise RuntimeError(f'perception.twin is not importable: {exc}') from exc
        if os.environ.get('RC_GRASP_RETRY', '0') == '1':
            try:
                from perception.grasp_check import RetryTwinPlanner
            except ImportError as exc:
                _log(f'estimate: perception.grasp_check not importable ({exc}); no grasp retry')
            else:
                return RetryTwinPlanner(obs, scene)
        return TwinPlanner(obs, scene, resume=bool(obs.get('_resume')))
_ARM_START = EstimatePlanner.start.__func__
_VLA: dict[str, Any] = {}
VLA_ROWS = int(os.environ.get('RC_VLA_ROWS', '16'))

def detect_mode(weights: Path) -> str | None:
    try:
        import json
        return 'smolvla' if json.loads((weights / 'config.json').read_text()).get('type') == 'smolvla' else None
    except Exception:
        return None

def _smolvla_load(weights: Path) -> None:
    try:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    except ImportError as exc:
        _log(f'smolvla: lerobot/torch not importable ({exc}); episodes will hold')
        return
    t0 = time.monotonic()
    try:
        cfg = PreTrainedConfig.from_pretrained(str(weights))
        backbone = weights / 'SmolVLM2-500M-Video-Instruct'
        if backbone.is_dir():
            cfg.vlm_model_name = str(backbone)
        device = os.environ.get('RC_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        cfg.device = device
        policy = get_policy_class(cfg.type).from_pretrained(str(weights), config=cfg)
        policy.eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(weights), preprocessor_overrides={'device_processor': {'device': device}})
        pc = policy.config
        visual = [k for k, f in pc.input_features.items() if f.type.name == 'VISUAL']
        state_key = next((k for k, f in pc.input_features.items() if f.type.name == 'STATE'), None)
        _VLA.update(policy=policy, pre=pre, post=post, cfg=pc, visual=visual, state_key=state_key, state_dim=pc.input_features[state_key].shape[0] if state_key else 0, device=device)
    except Exception as exc:
        _log(f'smolvla: failed to load from {weights} ({exc!r}); episodes will hold')
        _VLA.clear()
        return
    _log(f'smolvla: loaded on {device}, cameras {visual}, state {state_key} in {time.monotonic() - t0:.1f} s')
    try:
        _on_worker(_smolvla_chunk, _dummy_obs())
    except Exception as exc:
        _log(f'smolvla: warmup failed ({exc!r})')

def _dummy_obs() -> dict:
    import base64 as b64
    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGB', (640, 360)).save(buf, format='JPEG')
    jpg = b64.b64encode(buf.getvalue()).decode()
    return {'images': {v: jpg for v in ('wrist', 'left', 'right')}, 'instruction': 'warm up', 'proprio': {'joint_pos': [0.0] * 6, 'gripper': 1.0}}

def _smolvla_chunk(obs: dict) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    v = _VLA
    pc = v['cfg']
    images = obs['images']
    frame: dict[str, Any] = {}
    for key, view in zip(v['visual'], ('wrist', 'left', 'right')):
        t = torch.from_numpy(np.ascontiguousarray(decode_jpeg(images[view]).astype(np.float32).transpose(2, 0, 1) / 255.0))
        shape = tuple(pc.input_features[key].shape)
        if tuple(t.shape[1:]) != shape[1:]:
            t = F.interpolate(t[None], size=shape[1:], mode='bilinear', align_corners=False)[0]
        frame[key] = t
    if v['state_key']:
        p = obs['proprio']
        state = [float(x) for x in p['joint_pos'][:6]] + [0.8 * float(p.get('gripper', 1.0))]
        state = (state + [0.0] * v['state_dim'])[:v['state_dim']]
        frame[v['state_key']] = torch.tensor(state, dtype=torch.float32)
    text = obs.get('instruction')
    frame['task'] = text if isinstance(text, str) and text.strip() else 'move the arm'
    with torch.inference_mode():
        batch = v['pre'](frame)
        chunk = v['policy'].predict_action_chunk(batch)
        try:
            chunk = v['post'](chunk)
        except Exception:
            chunk = torch.stack([torch.as_tensor(v['post'](chunk[:, i])) for i in range(chunk.shape[1])], dim=1)
    arr = torch.as_tensor(chunk).detach().float().cpu().numpy()
    arr = arr.reshape(-1, arr.shape[-1])
    return np.nan_to_num(arr[:, :7])

class SmolVLAPlanner:
    closed_loop = True

    def __init__(self, obs: dict) -> None:
        if not _VLA:
            raise RuntimeError('smolvla is not loaded')
        self.done = False
        self.target = np.asarray(obs['proprio']['joint_pos'], float).copy()

    def produce(self, n: int, obs: dict | None=None) -> list[dict]:
        if obs is None:
            return []
        rows = _on_worker(_smolvla_chunk, obs)[:min(n, VLA_ROWS)]
        out = []
        for row in rows:
            delta = np.clip(row[:6] - self.target, -0.049, 0.049)
            self.target = self.target + delta
            out.append({'values': delta.tolist(), 'gripper': float(np.clip(row[6] / 0.8, 0.0, 1.0))})
        return out
_start_before_twin = EstimatePlanner.start.__func__

def _twin_start(cls, obs: dict[str, Any], config: dict) -> Planner:
    if (os.environ.get('RC_TWIN') or str((config or {}).get('twin') or '') or 'engine').lower() != 'engine':
        return _start_before_twin(cls, obs, config)
    for key, env in (('motion', 'RC_MOTION'), ('look', 'RC_TWIN_LOOK')):
        if (config or {}).get(key) is not None:
            os.environ.setdefault(env, str(config[key]))
    global PLAN_ON_GOALS
    PLAN_ON_GOALS = True
    t0 = time.monotonic()
    scene = estimate_scene(obs)
    if scene is None:
        return HoldPlanner()
    _log(f'estimate: scene in {time.monotonic() - t0:.2f} s: fixture {scene.fixture}, {len(scene.parts)} parts, targets {scene.targets}'[:600])
    try:
        from perception.engine_twin import EngineTwinPlanner
        return EngineTwinPlanner(obs, scene, estimate=estimate_scene)
    except Exception as exc:
        _log(f'ENGINE TWIN NOT USED ({exc!r}): falling back to the arm-only twin for this episode')
    try:
        from perception.twin import TwinPlanner
        return TwinPlanner(obs, scene)
    except Exception as exc:
        _log(f'arm-only twin failed too ({exc!r}); its own start path decides')
        return _start_before_twin(cls, obs, config)
EstimatePlanner.start = classmethod(_twin_start)
