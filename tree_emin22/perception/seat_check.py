from __future__ import annotations
import dataclasses
import math
import os
from types import SimpleNamespace
import numpy as np
MAX_REDO = int(os.environ.get('RC_TWIN_VERIFY_ALL_MAX', '2'))
POS_MARGIN = 0.004
TILT_MARGIN = math.radians(25.0)
AUDIT_LAST_STEP = int(os.environ.get('RC_TWIN_AUDIT_LAST_STEP', '950'))
REDO_LAST_STEP = int(os.environ.get('RC_TWIN_REDO_LAST_STEP', '1000'))
WIDE = 0.09

def _log(msg: str) -> None:
    print(f'[seat-check] {msg}', flush=True)

def mode() -> str:
    v = os.environ.get('RC_TWIN_VERIFY_ALL', '0').strip().lower()
    return 'all' if v in ('1', 'true', 'on', 'yes', 'all') else 'audit' if v == 'audit' else 'off'

def enabled() -> bool:
    return mode() != 'off'

def _shape(planner, name: str) -> str:
    return planner.twin.env.task.part(name).part.shape

def _pocket_goal(planner, goal) -> bool:
    return bool(goal.seat and goal.seat != 'tray' and (not goal.on) and (_shape(planner, goal.part) in ('nut', 'washer')))

def _judge_steps(planner) -> int:
    return int(planner.steps + planner.offset)

def _dims(part) -> dict:
    return dict(shape=part.shape, across_flats=part.across_flats, thickness=part.thickness, length=part.length, head_height=part.head_height, outer_diameter=getattr(part, 'outer_diameter', 0.0))

def _expected(planner, goal) -> tuple[np.ndarray, float, str]:
    env = planner.twin.env
    part = env.task.part(goal.part).part
    if not goal.seat:
        under = env.bolt_points(goal.on)['under_head']
        return (np.asarray(under, float), float(under[2]), '')
    seat = env.seats[goal.seat]
    if seat.kind == 'tray':
        slot, count = env._tray_slots().get(goal.part, (0, 1))
        pos, _q = env.seated_pose(goal, slot, count)
        return (np.asarray(pos, float), float(seat.floor_z), 'standing' if goal.pose == 'standing' else '')
    if part.shape == 'bolt':
        return (np.array([seat.xy[0], seat.xy[1], seat.top_z]), float(seat.top_z), 'standing')
    return (np.array([seat.xy[0], seat.xy[1], seat.top_z]), float(seat.top_z), '')

def _measure(planner, obs: dict, goal, at: np.ndarray, z_base: float, state: str) -> dict | None:
    from perception.estimator import decode_image
    from perception.wrist_look import _size_error, measure_part
    env = planner.twin.env
    part = env.task.part(goal.part).part
    dims = _dims(part)
    rgb = decode_image(obs['images']['wrist'])
    q = obs['proprio']['joint_pos']
    why: list = []
    kit = planner.twin.kit_of[goal.part]
    _, rot = env.part_pose(goal.part)
    hint = rot[:, 0] if part.shape == 'bolt' else None
    m = measure_part(rgb, q, kit, dims, at[:2], state, axis_hint=hint, why=why, max_shift=0.03, z_base=z_base)
    if m is not None:
        m['where'] = 'seat'
        return m
    w = measure_part(rgb, q, kit, dims, at[:2], '', axis_hint=hint, why=why, max_shift=WIDE, z_base=0.0)
    if w is not None and 'kit_id' not in w and (_size_error(w, dims) <= 0.12):
        w['where'] = 'table'
        return w
    _log(f"action {planner.steps}: {goal.part}: not seen ({'; '.join(map(str, why[-2:]))})")
    return None

def _pose_for(planner, goal, m: dict, expect_state: str) -> tuple[np.ndarray, np.ndarray]:
    env, tw = (planner.twin.env, planner.twin)
    part = env.task.part(goal.part).part
    xy = np.asarray(m['pos'][:2], float)
    if m.get('where') == 'seat' and (m['state'] == expect_state or (not expect_state and m['state'] in ('flat', 'lying'))):
        if goal.seat and env.seats[goal.seat].kind == 'tray' and (not expect_state):
            from perception.engine_twin import part_start
            pos, quat = part_start(tw.tt, part, SimpleNamespace(pos=list(m['pos']), axis=list(m['axis']), state=m['state'], keypoints={}), tw.fixture)
            return (np.array([xy[0], xy[1], pos[2] + env.seats[goal.seat].floor_z]), np.asarray(quat, float))
        slot, count = env._tray_slots().get(goal.part, (0, 1)) if goal.seat == 'tray' else (0, 1)
        pos, quat = env.seated_pose(goal, slot, count)
        return (np.array([xy[0], xy[1], float(pos[2])]), np.asarray(quat, float))
    from perception.engine_twin import part_start
    pos, quat = part_start(tw.tt, part, SimpleNamespace(pos=list(m['pos']), axis=list(m['axis']), state=m['state'], keypoints={}), tw.fixture)
    return (np.asarray(pos, float), np.asarray(quat, float))

def judge(planner, goal, m: dict, expect_state: str) -> tuple[bool, str, tuple]:
    env, tw = (planner.twin.env, planner.twin)
    pos, quat = _pose_for(planner, goal, m, expect_state)
    d = env.data
    saved = (d.qpos.copy(), d.qvel.copy())
    try:
        tw.move_part(goal.part, pos, quat)
        measures = env.goal_measures(dataclasses.replace(goal, on='') if goal.seat and goal.on else goal)
    finally:
        d.qpos[:], d.qvel[:] = saved
        tw.mj.mj_forward(env.model, d)
        env._refresh_scene_kinematics()
    if measures is None:
        return (False, f"{m['state']} at the {m.get('where')}: fails the untoleranced test (tray / shape / base)", (pos, quat))
    bad = []
    for x in measures:
        what = x.label.rsplit(' ', 1)[-1]
        if what == 'position' and x.err > x.tol + POS_MARGIN:
            bad.append(f'position {1000 * x.err:.1f} mm (tol {1000 * x.tol:.1f})')
        elif what == 'tilt' and x.err > x.tol + TILT_MARGIN:
            bad.append(f'tilt {math.degrees(x.err):.0f} deg')
    return (not bad, ', '.join(bad) or f"{m['state']}, within tolerance", (pos, quat))

def check(planner, goal, why_now: str='placed'):
    from perception.engine_twin import LOOK
    env = planner.twin.env
    counts = planner.__dict__.setdefault('_sc_redo', {})
    if counts.get(goal.part, 0) >= MAX_REDO or _judge_steps(planner) > REDO_LAST_STEP:
        return False
    at, z_base, state = _expected(planner, goal)
    _, rot = planner.expert.fk(env.target)
    if not (yield from planner._look_from_above(at[:2], math.atan2(rot[1, 1], rot[0, 1]))):
        _log(f'action {planner.steps}: {goal.part}: seat not reachable for a look')
        return False
    box: dict = {}
    yield (LOOK, lambda obs: box.update(m=_measure(planner, obs, goal, at, z_base, state)))
    m = box.get('m')
    stats = planner.__dict__.setdefault('_sc_stats', {'looks': 0, 'not_seated': 0, 'unseen': 0})
    stats['looks'] += 1
    if m is None:
        stats['unseen'] += 1
        return False
    ok, why, (pos, quat) = judge(planner, goal, m, state)
    _log(f"action {planner.steps} ({why_now}): {goal.part} -> {goal.seat or 'on ' + goal.on}: {m['state']} at the {m['where']}, {m.get('shift_mm')} mm from the seat: {why} -> {('seated' if ok else 'NOT seated, placing it again')}")
    if ok:
        return False
    stats['not_seated'] += 1
    counts[goal.part] = counts.get(goal.part, 0) + 1
    planner.twin.move_part(goal.part, pos, quat)
    return True

def verify(planner, goal):
    if mode() != 'all' or _pocket_goal(planner, goal):
        return False
    return (yield from check(planner, goal))

def audit(planner):
    if not enabled() or planner.__dict__.get('_sc_audited') or (not planner.twin.task.goals):
        return False
    planner._sc_audited = True
    yield from planner._hold(planner.PARK_STEPS)
    if _judge_steps(planner) > AUDIT_LAST_STEP:
        _log(f'action {planner.steps}: audit skipped ({_judge_steps(planner)} judge steps used)')
        return False
    redo = []
    for goal in planner.twin.task.goals:
        if goal.part not in planner.parts_done or _judge_steps(planner) > AUDIT_LAST_STEP:
            continue
        if _pocket_goal(planner, goal):
            if planner.verify and planner._reseats.get(goal.seat, 0) < 2 and (yield from planner._checked(planner._verify_seat(goal))):
                planner._reseats[goal.seat] = planner._reseats.get(goal.seat, 0) + 1
                redo.append(goal)
        elif (yield from planner._checked(check(planner, goal, 'audit'))):
            redo.append(goal)
    for goal in redo:
        planner.parts_done.discard(goal.part)
        if goal.seat and goal.seat != 'tray':
            planner.seats_done.discard(goal.seat)
    planner.todo = redo
    _log(f"action {planner.steps}: audit: {len(redo)} goal(s) to place again {[g.part for g in redo]}; stats {planner.__dict__.get('_sc_stats')}")
    return bool(redo)
