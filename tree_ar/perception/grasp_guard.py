from __future__ import annotations
import os
import numpy as np
SLIP = float(os.environ.get('RC_TWIN_GRASP_SLIP', '0.15'))
SUSTAIN = 2
MAX_TRIES = int(os.environ.get('RC_TWIN_GRASP_TRIES', '2'))
LAST_STEP = 1050

def _log(msg: str) -> None:
    print(f'[grasp-guard] {msg}', flush=True)

def enabled() -> bool:
    return os.environ.get('RC_TWIN_GRASP_CHECK', '0').strip().lower() in ('1', 'true', 'on', 'yes')

def _state(planner) -> dict:
    return planner.__dict__.setdefault('_gg', {'rest': {}, 'seen_at': -1, 'count': 0, 'missed': None, 'tries': {}, 'fired': 0, 'recovered_goals': []})

def slipped(planner, goal) -> bool:
    if not enabled():
        return False
    st = _state(planner)
    env = planner.twin.env
    name = goal.part
    try:
        pos, rot = env.part_pose(name)
    except Exception:
        return False
    held = planner._held_part() == name and float(getattr(planner.expert, 'grip', 1.0)) <= 0.05
    if not held and float(pos[2]) < 0.045:
        st['rest'][name] = (pos.copy(), rot.copy())
    if planner.applied == st['seen_at']:
        return st['missed'] == name
    st['seen_at'] = planner.applied
    gap = float(planner.hist_g[planner.applied]) - float(planner.grip_meas) if planner.applied < len(planner.hist_g) else 0.0
    if held and gap >= SLIP:
        st['count'] += 1
    else:
        st['count'] = 0
    if st['count'] >= SUSTAIN and st['tries'].get(name, 0) < MAX_TRIES and (planner.steps + planner.offset < LAST_STEP):
        st['missed'] = name
        _log(f"action {planner.steps}: {name}: the twin holds it, the hand reads {planner.grip_meas:.2f} vs the twin's {planner.hist_g[planner.applied]:.2f} for {st['count']} observations: grasp missed or slipped")
        return True
    return False

def missed(planner, goal) -> bool:
    return enabled() and _state(planner)['missed'] == goal.part

def recover(planner, goal):
    import data.expert as E
    from perception.engine_twin import LOOK
    st = _state(planner)
    name = goal.part
    st['missed'] = None
    st['count'] = 0
    st['tries'][name] = st['tries'].get(name, 0) + 1
    st['fired'] += 1
    ex, tw, env = (planner.expert, planner.twin, planner.twin.env)
    planner._diverged = 0
    yield from _quiet(planner, ex.gripper(1.0, 4))
    palm, prot = ex.fk(env.target)
    if palm[2] < E.SAFE_Z - 0.01:
        yield from _quiet(planner, ex.line(np.array([palm[0], palm[1], E.SAFE_Z]), prot, E.RETREAT))
    yield from _quiet(planner, planner._flush_motion())
    planner._diverged = 0
    rest = st['rest'].get(name)
    if rest is not None:
        _set_rest(planner, name, rest)
    _log(f"action {planner.steps}: {name}: try {st['tries'][name]}/{MAX_TRIES}: back at {(np.round(rest[0], 3).tolist() if rest is not None else 'where the twin dropped it')}, looking again")
    planner._absent = False
    if (yield from planner._to_look(name)):
        yield (LOOK, name)
        planner._measured.add(name)
    st['recovered_goals'].append(name)
    return True

def _quiet(planner, gen):
    while True:
        try:
            a = next(gen)
        except StopIteration as stop:
            return stop.value
        planner._diverged = 0
        yield a

def _set_rest(planner, name: str, rest) -> None:
    from perception.engine_twin import _quat_of
    planner.twin.move_part(name, rest[0], _quat_of(rest[1]))
