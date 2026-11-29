import time
import numpy as np
from submission.policy import sim2real, sources
HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
GOAL = HOME + np.array([0, 0, 0, 0, 0, 0.3])

class SlowAbsolute:
    closed_loop, chunk, done = (True, 1, False)
    stale = 0
    session = None

    def produce(self, n, obs):
        if self.session is not None and np.abs(np.asarray(obs['_target']) - (self.session.q_cmd + self.session.carry)).max() > 1e-09:
            SlowAbsolute.stale += 1
        time.sleep(0.12)
        d = np.clip(GOAL - np.asarray(obs['_target']), -0.02, 0.02)
        if np.abs(GOAL - np.asarray(obs['_target'])).max() < 1e-06:
            self.done = True
        return [{'values': d.tolist(), 'gripper': 1.0}]

def run(steps=150):
    planner = SlowAbsolute()
    SlowAbsolute.stale = 0
    sources.make_planner = lambda mode, obs, config: planner
    obs = {'step': 0, 'proprio': {'joint_pos': HOME.tolist(), 'gripper': 1.0}}
    s = sim2real.Session('t', obs, 'estimate', {})
    planner.session = s
    q, peak = (HOME.copy(), 0.0)
    for step in range(steps):
        o = {'step': step, 'proprio': {'joint_pos': q.tolist(), 'gripper': 1.0}}
        r = s.reply(step, q, o)
        time.sleep(0.03)
        q = q + sum((np.asarray(a['values']) for a in r['actions']))
        peak = max(peak, float(q[5] - HOME[5]))
    s.stop = True
    return (float(q[5] - GOAL[5]), peak - 0.3, SlowAbsolute.stale)

def test_no_double_count():
    err, overshoot, stale = run()
    assert stale == 0 and abs(err) < 0.01 and (overshoot < 0.01), (err, overshoot, stale)
if __name__ == '__main__':
    print('final error %.4f rad, overshoot %.4f rad, stale plans %d' % run())
