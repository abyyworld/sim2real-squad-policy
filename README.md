# Sim2Real Squad policy: Reality Check hackathon, London, 28 to 29 Nov 2026

The policy package Team Sim2Real Squad (#22) submitted to the Reality Check
robotics hackathon. The team was Akbar Juraev, **Komiljon Kosimov** and
**Shohjahon Jonuzokov**; the code here is the work of all three.

**Summary.** A UR12e arm with a Robotiq 2F-140 gripper has to pick fasteners
(bolts, nuts, washers) off a table and put them where a text instruction and
three goal images say: into a tray, or seated in a printed fixture. Instead of
a learned end-to-end policy, we built a model-based pipeline: perception
estimates the parts and the fixture from the three cameras, the estimate is
loaded into a MuJoCo twin of the cell, and scripted expert motions are planned
and checked on that twin before they are sent. **The final official score was
94.47, up from 17.66 for an earlier submission** (see [Results](#results) for
what that score does and does not measure). Peak contact force went
from 663 N to under the 150 N limit. A SmolVLA policy we trained in parallel
scored 0 and was dropped.

Everything was evaluated in the organisers' simulator. Nothing here was run on
the physical arm, so this is a sim-evaluated policy, not a demonstration of
sim-to-real transfer (the team name notwithstanding).

## The task and the interface

- **Robot and cell:** UR12e plus Robotiq 2F-140, simulated in MuJoCo by the
  organisers' engine (a copy is in `rc_twin_engine/`).
- **Observation each step:** three 640x360 RGB views (wrist, left, right), the
  same three views of the goal state, a text instruction, and joint positions.
- **Action:** a chunk of joint deltas, at most 0.05 rad per joint per 50 ms
  control step, plus a gripper command.
- **Contract:** the policy is a Python class served over HTTP by the organisers'
  SDK (`rc_sdk/`, contract v0, observation schema v3). The entry point is
  `policy.sim2real:Sim2RealPolicy` (see `manifest.json`).
- **Scoring** (`rc_twin_engine/score.py`): a completed episode scores
  `70 + Q * (5 + B)`, where `Q` in [0, 1] is the placement quality and `B` is a
  speed bonus of 10 points for every halving of the control steps used against
  the step budget; an incomplete episode scores below 15. The contest
  total is `(p1 + p2 + 1.5 * (h1 + h2 + h3 + h4)) / 8` over two public and four
  hidden tasks. Safety limits (TCP force 150 N, momentum, power) are measured
  but are not part of the score.

## What the pipeline does

1. **Perception** (`perception/`). A classical detector fits the fixture pose
   by matching its rendered silhouette and finds parts as image blobs projected
   onto the table plane, with the camera poses calibrated from the fixture
   (`classical.py`, `classical_goals.py`); a keypoint heatmap network (ResNet
   backbone, ResNet-18 by default, with an FPN-style head: `model.py`,
   `estimator.py`, `net_post.py`) gives a second opinion when its weights are
   present. Goals come from the instruction text (`goals_text.py`: part names,
   sizes, comparatives such as "thicker" or "neither largest nor smallest") and
   are merged with goals read from the goal images.
2. **Twin** (`perception/engine_twin.py`, `perception/twin.py`). The estimated
   scene is built inside a MuJoCo copy of the cell, so grasps, lifts and
   placements can be planned against the same contact model the judge uses.
3. **Scripted expert** (`data/expert.py`, `data/motion.py`). Grasp, lift,
   transfer, place and seat motions, with checks between them: a close look
   from the wrist camera before committing to a part (`wrist_look.py`), a
   grasp check that re-looks from straight above and never repeats a missed
   grasp (`grasp_check.py`, `grasp_guard.py`), and a seat check that re-seats a
   part that did not go in (`seat_check.py`).
4. **Safety guard** (`policy/safety.py`). Every outgoing step is checked
   against the real arm's safety configuration: J1 and J3 ranges, the safety box
   planes, and flange speed at most 0.5 m/s. Steps are scaled or cut rather than
   sent.
5. **Serving** (`policy/sim2real.py`, `policy/sources.py`). A background
   producer fills 16-step action chunks while `/act` waits a bounded time, so a
   slow planning step holds the arm instead of timing out.

**Force.** Early versions reached a peak TCP force of 663 N on the engine's
safety meter, far over the 150 N at which the real arm would make a protective
stop. Later versions kept it under 150 N. The engine measures this force but
does not score it; it matters because a policy that exceeds it could not run on
the real arm.

**What did not work.** A SmolVLA policy (a learned vision-language-action
model) that we tried in parallel scored 0 on the official evaluation and was
dropped. The code path is still in `policy/sources.py`
(`RC_MODE=smolvla`) but is not used by default.

## Results

| | official score |
|---|---|
| earlier submission | 17.66 |
| final submission | **94.47** |

These are the organisers' official scores. They were run on the organisers'
servers, including four hidden tasks, and the score logs are not in this
repository. No rank is stated here because it has not been confirmed with the
organisers.

The hidden tasks carry 6 of the 8 weight units in the contest total. The build
on `main`, like the later ones below, could hand those tasks to the organisers'
reference VLM policy instead of this pipeline (see `policy/hybrid.py` under
"Whose code is what"), and this repository does not record whether that switch
was on for the final run. Until that is confirmed, read 94.47 as the team's submission score, not as a
measurement of the pipeline described above on the hidden tasks.

**Which build is on `main`.** `main` holds the build from 09:36 on 29 Nov. The
team kept submitting until 12:46 that day, and those later builds are on the
branches `r2` to `r22`. They package several tuned variants of this same
pipeline (folders `tree_*`, which differ mostly in `data/motion.py`) behind a
router, `bank/router.py`, that picks a variant and a set of environment flags
for each task id, including the four anonymised hidden-task ids, from
`bank/routes.json`. This repository does not record which build produced the
official 94.47.

**Local check (this repository, public tasks only).** To show that the package
runs and to check the force limit with committed evidence, the two public tasks
were re-run locally with `scripts/oracle_episode.py` in `estimate`
mode with the classical detector only (the keypoint-network weights are not in
this repository). Output: [`results/local_public_tasks.txt`](results/local_public_tasks.txt).

| public task | seed | success | episode score | peak TCP force |
|---|---|---|---|---|
| `bolt_to_tray` | 0 | yes | 99.09 | 89.8 N |
| `bolt_and_nut_to_fixture` | 0 | yes | 80.36 | 5.7 N |

Both episodes complete and both stay under the 150 N limit. This is one seed
per task, so it shows the package works end to end; it is not a success rate.
A ten-seed run per task (`--seeds 0-9`) has not been done yet.

## How to run it

Python 3.11, from the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/pip install numpy opencv-python-headless mujoco pillow scipy pytest

# 1. The organisers' self-test: manifest, load(), act() on a real step-0
#    observation, and the HTTP contract. Ends with ALL PASS.
mkdir -p /tmp/rc-weights
RC_WEIGHTS_DIR=/tmp/rc-weights .venv/bin/python scripts/selftest.py --weights /tmp/rc-weights

# 2. Serve the policy over HTTP on port 8080, as the judge calls it.
RC_WEIGHTS_DIR=/tmp/rc-weights PYTHONPATH=rc_sdk:. \
  .venv/bin/python -m rc_sdk --manifest manifest.json

# 3. Run whole episodes locally against the bundled engine and print the
#    score and peak TCP force per episode.
RC_MODE=estimate RC_WEIGHTS_DIR=/tmp/rc-weights \
  .venv/bin/python scripts/oracle_episode.py --task bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-9

# 4. Unit tests.
RC_WEIGHTS_DIR=/tmp/rc-weights .venv/bin/python -m pytest -q tests
```

With an empty weights folder the policy runs in `estimate` mode with the
classical detector. If the folder holds the keypoint network
(`config.json` and `model.safetensors`, or `perception/` with both), it is
loaded as well. Useful environment variables: `RC_MODE`
(`estimate`, `hold`, `smolvla`, `oracle`), `RC_DETECTOR`, `RC_WAIT_MS`,
`RC_CHUNK`.

The unit tests report 19 passed and 4 skipped: the skipped ones read
randomised task packs that stayed in the team's working repository.

## Whose code is what

| path | origin |
|---|---|
| `policy/` (except `policy/w3ref/`), `perception/`, `data/`, `tests/`, `scripts/oracle_episode.py`, `manifest.json` | **Sim2Real Squad** (this team) |
| `rc_sdk/` | Reality Check organisers: the policy SDK and HTTP contract |
| `rc_twin_engine/` | Reality Check organisers: their MuJoCo simulation engine, included so the policy can plan on a twin of the cell |
| `scripts/selftest.py`, `scripts/make_example_weights.py`, `scripts/sample_obs/` (and the same images in `policy/warm_obs/`) | Reality Check organisers |
| `policy/w3ref/` | The organisers' reference policy ([w3joe/rc-qwen-visionik-policy](https://github.com/w3joe/rc-qwen-visionik-policy), commit 36fbff1), Apache-2.0, see `policy/w3ref/NOTICE` |
| `rc_twin_engine/assets/*` | Third-party models with their own licences and `VENDORED.md` files: SimReady Hardware fasteners (CC-BY-4.0), robosuite objects, the Robotiq 2F-140 and UR12e models |

`policy/hybrid.py` (ours) can hand the non-public task ids to the organisers'
reference VLM policy in `policy/w3ref/`. It is off unless `hidden_policy` is
set to `w3joe` in the weights folder's `policy.json` or `RC_HIDDEN_POLICY=w3joe`
is set. This repository does not record which setting the final official run
used.

## Limitations

- **Simulation only.** All scores come from the organisers' MuJoCo engine. No
  episode was run on the physical UR12e.
- **Scripted, not learned.** The motions are hand-designed for this kit of
  fasteners and this fixture. They would need re-engineering for new part
  types; the one learned policy we tried (SmolVLA) failed.
- **The official numbers are not reproducible from this repository alone.**
  They need the hidden tasks and the organisers' evaluation servers. The local
  check above covers only the two public tasks, with the classical detector.
- **Room backdrops are missing from the bundled engine copy**, so local runs
  print a warning and render a plain backdrop. The task physics is unaffected.
- **Commit history** was written during a 24-hour event: many commits are
  automated build snapshots, and the last submissions of the event are on the
  `r2` to `r22` branches rather than on `main` (see Results).

## Licence

The team's code is copyright 2026 Sim2Real Squad, all rights reserved (see
`LICENSE`): it is public to be read, not reused. The organisers' code and the
third-party assets listed above keep their own terms.
