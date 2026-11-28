# Sim2Real Squad: Reality Check policy

Policy package for the Reality Check hackathon (London, 28-29 Nov 2026), Team #22.
Built from the organisers' starter (`rc_sdk`, `scripts/selftest.py`).

- Entry point: `policy.sim2real:Sim2RealPolicy` (`manifest.json`).
- Pipeline: scene estimate from the cameras (classical detector) -> goals from the instruction text, merged with
  the goal views -> a twin of the cell (`rc_twin_engine/`, a renamed copy of the organisers' engine, see its
  VENDORED_TWIN.md) with close looks that re-measure part size -> scripted expert -> safety guard on every step.
- Weights: a public Hugging Face model repo mounted at `/weights`; `policy.json` there selects the mode.
- Check: `python scripts/selftest.py --weights <weights dir>` must end with `ALL PASS`.
