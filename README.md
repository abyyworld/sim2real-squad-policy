# Sim2Real Squad: Reality Check policy

Policy package for the Reality Check hackathon (London, 28-29 Nov 2026), Team #22.
Built from the organisers' starter (`rc_sdk`, `scripts/selftest.py`).

- Entry point: `policy.sim2real:Sim2RealPolicy` (`manifest.json`).
- Weights: a public Hugging Face model repo mounted at `/weights`; `policy.json` there selects the mode.
- Check: `python scripts/selftest.py --weights <weights dir>` must end with `ALL PASS`.
- Modes: chosen from `/weights` (a SmolVLA `config.json` selects the SmolVLA planner), else `policy.json`, else hold.
