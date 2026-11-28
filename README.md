# Sim2Real Squad: Reality Check policy

Policy package for the Reality Check hackathon (London, 28-29 Nov 2026), Team #22.
Built from the organisers' starter (`rc_sdk`, `scripts/selftest.py`).

- Entry point: `policy.sim2real:Sim2RealPolicy` (`manifest.json`).
- Pipeline: scene estimate from the cameras (classical detector; part classes voted with the organisers'
  Apache-2.0 part detector from w3joe/rc-qwen-visionik-policy, weights in our model repo with their licences)
  -> goals from the instruction text -> arm-only twin -> scripted expert -> safety guard on every step.
- Weights: a public Hugging Face model repo mounted at `/weights`; `policy.json` there selects the mode.
- Check: `python scripts/selftest.py --weights <weights dir>` must end with `ALL PASS`.
