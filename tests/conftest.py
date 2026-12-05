"""Make the tests importable from a checkout of this repository.

They were written inside the team's working repository, where this package sat
under `submission/`. Registering the repository root as `submission` lets
`from submission.policy import ...` resolve here without editing the tests.
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "submission" not in sys.modules:
    pkg = types.ModuleType("submission")
    pkg.__path__ = [str(ROOT)]
    sys.modules["submission"] = pkg
