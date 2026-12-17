"""Make `nestde` (src/) and the validation cases (benchmarks/validation/) importable
when a script is run uninstalled."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "benchmarks" / "validation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
