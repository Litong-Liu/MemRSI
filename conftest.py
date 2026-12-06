"""Put the repository's import roots on sys.path for every test suite."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for path in (ROOT / "benchmark" / "train_memr1", ROOT / "benchmark", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
