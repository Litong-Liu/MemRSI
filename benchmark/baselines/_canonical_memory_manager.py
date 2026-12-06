"""Load the canonical memory-manager file without importing legacy MemEngine.

``benchmark/memengine/__init__.py`` eagerly imports torch and uses historical
top-level package names.  Baseline data/model tests must remain lightweight,
so this shim executes the exact canonical module file directly.  No prompt,
parser, executor, or pinning logic is copied here.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


_MODULE_NAME = "_mmt_r1_canonical_memory_manager"
_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "memengine"
    / "operation"
    / "memory_manager.py"
)


def _load() -> ModuleType:
    existing = sys.modules.get(_MODULE_NAME)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _MODULE_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load canonical memory manager from {_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(_MODULE_NAME, None)
        raise
    return module


memory_manager = _load()

