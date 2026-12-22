"""Load llmvp/inference/split_wire.py by its path, as the module "split_wire".

The mock uses the wire module itself, not a copy: from the repo it is found at
llmvp/inference/; on a member machine the runner places it beside these
scripts. Loaded by path (not by putting llmvp/inference on sys.path, whose other
module names would shadow), and without numpy, so mock_member.py can fork
before numpy loads.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
CANDIDATES = (HERE.parent.parent.parent / "llmvp" / "inference", HERE)


def split_wire() -> ModuleType:
    loaded = sys.modules.get("split_wire")
    if loaded is not None:
        return loaded
    for d in CANDIDATES:
        path = d / "split_wire.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("split_wire", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["split_wire"] = module
            spec.loader.exec_module(module)
            return module
    raise SystemExit(f"split_wire.py is in none of {[str(d) for d in CANDIDATES]}")
