"""
Tools Package

Generic tool-use framework for LLMvp.
Tools are registered via the ToolRegistry and can be dispatched by name.
Each tool is a self-contained module that registers itself on import.
The framework names no tool: ``load_tools`` imports whatever tool modules
this package holds, so a deployment carries its tools by placing them here.
"""

import importlib
import pkgutil
from typing import List

from tools.registry import Tool, ToolRegistry, get_registry  # noqa: F401

# Modules of the package that are the framework, not tools.
_FRAMEWORK = frozenset({"registry", "protocol"})


def load_tools() -> List[str]:
    """Import every tool module in this package, so that each registers
    itself with the global registry, and return their names. A module whose
    name starts with an underscore, or that is part of the framework, is not
    a tool."""
    loaded = []
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if info.name.startswith("_") or info.name in _FRAMEWORK:
            continue
        importlib.import_module(f"{__name__}.{info.name}")
        loaded.append(info.name)
    return loaded
