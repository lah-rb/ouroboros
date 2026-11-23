"""Format Registry — loads format schemas by family name and caches renderers.

Usage:
    from formats.registry import get_renderer
    renderer = get_renderer("harmony")
    text = renderer.render_system(persona=soul_md)
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from .schema import FormatSchema
from .renderer import FormatRenderer

log = logging.getLogger("llm-mvp")

_FORMATS_DIR = Path(__file__).parent
_cache: dict[str, FormatRenderer] = {}
# family -> ((mtime_ns, size) of its file, the parsed schema). See load_schema.
_schemas: dict[str, tuple[tuple[int, int], FormatSchema]] = {}


def load_schema(family: str) -> FormatSchema:
    """Load a format schema YAML by family name.

    Looks for ``formats/{family}.yaml`` relative to this module.

    Args:
        family: Family name (e.g. "harmony", "chatml").

    Returns:
        Validated FormatSchema instance.

    Raises:
        FileNotFoundError: If no schema file exists for the family.

    PARSED ONCE PER FILE VERSION (2026-11-23). This used to read and parse the
    YAML on every call, which nobody noticed while extraction ran once per
    completion. The streaming tool loop now reads a stream's phases as it
    grows, and each read came here five times (the featurizer, and the
    labeller's spec and shape lookups): 15 to 40 ms of YAML per read, a dozen
    reads a second across the seats, on the thread the decode loop shares the
    interpreter with. Qwen 3.8 Flash Next lost 14% of its throughput to it
    (92 against 80 tok/s, same boot, 2026-11-23). The file's mtime and size
    are still checked on every call, so an edited schema is picked up without
    a restart. The object returned is shared: read it, do not change it.
    """
    path = _FORMATS_DIR / f"{family}.yaml"
    try:
        stat = path.stat()
    except OSError:
        raise FileNotFoundError(
            f"No format schema for family {family!r} at {path}"
        ) from None
    stamp = (stat.st_mtime_ns, stat.st_size)
    cached = _schemas.get(family)
    if cached is not None and cached[0] == stamp:
        return cached[1]

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    schema = FormatSchema(**raw)
    _schemas[family] = (stamp, schema)
    return schema


def get_renderer(family: str) -> FormatRenderer:
    """Get or create a cached FormatRenderer for a family.

    Args:
        family: Family name (e.g. "harmony", "chatml").

    Returns:
        FormatRenderer instance (cached after first load).
    """
    if family not in _cache:
        schema = load_schema(family)
        _cache[family] = FormatRenderer(schema)
        log.info("Loaded format schema for %s (%s)", family, schema.display_name)
    return _cache[family]


def clear_cache() -> None:
    """Clear the renderer and schema caches (useful for testing)."""
    _cache.clear()
    _schemas.clear()


def available_families() -> list[str]:
    """List available format schema families."""
    return sorted(p.stem for p in _FORMATS_DIR.glob("*.yaml"))
