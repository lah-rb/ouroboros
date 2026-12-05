"""Catalog of swappable model configs (MULTI_MODEL_PLAN.md Phase 1).

The registry is a CATALOG, not a fleet manager: it enumerates the YAML
configs under ``configs/`` that ``swapModel`` may target, and tracks which
one is active via the same ``active_config.txt`` pointer the process reads
at startup — so a swap and a process restart always agree on the model.

Listing is deliberately cheap (raw YAML peek, no pydantic validation);
full ``Config`` validation happens fail-fast inside ``swap_model`` before
any teardown begins.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import yaml

from core.config import (
    CONFIGS_DIR,
    DOC_ONLY_KEYS,
    POINTER_FILE,
    RemoteModelConfig,
    resolve_config_path,
)

# reference.yaml and boss/boss_reference.yaml are annotated documentation, not
# loadable configs: they never list, resolve to a swap, or route a request.
_EXCLUDED_NAMES = {"reference", "boss_reference"}


# What LISTS, which is distinct from what RESOLVES. Root holds one servable
# config per model and boss/ holds remote entries the escalate path addresses
# per-request — both are identities an operator picks between, so both belong
# in the catalog. experiments/ configs still resolve by name (pointer file,
# scripts, an explicit swap) but stay OUT of the listing by default: a dozen
# one-question variants in the swap menu is the clutter this split exists to
# remove. OURO_LIST_EXPERIMENTS=1 opts them back in for a session.
_LISTED_DIRS = ("", "boss")
_EXPERIMENTS_DIR = "experiments"


def _listed_dirs() -> tuple[str, ...]:
    if os.environ.get("OURO_LIST_EXPERIMENTS", "").strip() in ("1", "true", "yes"):
        return _LISTED_DIRS + (_EXPERIMENTS_DIR,)
    return _LISTED_DIRS


@dataclass
class ModelEntry:
    """One registry config: identity + enough metadata to choose by.

    provider == "local_llama": swappable weights served in-process.
    Anything else (claude_cli, openai_compat): a REMOTE entry — always
    available, addressed per-request via CompletionRequest.model, never
    a swap target.
    """

    name: str  # yaml stem == the swapModel / request-routing target string
    config_path: str
    family: str
    model_path: str  # local: GGUF path; remote: provider model id
    gguf_size_gb: float  # 0.0 when the weights file is missing / remote
    weights_present: bool
    active: bool
    provider: str = "local_llama"
    error: Optional[str] = None  # unparseable/incomplete yaml


def active_name() -> Optional[str]:
    """The active config's registry name, from the startup pointer file."""
    if not POINTER_FILE.is_file():
        return None
    raw = POINTER_FILE.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    name = raw.removesuffix(".yaml").removesuffix(".yml")
    # The pointer may name a folder path (`family/stem`) or a family; the registry's identity is the FILE
    # STEM either way, so the name a swap or the fleet compares is the same whichever form chose it.
    try:
        path = resolve_config_path(name, CONFIGS_DIR)
    except ValueError:
        path = None
    return path.stem if path is not None else name.rsplit("/", 1)[-1]


def write_pointer(name: str) -> None:
    """Point active_config.txt at ``name`` so restarts agree with the swap."""
    POINTER_FILE.write_text(f"{name}\n", encoding="utf-8")


def resolve(name: str) -> Path:
    """Registry name -> config path, or KeyError listing what exists."""
    if name in _EXCLUDED_NAMES:
        raise KeyError(f"config {name!r} is not swappable")
    path = resolve_config_path(name, CONFIGS_DIR)
    if path is None:
        known = ", ".join(sorted(e.name for e in list_models())) or "(none)"
        raise KeyError(f"unknown model config {name!r} — known: {known}")
    return path


def remote_config(name: str):
    """Load+validate a REMOTE entry by name (a RemoteModelConfig); None when the
    name is not a remote entry (missing file or a local config)."""
    path = resolve_config_path(name, CONFIGS_DIR)
    if name in _EXCLUDED_NAMES or path is None:
        return None
    # Through its `extends:` chain, as list_models reads it: a boss entry that extends another
    # (boss-sonnet-reader extends boss-sonnet) carries its parent's model.
    from core.config import _load_raw_with_inheritance

    raw, _base, _ovr = _load_raw_with_inheritance(path, CONFIGS_DIR)
    if not isinstance(raw, dict) or "provider" not in raw:
        return None
    return RemoteModelConfig(**{k: v for k, v in raw.items() if k not in DOC_ONLY_KEYS})


def list_models() -> List[ModelEntry]:
    """Enumerate swappable configs: root + boss/ (and experiments/ when
    OURO_LIST_EXPERIMENTS=1), excluding reference.yaml. archive/ is never
    scanned and never resolved — retiring a config means it stops answering
    to its name."""
    current = active_name()
    entries: List[ModelEntry] = []
    from core.config import kind_configs

    # family subfolders included (2026-10-15): a variant listed by its stem, wherever its folder is
    paths = [q for d in _listed_dirs() for q in kind_configs(d, CONFIGS_DIR)]
    for path in paths:
        name = path.stem
        if name in _EXCLUDED_NAMES:
            continue
        family, model_path, size_gb, present, error = "", "", 0.0, False, None
        provider = "local_llama"
        try:
            # Inheritance-aware, or an experiments/ entry would list with a
            # blank family and path — its `model:` block is a DIFF, and the
            # weights it actually serves live in the base. Still cheap: one
            # extra file read, no pydantic.
            from core.config import _load_raw_with_inheritance

            raw, _base, _ovr = _load_raw_with_inheritance(path, CONFIGS_DIR)
            if isinstance(raw, dict) and "provider" in raw:
                rc = RemoteModelConfig(
                    **{k: v for k, v in raw.items() if k not in DOC_ONLY_KEYS}
                )
                provider = rc.provider
                family = "(remote)"
                model_path = rc.model
                present = True  # remote entries are always addressable
            else:
                model = raw["model"]
                family = str(model.get("family", ""))
                model_path = str(model.get("path", ""))
                weights = Path(model_path).expanduser()
                present = weights.is_file()
                if present:
                    size_gb = weights.stat().st_size / 1e9
        except Exception as exc:  # noqa: BLE001 — a bad yaml must not hide the rest
            error = f"{type(exc).__name__}: {exc}"
        entries.append(
            ModelEntry(
                name=name,
                config_path=str(path),
                family=family,
                model_path=model_path,
                gguf_size_gb=round(size_gb, 2),
                weights_present=present,
                active=(name == current),
                provider=provider,
                error=error,
            )
        )
    return entries
