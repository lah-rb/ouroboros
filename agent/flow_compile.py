"""CUE flow-set compiler — validate + export + merge to compiled.json.

Extracted from the ouroboros.py CLI handler (compiler logic living in the
CLI made it untestable and unusable programmatically). The CLI's
``cue-compile`` subcommand is now a thin shell over :func:`compile_flows`.

Flow sets are directories under flows/: ``shared/`` holds the set-agnostic
layer (schemas, templates, generic leaf flows); every other directory with
.cue files is a set (code_core, ops, scraper, ...). All files share
``package ouroboros`` — each set compiles as a file-list instance of
shared + the set's own files (CUE hidden fields like _templates are not
importable across packages, so file-list unification is the mechanism,
not cue.mod imports).

Pipeline per invocation:
  1. shared/ vets + exports STANDALONE — a shared file referencing a
     set-local symbol fails here (the cross-set guard).
  2. each set vets + exports as shared + the set's file list.
  3. exports merge into one flat flows/compiled.json; shared keys dedupe
     (deep-equal), differing duplicates are an error. ``flow_sets`` merges
     per set (each directory declares its own sets, flows/<set>/set.cue).
  4. every transition target (resolver and turn) names a step of its flow,
     every flow loads into the Pydantic models (agent/models.py) — CUE
     accepts some shapes the models reject — and every flow set's entry
     flow is a compiled flow.
  5. the flow contract linter (agent/flow_lint.py) reports no ERROR, so flows
     that compile hold their contracts and a mission cannot start on others.
"""

from __future__ import annotations

import json
import os
import subprocess
from typing import Callable

from pydantic import ValidationError

from agent.flow_lint import lint_flows, step_transitions
from agent.fsio import atomic_write_json
from agent.models import FlowDefinition, is_flow
from agent.paths import glob_in


class FlowCompileError(Exception):
    """Compilation failed; the message is user-presentable."""


def _find_cue_binary(project_root: str) -> str:
    for candidate in ("cue", os.path.join(project_root, "cue")):
        try:
            subprocess.run([candidate, "version"], capture_output=True, check=True)
            return candidate
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    raise FlowCompileError(
        "'cue' not found. Install from https://cuelang.org/docs/install/"
    )


# The top-level key whose entries (one per flow set) each set directory
# declares; it merges per entry rather than as one value.
FLOW_SETS_KEY = "flow_sets"


def structural_errors(merged: dict) -> list[str]:
    """Step 4's findings over the merged export, one line each.

    Every transition target must name a step of its flow, every flow must
    load into FlowDefinition, and every flow set's entry flow must be a
    compiled flow.
    """
    errors = []
    for set_name, spec in (merged.get(FLOW_SETS_KEY) or {}).items():
        entry = spec.get("entry_flow", "")
        if not is_flow(merged.get(entry)):
            errors.append(f"  flow set {set_name}: entry_flow '{entry}' is not a flow")
    for name, flow_def in merged.items():
        if not is_flow(flow_def):
            continue
        steps = flow_def.get("steps", {})
        for step_name, step_def in steps.items():
            if not isinstance(step_def, dict):
                continue  # reported by the model validation below
            for field, target in step_transitions(step_def):
                if target not in steps:
                    errors.append(
                        f"  {name}.{step_name}: {field} '{target}' not in steps"
                    )
        try:
            FlowDefinition.model_validate(flow_def)
        except ValidationError as e:
            errors.append(f"  {name}: does not load into FlowDefinition: {e}")
    return errors


def _merge_flow_sets(
    merged: dict, provenance: dict[str, str], sets: dict, source: str
) -> None:
    """Merge one export's flow sets into ``merged[FLOW_SETS_KEY]``: a set
    declared identically twice (the shared ones) dedupes; declared
    differently, it is an error."""
    into = merged.setdefault(FLOW_SETS_KEY, {})
    for name, spec in sets.items():
        where = f"{FLOW_SETS_KEY}.{name}"
        if name not in into:
            into[name] = spec
            provenance[where] = source
        elif into[name] != spec:
            raise FlowCompileError(
                f"flow set '{name}' differs between '{provenance[where]}' and "
                f"'{source}' — declare it once."
            )


def export_flows(flows_dir: str, log: Callable[[str], None] = print) -> dict:
    """Steps 1 to 3: every flow set under ``flows_dir``, vetted by CUE and
    merged, not yet checked. Raises FlowCompileError."""
    project_root = os.path.dirname(os.path.abspath(flows_dir))

    shared_files = sorted(
        os.path.relpath(p, flows_dir)
        for p in glob_in(os.path.join(flows_dir, "shared"), "*.cue")
    )
    if not shared_files:
        raise FlowCompileError("flows/shared/ has no .cue files")

    set_names = sorted(
        d
        for d in os.listdir(flows_dir)
        if d != "shared"
        and os.path.isdir(os.path.join(flows_dir, d))
        and glob_in(os.path.join(flows_dir, d), "*.cue")
    )
    if not set_names:
        raise FlowCompileError("no flow-set directories found under flows/")

    cue_bin = _find_cue_binary(project_root)

    def _cue(verb: str, files: list[str], label: str) -> str:
        result = subprocess.run(
            [cue_bin, verb, *files] + (["--out", "json"] if verb == "export" else []),
            capture_output=True,
            text=True,
            cwd=flows_dir,
        )
        if result.returncode != 0:
            raise FlowCompileError(f"CUE {verb} failed for {label}:\n{result.stderr}")
        return result.stdout

    # Step 1: shared must stand alone (cross-set guard).
    log("Validating shared layer (standalone)...")
    _cue("vet", shared_files, "shared")
    try:
        shared_keys = set(json.loads(_cue("export", shared_files, "shared")))
    except json.JSONDecodeError as e:
        raise FlowCompileError(f"shared export produced invalid JSON: {e}") from e

    # Steps 2-3: vet + export each set, merge.
    merged: dict = {}
    provenance: dict[str, str] = {}
    for set_name in set_names:
        set_files = shared_files + sorted(
            os.path.relpath(p, flows_dir)
            for p in glob_in(os.path.join(flows_dir, set_name), "*.cue")
        )
        log(f"Compiling flow set '{set_name}' ({len(set_files)} files)...")
        _cue("vet", set_files, set_name)
        try:
            data = json.loads(_cue("export", set_files, set_name))
        except json.JSONDecodeError as e:
            raise FlowCompileError(
                f"CUE export for '{set_name}' produced invalid JSON: {e}"
            ) from e
        for key, value in data.items():
            if key == FLOW_SETS_KEY:
                _merge_flow_sets(merged, provenance, value, set_name)
                continue
            if key not in merged:
                merged[key] = value
                provenance[key] = set_name
                continue
            if merged[key] == value:
                if key not in shared_keys:
                    log(
                        f"⚠️  '{key}' defined identically in "
                        f"'{provenance[key]}' and '{set_name}' — move it to shared/"
                    )
                continue
            raise FlowCompileError(
                f"'{key}' differs between flow sets '{provenance[key]}' and "
                f"'{set_name}' — flow names must be globally unique."
            )
    return merged


def compile_flows(
    flows_dir: str,
    log: Callable[[str], None] = print,
) -> tuple[str, int]:
    """Compile every flow set under ``flows_dir`` into compiled.json.

    Returns ``(compiled_path, flow_count)``; raises FlowCompileError on any
    validation/merge/structural failure (compiled.json is written atomically
    and only after a clean merge).
    """
    compiled_path = os.path.join(flows_dir, "compiled.json")
    merged = export_flows(flows_dir, log)

    flow_count = sum(1 for v in merged.values() if is_flow(v))

    # Step 4: checks BEFORE writing — a flow that fails one would replace a
    # good compiled.json and then fail when the agent loads it.
    errors = structural_errors(merged)
    if errors:
        raise FlowCompileError("Structural issues found:\n" + "\n".join(errors))

    # Step 5: the contracts, before writing for the same reason.
    findings = lint_flows(merged)
    errors = [str(f) for f in findings if f.level == "ERROR"]
    if errors:
        raise FlowCompileError("Flow contract errors found:\n" + "\n".join(errors))
    for finding in findings:
        log(str(finding))

    # Atomic write — compiled.json is never invalid mid-write. Key order is
    # deterministic without sort_keys: cue export's ordering is stable and
    # sets merge in sorted order.
    atomic_write_json(compiled_path, merged, indent=2)

    return compiled_path, flow_count
