"""The architecture's data, state and id contracts, read as plain rows and
rendered as the worker-facing digests. Shared by the contract swarm, the
session walk, the round-trip check and the batch data-boundary gate.
"""

from __future__ import annotations

from typing import Any


def _field(entry: Any, name: str) -> str:
    value = entry.get(name) if isinstance(entry, dict) else getattr(entry, name, "")
    return str(value or "").strip()


def arch_rows(
    mission: Any, attr: str, key: str, fields: tuple[str, ...]
) -> list[dict[str, str]]:
    """``mission.architecture.<attr>`` as plain dicts of `key` + `fields`
    (trimmed strings, "" when absent), from model objects or dicts; entries
    with an empty `key` are dropped."""
    arch = getattr(mission, "architecture", None) if mission else None
    entries = getattr(arch, attr, None) if arch else None
    return [
        {name: _field(entry, name) for name in (key, *fields)}
        for entry in entries or []
        if _field(entry, key)
    ]


def data_contracts(mission: Any) -> list[dict[str, str]]:
    """The architecture's data-shape contracts: file, consumed_by,
    structure, example."""
    return arch_rows(
        mission, "data_shapes", "file", ("consumed_by", "structure", "example")
    )


def state_contracts(mission: Any) -> list[dict[str, str]]:
    """The architecture's state/transfer-shape contracts: name, owner,
    consumed_by, structure."""
    return arch_rows(
        mission, "state_shapes", "name", ("owner", "consumed_by", "structure")
    )


def registry_slice_text(entry: dict) -> str:
    """Render one file's registry slice: the ids it defines + the sibling
    ids it may reference. Shared by the directive and worker broadcasts."""
    lines: list[str] = []
    defines = [str(d) for d in (entry.get("defines") or []) if str(d).strip()]
    if defines:
        lines.append(f"defines (this file's canonical ids): {', '.join(defines)}")
    refs = entry.get("references") or {}
    if isinstance(refs, dict):
        for sib, ids in refs.items():
            id_list = [str(i) for i in (ids or []) if str(i).strip()]
            if id_list:
                lines.append(f"may reference in {sib}: {', '.join(id_list)}")
    return "\n".join(lines)


def registry_digest(data_registry: list[dict] | None) -> str:
    """Worker-facing view of the shared id namespace: per data file, the
    ids it defines and the sibling ids it references. Isolated workers that
    look entities up by id across files bind to these exact ids."""
    blocks: list[str] = []
    for entry in data_registry or []:
        f = str((entry or {}).get("file") or "").strip()
        if not f:
            continue
        body = registry_slice_text(entry)
        if body:
            blocks.append(f"### {f}\n{body}")
    return "\n\n".join(blocks)


def state_digest(contracts: list[dict]) -> str:
    """Worker-facing view of the state & transfer contracts: the canonical
    runtime representations AND the exact producer→consumer dict shapes.
    Signatures alone can't carry dict-key requirements (Dict[str, Any]
    says nothing about required keys) — this digest is where a loader's
    return and a constructor's expectation agree on the SAME key set."""
    lines: list[str] = []
    for sc in contracts or []:
        who = f" (owner: {sc['owner']}" + (
            f"; consumers: {sc['consumed_by']})" if sc.get("consumed_by") else ")"
        )
        lines.append(f"- {sc['name']}{who}: {sc['structure']}")
    return "\n".join(lines)


def data_digest(contracts: list[dict]) -> str:
    """Worker-facing view of every runtime data file: its shape and a
    literal exemplar. Isolated workers never see the data files, so an
    off-vocabulary key ships a boot crash the worker cannot detect."""
    blocks: list[str] = []
    for dc in contracts or []:
        if not (dc.get("example") or dc.get("structure")):
            continue
        header = f"### {dc['file']}"
        if dc.get("consumed_by"):
            header += f" (read by {dc['consumed_by']})"
        body: list[str] = []
        if dc.get("structure"):
            body.append(f"shape: {dc['structure']}")
        if dc.get("example"):
            body.append(
                "exemplar (the exact keys — index ONLY these):\n"
                f"```\n{dc['example']}\n```"
            )
        blocks.append(header + "\n" + "\n".join(body))
    if blocks:
        # Locus rule rides only a NON-empty digest (an all-skipped list
        # must render empty — no dangling paragraph with no files below).
        blocks.insert(
            0,
            "LOCATION IS PART OF THE CONTRACT: each data file lives at "
            "EXACTLY the path named below, relative to the working directory "
            "the program runs from. Open it by exactly that path — NEVER "
            "prefix a directory the design didn't declare (no invented "
            "data/ or assets/); path references are checked.",
        )
    return "\n\n".join(blocks)
