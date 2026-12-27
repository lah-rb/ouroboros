"""A split model's placement file and the fingerprint of the weights it was made for, as this machine's boot checks
them (inference/split_link.py) before any member is asked.

The formats are the placement tool's (dev/moe_stream/split/placement.py, "moe-split-placement/1" and
"gguf-model-fingerprint/1"), which writes the file and describes both; the streaming tree computes both again at load
(src/llama-moe-split.cpp). tests/test_split_link.py holds this reading to the tool's own on a file it wrote.

THE FINGERPRINT IS ONE VALUE, whatever this machine holds of the model: of a single copy (a trunk and its pack,
onboarding/single_copy.py) the experts' first bytes are decoded from the pack, so it is the whole GGUF's; a member file
(onboarding/member_file.py) carries the text it is the sha256 of.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from inference import gguf_sizes

FORMAT = "moe-split-placement/1"
FINGERPRINT_METHOD = "gguf-model-fingerprint/1"
#: the bytes of each tensor's start the fingerprint reads
FINGERPRINT_SAMPLE = 65536


class PlacementUnreadable(ValueError):
    """The placement file is absent, does not parse, or is not a placement."""


class PlacementHashWrong(ValueError):
    """The file's content is not what its hash names: it was edited."""


class FollowPriorInvalid(ValueError):
    """The placement file has no ``follow`` table, or one that does not fit the model. Raised only for a config whose
    member's set follows the session (model.moe_stream_split_follow)."""


@dataclass(frozen=True)
class Placement:
    hash: str  # "sha256:<hex>"
    model_fingerprint: str  # "sha256:<hex>"
    mode: str
    n_embd: int
    n_expert_used: int
    member_experts: tuple[int, ...]  # how many experts each member holds
    # how many each member's FILE holds, where the members run from files of their own experts; None: from whole GGUFs
    file_experts: Optional[tuple[int, ...]] = None


def _layers(entries: list) -> list[dict]:
    return [
        {int(b): sorted(int(e) for e in ids) for b, ids in m["layers"].items()}
        for m in entries
    ]


def _sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def read_placement(path: Path) -> Placement:
    """The placement at ``path``, its hash recomputed from its content."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc["format"] != FORMAT:
            raise PlacementUnreadable(
                f"split placement {path}: format {doc['format']!r} is not {FORMAT}"
            )
        model = doc["model"]
        members = _layers(doc["members"])
        files = _layers(doc["files"]) if "files" in doc else None
        lines = [
            FORMAT,
            f"fingerprint {model['fingerprint']}",
            f"mode {doc['mode']}",
            f"budget_bytes {int(doc['budget']['bytes'])}",
        ]
        for what, sets in (("member", members), ("file", files or [])):
            for i, layers in enumerate(sets):
                lines.append(f"{what} {i}")
                lines += [
                    " ".join(["layer", str(b), *map(str, layers[b])])
                    for b in sorted(layers)
                ]
        content = _sha256("\n".join(lines) + "\n")
        placement = Placement(
            hash=str(doc["hash"]),
            model_fingerprint=str(model["fingerprint"]),
            mode=str(doc["mode"]),
            n_embd=int(model["n_embd"]),
            n_expert_used=int(model["n_expert_used"]),
            member_experts=tuple(sum(map(len, m.values())) for m in members),
            file_experts=(
                None
                if files is None
                else tuple(sum(map(len, m.values())) for m in files)
            ),
        )
    except PlacementUnreadable:
        raise
    except OSError as exc:
        raise PlacementUnreadable(f"split placement {path}: {exc.strerror}") from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PlacementUnreadable(
            f"split placement {path} does not read as {FORMAT}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if content != placement.hash:
        raise PlacementHashWrong(
            f"split placement {path} states {placement.hash} and its content is "
            f"{content}"
        )
    if files is not None:
        if len(files) != len(members):
            raise PlacementUnreadable(
                f"split placement {path}: {len(files)} member file(s) for "
                f"{len(members)} member(s)"
            )
        for i, (held, has) in enumerate(zip(members, files)):
            for b, ids in held.items():
                if lacks := sorted(set(ids) - set(has.get(b, []))):
                    raise PlacementUnreadable(
                        f"split placement {path}: layer {b}, expert {lacks[0]} is "
                        f"member {i}'s and not in its file"
                    )
    return placement


def check_follow_prior(doc: Any, n_expert: int) -> None:
    """Hold a parsed placement file's ``follow`` table, the scores the primary's choice of swaps starts from, to
    dev/moe_stream/split/FOLLOW.md: ``{"misses": {"<layer>": [a number an expert]}}``, ``n_expert`` finite numbers of
    0 or more in each list, and a list for every layer a member holds experts of. FollowPriorInvalid otherwise, saying
    which layer. The table is outside the placement's hash, so nothing else checks it; the tree reads it from the file
    again at load, so nothing is returned. Without the feature it is not looked at (read_placement leaves it alone).
    """
    follow = doc.get("follow")
    if follow is None:
        raise FollowPriorInvalid("it has no follow table")
    misses = follow.get("misses") if isinstance(follow, dict) else None
    if not isinstance(misses, dict):
        raise FollowPriorInvalid("its follow table has no misses, a list a layer")
    for layer, row in misses.items():
        if not (layer.isdecimal() and str(int(layer)) == layer):
            raise FollowPriorInvalid(
                f"its follow table names {layer!r}, which is not a layer's number"
            )
        if not isinstance(row, list) or len(row) != n_expert:
            has = f"{len(row)} numbers" if isinstance(row, list) else "no list"
            raise FollowPriorInvalid(
                f"its follow table has {has} for layer {layer}: the model has "
                f"{n_expert} experts a layer"
            )
        for e, v in enumerate(row):
            number = isinstance(v, (int, float)) and not isinstance(v, bool)
            if not (number and math.isfinite(v) and v >= 0):
                raise FollowPriorInvalid(
                    f"its follow table has {v!r} for layer {layer}, expert {e}: "
                    "card misses a token are a finite number, 0 or more"
                )
    held = {int(b) for m in doc["members"] for b, ids in m["layers"].items() if ids}
    without = sorted(held - {int(b) for b in misses})
    if without:
        raise FollowPriorInvalid(
            "its follow table has no list for layer(s) "
            f"{', '.join(map(str, without))}, of which a member holds experts"
        )


def read_follow_prior(path: Path, n_expert: int) -> None:
    """check_follow_prior on the placement at ``path`` (one read_placement took)."""
    check_follow_prior(json.loads(Path(path).read_text(encoding="utf-8")), n_expert)


def fingerprint_text(path: Path, pack: Optional[Path] = None) -> str:
    """The text whose sha256 is the fingerprint of the GGUF ``path`` names (every part of its set): the headers and up
    to 64 KiB a tensor are read, a few seconds for the largest models. Of a trunk the experts' bytes are decoded from
    ``pack``; ValueError when it is not given, or is not the trunk's own."""
    from gguf import GGUFReader

    arch = ""
    rows = {}
    absent = []
    for i, part in enumerate(gguf_sizes.split_parts(str(path))):
        reader = GGUFReader(part)
        if i == 0:
            arch = reader.get_field("general.architecture").contents()
        if reader.get_field(gguf_sizes.ELIDED_NAMES) is not None:
            absent += gguf_sizes.elided(
                {
                    k: f.contents()
                    for k, f in reader.fields.items()
                    if k.startswith("moe_pack.elided.")
                }
            )
        with open(part, "rb") as f:
            for t in reader.tensors:
                n_bytes = int(t.n_bytes)
                f.seek(int(t.data_offset))
                head = f.read(min(n_bytes, FINGERPRINT_SAMPLE))
                rows[t.name] = (int(t.tensor_type), t.shape, n_bytes, head)
    if absent:
        if pack is None:
            raise ValueError(
                f"{path} is a trunk, whose experts are in their pack only, and no pack "
                "is named (model.ouro_env.LLAMA_MOE_STREAM_PACKED)"
            )
        from onboarding import expert_pack

        try:
            heads = expert_pack.first_bytes(Path(pack), absent, FINGERPRINT_SAMPLE)
        except SystemExit as exc:  # how that module, a command, refuses
            raise ValueError(str(exc)) from exc
        for t in absent:
            rows[t.name] = (t.type, t.dims, t.n_bytes, heads[t.name])
    lines = [FINGERPRINT_METHOD, f"arch {arch}"]
    for name in sorted(rows):
        ttype, shape, n_bytes, head = rows[name]
        dims = ",".join(str(int(d)) for d in shape)
        lines.append(
            f"tensor {name} {ttype} {dims} {n_bytes} {hashlib.sha256(head).hexdigest()}"
        )
    return "\n".join(lines) + "\n"


def model_fingerprint(path: Path, pack: Optional[Path] = None) -> str:
    """The sha256 of fingerprint_text: which model this is, whatever of it this machine holds."""
    return _sha256(fingerprint_text(path, pack))
