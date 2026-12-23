"""A split model's placement file and the fingerprint of the weights it was made for, as this machine's boot checks
them (inference/split_link.py) before any member is asked.

The formats are the placement tool's (dev/moe_stream/split/placement.py, "moe-split-placement/1" and
"gguf-model-fingerprint/1"), which writes the file and describes both; the streaming tree computes both again at load
(src/llama-moe-split.cpp). tests/test_split_link.py holds this reading to the tool's own on a file it wrote.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from inference import gguf_sizes

FORMAT = "moe-split-placement/1"
FINGERPRINT_METHOD = "gguf-model-fingerprint/1"
#: the bytes of each tensor's start the fingerprint reads
FINGERPRINT_SAMPLE = 65536


class PlacementUnreadable(ValueError):
    """The placement file is absent, does not parse, or is not a placement."""


class PlacementHashWrong(ValueError):
    """The file's content is not what its hash names: it was edited."""


@dataclass(frozen=True)
class Placement:
    hash: str  # "sha256:<hex>"
    model_fingerprint: str  # "sha256:<hex>"
    mode: str
    n_embd: int
    n_expert_used: int
    member_experts: tuple[int, ...]  # how many experts each member holds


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
        members = [
            {int(b): sorted(int(e) for e in ids) for b, ids in m["layers"].items()}
            for m in doc["members"]
        ]
        lines = [
            FORMAT,
            f"fingerprint {model['fingerprint']}",
            f"mode {doc['mode']}",
            f"budget_bytes {int(doc['budget']['bytes'])}",
        ]
        for i, layers in enumerate(members):
            lines.append(f"member {i}")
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
    return placement


def model_fingerprint(path: Path) -> str:
    """The fingerprint of the GGUF ``path`` names (every part of its set): the headers and up to 64 KiB a tensor are
    read, a few seconds for the largest models."""
    from gguf import GGUFReader

    arch = ""
    tensors = {}
    for i, part in enumerate(gguf_sizes.split_parts(str(path))):
        reader = GGUFReader(part)
        if i == 0:
            arch = reader.get_field("general.architecture").contents()
        with open(part, "rb") as f:
            for t in reader.tensors:
                n_bytes = int(t.n_bytes)
                f.seek(int(t.data_offset))
                head = hashlib.sha256(f.read(min(n_bytes, FINGERPRINT_SAMPLE)))
                dims = ",".join(str(int(d)) for d in t.shape)
                tensors[t.name] = (
                    f"tensor {t.name} {int(t.tensor_type)} {dims} {n_bytes} "
                    f"{head.hexdigest()}"
                )
    lines = [FINGERPRINT_METHOD, f"arch {arch}", *(tensors[n] for n in sorted(tensors))]
    return _sha256("\n".join(lines) + "\n")
