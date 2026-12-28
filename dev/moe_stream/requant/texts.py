#!/usr/bin/env python3
"""The bench's two texts (reference.yaml S12): what the matrix is calibrated on, and what the candidates are scored on.

    texts.py --config C --calibration FILE [FILE ...] --score FILE:CHUNKS [...] --out DIR

A FILE is a text, read with the model's special tokens parsed (write a turn as the model sees it, its template included), or token ids (*.ids).
DIR/calibration.txt: the calibration files, dealt out in pieces of 512 tokens so that any prefix holds a part of every file. DIR/calibration.json: its tokens, which bench.py makes the pass's time limit from. DIR/score.json: the first
CHUNKS x 512 tokens of each scored file, as ids. Refused where 60 characters of a scored chunk stand in the calibration text: a matrix judged on its own text
says nothing. No card: the vocabulary is all that is loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llmvp"))

from core.config import load_named_config  # noqa: E402
from ouro_llama import _lib  # noqa: E402
from ouro_llama.core import Model  # noqa: E402

CHUNK = 512
SHARED = 60


def deal(pieces: dict) -> list:
    """Every file's pieces in one order: by their place in their own file, so the files run beside each other."""
    placed = [
        ((k + 0.5) / len(p), name, piece)
        for name, p in pieces.items()
        for k, piece in enumerate(p)
    ]
    return [piece for _, _, piece in sorted(placed, key=lambda x: x[:2])]


def overlaps(calibration: list, chunk: str) -> bool:
    """Whether SHARED characters of the chunk (not one character repeated) stand in a calibration text."""
    for k in range(0, len(chunk) - SHARED + 1, SHARED // 2):
        part = chunk[k : k + SHARED]
        if len(set(part)) > 8 and any(part in text for text in calibration):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="a streamed config: its model and bundle")  # fmt: skip
    ap.add_argument("--calibration", type=Path, nargs="+", required=True)
    ap.add_argument("--score", nargs="+", required=True, metavar="FILE:CHUNKS")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    model = load_named_config(a.config).model
    _lib.load(model.ouro_bundle)
    m = Model(str(model.path), {"vocab_only": True})

    def ids_of(path: Path) -> list:
        if path.suffix == ".ids":
            return [int(v) for v in path.read_text().split()]
        return list(m.tokenize(path.read_bytes(), add_special=False, parse_special=True))  # fmt: skip

    def text_of(ids: list) -> str:
        return m.detokenize(ids, special=True).decode("utf-8", errors="replace")

    files = {p.name: ids_of(p) for p in a.calibration}
    texts = [text_of(ids) for ids in files.values()]
    chunks = []
    for item in a.score:
        path, _, n = item.rpartition(":")
        ids = ids_of(Path(path))
        if len(ids) < int(n) * CHUNK:
            sys.exit(f"{path}: {len(ids)} tokens, {int(n) * CHUNK} wanted")
        for c in range(int(n)):
            chunk = ids[c * CHUNK : (c + 1) * CHUNK]
            if overlaps(texts, text_of(chunk)):
                sys.exit(f"{path}: chunk {c} stands in the calibration text")
            chunks.append({"text": Path(path).stem, "ids": chunk})
    pieces = {n: [ids[k : k + CHUNK] for k in range(0, len(ids), CHUNK)] for n, ids in files.items()}  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "calibration.txt").write_text("".join(map(text_of, deal(pieces))))
    n_tokens = sum(map(len, files.values()))
    (a.out / "calibration.json").write_text(json.dumps({"tokens": n_tokens}))
    (a.out / "score.json").write_text(json.dumps(chunks))
    print(f"{n_tokens} calibration tokens of {len(files)} files, {len(chunks)} chunks to score")  # fmt: skip


if __name__ == "__main__":
    main()
