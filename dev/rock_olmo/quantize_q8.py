#!/usr/bin/env python3
"""The Q8 step (the operator, 2026-10-31: "we might as well make a quant step standard to save eval time. Q8 is the most
likely end target anyway"; 2026-11-03: "quant all of the models to Q8 then run the chain driver"; rock venv).

A registry name's bf16 `final` (its `path`) -> `<path>-q8_0.gguf` beside it, by llama.cpp's convert_hf_to_gguf.py
--outtype q8_0 (the demo's conversion), written to a temp name and moved into place. Each GGUF is checked against
the HF tokenizer on the training text's reserved tokens: the FIM sentinels and xml7's stop must be one id each, the
same ids, under llama.cpp's special parsing (without it they split into ordinary pieces -- a llama.cpp driver must
tokenize with parse_special and render special tokens on output). A sidecar `<gguf>.json` records the source, the
llama.cpp commit, the size and the token check. An existing GGUF newer than its source is kept (--force rewrites).

  ./.venv/bin/python quantize_q8.py p28c-c7-xml6-r47-s2a p28b-c7-xml5-r46-s2a [...]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import registry  # noqa: E402

LLAMA = Path(os.path.expanduser("~/Repos/llama.cpp"))
CONVERT = LLAMA / "convert_hf_to_gguf.py"
TOKENIZE = LLAMA / "build" / "bin" / "llama-tokenize"
#: the reserved tokens the training text writes as is (the FIM sentinels, xml7's stop): one id each in both tokenizers
CHECK_TEXT = "<|fim_prefix|><species><|extra_id_0|></species><|fim_suffix|></phase><|fim_middle|>"
RESERVED_IDS = (100258, 100256, 100260, 100259)


def gguf_path(src: str) -> Path:
    """The GGUF beside a model directory: .../final -> .../final-q8_0.gguf."""
    p = Path(src)
    return p.parent / f"{p.name}-q8_0.gguf"


def convert_cmd(src: str, tmp: Path) -> list[str]:
    return [sys.executable, str(CONVERT), src, "--outtype", "q8_0", "--outfile", str(tmp)]


def parse_ids(stdout: str) -> list[int]:
    """llama-tokenize --ids prints one list, the last line."""
    line = [ln for ln in stdout.strip().splitlines() if ln.startswith("[")][-1]
    return [int(x) for x in line.strip("[]").split(",") if x.strip()]


def hf_ids(src: str, text: str = CHECK_TEXT) -> list[int]:
    """The source model's own tokenizer (its tokenizer.json) on `text`."""
    from tokenizers import Tokenizer

    return Tokenizer.from_file(os.path.join(src, "tokenizer.json")).encode(text, add_special_tokens=False).ids


def token_check(gguf: Path, src: str) -> dict:
    """The GGUF's ids on CHECK_TEXT (llama.cpp's special parsing) against the source tokenizer's; ok when they are
    equal and every reserved token is its one id."""
    out = subprocess.run([str(TOKENIZE), "-m", str(gguf), "-p", CHECK_TEXT, "--ids", "--no-bos", "--log-disable"],
                         capture_output=True, text=True, check=True).stdout
    ids, ref = parse_ids(out), hf_ids(src)
    return {"text": CHECK_TEXT, "ids": ids, "hf_ids": ref, "ok": ids == ref and all(i in ids for i in RESERVED_IDS)}


def quantize(name: str, reg: dict, force: bool = False) -> dict:
    src = registry.resolve(reg, name)
    out = gguf_path(src)
    if out.exists() and not force and out.stat().st_mtime > max(f.stat().st_mtime for f in Path(src).iterdir()):
        return {"name": name, "gguf": str(out), "kept": True, **json.load(open(f"{out}.json"))}
    tmp = out.with_name(out.name + ".tmp")
    t0 = time.time()
    subprocess.run(convert_cmd(src, tmp), check=True, capture_output=True, text=True)
    os.replace(tmp, out)
    check = token_check(out, src)
    commit = subprocess.run(["git", "-C", str(LLAMA), "log", "-1", "--format=%h %cd", "--date=short"], capture_output=True, text=True).stdout.strip()
    meta = {"name": name, "source": src, "gguf": str(out), "bytes": out.stat().st_size, "outtype": "q8_0", "llama_cpp": commit,
            "token_check": check, "seconds": round(time.time() - t0, 1), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(f"{out}.json", "w"), indent=1)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="registry names (or old names)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    reg = registry.load()
    bad = 0
    for name in a.names:
        m = quantize(name, reg, a.force)
        ok = m["token_check"]["ok"]
        bad += not ok
        how = "kept" if m.get("kept") else f"{m['seconds']} s"
        tokens = "ok" if ok else f"MISMATCH {m['token_check']['ids']}"
        print(f"{name}: {m['gguf']} ({m['bytes'] / 1e9:.2f} GB, {how}), tokens {tokens}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
