#!/usr/bin/env python3
"""§24's owed item 1: a larger copy_suffix set for the stage-0 trigger (PROCEDURE §24 conclusion; §27 uses it).

The current 402 items (134 copy_suffix) come first, unchanged, so old readings stay comparable; new copy_suffix
items are drawn from the same stage-0 val documents (their plain twins: the raw text) with a fresh seed, class
copy_suffix only (numeric / word halves), and any duplicate of an existing item is dropped.

  ./.venv/bin/python fim_items_extend.py --docs ~/corpora/rock-olmo-training/v6/stage0/docs \\
      --items ~/corpora/rock-olmo-training/v6/stage0/docs/fim_recovery_items.json --n 900 \\
      --out ~/corpora/rock-olmo-training/v6/stage0/docs/fim_recovery_items_1k.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fim_transform import recovery_items  # noqa: E402


def val_docs(docs_dir: str) -> list[dict]:
    out, seen = [], set()
    for name in ("pes2o", "wiki", "dclm"):
        for line in open(os.path.join(docs_dir, f"{name}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r.get("val") and str(r.get("source", "")).startswith("plain/") and r["doc_id"] not in seen:
                seen.add(r["doc_id"])
                out.append({"doc_id": r["doc_id"], "subset": name, "text": r["text"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--n", type=int, default=900, help="new copy_suffix items to draw (half numeric, half word)")
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--window", type=int, default=1500)
    ap.add_argument("--per-doc", type=int, default=4, help="items a document may give (fim_transform draws 2; 360 written val docs)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    old = json.load(open(a.items))
    docs = val_docs(a.docs)
    key = lambda it: (it["doc_id"], it["answer"], it["prefix"][-40:])  # noqa: E731
    have = {key(it) for it in old}
    new = [it for it in recovery_items(docs, random.Random(a.seed), a.n, ("copy_suffix",), window=a.window, per_doc=a.per_doc) if key(it) not in have]
    items = old + new
    json.dump(items, open(a.out, "w"), indent=0)
    by = collections.Counter(it["class"] for it in items)
    print(f"val docs {len(docs)}; old {len(old)} (copy_suffix {sum(it['class'] == 'copy_suffix' for it in old)}); new {len(new)}; "
          f"total {len(items)} by class {dict(by)} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
