#!/usr/bin/env python3
"""Print each vision_cost record's accounting: measured first request, logged parts, encoder alone, context sizing.

Reads the records measure_vision_cost.py writes (one JSON per config), a directory of them, or a bundle of the
form {"runs": [{"record": ...}, ...]} (results_rig_20261220/).

    python3 dev/vision_cost/summarize_records.py dev/vision_cost/results_3060_20261220
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MIB = 1024**2


def records(paths: list[str]) -> list[dict]:
    out: list[dict] = []
    for arg in paths:
        p = Path(arg)
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        for f in files:
            data = json.loads(f.read_text())
            if isinstance(data, dict) and "runs" in data:
                out.extend(run["record"] for run in data["runs"])
            elif isinstance(data, list):
                out.extend(data)
            else:
                out.append(data)
    return out


def mib_by_path(d: dict | None) -> str:
    if not d:
        return "none"
    return json.dumps(
        {
            path: {dev: round(b / MIB) for dev, b in by_dev.items()}
            for path, by_dev in d.items()
        }
    )


def fmt(d: dict | None) -> str:
    if not d:
        return "-"
    return " ".join(
        f"{k}:{v:,.0f}" for k, v in d.items() if not str(k).startswith("card_used")
    )


def show(r: dict) -> None:
    g = r.get("governor") or {}
    cfg = g.get("config") or {}
    print(
        f"\n## {r.get('config')}  [{r.get('outcome')}]  {r.get('memory_kind')}  args: {r.get('config_arg')}"
    )
    print(
        f"  adapter file {(r.get('adapter') or {}).get('file_mib')} MiB; vision_n_ctx {cfg.get('vision_n_ctx')};"
        f" n_ctx {cfg.get('n_ctx')}; window {cfg.get('stream_context_limit')}; paths {cfg.get('vision_paths')};"
        f" image cap tokens {cfg.get('vision_image_max_tokens')}"
    )
    print(
        f"  recorded figure (MiB): {mib_by_path(cfg.get('vision_first_request_bytes'))}"
    )
    print(
        f"  governor formula first request (MiB): {mib_by_path(g.get('formula_first_request_bytes'))};"
        f" encoder guess {round((g.get('unmeasured_encoder_bytes') or 0) / MIB)}"
    )
    held = g.get("held_change") or {}
    if held:
        print(
            f"  held change: vision_n_ctx {held.get('vision_n_ctx')}, formula first request"
            f" {mib_by_path(held.get('formula_first_request_bytes'))}"
        )
    for name, path in (r.get("paths") or {}).items():
        first = path.get("first") or {}
        print(
            f"  [{name}] text streams {path.get('text_streams')}: measured first {fmt(first.get('measured_delta_mib'))};"
            f" logged {fmt(first.get('logged_mib'))}; unexplained {fmt(first.get('unexplained_mib'))};"
            f" all copies {fmt((path.get('all_copies') or {}).get('delta'))}"
        )
        for dev, comps in (first.get("components") or {}).items():
            print(
                f"      {dev}: " + "; ".join(f"{k} {v:,.1f}" for k, v in comps.items())
            )
    alone = r.get("encoder_alone") or {}
    deltas = alone.get("deltas") or {}
    if deltas:
        print(
            f"  encoder alone: image tokens {alone.get('image_tokens')},"
            f" projector load {fmt(deltas.get('model_vocab_only->projector_loaded'))},"
            f" growth at encode {fmt(deltas.get('projector_loaded->after_encode_1'))}"
        )
    for n_ctx, sizing in (r.get("context_sizing") or {}).items():
        if not isinstance(sizing, dict) or "contexts" not in sizing:
            continue
        for c in (sizing.get("contexts") or [])[:1]:
            kv = sum(line["mib"] for line in c.get("kv_lines", []))
            print(
                f"  sizing n_ctx {n_ctx}: KV {kv:,.0f}; recurrent {c.get('rs_total_mib')};"
                f" compute {fmt(c.get('compute'))}; staging {c.get('ar_staging_mib')}"
            )
        if sizing.get("error"):
            print(f"  sizing n_ctx {n_ctx}: ERROR {str(sizing['error'])[:200]}")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for r in records(sys.argv[1:]):
        show(r)


if __name__ == "__main__":
    main()
