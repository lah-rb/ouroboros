#!/usr/bin/env python3
"""Find a drafting scheme for a model on this machine: how many tokens each
stream drafts, by the number of streams writing (model.speculative_scheme).

    cd llmvp && .venv/bin/python llmvp.py --draft-scheme CONFIG [--prompts FILE]
        [--ids A,B] [--streams 1,2,3,4,5,6,8] [--blocks 0,1,2,3,4,5]
        [--rounds 2] [--max-tokens 400] [--margin 0.03] [--check 3,3,3,3]
        [--no-plain] [--no-check] [--out DIR]

(llmvp/dev/draft_scheme.py until 2026-12-10; records written before then
cite dev/draft_scheme.py.)

CONFIG names a config with a drafter (model.speculative_type) and the batched
engine. It is booted in this process tree, not as a server: no port, nothing
on the network, the active config pointer untouched. Stop LLMVP first: the
GPU must be the tool's alone, for room and for timings worth reading.

WHY. A decode step's cost does not grow row by row: it rises in flats by the
rows in the whole batch (on Metal the few-row kernels work in tiles of eight
rows, llmvp/dev/batch_rows_bench.py shows them), and a verify step writes streams x
(block + 1) rows. So the block that pays best shrinks as streams are added,
and where the flats fall is the machine's, the weights' and the build's
(Qwen3.8-27B Q6_K on an M1 Ultra, 2026-11-29: 4 a block for one stream, 3
for two, 1 for four, none from five).

THE PHASES, each in a process of its own (a boot each):

  plain    the config without its drafter: no rollback ring, no drafter
           reading the rows. What the server does without one.
  drafter  the config with its drafter and a rollback ring as long as the
           longest block asked for. For each number of askers, every block
           in turn: the engine drafts that block at every load
           (BatchedEngine.set_draft_scheme), the askers ask, and the engine's
           STEP PROFILE books each step of pure decoding by (streams writing,
           block): tokens and seconds, no prefill and no tail of a stretch in
           it. Block 0 is the drafter loaded and standing down.
  choose   for each number of streams writing, the block with the most
           tokens a second; it must beat standing down by --margin (3%) to
           be taken. The scheme ends where no block does.
  check    in the same boot, the chosen scheme (and each --check scheme)
           against standing down, asked end to end at each number of askers:
           whole stretches, prefill and tails in them.

Every cell asks the same prompts (--rounds x askers of them), so blocks are
compared on the same text. Blocks for one number of askers are run one
after another, in turn up and down, so drift falls on them alike.

OUT (default logs/draft_scheme/<config>_<date>): plain.json,
drafter.json, scheme.json (the profile tables, the scheme and the config
lines), answers.jsonl, and each phase's server log.

PROMPTS: --prompts is a .txt (one a line), a .json list of strings or of
objects with "question" or "prompt" (rules_gold.json works, with --ids to
pick), or a .jsonl of such objects. Without it, sixteen generic questions.
They are asked as the public face asks them (core.inference
run_tool_completion: the config's head, persona and tools).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GENERIC = [
    "Explain how a suspension bridge carries its load, in a few paragraphs.",
    "Write a short guide to keeping a sourdough starter alive.",
    "Describe the water cycle to a ten year old.",
    "What should a beginner know before buying a first telescope?",
    "Summarise the causes of the First World War in plain words.",
    "Give step by step instructions for changing a bicycle tyre.",
    "Explain what a binary search does and why it is fast.",
    "Describe how bees make honey.",
    "What is the difference between weather and climate?",
    "Write a friendly note on how to start running without getting hurt.",
    "Explain how a refrigerator keeps food cold.",
    "Describe the rules of chess to someone who has never played.",
    "How does a vaccine teach the body to defend itself?",
    "Explain compound interest with a small worked example.",
    "Describe how to brew a good cup of tea, and why each step matters.",
    "What makes a volcano erupt?",
]
#: Steps a (streams writing, block) cell needs before its speed is read.
MIN_STEPS = 40


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_prompts(path: Optional[str], ids: str) -> List[str]:
    if not path:
        return list(GENERIC)
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".txt":
        items: list = [line for line in text.splitlines() if line.strip()]
    elif p.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        items = json.loads(text)
    wanted = [i for i in ids.split(",") if i] if ids else None
    out = []
    for it in items:
        if isinstance(it, str):
            out.append((None, it))
        else:
            out.append((it.get("id"), it.get("question") or it.get("prompt")))
    if wanted:
        by_id = {i: q for i, q in out if i is not None}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise SystemExit(f"--ids not in {path}: {', '.join(missing)}")
        return [by_id[i] for i in wanted]
    return [q for _, q in out if q]


def ints(text: str) -> List[int]:
    return [int(x) for x in text.split(",") if x.strip()]


# ── a phase (child process) ────────────────────────────────────────────────


def _diff_blocks(now: dict, was: dict) -> dict:
    """by_block counts of the drafter between two readings."""
    out = {}
    for k, got in (now or {}).items():
        old = (was or {}).get(k) or {"verify_steps": 0, "accepted": 0,
                                     "accepted_hist": [0] * len(got["accepted_hist"])}  # fmt: skip
        n = got["verify_steps"] - old["verify_steps"]
        if n <= 0:
            continue
        a = got["accepted"] - old["accepted"]
        hist = [x - y for x, y in zip(got["accepted_hist"], old["accepted_hist"])]
        out[k] = {"verify_steps": n, "accepted": a, "accepted_hist": hist}
    return out


def _add_profile(total: dict, part: dict) -> None:
    for key, got in part.items():
        t = total.setdefault(key, {"steps": 0, "tokens": 0, "rows": 0, "seconds": 0.0})
        for f in ("steps", "tokens", "rows", "seconds"):
            t[f] += got[f]


def _add_blocks(total: dict, part: dict) -> None:
    for k, got in part.items():
        t = total.setdefault(
            k, {"verify_steps": 0, "accepted": 0,
                "accepted_hist": [0] * len(got["accepted_hist"])}  # fmt: skip
        )
        t["verify_steps"] += got["verify_steps"]
        t["accepted"] += got["accepted"]
        t["accepted_hist"] = [
            x + y for x, y in zip(t["accepted_hist"], got["accepted_hist"])
        ]


async def _phase(a) -> dict:
    from core import config as C

    path = C.resolve_config_path(a.config)
    if path is None:
        raise SystemExit(f"no config named {a.config!r}")
    cfg = C.load_config(path)
    m = cfg.model
    if m.speculative_type is None:
        raise SystemExit(f"{a.config}: no drafter (model.speculative_type)")
    blocks = sorted(set(ints(a.blocks)) | {0})
    if a.phase == "plain":
        m.speculative_type = None
    else:
        m.speculative_n_max = max(1, max(blocks))  # sizes the rollback ring
    m.speculative_scheme = None
    m.speculative_max_streams = None

    from core import inference
    from core.lifecycle import initialize_server_async, shutdown_server_async
    from core.pair_times import PairTimes
    from inference.backends.factory import get_backend, this_process_is_a_gate

    this_process_is_a_gate()
    prompts = load_prompts(a.prompts, a.ids)
    streams = ints(a.streams)
    t0 = time.perf_counter()
    await initialize_server_async()
    backend = get_backend()
    engine = getattr(backend, "_engine", None)
    if engine is None or not hasattr(engine, "step_profile"):
        raise SystemExit("the backend has no batched engine with a step profile")
    seats = len(getattr(backend, "_engine_seats", []) or [])
    spec = engine._spec
    facts = {
        "config": a.config,
        "phase": a.phase,
        "boot_seconds": round(time.perf_counter() - t0, 1),
        "seats": seats,
        "rollback_ring": int(engine.profile.rs_ring),
        "drafter_n_max": int(spec.n_max) if spec is not None else None,
        "prompts": len(prompts),
        "max_tokens": a.max_tokens,
    }
    if seats and max(streams) > seats:
        say(f"   only {seats} seats: more askers than that wait for one")
    if a.phase == "drafter":
        if spec is None or not spec.enabled:
            raise SystemExit("the drafter did not load")
        why = engine.profile.draft_refusal(max(blocks))
        if why:
            raise SystemExit(why)
        blocks = [k for k in blocks if k <= spec.n_max]
    say(f"   up: {json.dumps(facts)}")
    answers = open(Path(a.out) / "answers.jsonl", "a", encoding="utf-8")

    async def cell(askers: int, label: dict) -> dict:
        texts = [prompts[i % len(prompts)] for i in range(a.rounds * askers)]
        queue: asyncio.Queue = asyncio.Queue()
        for i, t in enumerate(texts):
            queue.put_nowait((i, t))
        got = []

        async def seat():
            while True:
                try:
                    i, text = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                t = time.perf_counter()
                row = {"i": i, "error": None, "text": "", "tokens": 0}
                try:
                    out = await inference.run_tool_completion(
                        prompt=text,
                        max_tokens=a.max_tokens,
                        times=PairTimes(text, "draft_scheme"),
                    )
                    row["text"] = out.text
                    row["tokens"] = int(out.generated_tokens or out.tokens_generated)
                except Exception as e:  # noqa: BLE001 -- an error is a result
                    row["error"] = f"{type(e).__name__}: {e}"[:300]
                row["seconds"] = round(time.perf_counter() - t, 2)
                got.append(row)

        engine.step_profile(reset=True)
        before = spec.stats().get("by_block", {}) if spec is not None else {}
        t = time.perf_counter()
        await asyncio.gather(*(seat() for _ in range(askers)))
        wall = time.perf_counter() - t
        profile = engine.step_profile(reset=True)
        by_block = (
            _diff_blocks(spec.stats().get("by_block", {}), before)
            if spec is not None
            else {}
        )
        for r in got:
            answers.write(json.dumps({**label, "askers": askers, **r}) + "\n")
        answers.flush()
        tokens = sum(r["tokens"] for r in got)
        return {
            **label,
            "askers": askers,
            "answers": len(got),
            "errors": sum(1 for r in got if r["error"]),
            "empty": sum(1 for r in got if not r["error"] and not r["text"].strip()),
            "tokens": tokens,
            "seconds": round(wall, 2),
            "tokens_per_second": round(tokens / wall, 3) if wall else None,
            "profile": profile,
            "by_block": by_block,
        }

    result = {**facts, "cells": [], "checks": []}
    out_file = Path(a.out) / f"{a.phase}.json"
    try:
        await cell(1, {"warm": True})  # the first decodes after a boot are slow
        for turn, askers in enumerate(streams):
            order = blocks if a.phase == "drafter" else [0]
            if turn % 2:
                order = list(reversed(order))
            for k in order:
                if a.phase == "drafter":
                    engine.set_draft_scheme([k] * max(max(streams), seats or 1))
                got = await cell(askers, {"block": k})
                result["cells"].append(got)
                key = f"{askers},{k}"
                steady = got["profile"].get(key) or {}
                say(
                    f"   {askers:2d} askers, block {k}: {got['tokens_per_second']} tok/s "
                    f"end to end; {steady.get('tokens_per_second')} with {askers} "
                    f"writing ({steady.get('steps', 0)} steps)"
                    + (f"; errors {got['errors']}" if got["errors"] else "")
                )
                json.dump(result, open(out_file, "w"), indent=1)
        if a.phase == "drafter" and not a.no_check:
            table = profile_table([result])
            scheme = choose(table, blocks, a.margin)["scheme"]
            result["chosen"] = scheme
            checks = [("chosen", scheme)] + [
                (f"check {s}", ints(s)) for s in a.check if s
            ]
            checks.append(("standing down", [0]))
            say(f"   chosen {scheme}; checking it end to end")
            for turn, askers in enumerate(streams):
                order = checks if turn % 2 == 0 else list(reversed(checks))
                for name, s in order:
                    if not any(s):
                        engine.set_draft_scheme([0])
                    else:
                        engine.set_draft_scheme([min(k, spec.n_max) for k in s])
                    got = await cell(askers, {"check": name, "scheme": s})
                    result["checks"].append(got)
                    say(
                        f"   {askers:2d} askers, {name} {s}: "
                        f"{got['tokens_per_second']} tok/s end to end"
                    )
                    json.dump(result, open(out_file, "w"), indent=1)
    finally:
        answers.close()
        json.dump(result, open(out_file, "w"), indent=1)
        await shutdown_server_async()
    return result


# ── reading ────────────────────────────────────────────────────────────────


def profile_table(phases: List[dict]) -> Dict[tuple, dict]:
    """{(streams writing, block): pooled step profile} over the sweep cells."""
    total: Dict[str, dict] = {}
    for ph in phases:
        for c in ph.get("cells", []):
            if not c.get("warm"):
                _add_profile(total, c["profile"])
    out = {}
    for key, t in total.items():
        w, k = (int(x) for x in key.split(","))
        out[(w, k)] = {
            **t,
            "tokens_per_second": t["tokens"] / t["seconds"] if t["seconds"] else 0.0,
            "tokens_per_step": t["tokens"] / t["steps"] if t["steps"] else 0.0,
            "rows_per_step": t["rows"] / t["steps"] if t["steps"] else 0.0,
        }
    return out


def choose(table: Dict[tuple, dict], blocks: List[int], margin: float) -> dict:
    """The block for each number of streams writing, and the scheme."""
    writing = sorted({w for w, _ in table})
    picks: Dict[int, dict] = {}
    for w in writing:
        down = table.get((w, 0))
        if not down or down["steps"] < MIN_STEPS:
            continue
        best_k, best = 0, down["tokens_per_second"]
        for k in blocks:
            got = table.get((w, k))
            if k == 0 or not got or got["steps"] < MIN_STEPS:
                continue
            if got["tokens_per_second"] > best:
                best_k, best = k, got["tokens_per_second"]
        if best_k and best < down["tokens_per_second"] * (1 + margin):
            best_k = 0
        picks[w] = {
            "block": best_k,
            "against_standing_down": best / down["tokens_per_second"],
        }
    top = max(picks, default=0)
    scheme, guessed = [], []
    for w in range(1, top + 1):
        if w in picks:
            scheme.append(picks[w]["block"])
            continue
        # not measured: the smaller of the nearest measured neighbours
        lo = max((x for x in picks if x < w), default=None)
        hi = min((x for x in picks if x > w), default=None)
        near = [picks[x]["block"] for x in (lo, hi) if x is not None]
        scheme.append(min(near) if near else 0)
        guessed.append(w)
    while scheme and scheme[-1] == 0:
        scheme.pop()
    return {
        "scheme": scheme,
        "picks": picks,
        "guessed": [w for w in guessed if w <= len(scheme)],
    }


def report(out: Path, plain: Optional[dict], drafter: dict, margin: float) -> dict:
    blocks = sorted(
        {c["block"] for c in drafter["cells"] if "block" in c and not c.get("warm")}
    )
    table = profile_table([drafter])
    ptable = profile_table([plain]) if plain else {}
    pick = choose(table, blocks, margin)
    writing = sorted(
        {w for w, _ in table if table.get((w, 0), {}).get("steps", 0) >= MIN_STEPS}
    )
    lines = []
    lines.append(
        "Tokens a second with that many streams writing (steps of pure decoding), "
        "against the drafter standing down; in brackets the rows a step:"
    )
    head = (
        "| Writing | Plain | Standing down | "
        + " | ".join(f"{k} a block" for k in blocks if k)
        + " | Chosen |"
    )
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for w in writing:
        down = table[(w, 0)]["tokens_per_second"]
        p = ptable.get((w, 0))
        cells = []
        for k in blocks:
            if not k:
                continue
            got = table.get((w, k))
            if not got or got["steps"] < MIN_STEPS:
                cells.append("-")
                continue
            cells.append(
                f"{got['tokens_per_second'] / down:.2f}x ({got['rows_per_step']:.0f})"
            )
        lines.append(
            f"| {w} | {p['tokens_per_second']:.1f} | "
            if p and p["steps"] >= MIN_STEPS
            else f"| {w} | - | "
        )
        lines[-1] += (
            f"{down:.1f} | "
            + " | ".join(cells)
            + f" | {pick['picks'].get(w, {}).get('block', '-')} |"
        )
    # Each cell's own block only: a stream near its token budget drafts
    # fewer, and those short blocks are not the block the cell asked for.
    acc = {}
    for c in drafter["cells"]:
        own = (c.get("by_block") or {}).get(str(c.get("block")))
        if not c.get("warm") and own:
            _add_blocks(acc, {str(c["block"]): own})
    lines.append("")
    lines.append("The drafter's own counts, by block:")
    lines.append(
        "| Block | Drafts accepted | Tokens a verify step | Draft j taken (j = 1, 2, ...) |"
    )
    lines.append("|---|---|---|---|")
    for k in sorted(acc, key=int):
        t = acc[k]
        n, kk = t["verify_steps"], int(k)
        if not n or not kk:
            continue
        hist = t["accepted_hist"]
        reach = [sum(hist[j:]) / n for j in range(1, kk + 1)]
        lines.append(
            f"| {kk} | {t['accepted'] / (n * kk):.0%} | {(t['accepted'] + n) / n:.2f} | "
            + ", ".join(f"{r:.0%}" for r in reach)
            + " |"
        )
    checks = drafter.get("checks") or []
    if checks:
        lines.append("")
        lines.append(
            "End to end in the same boot, tokens a second (against standing down):"
        )
        names = []
        for c in checks:
            if c["check"] not in names:
                names.append(c["check"])
        lines.append("| Askers | " + " | ".join(names) + " | Plain |")
        lines.append("|" + "---|" * (len(names) + 2))
        for askers in sorted({c["askers"] for c in checks}):
            row = {c["check"]: c for c in checks if c["askers"] == askers}
            down = row.get("standing down", {}).get("tokens_per_second") or 0
            cells = []
            for n in names:
                v = row.get(n, {}).get("tokens_per_second")
                cells.append(
                    "-"
                    if v is None
                    else (
                        f"{v:.1f}"
                        if n == "standing down" or not down
                        else f"{v:.1f} ({v / down:.2f}x)"
                    )
                )
            pl = [
                c
                for c in (plain or {}).get("cells", [])
                if c["askers"] == askers and not c.get("warm")
            ]
            pv = pl[0]["tokens_per_second"] if pl else None
            lines.append(
                f"| {askers} | "
                + " | ".join(cells)
                + f" | {f'{pv:.1f}' if pv is not None else '-'} |"
            )
    scheme = pick["scheme"]
    yaml = (
        "model:\n"
        f"  speculative_n_max: {max(scheme)}\n"
        f"  speculative_scheme: {scheme}\n"
        "  # and no speculative_max_streams"
        if scheme
        else "# no block beat standing down: leave the drafter out of this config"
    )
    lines += ["", "Config lines:", "", yaml]
    if pick["guessed"]:
        lines.append(
            f"(not measured, taken from their neighbours: {pick['guessed']} streams writing)"
        )
    text = "\n".join(lines)
    summary = {
        "config": drafter.get("config"),
        "margin": margin,
        "scheme": scheme,
        "picks": {str(w): v for w, v in pick["picks"].items()},
        "guessed": pick["guessed"],
        "profile": {f"{w},{k}": v for (w, k), v in sorted(table.items())},
        "plain_profile": {f"{w},{k}": v for (w, k), v in sorted(ptable.items())},
        "acceptance_by_block": acc,
        "report": text,
    }
    json.dump(summary, open(out / "scheme.json", "w"), indent=1)
    (out / "scheme.md").write_text(text + "\n", encoding="utf-8")
    return summary


# ── the parent ─────────────────────────────────────────────────────────────


def _server_running() -> Optional[int]:
    from api.main import PID_FILE

    try:
        pid = int(open(PID_FILE).read().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return None
    try:
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)],
                             capture_output=True, text=True).stdout  # fmt: skip
    except OSError:
        return None
    return pid if "api/main.py" in cmd else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--prompts")
    ap.add_argument("--ids", default="")
    ap.add_argument("--streams", default="1,2,3,4,5,6,8")
    ap.add_argument("--blocks", default="0,1,2,3,4,5")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--check", action="append", default=[],
                    help="a scheme to check end to end beside the chosen one, as 3,3,3,3")  # fmt: skip
    ap.add_argument("--no-plain", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--report-only", action="store_true",
                    help="read OUT's plain.json and drafter.json again")  # fmt: skip
    ap.add_argument("--out")
    ap.add_argument("--phase", choices=("plain", "drafter"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    out = Path(a.out or ROOT / "logs" / "draft_scheme"
               / f"{Path(a.config).stem}_{time.strftime('%Y%m%d_%H%M')}")  # fmt: skip
    a.out = str(out)
    out.mkdir(parents=True, exist_ok=True)

    if a.phase:
        logging.basicConfig(
            filename=str(out / f"{a.phase}.log"),
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        asyncio.run(_phase(a))
        return 0

    if not a.report_only:
        pid = _server_running()
        if pid:
            raise SystemExit(
                f"LLMVP is running (pid {pid}): stop it first, the GPU must be free"
            )
        argv = [
            sys.executable,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--out",
            str(out),
        ]
        phases = ([] if a.no_plain else ["plain"]) + ["drafter"]
        for ph in phases:
            say(f"== {ph} ({a.config})")
            rc = subprocess.run([*argv, "--phase", ph], cwd=str(ROOT)).returncode
            from inference.attention_record import notices

            for line in notices((out / (ph + ".log")).read_text()):
                say(f"   {line}")
            if rc != 0:
                say(f"   the {ph} phase ended with {rc}; see {out / (ph + '.log')}")
                return rc
    plain = (
        json.load(open(out / "plain.json")) if (out / "plain.json").exists() else None
    )
    drafter = json.load(open(out / "drafter.json"))
    got = report(out, plain, drafter, a.margin)
    print(got["report"])
    say(f"written: {out / 'scheme.json'}, {out / 'scheme.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
