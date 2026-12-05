#!/usr/bin/env python3
"""Blind panel for the disputed calls: three judges score each scenario's four outputs.

For every (call, scenario, sample), the outputs at the four effort levels are shown as candidates A-D
in an order shuffled separately for each judge. The judge never sees an effort, a level, a token count
or a timing. Judges are `claude -p` (Sonnet 5.5) runs with no tools, no project context and no memory,
started in an empty directory.

    uv run python dev/effort_line/disputed_calls/judge.py [--judges 3] [--parallel 6]

Writes judgements.jsonl (one row per judge per group) and prints the per-call, per-level table.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pathlib
import random
import re
import statistics
import sys
import tempfile
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenarios as S  # noqa: E402

GEN = HERE / "generations.jsonl"
OUT = HERE / "judgements.jsonl"
MODEL = "claude-sonnet-5-5"
LABELS = "ABCD"

STEP = {
    "rewrite_frame_turn": (
        "An automated coding agent edits the MODULE FRAME of a Python file: imports, module-level constants "
        "and statements. Function and class bodies are frozen and cannot change. The edit must make the "
        "required change exactly, change nothing else, and keep the file valid. A candidate marked SPLICE "
        "FAILED produced a frame the agent could not use, so the agent falls back to rewriting the whole file "
        "(slow and risky)."
    ),
    "localize_fix_target": (
        "An automated coding agent reads error evidence and names the ONE place in the file to fix: a symbol "
        "(function or method) or the module scope (e.g. a missing import), plus a one-line change spec. A "
        "wrong target sends the repair to the wrong code. NO TARGET means the agent falls back to rewriting "
        "the whole file (slow and risky). Judge whether the target is where the fault actually is, and "
        "whether the change spec would fix it."
    ),
    "translate_data_ops_turn": (
        "An automated coding agent turns a prose change request into precise edits of a data file. The "
        "result must make exactly the requested change and nothing else. DEFERRED means the edits could not "
        "be produced or applied, so the agent falls back to rewriting the whole file (slow and risky)."
    ),
    "derive_project_goals": (
        "An automated coding agent turns a project objective into its list of functional goals. Each goal "
        "is later tested independently in an interactive session, and the list defines 'done'. A good list "
        "covers every capability the objective promises and adds none it does not; each goal tests exactly "
        "one capability; goals run from foundational to integrative. NO GOALS PARSED means the step failed."
    ),
}


def _inputs(call: str, sid: str) -> str:
    if call == "rewrite_frame_turn":
        sc = next(s for s in S.FRAME if s["id"] == sid)
        return (
            f"Directive: {sc['directive']}\nRoot cause: {sc['root_cause']}\nRequired change: "
            f"{sc['change_spec']}\n\nThe file ({sc['path']}):\n```python\n{sc['content']}```"
        )
    if call == "localize_fix_target":
        sc = next(s for s in S.LOCALIZE if s["id"] == sid)
        return (
            f"Directive: {sc['directive']}\n\nError evidence:\n{sc['evidence']}\n\nThe file ({sc['path']}):\n"
            f"```python\n{sc['content']}```"
        )
    if call == "translate_data_ops_turn":
        sc = next(s for s in S.TRANSLATE if s["id"] == sid)
        return f"Change request: {sc['spec']}\n\nThe file ({sc['path']}):\n```json\n{sc['content']}\n```"
    sc = next(s for s in S.GOALS if s["id"] == sid)
    mods = "\n".join(f"- {f}: {r}" for f, r in sc["modules"])
    return f"Objective: {sc['objective']}\n\nArchitecture modules:\n{mods}"


def _prompt(call, sid, cands) -> str:
    body = "\n\n".join(f"=== Candidate {lab} ===\n{art}" for lab, art in cands)
    return (
        f"You are judging the outputs of one step of an automated coding agent.\n\nTHE STEP\n{STEP[call]}\n\n"
        f"THE INPUTS\n{_inputs(call, sid)}\n\nFOUR CANDIDATE OUTPUTS (independent attempts at the same step)\n\n"
        f"{body}\n\n"
        "Score each candidate from 1 (useless or harmful) to 10 (exactly right), judging how well it serves "
        "the step's purpose: correctness first, then completeness, then not doing more than asked. Candidates "
        "may tie. Reply with ONLY a JSON object, no other text:\n"
        '{"scores": {"A": n, "B": n, "C": n, "D": n}, "best": "<letter>", "reason": "<one sentence>"}'
    )


def _order(key: str, judge: int, n: int) -> list[int]:
    rng = random.Random(int(hashlib.sha256(f"{key}|{judge}".encode()).hexdigest(), 16))
    idx = list(range(n))
    rng.shuffle(idx)
    return idx


async def _ask(prompt: str, cwd: str) -> str:
    # The invocation of llmvp/inference/providers/claude_cli.py (tools removed from view, MCP sealed,
    # one turn), plus a judge system prompt in place of the default and no saved session.
    proc = await asyncio.create_subprocess_exec(
        "claude", "-p", "--model", MODEL, "--output-format", "text", "--max-turns", "1",
        "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        "--system-prompt", "You are an impartial judge of software-engineering outputs. Reply in the exact format asked.",
        "--no-session-persistence",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
    )  # fmt: skip
    out, err = await proc.communicate(prompt.encode())
    if proc.returncode:
        raise RuntimeError(f"claude rc={proc.returncode}: {err.decode()[-300:]}")
    return out.decode()


def _parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d.get("scores"), dict) else None
    except json.JSONDecodeError:
        return None


async def judge_all(n_judges: int, parallel: int) -> None:
    rows = [json.loads(x) for x in GEN.read_text().splitlines()]
    groups: dict = defaultdict(dict)
    for r in rows:
        groups[(r["call"], r["scenario"], r["sample"])][r["level"]] = r
    done = set()
    if OUT.exists():
        for x in OUT.read_text().splitlines():
            j = json.loads(x)
            done.add((j["call"], j["scenario"], j["sample"], j["judge"]))
    sem = asyncio.Semaphore(parallel)
    cwd = tempfile.mkdtemp(prefix="blind_judge_")

    async def one(key, levels_map, judge):
        call, sid, sample = key
        if (call, sid, sample, judge) in done:
            return
        levels = sorted(levels_map)
        order = _order(f"{call}|{sid}|{sample}", judge, len(levels))
        cands = [(LABELS[i], levels_map[levels[o]]["artifact"]) for i, o in enumerate(order)]
        label_level = {LABELS[i]: levels[o] for i, o in enumerate(order)}
        async with sem:
            parsed, raw = None, ""
            for _attempt in range(2):
                try:
                    raw = await _ask(_prompt(call, sid, cands), cwd)
                    parsed = _parse(raw)
                except Exception as e:  # noqa: BLE001
                    raw = repr(e)
                if parsed:
                    break
        row = dict(
            call=call, scenario=sid, sample=sample, judge=judge, label_level=label_level,
            scores={str(label_level[k]): v for k, v in (parsed or {}).get("scores", {}).items() if k in label_level},
            best=label_level.get((parsed or {}).get("best", "")),
            reason=(parsed or {}).get("reason", ""), raw=None if parsed else raw[-500:],
        )  # fmt: skip
        with OUT.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{call:24s} {sid:24s} s{sample} judge {judge}: {row['scores']} best={row['best']}", flush=True)

    await asyncio.gather(
        *(one(k, v, j) for k, v in groups.items() for j in range(n_judges) if len(v) == 4)
    )


def report() -> None:
    gens = [json.loads(x) for x in GEN.read_text().splitlines()]
    judg = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    print("\n| call | effort | mean judge score | judged best | objective check | mean tokens | mean secs |")
    print("|---|---|---|---|---|---|---|")
    for call in STEP:
        for level in sorted({g["level"] for g in gens if g["call"] == call}):
            g = [x for x in gens if x["call"] == call and x["level"] == level]
            sc = [j["scores"].get(str(level)) for j in judg if j["call"] == call]
            sc = [s for s in sc if isinstance(s, (int, float))]
            best = sum(1 for j in judg if j["call"] == call and j["best"] == level)
            nj = len({(j["scenario"], j["sample"], j["judge"]) for j in judg if j["call"] == call})
            corr = [x["correct"] for x in g if x["correct"] is not None]
            toks = [sum(c.get("tokens") or 0 for c in x["live_calls"]) for x in g]
            print(
                f"| {call} | {level} | {statistics.mean(sc):.2f} (n={len(sc)}) | {best}/{nj} | "
                f"{(f'{sum(corr)}/{len(corr)}') if corr else '—'} | {statistics.mean(toks):.0f} | "
                f"{statistics.mean(x['secs'] for x in g):.1f} |"
                if sc
                else f"| {call} | {level} | — | — | {(f'{sum(corr)}/{len(corr)}') if corr else '—'} | "
                f"{statistics.mean(toks):.0f} | {statistics.mean(x['secs'] for x in g):.1f} |"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        asyncio.run(judge_all(a.judges, a.parallel))
    report()
