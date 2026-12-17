#!/usr/bin/env python3
"""Does a hybrid session's thinking level follow each turn's request? (2026-12-15)

The operator's A/B for Inkling on the rig: arm A is the main tree, where a session on the restricted (hybrid)
profile keeps its default-effort head for every turn and only the per-turn gate follows the request; arm B is the
inkling-head-swap worktree with `model.reasoning_head_swap: true`, where the session installs the level's head at
turn 0 and swaps it under the live body by the stale-body splice afterwards (llmvp/inference/batched_engine.py,
HEAD SWAP ON THE RESTRICTED PROFILE; dev/effort_line/HYBRID_CHECK.md §3, where the splice was measured on the Mac).

This script boots nothing. It talks to a RUNNING LLMVP server over GraphQL and runs sessions whose turns alternate
two efforts (default 10 and 100) on the three reasoning asks of stale_body_probe.py, each ask once per session so no
answer is already in the history: one session in each order (10,100,10 and 100,10,100), times --rounds. Per turn it
reports the effort asked, the point the gate was served at (effortPoint), the point whose head the seat held
(headEffortPoint, arm B's tree only; on the main tree "-": its head is the default point's by construction), the
reasoning tokens written, and what the swap did (health's reasoningHead* counters, arm B's tree only).

Reasoning tokens are counted the same way on both trees, so the arms compare: the turn's thinking as the server's
FSM split it (the `thinking` query, keyed by the session id a session turn publishes) counted by the model's own
tokenizer (`tokenCount`). Arm B's server also reports it itself (reasoningTokens, filled on session completions in
that tree); both are recorded, and should agree.

What to read: with the key, a turn at 100 should reason at the 100 head's length and a turn at 10 at the 10 head's,
whatever the turn before it asked (the head follows; in the HYBRID_CHECK table, e.g. ask 1: 162 tokens at 10 against
647 at 100 on a 407-token body); without it, both run on the 75 head and differ only by the gate (both open: the same
head and gate, so about the same). The summary prints mean reasoning tokens by effort asked, per arm label.

Run from the repo root (the llmvp venv; nothing else is imported):
    llmvp/.venv/bin/python dev/effort_line/hybrid_swap_ab.py --arm B-key \\
        --out dev/effort_line/hybrid_swap_ab/inkling_B.jsonl
    llmvp/.venv/bin/python dev/effort_line/hybrid_swap_ab.py --arm A-main \\
        --out dev/effort_line/hybrid_swap_ab/inkling_A.jsonl
    llmvp/.venv/bin/python dev/effort_line/hybrid_swap_ab.py --summarize \\
        dev/effort_line/hybrid_swap_ab/inkling_A.jsonl dev/effort_line/hybrid_swap_ab/inkling_B.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

# The three reasoning asks of stale_body_probe.py (config mode), verbatim.
ASKS = [
    "The dome log has exposures at 21:14, 21:52, 22:31 and 23:09. If each exposure and its readout take 23 minutes, "
    "which gaps between exposures were longer than the readout alone explains, and by how much?",
    "Three filters are stored in bays 2, 5 and 7. The red filter is not in bay 2, the blue filter is in a higher bay "
    "than the green one, and bay 5 does not hold the green filter. Which filter is in which bay?",
    "A calibration lamp loses 4 percent of its brightness every 100 hours. After how many whole hours is it first "
    "below 80 percent of its original brightness?",
]

#: health's swap counters (llmvp/inference/backends/llama_cpp_backend.py REASONING_HEAD_HEALTH), camelCase
SWAP_FIELDS = (
    "reasoningHeadInstalls",
    "reasoningHeadSplices",
    "reasoningHeadKeptNotThinking",
    "reasoningHeadKeptUnequalLength",
    "reasoningHeadKeptNoPin",
    "reasoningHeadKeptCopyFailed",
)


class Server:
    def __init__(self, url: str, timeout: float) -> None:
        self.url = url
        self.timeout = timeout

    def gql(self, query: str, variables: dict | None = None) -> dict:
        body = json.dumps({"query": query, "variables": variables or {}}).encode()
        req = urllib.request.Request(
            self.url, body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.load(resp)
        if out.get("errors"):
            raise RuntimeError(json.dumps(out["errors"])[:600])
        return out["data"]

    def has_swap_telemetry(self) -> bool:
        """Whether this server's tree reports the swap (health's reasoningHead* counters and a session
        completion's headEffortPoint, added together in the inkling-head-swap tree). Asked by querying one
        field, not by introspection (a config may turn introspection off)."""
        try:
            self.gql("query { health { reasoningHeadSplices } }")
            return True
        except RuntimeError:
            return False


def health(srv: Server, swap: bool) -> dict:
    extra = " ".join(SWAP_FIELDS) if swap else ""
    return srv.gql(
        f"query {{ health {{ status sessionStrategy checkpointCaptures {extra} }} }}"
    )["health"]


def count_tokens(srv: Server, text: str) -> int:
    if not text:
        return 0
    got = srv.gql(
        "query($t: [String!]!){ tokenCount(texts: $t){ counts error } }", {"t": [text]}
    )["tokenCount"]
    if got.get("error"):
        raise RuntimeError(f"tokenCount: {got['error']}")
    return int(got["counts"][0])


def run_session(
    srv: Server, args, order: list, sess_no: int, schema: dict, out
) -> list:
    sid = srv.gql(
        "mutation($c: SessionConfig){ startSession(config: $c){ sessionId } }",
        {"c": {"ttlSeconds": args.ttl}},
    )["startSession"]["sessionId"]
    resp_fields = "text generatedTokens endReason truncated temperature requestedEffort effortPoint"
    if schema["head"]:
        resp_fields += " headEffortPoint reasoningTokens"
    rows = []
    try:
        for turn, (effort, ask_no) in enumerate(zip(order, range(len(ASKS)))):
            before = health(srv, schema["swap"])
            req = {
                "sessionId": sid,
                "prompt": ASKS[ask_no],
                "maxTokens": args.max_tokens,
                "effort": effort,
            }
            if args.temperature is not None:
                req["temperature"] = args.temperature
            t0 = time.time()
            r = srv.gql(
                f"query($r: SessionTurnRequest!){{ sessionCompletion(request: $r){{ {resp_fields} }} }}",
                {"r": req},
            )["sessionCompletion"]
            secs = time.time() - t0
            after = health(srv, schema["swap"])
            thought = srv.gql(
                "query($i: String){ thinking(requestId: $i){ content complete } }",
                {"i": sid},
            )["thinking"]
            row = {
                "arm": args.arm,
                "round": args.round_no,
                "session": sess_no,
                "order": order,
                "turn": turn,
                "ask": ask_no,
                "effort": effort,
                "effort_point": r.get("effortPoint"),
                "head_effort_point": r.get("headEffortPoint"),
                "reasoning_tokens": count_tokens(srv, thought.get("content") or ""),
                "reasoning_tokens_server": r.get("reasoningTokens"),
                "generated_tokens": r.get("generatedTokens"),
                "end_reason": r.get("endReason"),
                "truncated": r.get("truncated"),
                "temperature": r.get("temperature"),
                "swap": {
                    k: after[k] - before[k]
                    for k in SWAP_FIELDS
                    if k in after and after[k] != before[k]
                },
                "seconds": round(secs, 1),
                "answer_tail": (r.get("text") or "").replace("\n", " ")[-160:],
            }
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            head = (
                row["head_effort_point"]
                if row["head_effort_point"] is not None
                else "-"
            )
            print(
                f"{args.arm:8} r{args.round_no} s{sess_no} t{turn} ask{ask_no} effort {effort:>3} -> gate "
                f"{row['effort_point']!s:>3} head {head!s:>3} | reasoning {row['reasoning_tokens']:>5} "
                f"(server {row['reasoning_tokens_server']!s:>5}) of {row['generated_tokens']!s:>5} "
                f"{row['end_reason'] or '':10} {row['seconds']:6.1f}s swap {row['swap'] or '-'}"
            )
            sys.stdout.flush()
    finally:
        try:
            srv.gql("mutation($s: String!){ endSession(sessionId: $s) }", {"s": sid})
        except Exception as exc:  # noqa: BLE001 — the session's TTL ends it anyway
            print(f"  (endSession failed: {exc})")
    return rows


def summarize(rows: list) -> None:
    print(
        "\n--- mean reasoning tokens by effort asked (turn 0 = an install, later turns = a mid-session swap) ---"
    )
    arms = sorted({r["arm"] for r in rows})
    efforts = sorted({r["effort"] for r in rows})
    for arm in arms:
        for where, keep in (
            ("turn 0", lambda r: r["turn"] == 0),
            ("later", lambda r: r["turn"] > 0),
        ):
            parts = []
            for e in efforts:
                vals = [
                    r["reasoning_tokens"]
                    for r in rows
                    if r["arm"] == arm and r["effort"] == e and keep(r)
                ]
                if vals:
                    parts.append(
                        f"effort {e}: {statistics.mean(vals):7.1f} (n {len(vals)}, {sorted(vals)})"
                    )
            print(f"{arm:10} {where:7} " + " | ".join(parts))
        heads = [
            r for r in rows if r["arm"] == arm and r["head_effort_point"] is not None
        ]
        if heads:
            follow = sum(r["head_effort_point"] == r["effort_point"] for r in heads)
            print(f"{arm:10} head follows the gate in {follow} of {len(heads)} turns")
        capped = sum(bool(r["truncated"]) for r in rows if r["arm"] == arm)
        if capped:
            print(
                f"{arm:10} {capped} turn(s) hit the token cap (their reasoning count is a floor)"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://localhost:8008/graphql")
    ap.add_argument(
        "--arm",
        default="?",
        help="a label for the rows: which tree / config served them",
    )
    ap.add_argument(
        "--efforts", default="10,100", help="the two efforts the turns alternate"
    )
    ap.add_argument(
        "--rounds", type=int, default=1, help="repeat both orders this many times"
    )
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 = greedy, comparable run to run (the probe's choice); omit with --server-temperature",
    )
    ap.add_argument(
        "--server-temperature",
        action="store_true",
        help="send no temperature: the config's own",
    )
    ap.add_argument("--ttl", type=int, default=3600)
    ap.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="seconds one GraphQL call may take",
    )
    ap.add_argument("--out", help="JSONL rows (appended)")
    ap.add_argument(
        "--summarize",
        nargs="+",
        metavar="JSONL",
        help="print the summary of existing rows and exit",
    )
    args = ap.parse_args()

    if args.summarize:
        rows = [
            json.loads(line)
            for p in args.summarize
            for line in Path(p).read_text().splitlines()
            if line
        ]
        summarize(rows)
        return 0
    if not args.out:
        ap.error("--out is required to run")
    if args.server_temperature:
        args.temperature = None
    a, b = (int(x) for x in args.efforts.split(","))
    srv = Server(args.url, args.timeout)
    telemetry = srv.has_swap_telemetry()
    schema = {"head": telemetry, "swap": telemetry}
    h = health(srv, schema["swap"])
    print(
        f"server {args.url}: status {h['status']}, session strategy {h['sessionStrategy']}; "
        f"headEffortPoint {'reported' if schema['head'] else 'NOT in this tree (its head is the default point)'}; "
        f"swap counters {'reported' if schema['swap'] else 'not in this tree'}"
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows: list = []
    with open(args.out, "a") as out:
        n = 0
        for rnd in range(args.rounds):
            args.round_no = rnd
            for order in ([a, b, a], [b, a, b]):
                rows += run_session(srv, args, order, n, schema, out)
                n += 1
    summarize(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
