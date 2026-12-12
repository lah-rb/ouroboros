"""`ouroboros.py llmvp ...`: a client of a running LLMVP server's GraphQL
API (model catalog, hotswap, peek at generations in flight)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from agent.paths import DEFAULT_LLMVP_ENDPOINT


def add_llmvp_parser(subparsers: Any) -> argparse.ArgumentParser:
    """The `llmvp` command and its sub-commands (handler specs as in
    ouroboros.build_parser)."""
    llmvp_parser = subparsers.add_parser(
        "llmvp", help="LLMVP server operations (model catalog, hotswap, peek)"
    )
    llmvp_parser.set_defaults(handler=None, help_parser=llmvp_parser)
    llmvp_sub = llmvp_parser.add_subparsers(dest="llmvp_command")

    models_p = llmvp_sub.add_parser("models", help="List swappable model configs")
    models_p.set_defaults(handler=f"{__name__}:cmd_llmvp_models")
    models_p.add_argument("--endpoint", default=DEFAULT_LLMVP_ENDPOINT)

    peek_p = llmvp_sub.add_parser(
        "peek", help="Show what generations in flight have produced so far"
    )
    peek_p.set_defaults(handler=f"{__name__}:cmd_llmvp_peek")
    peek_p.add_argument("--request-id", default=None, help="One request (or key)")
    peek_p.add_argument(
        "--tail", type=int, default=None, help="Only the last N characters"
    )
    peek_p.add_argument(
        "--recent", action="store_true", help="Also the last finished generations"
    )
    peek_p.add_argument(
        "--follow", action="store_true", help="Keep reading; print only new text"
    )
    peek_p.add_argument("--interval", type=float, default=2.0)
    peek_p.add_argument("--endpoint", default=DEFAULT_LLMVP_ENDPOINT)

    swap_p = llmvp_sub.add_parser(
        "swap", help="Hotswap the served model to a named config"
    )
    swap_p.set_defaults(handler=f"{__name__}:cmd_llmvp_swap")
    swap_p.add_argument("name", help="Config name (llmvp/configs/{name}.yaml)")
    swap_p.add_argument("--endpoint", default=DEFAULT_LLMVP_ENDPOINT)
    swap_p.add_argument(
        "--drain-s",
        type=float,
        default=60.0,
        help="Finish window for in-flight work before force-clear (default 60)",
    )
    return llmvp_parser


def _llmvp_graphql(endpoint: str, query: str, variables: dict | None = None) -> dict:
    """POST one GraphQL request to LLMVP; exits with the error on failure.

    No client timeout — a model swap legitimately holds the request open
    for minutes while weights load."""
    import httpx

    from agent.effects.inference import _join_errors, graphql_sync

    try:
        data = graphql_sync(endpoint, query, variables)
    except httpx.HTTPError as exc:
        print(f"Error: cannot reach LLMVP at {endpoint}: {exc}")
        sys.exit(1)
    if data.get("errors"):
        print(f"Error from LLMVP: {_join_errors(data['errors'])}")
        sys.exit(1)
    return data["data"]


#: LLMVP's peek query: generations in flight (and with ``recent`` the last few
#: finished), split into thinking and answer. ``$id`` names one request (or
#: key); ``$tail`` cuts each text to its last characters. Also read by the
#: tier runner's inspections (agent/tier/inspection.py).
PEEK_QUERY = (
    "query($id: String, $tail: Int, $recent: Boolean!) { "
    "peek(requestId: $id, tail: $tail, recent: $recent) { requestId key "
    "state elapsedSeconds now thinking answer thinkingChars answerChars "
    "rawChars } }"
)


def cmd_llmvp_peek(args: argparse.Namespace) -> None:
    """Show what generations in flight have produced so far (LLMVP's peek).

    One shot by default; ``--follow`` re-reads every ``--interval`` seconds
    and prints only what each row added since the last read."""
    import time as _time

    def read(tail):
        return _llmvp_graphql(
            args.endpoint,
            PEEK_QUERY,
            {"id": args.request_id, "tail": tail, "recent": bool(args.recent)},
        )["peek"]

    def header(row) -> str:
        return (
            f"── {row['key']}  {row['state']}  {row['elapsedSeconds']:.0f}s  "
            f"now={row['now']}  thinking {row['thinkingChars']:,} / answer "
            f"{row['answerChars']:,} chars"
        )

    if not args.follow:
        rows = read(args.tail)
        if not rows:
            print(
                "nothing in flight"
                + ("" if args.recent else " (--recent for finished)")
            )
        for row in rows:
            print(header(row))
            if row["thinking"]:
                print("[thinking]\n" + row["thinking"])
            if row["answer"]:
                print("[answer]\n" + row["answer"])
        return

    seen: dict = {}  # key -> (thinking chars, answer chars) already printed
    done: set = set()
    try:
        while True:
            rows = [r for r in read(None) if r["key"] not in done]
            present = {r["key"] for r in rows}
            for key in [k for k in seen if k not in present and k not in done]:
                print(f"\n── {key} ended")  # gone from flight, not asked by id
                done.add(key)
            for row in rows:
                t0, a0 = seen.get(row["key"], (None, None))
                if t0 is None:
                    print(header(row))
                    keep = args.tail or 0
                    t0 = max(0, row["thinkingChars"] - keep) if keep else 0
                    a0 = max(0, row["answerChars"] - keep) if keep else 0
                new_t, new_a = row["thinking"][t0:], row["answer"][a0:]
                if new_t:
                    print(new_t, end="", flush=True)
                if new_a:
                    if a0 == 0:
                        print("\n[answer]")
                    print(new_a, end="", flush=True)
                seen[row["key"]] = (row["thinkingChars"], row["answerChars"])
                if row["state"] != "generating":
                    print(f"\n── {row['key']} {row['state']}")
                    done.add(row["key"])
            if args.request_id and seen and all(k in done for k in seen):
                return
            _time.sleep(args.interval)
    except KeyboardInterrupt:
        print()


def cmd_llmvp_models(args: argparse.Namespace) -> None:
    """List the server's swappable model configs."""
    data = _llmvp_graphql(
        args.endpoint,
        "{ models { name family ggufSizeGb weightsPresent active provider error } }",
    )
    for m in data["models"]:
        marker = "→" if m["active"] else " "
        note = (
            "MISSING WEIGHTS"
            if not m["weightsPresent"] and not m["error"]
            else (m["error"] or "")
        )
        size = (
            f"{m['ggufSizeGb']:7.1f} GB"
            if m["provider"] == "local_llama"
            else f"{'remote':>10s}"
        )
        print(f"{marker} {m['name']:32s} {m['family']:9s} {size}  {note}")


def cmd_llmvp_swap(args: argparse.Namespace) -> None:
    """Hotswap the served model to a named config (waits for completion)."""
    print(f"Swapping LLMVP to {args.name!r} (drain {args.drain_s:.0f}s) …")
    data = _llmvp_graphql(
        args.endpoint,
        """
        mutation($name: String!, $drainS: Float!) {
          swapModel(name: $name, drainS: $drainS) {
            ok name previous noop rolledBack drainForced
            expiredSessions evictedStreams teardownMs loadMs totalMs error
          }
        }
        """,
        {"name": args.name, "drainS": args.drain_s},
    )
    r = data["swapModel"]
    if r["noop"]:
        print(f"Already serving {r['name']} — nothing to do.")
        return
    if r["ok"]:
        print(
            f"✅ {r['previous']} → {r['name']} in {r['totalMs'] / 1000:.1f}s "
            f"(teardown {r['teardownMs'] / 1000:.1f}s, load {r['loadMs'] / 1000:.1f}s)"
        )
        if r["drainForced"]:
            print(
                f"   drain forced: {r['expiredSessions']} sessions expired, "
                f"{r['evictedStreams']} streams evicted"
            )
    else:
        state = "rolled back to previous model" if r["rolledBack"] else "MODELLESS"
        print(f"❌ swap failed ({state}): {r['error']}")
        sys.exit(1)
