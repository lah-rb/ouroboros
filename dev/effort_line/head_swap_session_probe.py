#!/usr/bin/env python3
"""Live SESSION probe of gemma's session heads (dev/effort_line/QUESTIONS.md A6, HEAD_SWAP.md).

head_switch_probe.py asks whether a head can think under an open gate (one
request, raw). This asks what a SESSION does: the head is installed at turn 0
and replaced only by a mid-session splice. The gate is rendered per turn, and
an absent effort renders it at default_effort.

BEFORE (gemma12b_sessions.jsonl, 2026-12-04 morning): the session manager
spliced only when the turn carried an effort (`elif effort is not None`), and
on gate families the head swap stood down entirely
(backend._reasoning_gate_family). The probe flipped the stand-down per arm:
P ran with it on (production), A-D with it off — and with it off, a turn with
no effort ran on whatever head the last effort-carrying turn left, under a
gate set by the default (arms B and C: quiet, the 08-21 failure).

AFTER (gemma12b_sessions_after.jsonl, the operator-approved options (e) + (b)):
the stand-down is gone; (e) a turn without an effort splices to the default
point's head; (b) a gated family never installs a non-thinking head in a
session, so the gate closes the 0 turns on the thinking head. There is no
switch to flip any more: every arm runs the production code. The arms keep
their effort sequences (and letters), so each row compares with its BEFORE
row; `stand_down` records what the arm had then.

In process, like onboarding/slot_sweep.py: gemma-4-12b (the 3060 config, moved
to the box) as a resident batched config with the head swap on and
default_effort 100. Each arm is a fresh session.

    cd llmvp && CUDA_VISIBLE_DEVICES=0 uv run python -u ../dev/effort_line/head_swap_session_probe.py 2

Writes dev/effort_line/head_switch_probe/gemma12b_sessions_after.jsonl
(appends; the BEFORE file is never touched).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent / "llmvp"
os.chdir(LLMVP)
sys.path.insert(0, str(LLMVP))

OUT = HERE / "head_switch_probe" / "gemma12b_sessions_after.jsonl"
BEFORE = HERE / "head_switch_probe" / "gemma12b_sessions.jsonl"
GGUF = pathlib.Path.home() / "models/gemma-4-12b-it-qat/gemma-4-12b-it-qat-q4_0.gguf"

TASKS = [
    "A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its "
    "average speed for the whole journey? Answer with the number.",
    "A farmer has 17 sheep. All but 9 run away. Then he buys twice as many as "
    "remain. How many sheep does he have now?",
    "How many positive integers less than 100 are divisible by 3 or by 5, but "
    "not by both?",
    "If 3 painters paint 3 walls in 3 hours, how many painters are needed to "
    "paint 12 walls in 6 hours?",
]

# (arm, stand-down in the BEFORE run, [effort per turn], pre-registered
# expectation AFTER the change)
ARMS = [
    (
        "P",
        True,
        [0, None, 100],
        "t0 quiet (gate closed on <|think|>), t1 and t2 think; no swaps",
    ),
    ("A", False, [0, 100], "t0 quiet ((b): no off head), t1 thinks; no swaps"),
    (
        "B",
        False,
        [0, None],
        "t0 quiet, t1 (no effort) THINKS: the head never left <|think|> (was QUIET)",
    ),
    (
        "C",
        False,
        [100, 0, None],
        "t0 thinks, t1 quiet, t2 (no effort) THINKS (was QUIET)",
    ),
    ("D", False, [100, None, 100], "all think"),
]


def classify(raw: str) -> tuple[bool, int]:
    o, c = "<|channel>thought", "<channel|>"
    if o not in raw:
        return False, 0
    body = raw.split(o, 1)[1]
    body = body.split(c, 1)[0] if c in body else body
    return len(body.strip()) > 0, len(body.strip())


async def main(repeats: int) -> None:
    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    log = logging.getLogger("probe")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    import tempfile

    import yaml

    # Edit the YAML BEFORE the cache strategy expands (expansion writes the
    # windowed profile's model keys), then resolve the edited copy.
    src = pathlib.Path(resolve_config_path("gemma-4-12b-3060")).resolve()
    doc = yaml.safe_load(src.read_text())
    doc["cache_strategy"] = "batched"
    m = doc["model"]
    for k in ("ctx_checkpoints", "probe_verified_n_ctx", "kv_preflight_gb"):
        m.pop(k, None)
    m.update(
        path=str(GGUF), n_ctx=16384, reasoning_head_swap=True, default_effort=100,
        thinking="per_request", flow_kv_cache=False, seed=1234, swa_full=True,
    )  # fmt: skip
    doc["logging"] = {"enabled": False}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump(doc, fh)
        tmp = pathlib.Path(fh.name)
    raw, _b, _o = _resolve_raw_config(tmp, log)
    tmp.unlink()
    set_config(Config(**raw))

    from core.inference import _get_backend
    from core.session_manager import SessionManager
    from inference.backends.factory import this_process_is_a_gate

    this_process_is_a_gate()
    backend = await _get_backend()
    mgr = SessionManager(backend)
    # The stand-down is gone: there must be nothing left to flip.
    assert not hasattr(backend, "_reasoning_gate_family"), "stand-down still present"
    log.info(
        "head_swap=%s gated=%s decode_mode=%s default_line=%r pins=%r quiet=%r",
        backend._reasoning_head_swap, backend._reasoning_gated, backend._decode_mode,
        backend._reasoning_default_line, backend._reasoning_pins,
        backend._reasoning_quiet_lines,
    )  # fmt: skip
    OUT.parent.mkdir(exist_ok=True)
    assert OUT != BEFORE
    for rep in range(repeats):
        for arm, stand_down_before, efforts, expect in ARMS:
            info = await mgr.start_session(ttl_seconds=600)
            sid = info.session_id
            seat = mgr._sessions[sid].instance
            for turn, effort in enumerate(efforts):
                task = TASKS[(turn + rep) % len(TASKS)]
                # installs + splices (2026-12-15: two counters, health's
                # reasoning_head_installs / reasoning_head_splices)
                swaps0 = backend._h_reasoning_installs + backend._h_reasoning_splices
                t0 = time.time()
                parts = []
                async for chunk in mgr.session_turn(
                    sid, task, max_tokens=3072, temperature=1.0, effort=effort
                ):
                    parts.append(chunk)
                out = "".join(parts)
                thought, chars = classify(out)
                cur = getattr(seat, "_reasoning_current", None)
                row = dict(
                    rep=rep, arm=arm, code="after (e)+(b), stand-down removed",
                    stand_down=None, stand_down_before=stand_down_before,
                    turn=turn, effort=effort,
                    thought=thought, thought_chars=chars, out_chars=len(out),
                    swaps=backend._h_reasoning_installs + backend._h_reasoning_splices - swaps0,
                    head_line=backend._reasoning_default_line if cur is None else cur,
                    secs=round(time.time() - t0, 1), expect=expect, out_head=out[:300],
                )  # fmt: skip
                with OUT.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(
                    f"rep {rep} arm {arm} turn {turn} effort {effort!s:4s}: "
                    f"thought={thought!s:5s} chars={chars:5d} swaps={row['swaps']} "
                    f"head={row['head_line']!r} {row['secs']}s",
                    flush=True,
                )
            await mgr.end_session(sid)
    await backend.shutdown()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2))
