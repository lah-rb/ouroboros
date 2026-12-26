#!/usr/bin/env python3
"""Batched vision on M-RoPE and hybrid models, measured in process (2026-12-21).

LLMVP's real LlamaCppBackend loads one config (resolved as LLMVP resolves it at
boot, with --set overrides applied after) and runs, in order:

  batched     THE V3 GATE (operator, 2026-12-21): the image request ALONE on an
              idle engine, twice (it must repeat; the layout floor below is
              measured against it); then, for each arm -- beside a text stream
              (beside_text), and beside a second image request (beside_image)
              when the seats and vision_batched_max_streams allow two -- the
              arm's own REFERENCE: the request alone with the neighbour staged
              on another seat, its prompt's cells (and its image's) HELD idle,
              twice (it must repeat); then the ARM: the same staging, the
              request's prompt installed while the neighbour still holds, and
              the neighbour decoding beside the request's answer. The cache
              trace of each run (CacheTrace) must show the request's prompt
              laid out as the held reference laid it (the same seats, the same
              cache operations in the same order, up to its first answer row),
              and the neighbour must have decoded beside the answer. Then each
              arm is held to an IMAGE-FREE CONTROL at the same layout (operator,
              2026-12-21: "Go ahead and move to image-free controls"): the held
              reference forced to its own tokens (its logits at every
              position), the arm forced to them beside its decoding neighbour,
              and the same pair with no image anywhere -- the request with its
              image's cells read as text (its text before and after the image
              kept), forced to the same tokens, beside the same text neighbour
              (beside_text) or a text neighbour of the image neighbour's shape
              (beside_image); the forced arm's neighbour and the control's are
              both forced to the tokens the held run's neighbour decoded, alone,
              once the request had answered (neighbour_source: a fault in the
              arm moves its neighbour's tokens). The image may move the
              request's logits no further than co-batching moves the
              control's at p50, p90 and p99, nor flip a token clearer than the
              control's flips allow (onboarding/margin_rule.against_control,
              the neighbour scenario's tolerances); the maximum, one position's,
              is reported (V3_JUDGED). Until then the arm was held to a fixed near-tie margin
              (NEAR_TIE_EPS), which co-batching with no image anywhere broke on
              gemma on the 3060: CUDA's kernels are not batch-size invariant.
              The free arm's answer against the held one is reported. The idle
              answer against the held one (the layout floor) is REPORTED and
              never fails the gate: on 2026-12-21 the request alone gave
              another answer once another seat held idle cells (150 on gemma,
              8 to 1,500 on paddle: results_20261221/v3_merged/RESULTS.md), so
              the cells' places alone can move a near tie. The record names any
              run that differed and where (first_difference). Also: the batched
              stats (served, failed) and every log line that names a failure, a
              seq conflict or a scrub
  neighbour   stream A (a text completion, or with --neighbour vision a batched
              vision request on --image) held to IMAGE-FREE CONTROLS (operator,
              2026-12-21: the margin rule's fixed eps failed gemma on
              co-batching a text neighbour causes too): an image request on
              --other-image staged on the lower seat and held, A alone beside
              it twice (A's reference), then A forced to the reference's tokens
              beside the image request decoding and beside a control of the
              same shape decoding (ControlSpec: as many text cells, the same
              tail; both neighbours forced to the tokens the held run's image
              neighbour decoded, neighbour_source); and the install arm,
              gated again: A forced to its own tokens while an image installs
              on another seat, against a text read of as many cells landing at
              the same token of A's answer. Each pair is judged by
              onboarding/margin_rule.against_control (judge_neighbour). Then
              the 08-26 probe's P0-P1 arms, against A ALONE on an idle engine,
              REPORTED and never failed: A while another seat takes an image
              install (no generation on it) in the middle of A's decode, A
              beside a whole batched vision request, A beside a text completion
              (co-batching with no image anywhere), and A while another seat
              reads as many TEXT tokens as the image took cells (the install
              arm's control). --fault injects errors to check that the gates
              catch them (FAULTS; measurement only)
  session     one seat held across turns with the image in it, engine level (the
              vision API has no sessions): the image and the first question
              installed as a vision request installs them, turn 1 with a turn
              checkpoint at the image's end (checkpoint_at 0 of the stream that
              follows the image), the seat rolled back to it, turn 1 again (must
              be byte-identical), turn 2 appended after turn 1's answer with its
              own checkpoint one token into its prompt (as a session's lies
              inside its prompt), rolled back, turn 2 again (byte-identical). On a
              restricted profile without spares (a family that keeps earlier
              reasoning) the checkpoints are refused by the engine; --force-spares
              plans them for the probe (measurement only)

Until 2026-12-21 a `private` scenario sent the same request with batched vision
switched off and compared the private path's answer byte for byte; that path went
that day, and the records of results_20261221/ keep those comparisons. The
reference was then the request answered alone on an idle engine, and every arm
was compared with it; the same day the arms of two configs parted from it at a
near tie because of where the request's cells landed, not because of the
neighbour's decoding (results_20261221/v3_merged/RESULTS.md), and the operator
approved the held reference above. The arms need two seats: --set
resources.max_concurrent_requests=2 on a one-seat config.

Temperature 0 at every step: the config's temperature floors are set to 0 here
(--set generation.temperature_floor=0 and session_temp_floor=0 are applied
unless given). Effort 0 for every request (no thinking).

    cd llmvp && PYTHONPATH=$PWD .venv/bin/python ../dev/batched_vision_mrope/probe.py \\
        --config qwen3.5-9b-3060-vl --set resources.max_concurrent_requests=2 \\
        --question "List the mineral column headers in this table." --out probe.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

LLMVP = Path.cwd()
#: What the probe can run (--only), in order.
SCENARIOS = ("batched", "neighbour", "session")
DEFAULT_IMAGE = LLMVP / "onboarding" / "assets" / "ptal_probe.png"
NEIGHBOUR_TEXT = (
    "In about 300 words, explain how the sieve of Eratosthenes works and why it "
    "terminates, listing the first twenty prime numbers along the way."
)
NEIGHBOUR_CONTROL = (
    "Name three minerals that contain iron and give one property of each."
)
#: The V3 gate's image neighbour asks for a long answer, so it is still decoding
#: when the request under test ends.
BESIDE_QUESTION = "Transcribe every cell of this table, row by row."
#: The persona a text completion's seat takes (acquire_instance with none).
TEXT_PERSONA = "default"
WATCH = (
    "not served",
    "stale KV",
    "fallback",
    "🧯",
    "scrubbed",
    "refused",
    "did not restore",
    "Traceback",
)


class Watch(logging.Handler):
    """Every log line that names a fallback, a seq conflict, a scrub or a
    refusal, kept for the record."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return
        if any(w in msg for w in WATCH):
            self.lines.append(f"{record.levelname} {record.name}: {msg[:400]}")


def build_config(a):
    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config
    import yaml

    raw, _base, _over = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(), logging.getLogger("probe")
    )
    sets = list(a.set or [])
    keys = {s.partition("=")[0] for s in sets}
    # (model.vision_batched=true was forced here too until 2026-12-21, when the
    # projector became the one switch and the key went)
    for key in ("generation.temperature_floor", "generation.session_temp_floor"):
        if key not in keys:
            sets.append(f"{key}=0")
    for item in sets:
        key, _, value = item.partition("=")
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    raw["model"]["seed"] = 12345
    raw["logging"] = {"enabled": False}
    config = Config(**raw)
    set_config(config)
    return config, sets


def gaps(inst) -> list:
    """The seat's media gaps as [last, end, debt] rows (none on code before
    2026-12-21, which kept no such record)."""
    return [[g.last, g.end, g.debt] for g in getattr(inst, "media_gaps", ())]


async def kv_end_of(engine, seq: int) -> int:
    """Where ``seq``'s KV ends, read on the decode thread between steps (a
    stream's last step may still be cutting its rejected draft rows when its
    consumer is answered)."""
    ctx = engine._llama._ctx
    return int(
        await asyncio.wrap_future(engine.control(lambda: ctx.memory_seq_pos_max(seq)))
    )


def messages(image: bytes, question: str) -> list:
    uri = "data:image/png;base64," + base64.b64encode(image).decode()
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": question},
            ],
        }
    ]


def engine_counters(backend) -> dict:
    eng = (backend.get_health_status() or {}).get("batched_engine") or {}
    keys = (
        "seq_conflicts",
        "hybrid_scrubs",
        "hybrid_refusals",
        "kv_pressure_events",
        "decode_failures",
        "checkpoint_captures",
        "checkpoint_restores",
        "checkpoint_restore_failures",
        "checkpoint_drops",
        "draft_cut_refusals",
    )
    out = {k: eng.get(k) for k in keys}
    spec = eng.get("speculative") or {}
    if spec:
        out["speculative"] = {
            k: spec.get(k)
            for k in (
                "enabled",
                "drafted",
                "accepted",
                "verify_steps",
                "failures",
                "uncovered",
                "lost_seqs",
                "bridged_rows",
            )
        }
    return out


async def vision(backend, image, question, max_tokens) -> dict:
    """One vision request through run_vision_completion (batched vision, the
    only path since 2026-12-21)."""
    from core.inference import run_vision_completion

    t0 = time.monotonic()
    out = await run_vision_completion(
        messages(image, question), max_tokens=max_tokens, temperature=0.0, effort=0
    )
    return {
        "handler": out.handler,
        "text": out.text,
        "prompt_tokens": out.prompt_tokens,
        "generated_tokens": out.generated_tokens,
        "seconds": round(time.monotonic() - t0, 2),
    }


def decoding_tokens(engine) -> int:
    """The most tokens any DECODING stream on ``engine`` has generated (0: none
    is decoding)."""
    best = 0
    for s in list(engine._streams.values()):
        if s.phase.name == "DECODING":
            best = max(best, len(s.completion_tokens))
    return best


async def overlap(engine, neighbour, work, at_tokens: int, wait_s: float = 600):
    """Start ``neighbour()`` (a coroutine function: the stream that must be
    decoding), wait until a stream has decoded ``at_tokens`` (or the neighbour
    ended, or ``wait_s`` passed), run ``work()`` beside it, then wait for the
    neighbour. Returns (the neighbour's result, work's result, the overlap: the
    neighbour's tokens and whether it was still running when work started and
    when it ended)."""
    task = asyncio.create_task(neighbour())
    t0 = time.monotonic()
    while decoding_tokens(engine) < at_tokens and not task.done():
        if time.monotonic() - t0 > wait_s:
            break
        await asyncio.sleep(0.005)
    at_start = decoding_tokens(engine)
    live_at_start = not task.done()
    got = await work()
    at_end = decoding_tokens(engine)
    live_at_end = not task.done()
    theirs = await task
    return (
        theirs,
        got,
        {
            "neighbour_tokens_at_start": at_start,
            "neighbour_tokens_at_end": at_end,
            "neighbour_live_at_start": live_at_start,
            "neighbour_live_at_end": live_at_end,
        },
    )


# ── the V3 gate: the request alone at the arm's own layout is the reference ──
#
# Until 2026-12-21 every arm was compared with the request answered alone on an
# idle engine. That day two configs (paddle-ocr-vl-3060, gemma-4-12b-3060-vl)
# parted from it at a near tie in every arm, and the cause was WHERE the
# request's cells landed: the request alone, with idle text cells held on
# another seat (150 on gemma; 8 to 1,500 on paddle) and nothing decoding, gave
# the arms' alternative answers byte for byte; moving it to another seat with the same free cells changed nothing;
# no neighbour's content ever appeared; and on gemma plain text with no image
# moved the same way (results_20261221/v3_merged/RESULTS.md, its tools/diag.py).
# So each arm now has its own reference at its own layout: the neighbour staged
# on its seat and held while the request runs alone. The arm, the same staging
# with the neighbour decoding beside the request's answer, must equal it byte
# for byte, which still catches any interference or install fault; the idle
# answer against the held one (the layout floor) is reported, never failed.
# That evening, the layout matched, beside_image still parted at the same near
# ties on the 3060 (co-batched rows: CUDA's kernels are not batch-size
# invariant), and the operator approved the stream gate's near-tie rule for the
# arms. Later that night co-batching with no image anywhere flipped a token
# that won by 0.76 logits on gemma (the neighbour scenario), past the rule's
# fixed eps, and the operator moved every check to an image-free control at the
# same layout (judge_arm, onboarding/margin_rule.against_control).


def first_difference(reference: str, answer: str, context: int = 40) -> dict | None:
    """None when ``answer`` equals ``reference`` byte for byte (two str are
    equal exactly when their UTF-8 bytes are); else where they first part:
    the character and byte offset, each side's length, and ``context``
    characters of each from a little before that point."""
    if answer == reference:
        return None
    at = next(
        (i for i, (x, y) in enumerate(zip(reference, answer)) if x != y),
        min(len(reference), len(answer)),
    )
    lo = max(0, at - context // 4)
    return {
        "char": at,
        "byte": len(reference[:at].encode("utf-8")),
        "reference_chars": len(reference),
        "answer_chars": len(answer),
        "reference_from": reference[lo : at + context],
        "answer_from": answer[lo : at + context],
    }


@contextlib.contextmanager
def shadowed(obj: Any, name: str, value: Any):
    """``obj.<name>`` is ``value`` while open, then what it was: an attribute of
    the instance put back, a method of the class uncovered. Something that
    replaced ``value`` meanwhile is left in place (the drafter's detach drops
    its own decode hook and the shadows above it; putting a stale one back
    would re-attach it)."""
    own = vars(obj)
    had, before = name in own, own.get(name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if vars(obj).get(name) is value:
            if had:
                setattr(obj, name, before)
            else:
                delattr(obj, name)


def batch_runs(batch: Any) -> list:
    """A batch's rows in batch order as [sequence, first position, last
    position] runs: consecutive rows of one sequence at consecutive positions
    are one run. A row in several sequences names the list of them."""
    pos, n_seq, seqs = batch.rows()
    runs: list = []
    for i in range(len(pos)):
        k = int(n_seq[i])
        owner = int(seqs[i][0]) if k == 1 else [int(seqs[i][j]) for j in range(k)]
        p = int(pos[i])
        if runs and runs[-1][0] == owner and runs[-1][2] == p - 1:
            runs[-1][2] = p
        else:
            runs.append([owner, p, p])
    return runs


def _owners(owner: Any) -> list:
    return list(owner) if isinstance(owner, list) else [owner]


#: The context's cache operations a trace records besides decode: the entry's
#: name and the arguments it keeps, in the call's order.
CACHE_OPS = {
    "memory_seq_rm": ("rm", ("seq", "p0", "p1")),
    "memory_seq_cp": ("cp", ("src", "dst", "p0", "p1")),
    "memory_seq_add": ("add", ("seq", "p0", "p1", "delta")),
    "memory_seq_div": ("div", ("seq", "p0", "p1", "d")),
    "memory_seq_keep": ("keep", ("seq",)),
    "memory_clear": ("clear", ("data",)),
}


class CacheTrace:
    """Every operation on the engine's KV cache while open, in the order the
    decode thread ran it: each decode's rows (batch_runs) and return code, each
    removal, copy, shift and keep of a sequence's cells, and each image an
    atomic decode wrote (BatchedEngine.eval_image_on_slot: mtmd decodes it into
    the context itself, past the context's decode), each with the KV end
    (memory_seq_pos_max) of every sequence it touched, read right after it.

    Why a trace proves a layout: llama.cpp places a ubatch's cells by a
    deterministic search from the cache's state (llama_kv_cache::find_slot
    from the cache's head, which seq_rm moves back to the lowest cell it
    frees), and the cache's API names no cell. Two runs that find every seat
    alike (seats_at_start: each seat's KV end) and run the same operations one
    for one put every cell in the same place."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.ctx = engine._llama._ctx
        self.ops: list = []
        self._stack = contextlib.ExitStack()

    def _ends(self, seqs) -> dict:
        return {str(s): int(self.ctx.memory_seq_pos_max(s)) for s in seqs}

    def _begin(self, entry: dict) -> dict:
        """An operation, entered in the trace when it STARTS: whatever it sets
        off (a wrapper's own cache operation inside a decode, under --fault)
        comes after it, in causal order. Until 2026-12-21 an operation was
        entered when it returned, and a removal set off inside a decode came
        before that decode."""
        self.ops.append(entry)
        return entry

    def _end(self, entry: dict, seqs) -> None:
        entry["ends"] = self._ends(sorted(set(seqs)))

    def __enter__(self) -> "CacheTrace":
        ctx, engine = self.ctx, self.engine
        decode = ctx.decode

        def traced_decode(batch, _decode=decode):
            runs = batch_runs(batch)  # before the call: the batch is reused
            entry = self._begin({"op": "decode", "rows": runs})
            ret = _decode(batch)
            entry["ret"] = int(ret)
            self._end(entry, [s for r in runs for s in _owners(r[0])])
            return ret

        self._stack.enter_context(shadowed(ctx, "decode", traced_decode))
        for method, (op, names) in CACHE_OPS.items():

            def traced(*args, _orig=getattr(ctx, method), _op=op, _names=names):
                entry = self._begin(
                    {"op": _op, **{k: int(v) for k, v in zip(_names, args)}}
                )
                result = _orig(*args)
                self._end(
                    entry,
                    [entry[k] for k in ("seq", "dst") if entry.get(k, -1) >= 0],
                )
                return result

            self._stack.enter_context(shadowed(ctx, method, traced))
        image = engine.eval_image_on_slot

        def traced_image(slot, n_cells, decode, _image=image):
            entry = self._begin(
                {
                    "op": "image",
                    "seq": int(slot.seq),
                    "cells": int(n_cells),
                    "from": int(slot.n_tokens),
                }
            )
            try:
                return _image(slot, n_cells, decode)
            finally:
                entry["to"] = int(slot.n_tokens)
                self._end(entry, [int(slot.seq)])

        self._stack.enter_context(shadowed(engine, "eval_image_on_slot", traced_image))
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()


def prompt_span(ops: list, seq: int, prompt_end: int) -> int | None:
    """How many of ``ops`` came before the request's answer: the index of the
    first decode that writes a row of ``seq`` at or past ``prompt_end`` (the
    position of the request's first answer token: its prompt's positions,
    VisionOutcome.prompt_tokens); None when no decode does."""
    for i, op in enumerate(ops):
        if op["op"] == "decode" and any(
            seq in _owners(owner) and last >= prompt_end
            for owner, _first, last in op["rows"]
        ):
            return i
    return None


def layout_of(
    ops: list,
    *,
    neighbour_seq: int,
    request_seq: int,
    prompt_end: int,
    seats_at_start: dict,
) -> dict:
    """What a staged run's trace says about where the request's prompt went:
    the seats as the run found them, the two seats it used, and every cache
    operation up to the request's first answer row (prompt_ops); for reading,
    the KV end of each sequence and the cells each wrote by then."""
    span = prompt_span(ops, request_seq, prompt_end)
    prompt_ops = list(ops if span is None else ops[:span])
    ends: dict = {}
    written: dict = {}
    for op in prompt_ops:
        ends.update(op.get("ends") or {})
        if op["op"] == "decode":
            for owner, first, last in op["rows"]:
                for s in _owners(owner):
                    written[str(s)] = written.get(str(s), 0) + last - first + 1
        elif op["op"] == "image":
            written[str(op["seq"])] = written.get(str(op["seq"]), 0) + op["cells"]
    return {
        "neighbour_seq": neighbour_seq,
        "request_seq": request_seq,
        "prompt_end": prompt_end,
        "seats_at_start": dict(seats_at_start),
        "answer_seen": span is not None,
        "prompt_ops": prompt_ops,
        "ops_after_prompt": len(ops) - len(prompt_ops),
        "kv_ends_at_prompt_end": ends,
        "cells_written_by_prompt_end": written,
    }


def compare_layouts(reference: dict, other: dict) -> dict | None:
    """None when ``other`` laid the request's prompt out as ``reference`` did:
    both found the same seats, used the same two, saw the request's first
    answer row at the same position, and ran the same cache operations one for
    one up to it; else the first thing that differs, with a ``line`` that says
    it."""
    for key in ("seats_at_start", "neighbour_seq", "request_seq", "prompt_end"):
        if reference[key] != other[key]:
            return {
                "what": key,
                "reference": reference[key],
                "other": other[key],
                "line": f"{key} {reference[key]} against {other[key]}",
            }
    for name, layout in (("reference", reference), ("other", other)):
        if not layout.get("answer_seen"):
            return {
                "what": "answer_seen",
                "line": f"the {name} run wrote no answer row, so its prompt's "
                "end is unknown",
            }
    a, b = reference["prompt_ops"], other["prompt_ops"]
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {
                "what": "op",
                "op": i,
                "reference": x,
                "other": y,
                "line": f"cache operation {i} of the prompt differs",
            }
    if len(a) != len(b):
        return {
            "what": "op count",
            "reference": len(a),
            "other": len(b),
            "line": f"{len(a)} cache operations to the prompt's end against {len(b)}",
        }
    return None


def compare_subject_layouts(reference: dict, other: dict) -> dict | None:
    """compare_layouts for a run whose neighbour's staged cells differ in kind
    from the reference's (an image-free control: text where the reference has
    an image): None when both found the same seats, used the same two, saw the
    subject's first answer row at the same position, wrote as many cells on the
    neighbour's seat by then, and ran the same cache operations on the
    subject's sequence one for one. The neighbour is staged before the subject
    takes its seat, so with as many neighbour cells the subject's land where
    they did."""
    for key in ("seats_at_start", "neighbour_seq", "request_seq", "prompt_end"):
        if reference[key] != other[key]:
            return {
                "what": key,
                "reference": reference[key],
                "other": other[key],
                "line": f"{key} {reference[key]} against {other[key]}",
            }
    for name, layout in (("reference", reference), ("other", other)):
        if not layout.get("answer_seen"):
            return {
                "what": "answer_seen",
                "line": f"the {name} run wrote no answer row, so its prompt's "
                "end is unknown",
            }
    seq = str(reference["neighbour_seq"])
    cells = [
        layout["cells_written_by_prompt_end"].get(seq, 0)
        for layout in (reference, other)
    ]
    if cells[0] != cells[1]:
        return {
            "what": "neighbour cells",
            "reference": cells[0],
            "other": cells[1],
            "line": f"the neighbour wrote {cells[0]} cells against {cells[1]}",
        }

    def own(layout) -> list:
        subject = layout["request_seq"]
        return [
            op
            for op in layout["prompt_ops"]
            if (
                op["op"] == "decode"
                and any(subject in _owners(r[0]) for r in op["rows"])
            )
            or subject in (op.get("seq"), op.get("dst"))
        ]

    apart = compare_layouts(
        dict(reference, prompt_ops=own(reference)), dict(other, prompt_ops=own(other))
    )
    return None if apart is None else dict(apart, line="subject's " + apart["line"])


def cells_in_order(layout: dict) -> list:
    """The cells the prompt's operations wrote, in order, as [sequence, cells]
    runs (consecutive writes to one sequence are one run): decode rows and
    images alike, whatever their positions."""
    runs: list = []

    def add(seq: int, n: int) -> None:
        if runs and runs[-1][0] == seq:
            runs[-1][1] += n
        else:
            runs.append([seq, n])

    for op in layout["prompt_ops"]:
        if op["op"] == "decode":
            for owner, first, last in op["rows"]:
                for s in _owners(owner):
                    add(int(s), last - first + 1)
        elif op["op"] == "image":
            add(int(op["seq"]), int(op["cells"]))
    return runs


def compare_cell_layouts(reference: dict, other: dict) -> dict | None:
    """compare_layouts for V3's image-free control against its image arm's
    held reference: the control reads TEXT where the reference's subject (and
    its image neighbour) wrote an image, so neither their operations nor their
    positions match (an M-RoPE image's cells take fewer positions than text
    does). None when both found the same seats, used the same two, saw the
    subject's first answer row, and wrote as many cells to each sequence in the
    same order up to it (cells_in_order). From the same start, the cache places
    each write's cells by the same search (CacheTrace), so the same cells in the
    same order land in the same places, whatever they hold."""
    for key in ("seats_at_start", "neighbour_seq", "request_seq"):
        if reference[key] != other[key]:
            return {
                "what": key,
                "reference": reference[key],
                "other": other[key],
                "line": f"{key} {reference[key]} against {other[key]}",
            }
    for name, layout in (("reference", reference), ("other", other)):
        if not layout.get("answer_seen"):
            return {
                "what": "answer_seen",
                "line": f"the {name} run wrote no answer row, so its prompt's "
                "end is unknown",
            }
    a, b = cells_in_order(reference), cells_in_order(other)
    if a != b:
        return {
            "what": "cells",
            "reference": a,
            "other": b,
            "line": f"cells written {a} against {b}",
        }
    return None


#: The arms of the gate, in the order they run. beside_text is required;
#: beside_image runs only when the model can serve two vision streams at once.
GATE_ARMS = ("beside_text", "beside_image")
#: The runs of one arm, in order, and whether the neighbour decodes in it: the
#: request alone beside the neighbour's held cells, twice (the reference must
#: repeat), then beside the neighbour decoding (the free arm, reported). Each
#: records the tokens the engine's own sampler took (a passive tap: the run is
#: not disturbed).
ARM_RUNS = (("held", False), ("held_again", False), ("arm", True))
#: The handler of a request the batched engine served (VisionOutcome.handler).
BATCHED_HANDLER = "batched-engine"


def _served(failures: list, name: str, run: dict) -> bool:
    """Whether ``run`` was served by the batched engine; a failure line when not."""
    if run.get("handler") == BATCHED_HANDLER:
        return True
    failures.append(
        f"{name}: served by {run.get('handler')!r}, not {BATCHED_HANDLER!r}"
    )
    return False


#: What V3's arms are judged on against their controls (margin_rule
#: .against_control's statistics): the quantiles of the subject's forced
#: |dlogit| and its clear flips; the maximum, one position's, is reported. V3's
#: control differs from its arm in the subject too (text for its image), so one
#: position of the image request is not comparable with one of the text
#: request: on the 3060, 2026-12-21 (out_final2), gemma-4-12b-3060-vl's
#: unfaulted beside_image reached 6.37 at the maximum against 6.06 allowed, its
#: quantiles within, while leak and perturb were caught at p50 on both models
#: by 3-8x. The neighbour scenario's arms, whose control's subject is the
#: request itself, judge the maximum too.
V3_JUDGED = ("p50", "p90", "p99")


def _neighbour_matched(failures: list, name: str, runs: dict) -> None:
    """The forced arm's neighbour and the control's must each have decoded the
    tokens of the run neighbour_source chose (arm_forced's "neighbour_source":
    the held run's, or a clean run's arm's; their taps force them): else their
    rows beside the subject were not alike."""
    whose = runs["arm_forced"]["neighbour_source"]["from"]
    source = runs[whose]["neighbour"]["token_ids"]
    for run in ("arm_forced", "control_forced"):
        if (runs[run].get("neighbour") or {}).get("token_ids") != source:
            failures.append(
                f"{name}: in {run} the neighbour did not decode the {whose} run's "
                "neighbour's tokens"
            )


def judge_arm(name: str, runs: dict, *, eps: float, served: bool = True) -> tuple:
    """One V3 arm's verdict (judge_gate): (failure lines, the arm's verdict).
    ``runs``: arm_runs' dicts by ARM_RUNS and V3_CONTROL_RUNS name;
    ``served``: the image runs were vision requests, which the batched engine
    must have served (the control's subject is staged, not served).

    The held reference must not be empty and must repeat (its text and its
    tokens); every image run must have laid the subject's prompt out as the
    held reference did (compare_layouts), the control alone as many cells in
    the same order (compare_cell_layouts: text where the image was), and the
    control beside its decoding neighbour as the control alone did
    (compare_layouts); the neighbour must have decoded beside the subject in
    the free arm, the forced arm and the forced control, both forced ones on
    the held run's neighbour's tokens. Then the forced arm against its
    image-free control (judge_against_control: each forced to the held
    reference's tokens, each read against its own reference alone): the image
    may not move the subject's logits further than co-batching moves a request
    with no image (operator, 2026-12-21: "Go ahead and move to image-free
    controls"; until then a fixed NEAR_TIE_EPS, which gemma's co-batching
    alone broke on the 3060), judged at V3_JUDGED, the maximum reported. The
    free arm's answer against the held reference is reported ("free"), not
    judged."""
    failures: list = []
    held, held_again, arm = runs["held"], runs["held_again"], runs["arm"]
    image_runs = (*(run for run, _ in ARM_RUNS), "held_scored", "arm_forced")
    batched = (
        all([_served(failures, f"{name} {run}", runs[run]) for run in image_runs])
        if served
        else None
    )
    held_text = held.get("text") or ""
    if not held_text:
        failures.append(
            f"{name}: the held reference is empty, which anything would match"
        )
    held_repeat = first_difference(held_text, held_again.get("text") or "")
    if held_repeat is not None:
        failures.append(
            f"{name}: the held reference does not repeat, first apart at char "
            f"{held_repeat['char']}"
        )
    elif held["tokens"] != held_again["tokens"]:
        held_repeat = {"tokens": True}
        failures.append(f"{name}: the held reference does not repeat its tokens")
    layout_difference = None
    checks = [(run, "held", compare_layouts) for run in image_runs if run != "held"]
    checks += [
        ("control_held_scored", "held", compare_cell_layouts),
        ("control_forced", "control_held_scored", compare_layouts),
    ]
    for run, against, compare in checks:
        apart = compare(runs[against]["layout"], runs[run]["layout"])
        if apart is not None:
            layout_difference = layout_difference or {"run": run, **apart}
            whose = "the held reference" if against == "held" else against
            failures.append(
                f"{name}: {run} laid the subject's prompt out otherwise than "
                f"{whose} ({apart['line']})"
            )
    beside = {}
    for run in ("arm", "arm_forced", "control_forced"):
        beside[run] = (runs[run].get("overlap") or {}).get(
            "neighbour_decoding_beside", False
        )
        if not beside[run]:
            failures.append(
                f"{name}: in {run} the neighbour never decoded beside the answer"
            )
    _neighbour_matched(failures, name, runs)
    lines, record = judge_against_control(
        name,
        held,
        runs["held_scored"],
        runs["arm_forced"],
        runs["control_forced"],
        control_scored=runs["control_held_scored"],
        judged=V3_JUDGED,
        eps=eps,
    )
    failures += lines
    diff = first_difference(held_text, arm.get("text") or "")
    return failures, {
        "free": {
            "identical": arm["tokens"] == held["tokens"] and diff is None,
            "difference": diff,
        },
        **record,
        "batched": batched,
        "held_repeats": held_repeat is None,
        "layout_reproduced": layout_difference is None,
        "layout_difference": layout_difference,
        "beside": all(beside.values()),
        "beside_through": all(beside.values())
        and bool((arm.get("overlap") or {}).get("neighbour_live_at_end")),
        # where the neighbour's stream started, in the subject's answer tokens:
        # the control's starts by the same rule (run_beside)
        "joined": {
            run: (runs[run].get("overlap") or {}).get(
                "request_tokens_at_neighbour_start"
            )
            for run in ("arm_forced", "control_forced")
        },
        "control_shape": runs["control_forced"].get("control"),
        "neighbour_source": runs["arm_forced"]["neighbour_source"],
    }


def _tri(failures: list, inconclusive: dict) -> bool | None:
    """A verdict's "pass": False with a failure, else None (neither passed nor
    failed) with an inconclusive arm (neighbour_source), else True."""
    if failures:
        return False
    return None if inconclusive else True


def judge_gate(
    reference: dict, again: dict, arms: dict, skipped: dict, *, eps: float
) -> dict:
    """The V3 verdict. ``reference`` and ``again``: the request answered alone
    on an idle engine, twice (vision()'s dicts); ``arms``: each arm that ran,
    its runs (judge_arm), or {"inconclusive": why, "runs": so far}
    (neighbour_source); ``skipped``: each arm not run, and why.

    It passes when the idle reference was served batched, is not empty and
    repeats; beside_text ran; and every arm that ran passes judge_arm (the
    image moved the request's logits no further than co-batching moved its
    image-free control's). An INCONCLUSIVE arm neither passes nor fails: with
    no failure, "pass" is None and "inconclusive" names it. The idle answer
    against each held one, the layout floor, is reported and never fails.
    Returns {"pass": True, False or None, "failures": one line each,
    "inconclusive": per arm why, "arms": per judged arm its verdict,
    "skipped", "reference_repeats", "layout_floor": per arm, and the rule's
    "eps", "rel_tol", "max_rel_tol", "abs_tol" (onboarding/margin_rule) and
    the statistics "judged" (V3_JUDGED)}."""
    from onboarding.margin_rule import (
        CONTROL_ABS_TOL,
        CONTROL_MAX_REL_TOL,
        CONTROL_REL_TOL,
    )

    failures: list = []
    for which, run in (("reference", reference), ("reference again", again)):
        if "error" in run:
            failures.append(f"{which}: the request failed: {run['error']}")
    ref_text = reference.get("text") or ""
    _served(failures, "reference", reference)
    if not ref_text:
        failures.append("reference: an empty answer, which anything would match")
    repeat = first_difference(ref_text, again.get("text") or "")
    if repeat is not None:
        failures.append(
            f"reference: does not repeat alone, first apart at char {repeat['char']}"
        )
    verdicts: dict = {}
    inconclusive: dict = {}
    floor: dict = {}
    for name in GATE_ARMS:
        if name not in arms:
            why = skipped.get(name, "not run")
            if name == "beside_text":
                failures.append(f"beside_text: not run ({why})")
            continue
        runs = arms[name]
        if "error" in runs:
            failures.append(f"{name}: a run failed: {runs['error']}")
            continue
        if "inconclusive" in runs:
            inconclusive[name] = runs["inconclusive"]
            runs = runs["runs"]
        else:
            lines, verdicts[name] = judge_arm(name, runs, eps=eps)
            failures += lines
        apart = first_difference(ref_text, runs["held"].get("text") or "")
        floor[name] = {"identical": apart is None, "difference": apart}
    return {
        "pass": _tri(failures, inconclusive),
        "failures": failures,
        "inconclusive": inconclusive,
        "arms": verdicts,
        "skipped": dict(skipped),
        "reference_repeats": repeat is None,
        "layout_floor": floor,
        "eps": eps,
        "rel_tol": CONTROL_REL_TOL,
        "max_rel_tol": CONTROL_MAX_REL_TOL,
        "abs_tol": CONTROL_ABS_TOL,
        "judged": list(V3_JUDGED),
    }


def judge_against_control(
    name: str,
    reference: dict,
    scored: dict,
    image: dict,
    control: dict,
    *,
    eps: float,
    control_scored: dict | None = None,
    judged: tuple | None = None,
) -> tuple:
    """The control-matched judgement (onboarding/margin_rule.against_control):
    ``image`` and ``control``, each forced to ``reference``'s tokens and read at
    ``scored``'s top ids (the reference forced to its own tokens), against each
    other. ``control_scored``: the control's own reference, when its subject is
    not the image run's (V3's: the request with text for its image), forced to
    the same tokens; the control is read at its top ids and measured against
    it. ``judged``: the statistics judged (V3_JUDGED), every one
    (margin_rule.SPREAD) when None. Returns (failure lines, the record: both
    runs' forced figures and the comparison)."""
    from onboarding.margin_rule import (
        FLIP_BEYOND,
        MIN_POSITIONS,
        NOT_FORCED,
        SHORT,
        SPREAD,
        WIDER,
        against_control,
        forced_agreement,
    )

    own = scored if control_scored is None else control_scored
    figures = {
        run: forced_agreement(
            [{"tokens": reference["tokens"], "rows": against["rows"]}],
            [{"tokens": r["tokens"], "rows": r["rows"]}],
            eps=eps,
        )
        for run, r, against in (("image", image, scored), ("control", control, own))
    }
    cmp = against_control(
        figures["image"], figures["control"], eps=eps, judged=judged or SPREAD
    )
    failures: list = []
    if scored["tokens"] != reference["tokens"]:
        failures.append(f"{name}: the reference's scoring run did not take its tokens")
    if own["tokens"] != reference["tokens"]:
        failures.append(
            f"{name}: the control's scoring run did not take the reference's tokens"
        )
    if cmp["breach"] == NOT_FORCED:
        failures.append(f"{name}: a forced run did not take the reference's tokens")
    elif cmp["breach"] == SHORT:
        failures.append(f"{name}: fewer than {MIN_POSITIONS} positions to compare")
    elif cmp["breach"] == WIDER:
        over = ", ".join(
            f"{k} {v['subject']} > {v['bound']} (control {v['control']})"
            for k, v in cmp["spread"].items()
            if k in cmp["judged"] and v["subject"] > v["bound"]
        )
        failures.append(
            f"{name}: the image moved the subject's logits further than its "
            f"image-free control: {over}"
        )
    elif cmp["breach"] == FLIP_BEYOND:
        first = cmp["flips_beyond"][0]
        failures.append(
            f"{name}: the subject's top token left the reference's at "
            f"{len(cmp['flips_beyond'])} position(s) clearer than any the control "
            f"left ({cmp['flip_bound']}): first token {first['position']}, margin "
            f"{first['margin']}"
        )
    return failures, {**figures, "comparison": cmp}


def judge_neighbour_arm(name: str, runs: dict, *, eps: float, served: bool) -> tuple:
    """The neighbour scenario's staged arm (control_runs): A's held reference
    must not be empty and must repeat; every run must have laid A's prompt out
    as the held reference did (the control: compare_subject_layouts); the image
    neighbour and the control must have decoded beside A, both on the held
    run's image neighbour's tokens; then judge_against_control, every statistic
    judged (A is the subject of both). Returns (failure lines, the record)."""
    failures: list = []
    held, held_again = runs["held"], runs["held_again"]
    if served:
        for run, r in runs.items():
            _served(failures, f"{name} {run}", r)
    held_text = held.get("text") or ""
    if not held_text:
        failures.append(f"{name}: the held reference is empty")
    if (
        held_text != (held_again.get("text") or "")
        or held["tokens"] != held_again["tokens"]
    ):
        failures.append(f"{name}: the held reference does not repeat")
    for run, r in runs.items():
        if run == "held":
            continue
        compare = (
            compare_subject_layouts if run == "control_forced" else compare_layouts
        )
        apart = compare(held["layout"], r["layout"])
        if apart is not None:
            failures.append(
                f"{name}: {run} laid A's prompt out otherwise than the held "
                f"reference ({apart['line']})"
            )
    for run in ("arm", "arm_forced", "control_forced"):
        if not (runs[run].get("overlap") or {}).get("neighbour_decoding_beside"):
            failures.append(f"{name}: in {run} the neighbour never decoded beside A")
    _neighbour_matched(failures, name, runs)
    lines, record = judge_against_control(
        name,
        held,
        runs["held_scored"],
        runs["arm_forced"],
        runs["control_forced"],
        eps=eps,
    )
    return failures + lines, {
        **record,
        "neighbour_source": runs["arm_forced"]["neighbour_source"],
    }


def judge_install_arm(name: str, runs: dict, *, eps: float) -> tuple:
    """The install arm (install_runs): each forced run had A decoding when the
    work beside it began, and A beside the image install against A beside the
    text read (judge_against_control), both forced to A alone's tokens."""
    failures: list = []
    for run in ("install_forced", "install_control_forced"):
        if not runs[run]["overlap"].get("neighbour_live_at_start"):
            failures.append(f"{name}: in {run} A was not decoding when the work began")
    lines, record = judge_against_control(
        name,
        runs["idle"],
        runs["idle_scored"],
        runs["install_forced"],
        runs["install_control_forced"],
        eps=eps,
    )
    return failures + lines, record


async def text_completion(prompt: str, max_tokens: int):
    """A text stream for a neighbour (temperature 0, no thinking): its text, or
    the error an OCR model may give a text prompt."""
    from core.inference import run_completion

    try:
        r = await run_completion(
            prompt, max_tokens=max_tokens, temperature=0.0, effort=0
        )
    except Exception as exc:  # noqa: BLE001 -- an OCR model looping on text
        return {"error": f"{type(exc).__name__}: {exc}"}
    text = getattr(r, "text", None)
    return {"text": text if text is not None else r[0]}


def order_seats(backend) -> list:
    """Put the idle seats back in the pool in sequence order, so the next two
    acquires take the two lowest: the neighbour's seat and the request's are
    then the same in every run (the pool requeues a released seat at its back,
    so its order follows each run's releases). Every seat must be idle; the
    seats in order are returned."""
    queue = backend._pool_queue
    seats: list = []
    while True:
        try:
            seats.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break
    seats.sort(key=lambda s: int(s.seq))
    for seat in seats:
        queue.put_nowait(seat)
    if len(seats) != int(backend._pool_size):
        raise RuntimeError(
            f"{len(seats)} of {backend._pool_size} seats idle before a staged run: "
            "an earlier run kept one"
        )
    return seats


async def seat_ends(engine) -> dict:
    """Every seat's KV end (memory_seq_pos_max: -1 empty, else its head's last
    position), read on the decode thread."""
    ctx = engine._llama._ctx

    def read() -> dict:
        return {
            str(int(s.seq)): int(ctx.memory_seq_pos_max(s.seq)) for s in engine._seats
        }

    return await asyncio.wrap_future(engine.control(read))


@contextlib.contextmanager
def tapped(engine):
    """The engine's sampler tapped (onboarding/session_history_gate.Tap, the
    stream gate's): a run arms it on the subject's seat, and the next stream on
    that seat samples through it. Every other stream samples as the engine
    does. The engine's own sampler factory is put back after."""
    from onboarding.session_history_gate import Tap

    tap = Tap(engine)
    try:
        yield tap
    finally:
        if engine._sampler_factory == tap._factory:
            engine._sampler_factory = tap.inner


@contextlib.contextmanager
def seats_taken(backend):
    """The sequences of the seats acquire_instance hands out while open, in
    order."""
    taken: list = []
    acquire = backend.acquire_instance

    async def recorded(persona=None):
        inst = await acquire(persona=persona)
        taken.append(int(inst.seq))
        return inst

    with shadowed(backend, "acquire_instance", recorded):
        yield taken


@dataclass
class Neighbour:
    """A neighbour staged on its own seat: its prompt's cells (and an image
    neighbour's image) on the seat and held, nothing decoding. decode() starts
    its stream there, which prefills ``tail`` and decodes up to ``max_tokens``;
    release() strips the seat and returns it."""

    kind: str
    seat: Any
    persona: str
    tail: list
    options: Any
    max_tokens: int

    async def decode(self, backend) -> dict:
        try:
            text = await backend.generate_async(
                instance=self.seat,
                prompt_tokens=list(self.tail),
                max_tokens=self.max_tokens,
                temperature=0.0,
                options=self.options,
            )
        except Exception as exc:  # noqa: BLE001 -- an OCR model looping on text
            return {"error": f"{type(exc).__name__}: {exc}"}
        ids = list(getattr(self.seat, "_last_completion_tokens", None) or [])
        # the tokens it took: an image-free control is forced to them (ControlSpec)
        return {"text_head": text[:200], "tokens": len(ids), "token_ids": ids}

    async def release(self, backend) -> None:
        engine = backend._engine
        try:
            await asyncio.wrap_future(
                engine.control(lambda: engine.prepare_seat(self.seat, self.persona))
            )
        finally:
            backend._vision_installing.discard(id(self.seat))
            await backend.release_instance(self.seat)


@dataclass
class ControlSpec:
    """An image-free stream of an image request's shape: ``cells`` text cells
    staged on its seat over the seat's head (as many as the request's text
    before its image and its image took), then ``tail`` prefilled (the
    request's tokens after its image) and ``tokens`` decoded, forced, so its
    rows are the image request's, step for step; only what its staged cells
    hold differs. The first of the cells are ``prefix`` past the seat's head,
    read as they are, the rest filler text (NEIGHBOUR_CONTROL).

    Two uses. The control of an image NEIGHBOUR (neighbour_spec: the neighbour
    scenario's, V3's beside_image) is filler alone and decodes the tokens the
    image neighbour decoded in the held run: only its rows beside the subject
    matter. The control
    of V3's SUBJECT (subject_spec) keeps the request's own text before its
    image (``prefix``: the seat's head, then that text), so the one change from
    the image request is the image's cells, and decodes the held reference's
    tokens: its logits are read."""

    cells: int
    tail: list
    tokens: list
    prefix: tuple = ()

    def shape(self) -> dict:
        """What the record keeps of it: its counts."""
        return {
            "cells": self.cells,
            "prefix": len(self.prefix),
            "tail": len(self.tail),
            "tokens": len(self.tokens),
        }


class Inconclusive(Exception):
    """An arm that can be neither passed nor failed (neighbour_source): why,
    and its runs so far, which the record keeps."""

    def __init__(self, why: str, runs: dict) -> None:
        super().__init__(why)
        self.why = why
        self.runs = runs


def neighbour_source(runs: dict, faults: Faults) -> dict:
    """Where the tokens every forced neighbour of an arm decodes (the forced
    arm's and its control's) come from, given the arm's ARM_RUNS: {"from": the
    run, "tokens", "why"}.

    The HELD run's neighbour, which decodes alone once the subject has answered
    (staged_run's neighbour_after), when it gave any tokens: the arm's one run
    no fault touches whose neighbour is the arm's, staged alike. Not the forced
    arm's own neighbour's, as until 2026-12-21: a keyed fault fires in that run,
    and on the 3060 its neighbour decoded other tokens under it (perturb frees
    the subject's cells and the neighbour's next rows land in them: gemma's
    image neighbour 329 tokens against 346 unfaulted) or none (paddle's text
    neighbour looped, DegenerateGenerationError).

    When the held run's neighbour gave none and no fault is active, the free
    ARM's neighbour, which decoded beside the subject: a clean run's arm is
    unfaulted. On the 3060 (out_final3) paddle-ocr-vl-3060's text neighbour
    looped ALONE in every run ("cycle period 2 x 12, aborted after 40 generated
    tokens") and decoded 400 tokens beside the request.

    When it gave none and a fault is active, no run of the arm is a clean
    source: the arm is INCONCLUSIVE (raised, with its runs), neither passed nor
    failed. A clean run whose arm's neighbour gave none either fails loudly."""
    held = runs["held"].get("neighbour") or {}
    if held.get("token_ids"):
        return {"from": "held", "tokens": list(held["token_ids"]), "why": None}
    gave = f"the held run's neighbour gave no tokens ({held.get('error', 'none')})"
    if faults.name is not None:
        raise Inconclusive(
            f"{gave}, and with the fault {faults.name!r} active the arm's own "
            "neighbour is no clean source",
            runs,
        )
    arm = runs["arm"].get("neighbour") or {}
    if not arm.get("token_ids"):
        raise RuntimeError(
            f"{gave}, nor did the clean arm's ({arm.get('error', 'none')}): no "
            "tokens to force the forced runs' neighbours to"
        )
    return {
        "from": "arm",
        "tokens": list(arm["token_ids"]),
        "why": f"{gave}; no fault is active, so the arm, its neighbour decoding "
        "beside the subject, is unfaulted",
    }


def neighbour_spec(held: dict, tokens: list) -> ControlSpec:
    """The image-free control of the image neighbour of ``held`` (an arm's
    held run, its neighbour staged as in every run of the arm): as many cells
    as it staged, its tail, and ``tokens`` (neighbour_source's)."""
    lay = held["layout"]
    return ControlSpec(
        cells=int(lay["cells_written_by_prompt_end"].get(str(lay["neighbour_seq"]), 0)),
        tail=list(held["neighbour_tail"]),
        tokens=list(tokens),
    )


def subject_spec(run: dict, tokens: list) -> ControlSpec:
    """The image-free control of V3's subject, from one of its staged runs
    (its ``prompt_ids``: what its seat held at its first sample, and its
    ``layout``): ``prefix`` the seat's head and the text before the image, as
    they are; ``cells`` everything its prompt wrote before its stream, the
    image's cells included; ``tail`` the text after the image (its stream's
    prompt); ``tokens`` the held reference's. One image, whose rows are
    MEDIA_SENTINEL in the seat's tokens (BatchedEngine.eval_image_on_slot: one
    per position it took, which under M-RoPE is fewer than its cells; the
    cells come from the trace)."""
    from inference.batched_engine import BatchedEngine

    ids = list(run["prompt_ids"])
    rows = [i for i, t in enumerate(ids) if t == BatchedEngine.MEDIA_SENTINEL]
    if not rows:
        raise RuntimeError(
            "the subject's prompt holds no image row: nothing to replace"
        )
    first, last = rows[0], rows[-1]
    if rows != list(range(first, last + 1)):
        raise RuntimeError(
            "the subject's prompt holds text between image rows: one image is "
            "what its control replaces"
        )
    lay = run["layout"]
    written = int(lay["cells_written_by_prompt_end"].get(str(lay["request_seq"]), 0))
    tail = ids[last + 1 :]
    return ControlSpec(
        cells=written - len(tail),
        tail=tail,
        tokens=list(tokens),
        prefix=tuple(ids[:first]),
    )


async def stage_neighbour(
    backend, a, kind: str, other: bytes, control: ControlSpec | None = None
) -> Neighbour:
    """The arm's neighbour on the next seat, staged and held (the caller holds
    generation_guard). ``kind`` "text": the text path's prompt for
    NEIGHBOUR_TEXT at effort 0 (core.inference._prepare_text) on the text
    persona's head, read onto the seat but for its last token; "image": ``other``
    and a.beside_question installed as a batched vision request installs them
    (install_image), its tokens after the image held back; "control": an
    image-free stream shaped by ``control`` (ControlSpec) on the vision
    persona's head, its text read by the same control ops (its stream is forced
    by the caller's tap: staged_run). V3's control subject is staged here too
    (control_subject)."""
    from core.inference import _gen_options, _prepare_text, _vision_options
    from inference.vision_text import stop_strings

    engine = backend._engine
    persona = TEXT_PERSONA if kind == "text" else "vision"
    plan = None
    if kind == "text":
        plan = await _prepare_text(NEIGHBOUR_TEXT, a.beside_tokens, 0.0, 0)
    seat = await backend.acquire_instance(persona=persona)
    # The seat reaper leaves a seat that is installing alone; this one is held
    # with no stream for the length of the request beside it.
    backend._vision_installing.add(id(seat))
    neighbour = Neighbour(kind, seat, persona, [], None, a.beside_tokens)
    try:
        if kind == "control":
            await asyncio.wrap_future(
                engine.control(lambda: engine.prepare_seat(seat, persona))
            )
            head = list(seat.input_ids)
            prefix = list(control.prefix)
            if prefix and prefix[: len(head)] != head:
                raise RuntimeError(
                    f"the control's prompt does not start with the {persona!r} head "
                    f"its seat holds ({len(head)} tokens)"
                )
            prefix = prefix[len(head) :]
            fill = control.cells - len(prefix)
            if fill <= 0:
                raise RuntimeError(
                    f"a control of {control.cells} cells over {len(prefix)} of "
                    "prefix has no cells to stand for an image"
                )
            base = backend.tokenize(NEIGHBOUR_CONTROL + " ")
            text = prefix + (base * (fill // max(1, len(base)) + 1))[:fill]
            await asyncio.wrap_future(
                engine.control(lambda: engine.eval_tokens_on_slot(seat, text))
            )
            neighbour.tail = list(control.tail)
            neighbour.options = _vision_options(
                stop_strings(backend.config.model.family), nested_guard=True
            )
            neighbour.max_tokens = len(control.tokens)
            return neighbour
        if plan is None:
            neighbour.tail = await install_image(
                backend, seat, other, a.beside_question
            )
            neighbour.options = _vision_options(
                stop_strings(backend.config.model.family), nested_guard=True
            )
            return neighbour
        await asyncio.wrap_future(
            engine.control(lambda: engine.prepare_seat(seat, persona))
        )
        head = int(seat.static_len)
        if list(plan.prompt_tokens[:head]) != list(seat.input_ids[:head]):
            raise RuntimeError(
                f"the text neighbour's prompt does not start with the {persona!r} "
                f"head its seat holds ({head} tokens)"
            )
        body = list(plan.prompt_tokens[head:])
        if len(body) < 2:
            raise RuntimeError(
                f"the text neighbour's prompt has {len(body)} token(s) above the "
                "head: nothing to hold"
            )
        await asyncio.wrap_future(
            engine.control(lambda: engine.eval_tokens_on_slot(seat, body[:-1]))
        )
        neighbour.tail = body[-1:]
        neighbour.options = replace(
            _gen_options(plan.point, plan.renderer),
            static_in_prompt=False,
            nested_guard=True,
        )
        neighbour.max_tokens = plan.max_tokens
        return neighbour
    except BaseException:
        await neighbour.release(backend)
        raise


async def control_subject(backend, a, spec: ControlSpec) -> dict:
    """V3's image-free control subject, the image request with its image's
    cells read as text (subject_spec): staged on the next seat (stage_neighbour
    "control"), its stream prefilling the request's text after the image and
    decoding as many tokens as the held reference took, which the run's tap
    forces to them; the seat stripped and returned after."""
    subject = await stage_neighbour(backend, a, "control", b"", spec)
    try:
        got = await subject.decode(backend)
    finally:
        await subject.release(backend)
    if "error" in got:
        raise RuntimeError(f"the image-free control's stream failed: {got['error']}")
    return {"text_head": got["text_head"]}


def _streams_beside(engine, seat) -> tuple:
    """(the request's live stream, the neighbour's): the live streams off and
    on ``seat``."""
    mine = theirs = None
    for s in list(engine._streams.values()):
        if s.phase.name == "DONE":
            continue
        if s.slot is seat:
            theirs = s
        else:
            mine = s
    return mine, theirs


async def run_beside(engine, request, neighbour: Neighbour, start, poll_s=0.001):
    """Run ``request()`` while ``neighbour`` holds still until the request's
    prompt is in (its stream DECODING), then start ``start()``, the neighbour's
    stream, beside the request's answer. Returns (the request's result, the
    neighbour's or None if it never started, the overlap: the request's tokens
    when the neighbour started and when both were seen decoding, whether they
    were, and the neighbour's state when the request ended)."""
    task = asyncio.create_task(request())
    ov = {
        "request_tokens_at_neighbour_start": None,
        "request_tokens_when_beside": None,
        "neighbour_decoding_beside": False,
        "neighbour_live_at_end": False,
        "neighbour_tokens_at_end": None,
    }
    started = None
    while not task.done():
        mine, _theirs = _streams_beside(engine, neighbour.seat)
        if mine is not None and mine.phase.name == "DECODING":
            ov["request_tokens_at_neighbour_start"] = len(mine.completion_tokens)
            started = asyncio.create_task(start())
            break
        await asyncio.sleep(poll_s)
    while started is not None and not task.done():
        mine, theirs = _streams_beside(engine, neighbour.seat)
        if (
            theirs is not None
            and theirs.phase.name == "DECODING"
            and mine is not None
            and mine.phase.name == "DECODING"
        ):
            ov["neighbour_decoding_beside"] = True
            ov["request_tokens_when_beside"] = len(mine.completion_tokens)
            break
        await asyncio.sleep(poll_s)
    try:
        got = await task
    finally:
        theirs_result = None
        if started is not None:
            _mine, theirs = _streams_beside(engine, neighbour.seat)
            ov["neighbour_live_at_end"] = not started.done()
            ov["neighbour_tokens_at_end"] = (
                len(theirs.completion_tokens) if theirs is not None else None
            )
            theirs_result = await started
    return got, theirs_result, ov


# ── faults, injected to check that the gates catch real errors ─────────
#
# The operator, 2026-12-21: "Have it built and checked against the 3060 and
# report if it can catch real errors." MEASUREMENT ONLY: --fault wraps the
# engine at run time in this probe and touches no production code.

#: The faults --fault injects.
#:   leak            the neighbour's cells copied into the subject's sequence
#:                   (those below the subject's end): what a seat issued twice,
#:                   or a copy onto the wrong seat, does to it
#:   perturb         the last third of the subject's positions removed, all but
#:                   its last (its KV damaged after its prompt). Not the middle
#:                   third, as first written: on an M-RoPE model an image's
#:                   cells all sit at its first position, the positions after
#:                   it hold no cell, and on paddle-ocr-vl-3060 the middle third
#:                   fell there and removed nothing (the 3060, 2026-12-21)
#:   perturb-always  the same removal on EVERY stream, the references' and
#:                   the neighbours' included, once its prompt is in: a fault
#:                   in every request's own path rather than interference
#:   positions       every image installed three positions past where its
#:                   seat ends
#:   stale           every seat prepared for an image left holding eight cells
#:                   its record does not know: a seat no one cleared (the
#:                   2026-08-26 incident: "a seq holding 2,784 stale KV
#:                   positions while slot.n_tokens said 0")
#: leak and perturb are INTERFERENCE: they fire once, when work beside the
#: subject begins while it decodes, in the runs the caller arms (keyed): V3's
#: arms (any neighbour decoding beside the image request), the neighbour
#: scenario's image arm and its install arm, never an image-free control.
FAULTS = ("leak", "perturb", "perturb-always", "positions", "stale")
KEYED = ("leak", "perturb")
#: The cells a stale seat holds.
STALE_CELLS = 8
#: How far past its seat's end the positions fault puts an image.
POSITION_SHIFT = 3


class Faults:
    """--fault's injector (FAULTS). ``fired``: where each firing landed."""

    def __init__(self, name: str | None) -> None:
        if name is not None and name not in FAULTS:
            raise ValueError(f"no fault {name!r}: the faults are {FAULTS}")
        self.name = name
        self.fired: list = []

    @contextlib.contextmanager
    def everywhere(self, engine):
        """For the whole run: positions and stale, on every image install and
        every seat prepared for an image; perturb-always, on every stream once,
        after the first decode that finds it decoding (its prompt is in)."""
        if self.name == "perturb-always":
            ctx = engine._llama._ctx
            decode = ctx.decode
            done: list = []  # the streams themselves: an id() is reused once freed

            def perturbed(batch, _decode=decode):
                ret = _decode(batch)
                for st in list(engine._streams.values()):
                    if st.phase.name == "DECODING" and not any(st is d for d in done):
                        done.append(st)
                        self._fire(engine, int(st.slot.seq), None)
                return ret

            with shadowed(ctx, "decode", perturbed):
                yield
        elif self.name == "positions":
            image = engine.eval_image_on_slot

            def shifted(slot, n_cells, decode, _image=image):
                self.fired.append({"fault": "positions", "seq": int(slot.seq)})
                return _image(slot, n_cells, lambda pos: decode(pos + POSITION_SHIFT))

            with shadowed(engine, "eval_image_on_slot", shifted):
                yield
        elif self.name == "stale":
            prepare = engine.prepare_seat

            def dirty(slot, persona, head=None, _prepare=prepare):
                (
                    _prepare(slot, persona)
                    if head is None
                    else _prepare(slot, persona, head)
                )
                if persona == "vision":
                    # cells the seat's record does not know, as an uncleared seat
                    # holds them (engine._eval_tokens leaves the record alone)
                    engine._eval_tokens(
                        int(slot.seq), int(slot.n_tokens), [0] * STALE_CELLS, "fault"
                    )
                    self.fired.append({"fault": "stale", "seq": int(slot.seq)})

            with shadowed(engine, "prepare_seat", dirty):
                yield
        else:
            yield

    def _fire(self, engine, subject: int, neighbour: int | None) -> None:
        ctx = engine._llama._ctx
        end = int(ctx.memory_seq_pos_max(subject))
        if self.name == "leak":
            ctx.memory_seq_cp(neighbour, subject, 0, end)
            where = {"from": neighbour, "below": end}
        else:
            lo, hi = end - end // 3, end
            ctx.memory_seq_rm(subject, lo, hi)
            where = {"removed": [lo, hi]}
        self.fired.append({"fault": self.name, "subject": subject, **where})

    @contextlib.contextmanager
    def around(self, engine, subject, neighbour=None, *, armed: bool):
        """One run: ``subject`` (its seat) and ``neighbour`` (the seat beside it,
        or None). An armed keyed fault fires once, after the first decode that
        holds a row of the neighbour while the subject decodes, or after an
        image installs on another seat while it does."""
        if self.name not in KEYED or not armed:
            yield
            return
        ctx = engine._llama._ctx
        state = {"done": False}

        def decoding() -> bool:
            return any(
                s.slot is subject and s.phase.name == "DECODING"
                for s in list(engine._streams.values())
            )

        decode = ctx.decode

        def watched(batch, _decode=decode):
            rows = batch_runs(batch)
            ret = _decode(batch)
            if not state["done"] and neighbour is not None and decoding():
                if int(neighbour.seq) in {s for r in rows for s in _owners(r[0])}:
                    state["done"] = True
                    self._fire(engine, int(subject.seq), int(neighbour.seq))
            return ret

        image = engine.eval_image_on_slot

        def installed(slot, n_cells, decode_image, _image=image):
            out = _image(slot, n_cells, decode_image)
            if not state["done"] and slot is not subject and decoding():
                state["done"] = True
                self._fire(engine, int(subject.seq), int(slot.seq))
            return out

        with (
            shadowed(ctx, "decode", watched),
            shadowed(engine, "eval_image_on_slot", installed),
        ):
            yield


async def staged_run(
    backend,
    a,
    kind: str,
    request,
    *,
    decoding: bool,
    tap,
    forced: list | None = None,
    ref_ids: list | None = None,
    ntap=None,
    neighbour_tokens: list | None = None,
    neighbour_after: bool = False,
    control: ControlSpec | None = None,
    faults: Faults | None = None,
    armed: bool = False,
) -> dict:
    """One run of an arm: the seats put in order, the neighbour of ``kind``
    staged on the first and held, the subject (``request()``) on the second,
    beside the neighbour decoding when ``decoding`` (run_beside()), alone
    otherwise, the cache traced throughout (CacheTrace) and the neighbour
    released. One generation_guard covers the run, as one covers a vision
    request's install and generation: no refresh rebuilds the context under the
    held seat. ``tap`` (tapped()) is armed on the subject's seat: passive,
    recording the tokens the engine's own sampler takes, or, with ``forced``, a
    scoring run: the subject forced to those tokens, every position's logits
    kept (session_history_gate.compact_row), read at ``ref_ids`` (per position,
    another run's top ids) when given. A "control" neighbour is shaped by
    ``control`` (ControlSpec). With ``neighbour_tokens`` (a run whose neighbour
    decodes beside the subject) the neighbour's stream is forced through
    ``ntap``, a second tap on its seat, to those tokens (neighbour_source).
    With ``neighbour_after`` (a run whose subject answers alone) the neighbour
    decodes once the subject has answered, alone, its tokens the clean source
    the forced neighbours decode (neighbour_source). ``faults``
    (Faults.around) fires there when ``armed``. Returns the subject's answer
    (vision()'s dict, the text path's, or control_subject's) with its
    ``tokens``, its ``prompt_ids`` (what its seat held at its first sample;
    for_record drops them), its ``layout`` (layout_of; its prompt is
    everything the seat held at its first sample), the ``rows`` of a scoring
    run, the neighbour's ``tail``, the ``neighbour``'s result where it decoded,
    and in the arm the ``overlap``."""
    if neighbour_tokens is not None and not decoding:
        # a tap armed on a seat whose stream never starts would force the next
        # run's neighbour there
        raise ValueError("neighbour_tokens forces a neighbour that decodes")
    if neighbour_after and decoding:
        raise ValueError("neighbour_after is for a run whose subject answers alone")
    engine = backend._engine
    other = Path(a.other_image or a.image).read_bytes()
    order = order_seats(backend)
    start = await seat_ends(engine)
    rec = tap.arm(
        order[1],
        forced,
        passive=forced is None,
        compact=forced is not None,
        ref_ids=ref_ids,
    )
    if neighbour_tokens is not None:
        ntap.arm(order[0], neighbour_tokens, compact=True)
    faults = faults or Faults(None)
    out: dict = {}
    with seats_taken(backend) as taken, CacheTrace(engine) as trace:
        with faults.around(engine, order[1], order[0], armed=armed):
            async with backend.generation_guard():
                neighbour = await stage_neighbour(backend, a, kind, other, control)
                out["neighbour_tail"] = list(neighbour.tail)
                try:
                    if decoding:
                        got, theirs, ov = await run_beside(
                            engine,
                            request,
                            neighbour,
                            lambda: neighbour.decode(backend),
                        )
                        out.update(overlap=ov, neighbour=theirs)
                    else:
                        got = await request()
                        if neighbour_after:
                            out["neighbour"] = await neighbour.decode(backend)
                finally:
                    await neighbour.release(backend)
    seqs = [int(s.seq) for s in order[:2]]
    if taken != seqs:
        raise RuntimeError(
            f"the run took seats {taken}, not the two lowest {seqs}: the "
            "neighbour's and the subject's seats are not the arm's own"
        )
    if rec.prompt_ids is None:
        # Every row would count as the answer's: the layout would compare
        # nothing of the subject's prompt and pass.
        raise RuntimeError(
            f"the subject's stream never sampled on seat {seqs[1]}: its prompt's "
            "end is unknown"
        )
    out.update(got)
    out["tokens"] = list(rec.tokens)
    out["prompt_ids"] = list(rec.prompt_ids)
    if forced is not None:
        out["rows"] = rec.logits
    out["layout"] = layout_of(
        trace.ops,
        neighbour_seq=seqs[0],
        request_seq=seqs[1],
        prompt_end=len(rec.prompt_ids),
        seats_at_start=start,
    )
    return out


async def _image_runs(backend, a, kind: str, request, tap, ntap, faults) -> tuple:
    """The runs both staged judgements start with, by name: ARM_RUNS beside a
    neighbour of ``kind`` (in ``held``, the neighbour decodes alone once the
    subject has answered), then the held reference forced to its own tokens
    (held_scored: its logits at every position) and the arm forced to the same
    tokens beside the neighbour decoding, read at the reference's top ids
    (arm_forced), its neighbour forced to neighbour_source's tokens (where they
    came from in arm_forced's "neighbour_source"). Returns (the runs, the
    source); raises Inconclusive where there is none. A keyed fault is armed
    where the neighbour decodes beside the subject."""
    faults = faults or Faults(None)
    runs: dict = {}
    for run, decoding in ARM_RUNS:
        runs[run] = await staged_run(
            backend, a, kind, request, decoding=decoding, tap=tap, faults=faults,
            armed=decoding, neighbour_after=run == "held",
        )  # fmt: skip
    held = runs["held"]["tokens"]
    source = neighbour_source(runs, faults)
    runs["held_scored"] = await staged_run(
        backend, a, kind, request, decoding=False, tap=tap, forced=held,
        faults=faults,
    )  # fmt: skip
    runs["arm_forced"] = await staged_run(
        backend, a, kind, request, decoding=True, tap=tap, forced=held,
        ref_ids=[r["top_ids"] for r in runs["held_scored"]["rows"]],
        ntap=ntap, neighbour_tokens=source["tokens"], faults=faults, armed=True,
    )  # fmt: skip
    runs["arm_forced"]["neighbour_source"] = {
        "from": source["from"],
        "why": source["why"],
    }
    return runs, source


#: V3's runs beyond ARM_RUNS, in order (arm_runs): held_scored and arm_forced
#: (_image_runs), then the image-free control alone beside the control's
#: neighbour held, forced to the held reference's tokens (control_held_scored:
#: the control's own reference logits), and the same beside that neighbour
#: decoding (control_forced).
V3_CONTROL_RUNS = ("held_scored", "arm_forced", "control_held_scored", "control_forced")


async def arm_runs(backend, a, kind: str, request, tap, ntap, faults=None) -> dict:
    """A V3 arm's runs (staged_run) by name, the image request the subject:
    ARM_RUNS and V3_CONTROL_RUNS. Its image-free control (operator, 2026-12-21:
    "Go ahead and move to image-free controls") is the same staging with no
    image anywhere: the subject is the request with its image's cells read as
    text (control_subject, subject_spec), forced to the held reference's
    tokens; its neighbour is the arm's own text neighbour (beside_text) or the
    image neighbour's image-free control (beside_image: neighbour_spec), forced,
    as the forced arm's neighbour is, to neighbour_source's tokens (the held
    run's neighbour's), so their rows beside the subject are alike. A keyed
    fault is armed where the neighbour decodes beside the image request, never
    in the control. Raises Inconclusive where neighbour_source has no source."""
    runs, source = await _image_runs(backend, a, kind, request, tap, ntap, faults)
    held = runs["held"]["tokens"]
    if kind == "image":
        nkind, nspec = "control", neighbour_spec(runs["held"], source["tokens"])
    else:
        nkind, nspec = kind, None
    spec = subject_spec(runs["held_scored"], held)

    async def control():
        return await control_subject(backend, a, spec)

    runs["control_held_scored"] = await staged_run(
        backend, a, nkind, control, decoding=False, tap=tap, forced=held,
        control=nspec, faults=faults,
    )  # fmt: skip
    runs["control_forced"] = await staged_run(
        backend, a, nkind, control, decoding=True, tap=tap, forced=held,
        ref_ids=[r["top_ids"] for r in runs["control_held_scored"]["rows"]],
        ntap=ntap, neighbour_tokens=source["tokens"], control=nspec, faults=faults,
    )  # fmt: skip
    shapes = {"subject": spec.shape()}
    if nspec is not None:
        shapes["neighbour"] = nspec.shape()
    for run in ("control_held_scored", "control_forced"):
        runs[run]["control"] = shapes
    return runs


#: The neighbour scenario's runs beyond ARM_RUNS, in order: the held reference
#: forced to its own tokens, then A forced to them beside the image request
#: decoding, then beside its image-free control decoding (control_runs).
CONTROL_RUNS = ("held_scored", "arm_forced", "control_forced")


async def control_runs(backend, a, request, tap, ntap, faults=None) -> dict:
    """The neighbour scenario's staged runs: ARM_RUNS with an image neighbour,
    then CONTROL_RUNS. The control is shaped by the image neighbour of the held
    run (neighbour_spec: its staged cells, its tail) and decodes
    neighbour_source's tokens, as the forced arm's image neighbour does, so the
    two forced runs differ only in what the neighbour's staged cells hold. A
    keyed fault is armed where the image neighbour decodes, never in the
    control. Raises Inconclusive where neighbour_source has no source."""
    runs, source = await _image_runs(backend, a, "image", request, tap, ntap, faults)
    held = runs["held"]["tokens"]
    spec = neighbour_spec(runs["held"], source["tokens"])
    runs["control_forced"] = await staged_run(
        backend, a, "control", request, decoding=True, tap=tap, forced=held,
        ref_ids=[r["top_ids"] for r in runs["held_scored"]["rows"]],
        ntap=ntap, neighbour_tokens=spec.tokens, control=spec, faults=faults,
    )  # fmt: skip
    runs["control_forced"]["control"] = spec.shape()
    return runs


#: The install arm's runs, in order (install_runs).
INSTALL_RUNS = ("idle", "idle_scored", "install_forced", "install_control_forced")


async def install_runs(backend, a, subject, tap, faults=None) -> dict:
    """The neighbour scenario's install arm, gated again since 2026-12-21: A
    alone (its tokens: the reference) and alone forced to them (its logits);
    then A forced to them while an image installs on another seat once A has
    decoded --neighbour-at tokens (install_only), and the same while another
    seat reads as many TEXT cells as the image took (install_text_only), the
    image-free control, once A has decoded as many tokens as it had when the
    image's cells landed ("landed_at" in each run). A takes the lowest seat
    each time. A keyed fault is armed where the image installs."""
    engine = backend._engine
    other = Path(a.other_image or a.image).read_bytes()
    faults = faults or Faults(None)
    runs: dict = {}

    async def alone(name, forced=None, ref_ids=None):
        order = order_seats(backend)
        rec = tap.arm(
            order[0], forced, passive=forced is None, compact=forced is not None,
            ref_ids=ref_ids,
        )  # fmt: skip
        with faults.around(engine, order[0], armed=False):
            got = await subject()
        runs[name] = {**got, "tokens": list(rec.tokens)}
        if forced is not None:
            runs[name]["rows"] = rec.logits

    await alone("idle")
    idle = runs["idle"]["tokens"]
    await alone("idle_scored", forced=idle)
    tops = [r["top_ids"] for r in runs["idle_scored"]["rows"]]
    # A's tokens when the image's cells landed: the control's text read starts
    # there, so both disturb A at the same point of its answer (the image lands
    # after its encoding, a text read at once: started together, the read
    # landed some forty tokens earlier on paddle).
    landed: list = []
    image = engine.eval_image_on_slot

    def marked(slot, n_cells, decode, _image=image):
        out = _image(slot, n_cells, decode)
        landed.append(decoding_tokens(engine))
        return out

    cells, at = 0, a.neighbour_at
    for name, work in (("install_forced", "image"), ("install_control_forced", "text")):
        order = order_seats(backend)
        rec = tap.arm(order[0], idle, compact=True, ref_ids=tops)
        if work == "image":
            beside = lambda: install_only(backend, other, a.question)  # noqa: E731
        else:
            beside = lambda: install_text_only(backend, cells, [])  # noqa: E731
        with (
            shadowed(engine, "eval_image_on_slot", marked),
            faults.around(engine, order[0], armed=work == "image"),
        ):
            got, info, ov = await overlap(engine, subject, beside, at)
        if work == "image":
            cells = int(info["n_tokens"]) + int(info["cell_debt"])
            at = landed[-1] if landed else at
            landed_at = at
        else:
            landed_at = ov["neighbour_tokens_at_start"]
        runs[name] = {
            **got,
            "tokens": list(rec.tokens),
            "rows": rec.logits,
            "overlap": ov,
            "other": info,
            "landed_at": landed_at,
        }
    return runs


def for_record(runs: dict) -> dict:
    """``runs`` with each scoring run's rows (numpy arrays) as the record keeps
    them: per position [its top token, the top-two margin]; and without the
    subject's prompt ids (a control is built from them; the layout and the
    control's shape say what they were)."""
    for run in runs.values():
        run.pop("prompt_ids", None)
        rows = run.pop("rows", None)
        if rows is not None:
            run["margins"] = [
                [int(r["argmax"]), round(float(r["margin"]), 4)] for r in rows
            ]
    return runs


def _arm_record(runs: dict) -> dict:
    """An arm's runs as the record keeps them (for_record): a failed arm's
    error as it is, an inconclusive arm's runs so far beside why."""
    if "error" in runs:
        return runs
    if "inconclusive" in runs:
        return {"inconclusive": runs["inconclusive"], "runs": for_record(runs["runs"])}
    return for_record(runs)


def overall_verdict(record: dict) -> dict:
    """The run's verdict over the scenarios it judged (each one's "verdict"):
    "pass" False when any failed, else None when an arm was inconclusive
    (neither passed nor failed: neighbour_source), else True; "failures" and
    "inconclusive" by scenario."""
    failures: list = []
    inconclusive: dict = {}
    judged: list = []
    for name in SCENARIOS:
        verdict = (record.get(name) or {}).get("verdict")
        if verdict is None:
            continue
        judged.append(name)
        failures += [f"{name}: {line}" for line in verdict["failures"]]
        for arm, why in verdict["inconclusive"].items():
            inconclusive[f"{name} {arm}"] = why
    return {
        "pass": _tri(failures, inconclusive),
        "failures": failures,
        "inconclusive": inconclusive,
        "scenarios": judged,
    }


def _failed(exc: BaseException) -> dict:
    """A run that raised, as its record keeps it: the gate fails on it."""
    return {"error": f"{type(exc).__name__}: {exc}"[:600]}


async def gate(backend, a, faults=None) -> dict:
    """The `batched` scenario, the V3 gate (judge_gate): the request alone on
    an idle engine, twice; then each arm the model can run (arm_runs), held to
    its image-free control (onboarding/margin_rule.against_control, near ties
    at the stream gate's threshold, NEAR_TIE_EPS). A run that raises is
    recorded and fails the gate (an injected fault's refusal among them)."""
    from onboarding.margin_rule import NEAR_TIE_EPS

    engine = backend._engine
    image = Path(a.image).read_bytes()

    async def request():
        return await vision(backend, image, a.question, a.max_tokens)

    async def alone():
        try:
            return await request()
        except Exception as exc:  # noqa: BLE001 -- recorded; the gate fails on it
            return _failed(exc)

    await backend.vision_encoders()  # the projector loaded before any run
    idle = not engine._streams
    reference = await alone()
    again = await alone()
    arms: dict = {}
    skipped: dict = {}
    seats = int(backend._pool_size)
    streams = int(backend.config.model.vision_batched_max_streams)
    kinds = {"beside_text": "text", "beside_image": "image"}
    if seats < 2:
        why = (
            f"{seats} seat: a neighbour needs another "
            "(--set resources.max_concurrent_requests=2)"
        )
        skipped = {name: why for name in GATE_ARMS}
    elif streams < 2:
        skipped["beside_image"] = (
            f"vision_batched_max_streams {streams}: one image at a time "
            "(--set model.vision_batched_max_streams=2)"
        )
    if "error" in reference or "error" in again:
        skipped = {name: "the request alone failed" for name in GATE_ARMS}
    # Two taps: the subject's and, for the control, its neighbour's.
    with tapped(engine) as tap, tapped(engine) as ntap:
        for name in GATE_ARMS:
            if name in skipped:
                continue
            try:
                arms[name] = await arm_runs(
                    backend, a, kinds[name], request, tap, ntap, faults
                )
            except Inconclusive as inc:
                arms[name] = {"inconclusive": inc.why, "runs": inc.runs}
            except Exception as exc:  # noqa: BLE001 -- recorded; the gate fails on it
                arms[name] = _failed(exc)
    verdict = judge_gate(reference, again, arms, skipped, eps=NEAR_TIE_EPS)
    return {
        "engine_idle_for_reference": idle,
        "seats": seats,
        "vision_streams": streams,
        "reference": reference,
        "reference_again": again,
        "arms": {name: _arm_record(runs) for name, runs in arms.items()},
        "layout_floor": verdict["layout_floor"],
        "verdict": verdict,
    }


async def install_image(backend, inst, image: bytes, question: str) -> list:
    """Install ``image`` and ``question`` on ``inst`` as a batched vision
    request installs them, with no generation: the seat's vision head forked
    again, the encoder leased, the prompt (effort 0) split, the text before
    the image and the image decoded onto the seat. Returns the tokens after the
    image, which the request's stream prefills. The caller holds
    generation_guard (core.inference._run_vision_batched holds one over its
    install and generation)."""
    from fastapi.concurrency import run_in_threadpool

    from core.inference import (
        _vision_intake,
        _vision_media_first,
        _vision_media_wrappers,
    )
    from inference.vision_batched import install_multimodal_prefix, render_vision_prompt

    mcfg = backend.config.model
    engine = backend._engine
    pool = await backend.vision_encoders()
    media_open, media_close = _vision_media_wrappers(mcfg.family)
    system_text, user_text, images = _vision_intake(
        messages(image, question),
        mcfg,
        pool.marker,
        media_open,
        media_close,
        media_first=_vision_media_first(mcfg.family),
    )
    prompt = render_vision_prompt(
        mcfg.family, system_text, user_text, pool.marker, 1, effort=0, model_cfg=mcfg
    )
    await asyncio.wrap_future(
        engine.control(lambda: engine.prepare_seat(inst, "vision"))
    )
    async with pool.lease() as enc:
        split = await run_in_threadpool(
            enc.split_prompt, prompt, images, inst.n_tokens == 0
        )
        try:
            await install_multimodal_prefix(
                engine,
                enc,
                inst,
                split,
                backend._primary_instance._model.int("n_embd_inp"),
                backend._primary_instance.n_batch,
            )
            return list(split.text2)
        finally:
            split.free()


async def install_only(backend, image: bytes, question: str) -> dict:
    """An image installed onto a seat as a batched vision request installs it
    (install_image), and no generation: the seat scrubbed and released after."""
    engine = backend._engine
    inst = await backend.acquire_instance(persona="vision")
    backend._vision_installing.add(id(inst))
    t0 = time.monotonic()
    try:
        async with backend.generation_guard():
            await install_image(backend, inst, image, question)
            got = {
                "seq": inst.seq,
                "n_tokens": inst.n_tokens,
                "cell_debt": inst.cell_debt,
                "media_gaps": [list(g.__dict__.values()) for g in inst.media_gaps],
                "kv_end": await kv_end_of(engine, inst.seq),
            }
    finally:
        backend._vision_installing.discard(id(inst))
        await asyncio.wrap_future(
            engine.control(lambda: engine.prepare_seat(inst, "vision"))
        )
        await backend.release_instance(inst)
    got["seconds"] = round(time.monotonic() - t0, 2)
    return got


async def install_text_only(backend, n_cells: int, marks: list) -> dict:
    """The install arm's control: ``n_cells`` TEXT tokens read onto another
    seat by the same control ops (no image anywhere), the seat scrubbed and
    released after. It takes the cells the image took, at the same moment."""
    engine = backend._engine
    base = backend.tokenize(NEIGHBOUR_CONTROL + " ")
    tokens = (base * (n_cells // max(1, len(base)) + 1))[:n_cells]
    inst = await backend.acquire_instance(persona="vision")
    t0 = time.monotonic()
    try:
        async with backend.generation_guard():
            await asyncio.wrap_future(
                engine.control(lambda: engine.prepare_seat(inst, "vision"))
            )
            step = int(backend._primary_instance.n_batch)
            for i in range(0, len(tokens), step):
                part = tokens[i : i + step]

                def _read(part=part):
                    marks.append(
                        {
                            "seq": inst.seq,
                            "a_tokens": [
                                len(s.completion_tokens)
                                for s in list(engine._streams.values())
                                if s.slot is not inst and s.phase.name == "DECODING"
                            ],
                        }
                    )
                    engine.eval_tokens_on_slot(inst, part)

                await asyncio.wrap_future(engine.control(_read))
            got = {"seq": inst.seq, "n_tokens": inst.n_tokens}
    finally:
        await asyncio.wrap_future(
            engine.control(lambda: engine.prepare_seat(inst, "vision"))
        )
        await backend.release_instance(inst)
    got["seconds"] = round(time.monotonic() - t0, 2)
    return got


async def neighbour_held(backend, a, subject, faults=None) -> dict:
    """The neighbour scenario's judged arms (operator, 2026-12-21: V3's held
    reference, then a matched image-free control): stream A (``subject()``) is
    the subject. "staged" (control_runs): an image request on --other-image
    (--beside-question, --beside-tokens) staged on the lower seat and held, A
    alone beside it (A's reference), then A forced to that reference beside the
    image request decoding and beside its image-free control decoding.
    "install" (install_runs): an image installed on another seat while A
    decodes, against a text read of as many cells. Returns {"families": each
    family's runs, or the error a run raised}, or {"skipped": why, "required"}:
    one seat cannot hold a neighbour (required), and a vision A on a model that
    serves one image at a time never decodes beside another image (not
    required, as V3's image arm)."""
    seats = int(backend._pool_size)
    streams = int(backend.config.model.vision_batched_max_streams)
    if seats < 2:
        return {
            "skipped": f"{seats} seat: a neighbour needs another "
            "(--set resources.max_concurrent_requests=2)",
            "required": True,
        }
    if a.neighbour == "vision" and streams < 2:
        return {
            "skipped": f"vision_batched_max_streams {streams}: one image at a time "
            "(--set model.vision_batched_max_streams=2)",
            "required": False,
        }
    engine = backend._engine
    families: dict = {}
    # Two taps: the subject's (A) and, for the control, its neighbour's.
    with tapped(engine) as tap, tapped(engine) as ntap:
        for family in ("staged", "install"):
            try:
                if family == "staged":
                    runs = await control_runs(backend, a, subject, tap, ntap, faults)
                else:
                    runs = await install_runs(backend, a, subject, tap, faults)
            except Inconclusive as inc:
                runs = {"inconclusive": inc.why, "runs": inc.runs}
            except (
                Exception
            ) as exc:  # noqa: BLE001 -- recorded; the verdict fails on it
                runs = _failed(exc)
            families[family] = runs
    return {"families": families}


def judge_neighbour(held: dict, alone: str, *, eps: float, served: bool) -> dict:
    """The neighbour scenario's verdict over neighbour_held's record: the
    staged arm (judge_neighbour_arm) and the install arm (judge_install_arm),
    each against its image-free control (onboarding/margin_rule.
    against_control), the staged one INCONCLUSIVE where neighbour_source found
    no source ("pass" None with no failure, as judge_gate's); and A alone on an
    idle engine against A's held reference, the scenario's layout floor,
    reported."""
    from onboarding.margin_rule import (
        CONTROL_ABS_TOL,
        CONTROL_MAX_REL_TOL,
        CONTROL_REL_TOL,
    )

    if "skipped" in held:
        failures = []
        if held["required"]:
            failures.append(f"beside_image: not run ({held['skipped']})")
        return {
            "pass": not failures,
            "failures": failures,
            "inconclusive": {},
            "skipped": held["skipped"],
        }
    failures: list = []
    inconclusive: dict = {}
    out: dict = {
        "eps": eps,
        "rel_tol": CONTROL_REL_TOL,
        "max_rel_tol": CONTROL_MAX_REL_TOL,
        "abs_tol": CONTROL_ABS_TOL,
    }
    families = held["families"]
    for family, name, judge in (
        ("staged", "beside_image", judge_neighbour_arm),
        ("install", "install", judge_install_arm),
    ):
        runs = families[family]
        if "error" in runs:
            failures.append(f"{name}: a run failed: {runs['error']}")
            continue
        if "inconclusive" in runs:
            inconclusive[name] = runs["inconclusive"]
            continue
        kw = {"served": served} if judge is judge_neighbour_arm else {}
        lines, out[name] = judge(name, runs, eps=eps, **kw)
        failures += lines
    staged = families["staged"]
    if "error" not in staged:
        held_run = (staged.get("runs") or staged)["held"]
        apart = first_difference(alone, held_run.get("text") or "")
        out["layout_floor"] = {"identical": apart is None, "difference": apart}
    return {
        "pass": _tri(failures, inconclusive),
        "failures": failures,
        "inconclusive": inconclusive,
        **out,
    }


async def neighbour(backend, a, faults=None) -> dict:
    """The neighbour scenario: stream A beside an image request decoding and
    beside an image installing, each against its image-free control
    (neighbour_held, judge_neighbour: the verdict), then the 08-26 arms against
    A ALONE on an idle engine, each reported and none failed since 2026-12-21
    (another seat's cells and rows move A's greedy text with nothing wrong,
    image or not: RESULTS.md of results_20261221/v3_merged)."""
    from core.inference import run_completion
    from onboarding.margin_rule import NEAR_TIE_EPS

    image = Path(a.image).read_bytes()
    other = Path(a.other_image or a.image).read_bytes()

    async def subject() -> dict:
        if a.neighbour == "vision":
            return await vision(backend, image, a.question, a.neighbour_tokens)
        r = await run_completion(
            NEIGHBOUR_TEXT, max_tokens=a.neighbour_tokens, temperature=0.0, effort=0
        )
        text = getattr(r, "text", None)
        return {"text": text if text is not None else r[0]}

    async def stream_a():
        return (await subject())["text"]

    engine = backend._engine
    image_rows: list = []  # A's progress when another seat's image decoded
    plain = engine.eval_image_on_slot

    def marked(slot, n_cells, decode):
        live = [
            len(s.completion_tokens)
            for s in list(engine._streams.values())
            if s.slot is not slot and s.phase.name == "DECODING"
        ]
        plain(slot, n_cells, decode)
        image_rows.append({"seq": slot.seq, "a_tokens": live})

    async def beside(other_work):
        image_rows.clear()
        text, info, ov = await overlap(engine, stream_a, other_work, a.neighbour_at)
        return text, {
            "a_tokens_at_install_start": ov["neighbour_tokens_at_start"],
            "a_tokens_at_install_end": ov["neighbour_tokens_at_end"],
            "a_live_through_install": (
                ov["neighbour_live_at_start"] and ov["neighbour_live_at_end"]
            ),
            # A's tokens (each other DECODING stream's) when the image decoded
            "image_decoded_beside": list(image_rows),
            "other": info,
        }

    await backend.vision_encoders()  # the projector loaded before any arm
    held = await neighbour_held(backend, a, subject, faults)
    alone = [await stream_a(), await stream_a()]
    with shadowed(engine, "eval_image_on_slot", marked):
        with_install, install_info = await beside(
            lambda: install_only(backend, other, a.question)
        )
        with_full, full_info = await beside(
            lambda: vision(backend, other, a.question, a.max_tokens)
        )
        with_text, text_info = await beside(
            lambda: text_completion(NEIGHBOUR_CONTROL, a.max_tokens)
        )
        other_cells = int(install_info["other"]["n_tokens"]) + int(
            install_info["other"]["cell_debt"]
        )
        with_read, read_info = await beside(
            lambda: install_text_only(backend, other_cells, image_rows)
        )
    verdict = judge_neighbour(
        held, alone[0], eps=NEAR_TIE_EPS, served=a.neighbour == "vision"
    )
    for family, runs in (held.get("families") or {}).items():
        held["families"][family] = _arm_record(runs)
    return {
        "kind": a.neighbour,
        "verdict": verdict,
        "held": held,
        # The 08-26 arms against A alone: reported, not judged.
        "alone_repeatable": alone[0] == alone[1],
        "install_arm_identical": with_install == alone[0],
        "full_arm_identical": with_full == alone[0],
        "text_control_identical": with_text == alone[0],
        "text_install_control_identical": with_read == alone[0],
        "install_arm": install_info,
        "full_arm": full_info,
        "text_control_arm": text_info,
        "text_install_control_arm": read_info,
        "texts": {
            "alone": alone[0],
            "alone_again": alone[1] if alone[1] != alone[0] else "(identical)",
            "beside_install": (
                with_install if with_install != alone[0] else "(identical)"
            ),
            "beside_full": with_full if with_full != alone[0] else "(identical)",
            "beside_text": with_text if with_text != alone[0] else "(identical)",
            "beside_text_install": (
                with_read if with_read != alone[0] else "(identical)"
            ),
        },
    }


async def session(backend, a) -> dict:
    """One seat, the image held across turns, checkpoints and rollbacks."""
    from fastapi.concurrency import run_in_threadpool

    from formats.effort import resolve_effort
    from formats.registry import load_schema
    from formats.renderer import FormatRenderer
    from inference.generate_options import GenerateOptions
    from inference.vision_text import stop_strings

    mcfg = backend.config.model
    engine = backend._engine
    image = Path(a.image).read_bytes()
    schema = load_schema(mcfg.family)
    r = FormatRenderer(schema)
    resolved = resolve_effort(schema, 0, model_cfg=mcfg)
    stops = stop_strings(mcfg.family)
    out: dict = {"turns": []}

    inst = await backend.acquire_instance(persona="vision")
    backend._vision_installing.add(id(inst))
    try:
        async with backend.generation_guard():
            first = await install_image(backend, inst, image, a.question)
        inst.pinned = True  # a session's seat from here on
        out["after_install"] = {
            "n_tokens": inst.n_tokens,
            "cell_debt": inst.cell_debt,
            "media_gaps": gaps(inst),
            "kv_end": await kv_end_of(engine, inst.seq),
            "spare_seq": inst.spare_seq,
        }

        async def turn(label, tokens, checkpoint=0):
            start = int(inst.n_tokens)
            try:
                text = await backend.generate_async(
                    instance=inst,
                    prompt_tokens=list(tokens),
                    max_tokens=a.max_tokens,
                    temperature=0.0,
                    options=GenerateOptions(
                        session=True,
                        static_in_prompt=False,
                        stop_texts=tuple(stops) if stops else None,
                        checkpoint_at=checkpoint,
                    ),
                )
                err = None
            except Exception as exc:  # noqa: BLE001 -- recorded
                text, err = None, f"{type(exc).__name__}: {exc}"
            row = {
                "turn": label,
                "start": start,
                "end": int(inst.n_tokens),
                "kv_end": await kv_end_of(engine, inst.seq),
                "checkpoint": getattr(inst.checkpoint, "pos", None),
                "text": text,
                "error": err,
            }
            out["turns"].append(row)
            return row

        async def rollback(pos) -> bool:
            async with backend.generation_guard():
                ok = await run_in_threadpool(inst.rollback_to, pos)
            out["turns"].append(
                {
                    "rollback_to": pos,
                    "ok": ok,
                    "n_tokens": int(inst.n_tokens),
                    "kv_end": await kv_end_of(engine, inst.seq),
                    "media_gaps": gaps(inst),
                    "cell_debt": inst.cell_debt,
                }
            )
            return ok

        tail = (
            r.render_turn_transition()
            + r.render_user(a.question2)
            + r.render_generation_prompt(resolved)
        )
        second = backend.tokenize(tail, special=True)
        if engine.profile.restricted and inst.spare_seq is None:
            # No spare band (a family that keeps earlier reasoning): the engine
            # refuses a turn checkpoint on this profile, so the session holds
            # the image across two turns with no rollback (--force-spares
            # plans the band for a measurement).
            out["checkpoints"] = "refused by design: no spare sequence"
            t1 = await turn("1", first, checkpoint=None)
            t2 = await turn("2", second, checkpoint=None)
            out["checks"] = {
                "turn1_answered": bool(t1["text"]) and not t1["error"],
                "turn2_answered": bool(t2["text"]) and not t2["error"],
            }
            return out
        t1 = await turn("1", first)
        ok1 = await rollback(t1["start"])
        t1b = await turn("1 again", first)
        # Turn 2's boundary is one token into its prompt (the close of turn
        # 1's answer), as a session's lies inside its prompt: a checkpoint at
        # admission (checkpoint_at 0) right after a drafted turn is refused by
        # the engine (_checkpoint_refusal, the rollback ring's pending cut).
        t2 = await turn("2", second, checkpoint=1)
        ok2 = await rollback(t2["start"] + 1)
        t2b = await turn("2 again", second[1:], checkpoint=0)
        out["checks"] = {
            "turn1_answered": bool(t1["text"]) and not t1["error"],
            "rollback_at_image_end_ok": ok1,
            "turn1_repeat_identical": t1["text"] == t1b["text"]
            and t1["text"] is not None,
            "turn2_answered": bool(t2["text"]) and not t2["error"],
            "rollback_after_image_turn_ok": ok2,
            "turn2_repeat_identical": t2["text"] == t2b["text"]
            and t2["text"] is not None,
        }
    finally:
        backend._vision_installing.discard(id(inst))
        inst.pinned = False
        await asyncio.wrap_future(
            engine.control(lambda: engine.prepare_seat(inst, "vision"))
        )
        await backend.release_instance(inst)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", help="key.path=yaml-value")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument(
        "--other-image", help="the neighbour arms' install (default --image)"
    )
    ap.add_argument(
        "--question", default="List the mineral column headers in this table."
    )
    ap.add_argument(
        "--question2",
        default="How many rows of data does the table have? Answer with a number.",
    )
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--neighbour", choices=("text", "vision"), default="text")
    ap.add_argument("--neighbour-tokens", type=int, default=200)
    ap.add_argument(
        "--beside-tokens",
        type=int,
        default=1024,
        help="the V3 gate's neighbours' budget: long, so they outlast the request",
    )
    ap.add_argument(
        "--beside-question",
        default=BESIDE_QUESTION,
        help="the V3 gate's image neighbour's question (on --other-image)",
    )
    ap.add_argument(
        "--neighbour-at",
        type=int,
        default=24,
        help="the neighbour scenario's: A's tokens before the install (the V3 "
        "gate's neighbour holds until the request's prompt is in)",
    )
    ap.add_argument(
        "--only",
        default=",".join(SCENARIOS),
        help=f"scenarios to run, of {', '.join(SCENARIOS)}",
    )
    ap.add_argument("--force-spares", action="store_true")
    ap.add_argument(
        "--fault",
        choices=FAULTS,
        help="MEASUREMENT ONLY: inject a fault (FAULTS) to check that the gates "
        "catch it",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    unknown = sorted(set(a.only.split(",")) - set(SCENARIOS))
    if unknown:
        # "private" went with the private vision path (2026-12-21)
        ap.error(f"no scenario {', '.join(unknown)}: the scenarios are {SCENARIOS}")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    watch = Watch()
    logging.getLogger().addHandler(watch)
    if a.force_spares:
        import inference.backends.llama_cpp_backend as lcb

        lcb.drops_prior_reasoning = lambda model_cfg: True
    config, sets = build_config(a)
    from core.inference import _get_backend
    from inference.backends.factory import this_process_is_a_gate

    this_process_is_a_gate()
    only = set(a.only.split(","))
    record: dict = {
        "config": a.config,
        "sets": sets,
        "force_spares": a.force_spares,
        "image": a.image,
        "question": a.question,
        "host": os.uname().nodename,
    }

    async def run() -> None:
        t0 = time.monotonic()
        backend = await _get_backend()
        record["boot_s"] = round(time.monotonic() - t0, 1)
        record["profile"] = str(getattr(backend._engine, "profile", None))
        faults = Faults(a.fault)
        with faults.everywhere(backend._engine):
            if "batched" in only:
                record["batched"] = await gate(backend, a, faults)
                record["batched_stats"] = dict(backend._vision_batched_stats or {})
            if "neighbour" in only:
                record["neighbour"] = await neighbour(backend, a, faults)
            if "session" in only:
                record["session"] = await session(backend, a)
        record["verdict"] = overall_verdict(record)
        record["fault"] = {"name": a.fault, "fired": faults.fired}
        record["batched_stats_end"] = dict(backend._vision_batched_stats or {})
        record["engine"] = engine_counters(backend)
        record["watch"] = watch.lines
        await backend.shutdown()

    try:
        asyncio.run(run())
    finally:
        record.setdefault("watch", watch.lines)
        Path(a.out).write_text(json.dumps(record, indent=2, default=str))
        print(
            json.dumps({k: v for k, v in record.items() if k != "watch"}, default=str)[
                :4000
            ]
        )
    os._exit(0)


if __name__ == "__main__":
    sys.path.insert(0, str(LLMVP))
    main()
