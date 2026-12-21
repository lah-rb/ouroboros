#!/usr/bin/env python3
"""Batched vision on M-RoPE and hybrid models, measured in process (2026-12-21).

LLMVP's real LlamaCppBackend loads one config (resolved as LLMVP resolves it at
boot, with --set overrides applied after) and runs, in order:

  batched     THE V3 GATE (operator, 2026-12-21, in place of the private path's
              answer): the REFERENCE is the image request ALONE on an idle
              engine, twice (it must repeat); then the same request while a
              text stream decodes on another seat (beside_text); then while a
              second image request decodes on another seat (beside_image),
              when the seats and vision_batched_max_streams allow two. Each
              answer must equal the reference byte for byte, and its neighbour
              must have been decoding when it started; the record names the
              arm that differed and where (first_difference). Also: the
              batched stats (served, failed) and every log line that names a
              failure, a seq conflict or a scrub
  neighbour   the 08-26 probe's P0-P1 check: stream A (a text completion, or
              with --neighbour vision a batched vision request on --image) alone
              twice, then once while ANOTHER seat takes an image install (no
              generation on it) in the middle of A's decode, then once beside a
              whole batched vision request, then once beside a text completion
              (the control: co-batching with no image anywhere), then once
              while another seat reads as many TEXT tokens as the image took
              cells, by the same control ops (the install arm's control). A's text must
              be byte-identical to its run alone in the install arm; the full
              arm and the control are reported (their steps co-batch the other
              stream's rows, which moves greedy output on some backends)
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
reference since is the request answered alone (the `batched` scenario above).
Its concurrent arms need two seats: --set resources.max_concurrent_requests=2 on
a one-seat config.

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
import json
import logging
import os
import sys
import time
from pathlib import Path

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
#: when the request under test starts (and, ideally, until it ends).
BESIDE_QUESTION = "Transcribe every cell of this table, row by row."
WATCH = (
    "not served",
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


# ── the V3 gate: the answer alone is the reference ─────────────────────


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


#: The concurrent arms of the gate, in the order they run. beside_text is
#: required; beside_image runs only when the model can serve two vision
#: streams at once.
GATE_ARMS = ("beside_text", "beside_image")
#: The handler of a request the batched engine served (VisionOutcome.handler).
BATCHED_HANDLER = "batched-engine"


def judge_gate(reference: dict, again: dict, arms: dict, skipped: dict) -> dict:
    """The V3 verdict. ``reference`` and ``again``: the request answered alone
    on an idle engine, twice (vision()'s dicts); ``arms``: each concurrent arm
    run, its answer (vision()'s dict) with the overlap (overlap()'s);
    ``skipped``: each arm not run, and why. It passes when the reference was
    served batched, is not empty, and repeats alone; beside_text ran; and every
    arm that ran was served batched, started while its neighbour was decoding,
    and equals the reference byte for byte. beside_image may be skipped (the
    seats or the vision streams allow one image at a time); the record says
    so. Returns {"pass", "failures": one line each, "arms": per arm its
    verdict and first_difference, "skipped"}."""
    failures: list = []
    ref_text = reference.get("text") or ""
    if reference.get("handler") != BATCHED_HANDLER:
        failures.append(
            f"reference: served by {reference.get('handler')!r}, not {BATCHED_HANDLER!r}"
        )
    if not ref_text:
        failures.append("reference: an empty answer, which anything would match")
    repeat = first_difference(ref_text, again.get("text") or "")
    if repeat is not None:
        failures.append(
            f"reference: does not repeat alone, first apart at char {repeat['char']}"
        )
    verdicts: dict = {}
    for name in GATE_ARMS:
        if name not in arms:
            why = skipped.get(name, "not run")
            if name == "beside_text":
                failures.append(f"beside_text: not run ({why})")
            continue
        arm = arms[name]
        diff = first_difference(ref_text, arm.get("text") or "")
        overlapped = bool(arm.get("neighbour_live_at_start"))
        batched = arm.get("handler") == BATCHED_HANDLER
        verdicts[name] = {
            "identical": diff is None,
            "overlapped": overlapped,
            "overlapped_through": overlapped and bool(arm.get("neighbour_live_at_end")),
            "batched": batched,
            "difference": diff,
        }
        if not batched:
            failures.append(
                f"{name}: served by {arm.get('handler')!r}, not {BATCHED_HANDLER!r}"
            )
        if not overlapped:
            failures.append(
                f"{name}: its neighbour was not decoding when the request started"
            )
        if diff is not None:
            failures.append(
                f"{name}: differs from the reference at char {diff['char']} "
                f"(byte {diff['byte']})"
            )
    return {
        "pass": not failures,
        "failures": failures,
        "arms": verdicts,
        "skipped": dict(skipped),
        "reference_repeats": repeat is None,
    }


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


async def gate(backend, a) -> dict:
    """The `batched` scenario, the V3 gate (judge_gate): the reference alone
    on an idle engine, twice, then each concurrent arm the model can run."""
    engine = backend._engine
    image = Path(a.image).read_bytes()
    other = Path(a.other_image or a.image).read_bytes()

    async def request():
        return await vision(backend, image, a.question, a.max_tokens)

    await backend.vision_encoders()  # the projector loaded before any arm
    idle = not engine._streams
    reference = await request()
    again = await request()
    arms: dict = {}
    skipped: dict = {}
    seats = int(backend._pool_size)
    streams = int(backend.config.model.vision_batched_max_streams)
    if seats < 2:
        why = (
            f"{seats} seat: a neighbour needs another "
            "(--set resources.max_concurrent_requests=2)"
        )
        skipped = {name: why for name in GATE_ARMS}
    else:
        theirs, got, ov = await overlap(
            engine,
            lambda: text_completion(NEIGHBOUR_TEXT, a.beside_tokens),
            request,
            a.neighbour_at,
        )
        arms["beside_text"] = {**got, **ov, "neighbour": theirs}
        if streams < 2:
            skipped["beside_image"] = (
                f"vision_batched_max_streams {streams}: one image at a time "
                "(--set model.vision_batched_max_streams=2)"
            )
        else:
            theirs, got, ov = await overlap(
                engine,
                lambda: vision(backend, other, a.beside_question, a.beside_tokens),
                request,
                a.neighbour_at,
            )
            arms["beside_image"] = {**got, **ov, "neighbour": theirs}
    return {
        "engine_idle_for_reference": idle,
        "seats": seats,
        "vision_streams": streams,
        "reference": reference,
        "reference_again": again,
        "arms": arms,
        "verdict": judge_gate(reference, again, arms, skipped),
    }


async def install_only(backend, image: bytes, question: str) -> dict:
    """An image installed onto a seat as a batched vision request installs it,
    and no generation: the seat scrubbed and released after."""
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
    inst = await backend.acquire_instance(persona="vision")
    backend._vision_installing.add(id(inst))
    t0 = time.monotonic()
    try:
        async with backend.generation_guard():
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
                    got = {
                        "seq": inst.seq,
                        "n_tokens": inst.n_tokens,
                        "cell_debt": inst.cell_debt,
                        "media_gaps": [
                            list(g.__dict__.values()) for g in inst.media_gaps
                        ],
                        "kv_end": await kv_end_of(engine, inst.seq),
                    }
                finally:
                    split.free()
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


async def neighbour(backend, a) -> dict:
    from core.inference import run_completion

    image = Path(a.image).read_bytes()
    other = Path(a.other_image or a.image).read_bytes()

    async def stream_a():
        if a.neighbour == "vision":
            return (await vision(backend, image, a.question, a.neighbour_tokens))[
                "text"
            ]
        r = await run_completion(
            NEIGHBOUR_TEXT, max_tokens=a.neighbour_tokens, temperature=0.0, effort=0
        )
        return (
            getattr(r, "text", None) if getattr(r, "text", None) is not None else r[0]
        )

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

    engine.eval_image_on_slot = marked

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
    alone = [await stream_a(), await stream_a()]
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
    return {
        "kind": a.neighbour,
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

    from core.inference import (
        _vision_intake,
        _vision_media_first,
        _vision_media_wrappers,
    )
    from formats.effort import resolve_effort
    from formats.registry import load_schema
    from formats.renderer import FormatRenderer
    from inference.generate_options import GenerateOptions
    from inference.vision_batched import install_multimodal_prefix, render_vision_prompt
    from inference.vision_text import stop_strings

    mcfg = backend.config.model
    engine = backend._engine
    image = Path(a.image).read_bytes()
    pool = await backend.vision_encoders()
    media_open, media_close = _vision_media_wrappers(mcfg.family)
    system_text, user_text, images = _vision_intake(
        messages(image, a.question),
        mcfg,
        pool.marker,
        media_open,
        media_close,
        media_first=_vision_media_first(mcfg.family),
    )
    prompt = render_vision_prompt(
        mcfg.family, system_text, user_text, pool.marker, 1, effort=0, model_cfg=mcfg
    )
    schema = load_schema(mcfg.family)
    r = FormatRenderer(schema)
    resolved = resolve_effort(schema, 0, model_cfg=mcfg)
    stops = stop_strings(mcfg.family)
    out: dict = {"turns": []}

    inst = await backend.acquire_instance(persona="vision")
    backend._vision_installing.add(id(inst))
    try:
        async with backend.generation_guard():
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
                    first = list(split.text2)
                finally:
                    split.free()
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
        "--neighbour-at", type=int, default=24, help="A's tokens before the install"
    )
    ap.add_argument(
        "--only",
        default=",".join(SCENARIOS),
        help=f"scenarios to run, of {', '.join(SCENARIOS)}",
    )
    ap.add_argument("--force-spares", action="store_true")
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
        if "batched" in only:
            record["batched"] = await gate(backend, a)
            record["batched_stats"] = dict(backend._vision_batched_stats or {})
        if "neighbour" in only:
            record["neighbour"] = await neighbour(backend, a)
        if "session" in only:
            record["session"] = await session(backend, a)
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
