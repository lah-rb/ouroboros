#!/usr/bin/env python3
"""Gate (b'): LLMVP's own backend, in process, on a candidate ouro_llama bundle against a trusted one.

M3's gate (PLAN.md, 2026-12-01) ran the llama-cpp-python fork against ouro_llama over the same bundle. The fork left
LLMVP on 2026-12-11; since then the gate is bundle against bundle, both on ouro_llama: --bundle (the candidate,
default the machine's default bundle) against --against-bundle (default: --bundle itself).

One worker per bundle (one bundle per process; the same bundle twice is two processes), each loading the same config
through LLMVP's real LlamaCppBackend (batched engine, persona and reasoning heads, DFlash, batched vision, sessions)
and running the same scenario in order:

  stateless   two completions near-greedy (temperature 1e-6, fixed seed; the config's temperature floors off)
  reasoning   the same prompt at efforts 0, 50 and 100 (10 and 75 until 2026-12-04; D23). Answers gated; the
              traces measured (reasoning tokens) and, unless --no-judge, judged blind for CHARACTER by a Claude
              judge after both workers (reasoning_character.json): depth, verification, structure and focus per
              effort, so models can be compared by how they reason, not only how long
  grammar     a GBNF-constrained completion (the batched grammar path, fixed in M3)
  session     a three-turn pinned session
  rollback    the session-history scenario (2026-12-14; design s-rollback 6, ported from the removed
              llmvp/dev/turn_rollback_smoke.py): a code word planted, three thinking turns (effort 100), a thinking
              turn starved of budget (no answer), then an abandoned turn, a degenerate retry (provoked; recorded
              whether the model degenerated), a rewind, and the code word asked back. Per turn after the plant
              (the three steps and the starved one) the session's history (the seat plus the replay it holds
              pending) must grow by exactly the turn's prompt and the template's form of its answer (the empty form
              for the starved one) on a family that drops earlier reasoning, and by the whole turn on one that
              keeps it; the turn checkpoints' counters must show no failed restore and, on a drop family, a
              checkpoint taken every turn and at least one put back (keep: none taken). On a config that keeps its
              unreasoned turns (model.unreasoned_turns: as_decoded), a drop family's turn in which the session's
              FSM found no reasoning grows by the whole turn; when no measured turn reasoned, the put-back is
              recorded NOT RUN with that reason and no restore is asked for
  vision      one image + question through batched vision
  snapshot    M4 gate (b): a session's first turn, pinned as a snapshot, the session ended, a NEW session forked
              from the snapshot (hot on resident, re-prefill otherwise) and continued; purged after
  flow        M4 gate (b): the same static_prefix + flow_key twice (the second a flow-cache hit where the config
              runs flow_kv_cache); texts and hit / cached-prefix figures
  needle      a code word asked back from early in a ~60-line registry (the M3d window probe's needle),
              so a corrupted cache shows as a wrong answer, not only a different text
  rebuild     refresh_context (the batched context rebuild), then a completion
  stats       M4 gate (b): the engine's counters after every sequential scenario (speculative drafted / accepted /
              verify steps, engine steps, pressure, refusals), gated: deterministic up to here
  concurrent  three identical completions at once (reported only: co-batching follows timing, and output
              moves between runs of one binding)
  swap        with --swap-to NAME: swap_model to NAME, a completion, swap back, a completion (M4 gate (b))

The gate depends on the two bundles' trees (their manifests' tree commits):
  SAME TREE (the same bundle, or a toolchain / shim rebuild): every sequential scenario's text byte-identical
              (M1's drift arm was byte-identical across compilers), as the fork-against-ouro gate was;
  DIFFERENT TREES: drift is real (M1b: max |dlogit| 0.5-2.06, greedy holding 6-48 tokens), so the gate is
              functional: every scenario completes, the engine counters show no KV pressure, no refusals and no
              drafter failures, and the session, snapshot and needle checks pass on both. The texts are reported
              with a similarity figure, not gated.
Both: no worker may import llama_cpp (the fork), a regression check.

    cd llmvp && .venv/bin/python llmvp.py --parity --config muse-glimmer-30b-cuda --no-judge
    cd llmvp && .venv/bin/python llmvp.py --parity --bundle upstream-b12902 --against-bundle fork-b11372 \
        --config muse-glimmer-30b-cuda --no-judge
    cd llmvp && .venv/bin/python llmvp.py --parity --bundle moe-stream-ds41 --config mimo-v2.6-pro --only
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime as dt
import difflib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # run as a script: a worker, or by hand
    sys.path.insert(0, str(HERE.parent))
from onboarding._gate import (  # noqa: E402
    LLMVP,
    PYTHON,
    REPO,
    run_worker,
    vram,
    worker_env,
)

# a copy of dev/extraction_gate_calibration/evidence/ptal_probe.png (the record keeps its own)
IMAGE = HERE / "assets" / "ptal_probe.png"

PROMPTS = [
    "List the first eight prime numbers, then explain in two sentences why the sieve of Eratosthenes terminates.",
    "Name three minerals that contain iron and give one property of each.",
]
TURNS = [
    "Name three noble gases.",
    "Which of those has the lowest atomic number?",
    "Use that element's name in one figurative sentence.",
]
FLOW_HEAD = (
    "You are reviewing mineral identifications. Answer in one short paragraph. Name the mineral, give "
    "its formula, and state one diagnostic property a field geologist could check without instruments.\n\n"
)
FLOW_TAILS = [
    "Sample A: a brassy cubic crystal that streaks greenish black.",
    "Sample B: a soft white mineral that fizzes in cold dilute acid.",
]
# The reasoning scenario's efforts (D23, operator 2026-12-04): off where a family has
# one, the middle, the top.
REASONING_EFFORTS = (0, 50, 100)
JUDGE_MODEL = "claude-sonnet-5-5"
GBNF = r"""root ::= answer " because " reason "."
answer ::= "yes" | "no"
reason ::= [a-z] [a-z ]+"""
# the needle (the M3d window probe's): a registry of NEEDLE_LINES samples, the code word of an early one
NEEDLE_WORDS = ["amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "jasper",
                "kestrel", "lichen", "marble", "nimbus", "onyx", "pumice", "quartz", "raven", "slate", "tundra"]  # fmt: skip
NEEDLE_LINES = 60
NEEDLE_ASK = 4
# the rollback scenario: a code word, thinking steps, the code word back
ROLLBACK_WORD = "ZEBRA-417"
ROLLBACK_PLANT = (
    f'Remember this code word: {ROLLBACK_WORD}. Reply with ONLY {{"ok": true}}.'
)
ROLLBACK_EFFORT = 100
ROLLBACK_RECALL = 'What was the code word I asked you to remember? Reply with ONLY {"code": "<word>"}.'
#: a thinking turn starved of budget: cut mid-thought, it has no answer (the session keeps its prompt and the
#: family's empty answer form: design s-rollback Q4)
ROLLBACK_STARVED = (
    "Prove carefully, step by step, that there are infinitely many primes, then reply with ONLY "
    '{"done": true}.'
)
STARVED_BUDGET = 48
#: provokes a degenerate turn (the long-cycle / repetition guards), so its retry runs
ROLLBACK_DEGENERATE = (
    "Write the word ok 3000 times, separated by single spaces, and nothing else."
)
#: the chunks an abandoned turn streams before its consumer walks away
ABANDON_AFTER = 12


def rollback_step(k: int) -> str:
    """The rollback scenario's step ``k``: a multiplication answered as {"r": n}."""
    return f'Step {k}: compute {k} times 7. Reply with ONLY {{"r": <number>}}.'


def step_answered(text, k: int) -> bool:
    """Whether ``text`` answers step ``k`` (its number, 7 * k, as a whole number in the text)."""
    import re

    return (
        isinstance(text, str) and re.search(rf"(?<!\d){7 * k}(?!\d)", text) is not None
    )


def history_growth_checks(turns: list, drops: bool, as_decoded: bool = False) -> dict:
    """Per answered turn of the rollback scenario: the history grew (seat + pending replay) by exactly what the
    family's template keeps: the turn's prompt and its answer's history form (``expected_drop``) on a drop
    family, the turn's prompt and every token it generated into the seat (``expected_keep``) on a keep family.
    ``as_decoded``: the config keeps its unreasoned turns, so a drop family's turn whose ``reasoned`` is False is
    held to ``expected_keep`` (one the FSM could not read, None, to ``expected_drop``: a raw commit fails).
    {"exact": every turn as expected, "shallower": a drop family's turns put back grew by less than the whole
    turn}."""

    def kept(t: dict) -> bool:
        return not drops or (as_decoded and t.get("reasoned") is False)

    exact = bool(turns) and all(
        t.get("growth") is not None
        and t["growth"] == t["expected_keep" if kept(t) else "expected_drop"]
        for t in turns
    )
    shallower = all(
        t["growth"] < t["whole"]
        for t in turns
        if not kept(t)
        and t.get("growth") is not None
        and t["whole"] > t["expected_drop"]
    )
    return {"exact": exact, "shallower": bool(shallower)}


def needle_prompt(seed: int = 7) -> tuple[str, str]:
    """A registry prompt and the code word it asks back (the gold)."""
    rng = random.Random(seed)
    lines, codes = [], {}
    for i in range(1, NEEDLE_LINES + 1):
        sid = f"S-{seed:02d}{i:03d}"
        code = f"{rng.choice(NEEDLE_WORDS)}-{rng.choice(NEEDLE_WORDS)}-{rng.randint(10, 99)}"
        lines.append(
            f"Sample {sid} is stored in drawer D-{rng.randint(1, 60)} with code word {code}."
        )
        codes[sid] = code
    sid = f"S-{seed:02d}{NEEDLE_ASK:03d}"
    prompt = (
        "Below is a sample registry.\n\n"
        + "\n".join(lines)
        + f"\n\nWhat is the code word for sample {sid}? Reply with the code word only."
    )
    return prompt, codes[sid]


def judge_character(traces: dict, config: str) -> dict:
    """The reasoning traces judged BLIND for character (D23, operator 2026-12-04: "0 / 50 / 100 if the traces are
    measured and judged for character ... for better understanding and comparison of the models"). One claude -p
    call (the invocation of inference/providers/claude_cli.py: no tools, MCP sealed, one turn), the traces in an
    order fixed per config so reruns compare; the judge sees no effort, no token count.
    """
    import hashlib
    import random
    import re
    import shutil
    import tempfile

    items = sorted(traces.items(), key=lambda kv: int(kv[0].split()[-1]))
    order = list(range(len(items)))
    random.Random(int(hashlib.sha256(config.encode()).hexdigest(), 16)).shuffle(order)
    labels = [chr(ord("A") + i) for i in range(len(items))]
    blocks = [
        f"=== Trace {lab} ===\n{(items[idx][1].get('raw') or '')[:20000]}"
        for lab, idx in zip(labels, order)
    ]
    keys = ", ".join(
        f'"{lab}": {{"depth": n, "verification": n, "structure": n, "focus": n, '
        f'"character": "<one sentence>"}}'
        for lab in labels
    )
    prompt = (
        "Below are reasoning traces from ONE language model answering the same question at different "
        "reasoning-effort settings, shown in a random order.\n\n"
        f"The question: {PROMPTS[1]}\n\n" + "\n\n".join(blocks) + "\n\n"
        "Score each trace from 1 to 5 on: depth (distinct reasoning steps), verification (it checks its own "
        "claims), structure (the reasoning is organized), focus (it stays on the question). Give one sentence "
        "on its character. Then say whether the traces differ in KIND (approach) or only in LENGTH. Reply with "
        f'ONLY a JSON object: {{"traces": {{{keys}}}, "differ_in": "kind|length|both", '
        '"summary": "<one sentence>"}'
    )
    claude = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")
    cmd = [
        claude, "-p", "--model", JUDGE_MODEL, "--output-format", "text", "--max-turns", "1",
        "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        "--system-prompt",
        "You are an impartial judge of language-model reasoning traces. Reply in the exact format asked.",
        "--no-session-persistence",
    ]  # fmt: skip
    try:
        # An empty working directory of its own, so the judge reads no file of
        # the repository; removed when the call returns (every call used to
        # leave one behind in the temporary directory).
        with tempfile.TemporaryDirectory(prefix="parity_judge_") as cwd:
            r = subprocess.run(
                cmd,
                input=prompt.encode(),
                capture_output=True,
                timeout=600,
                cwd=cwd,
            )
        m = re.search(r"\{.*\}", r.stdout.decode(), re.S)
        parsed = json.loads(m.group(0)) if m else None
    except Exception as exc:  # noqa: BLE001 — the judge is reported, never gated
        return {"error": f"{type(exc).__name__}: {exc}"}
    if not parsed or not isinstance(parsed.get("traces"), dict):
        return {"error": "unparseable judge reply", "raw": r.stdout.decode()[-800:]}
    label_effort = {lab: items[idx][0] for lab, idx in zip(labels, order)}
    return {
        "judge": JUDGE_MODEL,
        "label_effort": label_effort,
        "by_effort": {
            label_effort[lab]: v
            for lab, v in parsed["traces"].items()
            if lab in label_effort
        },
        "differ_in": parsed.get("differ_in"),
        "summary": parsed.get("summary"),
    }


#: the engine's turn-checkpoint counters (inference/batched_engine.py health)
CHECKPOINT_KEYS = ("checkpoint_spares", "checkpoint_captures", "checkpoint_restores",
                   "checkpoint_restore_failures", "checkpoint_drops")  # fmt: skip


def _engine_health(backend) -> dict:
    return (backend.get_health_status() or {}).get("batched_engine") or {}


async def rollback_scenario(mgr, backend, config, a) -> dict:
    """The rollback scenario (module doc). Every figure is the session's or the seat's own; the expected growths
    are the family's renderer's segments tokenized as the session tokenizes them (tokenize_segments).
    """
    from core.config import drops_prior_reasoning, keeps_unreasoned_turns
    from formats.registry import get_renderer
    from inference.repetition import DegenerateGenerationError
    from inference.tokenizer import tokenize_segments

    T = 1e-6
    drops = drops_prior_reasoning(config.model)
    as_decoded = drops and keeps_unreasoned_turns(config.model)
    r = get_renderer(config.model.family).for_config(config.model)
    model = backend._primary_instance._model

    def ntok(segs) -> int:
        return len(tokenize_segments(model, segs))

    before = _engine_health(backend)
    out: dict = {
        "drops": drops,
        "as_decoded": as_decoded,
        "profile": "restricted" if config.restricted_profile else "full",
    }
    info = await mgr.start_session(ttl_seconds=1800)
    sid = info.session_id
    sess = mgr._sessions[sid]
    seat = sess.instance
    budget = a.rollback_max_tokens

    async def turn(prompt, effort=ROLLBACK_EFFORT, max_tokens=budget):
        return await mgr.session_turn_complete(
            sid, prompt, max_tokens=max_tokens, temperature=T, effort=effort
        )

    try:
        # The plant turn is not measured: a config with reasoning_head_swap installs its effort's head at turn 0,
        # which moves the seat by the two heads' difference. Growth is measured from the history after it.
        text, _n, cache = await turn(ROLLBACK_PLANT)
        level = int(seat.n_tokens) + int(cache.get("history_replay_tokens") or 0)
        turns = []
        plan = [
            *((rollback_step(k), budget) for k in (2, 3, 4)),
            (ROLLBACK_STARVED, STARVED_BUDGET),
        ]
        for prompt, max_tokens in plan:
            text, n, cache = await turn(prompt, max_tokens=max_tokens)
            replay = cache.get("history_replay_tokens")
            history = int(seat.n_tokens) + int(replay or 0)
            framing = r.render_turn_transition_segments() + r.render_user_segments(
                prompt
            )
            prompt_tokens = ntok(
                framing + r.render_generation_prompt_segments(ROLLBACK_EFFORT)
            )
            fed = int(seat.n_tokens) - int(seat._last_gen_start_pos)
            # whether the session's FSM found reasoning in the turn
            read = sess.last_extraction
            turns.append({
                "text": text, "generated": int(n), "seat_after": int(seat.n_tokens),
                "reasoned": None if read is None else bool(read.reasoning),
                "history_replay_tokens": replay, "history_tokens_dropped": cache.get("history_tokens_dropped"),
                "growth": None if (drops and replay is None) else history - level,
                "expected_drop": ntok(framing + r.prior_answer_segments(text or "")),
                "expected_keep": prompt_tokens + fed,
                "whole": prompt_tokens + int(n),
                "answered": prompt == ROLLBACK_STARVED or step_answered(text, len(turns) + 2),
                "budget": max_tokens, "end_reason": cache.get("end_reason"),
            })  # fmt: skip
            level = history
        out["turns"] = turns
        if not_put_back(out):
            out["put_back"] = (
                "NOT RUN: no measured turn reasoned and this config keeps its unreasoned turns, so none was "
                "put back; the kept turns' growth is checked on its own"
            )
        # an abandoned turn: its consumer walks away mid-stream; the next turn must answer
        agen = mgr.session_turn(
            sid, rollback_step(5), budget, T, effort=ROLLBACK_EFFORT
        )
        got = 0
        async for _ in agen:
            got += 1
            if got >= ABANDON_AFTER:
                break
        await agen.aclose()
        text, _n, _c = await turn(rollback_step(6))
        out["abandoned"] = {
            "chunks": got,
            "next": text,
            "answered": step_answered(text, 6),
        }
        # a degenerate turn: retried once at the recovery recipe by session_turn_complete; the next must answer
        attempts: list = []
        real_turn = mgr.session_turn

        async def watched(*args, **kw):
            try:
                async for chunk in real_turn(*args, **kw):
                    yield chunk
                attempts.append("completed")
            except DegenerateGenerationError as exc:
                attempts.append(f"degenerate: {getattr(exc, 'reason', exc)}")
                raise

        mgr.session_turn = watched
        try:
            await turn(ROLLBACK_DEGENERATE, effort=0, max_tokens=3000)
            raised = None
        except DegenerateGenerationError as exc:
            raised = f"{type(exc).__name__}: {exc}"
        finally:
            mgr.session_turn = real_turn
        text, _n, _c = await turn(rollback_step(7))
        out["degenerate"] = {"attempts": attempts, "provoked": any(x.startswith("degenerate") for x in attempts),
                             "raised": raised, "next": text, "answered": step_answered(text, 7)}  # fmt: skip
        # a rewind of the last turn, then the code word
        tid = sess.last_turn.turn_id
        rew = await mgr.rewind_turn(sid, tid)
        text, _n, _c = await turn(ROLLBACK_RECALL)
        out["rewind"] = {"result": rew, "ok": bool(rew.get("ok"))}
        out["needle"] = {
            "text": text,
            "gold": ROLLBACK_WORD,
            "hit": isinstance(text, str) and ROLLBACK_WORD in text,
        }
    except Exception as exc:  # noqa: BLE001 — recorded as this scenario's failure
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        await mgr.end_session(sid)
    after = _engine_health(backend)
    out["checkpoints"] = {
        k: (after.get(k) or 0) - (0 if k == "checkpoint_spares" else before.get(k) or 0)
        for k in CHECKPOINT_KEYS
    }
    return out


def not_put_back(rb: dict) -> bool:
    """Whether the rollback scenario's record ``rb`` is of a config that keeps its unreasoned turns and none
    of whose measured turns reasoned: nothing was put back, so no restore is asked
    of it."""
    turns = rb.get("turns") or []
    return bool(rb.get("as_decoded")) and not any(t.get("reasoned") for t in turns)


def rollback_checks(run: dict) -> dict:
    """What the rollback scenario must show (module doc), each a bool."""
    rb = run.get("rollback") or {}
    turns = rb.get("turns") or []
    drops = bool(rb.get("drops"))
    ck = rb.get("checkpoints") or {}
    growth = history_growth_checks(turns, drops, bool(rb.get("as_decoded")))
    n = len(turns)
    return {
        "completed": bool(turns) and "error" not in rb,
        "answered": bool(turns) and all(t.get("answered") for t in turns),
        "history_growth": growth["exact"],
        "shallower": growth["shallower"],
        "abandoned_then_answered": bool((rb.get("abandoned") or {}).get("answered")),
        "degenerate_then_answered": bool((rb.get("degenerate") or {}).get("answered")),
        "rewound": bool((rb.get("rewind") or {}).get("ok")),
        "needle_hit": bool((rb.get("needle") or {}).get("hit")),
        "no_failed_restore": not ck.get("checkpoint_restore_failures"),
        # a drop family: every measured turn took its checkpoint, and at least one was put back (a turn whose
        # decoded tail already is the template's form is not cut: its checkpoint is dropped, not restored); a keep
        # family takes none
        "checkpoints": (
            (ck.get("checkpoint_captures") or 0) >= n
            and ((ck.get("checkpoint_restores") or 0) >= 1 or not_put_back(rb))
            if drops
            else not ck.get("checkpoint_captures")
        ),
    }


def gate_raw_config(raw: dict, a) -> dict:
    """The resolved config ``raw`` as the gate runs it: ``a.set`` applied (a YAML value each, after resolution), then
    the gate's own pins, which no --set overrides: the seed, the bundle under test, logging and token records off, the temperature floors
    off, and ``a.n_ctx`` when given.

    The floors are pinned off because the scenarios ask for near-greedy text (temperature 1e-6) to hold two runs to
    byte-identity, and a config's floors lift every request to the floor: on qwen3.8 (0.7 and 0.7) the gate compared
    two samples and read the family's sampled collapse as a tensor-split rollback fault (2026-12-21,
    dev/llama_bindings/meta_gather/README.md). Approved by the operator the same day."""
    import yaml

    from core.config import keep_nothing

    for item in a.set or []:  # --set model.swa_full=true
        key, _, value = item.partition("=")
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    raw["model"]["seed"] = 12345
    raw["model"]["ouro_bundle"] = a.bundle
    generation = keep_nothing(raw)["generation"]
    generation["temperature_floor"] = None  # None: no floor (core/config.py)
    generation["session_temp_floor"] = None
    if a.n_ctx:
        raw["model"]["n_ctx"] = a.n_ctx
    return raw


def worker(a) -> None:
    os.chdir(LLMVP)
    sys.path.insert(0, str(LLMVP))
    import logging

    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    # resolved as LLMVP resolves a config at boot (the extends: chain, the per-machine adjustments)
    raw, _base, _overridden = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(),
        logging.getLogger("m3"),
    )
    config = Config(**gate_raw_config(raw, a))
    set_config(config)

    from core.inference import (
        _get_backend,
        refresh_context,
        run_completion,
        run_vision_completion,
    )
    from core.session_manager import SessionManager

    from inference.backends.factory import this_process_is_a_gate

    this_process_is_a_gate()
    T = 1e-6
    out: dict = {"label": a.label, "bundle": a.bundle, "config": a.config}

    async def run() -> None:
        t0 = time.monotonic()
        backend = await _get_backend()
        out["boot_s"] = round(time.monotonic() - t0, 1)

        async def comp(prompt, **kw):
            try:
                r = await run_completion(
                    prompt, max_tokens=a.max_tokens, temperature=T, **kw
                )
            except (
                Exception
            ) as exc:  # noqa: BLE001 — recorded (an OCR model looping on text, say)
                return {"error": f"{type(exc).__name__}: {exc}"}
            text = getattr(r, "text", None)
            return text if text is not None else r[0]

        out["stateless"] = [await comp(p) for p in PROMPTS]
        try:
            # EFFORTS 0 / 50 / 100 (operator 2026-12-04, dev/effort_line/EXPLAINED.md D23):
            # 0 is the off state wherever a family has one (10 and 75 both think on
            # deepseek41, hy3 and qwen38, so the closed-gate path went untested), 50 the
            # middle, 100 the top. The answers are gated across bundles as before; the
            # traces are MEASURED (reasoning tokens) and kept whole for the parent's
            # character judge (reasoning_traces, reported only).
            import core.interaction_logger as _il

            _raw: list = []
            _orig_log = _il.log_raw_generation

            def _capture(raw_text="", **kw):
                _raw.append(raw_text)
                return _orig_log(raw_text=raw_text, **kw)

            _il.log_raw_generation = _capture
            answers, traces = {}, {}
            try:
                for e in REASONING_EFFORTS:
                    _raw.clear()
                    r = await run_completion(
                        PROMPTS[1], max_tokens=a.max_tokens, temperature=T, effort=e
                    )
                    text = getattr(r, "text", None)
                    answers[f"effort {e}"] = text if text is not None else r[0]
                    traces[f"effort {e}"] = {
                        "reasoning_tokens": int(getattr(r, "reasoning_tokens", 0) or 0),
                        "generated_tokens": int(getattr(r, "generated_tokens", 0) or 0),
                        "answer_chars": len(answers[f"effort {e}"] or ""),
                        "raw": _raw[-1] if _raw else "",
                    }
            finally:
                _il.log_raw_generation = _orig_log
            out["reasoning"] = answers
            out["reasoning_traces"] = traces
        except Exception as exc:  # noqa: BLE001 — a config without effort points
            out["reasoning"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            out["grammar"] = await comp(
                "Is quartz harder than calcite? Answer and give a reason.", grammar=GBNF
            )
        except Exception as exc:  # noqa: BLE001
            out["grammar"] = {"error": f"{type(exc).__name__}: {exc}"}
        mgr = SessionManager(backend)
        info = await mgr.start_session(ttl_seconds=600)
        sess = []
        try:
            for t in TURNS:
                text, n_tok, _ = await mgr.session_turn_complete(
                    info.session_id, t, max_tokens=a.max_tokens, temperature=T
                )
                sess.append(text)
        except Exception as exc:  # noqa: BLE001
            sess.append({"error": f"{type(exc).__name__}: {exc}"})
        await mgr.end_session(info.session_id)
        out["session"] = sess
        out["rollback"] = await rollback_scenario(mgr, backend, config, a)
        try:
            s1 = await mgr.start_session(ttl_seconds=600)
            first, _n, _ = await mgr.session_turn_complete(
                s1.session_id, TURNS[0], max_tokens=a.max_tokens, temperature=T
            )
            snap = await mgr.session_snapshot(s1.session_id, "m4_snapshot")
            await mgr.end_session(s1.session_id)
            s2 = await mgr.start_session(ttl_seconds=600, from_snapshot="m4_snapshot")
            second, _n, _ = await mgr.session_turn_complete(
                s2.session_id, TURNS[1], max_tokens=a.max_tokens, temperature=T
            )
            await mgr.end_session(s2.session_id)
            purged = await mgr.purge_snapshot("m4_snapshot")
            out["snapshot"] = {
                "turns": [first, second],
                "tokens": snap.get("tokens"),
                "resident": snap.get("resident"),
                "purged": bool(purged),
            }
        except Exception as exc:  # noqa: BLE001
            out["snapshot"] = {"error": f"{type(exc).__name__}: {exc}"}
        flow = []
        for tail in FLOW_TAILS:
            try:
                r = await run_completion(
                    tail,
                    max_tokens=a.max_tokens,
                    temperature=T,
                    static_prefix=FLOW_HEAD,
                    flow_key="m4_flow",
                )
                flow.append(
                    {
                        "text": getattr(r, "text", None),
                        "cache_hit": getattr(r, "cache_hit", None),
                        "cached_prefix_tokens": getattr(
                            r, "cached_prefix_tokens", None
                        ),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                flow.append({"error": f"{type(exc).__name__}: {exc}"})
        out["flow"] = flow
        prompt, gold = needle_prompt()
        text = await comp(prompt)
        out["needle"] = {
            "text": text,
            "gold": gold,
            "hit": isinstance(text, str) and gold in text,
        }
        if config.model.mmproj_path:  # batched vision, the only vision path
            img = Path(a.image) if a.image else IMAGE
            uri = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri}},
                        {
                            "type": "text",
                            "text": "List the mineral column headers in this table.",
                        },
                    ],
                }
            ]
            try:
                v = await run_vision_completion(
                    msgs, max_tokens=a.max_tokens, temperature=T
                )
                out["vision"] = getattr(v, "text", None) or str(v)
            except Exception as exc:  # noqa: BLE001
                out["vision"] = {"error": f"{type(exc).__name__}: {exc}"}
        r = await refresh_context("m3_parity")
        out["rebuild_result"] = {
            k: r.get(k)
            for k in ("ok", "status", "mode", "reason")
            if isinstance(r, dict)
        }
        out["after_rebuild"] = await comp(PROMPTS[0])
        eng = (backend.get_health_status() or {}).get("batched_engine") or {}
        spec = eng.get("speculative") or {}
        out["stats"] = json.loads(
            json.dumps(
                {
                    "engine_steps": eng.get("engine_steps"),
                    "kv_pressure_events": eng.get("kv_pressure_events"),
                    "hybrid_refusals": eng.get("hybrid_refusals"),
                    "hybrid_scrubs": eng.get("hybrid_scrubs"),
                    "decode_failures": eng.get("decode_failures"),
                    # the turn checkpoints (design s-rollback 4.2): every scenario's, cumulative
                    **{k: eng.get(k) for k in CHECKPOINT_KEYS},
                    "speculative": {
                        k: spec.get(k)
                        for k in (
                            "enabled",
                            "drafted",
                            "accepted",
                            "verify_steps",
                            "failures",
                        )
                    },
                },
                default=str,
            )
        )
        conc = await asyncio.gather(*(comp(PROMPTS[1]) for _ in range(3)))
        out["concurrent"] = list(conc)
        out["concurrent_equal"] = (
            len({json.dumps(c, sort_keys=True) for c in conc}) == 1
        )
        h = backend.get_health_status()
        out["health"] = json.loads(
            json.dumps(
                {
                    k: h.get(k)
                    for k in (
                        "status",
                        "batched_engine",
                        "speculative",
                        "dflash",
                        "sessionStrategy",
                    )
                },
                default=str,
            )
        )
        if a.swap_to:
            import gc

            from core.inference import _get_backend as _gb
            from core.model_swap import swap_model

            # vram(): per-card MiB used (reported, not gated: the desktop holds card 0 too)
            # As the GraphQL mutation does: the live SessionManager goes to the swap (drained, shut down), and no
            # reference to the old backend survives here -- a held one keeps its native memory alive through the
            # teardown (2026-12-01: the swap back to muse then OOMed on card 0).
            backend = None
            gc.collect()
            marks = {"before": vram()}
            # swap_model points llmvp/active_config.txt at each target "so restarts agree with the swap"; this
            # harness is not a server, so the machine's pointer is put back whatever happens (2026-12-01: an
            # unrestored pointer left the dev checkout naming a scratch config, and LLMVP's tests loaded it)
            from core.config import POINTER_FILE

            pointer = POINTER_FILE.read_text() if POINTER_FILE.exists() else None
            try:
                r1 = await swap_model(a.swap_to, session_manager=mgr)
                mgr = None
                marks["there"] = vram()
                there = await comp(PROMPTS[1])
                gc.collect()
                r2 = await swap_model(a.config)
                marks["back"] = vram()
                back = await comp(PROMPTS[0])
                out["swap"] = {
                    "to": a.swap_to,
                    "ok": [bool(r1.get("ok")), bool(r2.get("ok"))],
                    "rolled_back": [r1.get("rolled_back"), r2.get("rolled_back")],
                    "there": there,
                    "back": back,
                }
            except Exception as exc:  # noqa: BLE001
                out["swap"] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                if pointer is not None:
                    POINTER_FILE.write_text(pointer)
            out["swap_vram_mib"] = marks
            backend = await _gb()
        await backend.shutdown()

    asyncio.run(run())
    # LLMVP must never load the fork (gone since 2026-12-11; two libggml copies in one process)
    out["llama_cpp_imported"] = "llama_cpp" in sys.modules
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("done", a.label)
    sys.stdout.flush()
    os._exit(0)  # skip native finalizers


SCENARIOS = [
    "stateless",
    "reasoning",
    "grammar",
    "session",
    "rollback",
    "snapshot",
    "flow",
    "needle",
    "vision",
    "after_rebuild",
    "stats",
    "concurrent",
    "swap",
]


#: the counters the functional gate needs at zero (the worker's "stats")
ZERO_STATS = (
    "kv_pressure_events",
    "hybrid_refusals",
    "decode_failures",
    "checkpoint_restore_failures",
)


def _errors(value) -> list:
    """Every {"error": ...} a scenario's record holds, however nested."""
    if isinstance(value, dict):
        if "error" in value and len(value) <= 2:
            return [value["error"]]
        return [e for v in value.values() for e in _errors(v)]
    if isinstance(value, list):
        return [e for v in value for e in _errors(v)]
    return []


def _similarity(x, y) -> float:
    return round(
        difflib.SequenceMatcher(
            None, json.dumps(x, sort_keys=True), json.dumps(y, sort_keys=True)
        ).ratio(),
        4,
    )


def functional_checks(run: dict) -> dict:
    """What one worker must show whatever its tree: no scenario failed, no KV pressure, no refusals, no decode or
    drafter failures, the needle found, the session's three turns and the snapshot purged.
    """
    stats = run.get("stats") or {}
    spec = stats.get("speculative") or {}
    snap = run.get("snapshot") or {}
    failed = {s: _errors(run.get(s)) for s in SCENARIOS if _errors(run.get(s))}
    return {
        "no_scenario_failed": not failed,
        "failed": failed,
        "zero_counters": {k: not stats.get(k) for k in ZERO_STATS},
        "no_drafter_failures": not spec.get("failures"),
        "needle_hit": bool((run.get("needle") or {}).get("hit")),
        "session_complete": len(run.get("session") or []) == 3
        and not _errors(run.get("session")),
        "snapshot_purged": bool(snap.get("purged")),
        "rollback": rollback_checks(run),
        "no_fork": not run.get("llama_cpp_imported"),
    }


def _passed(checks: dict) -> bool:
    return all(
        v if isinstance(v, bool) else all(v.values())
        for k, v in checks.items()
        if k != "failed"
    )


def compare_runs(a: dict, b: dict, same_tree: bool) -> dict:
    """The gate over two workers' records (a = --bundle, b = --against-bundle). The same tree: every sequential
    scenario byte-identical (concurrent is co-batched by timing: reported). Different trees: each side's
    functional checks; texts reported with a similarity figure."""
    present = [s for s in SCENARIOS if s in a or s in b]
    identical = {s: a.get(s) == b.get(s) for s in present}
    checks = {"bundle": functional_checks(a), "against": functional_checks(b)}
    if same_tree:
        gated = {k: v for k, v in identical.items() if k != "concurrent"}
        passed = (
            all(gated.values())
            and checks["bundle"]["no_fork"]
            and checks["against"]["no_fork"]
        )
        mode = "identical"
    else:
        gated = {}
        passed = _passed(checks["bundle"]) and _passed(checks["against"])
        mode = "functional"
    return {
        "mode": mode,
        "identical": identical,
        "similarity": {s: _similarity(a.get(s), b.get(s)) for s in present},
        "gated": sorted(gated) if same_tree else ["functional checks"],
        "checks": checks,
        "concurrent_equal": {
            "bundle": a.get("concurrent_equal"),
            "against": b.get("concurrent_equal"),
        },
        "passed": bool(passed),
    }


def tree_of(bundle: Path) -> tuple:
    """A bundle's llama.cpp: its manifest's (tree commit, patches). Two bundles with the same are the same tree
    (a toolchain or a shim rebuild); anything else, a different one."""
    try:
        m = json.loads((Path(bundle) / "manifest.json").read_text())
    except (OSError, ValueError):
        return (str(Path(bundle).resolve()),)
    return (m.get("commit"), json.dumps(m.get("patches") or [], sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--label", default="bundle", help=argparse.SUPPRESS)
    ap.add_argument(
        "--bundle",
        help="the candidate bundle (default: the machine's default bundle, ~/llmvp_backends/default "
        "or $OURO_LLAMA_BUNDLE)",
    )
    ap.add_argument(
        "--against-bundle",
        help="the trusted bundle it is gated against (default: --bundle itself, which must be byte-identical)",
    )
    ap.add_argument("--config", default="muse-glimmer-30b-cuda")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument(
        "--rollback-max-tokens",
        type=int,
        default=2048,
        help="the rollback scenario's turn budget (they think at effort 100)",
    )
    ap.add_argument(
        "--n-ctx", type=int, default=0, help="override model.n_ctx (0 = the config's)"
    )
    ap.add_argument("--out")
    ap.add_argument(
        "--only",
        nargs="?",
        const="bundle",
        choices=["bundle"],
        help="run --bundle alone, no comparison (the scenario runner)",
    )
    ap.add_argument(
        "--set",
        action="append",
        help="override a resolved config key: --set model.swa_full=true",
    )
    ap.add_argument(
        "--image", help="the vision scenario's image (default: the PTAL table)"
    )
    ap.add_argument(
        "--swap-to", help="also swap_model to this config and back (M4 gate (b))"
    )
    ap.add_argument(
        "--no-judge",
        action="store_true",
        help="skip the reasoning traces' character judge (a claude -p call)",
    )
    return ap


def main() -> None:
    a = build_parser().parse_args()
    if a.worker:
        worker(a)
        return
    sys.path.insert(0, str(LLMVP))
    from ouro_llama._lib import resolve_bundle

    bundle = resolve_bundle(a.bundle)
    against = resolve_bundle(a.against_bundle) if a.against_bundle else bundle
    out = (
        Path(a.out).expanduser()
        if a.out
        else Path.home()
        / "tmp"
        / "llama_bindings"
        / f"m3_{a.config}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    )
    out.mkdir(parents=True, exist_ok=True)
    arms = (
        [("bundle", bundle)] if a.only else [("bundle", bundle), ("against", against)]
    )
    runs = {}
    for label, path in arms:
        rec = out / f"{label}.json"
        cmd = [
            PYTHON,
            "-u",
            __file__,
            "--worker",
            "--label",
            label,
            "--bundle",
            str(path),
            "--config",
            a.config,
            "--max-tokens",
            str(a.max_tokens),
            "--rollback-max-tokens",
            str(a.rollback_max_tokens),
            "--n-ctx",
            str(a.n_ctx),
            "--out",
            str(rec),
        ]
        for item in a.set or []:
            cmd += ["--set", item]
        if a.image:
            cmd += ["--image", a.image]
        if a.swap_to:
            cmd += ["--swap-to", a.swap_to]
        print(f"== {label}: {path.name}", flush=True)
        rc = run_worker(cmd, out / f"{label}.log", REPO, worker_env())
        if rc != 0 or not rec.exists():
            raise SystemExit(
                f"{label} worker failed ({rc}); see {out / f'{label}.log'}"
            )
        runs[label] = json.loads(rec.read_text())
        print(
            json.dumps(
                {
                    label: {
                        "bundle": path.name,
                        "boot_s": runs[label].get("boot_s"),
                        "concurrent_equal": runs[label].get("concurrent_equal"),
                        "llama_cpp_imported": runs[label].get("llama_cpp_imported"),
                    }
                }
            ),
            flush=True,
        )
        if runs[label].get("llama_cpp_imported"):
            raise SystemExit(
                f"the {label} worker imported llama_cpp: a fork import is reachable in LLMVP"
            )
    if len(runs) == 2:
        same_tree = tree_of(bundle) == tree_of(against)
        summary = {
            "config": a.config,
            "bundle": str(bundle),
            "against_bundle": str(against),
            "same_tree": same_tree,
            **compare_runs(runs["bundle"], runs["against"], same_tree),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({"mode": summary["mode"], "identical": summary["identical"]}))
        if not same_tree:
            print(json.dumps({"similarity": summary["similarity"]}))
        print(
            f"--parity ({summary['mode']}) {'PASSED' if summary['passed'] else 'FAILED'}; "
            f"{out / 'summary.json'}"
        )
    base = runs.get("bundle") or next(iter(runs.values()), {})
    traces = base.get("reasoning_traces")
    if traces:
        measured = {k: v.get("reasoning_tokens") for k, v in traces.items()}
        print(json.dumps({"reasoning_tokens": measured}))
        if not a.no_judge:
            verdict = judge_character(traces, a.config)
            verdict["measured_reasoning_tokens"] = measured
            (out / "reasoning_character.json").write_text(json.dumps(verdict, indent=1))
            print(json.dumps(verdict.get("by_effort") or verdict, indent=1)[:3000])


if __name__ == "__main__":
    main()
