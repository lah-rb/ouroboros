#!/usr/bin/env python3
"""Live check of LLMVP's SHORT-WINDOW GRAFT PINS against full pins (2026-12-04). WRITTEN, NOT YET RUN.

LLMVP now builds each non-default reasoning head as a graft from the default head where it is sound
(llmvp/inference/head_graft.py; model.reasoning_head_graft, reasoning_head_graft_window): the prefix copied, the changed
tokens plus a window evaluated, the rest copied. graft_probe/RESULTS.md measured the operation with the binding's own
ops (window_probe.py, Engine.build_window). This checks LLMVP's built path end to end: a real config booted through
LLMVP's backend on one card, the pins built BOTH ways on the same band seqs by the backend's own pin function, and the
heads compared where it matters, on the logits a request sees.

For each pinned line and prompt (head + the user turn + the generation prompt at the line's effort):
  * next-token logits: max |delta logit|, KL(full || graft), argmax agreement;
  * a forced trajectory: --traj greedy tokens taken under the FULL head, forced through the grafted head, KL per step
    (mean / max), the probes' measurement;
  * the no-swap reference: the same trajectory forced through the DEFAULT head, i.e. what a graft that did nothing
    would score (the one-token graft's failure mode: it reasons like its source).
Plus the pin build time each way and the cells the grafted heads share with the default head.

Pre-registered (graft_probe/RESULTS.md): mean trajectory KL near the probes' window rows (gemma-4-12b, 4 tokens:
0.0015 on from off; gpt-oss-20b, 2 tokens: 0.0075) and under KL_OK = 0.02; first-token argmax the same on every
prompt; graft KL an order of magnitude or more under the no-swap reference.

    cd llmvp && CUDA_VISIBLE_DEVICES=0 uv run python -u ../dev/effort_line/graft_pin_check.py           # batched
    cd llmvp && CUDA_VISIBLE_DEVICES=0 uv run python -u ../dev/effort_line/graft_pin_check.py --pool    # pool (fork)
    # gpt-oss-20b has no LLMVP config; borrow the 120b one with the 20b weights (placement keys are dropped):
    cd llmvp && CUDA_VISIBLE_DEVICES=0 uv run python -u ../dev/effort_line/graft_pin_check.py \\
        --config gpt-oss-120b-a5 --gguf ~/models/moe_stream/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf --default-effort 10

Default: gemma-4-12b-3060 (its own path is the box's gemma-4-12b-it-qat weights) at default_effort 0, so the pinned
(grafted) head is the thinking head, built from the off head: the direction where the one-token graft failed (KL 0.151,
2/20 thought). The config is edited to the batched engine (the shape of every production head-swap config) with
swa_full, the head swap and the graft on. --pool checks the pool path instead, on the fork binding (ouro serves
batched only; the fork must know the architecture).
Writes dev/effort_line/graft_probe/graft_pin_check_<label>.json.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import pathlib
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent / "llmvp"
sys.path.insert(0, str(LLMVP))
sys.path.insert(0, str(HERE))

import graft_probe as gp  # noqa: E402  (PROMPTS, kl)

OUT = HERE / "graft_probe"
KL_OK = 0.02  # window_probe.py's acceptance line
# Keys a borrowed config may carry that do not fit one card or this check.
DROP_MODEL_KEYS = (
    "ctx_checkpoints", "probe_verified_n_ctx", "probe_verified_weights_bytes", "kv_preflight_gb",
    "tensor_split", "split_mode", "main_gpu", "speculative_type", "speculative_draft_model", "mmproj_path",
)  # fmt: skip

Pin = Tuple[int, List[int]]  # (band seq, head tokens)


# ── pure parts (importable, model-free) ───────────────────────────────


def compare(ref: List[np.ndarray], other: List[np.ndarray]) -> Dict[str, float]:
    """Per-step comparison of two logit sequences over the same forced tokens: step 0 is the next token after the
    turn, steps 1.. the forced trajectory."""
    kls = [gp.kl(r, o) for r, o in zip(ref, other)]
    first = np.abs(ref[0].astype(np.float64) - other[0].astype(np.float64))
    return dict(
        next_max_abs_dlogit=float(first.max()),
        next_kl=float(kls[0]),
        next_argmax_same=bool(int(np.argmax(ref[0])) == int(np.argmax(other[0]))),
        traj_kl_mean=float(np.mean(kls)),
        traj_kl_max=float(np.max(kls)),
        traj_argmax_agree=float(np.mean([int(np.argmax(r)) == int(np.argmax(o)) for r, o in zip(ref, other)])),
    )  # fmt: skip


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Across prompts: the graft against the full head, beside the no-swap reference."""

    def col(arm: str, k: str) -> List[float]:
        return [r[arm][k] for r in rows]

    out: Dict[str, Any] = {}
    for arm in ("graft", "no_swap"):
        out[arm] = dict(
            next_max_abs_dlogit_max=max(col(arm, "next_max_abs_dlogit")),
            next_kl_mean=float(np.mean(col(arm, "next_kl"))),
            next_argmax_same=f"{sum(col(arm, 'next_argmax_same'))}/{len(rows)}",
            traj_kl_mean=float(np.mean(col(arm, "traj_kl_mean"))),
            traj_kl_max=max(col(arm, "traj_kl_max")),
        )
    g, n = out["graft"]["traj_kl_mean"], out["no_swap"]["traj_kl_mean"]
    out["verdict"] = dict(
        graft_under_kl_ok=g < KL_OK,
        first_token_argmax_all_same=all(col("graft", "next_argmax_same")),
        no_swap_over_graft=(n / g) if g > 0 else float("inf"),
    )
    return out


# ── against the live context ──────────────────────────────────────────


def last_logits(llama: Any) -> np.ndarray:
    """The logits of the last evaluated token, read from the context (not llama.scores, whose row layout depends on
    logits_all and the binding)."""
    p = llama._ctx.get_logits_ith(-1)
    try:
        arr = np.ctypeslib.as_array(p, shape=(llama._n_vocab,))
    except TypeError:
        arr = np.ctypeslib.as_array(
            ctypes.cast(p, ctypes.POINTER(ctypes.c_float)), shape=(llama._n_vocab,)
        )
    return np.array(arr, dtype=np.float32)


def run_turns(
    llama: Any,
    pins: Dict[str, Pin],
    turns: Dict[str, List[List[int]]],
    n_traj: int,
    forced: Optional[Dict[str, List[List[int]]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """For each line's pin and each of its turns: fork the pin onto seq 0 (the turn-0 install), eval the turn, take
    the next-token logits, then ``n_traj`` steps, greedy (``forced`` None) or forcing ``forced[line][i]``. Leaves seq 0
    empty. Must run on the thread that owns the context."""
    from inference.llama_compat import soft_reset

    ctx = llama._ctx
    out: Dict[str, List[Dict[str, Any]]] = {}
    for line, (seq, head) in pins.items():
        rows = []
        for ti, turn in enumerate(turns[line]):
            ctx.memory_seq_rm(0, 0, -1)
            ctx.memory_seq_cp(seq, 0, -1, -1)
            soft_reset(llama)
            llama.input_ids[: len(head)] = np.array(head, dtype=np.intc)
            llama.n_tokens = len(head)
            llama.eval(turn)
            steps, toks = [last_logits(llama)], []
            for i in range(n_traj):
                t = (
                    int(np.argmax(steps[-1]))
                    if forced is None
                    else int(forced[line][ti][i])
                )
                toks.append(t)
                llama.eval([t])
                steps.append(last_logits(llama))
            rows.append(dict(logits=steps, tokens=toks))
        out[line] = rows
    ctx.memory_seq_rm(0, 0, -1)
    soft_reset(llama)
    return out


def _pins_pool(backend: Any, inst: Any) -> Tuple[Dict[str, Pin], Pin]:
    from inference.seq_layout import SEQ_STATIC

    pins = {
        line: (inst._reasoning_seqs[line], list(inst._reasoning_head_tokens[line]))
        for line in backend._reasoning_pins
        if line in getattr(inst, "_reasoning_seqs", {})
    }
    return pins, (SEQ_STATIC, list(inst._static_tokens))


def _pins_batched(backend: Any) -> Tuple[Dict[str, Pin], Pin]:
    eng = backend._engine
    pins = {line: (h.seq, list(h.tokens)) for line, h in eng._reasoning_heads.items()}
    d = eng._persona_heads["default"]
    return pins, (d.seq, list(d.tokens))


def build_turns(backend: Any, n_prompts: int) -> Dict[str, List[List[int]]]:
    """Per pinned line: each prompt's user turn plus the generation prompt at the line's effort (the gate agreeing
    with the head, as in a stateless completion), tokenized the way production tokenizes segments.
    """
    from formats.registry import get_renderer
    from inference.tokenizer import get_cached_tokenizer, tokenize_segments

    mcfg = backend.config.model
    r = get_renderer(mcfg.family).for_config(mcfg)
    tok = get_cached_tokenizer()
    return {
        line: [
            tokenize_segments(
                tok,
                list(r.render_user_segments(q))
                + list(r.render_generation_prompt_segments(effort=at)),
            )
            for q, _ref in gp.PROMPTS[:n_prompts]
        ]
        for line, at in backend._reasoning_pins.items()
    }


def check(
    backend: Any, turns: Dict[str, List[List[int]]], n_traj: int
) -> Dict[str, Any]:
    """Build the pins full, then by graft (the production end state), with the backend's own pin function; run the
    same turns and forced trajectories through each; compare. Runs on the thread that owns the context.
    """
    from inference.head_graft import plan_graft

    mcfg = backend.config.model
    batched = backend._decode_mode == "batched"
    llama = backend._primary_instance

    def pin(graft: bool) -> Tuple[Dict[str, Pin], Pin, float]:
        mcfg.reasoning_head_graft = graft
        t0 = time.perf_counter()
        if batched:
            heads, reasoning = backend._pin_batched_heads()
            backend._engine._persona_heads, backend._engine._reasoning_heads = (
                heads,
                reasoning,
            )
            pins, default = _pins_batched(backend)
        else:
            backend._pin_reasoning_heads(llama)
            pins, default = _pins_pool(backend, llama)
        return pins, default, time.perf_counter() - t0

    pins_full, default, full_s = pin(False)
    if not pins_full:
        raise RuntimeError(
            "no reasoning heads pinned: is reasoning_head_swap on and the family's head dialled?"
        )
    full = run_turns(llama, pins_full, turns, n_traj)
    forced = {line: [row["tokens"] for row in rows] for line, rows in full.items()}
    no_swap = run_turns(
        llama, {line: default for line in pins_full}, turns, n_traj, forced
    )
    pins_graft, _default, graft_s = pin(True)
    graft = run_turns(llama, pins_graft, turns, n_traj, forced)

    window = backend._reasoning_graft_window()
    kv_bpt = getattr(mcfg, "kv_bytes_per_token_measured", None)
    lines = {}
    for line, (_seq, head) in pins_full.items():
        plan = plan_graft(default[1], head, window)
        rows = [
            dict(
                prompt=pi,
                graft=compare(full[line][pi]["logits"], graft[line][pi]["logits"]),
                no_swap=compare(full[line][pi]["logits"], no_swap[line][pi]["logits"]),
            )
            for pi in range(len(turns[line]))
        ]
        lines[line] = dict(
            effort=backend._reasoning_pins[line],
            head_tokens=len(head),
            plan=None if isinstance(plan, str) else dict(p0=plan.p0, p1=plan.p1, q=plan.q, shared=plan.shared),
            full_build_reason=plan if isinstance(plan, str) else None,
            shared_bytes_est=(plan.shared * kv_bpt) if kv_bpt and not isinstance(plan, str) else None,
            summary=summarize(rows),
            rows=rows,
        )  # fmt: skip
    return dict(
        decode_mode=backend._decode_mode,
        family=mcfg.family,
        default_line=backend._reasoning_default_line,
        default_head_tokens=len(default[1]),
        window=window,
        graft_refusal=backend._reasoning_graft_refusal(llama),
        pin_seconds=dict(full=full_s, graft=graft_s),
        n_prompts=len(next(iter(turns.values()), [])),
        n_traj=n_traj,
        lines=lines,
    )


# ── boot ──────────────────────────────────────────────────────────────


def load_config(
    name: str,
    gguf: Optional[str],
    batched: bool,
    default_effort: int,
    window: int,
    n_ctx: int,
):
    """The named config, edited for this check BEFORE its cache strategy expands (expansion writes the strategy's
    model keys), then resolved and installed as the process config. The session probe's recipe.
    """
    import yaml

    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    src = pathlib.Path(resolve_config_path(name)).resolve()
    doc = yaml.safe_load(src.read_text())
    doc["cache_strategy"] = "batched" if batched else "resident"
    m = doc.setdefault("model", {})
    for k in DROP_MODEL_KEYS:
        m.pop(k, None)
    m.update(
        n_ctx=n_ctx, reasoning_head_swap=True, reasoning_head_graft=True, reasoning_head_graft_window=window,
        default_effort=default_effort, thinking="per_request", flow_kv_cache=False, seed=1234, swa_full=True,
    )  # fmt: skip
    if gguf:
        m["path"] = str(pathlib.Path(gguf).expanduser())
    if not batched:
        doc.setdefault("resources", {})[
            "max_concurrent_requests"
        ] = 1  # one pool instance
        m["llama_backend"] = "fork"  # ouro serves decode_mode batched only
    doc["logging"] = {"enabled": False}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump(doc, fh)
        tmp = pathlib.Path(fh.name)
    try:
        raw, _b, _o = _resolve_raw_config(
            tmp, logging.getLogger("graft_pin_check"), apply_n_ctx=True
        )
    finally:
        tmp.unlink()
    set_config(Config(**raw))


async def amain(a: argparse.Namespace) -> Dict[str, Any]:
    from core.inference import _get_backend

    load_config(a.config, a.gguf, not a.pool, a.default_effort, a.window, a.n_ctx)
    backend = await _get_backend()
    try:
        turns = build_turns(backend, a.prompts)
        if backend._decode_mode == "batched":
            # the decode thread owns the context: run there, between steps (no stream is live)
            return backend._engine.control(
                lambda: check(backend, turns, a.traj)
            ).result(timeout=3600)
        return check(backend, turns, a.traj)
    finally:
        await backend.shutdown()


def main(argv: Optional[List[str]] = None) -> None:
    import asyncio

    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--config", default="gemma-4-12b-3060")
    ap.add_argument(
        "--gguf", default=None, help="weights to load instead of the config's own"
    )
    ap.add_argument(
        "--pool", action="store_true", help="the pool path's pins (default: batched)"
    )
    ap.add_argument("--default-effort", type=int, default=0)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--n-ctx", type=int, default=16384)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--traj", type=int, default=32)
    ap.add_argument("--label", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    os.chdir(LLMVP)  # config resolution and the persona paths are relative to llmvp/
    res = asyncio.run(amain(a))
    label = a.label or f"{a.config}_{'pool' if a.pool else 'batched'}_w{a.window}"
    path = OUT / f"graft_pin_check_{label}.json"
    path.write_text(json.dumps(res, indent=1))
    for line, d in res["lines"].items():
        s = d["summary"]
        print(
            f"{line!r} (effort {d['effort']}, {d['head_tokens']} tok, plan {d['plan']}): "
            f"graft traj KL {s['graft']['traj_kl_mean']:.4f} (max {s['graft']['traj_kl_max']:.4f}), "
            f"next max|dlogit| {s['graft']['next_max_abs_dlogit_max']:.3f}, argmax {s['graft']['next_argmax_same']}; "
            f"no-swap traj KL {s['no_swap']['traj_kl_mean']:.4f}; verdict {s['verdict']}",
            flush=True,
        )
    print(f"pins built in {res['pin_seconds']} s; wrote {path}", flush=True)


if __name__ == "__main__":
    main()
