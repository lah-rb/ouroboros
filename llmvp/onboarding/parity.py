#!/usr/bin/env python3
"""M3's gate (PLAN.md): LLMVP's own backend, in process, on the fork and on ouro_llama over the same bundle.
2026-12-01.

One worker per binding (one binding per process), each loading the same config through LLMVP's real
LlamaCppBackend (batched engine, persona and reasoning heads, DFlash, batched vision, sessions) and running the
same scenario in order:

  stateless   two completions near-greedy (temperature 1e-6, fixed seed)
  reasoning   the same prompt at efforts 0, 50 and 100 (10 and 75 until 2026-12-04; D23). Answers gated; the
              traces measured (reasoning tokens) and, unless --no-judge, judged blind for CHARACTER by a Claude
              judge after both workers (reasoning_character.json): depth, verification, structure and focus per
              effort, so models can be compared by how they reason, not only how long
  grammar     a GBNF-constrained completion (the batched grammar path, fixed in M3)
  session     a three-turn pinned session
  vision      one image + question through batched vision
  snapshot    M4 gate (b): a session's first turn, pinned as a snapshot, the session ended, a NEW session forked
              from the snapshot (hot on resident, re-prefill otherwise) and continued; purged after
  flow        M4 gate (b): the same static_prefix + flow_key twice (the second a flow-cache hit where the config
              runs flow_kv_cache); texts and hit / cached-prefix figures
  rebuild     refresh_context (the batched context rebuild), then a completion
  stats       M4 gate (b): the engine's counters after every sequential scenario (speculative drafted / accepted /
              verify steps, engine steps, pressure, refusals), gated: deterministic up to here
  concurrent  three identical completions at once (reported only: co-batching follows timing, and the fork's
              own output moves between runs)
  swap        with --swap-to NAME: swap_model to NAME, a completion, swap back, a completion (M4 gate (b))

The fork worker runs the fork's Python with LD_LIBRARY_PATH on the bundle, so both workers compute with the same
libraries. Gate: every sequential scenario's text identical across the two.

    cd llmvp && .venv/bin/python llmvp.py --parity --bundle fork-b11372 --config muse-glimmer-30b-cuda
    cd llmvp && .venv/bin/python llmvp.py --parity --bundle moe-stream --config mimo-v2.6-pro --only ouro
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LLMVP = REPO / "llmvp"
PYTHON = LLMVP / ".venv" / "bin" / "python"
# the CUDA runtime libraries LLMVP loads (cuBLAS 12.9 here); a colon list where they are split (the 3060 box:
# ~/cuda-libs/nvidia/cublas/lib:~/cuda-libs/nvidia/cuda_runtime/lib)
CUDA_LIBS = os.environ.get("OURO_CUDA_LIBS") or str(Path.home() / "cuda-libs")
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
        r = subprocess.run(
            cmd,
            input=prompt.encode(),
            capture_output=True,
            timeout=600,
            cwd=tempfile.mkdtemp(prefix="parity_judge_"),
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


def worker(a) -> None:
    os.chdir(LLMVP)
    sys.path.insert(0, str(LLMVP))
    import logging

    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    # resolved as LLMVP resolves a config at boot (the extends: chain, cache_strategy expansion)
    raw, _base, _overridden = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(),
        logging.getLogger("m3"),
        apply_n_ctx=True,
    )
    raw.setdefault("resources", {})["decode_mode"] = "batched"
    import yaml

    for item in (
        a.set or []
    ):  # --set model.swa_full=true (a YAML value), applied after resolution
        key, _, value = item.partition("=")
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    raw["model"]["seed"] = 12345
    raw["model"]["llama_backend"] = a.binding
    if a.binding == "ouro":
        raw["model"]["ouro_bundle"] = a.bundle
    raw["logging"] = {"enabled": False}
    if a.n_ctx:
        raw["model"]["n_ctx"] = a.n_ctx
    config = Config(**raw)
    set_config(config)

    from core.inference import (
        _get_backend,
        refresh_context,
        run_completion,
        run_vision_completion,
    )
    from core.session_manager import SessionManager

    T = 1e-6
    out: dict = {"binding": a.binding, "config": a.config}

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
            # middle, 100 the top. The answers are gated across bindings as before; the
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
        if getattr(
            config.model, "mmproj_path", None
        ):  # batched vision, or the dedicated private path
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

            def vram() -> (
                list
            ):  # per-card MiB used (reported, not gated: the desktop holds card 0 too)
                try:
                    q = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=20,
                    ).stdout
                    return [int(x) for x in q.split()]
                except Exception:  # noqa: BLE001 — no nvidia-smi (the Mac)
                    return []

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
    # the ouro path must never load the fork (two libggml copies in one process)
    out["llama_cpp_imported"] = "llama_cpp" in sys.modules
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("done", a.binding)
    sys.stdout.flush()
    os._exit(0)  # skip native finalizers, as dev/batched_parity.py does


SCENARIOS = [
    "stateless",
    "reasoning",
    "grammar",
    "session",
    "snapshot",
    "flow",
    "vision",
    "after_rebuild",
    "stats",
    "concurrent",
    "swap",
]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--binding", choices=["fork", "ouro"])
    ap.add_argument("--bundle", default="fork-b11372")
    ap.add_argument("--config", default="muse-glimmer-30b-cuda")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument(
        "--n-ctx", type=int, default=0, help="override model.n_ctx (0 = the config's)"
    )
    ap.add_argument("--out")
    ap.add_argument(
        "--only", choices=["fork", "ouro"], help="run one binding (no comparison)"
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
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return
    sys.path.insert(0, str(LLMVP))
    from ouro_llama._lib import resolve_bundle

    bundle = resolve_bundle(a.bundle)
    out = (
        Path(a.out).expanduser()
        if a.out
        else Path.home()
        / "tmp"
        / "llama_bindings"
        / f"m3_{a.config}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    )
    out.mkdir(parents=True, exist_ok=True)
    cuda = str(CUDA_LIBS)
    runs = {}
    for binding in ([a.only] if a.only else ["fork", "ouro"]):
        env = dict(os.environ)
        if (
            sys.platform == "darwin"
        ):  # the fork's own override variables (Metal bundles)
            if binding == "fork":
                env["LLAMA_CPP_LIB_PATH"] = str(bundle / "lib")
                env["MTMD_CPP_LIB"] = str(bundle / "lib" / "libmtmd.dylib")
        else:
            env["LD_LIBRARY_PATH"] = (
                f"{bundle / 'lib'}:{cuda}" if binding == "fork" else cuda
            )
        rec = out / f"{binding}.json"
        cmd = [
            str(PYTHON),
            "-u",
            __file__,
            "--worker",
            "--binding",
            binding,
            "--bundle",
            str(bundle),
            "--config",
            a.config,
            "--max-tokens",
            str(a.max_tokens),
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
        print(f"== {binding}", flush=True)
        with open(out / f"{binding}.log", "w") as log:
            r = subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO)
            )
        if r.returncode != 0 or not rec.exists():
            raise SystemExit(
                f"{binding} worker failed ({r.returncode}); see {out / f'{binding}.log'}"
            )
        runs[binding] = json.loads(rec.read_text())
        print(
            json.dumps(
                {
                    binding: {
                        "boot_s": runs[binding].get("boot_s"),
                        "concurrent_equal": runs[binding].get("concurrent_equal"),
                        "llama_cpp_imported": runs[binding].get("llama_cpp_imported"),
                    }
                }
            ),
            flush=True,
        )
        if binding == "ouro" and runs[binding].get("llama_cpp_imported"):
            raise SystemExit(
                "the ouro worker imported llama_cpp: a fork import is still reachable on the ouro path"
            )
    if len(runs) == 2:
        f, o = runs["fork"], runs["ouro"]
        res = {s: f.get(s) == o.get(s) for s in SCENARIOS if s in f or s in o}
        # concurrent streams are co-batched by timing, which moves the output on the fork itself between runs
        # (a control run of the fork, 2026-12-01): reported, not gated
        gated = {k: v for k, v in res.items() if k != "concurrent"}
        summary = {
            "config": a.config,
            "bundle": str(bundle),
            "identical": res,
            "gated": sorted(gated),
            "concurrent_equal": {
                "fork": f.get("concurrent_equal"),
                "ouro": o.get("concurrent_equal"),
            },
            "passed": all(gated.values()),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary["identical"]))
        print(
            f"M3 parity {'PASSED' if summary['passed'] else 'FAILED'}; {out / 'summary.json'}"
        )
    base = runs.get("ouro") or next(iter(runs.values()), {})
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
