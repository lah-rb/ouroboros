#!/usr/bin/env python3
"""M3's gate (PLAN.md): LLMVP's own backend, in process, on the fork and on ouro_llama over the same bundle.
2026-12-01.

One worker per binding (one binding per process), each loading the same config through LLMVP's real
LlamaCppBackend (batched engine, persona and reasoning heads, DFlash, batched vision, sessions) and running the
same scenario in order:

  stateless   two completions near-greedy (temperature 1e-6, fixed seed)
  reasoning   the same prompt at reasoning "low" and "high" (the head swap)
  grammar     a GBNF-constrained completion (the batched grammar path, fixed in M3)
  session     a three-turn pinned session
  vision      one image + question through batched vision
  rebuild     refresh_context (the batched context rebuild), then a completion
  concurrent  three identical completions at once (reported only: co-batching follows timing, and the fork's
              own output moves between runs)

The fork worker runs the fork's Python with LD_LIBRARY_PATH on the bundle, so both workers compute with the same
libraries. Gate: every sequential scenario's text identical across the two.

    python dev/llama_bindings/m3_parity.py --bundle fork-b11372 --config muse-glimmer-30b-cuda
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
CUDA_LIBS = Path.home() / "cuda-libs"
IMAGE = REPO / "dev" / "extraction_gate_calibration" / "evidence" / "ptal_probe.png"

PROMPTS = [
    "List the first eight prime numbers, then explain in two sentences why the sieve of Eratosthenes terminates.",
    "Name three minerals that contain iron and give one property of each.",
]
TURNS = ["Name three noble gases.", "Which of those has the lowest atomic number?",
         "Use that element's name in one figurative sentence."]
GBNF = r'''root ::= answer " because " reason "."
answer ::= "yes" | "no"
reason ::= [a-z] [a-z ]+'''


def worker(a) -> None:
    os.chdir(LLMVP)
    sys.path.insert(0, str(LLMVP))
    import logging

    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    # resolved as LLMVP resolves a config at boot (the extends: chain, cache_strategy expansion)
    raw, _base, _overridden = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(), logging.getLogger("m3"), apply_n_ctx=True
    )
    raw.setdefault("resources", {})["decode_mode"] = "batched"
    import yaml

    for item in a.set or []:  # --set model.swa_full=true (a YAML value), applied after resolution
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

    from core.inference import _get_backend, refresh_context, run_completion, run_vision_completion
    from core.session_manager import SessionManager

    T = 1e-6
    out: dict = {"binding": a.binding, "config": a.config}

    async def run() -> None:
        t0 = time.monotonic()
        backend = await _get_backend()
        out["boot_s"] = round(time.monotonic() - t0, 1)

        async def comp(prompt, **kw):
            try:
                r = await run_completion(prompt, max_tokens=a.max_tokens, temperature=T, **kw)
            except Exception as exc:  # noqa: BLE001 — recorded (an OCR model looping on text, say)
                return {"error": f"{type(exc).__name__}: {exc}"}
            text = getattr(r, "text", None)
            return text if text is not None else r[0]

        out["stateless"] = [await comp(p) for p in PROMPTS]
        try:
            out["reasoning"] = {lv: await comp(PROMPTS[1], reasoning=lv) for lv in ("low", "high")}
        except Exception as exc:  # noqa: BLE001 — a config without levels
            out["reasoning"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            out["grammar"] = await comp("Is quartz harder than calcite? Answer and give a reason.", grammar=GBNF)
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
        if getattr(config.model, "mmproj_path", None):  # batched vision, or the dedicated private path
            img = Path(a.image) if a.image else IMAGE
            uri = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()
            msgs = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": "List the mineral column headers in this table."}]}]
            try:
                v = await run_vision_completion(msgs, max_tokens=a.max_tokens, temperature=T)
                out["vision"] = getattr(v, "text", None) or str(v)
            except Exception as exc:  # noqa: BLE001
                out["vision"] = {"error": f"{type(exc).__name__}: {exc}"}
        r = await refresh_context("m3_parity")
        out["rebuild_result"] = {k: r.get(k) for k in ("ok", "status", "mode", "reason") if isinstance(r, dict)}
        out["after_rebuild"] = await comp(PROMPTS[0])
        conc = await asyncio.gather(*(comp(PROMPTS[1]) for _ in range(3)))
        out["concurrent"] = list(conc)
        out["concurrent_equal"] = len({json.dumps(c, sort_keys=True) for c in conc}) == 1
        h = backend.get_health_status()
        out["health"] = json.loads(json.dumps({k: h.get(k) for k in ("status", "batched_engine", "speculative",
                                                                    "dflash", "sessionStrategy")}, default=str))
        await backend.shutdown()

    asyncio.run(run())
    # the ouro path must never load the fork (two libggml copies in one process)
    out["llama_cpp_imported"] = "llama_cpp" in sys.modules
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("done", a.binding)
    sys.stdout.flush()
    os._exit(0)  # skip native finalizers, as dev/batched_parity.py does


SCENARIOS = ["stateless", "reasoning", "grammar", "session", "vision", "after_rebuild", "concurrent"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--binding", choices=["fork", "ouro"])
    ap.add_argument("--bundle", default="fork-b11372")
    ap.add_argument("--config", default="muse-glimmer-30b-cuda")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--n-ctx", type=int, default=0, help="override model.n_ctx (0 = the config's)")
    ap.add_argument("--out")
    ap.add_argument("--only", choices=["fork", "ouro"], help="run one binding (no comparison)")
    ap.add_argument("--set", action="append", help="override a resolved config key: --set model.swa_full=true")
    ap.add_argument("--image", help="the vision scenario's image (default: the PTAL table)")
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return
    sys.path.insert(0, str(LLMVP))
    from ouro_llama._lib import resolve_bundle

    bundle = resolve_bundle(a.bundle)
    out = Path(a.out).expanduser() if a.out else \
        Path.home() / "tmp" / "llama_bindings" / f"m3_{a.config}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    cuda = str(CUDA_LIBS)
    runs = {}
    for binding in ([a.only] if a.only else ["fork", "ouro"]):
        env = dict(os.environ)
        if sys.platform == "darwin":  # the fork's own override variables (Metal bundles)
            if binding == "fork":
                env["LLAMA_CPP_LIB_PATH"] = str(bundle / "lib")
                env["MTMD_CPP_LIB"] = str(bundle / "lib" / "libmtmd.dylib")
        else:
            env["LD_LIBRARY_PATH"] = f"{bundle / 'lib'}:{cuda}" if binding == "fork" else cuda
        rec = out / f"{binding}.json"
        cmd = [str(PYTHON), "-u", __file__, "--worker", "--binding", binding, "--bundle", str(bundle),
               "--config", a.config, "--max-tokens", str(a.max_tokens), "--n-ctx", str(a.n_ctx), "--out", str(rec)]
        for item in a.set or []:
            cmd += ["--set", item]
        if a.image:
            cmd += ["--image", a.image]
        print(f"== {binding}", flush=True)
        with open(out / f"{binding}.log", "w") as log:
            r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
        if r.returncode != 0 or not rec.exists():
            raise SystemExit(f"{binding} worker failed ({r.returncode}); see {out / f'{binding}.log'}")
        runs[binding] = json.loads(rec.read_text())
        print(json.dumps({binding: {"boot_s": runs[binding].get("boot_s"),
                                    "concurrent_equal": runs[binding].get("concurrent_equal"),
                                    "llama_cpp_imported": runs[binding].get("llama_cpp_imported")}}), flush=True)
        if binding == "ouro" and runs[binding].get("llama_cpp_imported"):
            raise SystemExit("the ouro worker imported llama_cpp: a fork import is still reachable on the ouro path")
    if len(runs) == 2:
        f, o = runs["fork"], runs["ouro"]
        res = {s: f.get(s) == o.get(s) for s in SCENARIOS if s in f or s in o}
        # concurrent streams are co-batched by timing, which moves the output on the fork itself between runs
        # (a control run of the fork, 2026-12-01): reported, not gated
        gated = {k: v for k, v in res.items() if k != "concurrent"}
        summary = {"config": a.config, "bundle": str(bundle), "identical": res, "gated": sorted(gated),
                   "concurrent_equal": {"fork": f.get("concurrent_equal"), "ouro": o.get("concurrent_equal")},
                   "passed": all(gated.values())}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary["identical"]))
        print(f"M3 parity {'PASSED' if summary['passed'] else 'FAILED'}; {out / 'summary.json'}")


if __name__ == "__main__":
    main()
