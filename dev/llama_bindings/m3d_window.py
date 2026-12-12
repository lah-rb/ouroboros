#!/usr/bin/env python3
"""M3d's probe: batched decode on WINDOWED sliding-window caches (cache_strategy: windowed_batched, swa_full
false; operator 2026-12-01: "Build it to keep the sliding-window caches"). 2026-12-01.

A windowed cache keeps each seq's last n_swa positions and gives a cell away (to any seq) as soon as it leaves
its seq's window, so the danger is one seq attending to cells another seq took. This probe drives exactly that:
prompts far longer than the window, several seats at once (the cache wraps and cells move between seqs), KV
pressure (the rollback path), and a full-replay session. Every prompt carries a needle (a code word asked back
from early in a long registry) so a corrupted window shows as a wrong answer, not just a different text.

  sequential   N needle prompts one at a time
  concurrent   the same N prompts, `--conc` at once (co-batched; texts may move with timing, answers must not)
  session      a three-turn full-replay session: a registry, then two needles asked back from it

One worker per arm (one bundle per process), LLMVP's real backend in process, as llmvp/onboarding/parity.py (llmvp.py --parity)
does. The reference arm is the full profile on full-size caches (--set model.swa_full=true ...). On ouro_llama only
since 2026-12-11 (the fork, and the --binding switch, left LLMVP that day).

    python dev/llama_bindings/m3d_window.py --config gemma-4-12b-3060 --label windowed \\
        --set resources.max_concurrent_requests=3 --n-ctx 16384
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LLMVP = REPO / "llmvp"
PYTHON = LLMVP / ".venv" / "bin" / "python"
CUDA_LIBS = os.environ.get("OURO_CUDA_LIBS") or str(Path.home() / "cuda-libs")

WORDS = [
    "amber",
    "basalt",
    "cobalt",
    "dune",
    "ember",
    "fjord",
    "garnet",
    "heron",
    "indigo",
    "jasper",
    "kestrel",
    "lichen",
    "marble",
    "nimbus",
    "onyx",
    "pumice",
    "quartz",
    "raven",
    "slate",
    "tundra",
    "umber",
    "vesper",
    "willow",
    "xenon",
    "yarrow",
    "zircon",
]


def registry(seed: int, n_lines: int) -> tuple[list[str], dict[str, str]]:
    rng = random.Random(seed)
    lines, codes = [], {}
    for i in range(1, n_lines + 1):
        sid = f"S-{seed:02d}{i:03d}"
        code = f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randint(10, 99)}"
        drawer = f"D-{rng.randint(1, 60)}"
        lines.append(
            f"Sample {sid} is stored in drawer {drawer} with code word {code}."
        )
        codes[sid] = code
    return lines, codes


def needle_prompt(seed: int, n_lines: int, ask_at: int) -> tuple[str, str]:
    lines, codes = registry(seed, n_lines)
    sid = f"S-{seed:02d}{ask_at:03d}"
    prompt = (
        "Below is a sample registry.\n\n"
        + "\n".join(lines)
        + f"\n\nWhat is the code word for sample {sid}? Reply with the code word only."
    )
    return prompt, codes[sid]


def hit(text, gold: str) -> bool:
    return isinstance(text, str) and gold in text


def worker(a) -> None:
    os.chdir(LLMVP)
    sys.path.insert(0, str(LLMVP))
    import logging

    import yaml

    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    raw, _b, _o = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(),
        logging.getLogger("m3d"),
        apply_n_ctx=True,
    )
    raw.setdefault("resources", {})["decode_mode"] = "batched"
    for item in a.set or []:
        key, _, value = item.partition("=")
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    raw["model"]["seed"] = 12345
    raw["model"]["ouro_bundle"] = a.bundle
    raw["logging"] = {"enabled": False}
    if a.n_ctx:
        raw["model"]["n_ctx"] = a.n_ctx
    config = Config(**raw)
    set_config(config)

    from core.inference import _get_backend, run_completion
    from core.session_manager import SessionManager

    T = 1e-6
    out: dict = {
        "bundle": a.bundle,
        "label": a.label,
        "config": a.config,
        "set": a.set or [],
        "n_ctx": config.model.n_ctx,
        "swa_full": config.model.swa_full,
        "hybrid_batched": config.model.hybrid_batched,
    }
    # needles asked from the first tenth of the registry: far outside the window by the question
    items = [
        needle_prompt(seed, a.lines, 3 + (seed * 7) % max(1, a.lines // 10))
        for seed in range(1, a.n + 1)
    ]

    async def comp(prompt):
        try:
            r = await run_completion(prompt, max_tokens=a.max_tokens, temperature=T)
        except Exception as exc:  # noqa: BLE001 — recorded
            return {"error": f"{type(exc).__name__}: {exc}"}
        text = getattr(r, "text", None)
        return text if text is not None else r[0]

    async def run() -> None:
        t0 = time.monotonic()
        backend = await _get_backend()
        out["boot_s"] = round(time.monotonic() - t0, 1)
        tok = backend._primary_instance
        out["prompt_tokens"] = [
            len(tok.tokenize(p.encode(), add_bos=False, special=False))
            for p, _ in items
        ]
        try:
            out["n_swa"] = tok._model.n_swa()
        except Exception:  # noqa: BLE001
            out["n_swa"] = None

        t = time.monotonic()
        seq = [await comp(p) for p, _ in items]
        out["sequential"] = [
            {"text": s, "gold": g, "hit": hit(s, g)} for s, (_, g) in zip(seq, items)
        ]
        out["sequential_s"] = round(time.monotonic() - t, 1)

        t = time.monotonic()
        conc = []
        for i in range(0, len(items), a.conc):
            conc += await asyncio.gather(*(comp(p) for p, _ in items[i : i + a.conc]))
        out["concurrent"] = [
            {"text": c, "gold": g, "hit": hit(c, g)} for c, (_, g) in zip(conc, items)
        ]
        out["concurrent_s"] = round(time.monotonic() - t, 1)
        out["concurrent_equals_sequential"] = [c == s for c, s in zip(conc, seq)]

        # a full-replay session: the registry in turn one, needles asked back in turns two and three
        lines, codes = registry(99, a.lines)
        asks = [f"S-99{(a.lines // 20):03d}", f"S-99{(a.lines // 7):03d}"]
        turns = [
            "Here is a sample registry. Read it and reply 'ready'.\n\n"
            + "\n".join(lines)
        ] + [
            f"What is the code word for sample {sid}? Reply with the code word only."
            for sid in asks
        ]
        mgr = SessionManager(backend)
        info = await mgr.start_session(ttl_seconds=900)
        sess = []
        try:
            for turn in turns:
                text, _n, _ = await mgr.session_turn_complete(
                    info.session_id, turn, max_tokens=a.max_tokens, temperature=T
                )
                sess.append(text)
        except Exception as exc:  # noqa: BLE001
            sess.append({"error": f"{type(exc).__name__}: {exc}"})
        await mgr.end_session(info.session_id)
        out["session"] = sess
        out["session_hits"] = [hit(s, codes[sid]) for s, sid in zip(sess[1:], asks)]

        h = backend.get_health_status()
        be = h.get("batched_engine") or {}
        out["engine"] = json.loads(json.dumps(be, default=str))
        await backend.shutdown()

    asyncio.run(run())
    out["llama_cpp_imported"] = "llama_cpp" in sys.modules
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("done", a.label)
    sys.stdout.flush()
    os._exit(0)


def summarize(rec: dict) -> dict:
    eng = rec.get("engine") or {}
    pick = {
        k: v
        for k, v in eng.items()
        if re.search(r"pressure|scrub|refus|seats|n_seq|steps", k)
    }
    return {
        "label": rec["label"],
        "bundle": rec.get("bundle"),
        "n_ctx": rec["n_ctx"],
        "swa_full": rec["swa_full"],
        "n_swa": rec.get("n_swa"),
        "prompt_tokens": rec.get("prompt_tokens"),
        "sequential_hits": sum(x["hit"] for x in rec["sequential"]),
        "n": len(rec["sequential"]),
        "concurrent_hits": sum(x["hit"] for x in rec["concurrent"]),
        "concurrent_equals_sequential": sum(rec["concurrent_equals_sequential"]),
        "session_hits": rec["session_hits"],
        "seconds": [rec["sequential_s"], rec["concurrent_s"]],
        "engine": pick,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--bundle", help="default: the machine's default bundle")
    ap.add_argument("--config", default="gemma-4-12b-3060")
    ap.add_argument("--label", default="windowed")
    ap.add_argument("--n", type=int, default=6, help="needle prompts")
    ap.add_argument(
        "--lines",
        type=int,
        default=200,
        help="registry lines a prompt (~22 tokens each)",
    )
    ap.add_argument("--conc", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--n-ctx", type=int, default=0)
    ap.add_argument("--set", action="append")
    ap.add_argument("--out")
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
        else Path.home() / "tmp" / "llama_bindings" / "m3d"
    )
    out.mkdir(parents=True, exist_ok=True)
    rec = out / f"{a.label}.json"
    env = dict(os.environ)
    if sys.platform != "darwin":
        env["LD_LIBRARY_PATH"] = str(CUDA_LIBS)
    cmd = [
        str(PYTHON),
        "-u",
        __file__,
        "--worker",
        "--bundle",
        str(bundle),
        "--config",
        a.config,
        "--label",
        a.label,
        "--n",
        str(a.n),
        "--lines",
        str(a.lines),
        "--conc",
        str(a.conc),
        "--max-tokens",
        str(a.max_tokens),
        "--n-ctx",
        str(a.n_ctx),
        "--out",
        str(rec),
    ]
    for item in a.set or []:
        cmd += ["--set", item]
    with open(out / f"{a.label}.log", "w") as log:
        r = subprocess.run(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO)
        )
    if r.returncode != 0 or not rec.exists():
        raise SystemExit(
            f"worker failed ({r.returncode}); see {out / f'{a.label}.log'}"
        )
    print(json.dumps(summarize(json.loads(rec.read_text()))))


if __name__ == "__main__":
    main()
