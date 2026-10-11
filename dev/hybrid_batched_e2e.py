"""End-to-end check for hybrid batched (dev/caching/HYBRID.md §4) through the in-process
backend on a real model -- CPU by default (--gpu on a borrowed host).
One mode per PROCESS (clean global config), like dev/batched_parity.py:
  pool    --streams 1              baseline (Llama.generate path)
  batched --streams 1 / 3          the restricted profile; W=3 = three identical
                                   concurrent streams (isolation)
  batched --streams 2 --session-turns 3   full-replay sessions on seats
Prints one JSON object."""
import argparse, asyncio, json, os, sys, tempfile, time

LLMVP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llmvp")
PROMPT = ("List the first eight prime numbers, then explain in two sentences why "
          "the sieve of Eratosthenes terminates.")
TURNS = ["Name three noble gases.", "Which of those has the lowest atomic number?",
         "Use that element's name in one figurative sentence."]

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["pool", "batched"], required=True)
ap.add_argument("--streams", type=int, default=1)
ap.add_argument("--session-turns", type=int, default=0)
ap.add_argument("--max-tokens", type=int, default=64)
ap.add_argument("--model", default=os.path.expanduser(
    "~/models/unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf"))
ap.add_argument("--base-config", default="configs/qwen3.5-9b-3060.yaml",
                help="family / sampling / persona source; the model path is replaced")
ap.add_argument("--gpu", action="store_true", help="offload every layer (a borrowed host)")
ap.add_argument("--n-ctx", type=int, default=16384)
a = ap.parse_args()
os.chdir(LLMVP); sys.path.insert(0, LLMVP)
import yaml
from core.config import Config, set_config
raw = yaml.safe_load(open(a.base_config))
m = raw["model"]
name = "hybrid-e2e-" + os.path.splitext(os.path.basename(a.model))[0]
m.update(name=name, path=a.model, n_ctx=a.n_ctx, n_gpu_layers=-1 if a.gpu else 0,
         seed=12345, kv_unified=True, n_batch=512)
m.pop("kv_bytes_per_token_measured", None)
if a.mode == "batched":
    m["hybrid_batched"] = True
raw["generation"].update(temperature_floor=0.0, session_temp_floor=0.0, degen_retry_enabled=False)
raw["knowledge"]["tokens_bin"] = os.path.join(tempfile.gettempdir(), name + ".tokens.bin")
raw["resources"].update(decode_mode=a.mode, max_concurrent_requests=a.streams if a.mode == "batched" else 1)
raw["logging"] = {"enabled": False}
set_config(Config(**raw))
from core.inference import _get_backend, run_completion

async def run():
    t0 = time.monotonic()
    backend = await _get_backend()
    out = {"mode": a.mode, "streams": a.streams, "boot_s": round(time.monotonic() - t0, 1)}
    if a.session_turns:
        from core.session_manager import SessionManager
        mgr = SessionManager(backend)
        async def sess(i):
            info = await mgr.start_session(ttl_seconds=600)
            tr = []
            for t in range(a.session_turns):
                text, n, _ = await mgr.session_turn_complete(info.session_id, TURNS[t % 3],
                                                             max_tokens=a.max_tokens, temperature=1e-6)
                tr.append({"turn": t, "tokens": n, "text": text[:160]})
            await mgr.end_session(info.session_id)
            return tr
        out["sessions"] = await asyncio.gather(*(sess(i) for i in range(a.streams)))
    else:
        async def one(i):
            o = await run_completion(PROMPT, max_tokens=a.max_tokens, temperature=1e-6)
            return {"text": o.text, "tokens": o.tokens_generated}
        out["results"] = await asyncio.gather(*(one(i) for i in range(a.streams)))
    h = backend.get_health_status() if hasattr(backend, "get_health_status") else {}
    if hasattr(h, "__await__"):
        h = await h
    eng = getattr(backend, "_engine", None)
    if eng is not None:
        eh = eng.health()
        out["engine"] = {k: eh.get(k) for k in ("memory_profile", "hybrid_refusals", "hybrid_scrubs",
                                                "kv_pressure_events", "seq_conflicts", "decode_failures")}
    out["resident_active"] = getattr(backend, "_resident_active", None)
    print("RESULT " + json.dumps(out), flush=True)
asyncio.run(run())
os._exit(0)
