"""Configuration bench for the GRPO stage (§30h; operator 2026-11-08: stage 3 is "by far the slowest stage" a step and
was never optimised). r53's step ran a ~220-token prompt once per sample of its group of 8 in each of three model passes
(the sampling prefill, the reference pass, the policy's forward + backward) for completions of ~4 tokens. The variants
remove that duplication -- C one prefill a prompt for sampling (train_grpo.sample_shared), D one prompt pass a group
for the reference and the policy (train_grpo.group_logprobs), E both, at micro-batches of 8 / 16 / 32 groups -- beside
A (r53 as it ran: --micro 16 --gen-chunk 8) and B (the defaults). Every variant rebuilds r53's own population and
stream from its run.json, so each step draws the same prompts in every variant, runs N steps with the real optimiser
(no evals, no saves) and reports the wall split (t_gen / t_ref / t_pol / other), the peak memory, the reward and the
signal. The exactness block first: on one batch sampled by the old path, the grouped path's lp / lp_ref / loss and
LoRA gradient against the per-completion path's, and greedy decoding's agreement between generate and the shared
prefill on held prompts. --sweep runs E at other batch sizes (prompts an hour: a design read for r54, not a speed-up).
Each block runs in its own process: an out-of-memory in one variant leaves the card's context unusable for the next
(the 11:36 run died of an illegal memory access on the variant after B's OOM), so the parent only orchestrates.

    ./.venv/bin/python bench_grpo.py --device cuda:1 --steps 20 --variants A,B,C,D,E,E128,E256 --sweep 64,128
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_grpo as T  # noqa: E402

RUN = os.path.expanduser("~/models/rock-olmo/p30g-c7-xml8-r53-s3/run.json")
VARIANTS = {
    "A": dict(shared_prefill=False, grouped_logprobs=False, micro=16, gen_chunk=8, note="r53 as run: --micro 16 --gen-chunk 8"),
    "B": dict(shared_prefill=False, grouped_logprobs=False, micro=32, gen_chunk=16, note="the defaults"),
    "C": dict(shared_prefill=True, grouped_logprobs=False, micro=16, gen_chunk=32, note="one prefill a prompt for sampling"),
    "D": dict(shared_prefill=False, grouped_logprobs=True, micro=64, gen_chunk=8, note="one prompt pass a group for ref + policy, 8 groups a micro-batch"),
    "E": dict(shared_prefill=True, grouped_logprobs=True, micro=64, gen_chunk=32, note="C + D, 8 groups a micro-batch"),
    "E128": dict(shared_prefill=True, grouped_logprobs=True, micro=128, gen_chunk=32, note="E, 16 groups a micro-batch"),
    "E256": dict(shared_prefill=True, grouped_logprobs=True, micro=256, gen_chunk=32, note="E, the whole step in one micro-batch"),
}
SKIP = {"init_path", "train_rows", "held_rows", "population", "eval_n", "weights"}


def ns(run: dict, **over) -> argparse.Namespace:
    a = argparse.Namespace(**{k: v for k, v in run.items() if k not in SKIP})
    a.shared_prefill, a.grouped_logprobs = False, False
    for k, v in over.items():
        setattr(a, k, v)
    return a


def load(run_path: str):
    run = json.load(open(os.path.expanduser(run_path)))
    weights = run["weights"] if isinstance(run["weights"], dict) else T.parse_weights(run["weights"])
    train, held, _ = T.population(run)
    return run, weights, train, held


def fresh(run, device, seed):
    import torch

    torch.manual_seed(seed)
    random.seed(seed)
    model, tok = T.load_policy(run["init_path"], device, run["rank"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=run["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    return model, tok, params, opt


def exactness(run, train, held, weights, device, seed, n_greedy) -> dict:
    import torch

    model, tok, params, opt = fresh(run, device, seed)
    stream = T.make_stream(run, train, weights)
    rows = stream.draw(run["batch"])
    a_old = ns(run, micro=16, gen_chunk=8)
    a_new = ns(run, micro=64, grouped_logprobs=True)
    torch.manual_seed(seed)
    ro = T.rollout(model, tok, rows, a_old)
    u_old = T.update(model, tok, opt, params, rows, ro, a_old, step=False)
    g_old = torch.cat([p.grad.flatten().float() for p in params]).clone()
    u_new = T.update(model, tok, opt, params, rows, ro, a_new, step=False)
    g_new = torch.cat([p.grad.flatten().float() for p in params]).clone()
    cos = torch.dot(g_old, g_new).item() / max(1e-12, g_old.norm().item() * g_new.norm().item())
    g = run["group"]
    idx = list(range(min(8, len(rows))))
    flat = [ro["flat_comps"][j * g + k] for j in idx for k in range(g)]
    ids, att, pos, cmask, lc = T.build_batch(tok, [rows[j]["prompt"] for j in idx for _ in range(g)], flat, device)
    d = {}
    with torch.no_grad():  # the policy (adapter on) and the reference (adapter off), both read without a graph
        for name, ctx in (("lp", contextlib.nullcontext()), ("lp_ref", model.disable_adapter())):
            with ctx:
                old = T.completion_logprobs(model, ids, att, pos, lc)
                new, cm, _ = T.group_logprobs(model, tok, [rows[j]["prompt"] for j in idx], [ro["comps"][j] for j in idx], device)
            diff = (old - new).abs() * cmask
            d[f"{name}_max_abs_diff"] = diff.max().item()
            d[f"{name}_mean_abs_diff"] = (diff.sum() / cmask.sum()).item()
            d[f"{name}_mean_abs"] = ((old.abs() * cmask).sum() / cmask.sum()).item()
    slice_ = random.Random(seed).sample(held["pair2"], min(n_greedy, len(held["pair2"])))
    prompts = [r["prompt"] for r in slice_]
    c_old = T.sample(model, tok, prompts, 1, 1.0, run["max_new"], 8, greedy=True)
    c_new = T.sample_shared(model, tok, prompts, 1, 1.0, run["max_new"], 32, greedy=True)
    agree = sum(1 for a, b in zip(c_old, c_new) if a[0] == b[0]) / len(prompts)
    return {"loss_old": u_old["loss"], "loss_new": u_new["loss"], "kl_old": u_old["kl"], "kl_new": u_new["kl"], "grad_norm_old": u_old["grad_norm"],
            "grad_norm_new": u_new["grad_norm"], "grad_cosine": cos, "grad_norm_ratio": g_new.norm().item() / max(1e-12, g_old.norm().item()),
            "greedy_agreement": agree, "greedy_n": len(prompts), **d}  # fmt: skip


def timing(run, train, weights, device, seed, spec: dict, steps: int, warmup: int, batch: int, log) -> dict:
    import torch

    a = ns(run, **{k: v for k, v in spec.items() if k != "note"})
    model, tok, params, opt = fresh(run, device, seed)
    stream = T.make_stream(run, train, weights)
    torch.cuda.reset_peak_memory_stats(device)
    rows_out, oom = [], None
    try:
        for s in range(1, steps + 1):
            ts = time.time()
            rows = stream.draw(batch)
            ro = T.rollout(model, tok, rows, a)
            torch.cuda.synchronize(device)
            t_gen = time.time() - ts
            u = T.update(model, tok, opt, params, rows, ro, a)
            torch.cuda.synchronize(device)
            r = {"step": s, "t_gen": t_gen, "t_ref": u["t_ref"], "t_pol": u["t_pol"], "t_step": time.time() - ts, "reward": sum(ro["R"]) / len(ro["R"]),
                 "signal": ro["signal"], "comp_len": sum(map(len, ro["flat_comps"])) / len(ro["flat_comps"]), "kl": u["kl"], "grad_norm": u["grad_norm"]}  # fmt: skip
            rows_out.append(r)
            log(r)
    except torch.cuda.OutOfMemoryError as e:
        oom = str(e).split("\n")[0][:160]
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    body = rows_out[warmup:] if len(rows_out) > warmup else rows_out
    mean = lambda k: statistics.mean(r[k] for r in body) if body else None  # noqa: E731
    out = {"steps_done": len(rows_out), "oom": oom, "peak_gib": peak, "batch": batch}
    if body:
        out.update({k: mean(k) for k in ("t_gen", "t_ref", "t_pol", "t_step", "reward", "signal", "comp_len")})
        out["t_other"] = out["t_step"] - out["t_gen"] - out["t_ref"] - out["t_pol"]
    return out


def report(path, run, exact, results, sweep, device_name, steps, warmup):
    epoch_steps = run["steps"]
    L = [f"# GRPO configuration bench ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"r53's population and stream (`{RUN}`), batch {run['batch']} × group {run['group']}, max_new {run['max_new']}, LoRA r{run['rank']} over "
         f"`{os.path.basename(os.path.dirname(run['init_path']))}`; {steps} steps a variant, the first {warmup} excluded; {device_name}, one process a variant. "
         f"Every variant draws the same prompts each step. An epoch at r53's design is {epoch_steps} steps.", ""]
    if exact:
        L += ["## Exactness (one batch sampled by the old path; the grouped path against the per-completion path)", "",
              "| read | old | new |", "|---|---|---|",
              f"| loss | {exact['loss_old']:.6f} | {exact['loss_new']:.6f} |",
              f"| KL | {exact['kl_old']:.6f} | {exact['kl_new']:.6f} |",
              f"| grad norm | {exact['grad_norm_old']:.5f} | {exact['grad_norm_new']:.5f} |",
              f"| LoRA gradient cosine / norm ratio | | {exact['grad_cosine']:.6f} / {exact['grad_norm_ratio']:.5f} |",
              f"| lp max / mean abs diff (mean abs lp {exact['lp_mean_abs']:.3f}) | | {exact['lp_max_abs_diff']:.5f} / {exact['lp_mean_abs_diff']:.6f} |",
              f"| lp_ref max / mean abs diff (mean abs {exact['lp_ref_mean_abs']:.3f}) | | {exact['lp_ref_max_abs_diff']:.5f} / {exact['lp_ref_mean_abs_diff']:.6f} |",
              f"| greedy agreement generate vs shared prefill ({exact['greedy_n']} held pair2 prompts) | | {100 * exact['greedy_agreement']:.1f} % |", ""]
    L += ["## Wall a step", "", "| variant | what | s/step | t_gen | t_ref | t_pol | other | peak GiB | reward | signal | epoch (h) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, spec, r in results:
        if r.get("t_step") is None:
            why = f"OOM after {r['steps_done']} steps" if r.get("oom") else r.get("crash", "no result")
            L.append(f"| {v} | {spec['note']} | {why} | | | | | {r.get('peak_gib', float('nan')):.1f} | | | |")
            continue
        L.append(f"| {v} | {spec['note']} | {r['t_step']:.2f} | {r['t_gen']:.2f} | {r['t_ref']:.2f} | {r['t_pol']:.2f} | {r['t_other']:.2f} | {r['peak_gib']:.1f} | "
                 f"{r['reward']:.3f} | {r['signal']:.2f} | {epoch_steps * r['t_step'] / 3600:.1f} |")
    if sweep:
        L += ["", "## Batch sweep at E (a design read: the same tokens an epoch in fewer, larger steps)", "",
              "| batch | s/step | t_gen | t_ref | t_pol | peak GiB | prompts / h | epoch (h) |", "|---|---|---|---|---|---|---|---|"]
        for b, r in sweep:
            if r.get("t_step") is None:
                why = f"OOM after {r['steps_done']} steps" if r.get("oom") else r.get("crash", "no result")
                L.append(f"| {b} | {why} | | | | {r.get('peak_gib', float('nan')):.1f} | | |")
                continue
            L.append(f"| {b} | {r['t_step']:.2f} | {r['t_gen']:.2f} | {r['t_ref']:.2f} | {r['t_pol']:.2f} | {r['peak_gib']:.1f} | {3600 * b / r['t_step']:,.0f} | "
                     f"{epoch_steps * run['batch'] / b * r['t_step'] / 3600:.1f} |")
    L += ["", "Variants: A / B sample with generate (num_return_sequences = the group, the prompt prefilled once a sample) and score every completion as a "
          "full sequence; C prefills each prompt once and repeats its KV cache for the group (`sample_shared`); D runs each prompt once per group for the "
          "reference and the policy, the group's completions as one chunk against the cache (`group_logprobs`); E is both. t_gen includes the reward "
          "and the advantages; other is the batch building, the clip, the optimizer step and the bookkeeping."]
    open(path, "w").write("\n".join(L) + "\n")


def child(args) -> int:
    """One block in its own process: --exact-only, or --one <variant> [--batch B]; the summary to --result, the rows to --rows."""
    run, weights, train, held = load(args.run)
    rows_f = open(args.rows, "a") if args.rows else None

    def log(d):
        if rows_f:
            rows_f.write(json.dumps(d) + "\n")
            rows_f.flush()

    if args.exact_only:
        out = exactness(run, train, held, weights, args.device, args.seed, args.greedy_n)
        log({"exact": out})
    else:
        spec = VARIANTS[args.one]
        batch = args.batch or run["batch"]
        out = timing(run, train, weights, args.device, args.seed, spec, args.steps, args.warmup, batch, lambda d: log({"variant": args.one, "batch": batch, **d}))
        log({"variant": args.one, "batch": batch, "summary": out, "spec": spec})
    json.dump(out, open(args.result, "w"))
    return 0


def spawn(base: list[str], extra: list[str], result: str, t0: float, label: str) -> dict:
    if os.path.exists(result):
        os.remove(result)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false"}
    p = subprocess.run(base + extra + ["--result", result], env=env, capture_output=True, text=True)
    if os.path.exists(result):
        out = json.load(open(result))
    else:
        tail = [l for l in (p.stderr or "").strip().split("\n") if l.strip()][-1:]  # noqa: E741
        out = {"steps_done": 0, "oom": None, "crash": f"exit {p.returncode}: {tail[0][:160] if tail else 'no output'}", "peak_gib": float("nan")}
    print(f"[{time.time() - t0:.0f}s] {label}: {json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in out.items()})}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--variants", default="A,B,C,D,E,E128,E256")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-exact", dest="exact", action="store_false")
    ap.add_argument("--greedy-n", type=int, default=256)
    ap.add_argument("--sweep", default="", help="batch sizes to run variant E at, e.g. 64,128 (half the steps each)")
    ap.add_argument("--out", default=os.path.join(HERE, "bench", "grpo_speed"))
    ap.add_argument("--one", default="", help="(child) run this one variant")
    ap.add_argument("--batch", type=int, default=0, help="(child) prompts a step; default the run's")
    ap.add_argument("--exact-only", action="store_true", help="(child) the exactness block")
    ap.add_argument("--result", default="", help="(child) the summary JSON")
    ap.add_argument("--rows", default="", help="(child) the per-step jsonl")
    args = ap.parse_args()
    if args.one or args.exact_only:
        return child(args)
    import torch

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    run = json.load(open(os.path.expanduser(args.run)))
    stamp = time.strftime("%Y%m%d_%H%M")
    rows_path = os.path.join(args.out, f"bench_{stamp}.jsonl")
    result = os.path.join(args.out, f".result_{stamp}.json")
    base = [sys.executable, "-u", os.path.abspath(__file__), "--run", args.run, "--device", args.device, "--seed", str(args.seed), "--steps", str(args.steps),
            "--warmup", str(args.warmup), "--greedy-n", str(args.greedy_n), "--rows", rows_path]  # fmt: skip
    device_name = torch.cuda.get_device_name(args.device)
    exact = spawn(base, ["--exact-only"], result, t0, "exactness") if args.exact else None
    if exact and "crash" in exact:
        print(f"[{time.time() - t0:.0f}s] the exactness block crashed; stopping", flush=True)
        return 1
    results = []
    for v in [x for x in args.variants.split(",") if x]:
        results.append((v, VARIANTS[v], spawn(base, ["--one", v], result, t0, v)))
    sweep = []
    for b in [int(x) for x in args.sweep.split(",") if x]:
        sweep.append((b, spawn(base[:-4] + ["--steps", str(max(4, args.steps // 2)), "--rows", rows_path, "--one", "E", "--batch", str(b)], [], result, t0, f"sweep batch {b}")))
    if os.path.exists(result):
        os.remove(result)
    path = os.path.join(args.out, "report_grpo_speed.md")
    report(path, run, exact, results, sweep, device_name, args.steps, args.warmup)
    print(f"[{time.time() - t0:.0f}s] ALL DONE {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
