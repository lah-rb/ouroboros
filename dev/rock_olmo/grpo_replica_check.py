#!/usr/bin/env python3
"""The strict equivalence test of train_grpo's two-card sampling (`--rollout-devices`, PROCEDURE §31g; the operator,
2026-11-17: "go ahead and build out the 2 card version for the next RL run ... it still needs a strict equivilavence
test"). The policy on one card, its sampling copy on another, a TRAINED adapter loaded into the policy so the LoRA is
not the zero it starts at; the prompts are multi_rows' probe rows (60 to 900 tokens).

  E1 the weights   after Replica.sync every trainable tensor of the copy equals the policy's (max |difference| = 0)
  E2 greedy        the same prompts decode to the same completions on either card
  E3 sampled       with the same seed the same prompts sample the same completions on either card (torch seeds every
                   card's generator alike; two cards of one model run the same kernels)
  E4 log-probs     the completions' token log-probabilities under the policy and under the copy: max |difference|
                   (bf16 noise; r61's own passes differ by this much between micro-batch shapes, §30h)
  E5 the split     greedy, sample_rows with the copy returns exactly what the policy alone returns, in order

E1, E2 and E5 exact and E4 within NOISE = the two-card rollout computes what the one-card rollout computes; E3 exact
makes the sampled completions the same draw as well (reported; a card-level difference in the last bit of a logit
would show here first). Then the throughput: seconds for one rollout on one card and on two.

  ./.venv/bin/python grpo_replica_check.py --adapter ~/models/rock-olmo/p31h-c7-xml10-r62-s3/adapter \\
      --device cuda:1 --copy cuda:0 --out bench/grpo_speed/report_replica_check.md
"""

from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NOISE = 0.05  # nats: the largest per-token log-probability difference taken as bf16 noise


def verdicts(r: dict) -> dict:
    """E1 - E5 from the measurements (pure: tested)."""
    return {"E1": r["max_weight_diff"] == 0.0, "E2": r["greedy_same"] == r["n"], "E3": r["sampled_same"] == r["n"], "E4": r["max_logprob_diff"] <= NOISE,
            "E5": r["split_same"] == r["n"]}  # fmt: skip


def report(r: dict) -> str:
    v = verdicts(r)
    ok = lambda k: "PASS" if v[k] else "FAIL"  # noqa: E731
    strict = v["E1"] and v["E2"] and v["E4"] and v["E5"]
    return "\n".join([
        "# The two-card rollout against the one-card rollout (grpo_replica_check.py, §31g)", "",
        f"The policy on {r['device']} with the adapter `{r['adapter']}` (largest adapter weight {r['adapter_abs_max']:.4f}), its copy on {r['copy']}; "
        f"{r['n']} prompts of {r['tok_min']} – {r['tok_max']} tokens, {r['group']} samples a prompt.", "",
        "| | the read | result | |", "|---|---|---|---|",
        f"| E1 | the copy's trainable tensors against the policy's after the sync, max abs difference | {r['max_weight_diff']:g} | {ok('E1')} |",
        f"| E2 | greedy completions identical on the two cards | {r['greedy_same']} of {r['n']} | {ok('E2')} |",
        f"| E3 | sampled completions identical under the same seed | {r['sampled_same']} of {r['n']} prompts ({r['sampled_same_seqs']} of {r['n'] * r['group']} completions) | {ok('E3')} |",
        f"| E4 | token log-probabilities of the same completions, max abs difference (noise bound {NOISE}) | {r['max_logprob_diff']:.4f} nats (mean {r['mean_logprob_diff']:.5f}) | {ok('E4')} |",
        f"| E5 | greedy, the split rollout against the policy alone | {r['split_same']} of {r['n']} | {ok('E5')} |", "",
        f"**{'EQUIVALENT' if strict else 'NOT EQUIVALENT'}** (E1, E2, E4, E5){'; the sampled draws are the same as well (E3)' if strict and v['E3'] else '' if not strict else '; the sampled draws differ between the cards (E3): the same distribution, another draw'}.", "",
        f"Throughput, one rollout of {r['n']} prompts × {r['group']}: {r['t_one']:.1f} s on one card, {r['t_two']:.1f} s on two ({r['t_one'] / r['t_two']:.2f}×).", ""])  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="p31g-c7-xml10-r61-s2a", help="the base the adapter was trained over (a registry name or a directory)")
    ap.add_argument("--adapter", required=True, help="a trained adapter's directory (adapter_model.safetensors)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--copy", default="cuda:0")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gen-tokens", type=int, default=12000, help="the sampling budget, as the run's (smaller when both models share a card)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    import multi_rows as MR
    import registry
    import train_grpo as tg

    args = argparse.Namespace(group=a.group, temperature=1.0, max_new=24, gen_chunk=32, shared_prefill=True, gen_tokens=a.gen_tokens)
    path = registry.resolve(registry.load(), a.init) if not os.path.isdir(os.path.expanduser(a.init)) else os.path.expanduser(a.init)
    rows = MR.build(n_tuples=4)
    prompts = [r["prompt"] for r in rows[:: max(1, len(rows) // a.n)][: a.n]]
    model, tok = tg.load_policy(path, a.device, 32)
    set_peft_model_state_dict(model, load_file(os.path.join(os.path.expanduser(a.adapter), "adapter_model.safetensors")))
    params = [p for p in model.parameters() if p.requires_grad]
    amax = max(float(p.detach().abs().max()) for n_, p in model.named_parameters() if p.requires_grad and "lora_B" in n_)
    if amax == 0.0:
        raise SystemExit("the adapter's B matrices are all zero: load a trained adapter")
    rep = tg.Replica(path, a.copy, 32)
    before = rep.max_diff(params)
    rep.sync(params)
    lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    r = {"device": a.device, "copy": a.copy, "adapter": a.adapter, "adapter_abs_max": amax, "n": len(prompts), "group": a.group, "tok_min": min(lens), "tok_max": max(lens),
         "weight_diff_before_sync": before, "max_weight_diff": rep.max_diff(params)}  # fmt: skip
    greedy = lambda m, t: tg.sample_shared(m, t, prompts, 1, 1.0, args.max_new, 16, greedy=True)  # noqa: E731
    g1, g2 = greedy(model, tok), greedy(rep.model, rep.tok)
    r["greedy_same"] = sum(x == y for x, y in zip(g1, g2))

    def sampled(m, t):  # the run's own sampler and chunks (sample_on under the token budget), the generators reseeded
        torch.manual_seed(a.seed)
        return tg.sample_on(m, t, prompts, args)

    s1, s2 = sampled(model, tok), sampled(rep.model, rep.tok)
    r["sampled_same"] = sum(x == y for x, y in zip(s1, s2))
    r["sampled_same_seqs"] = sum(c == d for x, y in zip(s1, s2) for c, d in zip(x, y))
    diffs = []
    with torch.no_grad():
        for i in range(0, len(prompts), 8):
            lp1, cm, _ = tg.group_logprobs(model, tok, prompts[i : i + 8], s1[i : i + 8], model.device)
            lp2, _, _ = tg.group_logprobs(rep.model, rep.tok, prompts[i : i + 8], s1[i : i + 8], rep.model.device)
            d = ((lp1.float().cpu() - lp2.float().cpu()).abs() * cm.cpu())
            diffs.append((float(d.max()), float(d.sum()), float(cm.sum())))
    r["max_logprob_diff"] = max(x for x, _, _ in diffs)
    r["mean_logprob_diff"] = sum(x for _, x, _ in diffs) / max(1.0, sum(x for _, _, x in diffs))
    gargs = argparse.Namespace(**{**vars(args), "group": 1, "temperature": 1.0})
    greedy_rows = lambda: [c for c in _greedy_rows(tg, model, tok, prompts, gargs)]  # noqa: E731
    tg._REPLICAS.clear()
    alone = greedy_rows()
    tg._REPLICAS.append(rep)
    split = greedy_rows()
    r["split_same"] = sum(x == y for x, y in zip(alone, split))
    tg._REPLICAS.clear()
    for key, reps in (("t_one", []), ("t_two", [rep])):
        tg._REPLICAS[:] = reps
        torch.cuda.synchronize()
        t0 = time.time()
        tg.sample_rows(model, tok, prompts, args)
        torch.cuda.synchronize()
        r[key] = time.time() - t0
    tg._REPLICAS.clear()
    text = report(r)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(a.out + ".tmp", a.out)
    print(text)
    v = verdicts(r)
    return 0 if v["E1"] and v["E2"] and v["E4"] and v["E5"] else 1


def _greedy_rows(tg, model, tok, prompts, gargs):
    """sample_rows with greedy decoding (the split's order and content, without the sampling noise)."""
    orig = tg.sample_shared
    try:
        tg.sample_shared = lambda m, t, p, group, temperature, max_new, chunk: orig(m, t, p, 1, 1.0, max_new, chunk, greedy=True)
        return tg.sample_rows(model, tok, prompts, gargs)
    finally:
        tg.sample_shared = orig


if __name__ == "__main__":
    raise SystemExit(main())
