#!/usr/bin/env python3
"""GRPO on the slot-2 decision (§30e, 2026-11-06): a LoRA policy over the xml8 CPT endpoint, rewarded one for the
gold decision at a slot after the first name -- the next phase of the sample, or the stop when every phase is named --
and zero for anything else (a repeat, another name, a malformed line), on prompts that are the corpus's own slot rows
byte for byte (v7/stage2aeb + stage2ael xml_fim.jsonl, kinds x8:elslot / x8:slot at phase_index >= 1).

The population a step draws (--weights): pair2 = slot 2 on a two-phase sample (the second name due), single_stop = slot
2 on a single (the stop due), pair_stop = slot 3 on a pair (the stop after two), triple = any slot of a three-phase
sample. Held out before training, by a stable hash: a tenth of the species pairs (every row whose sample holds a held-out
pair, triples included) and a tenth of the single species -- the eval slices; the block-geometry twins (seed 1, the
gold elements line) are read beside them and never trained.

The update (one per batch, on policy): G samples a prompt at the rollout temperature; the reward's group-normalised
advantage; the token-level policy-gradient surrogate (the ratio is one under a single update, so the clip is inert and
kept for form) plus beta x the k3 estimator of KL(policy || reference), the reference = the same weights with the
adapter disabled. Only the completion tokens (to and including the end-of-text) carry loss; the logits are kept for
those positions alone (logits_to_keep), the vocabulary being the memory wall at 1B.

  ./.venv/bin/python train_grpo.py --init p30b-c7-xml8-r51-s2a --out ~/models/rock-olmo/p30e-c7-xml8-r52-rl --steps 600
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # the generation's cache and the logprob pass must share the card

import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402

STOP = p7.STOP
CATEGORIES = ("pair2", "single_stop", "pair_stop", "triple", "xpair", "xstop")
#: xpair / xstop (the §30e decision rule's second and third branches, --twin-seeds): the probe sets' own draws at seeds other than
#: the test seed -- every Raman-only two-phase mixture at the probe shares (0.10 / 0.25 / 0.50) with its impurity twin, in the
#: elslot form (the gold line) and the plain slot form; the second name due on the pair, the stop on the twin
DEFAULT_WEIGHTS = {"pair2": 0.4, "single_stop": 0.4, "pair_stop": 0.1, "triple": 0.1, "xpair": 0.0, "xstop": 0.0}
_DECLARED = re.compile(r'<phase id="\d+"><species>([^<]*)</species>')
CORPORA = [os.path.expanduser(f"~/corpora/rock-olmo-training/v7/{c}/docs/xml_fim.jsonl") for c in ("stage2aeb", "stage2ael")]


# ── the rows ─────────────────────────────────────────────────────────
def category(r: dict) -> str | None:
    n, k = r.get("n_phases"), r.get("phase_index")
    if r.get("kind") not in ("x8:elslot", "x8:slot") or k is None or k < 1:
        return None
    if n == 2:
        return "pair2" if k == 1 else "pair_stop"
    if n == 1:
        return "single_stop"
    if n == 3:
        return "triple"
    return None


def declared(prompt: str) -> list[str]:
    """The names the prompt declares before the blank slot."""
    return _DECLARED.findall(prompt)


def held_out(key: str, frac: float, salt: str = "rl30e") -> bool:
    h = int(hashlib.sha1(f"{salt}|{key}".encode()).hexdigest()[:8], 16)
    return (h % 1000) < int(round(frac * 1000))


def is_held_out(r: dict, frac: float) -> bool:
    """A sample holding a held-out species pair (any two of its phases), or a held-out single species."""
    phases = r["phases"]
    if len(phases) == 1:
        return held_out("sp|" + phases[0], frac)
    pairs = [sorted((a, b)) for i, a in enumerate(phases) for b in phases[i + 1 :]]
    return any(held_out("pair|" + "|".join(p), frac) for p in pairs)


def load_rows(paths: list[str], frac: float) -> tuple[dict, dict]:
    """(train, held) -> {category: [row]}; a row keeps prompt, gold, phases, declared, kind, libs, category."""
    train: dict = {c: [] for c in CATEGORIES}
    held: dict = {c: [] for c in CATEGORIES}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                c = category(r)
                if c is None:
                    continue
                row = {"prompt": r["prompt"], "gold": r["completion"], "phases": list(r["phases"]), "declared": declared(r["prompt"]),
                       "kind": r["kind"], "libs": bool(r.get("libs")), "category": c, "n_phases": r["n_phases"], "phase_index": r["phase_index"]}  # fmt: skip
                (held if is_held_out(r, frac) else train)[c].append(row)
    return train, held


def rows_from_items(items: list[dict], elements: str, frac: float) -> dict:
    """probe_block_geometry.second_phase_items -> {xpair: [row], xstop: [row]}, the held-out pairs dropped."""
    out: dict = {"xpair": [], "xstop": []}
    for it in items:
        if held_out("pair|" + "|".join(sorted((it["a"], it["b"]))), frac):
            continue
        gold = it["gold"][1] if it["label"] else STOP
        c = "xpair" if it["label"] else "xstop"
        out[c].append({"prompt": it["prompt"], "gold": gold, "phases": list(it["gold"]), "declared": [it["first"]], "kind": "x8:elslot" if elements == "gold" else "x8:slot",
                       "libs": elements == "gold", "category": c, "n_phases": len(it["gold"]), "phase_index": 1, "share": it["share"], "seed": it.get("seed")})  # fmt: skip
    return out


def probe_rows(records: str, realmix: str, seeds: list[int], frac: float) -> dict:
    """The xpair / xstop rows at the given seeds (never the test seed 1), both forms."""
    import probe_block_geometry as pbg

    if 1 in seeds:
        raise ValueError("seed 1 is the test population (the block-geometry twins); draw the training twins at other seeds")
    p7.FORMAT = "xml8"
    _, _, pool = pbg.pool_species(records)
    out: dict = {"xpair": [], "xstop": []}
    for seed in seeds:
        for elements in ("gold", "none"):
            items = pbg.second_phase_items(records, realmix, pool, seed=seed, elements=elements)
            for it in items:
                it["seed"] = seed
            got = rows_from_items(items, elements, frac)
            for c in out:
                out[c] += got[c]
    return out


class Stream:
    """Prompts a step: categories by weight, rows uniform within a category (with replacement)."""

    def __init__(self, train: dict, weights: dict, seed: int):
        self.train, self.rng = train, random.Random(seed)
        cats = [c for c in CATEGORIES if train.get(c) and weights.get(c, 0) > 0]
        self.cats, self.w = cats, [weights[c] for c in cats]

    def draw(self, n: int) -> list[dict]:
        return [self.rng.choice(self.train[c]) for c in self.rng.choices(self.cats, self.w, k=n)]


# ── the reward ───────────────────────────────────────────────────────
def parse_answer(text: str) -> str:
    """STOP, or the name written before </species> / a newline; "" when nothing parses."""
    return p7.parse_slot(text)


def reward(text: str, row: dict) -> float:
    """One for the gold decision: the stop when every phase is declared, else a phase of the sample not yet declared.
    Zero for a repeat, another name, a malformed line, or a stop too early."""
    a = parse_answer(text)
    left = [n for n in row["phases"] if not any(p7.hit(n, d) for d in row["declared"])]
    if a == STOP:
        return 1.0 if not left else 0.0
    if not a:
        return 0.0
    return 1.0 if any(p7.hit(a, n) for n in left) else 0.0


def advantages(rewards: list[float], group: int) -> list[float]:
    """Group-normalised: (r - mean) / std within each group of `group`; a group with one value has no signal."""
    out = []
    for i in range(0, len(rewards), group):
        g = rewards[i : i + group]
        m = sum(g) / len(g)
        sd = math.sqrt(sum((x - m) ** 2 for x in g) / len(g))
        out += [0.0] * len(g) if sd < 1e-6 else [(x - m) / (sd + 1e-4) for x in g]
    return out


# ── the model ────────────────────────────────────────────────────────
def load_policy(path: str, device: str, rank: int):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    lora = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])  # fmt: skip
    model = get_peft_model(model, lora)
    return model, tok


def sample(model, tok, prompts: list[str], group: int, temperature: float, max_new: int, chunk: int, greedy: bool = False):
    """[[completion token ids (to and including the end-of-text)] x group] a prompt; greedy = one completion a prompt."""
    import torch

    model.eval()
    out: list[list[list[int]]] = []
    for i in range(0, len(prompts), chunk):
        enc = tok(prompts[i : i + chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=group)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True, **kw)
        n_in = enc["input_ids"].shape[1]
        g = 1 if greedy else group
        for j in range(enc["input_ids"].shape[0]):
            comps = []
            for r in gen[j * g : (j + 1) * g]:
                ids = r[n_in:].tolist()
                cut = ids.index(tok.eos_token_id) + 1 if tok.eos_token_id in ids else len(ids)
                ids = ids[:cut]
                comps.append([t for t in ids if t != tok.pad_token_id] or [tok.eos_token_id])
            out.append(comps)
    model.train()
    torch.cuda.empty_cache()  # the generation's KV cache is not kept reserved against the logprob pass
    return out


def build_batch(tok, prompts: list[str], comps: list[list[int]], device):
    """Left-padded prompts + right-padded completions, with position ids from the mask and the completion mask."""
    import torch

    P = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    lp, lc = max(map(len, P)), max(map(len, comps))
    ids = torch.full((len(P), lp + lc), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(P), lp + lc), dtype=torch.long)
    cmask = torch.zeros((len(P), lc), dtype=torch.float32)
    for i, (p, c) in enumerate(zip(P, comps)):
        ids[i, lp - len(p) : lp] = torch.tensor(p)
        att[i, lp - len(p) : lp] = 1
        ids[i, lp : lp + len(c)] = torch.tensor(c)
        att[i, lp : lp + len(c)] = 1
        cmask[i, : len(c)] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), att.to(device), pos.to(device), cmask.to(device), lc


def completion_logprobs(model, ids, att, pos, lc: int):
    """log p(token) for the last `lc` positions (the completions), [n, lc]."""
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=lc + 1, use_cache=False)
    logits = out.logits[:, :-1, :].float()  # the logit at position P-1+j predicts completion token j
    targets = ids[:, -lc:]
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def grpo_loss(lp, lp_ref, cmask, adv, beta: float, clip: float = 0.2):
    """The token-level surrogate with the k3 KL, averaged over each completion's tokens then over completions."""
    import torch

    ratio = torch.exp(lp - lp.detach())  # one update a batch: the ratio is one, its gradient the policy gradient
    surr = torch.min(ratio * adv[:, None], torch.clamp(ratio, 1 - clip, 1 + clip) * adv[:, None])
    d = lp_ref - lp
    kl = torch.exp(d) - d - 1
    per_tok = -surr + beta * kl
    per_seq = (per_tok * cmask).sum(-1) / cmask.sum(-1).clamp(min=1)
    kl_seq = (kl.detach() * cmask).sum(-1) / cmask.sum(-1).clamp(min=1)
    return per_seq.mean(), kl_seq.mean()


# ── the evals ────────────────────────────────────────────────────────
def twin_items(records: str, realmix: str) -> list[dict]:
    import probe_block_geometry as pbg

    p7.FORMAT = "xml8"
    _, _, pool = pbg.pool_species(records)
    out = []
    for it in pbg.second_phase_items(records, realmix, pool, seed=1, elements="gold"):
        gold = STOP if not it["label"] else it["gold"][1]
        out.append({"prompt": it["prompt"], "gold": gold, "phases": list(it["gold"]), "declared": [it["first"]],
                    "category": "twin_pair" if it["label"] else "twin_stop", "kind": "x8:elslot", "libs": True})  # fmt: skip
    return out


def eval_slices(held: dict, twins: list[dict], n: int, seed: int) -> dict:
    rng = random.Random(seed)
    out = {}
    for c in CATEGORIES:
        rows = held.get(c) or []
        out[c] = rng.sample(rows, min(n, len(rows))) if rows else []
    for c in ("twin_pair", "twin_stop"):
        rows = [t for t in twins if t["category"] == c]
        out[c] = rng.sample(rows, min(n, len(rows))) if rows else []
    return out


def run_eval(model, tok, slices: dict, max_new: int, chunk: int) -> dict:
    res = {}
    for c, rows in slices.items():
        if not rows:
            continue
        comps = sample(model, tok, [r["prompt"] for r in rows], 1, 1.0, max_new, chunk, greedy=True)
        texts = [tok.decode(cs[0], skip_special_tokens=False) for cs in comps]
        r_ok = [reward(t, r) for t, r in zip(texts, rows)]
        stops = [parse_answer(t) == STOP for t in texts]
        res[c] = {"n": len(rows), "right": sum(r_ok) / len(rows), "stop": sum(stops) / len(rows)}
    return res


# ── the run ──────────────────────────────────────────────────────────
def parse_weights(s: str) -> dict:
    w = dict(DEFAULT_WEIGHTS)
    if s:
        for part in s.split(","):
            k, v = part.split("=")
            w[k.strip()] = float(v)
    return w


def run(args) -> int:
    import torch

    import registry

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    path = registry.resolve(registry.load(), args.init) if not os.path.isdir(os.path.expanduser(args.init)) else os.path.expanduser(args.init)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    train, held = load_rows(args.corpus, args.holdout_frac)
    if args.twin_seeds:
        extra = probe_rows(args.records, args.realmix, [int(s) for s in args.twin_seeds.split(",")], args.holdout_frac)
        for c in extra:
            train[c] += extra[c]
    weights = parse_weights(args.weights)
    census = {c: len(train[c]) for c in CATEGORIES}
    census_held = {c: len(held[c]) for c in CATEGORIES}
    print(f"[{time.time() - t0:.0f}s] rows: train {census}, held {census_held}; weights {weights}", flush=True)
    twins = twin_items(args.records, args.realmix) if args.twins else []
    slices = eval_slices(held, twins, args.eval_n, args.seed)
    print(f"[{time.time() - t0:.0f}s] eval slices: { {c: len(v) for c, v in slices.items()} }", flush=True)
    stream = Stream(train, weights, args.seed)
    model, tok = load_policy(path, args.device, args.rank)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    json.dump({**vars(args), "init_path": path, "train_rows": census, "held_rows": census_held, "weights": weights, "eval_n": {c: len(v) for c, v in slices.items()}},
              open(os.path.join(args.out, "run.json"), "w"), indent=1, default=str)  # fmt: skip
    log = open(os.path.join(args.out, "train.jsonl"), "a", encoding="utf-8")

    def record(d):
        log.write(json.dumps(d) + "\n")
        log.flush()

    if args.eval_every:
        ev = run_eval(model, tok, slices, args.max_new, args.gen_chunk)
        record({"step": 0, "eval": ev, "t": time.time() - t0})
        print(f"[{time.time() - t0:.0f}s] step 0 eval {json.dumps({c: round(v['right'], 3) for c, v in ev.items()})}", flush=True)
    for step in range(1, args.steps + 1):
        ts = time.time()
        lr = args.lr * min(1.0, step / max(1, args.warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        rows = stream.draw(args.batch)
        comps = sample(model, tok, [r["prompt"] for r in rows], args.group, args.temperature, args.max_new, args.gen_chunk)
        flat_rows = [r for r in rows for _ in range(args.group)]
        flat_comps = [c for cs in comps for c in cs]
        texts = [tok.decode(c, skip_special_tokens=False) for c in flat_comps]
        R = [reward(t, r) for t, r in zip(texts, flat_rows)]
        A = advantages(R, args.group)
        signal = sum(1 for i in range(0, len(R), args.group) if any(a != 0 for a in A[i : i + args.group])) / len(rows)
        t_gen = time.time() - ts
        opt.zero_grad(set_to_none=True)
        kl_sum, loss_sum, n_micro = 0.0, 0.0, 0
        # every completion carries the KL term; without one, only those with an advantage carry a gradient
        order = list(range(len(flat_rows))) if args.kl > 0 else [i for i in range(len(flat_rows)) if A[i] != 0.0]
        for i in range(0, len(order), args.micro):
            idx = order[i : i + args.micro]
            ids, att, pos, cmask, lc = build_batch(tok, [flat_rows[j]["prompt"] for j in idx], [flat_comps[j] for j in idx], model.device)
            adv = torch.tensor([A[j] for j in idx], dtype=torch.float32, device=model.device)
            with torch.no_grad(), model.disable_adapter():
                lp_ref = completion_logprobs(model, ids, att, pos, lc)
            lp = completion_logprobs(model, ids, att, pos, lc)
            loss, kl = grpo_loss(lp, lp_ref, cmask, adv, args.kl, args.clip)
            (loss * len(idx) / max(1, len(order))).backward()
            loss_sum += loss.item() * len(idx)
            kl_sum += kl.item() * len(idx)
            n_micro += len(idx)
        gn = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item() if n_micro else 0.0
        if n_micro:
            opt.step()
        by_cat = collections.defaultdict(list)
        for r, x in zip(flat_rows, R):
            by_cat[r["category"]].append(x)
        d = {"step": step, "lr": lr, "reward": sum(R) / len(R), "by_cat": {c: sum(v) / len(v) for c, v in by_cat.items()}, "signal": signal,
             "loss": loss_sum / max(1, n_micro), "kl": kl_sum / max(1, n_micro), "grad_norm": gn, "comp_len": sum(map(len, flat_comps)) / len(flat_comps),
             "t_gen": t_gen, "t_step": time.time() - ts, "t": time.time() - t0}  # fmt: skip
        if args.eval_every and step % args.eval_every == 0:
            ev = run_eval(model, tok, slices, args.max_new, args.gen_chunk)
            d["eval"] = ev
        record(d)
        line = f"[{time.time() - t0:.0f}s] step {step} reward {d['reward']:.3f} signal {signal:.2f} kl {d['kl']:.4f} gn {gn:.2f} len {d['comp_len']:.1f} {d['t_step']:.1f}s"
        if "eval" in d:
            line += " eval " + json.dumps({c: round(v["right"], 3) for c, v in d["eval"].items()})
        print(line, flush=True)
        if args.save_every and step % args.save_every == 0:
            model.save_pretrained(os.path.join(args.out, f"adapter-{step}"))
    model.save_pretrained(os.path.join(args.out, "adapter"))
    if args.merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(os.path.join(args.out, "final"), safe_serialization=True)
        tok.save_pretrained(os.path.join(args.out, "final"))
        print(f"[{time.time() - t0:.0f}s] merged weights -> {os.path.join(args.out, 'final')}", flush=True)
    print(f"[{time.time() - t0:.0f}s] ALL DONE {args.out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="a registry name (its bf16 path) or a model directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", nargs="*", default=CORPORA, help="xml_fim.jsonl files (the slot rows at phase_index >= 1)")
    ap.add_argument("--records", default=ps.pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32, help="prompts a step")
    ap.add_argument("--group", type=int, default=8, help="samples a prompt")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--kl", type=float, default=0.04, help="beta on the k3 KL to the reference")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--micro", type=int, default=32, help="completions a logprob micro-batch")
    ap.add_argument("--gen-chunk", type=int, default=16, help="prompts a generate call")
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--weights", default="", help="pair2=0.4,single_stop=0.4,pair_stop=0.1,triple=0.1[,xpair=…,xstop=…]")
    ap.add_argument("--twin-seeds", default="", help="the probe sets' draws at these seeds (never 1) as xpair / xstop rows; give them weight")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=512, help="rows an eval slice")
    ap.add_argument("--no-twins", dest="twins", action="store_false")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--no-merge", dest="merge", action="store_false")
    a = ap.parse_args()
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
