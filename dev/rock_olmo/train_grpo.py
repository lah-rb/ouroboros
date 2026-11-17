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
MULTI = ("m_first", "m_dec1", "m_dec2", "m_dec3p", "m_stop", "m_imp1", "m_imp2", "m_imp3p", "m_rem", "m_rem_left")  # multi_rows.CATEGORIES (§31g; a test holds them equal)
CATEGORIES = ("pair2", "single_stop", "pair_stop", "triple", "xpair", "xstop") + MULTI
#: xpair / xstop (the §30e decision rule's second and third branches, --twin-seeds): the probe sets' own draws at seeds other than
#: the test seed -- every Raman-only two-phase mixture at the probe shares (0.10 / 0.25 / 0.50) with its impurity twin, in the
#: elslot form (the gold line) and the plain slot form; the second name due on the pair, the stop on the twin
DEFAULT_WEIGHTS = {"pair2": 0.4, "single_stop": 0.4, "pair_stop": 0.1, "triple": 0.1, "xpair": 0.0, "xstop": 0.0, **{c: 0.0 for c in MULTI}}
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


def pairs_in(phases) -> set[frozenset]:
    return {frozenset((a, b)) for i, a in enumerate(phases) for b in phases[i + 1 :]}


def pair_key(r: dict) -> tuple:
    """The species pair (or single) a row is about: its `pair` when it carries one (a twin names one phase but belongs
    to a pair), else its phases."""
    return tuple(sorted(r.get("pair") or r["phases"]))


CORPUS_SHARES = (0.25, 0.5, 0.75)  # the stage-2 corpus's two-phase shares (clean = a single)


def corpus_twin_rows(pairs, records: str, frac: float, seed: int, shares=CORPUS_SHARES, forms=("gold", "none"), same_element: bool = False) -> tuple[dict, dict, dict]:
    """§30g: xstop rows built FROM the corpus's own pairs (operator, 2026-11-07: "not to introduce new info during the
    RL stage, but allow the model to learn from the pairs already trained in the base") -- for each (a, b) a floored
    two-phase mixture at a corpus share (probe_steps.mixture_capped; the probe's rel floor 0.03 and minor floor 2), then
    its impurity twin (the minor's own bands replaced by impurity positions: probe_block_geometry.impurity_twin), the
    slot-2 prompt given the major's name in both forms (the elements line = the major's own set / none), the gold the
    stop. No new species and no new pair: a known shape's negative from known parts. (train, held, skipped) by the
    pair's holdout hash; a row keeps `pair`. Deterministic in (pairs, seed, forms, same_element): rl_flips.replay rebuilds
    it. §30i: `forms` picks the elements line ("gold" = the major's own set, the LIBS form; "none" = the Raman form), and
    `same_element` keeps only the pairs whose minor's elements are within the major's -- where the twin's and the pair's
    elements lines are identical and the bands must decide (r53 learned "no unexplained element -> stop" from the rest)."""
    import dataclasses

    import corpus_xml2 as x2
    import corpus_xml4 as x4
    import corpus_xml5 as x5
    import probe_block_geometry as pbg
    import probe_steps as ps

    import corpus_xml as cx

    p7.FORMAT = "xml8"
    recs, _, pool = pbg.pool_species(records)
    by = {r.species: r for r in recs}
    els = {sp: set(cx.record_elements(r).split()) for sp, r in by.items()}
    _, mpeaks, _ = ps.pm.load_pool(records)
    rng = random.Random(f"ctwin|{seed}")
    train: dict = {"xstop": []}
    held: dict = {"xstop": []}
    skipped: collections.Counter = collections.Counter()
    for a, b in sorted({tuple(sorted(p)) for p in pairs}):
        share = rng.choice(shares)  # drawn before any skip: the draw sequence is a function of the pair list alone
        if a not in mpeaks or b not in mpeaks or a not in by or b not in by:
            skipped["unknown species"] += 1
            continue
        s = ps.mixture_capped(by, mpeaks, a, b, share, ps.MIX_CAP)
        top = max((r for _, r, _ in s.bands), default=1.0) or 1.0
        s = x2.Sample([(bb, r, o) for bb, r, o in s.bands if r / top >= 0.03], s.grid, s.show_rel, list(s.phases), s.libs, s.kind, dict(s.meta), s.libs_bare)
        f = x5.apply_floor(s, 4, minor_floor=2, skip=True)
        if f is None or len(f.phases) < 2:
            skipped["under the floor"] += 1
            continue
        first = p7.gold_order(f)[0]
        major = next(i for i, (n, _) in enumerate(f.phases) if n == first)
        if not any(o and major not in o for _, _, o in f.bands):
            skipped["no minor band"] += 1
            continue
        minor = next(n for n, _ in f.phases if n != first)
        if same_element and not els[minor] <= els[first]:
            skipped["extra-element pair"] += 1
            continue
        twin = pbg.impurity_twin(f, major, rng, pool)
        dest = held if held_out("pair|" + "|".join((a, b)), frac) else train
        for elements in forms:
            t = dataclasses.replace(twin, meta={**twin.meta, "read": x4.elements_of(twin)}) if elements == "gold" else twin
            dest["xstop"].append({"prompt": p7.slot_prompt(t, [first]), "gold": STOP, "phases": [first], "pair": [a, b], "declared": [first],
                                  "kind": "x8:elslot" if elements == "gold" else "x8:slot", "libs": elements == "gold", "category": "xstop",
                                  "n_phases": 1, "phase_index": 1, "share": share})  # fmt: skip
    return train, held, dict(skipped)


class Stream:
    """Prompts a step: categories by weight, rows uniform within a category (with replacement)."""

    def __init__(self, train: dict, weights: dict, seed: int):
        self.train, self.rng = train, random.Random(seed)
        cats = [c for c in CATEGORIES if train.get(c) and weights.get(c, 0) > 0]
        self.cats, self.w = cats, [weights[c] for c in cats]

    def draw(self, n: int) -> list[dict]:
        return [self.rng.choice(self.train[c]) for c in self.rng.choices(self.cats, self.w, k=n)]


class EpochStream(Stream):
    """§30g: a Stream whose `epoch_cats` are drawn WITHOUT replacement over species pairs -- an epoch visits every pair of
    the category once (one of its rows, at random), in a fresh shuffle each epoch; the other categories as Stream draws
    them. Coverage, not steps: r52's uniform stream reached a third of the trained pairs in 600 steps (§30f)."""

    def __init__(self, train: dict, weights: dict, seed: int, epoch_cats=("pair2", "xstop"), form_reps: dict | None = None):
        super().__init__(train, weights, seed)
        self.epoch_cats = [c for c in epoch_cats if c in self.cats]
        # §30i: {category: {kind: visits an epoch}} -- a pair's rows of a kind enter the epoch's queue that many times
        # (r54: the Raman-form pair2 rows twice); absent or all ones = the §30g queue, one random row a pair
        self.form_reps = {c: dict(v) for c, v in (form_reps or {}).items() if c in self.epoch_cats and any(k != 1 for k in v.values())}
        self.by_pair: dict = {c: collections.defaultdict(list) for c in self.epoch_cats}
        for c in self.epoch_cats:
            for r in train[c]:
                self.by_pair[c][pair_key(r)].append(r)
        self.queue: dict = {c: [] for c in self.epoch_cats}
        self.epochs = {c: 0 for c in self.epoch_cats}
        self.queue_len = {c: self._entries(c) for c in self.epoch_cats}

    def _entries(self, c: str) -> int:
        if c not in self.form_reps:
            return len(self.by_pair[c])
        reps = self.form_reps[c]
        return sum(reps.get(k, 1) for rows in self.by_pair[c].values() for k in {r["kind"] for r in rows})

    def steps_per_epoch(self, batch: int) -> float:
        """The expected steps until the largest epoch category has visited every entry once (at `batch` prompts a step)."""
        tot = sum(self.w)
        return max(self.queue_len[c] / (batch * self.w[self.cats.index(c)] / tot) for c in self.epoch_cats)

    def progress(self, c: str) -> float:
        """Epochs of `c` completed, fractional: the current queue's consumed share counts."""
        return self.epochs[c] - len(self.queue[c]) / self.queue_len[c] if self.epochs[c] else 0.0

    def _refill(self, c: str) -> None:
        keys = sorted(self.by_pair[c])
        self.rng.shuffle(keys)
        if c not in self.form_reps:
            self.queue[c] = [self.rng.choice(self.by_pair[c][k]) for k in keys]  # the §30g queue, byte for byte
        else:
            reps, entries = self.form_reps[c], []
            for k in keys:
                for kind in sorted({r["kind"] for r in self.by_pair[c][k]}):
                    entries += [(k, kind)] * reps.get(kind, 1)
            self.rng.shuffle(entries)
            self.queue[c] = [self.rng.choice([r for r in self.by_pair[c][k] if r["kind"] == kind]) for k, kind in entries]
        self.epochs[c] += 1

    def draw(self, n: int) -> list[dict]:
        out = []
        for c in self.rng.choices(self.cats, self.w, k=n):
            if c in self.epoch_cats:
                if not self.queue[c]:
                    self._refill(c)
                out.append(self.queue[c].pop())
            else:
                out.append(self.rng.choice(self.train[c]))
        return out


def population(cfg: dict) -> tuple[dict, dict, dict]:
    """(train, held, notes) from a run's configuration (argparse's namespace as a dict, or its run.json): the corpus slot
    rows, plus the probe twins at `twin_seeds` (the first r53 design) and / or the corpus-pair twins (`corpus_twins`,
    §30g). rl_flips.replay rebuilds a run's population from its run.json through this one function."""
    train, held = load_rows(cfg["corpus"], cfg["holdout_frac"])
    notes: dict = {}
    if cfg.get("twin_seeds"):
        extra = probe_rows(cfg["records"], cfg["realmix"], [int(s) for s in str(cfg["twin_seeds"]).split(",")], cfg["holdout_frac"])
        for c in extra:
            train[c] += extra[c]
    if cfg.get("corpus_twins"):
        pairs = {p for d in (train, held) for rows in d.values() for r in rows for p in pairs_in(r["phases"])}
        forms = tuple(f for f in str(cfg.get("twin_forms") or "gold,none").split(",") if f)
        same = (cfg.get("twin_pairs") or "all") == "same-element"
        tw_train, tw_held, skipped = corpus_twin_rows(pairs, cfg["records"], cfg["holdout_frac"], cfg["seed"], forms=forms, same_element=same)
        train["xstop"] += tw_train["xstop"]
        held["xstop"] += tw_held["xstop"]
        notes["corpus_twins"] = {"pairs": len(pairs), "train_rows": len(tw_train["xstop"]), "held_rows": len(tw_held["xstop"]), "skipped": skipped,
                                 "forms": list(forms), "pairs_rule": "same-element" if same else "all"}  # fmt: skip
    if cfg.get("multi_seeds"):  # §31g: one-decision rows on generated samples of one to seven minerals (multi_rows)
        import multi_rows as mr

        m_train, m_held, m_notes = mr.population([int(s) for s in str(cfg["multi_seeds"]).split(",")], int(cfg["multi_tuples"]), cfg["holdout_frac"], held_out)
        for c in MULTI:
            train[c] += m_train[c]
            held[c] += m_held[c]
        notes["multi"] = m_notes
    return train, held, notes


def make_stream(cfg: dict, train: dict, weights: dict) -> Stream:
    if cfg.get("stream") != "epoch":
        return Stream(train, weights, cfg["seed"])
    reps = int(cfg.get("raman_reps") or 1)
    return EpochStream(train, weights, cfg["seed"], form_reps={"pair2": {"x8:slot": reps, "x8:elslot": 1}} if reps != 1 else None)


# ── the reward ───────────────────────────────────────────────────────
def parse_answer(text: str) -> str:
    """STOP, or the name written before </species> / a newline; "" when nothing parses."""
    return p7.parse_slot(text)


def reward(text: str, row: dict) -> float:
    """One for the gold decision: the stop when every phase is declared, else a phase of the sample not yet declared.
    Zero for a repeat, another name, a malformed line, or a stop too early. §31g: a row's `or_name` lists names that
    are right beside its decision -- an impurity row's dilute mineral, which is in the sample: the stop is due, and
    naming that mineral itself is not an error (with LIBS r61 names it from its one band and its elements in 48 % of
    its samples); only an invented name is."""
    a = parse_answer(text)
    left = [n for n in row["phases"] if not any(p7.hit(n, d) for d in row["declared"])]
    if a == STOP:
        return 1.0 if not left else 0.0
    if not a:
        return 0.0
    return 1.0 if any(p7.hit(a, n) for n in left + list(row.get("or_name") or ())) else 0.0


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


def sample_shared(model, tok, prompts: list[str], group: int, temperature: float, max_new: int, chunk: int, greedy: bool = False):
    """sample()'s output with one prefill a prompt: the prompt's KV cache is computed once and repeated for its `group`
    samples, then a decode loop of at most max_new steps -- fp32 softmax and plain multinomial at `temperature`, which is
    what generate does at top_k 0 / top_p 1. The same distribution; greedy agrees with generate up to bf16 ties."""
    import torch

    model.eval()
    dev = model.device
    eos, pad = tok.eos_token_id, tok.pad_token_id
    g = 1 if greedy else group
    out: list[list[list[int]]] = []
    for i in range(0, len(prompts), chunk):
        enc = tok(prompts[i : i + chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        ids, att = enc["input_ids"], enc["attention_mask"]
        n = ids.shape[0]
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            o = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values
            logits = o.logits[:, -1, :].float()
            nxt_pos = pos[:, -1:] + 1
            if g > 1:
                cache.batch_repeat_interleave(g)
                logits, att, nxt_pos = (x.repeat_interleave(g, dim=0) for x in (logits, att, nxt_pos))
            n_seq = n * g
            done = torch.zeros(n_seq, dtype=torch.bool, device=dev)
            steps = []
            for t in range(max_new):
                nxt = logits.argmax(-1) if greedy else torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).squeeze(-1)
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                steps.append(nxt)
                done |= nxt == eos
                if bool(done.all()) or t == max_new - 1:
                    break
                att = torch.cat([att, torch.ones((n_seq, 1), dtype=att.dtype, device=dev)], dim=-1)
                o = model(input_ids=nxt[:, None], attention_mask=att, position_ids=nxt_pos + t, past_key_values=cache, use_cache=True)
                logits = o.logits[:, -1, :].float()
        gen = torch.stack(steps, dim=1).tolist()
        for j in range(n):
            comps = []
            for r in gen[j * g : (j + 1) * g]:
                cut = r.index(eos) + 1 if eos in r else len(r)
                comps.append([t for t in r[:cut] if t != pad] or [eos])
            out.append(comps)
    model.train()
    torch.cuda.empty_cache()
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


def group_logprobs(model, tok, prompts: list[str], comps: list[list[list[int]]], device):
    """completion_logprobs for a group of completions a prompt with the prompt run ONCE: its KV cache is computed once
    (in the graph when the policy's) and repeated for the group, whose completions run as one right-padded chunk
    against it. Causal attention makes this the same computation as the full sequences. prompts [G], comps [G][g];
    returns (lp [G*g, lc], cmask [G*g, lc], lc) in the order of build_batch's flat completions."""
    import torch

    g = len(comps[0])
    P = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    lp_len = max(map(len, P))
    flat = [c for cs in comps for c in cs]
    lc = max(map(len, flat))
    ids = torch.full((len(P), lp_len), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(P), lp_len), dtype=torch.long)
    for i, p in enumerate(P):
        ids[i, lp_len - len(p) :] = torch.tensor(p)
        att[i, lp_len - len(p) :] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    C = torch.full((len(flat), lc), tok.pad_token_id, dtype=torch.long)
    cmask = torch.zeros((len(flat), lc), dtype=torch.float32)
    for i, c in enumerate(flat):
        C[i, : len(c)] = torch.tensor(c)
        cmask[i, : len(c)] = 1
    ids, att, pos, C, cmask = (x.to(device) for x in (ids, att, pos, C, cmask))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        cache.batch_repeat_interleave(g)
        first = out.logits[:, -1, :].repeat_interleave(g, dim=0)  # the prompt's last logit predicts each completion's first token
        att2 = torch.cat([att.repeat_interleave(g, dim=0), cmask.long()], dim=-1)
        pos2 = (pos[:, -1:] + 1).repeat_interleave(g, dim=0) + torch.arange(lc, device=device)[None, :]
        out2 = model(input_ids=C, attention_mask=att2, position_ids=pos2, past_key_values=cache, use_cache=True, logits_to_keep=lc)
    logits = torch.cat([first[:, None, :], out2.logits[:, :-1, :]], dim=1).float()  # [:, j] predicts completion token j
    lp = torch.log_softmax(logits, dim=-1).gather(-1, C.unsqueeze(-1)).squeeze(-1)
    return lp, cmask, lc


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
    out.update(form_slices(held.get("pair2") or [], "pair2", n, random.Random(seed + 7)))  # §30i: its own rng, the slices above unchanged
    return out


def form_slices(rows: list[dict], name: str, n: int, rng: random.Random) -> dict:
    """`name`_raman / `name`_libs: the rows of each form (slot / elslot), up to n each -- the §30g owed read."""
    out = {}
    for kind, tag in (("x8:slot", "raman"), ("x8:elslot", "libs")):
        sub = [r for r in rows if r.get("kind") == kind]
        out[f"{name}_{tag}"] = rng.sample(sub, min(n, len(sub))) if sub else []
    return out


def run_eval(model, tok, slices: dict, max_new: int, chunk: int, shared: bool = False) -> dict:
    res = {}
    for c, rows in slices.items():
        if not rows:
            continue
        comps = (sample_shared if shared else sample)(model, tok, [r["prompt"] for r in rows], 1, 1.0, max_new, chunk, greedy=True)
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


def form(r: dict) -> str:
    return "libs" if "elslot" in (r.get("kind") or "") else "raman"


def score(tok, rows: list[dict], comps: list[list[list[int]]], group: int) -> tuple:
    """(flat rows, flat completions, rewards, advantages) for `group` completions a row."""
    flat_rows = [r for r in rows for _ in range(group)]
    flat_comps = [c for cs in comps for c in cs]
    texts = [tok.decode(c, skip_special_tokens=False) for c in flat_comps]
    R = [reward(t, r) for t, r in zip(texts, flat_rows)]
    return flat_rows, flat_comps, R, advantages(R, group)


def informative(A: list[float], group: int) -> list[int]:
    """The groups with any non-zero advantage."""
    return [i for i in range(len(A) // group) if any(a != 0.0 for a in A[i * group : (i + 1) * group])]


def budget_chunks(lengths: list[int], budget: int, cap: int) -> list[list[int]]:
    """The indices in chunks, longest first, each of at most `cap` items and (items x its longest length) <= `budget`
    padded tokens (one item alone when it is over the budget). §31g: prompts of one to seven minerals run 60 to 900
    tokens, and a fixed chunk sized for the longest wastes the card on the short ones."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    out, cur = [], []
    for i in order:
        longest = lengths[cur[0]] if cur else lengths[i]
        if cur and (len(cur) >= cap or (len(cur) + 1) * longest > budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# ── sampling on more than one card (§31g; OFF by default: --rollout-devices) ──
#: the policy's copies on other cards; the rollout's prompts are split between the policy and these, each sampling its
#: share on its own card. Built 2026-11-17 for the run after r62; NOT yet used in a registered run: the strict
#: equivalence test (grpo_replica_check.py: the copies' weights equal the policy's, and the same seed and prompts give
#: the same completions and log-probabilities on either card) is owed before it is.
_REPLICAS: list = []


class Replica:
    """A copy of the policy on another card, for sampling only: the same base weights and LoRA shape; `sync` copies the
    policy's trainable tensors over (after every optimizer step), `max_diff` is their largest absolute difference
    (zero when in sync -- a copy that lags would sample off policy without a sign)."""

    def __init__(self, path: str, device: str, rank: int):
        self.model, self.tok = load_policy(path, device, rank)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        for p in self.params:
            p.requires_grad_(False)

    def sync(self, params: list) -> None:
        import torch

        assert len(params) == len(self.params) and all(a.shape == b.shape for a, b in zip(params, self.params)), "the copy's adapter is not the policy's shape"
        with torch.no_grad():
            for a, b in zip(params, self.params):
                b.copy_(a)

    def max_diff(self, params: list) -> float:
        return max(float((a.detach().float().cpu() - b.detach().float().cpu()).abs().max()) for a, b in zip(params, self.params))


def split_load(lengths: list[int], k: int) -> list[list[int]]:
    """The indices in `k` parts of near-equal padded load: longest first, each to the part with the least tokens so
    far (ties to the earlier part); every index once, a part may be empty when there are fewer items than parts."""
    parts: list[list[int]] = [[] for _ in range(k)]
    load = [0] * k
    for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        j = min(range(k), key=lambda j: (load[j], j))
        parts[j].append(i)
        load[j] += lengths[i]
    return parts


def sample_rows(model, tok, prompts: list[str], args) -> list[list[list[int]]]:
    """sample_on for the policy alone, or with replicas the prompts split by load between the policy and its copies,
    each part sampled on its own card in a thread; the completions returned in the prompts' order."""
    if not _REPLICAS or len(prompts) < 2:
        return sample_on(model, tok, prompts, args)
    import concurrent.futures as cf

    workers = [(model, tok)] + [(r.model, r.tok) for r in _REPLICAS]
    parts = split_load([len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts], len(workers))
    with cf.ThreadPoolExecutor(len(workers)) as ex:
        res = list(ex.map(lambda wp: sample_on(wp[0][0], wp[0][1], [prompts[i] for i in wp[1]], args), zip(workers, parts)))
    out: list = [None] * len(prompts)
    for idx, comps in zip(parts, res):
        for i, c in zip(idx, comps):
            out[i] = c
    return out


def sample_on(model, tok, prompts: list[str], args) -> list[list[list[int]]]:
    """A group of completions a prompt on one model: sample / sample_shared in --gen-chunk prompts a call, or with
    --gen-tokens in budget_chunks (the prompts sorted by length; the completions returned in the prompts' order)."""
    fn = sample_shared if getattr(args, "shared_prefill", True) else sample
    budget = getattr(args, "gen_tokens", 0)
    if not budget or not prompts:
        return fn(model, tok, prompts, args.group, args.temperature, args.max_new, args.gen_chunk)
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    out: list = [None] * len(prompts)
    for idx in budget_chunks(lengths, budget, 4 * args.gen_chunk):
        for i, c in zip(idx, fn(model, tok, [prompts[i] for i in idx], args.group, args.temperature, args.max_new, len(idx))):
            out[i] = c
    return out


def rollout(model, tok, rows: list[dict], args, draw=None) -> dict:
    """Sample a group a prompt (one prefill a prompt with shared prefill), score, normalise. §30i --drop-unanimous with
    a `draw`: groups whose rewards all agree carry no gradient, so more prompts are drawn in their place (at most
    `topup` x batch a step) until `batch` groups carry a signal, and `keep` names the groups the update takes."""
    g = args.group
    rows = list(rows)
    comps = sample_rows(model, tok, [r["prompt"] for r in rows], args)
    drop = getattr(args, "drop_unanimous", False)
    if drop and draw is not None:
        cap = max(1, getattr(args, "topup", 1)) * args.batch
        while True:
            need = args.batch - len(informative(score(tok, rows, comps, g)[3], g))
            if need <= 0 or len(rows) >= cap:
                break
            more = draw(min(need, cap - len(rows)))
            comps += sample_rows(model, tok, [r["prompt"] for r in more], args)
            rows += more
    flat_rows, flat_comps, R, A = score(tok, rows, comps, g)
    live = informative(A, g)
    return {"rows": rows, "comps": comps, "flat_rows": flat_rows, "flat_comps": flat_comps, "R": R, "A": A,
            "signal": len(live) / len(rows), "keep": live if drop else None, "n_prompts": len(rows)}  # fmt: skip


def update(model, tok, opt, params, rows: list[dict], ro: dict, args, step: bool = True) -> dict:
    """The reference pass and the policy's forward + backward over the batch, then one optimizer step (step=False
    leaves the gradients in place for a reader). --grouped-logprobs runs each prompt once for its group
    (group_logprobs); otherwise every completion is a full sequence (build_batch + completion_logprobs); `--micro`
    completions a micro-batch either way. t_ref / t_pol are the two passes' wall times."""
    import torch

    dev = model.device
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)  # the model's card, not the default one
    rows = ro.get("rows", rows)
    A, flat_rows, flat_comps, g = ro["A"], ro["flat_rows"], ro["flat_comps"], args.group
    opt.zero_grad(set_to_none=True)
    kl_sum, loss_sum, n_done, t_ref, t_pol = 0.0, 0.0, 0, 0.0, 0.0
    # the groups the update takes: the rollout's `keep` (--drop-unanimous); else every group carries the KL term, and
    # without one only the groups with an advantage carry a gradient
    keep = ro.get("keep")
    if keep is None:
        keep = list(range(len(rows))) if args.kl > 0 else informative(A, g)
    if getattr(args, "grouped_logprobs", True):
        total, mg = len(keep) * g, max(1, args.micro // g)
        if getattr(args, "micro_tokens", 0):  # §31g: the groups a micro-batch by a padded prompt-token budget, longest first
            lengths = [len(tok(rows[j]["prompt"], add_special_tokens=False)["input_ids"]) for j in keep]
            batches = [[keep[i] for i in c] for c in budget_chunks(lengths, args.micro_tokens, 4 * mg)]
        else:
            batches = [keep[i : i + mg] for i in range(0, len(keep), mg)]
        for idx in batches:
            prompts, cps = [rows[j]["prompt"] for j in idx], [ro["comps"][j] for j in idx]
            adv = torch.tensor([A[j * g + k] for j in idx for k in range(g)], dtype=torch.float32, device=dev)
            sync()
            t = time.time()
            with torch.no_grad(), model.disable_adapter():
                lp_ref, _, _ = group_logprobs(model, tok, prompts, cps, dev)
            sync()
            t_ref += time.time() - t
            t = time.time()
            lp, cmask, _ = group_logprobs(model, tok, prompts, cps, dev)
            loss, kl = grpo_loss(lp, lp_ref, cmask, adv, args.kl, args.clip)
            (loss * len(adv) / max(1, total)).backward()
            sync()
            t_pol += time.time() - t
            loss_sum += loss.item() * len(adv)
            kl_sum += kl.item() * len(adv)
            n_done += len(adv)
    else:
        order = [j * g + k for j in keep for k in range(g)]
        for i in range(0, len(order), args.micro):
            idx = order[i : i + args.micro]
            ids, att, pos, cmask, lc = build_batch(tok, [flat_rows[j]["prompt"] for j in idx], [flat_comps[j] for j in idx], dev)
            adv = torch.tensor([A[j] for j in idx], dtype=torch.float32, device=dev)
            sync()
            t = time.time()
            with torch.no_grad(), model.disable_adapter():
                lp_ref = completion_logprobs(model, ids, att, pos, lc)
            sync()
            t_ref += time.time() - t
            t = time.time()
            lp = completion_logprobs(model, ids, att, pos, lc)
            loss, kl = grpo_loss(lp, lp_ref, cmask, adv, args.kl, args.clip)
            (loss * len(idx) / max(1, len(order))).backward()
            sync()
            t_pol += time.time() - t
            loss_sum += loss.item() * len(idx)
            kl_sum += kl.item() * len(idx)
            n_done += len(idx)
    gn = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item() if n_done else 0.0
    if n_done and step:
        opt.step()
    return {"loss": loss_sum / max(1, n_done), "kl": kl_sum / max(1, n_done), "grad_norm": gn, "t_ref": t_ref, "t_pol": t_pol}


def run(args) -> int:
    import torch

    import registry

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    path = registry.resolve(registry.load(), args.init) if not os.path.isdir(os.path.expanduser(args.init)) else os.path.expanduser(args.init)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    train, held, notes = population(vars(args))
    weights = parse_weights(args.weights)
    census = {c: len(train[c]) for c in CATEGORIES}
    census_held = {c: len(held[c]) for c in CATEGORIES}
    print(f"[{time.time() - t0:.0f}s] rows: train {census}, held {census_held}; weights {weights}; {notes}", flush=True)
    twins = twin_items(args.records, args.realmix) if args.twins else []
    slices = eval_slices(held, twins, args.eval_n, args.seed)
    if args.eval_train:  # fixed slices of TRAINING rows: the reward on the pairs the stream visits (§30f: the gain sits there)
        rng_t = random.Random(args.seed + 1)
        for c in ("pair2", "xstop") + MULTI:
            if train.get(c):
                slices[f"train_{c}"] = rng_t.sample(train[c], min(args.eval_n, len(train[c])))
        slices.update(form_slices(train.get("pair2") or [], "train_pair2", args.eval_n, random.Random(args.seed + 8)))
    slices = {c: v for c, v in slices.items() if v}
    print(f"[{time.time() - t0:.0f}s] eval slices: { {c: len(v) for c, v in slices.items()} }", flush=True)
    stream = make_stream(vars(args), train, weights)
    clock = None
    if isinstance(stream, EpochStream):
        spe = stream.steps_per_epoch(args.batch)
        clock = stream.epoch_cats[0]
        if args.epochs:  # the run ends when the clock category has visited every entry `epochs` times (--max-steps a cap)
            args.steps = args.max_steps or 10**9
        print(f"[{time.time() - t0:.0f}s] epoch stream: entries {dict((c, stream.queue_len[c]) for c in stream.epoch_cats)} (pairs {dict((c, len(stream.by_pair[c])) for c in stream.epoch_cats)}); "
              f"{spe:.0f} steps an epoch at {args.batch} prompts a step{' before the top-up' if args.drop_unanimous else ''}; "
              f"{f'epochs {args.epochs:g} on {clock}' if args.epochs else f'steps {args.steps}'}{f', at most {args.max_steps} steps' if args.epochs and args.max_steps else ''}", flush=True)  # fmt: skip
    model, tok = load_policy(path, args.device, args.rank)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    _REPLICAS.clear()
    for dev in [d for d in str(getattr(args, "rollout_devices", "") or "").split(",") if d]:
        r = Replica(path, dev, args.rank)
        r.sync(params)
        _REPLICAS.append(r)
        print(f"[{time.time() - t0:.0f}s] a sampling copy of the policy on {dev} (max difference {r.max_diff(params):g})", flush=True)
    json.dump({**vars(args), "init_path": path, "train_rows": census, "held_rows": census_held, "weights": weights, "eval_n": {c: len(v) for c, v in slices.items()}, "population": notes},
              open(os.path.join(args.out, "run.json"), "w"), indent=1, default=str)  # fmt: skip
    log = open(os.path.join(args.out, "train.jsonl"), "a", encoding="utf-8")

    def record(d):
        log.write(json.dumps(d) + "\n")
        log.flush()

    if args.eval_every:
        ev = run_eval(model, tok, slices, args.max_new, args.gen_chunk, args.shared_prefill)
        record({"step": 0, "eval": ev, "t": time.time() - t0})
        print(f"[{time.time() - t0:.0f}s] step 0 eval {json.dumps({c: round(v['right'], 3) for c, v in ev.items()})}", flush=True)
    for step in range(1, args.steps + 1):
        ts = time.time()
        lr = args.lr * min(1.0, step / max(1, args.warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        rows = stream.draw(args.batch)
        ro = rollout(model, tok, rows, args, draw=stream.draw)
        t_gen = time.time() - ts
        u = update(model, tok, opt, params, rows, ro, args)
        for r in _REPLICAS:  # the copies sample the next step's rollout: they must hold this step's update
            r.sync(params)
        if _REPLICAS and step % 50 == 0:
            worst = max(r.max_diff(params) for r in _REPLICAS)
            if worst != 0.0:
                raise RuntimeError(f"step {step}: a sampling copy differs from the policy by {worst:g} after its sync")
        rows, R, A, flat_rows, flat_comps, signal, gn = ro["rows"], ro["R"], ro["A"], ro["flat_rows"], ro["flat_comps"], ro["signal"], u["grad_norm"]
        by_cat, by_form, sig_cat = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        for r, x in zip(flat_rows, R):
            by_cat[r["category"]].append(x)
            by_form[f"{r['category']}·{form(r)}"].append(x)
        for i, r in enumerate(rows):
            sig_cat[r["category"]].append(any(a != 0.0 for a in A[i * args.group : (i + 1) * args.group]))
        prog = stream.progress(clock) if clock else None
        d = {"step": step, "lr": lr, "reward": sum(R) / len(R), "by_cat": {c: sum(v) / len(v) for c, v in by_cat.items()},
             "by_form": {c: sum(v) / len(v) for c, v in by_form.items()}, "signal": signal,
             "signal_by_cat": {c: sum(v) / len(v) for c, v in sig_cat.items()}, "n_prompts": ro["n_prompts"],
             "n_keep": len(ro["keep"]) if ro["keep"] is not None else len(rows), "epoch": prog, **u,
             "comp_len": sum(map(len, flat_comps)) / len(flat_comps), "t_gen": t_gen, "t_step": time.time() - ts, "t": time.time() - t0}  # fmt: skip
        if args.eval_every and step % args.eval_every == 0:
            ev = run_eval(model, tok, slices, args.max_new, args.gen_chunk, args.shared_prefill)
            d["eval"] = ev
        record(d)
        line = (f"[{time.time() - t0:.0f}s] step {step} reward {d['reward']:.3f} signal {signal:.2f} n {d['n_prompts']}/{d['n_keep']}"
                f"{f' ep {prog:.3f}' if prog is not None else ''} kl {d['kl']:.4f} gn {gn:.2f} len {d['comp_len']:.1f} {d['t_step']:.1f}s")
        if "eval" in d:
            line += " eval " + json.dumps({c: round(v["right"], 3) for c, v in d["eval"].items()})
        print(line, flush=True)
        if args.save_every and step % args.save_every == 0:
            model.save_pretrained(os.path.join(args.out, f"adapter-{step}"))
        if args.epochs and clock and prog is not None and prog >= args.epochs:
            print(f"[{time.time() - t0:.0f}s] {clock} has had {args.epochs:g} epochs at step {step}: done", flush=True)
            break
    cfg = json.load(open(os.path.join(args.out, "run.json")))
    cfg.update({"steps": step, "steps_planned": args.steps, "epochs_done": prog})  # the steps the run took (the replay walks train.jsonl's n_prompts)
    json.dump(cfg, open(os.path.join(args.out, "run.json"), "w"), indent=1, default=str)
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
    ap.add_argument("--micro", type=int, default=64, help="completions a logprob micro-batch (whole groups with grouped logprobs; §30h: 8 groups)")
    ap.add_argument("--gen-chunk", type=int, default=32, help="prompts a prefill / generate call")
    ap.add_argument("--rollout-devices", default="", help="§31g: further cards (comma list) that each hold a copy of the policy and sample a share of the rollout; "
                    "OFF by default and not to be used in a registered run before its equivalence test is on file (grpo_replica_check.py)")
    ap.add_argument("--gen-tokens", type=int, default=0, help="§31g: sample in chunks of at most this many padded prompt tokens (prompts x the longest; 0 = --gen-chunk prompts a call)")
    ap.add_argument("--micro-tokens", type=int, default=0, help="§31g: with grouped logprobs, the groups a micro-batch by this padded prompt-token budget (0 = --micro)")
    ap.add_argument("--shared-prefill", dest="shared_prefill", action="store_true", default=True,
                    help="sample with one prefill a prompt, the KV cache repeated for the group (sample_shared; the §30h standard, on)")  # fmt: skip
    ap.add_argument("--no-shared-prefill", dest="shared_prefill", action="store_false", help="sample with generate, the prompt prefilled once a sample")
    ap.add_argument("--grouped-logprobs", dest="grouped_logprobs", action="store_true", default=True,
                    help="score each prompt once for its group (group_logprobs; the §30h standard, on)")  # fmt: skip
    ap.add_argument("--no-grouped-logprobs", dest="grouped_logprobs", action="store_false", help="score every completion as a full sequence")
    ap.add_argument("--twin-pairs", choices=("all", "same-element"), default="all",
                    help="§30i: with --corpus-twins, which pairs get a twin -- same-element: the minor's elements within the major's, so the elements line cannot decide")  # fmt: skip
    ap.add_argument("--twin-forms", default="gold,none", help="§30i: the twins' forms -- gold = the LIBS form (the major's own elements line), none = the Raman form")
    ap.add_argument("--raman-reps", type=int, default=1, help="§30i: with --stream epoch, visits an epoch for a Raman-form pair2 row (the LIBS form has 1)")
    ap.add_argument("--drop-unanimous", action="store_true", help="§30i: groups whose rewards all agree leave the update, and more prompts are drawn in their place")
    ap.add_argument("--topup", type=int, default=3, help="with --drop-unanimous: at most this many x batch prompts a step")
    ap.add_argument("--max-steps", type=int, default=0, help="with --epochs: a hard cap on the steps (0 = none)")
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--weights", default="", help="pair2=0.4,single_stop=0.4,pair_stop=0.1,triple=0.1[,xpair=…,xstop=…]")
    ap.add_argument("--twin-seeds", default="", help="the probe sets' draws at these seeds (never 1) as xpair / xstop rows; give them weight")
    ap.add_argument("--corpus-twins", action="store_true", help="§30g: xstop rows built from the corpus's own pairs (impurity twins of the trained pairs; the held-out pairs' twins go to the eval)")
    ap.add_argument("--multi-seeds", default="", help="§31g: multi_rows' generated samples of one to seven minerals at these seeds (never 1, the probe's) as the m_* rows; give them weight")
    ap.add_argument("--multi-tuples", type=int, default=300, help="with --multi-seeds: tuples of seven minerals drawn a seed")
    ap.add_argument("--stream", choices=("uniform", "epoch"), default="uniform", help="epoch: pair2 and xstop drawn without replacement over pairs (an epoch visits every pair once)")
    ap.add_argument("--epochs", type=float, default=0.0, help="with --stream epoch: run until pair2 (the clock) has visited every entry this many times (--steps ignored; --max-steps a cap)")
    ap.add_argument("--no-eval-train", dest="eval_train", action="store_false", help="skip the fixed slices of training pair2 / xstop rows in the eval")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=512, help="rows an eval slice")
    ap.add_argument("--no-twins", dest="twins", action="store_false")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--no-merge", dest="merge", action="store_false")
    a = ap.parse_args()
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
