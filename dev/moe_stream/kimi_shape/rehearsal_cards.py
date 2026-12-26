#!/usr/bin/env python3
"""The three-tier shape on MiMo, on the cards: REHEARSAL.md's loads and arms, and its table filled in.

    rehearsal_cards.py plan                                                   what runs, for how long, what is expected. Runs nothing
    rehearsal_cards.py window --tag NAME --mac-sh SH --bundle B [--loads today,tiers,chunk128,onecard | follows --reference W1] [--env K=V ...]
    rehearsal_cards.py table --tag NAME                                       the analysis again, from the readings on disk
        [--reference OTHER]                                                   `today` read in another window: a later one need not load it again
    rehearsal_cards.py rehearse --tree BUILT_TREE --bundle B --placement P    the whole path with OLMoE on this machine's CPU

    load     GPU minutes (expected / budget)
    today      24 / 40     the served shape, exact and leaned: the reference
    cards      23 / 38     the same store on a layer split, no member (not by default: answered on 2026-12-26)
    tiers      45 / 75     the new shape: generation, then prompts
    chunk128   13 / 22     tiers with the drive read in the served configs' chunks of 128 KiB: exact, lean 1, one pair of prompts, on two texts
    onecard     6 / 12     tiers with a prompt swept over its layer's own card alone: prompts of 4,096 and 2,048
    follows    29 / 45     tiers with the member's set following the text: a later window, never in one by default (--loads follows --reference W1)

THE CARDS ARE THE CALLER'S: start ``window`` through ~/tmp/kimi_shape_20261226/withgpu.sh with LLMVP stopped, from a systemd scope of its own.
Before each load it checks that both cards are free, nothing answers on port 8008 and MemFree holds what the load pins, after dropping the page
cache of the model's files. It stops no server and no process but its own.

ONE PROCESS A LOAD, AND NO ANALYSIS BESIDE A MODEL. A load writes each token's logits to disk as it gets them and keeps none; ``table`` runs when
the last load has ended, a row at a time (on 2026-12-25 a 5 GB analysis beside a pinned model got the desktop's editor killed). While a load runs
its parent watches the machine's memory, and ends it when less than SPARE_GIB is available.

A NEW BUNDLE HAS NO ATTENTION RECORD. This measures, so it loads one all the same and prints that it is unproven; run ``llmvp.py --attention-gate
--config mimo-v2.6-pro-split-tiers --bundle B`` before the window, or its long prompts (8,192 tokens) stand on an attention nobody checked.

THE MEMBER is started for each load that has one, with that load's placement, by rung4.py's launchd runner. IT MUST BE THE BUNDLE'S COMMIT: the
handshake refuses any other. --mac-bin names it.

--env sets a loader's switch on top of the config's own, in every load, and is printed and recorded: for what a tree branch adds
(LLAMA_MOE_STREAM_...) before a config field exists for it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LLMVP = ROOT / "llmvp"
TEXTS = HERE.parent / "results/lean_quality_texts_20261129"
SCORED = ("code2", "prose2", "reasoning2")
OUT = Path.home() / "tmp/kimi_shape_20261226/repo/cards"
SPARE_GIB = 3.0
#: what a load reads and the page cache would keep
READS = ("/mnt/stream", "/mnt/rockolmo/models")
EXACT = 0.0
LEANED = ((EXACT, "exact"), (0.5, "0.5"), (EXACT, "exact.2"), (1.0, "1"), (EXACT, "exact.3"), ("resident", "resident"))  # fmt: skip
AGAIN = LEANED[:4]  # what runs before an arm fills the store: the arms compared with `tiers` follow the same ones
TWICE = ((EXACT, "exact"), (EXACT, "exact.2"))
#: (tokens a micro-batch, micro-batches, lean, name): every one from an empty sequence
PROMPTS = ((4096, 2, EXACT, "4096"), (2048, 2, EXACT, "2048"), (512, 4, EXACT, "512"), (4096, 2, EXACT, "4096.2"), (4096, 2, 1.0, "4096.lean1"))  # fmt: skip


@dataclass
class Load:
    config: str
    minutes: tuple
    free_gib: float  # MemFree wanted: what it pins and 8 GiB more (reference.yaml S10)
    arms: tuple
    over: dict = field(default_factory=dict)  # on the config's model section, in memory
    env: dict = field(default_factory=dict)  # on its ouro_env
    prompts: tuple = ()
    tiers: bool = False
    texts: tuple = SCORED


TODAY = "mimo-v2.6-pro-split-iq4xs-lean05"
ALONE = dict.fromkeys(("moe_stream_split", "moe_stream_split_listen", "moe_stream_split_members", "moe_stream_split_member_models",
                       "moe_stream_split_placement", "moe_stream_split_deadline_ms", "moe_stream_split_follow"))  # fmt: skip
LOADS = {
    "today": Load(TODAY, (24, 40), 104, LEANED),
    "cards": Load(TODAY, (23, 38), 104, TWICE, over={**ALONE, "split_mode": "layer", "moe_stream_slots": 17},
                  env={"LLAMA_MOE_STREAM_WAVE_SUMK": "0", "LLAMA_MOE_STREAM_WAVE_DEFER": "0"}),
    "tiers": Load("mimo-v2.6-pro-split-tiers", (45, 75), 50, LEANED, prompts=PROMPTS, tiers=True),
    # the loader takes its chunk and the sweep's cards at the load and has no option for either: loads of their own
    "chunk128": Load("mimo-v2.6-pro-split-tiers", (13, 22), 50, ((EXACT, "exact"), (1.0, "1")), env={"LLAMA_MOE_STREAM_READ_CHUNK_KB": "128"},
                     prompts=PROMPTS[:1], tiers=True, texts=SCORED[:2]),
    "onecard": Load("mimo-v2.6-pro-split-tiers", (6, 12), 50, (), over={"moe_stream_prompt_cards": 1}, prompts=PROMPTS[:2], tiers=True),
    "follows": Load("mimo-v2.6-pro-split-tiers", (29, 45), 50, AGAIN, over={"moe_stream_split_follow": True}, tiers=True),
}  # fmt: skip
#: the first window
FIRST = ("today", "tiers", "chunk128", "onecard")
#: the loads read against `tiers`, text by text and arm by arm, and how
BESIDE_TIERS = ("chunk128", "onecard", "follows")
AGAINST_FIXED = ("tok/s, %", "misses, %")
OUTPUTS = 64  # rows of logits one decode here asks for at most: a prompt's every 64th of 2,048, and its last
LONE_RAW_US = 1200  # one raw expert from the drive into host memory: 1.43 ms at 128 KiB chunks, 1.14 at 512 (PACK, 2026-12-26)
WAIT_BIN_US = 100  # the loader's histogram of a layer's wait for its loads (REHEARSAL.md, "What a lone miss costs")
SIZES = {"prompt": 256, "warm": 128, "scored": 256}


class Stop(RuntimeError):
    """The window ends here; the message says why."""


def expected() -> dict:
    """{(arm, reading): (low, expected, high)}, from REHEARSAL.md: the registration is that file and there is no copy of it."""
    out = {}
    for line in (HERE / "REHEARSAL.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip("| ").split("|")]
        if len(cells) >= 5 and cells[0].split(".")[0] in LOADS and cells[1] in ("tok/s", "kld", "first", "ppl", "tok/s, lone miss raw", *AGAINST_FIXED):
            out[cells[0], cells[1]] = tuple(float(c) for c in cells[2:5])
    return out


# ---- one load (its own process) --------------------------------------------------------------------------------------------------------


def moved(m, before: dict | None) -> dict:
    """What the loader counted since ``before`` (its numbers only: the leans are words)."""
    now = {k: v for k, v in m.model.moe_stream_counters().items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return now if before is None else {k: v - before.get(k, 0) for k, v in now.items()}


def layer_waits(before: list | None, after: list | None) -> list | None:
    """What one-token passes waited for loads between two readings of the counters, by how many experts the layer missed (0, 1, 2, 3, 4 and more);
    None from a loader that does not count it."""
    if not after:
        return None
    out = []
    for i, now in enumerate(after):
        was = before[i] if before else {}
        row = {k: now[k] - was.get(k, 0) for k in ("visits", "load_us", "stall_us")}
        out.append(row | {"hist": [n - w for n, w in zip(now["hist"], was.get("hist") or [0] * len(now["hist"]))]})
    return out


def arms(a) -> int:
    """One loaded model: every arm forced over the same tokens from a fork at the prompt's end; the rows go to disk as they come."""
    job = json.loads(a.job.read_text())
    sys.path[:0] = [str(LLMVP), str(HERE.parent / "runtime_lean")]
    import lean_cards
    from core.routing_lean import lean_word, parse_lean

    out, sizes = a.job.parent, job["sizes"]
    over = dict(job["over"])
    if job["env"]:
        over["ouro_env"] = {**lean_cards.config_of(job["config"]).model.ouro_env, **job["env"]}
    m = lean_cards.Loaded(SimpleNamespace(model=None, config=job["config"], bundle=job["bundle"], slots=None, text=job["texts"][0][1], ids=None, over=over, outputs=OUTPUTS), None)
    rec = {"job": job, "arms": [], "prompts": [], "mib": lean_cards.cards_mib(), "tiers": None, "n_ctx": m.ctx.n_ctx()}
    tiers = m.backend._moe_tiers()
    rec["tiers"] = tiers.health() if tiers else None
    both = tiers is not None and tiers.card > 0 and tiers.host > 0
    if both and not m.om.loaded().has("moe_stream_option"):
        raise SystemExit("this bundle has no capability moe_stream_option: build it with LLMVP's own shim, or no exact arm can repeat")

    def save() -> None:
        tmp = out / "load.json.tmp"
        tmp.write_text(json.dumps(rec, indent=1, default=float))
        tmp.replace(out / "load.json")

    def tokens(path: str) -> list:
        return list(m.model.tokenize(Path(path).read_bytes(), add_special=True, parse_special=False))

    n0, warm, scored = sizes["prompt"], sizes["warm"], sizes["scored"]
    end = n0 + warm + scored
    for text, path in job["texts"] if job["arms"] else ():
        m.ids = tokens(path)
        if len(m.ids) <= end:
            raise SystemExit(f"{text} has {len(m.ids)} tokens, {end + 1} are wanted")
        m.set(EXACT)
        m.ctx.memory_seq_rm(0, -1, -1)
        m.feed(0, 0, n0)
        for lean, name in job["arms"]:
            m.set(parse_lean(lean))
            if both:
                # an expert in both tiers is the card's to compute, by the uses before it, and a card rounds otherwise than the CPU:
                # an exact text repeats bit for bit only from the same start (the tree's note, 2026-12-26)
                m.model.moe_stream_option("card_reset", 1)
            m.fork(0, 1, n0)
            w0 = None
            if over.get("moe_stream_split_follow"):
                m.model.split_follow_start(1)  # a forked sequence does not begin at 0: the tree cannot tell it is a new session
            c0, split0, sha, ms = None, m.model.split_report() if m.split else {}, hashlib.sha256(), []
            stem = f"{text}.{name}"
            with (out / f"{stem}.f16").open("wb") as rows:
                for p in range(n0, end):
                    if p == n0 + warm:
                        c0, w0 = moved(m, None), m.model.moe_stream_counters().get("layer_waits")
                    t0 = time.perf_counter()
                    row = m.feed(1, p, p + 1, True, (p,))[p]
                    ms.append(1000 * (time.perf_counter() - t0))
                    if p >= n0 + warm:
                        sha.update(row.tobytes())
                        rows.write(row.astype(np.float16).tobytes())
            split1 = m.model.split_report() if m.split else {}
            arm = {
                "text": text, "arm": name, "lean": lean_word(parse_lean(lean)), "sha256": sha.hexdigest(), "ms": ms[warm:], "warm_ms": ms[:warm],
                "tok_s": 1000 * scored / sum(ms[warm:]), "counted": moved(m, c0),
                "waits": layer_waits(w0, m.model.moe_stream_counters().get("layer_waits")), "written": [int(v) for v in m.ids[n0 + warm + 1 : end + 1]],
                "split": {"before": split0, "after": split1}, "rows": f"{stem}.f16", "n_vocab": len(row), "mib": lean_cards.cards_mib(),
            }  # fmt: skip
            rec["arms"].append(arm)
            save()
            print(f"  {stem}: {arm['tok_s']:.2f} tok/s, {arm['counted'].get('misses', 0) / scored:.1f} misses a token", flush=True)
    m.ctx.memory_seq_rm(0, -1, -1)
    m.ctx.memory_seq_rm(1, -1, -1)
    if job["prompts"]:
        m.ids = [t for _, path in job["texts"] for t in tokens(path)]
        most = min(u * n for u, n, _, _ in job["prompts"])
        keep = tuple(range(sizes["every"] - 1, most, sizes["every"]))  # what every size has read
        for ub, n, lean, name in job["prompts"]:
            if len(m.ids) < ub * n:
                raise SystemExit(f"the prompt text has {len(m.ids)} tokens, {ub * n} are wanted")
            m.set(parse_lean(lean))
            m.n_batch, c0, ms, got = ub, moved(m, None), [], {}
            for i in range(n):
                t0 = time.perf_counter()
                got |= m.feed(0, i * ub, (i + 1) * ub, keep=keep)
                ms.append(1000 * (time.perf_counter() - t0))
            m.ctx.memory_seq_rm(0, -1, -1)
            rows = np.stack([got.pop(p) for p in keep])
            rows.astype(np.float16).tofile(out / f"prompt.{name}.f16")
            arm = {"arm": name, "ub": ub, "lean": lean_word(parse_lean(lean)), "ms": ms, "tok_s": 1000 * ub * n / sum(ms), "counted": moved(m, c0),
                   "rows": f"prompt.{name}.f16", "n_vocab": rows.shape[1], "positions": len(keep),
                   "written": [int(m.ids[p + 1]) for p in keep]}  # fmt: skip
            rec["prompts"].append(arm)
            save()
            print(f"  prompt.{name}: {arm['tok_s']:.1f} tok/s, a micro-batch {[round(v / 1000, 1) for v in ms]} s", flush=True)
    rec["complete"] = True
    save()
    m.close()
    return 0


# ---- the analysis: no model in memory -------------------------------------------------------------------------------------------------


def logp(row) -> np.ndarray:
    x = np.asarray(row, np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def distance(ref: Path, ours: Path, n_vocab: int, written: list) -> dict:
    """KLD (reference || ours), first choices and the written token's log-probability, a row at a time."""
    a, b = (np.memmap(p, np.float16, "r").reshape(-1, n_vocab) for p in (ref, ours))
    if len(a) != len(b) or len(a) != len(written):
        raise Stop(f"{ours}: {len(b)} rows against the reference's {len(a)} and {len(written)} written tokens")
    kld, same, nats = [], [], []
    for x, y, w in zip(a, b, written):
        lx, ly = logp(x), logp(y)
        kld.append(max(0.0, float((np.exp(lx) * (lx - ly)).sum())))
        same.append(int(lx.argmax()) == int(ly.argmax()))
        nats.append(float(ly[w] - lx[w]))
    return {"kld": kld, "same": same, "nats": nats}


def priced(mine: list) -> dict | None:
    """The waits of an arm's texts together: the share of layers that missed 0, 1, 2, 3, 4+ experts, what each kind waited, and the arm's speed had a
    lone miss come in LONE_RAW_US. A layer saves no more than it stood still for the miss, so the speed is AT MOST that: of two means the smaller is taken."""
    if not all(x.get("waits") for x in mine):
        return None
    kinds = [{k: sum(x["waits"][i][k] for x in mine) for k in ("visits", "load_us", "stall_us")} for i in range(5)]
    visits = sum(k["visits"] for k in kinds)
    if not visits:
        return None
    out = {"share": [k["visits"] / visits for k in kinds], "load ms": [], "load ms p50": [], "stall ms": []}
    for i, k in enumerate(kinds):
        n = k["visits"]
        hist = np.sum([x["waits"][i]["hist"] for x in mine], axis=0)
        out["load ms"].append(k["load_us"] / n / 1000 if n else None)
        out["stall ms"].append(k["stall_us"] / n / 1000 if n else None)
        out["load ms p50"].append((int(np.searchsorted(np.cumsum(hist), hist.sum() / 2)) + 0.5) * WAIT_BIN_US / 1000 if n else None)
    lone, ms = kinds[1], sum(v for x in mine for v in x["ms"])
    n = lone["visits"]
    saved_ms = min(lone["stall_us"], max(0, lone["load_us"] - n * LONE_RAW_US)) / 1000
    out["tok/s, lone miss raw"] = 1000 * sum(len(x["ms"]) for x in mine) / (ms - saved_ms)
    return out


def table(a) -> int:
    """Every reading beside what REHEARSAL.md registered, and the checks. 0 when every check holds: a figure outside its band is a finding, not
    a failure."""
    out = a.out / a.tag
    loads = {n: json.loads((out / n / "load.json").read_text()) for n in LOADS if (out / n / "load.json").exists()}
    if not loads:
        raise Stop(f"no load was read under {out}")
    # MiMo's figures say nothing of a small model's
    want = expected() if all(doc["job"]["registered"] for doc in loads.values()) else {}
    readings, checks = {}, {}
    where = (a.out / a.reference if a.reference else out) / "today"
    base = {}
    if (where / "load.json").exists():
        base = {x["text"]: where / x["rows"] for x in json.loads((where / "load.json").read_text())["arms"] if x["arm"] == "exact"}
    elif a.reference:
        raise Stop(f"--reference: no load `today` was read under {where}")
    for name, doc in loads.items():
        checks[f"{name}: the load ran to its end"] = bool(doc.get("complete"))
        texts: dict = {}
        for x in doc["arms"]:
            texts.setdefault(x["text"], {})[x["arm"]] = x
        for text, by in texts.items():
            shas = {x["sha256"] for n, x in by.items() if n.startswith("exact")}
            checks[f"{name}, {text}: the exact arms are the same bits"] = len(shas) == 1
        for arm in dict.fromkeys(x["arm"].split(".")[0] if x["arm"].startswith("exact") else x["arm"] for x in doc["arms"]):
            mine = [x for x in doc["arms"] if x["arm"] == arm or (arm == "exact" and x["arm"].startswith("exact"))]
            ms = [v for x in mine for v in x["ms"]]
            row = {"tok/s": 1000 * len(ms) / sum(ms), "tok/s by arm": [round(x["tok_s"], 3) for x in mine]}
            row["arms"] = {f"{x['text']} {x['arm']}": [len(x["ms"]), sum(x["ms"]), x["counted"].get("misses", 0)] for x in mine}  # tokens, ms, misses
            waits = priced(mine)
            if waits:
                row |= {"waits": waits, "tok/s, lone miss raw": waits["tok/s, lone miss raw"]}
            row["misses a token"] = sum(x["counted"].get("misses", 0) for x in mine) / len(ms)
            first = [x for x in mine if x["arm"] == arm]
            if base and not (name == "today" and arm == "exact") and all(x["text"] in base for x in first):
                d = {x["text"]: distance(base[x["text"]], out / name / x["rows"], x["n_vocab"], x["written"]) for x in first}
                pool = {k: np.array([v for t in d.values() for v in t[k]], float) for k in ("kld", "same", "nats")}
                row |= {"kld": pool["kld"].mean(), "kld median": np.median(pool["kld"]), "first": 100 * pool["same"].mean(),
                        "ppl": 100 * (np.exp(-pool["nats"].mean()) - 1), "ppl error": 100 * pool["nats"].std() / len(pool["nats"]) ** 0.5,
                        "kld by text": {t: float(np.mean(v["kld"])) for t, v in d.items()}}  # fmt: skip
            readings[f"{name}.{arm}"] = row
            if arm == "resident":
                checks[f"{name}: resident only loads nothing"] = all(not x["counted"].get(k) for x in mine for k in ("misses", "ahead", "preloads", "reads"))
        if name == "follows":
            moved_ = [(x["split"]["after"].get("follow") or {}).get("swaps", 0) for x in doc["arms"]]
            checks["follows: the member's set moved"] = bool(moved_) and moved_[-1] > 0
        late = [m["timeouts"] for x in doc["arms"] for m in _members(x["split"]["after"])]
        if late:
            checks[f"{name}: no reply was late"] = not any(late)
        by = {x["arm"]: x for x in doc["prompts"]}
        smallest = min(by.values(), key=lambda x: x["ub"], default=None)
        for arm, x in by.items():
            row = {"tok/s": x["tok_s"], "arms": {arm: [x["ub"] * len(x["ms"]), sum(x["ms"]), 0]}, "a micro-batch, s": [round(v / 1000, 1) for v in x["ms"]]}
            if x is not smallest:  # reading in another size is other sums, not another model
                d = distance(out / name / smallest["rows"], out / name / x["rows"], x["n_vocab"], x["written"])
                row |= {"kld against the smallest": float(np.mean(d["kld"])), "first against it": 100 * float(np.mean(d["same"]))}
            readings[f"{name}.prompt.{arm}"] = row
    fixed = readings
    if "tiers" not in loads and a.reference and (a.out / a.reference / "table.json").exists():
        fixed = json.loads((a.out / a.reference / "table.json").read_text())["readings"]
    for arm in [k for k in readings if k.split(".")[0] in BESIDE_TIERS]:
        other = fixed.get("tiers." + arm.split(".", 1)[1])
        # the texts and arms both loads ran, and no other: a third exact arm finds a warmer store
        both = [n for n in readings[arm]["arms"] if other and n in other["arms"]]
        if both:
            (n1, ms1, m1), (n2, ms2, m2) = (np.sum([r["arms"][n] for n in both], axis=0) for r in (readings[arm], other))
            readings[arm]["tok/s, %"] = 100 * ((n1 / ms1) / (n2 / ms2) - 1)
            if m2:
                readings[arm]["misses, %"] = 100 * ((m1 / n1) / (m2 / n2) - 1)
    lines = ["| arm | reading | read | registered | |", "|---|---|---|---|---|"]
    if not want:
        lines = ["| arm | tok/s | misses a token | KLD | first choice, % |", "|---|---|---|---|---|"]
        for arm, r in readings.items():
            cells = [r["tok/s"], r.get("misses a token"), r.get("kld", r.get("kld against the smallest")), r.get("first", r.get("first against it"))]
            lines.append(f"| {arm} | " + " | ".join("" if c is None else f"{c:.4g}" for c in cells) + " |")
    for (arm, what), (low, mid, high) in want.items():
        got = readings.get(arm, {}).get(what)
        if got is not None:
            lines.append(f"| {arm} | {what} | {got:.4g} | {mid:g} ({low:g} to {high:g}) | {'in the band' if low <= got <= high else 'UNDER' if got < low else 'OVER'} |")
    if want:  # a top speed, not a quality anybody would serve (the operator, 2026-12-26)
        for arm, r in readings.items():
            if arm.endswith(".resident"):
                lines += [f"| {arm} | {what} | {r[what]:.4g} | recorded, not judged | |" for what in ("kld", "first", "ppl") if what in r]
    lines += ["", f"What a layer waited for its loads, by how many experts it missed, and the speed at most if a lone one came in {LONE_RAW_US / 1000} ms:", ""]
    if any("waits" in r for r in readings.values()):
        lines += ["| arm | layers that missed 0 / 1 / 2 / 3 / 4+, % | from the routing to the last load, ms, mean | p50 | stood still for it, ms, mean | tok/s | lone miss raw |", "|" + "---|" * 7]
        show = lambda v, f=1.0: " / ".join("-" if x is None else f"{f * x:.2f}" if f == 1.0 else f"{f * x:.0f}" for x in v)  # noqa: E731
        for arm, r in readings.items():
            if "waits" in r:
                w = r["waits"]
                lines.append(f"| {arm} | {show(w['share'], 100)} | {show(w['load ms'])} | {show(w['load ms p50'])} | {show(w['stall ms'])} | {r['tok/s']:.3g} | {w['tok/s, lone miss raw']:.3g} |")
    else:
        lines.append("NOT PRICED: this bundle's loader does not count `layer_waits`.")
    text = "\n".join(lines + ["", *(f"- [{'ok' if ok else 'FAILED'}] {what}" for what, ok in checks.items())])
    (out / "table.json").write_text(json.dumps({"readings": readings, "checks": checks}, indent=1, default=float))
    (out / "table.md").write_text(text + "\n")
    print(text)
    if not all(checks.values()):
        print("FAILED")
    return 0 if all(checks.values()) else 1


def _members(report: dict) -> list:
    """The members of a split's report that count timeouts (the tree's own JSON: one member at the top, or a list)."""
    return [m for m in (report.get("members") or [report]) if isinstance(m, dict) and "timeouts" in m]


# ---- the window ------------------------------------------------------------------------------------------------------------------------


def meminfo(key: str) -> float:
    line = next(ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith(key + ":"))
    return int(line.split()[1]) / 1048576


class Window:
    registered = True  # REHEARSAL.md's bands are of these loads

    def __init__(self, a, loads: dict, sizes: dict, texts: list) -> None:
        self.a, self.loads, self.sizes, self.texts = a, loads, sizes, texts
        self.out = a.out / a.tag
        self.env = dict(e.split("=", 1) for e in a.env)

    def guard(self, load: Load) -> None:
        import rung4 as R

        used = R.used_mib()
        if any(v > R.FREE_MIB for v in used):
            raise Stop(f"the cards are in use ({used} MiB): stop what holds them first")
        if R.answers(8008):
            raise Stop("a server answers on port 8008: this script stops no server; stop it first")
        print(subprocess.run([sys.executable, str(HERE.parent / "split/drop_cache.py"), *READS], capture_output=True, text=True, check=False).stdout.strip())
        if meminfo("MemFree") < load.free_gib:
            raise Stop(f"{meminfo('MemFree'):.0f} GiB of memory are free and this load wants {load.free_gib:.0f}")

    def member(self, name: str, load: Load):
        """The Mac's member with this load's placement, LOADED; None for a load without one."""
        import rung4 as R
        from core.config import load_named_config

        split = load_named_config(load.config).model.split
        if split is None or "moe_stream_split" in load.over:
            return None
        a = SimpleNamespace(
            mac_sh=self.a.mac_sh, mac_dir=self.a.mac_dir, out=self.out, tag=name, placement=split.placement, mac_bin=self.a.mac_bin,
            mac_model=str(split.members[0].model), rig_addr=str(split.listen_address), member_addr=str(split.members[0].address), mac_lock=self.a.mac_lock,
        )  # fmt: skip
        m = R.AgentMember(a, split.listen_port)
        end = time.time() + 300
        while "LOADED" not in m.said():
            if not m.alive() or time.time() > end:
                said = m.said()[-600:]
                m.stop()
                raise Stop(f"the Mac's member did not load: {said}")
            time.sleep(1)
        return m

    def child_env(self) -> dict:
        from onboarding._gate import worker_env

        return worker_env()

    def run(self, name: str, load: Load) -> None:
        there = self.out / name
        there.mkdir(parents=True, exist_ok=True)
        if (there / "load.json").exists():
            raise Stop(f"{there}/load.json exists: a load is not written over, give another --tag")
        self.guard(load)
        job = {
            "config": load.config, "bundle": self.a.bundle, "over": load.over, "env": {**load.env, **self.env}, "arms": load.arms, "prompts": load.prompts,
            "sizes": self.sizes, "texts": [t for t in self.texts if t[0] in load.texts], "commit": self.commit(), "registered": self.registered,
        }  # fmt: skip
        (there / "job.json").write_text(json.dumps(job, indent=1))
        print(f"\n== {name}: {load.config}, {load.minutes[0]} minutes expected, {load.minutes[1]} at most; switches {job['env'] or 'the config’s'}", flush=True)
        member = self.member(name, load)
        try:
            self.child(name, load, there)
        finally:
            if member is not None:
                member.stop()

    def commit(self) -> str:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()

    def child(self, name: str, load: Load, there: Path) -> None:
        end, low = time.time() + 60 * load.minutes[1], None
        with (there / "log.txt").open("w") as log:
            p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "arms", "--job", str(there / "job.json")], cwd=LLMVP, env=self.child_env(), stdout=log, stderr=subprocess.STDOUT)
            try:
                while p.poll() is None:
                    time.sleep(1)
                    spare = meminfo("MemAvailable")
                    low = min(spare, low or spare)
                    if spare < SPARE_GIB:
                        raise Stop(f"{name}: {spare:.1f} GiB of memory are left: the load is ended before the machine kills something else")
                    if time.time() > end:
                        raise Stop(f"{name}: over its {load.minutes[1]} minutes")
            finally:
                if p.poll() is None:
                    p.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        p.wait(30)
                    if p.poll() is None:
                        p.kill()
                        p.wait()
        said = (there / "log.txt").read_text(errors="replace")
        print("\n".join(ln for ln in said.splitlines() if ln.startswith("  ") and "tok/s" in ln))
        from inference.attention_record import notices

        for line in notices(said):  # a new bundle has no attention record: its readings say so
            print(line, flush=True)
        if p.returncode:
            raise Stop(f"{name}: the load ended with {p.returncode}: {said[-1500:]}")
        print(f"{name}: done; at least {low:.0f} GiB of memory stayed available", flush=True)

    def go(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        stopped = None
        try:
            for name, load in self.loads.items():
                self.run(name, load)
        except Stop as exc:
            stopped = str(exc)
        # in a process of its own, after every model's has ended
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "table", "--tag", self.a.tag, "--out", str(self.a.out), *(["--reference", self.a.reference] if self.a.reference else [])], check=False).returncode
        if stopped:
            print(f"STOPPED: {stopped}", flush=True)
        return 1 if stopped else done


class Rehearsal(Window):
    """OLMoE on this machine's CPU, the cards hidden, a real split-member on the loopback: every line of the window's path but the guards and the
    Mac. A bundle whose loader has the tiers runs them; on any other the third load is the card slots alone, and says so."""

    PORT, registered = 47719, False

    def guard(self, load: Load) -> None:
        if meminfo("MemAvailable") < 8:
            raise Stop("a rehearsal takes 4 GiB, and less than 8 are available")

    def child_env(self) -> dict:
        return {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    def member(self, name: str, load: Load):
        if "moe_stream_split" in load.over:
            return None
        bins = self.a.tree / "build-cpu/bin"
        log = (self.out / name / "member.log").open("w")
        p = subprocess.Popen(
            [str(bins / "split-member"), "--model", str(self.a.model), "--placement", str(self.a.placement), "--rig", f"127.0.0.1:{self.PORT}",
             "--address", "127.0.0.1", "--refuse-if-port", "0", "--margin-mib", "0", "--device", "CPU"],
            env={**self.child_env(), "LD_LIBRARY_PATH": str(bins)}, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        end = time.time() + 60
        while "LOADED" not in Path(log.name).read_text():
            if p.poll() is not None or time.time() > end:
                p.kill()
                raise Stop(f"the member did not load: {Path(log.name).read_text()[-500:]}")
            time.sleep(0.2)
        return SimpleNamespace(stop=lambda: (p.terminate(), p.wait(30)))


def rehearsal(a) -> int:
    from core.config import MOE_TIER_SWITCHES
    from inference.llama_compat import switch_known
    from ouro_llama import resolve_bundle

    out = a.out / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "persona.md").write_text("You answer briefly.\n")
    has = all(switch_known(resolve_bundle(a.bundle) / "lib", s) for s in MOE_TIER_SWITCHES)
    print("the bundle has the tiers" if has else "STUB: this bundle's loader has no tiers; the load `tiers` is its card slots, with the member")
    tiers = "  moe_stream_slots: 2\n  moe_stream_host_gib: 0.7\n  moe_stream_prompt_slots: 2\n" if has else "  moe_stream_slots: 16\n"

    def config(name: str, placed: str) -> str:
        path = out / f"{name}.yaml"
        path.write_text(f"""extends: {TODAY}
cache_strategy: batched
model:
  swa_full: true
  name: {name}
  family: chatml
  path: {a.model}
  n_ctx: 4096
  model_max_context: 4096
  n_batch: 512
  n_ubatch: 512
  n_gpu_layers: 0
  split_mode: none
  tensor_split: null
  flash_attn_type: "off"
{placed}  moe_stream_direct: false
  moe_stream_split_listen: "127.0.0.1:{Rehearsal.PORT}"
  moe_stream_split_members: ["127.0.0.1"]
  moe_stream_split_member_models: [{a.model}]
  moe_stream_split_placement: {a.placement}
  thinking_available: false
  thinking: "off"
  ouro_env: {{LLAMA_MOE_STREAM_RAM_CACHE_GB: "1", LLAMA_MOE_STREAM_PREFETCH: "2", LLAMA_MOE_STREAM_UPLOAD_AHEAD: "1", LLAMA_MOE_STREAM_SKIP_WAVES: "1"}}
prompt:
  persona_file: {out / "persona.md"}
knowledge:
  tokens_bin: {out / "olmoe.tokens.bin"}
""")
        return str(path)

    served = config("olmoe-today", "  moe_stream_slots: 24\n")
    small = lambda ps: tuple((u // 8, n, lean, f"{u // 8}{name[len(str(u)) :]}") for u, n, lean, name in ps)  # noqa: E731
    loads = {
        "today": Load(served, (4, 15), 0, LEANED),
        "cards": Load(served, (2, 10), 0, TWICE, over={**ALONE, "moe_stream_slots": 16}),
        "tiers": Load(config("olmoe-tiers", tiers), (6, 20), 0, LEANED, prompts=small(PROMPTS), tiers=has),
        "chunk128": Load(str(out / "olmoe-tiers.yaml"), (2, 10), 0, LOADS["chunk128"].arms, env=LOADS["chunk128"].env, prompts=small(PROMPTS)[:1], tiers=has, texts=SCORED[:2]),
        "onecard": Load(str(out / "olmoe-tiers.yaml"), (2, 10), 0, (), over={"moe_stream_prompt_cards": 1} if has else {}, prompts=small(PROMPTS)[:2], tiers=has),
        "follows": Load(str(out / "olmoe-tiers.yaml"), (3, 15), 0, AGAIN, over={"moe_stream_split_follow": True}, tiers=has),
    }
    sizes = {"prompt": 64, "warm": 8, "scored": 24, "every": 16}
    return Rehearsal(a, {n: loads[n] for n in a.loads.split(",")}, sizes, texts()).go()


def texts() -> list:
    return [(t, str(TEXTS / f"text_{t}.txt")) for t in SCORED]


def plan(a) -> int:
    names = a.loads.split(",")
    for n in names:
        x = LOADS[n]
        print(f"{n}: {x.config}, {x.minutes[0]} GPU minutes expected, {x.minutes[1]} at most; {len(x.arms)} arms on each of {len(x.texts)} texts, {len(x.prompts)} of prompts")
    print(f"in all {sum(LOADS[n].minutes[0] for n in names)} expected, {sum(LOADS[n].minutes[1] for n in names)} at most, and some 3 minutes a member")
    for (arm, what), (low, mid, high) in expected().items():
        if arm.split(".")[0] in names:
            print(f"  {arm:28} {what:6} {mid:g} ({low:g} to {high:g})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("plan", "window", "table", "rehearse", "arms"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--tag", default="", help="this window's name: its folder under --out")
    ap.add_argument("--loads", help=f"default: {','.join(FIRST)}; rehearse: every one")
    ap.add_argument("--reference", help="another window's tag, whose `today` the distances are taken from (default: this one's)")
    ap.add_argument("--bundle", help="the side bundle, a name or a path: every load runs on it")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="a loader's switch on top of the config's; repeat")
    ap.add_argument("--mac-sh", type=Path, help="the ssh wrapper to the Mac")
    ap.add_argument("--mac-dir", default="~/tmp/kimi_shape_20261226/member")
    ap.add_argument("--mac-bin", help="the member of the bundle's own commit, on the Mac")
    ap.add_argument("--mac-lock", default="~/tmp/GPU_LOCK")
    ap.add_argument("--job", type=Path, help="arms: the load's description (window writes it)")
    ap.add_argument("--tree", type=Path, help="rehearse: a tree with build-cpu")
    ap.add_argument("--model", type=Path, default=Path.home() / "models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf", help="rehearse")
    ap.add_argument("--placement", type=Path, help="rehearse: the small model's placement")
    a = ap.parse_args()
    a.out = a.out.expanduser().resolve()
    a.loads = a.loads or ",".join(LOADS if a.what == "rehearse" else FIRST)
    unknown = [n for n in a.loads.split(",") if n not in LOADS]
    if unknown:
        ap.error(f"no load {unknown}: {list(LOADS)}")
    if a.what in ("window", "rehearse", "table") and not a.tag:
        ap.error("--tag names the window")
    if any(not re.fullmatch(r"[A-Z0-9_]+=.*", e) for e in a.env):
        ap.error("--env takes NAME=VALUE")
    # a window that is told to stop still ends its load and its member
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by a signal"))
    try:
        if a.what == "plan":
            return plan(a)
        if a.what == "table":
            return table(a)
        if a.what == "arms":
            return arms(a)
        sys.path[:0] = [str(LLMVP), str(HERE.parent / "split")]
        if a.what == "rehearse":
            if not (a.bundle and a.tree and a.placement):
                ap.error("rehearse needs --bundle, --tree and --placement")
            return rehearsal(a)
        if not (a.bundle and a.mac_sh and a.mac_bin):
            ap.error("window needs --bundle, --mac-sh and --mac-bin")
        return Window(a, {n: LOADS[n] for n in a.loads.split(",")}, {**SIZES, "every": 64}, texts()).go()
    except Stop as exc:
        print(f"STOPPED: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
