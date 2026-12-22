#!/usr/bin/env python3
"""Rung 1 of the rig + Mac split (PLAN.md, "Rung 1: offline replays"; 2026-12-22): the placement grid, the held-out
check, the lean replay and the registered prediction's inputs, from a routing log. CPU only, no server, no GPU.

    rung1.py prep    --model M --log L --out DIR   the router's logits for every record, the replica check
    rung1.py grid    --model M --log L --out DIR   gain against the member's budget and the card slots, held out
    rung1.py lean    --model M --log L --out DIR   leans 0.25 / 0.5 / 1 with and without the member's set favoured
    rung1.py predict --log L --out DIR [--rtt F]   tok/s against the round trip, exact and under the leans
    rung1.py placed  --log L --out DIR --placement F [--rtt F]   the placement file over a rung-4 run's windows
    rung1.py report  --log L --out DIR             the tables RESULTS.md and PREDICTION.md quote (tables.md)

Held out: the log's tokens are cut in two halves (A = the first, B = the second). A placement ranked on one half is
scored on the other; the replay runs the whole log (so the caches are warm) and counts only the scored half.

The loads model (PLAN.md section 4): a layer's stall is its loads times the time of one load, and a load costs the
same whether the RAM cache or a drive serves it (the upload is the wall). The time of one load is calibrated, for
each measured configuration, as its measured stall a layer over the loads a layer-token this replay gives the same
configuration without a member; so with no member the prediction gives back the measured speed by construction.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as P  # noqa: E402

GIB = 1 << 30
BUDGETS_GIB = (8, 16, 32, 48, 64, 80, 96, 112)
MAIN_BUDGET_GIB = 96  # PLAN.md section 4, the dedicated budget [rev 2]
SLOTS = (12, 16, 17)
LEANS = (0.25, 0.5, 1.0)
#: RAM-cache slots: production's pack3 at 96 GiB (5,278 of 18.62 MiB, its load lines); the logged run's raw
#: slabs (5,131 of 19.16 MiB), for the calibration against the log's own record
RAM_SLOTS = 5278
RAM_SLOTS_LOGGED_RUN = 5131

# The measured figures the prediction uses (PLAN.md section 4, "measured"): T0, and each configuration's speed.
# The stall a layer is (1000 / tok/s - T0) / 69.
PLAN = {
    "T0_ms": 29.0,
    "configs": {
        "bench": {
            "slots": 17,
            "tok_s": {0.0: 3.45, 0.5: 6.03, 1.0: 8.22},
            "what": "17 slots, 8k, stripe_window",
        },
        "production": {
            "slots": 12,
            "tok_s": {0.0: 2.87, 0.5: 4.56, 1.0: 5.86},
            "what": "12 slots / 114,688 through LLMVP",
        },
    },
    # the Mac's compute for n experts, one token (Metal, MLX f16, d 4096 x m 3072: MiMo's expert has the same 37.7 M
    # weights as 6144 x 2048): c(n) = 0.22 + 0.18 n ms; the framing 0.05 ms
    "c0_ms": 0.22,
    "c1_ms": 0.18,
    "framing_ms": 0.05,
    "f_plan": 0.55,
}


def halves(log) -> dict:
    h = log.n_tokens // 2
    return {"A": (0, h), "B": (h, log.n_tokens)}


def other(d: str) -> str:
    return "B" if d == "A" else "A"


def scored(log, rng) -> np.ndarray:
    return (log.token >= rng[0]) & (log.token < rng[1])


# ------------------------------------------------------------------------------------------------------------ prep


def cmd_prep(a) -> None:
    log = P.read_log(a.log)
    model = P.read_model(a.model)
    router = P.read_router(model, log.layers)
    logits = np.zeros((len(log.layer), log.n_expert), dtype=np.float32)
    same = total = exact_rows = 0
    for b in log.layers:
        rows = np.flatnonzero(log.layer == b)
        for lo in range(0, len(rows), 256):
            part = rows[lo : lo + 256]
            x = log.x(part).astype(np.float64)
            lg = x @ router.gate[b].astype(np.float64).T
            logits[part] = lg
            sel = router.probs(lg) + router.bias.get(b, 0.0)
            mine = np.argsort(-sel, axis=1, kind="stable")[:, : log.n_used]
            for r, row in zip(part, mine):
                k = len(set(row.tolist()) & set(log.ids[r].tolist()))
                same += k
                exact_rows += k == log.n_used
                total += log.n_used
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "logits.npy", logits)
    np.savez(
        a.out / "router_bias.npz",
        **{
            str(b): router.bias.get(b, np.zeros(log.n_expert, np.float32))
            for b in log.layers
        },
    )
    rep = {
        "log": str(a.log),
        "model": str(a.model),
        "gating": router.gating,
        "records": int(len(log.layer)),
        "tokens": log.n_tokens,
        "replica_ids": f"{same} of {total}",
        "replica_share": same / total,
        "replica_records_exact": f"{exact_rows} of {len(log.layer)}",
    }
    (a.out / "prep.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


def load_router(out: Path, model: P.Model) -> P.Router:
    z = np.load(out / "router_bias.npz")
    func = int(model.key("expert_gating_func", 1))
    return P.Router(
        gate={}, bias={int(k): z[k] for k in z.files}, gating=P.GATING[func]
    )


# ------------------------------------------------------------------------------------------------------------ grid


def _summary(log, rep, mask, base=None) -> dict:
    m = mask
    loads = rep.loads[m].astype(np.float64)
    out = {
        "loads": float(loads.mean()),
        "from_ram": float(rep.ram_hits[m].mean()),
        "from_drive": float((loads - rep.ram_hits[m]).mean()),
        "slot_hits": float(rep.slot_hits[m].mean()),
        "remote": float(rep.remote[m].mean()),
        "remote_zero_share": float((rep.remote[m] == 0).mean()),
        "remote_p90": float(np.percentile(rep.remote[m], 90)),
    }
    if base is not None:
        out["f_loads_saved"] = 1.0 - out["loads"] / float(base.loads[m].mean())
    return out


def _grid_task(args) -> list:
    log_path, model_path, slots, direction, policy, allocation, budgets = args
    log = P.read_log(log_path)
    model = P.read_model(model_path)
    cost = model.expert_bytes()
    hv = halves(log)
    rank_rng, score_rng = hv[direction], hv[other(direction)]
    m = scored(log, score_rng)
    base = P.simulate(log, slots, ram_slots=RAM_SLOTS)
    ranked = P.simulate(log, slots, tally=rank_rng)
    counts = ranked.misses if policy == "misses" else ranked.uses
    counts = {
        b: counts[i] / (rank_rng[1] - rank_rng[0]) for i, b in enumerate(log.layers)
    }
    # the static share (PLAN.md's 12-19 curve): the baseline's card misses in the scored half on the member's set
    base_miss = P.simulate(log, slots, tally=score_rng).misses
    rows = []
    for gib in budgets:
        remote = P.choose(counts, cost, gib * GIB, allocation)
        rep = P.simulate(log, slots, remote=remote, ram_slots=RAM_SLOTS)
        mem = np.zeros((len(log.layers), log.n_expert), dtype=bool)
        for i, b in enumerate(log.layers):
            mem[i, remote[b]] = True
        static_hit = int((base_miss * mem).sum())
        static_all = int(base_miss.sum())
        n_exp = sum(len(v) for v in remote.values())
        row = {
            "slots": slots,
            "ranked_on": direction,
            "scored_on": other(direction),
            "policy": policy,
            "allocation": allocation,
            "budget_gib": gib,
            "experts": n_exp,
            "experts_a_layer": n_exp / len(log.layers),
            "static_share_of_card_misses": static_hit / static_all,
            **_summary(log, rep, m, base),
        }
        row["baseline_loads"] = float(base.loads[m].mean())
        if gib == MAIN_BUDGET_GIB:
            row["_records"] = {
                "loads": rep.loads,
                "ram_hits": rep.ram_hits,
                "remote": rep.remote,
            }
        rows.append(row)
    return rows


def cmd_grid(a) -> None:
    log = P.read_log(a.log)
    t0 = time.time()
    tasks = [
        (str(a.log), str(a.model), s, d, pol, alloc, BUDGETS_GIB)
        for s in SLOTS
        for d in ("A", "B")
        for pol in ("misses", "uses")
        for alloc in ("even", "uneven")
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = [r for rows in ex.map(_grid_task, tasks) for r in rows]
    arrays = {}
    for r in results:
        rec = r.pop("_records", None)
        if rec is not None:
            key = f"s{r['slots']}_{r['ranked_on']}_{r['policy']}_{r['allocation']}"
            for k, v in rec.items():
                arrays[f"{key}_{k}"] = v
    # baselines (no member) and the in-sample check at the main budget
    model = P.read_model(a.model)
    cost = model.expert_bytes()
    extra = []
    hv = halves(log)
    for s in SLOTS:
        base = P.simulate(log, s, ram_slots=RAM_SLOTS)
        for k in ("loads", "ram_hits", "remote"):
            arrays[f"s{s}_base_{k}"] = getattr(base, k)
        for d in ("A", "B"):
            m = scored(log, hv[d])
            extra.append(
                {
                    "slots": s,
                    "scored_on": d,
                    "what": "baseline, no member",
                    **_summary(log, base, m),
                }
            )
        ranked = P.simulate(log, s, tally=hv["B"])
        counts = {b: ranked.misses[i] for i, b in enumerate(log.layers)}
        remote = P.choose(counts, cost, MAIN_BUDGET_GIB * GIB, "even")
        rep = P.simulate(log, s, remote=remote, ram_slots=RAM_SLOTS)
        m = scored(log, hv["B"])
        extra.append(
            {
                "slots": s,
                "scored_on": "B",
                "what": "IN-SAMPLE: ranked on B, misses, even",
                **_summary(log, rep, m, base),
            }
        )
        rng = np.random.default_rng(1)
        per = {b: len(v) for b, v in remote.items()}
        rand = {
            b: sorted(rng.choice(log.n_expert, per[b], replace=False).tolist())
            for b in log.layers
        }
        rep = P.simulate(log, s, remote=rand, ram_slots=RAM_SLOTS)
        extra.append(
            {
                "slots": s,
                "scored_on": "B",
                "what": "random set, same count a layer",
                **_summary(log, rep, m, base),
            }
        )
    # the calibration against the logged run (17 slots, the run's RAM cache)
    cal = P.simulate(log, 17, ram_slots=RAM_SLOTS_LOGGED_RUN)
    w = log.where
    calib = {
        "replay_loads_total": int(cal.loads.sum()),
        "replay_a_layer_token": {
            "slot_hits": float(cal.slot_hits.mean()),
            "loads": float(cal.loads.mean()),
            "from_ram": float(cal.ram_hits.mean()),
            "from_drive": float((cal.loads.astype(int) - cal.ram_hits).mean()),
        },
        "log_where_a_layer_token": {
            k: float((w == c).sum() / len(w))
            for k, c in (("slot", 0), ("ram", 1), ("drive", 2))
        },
    }
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "grid_records.npz", **arrays)
    out = {
        "log": str(a.log),
        "halves": hv,
        "ram_slots": RAM_SLOTS,
        "calibration": calib,
        "rows": results,
        "extra": extra,
    }
    (a.out / "grid.json").write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"grid: {len(results)} rows in {time.time() - t0:.0f} s; calibration {json.dumps(calib)}"
    )


# ------------------------------------------------------------------------------------------------------------ lean


def _lean_task(args) -> dict:
    log_path, model_path, out_dir, slots, lean, variant = args
    log = P.read_log(log_path)
    model = P.read_model(model_path)
    router = load_router(Path(out_dir), model)
    logits = np.load(Path(out_dir) / "logits.npy", mmap_mode="r")
    hv = halves(log)
    remote = None
    if variant != "today":
        counts = P.simulate(log, slots, tally=hv["A"]).misses
        counts = {b: counts[i] for i, b in enumerate(log.layers)}
        remote = P.choose(counts, model.expert_bytes(), MAIN_BUDGET_GIB * GIB, "even")
    kw = dict(
        remote=remote,
        ram_slots=RAM_SLOTS,
        favour_remote=variant == "split, member favoured",
    )
    if lean:
        rep = P.simulate(
            log, slots, lean=lean, logits=np.asarray(logits), router=router, **kw
        )
    else:
        rep = P.simulate(log, slots, **kw)
    m = scored(log, hv["B"])
    row = {
        "slots": slots,
        "lean": lean,
        "variant": variant,
        "scored_on": "B",
        **_summary(log, rep, m),
    }
    if lean:
        row["swapped_share"] = float(rep.swapped[m].sum() / (m.sum() * log.n_used))
        row["router_weight_kept"] = float(rep.kept[m].sum() / rep.own[m].sum())
    row["_records"] = {
        "loads": rep.loads,
        "ram_hits": rep.ram_hits,
        "remote": rep.remote,
    }
    return row


def cmd_lean(a) -> None:
    t0 = time.time()
    variants = ("today", "split, member favoured", "split, member not favoured")
    tasks = [
        (str(a.log), str(a.model), str(a.out), s, lean, v)
        for s in (12, 17)
        for lean in (0.0,) + LEANS
        for v in variants
        if not (lean == 0.0 and v == "split, member not favoured")
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_lean_task, tasks))
    arrays = {}
    for r in rows:
        rec = r.pop("_records")
        key = f"s{r['slots']}_l{r['lean']}_{r['variant'].split(',')[0]}{'_fav' if 'member favoured' in r['variant'] else ''}"
        for k, v in rec.items():
            arrays[f"{key}_{k}"] = v
    np.savez_compressed(a.out / "lean_records.npz", **arrays)
    (a.out / "lean.json").write_text(
        json.dumps({"log": str(a.log), "rows": rows}, indent=1) + "\n"
    )
    print(f"lean: {len(rows)} rows in {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------------------------------------- predict


def token_ms(
    log, mask, loads, remote, s_load, r_ms, *, every_layer=False, c0=None, c1=None
) -> np.ndarray:
    """Per token of the mask: T0 + the sum over its layers of max(local stall, the member's turn). The member's turn
    is the round trip + framing + c(n) when it is asked for n > 0 experts, and nothing when n = 0 (with
    ``every_layer``, a request goes every layer). ``r_ms``: a constant, or an array with one round trip a record.
    """
    c0 = PLAN["c0_ms"] if c0 is None else c0
    c1 = PLAN["c1_ms"] if c1 is None else c1
    local = s_load * loads[mask].astype(np.float64)
    n = remote[mask].astype(np.float64)
    r = r_ms[mask] if isinstance(r_ms, np.ndarray) else r_ms
    rt = r + PLAN["framing_ms"] + c0 + c1 * n
    if not every_layer:
        rt = np.where(n > 0, rt, 0.0)
    per = np.maximum(local, rt)
    tok = log.token[mask]
    sums = np.bincount(tok - tok.min(), weights=per)
    sums = sums[np.bincount(tok - tok.min()) > 0]
    return PLAN["T0_ms"] + sums


def measured_rtt(path: Path, size_kib: float) -> dict:
    """Rung 0's echo samples (linkbench.py's JSON), the 16 KiB ones shifted to ``size_kib`` each way by the slope
    from the 16 KiB to the 200 KiB p50 (wire time grows with the bytes; the shape of the spread is kept).
    """
    d = json.loads(path.read_text())
    by = {
        r["up"]: r
        for r in d["results"]
        if r.get("up") == r.get("down") and "samples_us" in r
    }
    s16, s200 = by[16384], by[204800]
    slope = (s200["summary_ms"]["p50"] - s16["summary_ms"]["p50"]) / (200 - 16)
    shift = slope * (size_kib - 16)
    samples = np.asarray(s16["samples_us"], dtype=np.float64) / 1000.0 + shift
    return {
        "source": str(path),
        "label": d.get("label"),
        "finished": d.get("finished"),
        "size_kib": size_kib,
        "shift_ms": shift,
        "samples_ms": samples,
        "mean": float(samples.mean()),
        "p50": float(np.median(samples)),
        "p99": float(np.percentile(samples, 99)),
    }


def break_even(log, m, loads, remote, s_load, target_ms) -> float | None:
    """The constant round trip at which the split's mean token equals ``target_ms`` (None if it never does)."""
    lo, hi = 0.0, 20.0
    f = lambda r: float(token_ms(log, m, loads, remote, s_load, r).mean())  # noqa: E731
    if f(lo) >= target_ms:
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target_ms else (lo, mid)
    return (lo + hi) / 2


def cmd_predict(a) -> None:
    log = P.read_log(a.log)
    grid = np.load(a.out / "grid_records.npz")
    lean = np.load(a.out / "lean_records.npz")
    m = scored(log, halves(log)["B"])
    n_layers = len(log.layers)
    exchange_kib = (
        4 * log.n_embd + 8 * log.n_used
    ) / 1024  # x and (ids, weights) up; the sum down is 4 * n_embd
    rtt = measured_rtt(a.rtt, exchange_kib) if a.rtt else None
    r_meas = None
    if rtt is not None:
        rng = np.random.default_rng(7)
        r_meas = rng.choice(rtt["samples_ms"], size=len(log.layer))
    r_list = (0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
    inputs = {k: v for k, v in PLAN.items()}
    if rtt is not None:
        inputs["rtt_measured"] = {k: v for k, v in rtt.items() if k != "samples_ms"}
    out = {
        "inputs": inputs,
        "exchange_kib_up": exchange_kib,
        "r_ms": r_list,
        "configs": [],
    }
    for name, cfg in PLAN["configs"].items():
        s = cfg["slots"]
        for lv, tps in cfg["tok_s"].items():
            stall = (1000.0 / tps - PLAN["T0_ms"]) / n_layers
            if lv == 0.0:
                base_loads = grid[f"s{s}_base_loads"]
                arms = {
                    f"split ({pol}, {al})": (
                        grid[f"s{s}_A_{pol}_{al}_loads"],
                        grid[f"s{s}_A_{pol}_{al}_remote"],
                    )
                    for pol, al in (
                        ("misses", "even"),
                        ("misses", "uneven"),
                        ("uses", "even"),
                    )
                }
            else:
                base_loads = lean[f"s{s}_l{lv}_today_loads"]
                arms = {
                    "split, member favoured": (
                        lean[f"s{s}_l{lv}_split_fav_loads"],
                        lean[f"s{s}_l{lv}_split_fav_remote"],
                    ),
                    "split, member not favoured": (
                        lean[f"s{s}_l{lv}_split_loads"],
                        lean[f"s{s}_l{lv}_split_remote"],
                    ),
                }
            bl = float(base_loads[m].mean())
            s_load = stall / bl
            check = float(
                np.mean(
                    token_ms(log, m, base_loads, np.zeros_like(base_loads), s_load, 0.0)
                )
            )
            for arm, (loads, remote) in arms.items():
                f = 1.0 - float(loads[m].mean()) / bl
                nbar = float(remote[m].mean())
                rows = []
                for r in r_list:
                    t = token_ms(log, m, loads, remote, s_load, r)
                    t_all = token_ms(log, m, loads, remote, s_load, r, every_layer=True)
                    plan_form = PLAN["T0_ms"] + n_layers * max(
                        (1 - f) * stall,
                        r + PLAN["framing_ms"] + PLAN["c0_ms"] + PLAN["c1_ms"] * nbar,
                    )
                    rows.append(
                        {
                            "r_ms": r,
                            "tok_s": 1000.0 / float(t.mean()),
                            "tok_s_request_every_layer": 1000.0 / float(t_all.mean()),
                            "tok_s_plan_formula_my_inputs": 1000.0 / plan_form,
                            "token_ms_p50": float(np.median(t)),
                            "token_ms_p90": float(np.percentile(t, 90)),
                        }
                    )
                row = {
                    "config": name,
                    "slots": s,
                    "lean": lv,
                    "arm": arm,
                    "today_tok_s": tps,
                    "stall_ms_a_layer": stall,
                    "baseline_loads": bl,
                    "ms_a_load": s_load,
                    "check_today_tok_s": 1000.0 / check,
                    "f_loads_saved": f,
                    "remote_a_layer_token": nbar,
                    "remote_zero_share": float((remote[m] == 0).mean()),
                    "local_stall_ms_a_layer": s_load * float(loads[m].mean()),
                    "break_even_r_ms": break_even(
                        log, m, loads, remote, s_load, 1000.0 / tps
                    ),
                    "rows": rows,
                }
                if r_meas is not None:
                    meas = {}
                    for label, c0, c1 in (
                        ("plan c(n)", PLAN["c0_ms"], PLAN["c1_ms"]),
                        ("c1 0.10", PLAN["c0_ms"], 0.10),
                        ("c1 0.05", PLAN["c0_ms"], 0.05),
                        ("c0 0.10, c1 0.05", 0.10, 0.05),
                    ):
                        t = token_ms(
                            log, m, loads, remote, s_load, r_meas, c0=c0, c1=c1
                        )
                        meas[label] = 1000.0 / float(t.mean())
                    row["tok_s_at_measured_lan"] = meas
                    row["tok_s_at_measured_lan_mean_r"] = 1000.0 / float(
                        token_ms(log, m, loads, remote, s_load, rtt["mean"]).mean()
                    )
                out["configs"].append(row)
    # the plan's own arithmetic, reproduced (f = 0.55; n = f x today's loads; a request every layer)
    repro = []
    for name, cfg in PLAN["configs"].items():
        stall = (1000.0 / cfg["tok_s"][0.0] - PLAN["T0_ms"]) / n_layers
        loads_today = {"bench": 4.85, "production": stall / (3.78 / 4.85)}[name]
        n_plan = PLAN["f_plan"] * loads_today
        c = PLAN["c0_ms"] + PLAN["c1_ms"] * n_plan
        local = (1 - PLAN["f_plan"]) * stall
        repro.append(
            {
                "config": name,
                "local_stall_ms": local,
                "c_ms": c,
                "n": n_plan,
                "tok_s_while_local_is_larger": 1000.0
                / (PLAN["T0_ms"] + n_layers * local),
                "holds_while_r_below_ms": local - PLAN["framing_ms"] - c,
            }
        )
    out["plan_reproduced"] = repro
    (a.out / "predict.json").write_text(json.dumps(out, indent=1) + "\n")
    if rtt is not None:
        print(
            f"measured LAN round trip at {exchange_kib:.1f} KiB: mean {rtt['mean']:.3f} p50 {rtt['p50']:.3f} p99 {rtt['p99']:.3f} ms"
        )
    for c in out["configs"]:
        best = {r["r_ms"]: round(r["tok_s"], 2) for r in c["rows"]}
        lan = c.get("tok_s_at_measured_lan", {})
        be = c["break_even_r_ms"]
        print(
            f"{c['config']:>10} lean {c['lean']:<4} {c['arm']:<28} today {c['today_tok_s']:.2f} (check "
            f"{c['check_today_tok_s']:.2f}) f {c['f_loads_saved']:.3f} n {c['remote_a_layer_token']:.2f} "
            f"R 0.2/0.5/1/2: {best[0.2]} / {best[0.5]} / {best[1.0]} / {best[2.0]}; LAN "
            f"{' / '.join(f'{v:.2f}' for v in lan.values())}; even at R {be if be is None else round(be, 2)}"
        )
    for r in repro:
        print(
            "plan reproduced:",
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
        )


def cmd_placed(a) -> None:
    """The placement file itself, replayed over the windows a rung-4 run of the logged text covers (the bench
    harness's reference prompt IS the logged text): the counters that run should show, and its speed. In-sample
    by construction when the file was ranked on this log."""
    log = P.read_log(a.log)
    placement = json.loads(a.placement.read_text())
    remote = {int(b): v for b, v in placement["members"][0]["layers"].items()}
    prompt = int(
        (np.bincount(log.token) < len(log.layers)).sum()
    )  # tokens whose last layer was skipped
    windows = {
        "256 generated": (prompt, prompt + 256),
        "1,024 generated": (prompt, log.n_tokens),
    }
    rtt = (
        measured_rtt(a.rtt, (4 * log.n_embd + 8 * log.n_used) / 1024) if a.rtt else None
    )
    r_meas = None
    if rtt is not None:
        r_meas = np.random.default_rng(7).choice(rtt["samples_ms"], size=len(log.layer))
    rows = []
    for name, cfg in PLAN["configs"].items():
        s = cfg["slots"]
        base = P.simulate(log, s, ram_slots=RAM_SLOTS)
        rep = P.simulate(log, s, remote=remote, ram_slots=RAM_SLOTS)
        stall = (1000.0 / cfg["tok_s"][0.0] - PLAN["T0_ms"]) / len(log.layers)
        for wname, rng in windows.items():
            m = scored(log, rng)
            s_load = stall / float(base.loads[m].mean())
            row = {
                "config": name,
                "slots": s,
                "window": wname,
                "tokens": rng,
                "loads_total": int(rep.loads[m].sum()),
                "loads_total_without_member": int(base.loads[m].sum()),
                "remote_pairs_total": int(rep.remote[m].sum()),
                "requests_asking_something": int((rep.remote[m] > 0).sum()),
                **_summary(log, rep, m, base),
            }
            for r in (0.2, 0.5, 1.0):
                t = token_ms(log, m, rep.loads, rep.remote, s_load, r)
                row[f"tok_s_r{r}"] = 1000.0 / float(t.mean())
            if r_meas is not None:
                t = token_ms(log, m, rep.loads, rep.remote, s_load, r_meas)
                row["tok_s_lan"] = 1000.0 / float(t.mean())
            rows.append(row)
    out = {"placement": str(a.placement), "hash": placement["hash"], "rows": rows}
    (a.out / "placed.json").write_text(json.dumps(out, indent=1) + "\n")
    t = [
        [
            r["config"],
            r["window"],
            f"{r['loads_total']:,} (of {r['loads_total_without_member']:,})",
            _pct(r["f_loads_saved"]),
            f"{r['remote_pairs_total']:,}",
            f"{r['remote']:.2f}",
            f"{r['loads']:.2f}",
            f"{r.get('tok_s_lan', float('nan')):.2f}",
            f"{r['tok_s_r0.2']:.2f} / {r['tok_s_r0.5']:.2f} / {r['tok_s_r1.0']:.2f}",
        ]
        for r in rows
    ]
    print(
        _md(
            [
                "config",
                "window",
                "loads (without the member)",
                "loads saved",
                "pairs the member evaluates",
                "a layer-token",
                "local loads a layer-token",
                "tok/s, LAN",
                "tok/s at R 0.2 / 0.5 / 1",
            ],
            t,
        )
    )


def _md(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _pct(v: float) -> str:
    return f"{100 * v:.1f} %"


def cmd_report(a) -> None:
    """The tables RESULTS.md and PREDICTION.md quote, from grid.json, lean.json and predict.json."""
    g = json.loads((a.out / "grid.json").read_text())
    ln = json.loads((a.out / "lean.json").read_text())
    pr = json.loads((a.out / "predict.json").read_text())
    rows = g["rows"]

    def row(s, pol, al, d, gib):
        return next(
            r
            for r in rows
            if (
                r["slots"],
                r["policy"],
                r["allocation"],
                r["ranked_on"],
                r["budget_gib"],
            )
            == (s, pol, al, d, gib)
        )

    out = []
    c = g["calibration"]
    rl, lw = c["replay_a_layer_token"], c["log_where_a_layer_token"]
    out.append(
        "### Calibration: the replay against the logged run (17 slots, its RAM cache)"
    )
    out.append(
        _md(
            ["", "loads (all tokens)", "slot hits", "RAM", "drive"],
            [
                ["replay", c["replay_loads_total"], f"{rl['slot_hits']:.3f}"]
                + [f"{rl['from_ram']:.3f}", f"{rl['from_drive']:.3f}"],
                [
                    "the log's own record",
                    "379,763 (the run's stats)",
                    f"{lw['slot']:.3f}",
                ]
                + [f"{lw['ram']:.3f}", f"{lw['drive']:.3f}"],
            ],
        )
    )
    out.append(
        "\n### Placement grid, held out (card misses, ranked on one half, scored on the other)"
    )
    for s in SLOTS:
        base = next(e for e in g["extra"] if e["slots"] == s and e["scored_on"] == "B")
        t = []
        for gib in BUDGETS_GIB:
            ue, ee = row(s, "misses", "uneven", "A", gib), row(
                s, "misses", "even", "A", gib
            )
            ub, eb = row(s, "misses", "uneven", "B", gib), row(
                s, "misses", "even", "B", gib
            )
            t.append(
                [
                    gib,
                    f"{ee['experts_a_layer']:.1f}",
                    f"{_pct(ee['f_loads_saved'])} / {_pct(eb['f_loads_saved'])}",
                    f"{_pct(ue['f_loads_saved'])} / {_pct(ub['f_loads_saved'])}",
                    _pct(ee["static_share_of_card_misses"]),
                    f"{ue['loads']:.2f}",
                    f"{ue['remote']:.2f}",
                    _pct(ue["remote_zero_share"]),
                ]
            )
        out.append(
            f"\n{s} slots (no member: {base['loads']:.2f} loads a layer-token on half B, "
            f"{base['from_ram']:.2f} from RAM, {base['from_drive']:.2f} from a drive)\n"
        )
        out.append(
            _md(
                [
                    "member GiB",
                    "experts a layer",
                    "loads saved, even (A->B / B->A)",
                    "loads saved, uneven (A->B / B->A)",
                    "static share (even, A->B)",
                    "local loads (uneven, A->B)",
                    "member's experts a layer-token",
                    "layer-tokens asking none",
                ],
                t,
            )
        )
    out.append(
        f"\n### The policies at {MAIN_BUDGET_GIB} GiB (ranked A, scored B; B -> A in brackets)"
    )
    t = []
    for s in SLOTS:
        for pol, al in (
            ("misses", "even"),
            ("misses", "uneven"),
            ("uses", "even"),
            ("uses", "uneven"),
        ):
            r, rb = row(s, pol, al, "A", MAIN_BUDGET_GIB), row(
                s, pol, al, "B", MAIN_BUDGET_GIB
            )
            t.append(
                [
                    s,
                    f"{pol}, {al}",
                    f"{_pct(r['f_loads_saved'])} ({_pct(rb['f_loads_saved'])})",
                    f"{r['remote']:.2f} ({rb['remote']:.2f})",
                    f"{r['loads']:.2f} = {r['from_ram']:.2f} RAM + {r['from_drive']:.2f} drive",
                ]
            )
        for e in g["extra"]:
            if e["slots"] == s and "f_loads_saved" in e:
                t.append(
                    [
                        s,
                        e["what"],
                        _pct(e["f_loads_saved"]),
                        f"{e['remote']:.2f}",
                        f"{e['loads']:.2f}",
                    ]
                )
    out.append(
        _md(
            [
                "slots",
                "policy",
                "loads saved",
                "member's experts a layer-token",
                "local loads",
            ],
            t,
        )
    )
    out.append(
        "\n### Leans (open loop, scored on half B; the member's set: 96 GiB, misses, even, ranked on A)"
    )
    t = []
    for r in ln["rows"]:
        t.append(
            [
                r["slots"],
                r["lean"],
                r["variant"],
                f"{r['loads']:.2f} ({r['from_ram']:.2f} / {r['from_drive']:.2f})",
                f"{r['remote']:.2f}",
                _pct(r["remote_zero_share"]),
                _pct(r.get("swapped_share", 0.0)),
                f"{100 * r.get('router_weight_kept', 1.0):.2f} %",
            ]
        )
    out.append(
        _md(
            [
                "slots",
                "lean",
                "arm",
                "local loads (RAM / drive)",
                "member's experts",
                "asking none",
                "experts not the router's own",
                "router weight kept",
            ],
            t,
        )
    )
    out.append("\n### The open-loop lean against the measured speed-ups (no member)")
    t = []
    for name, cfg in PLAN["configs"].items():
        s0 = 1000.0 / cfg["tok_s"][0.0] - PLAN["T0_ms"]
        today0 = next(
            r for r in ln["rows"] if r["slots"] == cfg["slots"] and r["lean"] == 0.0
        )
        for lv in (0.5, 1.0):
            sl = 1000.0 / cfg["tok_s"][lv] - PLAN["T0_ms"]
            rr = next(
                r
                for r in ln["rows"]
                if r["slots"] == cfg["slots"]
                and r["lean"] == lv
                and r["variant"] == "today"
            )
            t.append(
                [name, lv, f"{sl / s0:.3f}", f"{rr['loads'] / today0['loads']:.3f}"]
            )
    out.append(
        _md(
            [
                "config",
                "lean",
                "measured stall / exact stall",
                "replayed loads / exact loads",
            ],
            t,
        )
    )
    rtt = pr["inputs"].get("rtt_measured")
    out.append(
        "\n### Prediction: tok/s against a constant round trip R (ms), scored on half B"
    )
    if rtt:
        out.append(
            f"\nLAN, measured (rung 0 {rtt['label']}, finished {rtt['finished']}): the 16 KiB echo's samples "
            f"shifted +{rtt['shift_ms']:.3f} ms to {rtt['size_kib']:.1f} KiB: mean {rtt['mean']:.3f}, "
            f"p50 {rtt['p50']:.3f}, p99 {rtt['p99']:.3f} ms; one sample a layer-token."
        )
    shown = (0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0)
    t = []
    for cfg in pr["configs"]:
        by = {r["r_ms"]: r for r in cfg["rows"]}
        lan = cfg.get("tok_s_at_measured_lan", {}).get("plan c(n)")
        be = cfg["break_even_r_ms"]
        t.append(
            [
                cfg["config"],
                cfg["lean"],
                cfg["arm"],
                f"{cfg['today_tok_s']:.2f}",
                _pct(cfg["f_loads_saved"]),
                f"{cfg['remote_a_layer_token']:.2f}",
                f"{lan:.2f}" if lan else "",
            ]
            + [f"{by[r]['tok_s']:.2f}" for r in shown]
            + ["never" if be is None else f"{be:.2f}"]
        )
    out.append(
        _md(
            [
                "config",
                "lean",
                "arm",
                "today",
                "loads saved",
                "member's experts",
                "LAN (measured)",
            ]
            + [f"R {r}" for r in shown]
            + ["level with today at R"],
            t,
        )
    )
    out.append(
        "\n### The plan's formula, fed my inputs, against the per-layer-token sum (exact, misses even)"
    )
    t = []
    for cfg in pr["configs"]:
        if cfg["lean"] != 0.0 or cfg["arm"] != "split (misses, even)":
            continue
        by = {r["r_ms"]: r for r in cfg["rows"]}
        for r in (0.2, 0.5, 1.0, 2.0):
            t.append(
                [
                    cfg["config"],
                    r,
                    f"{by[r]['tok_s_plan_formula_my_inputs']:.2f}",
                    f"{by[r]['tok_s']:.2f}",
                    f"{by[r]['tok_s_request_every_layer']:.2f}",
                ]
            )
    out.append(
        _md(
            [
                "config",
                "R",
                "plan's formula, my f and n",
                "per layer-token",
                "a request every layer",
            ],
            t,
        )
    )
    out.append(
        "\n### The member's compute: c(n) = c0 + c1 n, at the measured LAN round trip"
    )
    t = []
    for cfg in pr["configs"]:
        lan = cfg.get("tok_s_at_measured_lan")
        if lan:
            t.append(
                [cfg["config"], cfg["lean"], cfg["arm"]]
                + [f"{v:.2f}" for v in lan.values()]
            )
            keys = list(lan)
    if t:
        out.append(_md(["config", "lean", "arm"] + keys, t))
    out.append("\n### The plan's arithmetic, reproduced")
    out.append(
        _md(
            [
                "config",
                "local stall ms",
                "n",
                "c(n) ms",
                "tok/s",
                "holds while R below ms",
            ],
            [
                [
                    r["config"],
                    f"{r['local_stall_ms']:.2f}",
                    f"{r['n']:.2f}",
                    f"{r['c_ms']:.2f}",
                    f"{r['tok_s_while_local_is_larger']:.2f}",
                    f"{r['holds_while_r_below_ms']:.2f}",
                ]
                for r in pr["plan_reproduced"]
            ],
        )
    )
    text = "\n".join(out) + "\n"
    (a.out / "tables.md").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "cmd", choices=("prep", "grid", "lean", "predict", "placed", "report")
    )
    ap.add_argument("--model", type=Path)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument(
        "--rtt",
        type=Path,
        help="predict / placed: rung 0's echo results (linkbench.py JSON), the LAN row",
    )
    ap.add_argument("--placement", type=Path, help="placed: the placement file")
    a = ap.parse_args()
    cmds = {
        "prep": cmd_prep,
        "grid": cmd_grid,
        "lean": cmd_lean,
        "predict": cmd_predict,
        "placed": cmd_placed,
        "report": cmd_report,
    }
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
