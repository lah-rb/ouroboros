#!/usr/bin/env python3
"""Is a drafter's rollback exact on a WINDOWED sliding-window cache? (2026-12-09)

LLMVP's batched engine would not draft on the windowed profile (cache_strategy: windowed_batched): its rewind
refuses any cut on a sequence that has outgrown its window, because a windowed cache gives a cell away as soon
as it leaves its sequence's window (llama_kv_cache::find_slot, masked against seq_pos_max + 1; apply_ubatch then
purges every lower position of that sequence), and llama.cpp accepts a cut there silently. A draft's rollback is
a narrower thing: it removes only rows the LAST decode wrote. The cells the next position attends to were all
inside the window when that decode placed its rows, so none of them can have been given away.

The cache keeps one invariant this probe leans on: every position in [seq_pos_min, seq_pos_max] of a sequence is
present. So a cut to position p is exact exactly when seq_pos_min <= p - window + 1 (or 0): the structural test.
The probe counts that test's failures after every cut AND compares logits, so the test itself is checked.

One model, a head longer than the window pinned on one sequence, three working sequences forked from it (as the
engine's seats are), every sequence id of the context live (the cache has no room to spare beyond its padding).
Each run decodes the same accepted tokens; rows are compared by (sequence, position) against the reference:
  ref         FULL cache (swa_full), accepted tokens only: nothing leaves, nothing is cut
  noise       FULL cache, accepted tokens only, the cells laid out in another order: what layout alone costs
  plain       windowed, accepted tokens only: what the window costs without any cut
  draft_full  FULL cache, verify batches (the next token and k drafted rows, the first `a` true) and the cut of
              the rejected rows: the cut on its own
  draft       windowed, the same verify batches and cuts: THE QUESTION
  stale       windowed; a second decode of k + 1 wrong rows lands before the cut, which then reaches behind the
              last decode
  deep        windowed; `draft`, and once mid-run an excursion of wrong rows on one sequence (half a window and
              96 more) that is then cut whole: a rewind behind the last decode. The control: where the cache has
              no room to spare it must fail the structural test and move the logits of the rows that follow.
Other modes are layout controls on the full cache (ref2, noise_pre, noise_post, shift, shift_b, shift_late,
rechunk): they showed that these models' logits move with WHERE the cells sit and nothing else (a 37-cell shift
moves every row, a 64-cell shift none of the head's; other sequences' content moves nothing), which is why the
logits here are read against `noise` and `plain` and never as bit-exact.

    cd llmvp && .venv/bin/python ../dev/llama_bindings/window_draft_cut_probe.py --bundle fork-b11372 \\
        --model ~/models/gemma-4-12b-it-qat/gemma-4-12b-it-qat-q4_0.gguf --window 240
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "llmvp"))

SEQ_HEAD, SEQS = 1, (0, 2, 3)
STREAM_STEP = 700  # each working sequence continues with its own slice of the text
N_JUNK = 37  # rows the layout controls put in the way


def run(mode: str, model, np, ol, *, toks: list, head: int, window: int, cycles: int, k: int, n_ctx: int,
        n_ubatch: int, n_seq_max: int, ctx_opts: dict) -> dict:
    """One context, one mode: the logits of every accepted row by (seq, pos), and the structural test's count."""
    full = mode in ("ref", "ref2", "noise", "noise_pre", "noise_post", "shift", "shift_b", "shift_late", "rechunk", "draft_full")
    drafting = mode in ("draft_full", "draft", "stale", "deep")
    opts = {"n_ctx": n_ctx, "n_batch": 512, "n_ubatch": n_ubatch, "n_seq_max": n_seq_max, "swa_full": full,
            "kv_unified": True, **ctx_opts}
    ctx = ol.Context(model, opts)
    batch = ol.Batch(512, 0, n_seq_max)

    def junk() -> None:
        batch.reset()
        for i in range(N_JUNK):
            batch.add_token(300 + i, i, [SEQS[0]], False)
        assert ctx.decode(batch) == 0

    n_vocab = int(model.n_vocab)
    rows_out: dict = {}
    violations = 0
    slack_min = None  # the least room the window had left under a cut (positions)
    try:
        if mode in ("shift", "shift_b"):  # junk on the spare sequence, kept: every cell moves up, in the same order
            batch.reset()
            for i in range(N_JUNK):  # shift_b: other junk in the same cells (would its CONTENT show?)
                batch.add_token((300 if mode == "shift" else 5000) + i, i, [n_seq_max - 1], False)
            assert ctx.decode(batch) == 0
        if mode in ("noise", "noise_pre"):  # junk first ...
            junk()
        if mode == "noise_pre":  # ... gone before the head: the layout is the reference's again
            assert ctx.memory_seq_rm(SEQS[0], -1, -1)
        step = 96 if mode == "rechunk" else 256  # rechunk: the reference's layout, the head cut into other batches
        for lo in range(0, head, step):  # the pinned head
            batch.reset()
            for i in range(lo, min(lo + step, head)):
                batch.add_token(int(toks[i]), i, [SEQ_HEAD], i == head - 1)
            assert ctx.decode(batch) == 0
        rows_out[(SEQ_HEAD, head - 1)] = np.array(ctx.logits_ith(batch.n_tokens() - 1), dtype=np.float32, copy=True)
        if mode == "shift_late":  # junk on the spare sequence AFTER the head: only the working rows move
            batch.reset()
            for i in range(N_JUNK):
                batch.add_token(300 + i, i, [n_seq_max - 1], False)
            assert ctx.decode(batch) == 0
        if mode == "noise_post":  # junk after the head, gone again: the reference's layout
            junk()
        if mode in ("noise", "noise_post"):  # `noise`: the cells under the head are free, the first rows go there
            assert ctx.memory_seq_rm(SEQS[0], -1, -1)
        for s in SEQS:  # the seats: a fork of the head (shared cells under kv_unified)
            ctx.memory_seq_cp(SEQ_HEAD, s, -1, -1)
        stream = {s: toks[head + i * STREAM_STEP:] for i, s in enumerate(SEQS)}
        idx = {s: 0 for s in SEQS}
        pos = {s: head for s in SEQS}

        def check_window(s: int, nxt: int) -> None:
            nonlocal violations, slack_min
            if full:
                return
            room = max(0, nxt - window + 1) - int(ctx.memory_seq_pos_min(s))
            slack_min = room if slack_min is None else min(slack_min, room)
            violations += int(room < 0)

        mid = None
        for c in range(cycles):
            if c == cycles // 2:
                mid = pos[SEQS[0]]
            batch.reset()
            first, acc = {}, {}
            for si, s in enumerate(SEQS):
                a = (c + si) % (k + 1)  # how many drafts this sequence accepts this cycle
                acc[s] = a
                first[s] = batch.n_tokens()
                for j in range(1 + (k if drafting else a)):
                    true = int(stream[s][idx[s] + j])
                    tok = true if j <= a else (true + 1009) % (n_vocab - 300) + 256  # a wrong draft
                    batch.add_token(tok, pos[s] + j, [s], j <= a)
            assert ctx.decode(batch) == 0, f"decode failed at cycle {c}"
            for s in SEQS:
                for j in range(acc[s] + 1):
                    rows_out[(s, pos[s] + j)] = np.array(ctx.logits_ith(first[s] + j), dtype=np.float32, copy=True)
            if mode == "stale":  # a second decode of wrong rows before the cut
                batch.reset()
                for s in SEQS:
                    for j in range(k + 1):
                        batch.add_token(300 + j, pos[s] + 1 + k + j, [s], False)
                assert ctx.decode(batch) == 0
            if mode == "deep" and c == cycles // 2:  # the pressure rewind: an excursion on one sequence that
                s = SEQS[0]  # writes past what the cache has to spare, so part of the window is given away
                at = pos[s] + 1 + k
                batch.reset()
                for j in range(window // 2 + 96):
                    batch.add_token(300 + j % 997, at + j, [s], False)
                assert ctx.decode(batch) == 0
            for s in SEQS:
                a = acc[s]
                nxt = pos[s] + 1 + a
                if drafting and int(ctx.memory_seq_pos_max(s)) >= nxt:
                    ctx.memory_seq_rm(s, nxt, -1)  # the rejected rows
                    assert int(ctx.memory_seq_pos_max(s)) == nxt - 1, "the cut did not land"
                    check_window(s, nxt)
                idx[s] += 1 + a
                pos[s] = nxt
        pos_min = {s: int(ctx.memory_seq_pos_min(s)) for s in SEQS}
    finally:
        batch.close()
        ctx.close()
    return {"rows": rows_out, "violations": violations, "slack_min": slack_min, "pos_min": pos_min, "pos": pos,
            "mid": mid}


def main() -> None:
    global N_JUNK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=None, help="the ouro_llama bundle (default: the machine's)")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--window", type=int, default=0,
                    help="override the model's sliding window (0 = the file's). 4 * window + n_ubatch a multiple "
                         "of 256 leaves the cache no padding to hide a lost cell in (240 with n_ubatch 64)")
    ap.add_argument("--head", type=int, default=0, help="head tokens (default: 2 windows)")
    ap.add_argument("--cycles", type=int, default=0, help="default: enough for 3 windows a sequence")
    ap.add_argument("--k", type=int, default=3, help="drafted rows a verify batch")
    ap.add_argument("--n-ctx", type=int, default=0, help="default: head + what the sequences write, and room")
    ap.add_argument("--n-ubatch", type=int, default=64)
    ap.add_argument("--n-seq-max", type=int, default=5,
                    help="sequence ids: head + 3 working + the rest as room for the head's out-of-window cells "
                         "(the engine's window reserve)")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--text", type=Path, action="append", default=[], help="text to decode (default: repo docs)")
    ap.add_argument("--model-opt", action="append", default=[], help="KEY=VALUE model option (moe_stream=true ...)")
    ap.add_argument("--junk", type=int, default=N_JUNK, help="rows the layout controls put in the way")
    ap.add_argument("--ctx-opt", action="append", default=[], help="KEY=VALUE context option (flash_attn=off ...)")
    ap.add_argument("--modes", default="ref,noise,plain,draft_full,draft,stale,deep")
    ap.add_argument("--out", default=str(Path.home() / "tmp" / "window_draft_cut_probe.json"))
    a = ap.parse_args()

    import numpy as np
    import ouro_llama as ol

    N_JUNK = a.junk
    ol.load(a.bundle)
    def parsed(pairs: list) -> dict:
        out = {}
        for kv in pairs:
            key, val = kv.split("=", 1)
            out[key] = {"true": True, "false": False}.get(val.lower(), int(val) if val.lstrip("-").isdigit() else val)
        return out

    mopts: dict = {"n_gpu_layers": a.ngl, **parsed(a.model_opt)}
    path = str(a.model.expanduser())
    probe = ol.Model(path, {"n_gpu_layers": 0, "vocab_only": True})
    meta = probe.metadata()
    probe.close()
    wkey = next((key for key in meta if key.endswith(".attention.sliding_window")), None)
    if wkey is None:
        raise SystemExit("this model declares no sliding window: nothing to probe")
    window = a.window or int(meta[wkey])
    model = ol.Model(path, mopts, {wkey: a.window} if a.window else None)
    texts = a.text or [REPO / "dev" / "moe_stream" / "README.md"]
    toks = model.tokenize("\n\n".join(Path(t).expanduser().read_text() for t in texts).encode(),
                          add_special=True, parse_special=False)
    head = a.head or 2 * window
    per_cycle = (a.k + 2) / 2  # accepted rows a sequence a cycle, on average
    cycles = a.cycles or int(3 * window / per_cycle) + 8
    need = head + 2 * STREAM_STEP + (cycles + 2) * (a.k + 1) + 8
    if len(toks) < need:
        raise SystemExit(f"the text gives {len(toks)} tokens, the probe needs {need}: add --text")
    n_ctx = a.n_ctx or (head + 3 * (cycles * (a.k + 1) + window + 1024) + 256)
    res: dict = {"model": a.model.name, "bundle": a.bundle, "window_key": wkey, "window": window,
                 "window_from_file": int(meta[wkey]), "head": head, "cycles": cycles, "k": a.k, "n_ctx": n_ctx,
                 "n_ubatch": a.n_ubatch, "n_seq_max": a.n_seq_max, "ctx_opts": parsed(a.ctx_opt), "modes": {}}
    kw = dict(toks=toks, head=head, window=window, cycles=cycles, k=a.k, n_ctx=n_ctx, n_ubatch=a.n_ubatch,
              n_seq_max=a.n_seq_max, ctx_opts=parsed(a.ctx_opt))
    ref = None
    for mode in a.modes.split(","):
        got = run(mode, model, np, ol, **kw)
        if ref is None:  # the first mode named is what the others are compared with
            ref = got
            res["reference"] = mode
            print(mode, "(the reference)", json.dumps({"rows": len(got["rows"]), "pos": got["pos"]}), flush=True)
            continue
        assert ref is not None and got["rows"].keys() == ref["rows"].keys()
        keys = sorted(key for key in ref["rows"] if key[0] != SEQ_HEAD)
        diffs = {key: float(np.max(np.abs(ref["rows"][key] - got["rows"][key]))) for key in keys}
        flips = {key: int(np.argmax(ref["rows"][key]) != np.argmax(got["rows"][key])) for key in keys}
        differing = [key for key in keys if diffs[key] > 0.0]
        # the first working sequence after the mid-run point: where `deep` loses its window
        late = [key for key in keys if key[0] == SEQS[0] and key[1] > ref["mid"] + a.k + 1][:window]
        res["modes"][mode] = {
            "rows": len(keys),
            "identical_rows": len(keys) - len(differing),
            "max_abs_logit_diff": max(diffs.values()),
            "mean_abs_max_diff": sum(diffs.values()) / len(diffs),
            "top1_differs": sum(flips.values()),
            "late_rows": len(late),
            "late_mean_abs_max_diff": sum(diffs[key] for key in late) / max(len(late), 1),
            "late_top1_differs": sum(flips[key] for key in late),
            "first_differing": differing[0] if differing else None,  # (seq, pos)
            "head_last_row_diff": float(np.max(np.abs(ref["rows"][(SEQ_HEAD, head - 1)]
                                                      - got["rows"][(SEQ_HEAD, head - 1)]))),
            "window_violations": got["violations"],  # cuts the structural test fails
            "window_slack_min": got["slack_min"],  # least positions to spare under a cut (0 = at the edge)
            "seq_pos_min_end": got["pos_min"],  # > 0: the cache gave that sequence's cells away
        }
        print(mode, json.dumps(res["modes"][mode]), flush=True)
    m = res["modes"]
    if all(key in m for key in ("noise", "plain", "draft", "deep")):
        # These models' logits move with the cells' LAYOUT alone (rounding: a row's sums are grouped by where its
        # cells sit; `noise` and `plain` measure it), so logits can only say "no worse than layout does". The
        # structural test is the exact one; `deep` shows both tests see a window that was lost.
        floor_mean = max(m["noise"]["late_mean_abs_max_diff"], m["plain"]["late_mean_abs_max_diff"], 1e-4)
        floor_flip = max(m["noise"]["late_top1_differs"], m["plain"]["late_top1_differs"])
        res["draft_cut_exact"] = bool(
            m["draft"]["window_violations"] == 0
            and m["draft"]["late_mean_abs_max_diff"] <= 2 * floor_mean
            and m["draft"]["late_top1_differs"] <= 2 * floor_flip + 2
        )
        # the control: the structural test must see the lost window; how far the logits of the rows after it
        # moved, over what layout alone moves them, is reported as a number (a model whose layout noise is
        # large, gemma-4, hides half a lost window in it; gpt-oss does not)
        res["control_detected"] = bool(m["deep"]["window_violations"] > 0)
        res["control_logit_ratio"] = round(
            m["deep"]["late_mean_abs_max_diff"] / max(floor_mean, m["draft"]["late_mean_abs_max_diff"]), 2
        )
        print("RESULT", json.dumps({key: res[key] for key in ("window", "head", "cycles", "draft_cut_exact",
                                                                "control_detected", "control_logit_ratio")}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    model.close()


if __name__ == "__main__":
    main()
