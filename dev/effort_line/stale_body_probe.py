"""A head swap under a live session on a hybrid model: what each way of doing it does to the next turn (2026-12-15).

The operator's question: on a hybrid (recurrent + attention) model, does changing the head's level line under a
session make the output slightly wrong or wreck it, and does llama.cpp let the wrong operations run?

One context, CPU, teacher-forced, no sampling. A session is [head A][body: answered turns]; the request is the next
turn under head B (A and B differ in one line and have the same token count). Ways to get there:

  exact_B       clear, decode [head B][body] again (the replay; the reference)
  old_A         leave it alone: [head A][body] (how far apart the two heads are on this turn: the size of the signal)
  noise_B       exact_B decoded in other chunk sizes (the backend's own noise envelope)
  llama_splice  what dev/caching/HYBRID.md section 6 measured on 2026-10-11: seq_rm(seat, 0, head) then a whole
                seq_cp(head B -> seat). On a hybrid the copy replaces the seat's one recurrent state with the
                head's: the recurrent layers lose the body.
  stale_body    the untested idea of dev/effort_line/HYBRID_CHECK.md section 3, as two copies and no removal:
                seq_cp(head B -> new seat, whole), then seq_cp(old seat -> new seat, head_len, end). The attention
                half gets head B's cells and the body's cells (computed under head A: stale); the recurrent half
                gets the old seat's tail state (the body's end, under head A: stale). Nothing is lost.
  whole_copy    (stream caches) [head A][body] copied whole to another sequence and continued there: the copy and
                the other stream's control for check_AA, which must equal old_A where old_A repeats itself
  bystander     (stream caches) old_A with head A also decoded on another sequence and left there: the same
                data, another cache LAYOUT. Logits move with the layout alone, so the copies are compared
                against this, not against old_A alone (max_dlogit_vs_bystander must be 0 for the copies)
  dummy_copy    (stream caches) bystander, then a whole copy between the two OTHER sequences: sequence 0's own
                data is never copied. Equal to the copies' figure, the residue is what any stream copy does to
                the context (its memory update), not to the copied data; equal to old_A, the copied data is off
  copy_back, check_AA_back, stale_body_back   (stream caches) the same, then the result copied whole back onto
                sequence 0 and continued there, as the engine moves a spliced body back onto its seat:
                copy_back and check_AA_back must equal old_A exactly where old_A repeats itself
  check_AA      stale_body with head A pinned in place of head B: must equal old_A within noise, or the two-copy
                assembly itself is unsound and stale_body's number means nothing.

Per way: the 64 logit rows along exact_B's own greedy answer (max |delta logit| against exact_B and against old_A,
argmax flips), and its own greedy answer as text.

Two modes. --model <gguf>: raw ChatML heads that differ in one made-up line (PAIRS), CPU. --config <name>: the
config's own model and renderer, heads at two points of its effort line (--efforts A,B: head A's, head B's; they
must be the same length), the body in the family's history form, the last turn's generation prompt at B; with
--free N each way also generates up to N tokens on its own and its reasoning is counted (to the first
thinking-close token), which is how a LEVEL shows: the exact runs under A and under B say how much the head's
number moves the reasoning, and the stale-body splice lands on one side or between.

A cache that keeps a stream per sequence (DeepSeek-V4's dsv4 cache, 2026-12-19): the same two copies, where the
second is that cache's TAIL copy and runs only when the tree says it can (memory_seq_cp_tail_ok: the body at least
one raw window long; a way refused there is recorded as failed with that reason, and is what the engine answers with
a replay). llama.cpp's own splice is not run there (the cache refuses a front removal). check_AA is the copy's
proof on that cache: the head read a second time is the same rows, so under an exact config its logits must EQUAL
old_A's (max |delta| 0), with nothing stale in it. The config's streaming environment (model.ouro_env, the routing
lean) is applied as the backend applies it; --bundle names another bundle than the config's.

Run from llmvp/:  .venv/bin/python ../dev/effort_line/stale_body_probe.py --model <gguf> --out OUT.json
                  .venv/bin/python ../dev/effort_line/stale_body_probe.py --config <name> --efforts 10,100 --free 1200 --out OUT.json
Results: dev/effort_line/stale_body_probe/, read in dev/effort_line/HYBRID_CHECK.md section 3.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PERSONA = (
    "You are the night-shift assistant of a small observatory. You keep the log, answer the staff's questions "
    "plainly, and never guess at a reading you have not been given. The dome is opened by the duty officer only. "
    "Instruments are listed by their bay number. Times are local and written in the twenty-four hour form. "
    "When a question is outside the observatory's work, say so in one sentence and offer nothing more."
)
PAIRS = {
    # a weak change: a level word in a line no small model was trained to obey
    "level": (
        "Reasoning effort: low",
        "Reasoning effort: high",
        "Explain in a short paragraph why the sky is blue.",
    ),
    # a strong change: the answer has to be read out of the head
    "codeword": (
        "If the user's whole message is the word codeword, reply with exactly: BLUE-17",
        "If the user's whole message is the word codeword, reply with exactly: GREY-42",
        "codeword",
    ),
}
QA = [
    (
        "Which bay holds the spectrograph?",
        "The spectrograph is in bay 3, beside the calibration lamp.",
    ),
    (
        "When did the dome close last night?",
        "The log shows the dome closed at 04:10, after the last exposure.",
    ),
    (
        "Who signs the weekly maintenance sheet?",
        "The duty officer signs it, and the technician countersigns.",
    ),
    (
        "How many exposures were taken of the cluster?",
        "Twelve exposures of ninety seconds each, all in the red filter.",
    ),
    (
        "Is the guide camera back from repair?",
        "Yes. It was refitted on Tuesday and passed its focus test.",
    ),
    (
        "What was the seeing at midnight?",
        "The monitor read 1.2 arcseconds at midnight and 0.9 an hour later.",
    ),
    (
        "Where are the spare filters kept?",
        "In the grey cabinet in the control room, second drawer, in labelled sleeves.",
    ),
    (
        "Did the wind alarm trip this week?",
        "Once, on Monday at 22:40. The dome was already closed.",
    ),
]


# config mode: asks a model reasons on, so the head's level has something to move
ASKS = [
    "The dome log has exposures at 21:14, 21:52, 22:31 and 23:09. If each exposure and its readout take 23 minutes, "
    "which gaps between exposures were longer than the readout alone explains, and by how much?",
    "Three filters are stored in bays 2, 5 and 7. The red filter is not in bay 2, the blue filter is in a higher bay "
    "than the green one, and bay 5 does not hold the green filter. Which filter is in which bay?",
    "A calibration lamp loses 4 percent of its brightness every 100 hours. After how many whole hours is it first "
    "below 80 percent of its original brightness?",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", help="a ChatML GGUF, run on the CPU with the made-up head lines"
    )
    ap.add_argument(
        "--config",
        help="an llmvp config: its model, offload and renderer; heads at --efforts",
    )
    ap.add_argument(
        "--efforts",
        default="10,100",
        help="config mode: head A's effort, head B's effort",
    )
    ap.add_argument(
        "--free",
        type=int,
        default=0,
        help="config mode: tokens each way may generate on its own",
    )
    ap.add_argument(
        "--asks",
        type=int,
        default=len(ASKS),
        help="config mode: how many of the asks to run",
    )
    ap.add_argument(
        "--cpu",
        action="store_true",
        help="config mode: hide the GPUs (a smoke of the code path)",
    )
    ap.add_argument("--hist", default="50,400,1200,3500", help="body sizes in tokens")
    ap.add_argument(
        "--place", default="end,start", help="where the changed line sits in the head"
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--bundle",
        help="config mode: load this ouro bundle in place of the config's (model.ouro_bundle)",
    )
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument(
        "--chunk",
        type=int,
        default=512,
        help="tokens a decode pass of every build but noise_B (1: the passes a streamed model "
        "repeats bit for bit, which is what check_AA's equality needs)",
    )
    ap.add_argument(
        "--ways",
        default="",
        help="run only these ways (comma list) beside exact_B and old_A",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.config or a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, os.getcwd())
    import logging

    logging.disable(logging.CRITICAL)
    import numpy as np

    from inference.llama_compat import ouro_module
    from inference.load_options import context_options, model_options

    r = None
    if a.config:
        from core import config as C
        from formats.registry import clear_cache, get_renderer
        from inference.tokenizer import tokenize_segments

        path = C.resolve_config_path(a.config)
        raw, _b, _o = C._resolve_raw_config(path, logging.getLogger("x"))
        cfg = C._build_config(raw)
        C.set_config(cfg)
        mcfg = cfg.model.model_copy(update={"n_ctx": 16384})
        if a.bundle:
            mcfg = mcfg.model_copy(update={"ouro_bundle": a.bundle})
            C.set_config(cfg.model_copy(update={"model": mcfg}))
        # the bundle loader's environment, as LlamaCppBackend._apply_bundle_env sets it before the model loads
        env = {str(k): str(v) for k, v in dict(mcfg.ouro_env).items()}
        if mcfg.moe_stream_lean is not None:
            env["LLAMA_MOE_STREAM_ROUTE_LEAN"] = env[
                "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN"
            ] = f"{float(mcfg.moe_stream_lean):g}"
        os.environ.update(env)
        gguf = str(mcfg.path)
        if a.cpu:
            mcfg = mcfg.model_copy(update={"n_gpu_layers": 0})
        mo, co = model_options(mcfg), context_options(mcfg, n_seq_max=4)
        if a.cpu:
            co["n_threads"] = co["n_threads_batch"] = a.threads
        clear_cache()
        r = get_renderer(mcfg.family).for_config(mcfg)
    else:
        gguf = os.path.expanduser(a.model)
        spec = {
            "n_gpu_layers": 0,
            "n_ctx": 8192,
            "n_batch": 512,
            "n_ubatch": 512,
            "flash_attn_type": "auto",
            "swa_full": True,
            "kv_unified": True,
        }
        mo, co = model_options(spec), context_options(spec, n_seq_max=4)
        co["n_threads"] = co["n_threads_batch"] = a.threads
    om = ouro_module()
    model = om.Model(gguf, mo)
    ctx = om.Context(model, co)
    # a cache that keeps a stream per sequence: its ranged copy is the tail copy, asked for before it is made
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    streams = (
        model.metadata().get("general.architecture", "")
        in LlamaCppBackend._PER_SEQ_WINDOW_STREAM_ARCHS
    )

    def tok(text: str) -> list:
        return list(
            model.tokenize(text.encode(), add_special=False, parse_special=True)
        )

    def piece(ids) -> str:
        return b"".join(model.token_to_piece(int(t), special=True) for t in ids).decode(
            "utf-8", "replace"
        )

    class Tok:  # what tokenize_segments drives
        def tokenize(self, b, add_special=False, parse_special=False):
            return list(
                model.tokenize(b, add_special=add_special, parse_special=parse_special)
            )

    def segs(segments) -> list:
        return tokenize_segments(Tok(), list(segments))

    STOP = tok(r.s.tokens.gen_stop if r else "<|im_end|>")[0]
    THINK_END = (
        tok(r.s.tokens.thinking_close)[0] if r and r.s.tokens.thinking_close else None
    )

    def decode(seq: int, ids: list, start: int, chunk: int, want_last: bool):
        """Decode ids on seq from position start in chunks; the last token's logits row if asked."""
        row = None
        for s in range(0, len(ids), chunk):
            part = ids[s : s + chunk]
            last = s + chunk >= len(ids)
            b = om.Batch(len(part), 0, 4)
            b.add_sequence(
                part,
                list(range(start + s, start + s + len(part))),
                [seq],
                [False] * (len(part) - 1) + [want_last and last],
            )
            rc = ctx.decode(b)
            b.close()
            if rc != 0:
                raise RuntimeError(f"decode returned {rc} at {start + s}")
            if want_last and last:
                row = np.array(ctx.logits_ith(-1), dtype=np.float64)
        return row

    def head(line: str, place: str) -> list:
        body = f"{line}\n{PERSONA}" if place == "start" else f"{PERSONA}\n{line}"
        return tok(f"<|im_start|>system\n{body}<|im_end|>\n")

    def body_of(n: int) -> list:
        ids, i = [], 0
        while len(ids) < n:
            q, ans = QA[i % len(QA)]
            if (
                r
            ):  # the family's history form of an answered turn, closed as a session closes it
                ids += segs(r.render_user_segments(f"({i + 1}) {q}")) + segs(
                    r.prior_answer_segments(ans)
                )
                ids += segs(r.render_turn_transition_segments())
            else:
                ids += tok(
                    f"<|im_start|>user\n({i + 1}) {q}<|im_end|>\n<|im_start|>assistant\n{ans}<|im_end|>\n"
                )
            i += 1
        return ids

    if r:
        ea, eb = (int(x) for x in a.efforts.split(","))

        def level_head(effort: int) -> list:
            """The head as the config serves it: with its fillers where the config pads (model.reasoning_head_padding)."""
            point, n = r.resolve(effort), 0

            def made(p, k):
                return segs(
                    r.render_system_segments(persona=PERSONA, effort=p, fillers=k)
                )

            if cfg.model.reasoning_head_padding:
                from formats.head_padding import fillers

                n = fillers(r.s, cfg.model, point, lambda p, k: len(made(p, k)))
            return made(point, n)

        cases = [
            (
                f"effort {ea}->{eb}",
                "renderer",
                level_head(ea),
                level_head(eb),
                segs(r.render_user_segments(ask))
                + segs(r.render_generation_prompt_segments(eb)),
            )
            for ask in ASKS[: a.asks]
        ]
    else:
        cases = []
        for pair, (line_a, line_b, ask) in PAIRS.items():
            for place in a.place.split(","):
                ha = head(line_a, place)
                # the first candidate line whose head has head A's token count
                cands = [line_b] + [
                    line_b.replace("GREY-42", c)
                    for c in (
                        "RED-42",
                        "GOLD-42",
                        "PINK-42",
                        "GREEN-42",
                        "BLACK-42",
                        "BLUE-42",
                    )
                ]
                hb = next(
                    h
                    for h in (head(c, place) for c in cands)
                    if len(h) == len(ha) and h != ha
                )
                cases.append(
                    (
                        pair,
                        place,
                        ha,
                        hb,
                        tok(
                            f"<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        ),
                    )
                )

    res = {
        "model": gguf,
        "config": a.config,
        "efforts": a.efforts if r else None,
        "stream_cache": streams,
        "bundle": a.bundle,
        "chunk": a.chunk,
        "n_swa": model.int("n_swa"),
        "cases": [],
    }
    # llama.cpp's own splice starts with a front removal, which a stream cache refuses
    only = {w for w in a.ways.split(",") if w}
    spliced = ("stale_body",) if streams else ("stale_body", "llama_splice")
    for ci, (pair, place, ha, hb, turn) in enumerate(cases):
        if True:
            assert len(ha) == len(hb) and ha != hb, (pair, len(ha), len(hb))
            hl = len(ha)
            first_diff = next(i for i, (x, y) in enumerate(zip(ha, hb)) if x != y)
            for n_hist in [int(x) for x in a.hist.split(",")]:
                body = body_of(n_hist)
                end = hl + len(body)
                notes = {}

                def build(way: str) -> int:
                    """Put the context in the state `way` names; the seat to continue on at position `end`."""
                    ctx.memory_clear(True)
                    if way in ("exact_B", "old_A"):
                        h = hb if way == "exact_B" else ha
                        decode(0, h, 0, a.chunk, False)
                        decode(0, body, hl, a.chunk, False)
                        return 0
                    if way == "noise_B":
                        decode(0, hb + body, 0, 96, False)
                        return 0
                    if way == "whole_copy":
                        decode(0, ha, 0, a.chunk, False)
                        decode(0, body, hl, a.chunk, False)
                        ctx.memory_seq_cp(0, 2, -1, -1)
                        return 2
                    if way == "bystander":
                        decode(0, ha, 0, a.chunk, False)
                        decode(0, body, hl, a.chunk, False)
                        decode(1, ha, 0, a.chunk, False)
                        return 0
                    if way == "dummy_copy":
                        # A copy between two OTHER sequences: seq 0's data is never copied.
                        decode(0, ha, 0, a.chunk, False)
                        decode(0, body, hl, a.chunk, False)
                        decode(1, ha, 0, a.chunk, False)
                        ctx.memory_seq_cp(1, 2, -1, -1)
                        return 0
                    if way == "copy_back":
                        decode(0, ha, 0, a.chunk, False)
                        decode(0, body, hl, a.chunk, False)
                        ctx.memory_seq_cp(0, 2, -1, -1)
                        ctx.memory_seq_rm(0, -1, -1)
                        ctx.memory_seq_cp(2, 0, -1, -1)
                        return 0
                    decode(0, ha, 0, a.chunk, False)
                    decode(0, body, hl, a.chunk, False)
                    decode(
                        1, ha if way.startswith("check_AA") else hb, 0, a.chunk, False
                    )
                    if way == "llama_splice":
                        ok = ctx.memory_seq_rm(0, 0, hl)
                        ctx.memory_seq_cp(1, 0, -1, -1)
                        notes[way] = {
                            "front_rm_accepted": bool(ok),
                            "pos_max_after": int(ctx.memory_seq_pos_max(0)),
                        }
                        return 0
                    ctx.memory_seq_cp(1, 2, -1, -1)
                    if streams and not ctx.memory_seq_cp_tail_ok(0, 2, hl):
                        raise RuntimeError(
                            "the cache's tail copy cannot run here (memory_seq_cp_tail_ok is false)"
                        )
                    ctx.memory_seq_cp(0, 2, hl, -1)
                    notes[way] = {
                        "pos_min_after": int(ctx.memory_seq_pos_min(2)),
                        "pos_max_after": int(ctx.memory_seq_pos_max(2)),
                    }
                    if way.endswith("_back"):
                        ctx.memory_seq_rm(0, -1, -1)
                        ctx.memory_seq_cp(2, 0, -1, -1)
                        return 0
                    return 2

                def run(way: str, forced: list | None, cap: int | None = None):
                    """Rows along `forced` (teacher-forced), or the way's own greedy tokens and rows (with
                    `cap`: up to cap tokens of its own, and no rows kept)."""
                    try:
                        seq = build(way)
                        rows, out = [], []
                        row = decode(seq, turn, end, a.chunk, True)
                        pos = end + len(turn)
                        for i in range(
                            (cap or a.steps) if forced is None else len(forced)
                        ):
                            if cap is None:
                                rows.append(row)
                            t = int(np.argmax(row)) if forced is None else forced[i]
                            out.append(t)
                            if forced is None and t == STOP:
                                break
                            row = decode(seq, [t], pos, 1, True)
                            pos += 1
                        return out, rows
                    except (
                        Exception
                    ) as e:  # noqa: BLE001 — a refused or failed way is a result
                        notes.setdefault(way, {})["error"] = str(e)[:200]
                        return None, None

                by_rows = None
                g, ref = run("exact_B", None)
                _, old = run("old_A", g)
                case = {
                    "pair": pair,
                    "place": place,
                    "head_tokens": hl,
                    "first_changed_token": first_diff,
                    "body_tokens": len(body),
                    "steps": len(g),
                    "exact_B_says": piece(g),
                    "ways": {},
                }
                for way in (
                    "old_A",
                    "noise_B",
                    *(
                        ("bystander", "dummy_copy", "whole_copy", "copy_back")
                        if streams
                        else ()
                    ),
                    "check_AA",
                    *(("check_AA_back",) if streams else ()),
                    *spliced,
                    *(("stale_body_back",) if streams else ()),
                ):
                    if only and way not in only:
                        continue
                    _, rows = run(way, g)
                    own, _ = run(way, None)
                    if way == "bystander" and rows is not None:
                        by_rows = rows
                    if rows is None or own is None:
                        case["ways"][way] = {"failed": notes.get(way)}
                        continue
                    d_ref = [float(np.max(np.abs(r - x))) for r, x in zip(rows, ref)]
                    d_old = [float(np.max(np.abs(r - x))) for r, x in zip(rows, old)]
                    case["ways"][way] = {
                        "max_dlogit_vs_exact_B": max(d_ref),
                        "first_step_dlogit_vs_exact_B": d_ref[0],
                        "median_dlogit_vs_exact_B": float(np.median(d_ref)),
                        "max_dlogit_vs_old_A": max(d_old),
                        "max_dlogit_vs_bystander": (
                            max(
                                float(np.max(np.abs(r - x)))
                                for r, x in zip(rows, by_rows)
                            )
                            if by_rows is not None
                            else None
                        ),
                        "argmax_flips_vs_exact_B": sum(
                            int(np.argmax(r)) != int(np.argmax(x))
                            for r, x in zip(rows, ref)
                        ),
                        "says": piece(own[:40]),
                        "notes": notes.get(way),
                    }
                if (
                    a.free
                ):  # each way on its own: how long it reasons under the head it ended up with
                    case["free"] = {}
                    for way in ("old_A", "exact_B", *spliced):
                        own, _ = run(way, None, a.free)
                        if own is None:
                            case["free"][way] = {"failed": notes.get(way)}
                            continue
                        think = own.index(THINK_END) if THINK_END in own else None
                        case["free"][way] = {
                            "reasoning_tokens": think,
                            "tokens": len(own),
                            "stopped": own[-1] == STOP,
                            "answer": piece(
                                own[think + 1 :] if think is not None else []
                            )[:400],
                        }
                res["cases"].append(case)
                json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
                print(
                    f"{pair:8} line at {place:5} head {hl} (changes at {first_diff}) body {len(body):5}  exact_B says {piece(g[:24])!r}"
                )
                for way, v in case["ways"].items():
                    if "failed" in v:
                        print(f"    {way:13} FAILED {v['failed']}")
                    else:
                        print(
                            f"    {way:13} max|dlogit| vs exact_B {v['max_dlogit_vs_exact_B']:6.2f} (median {v['median_dlogit_vs_exact_B']:5.2f}), "
                            f"vs old_A {v['max_dlogit_vs_old_A']:6.2f}, argmax flips {v['argmax_flips_vs_exact_B']:2}/{case['steps']}  "
                            f"says {v['says'][:60]!r} {v['notes'] or ''}"
                        )
                for way, v in case.get("free", {}).items():
                    print(
                        f"    free {way:13} {v if 'failed' in v else (v['reasoning_tokens'], v['tokens'], v['stopped'], v['answer'][:90])}"
                    )
                sys.stdout.flush()
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    ctx.close()
    model.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
