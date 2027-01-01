#!/usr/bin/env python3
"""What a head's fillers, and an empty think element, do to a model: each form against the template's own, on the same prompts, greedy (2026-12-28).

    head_padding_arms.py run  --config NAME --out DIR [--arms a,b,...] [--gen 400] [--ctx 2048] [--model GGUF]
    head_padding_arms.py show --out DIR          the tables again, from what was written
    head_padding_arms.py plan --config NAME      what would run, and what is expected. Loads the vocabulary alone

Asked by the operator on 2026-12-28 for Kimi K3.1 Pro. A session's thinking level can change under its body only where the two heads are one length
(formats/head_padding.py), and the filler that makes them so is a token no template writes. And a model whose template writes a think element into every
earlier answer or into none (Kimi's, Laguna's) sees something else in a session that mixes thinking turns with others.

THE ARMS. Each is (the template's form, the other form); an arm that a config's family has no form for is passed over, with the reason.
  max_filler    the thinking head that is shorter than the longest, filled up (Kimi: max, one filler), against itself without
  low_filler    the same of the thinking head that asks for the least, where that is another one (Qwen 3.8: the brief sentence, 12 fillers;
                max_filler is its medium there, 38 in the sentence's place). Added 2026-12-31
  off_fillers   the head of a turn that does not think, filled up (Kimi: 68 in place of the effort message), against itself without
  empty_think   a turn that does not think, written as the empty think element the template itself writes into history, under a head that states an
                effort; against the template's own non-thinking turn (no effort message, the answer opened)
  gate_only     the same turn as it is served today where the head stays: a head that states an effort, the answer opened; against the same
                form. It is empty_think's comparison: which of the two is nearer the template (the agent's addition, not the operator's)
  mixed         QUESTION 2, for any family whose template writes earlier think elements by the current request: a thinking turn after one that did
                not think, that one as the session holds it (as decoded), against what the template writes there (thinking.history_empty)
Laguna's version is `--config laguna-s-2.1 --arms empty_think,gate_only,mixed`: it has no effort in its head, so its heads need no filler. Not run.

THE READINGS, a prompt:
  1. The template's form writes its own answer, greedily, up to --gen tokens. That text is the continuation.
  2. The continuation is read again behind the template's form, behind the same form cut into two decodes at another place (FLOOR: the arithmetic's own
     noise), and behind the other form; the same way each time, so the three differ in nothing else. At every position of it: KL(template || other), whether the first
     choice is the same, and the change in the continuation's own log-probability.
  3. The other form writes its own answer: do the format's tags stay whole (reasoning and answer come apart, no control token is left in either, no filler
     is written; an answer cut at --gen is judged on what there is, and said to be cut), how long is its reasoning, and the answer itself, to be read by a person.
Exact routing (a lean is refused). A streamed config runs in its own shape (onboarding/_gate.py config_run); any other as the server loads it.

COST. An arm is, for each of the four prompts, two greedy answers and three readings. The readings are one micro-batch each. On a model that writes 2 tok/s, with answers
of 60 to 150 tokens: 3 to 8 minutes an arm; `max_filler` and `mixed` reason at the top effort and take up to 4 x 2 x --gen tokens, half an hour at worst. The template's forms are shared: off_fillers, empty_think and gate_only have one.

EXPECTATIONS, registered before any run on the model they are for (EXPECTED below; `show` prints them beside what was read). They are guesses: nobody here has read a reserved
token into any model. What would change the plan:
  * a filler arm within twice the floor's KL, tags whole on every prompt: the padding may be turned on for a session's level change;
  * a filler arm above the high end, or one broken tag: it stays off, and Kimi's sessions keep the head they have;
  * between the two: the operator's.
  * empty_think nearer the template than gate_only, tags whole and no reasoning written: non-thinking turns can be written so, which also makes a mixed session the
    template's own bytes; if it reasons all the same, or is farther, they stay as they are.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

LLMVP = Path(__file__).resolve().parents[2] / "llmvp"
sys.path.insert(0, str(LLMVP))

PERSONA = "You help in a small kitchen and its garden. Be brief and exact."
PROMPTS = (
    "How many minutes for a soft-boiled egg? Answer in one short sentence.",
    "A recipe for 4 people takes 300 g of rice. How much for 10 people? Give the amount and one line of working.",
    "Name three vegetables to sow in March, as a JSON array of strings and nothing else.",
    "Rewrite in one friendly sentence: the garden tap is off until Monday.",
)
#: The earlier turn of `mixed`.
EARLIER = ("When do I water tomatoes?", "Early in the morning, at the root.")

#: arm -> reading -> (low, expected, high). KL in nats, the mean over the continuation; first choice in %; tags: prompts of four with whole ones.
EXPECTED = {
    "floor": {"kl": (0.0005, 0.004, 0.02), "first": (95, 98.5, 100)},
    "max_filler": {
        "kl": (0.001, 0.01, 0.06),
        "first": (93, 97.5, 100),
        "tags": (4, 4, 4),
    },
    "low_filler": {"kl": (0.001, 0.01, 0.06), "first": (93, 97.5, 100), "tags": (4, 4, 4)},  # fmt: skip
    "off_fillers": {"kl": (0.01, 0.08, 0.5), "first": (82, 93, 99), "tags": (3, 4, 4)},
    "empty_think": {"kl": (0.01, 0.08, 0.4), "first": (85, 94, 99), "tags": (4, 4, 4)},
    "gate_only": {"kl": (0.01, 0.10, 0.5), "first": (83, 93, 99), "tags": (3, 4, 4)},
    "mixed": {"kl": (0.002, 0.02, 0.1), "first": (91, 96.5, 100), "tags": (4, 4, 4)},
}
ARMS = tuple(EXPECTED)[1:]
CONTROL = re.compile(r"<\|\w+\|>|</?think>|\[/?THINK\]")


class Form(NamedTuple):
    """One way to ask: the segments, and whether the prompt ends inside the reasoning."""

    segments: tuple
    thinks: bool


class Pair(NamedTuple):
    template: Form
    other: Form


def _turn(
    r, head: list, ask: str, tail: list, thinks: bool, before: Optional[list] = None
) -> Form:
    return Form(
        tuple(head + (before or []) + r.render_user_segments(ask) + tail), thinks
    )


def pairs(r, ask: str, fillers) -> dict:
    """{arm: its Pair, or why this family has none}. ``r``: the config's renderer; ``fillers(point)``: how many its head takes to be as long as the
    longest (formats/head_padding.py), 0 for a family without a filler."""
    s, t = r.s, r.s.thinking
    points = [r.resolve(p.at) for p in s.effort.points]
    on = [p for p in points if p.think]
    off = next((p for p in points if not p.think), None)

    def head(p, n=0):
        return r.render_system_segments(persona=PERSONA, effort=p, fillers=n)

    gate = r.render_generation_prompt_segments
    out: dict = {}

    if not s.system_block.head_filler:
        out["max_filler"] = out["low_filler"] = out["off_fillers"] = (
            f"family {s.family} declares no head filler"
        )
    else:
        short = next((p for p in reversed(on) if fillers(p)), None)
        low = next((p for p in on if fillers(p)), None)

        def filled(p):
            return Pair(
                _turn(r, head(p), ask, gate(p), True),
                _turn(r, head(p, fillers(p)), ask, gate(p), True),
            )

        out["max_filler"] = (
            filled(short) if short else "no thinking head is shorter than the longest"
        )
        out["low_filler"] = (
            filled(low)
            if low and low.line != short.line
            else "no other thinking head is shorter than the longest"
        )
        out["off_fillers"] = (
            Pair(
                _turn(r, head(off), ask, gate(off), False),
                _turn(r, head(off, fillers(off)), ask, gate(off), False),
            )
            if off and fillers(off)
            else "the head of a turn that does not think needs none"
        )

    empty = (
        t.style == "inline_tags"
        and t.open_tag
        and t.open_tag in (t.history_empty or "")
    )
    if not (empty and off and on):
        why = f"family {s.family}: its history holds no empty think element, or it has one gate"
        return {**out, "empty_think": why, "gate_only": why, "mixed": why}
    top = on[-1]
    header = r._message_frame("assistant")[0]
    template = _turn(r, head(off), ask, gate(off), False)
    written = _turn(r, head(top), ask, header + [(t.history_empty, True)], False)
    today = _turn(r, head(top), ask, gate(off), False)
    out["empty_think"] = (
        Pair(template, written)
        if written != template
        else "the template's own non-thinking turn is that form"
    )
    out["gate_only"] = (
        Pair(template, today)
        if today != template
        else "the head states no effort: today's form is the template's"
    )

    asked, answer = EARLIER
    close = r._message_frame("assistant")[1]
    ends = (
        [(close[0][0].split(s.tokens.gen_stop)[0], True)]
        if close and s.tokens.gen_stop in close[0][0]
        else []
    )
    decoded = (
        r.render_user_segments(asked)
        + gate(off)
        + [(answer, False)]
        + ends
        + r.render_turn_transition_segments()
    )
    as_written = r.render_user_segments(asked) + r.render_assistant_history_segments(
        answer
    )
    a = _turn(r, head(top), ask, gate(top), True, as_written)
    b = _turn(r, head(top), ask, gate(top), True, decoded)
    out["mixed"] = (
        Pair(a, b)
        if text_of(a) != text_of(b)
        else "the session's bytes are the template's"
    )
    return out


def text_of(form: Form) -> str:
    return "".join(text for text, _ in form.segments)


def reading(raw: str, form: Form, family: str, ended: bool, filler: str) -> dict:
    """What the model wrote on its own, taken apart as the server does it."""
    from core.fsm_labeller import fsm_extract_phases

    got = fsm_extract_phases(raw, family=family, prefilled_think=form.thinks)
    left = CONTROL.findall(got["T"] + got["C"])
    whole = not left and not (filler and filler in raw)
    if ended:  # else --gen cut it, and what is missing was not refused
        whole = whole and bool(got["C"]) and (bool(got["T"]) or not form.thinks)
    return {
        "tags_whole": bool(whole),
        "ended": ended,
        "left_over": left,
        "reasoning": got["T"],
        "answer": got["C"],
        "raw": raw,
    }


def distance(p: np.ndarray, q: np.ndarray, ids: list) -> dict:
    """KL(p || q) and the first choices over the continuation's positions (logits, a row each), and what the continuation's own tokens lose."""

    def logs(x):
        x = x.astype(np.float64)
        x -= x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    a, b = logs(p), logs(q)
    kl = (np.exp(a) * (a - b)).sum(axis=1)
    at = np.arange(len(ids))
    return {
        "kl": float(kl.mean()),
        "kl_first": float(kl[0]),
        "kl_max": float(kl.max()),
        "first": 100 * float((a.argmax(1) == b.argmax(1)).mean()),
        "nats": float((b[at, ids] - a[at, ids]).mean()),
        "positions": len(ids),
    }


class Reader:
    """The model, one sequence."""

    def __init__(self, model, context, n_ctx: int, ubatch: int):
        from ouro_llama.core import Batch

        self.m, self.c, self.n_ctx, self.ubatch = model, context, n_ctx, ubatch
        self.batch = Batch(n_ctx, 0, 1)

    def ids(self, form: Form) -> list:
        from inference.tokenizer import tokenize_segments

        return tokenize_segments(self.m, list(form.segments))

    def _read(self, ids: list, start: int, want: int) -> np.ndarray:
        """``ids`` from position ``start``; the logits after the last ``want`` of them, a decode a micro-batch. Every decode asks for a row at least:
        the tree's prompt pool aborts on one that asks none (some graphs)."""
        rows = []
        for lo in range(0, len(ids), self.ubatch):
            part = ids[lo : lo + self.ubatch]
            self.batch.reset()
            asked = []
            for j, t in enumerate(part):
                wanted = lo + j >= len(ids) - want
                self.batch.add_token(
                    int(t), start + lo + j, [0], wanted or j == len(part) - 1
                )
                if wanted:
                    asked.append(j)
            if self.c.decode(self.batch) != 0:
                raise RuntimeError("no room in the context")
            rows += [np.array(self.c.logits_ith(j), np.float32) for j in asked]
        return np.stack(rows)

    def write(self, prompt: list, most: int) -> tuple:
        """(the tokens written greedily, the end token among them; whether it ended)."""
        self.c.memory_clear()
        got = [int(self._read(prompt, 0, 1)[-1].argmax())]
        while not self.m.token_is_eog(got[-1]) and len(got) < most:
            got.append(
                int(self._read([got[-1]], len(prompt) + len(got) - 1, 1)[-1].argmax())
            )
        return got, self.m.token_is_eog(got[-1])

    def behind(self, prompt: list, ids: list, cut: int = 0) -> np.ndarray:
        """The logits that chose each of ``ids`` behind ``prompt``. ``cut``: the first so many tokens in a decode of their own."""
        self.c.memory_clear()
        text = prompt + ids[:-1]
        if cut:
            self._read(text[:cut], 0, 1)
        return self._read(text[cut:], cut, len(ids))


def run(a) -> None:
    config, r, reader, fillers = load(a)
    arms = [x for x in a.arms.split(",") if x]
    if unknown := set(arms) - set(ARMS):
        sys.exit(f"no arm {', '.join(sorted(unknown))}: {', '.join(ARMS)}")
    a.out.mkdir(parents=True, exist_ok=True)
    filler = r.s.system_block.head_filler
    made: dict = {}  # the template's forms, shared by arms

    def say(text):
        return reader.m.detokenize(text, special=True).decode("utf-8", errors="replace")

    for arm in arms:
        t0, rows = time.monotonic(), []
        for i, ask in enumerate(PROMPTS):
            pair = pairs(r, ask, fillers)[arm]
            if isinstance(pair, str):
                rows = pair
                break
            key = text_of(pair.template)
            if key not in made:
                prompt = reader.ids(pair.template)
                ids, ended = reader.write(prompt, a.gen)
                p = reader.behind(prompt, ids)
                again = reader.behind(prompt, ids, cut=len(prompt) // 2)
                made[key] = (
                    ids,
                    p,
                    distance(p, again, ids),
                    reading(
                        say(ids[: len(ids) - ended]),
                        pair.template,
                        config.model.family,
                        ended,
                        filler,
                    ),
                )
            ids, p, floor, own = made[key]
            other = reader.ids(pair.other)
            dist = distance(p, reader.behind(other, ids), ids)
            wrote, ended = reader.write(other, a.gen)
            its = reading(
                say(wrote[: len(wrote) - ended]),
                pair.other,
                config.model.family,
                ended,
                filler,
            )
            for x, n in ((own, ids), (its, wrote)):
                x["tokens"] = len(n)
                x["reasoning_tokens"] = (
                    len(reader.m.tokenize(x["reasoning"].encode()))
                    if x["reasoning"]
                    else 0
                )
            rows.append(
                {
                    "prompt": i,
                    "ask": ask,
                    "floor": floor,
                    "distance": dist,
                    "template": own,
                    "other": its,
                    "forms": [text_of(pair.template), text_of(pair.other)],
                }
            )
            print(
                f"{arm} {i}: KL {dist['kl']:.4f} (floor {floor['kl']:.4f}), first {dist['first']:.1f} %, tags {its['tags_whole']}",
                flush=True,
            )
        record = {
            "arm": arm,
            "config": a.config,
            "minutes": round((time.monotonic() - t0) / 60, 1),
            "rows": rows,
        }
        (a.out / f"{arm}.json").write_text(
            json.dumps(record, indent=1, ensure_ascii=False)
        )
    show(a.out)
    sys.stdout.flush()
    os._exit(0)  # the loader's threads


def load(a, vocab_only: bool = False) -> tuple:
    """The config, its renderer, the model (a Reader, or the vocabulary), and how many fillers a point's head takes."""
    from core.config import load_named_config, set_config
    from formats.head_padding import fillers as count
    from formats.registry import get_renderer
    from inference.load_options import context_options, model_options
    from inference.tokenizer import tokenize_segments
    from onboarding._gate import ShapeRefused, config_run

    config = load_named_config(a.config)
    set_config(config)
    m, path = config.model, str(Path(a.model or config.model.path).expanduser())
    if m.moe_stream:
        placed = config_run(config, n_ctx=a.ctx)
        mo, co, env = placed.model, placed.context, placed.env
    else:
        if m.kv_overrides:
            raise ShapeRefused(f"{m.name}: model.kv_overrides: not carried here")
        mo, env = model_options(m), {k: str(v) for k, v in m.ouro_env.items()}
        co = {
            **context_options(m, n_threads=config.resources.cpu_threads),
            "n_ctx": a.ctx,
        }
    co["n_batch"] = min(co["n_batch"], a.ctx)
    co["n_ubatch"] = min(co["n_ubatch"], co["n_batch"])
    os.environ.update(env)
    import ouro_llama
    from ouro_llama.core import Context, Model

    ouro_llama.load(ouro_llama.resolve_bundle(m.ouro_bundle))
    model = Model(path, {**mo, "vocab_only": True} if vocab_only else mo)
    r = get_renderer(m.family).for_config(config)

    def length(p, n):
        return len(
            tokenize_segments(
                model, r.render_system_segments(persona=PERSONA, effort=p, fillers=n)
            )
        )

    has = r.s.system_block.head_filler
    fillers = (lambda p: count(r.s, m, p, length)) if has else (lambda p: 0)
    if vocab_only:
        return config, r, model, fillers
    return config, r, Reader(model, Context(model, co), a.ctx, co["n_ubatch"]), fillers


def _band(arm: str, what: str, got: float) -> str:
    low, mid, high = EXPECTED[arm][what]
    return f"{'in' if low <= got <= high else 'OUT OF'} {low:g}..{high:g}, expected {mid:g}"


def show(out: Path) -> None:
    done = [
        json.loads(p.read_text()) for arm in ARMS if (p := out / f"{arm}.json").exists()
    ]
    if not done:
        sys.exit(f"{out}: nothing was run there")

    def mean(rows, side, k):
        return float(np.mean([x[side][k] for x in rows]))

    print(
        f"\n{done[0]['config']}: against the template's own form, {len(PROMPTS)} prompts, greedy"
    )
    for d in done:
        rows = d["rows"]
        if isinstance(rows, str):
            print(f"\n{d['arm']}: not for this model: {rows}")
            continue
        kl, first = mean(rows, "distance", "kl"), mean(rows, "distance", "first")
        fkl, ffirst = mean(rows, "floor", "kl"), mean(rows, "floor", "first")
        tags = sum(x["other"]["tags_whole"] for x in rows)
        print(f"\n{d['arm']}  ({d['minutes']} min)")
        print(
            f"  KL            {kl:.4f}  [{_band(d['arm'], 'kl', kl)}]   floor {fkl:.4f} [{_band('floor', 'kl', fkl)}]   {kl / max(fkl, 1e-9):.1f} x the floor"
        )
        print(
            f"  first choice  {first:.1f} %  [{_band(d['arm'], 'first', first)}]   floor {ffirst:.1f} % [{_band('floor', 'first', ffirst)}]"
        )
        print(
            f"  tags whole    {tags} of {len(rows)}  [{_band(d['arm'], 'tags', tags)}]   the template's form {sum(x['template']['tags_whole'] for x in rows)}"
        )
        for x in rows:
            t, o = x["template"], x["other"]
            print(
                f"   {x['prompt']}: KL {x['distance']['kl']:.4f} (first token {x['distance']['kl_first']:.4f}, max {x['distance']['kl_max']:.3f}); reasoning {t['reasoning_tokens']} -> {o['reasoning_tokens']} tokens"
                + "".join(
                    f"; {who} cut at {x_['tokens']}"
                    for who, x_ in (("template", t), ("other", o))
                    if not x_["ended"]
                )
                + (
                    ""
                    if o["tags_whole"]
                    else f"; TAGS: left over {o['left_over']}, answer {bool(o['answer'])}"
                )
            )
            print(
                f"      template: {t['answer'][:160]!r}\n      other:    {o['answer'][:160]!r}"
            )


def plan(a) -> None:
    _config, r, vocabulary, fillers = load(a, vocab_only=True)
    from inference.tokenizer import tokenize_segments

    for arm, pair in pairs(r, PROMPTS[0], fillers).items():
        if isinstance(pair, str):
            print(f"{arm}: not for this model: {pair}")
            continue
        n = [len(tokenize_segments(vocabulary, list(f.segments))) for f in pair]
        print(f"{arm}: {n[0]} tokens against {n[1]}; expected {EXPECTED[arm]}")
        print(
            f"   template: {text_of(pair.template)!r}\n   other:    {text_of(pair.other)!r}"
        )
    print(f"floor: expected {EXPECTED['floor']}")
    sys.stdout.flush()
    os._exit(0)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=("run", "show", "plan"))
    ap.add_argument("--config")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument(
        "--model", type=Path, help="another file of the same model (a rehearsal)"
    )
    a = ap.parse_args()
    if a.what != "show" and not a.config:
        ap.error("--config")
    if a.what != "plan" and not a.out:
        ap.error("--out")
    {"run": run, "plan": plan, "show": lambda a: show(a.out)}[a.what](a)


if __name__ == "__main__":
    main()
