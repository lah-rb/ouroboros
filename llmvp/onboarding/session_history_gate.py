#!/usr/bin/env python3
"""The session-history gate: what a model's chat template does with an earlier turn's reasoning, and whether an
LLMVP session holds exactly that (2026-12-14).

The owner's ruling (2026-12-14): each model's session history follows its lab's template, earlier reasoning kept
or dropped, "but do so measured. This probably will need an on boarding step". Each format family states the
template's verdict (formats/<family>.yaml ``thinking.history: keep | drop`` and, for an inline-tag family,
``thinking.history_empty``); a session on a model whose family drops it puts every turn back to the template's form
of the answer after the turn (core/config.py drops_prior_reasoning; design ~/tmp/test_audit/apply/s-rollback_design.md).
A model config may keep a turn in which the FSM found no reasoning as decoded instead (``model.unreasoned_turns:
as_decoded``, core/config.py keeps_unreasoned_turns, 2026-12-15; core/session_manager.py, THE TEMPLATE'S HISTORY):
the stream and state arms follow the config, and the unreasoned arm measures whether a config may set it.
This gate measures that on a config's own model, in five arms, each runnable alone (``--arms``), all but unreasoned
by default:

  verdict  NO GPU. Reads tokenizer.chat_template from the config's GGUF header and renders a three-turn
           conversation through it (system, two answered turns, a last ask) with the earlier reasoning passed back
           and without. The template either writes none of the reasoning passed back (DROP: a last-user gate or a
           switch whose default drops it), writes it for every turn by the default of a switch that drops it when
           turned (KEEP: qwen3.8's preserve_thinking, glm5's clear_thinking), or writes whatever the caller passes,
           with no switch (CALLER DECIDES: then the family's declared value stands on the lab's card, which this
           gate cannot read; configs/reference.yaml step 3c). FAILS when the template decides and the family
           declares the other value, naming the template lines that read the reasoning and the spec line; and when
           what the template writes before an earlier answer without reasoning is not the family's history form
           (renderer.prior_answer_segments: the assistant header, ``history_empty``, a channel family's answer
           header), naming both. Proves: the declaration is the template's. Not proved: anything the model does.
  stream   GPU (design G1). A session of three turns at efforts 100, 0, 100 (--efforts), then a fourth turn that
           generates one token. Compared: the tokens the seat holds from the end of its persona head (the first
           user turn) to where the fourth turn's generation starts, against llama.cpp's own tokenization (special
           tokens parsed) of the template's rendering of the same conversation from its first user turn, with the
           fourth turn's generation prompt (the template's thinking switch set from the turn's effort, plus
           --template-kwarg). A drop family's earlier answers are passed content-only; a keep family's turns are the
           model's own tokens, so for those the seat's own span (our generation prompt and the model's tokens) is
           spliced into the expected side and the framing around it is what is compared. On a config that keeps its
           unreasoned turns, a drop family's turn in which the session's FSM found no reasoning
           (SessionState.last_extraction) is spliced in the same way, a turn it could not read is expected in the
           template's form (a raw commit fails), and when no answered turn reasoned the put-back part is NOT RUN with
           that reason while the kept turns are still compared on their own. Normalised, and nothing
           else: a span where the two differ by one of the family's documented turn-boundary deviations
           (DOCUMENTED_DEVIATIONS, design Q8), only where the template's next text opens a message or the text
           ends; each one is counted and listed. A difference in token split with the same text fails (the
           session tokenized something otherwise than llama.cpp tokenizes the template's text). Proves: the session
           holds the template's conversation. Not proved: that the cached state behind those tokens is right
           (state).
  state    GPU (design G2). Logits are read by tapping the engine's sampler on one seat (Tap); every comparison
           is judged on the tokens that matter: the reference's top-20 logits (max |dlogit|), KL per position, and
           the argmax wherever the reference's top-two margin is at least --eps. The whole vocabulary's max
           |dlogit| is reported, never judged: it is set by the tail (1.5 to 8.8 between two cold prefills that
           differ only in chunking, at a mean KL of 1e-5, on the cards 2026-12-14).
           (a) A seat prefills a prompt to a boundary with the turn checkpoint taken there
           (StreamRequest.checkpoint_at), is rolled back to it (SeqSlot.rollback_to) without generating, and
           continues; the next 64 greedy logits must be BIT-IDENTICAL to the same two streams with no checkpoint,
           on a box whose two control runs agree bit for bit (else the arm says it cannot observe identity).
           (b) Three turns at --efforts put back by the session (the subject; on a config that keeps its unreasoned
           turns, a turn with no reasoning stays as decoded, and when no turn reasoned the put-back part is NOT RUN
           with that reason while (b1) and (b2) still judge the subject), then a fourth teacher-forced over
           64 tokens. (b1), which decides: against a cold seat that decoded the same tokens in the same shapes and
           was never put back (replica_ops: each turn's prompt from where its stream started, split at its
           checkpoint on the restricted profile, the generated tokens it kept one per stream, a tail cut where the
           full profile's session cut, and on a config that grafts heads in a resident session the session's own
           head install at turn 0 and splice at every later turn), and that replica repeated as the determinism
           control: bit-identical where the two replicas are, else within 1.5 x their own difference. (a) and (b)
           hold drafting off (DRAFTING_OFF): a verify step decodes several rows in one batch, so a seat's logits
           depend on its drafts as well as its state. On muse (full profile, tensor split, DFlash, grafted
           heads), 2026-12-14: with drafting off a put-back session is bit-identical to the replica, and to one that
           decodes the cut tokens and cuts them, over three conversations of about 500 positions, and so are the K
           and V values of every layer; the tail cut is exact (dev/caching/HYBRID.md section 8, item 5).
           DRAFTED: on a config whose seats have spares and that drafts, (a) and (b) run again with the drafter on
           (state_drafted): drafted rows rejected and cut right after the copy, then the rollback, and the state
           and the drafter's copy of the seat afterwards bit-identical to seats that never took the checkpoint; the
           session's turns drafted and put back, judged by (b1). The part FAILS when no cut came right after a copy
           (checkpoint_copy_cuts), so such a config is measured at onboarding.
           SESSION_HEAD: on a config that swaps reasoning heads, the cold seats take the head the session ran on (its
           turn-0 install); a session whose head moved mid-way (a stale-body splice, a replay) is by design not a cold
           prefill of its history, and (b) says so (NOT RUN, with the counts from health) instead of judging it.
           (b2), the design's comparison: against
           a cold prefill of the history in one stream (one_stream_ops: what a replay's first turn does, under the
           probe's head on a config that grafts heads), judged against the envelope of the control pairs that do
           not involve the session (that prefill repeated; that prefill against the replica, which differs from it
           in chunking, and where heads are grafted in the head each earlier turn was decoded under: a splice
           leaves the body as it was decoded). The argmax may move only where a control pair moved it too. A
           session exact by (b1) lands on the chunking pair's figures, so (b2) can only see an error larger than
           the shapes move; (b1) sees any. The method is dev/cache_strategy_stress.py's rollback
           mode (removed in b266051c: `git show b266051c^:dev/cache_strategy_stress.py`), ported from the fork's
           single context onto the batched engine. --self-test runs (b) and then (b1) against each seeded wrong
           state (SEEDS: one token of turn 1's answer changed in the cold seat's history; turn 1's reasoning left
           in it, where the template drops it): the arm must pass the session and FAIL every seed. (b) compares the
           state with the subject's own tokens; whether those tokens are the template's is the stream arm's.
           Proves: rolling a turn back leaves the state a cold prefill of the same history would have.
  cost     A RUNNING SERVER (--url; public GraphQL only). The scripted thinking session (COST_TASKS: 24 reasoning
           tasks, three facts to recall at the end; was ~/tmp/editing_pass/gpu/u/session_cost.py) at --effort, and
           per turn and in total: generated tokens, the answer's own tokens, historyTokensDropped and
           historyReplayTokens (read when the server's CompletionResponse has them; a server from before the
           session-history build does not, and the record says so), fresh prefill tokens, prefill and decode ms,
           decode tokens per second early (first five turns) and at depth (last five), the session's depth at the
           last turn, the recall of the three facts, the checkpoint counters (when the server's health query
           reports them) and the spares' memory (the boot line, with --server-log). The record keeps
           session_cost.py's shape, so the records taken before the build compare: `--compare BEFORE [AFTER]` prints
           two records turn by turn and in total, with the differences that matter in lines to paste into a
           config's header. On a server whose config keeps its unreasoned turns, a turn with no reasoning reports 0
           dropped and 0 replayed. Proves: what the history rule costs and saves on this machine. Not a pass/fail on
           speed: it FAILS only when the session errors or recalls none of the three facts.
  unreasoned  GPU, IN PROCESS, ONLY WHEN ASKED. Whether this config may state ``unreasoned_turns: as_decoded``:
           the scripted session (COST_TASKS, --turns of them, each turn's budget --cost-max-tokens, sampling at
           --temperature or the config's own) at --effort (default 0), --runs times each way (default 3, the two
           values alternating), the value forced on a copy of the config object (core/config.py
           with_unreasoned_turns: no file is edited) on one loaded model. Run i of both values samples with seed
           --seed + i (the seed the engine builds each turn's sampler with: Worker.scripted_session), so runs differ
           and pair across the values; the seeds are printed and recorded. One warm-up session goes first and is
           discarded (the first session after boot did not reproduce with its seed on the rig, 2026-12-15); the
           report says whether it matched run 1. Two runs of one value that write the same tokens throughout make the
           arm NOT RUN: the measurement did not sample. Per side: sessions that finished every
           turn, the sessions that ended early and on what, tokens generated, the depth at the last turn, and the
           answer tokens re-read (the replays the next turns prefilled) with the seconds they took (each re-read's
           share of the prefill that carried it). One verdict line: as_decoded SUPPORTED (PASSED) or NOT SUPPORTED
           (FAILED) by this measurement, the criterion printed with it (UNREASONED_CRITERION). NOT RUN when the
           config's sessions put no turn back (a keep family, or a model that cannot think), and when no turn of
           the first run each way lacked reasoning (the model reasons at that effort: it measures nothing).

RUN, on a GPU box with the cards free (no server), from llmvp/:

    .venv/bin/python llmvp.py --session-history-gate --config qwen3.5-9b-3060 --arms verdict
    .venv/bin/python llmvp.py --session-history-gate --config qwen3.5-9b-3060 --arms verdict,stream,state
    .venv/bin/python llmvp.py --session-history-gate --config qwen3.5-9b-3060 --self-test   # the state arm's own
    # then with the config's server up (llmvp.py --backend), the cost, and against a record taken before:
    .venv/bin/python llmvp.py --session-history-gate --config qwen3.5-9b-3060 --arms cost --effort 100 \\
        --url http://127.0.0.1:8008/graphql --server-log logs/llmvp_server.log --compare <before.json>
    .venv/bin/python llmvp.py --session-history-gate --compare <before.json> <after.json>   # no model, no server
    # whether the config may keep its unreasoned turns (cards free, no server; 2 x --runs sessions of 24 turns):
    .venv/bin/python llmvp.py --session-history-gate --config inkling-2-mini-26b-a3 --arms unreasoned --effort 0

The last lines say, per arm, PASSED / FAILED / NOT RUN and why; the exit status is 1 when any arm FAILED. The record
(every arm's figures, the template lines, the comparisons) is written as JSON under
~/tmp/llmvp_onboarding/session_history_gate/ (beside the stream gate's record), or --out.

WHAT TO RECORD IN THE CONFIG HEADER (configs/reference.yaml step 3c): the verdict line (the template's class, the
template lines, the family's value; for CALLER DECIDES, the card's words), the gate's date and record path, the
stream and state lines (PASSED, or what differed), and the cost arm's --compare lines (depth at the last turn,
decode speed at depth, tokens generated and prefilled, recall).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # run as a script: a worker, or by hand
    sys.path.insert(0, str(HERE.parent))
from onboarding._gate import LLMVP, PYTHON, REPO, run_worker, worker_env  # noqa: E402

FLAG = "--session-history-gate"
ARMS = ("verdict", "stream", "state", "cost", "unreasoned")
#: the arms a run without --arms takes (unreasoned runs 2 x --runs sessions of 24 turns: only when asked)
DEFAULT_ARMS = ("verdict", "stream", "state", "cost")
#: the arms that load the model, in one worker process (one model per process)
WORKER_ARMS = ("stream", "state", "unreasoned")
PASSED, FAILED, NOT_RUN = "PASSED", "FAILED", "NOT RUN"
OUT_DIR = Path.home() / "tmp" / "llmvp_onboarding" / "session_history_gate"

# ── the template ─────────────────────────────────────────────────────────────

#: The message fields a chat template reads an assistant turn's reasoning from (reasoning_content: the Qwen, GLM,
#: Gemma, MiMo, Flint, Mistral, Inkling, muse templates; thinking: gpt-oss's; reasoning: none banked yet).
REASONING_KEYS = ("reasoning_content", "thinking", "reasoning")
#: A template's switches for the CURRENT request's thinking, set from the turn's effort (True when it thinks).
THINKING_SWITCHES = ("enable_thinking", "thinking")
#: A template's inputs that are not switches (never flipped when looking for one).
TEMPLATE_INPUTS = frozenset(
    {
        "messages",
        "tools",
        "add_generation_prompt",
        "bos_token",
        "eos_token",
        "raise_exception",
        "strftime_now",
        "documents",
        "tool_choice",
        "custom_tools",
        "date_string",
        "builtin_tools",
        "tools_in_user_message",
        "namespace",
        "range",
        "dict",
        "cycler",
        "joiner",
        "lipsum",
    }
)
#: The conversation the verdict renders: earlier turns' asks, answers and reasoning, then the last ask. Markers no
#: template writes on its own, so each is found where the template put it.
ASKS = ("gate-ask-one", "gate-ask-two", "gate-ask-three")
ANSWERS = ("gate-answer-one", "gate-answer-two")
REASONS = ("gate-reason-one", "gate-reason-two")
SYSTEM = "gate-system"


def template_environment():
    """transformers' chat-template environment: sandboxed and immutable (a GGUF's template is third-party code),
    trim_blocks, lstrip_blocks, loopcontrols, its ``{% generation %}`` tag rendering its body, and the globals
    templates call (raise_exception, strftime_now, a tojson that keeps non-ASCII)."""
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _Generation(jinja2.ext.Extension):
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[jinja2.ext.loopcontrols, _Generation],
    )

    def _raise(message):
        raise jinja2.exceptions.TemplateError(message)

    def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            x,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: dt.date(2026, 12, 14).strftime(fmt)
    env.filters["tojson"] = _tojson
    return env


def render(src: str, messages: list, kwargs: Optional[dict] = None) -> str:
    """``src`` rendered over ``messages`` with the generation prompt, no tools, and ``kwargs``."""
    kw = {"add_generation_prompt": True, "tools": None, **(kwargs or {})}
    return template_environment().from_string(src).render(messages=messages, **kw)


def template_variables(src: str) -> set:
    """The template's top-level variables that are not its inputs: where its switches are."""
    import jinja2.meta

    env = template_environment()
    return set(jinja2.meta.find_undeclared_variables(env.parse(src))) - TEMPLATE_INPUTS


def reasoning_lines(src: str) -> list:
    """The template lines that read an assistant turn's reasoning: ``message.reasoning_content``,
    ``message['thinking']``, ``'reasoning_content' in message``, ``message.get('reasoning_content')``.
    """
    from jinja2 import nodes

    env = template_environment()
    lines = set()
    for node in env.parse(src).find_all((nodes.Getattr, nodes.Const)):
        if isinstance(node, nodes.Getattr) and node.attr in REASONING_KEYS:
            lines.add(node.lineno)
        elif isinstance(node, nodes.Const) and node.value in REASONING_KEYS:
            lines.add(node.lineno)
    return sorted(lines)


def variable_lines(src: str, name: str) -> list:
    """The template lines that read the top-level variable ``name``."""
    from jinja2 import nodes

    env = template_environment()
    return sorted(
        {n.lineno for n in env.parse(src).find_all(nodes.Name) if n.name == name}
    )


def literal_lines(src: str, text: str) -> list:
    """The template lines whose string literals spell part of ``text`` (where a form is written)."""
    from jinja2 import nodes

    if not text:
        return []
    env = template_environment()
    return sorted(
        {
            n.lineno
            for n in env.parse(src).find_all(nodes.Const)
            if isinstance(n.value, str) and n.value.strip() and n.value.strip() in text
        }
    )


def span(lines: Sequence[int]) -> str:
    """Line numbers as ranges: [3, 4, 5, 9] -> "3-5, 9"."""
    out, run = [], []
    for n in sorted(set(lines)):
        if run and n == run[-1] + 1:
            run.append(n)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [n]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out) or "none"


def read_chat_template(gguf: str) -> dict:
    """The default chat template of the GGUF at ``gguf`` (any part of a split set: the keys are in the part that
    has them), with its BOS and EOS texts, from the header alone (onboarding/gguf_geometry.read_kv).
    """
    from inference import gguf_sizes
    from onboarding.gguf_geometry import read_kv

    kv: dict = {}
    for part in gguf_sizes.split_parts(gguf):
        kv = read_kv(part)
        if "general.architecture" in kv:
            break
    src = kv.get("tokenizer.chat_template")
    if not src:
        raise ValueError(f"{gguf}: the header holds no tokenizer.chat_template")
    tokens = kv.get("tokenizer.ggml.tokens") or []

    def text(key: str) -> str:
        i = kv.get(key)
        return tokens[i] if isinstance(i, int) and 0 <= i < len(tokens) else ""

    return {
        "source": src,
        "bos_token": text("tokenizer.ggml.bos_token_id"),
        "eos_token": text("tokenizer.ggml.eos_token_id"),
        "architecture": kv.get("general.architecture"),
    }


def switches_for(src: str, think: bool, extra: Optional[dict] = None) -> dict:
    """The template's kwargs for a request that thinks (``think``) or not: each of its THINKING_SWITCHES set to
    ``think``, then ``extra`` (--template-kwarg) over them."""
    have = template_variables(src)
    kw = {sw: bool(think) for sw in THINKING_SWITCHES if sw in have}
    kw.update(extra or {})
    return kw


# ── the verdict arm ──────────────────────────────────────────────────────────


def conversation(
    *, passed: bool, field_names: Sequence[str], inline: Optional[tuple]
) -> list:
    """The verdict's conversation: a system message, two answered turns, the last ask. ``passed``: each earlier
    answer carries its reasoning, under every name in ``field_names``; with ``inline`` = (open, close), inside the
    content instead (a template with no reasoning field writes the content verbatim)."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for ask, answer, reason in zip(ASKS, ANSWERS, REASONS):
        msgs.append({"role": "user", "content": ask})
        if passed and inline:
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"{inline[0]}{reason}{inline[1]}{answer}",
                }
            )
            continue
        msg = {"role": "assistant", "content": answer}
        if passed:
            msg.update({k: reason for k in field_names})
        msgs.append(msg)
    msgs.append({"role": "user", "content": ASKS[-1]})
    return msgs


@dataclass
class Reading:
    """What a template does with an earlier turn's reasoning (classify)."""

    kind: str  # "drop" | "keep" | "caller" | "unclassified"
    how: str  # one sentence
    lines: list  # the template lines that read the reasoning (or the switch's)
    passed: str  # the rendering with the reasoning passed back
    plain: str  # ... without it
    kwargs: dict
    # the setting that drops it, for keep: "preserve_thinking=False"
    switch: Optional[str] = None
    # that switch is the request's own thinking switch (laguna; the owner's D1)
    follows_request: bool = False
    # the template reads no reasoning field: an answer's content is written verbatim
    no_field: bool = False


def _written(text: str) -> list:
    return [reason in text for reason in REASONS]


def classify(
    src: str,
    *,
    kwargs: Optional[dict] = None,
    inline: tuple = ("<think>", "</think>"),
) -> Reading:
    """Read what ``src`` does with an earlier turn's reasoning, at ``kwargs`` (switches_for(..., think=True) and
    the template's BOS/EOS texts).

    drop    it writes none of the reasoning passed back (a last-user gate; a switch whose default drops it; or no
            reasoning field, and it strips the reasoning out of the content itself);
    keep    it writes it for every earlier turn, and one of its boolean variables, turned, drops it all (the
            switch's default keeps it: configs/reference.yaml step 3c, step 1);
    caller  it writes whatever is passed back and nothing turns that off: the lab decides (steps 2-3);
            a template with no reasoning field that writes the content verbatim is the same;
    unclassified  anything else (some turns written, some not): a template this reading does not know.
    """
    kwargs = dict(kwargs or {})
    lines = reasoning_lines(src)
    no_field = not lines
    keys = () if no_field else REASONING_KEYS
    inl = inline if no_field else None
    passed_msgs = conversation(passed=True, field_names=keys, inline=inl)
    plain_msgs = conversation(passed=False, field_names=keys, inline=None)
    passed = render(src, passed_msgs, kwargs)
    plain = render(src, plain_msgs, kwargs)
    written = _written(passed)
    reading = dict(
        passed=passed, plain=plain, kwargs=kwargs, lines=lines, no_field=no_field
    )
    if not any(written):
        how = (
            "it strips the reasoning out of an earlier answer's content (no reasoning field)"
            if no_field
            else "it writes none of the reasoning passed back for an earlier turn"
        )
        return Reading(kind="drop", how=how, **reading)
    if not all(written):
        return Reading(
            kind="unclassified",
            how=f"it writes the reasoning of some earlier turns and not others ({written})",
            **reading,
        )
    if no_field:
        return Reading(
            kind="caller",
            how="it has no reasoning field and writes an earlier answer's content verbatim",
            **reading,
        )
    for name in sorted(template_variables(src)):
        for value in (True, False):
            if kwargs.get(name, None) is value:
                continue
            try:
                turned = render(src, passed_msgs, {**kwargs, name: value})
            except Exception:  # noqa: BLE001 — not a switch of this kind
                continue
            answers_kept = all(a in turned for a in ANSWERS)
            if answers_kept and not any(_written(turned)):
                return Reading(
                    kind="keep",
                    how=(
                        f"it writes the reasoning of every earlier turn by default, and {name}={value} "
                        "drops it"
                    ),
                    switch=f"{name}={value}",
                    follows_request=name in THINKING_SWITCHES,
                    **{
                        **reading,
                        "lines": sorted(set(lines) | set(variable_lines(src, name))),
                    },
                )
    return Reading(
        kind="caller",
        how="it writes whatever reasoning is passed back for an earlier turn, and no switch turns that off",
        **reading,
    )


def spec_lines(spec: Path) -> dict:
    """The line of ``history:`` and ``history_empty:`` in a format spec."""
    out: dict = {}
    for n, line in enumerate(spec.read_text(encoding="utf-8").splitlines(), 1):
        m = re.match(r"\s+(history|history_empty):", line)
        if m and m.group(1) not in out:
            out[m.group(1)] = n
    return out


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _lead(text: str, ask: str, answer: str) -> str:
    """What ``text`` writes between the end of ``ask`` and ``answer``."""
    i = text.index(ask) + len(ask)
    return text[i : text.index(answer, i)]


def answer_frame(r: Any) -> tuple:
    """(what the family writes before an earlier answer, the part of its closer it writes after it):
    renderer.prior_answer_segments around its one non-framing segment, the content."""
    from formats.renderer import join_segments

    segs = r.prior_answer_segments("")
    k = [framing for _text, framing in segs].index(False)
    return join_segments(segs[:k]), join_segments(segs[k + 1 :])


def judge_verdict(reading: Reading, schema: Any, spec: Path, src: str) -> dict:
    """The verdict arm's result for a template ``reading`` against the family ``schema`` (formats/<family>.yaml at
    ``spec``): {"status", "why", "lines", "record"}."""
    from formats.renderer import FormatRenderer

    t = schema.thinking
    family = schema.family
    at = spec_lines(spec)
    spec_name = f"formats/{spec.name}"
    lines: list = []
    record = {
        "template_class": reading.kind,
        "template_says": reading.how,
        "template_reasoning_lines": reading.lines,
        "switch": reading.switch,
        "follows_request": reading.follows_request,
        "no_reasoning_field": reading.no_field,
        "kwargs": reading.kwargs,
        "declared_history": t.history,
        "declared_history_empty": t.history_empty,
        "spec": spec_name,
        "spec_lines": at,
    }
    if t.style == "none":
        return {
            "status": NOT_RUN,
            "why": f"{family} has no thinking channel ({spec_name}: thinking.style none): there is no earlier "
            "reasoning to verdict",
            "lines": lines,
            "record": record,
        }
    tl = f"template lines {span(reading.lines)}"
    hl = f"{spec_name}:{at.get('history', '?')}"
    failures: list = []
    if reading.kind == "unclassified":
        failures.append(f"the template is unclassified: {reading.how} ({tl})")
    elif reading.kind == "caller":
        lines.append(
            f"caller decides: {reading.how} ({tl}); {hl} declares {t.history}, which stands on the lab's card "
            "(this gate cannot read it): record the card's words in the config header"
        )
    elif reading.kind != t.history:
        failures.append(
            f"the template {'keeps' if reading.kind == 'keep' else 'drops'} an earlier turn's reasoning: "
            f"{reading.how} ({tl}); {hl} declares history: {t.history}"
        )
    else:
        lines.append(
            f"the template {reading.kind}s it: {reading.how} ({tl}); {hl} declares {t.history}"
        )
    if reading.follows_request:
        lines.append(
            f"NOTE: the switch that drops it ({reading.switch}) is the request's own thinking switch: the template "
            "writes earlier reasoning by the CURRENT request's setting, so a session that mixes efforts is off "
            "the template at the turns whose setting differs (laguna; the owner's decision D1)"
        )
    # The history form: what the template writes before an earlier answer that carries no reasoning (the
    # rendering without it) against the family's (renderer.prior_answer_segments: frame, empty form, content,
    # the closer's part before the stop).
    r = FormatRenderer(schema)
    pre, part = answer_frame(r)
    forms = []
    for i, (ask, answer) in enumerate(zip(ASKS, ANSWERS)):
        expected = pre + answer + part
        lead = _lead(reading.plain, ask, answer)
        forms.append({"turn": i + 1, "template_writes": lead, "family_writes": pre})
        if expected in reading.plain:
            continue
        if t.style == "inline_tags" and t.history_empty is not None:
            header = pre[: len(pre) - len(t.history_empty)] if t.history_empty else pre
            if header and header in lead:
                observed = lead[lead.rindex(header) + len(header) :]
                el = f"{spec_name}:{at.get('history_empty', '?')}"
                where = literal_lines(src, observed) or reading.lines
                failures.append(
                    f"before earlier answer {i + 1} the template writes {_quote(observed)} after the assistant "
                    f"header (template lines {span(where)}); {el} declares history_empty: "
                    f"{_quote(t.history_empty)}"
                )
                break
        failures.append(
            f"before earlier answer {i + 1} the template writes {_quote(lead)}; the family's history form is "
            f"{_quote(pre)} then the answer{(' then ' + _quote(part)) if part else ''} (renderer."
            f"prior_answer_segments; {spec_name}: role_tokens / thinking)"
        )
        break
    record["forms"] = forms
    if (
        reading.passed != reading.plain
        and t.history == "drop"
        and reading.kind == "drop"
    ):
        a = _lead(reading.passed, ASKS[0], ANSWERS[0])
        if a != forms[0]["template_writes"]:
            lines.append(
                f"NOTE: with its reasoning passed back the template writes an earlier answer as {_quote(a)} "
                f"instead; a session holds the content-only form {_quote(forms[0]['template_writes'])}"
            )
    for f in failures:
        lines.append(f"FAILED: {f}")
    if failures:
        return {"status": FAILED, "why": failures[0], "lines": lines, "record": record}
    empty = (
        f", and the empty form {_quote(t.history_empty)} ({spec_name}:{at.get('history_empty', '?')}) is what it "
        "writes"
        if t.history_empty is not None
        else ", and its answer frame is the family's"
    )
    verb = {"drop": "drops", "keep": "keeps"}.get(reading.kind)
    head = (
        f"the template {verb} earlier reasoning ({tl}) as {hl} declares"
        if verb
        else f"caller decides ({tl}): the declared {t.history} ({hl}) stands on the lab's card"
    )
    return {"status": PASSED, "why": head + empty, "lines": lines, "record": record}


def verdict_arm(
    *,
    src: str,
    family: str,
    tokens: Optional[dict] = None,
    extra: Optional[dict] = None,
    formats_dir: Optional[Path] = None,
) -> dict:
    """The verdict arm over template ``src`` for ``family``'s spec (formats_dir: the specs' directory, LLMVP's by
    default; ``tokens``: the template's bos_token / eos_token texts)."""
    import yaml

    from formats.schema import FormatSchema

    spec = (formats_dir or LLMVP / "formats") / f"{family}.yaml"
    schema = FormatSchema(**yaml.safe_load(spec.read_text(encoding="utf-8")))
    t = schema.thinking
    inline = (t.open_tag or "<think>", t.close_tag or "</think>")
    kwargs = {**(tokens or {}), **switches_for(src, think=True, extra=extra)}
    reading = classify(src, kwargs=kwargs, inline=inline)
    return judge_verdict(reading, schema, spec, src)


# ── the stream arm: the seat's tokens against the template's ──────────────────

#: family -> {(what a session writes, what the template writes)}: the turn-boundary bytes where a session is known
#: to differ from its template, fixed family-wide separately (design s-rollback Q8, and two of the same class the
#: banked templates showed on 2026-12-14; tests/test_strip_template_golden.py pins each as a real difference). The
#: stream arm forgives a span only when it is one of these AND sits where the template's next text opens a message
#: or the text ends.
DOCUMENTED_DEVIATIONS = {
    # (fixed and compared strictly: muse-glimmer's "\n" for <|eot|> on 2026-12-14; on 2026-12-15 the qwen-shaped
    # families' bare <|im_end|> for <|im_end|>\n (qwen, qwen38, qwen4, nemotron, and every olmo and chatml closer)
    # and harmony's <|end|>\n for <|end|>)
    "deepseek41": {("", "<｜end▁of▁sentence｜>")},
    "glm4": {("<|endoftext|>", "")},
    # the template has no generation prompt; ours prefills the one token every answer of it starts with
    "inkling": {("<|message_model|>", "")},
}


def compare_history(
    ours: Sequence[int],
    expected: Sequence[int],
    detok: Callable[[Sequence[int]], str],
    *,
    family: str,
    opens: Sequence[str],
) -> dict:
    """The seat's tokens (``ours``) against the expected tokens (llama.cpp's tokenization of the template's text),
    span by span (difflib over the token ids). A differing span passes only when its two texts are one of
    ``family``'s DOCUMENTED_DEVIATIONS and the expected text after it starts with one of ``opens`` (a message's
    opening frame) or ends there; each such span is listed as normalised. Any other span fails, a span with the
    same text in another token split included."""
    allowed = DOCUMENTED_DEVIATIONS.get(family, set())
    sm = difflib.SequenceMatcher(None, list(ours), list(expected), autojunk=False)
    normalised, differences = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        o, t = detok(ours[i1:i2]), detok(expected[j1:j2])
        rest = detok(expected[j2 : j2 + 24])
        at_boundary = j2 == len(expected) or any(
            f and rest.startswith(f) for f in opens
        )
        item = {
            "at": i1,
            "session": o,
            "template": t,
            "before": detok(ours[max(0, i1 - 12) : i1]),
            "after": rest,
        }
        if o == t:
            item["why"] = (
                "the same text in another token split: the session tokenized it otherwise than llama.cpp "
                "tokenizes the template's text"
            )
            differences.append(item)
        elif (o, t) in allowed and at_boundary:
            normalised.append(item)
        else:
            item["why"] = (
                "a documented deviation away from a message boundary"
                if (o, t) in allowed
                else "not one of the family's documented deviations"
            )
            differences.append(item)
    return {
        "session_tokens": len(ours),
        "template_tokens": len(expected),
        "equal": not differences,
        "normalised": normalised,
        "differences": differences,
    }


def history_messages(turns: Sequence[dict], probe: str) -> list:
    """The conversation a session's ``turns`` held, for the template: a system message (the persona head is
    compared by its own goldens, so its text does not matter here), each turn's ask and its content alone (the
    turns kept as decoded are spliced in from the seat: expected_pieces), then the ``probe`` ask.
    """
    msgs = [{"role": "system", "content": SYSTEM}]
    for t in turns:
        msgs.append({"role": "user", "content": t["ask"]})
        msgs.append({"role": "assistant", "content": t.get("content") or ""})
    msgs.append({"role": "user", "content": probe})
    return msgs


def expected_pieces(
    text: str,
    turns: Sequence[dict],
    *,
    user_open: str,
    frame: str,
    part: str,
) -> list:
    """The expected side of the stream arm as pieces: ("text", s) for template text (tokenized by llama.cpp) and
    ("seat", (a, b)) for a span of the seat's own tokens. ``text`` is the template's rendering of the conversation
    with content-only answers; it is cut at the first user turn (its opening frame ``user_open`` and the first
    ask). Each turn the session kept as decoded (turn["kept"]: every turn of a keep family, a drop family's turn
    with no reasoning) has its answer as the template writes it without reasoning (``frame``: the assistant header
    and the empty form, then the content, then ``part``: the closer's part the model writes before its stop,
    inkling's <|end_message|>) replaced by the seat's own span for that turn: our generation prompt and the
    model's tokens (turn["span"], positions from the end of the head). Raises ValueError when the text does not
    hold a turn where it should."""
    first = turns[0]["ask"] if turns else None
    start = text.index(user_open + first) if first is not None else 0
    text = text[start:]
    pieces, cur = [], 0
    for t in turns:
        if not t["kept"]:
            continue
        at = text.index(t["ask"], cur) + len(t["ask"])
        written = frame + (t.get("content") or "") + part
        h = text.index(written, at)
        pieces.append(("text", text[cur:h]))
        pieces.append(("seat", tuple(t["span"])))
        cur = h + len(written)
    pieces.append(("text", text[cur:]))
    return pieces


# ── the state arm: logits against logits ──────────────────────────────────────

#: How far past the box's own noise a subject may go (HYBRID.md section 3: a single-step spike over 1.5x the
#: envelope, run out to 64 steps, stayed flat: numeric noise, not damage).
ENVELOPE_SLACK = 1.5
#: Positions compared: the design's 64.
STATE_TOKENS = 64
#: The fewest positions a comparison may rest on (a gate on nothing passes vacuously).
MIN_POSITIONS = 16
#: The tokens a position is judged on: the reference's TOP_K most likely. The maximum |dlogit| over the whole
#: vocabulary is set by the tail (tokens at logits far below the top, where a half-precision kernel's absolute error
#: is largest): on the cards it read 1.5 to 8.8 between two cold prefills that differ only in chunking, with a mean KL
#: of 1e-5. It is reported, never judged.
TOP_K = 20


def logit_stats(ref: Sequence, got: Sequence, eps: float) -> dict:
    """Position by position, ``got`` against ``ref`` (each a list of 1-D float arrays, one per teacher-forced
    position). Judged on: ``topk_max_abs`` (max |dlogit| over ref's TOP_K tokens), ``max_kl`` / ``mean_kl``
    (KL(ref || got) per position), argmax agreement where ref's top-two margin is at least ``eps`` (flips at smaller
    margins are listed with their margins, not counted), and ``bit_identical``. ``max_abs`` (the whole vocabulary's
    max |dlogit|, set by the tail) is information."""
    import numpy as np

    n = min(len(ref), len(got))
    max_abs, topk_max, kls, compared, agree, flips, near = 0.0, 0.0, [], 0, 0, [], []
    identical = n > 0 and len(ref) == len(got)
    for k in range(n):
        r = np.asarray(ref[k], dtype=np.float64)
        g = np.asarray(got[k], dtype=np.float64)
        d = np.abs(r - g)
        identical = identical and bool(
            np.array_equal(np.asarray(ref[k]), np.asarray(got[k]))
        )
        max_abs = max(max_abs, float(np.max(d)))
        top = (
            np.argpartition(r, -TOP_K)[-TOP_K:] if r.size > TOP_K else np.arange(r.size)
        )
        topk_max = max(topk_max, float(np.max(d[top])))
        top2 = np.partition(r, -2)[-2:]
        margin = float(top2[1] - top2[0])
        same = int(np.argmax(r)) == int(np.argmax(g))
        if margin >= eps:
            compared += 1
            agree += int(same)
            if not same:
                flips.append({"position": k, "margin": round(margin, 4)})
        elif not same:
            near.append({"position": k, "margin": round(margin, 4)})
        pr = np.exp(r - r.max())
        pr /= pr.sum()
        pg = np.exp(g - g.max())
        pg /= pg.sum()
        kls.append(float(np.sum(pr * (np.log(pr + 1e-30) - np.log(pg + 1e-30)))))
    return {
        "positions": n,
        "bit_identical": identical,
        "topk_max_abs": topk_max,
        "max_kl": max(kls) if kls else None,
        "mean_kl": float(np.mean(kls)) if kls else None,
        "compared": compared,
        "agree": agree,
        "flips": flips,
        "near_tie_flips": near,
        "max_abs": max_abs,
    }


def _short_of(*stats: dict) -> Optional[str]:
    n = min(s["positions"] for s in stats)
    return (
        f"fewer than {MIN_POSITIONS} positions to compare ({n})"
        if n < MIN_POSITIONS
        else None
    )


def _figures(s: dict) -> str:
    return (
        f"top-{TOP_K} max |dlogit| {s['topk_max_abs']:.3g}, max KL {s['max_kl']:.3g}, argmax "
        f"{s['agree']}/{s['compared']}; the whole vocabulary's max |dlogit| {s['max_abs']:.3g} (information)"
    )


def _flip_positions(*pairs: dict) -> frozenset:
    """The positions where any of ``pairs`` (logit_stats) moved the argmax at a clear margin."""
    return frozenset(f["position"] for p in pairs for f in p["flips"])


def _within(
    got: dict, noise: dict, slack: float, eps: float, shared: frozenset = frozenset()
) -> Optional[str]:
    """Why ``got`` is outside ``noise`` on the judged statistics, or None: argmax held at every clear margin where
    the control pairs held it (``shared``: the positions where a control pair moved it too; every pair is read
    against the same reference, so a clear margin is the same position in each), the top-k max |dlogit| within
    ``slack`` times the noise's, and the max KL within ``slack`` squared times the noise's (KL grows with the square
    of a logit difference, so the same slack on the logits is its square on the KL).
    """
    own = [f for f in got["flips"] if f["position"] not in shared]
    if own:
        return (
            f"the argmax moved at {len(own)} position(s) with a margin of at least {eps} where the control "
            f"pairs held it (first: {own[0]})"
        )
    if got["topk_max_abs"] > slack * noise["topk_max_abs"]:
        return (
            f"top-{TOP_K} max |dlogit| {got['topk_max_abs']:.3g} is past {slack} x "
            f"{noise['topk_max_abs']:.3g}"
        )
    if got["max_kl"] > slack**2 * noise["max_kl"]:
        return f"max KL {got['max_kl']:.3g} is past {slack}^2 x {noise['max_kl']:.3g}"
    return None


def judge_identity(test: Sequence, control: Sequence, control2: Sequence) -> dict:
    """G2(a): the capture-and-restore run ``test`` against the run without it (``control``), with ``control2``
    (the control again) as the determinism control. Bit identity is required, and observable only when the two
    controls agree bit for bit."""
    det = logit_stats(control, control2, eps=0.0)
    got = logit_stats(control, test, eps=0.0)
    result = {"determinism": det, "test": got}
    short = _short_of(det, got)
    if short:
        return {**result, "status": FAILED, "why": short}
    if not det["bit_identical"]:
        return {**result, "status": FAILED, "why": "bit identity cannot be observed here: two runs without the "
                f"checkpoint differ ({_figures(det)})"}  # fmt: skip
    if not got["bit_identical"]:
        return {**result, "status": FAILED, "why": f"the restore is not exact ({_figures(got)}) against a run "
                "without it that this box reproduces bit for bit"}  # fmt: skip
    return {**result, "status": PASSED,
            "why": f"{got['positions']} greedy logits bit-identical to the run without the checkpoint"}  # fmt: skip


def judge_exact(
    subject: Sequence,
    replica: Sequence,
    replica2: Sequence,
    *,
    eps: float,
    slack: float = ENVELOPE_SLACK,
) -> dict:
    """G2(b1), the comparison that decides: the session after its put-back turns (``subject``) against a cold seat
    that decoded the same tokens in the same shapes and was never put back (``replica``: replica_ops), with the
    replica repeated (``replica2``) as the determinism control. On a box whose two replicas agree bit for bit the
    subject must too: any state the put-back got wrong (a restored cell, a recurrent state, a token behind the
    seat's ids) shows. On a box that does not reproduce itself, the subject must stay within ``slack`` times the
    replicas' own difference on the judged statistics, argmax held."""
    det = logit_stats(replica, replica2, eps=eps)
    got = logit_stats(replica, subject, eps=eps)
    result = {"determinism": det, "subject": got}
    short = _short_of(det, got)
    if short:
        return {**result, "status": FAILED, "why": short}
    if det["bit_identical"]:
        if got["bit_identical"]:
            return {**result, "status": PASSED, "why": f"{got['positions']} teacher-forced positions bit-identical "
                    "to a cold seat that decoded the same tokens in the same shapes (two such seats agree bit for "
                    "bit)"}  # fmt: skip
        return {**result, "status": FAILED, "why": "the session's state is not a cold prefill of its own tokens: "
                f"{_figures(got)}, where two cold seats agree bit for bit"}  # fmt: skip
    why = _within(got, det, slack, eps, _flip_positions(det))
    if why:
        return {**result, "status": FAILED, "why": f"{why} (the cold seats' own difference; this box does not "
                "reproduce itself bit for bit)"}  # fmt: skip
    return {
        **result,
        "status": PASSED,
        "why": f"within {slack} x the cold seats' own difference ({_figures(got)})",
    }


def judge_envelope(
    subject: Sequence,
    ref: Sequence,
    control: Sequence,
    chunked: Sequence,
    *,
    eps: float,
    slack: float = ENVELOPE_SLACK,
) -> dict:
    """G2(b2), the design's comparison, secondary: the subject against ``ref`` (a cold prefill of its history in one
    stream, what a replay snapshot's first turn does: one_stream_ops), judged against the envelope of two control
    pairs that do not involve the session: ``ref`` against ``control`` (ref repeated: determinism) and ``ref`` against
    ``chunked`` (the replica: the same tokens in the session's shapes, so the pair differs in chunking, and on a
    config that grafts heads in the head each turn was decoded under). The envelope is the larger of the two on each
    judged statistic; the subject may reach ``slack`` times it, argmax held where both pairs held it. A subject exact
    by (b1) lands ON the chunking pair's figures, which is why (b1), not this, decides: this check sees only an error
    larger than what the shapes alone move."""
    run = logit_stats(ref, control, eps=eps)
    chunk = logit_stats(ref, chunked, eps=eps)
    got = logit_stats(ref, subject, eps=eps)
    envelope = {k: max(run[k], chunk[k]) for k in ("topk_max_abs", "max_kl")}
    shared = _flip_positions(run, chunk)
    result = {
        "determinism": run,
        "chunking": chunk,
        "subject": got,
        "envelope": envelope,
        "shared_flips": sorted(shared),
        "eps": eps,
    }
    short = _short_of(run, chunk, got)
    if short:
        return {**result, "status": FAILED, "why": short}
    why = _within(got, envelope, slack, eps, shared)
    if why:
        return {**result, "status": FAILED, "why": f"{why}, against one cold stream of the history (the envelope: "
                f"that stream against its repeat, {_figures(run)}; and against the replica, {_figures(chunk)})"}  # fmt: skip
    return {**result, "status": PASSED, "why": f"within {slack} x the envelope of the cold pairs (top-{TOP_K} "
            f"{envelope['topk_max_abs']:.3g}, KL {envelope['max_kl']:.3g}"
            + (f"; the argmax moved where a control pair's moved too, at {len(shared)} position(s)" if shared else "")
            + f"): {_figures(got)}"}  # fmt: skip


def replica_ops(
    turns: Sequence[dict],
    prompts: Sequence[Sequence[int]],
    history: Sequence[int],
    head: int,
    *,
    restricted: bool,
    probe_checkpoint: Optional[int],
    probe_start: int,
    head_swap: bool = False,
    probe_effort: Optional[int] = None,
    start_head: Optional[str] = None,
) -> list:
    """How the subject's history was decoded, as operations a cold seat repeats: ("feed", start, tokens) one stream
    that prefills tokens (and samples one, never fed), ("cut", pos, None) a tail cut back to pos (the full profile
    only), ("probe", start, tokens) the fourth turn's prompt, teacher-forced. Positions count from the end of the
    head. Per turn (``turns[i]``: its gen_start, seat_after, checkpoint_pos and kv_base, absolute; ``prompts[i]``:
    the seat's ids at the turn's first sample): its prompt from where its stream started, split at its checkpoint
    on the restricted profile (the prefill stopped there for the copy); then the generated tokens it kept, one per
    stream as they were decoded, or a cut back to where the session put the seat (a restore on the restricted
    profile is the turn ending at its checkpoint: nothing past it is fed). On a config that grafts heads in a
    resident session (``head_swap``), each turn starts with the session's own head operation, ("install", pos,
    effort) at turn 0 and ("splice", pos, effort) after, the probe's with ``probe_effort``. A session on the restricted
    profile whose head a swap installed at turn 0 and never moved (``start_head``, its line: SESSION_HEAD) runs on
    that head from the start, so the cold seat takes it first, ("head", 0, line). What is never repeated
    is the put-back itself, the operation under test. Raises ValueError when a turn did not append to what the turn
    before left (a scrub and a replay) or its ids do not match the final history."""
    ops: list = [("head", 0, start_head)] if start_head is not None else []
    s = 0
    for i, (t, P) in enumerate(zip(turns, prompts)):
        start = int(t["kv_base"]) - head
        g, e = int(t["gen_start"]) - head, int(t["seat_after"]) - head
        b = t.get("checkpoint_pos")
        b = int(b) - head if b is not None else None
        if start != s:
            raise ValueError(
                f"turn {i + 1} started at {start}, not where turn {i} left the seat ({s}): it replayed"
            )
        rel = list(P[head:])
        keep_to = min(e, g)
        if rel[s:keep_to] != list(history[s:keep_to]):
            raise ValueError(
                f"turn {i + 1}'s ids are not the final history's in [{s}, {keep_to})"
            )
        split = restricted and b is not None and s < b < g
        if head_swap:
            ops.append(("install" if i == 0 else "splice", s, t["effort"]))
        if split:
            ops.append(("feed", s, rel[s:b]))
            if e > b:
                ops.append(("feed", b, rel[b:g]))
        else:
            ops.append(("feed", s, rel[s:g]))
        if e > g:
            ops += [("feed", x, list(history[x : x + 1])) for x in range(g, e)]
        elif e < g and not (split and e == b):
            if restricted:
                raise ValueError(
                    f"turn {i + 1} ends at {e} inside its prompt without its checkpoint there ({b})"
                )
            ops.append(("cut", e, None))
        s = e
    if probe_start - head != s:
        raise ValueError(
            f"the fourth turn started at {probe_start - head}, not at {s}: it replayed"
        )
    end = len(history)
    if head_swap:
        ops.append(("splice", s, probe_effort))
    b = probe_checkpoint - head if probe_checkpoint is not None else None
    if restricted and b is not None and s < b < end:
        ops.append(("feed", s, list(history[s:b])))
        s = b
    ops.append(("probe", s, list(history[s:end])))
    return [op for op in ops if op[0] != "feed" or op[2]]


#: The operations that change a cold seat's head and hold no tokens of the history (replica_ops, one_stream_ops).
HEAD_OPS = ("install", "splice", "head")


def one_stream_ops(
    history: Sequence[int],
    *,
    head_swap: bool = False,
    probe_effort: Optional[int] = None,
    start_head: Optional[str] = None,
) -> list:
    """(b2)'s reference: the history in one stream on a cold seat, teacher-forced over the probe, what a replay's
    first turn does (session_manager: the seat cut to its head, the turn's head grafted, the whole history
    prefilled). On a config that grafts heads (``head_swap``) the probe's head goes on first: without it the stream
    runs on the persona head (the default effort's), a different prompt from the session's whenever the probe's
    effort resolves to another line (gpt-oss-120b-a5, 2026-12-15: "Reasoning: high" against "low", the argmax moved
    at 14 of 58 clear positions). A restricted session that ran on one level's head (``start_head``) has the stream
    run on that head too."""
    if start_head is not None:
        ops: list = [("head", 0, start_head)]
    else:
        ops = [("install", 0, probe_effort)] if head_swap else []
    return ops + [("probe", 0, list(history))]


def describe_ops(ops: Sequence) -> list:
    """``ops`` for the record: (kind, position, how many tokens), and a head operation's effort (or the line a
    "head" op installs) in place of the count."""
    return [
        (kind, start, payload if kind in HEAD_OPS else len(payload or []))
        for kind, start, payload in ops
    ]


def ops_tokens(ops: Sequence) -> list:
    """What a cold seat holds past its head after ``ops``, the probe's prompt included: feeds and the probe append,
    a cut truncates. Raises ValueError when an operation starts anywhere but where the seat ends.
    """
    held: list = []
    for kind, start, payload in ops:
        if kind in HEAD_OPS:
            continue
        if kind == "cut":
            if start > len(held):
                raise ValueError(f"a cut to {start} past the seat's end {len(held)}")
            del held[start:]
            continue
        if start != len(held):
            raise ValueError(f"a {kind} at {start} where the seat ends at {len(held)}")
        held += list(payload)
    return held


#: The seeded wrong states of --self-test, put into the history a cold seat decodes where turn 2's stream began
#: (turn 1's put-back point): "token", one token changed (for a family that drops, the second token of turn 1's
#: replayed answer); "kept", turn 1's reasoning left in (for a family that drops, a reasoning block right after
#: the assistant header, where the template writes the answer). A session whose state differed from its tokens
#: like either is what (b1) exists to catch: a state arm that passes either is not measuring.
SEEDS = ("token", "kept")
SEED_REASONING = "Let me think about this first."


def seed_ops(ops: Sequence, at: int, kind: str, *, token: Optional[int] = None,span: Sequence[int] = ()) -> list:  # fmt: skip
    """``ops`` with one wrong state seeded into the first op that starts at ``at`` (turn 1's put-back point, where
    turn 2's stream began with turn 1's answer): "token" replaces its second token (its first when it has one) with
    ``token``; "kept" puts ``span`` in front of it. Later positions move by what was inserted. Raises ValueError
    when no op starts there or the seed changes nothing."""
    out: list = []
    shift, done = 0, False
    for kind_, start, payload in ops:
        if not done and kind_ in ("feed", "probe") and start == at and payload:
            if kind == "token":
                k = min(1, len(payload) - 1)
                if token is None or payload[k] == token:
                    raise ValueError(f"seed token {token} is the token it replaces")
                payload = [*payload[:k], int(token), *payload[k + 1 :]]
            elif kind == "kept":
                if not span:
                    raise ValueError("an empty reasoning span seeds nothing")
                payload = [*span, *payload]
                shift = len(span)
            else:
                raise ValueError(f"unknown seed {kind!r}: one of {SEEDS}")
            done = True
            out.append((kind_, start, payload))
            continue
        out.append((kind_, start + shift if done else start, payload))
    if not done:
        raise ValueError(f"no operation starts at {at}: the seed has nowhere to go")
    return out


def judge_self_test(clean: dict, seeded: dict) -> dict:
    """--self-test: the clean comparison (b1) must pass and every seeded wrong state must fail it. A clean run that
    (b) does not judge (NOT RUN: SESSION_HEAD) leaves the self-test NOT RUN with its reason.
    """
    if clean["status"] == NOT_RUN:
        return {
            "status": NOT_RUN,
            "why": f"the clean run is not judged, so no seed was run: {clean['why']}",
        }
    if clean["status"] != PASSED:
        return {
            "status": FAILED,
            "why": f"the clean run did not pass, so the seeds prove nothing: {clean['why']}",
        }
    missed = [k for k, v in seeded.items() if v["status"] != FAILED]
    if missed:
        return {"status": FAILED, "why": f"the arm PASSED a seeded wrong state ({', '.join(missed)}): it is not "
                f"measuring ({'; '.join(f'{k}: ' + seeded[k]['why'] for k in missed)})"}  # fmt: skip
    return {"status": PASSED, "why": "self-test: the session passes (" + clean["why"] + "), and each seeded wrong "
            "state fails (" + "; ".join(f"{k}: {v['why']}" for k, v in seeded.items()) + ")"}  # fmt: skip


# ── the cost arm: a scripted session through a server ─────────────────────────

#: The scripted thinking session (~/tmp/editing_pass/gpu/u/session_cost.py, 2026-12-14): 24 reasoning tasks, three
#: facts planted on the way, recalled by the last.
COST_TASKS = (
    "Remember this for later: the depot's code name is BRASS-41. Now work this out carefully. A depot has three trucks. Truck A carries 40 crates per trip and takes 50 minutes per round trip; truck B carries 55 crates and takes 70 minutes; truck C carries 25 crates and takes 30 minutes. All start at 08:00 and run round trips without pause. How many crates have been delivered in total by 12:00, counting only completed trips? Give the number and one line of working.",
    "Trace this by hand and give the final value of acc:\n\nacc = 0\nfor i in range(1, 9):\n    for j in range(i, 9, 3):\n        if (i * j) % 4 == 0:\n            acc += i + j\n        else:\n            acc -= 1\nprint(acc)\n\nAnswer with the number and nothing else.",
    "Five clerks (Ana, Ben, Cy, Dee, Eli) each work exactly one weekday, Monday to Friday, all different. Ana works before Ben. Cy works the day right after Dee. Eli does not work Monday or Friday. Ben does not work Wednesday. Ana does not work Monday. Who works on which day? Give one valid assignment as five lines, and say whether it is the only one.",
    "A tank holds 900 litres. Pipe P fills it at 12 litres a minute. Pipe Q fills it at 8 litres a minute but only runs in the first 5 minutes of every 15-minute cycle. A drain removes 5 litres a minute whenever the tank holds more than 300 litres. Starting empty at minute 0 with everything switched on, in which minute does the tank first hold at least 900 litres? Give the minute and the level just before it.",
    "Remember this for later: expired holds are logged under the tag EXP-7. Now: what does this function return for f(27)?\n\ndef f(n):\n    steps = 0\n    while n != 1 and steps < 40:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        steps += 1\n    return n, steps\n\nGive the tuple only.",
    "A shop sells pens in packs of 6 for 4.20, packs of 10 for 6.50 and singles for 0.80. What is the cheapest way to buy exactly 47 pens, and what does it cost? Show the combination and the total.",
    "Three sensors report a temperature every minute. Sensor 1 drifts up by 0.03 a minute, sensor 2 is exact, sensor 3 reads 0.4 low but does not drift. All three agreed with the truth at minute 0 except sensor 3's offset. From which minute on is the median of the three readings more than 0.1 away from the truth, if ever? Explain in at most three lines.",
    "Trace this and give the printed list:\n\nxs = [5, 3, 8, 1, 9, 2, 7]\nout = []\nwhile xs:\n    m = min(xs)\n    k = xs.index(m)\n    out.append(m + k)\n    xs = xs[k + 1:] + xs[:k]\nprint(out)\n\nAnswer with the list only.",
    "A courier must visit depots at positions 0, 14, 5, 22 and 9 on a line, starting at 0 and ending at 22. Deliveries at 5 and 9 must both happen before 14. What is the shortest total distance, and in which order? One line each.",
    "Remember this for later: the daily report is mailed at 06:15. Now: a counter starts at 1. Each step it doubles, and then if the result is greater than 500 it is reduced by 497. What is the value after 20 steps? Give the number and the cycle length if it cycles.",
    "Seven tasks have durations 3, 5, 2, 7, 4, 6 and 1 hours. Task 4 (7 hours) must finish before task 6 (6 hours) starts, and tasks 1 and 2 cannot run at the same time. With two workers, what is the earliest finish time? Give the time and one schedule.",
    "What does this print?\n\ndef g(s):\n    stack = []\n    for ch in s:\n        if stack and stack[-1] == ch:\n            stack.pop()\n        elif stack and ch == 'x':\n            stack[-1] = stack[-1].upper()\n        else:\n            stack.append(ch)\n    return ''.join(stack)\n\nprint(g('abxbacxccadxdaab'))\n\nAnswer with the string only.",
    "A warehouse has 12 bays in a row. Pallets of kind R may not sit next to each other; kind S must sit in an even-numbered bay; there are 4 R and 3 S and the rest are empty. How many distinct arrangements are there? Give the number and the counting argument in at most four lines.",
    "Two clocks are set right at noon. One gains 90 seconds an hour, the other loses 150 seconds an hour. After how many hours do they first show the same time again on a 12-hour dial, and what time do they show then? Two lines.",
    "Trace this and give the returned value:\n\ndef h(n, memo={}):\n    if n < 3:\n        return n + 1\n    if n not in memo:\n        memo[n] = h(n - 1) + h(n - 3) - (n % 2)\n    return memo[n]\n\nprint(h(15))\n\nAnswer with the number only.",
    "A batch job processes 1,000 records. Each record takes 30 ms, but every 64th record triggers a flush of 400 ms, and the 500th record fails once and is retried after a 2 second wait. How long does the batch take in seconds, to one decimal place? Give the number and the three terms you added.",
    "Six people sit at a round table. Flo sits opposite Gus. Hal sits next to Flo but not next to Ida. Jo sits two seats to the left of Gus. Kit is not next to Jo. Give one seating in clockwise order starting from Flo, and say how many seatings satisfy the rules.",
    "Write a Python function that returns the length of the longest run of equal adjacent values in a list, in at most 12 lines, and state its result for [3, 3, 1, 1, 1, 2, 2, 2, 2, 1].",
    "A reservoir loses 2 percent of its volume to evaporation each day and gains a fixed 150 units from a stream each day (evaporation first, then the gain). It starts at 4,000 units. What volume does it approach in the long run, and on which day does it first rise above 6,000? Two lines.",
    "Trace this and give the final dictionary:\n\nd = {}\nfor w in 'the cat sat on the mat with the hat'.split():\n    k = w[-2:]\n    d[k] = d.get(k, 0) * 2 + len(w)\nprint(d)\n\nAnswer with the dictionary only.",
    "Four machines make the same part. Machine 1 makes 30 an hour with 2 percent defects, machine 2 makes 45 an hour with 4 percent, machine 3 makes 25 an hour with 1 percent, machine 4 makes 50 an hour with 6 percent. A part is picked at random from one hour's output and is defective. Which machine most likely made it, and with what probability? Two lines.",
    "A robot on a 6 by 6 grid starts at the bottom-left corner facing north. It repeats the program: forward 2, turn right, forward 3, turn right, forward 1, turn left. If a move would leave the grid it stops short at the edge. Where is it after the program has run 5 times, and which way does it face? One line.",
    "Find the smallest positive integer that leaves remainder 3 when divided by 7, remainder 4 when divided by 9 and remainder 1 when divided by 5. Give the number and a one-line check.",
    "Now recall, without guessing: what is the depot's code name, under which tag are expired holds logged, and when is the daily report mailed? One line.",
)
#: What the last task asks back.
COST_FACTS = ("BRASS-41", "EXP-7", "06:15")
#: CompletionResponse fields every server has (session_cost.py's), and the two the session-history build added.
COST_FIELDS = (
    "tokensGenerated",
    "generatedTokens",
    "reasoningTokens",
    "promptTokens",
    "cachedPrefixTokens",
    "freshPrefillTokens",
    "prefillMs",
    "decodeMs",
    "endReason",
    "truncated",
    "effortPoint",
    "temperature",
)
HISTORY_FIELDS = ("historyTokensDropped", "historyReplayTokens")
#: Health fields for the turn checkpoints and the session's put-back, read when a server's health query has
#: them.
CHECKPOINT_HEALTH = (
    "checkpointSpares",
    "checkpointCaptures",
    "checkpointRestores",
    "checkpointRestoreFailures",
    "checkpointDrops",
    "checkpointDraftCuts",
    "checkpointCopyCuts",
    "historyRollbackFailures",
    "historyRawCommits",
)
#: The turns "early" and "at depth" are averaged over.
EDGE = 5


def gql(
    url: str, query: str, variables: Optional[dict] = None, timeout: float = 1800
) -> dict:
    """One GraphQL request; the decoded reply."""
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def type_fields(url: str, name: str) -> set:
    """The fields the server's schema gives type ``name`` (introspection). Raises RuntimeError when the server
    answers none (introspection off: graphql.introspection_enabled), so a field it would have is never reported
    as one it lacks."""
    r = gql(
        url, "query($n:String!){__type(name:$n){fields{name}}}", {"n": name}, timeout=60
    )
    t = (r.get("data") or {}).get("__type")
    if r.get("errors") or not isinstance(t, dict):
        raise RuntimeError(
            f"the server at {url} answers no introspection of {name} ({r.get('errors')}): the cost arm reads "
            "which fields a server has that way; serve the config with graphql.introspection_enabled: true"
        )
    return {f["name"] for f in t.get("fields") or []}


def recall(text: str) -> dict:
    """Which of COST_FACTS the last answer names."""
    return {fact: fact in (text or "") for fact in COST_FACTS}


def _rate(tokens: float, ms: float) -> Optional[float]:
    return round(tokens / (ms / 1000), 1) if ms > 0 else None


def summarize(rows: Sequence[dict], **meta) -> dict:
    """A cost record's summary from its turns (session_cost.py's keys, plus the early speed, the history fields'
    totals and the recall). A field a server did not report sums as None, never 0."""
    ok = [r for r in rows if "error" not in r]
    gen = sum(r.get("generatedTokens", 0) for r in ok)
    ans = sum(max(0, r.get("answer_tokens", 0)) for r in ok)

    def total(key: str):
        vals = [r.get(key) for r in ok]
        return sum(vals) if vals and all(v is not None for v in vals) else None

    def rate(sel):
        return (
            _rate(
                sum(r["generatedTokens"] for r in sel), sum(r["decodeMs"] for r in sel)
            )
            if sel
            else None
        )

    last = ok[-1] if ok else None
    return {
        **meta,
        "turns_done": len(ok),
        "errors": len(rows) - len(ok),
        "generated_tokens": gen,
        "answer_tokens": ans,
        "not_answer_tokens": gen - ans,
        "fresh_prefill_tokens": sum(r.get("freshPrefillTokens", 0) for r in ok),
        "prefill_ms": round(sum(r.get("prefillMs", 0) for r in ok)),
        "decode_ms": round(sum(r.get("decodeMs", 0) for r in ok)),
        "decode_tok_s": rate(ok) or 0,
        "depth_last_turn": (
            last["cachedPrefixTokens"]
            + last["freshPrefillTokens"]
            + last["generatedTokens"]
            if last
            else 0
        ),
        "decode_tok_s_first5": rate(ok[:EDGE]) or 0,
        "decode_tok_s_last5": rate(ok[-EDGE:]) or 0,
        "truncated_turns": sum(1 for r in ok if r.get("truncated")),
        "history_tokens_dropped": total("historyTokensDropped"),
        "history_replay_tokens": total("historyReplayTokens"),
        # {} = the recall question was not asked (no turn carries its answer)
        "recall": (
            recall(last["recall_answer"]) if last and "recall_answer" in last else {}
        ),
    }


def run_cost(
    url: str,
    *,
    effort: Optional[int],
    turns: int,
    max_tokens: int,
    temperature: Optional[float],
    label: str,
    server_log: Optional[Path] = None,
) -> dict:
    """The scripted session against the server at ``url``: {"summary", "turns", "server"} (session_cost.py's
    record, with what the server reported about itself)."""
    have = type_fields(url, "CompletionResponse")
    extra = [f for f in HISTORY_FIELDS if f in have]
    fields = " ".join([*COST_FIELDS, *extra])
    s = gql(url, "mutation{startSession(config:{ttlSeconds:3600}){sessionId}}")
    sid = s["data"]["startSession"]["sessionId"]
    rows: list = []
    t_all = time.time()
    q = (
        "query($sid:String!,$p:String!,$m:Int!,$e:Int,$t:Float){sessionCompletion(request:{sessionId:$sid,"
        "prompt:$p,maxTokens:$m,temperature:$t,effort:$e}){text " + fields + "}}"
    )
    n = min(turns, len(COST_TASKS))
    try:
        for i, task in enumerate(COST_TASKS[:n]):
            t0 = time.time()
            r = gql(
                url,
                q,
                {"sid": sid, "p": task, "m": max_tokens, "e": effort, "t": temperature},
            )
            wall = time.time() - t0
            if r.get("errors"):
                rows.append(
                    {
                        "turn": i + 1,
                        "error": r["errors"][0].get("message", "")[:300],
                        "wall_s": round(wall, 2),
                    }
                )
                break
            c = r["data"]["sessionCompletion"]
            text = c.pop("text") or ""
            row = {
                "turn": i + 1,
                "wall_s": round(wall, 2),
                "answer_chars": len(text),
                "answer_tokens": count_tokens(url, text),
            }
            row.update(c)
            row["decode_tok_s"] = _rate(c["generatedTokens"], c["decodeMs"])
            row["depth"] = (
                c["cachedPrefixTokens"] + c["freshPrefillTokens"] + c["generatedTokens"]
            )
            if i + 1 == len(COST_TASKS):
                # the last task asks for the facts: a session cut short by --turns never asked (2026-12-18: a
                # 12-turn run read "recall: BRASS-41 False, EXP-7 False, 06:15 False" and passed)
                row["recall_answer"] = text[:400]
            rows.append(row)
    finally:
        try:
            gql(
                url,
                "mutation($s:String!){endSession(sessionId:$s)}",
                {"s": sid},
                timeout=60,
            )
        except Exception:  # noqa: BLE001 — the session's own TTL ends it
            pass
    summary = summarize(
        rows, label=label, effort=effort, wall_s=round(time.time() - t_all, 1)
    )
    server = {
        "history_fields": extra,
        "history_fields_missing": [f for f in HISTORY_FIELDS if f not in have],
        "health": server_health(url),
    }
    if server_log:
        # the key is there only when a log was read: None then means the log has no such line
        server["boot_line"] = boot_line(server_log)
    return {"summary": summary, "turns": rows, "server": server}


def count_tokens(url: str, text: str) -> int:
    """The answer's own tokens (what a history without reasoning holds for the turn); -1 when the server cannot
    say."""
    if not text:
        return 0
    r = gql(
        url,
        "query($t:[String!]!){tokenCount(texts:$t){counts}}",
        {"t": [text]},
        timeout=60,
    )
    try:
        return int(r["data"]["tokenCount"]["counts"][0])
    except (KeyError, IndexError, TypeError, ValueError):
        return -1


def server_health(url: str) -> dict:
    """The checkpoint counters from the server's health query, where it has them; {"missing": [...]} names the
    ones it does not."""
    have = type_fields(url, "HealthStatus")
    present = [f for f in CHECKPOINT_HEALTH if f in have]
    out: dict = {"missing": [f for f in CHECKPOINT_HEALTH if f not in have]}
    if present:
        r = gql(url, "{health{" + " ".join(present) + "}}", timeout=60)
        out.update((r.get("data") or {}).get("health") or {})
    return out


#: The backend's boot line for the spare band (inference/backends/llama_cpp_backend.py _log_turn_spares).
BOOT_LINE = re.compile(
    r"turn checkpoints: (?P<spares>\d+) spare sequence\(s\).*?(?:(?P<mib>[\d.]+) MiB for the band|one window of "
    r"(?P<cells>\d+) cells|(?P<streams>a whole copy of its seat in a stream of its own))"
)


def boot_line(log: Path) -> Optional[dict]:
    """The last spare-band boot line in the server's log, as figures (spares, MiB or window cells, or
    ``whole_copies`` on a cache that keeps a stream per sequence, whose spare is one more set of the architecture's
    caches and is not priced in the line) with the line itself; None when the log has none (no spares: a keep
    family, the full profile, or a server from before).
    """
    found = None
    try:
        with open(log, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = BOOT_LINE.search(line)
                if m:
                    found = (m, line.strip())
    except OSError as exc:
        return {"error": f"{log}: {exc}"}
    if found is None:
        return None
    m, line = found
    return {
        "spares": int(m["spares"]),
        "band_mib": float(m["mib"]) if m["mib"] else None,
        "window_cells": int(m["cells"]) if m["cells"] else None,
        "whole_copies": bool(m["streams"]),
        "line": line,
    }


def cost_of(record: dict) -> dict:
    """The cost record inside ``record``: a session_cost.py record, or a gate record's cost arm."""
    if "summary" in record and "turns" in record:
        return record
    cost = (record.get("arms") or {}).get("cost") or {}
    if "summary" in cost and "turns" in cost:
        return cost
    raise ValueError(
        "not a cost record: no summary and turns (a session_cost.py record or a gate record's cost)"
    )


def _pct(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "n/a"
    if a == 0:
        return "n/a" if b == 0 else "new"
    return f"{(b - a) / a * 100:+.0f} %"


def _n(v) -> str:
    if v is None:
        return "not reported"
    if isinstance(v, float):
        return f"{v:,.1f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def with_derived(record: dict) -> dict:
    """A cost record with every figure the comparison reads derived from its turns (a session_cost.py record has
    neither a turn's depth and speed nor the summary's early speed and recall): the turns are the source, the stored
    summary keeps its label, effort and wall time."""
    rows = []
    for r in record["turns"]:
        row = dict(r)
        if "error" not in row:
            row.setdefault(
                "depth",
                row["cachedPrefixTokens"]
                + row["freshPrefillTokens"]
                + row["generatedTokens"],
            )
            row.setdefault(
                "decode_tok_s", _rate(row["generatedTokens"], row["decodeMs"])
            )
        rows.append(row)
    kept = {k: record["summary"].get(k) for k in ("label", "effort", "wall_s")}
    return {**record, "turns": rows, "summary": summarize(rows, **kept)}


def compare_records(before: dict, after: dict) -> dict:
    """Two cost records, turn by turn and in total: {"lines": header lines, "turns": per-turn rows}."""
    b, a = with_derived(cost_of(before)), with_derived(cost_of(after))
    sb, sa = b["summary"], a["summary"]
    lb, la = sb.get("label") or "before", sa.get("label") or "after"

    def line(name, key, unit=""):
        x, y = sb.get(key), sa.get(key)
        return f"{name}: {_n(x)}{unit} -> {_n(y)}{unit} ({_pct(x, y)})"

    lines = [
        f"session-history cost: {lb} -> {la} ({sb.get('turns_done', 0)} -> {sa.get('turns_done', 0)} turns, "
        f"effort {sb.get('effort')} -> {sa.get('effort')})",
        line("depth at the last turn", "depth_last_turn", " tokens"),
        line("decode at depth (last 5 turns)", "decode_tok_s_last5", " tok/s"),
        line("decode early (first 5 turns)", "decode_tok_s_first5", " tok/s"),
        line("generated", "generated_tokens", " tokens"),
        line("answer tokens", "answer_tokens"),
        line("fresh prefill", "fresh_prefill_tokens", " tokens"),
        line("prefill", "prefill_ms", " ms"),
        line("decode", "decode_ms", " ms"),
        line("wall", "wall_s", " s"),
        f"history dropped: {_n(sb.get('history_tokens_dropped'))} -> {_n(sa.get('history_tokens_dropped'))} "
        f"tokens; replayed: {_n(sb.get('history_replay_tokens'))} -> {_n(sa.get('history_replay_tokens'))}",
        f"recall {', '.join(COST_FACTS)}: {sum((sb.get('recall') or {}).values())}/3 -> "
        f"{sum((sa.get('recall') or {}).values())}/3",
        f"truncated turns {sb.get('truncated_turns', 0)} -> {sa.get('truncated_turns', 0)}; errors "
        f"{sb.get('errors', 0)} -> {sa.get('errors', 0)}",
    ]
    if sb.get("turns_done") != sa.get("turns_done"):
        lines.append(
            f"NOTE: the two runs did not finish the same turns ({sb.get('turns_done')} against "
            f"{sa.get('turns_done')}): the totals compare different work"
        )
    rows = []
    by_b = {r["turn"]: r for r in b["turns"]}
    for r in a["turns"]:
        o = by_b.get(r["turn"], {})
        row = {"turn": r["turn"]}
        for key in (
            "generatedTokens",
            "answer_tokens",
            "freshPrefillTokens",
            "prefillMs",
            "decodeMs",
            "decode_tok_s",
            "depth",
            "historyTokensDropped",
            "historyReplayTokens",
            "error",
        ):
            if key in r or key in o:
                row[key] = [o.get(key), r.get(key)]
        rows.append(row)
    return {"lines": lines, "turns": rows}


def turn_table(cmp: dict) -> list:
    """The per-turn comparison as fixed-width lines (before -> after)."""
    cols = (
        "generatedTokens",
        "answer_tokens",
        "freshPrefillTokens",
        "depth",
        "decode_tok_s",
        "historyTokensDropped",
        "historyReplayTokens",
    )
    heads = ("generated", "answer", "fresh", "depth", "tok/s", "dropped", "replay")
    out = ["turn " + " ".join(f"{h:>15}" for h in heads)]
    for row in cmp["turns"]:
        cells = []
        for c in cols:
            x, y = row.get(c, [None, None])
            cells.append(f"{_short(x)} > {_short(y)}".rjust(15))
        out.append(
            f"{row['turn']:>4} "
            + " ".join(cells)
            + (
                f"  error: {row['error'][1]}"
                if row.get("error") and row["error"][1]
                else ""
            )
        )
    return out


def _short(v) -> str:
    if v is None:
        return "-"
    return f"{v:.0f}" if isinstance(v, float) else str(v)


def judge_cost(record: dict) -> dict:
    """The cost arm's verdict: FAILED when the session errored or recalled none of the facts; the figures are
    the result otherwise."""
    s = record["summary"]
    server = record.get("server") or {}
    lines = [
        f"{s['turns_done']} turns, effort {s.get('effort')}: generated {_n(s['generated_tokens'])} "
        f"({_n(s['answer_tokens'])} answer), fresh prefill {_n(s['fresh_prefill_tokens'])}, depth at the last "
        f"turn {_n(s['depth_last_turn'])}, decode {s['decode_tok_s_first5']} -> {s['decode_tok_s_last5']} tok/s "
        f"(first / last {EDGE} turns)",
        f"history dropped {_n(s['history_tokens_dropped'])}, replayed {_n(s['history_replay_tokens'])}",
        (
            f"recall: {', '.join(f'{k} {v}' for k, v in s['recall'].items())}"
            if s["recall"]
            else f"recall: not asked ({s['turns_done']} of {len(COST_TASKS)} turns; the last turn asks for the facts)"
        ),
    ]
    if server.get("history_fields_missing"):
        lines.append(
            f"NOTE: this server's CompletionResponse has no {', '.join(server['history_fields_missing'])} (a server "
            "from before the session-history build): the history figures are not reported"
        )
    health = server.get("health") or {}
    if health.get("missing"):
        lines.append(
            f"NOTE: this server's health query has no {', '.join(health['missing'])}"
        )
    counters = {k: v for k, v in health.items() if k != "missing"}
    if counters:
        lines.append(f"checkpoint counters: {counters}")
    boot = server.get("boot_line")
    if boot and "error" not in boot:
        lines.append(
            f"spares: {boot['spares']}, "
            + (
                f"{boot['band_mib']} MiB for the band"
                if boot["band_mib"] is not None
                else (
                    "each a whole copy of its seat in a stream of its own (not priced in the line)"
                    if boot.get("whole_copies")
                    else f"one window of {boot['window_cells']} cells each"
                )
            )
            + " (the server's boot line)"
        )
    elif boot is None and "boot_line" in server:
        lines.append(
            "no spare-band boot line in the server's log (no spares, or a server from before)"
        )
    elif "boot_line" not in server and server:
        lines.append(
            "the spares' boot line was not read (no --server-log: the server's log was not given)"
        )
    if s["errors"]:
        return {
            "status": FAILED,
            "why": f"the session stopped at turn {s['turns_done'] + 1}: "
            f"{record['turns'][-1].get('error', '')[:200]}",
            "lines": lines,
        }
    if s["turns_done"] == len(COST_TASKS) and not any(s["recall"].values()):
        return {
            "status": FAILED,
            "why": "the last turn recalls none of the three facts",
            "lines": lines,
        }
    return {"status": PASSED, "why": lines[0], "lines": lines}


# ── the unreasoned arm: may this config keep its unreasoned turns as decoded? ─────────

#: The values the arm measures, in the order each run takes them.
UNREASONED_SIDES = ("template", "as_decoded")
#: The arm's base seed (--seed): run i of each value samples with base + i, so the two values' runs pair.
UNREASONED_SEED = 20261215
#: The criterion for "as_decoded SUPPORTED" (proposed with the arm, 2026-12-15): with the empty reasoning form left
#: in history, gemma-4-12b on the 3060 ended sessions early and wrote 2 to 5 times the tokens the put-back sessions
#: wrote (core/session_manager.py, THE TEMPLATE'S HISTORY); a model that tolerates the form does neither.
UNREASONED_RATIO = 1.5
UNREASONED_CRITERION = (
    "as_decoded is SUPPORTED when its sessions end early no more often than the template side's and its median "
    f"tokens generated per session are at most {UNREASONED_RATIO} x the template side's"
)


async def scripted_run(
    mgr: Any, *, effort: int, tasks: Sequence[str], max_tokens: int, temperature: float
) -> dict:
    """One scripted session through ``mgr`` (a SessionManager, in this process): ``tasks`` in order at ``effort``.
    Per turn: tokens generated, whether the session's FSM found reasoning (SessionState.last_extraction), the
    cached and fresh prefill, the prefill's ms, and the history figures (history_replay_tokens: the answer tokens the
    next turn re-reads), and a digest of the token ids it generated (the seat's _last_completion_tokens). The
    session ends at the first turn that raises, recorded with what it raised.
    """
    info = await mgr.start_session(ttl_seconds=3600)
    sid = info.session_id
    sess = mgr._sessions[sid]
    rows: list = []
    ended = None
    last = ""

    def generated_ids() -> str:
        ids = getattr(sess.instance, "_last_completion_tokens", None) or []
        return _digest(",".join(str(int(t)) for t in ids))

    try:
        for i, task in enumerate(tasks):
            try:
                text, n, cache = await mgr.session_turn_complete(
                    sid,
                    task,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    effort=effort,
                )
            # the session's ending is what this arm measures: recorded, never raised
            except Exception as exc:  # noqa: BLE001
                ended = {
                    "turn": i + 1,
                    "why": f"{type(exc).__name__}: {exc}"[:300],
                    "digest": generated_ids(),
                }
                break
            read = sess.last_extraction
            rows.append(
                {
                    "turn": i + 1,
                    "generated": int(cache.get("generated_tokens") or n),
                    "reasoned": None if read is None else bool(read.reasoning),
                    "cached_prefix": int(cache.get("cached_prefix_tokens") or 0),
                    "fresh_prefill": int(cache.get("fresh_prefill_tokens") or 0),
                    "prefill_ms": float(cache.get("prefill_ms") or 0.0),
                    "replay": int(cache.get("history_replay_tokens") or 0),
                    "dropped": int(cache.get("history_tokens_dropped") or 0),
                    "end_reason": cache.get("end_reason"),
                    "digest": generated_ids(),
                }
            )
            last = text
    finally:
        await mgr.end_session(sid)
    return summarize_run(rows, ended, len(tasks), last)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def summarize_run(
    rows: Sequence[dict], ended: Optional[dict], tasks: int, last: str
) -> dict:
    """A scripted_run's figures: whether it finished every task, how it ended, tokens generated, the depth at the last
    turn, the turns with and without reasoning, and the answer tokens re-read: each turn's replay, prefilled by the
    turn after it, with the seconds it took there (its share of that turn's fresh prefill times that prefill's
    span: the engine times a prefill, not the part of it that was a re-read)."""
    reread, reread_s = 0, 0.0
    for prev, row in zip(rows, rows[1:]):
        if prev["replay"]:
            reread += prev["replay"]
            if row["fresh_prefill"]:
                share = min(1.0, prev["replay"] / row["fresh_prefill"])
                reread_s += share * row["prefill_ms"] / 1000
    final = rows[-1] if rows else None
    tail = [ended["turn"], ended.get("digest", "")] if ended else []
    return {
        "finished": ended is None and len(rows) == tasks,
        # the whole session's generated tokens: two sessions with one digest wrote the same tokens throughout
        "digest": _digest(repr([r.get("digest", "") for r in rows] + tail)),
        "turns": len(rows),
        "ended": ended,
        "generated": sum(r["generated"] for r in rows),
        "depth_last_turn": (
            final["cached_prefix"] + final["fresh_prefill"] + final["generated"]
            if final
            else 0
        ),
        "turns_with_reasoning": sum(1 for r in rows if r["reasoned"]),
        "turns_without_reasoning": sum(1 for r in rows if r["reasoned"] is False),
        "reread_tokens": reread,
        "reread_s": round(reread_s, 1),
        "recall": recall(last) if ended is None else {},
        "rows": list(rows),
    }


def judge_unreasoned(sides: dict, *, effort: int, tasks: int) -> dict:
    """The unreasoned arm's verdict over ``sides`` (each value's runs, summarize_run's): per side the figures in
    lines, then UNREASONED_CRITERION and one verdict line. PASSED is "as_decoded SUPPORTED by this measurement",
    FAILED "NOT SUPPORTED"."""
    lines = []
    for side in UNREASONED_SIDES:
        runs = sides[side]
        early = [r for r in runs if not r["finished"]]
        how = "; ".join(
            (
                f"at turn {r['ended']['turn']}: {r['ended']['why']}"
                if r["ended"]
                else f"after {r['turns']} turns"
            )
            for r in early
        )
        gen = [r["generated"] for r in runs]
        depth = [r["depth_last_turn"] for r in runs]
        lines += [
            f"{side}: {len(runs) - len(early)} of {len(runs)} sessions finished all {tasks} turns at effort "
            f"{effort}; ended early: {how or 'none'}",
            f"{side}: tokens generated median {statistics.median(gen):,.0f} ({', '.join(f'{g:,}' for g in gen)}); "
            f"depth at the last turn median {statistics.median(depth):,.0f}; answer tokens re-read "
            f"{sum(r['reread_tokens'] for r in runs):,} in {sum(r['reread_s'] for r in runs):,.1f} s; turns "
            f"without reasoning {sum(r['turns_without_reasoning'] for r in runs)} of "
            f"{sum(r['turns'] for r in runs)}",
        ]
    early = {s: sum(1 for r in sides[s] if not r["finished"]) for s in UNREASONED_SIDES}
    median = {
        s: statistics.median(r["generated"] for r in sides[s]) for s in UNREASONED_SIDES
    }
    ratio = (
        median["as_decoded"] / median["template"]
        if median["template"]
        else float("inf")
    )
    supported = early["as_decoded"] <= early["template"] and ratio <= UNREASONED_RATIO
    verdict = (
        f"as_decoded {'SUPPORTED' if supported else 'NOT SUPPORTED'} by this measurement: sessions ended early "
        f"{early['as_decoded']} against {early['template']}, median tokens generated "
        f"{median['as_decoded']:,.0f} against {median['template']:,.0f} ({ratio:.2f} x)"
    )
    lines += [f"criterion: {UNREASONED_CRITERION}", verdict]
    return {
        "status": PASSED if supported else FAILED,
        "why": verdict,
        "lines": lines,
        "criterion": UNREASONED_CRITERION,
        "effort": effort,
        "sides": sides,
    }


def first_difference(a: dict, b: dict) -> Optional[int]:
    """The first turn at which two scripted runs generated different tokens (their turns' digests, then where one
    ended and the other went on), or None when they wrote the same tokens throughout."""
    if a["digest"] == b["digest"]:
        return None
    for k, (x, y) in enumerate(zip(a["rows"], b["rows"])):
        if x.get("digest") != y.get("digest"):
            return k + 1
    return min(a["turns"], b["turns"]) + 1


def warmup_line(warmup: dict, run1: dict) -> str:
    """What the discarded warm-up session (the first after boot, run 1's seed and value) says about run 1."""
    k = first_difference(warmup, run1)
    head = f"warm-up ({warmup['side']}, seed {warmup['seed']}, the first session after boot, discarded): "
    if k is None:
        return head + (
            "it wrote the same tokens as run 1 with the same seed, so the first session after boot "
            "reproduces here"
        )
    return head + (
        f"it wrote other tokens than run 1 with the same seed from turn {k}: the first session after boot does "
        "not reproduce with its seed (the engine's state, not the sampler), so no measured session is one"
    )


async def unreasoned_arm(w: Any) -> dict:
    """The unreasoned arm (module doc): one discarded warm-up session, then --runs scripted sessions each way, the
    two values alternating, run i of each with seed --seed + i, on the model this worker loaded
    (Worker.scripted_session forces the value on a copy of its config and the seed on the loaded model). NOT RUN as
    soon as two runs of one value wrote the same tokens throughout: the sessions did not sample.
    """
    from core.config import drops_prior_reasoning
    from core.inference import requested_temperature

    a = w.a
    if not drops_prior_reasoning(w.config.model):
        return {
            "status": NOT_RUN,
            "why": "a session on this model puts no turn back (its family keeps earlier reasoning, or it cannot "
            "think), so unreasoned_turns has nothing to act on",
        }
    effort = 0 if a.effort is None else a.effort
    tasks = COST_TASKS[: a.turns]
    seeds = [a.seed + i for i in range(a.runs)]
    run = {
        "effort": effort,
        "tasks": tasks,
        "max_tokens": a.cost_max_tokens,
        "temperature": requested_temperature(a.temperature, w.config.generation),
    }
    record = {
        "effort": effort,
        "seeds": seeds,
        "temperature": run["temperature"],
        "max_tokens": run["max_tokens"],
    }
    lines = [
        f"seeds: run i of both values samples with seed {a.seed} + i: "
        f"{', '.join(str(x) for x in seeds)} (--seed {a.seed})"
    ]
    warmup = await w.scripted_session(UNREASONED_SIDES[0], seed=seeds[0], **run)
    record["warmup"] = warmup
    sides: dict = {side: [] for side in UNREASONED_SIDES}

    def stopped(why: str) -> dict:
        if sides[UNREASONED_SIDES[0]]:
            lines.append(warmup_line(warmup, sides[UNREASONED_SIDES[0]][0]))
        return {
            "status": NOT_RUN,
            "why": why,
            "lines": lines + [why],
            "sides": sides,
            **record,
        }

    for k, seed in enumerate(seeds):
        for side in UNREASONED_SIDES:
            got = await w.scripted_session(side, seed=seed, **run)
            same = [r for r in sides[side] if r["digest"] == got["digest"]]
            sides[side].append(got)
            if same:
                return stopped(
                    f"{side}'s runs with seeds {same[0]['seed']} and {seed} wrote the same tokens over the whole "
                    "session: the measurement did not sample (the seed did not reach the sampler, or sampling is "
                    "greedy), so its runs would count one session several times"
                )
        if k == 0 and not any(
            r["turns_without_reasoning"] for v in sides.values() for r in v
        ):
            return stopped(
                f"no turn of the first session each way at effort {effort} lacked reasoning (the model "
                "reasons there), so the effort measures nothing: give an --effort where it does not reason"
            )
    lines.append(warmup_line(warmup, sides[UNREASONED_SIDES[0]][0]))
    out = judge_unreasoned(sides, effort=effort, tasks=len(tasks))
    return {**out, **record, "lines": lines + out["lines"]}


# ── the worker: the model in this process ─────────────────────────────────────

#: The stream and state arms' session: short asks a model answers in a line, after its reasoning.
SESSION_ASKS = (
    "Name three noble gases. Answer in one line.",
    "Which of those has the lowest atomic number? Answer in one line.",
    "Give that element's atomic mass to two decimal places. Answer in one line.",
)
#: The fourth turn every arm probes with.
PROBE_ASK = "Now count from one to forty in words, separated by commas."
#: The temperature the session's answered turns sample at (parity's near-greedy).
NEAR_GREEDY = 1e-6


@dataclass
class TapRecord:
    """What the tapped stream sampled: the seat's tokens at its first sample (everything it had prefilled), the
    logits of each position and the token taken there."""

    seat: Any
    forced: Optional[list] = None
    #: passive: the engine's own sampler picks every token; only the ids, the checkpoint and the tokens taken are
    #: recorded (a session turn whose shape the state arm repeats)
    passive: bool = False
    prompt_ids: Optional[list] = None
    #: the seat's turn checkpoint at the first sample (its position), None without one: where the stream's
    #: prefill was split
    checkpoint_pos: Optional[int] = None
    logits: list = field(default_factory=list)
    tokens: list = field(default_factory=list)
    #: compact: each position's logits as compact_row keeps them (a whole session's full rows do not fit in
    #: memory), read at ``ref_ids[k]`` too where given
    compact: bool = False
    ref_ids: Optional[list] = None


def compact_row(logits: Any, ref_ids: Any = None) -> dict:
    """One position's logits as the drafted comparison keeps them: the TOP_K most likely ids and their logits (most
    likely first), the argmax, the top-two margin, and the logits at ``ref_ids`` (another run's top ids) when
    given."""
    import numpy as np

    top = np.argpartition(logits, -TOP_K)[-TOP_K:]
    top = top[np.argsort(-logits[top], kind="stable")]
    vals = logits[top]
    return {
        "top_ids": top.astype(np.int64),
        "top_vals": vals.astype(np.float32),
        "argmax": int(np.argmax(logits)),
        "margin": float(vals[0] - vals[1]),
        "at_ref": (
            None if ref_ids is None else logits[np.asarray(ref_ids)].astype(np.float32)
        ),
    }


class Tap:
    """The engine's sampler, tapped on one seat for one stream at a time (the state and stream arms): the next
    stream admitted onto the armed seat samples through _TapSampler, which records the logits of each position
    and takes the greedy token, or the teacher's when ``forced`` is given. Every other stream samples as the
    engine does. Installed by replacing the engine's sampler factory (BatchedEngine._sampler_factory).
    """

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.inner = engine._sampler_factory
        self.armed: Optional[TapRecord] = None
        engine._sampler_factory = self._factory

    def arm(
        self,
        seat: Any,
        forced: Optional[Sequence[int]] = None,
        passive: bool = False,
        compact: bool = False,
        ref_ids: Optional[list] = None,
    ) -> TapRecord:
        self.armed = TapRecord(
            seat=seat,
            forced=list(forced) if forced is not None else None,
            passive=passive,
            compact=compact,
            ref_ids=ref_ids,
        )
        return self.armed

    def _factory(self, req: Any) -> Any:
        sampler = self.inner(req)
        rec = self.armed
        if rec is None or req.slot is not rec.seat:
            return sampler
        self.armed = None
        return _TapSampler(sampler, rec)


class _TapSampler:
    def __init__(self, inner: Any, rec: TapRecord) -> None:
        self._inner = inner
        self._rec = rec

    def sample(self, ctx: Any, idx: int = -1) -> int:
        import numpy as np

        rec = self._rec
        if rec.prompt_ids is None:
            rec.prompt_ids = list(rec.seat.input_ids)
            ck = getattr(rec.seat, "checkpoint", None)
            rec.checkpoint_pos = int(ck.pos) if ck is not None else None
        if rec.passive:
            tok = int(self._inner.sample(ctx, idx))
            rec.tokens.append(tok)
            return tok
        logits = np.array(ctx.logits_ith(idx), dtype=np.float32, copy=True)
        k = len(rec.tokens)
        if rec.forced is not None and k < len(rec.forced):
            tok = int(rec.forced[k])
        else:
            tok = int(np.argmax(logits))
        if rec.compact:
            ref = (
                rec.ref_ids[k]
                if rec.ref_ids is not None and k < len(rec.ref_ids)
                else None
            )
            rec.logits.append(compact_row(logits, ref))
        else:
            rec.logits.append(logits)
        rec.tokens.append(tok)
        return tok

    def accept(self, tok: int, accept_grammar: bool) -> None:
        self._inner.accept(tok, accept_grammar)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _load_config(a) -> Any:
    """The config as LLMVP boots it (parity's worker: the extends chain, the per-machine adjustments), seeded,
    with logging off, set as the active config."""
    import logging

    import yaml

    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    raw, _base, _over = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(),
        logging.getLogger("session-history-gate"),
        apply_n_ctx=True,
    )
    for item in a.set or []:
        key, _, value = item.partition("=")
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    raw["model"]["seed"] = 12345
    if a.bundle:
        raw["model"]["ouro_bundle"] = a.bundle
    raw["logging"] = {"enabled": False}
    config = Config(**raw)
    set_config(config)
    return config


class Worker:
    """The model, LLMVP's backend and a SessionManager in this process, and the arms that need them."""

    def __init__(self, a, config: Any) -> None:
        self.a = a
        self.config = config
        self.backend: Any = None
        self.mgr: Any = None
        self.tap: Optional[Tap] = None

    async def boot(self) -> None:
        from core.inference import _get_backend
        from core.session_manager import SessionManager

        self.backend = await _get_backend()
        self.mgr = SessionManager(self.backend)
        self.tap = Tap(self.backend._engine)

    @property
    def model(self) -> Any:
        return self.backend._primary_instance._model

    def tokenize(self, text: str) -> list:
        """llama.cpp's own tokenization: special tokens parsed, nothing added."""
        return list(
            self.model.tokenize(
                text.encode("utf-8"), add_special=False, parse_special=True
            )
        )

    def detok(self, ids: Sequence[int]) -> str:
        return self.model.detokenize(list(ids), special=True).decode(
            "utf-8", errors="replace"
        )

    def renderer(self) -> Any:
        from formats.registry import get_renderer

        return get_renderer(self.config.model.family).for_config(self.config.model)

    def health(self) -> dict:
        from inference.backends.llama_cpp_backend import REASONING_HEAD_HEALTH

        status = self.backend.get_health_status() or {}
        eng = status.get("batched_engine") or {}
        out = {
            k: eng.get(k)
            for k in (
                "checkpoint_spares",
                "checkpoint_captures",
                "checkpoint_restores",
                "checkpoint_restore_failures",
                "checkpoint_drops",
                "memory_profile",
                "hybrid_scrubs",
                "kv_pressure_events",
                *DRAFTED_ENGINE,
            )
        }
        spec = eng.get("speculative") or {}
        out.update({f"drafter_{k}": spec.get(k) for k in DRAFTED_DRAFTER})
        # the reasoning head swap's (the backend's own keys: installs, splices, replays, kept by reason)
        out.update({k: status.get(k) for k in REASONING_HEAD_HEALTH})
        return out

    def session_head(self, seat: Any) -> tuple:
        """(line, length) of the head ``seat``'s session runs on now (backend._session_head: a reasoning level's
        head a swap put under it, else its persona head): the line None for a persona head (the default point's).
        """
        head = self.backend._session_head(seat)
        if head is None:
            return None, 0
        return getattr(head, "line", None), int(head.n_tokens)

    def drafter(self) -> Any:
        """The engine's drafter while it drafts, else None."""
        spec = getattr(self.backend._engine, "_spec", None)
        return spec if spec is not None and spec.enabled else None

    async def mirror(self, seat: Any) -> Optional[dict]:
        """Where the drafter's copy of ``seat`` starts and ends, against where the target's ends, read on the decode
        thread between steps: {"target_end", "drafter_start", "drafter_end", "resume" (the position the drafter
        takes a seat it lost up again at, None when it holds it), "window"}; None without a drafter.
        """
        from starlette.concurrency import run_in_threadpool

        engine = self.backend._engine
        spec = self.drafter()
        if spec is None:
            return None
        seq = int(seat.seq)

        def read() -> dict:
            return {
                "target_end": int(engine._llama._ctx.memory_seq_pos_max(seq)),
                "drafter_start": int(spec._pos_min(seq)),
                "drafter_end": int(spec._pos_max(seq)),
                "resume": spec._resume.get(seq),
                "window": int(spec.n_swa),
            }

        return await run_in_threadpool(lambda: engine.control(read).result(timeout=30))

    async def session(
        self,
        efforts: Sequence[int],
        *,
        probe_tokens: int,
        probe_effort: int,
        forced: Optional[Sequence[int]] = None,
        probe_undrafted: bool = False,
    ) -> dict:
        """A session of len(efforts) answered turns (SESSION_ASKS, near-greedy), then the probe turn tapped:
        greedy (or ``forced``) for ``probe_tokens``, with drafting off when ``probe_undrafted`` (the answered turns
        draft as the engine is set). Per turn: the ask, the content and whether it reasoned, as the
        session's FSM read them (SessionState.last_extraction: on a config that keeps its unreasoned turns, what
        decided its put-back; None when the FSM could not read the turn), where its stream started (kv_base), its generation start, its
        checkpoint, the seat's position after the turn (its put-back position), the history figures the session
        reported, and with a drafter its copy of the seat after the put-back (``mirror``); and, kept out of the
        record, the seat's ids at the turn's first sample (``prompts``: a passive tap, the engine's own sampling)
        and the tokens each turn sampled (``turn_tokens``: what a replay forces to rebuild the same session).
        ``head`` is the length of the head the session ran its probe on and ``session_head`` its line (None: the
        persona head), read after the probe (session_head): a swap installs a level's head at turn 0.
        """
        info = await self.mgr.start_session(ttl_seconds=3600)
        sid = info.session_id
        sess = self.mgr._sessions[sid]
        seat = sess.instance
        before = self.health()
        turns, prompts, turn_tokens = [], [], []
        try:
            for ask, effort in zip(SESSION_ASKS, efforts):
                seen = self.tap.arm(seat, passive=True)
                text, n, cache = await self.mgr.session_turn_complete(
                    sid,
                    ask,
                    max_tokens=self.a.max_tokens,
                    temperature=NEAR_GREEDY,
                    effort=effort,
                )
                read = sess.last_extraction
                reasoning = None if read is None else read.reasoning
                n_reasoning = None if reasoning is None else len(reasoning)
                turns.append(
                    {
                        "ask": ask,
                        "effort": effort,
                        "content": text,
                        "reasoned": None if reasoning is None else bool(reasoning),
                        "reasoning_chars": n_reasoning,
                        "generated": int(n),
                        "kv_base": int(seat._last_kv_base),
                        "gen_start": int(seat._last_gen_start_pos),
                        "checkpoint_pos": seen.checkpoint_pos,
                        "sampled": len(seen.tokens),
                        "seat_after": int(seat.n_tokens),
                        "end_reason": cache.get("end_reason"),
                        "truncated": cache.get("truncated"),
                        "history_tokens_dropped": cache.get("history_tokens_dropped"),
                        "history_replay_tokens": cache.get("history_replay_tokens"),
                        "head_point": self.backend.reasoning_head_point(seat),
                        "mirror": await self.mirror(seat),
                    }
                )
                prompts.append(seen.prompt_ids or [])
                turn_tokens.append(list(seen.tokens))
            rec = self.tap.arm(seat, forced)
            async with (
                self.drafting_off() if probe_undrafted else contextlib.nullcontext()
            ):
                await self.mgr.session_turn_complete(
                    sid,
                    PROBE_ASK,
                    max_tokens=probe_tokens,
                    temperature=NEAR_GREEDY,
                    effort=probe_effort,
                )
            probe_start = int(seat._last_kv_base)
            session_line, head = self.session_head(seat)
        finally:
            await self.mgr.end_session(sid)
        return {
            "head": head,
            "session_head": session_line,
            "turns": turns,
            "prompts": prompts,
            "turn_tokens": turn_tokens,
            "probe_start": probe_start,
            "probe": rec,
            "health_before": before,
            "health_after": self.health(),
        }

    async def tapped_session(
        self,
        efforts: Sequence[int],
        *,
        probe_tokens: int,
        forced: Optional[Sequence[Sequence[int]]] = None,
        refs: Optional[Sequence[list]] = None,
    ) -> list:
        """A session of len(efforts) answered turns (SESSION_ASKS, budget --max-tokens) and the probe turn
        (PROBE_ASK at the last effort, ``probe_tokens``), every turn tapped compact (TapRecord.compact): greedy, or
        turn i ``forced[i]``, its rows also read at ``refs[i]`` (another run's top ids, position by position).
        Drafts as the engine is set. Per turn: {"tokens", "rows", "prompt_ids"} (the seat's ids at the turn's
        first sample)."""
        info = await self.mgr.start_session(ttl_seconds=3600)
        sid = info.session_id
        seat = self.mgr._sessions[sid].instance
        asks = [*zip(SESSION_ASKS, efforts), (PROBE_ASK, efforts[-1])]
        out: list = []
        try:
            for i, (ask, effort) in enumerate(asks):
                rec = self.tap.arm(
                    seat,
                    forced[i] if forced is not None else None,
                    compact=True,
                    ref_ids=refs[i] if refs is not None else None,
                )
                await self.mgr.session_turn_complete(
                    sid,
                    ask,
                    max_tokens=(
                        probe_tokens if i == len(asks) - 1 else self.a.max_tokens
                    ),
                    temperature=NEAR_GREEDY,
                    effort=effort,
                )
                out.append(
                    {
                        "tokens": list(rec.tokens),
                        "rows": rec.logits,
                        "prompt_ids": list(rec.prompt_ids or []),
                    }
                )
        finally:
            await self.mgr.end_session(sid)
        return out

    async def stream(
        self,
        seat: Any,
        tokens: Sequence[int],
        max_tokens: int,
        *,
        checkpoint_at: Optional[int] = None,
        tap: bool = False,
        forced: Optional[Sequence[int]] = None,
    ) -> Optional[TapRecord]:
        """One engine stream on ``seat`` appending ``tokens`` (the seat keeps what it holds), under the backend's
        outer generation guard as a session turn holds it, no stop strings; tapped when ``tap``.
        """
        from inference.generate_options import GenerateOptions

        rec = self.tap.arm(seat, forced) if tap else None
        options = GenerateOptions(
            session=False,
            static_in_prompt=False,
            stop_texts=(),
            nested_guard=True,
            checkpoint_at=checkpoint_at,
            request_id=f"gate-{time.monotonic_ns()}",
        )
        async with self.backend.generation_guard():
            async for _ in self.backend.generate_stream_async(
                seat, list(tokens), max_tokens, 0.0, options
            ):
                pass
        return rec

    async def rollback(self, seat: Any, pos: int) -> bool:
        from starlette.concurrency import run_in_threadpool

        async with self.backend.generation_guard():
            return bool(await run_in_threadpool(seat.rollback_to, pos))

    async def cut(self, seat: Any, pos: int) -> None:
        """A tail cut of ``seat`` back to ``pos`` (SeqSlot.purge_to: exact on the full profile, the only one the
        replica cuts on), under the outer guard."""
        from starlette.concurrency import run_in_threadpool

        async with self.backend.generation_guard():
            await run_in_threadpool(seat.purge_to, pos)
        if int(seat.n_tokens) != pos:
            raise RuntimeError(f"a cut to {pos} left the seat at {seat.n_tokens}")

    async def head_op(self, seat: Any, kind: str, effort: Any) -> None:
        """The session's own head operation on ``seat`` (session_manager's turn start): the backend's install at
        turn 0, its splice after, under the outer guard."""
        from starlette.concurrency import run_in_threadpool

        fn = (
            self.backend._install_reasoning_head
            if kind == "install"
            else self.backend._splice_reasoning_head
        )
        async with self.backend.generation_guard():
            await run_in_threadpool(fn, seat, effort)

    async def head_install(self, seat: Any, line: str) -> None:
        """The head of ``line`` put whole onto the cold ``seat``, as a session's turn-0 install puts it (forked if
        it is pinned, read if this model reads its level heads: exact either way), under the outer guard.
        """
        from starlette.concurrency import run_in_threadpool

        head = self.backend.head_of_line(seat, line)
        if head is None:
            raise RuntimeError(
                f"no head is pinned or was read for the line {line!r}: a cold seat cannot take the head the "
                "session ran on"
            )
        async with self.backend.generation_guard():
            await run_in_threadpool(self.backend._engine.install_head_sync, seat, head)

    @contextlib.asynccontextmanager
    async def drafting_off(self):
        """The engine drafts no block while the block runs (BatchedEngine.set_draft_scheme([0]): the drafter stays
        attached and injecting), then the scheme it had: a verify step decodes several rows in one batch, so a
        seat's logits depend on its drafts as well as its state. Yields whether the config drafts.
        """
        engine = self.backend._engine
        drafts = getattr(engine, "_spec", None) is not None
        before = getattr(engine, "_spec_scheme", None)
        if drafts:
            engine.set_draft_scheme([0])
        try:
            yield drafts
        finally:
            if drafts:
                engine.set_draft_scheme(list(before) if before is not None else None)

    async def run_ops(self, ops: Sequence, forced: Sequence[int]) -> list:
        """``ops`` (replica_ops) on a fresh seat: the logits of the probe's teacher-forced positions."""
        sid, seat = await self.fresh_seat()
        head = int(seat.n_tokens)
        rec = None
        try:
            for kind, start, payload in ops:
                if kind == "feed":
                    await self.stream(seat, payload, 1)
                elif kind == "cut":
                    await self.cut(seat, head + start)
                elif kind in ("install", "splice"):
                    await self.head_op(seat, kind, payload)
                elif kind == "head":
                    await self.head_install(seat, payload)
                    head = int(seat.n_tokens)
                else:
                    rec = await self.stream(
                        seat, payload, STATE_TOKENS, tap=True, forced=forced
                    )
        finally:
            await self.mgr.end_session(sid)
        return rec.logits if rec is not None else []

    async def scripted_session(self, side: str, *, seed: int, **run: Any) -> dict:
        """One scripted_run on this worker's SessionManager with the config's unreasoned_turns forced to ``side`` on
        a copy of the config object the backend serves under (core/config.py with_unreasoned_turns: what the
        session manager reads at every turn) and every turn sampling with ``seed``, both put back after.

        The seed goes where a served session's comes from: the engine builds each stream's sampler chain with
        build_sampling_params(seed=req.seed, fallback_seed=engine._llama._seed), and no text stream sets
        req.seed, so every turn samples with the loaded model's seed (model.seed at load; _load_config pins it to
        12345). Left there, every run of a value was the same session (2026-12-15: gemma-4-12b-3060 as_decoded
        "12,971, 12,971, 12,971")."""
        from core.config import with_unreasoned_turns

        served = self.backend.config
        model = self.backend._engine._llama
        loaded = model._seed
        self.backend.config = with_unreasoned_turns(served, side)
        model._seed = int(seed)
        try:
            got = await scripted_run(self.mgr, **run)
        finally:
            self.backend.config = served
            model._seed = loaded
        return {**got, "side": side, "seed": int(seed)}

    async def fresh_seat(self) -> tuple:
        """A session's seat holding only its persona head: (session id, seat)."""
        info = await self.mgr.start_session(ttl_seconds=3600)
        seat = self.mgr._sessions[info.session_id].instance
        if int(seat.n_tokens) != int(seat.static_len):
            raise RuntimeError(
                f"a fresh seat holds {seat.n_tokens} positions, its head {seat.static_len}"
            )
        return info.session_id, seat


async def stream_arm(w: Worker, src: str, tokens: dict) -> dict:
    """G1 (module doc): a session whose fourth turn generates one token, compared."""
    run = await w.session(w.a.efforts, probe_tokens=1, probe_effort=w.a.efforts[-1])
    return compare_run(w, run, src, tokens)


def compare_run(w: Worker, run: dict, src: str, tokens: dict) -> dict:
    """G1's comparison of a session ``run`` (Worker.session) against the template ``src``."""
    from core.config import drops_prior_reasoning, keeps_unreasoned_turns
    from formats.renderer import join_segments

    a = w.a
    r = w.renderer()
    drops = drops_prior_reasoning(w.config.model)
    keep = r.s.thinking.history == "keep" or not drops
    as_decoded = drops and keeps_unreasoned_turns(w.config.model)
    probe_effort = a.efforts[-1]
    rec = run["probe"]
    if rec.prompt_ids is None:
        return {
            "status": FAILED,
            "why": "the probe turn sampled nothing (no tapped stream ran)",
            "run": _plain(run),
        }
    head = run["head"]
    ours = rec.prompt_ids[head:]
    for t in run["turns"]:
        n_gp = len(w.tokenize(r.render_generation_prompt(t["effort"])))
        t["span"] = (t["gen_start"] - n_gp - head, t["seat_after"] - head)
        # held as decoded: every turn of a keep family; on a config that keeps its unreasoned turns, a drop
        # family's turn the FSM found no reasoning in (one it could not read, reasoned None, is expected in the
        # template's form, so a raw commit fails)
        t["kept"] = keep or (as_decoded and t.get("reasoned") is False)
    put_back = unreasoned_only(run["turns"]) if as_decoded else None
    think = r.resolve(probe_effort).think
    kwargs = {**tokens, **switches_for(src, think=think, extra=a.template_kwarg)}
    text = render(src, history_messages(run["turns"], PROBE_ASK), kwargs)
    user_open = join_segments([s for s in r.render_user_segments("") if s[1]][:1])
    frame, part = answer_frame(r)
    he = r.s.thinking.history_empty or ""
    header = frame[: len(frame) - len(he)] if he else frame
    kept = [i + 1 for i, t in enumerate(run["turns"]) if t["kept"]]
    spliced = " with the seat's own spans for the kept turns" if kept else ""
    try:
        pieces = expected_pieces(
            text, run["turns"], user_open=user_open, frame=frame, part=part
        )
    except ValueError as exc:
        return {
            "status": FAILED,
            "why": f"the template's rendering does not hold the session's turns in the "
            f"family's frames ({exc})",
            "template_text": text,
            "run": _plain(run),
        }
    expected: list = []
    for kind, value in pieces:
        expected += w.tokenize(value) if kind == "text" else ours[value[0] : value[1]]
    opens = [user_open, header]
    result = compare_history(ours, expected, w.detok, family=r.s.family, opens=opens)
    result.update(
        {
            "compared": "the seat's tokens from the end of its persona head to the fourth turn's generation start, "
            "against llama.cpp's tokenization (special tokens parsed) of the template's rendering of the "
            "conversation from its first user turn" + spliced,
            "kwargs": kwargs,
            "efforts": list(a.efforts),
            "keep": keep,
            "kept_turns": kept,
            "put_back": put_back,
            "turns": _plain(run)["turns"],
            "health_before": run["health_before"],
            "health_after": run["health_after"],
        }
    )
    if result["equal"]:
        n = len(result["normalised"])
        result["status"] = PASSED
        result["why"] = f"{len(ours)} tokens equal to the template's" + (
            f" with {n} documented boundary span(s) normalised" if n else ""
        )
    else:
        d = result["differences"][0]
        result["status"] = FAILED
        result["why"] = (
            f"{len(result['differences'])} difference(s); first at token {d['at']}: the session "
            f"writes {_quote(d['session'])}, the template {_quote(d['template'])} ({d['why']})"
        )
        gp = len(w.tokenize(r.render_generation_prompt(probe_effort)))
        if all(x["at"] >= len(ours) - gp for x in result["differences"]):
            result["why"] += (
                f"; only at the fourth turn's generation prompt: the template was rendered with "
                f"{kwargs}, so pass its own setting for effort {probe_effort} with --template-kwarg "
                "NAME=VALUE (hy3: reasoning_effort=high)"
            )
    if put_back is not None:
        result["why"] += f"; the put-back {put_back['status']}: {put_back['why']}"
    return result


def unreasoned_only(turns: Sequence[dict]) -> Optional[dict]:
    """On a config that keeps its unreasoned turns: the put-back part of an arm, NOT RUN when none of the session's
    answered ``turns`` reasoned (nothing was put back, so only the kept turns were measured), else None.
    """
    if any(t.get("reasoned") for t in turns):
        return None
    return {
        "status": NOT_RUN,
        "why": "no answered turn reasoned (the session's FSM found none) and this config keeps its unreasoned "
        "turns, so none was put back: the kept turns are measured on their own (run --efforts where the model "
        "reasons to measure the put-back)",
    }


def _plain(run: dict) -> dict:
    """A session run without its tap record (logits are not written)."""
    out = {k: v for k, v in run.items() if k not in ("probe", "prompts", "turn_tokens")}
    rec = run.get("probe")
    if rec is not None:
        out["probe_tokens"] = list(rec.tokens)
    return out


async def state_arm(w: Worker) -> dict:
    """G2 (a) and (b) (module doc); with --self-test, (b) and its seeded wrong states (SEEDS) alone."""
    from core.config import drops_prior_reasoning, keeps_unreasoned_turns

    a = w.a
    drops = drops_prior_reasoning(w.config.model)
    as_decoded = drops and keeps_unreasoned_turns(w.config.model)
    restricted = bool(w.config.restricted_profile)
    out: dict = {
        "profile": "restricted" if restricted else "full",
        "drops": drops,
        "keeps_unreasoned_turns": as_decoded,
    }
    self_test = getattr(a, "self_test", False)
    controls: dict = {}
    async with w.drafting_off() as drafts:
        if drafts:
            out["drafting"] = DRAFTING_OFF
        if self_test:
            out["identity"] = {
                "status": NOT_RUN,
                "why": "--self-test runs (b) and its seeds",
            }
        else:
            out["identity"] = await state_identity(w, drops, controls)
        subject_part = await state_subject(w, drops, restricted, as_decoded)
    out.update(subject_part)
    drafted = None
    if drafts_beside_spares(w):
        drafted = out["drafted"] = await state_drafted(
            w, drops, restricted, as_decoded, controls
        )
    if self_test:
        out.update(judge_self_test(out["subject_verdict"], out["seeded"]))
        if drafted is not None:
            own = judge_self_test(drafted["subject"], drafted["seeded"])
            drafted.update(own)
            if out["status"] == PASSED and own["status"] != PASSED:
                out.update(status=own["status"], why=f"drafted: {own['why']}")
            else:
                out["why"] += f"; drafted ({DRAFTED_NAME}): {own['why']}"
                if own["status"] == FAILED:
                    out["status"] = FAILED
        return out
    out.update(combine_state(out["identity"], out["subject_verdict"], drafted))
    return out


#: The drafted part's name in the arm's lines (DRAFTED).
DRAFTED_NAME = "a drafter beside the turn checkpoints"
#: DRAFTED: the engine's health counters that part reads (BatchedEngine.health) ...
DRAFTED_ENGINE = ("checkpoint_draft_cuts", "checkpoint_copy_cuts", "draft_cut_refusals")
#: ... and the drafter's (DFlashDrafter.stats), read as drafter_<name>.
DRAFTED_DRAFTER = ("drafted", "accepted", "verify_steps", "failures", "lost_seqs")
#: (a) drafted: how many tokens it forces between its capture and its rollback, and the words it forces (a token
#: each, in this order: no drafter predicts them, so every verify step right after the copy rejects its block).
DRAFTED_GAP = 24
DRAFTED_GAP_TEXT = (
    " granite velvet orbit lantern maple cobalt harbor thistle quarry ember saffron walnut glacier pepper"
    " meadow anchor violet copper sparrow tundra marble falcon juniper basalt"
)
DRAFTED = (
    "A config whose seats have turn-checkpoint spares and that drafts (the restricted profile, a family that drops "
    "earlier reasoning, speculative_type dflash; lane d-draft, 2026-12-15): the arm also runs (a) and (b) with the "
    "drafter on. (a) drafted: the capture, DRAFTED_GAP forced tokens drafted right after it (unpredictable words, so "
    "each verify step's block is rejected and cut from a seat whose state the copy had just shared), the rollback, "
    "then the 64 greedy logits of the continuation, undrafted against (a)'s own controls and drafted against two "
    "drafted controls: both bit-identical, the drafter's copy of the seat ending where the seat does after the "
    "rollback, and at least one cut counted right after the copy (checkpoint_copy_cuts) in each run. (b) drafted: "
    "the session's answered turns draft, its probe and the cold seats do not (a put-back leaves none of a turn's "
    "drafted rows in the seat), judged by (b1), with drafted cuts counted while a checkpoint was armed, none "
    "refused, no drafter failure and the drafter's copy of the seat ending where the seat does after every "
    "put-back; --self-test seeds it too"
)


def drafts_beside_spares(w: Any) -> bool:
    """Whether ``w``'s engine drafts and its seats have turn-checkpoint spares (DRAFTED)."""
    engine = getattr(getattr(w, "backend", None), "_engine", None)
    spec = getattr(engine, "_spec", None)
    return bool(
        spec is not None
        and spec.enabled
        and any(seat.spare_seq is not None for seat in getattr(engine, "_seats", ()))
    )


def drafted_deltas(before: dict, after: dict) -> dict:
    """How far DRAFTED's counters moved between two Worker.health readings."""
    keys = (*DRAFTED_ENGINE, *(f"drafter_{k}" for k in DRAFTED_DRAFTER))
    return {k: (after.get(k) or 0) - (before.get(k) or 0) for k in keys}


def mirror_fault(m: Optional[dict]) -> Optional[str]:
    """Why the drafter's copy of a seat (Worker.mirror) is not the seat's, or None: it must end where the seat
    ends, hold every position the seat's next one attends to in the drafter's window, and not be a seat the drafter
    lost."""
    if m is None:
        return "no drafter to read"
    end = int(m["target_end"])
    if m.get("resume") is not None:
        return f"the drafter lost the seat (it takes it up again at {m['resume']}; the seat ends at {end})"
    if int(m["drafter_end"]) != end:
        return f"the drafter's copy ends at {m['drafter_end']}, the seat at {end}"
    first = max(0, end + 2 - int(m["window"])) if int(m["window"]) > 0 else 0
    if int(m["drafter_start"]) > first:
        return f"the drafter's copy starts at {m['drafter_start']}, and the seat's next position attends from {first}"
    return None


def drafted_fault(moved: dict, turns: Sequence[dict]) -> Optional[str]:
    """Why a drafted subject (DRAFTED) did not measure the pairing or broke it, or None."""
    if moved.get("draft_cut_refusals"):
        return f"{moved['draft_cut_refusals']} cut(s) of rejected draft rows refused during the subject's turns"
    if moved.get("drafter_failures"):
        return (
            f"{moved['drafter_failures']} drafter failure(s) during the subject's turns"
        )
    if not moved.get("checkpoint_draft_cuts"):
        return (
            "no rejected draft rows were cut while a checkpoint was armed (checkpoint_draft_cuts 0): the turns "
            "measured nothing of the drafter beside the spares"
        )
    for i, t in enumerate(turns):
        why = mirror_fault(t.get("mirror"))
        if why:
            return f"after turn {i + 1}'s put-back {why}"
    return None


async def state_drafted(
    w: Worker, drops: bool, restricted: bool, as_decoded: bool, controls: dict
) -> dict:
    """DRAFTED: (a) drafted (state_identity_drafted, NOT RUN under --self-test) and (b) drafted (state_subject with
    ``drafted``), the drafter on as configured."""
    a = w.a
    out: dict = {"what": DRAFTED}
    if getattr(a, "self_test", False):
        out["identity"] = {
            "status": NOT_RUN,
            "why": "--self-test runs (b) and its seeds",
        }
    elif not controls:
        out["identity"] = {
            "status": FAILED,
            "why": "(a)'s controls are missing: (a) did not run",
        }
    else:
        out["identity"] = await state_identity_drafted(w, controls)
    part = await state_subject(w, drops, restricted, as_decoded, drafted=True)
    out["subject"] = part.pop("subject_verdict")
    out["seeded"] = part.pop("seeded")
    out["detail"] = part
    out.update(combine_state(out["identity"], out["subject"]))
    return out


async def state_identity_drafted(w: Worker, controls: dict) -> dict:
    """(a) drafted (DRAFTED): on (a)'s probe and boundary, a seat prefills to the boundary with the checkpoint taken
    there, decodes DRAFTED_GAP forced tokens with the drafter on (every block rejected and cut, the first right
    after the copy), is rolled back, and continues with 64 greedy positions: undrafted, against (a)'s controls; and
    drafted, against two seats that never took a checkpoint and continue drafted. Both must be bit-identical (the
    second only where the drafter's copy of the restored seat is the one it would have without the turn: the same
    drafts, the same verify batches), each run must count a cut right after the copy, and after each rollback the
    drafter's copy of the seat must end where the seat does."""
    probe, b = controls["probe"], controls["boundary"]
    gap = w.tokenize(DRAFTED_GAP_TEXT)[:DRAFTED_GAP]
    runs: dict = {}
    per_run: dict = {}
    for name in ("test", "test_drafted"):
        sid, seat = await w.fresh_seat()
        try:
            before = w.health()
            pos = int(seat.n_tokens) + b
            await w.stream(
                seat, probe[:b], len(gap), checkpoint_at=b, tap=True, forced=gap
            )
            if not await w.rollback(seat, pos):
                return {"status": FAILED, "boundary": b, "health": w.health(),
                        "why": f"rollback_to({pos}) returned False after the drafted tokens"}  # fmt: skip
            mirror = await w.mirror(seat)
            if name == "test":
                async with w.drafting_off():
                    rec = await w.stream(seat, probe[b:], STATE_TOKENS, tap=True)
            else:
                rec = await w.stream(seat, probe[b:], STATE_TOKENS, tap=True)
            runs[name] = rec.logits
            per_run[name] = {
                "moved": drafted_deltas(before, w.health()),
                "checkpoints": counter_deltas(before, w.health()),
                "mirror": mirror,
            }
        finally:
            await w.mgr.end_session(sid)
    for name in ("control_drafted", "control_drafted2"):
        sid, seat = await w.fresh_seat()
        try:
            await w.stream(seat, probe[:b], 1)
            runs[name] = (
                await w.stream(seat, probe[b:], STATE_TOKENS, tap=True)
            ).logits
        finally:
            await w.mgr.end_session(sid)
    undrafted = judge_identity(runs["test"], controls["control"], controls["control2"])
    drafted = judge_identity(
        runs["test_drafted"], runs["control_drafted"], runs["control_drafted2"]
    )
    out = {
        "boundary": b,
        "gap": len(gap),
        "runs": per_run,
        "continued_undrafted": undrafted,
        "continued_drafted": drafted,
    }
    for name, got in per_run.items():
        moved, ck = got["moved"], got["checkpoints"]
        why = None
        if ck.get("checkpoint_restore_failures"):
            why = "the restore failed"
        elif moved.get("draft_cut_refusals") or moved.get("drafter_failures"):
            why = f"cuts refused {moved.get('draft_cut_refusals')}, drafter failures {moved.get('drafter_failures')}"
        elif not moved.get("checkpoint_copy_cuts"):
            why = (
                "no rejected draft rows were cut right after the copy (checkpoint_copy_cuts 0): the run measured "
                "nothing of the pairing"
            )
        else:
            why = mirror_fault(got["mirror"])
            why = f"after the rollback {why}" if why else None
        if why:
            return {**out, "status": FAILED, "why": f"{name}: {why}"}
    for part, res in (("undrafted", undrafted), ("drafted", drafted)):
        if res["status"] != PASSED:
            return {**out, "status": FAILED, "why": f"continued {part}: {res['why']}"}
    cuts = sum(g["moved"]["checkpoint_copy_cuts"] for g in per_run.values())
    return {
        **out,
        "status": PASSED,
        "why": f"after {len(gap)} drafted tokens past the checkpoint ({cuts} cut(s) right after the copy) and "
        f"the rollback, {undrafted['test']['positions']} greedy logits bit-identical undrafted and "
        f"{drafted['test']['positions']} drafted to seats that never took the checkpoint; the drafter's copy of the "
        "seat ends where the seat does",
    }


#: What the state arm records on a config that drafts (it holds drafting off for (a) and (b); DRAFTED runs them
#: again with it on where the seats have spares).
DRAFTING_OFF = (
    "drafting off for (a) and (b) (set_draft_scheme([0]): the drafter attached, no block drafted): a verify step "
    "decodes several rows in one batch, so a seat's logits depend on its drafts as well as on its state. On "
    "muse-glimmer-30b-cuda, 2026-12-14, a session with no put-back against its replica: bit-identical with drafting "
    "off, top-20 max |dlogit| 0.65 and max KL 0.049 with it on. What the drafter keeps of a seat after a cut is "
    "speculative_dflash's (_follow, lane t-engine), and it never changes what the target emits"
)


async def state_identity(
    w: Worker, drops: bool, controls: Optional[dict] = None
) -> dict:
    """G2(a): capture and restore without generating, against the same two streams without it. The boundary is
    the end of the user turn: the first stream prefills it (and samples one token, never fed), the second the
    generation prompt and 64 greedy tokens. ``controls``, when given, takes the probe, the boundary and the two
    control runs' logits (DRAFTED's (a) compares against them)."""
    from inference.tokenizer import tokenize_segments

    a = w.a
    r = w.renderer()
    probe = tokenize_segments(
        w.model,
        r.render_user_segments(PROBE_ASK)
        + r.render_generation_prompt_segments(a.efforts[0]),
    )
    b = max(1, len(probe) - len(w.tokenize(r.render_generation_prompt(a.efforts[0]))))
    if w.config.restricted_profile and not drops:
        return {"status": NOT_RUN, "boundary": b, "why": "the family keeps earlier reasoning, so on the restricted "
                "profile its seats have no spare to take a checkpoint into"}  # fmt: skip
    runs = {}
    for name in ("control", "control2", "test"):
        sid, seat = await w.fresh_seat()
        try:
            pos = int(seat.n_tokens) + b
            await w.stream(
                seat, probe[:b], 1, checkpoint_at=b if name == "test" else None
            )
            if name == "test" and not await w.rollback(seat, pos):
                return {"status": FAILED, "boundary": b, "health": w.health(),
                        "why": f"rollback_to({pos}) returned False on the checkpoint just taken"}  # fmt: skip
            runs[name] = (
                await w.stream(seat, probe[b:], STATE_TOKENS, tap=True)
            ).logits
        finally:
            await w.mgr.end_session(sid)
    if controls is not None:
        controls.update(
            probe=probe, boundary=b, control=runs["control"], control2=runs["control2"]
        )
    out = judge_identity(runs["test"], runs["control"], runs["control2"])
    out["boundary"] = b
    if not w.config.restricted_profile:
        out["note"] = (
            "the full profile's put-back is a tail cut; at the boundary the seat already ends at, it cuts nothing"
        )
    return out


async def state_subject(
    w: Worker,
    drops: bool,
    restricted: bool,
    as_decoded: bool = False,
    drafted: bool = False,
) -> dict:
    """G2(b): the subject (three turns at --efforts, put back by the session, then a fourth teacher-forced over 64
    tokens), against cold seats (module doc): (b1) judge_exact on the replica and its repeat, the decision; (b2)
    judge_envelope on the one-stream prefill, its repeat and the replica. With --self-test, the replica again with
    each seed (SEEDS), judged by (b1). ``as_decoded``: the config keeps its unreasoned turns; when none of the
    subject's turns reasoned the put-back part is NOT RUN (unreasoned_only) and (b) still judges the subject.
    ``drafted`` (DRAFTED, the caller holds drafting on): the answered turns draft, the probe and the cold seats do
    not; the subject must also show drafted cuts while a checkpoint was armed, none refused, no drafter failure,
    and after every put-back the drafter's copy of the seat ending where the seat does (mirror_fault).
    """
    a = w.a
    before = w.health()
    subject = await w.session(
        a.efforts,
        probe_tokens=STATE_TOKENS,
        probe_effort=a.efforts[-1],
        **({"probe_undrafted": True} if drafted else {}),
    )
    rec = subject["probe"]
    head = subject["head"]
    history = rec.prompt_ids[head:] if rec.prompt_ids else []
    moved = counter_deltas(before, subject["health_after"])
    heads = head_deltas(before, subject["health_after"])
    out: dict = {"turns": _plain(subject)["turns"], "checkpoints": moved}
    if drafted:
        out["drafting"] = drafted_deltas(before, subject["health_after"])
    if any(heads.values()) or subject.get("session_head") is not None:
        out["heads"] = {"session_head": subject.get("session_head"), **heads}
    moved_why = head_moved(heads)
    if moved_why:
        hard = None
        if moved.get("checkpoint_restore_failures"):
            hard = f"{moved['checkpoint_restore_failures']} checkpoint restore(s) failed during the subject's turns"
        elif drafted and (
            out["drafting"].get("draft_cut_refusals")
            or out["drafting"].get("drafter_failures")
        ):
            hard = (
                f"cuts refused {out['drafting'].get('draft_cut_refusals')}, drafter failures "
                f"{out['drafting'].get('drafter_failures')} during the subject's turns"
            )
        verdict = (
            {"status": FAILED, "why": hard}
            if hard
            else {"status": NOT_RUN, "why": moved_why}
        )
        return {**out, "exact": verdict, "subject_verdict": verdict, "seeded": {}}
    # the session's head under the cold seats too (SESSION_HEAD); a resident session grafting heads repeats its
    # own head operations instead (grafts_heads)
    start_head = None if grafts_heads(w) else subject.get("session_head")
    cold = w.drafting_off() if drafted else contextlib.nullcontext()
    try:
        ops = replica_ops(subject["turns"], subject["prompts"], history, head, restricted=restricted,
                          probe_checkpoint=rec.checkpoint_pos, probe_start=subject["probe_start"],
                          head_swap=grafts_heads(w), probe_effort=a.efforts[-1], start_head=start_head)  # fmt: skip
    except ValueError as exc:
        fail = {
            "status": FAILED,
            "why": f"the subject's turns cannot be repeated on a cold seat: {exc}",
        }
        return {**out, "exact": fail, "subject_verdict": fail, "seeded": {}}
    out["replica"] = describe_ops(ops)
    if ops_tokens(ops) != list(history):
        fail = {
            "status": FAILED,
            "why": "the replica's operations do not rebuild the subject's history",
        }
        return {**out, "exact": fail, "subject_verdict": fail, "seeded": {}}
    one_stream = one_stream_ops(
        history,
        head_swap=grafts_heads(w),
        probe_effort=a.efforts[-1],
        start_head=start_head,
    )
    out["reference"] = describe_ops(one_stream)
    forced = rec.tokens
    async with cold:
        arms = {
            "replica": await w.run_ops(ops, forced),
            "replica2": await w.run_ops(ops, forced),
            "ref": await w.run_ops(one_stream, forced),
            "ref2": await w.run_ops(one_stream, forced),
        }
    exact = judge_exact(rec.logits, arms["replica"], arms["replica2"], eps=a.eps)
    envelope = judge_envelope(
        rec.logits, arms["ref"], arms["ref2"], arms["replica"], eps=a.eps
    )
    out.update({"exact": exact, "envelope": envelope})
    verdict = exact if exact["status"] != PASSED else envelope
    put_back = unreasoned_only(subject["turns"]) if as_decoded else None
    unmeasured = rollback_unmeasured(
        moved, len(subject["turns"]), drops, expect_restore=put_back is None
    )
    if not unmeasured and drafted:
        unmeasured = drafted_fault(out["drafting"], subject["turns"])
    if unmeasured:
        verdict = {"status": FAILED, "why": unmeasured}
    elif exact["status"] == PASSED and envelope["status"] == PASSED:
        verdict = {
            "status": PASSED,
            "why": f"{exact['why']}; against one cold stream {envelope['why']}",
        }
    if put_back is not None:
        out["put_back"] = put_back
        verdict = {
            **verdict,
            "why": f"{verdict['why']}; the put-back {put_back['status']}: {put_back['why']}",
        }
    out["subject_verdict"] = verdict
    out["seeded"] = {}
    if getattr(a, "self_test", False):
        at = int(subject["turns"][0]["seat_after"]) - head
        for kind in SEEDS:
            seeded = seed_ops(ops, at, kind, **seed_material(w, kind, ops, at))
            async with w.drafting_off() if drafted else contextlib.nullcontext():
                wrong = await w.run_ops(seeded, forced)
                wrong2 = await w.run_ops(seeded, forced)
            got = judge_exact(rec.logits, wrong, wrong2, eps=a.eps)
            # would the one-stream check alone have seen a session whose state was this wrong one?
            got["one_stream_alone"] = judge_envelope(
                wrong, arms["ref"], arms["ref2"], arms["replica"], eps=a.eps
            )["status"]
            out["seeded"][kind] = got
    return out


#: The drafted comparison of the stream gate's session arm (onboarding/stream_gate.py --drafted).
DRAFTED_TOKENS = (
    "Drafted against undrafted (lane d-draft, 2026-12-15): the same session (--efforts' answered turns, then the "
    "probe), every turn greedy through the tap, four times on one loaded model: undrafted twice (the floor: two runs "
    "in the same shapes), drafted with each turn forced to the undrafted run's tokens, and drafted free. A verify "
    "step decodes a block's rows in one batch, so drafted logits are not the undrafted ones bit for bit (another "
    "kernel shape); what must hold is the token: at every position where the undrafted top-two margin is at least "
    "--eps, the drafted argmax is the undrafted token. The free run's token streams are compared too; where they "
    "part, the undrafted margin there is reported, and it must be under --eps"
)


def judge_drafted(
    undrafted: Sequence[dict],
    again: Sequence[dict],
    drafted: Sequence[dict],
    free: Sequence[dict],
    *,
    eps: float,
) -> dict:
    """DRAFTED_TOKENS's verdict over four tapped sessions (Worker.tapped_session: per turn its tokens and compact
    rows): ``again`` repeats ``undrafted`` (the floor), ``drafted`` is forced to ``undrafted``'s tokens and read at
    its top ids, ``free`` drafts greedily."""
    import numpy as np

    floor = {
        "positions": 0,
        "tokens_equal": True,
        "bit_identical": True,
        "topk_max_abs": 0.0,
    }
    for x, y in zip(undrafted, again):
        floor["tokens_equal"] &= x["tokens"] == y["tokens"]
        for rx, ry in zip(x["rows"], y["rows"]):
            floor["positions"] += 1
            same_ids = np.array_equal(rx["top_ids"], ry["top_ids"])
            floor["bit_identical"] &= same_ids and np.array_equal(
                rx["top_vals"], ry["top_vals"]
            )
            if same_ids:
                d = float(np.max(np.abs(rx["top_vals"] - ry["top_vals"])))
                floor["topk_max_abs"] = max(floor["topk_max_abs"], d)
    floor["bit_identical"] &= floor["tokens_equal"]
    got = {"positions": 0, "compared": 0, "agree": 0, "identical_rows": 0, "topk_max_abs": 0.0,
           "flips": [], "near_tie_flips": []}  # fmt: skip
    worst: list = (
        []
    )  # per position: (top-K max |dlogit|, turn, position, its rank, the two rows)
    for t, (x, d) in enumerate(zip(undrafted, drafted)):
        if d["tokens"] != x["tokens"]:
            return {"status": FAILED, "floor": floor, "forced": got,
                    "why": f"turn {t + 1}: the drafted session did not take the undrafted tokens it was forced to"}  # fmt: skip
        for k, (rx, rd) in enumerate(zip(x["rows"], d["rows"])):
            got["positions"] += 1
            got["identical_rows"] += int(np.array_equal(rd["at_ref"], rx["top_vals"]))
            diff = np.abs(rd["at_ref"] - rx["top_vals"])
            worst.append((float(diff.max()), t + 1, k, int(diff.argmax()), rx, rd))
            same = rd["argmax"] == rx["argmax"]
            where = {"turn": t + 1, "position": k, "margin": round(rx["margin"], 4)}
            if rx["margin"] >= eps:
                got["compared"] += 1
                got["agree"] += int(same)
                if not same:
                    got["flips"].append(where)
            elif not same:
                got["near_tie_flips"].append(where)
    if worst:
        per = np.array([w[0] for w in worst])
        got["topk_max_abs"] = float(per.max())
        got["topk_abs_quantiles"] = {
            q: round(float(np.quantile(per, v)), 4)
            for q, v in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99))
        }
        d, t, k, rank, rx, rd = max(worst, key=lambda w: w[0])
        got["worst"] = {
            "turn": t,
            "position": k,
            "rank": rank,
            "undrafted_top1": round(float(rx["top_vals"][0]), 3),
            "undrafted_there": round(float(rx["top_vals"][rank]), 3),
            "drafted_there": round(float(rd["at_ref"][rank]), 3),
            "margin": round(rx["margin"], 4),
        }
    part = None
    for t, (x, f) in enumerate(zip(undrafted, free)):
        if f["tokens"] != x["tokens"]:
            k = next((i for i, (p, q) in enumerate(zip(x["tokens"], f["tokens"])) if p != q),
                     min(len(x["tokens"]), len(f["tokens"])))  # fmt: skip
            margin = x["rows"][k]["margin"] if k < len(x["rows"]) else None
            part = {"turn": t + 1, "position": k, "margin": margin}
            break
    out = {"floor": floor, "forced": got, "free_parted": part, "eps": eps}
    figures = (
        f"{got['agree']}/{got['compared']} clear-margin positions take the undrafted token, "
        f"{got['identical_rows']}/{got['positions']} rows bit-identical, top-{TOP_K} max |dlogit| "
        f"{got['topk_max_abs']:.3g}, {len(got['near_tie_flips'])} near-tie flip(s)"
    )
    floor_line = (
        f"the floor (two undrafted sessions, {floor['positions']} positions) "
        + (
            "bit-identical"
            if floor["bit_identical"]
            else f"top-{TOP_K} max |dlogit| {floor['topk_max_abs']:.3g}"
        )
    )
    if not floor["tokens_equal"]:
        return {**out, "status": FAILED, "why": "two undrafted sessions wrote different tokens: this box does not "
                "reproduce a session, so a drafted one cannot be held to it"}  # fmt: skip
    if got["positions"] < MIN_POSITIONS:
        return {
            **out,
            "status": FAILED,
            "why": f"fewer than {MIN_POSITIONS} positions to compare ({got['positions']})",
        }
    if got["flips"]:
        return {**out, "status": FAILED, "why": f"the drafted argmax left the undrafted token at {len(got['flips'])} "
                f"position(s) with a margin of at least {eps} (first: {got['flips'][0]}); {figures}; {floor_line}"}  # fmt: skip
    if part is not None and (part["margin"] is None or part["margin"] >= eps):
        return {**out, "status": FAILED, "why": f"the free drafted session parted from the undrafted one at {part} "
                f"(not a near tie); {figures}; {floor_line}"}  # fmt: skip
    free_line = (
        "the free drafted session wrote the same tokens in every turn"
        if part is None
        else f"the free drafted session parted at a near tie ({part})"
    )
    return {**out, "status": PASSED, "why": f"{figures}; {free_line}; {floor_line}"}


async def drafted_against_undrafted(w: Worker, *, probe_tokens: int) -> dict:
    """DRAFTED_TOKENS on ``w``'s loaded config (NOT RUN when it does not draft): the four sessions and
    judge_drafted, with the drafter's and the turn checkpoints' counters over the two drafted sessions.
    """
    efforts = w.a.efforts
    if w.drafter() is None:
        return {
            "status": NOT_RUN,
            "why": "the config does not draft (no speculative_type, or the drafter is off)",
        }
    async with w.drafting_off():
        undrafted = await w.tapped_session(efforts, probe_tokens=probe_tokens)
        again = await w.tapped_session(efforts, probe_tokens=probe_tokens)
    before = w.health()
    drafted = await w.tapped_session(
        efforts,
        probe_tokens=probe_tokens,
        forced=[t["tokens"] for t in undrafted],
        refs=[[r["top_ids"] for r in t["rows"]] for t in undrafted],
    )
    free = await w.tapped_session(efforts, probe_tokens=probe_tokens)
    after = w.health()
    out = judge_drafted(undrafted, again, drafted, free, eps=w.a.eps)
    out.update(
        what=DRAFTED_TOKENS,
        efforts=list(efforts),
        turn_tokens=[len(t["tokens"]) for t in undrafted],
        drafting=drafted_deltas(before, after),
        checkpoints=counter_deltas(before, after),
    )
    if out["status"] == PASSED and not out["drafting"]["drafter_drafted"]:
        out.update(
            status=FAILED, why=f"the drafted sessions drafted nothing; {out['why']}"
        )
    return out


def seed_material(w: Worker, kind: str, ops: Sequence, at: int) -> dict:
    """What seed ``kind`` puts in: a plain-text token other than the one it replaces ("token"), or turn 1's
    reasoning in the family's own framing ("kept": the think tags of an inline-tag family, the reasoning channel's
    message of a channel family, plain text otherwise)."""
    if kind == "token":
        payload = next(p for k, s, p in ops if k in ("feed", "probe") and s == at and p)
        old = payload[min(1, len(payload) - 1)]
        for word in (" banana", " apple"):
            tok = w.tokenize(word)[-1]
            if tok != old:
                return {"token": tok}
        raise ValueError("no seed token differs from the one it replaces")
    from formats.renderer import join_segments

    t = w.renderer().s.thinking
    if t.style == "inline_tags" and t.open_tag and t.close_tag:
        text = f"{t.open_tag}{SEED_REASONING}{t.close_tag}"
    elif t.style == "channel" and t.channel_name:
        text = join_segments(
            w.renderer().render_message_segments(
                "assistant", SEED_REASONING, channel=t.channel_name
            )
        )
    else:
        text = SEED_REASONING
    return {"span": w.tokenize(text)}


def grafts_heads(w: Any) -> bool:
    """Whether the session grafts a head per effort (session_manager's turn start: a resident session on a backend
    with reasoning_head_swap installs at turn 0 and splices after), so the replica must too.
    """
    backend = getattr(w, "backend", None)
    return bool(
        getattr(backend, "_resident_active", False)
        and getattr(backend, "_reasoning_head_swap", False)
    )


#: What (b) measures on a config whose sessions swap reasoning heads (model.reasoning_head_swap on the restricted
#: profile, 2026-12-16): the session's state against cold seats that run on the head the session ran on. A turn-0
#: install forks a level's head whole, so a session that kept that head is a cold prefill of its history on it, and
#: the replica and the one-stream reference take that head first (replica_ops / one_stream_ops ``start_head``). A
#: session whose head MOVED mid-way is not: a stale-body splice puts the new head under a body decoded under the old
#: one (by design, dev/effort_line/HYBRID_CHECK.md), a replay (a pending ring cut) or a scrubbed failed splice reads
#: the history again in other shapes. Counted from health (installs, splices, replays, failed copies); for such a
#: session (b) is NOT RUN with that reason, never passed or failed on it, unless a restore, a draft cut or the
#: drafter failed (FAILED). Run --efforts whose points share one head line to measure (b) on a swap config.
SESSION_HEAD = (
    "a config that swaps reasoning heads: the cold seats take the head the session ran on (its turn-0 install), and a "
    "session whose head moved mid-way (a splice, a replay, a failed splice copy) is not judged by (b)"
)


def head_deltas(before: dict, after: dict) -> dict:
    """How far the reasoning head swap's counters (Worker.health: the backend's REASONING_HEAD_HEALTH) moved."""
    keys = sorted(
        k for k in set(before) | set(after) if k.startswith("reasoning_head_")
    )
    return {k: (after.get(k) or 0) - (before.get(k) or 0) for k in keys}


def head_moved(heads: dict) -> Optional[str]:
    """Why (b) does not judge a session whose head moved mid-way (SESSION_HEAD), or None."""
    splices = heads.get("reasoning_head_splices") or 0
    replays = heads.get("reasoning_head_replays") or 0
    failed = heads.get("reasoning_head_kept_copy_failed") or 0
    if not (splices or replays or failed):
        return None
    return (
        f"the session's head moved mid-way ({splices} splice(s), {replays} replay(s), {failed} failed splice "
        "copy(ies)): a spliced seat holds a body decoded under another head, by design not a cold prefill of its "
        "history, and a replayed or scrubbed one read its history again in other shapes, so (b) does not judge it. "
        "Run --efforts whose points share one head line to measure (b) on this config"
    )


def counter_deltas(before: dict, after: dict) -> dict:
    """How far each turn-checkpoint counter moved between two health readings."""
    keys = (
        "checkpoint_captures",
        "checkpoint_restores",
        "checkpoint_restore_failures",
        "checkpoint_drops",
    )
    return {k: (after.get(k) or 0) - (before.get(k) or 0) for k in keys}


def rollback_unmeasured(
    moved: dict, turns: int, drops: bool, *, expect_restore: bool = True
) -> Optional[str]:
    """Why a drop family's subject is not what the state arm measures, or None: every answered turn took its
    checkpoint, and at least one was put back (a turn whose decoded tail already is the template's form is not cut;
    its checkpoint is dropped). ``expect_restore`` False: a config that keeps its unreasoned turns and a subject
    with no turn that reasoned, whose put-back part is NOT RUN (unreasoned_only). A failed restore is never right.
    """
    if moved.get("checkpoint_restore_failures"):
        return f"{moved['checkpoint_restore_failures']} checkpoint restore(s) failed during the subject's turns"
    if not drops:
        return None
    if (moved.get("checkpoint_captures") or 0) < turns:
        return (
            f"only {moved.get('checkpoint_captures') or 0} of {turns} turns took a checkpoint "
            "(checkpoint_captures): the subject's turns were not put back"
        )
    if expect_restore and not moved.get("checkpoint_restores"):
        return (
            "no turn was put back (checkpoint_restores 0): the arm measured no rollback"
        )
    return None


def combine_state(
    identity: dict, subject: dict, drafted: Optional[dict] = None
) -> dict:
    """The state arm's status from (a) and (b), and DRAFTED's when it ran: FAILED when any failed; NOT RUN when (b)
    (or the drafted part) did not judge its session (SESSION_HEAD: the head moved mid-way); else PASSED, (a) passed or
    unable to apply (NOT RUN: no spare on a keep family)."""
    parts = {"a": identity, "b": subject}
    if drafted is not None:
        parts["drafted"] = drafted
    if any(p["status"] == FAILED for p in parts.values()):
        status = FAILED
    elif subject["status"] == NOT_RUN or (drafted or {}).get("status") == NOT_RUN:
        status = NOT_RUN
    else:
        status = PASSED
    why = "; ".join(
        f"({k}) {'' if p['status'] == PASSED else p['status'] + ': '}{p['why']}"
        for k, p in parts.items()
    )
    return {"status": status, "why": why}


def worker_main(a) -> None:
    """The worker process: boot the config's model, run the asked arms, write their record to --out."""
    os.chdir(LLMVP)
    config = _load_config(a)
    template = read_chat_template(str(config.model.path))
    tokens = {"bos_token": template["bos_token"], "eos_token": template["eos_token"]}
    out: dict = {"config": a.config, "arms": {}}

    async def run() -> None:
        w = Worker(a, config)
        t0 = time.monotonic()
        await w.boot()
        out["boot_s"] = round(time.monotonic() - t0, 1)
        for arm in a.arms:
            try:
                if arm == "stream":
                    out["arms"]["stream"] = await stream_arm(
                        w, template["source"], tokens
                    )
                elif arm == "state":
                    out["arms"]["state"] = await state_arm(w)
                elif arm == "unreasoned":
                    out["arms"]["unreasoned"] = await unreasoned_arm(w)
            # one arm's crash is that arm's FAILED
            except Exception as exc:  # noqa: BLE001
                import traceback

                out["arms"][arm] = {
                    "status": FAILED,
                    "why": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-4000:],
                }
        await w.backend.shutdown()

    asyncio.run(run())
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("done", flush=True)
    os._exit(0)  # skip native finalizers


# ── the parent: arguments, arms, report ───────────────────────────────────────


def _kv(item: str) -> tuple:
    import yaml

    key, sep, value = item.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(
            f"{item!r}: expected NAME=VALUE (a YAML value)"
        )
    return key, yaml.safe_load(value)


def _arms(text: str) -> tuple:
    arms = tuple(x.strip() for x in text.split(",") if x.strip())
    bad = [x for x in arms if x not in ARMS]
    if bad or not arms:
        raise argparse.ArgumentTypeError(
            f"--arms {text!r}: each one of {', '.join(ARMS)}"
        )
    return arms


def _efforts(text: str) -> tuple:
    try:
        efforts = tuple(int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--efforts {text!r}: integers 0-100, comma-separated"
        ) from None
    if len(efforts) != len(SESSION_ASKS) or any(not 0 <= e <= 100 for e in efforts):
        raise argparse.ArgumentTypeError(
            f"--efforts {text!r}: {len(SESSION_ASKS)} efforts, one per answered turn, each 0-100"
        )
    return efforts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=f"llmvp.py {FLAG}",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument(
        "--config", help="the config whose model is gated (a configs/ name)"
    )
    ap.add_argument(
        "--arms",
        type=_arms,
        default=DEFAULT_ARMS,
        help=f"comma-separated, from {', '.join(ARMS)} (default {','.join(DEFAULT_ARMS)})",
    )
    ap.add_argument(
        "--template",
        type=Path,
        help="verdict over this .jinja instead of the config's GGUF header (with --family, no config)",
    )
    ap.add_argument(
        "--family", help="the format family for --template without --config"
    )
    ap.add_argument(
        "--template-kwarg",
        type=_kv,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a template variable for the renders (a YAML value; the thinking switch is set from the "
        "turn's effort)",
    )
    ap.add_argument(
        "--efforts",
        type=_efforts,
        default=(100, 0, 100),
        help="the efforts of the stream and state arms' three answered turns (default 100,0,100); the "
        "probe turn runs at the last",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="each answered turn's budget (stream, state)",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="the state arm's own test: (b) on the session, then on each seeded wrong state (a history token "
        "changed; turn 1's reasoning kept), which it must FAIL (implies --arms state)",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=0.5,
        help="state (b): the top-two margin below which an argmax flip is a near tie (default 0.5)",
    )
    ap.add_argument(
        "--bundle", help="the ouro_llama bundle (default: the config's / the machine's)"
    )
    ap.add_argument(
        "--set",
        action="append",
        help="override a resolved config key: --set model.n_ctx=16384",
    )
    ap.add_argument(
        "--url",
        help="cost: the running server's GraphQL URL (http://127.0.0.1:8008/graphql)",
    )
    ap.add_argument(
        "--effort",
        type=int,
        default=None,
        help="cost: the session's effort (default: the server's); unreasoned: its sessions' effort (default 0)",
    )
    ap.add_argument(
        "--turns",
        type=int,
        default=len(COST_TASKS),
        help="cost, unreasoned: how many of the 24 tasks",
    )
    ap.add_argument(
        "--cost-max-tokens",
        type=int,
        default=8192,
        help="cost, unreasoned: each turn's budget",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="cost: default the server's own sampling; unreasoned: default the config's temperature_default",
    )
    ap.add_argument(
        "--runs",
        type=int,
        default=3,
        help="unreasoned: sessions each way (default 3)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=UNREASONED_SEED,
        help=f"unreasoned: the base seed; run i of each value samples with it + i (default {UNREASONED_SEED})",
    )
    ap.add_argument("--label", default="", help="cost: the record's label")
    ap.add_argument(
        "--server-log",
        type=Path,
        help="cost: the server's log, for the spare band's boot line",
    )
    ap.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        metavar="RECORD",
        help="BEFORE [AFTER]: compare two cost records (with one, against this run's cost arm)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="the record (default ~/tmp/llmvp_onboarding/session_history_gate/"
        "<config>_<stamp>.json)",
    )
    return ap


def check_args(a) -> Optional[str]:
    """What is wrong with the arguments, or None."""
    if a.worker:
        return None
    if a.compare and len(a.compare) > 2:
        return "--compare takes BEFORE [AFTER]"
    only_compare = a.compare and len(a.compare) == 2
    if only_compare:
        return None
    if a.self_test and (not a.config or a.arms not in (DEFAULT_ARMS, ("state",))):
        return "--self-test runs the state arm on --config's model: give --config, and no other --arms"
    if a.template and not (a.config or a.family):
        return "--template needs --family (or --config)"
    if a.runs < 1:
        return f"--runs {a.runs}: the unreasoned arm runs at least one session each way"
    if not (0 <= a.seed and a.seed + a.runs <= 2**32 - 1):
        return f"--seed {a.seed}: a sampler seed is 0 to 2^32 - 2 (2^32 - 1 draws a random one), for every run"
    if not a.config and not (a.template and a.family):
        return (
            "--config is required (or --template with --family for the verdict alone)"
        )
    if not a.config and set(a.arms) - {"verdict"}:
        return f"{', '.join(sorted(set(a.arms) - {'verdict'}))} need(s) --config: a model to run"
    if a.compare and "cost" not in a.arms:
        return "--compare with one record compares it against this run's cost arm: add cost to --arms"
    local = a.url and re.match(r"https?://(127\.0\.0\.1|localhost|\[::1\])[:/]", a.url)
    if local and set(a.arms) & set(WORKER_ARMS):
        return (
            f"a server at {a.url} holds this machine's cards, which the {'/'.join(WORKER_ARMS)} arms load "
            "the model onto: run --arms cost --url and those arms in two commands"
        )
    return None


def _status_line(arm: str, res: Optional[dict]) -> str:
    if res is None:
        return f"  {arm:<8} {NOT_RUN:<8} not asked (--arms)"
    return f"  {arm:<8} {res['status']:<8} {res['why']}"


def summary_lines(config: str, results: dict) -> list:
    """The gate's last lines: per arm, PASSED / FAILED / NOT RUN and why."""
    return [f"{FLAG} {config}"] + [_status_line(arm, results.get(arm)) for arm in ARMS]


def exit_status(results: dict) -> int:
    return 1 if any((r or {}).get("status") == FAILED for r in results.values()) else 0


def _default_out(config: str) -> Path:
    return OUT_DIR / f"{config}_{dt.datetime.now():%Y%m%d_%H%M%S}.json"


def main() -> int:
    a = build_parser().parse_args()
    if a.worker:
        worker_main(a)
        return 0
    err = check_args(a)
    if err:
        print(f"{FLAG}: {err}", file=sys.stderr)
        return 2
    if a.self_test:
        a.arms = ("state",)
    if a.compare and len(a.compare) == 2:
        cmp = compare_records(*(json.loads(p.read_text()) for p in a.compare))
        print("\n".join(["# " + ln for ln in cmp["lines"]] + turn_table(cmp)))
        return 0
    sys.path.insert(0, str(LLMVP))
    name = a.config or f"{a.family}-{a.template.stem}"
    out = Path(a.out).expanduser() if a.out else _default_out(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    record: dict = {
        "gate": FLAG,
        "config": a.config,
        "when": dt.datetime.now().isoformat(timespec="seconds"),
        "arms": {},
    }
    config = None
    if a.config:
        from core.config import drops_prior_reasoning, load_named_config

        config = load_named_config(a.config)
        record.update(
            {
                "family": config.model.family,
                "model": str(config.model.path),
                "profile": "restricted" if config.restricted_profile else "full",
                "drops_prior_reasoning": drops_prior_reasoning(config.model),
                "thinking_available": config.model.thinking_available,
            }
        )
    extra = dict(a.template_kwarg)
    if "verdict" in a.arms:
        try:
            if a.template:
                src, tokens = a.template.read_text(encoding="utf-8"), {}
                record["template"] = str(a.template)
            else:
                t = read_chat_template(str(config.model.path))
                src, tokens = t["source"], {
                    "bos_token": t["bos_token"],
                    "eos_token": t["eos_token"],
                }
                record["template"] = f"{config.model.path} (tokenizer.chat_template)"
            family = a.family or config.model.family
            results["verdict"] = verdict_arm(
                src=src, family=family, tokens=tokens, extra=extra
            )
            if config is not None and not config.model.thinking_available:
                results["verdict"]["lines"].append(
                    "NOTE: this model cannot think (thinking_available: false): its sessions keep every turn, "
                    "whatever the family states"
                )
        # an unreadable header or template fails this arm, loudly
        except Exception as exc:  # noqa: BLE001
            results["verdict"] = {
                "status": FAILED,
                "why": f"{type(exc).__name__}: {exc}",
                "lines": [],
            }
    wanted = [x for x in WORKER_ARMS if x in a.arms]
    if wanted:
        results.update(run_worker_arms(a, wanted, out))
    if "cost" in a.arms:
        if not a.url:
            results["cost"] = {
                "status": NOT_RUN,
                "why": "it runs against a running server: --url (with the "
                "config's server up and the cards' other users stopped)",
            }
        else:
            try:
                cost = run_cost(
                    a.url,
                    effort=a.effort,
                    turns=a.turns,
                    max_tokens=a.cost_max_tokens,
                    temperature=a.temperature,
                    label=a.label or f"{name} effort {a.effort}",
                    server_log=a.server_log,
                )
            # the arm fails, the record of the others is still written
            except Exception as exc:  # noqa: BLE001
                cost = None
                results["cost"] = {
                    "status": FAILED,
                    "why": f"{type(exc).__name__}: {exc}",
                }
            if cost is not None:
                results["cost"] = {**judge_cost(cost), **cost}
            if cost is not None and a.compare:
                cmp = compare_records(json.loads(a.compare[0].read_text()), cost)
                results["cost"]["compare"] = cmp
                results["cost"]["lines"] += [
                    "# " + ln for ln in cmp["lines"]
                ] + turn_table(cmp)
    for arm, res in results.items():
        record["arms"][arm] = res
        for ln in res.get("lines") or []:
            print(f"[{arm}] {ln}")
    out.write_text(json.dumps(record, indent=1, default=str))
    print("\n".join(summary_lines(name, results)))
    print(f"record: {out}")
    return exit_status(results)


def worker_cmd(a, arms: Sequence[str], rec: Path) -> list:
    """The worker's command line: this file, --worker, the arms and everything they read."""
    cmd = [
        PYTHON,
        "-u",
        __file__,
        "--worker",
        "--config",
        a.config,
        "--arms",
        ",".join(arms),
        "--efforts",
        ",".join(str(e) for e in a.efforts),
        "--max-tokens",
        str(a.max_tokens),
        "--eps",
        str(a.eps),
        "--runs",
        str(a.runs),
        "--seed",
        str(a.seed),
        "--turns",
        str(a.turns),
        "--cost-max-tokens",
        str(a.cost_max_tokens),
        "--out",
        str(rec),
    ]
    if a.effort is not None:
        cmd += ["--effort", str(a.effort)]
    if a.temperature is not None:
        cmd += ["--temperature", str(a.temperature)]
    if a.self_test:
        cmd.append("--self-test")
    if a.bundle:
        cmd += ["--bundle", a.bundle]
    for item in a.set or []:
        cmd += ["--set", item]
    for key, value in a.template_kwarg:
        cmd += ["--template-kwarg", f"{key}={json.dumps(value)}"]
    return cmd


def run_worker_arms(a, arms: Sequence[str], out: Path) -> dict:
    """The GPU arms in one worker process (one model per process); each arm's result, or each arm FAILED with the
    worker's log when the worker died."""
    rec = out.with_suffix(".worker.json")
    log = out.with_suffix(".worker.log")
    print(f"== worker ({', '.join(arms)}): {a.config}; log {log}", flush=True)
    rc = run_worker(worker_cmd(a, arms, rec), log, REPO, worker_env())
    if rc != 0 or not rec.exists():
        why = f"the worker exited {rc} without a record; see {log}"
        return {arm: {"status": FAILED, "why": why} for arm in arms}
    got = json.loads(rec.read_text())
    return {
        arm: got["arms"].get(arm)
        or {"status": FAILED, "why": "the worker wrote nothing for it"}
        for arm in arms
    }


if __name__ == "__main__":
    sys.exit(main())
