"""Think-shut: the reasoning close tag cannot be sampled while no thought is open.

WHY (Qwen 3.8 27B, 2026-11-27). With its thinking off (the think prefilled
closed, ``<think>\\n\\n</think>\\n\\n``) the model still writes ``</think>``
now and then: in five or six of 175 answers of a rules assistant, each of
three runs, raw text read. What it wrote before the mark was its answer, or
its tool call, and after the mark it answered again:

    {answer}\\n</think>\\n\\n{the answer again}
    {a card lookup}\\n</think>\\n\\n{"I couldn't find that card"}

The tool loops read both sides of such a mark apart
(core/inference.py, _unopened_think_close), but the second writing is still
generated: the stream stays open, and the seat busy, about twice as long. With
the token banned for a whole run (a config's ``generation.logit_bias``), the
same 175 questions drew no mark, nothing written twice, and nothing else
changed.

A config's ``logit_bias`` is the wrong home for that ban. It is a token id
written into a config, and a thinking variant that inherits it is silently
unable to end its thoughts (the laguna-s-2.1-apex note in core/config.py is
about exactly this). So the ban is CONDITIONAL, and decided per request from
what the request's own generation prompt says:

  * it engages only when the prompt opens no thought
    (``FormatRenderer.think_shut``): a thinking-off config, a gate-closed
    level, a think prefilled closed. A prompt that prefills the opener never
    sees it, whatever its config inherits;
  * within the stream it lifts when the model opens a thought itself and
    comes back when that thought is closed, so a model that thinks unasked
    can still end its thought.

It acts at no step where the close tag was not going to be sampled.

MECHANISM. A ``CustomSampler`` in the llama sampler chain, the seam
inference/think_hold.py uses: in ``apply`` the close tag's logit is forced to
-1e30 while no thought is open; ``accept`` watches for the opener and the
closer. One instance per stream: whether a thought is open is stream state.

ACTIVATION. Driven by the family spec (``thinking.ban_unopened_close``): a
family is given it once the behaviour has been seen on it. Both tags must be
single tokens (a banned fragment would corrupt ordinary text, and an opener
that cannot be seen being sampled could never lift the ban).
"""

from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger("llm-mvp")

# Effectively -inf without risking NaN arithmetic in downstream samplers.
_BAN_LOGIT = -1e30


class ThinkShut:
    """Whether a thought is open in one stream, by the tokens it accepted.

    The whole of the rule, apart from any sampler binding, so that both
    sampling paths (and the tests) use the same few lines.
    """

    def __init__(self, close_token_id: int, open_token_id: int):
        self.close_token_id = int(close_token_id)
        self.open_token_id = int(open_token_id)
        self.open = False

    def banned(self) -> bool:
        """The close tag may not be sampled now."""
        return not self.open

    def accept(self, token: int) -> None:
        token = int(token)
        if token == self.open_token_id:
            self.open = True
        elif token == self.close_token_id:
            self.open = False

    def reset(self) -> None:
        self.open = False


class ThinkShutSampler:
    """Ban ``close_token_id`` while the stream has no thought open.

    Thin composition over llama_cpp's CustomSampler (imported lazily so the
    module stays importable without the binding, e.g. in unit tests that
    drive ``_apply``/``_accept`` directly).
    """

    def __init__(self, close_token_id: int, open_token_id: int):
        self.state = ThinkShut(close_token_id, open_token_id)
        self._custom = None  # built on demand by as_custom_sampler()

    # ── chain callbacks (also unit-testable directly) ─────────────────
    def _apply(self, token_data_array) -> None:
        if not self.state.banned():
            return
        data = token_data_array.data
        size = int(token_data_array.size)
        close = self.state.close_token_id
        # This runs at EVERY step of the stream, not for a first few tokens,
        # so it must not walk the vocabulary each time. Until a sampler has
        # sorted or cut the candidates they stand in vocabulary order (this
        # one sits before the truncators), and the token is at its own index:
        # the shortcut llama.cpp's own logit-bias sampler takes.
        if close < size and int(data[close].id) == close:
            data[close].logit = _BAN_LOGIT
            return
        for i in range(size):
            if int(data[i].id) == close:
                data[i].logit = _BAN_LOGIT
                break

    def _accept(self, token: int) -> None:
        self.state.accept(token)

    def _reset(self) -> None:
        self.state.reset()

    def as_custom_sampler(self):
        """The llama_cpp CustomSampler wrapping this instance's callbacks."""
        if self._custom is None:
            from llama_cpp._internals import CustomSampler

            self._custom = CustomSampler(
                apply_func=self._apply,
                accept_func=self._accept,
                reset_func=self._reset,
                name="think-shut",
            )
        return self._custom


def logits_processor(close_token_id: int, open_token_id: int):
    """The same rule as a ``Llama.generate`` logits processor (the pool path).

    A processor is not told which token was accepted, only handed the ids so
    far: the last of them is the token sampled at the step before. At the
    first step that is the prompt's last token, which is neither tag when
    this engages (the prompt opened no thought, and a think it closed is
    closed either way).
    """
    state = ThinkShut(close_token_id, open_token_id)

    def _think_shut_processor(input_ids, scores):
        if len(input_ids):
            state.accept(int(input_ids[-1]))
        if state.banned():
            scores[state.close_token_id] = _BAN_LOGIT
        return scores

    return _think_shut_processor


def resolve_think_shut_kwargs(
    renderer, tokenizer, reasoning: Optional[str]
) -> Optional[dict]:
    """The request-level think_shut payload, or None.

    Asks the renderer whether THIS request's generation prompt opens no
    thought on a family that declares the ban (``FormatRenderer.think_shut``),
    then resolves both tags to single token ids. Tags of several tokens are
    refused loudly.
    """
    shut = getattr(renderer, "think_shut", None)
    if shut is None:
        return None
    resolved = renderer.think_shut(reasoning=reasoning)
    if not resolved:
        return None
    close_tag, open_tag = resolved
    try:
        from inference.tokenizer import tokenize_text

        close_ids = tokenize_text(tokenizer, close_tag, special=True)
        open_ids = tokenize_text(tokenizer, open_tag, special=True)
    except Exception:  # noqa: BLE001 — a ban must never break a request
        log.warning("think_shut: tag tokenization failed", exc_info=True)
        return None
    if len(close_ids) != 1 or len(open_ids) != 1:
        log.warning(
            "think_shut refused: %r is %d tokens and %r is %d (need exactly 1 each)",
            close_tag,
            len(close_ids),
            open_tag,
            len(open_ids),
        )
        return None
    if int(close_ids[0]) == int(open_ids[0]):
        log.warning("think_shut refused: %r and %r are one token", close_tag, open_tag)
        return None
    return {"close_id": int(close_ids[0]), "open_id": int(open_ids[0])}
