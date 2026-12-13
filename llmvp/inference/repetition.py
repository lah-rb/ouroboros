#!/usr/bin/env python3
"""
Repetition Guard

Token-level degenerate-repetition detector for the generation loop.

Motivation: some models (notably Gemma-4 31b-dense, see google-deepmind/gemma#622
and ollama#15502) collapse into token-level repetition — a single token, or a
short 2-8 token cycle, repeated until ``max_tokens`` is exhausted. On a slow
dense model that is a ~1 hour hang. ``repeat_penalty`` is confirmed ineffective
upstream, so we detect the collapse directly in the generation loop and abort the
turn with :class:`DegenerateGenerationError`, which the session/agent layers turn
into a clean, fast failure (cancel + purge KV + route to mission_control).

The detector is O(1) per token and intentionally conservative: thresholds are set
high enough that legitimate repetition (indentation, ``====`` rules, repeated code
lines — whose token *content* varies) does not trip it. Only an exact identical
token repeated ``max_run`` times, or an exact length-``p`` block repeated
``min_cycle_reps`` times back-to-back, is treated as degenerate.
"""

import re
from typing import Any, Callable, FrozenSet, List, Optional, Tuple

from core.errors import DEGENERATE, CodedError

#: EMPTY TABLE CELLS repeat legitimately: a row of a wide table is ``<td></td>``
#: a dozen times over, an exact 4-token cycle. On 2026-10-02 the guard aborted
#: three table transcriptions (a muse table-triage read, two curate turns that
#: rebuilt an HTML table while reasoning) at "cycle period 4 x 12". A cycle
#: whose every token is bare table markup must repeat this many times instead
#: -- more cells than any printed table row has, since ``</tr><tr>`` breaks
#: the cycle at every row, while a markup loop still dies in a few hundred
#: tokens.
DEFAULT_MARKUP_CYCLE_REPS = 64
#: A token is BARE TABLE MARKUP when its text is cell punctuation with only
#: the tag letters of td/th/tr and whitespace around it -- the pieces of
#: ``<td></td>``, ``<th></th>`` and markdown's ``| |`` / ``|---|:-:|`` rows --
#: or a bare tag name. Any content (a digit, a word) puts the cycle back
#: under the normal threshold, and so does whitespace alone: a whitespace
#: loop is a real degeneration. Whitespace BESIDE markup is a table, though:
#: a markdown row of empty cells is ``" |"`` + ``"  "`` repeated, and two
#: translate turns that wrote one while reasoning died at "cycle period 2 x
#: 12" (2026-10-03) -- so a block of markup and whitespace tokens with at
#: least one markup token gets the allowance too.
_MARKUP_PIECE = re.compile(r"[\s<>/|:\-tdhr]+")
_MARKUP_PUNCT = re.compile(r"[<>/|\-]")
_TAG_NAMES = frozenset({"td", "th", "tr"})


def is_markup_piece(piece: str) -> bool:
    """True for the text of a bare-table-markup token (see _MARKUP_PIECE)."""
    if not piece or _MARKUP_PIECE.fullmatch(piece) is None:
        return False
    return _MARKUP_PUNCT.search(piece) is not None or piece.strip() in _TAG_NAMES


def table_token_classes(
    n_vocab: int, piece: Callable[[int], str]
) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """(bare-table-markup ids, whitespace-only ids) in one vocab scan.
    ``piece`` maps an id to its text; an id it cannot render is skipped."""
    markup, space = set(), set()
    for tid in range(n_vocab):
        try:
            text = piece(tid)
        except Exception:  # noqa: BLE001 — control/byte tokens
            continue
        if is_markup_piece(text):
            markup.add(tid)
        elif text and not text.strip():
            space.add(tid)
    return frozenset(markup), frozenset(space)


class DegenerateGenerationError(CodedError, RuntimeError):
    """Raised when the generation loop detects degenerate token repetition (or a
    detokenization failure on a degenerate token stream).

    Subclasses ``RuntimeError`` so the existing broad ``except Exception`` in the
    GraphQL/effects layer surfaces it as a normal inference error (which routes to
    mission_control) rather than an opaque crash.

    A client reads it as code DEGENERATE with the guard's ``reason`` and the
    ``tokens_generated`` beside it (core/errors.py). The count is in the message
    too, for the people reading logs: an aborted call returns no text, and the
    tokens it burned are the cost of the abort (laguna-s-2.1-apex traced 2,883
    generated tokens for a run whose single runaway capture held 45,056,
    2026-07-30, before the count reached the client).
    """

    code = DEGENERATE

    def __init__(self, reason: str, tokens_generated: int = 0) -> None:
        super().__init__(
            (
                f"{reason} (aborted after {tokens_generated} generated tokens)"
                if tokens_generated
                else reason
            ),
            reason=reason,
            tokens_generated=int(tokens_generated),
        )
        self.reason = reason
        self.tokens_generated = tokens_generated


class RepetitionGuard:
    """Incremental degenerate-repetition detector.

    Feed every generated token id to :meth:`observe`; it returns a human-readable
    reason string the moment the stream looks degenerate, else ``None``.

    Two independent signals:
      * **run-length** — the same token id repeated ``>= max_run`` times in a row.
      * **short-cycle** — an exact length-``p`` block (``2 <= p <= max_cycle_period``)
        repeated ``>= min_cycle_reps`` times back-to-back; ``>= markup_cycle_reps``
        when every token of the block is in ``markup_tokens`` (empty table
        cells, see DEFAULT_MARKUP_CYCLE_REPS).
    """

    @classmethod
    def from_generation(
        cls,
        gen_cfg: Any,
        markup_tokens: FrozenSet[int] = frozenset(),
        space_tokens: FrozenSet[int] = frozenset(),
    ) -> "RepetitionGuard":
        """The guard a config's generation block describes (its
        repetition_max_run / _max_cycle_period / _min_cycle_reps, whose one
        default is the schema's: core.config.GenerationConfig)."""
        return cls(
            max_run=gen_cfg.repetition_max_run,
            max_cycle_period=gen_cfg.repetition_max_cycle_period,
            min_cycle_reps=gen_cfg.repetition_min_cycle_reps,
            markup_tokens=markup_tokens,
            space_tokens=space_tokens,
        )

    def __init__(
        self,
        max_run: int,
        max_cycle_period: int,
        min_cycle_reps: int,
        markup_tokens: FrozenSet[int] = frozenset(),
        markup_cycle_reps: int = DEFAULT_MARKUP_CYCLE_REPS,
        space_tokens: FrozenSet[int] = frozenset(),
    ) -> None:
        self.max_run = max_run
        self.max_cycle_period = max_cycle_period
        self.min_cycle_reps = min_cycle_reps
        self.markup_tokens = markup_tokens
        self._table_tokens = markup_tokens | space_tokens
        self.markup_cycle_reps = max(markup_cycle_reps, min_cycle_reps)

        # run-length state
        self._run_token: Optional[int] = None
        self._run_len = 0

        # short-cycle state: a bounded tail ring of recent token ids, just long
        # enough to test the largest cycle we look for.
        self._ring_cap = max_cycle_period * (
            self.markup_cycle_reps if markup_tokens else min_cycle_reps
        )
        self._ring: List[int] = []

    def observe(self, token: int) -> Optional[str]:
        """Record one token; return a reason string if degenerate, else None."""
        # ── run-length ──────────────────────────────────────────────
        if token == self._run_token:
            self._run_len += 1
        else:
            self._run_token = token
            self._run_len = 1
        if self.max_run > 0 and self._run_len >= self.max_run:
            return f"run-length {self._run_len} of token {token}"

        # ── short-cycle ─────────────────────────────────────────────
        self._ring.append(token)
        if len(self._ring) > self._ring_cap:
            del self._ring[0]
        reps = self.min_cycle_reps
        for p in range(2, self.max_cycle_period + 1):
            need = p * reps
            if len(self._ring) < need:
                continue
            block = self._ring[-p:]
            # A constant block is a run, not a cycle — run-length owns it (so the
            # two signals stay independent and keep their distinct thresholds).
            if len(set(block)) < 2:
                continue
            window = self._ring[-need:]
            # window is `reps` consecutive copies of `block`?
            if all(window[i] == block[i % p] for i in range(need)):
                kinds = set(block)
                if not (kinds & self.markup_tokens and kinds <= self._table_tokens):
                    return f"cycle period {p} x {reps}"
                # Empty table cells: legitimate until markup_cycle_reps.
                long_need = p * self.markup_cycle_reps
                if len(self._ring) >= long_need:
                    long_window = self._ring[-long_need:]
                    if all(long_window[i] == block[i % p] for i in range(long_need)):
                        return f"cycle period {p} x {self.markup_cycle_reps} (table markup)"
        return None
