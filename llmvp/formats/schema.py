"""Format Schema — typed representation of a model family's prompt format.

Each model family (Harmony, ChatML, etc.) is described by a YAML file
that maps to these Pydantic models.  The schema is the structural
authority for prompt rendering: message framing, role tokens, thinking
style, system block layout and turn transitions. (Sampling parameters are
per model config: generation.* in configs/.)

Runtime configuration that depends on the specific GGUF file (BOS/EOS
behavior, thinking capability detection) is handled by the metadata
reader in inference/metadata.py.
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class _StrictSpec(BaseModel):
    """Base of every format-schema model: an UNKNOWN KEY in a family yaml is
    refused at load (operator, 2026-12-04, QUESTIONS.md D15: "Unknown fields
    should be generally refused if possible"). Before, pydantic's default
    dropped it silently, so a misspelt flag read as live while the renderer
    never saw it. The retired level fields keep their NAMED refusal below
    (FormatSchema._refuse_the_retired_level_fields), which says what replaces
    them; free-form maps (roles, role_tokens' names) stay open as values."""

    model_config = {"extra": "forbid"}


class TokenSpec(_StrictSpec):
    """Special tokens that delimit message structure."""

    msg_open: str  # e.g. "<|start|>"
    msg_content: str  # e.g. "<|message|>"
    msg_close: str  # e.g. "<|end|>"
    gen_stop: str  # what the model emits to end generation, e.g. "<|return|>"
    # Sequence-start token the TEMPLATE must supply, emitted once at the very
    # front of the static prefix. Only set this for families whose GGUF has
    # tokenizer.ggml.add_bos_token=false — llama.cpp then does NOT prepend BOS,
    # so the template owns it (Mistral/tekken: "<s>"). Leave empty when the
    # tokenizer adds BOS itself, or it would be duplicated.
    #
    # Omitting it is not cosmetic: a Mistral-family model fed a prompt with no
    # BOS degenerates into character salad (live 2026-07-22 — Mistral Medium
    # 3.5 produced "the number of a$)bz20)b$n)5..." for "What is 2+2?" while
    # the same GGUF answered competently in LM Studio, which applies the
    # model's own template including <s>).
    bos: str = ""
    history_close: (
        str  # what replaces gen_stop when re-rendering history, e.g. "<|end|>"
    )
    # Additional turn-terminators beyond gen_stop and the fake-user/system
    # openers stop_tokens() derives. For families whose GGUF declares extra
    # end-of-generation tokens the derivation cannot reach — glm4's eom
    # <|observation|>: after a hallucinated tool call the model writes the
    # tool's reply itself, the same both-sides-of-the-chat failure the
    # 2026-07-29 incident burned 70k tokens on via <|user|>. Audited by
    # dev/stop_token_audit.py against GGUF eot/eom headers.
    extra_gen_stops: list = []
    # The header token of the family's NATIVE tool message, where it has one
    # (inkling: <|message_model|>card_lookup<|content_invoke_tool_json|>{...}).
    # The tools protocol is text inside an answer message, and a model that
    # falls back on its own form writes a message that is neither reasoning
    # nor answer: the extraction read it as nothing, and the asker got an
    # empty answer. Declared, the renderer rewrites such a message as the
    # protocol's text before the phases are read (tool_messages_as_text).
    # Empty = the family has no such message; nothing is rewritten.
    tool_invoke: str = ""
    # Wrappers around each media marker in a vision prompt, as TEMPLATE TEXT.
    # Only for a family whose image brackets llama.cpp's mtmd does NOT emit
    # itself: mtmd brackets every image of most projectors (PaddleOCR-VL's
    # <|IMAGE_START|> ... <|IMAGE_END|> included, PROJECTOR_TYPE_PADDLEOCR in
    # both bundles' trees), and writing them here too DOUBLES them -- paddle
    # carried doubled brackets until 2026-12-01 (dev/llama_bindings/RESULTS.md,
    # "Paddle's vision path"). Empty (every family today) leaves the bare marker.
    media_open: str = ""
    media_close: str = ""
    # Render every image ahead of the text, as the family's template does,
    # instead of in the request's part order. PaddleOCR-VL's template renders
    # all images, then all text, with no separator ("User: <img>OCR:\n"); the
    # extraction tool sends [text, image], so part order put the query first.
    media_first: bool = False
    # Closer for the REASONING block when it differs from msg_close.
    # Harmony closes both its analysis and final blocks with <|end|>, so it
    # leaves this empty. Muse-Glimmer does not: its template ends the
    # `to=self` reasoning message with <|eom|> ("more coming from the same
    # speaker") and only the content message with <|eot|> ("turn over").
    # Rendering history with <|eot|> after the reasoning would tell the model
    # the turn had ended and then open another assistant block — off
    # distribution. Empty = use msg_close, which leaves every existing family
    # byte-identical.
    thinking_close: str = ""


#: A tag that is an ELEMENT's: a special token, the element's name in plain
#: text (attributes and all), a special token. Kimi K3's <|open|>think<|sep|>
#: and <|open|>message role="user"<|sep|>.
ELEMENT_TAG = re.compile(r"<\|\w+\|>[^<|]+<\|\w+\|>")


class RoleTokens(_StrictSpec):
    """Per-role token overrides for families where roles use different
    structural tokens (e.g. Mistral Instruct: [INST]/[/INST] for user,
    [SYSTEM_PROMPT]/[/SYSTEM_PROMPT] for system, bare text for assistant).

    When set, these override the default msg_open/msg_content/msg_close
    pattern for the specified role.
    """

    msg_open: str = ""
    msg_content: str = ""
    msg_close: str = ""


class ThinkingSpec(_StrictSpec):
    """How the model separates reasoning from content."""

    style: Literal["channel", "inline_tags", "none"]

    # Channel-based (Harmony)
    channel_token: str = ""  # e.g. "<|channel|>"
    channel_name: str = ""  # e.g. "analysis"
    content_channel: str = ""  # e.g. "final"
    commentary_channel: str = ""  # e.g. "commentary"
    constrain_token: str = ""  # e.g. "<|constrain|>"

    # Inline-tag (Qwen/DeepSeek)
    open_tag: str = ""  # e.g. "<think>"
    close_tag: str = ""  # e.g. "</think>"
    # What opens the ANSWER, for a family that writes it as an element of its
    # own after the reasoning's close (Kimi K3, 2026-12-28):
    #   <|open|>think<|sep|>{r}<|close|>think<|sep|><|open|>response<|sep|>{c}
    # Empty for every other family: their answer follows close_tag directly.
    # Set, it makes the family one of ELEMENTS: each tag its framing declares
    # is several tokens whose middle is an ordinary word, so the extraction
    # reads the tags whole (core/featurizer.py) and never the word. What closes
    # the answer is the first tag of tokens.msg_close.
    content_open: str = ""

    # Gemma-4: when thinking is DISABLED the official template pre-supplies an
    # already-CLOSED empty thought channel in the generation prompt
    # (`<|channel>thought\n<channel|>`), structurally foreclosing reasoning
    # rather than relying on post-hoc stripping. Without it the model emits
    # that empty channel itself (verified live, dev/gemma_pad_probe.py [removed 2026-12-13, last in 758bf24f]), so
    # this only saves the decode tokens — but it matches the trained shape.
    # Inverse of the usual inline_tags behavior, which injects the OPEN tag
    # when thinking is ENABLED; hence its own flag.
    prefill_closed_when_disabled: bool = False
    # Laguna: thinking-off prefills ONLY the close tag — no opener — which
    # its template treats as "the think block is already finished". Distinct
    # from the gemma form above, which supplies a full empty block. Three
    # variants now exist across families (step-3.7 OMITS the opener, gemma
    # supplies open+close, laguna supplies close-only), so this cannot be
    # inferred — each family must state it.
    prefill_closed_close_only: bool = False
    # Gemma-4's ENABLED branch (2026-08-03): the official template emits
    # NOTHING when thinking is on — the model opens its own thought channel.
    # Prefilling the opener anyway (the generic inline_tags convention, and
    # laguna's correct shape) is off-distribution for gemma: it is the
    # after-tool-response continuation form, and 26B-A4B answered it with an
    # immediate <channel|> close on every turn — silent thinking-OFF across
    # two full tier runs. False = enabled turns get a bare generation prompt.
    open_tag_prefill_when_enabled: bool = True
    # WHAT THE FAMILY'S CHAT TEMPLATE DOES, BY DEFAULT, WITH THE REASONING OF
    # AN ASSISTANT TURN BEFORE THE LAST USER TURN (configs/reference.yaml step
    # 3c; 2026-12-14). "keep" writes it back; "drop" writes the answer without
    # it. Three steps (reference.yaml step 3c): the template's
    # assistant-history branch where it decides (a last-user gate, or a
    # switch's default); where it writes reasoning only when the caller
    # passes it back, the lab's card (flint: keep); where the lab is silent,
    # "drop": stripped history is canonical. The template line read (and the
    # card's words) sit beside the value in each family yaml, and
    # tests/test_strip_template_golden.py renders a session against the
    # template. Required unless style is "none" (FormatSchema refuses a
    # missing or misplaced field). Replaces history_always_think (mimo2,
    # glm5: keep + "<think></think>") and history_close_only (deepseek41:
    # drop + "</think>"), both removed 2026-12-14.
    history: Optional[Literal["keep", "drop"]] = None
    # inline_tags only, and required there: the exact text the template writes
    # between the assistant header and an earlier answer that carries no
    # reasoning (dropped, or never had any). "" = the answer follows the
    # header directly. Rendered as framing (renderer.prior_answer_segments).
    history_empty: Optional[str] = None
    # THINK-HOLD (laguna, 2026-08-02): ban the close tag for the first N
    # generated tokens whenever the generation prompt prefills the opener.
    # For families that treat the prefilled opener as ADVISORY and decide
    # from context (laguna closed it at p=0.96 under the agent persona,
    # p=0.006 under vanilla chat), one deflected token drops the model into
    # its thinking basin: the greedy probe blocked exactly ONE close
    # attempt, got 115 tokens of clean CoT, a self-chosen close, and the
    # correct answer. 0 = disabled. See inference/think_hold.py.
    force_open_hold_tokens: int = 0
    # THINK-SHUT (Qwen 3.8, 2026-11-27): the close tag cannot be sampled while
    # no thought is open, whenever the generation prompt opens none (a
    # thinking-off config, a gate-closed level, a think prefilled closed).
    # For families that write the closer now and then with their thinking
    # off: Qwen 3.8 27B did in five or six answers of 175, after its answer
    # or its tool call, and then answered again. The ban lifts within a
    # stream when the model opens a thought itself. A prompt that prefills
    # the opener never engages it, so a thinking variant cannot inherit the
    # ban the way it can a config's logit_bias. See inference/think_shut.py.
    ban_unopened_close: bool = False
    # Whether a newline follows the prefilled opener (and separates opener
    # from closer in the pre-closed form). Byte fidelity to the family's own
    # template is the lesson the gemma golden test taught: gemma's official
    # forms carry the newline ('<|channel>thought\n<channel|>'), Hunyuan-3's
    # carry NONE ('<think:opensource></think:opensource>', opener directly
    # against closer / generation). Default true preserves every existing
    # family byte-for-byte.
    open_tag_newline: bool = True
    # Exact bytes of the DISABLED prefill, when the flag-composed form cannot
    # reproduce the family's template. Qwen3.5/3.6's suppressed branch is
    # '<think>\n\n</think>\n\n' — two newlines inside, two trailing — which
    # no combination of the flags above emits. When set, the disabled branch
    # emits this string verbatim and ignores the composition flags.
    prefill_closed_literal: str = ""
    # (gate_levels — the per-level think GATE — lived here until 2026-12-04.
    # It is each effort point's `think` now; see EffortPoint.)


class SystemBlockSpec(_StrictSpec):
    """Template and defaults for the system message."""

    identity: str = "You are a helpful assistant."
    cutoff: str = ""
    # (reasoning_default — the config-less fallback level — lived here until
    # 2026-12-04, dead in practice since the 2026-08-03 routing rule. The
    # effort points carry every line, the resting head's included: the
    # config's model.default_effort picks it.)
    # Optional reasoning-effort line rendered ABOVE the system content for
    # families that express effort as a top-of-system prefix (Step/chatml).
    # A format string consuming {reasoning} — the resolved effort point's
    # `line`; empty = no prefix. Collapses to "" whenever the resolved line
    # is empty (DeepSeek-V4.1's chat mode, generic Qwen).
    reasoning_prefix: str = ""
    # Framing written BETWEEN the reasoning prefix and the system content,
    # and only when both are there. GLM-5 (2026-12-06) writes its effort line
    # as a system block of its OWN, ahead of the system message's block:
    #   [gMASK]<sop><|system|>Reasoning Effort: Max<|system|>{system}
    # and, with no system message, the effort block alone. The second
    # <|system|> is a control token, so it cannot ride in the content, and it
    # must not follow the line when there is nothing for it to open.
    reasoning_block_sep: str = ""
    channel_directive: str = ""
    template: str  # Python format string with {identity}, {cutoff}, etc.
    # Text emitted AFTER the closed system block and BEFORE the first user
    # turn — for families whose template puts a control block outside the
    # system message. Mistral/tekken always emits
    #   [MODEL_SETTINGS]{"reasoning_effort": "none"|"high"}[/MODEL_SETTINGS]
    # there; it is both required for template fidelity and the model's
    # reasoning toggle. Consumes {reasoning} — the resolved effort point's
    # `line` (it was the retired reasoning.levels map's text until 2026-12-04) —
    # so it doubles as the adaptive-thinking actuator.
    post_system: str = ""
    # The same BEFORE the system message, for a family whose template writes
    # its effort ahead of the caller's system message, in a message of its own
    # (Kimi K3's type="thinking-effort"). A whole message, framing and all;
    # consumes {reasoning}, and is not written when the line is empty.
    pre_system: str = ""
    # The control token that pads this family's heads to one length where a
    # config asks for it (model.reasoning_head_padding; formats/head_padding.py
    # says what for): ONE token of the vocabulary, which the model never
    # writes and which ends no generation. It stands right after the effort's
    # own message (pre_system or post_system), or in that message's place at a
    # point that has none; since 2026-12-31 also after a sentence that opens the
    # system message (reasoning_prefix: Qwen 3.8), or in its place. Empty = the
    # family has none.
    head_filler: str = ""
    # Whether post_system is written for EVERY model of the family (false) or
    # only for a model whose own template writes it (true: each config states
    # model.post_system_line, required at load). Required when post_system is
    # set, refused when it is not (FormatSchema). tekken (2026-12-14):
    # Mistral-Medium-3.5's template writes [MODEL_SETTINGS], Devstral-Small-2's
    # does not; the owner keeps both maintained ("Give the family a switch for
    # the line"). A per-model line must be the family's only effort slot (no
    # reasoning_prefix, no {reasoning} in the template): a model without the
    # line then resolves an empty line (formats/effort.py), and that empty
    # line must not silence another slot.
    post_system_per_model: Optional[bool] = None


# ── The effort line (2026-12-04, dev/effort_line/DESIGN.md) ─────────────
# A request asks for reasoning as ONE integer, 0–100: 0 = no thinking
# wherever the model can switch it off, 100 = the model's most. Each family
# says where its native settings sit on that line; formats/effort.py
# resolves a request to one of them (the ONE resolution function every
# render site uses). Replaces reasoning.levels + thinking.gate_levels.


class EffortPoint(_StrictSpec):
    """One native setting of the model, placed on the 0–100 line.

    ``think``: whether the generation prompt opens thinking (the gate).
    ``line``: the text the family puts in its reasoning slot — substituted
    for ``{reasoning}`` in ``system_block.reasoning_prefix`` /
    ``post_system`` / ``template`` (harmony's inline ``Reasoning:`` value).
    Empty = nothing (the prefix and post_system collapse).

    History (until 2026-12-04 two fields did this job, both retired):
    ``reasoning.levels`` mapped the router's canonical level names to each
    family's text (absent = identity, the level name itself), and
    ``thinking.gate_levels`` listed the levels whose generation prompt
    prefilled the opener (Step-3.7 mechanics, 2026-07-25; RANK-ordered from
    2026-08-22, so xhigh opened every gate). A point's ``line`` and
    ``think`` are those two, placed on the line instead of named.

    BIMODAL families collapse: a model with only thinking-on/off is two
    points, and two points may carry the SAME line (qwen38's low sentence at
    10 and 50, tekken's "none" at 0 and 50). Pinned heads are deduped by
    rendered text, so a collapse costs no extra head.

    LENGTH INVARIANT: the mid-session head splice
    (llama_cpp_backend._splice_reasoning_head) replaces only the head span
    and is sound ONLY when the current and target heads tokenize to the SAME
    length — otherwise the session body above it shifts. It verifies this
    per call and refuses a mismatched splice, so a bad line set degrades to
    "no swap", never to corruption. Families whose native toggle is an
    insert/delete (Gemma-4's ``<|think|>``) must therefore PAD the off line
    to equal token length; see formats/gemma.yaml."""

    at: int = Field(ge=0, le=100)
    think: bool
    line: str = ""


class EffortRange(_StrictSpec):
    """Every integer in [lo, hi] is native (DeepSeek-V4.1's 1–100 effort):
    the line is ``line`` with ``{effort}`` filled in, ``think`` is this."""

    lo: int = Field(ge=0, le=100)
    hi: int = Field(ge=0, le=100)
    think: bool
    line: str

    @model_validator(mode="after")
    def _ordered(self):
        if self.lo > self.hi:
            raise ValueError(f"effort.range lo {self.lo} > hi {self.hi}")
        return self

    def contains(self, effort: int) -> bool:
        return self.lo <= effort <= self.hi

    def render(self, effort: int) -> str:
        # str.replace, not str.format: a line may carry literal braces.
        return self.line.replace("{effort}", str(int(effort)))


class EffortSpec(_StrictSpec):
    """Where a family's native settings sit on the effort line."""

    points: list[EffortPoint] = Field(min_length=1)
    range: Optional[EffortRange] = None

    @field_validator("points")
    @classmethod
    def _sorted_unique(cls, v: list) -> list:
        ats = [p.at for p in v]
        if len(set(ats)) != len(ats):
            raise ValueError(f"effort.points: duplicate `at` in {ats}")
        return sorted(v, key=lambda p: p.at)

    @model_validator(mode="after")
    def _no_point_inside_range(self):
        # A point inside the range could never be served (the range wins):
        # dead configuration that reads as live — refuse it.
        if self.range is not None:
            shadowed = [p.at for p in self.points if self.range.contains(p.at)]
            if shadowed:
                raise ValueError(
                    f"effort.points {shadowed} lie inside effort.range "
                    f"[{self.range.lo}, {self.range.hi}] and could never be served"
                )
        return self

    @property
    def top(self) -> int:
        """The highest effort the family declares (thinking: "on" serves it
        when the config sets no default_effort; with one, "on" serves that)."""
        hi = max(p.at for p in self.points)
        return max(hi, self.range.hi) if self.range else hi

    @property
    def bottom(self) -> int:
        """The lowest effort the family declares (thinking: "off" serves it)."""
        lo = min(p.at for p in self.points)
        return min(lo, self.range.lo) if self.range else lo

    @property
    def gated(self) -> bool:
        """Settings disagree on ``think``: thinking is switched per turn by
        the generation-prompt gate (gemma, deepseek41), not by the head."""
        thinks = {p.think for p in self.points}
        if self.range is not None:
            thinks.add(self.range.think)
        return len(thinks) > 1


class TraitsSpec(_StrictSpec):
    """Structural traits that affect rendering logic."""

    fold_system_into_first_user: bool = False
    supports_developer_role: bool = False
    # DeepSeek-V4.1 (2026-12-04): the system role has its own opener
    # (<｜System｜>), and the template writes it only when there is something
    # to put in it — a system message, or the thinking-mode effort line. An
    # empty system body renders NO frame at all, not an empty <｜System｜>.
    omit_empty_system: bool = False
    # Qwen 4 (2026-12-06): the template's own system turn holds the
    # reasoning line alone, and a system message the caller supplies (the
    # persona) follows as a SECOND system turn. True renders the persona,
    # and tools after it, in a system turn of their own.
    persona_own_system_turn: bool = False
    # Harmony: the response terminator is rewritten to the history-form close
    # once a turn ages into the KV, so a deep session's answer ends on the
    # same close as an analysis message. True makes a SESSION turn stop when a
    # non-empty final-channel message closes (inference/final_channel_stop.py),
    # on both engine paths.
    session_final_channel_stop: bool = False


class TurnTransitionSpec(_StrictSpec):
    """How session turns are separated in the KV cache."""

    needs_close: bool = True
    after_generation: str = ""  # tokens appended after model's stop token


class FormatSchema(_StrictSpec):
    """Complete format definition for a model family."""

    family: str  # e.g. "harmony", "chatml"
    display_name: str = ""

    tokens: TokenSpec
    roles: dict[str, str]  # role_name → token string
    role_tokens: dict[str, RoleTokens] = Field(
        default_factory=dict
    )  # per-role overrides
    thinking: ThinkingSpec
    system_block: SystemBlockSpec
    traits: TraitsSpec = Field(default_factory=TraitsSpec)
    turn_transition: TurnTransitionSpec = Field(default_factory=TurnTransitionSpec)
    # Where the family's native reasoning settings sit on the 0–100 effort
    # line. REQUIRED: every family declares its points (wave 2 of the effort
    # line, 2026-12-04, converted the last ones and retired the transition
    # shim that derived points from the old level map).
    effort: EffortSpec

    @model_validator(mode="before")
    @classmethod
    def _refuse_the_retired_level_fields(cls, data):
        """The level map, the gate list and the fallback level were retired
        on 2026-12-04. Refuse them by name rather than ignore them: a yaml
        that still carries one would read as live while doing nothing (one
        source of truth — the effort block)."""
        if not isinstance(data, dict):
            return data
        family = data.get("family", "?")
        retired = []
        if "reasoning" in data:
            retired.append("reasoning.levels")
        thinking = data.get("thinking")
        if isinstance(thinking, dict) and "gate_levels" in thinking:
            retired.append("thinking.gate_levels")
        sb = data.get("system_block")
        if isinstance(sb, dict) and "reasoning_default" in sb:
            retired.append("system_block.reasoning_default")
        if retired:
            raise ValueError(
                f"{family}: {', '.join(retired)} retired on 2026-12-04 — "
                "declare the family's settings as an `effort:` block "
                "(dev/effort_line/DESIGN.md)"
            )
        return data

    @model_validator(mode="after")
    def _history_verdict_is_stated_where_it_applies(self):
        """thinking.history and thinking.history_empty (2026-12-14): a family
        that can reason states what its template does with an earlier turn's
        reasoning; there is no default that hides the choice. style none
        states neither, channel states history alone (the answer channel's
        header is the empty form), inline_tags both."""
        t = self.thinking
        where = f"{self.family}: thinking"
        if t.style == "none":
            stated = [
                k for k in ("history", "history_empty") if getattr(t, k) is not None
            ]
            if stated:
                raise ValueError(
                    f"{where}.{', '.join(stated)} stated for a family with no "
                    "thinking channel (style none): there is no reasoning to "
                    "keep or drop; remove it"
                )
            return self
        if t.history is None:
            raise ValueError(
                f"{where}.history is required (keep | drop): what the family's "
                "chat template does with the reasoning of an assistant turn "
                "before the last user turn, read from its assistant-history "
                "branch (configs/reference.yaml step 3c)"
            )
        if t.style == "channel" and t.history_empty is not None:
            raise ValueError(
                f"{where}.history_empty is for inline_tags families; a channel "
                "family's earlier answer opens with its answer channel's header "
                "(thinking.content_channel): remove it"
            )
        if t.style == "inline_tags" and t.history_empty is None:
            raise ValueError(
                f"{where}.history_empty is required for an inline_tags family: "
                "the exact text the template writes between the assistant "
                'header and an earlier answer with no reasoning ("" = nothing)'
            )
        return self

    @model_validator(mode="after")
    def _an_answer_element_is_declared_whole(self):
        """thinking.content_open: the family's tags are elements' (ELEMENT_TAG),
        and the two forms that lead into an answer without reasoning end with
        the tag that opens it. One left out would render an answer nobody
        opened, and the extraction would find none."""
        t = self.thinking
        if not t.content_open:
            return self
        where = f"{self.family}: thinking"
        if t.style != "inline_tags":
            raise ValueError(f"{where}.content_open is for inline_tags families")
        for name in ("content_open", "open_tag", "close_tag"):
            tag = getattr(t, name)
            if not ELEMENT_TAG.fullmatch(tag):
                raise ValueError(
                    f"{where}.{name} {tag!r} is not an element's tag "
                    "(<|token|>name<|token|>), which thinking.content_open "
                    "makes of all three"
                )
        for name in ("history_empty", "prefill_closed_literal"):
            if not (getattr(t, name) or "").endswith(t.content_open):
                raise ValueError(
                    f"{where}.{name} does not end with thinking.content_open "
                    f"{t.content_open!r}: the answer after it would have no opener"
                )
        if not ELEMENT_TAG.match(self.tokens.msg_close):
            raise ValueError(
                f"{self.family}: tokens.msg_close does not start with the tag that "
                "closes the answer thinking.content_open opens"
            )
        return self

    @model_validator(mode="after")
    def _the_effort_message_takes_the_effort(self):
        """system_block.pre_system carries {reasoning}, or it would be a text
        that comes and goes with the effort and never says which."""
        block = self.system_block
        if block.pre_system and "{reasoning}" not in block.pre_system:
            raise ValueError(
                f"{self.family}: system_block.pre_system has no {{reasoning}}"
            )
        return self

    @model_validator(mode="after")
    def _a_head_filler_has_a_place(self):
        """system_block.head_filler stands beside an effort message of its own
        (pre_system, post_system), or after the prefix that opens the system
        message (reasoning_prefix, the template's first thing: a boundary of
        its own). A line elsewhere inside the system message has no place for a
        control token. And a native range has more heads than its points, which
        nothing here would measure."""
        sb = self.system_block
        if not sb.head_filler:
            return self
        where = f"{self.family}: system_block.head_filler"
        if self.effort.range is not None:
            raise ValueError(f"{where}: the family's effort is a range, not points")
        opens = (
            bool(sb.reasoning_prefix)
            and sb.template.startswith("{reasoning_prefix}")
            and not sb.reasoning_block_sep
            and not self.traits.fold_system_into_first_user
        )
        if not (sb.pre_system or sb.post_system or opens):
            raise ValueError(
                f"{where}: the effort is a line inside the system message"
                if self.effort_slot
                else f"{where}: no effort slot in the head, so its heads are one"
            )
        return self

    @model_validator(mode="after")
    def _post_system_scope_is_stated(self):
        """system_block.post_system_per_model (2026-12-14): stated exactly when
        the family has a post_system line, and a per-model line is the
        family's only effort slot."""
        sb = self.system_block
        where = f"{self.family}: system_block"
        if not sb.post_system:
            if sb.post_system_per_model is not None:
                raise ValueError(
                    f"{where}.post_system_per_model stated for a family with no "
                    "post_system line: remove it"
                )
            return self
        if sb.post_system_per_model is None:
            raise ValueError(
                f"{where}.post_system_per_model is required with a post_system "
                "line: false if every model of the family writes the line, true "
                "if each model's config states whether its template does "
                "(model.post_system_line)"
            )
        if sb.post_system_per_model and (
            sb.reasoning_prefix or sb.pre_system or "{reasoning}" in sb.template
        ):
            raise ValueError(
                f"{where}.post_system_per_model is true, but the family has "
                "another effort slot (reasoning_prefix, pre_system or "
                "{reasoning} in the template), which a model without the line "
                "would lose too"
            )
        return self

    @property
    def effort_slot(self) -> bool:
        """Whether a point's ``line`` can reach the rendered head at all —
        a reasoning_prefix, a pre_system or post_system block, or
        ``{reasoning}`` in the system template (harmony). A family without
        one renders the same head at every effort, so a pinned head per point
        would be waste."""
        sb = self.system_block
        return bool(sb.reasoning_prefix or sb.pre_system or sb.post_system) or (
            "{reasoning}" in sb.template
        )
