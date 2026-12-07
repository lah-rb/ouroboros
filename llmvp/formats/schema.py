"""Format Schema — typed representation of a model family's prompt format.

Each model family (Harmony, ChatML, etc.) is described by a YAML file
that maps to these Pydantic models.  The schema is the structural
authority for prompt rendering: message framing, role tokens, thinking
style, system block layout, turn transitions, and generation parameters.

Runtime configuration that depends on the specific GGUF file (BOS/EOS
behavior, thinking capability detection) is handled by the metadata
reader in inference/metadata.py.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TokenSpec(BaseModel):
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
    # Wrappers around each media marker in a vision prompt. Families whose
    # template brackets images with structural tokens (PaddleOCR-VL:
    # <|IMAGE_START|>{img}<|IMAGE_END|>) declare them here so the batched
    # vision path reproduces the pool handler's bytes; the model was
    # trained with the brackets and localizes image boundaries by them.
    # Empty (muse and everyone else) leaves the bare marker.
    media_open: str = ""
    media_close: str = ""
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


class RoleTokens(BaseModel):
    """Per-role token overrides for families where roles use different
    structural tokens (e.g. Mistral Instruct: [INST]/[/INST] for user,
    [SYSTEM_PROMPT]/[/SYSTEM_PROMPT] for system, bare text for assistant).

    When set, these override the default msg_open/msg_content/msg_close
    pattern for the specified role.
    """

    msg_open: str = ""
    msg_content: str = ""
    msg_close: str = ""


class ThinkingSpec(BaseModel):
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

    # Gemma-4: when thinking is DISABLED the official template pre-supplies an
    # already-CLOSED empty thought channel in the generation prompt
    # (`<|channel>thought\n<channel|>`), structurally foreclosing reasoning
    # rather than relying on post-hoc stripping. Without it the model emits
    # that empty channel itself (verified live, dev/gemma_pad_probe.py), so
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

    # Per-level think GATE (Step-3.7 mechanics, 2026-07-25): for families
    # where thinking only happens when the opener is PREFILLED, the
    # per-turn reasoning level decides the prefill — levels listed here
    # get the open tag; any other explicit level (the router's `low`)
    # closes the gate by omitting it. Empty list = legacy behavior (the
    # config `thinking` flag alone decides), so families/configs that
    # don't declare it are untouched. Requests without a level always
    # follow the config flag.
    gate_levels: list[str] = Field(default_factory=list)


class SystemBlockSpec(BaseModel):
    """Template and defaults for the system message."""

    identity: str = "You are a helpful assistant."
    cutoff: str = ""
    reasoning_default: str = "medium"
    # Optional reasoning-effort line rendered ABOVE the system content for
    # families that express effort as a top-of-system prefix (Step/chatml).
    # A format string consuming {reasoning}; empty = no prefix. Collapses to
    # "" whenever the resolved reasoning level is empty (e.g. generic Qwen).
    reasoning_prefix: str = ""
    channel_directive: str = ""
    template: str  # Python format string with {identity}, {cutoff}, etc.
    # Text emitted AFTER the closed system block and BEFORE the first user
    # turn — for families whose template puts a control block outside the
    # system message. Mistral/tekken always emits
    #   [MODEL_SETTINGS]{"reasoning_effort": "none"|"high"}[/MODEL_SETTINGS]
    # there; it is both required for template fidelity and the model's
    # reasoning toggle. Consumes {reasoning}, which the ReasoningSpec level
    # map resolves, so it doubles as the adaptive-thinking actuator.
    post_system: str = ""


class ReasoningSpec(BaseModel):
    """How a family expresses the CANONICAL reasoning levels.

    The agent-side router always speaks the canonical names (low/medium/high —
    see agent/reasoning_router.py). This map lets each family decide what text
    each canonical level renders to, so the router, its trained artifact, and
    the high-steps list stay model-agnostic.

    ``levels`` maps canonical level -> the text substituted for {reasoning}.
    Empty (the default) means IDENTITY: the level name is used verbatim, which
    is harmony's behavior (``Reasoning: high``) — so omitting this block leaves
    existing families byte-identical.

    BIMODAL families collapse: a model with only thinking-on/off maps two
    canonical levels onto the same text (e.g. low+medium -> off-text,
    high -> on-text). Distinct pinned heads are deduped by rendered TEXT, so a
    bimodal family costs one extra head, not two.

    LENGTH INVARIANT: the mid-session head splice
    (llama_cpp_backend._splice_reasoning_head) replaces only the head span and
    is sound ONLY when the current and target heads tokenize to the SAME
    length — otherwise the session body above it shifts. It verifies this per
    call and refuses a mismatched splice, so a bad map degrades to "no swap",
    never to corruption. Families whose native toggle is an insert/delete
    (Gemma-4's `<|think|>`) must therefore PAD the off-state to equal token
    length; see formats/gemma.yaml.
    """

    levels: dict[str, str] = Field(default_factory=dict)


class TraitsSpec(BaseModel):
    """Structural traits that affect rendering logic."""

    fold_system_into_first_user: bool = False
    supports_developer_role: bool = False
    # Qwen 4 (2026-12-06): the template's own system turn holds the
    # reasoning line alone, and a system message the caller supplies (the
    # persona) follows as a SECOND system turn. True renders the persona,
    # and tools after it, in a system turn of their own.
    persona_own_system_turn: bool = False


class GenerationSpec(BaseModel):
    """Recommended generation parameters for the family."""

    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repeat_penalty: float = 1.0


class TurnTransitionSpec(BaseModel):
    """How session turns are separated in the KV cache."""

    needs_close: bool = True
    after_generation: str = ""  # tokens appended after model's stop token


class FormatSchema(BaseModel):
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
    generation: GenerationSpec = Field(default_factory=GenerationSpec)
    turn_transition: TurnTransitionSpec = Field(default_factory=TurnTransitionSpec)
    reasoning: ReasoningSpec = Field(default_factory=ReasoningSpec)
