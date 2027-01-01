"""FormatRenderer — universal prompt renderer driven by format schemas.

One renderer class handles all model families.  Structural differences
(channel vs inline-tag thinking, system folding, developer role) are
expressed as schema traits, not subclasses.

The renderer never touches the KV cache or tokenizer.  It produces
text strings that the caller tokenizes.
"""

from __future__ import annotations

import datetime
import json
import re

from .effort import _ACTIVE, ResolvedEffort, request_effort, resolve_effort
from .schema import FormatSchema


def _today() -> str:
    return datetime.date.today().strftime("%Y-%m-%d")


# A rendered prompt is a list of (text, is_framing) segments. Framing
# segments are tokenized with special-token parsing on (canonical single
# tokens); content segments are tokenized as plain text so embedded
# special-token strings cannot forge structural framing. See
# inference.tokenizer.tokenize_segments.
Segment = tuple  # (text: str, is_framing: bool)


# THE ROUTING RULE lives in formats/effort.py (resolve_effort) since the
# effort line (2026-12-04); it was resolve_thinking here (operator design,
# 2026-08-03: availability + the ternary policy -> one canonical level).
# One change of meaning a reader of the old rule should know: an unrouted
# request now resolves to model.default_effort (unset -> 0), where it
# resolved to LOW regardless of thinking_mode. The old rule's reason —
# hy3's None arm silently thought 6.7k chars against the operator's
# None->no_think table when thinking_mode briefly rerouted requests — is
# kept by the 0 default; a config that sets default_effort now says, in one
# number, both its resting head and what an unrouted request gets.


def join_segments(segments: list) -> str:
    """Flatten a segment list back to its plain-text rendering."""
    return "".join(text for text, _ in segments)


class FormatRenderer:
    """Schema-driven prompt renderer.

    Instantiate with a FormatSchema, then call render methods to produce
    correctly formatted text for the model family.

    Every renderer method has a ``*_segments`` form that returns a list of
    (text, is_framing) tuples; the plain-string forms delegate to it via
    ``join_segments``. Tokenization should use the segment forms so that
    structural framing is parsed as canonical special tokens while content
    is parsed as plain text.
    """

    def __init__(self, schema: FormatSchema, *, model_cfg=_ACTIVE):
        self.s = schema
        # The model config every resolution of this renderer reads (its
        # default_effort, policy and effort_points). _ACTIVE, the default, is
        # the global active config's, read at call time; ``for_config`` makes
        # a view bound to a specific model's.
        self._model_cfg = model_cfg

    def for_config(self, model_cfg) -> "FormatRenderer":
        """A view of this renderer whose resolutions read ``model_cfg``.

        WHY (dev/effort_line/EXPLAINED.md D14, operator 2026-12-04): an
        unbound renderer resolves against the ACTIVE config. The static heads
        and vision resolve against the serving model's own config, so the
        text path must too, or a second co-resident text model would get its
        own heads but the primary's gate. The text paths (core/inference.py,
        core/session_manager.py) bind the serving backend's config here.

        ``model_cfg``: a model config block (``config.model``). A whole Config
        is unwrapped to its ``.model``. None leaves the view UNBOUND (the
        active config, today's behaviour): a backend that carries no config
        has nothing else to bind.

        Returns a NEW renderer sharing the schema. The registry caches one
        renderer per family, so the cached instance is never changed. Every
        method that resolves (``resolve``, ``render_system*``,
        ``render_generation_prompt*``, ``prefills_think_opener``,
        ``think_hold``) goes through ``resolve``, so all of them follow the
        binding. A pre-resolved ``ResolvedEffort`` still passes through
        unchanged."""
        if model_cfg is None:
            return FormatRenderer(self.s)
        if hasattr(model_cfg, "model") and not hasattr(model_cfg, "family"):
            model_cfg = model_cfg.model
        return FormatRenderer(self.s, model_cfg=model_cfg)

    @property
    def bound_config(self):
        """The model config this renderer is bound to, or None when it
        resolves against the active config."""
        return None if self._model_cfg is _ACTIVE else self._model_cfg

    def resolve(self, effort=None, reasoning=None) -> ResolvedEffort:
        """This family's resolution of a request (formats/effort.py).

        ``effort``: the request's int 0–100, None (the config's default), or
        an already-resolved ``ResolvedEffort`` (a caller that resolved
        against a specific model config — a hot secondary, the static-head
        builder — passes it through so every render agrees).
        ``reasoning``: DEPRECATED alias, transition only — a legacy level
        name or digit string through LEGACY_NAMES; ``effort`` wins.

        Resolves against the bound config (``for_config``), or the active
        config when unbound."""
        if isinstance(effort, ResolvedEffort):
            return effort
        return resolve_effort(
            self.s, request_effort(effort, reasoning), model_cfg=self._model_cfg
        )

    # ── Primitive ────────────────────────────────────────────────

    def _message_frame(self, role: str, *, channel: str | None = None) -> tuple:
        """Return (pre_segments, post_segments) — the framing around a role's
        message content. All framing segments are is_framing=True."""
        # PRESENCE of the role entry is the signal, not whether its values are
        # truthy. A family may legitimately frame a role with NOTHING: Hunyuan-3
        # emits the system prompt bare after BOS, and turns are delimited by the
        # NEXT role's opener rather than by any closer.
        #
        # The old check (`rt.msg_open or rt.msg_close`) fell through to the
        # generic pattern for such a role, which does not degrade gracefully —
        # it SYNTHESISES a token. For hunyuan3 that produced
        # `<｜hy_system:opensource｜>`, a string the tokenizer has never seen,
        # framing the entire static prefix in garbage. Silence is a valid frame;
        # an invented special token is not.
        rt = self.s.role_tokens.get(role)
        if rt is not None:
            pre = rt.msg_open + (rt.msg_content or "")
            pre_segs = [(pre, True)] if pre else []
            post_segs = [(rt.msg_close, True)] if rt.msg_close else []
            return pre_segs, post_segs

        role_token = self.s.roles.get(role, role)
        pre = self.s.tokens.msg_open + role_token
        if channel and self.s.thinking.style == "channel":
            pre += self.s.thinking.channel_token + channel
        pre += self.s.tokens.msg_content
        return [(pre, True)], [(self.s.tokens.msg_close, True)]

    def render_message_segments(
        self,
        role: str,
        content: str,
        *,
        channel: str | None = None,
    ) -> list:
        """Segments for one message block: framing parts marked is_framing=True,
        the caller-provided ``content`` marked is_framing=False.

        For channel-based thinking (Harmony), pass channel="analysis"/"final".
        When role_tokens are defined for this role, uses per-role tokens.
        """
        pre, post = self._message_frame(role, channel=channel)
        return pre + [(content, False)] + post

    # ── System block ────────────────────────────────────────────

    def render_system_segments(
        self,
        *,
        persona: str = "",
        effort=None,
        date: str | None = None,
        tools: str = "",
        emit_bos: bool | None = None,
        reasoning: str | None = None,
        fillers: int = 0,
    ) -> list:
        """Segments for the full static prefix (system block + developer block).

        Identity/persona/tools are content (is_framing=False) so any
        special-token-looking text inside them stays literal; only the role
        framing is special.

        ``effort``: see ``resolve``. ``reasoning``: DEPRECATED alias.
        ``fillers``: how many of the family's head filler to put after the
        effort's own message, or in its place (formats/head_padding.py counts
        them; a renderer has no vocabulary).
        """
        # Build the system message content from the template.
        # THE ROUTING RULE (2026-08-03, the effort line since 2026-12-04):
        # the head's reasoning line goes through the same resolver as the
        # generation prompt, so the two halves of a family's dial cannot
        # disagree. Unavailable -> no reasoning surface at all (no line, no
        # post_system). The resolved POINT carries the family's own text
        # (bimodal families collapse; hy3's off point -> 'no_think'), so no
        # name is ever looked up here and an unmapped request can no longer
        # reach the head as literal text.
        reasoning_value = self.resolve(effort, reasoning).line
        # Top-of-system reasoning prefix (Step/chatml). Only emit when both a
        # line and a prefix template exist — otherwise it collapses to "" so
        # generic chatml (Qwen, no default effort line) renders as before.
        reasoning_prefix = ""
        if reasoning_value and self.s.system_block.reasoning_prefix:
            reasoning_prefix = self.s.system_block.reasoning_prefix.format(
                reasoning=reasoning_value
            )
        template_vars = {
            "identity": self.s.system_block.identity,
            "cutoff": self.s.system_block.cutoff,
            "date": date or _today(),
            "reasoning": reasoning_value,  # the bare line, for harmony's inline slot
            "reasoning_prefix": reasoning_prefix,
            "channel_directive": self.s.system_block.channel_directive or "",
            "persona": "",  # persona goes in developer block for Harmony
        }

        # For families without a developer role, persona goes in the system
        # block, unless the family gives it a system turn of its own (below)
        if (
            not self.s.traits.supports_developer_role
            and not self.s.traits.persona_own_system_turn
        ):
            template_vars["persona"] = persona

        system_content = self.s.system_block.template.format(**template_vars)
        # Collapse runs of 3+ newlines to 2, then trim the edges.
        while "\n\n\n" in system_content:
            system_content = system_content.replace("\n\n\n", "\n\n")
        # The edge-trim is COSMETIC tidying of authored template/persona text.
        # It must not touch the reasoning prefix, which is STRUCTURAL: it can
        # carry a control token (Gemma-4's `<|think|>`) whose exact token
        # length matters, and a whitespace-padded off-state would otherwise be
        # eaten here — silently collapsing the padding so the head-splice's
        # equal-length check refuses every swap (fail-safe, but invisibly
        # broken). The prefix renders ABOVE the system content by contract, so
        # trim only what follows it.
        if reasoning_prefix and system_content.startswith(reasoning_prefix):
            system_content = (
                reasoning_prefix + system_content[len(reasoning_prefix) :].strip()
            )
        else:
            system_content = system_content.strip()

        # Families without a system role (e.g. Gemma) fold the system content
        # into a first user turn. persona is already in system_content here
        # (supports_developer_role is False for such families).
        if self.s.traits.fold_system_into_first_user:
            body = system_content
            if tools:
                body = f"{body}\n\n{tools}" if body else tools
            segs = self.render_message_segments("user", body)
            _fold_bos = bool(self.s.tokens.bos) if emit_bos is None else bool(emit_bos)
            if _fold_bos and self.s.tokens.bos:
                segs = [(self.s.tokens.bos, True)] + segs
            return segs

        # The reasoning prefix is STRUCTURAL, not content: it can carry a
        # control token (Gemma-4's `<|think|>`) that must reach the model as
        # its single special id, not as literal bytes. Tokenized as content
        # (is_framing=False) the activation NEVER fired — every gemma run
        # served the head with `<|think|>` byte-split into text, which is why
        # thinking stayed off no matter what the generation prompt did
        # (found 2026-08-03; LM Studio parses the template's specials and the
        # same GGUF thinks out of the box). The prefix is server-controlled
        # template text — never user input — so specials-on is safe, and for
        # plain-text prefixes (Step's "Reasoning: high", gemma's whitespace
        # padding) special parsing tokenizes identically, preserving the
        # head-splice length parity.
        padding = [(self.s.system_block.head_filler * fillers, True)] if fillers else []
        in_prefix = bool(self.s.system_block.reasoning_prefix)
        if reasoning_prefix and system_content.startswith(reasoning_prefix):
            body = system_content[len(reasoning_prefix) :]
            pre, post = self._message_frame("system")
            # GLM-5: the effort line is a system block of its own, and a
            # second role token opens the system message's block when there
            # is one (SystemBlockSpec.reasoning_block_sep).
            sep = self.s.system_block.reasoning_block_sep
            mid = [(sep, True)] if sep and body else []
            segments = (
                pre
                + [(reasoning_prefix, True)]
                + (padding if in_prefix else [])
                + mid
                + [(body, False)]
                + post
            )
        elif self.s.traits.omit_empty_system and not system_content:
            segments = []  # DeepSeek-V4.1: nothing to say, no <｜System｜> frame
        elif in_prefix and padding:
            # the sentence's place, at a point that has none (Qwen 3.8)
            pre, post = self._message_frame("system")
            segments = pre + padding + [(system_content, False)] + post
        else:
            segments = self.render_message_segments("system", system_content)

        # The persona's own system turn (Qwen 4), after the template's.
        if self.s.traits.persona_own_system_turn and (persona or tools):
            body = f"{persona}\n\n{tools}" if persona and tools else persona or tools
            segments = segments + self.render_message_segments("system", body)

        # The effort's own message ahead of the system message (Kimi K3's
        # type="thinking-effort"); nothing at a point with no line.
        if self.s.system_block.pre_system:
            segments = padding + segments
            if reasoning_value:
                effort_message = self.s.system_block.pre_system.format(
                    reasoning=reasoning_value
                )
                segments = [(effort_message, True)] + segments

        # Template-supplied BOS (families whose GGUF sets add_bos_token=false,
        # so llama.cpp does NOT prepend it — the template owns it). Emitted
        # ONCE at the very front of the static prefix.
        _bos_on = bool(self.s.tokens.bos) if emit_bos is None else bool(emit_bos)
        if _bos_on and self.s.tokens.bos:
            segments = [(self.s.tokens.bos, True)] + segments

        # Post-system control block (tekken's [MODEL_SETTINGS]) — outside the
        # system message, before the first user turn. Gated on the resolved
        # line, which is "" for a model that writes no such line
        # (model.post_system_line false: Devstral's template has no
        # MODEL_SETTINGS at all) and under thinking_available false (see
        # above): a control block with an EMPTY effort is off-template for
        # everyone, and mistral's template raises on efforts outside
        # none|high.
        if self.s.system_block.post_system and reasoning_value:
            segments = segments + [
                (
                    self.s.system_block.post_system.format(reasoning=reasoning_value),
                    True,
                )
            ]
        if self.s.system_block.post_system:
            segments = segments + padding

        # Developer block (Harmony): persona + tools
        if self.s.traits.supports_developer_role and (persona or tools):
            dev_parts = []
            if persona:
                dev_parts.append("# Instructions\n\n")
                dev_parts.append(persona)
            if tools:
                if dev_parts:
                    dev_parts.append("\n\n")
                dev_parts.append(tools)
            segments += self.render_message_segments("developer", "".join(dev_parts))

        return segments

    def render_system(
        self,
        *,
        persona: str = "",
        effort=None,
        date: str | None = None,
        tools: str = "",
        reasoning: str | None = None,
    ) -> str:
        """Render the full static prefix: system block + developer block.

        For Harmony this produces:
          <|start|>system<|message|>{identity+cutoff+date+reasoning+channels}<|end|>
          <|start|>developer<|message|># Instructions\n{persona}{tools}<|end|>

        For ChatML this produces:
          <|im_start|>system\n{identity}{persona}<|im_end|>
        """
        return join_segments(
            self.render_system_segments(
                persona=persona,
                effort=effort,
                date=date,
                tools=tools,
                reasoning=reasoning,
            )
        )

    # ── User / Assistant / Developer ────────────────────────────

    def render_user_segments(self, content: str) -> list:
        """Segments for a user message."""
        return self.render_message_segments("user", content)

    def render_user(self, content: str) -> str:
        """Render a user message."""
        return join_segments(self.render_user_segments(content))

    def render_developer_segments(self, content: str) -> list:
        """Segments for a developer override message (empty if unsupported)."""
        if not self.s.traits.supports_developer_role:
            return []
        return self.render_message_segments("developer", content)

    def render_developer(self, content: str) -> str:
        """Render a developer override message.

        Used for per-turn reasoning effort injection.
        Returns empty string for families that don't support developer role.
        """
        return join_segments(self.render_developer_segments(content))

    def render_generation_prompt(self, effort=None, *, reasoning=None) -> str:
        """Tokens that prompt the model to start generating.

        For Harmony: <|start|>assistant
        For ChatML (thinking):  <|im_start|>assistant\\n<think>\\n
        For ChatML (no think):  <|im_start|>assistant\\n
        For Tekken: empty — model generates bare text after [/INST]

        The <think> tag is only injected when the resolved point thinks.
        Non-thinking models (e.g. Qwen3-Coder-Next) don't understand <think>
        tags and produce garbage if forced.

        ``effort`` is the per-turn request (see ``resolve``): the resolved
        point's ``think`` opens or closes the gate for THIS turn — gemma's
        and deepseek41's 0 render the family's disabled form. ``reasoning``:
        DEPRECATED alias.
        """
        # If assistant has per-role tokens with no msg_open, the model
        # generates immediately after the user's [/INST] close.
        rt = self.s.role_tokens.get("assistant")
        if rt and not rt.msg_open:
            return ""

        parts = [self.s.tokens.msg_open, self.s.roles["assistant"]]

        # THE ROUTING RULE (2026-08-03; the effort line since 2026-12-04):
        # availability + the ternary policy + the family's points resolve
        # the request to ONE point, and its `think` decides the structural
        # prefill. Folded into that one bit (formats/effort.py):
        #   * Policy off beats the gate. Necessary once a family lists its
        #     shallow depth as thinking (step-3.7's low): off resolves to the
        #     family's lowest point, which would otherwise open the gate it
        #     is supposed to close.
        #   * The gate was RANK-ORDERED, not membership, from 2026-08-22: a
        #     literal `in` test against gate lists that stopped at high made
        #     xhigh — the STRONGEST request — render the thinking-DISABLED
        #     form on all six gate families (deepseek/gemma design steps at
        #     xhigh produced zero CoT while high/medium thought fine; the
        #     inversion was silent because a closed gate and a quiet model
        #     look identical in the log). On the line, 100 resolves to the
        #     family's top point, which thinks.
        #   * Ungated families (olmo; channel/tekken styles fall through
        #     harmlessly) think at every point: only the policy switches.
        thinking_enabled = self.resolve(effort, reasoning).think

        # Non-channel families (ChatML inline-tags, Gemma none) need the
        # content separator after the role to match the template pattern.
        # Channel families (Harmony) do not — the model emits its own
        # <|channel|>…<|message|> header.
        if self.s.thinking.style != "channel":
            parts.append(self.s.tokens.msg_content)
            # Inject the thinking open tag ONLY for inline-tag thinking models
            # — and only for families whose template actually prefills it
            # (open_tag_prefill_when_enabled; laguna yes, gemma NO — gemma's
            # official enabled branch emits nothing and the model opens its
            # own channel; prefilling anyway is the after-tool-response
            # continuation form, which 26B-A4B answered with an immediate
            # <channel|> close on every turn — silent thinking-OFF across two
            # full tier runs, 2026-08-03. The old "behaviorally equivalent"
            # claim held only on short probe prompts, dev/gemma_pad_probe.py [removed 2026-12-13, last in 758bf24f]).
            if (
                self.s.thinking.style == "inline_tags"
                and thinking_enabled
                and self.s.thinking.open_tag
                and self.s.thinking.open_tag_prefill_when_enabled
            ):
                parts.append(self.s.thinking.open_tag)
                if self.s.thinking.open_tag_newline:
                    parts.append("\n")
            # Gemma-4 inverse: with thinking DISABLED, pre-supply an already
            # CLOSED empty thought channel so reasoning is structurally
            # foreclosed (what the official template does) instead of letting
            # the model emit the empty channel itself. Hunyuan-3 shares the
            # mechanic with different bytes: opener directly against closer,
            # no newline (open_tag_newline: false).
            elif (
                self.s.thinking.style == "inline_tags"
                and not thinking_enabled
                and self.s.thinking.prefill_closed_literal
            ):
                # Exact-bytes disabled form (qwen: '<think>\n\n</think>\n\n').
                parts.append(self.s.thinking.prefill_closed_literal)
            elif (
                self.s.thinking.style == "inline_tags"
                and not thinking_enabled
                and self.s.thinking.prefill_closed_when_disabled
                and self.s.thinking.open_tag
                and self.s.thinking.close_tag
            ):
                if not self.s.thinking.prefill_closed_close_only:
                    parts.append(self.s.thinking.open_tag)
                    if self.s.thinking.open_tag_newline:
                        parts.append("\n")
                parts.append(self.s.thinking.close_tag)
        elif not thinking_enabled and self.s.thinking.prefill_closed_literal:
            # A CHANNEL family that declares a disabled form (inkling,
            # 2026-11-23): where reasoning is a message of its own, "off" can
            # only be stated by supplying the messages — an empty reasoning
            # message, and the answer message opened after it. No channel
            # family declared one before, so harmony and muse render as they
            # did: the role, and the model's own header.
            parts.append(self.s.thinking.prefill_closed_literal)

        return "".join(parts)

    def render_generation_prompt_segments(self, effort=None, *, reasoning=None) -> list:
        """Generation-prompt as a single framing segment (empty if none)."""
        s = self.render_generation_prompt(effort, reasoning=reasoning)
        return [(s, True)] if s else []

    def prefilled_content_header(self, effort=None, *, reasoning=None) -> str:
        """The answer channel's header, when THIS request's generation prompt
        ends with it — so the output starts INSIDE the answer and never
        announces it. Empty otherwise.

        The mirror of ``prefills_think_opener`` for channel families: their
        extraction finds the answer by its header, and a stream whose header
        sits in the prompt has none. The caller puts this string back in front
        of the stream before extracting (core/inference.py). Decided from the
        rendered prompt, like its twin, so it cannot drift from it.
        """
        t = self.s.thinking
        if t.style != "channel" or not t.content_channel:
            return ""
        header = f"{t.channel_token}{t.content_channel}{self.s.tokens.msg_content}"
        prompt = self.render_generation_prompt(effort, reasoning=reasoning)
        return header if prompt.endswith(header) else ""

    def tool_messages_as_text(self, text: str) -> str:
        """*text* (a generation, finished or still being written) with a tool
        call the model put in a MESSAGE OF ITS OWN rewritten as text of an
        answer message, in the tools protocol's tags. Unchanged for a family
        that declares no ``tokens.tool_invoke``.

        The protocol (tools/protocol.py) is ``<tool_call>{json}</tool_call>``
        written in the answer. Inkling, on questions about a card, wrote
        instead (2026-11-25, Kippa's expanded run; R = <|message_model|>,
        E = <|end_message|>):

            R card_lookup<|content_invoke_tool_json|>{"name": ..}E   native
            R tool_call<|content_invoke_tool_json|>{"name": ..}E     both at once
            R tool_call>{"name": ..}</tool_call>E     no header, '<' left off
            R <tool_call>{"name": ..}</tool_call>E    no header

        None of these messages has the answer's header, so none of it was
        content: the asker got nothing, twice running (5 of the 6 card
        questions at effort none). And with the answer message prefilled
        (thinking "off"), the call came in a SECOND answer message, after a
        line of intent had closed the first; the single-turn seal reads
        nothing past a closed answer.

        Each form becomes ``R<|content_text|><tool_call>…``; a native body
        that is the tool's arguments alone is wrapped with the name the
        header gave; and a call that opens the message after a closed ANSWER
        message is joined to that answer, as if the model had written the
        call where the protocol asks for it. A message after a closed
        REASONING message is left where it is: it is the answer.
        """
        invoke = getattr(self.s.tokens, "tool_invoke", "")
        t = self.s.thinking
        if not invoke or t.style != "channel" or not t.content_channel:
            return text
        role = self.s.tokens.msg_open + self.s.roles.get("assistant", "")
        if role not in text:
            return text
        mc = self.s.tokens.msg_content
        header = f"{t.channel_token}{t.content_channel}{mc}"
        think = f"{t.channel_token}{t.channel_name}{mc}"
        end = self.s.tokens.thinking_close or self.s.tokens.msg_close
        opened = role + header + "<tool_call>"

        def native(m):
            name, body, closed = m.group(1), m.group(2).strip(), m.group(3)
            try:
                args = json.loads(body)
            except ValueError:
                args = None  # still being written, or not JSON: as it stands
            if (
                isinstance(args, dict)
                and "name" not in args
                and name
                and name != "tool_call"
            ):
                body = json.dumps({"name": name, "params": args})
            return opened + body + ("</tool_call>" + closed if closed else "")

        # The name and the blanks after it are one optional group: written as
        # two runs of blanks around an optional name, a long run of blanks
        # after the role was split between them every possible way.
        text = re.sub(
            re.escape(role)
            + r"\s*(?:([A-Za-z_][\w.-]*)\s*)?"
            + re.escape(invoke)
            + r"(.*?)("
            + re.escape(end)
            + r"|\Z)",
            native,
            text,
            flags=re.DOTALL,
        )
        text = re.sub(re.escape(role) + r"\s*<?tool_call>", lambda m: opened, text)

        # A call that opens a message after a closed ANSWER message, with
        # nothing between them but reasoning ("I'll look up that card
        # first.", a thought, then the call: Inkling at effort none, the same
        # day). The reasoning between is not the reader's and is dropped.
        #
        # Read with two plain searches, each linear in the text. Until
        # 2026-11-29 it was one pattern,
        #     end (?: \s* role think .*? end )* \s* opened
        # and on a turn of many reasoning messages with no call after them
        # the pattern tried every way of grouping those messages: its time
        # doubled with each one. Inkling with its reasoning prefilled empty
        # wrote such a turn, and the server's one thread stood in the search
        # for a quarter of an hour, every other reader waiting behind it.
        # What that pattern matched, and these searches find, is: from the
        # first closed message that a reasoning message or the call follows,
        # to the first call that opens a message after a closed one.
        blanks_then = re.escape(end) + r"\s*"
        lead = re.compile(
            blanks_then
            + "(?:"
            + re.escape(role + think)
            + "|"
            + re.escape(opened)
            + ")"
        )
        call = re.compile(blanks_then + re.escape(opened))
        at = 0
        while True:
            first = lead.search(text, at)
            if first is None:
                return text
            last = call.search(text, first.start())
            if last is None:
                return text  # no call after it, so none after a later one
            start = first.start()
            if text.rfind(header, 0, start) > text.rfind(think, 0, start):
                text = text[:start] + "\n<tool_call>" + text[last.end() :]
                at = start
            else:
                at = start + len(end)

    def prefills_think_opener(self, effort=None, *, reasoning=None) -> bool:
        """Whether THIS request's generation prompt ends with the think opener.

        True means the generation starts INSIDE a think block whose opener
        sits in the prompt, not in the output — so the output stream can only
        announce the phase by CLOSING it. Decided by inspecting the rendered
        string rather than re-deriving the enablement branch, so it can never
        drift from ``render_generation_prompt``: a thinking-off config, a
        gate-closed point, a closed-literal prefill (``<think>\\n\\n</think>``),
        or a family that never prefills (gemma) all read False.

        Consumers: the think-hold below, and the FSM labeller's
        ``prefilled_think`` hint — without it, a prefilled think that never
        closes is indistinguishable from a plain-content answer.
        """
        t = self.s.thinking
        if t.style != "inline_tags" or not t.open_tag:
            return False
        tail = t.open_tag + ("\n" if t.open_tag_newline else "")
        return self.render_generation_prompt(effort, reasoning=reasoning).endswith(tail)

    def think_hold(self, effort=None, *, reasoning=None) -> tuple | None:
        """(close_tag, hold_tokens) when THIS request should think-hold.

        Engages iff the family declares ``force_open_hold_tokens`` AND the
        generation prompt this request would render actually PREFILLS the
        opener (``prefills_think_opener``). A thinking-off config, a
        gate-closed point, or a family that never prefills (gemma) returns
        None. See inference/think_hold.py for the mechanism and the laguna
        evidence.
        """
        t = self.s.thinking
        n = int(getattr(t, "force_open_hold_tokens", 0) or 0)
        if n <= 0 or not t.close_tag:
            return None
        if self.prefills_think_opener(effort, reasoning=reasoning):
            return (t.close_tag, n)
        return None

    def always_recorded(self) -> dict[str, str]:
        """The texts whose probability a token record keeps at every position
        whatever their rank, by their first token where they are several
        (inference/token_record.py; 2026-12-25): the token that ends the
        model's turn, what closes its reasoning ("" for
        a family with none) and the code fence, which is Markdown's and no
        format's."""
        t, tokens = self.s.thinking, self.s.tokens
        close = {
            "inline_tags": t.close_tag,
            "channel": tokens.thinking_close or tokens.msg_close,
            "none": "",
        }[t.style]
        return {
            "end_of_turn": tokens.gen_stop,
            "end_of_thinking": close,
            "code_fence": "```",
        }

    def think_shut(self, effort=None, *, reasoning=None) -> tuple | None:
        """(close_tag, open_tag) when THIS request should think-shut.

        Engages iff the family declares ``ban_unopened_close`` AND the
        generation prompt this request would render opens NO thought: the
        mirror of ``think_hold``, decided from the same rendered string
        (``prefills_think_opener``), so the two can never both engage and
        neither can drift from the prompt. A thinking config, or a level that
        prefills the opener, returns None. See inference/think_shut.py.
        """
        t = self.s.thinking
        if not getattr(t, "ban_unopened_close", False):
            return None
        if t.style != "inline_tags" or not t.open_tag or not t.close_tag:
            return None
        if self.prefills_think_opener(effort, reasoning=reasoning):
            return None
        return (t.close_tag, t.open_tag)

    def _answer_frame(self) -> tuple:
        """(pre, post) framing of an earlier answer that carries no reasoning,
        as the family's template writes it: the assistant frame (a channel
        family's answer channel header), then ``thinking.history_empty`` for
        an inline_tags family (qwen3.8's empty pair, deepseek41's close tag,
        nothing for qwen 3.5). Both lists are framing segments."""
        t = self.s.thinking
        if t.style == "channel":
            return self._message_frame("assistant", channel=t.content_channel)
        pre, post = self._message_frame("assistant")
        if t.style == "inline_tags" and t.history_empty:
            pre = pre + [(t.history_empty, True)]
        return pre, post

    def render_assistant_history_segments(
        self,
        content: str,
        thinking: str | None = None,
    ) -> list:
        """Segments for a previous assistant turn, whole (its closer included):
        the stateless chat path's rendering of an earlier answer.
        Content/thinking are is_framing=False; channel headers and <think>
        tags are framing.

        ``thinking`` (reasoning the caller passes back) is rendered only for a
        family whose template keeps it (``thinking.history: keep``); a drop
        family's template writes the answer without it, so it is not written
        (2026-12-14: until then any reasoning passed was written, and hy3,
        nemotron, qwen3.8, qwen4 and laguna rendered a bare answer where
        their templates write an empty pair)."""
        t = self.s.thinking
        if thinking and t.history == "keep" and t.style == "channel":
            think_segs = self.render_message_segments(
                "assistant", thinking, channel=t.channel_name
            )
            # Families whose reasoning block closes with its own token (see
            # TokenSpec.thinking_close) swap only the trailing framing part.
            close = self.s.tokens.thinking_close
            if (
                close
                and think_segs
                and think_segs[-1]
                == (
                    self.s.tokens.msg_close,
                    True,
                )
            ):
                think_segs = think_segs[:-1] + [(close, True)]
            return think_segs + self.render_message_segments(
                "assistant", content, channel=t.content_channel
            )

        if thinking and t.history == "keep" and t.style == "inline_tags":
            pre, post = self._message_frame("assistant")
            return (
                pre
                + [
                    (t.open_tag, True),
                    (thinking, False),
                    (t.close_tag + t.content_open, True),
                    (content, False),
                ]
                + post
            )

        pre, post = self._answer_frame()
        return pre + [(content, False)] + post

    def prior_answer_segments(self, content: str) -> list:
        """The history form of an earlier answer, for a session that puts its
        turn back to the template's form (design s-rollback 3.2): the answer
        frame with the family's empty form (``_answer_frame``), the content,
        and of the closer only the part the model writes BEFORE its stop token
        (``msg_close`` cut at ``gen_stop``; inkling's ``<|end_message|>``,
        nothing for every other family). The next turn's transition writes the
        rest, exactly as it does after a turn whose tokens stay.

        The content is the one non-framing segment, so tokenized it is plain
        text (tokenize_segments) and the frame tokenizes as it does in every
        other render: tokens(prior_answer_segments(c)) is the frame's tokens,
        then c's plain tokens, then the closer part's."""
        pre, post = self._answer_frame()
        close = "".join(text for text, _ in post)
        stop = self.s.tokens.gen_stop
        part = close.split(stop)[0] if stop and stop in close else ""
        return pre + [(content, False)] + ([(part, True)] if part else [])

    def render_assistant_history(
        self,
        content: str,
        thinking: str | None = None,
    ) -> str:
        """Render a previous assistant turn for multi-turn context.

        For Harmony with thinking: two channel blocks (analysis + final).
        For ChatML with thinking: inline <think> tags in one block.
        Without thinking: simple assistant message.
        """
        return join_segments(self.render_assistant_history_segments(content, thinking))

    # ── Session support ─────────────────────────────────────────

    def render_turn_transition(self) -> str:
        """Tokens that close the previous assistant turn for session continuation.

        Appended to the KV cache after the model's generation stop token.
        """
        if self.s.turn_transition.needs_close:
            return self.s.turn_transition.after_generation
        return ""

    def render_turn_transition_segments(self) -> list:
        """Turn transition as a single framing segment (empty if none)."""
        s = self.render_turn_transition()
        return [(s, True)] if s else []

    # ── Derived config ──────────────────────────────────────────

    def stop_tokens(self, mode: str = "completion") -> list[str]:
        """Tokens that signal generation should stop.

        Args:
            mode: One of "completion" or "session". Currently these
                modes return the same stop set — the ``mode`` parameter
                exists for future use. See the design note below.

        Stops on:
          - gen_stop (e.g. ``<|return|>`` for Harmony, ``<|im_end|>``
            for ChatML) — the model's natural end-of-generation token.
          - The fake user-turn opener (``<|start|>user`` for Harmony,
            ``<|im_start|>user`` for ChatML) — a safety net if the
            model hallucinates a user turn inside its own output.

        Design note on session-mode stops:
            An earlier iteration of this function added the
            fake-assistant-turn opener (e.g. ``<|start|>assistant``) as
            a session-mode stop, intending to prevent multi-turn
            rambling where the model emits <|end|> and then keeps
            generating a second <|start|>assistant block.

            This was WRONG. In ~91% of real Harmony session outputs the
            model naturally emits
                <|channel|>analysis<|message|>...<|end|>
                <|start|>assistant<|channel|>final<|message|>...<|end|>
            i.e. it explicitly reopens the assistant role between
            analysis and final channels WITHIN a single logical turn.
            Stopping on ``<|start|>assistant`` cut valid single-turn
            generation off in the middle, leaving only the analysis
            phase and an empty content phase — the e75 failure mode
            where ~46% of inference calls returned empty strings.

            The a7ff rambling pathology (model emits multiple final
            channels in one generation) is instead addressed at the
            labeller layer. The ``<|end|> → DELIM`` reset alone was NOT
            sufficient — extraction still concatenated every "final"
            channel, so a completed ramble polluted the real answer with
            self-play hallucination (proven by the astropy-2 runaway
            capture 20260703T152322: perfect final answer, then a
            hallucinated next-observation that degenerated). The FSM's
            ``single_turn`` seal completes the doctrine: the first
            NON-EMPTY content phase to close wins; everything after
            labels D.

            The ``mode`` parameter is retained for future cases where
            we may genuinely want different stops in session contexts.

        Returns:
            List of stop-token strings. Generation breaks on substring
            match against any of these.
        """
        stops = [self.s.tokens.gen_stop]

        # Family-declared extra terminators (e.g. glm4's <|observation|> —
        # the eom the fake-turn derivation below cannot reach).
        for extra in getattr(self.s.tokens, "extra_gen_stops", None) or []:
            if extra and extra not in stops:
                stops.append(extra)

        # Collect all role-framing tokens that should never appear
        # in the assistant's own output. If the model generates these,
        # it's producing a fake turn and should be stopped.
        for role in ("user", "system"):
            # Check role_tokens overrides first, then fall back to defaults
            rt = self.s.role_tokens.get(role)
            if rt and rt.msg_open:
                opener = rt.msg_open
            elif role == "user":
                # Default user framing uses the schema's msg_open
                opener = self.s.tokens.msg_open + self.s.roles.get(role, "")
            else:
                continue

            if opener and opener not in stops:
                stops.append(opener)

        return stops

    def delimiter_pattern(self) -> str:
        """Pattern for extracting content from model output.

        For Harmony: the glob pattern that matches the final channel
        transition (analysis→final). Used by ``core.inference._get_delimiter``
        as a presence check — the FSM labeller does the actual extraction.
        For ChatML/Qwen: the closing think tag, and the answer's own opener
        after it where the family has one (Kimi K3).
        """
        if self.s.thinking.style == "channel":
            # Glob pattern: <|channel|>final*<|message|>
            # The * absorbs optional <|constrain|>json etc.
            return (
                self.s.thinking.channel_token
                + self.s.thinking.content_channel
                + "*"
                + self.s.tokens.msg_content
            )
        if self.s.thinking.style == "inline_tags":
            return self.s.thinking.close_tag + self.s.thinking.content_open
        return ""

    def answer_closer(self) -> str:
        """What the model writes between its answer and its stop token, for a
        family whose answer is an element of its own (Kimi K3's closes of the
        answer and of the message); "" for the others. The plain stream, which
        sends the answer as it comes, holds this back (core/inference.py)."""
        if not self.s.thinking.content_open:
            return ""
        return self.s.tokens.msg_close.split(self.s.tokens.gen_stop)[0]
