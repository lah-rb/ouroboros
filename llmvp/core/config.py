#!/usr/bin/env python3
"""
Core Configuration System

This module handles all configuration loading and validation for the LLM MVP project.
It provides a centralized place for managing configuration schemas, discovery,
and global access patterns.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

# --------------------------------------------------------------------
# 1️⃣ Configuration Models (Pydantic)
# --------------------------------------------------------------------


class _StrictSection(BaseModel):
    """Base of every config model: an UNKNOWN KEY IS REFUSED at load.

    Operator, 2026-12-04 (dev/effort_line/QUESTIONS.md D15): "Unknown fields
    should be generally refused if possible." Until then pydantic's default
    ("ignore") dropped any key no model declared, so a misspelt or retired
    key read as live while doing nothing — `prompt.system_prompt` sat in six
    config files (nine configs, counting inheritance) that no code read, and
    every comment that called Config extra="forbid" was wrong. A key that
    should not be validated belongs in DOC_ONLY_KEYS (documentation: tier,
    notes, ...);
    free-form MAPS stay open because they are values, not sections
    (model.ouro_env, generation.logit_bias, the persona names)."""

    model_config = ConfigDict(extra="forbid")


def _strict_default_effort(v: Any) -> Optional[int]:
    """THE rule for a config's ``default_effort`` (a local model's and a
    remote entry's): an int 0-100 or None — never a name, a digit string or
    a bool (True is an int subclass, not "1")."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"default_effort must be an integer 0-100, got {v!r}")
    if not 0 <= v <= 100:
        raise ValueError(f"default_effort must be within 0-100, got {v}")
    return v


class ModelConfig(_StrictSection):
    """Configuration for the LLM model architecture."""

    name: str
    family: str  # Format schema family: "harmony", "chatml", "tekken"
    path: Path
    # THE TWO CONTEXT LIMITS (2026-07-24 context-ladder finding — they are
    # physically distinct and conflating them caused both the gemma reboot
    # and the gpt-oss under-provisioning):
    #   n_ctx             = the SWARM max context: the KV cell allocation.
    #                       In batched mode (kv_unified) it is the SHARED
    #                       pool across all streams and is bounded only by
    #                       wired memory (bytes/tok from the GGUF header).
    #                       In pool mode it is per-instance.
    #   model_max_context = the MODEL max context: the trained per-stream
    #                       positional range (n_ctx_train). No single
    #                       stream — prompt, session, or window — may
    #                       exceed it, regardless of how large the pool
    #                       is. None => n_ctx (single-stream convention,
    #                       correct whenever n_ctx <= n_ctx_train).
    n_ctx: int
    model_max_context: Optional[int] = None
    n_gpu_layers: int
    # WHICH GPU, on a multi-device host. Unset keeps llama.cpp's default,
    # which is split_mode=LAYER — the model is spread across EVERY visible
    # device. On a 3090+3060 box that is the worst possible placement for a
    # fleet: two resident models each straddle both cards and contend on both.
    #
    # Measured on that rig (dev/CUDA_SWARM_2026-08-14.md): two tenants sharing
    # one device serialize completely (S = 1.043, aggregate 0.98x), while one
    # tenant per device is FREE (S = 0.0011, both throughputs unchanged). The
    # whole win depends on being able to say where a model goes, so it is a
    # config field rather than an environment variable — LLMVP holds several
    # models in ONE process and CUDA_VISIBLE_DEVICES cannot differ between
    # them.
    #
    # main_gpu alone is not enough: it names the primary device but LAYER
    # split still spreads across the rest, so pinning requires split_mode
    # "none" as well.
    main_gpu: Optional[int] = None
    # "none" | "layer" | "tensor" (validated below).
    # - layer: whole layers per card, run in turn (pipelined). It adds memory,
    #   not single-stream speed, and wins BATCHED PREFILL: 1.5–1.7x tensor on
    #   8 x 1k prompts on 2x 3090 (2026-09-28).
    # - tensor: llama.cpp's tensor parallelism; every card works on every
    #   layer. +48–60 % decode against one card on 2x 3090 + NVLink.
    # "row" was removed: the CUDA backend no longer provides split buffers, and
    # tensor replaces it.
    split_mode: Optional[str] = None
    # Per-device proportions for split_mode layer or tensor (llama.cpp
    # tensor_split). Deterministic placement for the 3060 layer-split
    # experiment (2026-08-22): the default free-VRAM-proportional split
    # moves with whatever else is resident at load time, which makes an
    # OOM ladder unrepeatable.
    tensor_split: Optional[list] = None
    seed: int
    verbose: bool

    @property
    def stream_context_limit(self) -> int:
        """The per-STREAM token ceiling: min(pool allocation, trained range).
        Every prompt-length guard and session-window threshold keys off
        this — never off n_ctx directly (a 393k pool must not admit a
        200k single-stream prompt into a 131k-trained model)."""
        if self.model_max_context and self.model_max_context > 0:
            return min(int(self.n_ctx), int(self.model_max_context))
        return int(self.n_ctx)

    # Keep the FULL KV for sliding-window-attention layers instead of a 128-token
    # window. Required to make save_state/load_state (and flow_kv_cache) sound on
    # SWA models like gpt-oss-120b: without it the static prefix (~1809 tok) far
    # exceeds the SWA window, so a restored state is inconsistent at the window
    # boundary and the next decode fails with `llama_decode code -3`. Costs extra
    # SWA-layer KV memory (pair with kv_unified). Off by default (dense models
    # don't need it).
    swa_full: bool = False
    # Single unified KV cache cell allocation (vs per-sequence) — pairs with
    # swa_full to bound the memory cost on unified-memory (Metal) hardware.
    kv_unified: bool = False
    # How attention reads a unified cache when several sequences write in one
    # pass (llama.cpp's "kv_rows"). None = llama.cpp's default: ONE ATTENTION
    # SLICE A SEQUENCE, each over that sequence's own cells. False = one
    # attention over the whole cache with a dense mask, every row of the pass
    # in it (the environment switch LLAMA_KV_ROWS_DISABLE, set before the
    # context is made). True = the default, and the switch is cleared if the
    # environment had it.
    #
    # Turn it OFF for many seats that share a long head and write a few rows
    # a step. A backend picks its attention kernel by the rows in a slice
    # (ggml-metal: the few-query kernel under 20 rows), so a slice a sequence
    # leaves every writer on the slow kernel, each scanning the whole head.
    # Qwen3.8-27B Q8_0, an M1 Ultra, a 31,500-token head forked to 16 seats
    # (2026-12-03): 15 writers plain 56.0 -> 65.6 tok/s, drafting three a
    # stream 54.7 -> 93.5. With it off a row scans every seat's cells, so
    # measure on your own load; and measure speculative_scheme again, because
    # where a draft pays moves with it. Only read under kv_unified.
    kv_rows: Optional[bool] = None
    # GGUF metadata the model is loaded with, over the file's own (llama.cpp's
    # kv_overrides): each key to a bool, int, float or string. For a file whose
    # metadata names something this llama.cpp does not know yet, when what it
    # names is known under another name and is SHOWN to be the same. Qwen 4
    # (2026-12-06): `tokenizer.ggml.pre` is "qwen4", which upstream reads as
    # the QWEN35 pre-tokenizer plus ignore_merges; the vocab and merges equal
    # Qwen 3.8's, and on Kippa's texts the merges reach every whole-token word
    # ignore_merges would take (0 of 7,889), so "qwen35" tokenizes the same.
    # Passed to every load of the model: the backend and the tokenizer.
    kv_overrides: Optional[Dict[str, Any]] = None
    # Per-config ceiling (GB) for the swa_full KV preflight: weights + KV must
    # fit under it or the load is refused BEFORE touching Metal. Default 100
    # (see _kv_preflight). A model that legitimately sits above the default
    # declares its own budget HERE rather than relying on an operator
    # remembering OURO_KV_PREFLIGHT_GB at launch — a launch-time ritual is a
    # landmine, and the requirement belongs with the config that has it.
    # Precedence: OURO_KV_PREFLIGHT_GB (operator override) > this > 100.
    kv_preflight_gb: Optional[float] = None
    # Bytes of KV per token as MEASURED on this machine. Set only when the
    # header formula is known wrong for the architecture: it assumes swa_full
    # gives every layer a full-size cache, which over-predicts ~2x on
    # interleaved-SWA models (gemma-4). Re-arms the preflight against real
    # geometry rather than disabling it by inflating kv_preflight_gb.
    kv_bytes_per_token_measured: Optional[int] = None
    # HOST-RAM context checkpoints the binding keeps for "hybrid" models —
    # recurrent/hybrid memory, AND any SWA model run without swa_full. It saves
    # a full context-state copy every 4,096 prefill tokens (at most three per
    # prompt) and retains up to 16 across requests, for prefix reuse past the
    # sliding window. None = the binding's default (16); 0 disables the cache.
    # Measured 2026-10-01: gemma-4-12b on the 3060 box (a 10 GB VM) kept ~0.5 GB
    # per checkpoint and was OOM-killed by HOST RAM (7.7 GB peak) on its third
    # 12-18k-token pack turn — stateless turns over different documents that
    # can never reuse a checkpoint.
    ctx_checkpoints: Optional[int] = None

    # ── PROBE-VERIFIED CEILING: a measurement outranks an estimate ─────
    # Written by `api/main.py --probe-context`, which boots this model at
    # successive n_ctx values and requires each rung to LOAD **and DECODE**.
    # When n_ctx <= probe_verified_n_ctx the arithmetic refusal is skipped:
    # the load has been observed to work on this machine, and a formula
    # cannot overturn that.
    #
    # WHY IT IS NEEDED. The preflight sums KV + the weights FILE size, and file
    # size is not resident footprint for an MoE under mmap. step-3.7 (196B-A11)
    # measured a working ceiling of 138240 that accounts to 146.3GB against
    # 137.4GB physical — the config was demonstrably fine and the arithmetic
    # said impossible. Without this field the guard forbids a ceiling we paid a
    # machine reboot to establish.
    #
    # STALENESS IS THE RISK, so the verification is bound to the weights it was
    # measured against. probe_verified_weights_bytes records the summed shard
    # size at verification time; if the file changes (a requant, a different
    # quant level) the numbers no longer describe this model and the guard
    # falls back to the formula rather than trusting a stale pass.
    probe_verified_n_ctx: Optional[int] = None
    probe_verified_weights_bytes: Optional[int] = None
    flash_attention: bool = False  # DEAD no-op (wrong kwarg name); see flash_attn_type
    batch_size: int = 64  # DEAD no-op (wrong kwarg name); see n_batch
    # The two fields above were silently swallowed by Llama()'s **kwargs (the binding
    # has no `flash_attn`/`batch_size` params). These are the REAL llama.cpp knobs.
    # Defaults preserve the prior EFFECTIVE behavior — flash_attn was AUTO, batch was
    # the n_batch=2048 default — so wiring them changes nothing until explicitly tuned.
    flash_attn_type: str = "auto"  # auto (-1, llama.cpp decides) | on (1) | off (0)
    n_batch: int = 2048  # logical prefill batch (the prior silent default)
    # Micro-batch (llama.cpp n_ubatch); None = the binding's default, 512. A vision
    # model with NON-CAUSAL image attention (gemma) must fit a whole image in one
    # micro-batch -- past it llama.cpp aborts the process (refused upstream of the
    # decode since 2026-12-01). The per-config choice (operator, 2026-12-01): a
    # model that fits its machine with room raises n_ubatch to the projector's
    # image budget (a larger compute buffer); a tight one caps the image instead
    # (vision_image_max_tokens <= n_ubatch, what llama.cpp's own tools do).
    n_ubatch: Optional[int] = None

    # ── RoPE / YaRN overrides ─────────────────────────────────────────
    # All None by default: unset means the parameter is NOT passed to
    # llama.cpp, which then resolves it from GGUF metadata and its own
    # defaults — i.e. exactly the behaviour that existed before these fields.
    #
    # These matter because a GGUF's declared scaling is tuned for the context
    # the publisher targeted, not the one we run. Laguna declares
    # `yarn_attn_factor = 1.4852` (poolside's own guidance says 1.0) and a
    # scaling factor of 128 to stretch an 8192 base to 1M — while we run at
    # 65536, an 8x stretch. Until now none of that was settable OR visible.
    #
    # rope_scaling_type: -1 unspecified | 0 none | 1 linear | 2 yarn
    rope_scaling_type: Optional[int] = None
    rope_freq_base: Optional[float] = None
    rope_freq_scale: Optional[float] = None
    yarn_ext_factor: Optional[float] = None
    yarn_attn_factor: Optional[float] = None
    yarn_beta_fast: Optional[float] = None
    yarn_beta_slow: Optional[float] = None
    yarn_orig_ctx: Optional[int] = None
    # Speculative decoding via the binding's native n-gram-map draft
    # (LlamaNGramMapDecoding): O(1) incremental n-gram lookup over the live context,
    # LOSSLESS (the target verifies every drafted token), zero extra model. Well-suited
    # to the rewrite-heavy mining workload (prior file content is in-context -> long
    # accepted drafts). Forces logits_all=True (extra prefill cost) — BENCHMARK before
    # trusting it; speculative on a MoE under Metal can be net-negative. EAGLE-3 is
    # unreachable from this binding (C++-only). The draft is per-instance (stateful).
    speculative: bool = False
    speculative_ngram_size: int = 3
    speculative_num_pred: int = 10
    # DFlash speculative decoding — BATCHED ENGINE ONLY (2026-10-02). A drafter
    # model (arch `dflash`) reads the target's hidden states at a few layers and
    # proposes up to speculative_n_max tokens per stream per step in one
    # non-causal pass; the target verifies them in the same batch (lossless in
    # distribution). Muse on two 3090s, tensor split: 59 -> 92-111 tok/s per
    # stream, +21% aggregate at 8 streams, pack quality unchanged
    # (dev/bench_spec_decode.py, dev/spec_dflash_smoke.py). Costs ~15% prefill
    # (layer-input extraction on every target decode) and the drafter's
    # weights + a KV cache the size of the target's cell count — q8_0 halves
    # it. n_max 3 measured best (7 slower everywhere; 15 wins only translation
    # and loses at 8 streams). Unset = plain decoding.
    speculative_type: Optional[str] = None  # "dflash"
    speculative_draft_model: Optional[str] = None
    # ── WHICH llama.cpp BINDING (dev/llama_bindings/PLAN.md, 2026-12-01) ─
    # "ouro": LLMVP's own bindings (llmvp/ouro_llama): a C shim compiled
    # against one llama.cpp tree into a bundle under ~/llmvp_backends/<name>
    # (llmvp.py --build-bundle). The bundle is `ouro_bundle`, else
    # $OURO_LLAMA_BUNDLE, else the machine's own default,
    # ~/llmvp_backends/default (a symlink to one bundle: one pointer per
    # machine swaps the llama.cpp its configs run on). Name a bundle here
    # only when the config needs one tree (a streaming bundle).
    # "fork": the JamePeng llama-cpp-python fork.
    # "auto" (THE DEFAULT since 2026-12-09, operator: "get everyone using
    # ouro_llama as the default"; it was "fork"): ouro wherever ouro serves
    # the config, the fork where it does not. Ouro does not serve
    # decode_mode pool (generation through the fork's Llama.generate was
    # dropped, operator 2026-12-01; n-gram speculation is pool-only and went
    # with it) or the handler vision path. The validator below replaces "auto" with
    # the binding it resolved to, so every reader sees "ouro" or "fork", and
    # the boot log says which and why. Stating "ouro" on a config it cannot
    # serve is still refused. One binding per process.
    llama_backend: str = "auto"
    ouro_bundle: Optional[str] = None
    # MoE expert STREAMING (a streaming bundle, ouro only; 2026-12-01, M5): routed
    # experts load from disk into a per-layer cache on the cards (llama.cpp PR
    # #25294 + dev/moe_stream's patches). slots = experts cached per layer
    # (llama-server's --moe-stream-cache Ns); io_threads / direct as its flags.
    moe_stream: bool = False
    moe_stream_slots: Optional[int] = None
    moe_stream_io_threads: Optional[int] = None
    moe_stream_direct: bool = False
    # The ROUTING LEAN (NOT exact): the router favours experts already in the
    # slots, by this many logits, in both the routing and the read-ahead's guess
    # (LLAMA_MOE_STREAM_ROUTE_LEAN / _LOOKAHEAD_LEAN). None = exact. Its own field
    # so a lean config extends the base without restating its ouro_env (extends
    # replaces a nested map, it does not merge it).
    moe_stream_lean: Optional[float] = None
    # Environment for the bundle's loader, set in this process before the model
    # loads (the streaming patches read LLAMA_MOE_STREAM_* / GGML_* knobs at
    # load). Ouro only: the knobs belong to a bundle, and one bundle per process.
    ouro_env: Dict[str, str] = Field(default_factory=dict)
    speculative_n_max: int = 3
    speculative_draft_cache_type: str = "q8_0"
    # GGUF metadata the DRAFTER is loaded with, over its file's own: what
    # kv_overrides below is for the model, for the drafter's own load. Kept
    # apart because a drafter is another architecture, whose keys are not the
    # model's. Qwen 4's drafter (2026-12-06) names the pre-tokenizer "qwen4"
    # as the model does, and needs the same "qwen35".
    speculative_draft_kv_overrides: Optional[Dict[str, Any]] = None
    # Draft only while at most this many streams are writing in the step;
    # with more, every stream decodes plainly that step. The choice is made
    # each step, so drafting takes up again the moment streams finish: the
    # drafter goes on reading every decoded row meanwhile, which is what
    # standing down still costs. A verify step writes n_max + 1 rows a stream
    # where a plain step writes one, and on a machine whose batches are
    # already full that costs more than the accepted drafts give back
    # (Qwen3.8-27B on Metal, 2026-11-29: 1.2-1.9x at 1 to 4 streams, 0.8-0.9x
    # at 8 and 16). None = draft at any load.
    speculative_max_streams: Optional[int] = None
    # How many tokens each stream drafts, by the number of streams writing in
    # the step: entry i is the block when i + 1 streams are writing; 0, or a
    # load past the end of the list, decodes that step plainly. Decided each
    # step, like speculative_max_streams, which it replaces (the list's length
    # is where drafting stops). WHY a block by load: the cost of a decode step
    # rises in flats by the rows in the whole batch (on Metal, tiles of eight
    # rows), and a verify step writes streams x (block + 1) rows, so the block
    # that pays best shrinks as streams are added (Qwen3.8-27B on an M1 Ultra,
    # 2026-11-29: 4 a block for one stream, 3 for two, 1 for four, none from
    # five). The flats are the machine's, the weights' and the build's:
    # measure them with llmvp.py --draft-scheme, which writes this list. Every
    # entry at most speculative_n_max, which sizes the rollback ring.
    # None = speculative_n_max at every load (speculative_max_streams applies).
    speculative_scheme: Optional[List[int]] = None
    # ── THE TWO THINKING LEVERS (operator design, 2026-08-03) ──────────
    # Together these make a config instantly auditable for how it will act
    # when called, replacing the old ambiguous bool.
    #
    # thinking_available: does the MODEL support thinking at all (a fact
    # about the weights/template, not a policy): devstral false,
    # mistral-medium true. When false, every reasoning surface is
    # suppressed — no dial line, no opener, levels inert.
    thinking_available: bool = True
    # thinking: the POLICY (ternary). Resolved by formats/effort.py.
    #   "on"          -> every request serves the default_effort point (the
    #                    config states its own "on"; operator 2026-12-04,
    #                    D4). That point must THINK — refused at load
    #                    otherwise. default_effort unset -> the family's
    #                    HIGHEST point (back-compat). Always think; never
    #                    adapt.
    #   "off"         -> every request serves the LOWEST point with the
    #                    think gate closed (gpt-oss 'Reasoning: low', hy3
    #                    'no_think', qwen the pre-closed block).
    #   "per_request" -> the request's effort is honored; a request WITHOUT
    #                    one gets default_effort (unset -> 0, the cheapest
    #                    point) — adaptive serving consults the router.
    # Legacy bools are coerced: true -> "on", false -> "off".
    thinking: str = "per_request"
    # ── THE EFFORT LINE (2026-12-04, dev/effort_line/DESIGN.md) ─────────
    # default_effort: the effort (0-100) an unrouted request gets AND the
    # point the cached static head is built at (the resting head on
    # SEQ_STATIC between head swaps). None -> 0. Under thinking "on" it is
    # the point EVERY request is served at (it must think). Gate families
    # (gemma, deepseek41) keep a per-turn gate, but their HEAD is this point's for
    # the whole server: gemma needs >= 50 to keep <|think|> in the head;
    # deepseek41 writes its effort line only when this lands in 1-100.
    default_effort: Optional[int] = None
    # effort_points: override the FAMILY's effort points for this model
    # (the same shape as a format yaml's `effort.points`: a list of
    # {at, think, line}); the family's native range, if any, stays. For a
    # model whose card places its settings differently from its family's.
    # A point inside the family's range could never be served (the range
    # wins), so it is refused at load (QUESTIONS.md #33; it used to fail
    # only at boot, in the head build).
    effort_points: Optional[List[Any]] = None
    # DEPRECATED ALIAS (transition; wave 2 rewrites the configs): the old
    # default-head LEVEL name. Mapped through formats.effort.LEGACY_NAMES
    # into default_effort when default_effort is unset (low 10, medium 50,
    # high 75, xhigh/max 100). It was "a reasoning effort level rendered as
    # a 'Reasoning: <level>' line in the system block (harmony +
    # Step/chatml); None -> the family default; inert for binary families".
    thinking_mode: Optional[str] = None

    @field_validator("default_effort", mode="before")
    @classmethod
    def _validate_default_effort(cls, v):
        return _strict_default_effort(v)

    @field_validator("effort_points", mode="before")
    @classmethod
    def _validate_effort_points(cls, v):
        # Validated by the format schema's own shape (formats/schema.py) so a
        # config override and a family yaml can never accept different
        # things. Imported here, not at module level: this module's BaseModel
        # namespace is what reference.yaml's coverage test walks.
        if v is None:
            return None
        from formats.schema import EffortSpec

        if not isinstance(v, list):
            raise ValueError(
                "effort_points must be a list of {at, think, line} points "
                f"(a format yaml's effort.points), got {type(v).__name__}"
            )
        return list(EffortSpec(points=v).points)

    @field_validator("thinking", mode="before")
    @classmethod
    def _coerce_thinking(cls, v):
        # Legacy bool configs (and YAML true/false) map onto the ternary.
        if isinstance(v, bool):
            return "on" if v else "off"
        if v not in ("on", "off", "per_request"):
            raise ValueError(
                f"thinking must be on|off|per_request (or a legacy bool), got {v!r}"
            )
        return v

    @model_validator(mode="after")
    def _strip_spellings_agree(self):
        # Two spellings of one policy: the legacy resident-only flag is an alias
        # for strip_prior_reasoning. Both stated and different is a config that
        # says two things — refuse it rather than pick one silently.
        if (
            self.strip_prior_reasoning is not None
            and "resident_strip_reasoning" in self.model_fields_set
            and bool(self.resident_strip_reasoning) != bool(self.strip_prior_reasoning)
        ):
            raise ValueError(
                "resident_strip_reasoning and strip_prior_reasoning disagree — "
                "state the policy once, as strip_prior_reasoning"
            )
        return self

    @model_validator(mode="after")
    def _thinking_requires_availability(self):
        # An unavailable model cannot be "on": force the policy off so the
        # config cannot claim behavior the model cannot deliver.
        if not self.thinking_available and self.thinking != "off":
            self.thinking = "off"
        return self

    # Session continuity policy. When true (the DEFAULT), sessions keep a
    # token history and FULLY RE-PREFILL each turn from the pristine static
    # snapshot — whole-state restore, the one rollback every architecture
    # supports. When false, sessions splice per-turn KV state via
    # save_state/load_state (+ tail seq_rm) — incrementally cheaper, but it
    # is the OPT-IN fast path now, not the default.
    #
    # Default true for SAFETY. save_state is unsound for hybrid/recurrent
    # models (Qwen3-Next; upstream llama.cpp #22384, #19794 — recurrent
    # state can't be partially rolled back) AND its serialized blob
    # overflows an int boundary on deep sessions of large models (measured:
    # gpt-oss-120B, a session ~40 turns deep → "Negative size passed to
    # PyBytes_FromStringAndSize", killing the turn). Full-replay never
    # serializes state, so it sidesteps both. Cost is re-prefill that grows
    # with session depth, but the A/B (dev/archive/state_exp) measured it
    # wall-clock-neutral on a real workload — concentrated in deep-session
    # tails (+44% prefill at P90) while the mean is flat. Set false only
    # where the minor speed gain matters and the model is a plain
    # transformer running shallow sessions.
    session_full_replay: bool = True
    # Emit the family's template BOS for THIS model? None = follow the family
    # spec (formats/*.yaml tokens.bos). Exists because the two Mistral builds
    # disagree despite IDENTICAL tokenizer metadata (add_bos_token absent from
    # both, same bos_id): Medium-3.5 (arch mistral3) REQUIRES the <s> and
    # produces character salad without it, while Small-4 (arch mistral4) breaks
    # WITH it (spams a control token / returns empty) and is correct without.
    # Both official templates specify <s>, so this deviates from the template
    # on evidence — suspected llama.cpp arch-level BOS handling difference.
    # Verify per model with a trivial prompt; do not assume.
    template_bos: Optional[bool] = None

    # Per-flow static-prefix KV cache (OPT-IN, default off — unproven). A
    # request carrying a flow_cache_key + its static prefix (persona + fixed
    # instructions) gets that prefix's KV pinned via save_state() on first use
    # and restored via load_state() on later visits, so only the dynamic tail is
    # prefilled — the per-flow generalization of the global static buffer.
    # Build uses reset()+eval(); serve uses load_state()+generate() — NEVER
    # load_state()+eval(), which trips gpt-oss's sliding-window cache. Same
    # save_state caveats as session_full_replay=false: sound only for plain
    # transformers (NOT recurrent/hybrid like Qwen3-Next) — but each flow state
    # is a single SHALLOW prefix (~the global-buffer size), not a deep session,
    # so it sidesteps the deep-session blob overflow. LRU-bounded.
    flow_kv_cache: bool = False
    flow_kv_cache_max: int = 8
    # Resident in-context sequence cache (OPT-IN, default off). Replaces the
    # whole-context save_state/load_state KV reuse with RESIDENT sequences: the
    # static prefix lives on its own seq_id (SEQ_STATIC), and each request/session
    # forks it (llama_memory_seq_cp) onto a working seq — KV stays live in the
    # context, never serialized. This sidesteps the deep-session save_state blob
    # overflow ENTIRELY (no blob), and a memoryful session appends to its resident
    # seq instead of re-prefilling its whole history each turn (kills the
    # full_replay cost). Mirrors llama-server's slot pattern; built on the seq
    # primitives our llama-cpp-python exposes (n_seq_max, memory_seq_cp/rm,
    # llama_state_seq_*). REQUIRES memory_can_shift() (set by swa_full on SWA
    # models like gpt-oss; true on can-shift hybrids like Qwen3-Next; FALSE on
    # pure-recurrent state) — the warm-up gate forces this off and falls back to
    # the legacy save_state/full_replay path when can_shift is false. Validated
    # bit-identical vs the legacy path in dev/cache_strategy_stress.py.
    resident_seq_cache: bool = False
    # HYBRID BATCHED (dev/caching/HYBRID.md §4, 2026-10-11; OPT-IN). Lets a hybrid /
    # recurrent model (qwen3-next DeltaNet, the qwen3.5/3.8 GDN line) run
    # decode_mode: batched in a RESTRICTED memory profile: the stateless subset
    # only -- seats fork / append / clear, N streams per step, per-seat state
    # moves. Probed on CPU, CUDA and Metal (dev/hybrid_seq_ops_probe.py): those
    # ops hold on both families, while a partial seq_cp and a front seq_rm are
    # ACCEPTED and corrupt the recurrent state silently, and seq_add aborts the
    # process on GDN. So under this flag the engine refuses windowing, head
    # splices and partial flow pins; sessions run FULL REPLAY (the resident
    # cache is forced off: its purge / strip / window are tail and middle
    # surgery); the snapshot, flow and reasoning bands are not allocated (each
    # reserved seq costs a whole recurrent state, 50-80 MB).
    # Requires decode_mode: batched + kv_unified; not resident_seq_cache/swa_full.
    # Since 2026-12-01 the same profile also serves a sliding-window model run on
    # WINDOWED caches (cache_strategy: windowed_batched, swa_full false): its whole-
    # seq ops are exact on a window, and the pressure rewind checks the window.
    #
    # A DFlash drafter (speculative_type) is ALLOWED since 2026-11-29. Its
    # rejected rows are cut with a tail seq_rm, which recurrent state refused;
    # llama.cpp now keeps a ring of recurrent-state snapshots a sequence
    # (context param n_rs_seq, the qwen35 architectures) and accepts a cut of
    # the last decode's rows inside it. The backend asks for a ring of
    # speculative_n_max + 1; the engine drafts only when the context granted
    # it, and checks every cut. Probed on Qwen3.8-27B on Metal: exact
    # (dev/rs_rollback_probe.py). A ring costs one recurrent state a snapshot
    # a sequence (157 MB a seat at ring 4 on that model).
    # A windowed model WITHOUT recurrent state needs no ring (2026-12-09): a
    # rejected row is a plain attention cell, and every cut is checked against
    # the window the cache still holds (seq_pos_min <= pos - window + 1;
    # dev/llama_bindings/window_draft_cut_probe.py).
    hybrid_batched: bool = False
    # In-place reasoning strip for RESIDENT memoryful sessions (Factor 4). When on
    # (and resident_seq_cache is active and the model is a thinking family), each
    # finished turn's analysis/CoT is dropped from the live KV via truncate-and-
    # replay (memory_seq_rm + re-eval the clean final answer), so prior-turn CoT
    # never accumulates — the harmony-compliant multi-turn form (keep prior
    # answers, drop prior reasoning), and a large context-size reduction on deep
    # thinking sessions. Skips truncated turns (no clean answer to replay). No-op
    # for non-thinking families. Validated on gpt-oss (harmony).
    # Now the legacy spelling of strip_prior_reasoning (below), which also
    # covers full-replay sessions on hybrids via turn rollback.
    resident_strip_reasoning: bool = False
    # PRIOR-TURN REASONING STRIP, every session path (2026-09-22). None inherits
    # resident_strip_reasoning (the older, resident-only spelling; setting both
    # to different values is refused at load). True drops each finished turn's
    # reasoning from the session's context and keeps its answer in the
    # template's no-reasoning form. Resident sessions strip in place (tail rm +
    # replay the answer); full-replay sessions on a hybrid/recurrent model strip
    # by TURN ROLLBACK (inference/turn_checkpoint.py: restore the turn's
    # recurrent checkpoint, replay the turn prompt + the answer) — never by
    # re-prefilling the history. Inert on batched seats and on memories that
    # refuse tail removal. Set it from the family's multi-turn convention
    # (reference.yaml step 3c) or as an operator override recorded in the
    # config header — qwen4exp's 2026-09-22 session walk reached 184k tokens by
    # file 5 of 6 carrying every prior turn's thinking.
    strip_prior_reasoning: Optional[bool] = None
    # A turn that produced NO answer — a prefilled think that never closed (cut
    # at the budget or the context ceiling) or a closed think with empty content
    # — is rolled back out of a replay session's context instead of committed,
    # where it would sit as a context-sized non-answer under every later turn.
    # None = auto: on wherever turn rollback exists (backend turn_rollback mode
    # partial/seq_rm); False keeps such turns.
    drop_answerless_turns: Optional[bool] = None
    # Resident SESSION flow-fork (OPT-IN, default off). When a memoryful session is
    # started with a flow_key + static_prefix (an invariant per-flow preamble ABOVE
    # the global static — e.g. per-agent role/tool framing), turn 0 forks the pinned
    # [global static + flow head] resident seq onto the live session seq (BUILD once
    # per instance, HIT after) so only the first user message prefills, instead of
    # re-prefilling the preamble on every new session. Reuses the Phase 2 flow band
    # (seqs [SEQ_FLOW_BASE, +flow_hot_set)); allocates it even when flow_kv_cache is
    # off. Requires resident_seq_cache active (can_shift). Windowing then preserves
    # the flow head (per-session static base), not just the global static. Turn-0
    # win only (turns 1+ are already flat); valuable for high-churn short sessions
    # with a large shared preamble. Validated bit-identical fork==fresh-prefill.
    # Default ON: it is gated on resident_seq_cache being active (can_shift), and
    # is a pure no-op unless the agent threads a flow_key + static_prefix into
    # start_session — so it only activates where the resident cache is on AND the
    # caller opts a session in. Reclaims the cross-session persona re-prefill
    # (~15% of wall-clock on session-heavy runs). seq_cp only — no save_state, so
    # the flow_kv_cache corruption class does not apply.
    resident_session_flow_fork: bool = True
    # Semi-permanent session snapshots (the curator's ingest-once tier). A session
    # may pin its current KV under a key (sessionSnapshot mutation); later sessions
    # fork from it (SessionConfig.from_snapshot) paying ~zero prefill, until an
    # explicit purgeSnapshot — the snapshot survives session end/TTL. Hot layer =
    # a reserved seq band ABOVE the flow band, sized by this field (0 disables the
    # band); cold layer = the captured token list, which survives context refresh
    # and instance mismatch by re-prefill, and IS the whole mechanism on models
    # where resident is inactive (recurrent: snapshot degrades to token-history
    # storage — identical API, telemetry marks the mode). Snapshots share the
    # n_ctx cell budget: capture is capacity-checked and rejected loudly, and
    # WINDOWING IS FORBIDDEN on snapshot-linked sessions (seq_add would shift
    # cells the snapshot seq shares — see SessionSnapshotOverflow).
    session_snapshot_max: int = 2
    # Age sweep for crash-orphaned snapshots (orphan reaper): a client that
    # dies between sessionSnapshot and purgeSnapshot would otherwise hold
    # the registry entry + capacity slot for the server's lifetime. Sized
    # for the curator's per-paper lifecycle (minutes) with a wide margin;
    # 0 disables for workloads that pin snapshots deliberately for days.
    session_snapshot_ttl_s: float = 7200.0
    # Proactive in-process context refresh (see backend._refresh_loop): the
    # LLMVP process sours under sustained inference volume (output degrades
    # to agentic action-stubs; memory staleness-is-llmvp-process-level —
    # ~3h intensive single-mission, ~8.5h two-mission batched). These two
    # knobs previously existed only as getattr-ghosts the schema rejected;
    # now declared. interval = requests between OPPORTUNISTIC refreshes
    # (fires only when idle); seconds = wall-clock CAP that fires even
    # under load.
    context_refresh_interval: int = 75
    context_refresh_seconds: int = 1800
    # Drain window for refreshing UNDER LOAD (0 = legacy: defer while
    # busy — which starves forever under continuous multi-mission load,
    # the 2026-07-16 bossgame souring). When > 0: admission gate closes,
    # in-flight work gets drain_s to finish; stragglers are then
    # force-cleared — sessions expire through their normal listener path,
    # streams retire RETRIABLE (same client recovery as KV eviction) —
    # and the context rebuilds in-process (~7s; weights stay loaded).
    context_refresh_drain_s: float = 0.0
    # Quiet period before a proactive refresh, in seconds (0 = none: the two
    # triggers above fire as soon as they are met, as long missions want).
    # When > 0, neither fires until no request has arrived and nothing has
    # been generated for this long, so the rebuild lands in a lull and not at
    # the start of a burst of questions. For a server whose static head takes
    # minutes to pin again (Kippa's 29k tokens: about two minutes) a refresh
    # fired just after the first question of a session made the next one wait
    # (2026-12-01). It also keeps a refresh from firing while busy, drain or
    # not.
    context_refresh_quiet_s: float = 0.0

    # Per-request reasoning HEAD-SWAP (OPT-IN, default off). When on (+ resident
    # cache active + a family whose effort points render distinct lines into
    # the head), warmup builds a system head per distinct effort-point LINE on
    # a reserved seq band ABOVE the snapshot band, and a session turn carrying
    # `effort` forks the head its point renders onto the live seq at turn 0 —
    # so a caller (e.g. deep_search condense) can run a whole session at a low
    # effort without a server restart. seq_cp only (no save_state). The
    # default point (`default_effort`; it was `thinking_mode`'s level) reuses
    # SEQ_STATIC, so only the OTHER lines get a pinned head. A value inside a
    # family's native range (deepseek41) has no pinned head. Since 2026-12-04
    # a gate family keeps its non-thinking heads out of sessions (the gate
    # closes those turns; dev/effort_line/HEAD_SWAP.md §7).
    reasoning_head_swap: bool = False
    # SHORT-WINDOW GRAFT PINS (2026-12-04, inference/head_graft.py; the
    # operator: "an economy play that should be supported where available").
    # A pinned head is assembled from the default head: its prefix copied, the
    # changed tokens plus `reasoning_head_graft_window` after them evaluated,
    # the rest copied. Near-exact as measured (trajectory KL 0.0075 on
    # gpt-oss-20b, 0.0015 on gemma-4-12b; quality judged level), a few ms
    # instead of a head prefill, and under kv_unified each pinned level shares
    # the default head's cells outside its window. Applies only where it is
    # sound -- an attention-only model, kv_unified, full-size SWA caches, a
    # head of the default's length -- and falls back to the full build
    # otherwise; the boot log says which and why.
    reasoning_head_graft: bool = True
    # Tokens recomputed after the last changed one. Measured need: 2 on
    # gpt-oss-20b, 4 on gemma-4-12b; the one-token graft (no window) reasons
    # like its source head, so the floor is 1. 16 is margin.
    reasoning_head_graft_window: int = Field(default=16, ge=1)

    # ── VISION ────────────────────────────────────────────────────────
    # The multimodal projector that sits beside a VL-capable model. Setting
    # this is what turns the vision endpoint on; absent means text-only, which
    # is why every existing config stays valid untouched.
    #
    # COSTS NO EXTRA WEIGHTS. mtmd_init_from_file binds the llama_model, not a
    # context, so the projector attaches to the model already resident (muse:
    # 1.40GB beside 19.65GB). What it DOES cost is a private single-seq context
    # — see _create_vision_instance. The projector must never be attached to a
    # pooled instance: MTMDChatHandler is hard-coded to seq_id=0 and calls
    # memory_clear(True) on a prefix mismatch, which would obliterate
    # SEQ_STATIC, the flow band, the snapshot band and every pinned reasoning
    # head while the text path kept running and silently produced wrong output.
    mmproj_path: Optional[Path] = None
    # Which llama-cpp-python MTMD handler renders the vision prompt. None =
    # resolve from `family` (the way formats/registry.py resolves a renderer),
    # falling back to GenericMTMDChatHandler. Name one explicitly when the
    # family default is wrong: the family handlers pin the model's own
    # BOS/EOS/image tokens where Generic only infers a template, which is the
    # leading explanation for qwen3.6-35b-a3 returning zero tokens under
    # Generic in the 2026-08-11 bake-off.
    vision_handler: Optional[str] = None
    # WHICH PATH serves vision when the batched engine does not (2026-10-06).
    # "auto"/"private": the RENDERER-DRIVEN private path -- the repo's own
    # family prompt (reasoning heads, forced or open content channel), media
    # installed through the instance's mtmd context, LLMVP's generate loop,
    # the shared answer finisher -- with the mtmd handler as its fallback.
    # "handler": the handler path only (its GGUF chat template and decode
    # loop): paddle keeps it until an A/B against the OCR it was tuned on.
    vision_path: Literal["auto", "private", "handler"] = "auto"
    # Window for the vision context. Small on purpose — it is per-request and
    # carries no static prefix, so it needs room for one image plus a turn,
    # not a session.
    vision_n_ctx: int = 8192
    # The projector's image token budget (mtmd image_max_tokens); None = the
    # projector's own. Cap it at n_ubatch on a tight machine for a non-causal vision
    # model (see n_ubatch); a smaller budget means a lower-resolution image.
    vision_image_max_tokens: Optional[int] = None
    # How many PRIVATE single-sequence vision contexts to serve from.
    #
    # 1 (the default) preserves the original single-instance behaviour.
    # Raise it for a vision workload that fans out — PaddleOCR fires region
    # crops concurrently and its subprocess path was MEASURED to saturate at
    # 4 (2026-08-12), so a 1-wide pool serves those crops strictly serially
    # and gives back exactly that parallelism.
    #
    # WIDTH IS CONTEXTS, NOT SEQUENCES, and that is the whole safety argument.
    # MTMDChatHandler.__call__ is written against seq 0 and keeps its token
    # ledger on the Llama object (`n_tokens`, `input_ids`), so N sequences in
    # ONE context would race on that ledger no matter what seq id the eval
    # was handed. N contexts each holding one sequence keeps every one of the
    # handler's assumptions true by construction. Weights are shared
    # (mtmd_init_from_file binds the MODEL), so the cost is KV only:
    # vision_n_ctx x kv_bytes_per_token x width.
    vision_pool_size: int = 1
    # ── BATCHED VISION (2026-08-26 build; dev/BATCHED_VISION doc) ──────
    # Route vision requests through the batched multi-seq text engine:
    # image embeddings are encoded once (process-wide mtmd context) and
    # decoded onto an ordinary working seat's seq, so N vision streams
    # cost KV only — no per-stream 1.2 GiB compute buffer. Requires
    # decode_mode: batched. The dedicated pool path stays as the
    # fallback and serves whenever this is false or an install fails.
    vision_batched: bool = False
    # Client-side cap on concurrent batched-vision streams (a semaphore
    # in run_vision_completion). Seats are the hard bound; this keeps
    # vision from starving text lanes of seats.
    vision_batched_max_streams: int = 3
    # Parallel mtmd ENCODER contexts for the batched path (an encode is a
    # ViT+projector forward; one context runs one at a time). 1 keeps the
    # single process-wide encoder. Each additional context uploads a full
    # projector copy (~1 GB for paddle's mmproj) on the projector device —
    # VRAM buys encoder concurrency and nothing else; the preflight counts
    # it. Raise this when encode is the measured serial stage (paddle
    # crops: constant 57-73 ms each, ~38% of a request — the reason the
    # first batched-serving cell was throughput-flat, 2026-08-29).
    vision_batched_encoders: int = 1
    # Offload the mtmd projector to the GPU. TRUE IS NOT "the model's GPU":
    # the handler's signature is (mmproj_path, verbose, use_gpu, ...) with no
    # device index anywhere, so mtmd allocates on the DEFAULT device — device
    # 0 — no matter what main_gpu says. On a multi-GPU host that means a model
    # pinned to card 1 still puts its projector on card 0, and the memory
    # governor charges it there (resident_models.footprint_by_device).
    #
    # Set false to keep the projector in host RAM instead, which is the escape
    # hatch when device 0 is full: it costs image-encode speed, not fidelity.
    vision_projector_gpu: bool = True
    # ggml backend NAME ("CUDA1", "Metal") to put the projector on, overriding
    # the default-device behaviour above. This exists because clip.cpp reads
    # MTMD_BACKEND_DEVICE via getenv at every mtmd_init_from_file — the one
    # placement control the C API offers — and the backend exports it around
    # handler construction, giving per-MODEL projector placement from config.
    # None = mtmd's default (first GPU device). Ignored when
    # vision_projector_gpu is false.
    vision_projector_device: Optional[str] = None
    # Reject an image larger than this rather than letting mtmd OOM. 32MB.
    vision_max_image_bytes: int = 33_554_432
    # Directories a vision request may read image PATHS from. Empty = paths are
    # refused entirely and only inline base64 is accepted. This is a security
    # boundary, not a convenience: without it the endpoint is an arbitrary file
    # read for anything that can reach the port.
    vision_image_roots: list[str] = Field(default_factory=list)

    @field_validator("split_mode")
    @classmethod
    def _validate_split_mode(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        normalized = str(v).strip().lower()
        if normalized == "row":
            raise ValueError(
                "split_mode 'row' is no longer supported: llama.cpp's CUDA backend "
                "dropped split buffers ('device CUDA0 does not support split buffers'). "
                "Use 'tensor' (tensor parallelism, its replacement) or 'layer'."
            )
        allowed = {"none", "layer", "tensor"}
        if normalized not in allowed:
            raise ValueError(
                f"split_mode must be one of {sorted(allowed)} or null, got {v!r}"
            )
        return normalized

    # ── DEPRECATED ALIAS: thinking_mode -> default_effort (transition) ──
    @field_validator("thinking_mode")
    @classmethod
    def _validate_thinking_mode(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        from formats.effort import LEGACY_NAMES

        normalized = v.strip().lower()
        if normalized not in LEGACY_NAMES:
            raise ValueError(
                f"thinking_mode (deprecated: use default_effort) must be one of "
                f"{sorted(LEGACY_NAMES)} or null, got {v!r}"
            )
        return normalized

    @model_validator(mode="after")
    def _thinking_mode_alias(self):
        # The old default-head level becomes default_effort through THE one
        # legacy table. Both stated: default_effort is the real field and
        # wins; the old name is ignored (it is a spelling, not a policy).
        if self.default_effort is None and self.thinking_mode is not None:
            from formats.effort import LEGACY_NAMES

            self.default_effort = LEGACY_NAMES[self.thinking_mode]
        return self

    @model_validator(mode="after")
    def _effort_settings_fit_the_family(self):
        """The effort settings, checked against the FAMILY's effort block at
        LOAD (2026-12-04) rather than at boot:

        * QUESTIONS.md #33 — an ``effort_points`` override with a point inside
          the family's native ``range``: the range always wins there, so the
          point could never be served (dead configuration that reads as
          live). It used to surface only in the backend's head build.
        * D4 — policy "on" serves ``default_effort``'s point to every request
          (unset: the family's top point). "On" means always think, so the
          point it serves must think.

        Defined LAST so it runs after the thinking_mode alias has filled
        default_effort and an unavailable model has been forced "off". A
        family with no format yaml is the boot's error to report (nothing can
        render it); this check stands down rather than refuse a config for a
        reason it cannot name."""
        if not self.effort_points and self.thinking != "on":
            return self
        from formats.registry import load_schema

        try:
            schema = load_schema(self.family)
        except FileNotFoundError:
            return self
        rng = schema.effort.range
        if self.effort_points and rng is not None:
            inside = [p.at for p in self.effort_points if rng.contains(p.at)]
            if inside:
                raise ValueError(
                    f"model.effort_points {inside} lie inside family "
                    f"{self.family!r}'s native effort range [{rng.lo}, {rng.hi}] "
                    "and could never be served (a value in the range renders "
                    "natively); place the override's points outside it"
                )
        if self.thinking == "on":
            from formats.effort import resolve_effort

            served = resolve_effort(schema, None, model_cfg=self)
            if not served.think:
                where = (
                    f"default_effort {self.default_effort}"
                    if self.default_effort is not None
                    else "the family's top point (default_effort unset)"
                )
                raise ValueError(
                    f"model.thinking 'on' serves {where} to every request, and "
                    f"that point ({served.at}, family {self.family!r}) does not "
                    "think; set default_effort to a thinking point, or use "
                    "thinking 'per_request' / 'off'"
                )
        return self


class PromptConfig(_StrictSection):
    """Configuration for prompt formatting.

    Most prompt formatting is now driven by the format schema
    (determined by model.family).  This section only holds the
    persona file path for developer instructions.
    """

    persona_file: Optional[Path] = None  # Path to SOUL.md or equivalent
    tools_file: Optional[Path] = None  # Path to tools definition file


class GenerationConfig(_StrictSection):
    """Configuration for text generation parameters."""

    max_tokens_default: Optional[int] = None
    temperature_default: Optional[float] = None
    top_p: Optional[float] = None
    streaming_default: Optional[bool] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    presence_penalty: Optional[float] = None
    repeat_penalty: Optional[float] = None

    # Shared lookback window for repeat/frequency/presence penalties
    # (llama.cpp penalty_last_n). The library default (64 tokens) is blind
    # to paragraph-scale repetition — the live qwen3 deliberation orbits
    # cycle at ~800 tokens (dev/qwen3_loop_research.md). Set ~2048 on
    # GDN-hybrid configs so presence/repeat penalties actually see the
    # cycle. None => library default (64).
    penalty_last_n: Optional[int] = None

    # DRY sampler (Don't Repeat Yourself) — the purpose-built long-period
    # repetition breaker: penalizes continuing a sequence that would extend
    # a match against earlier output, with penalty growing exponentially in
    # match length (multiplier * base^(len - allowed_length)). An ~800-token
    # verbatim cycle is astronomically penalized where classic penalties
    # (windowed, per-token) never fire. Enable on Qwen3 GDN-hybrid configs
    # (dry_multiplier ~0.8); 0/None => disabled (sampler untouched).
    dry_multiplier: Optional[float] = None
    dry_base: Optional[float] = None  # default 1.75 when DRY enabled
    dry_allowed_length: Optional[int] = None  # default 2 when DRY enabled
    dry_penalty_last_n: Optional[int] = None  # default -1 (whole context)

    # Frequency penalty (llama.cpp penalty_freq). Separate from presence:
    # scales with how OFTEN a token appeared, not merely whether it did.
    penalty_freq: Optional[float] = None
    # Hard cap on THINKING length for reasoning models. On overrun llama.cpp
    # forces the reasoning_end tag, so an answer still follows instead of the
    # model reasoning to max_tokens and returning nothing. -1/None =
    # unrestricted, 0 = end immediately, N > 0 = token budget. Laguna-S-2.1
    # reasoned to the 32768 cap without emitting an answer; this bounds it
    # WITHOUT giving up reasoning entirely (thinking: false is the blunt form).
    reasoning_budget: Optional[int] = None
    # Reasoning delimiters the budget forces; default to the chatml-family tags.
    reasoning_start: Optional[str] = None
    reasoning_end: Optional[str] = None
    # {token_id: bias} applied at sampling; large negative effectively BANS a
    # token. Present for models that emit native tool-call tokens unprompted
    # (laguna emits <tool_call> = id 25 in 41% of turns against an explicit
    # prohibition, with no tool syntax anywhere in the prompt).
    logit_bias: Optional[dict] = None

    # Degeneration retry — when a SESSION turn aborts with
    # DegenerateGenerationError (repetition guard or long-cycle guard), the
    # purge machinery has already restored the pre-turn state; with this
    # enabled the turn is re-driven ONCE at the recovery recipe below
    # before the error surfaces. The recipe is Qwen's own recommendation
    # for the endless-repetition failure (temp 1.0 + presence 1.5 — see
    # dev/qwen3_loop_research.md). Off by default.
    degen_retry_enabled: Optional[bool] = None  # None => disabled
    degen_retry_temperature: Optional[float] = None  # default 1.0
    degen_retry_presence_penalty: Optional[float] = None  # default 1.5

    # Degenerate-repetition guard (see llmvp/inference/repetition.py). Aborts a
    # turn that collapses into token-level repetition (e.g. the Gemma-4 defect)
    # instead of letting it fill max_tokens (~1h hang). On by default for every
    # model; set ``repetition_guard_enabled: false`` per-config to disable. Not a
    # llama.cpp sampler param — sampler defaults are untouched.
    repetition_guard_enabled: Optional[bool] = None  # None => enabled
    repetition_max_run: Optional[int] = None  # default 48 (see repetition.py)
    repetition_max_cycle_period: Optional[int] = None  # default 8
    repetition_min_cycle_reps: Optional[int] = None  # default 12

    # Long-cycle guard (see llmvp/inference/runaway_capture.py). The
    # repetition guard's horizon is 8-token cycles; live failure
    # (qwen3-next-coder menu turn) looped at paragraph scale — 130k+
    # tokens, 43 watchdog cancellations, text discarded. This guard runs
    # a structural distinct-chunk check every ~2k tokens, aborts the
    # turn through the same DegenerateGenerationError path, and dumps
    # the partial text to logs/runaway_captures/ for inspection.
    # Abnormally-ended generations (consumer cancel == agent watchdog)
    # are captured too. None => enabled.
    long_cycle_guard_enabled: Optional[bool] = None

    # Session temperature floor. Deep multi-turn sessions are repetition
    # attractors (live-observed: degenerate generations at turn 5-6 on a
    # model NOT otherwise predisposed; sparse MoEs hit it earliest) — low
    # requested temperatures compound across accumulated KV. When set,
    # session turns at depth >= session_temp_floor_after_turn (default 2,
    # i.e. the third turn onward) are sampled at no less than the floor.
    # Completions and shallow turns honor the requested temperature
    # untouched. None => disabled.
    session_temp_floor: Optional[float] = None
    session_temp_floor_after_turn: Optional[int] = None  # default 2

    # Global temperature floor — a per-model refusal to sample below
    # this value for ANY request (completions and all session turns).
    # Every observed live runaway sat in the 0.24-0.32 effective-temp
    # band (flow multipliers drive temps as low as t*0.1); a floor
    # raises the loop-escape probability whatever the underlying
    # trigger. Requests below the floor are raised to it. None =>
    # disabled. The session_temp_floor still applies on top for deep
    # turns (sequential max).
    temperature_floor: Optional[float] = None


class KnowledgeConfig(_StrictSection):
    """Configuration for knowledge base processing."""

    tokens_bin: Path
    token_limit: int
    # <!-- vision --> tags in the persona (preprocessing/head_images.py):
    # true evaluates each tagged image into the pinned head through
    # model.mmproj_path; false (default) removes the tags, and the head is
    # the text it would be without them.
    images: bool = False
    # The projector's token budget per head image (mtmd image_max_tokens);
    # None leaves the projector's own default.
    image_max_tokens: Optional[int] = None


class PersonaConfig(_StrictSection):
    """One named static-head persona ("SOUL") for multi-persona pooling.

    A persona is a *static head*, not a config: family/stops/temperature stay
    global per-process; what differs is the persona text compiled into the
    static token stream (and optionally the slot's context size). The pool
    assigns personas to slots via ``resources.slot_personas`` — e.g. slot 0 =
    the agent SOUL, slot 1 = a simulated-user SOUL (tau-bench dual-LLM).
    """

    persona_file: Path  # the SOUL.md-equivalent source text
    tokens_bin: Path  # compiled static tokens for THIS persona (one bin each)
    # Per-slot context size (the memory knob): a simulated user does not need
    # the model's full n_ctx. None => the model's n_ctx.
    n_ctx: Optional[int] = None


class AppConfig(_StrictSection):
    """Configuration for FastAPI application."""

    host: str
    port: int
    log_level: str
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    openai_shim: bool = False
    backend_timeout: int = 120  # Timeout in seconds for --backend pool ready wait
    # The public face (api/public_face.py): for a server anyone can reach.
    # The schema then holds a health check, a completion and a streamed
    # completion and nothing else, each completion taking a prompt alone;
    # introspection, the GraphQL IDE, queries over GET and FastAPI's own
    # /docs are off. Everything the full schema adds (model swap/load/unload,
    # sessions, vision, raw completion, per-request budget, grammar, static
    # prefix and model) is absent, not guarded.
    public: bool = False
    # Longest prompt, in characters, the public face will read. A longer one
    # is refused before it is tokenized. The per-stream token ceiling
    # (model.stream_context_limit) still applies beneath it.
    public_prompt_chars: int = 48000

    @model_validator(mode="after")
    def _public_face_stands_alone(self):
        # The OpenAI shim is a second door with its own request fields
        # (max_tokens, temperature, ...): it cannot stand beside a face whose
        # point is that there is one door.
        if self.public and self.openai_shim:
            raise ValueError(
                "app.public and app.openai_shim cannot both be true: the "
                "public face offers GraphQL health, completion and "
                "streamCompletion and nothing else."
            )
        if self.public_prompt_chars < 1:
            raise ValueError("app.public_prompt_chars must be at least 1.")
        return self


class GraphQLSecurityConfig(_StrictSection):
    """Configuration for GraphQL security limits."""

    max_query_depth: int = 10
    max_tokens: int = 2000
    max_aliases: int = 50
    introspection_enabled: bool = True


class ResourcesConfig(_StrictSection):
    """Configuration for system resources."""

    cpu_threads: int
    # OPTIONAL as of 2026-07-26 — omit it to run uncapped. Seats were measured
    # to be nearly free (128 concurrent streams consume ~2.7% of a 393k cell
    # pool; the ladder ran 1->128 with zero errors and aggregate still rising
    # at 271.7 tok/s), so a fixed admission cap does no useful work: the REAL
    # limiter is pool cells, enforced by the swarm pool-fit gate against
    # estimated context. The old default of 32 was costing ~40% of achievable
    # throughput (144.7 tok/s at 32 vs 202.5 at 64).
    #
    # The machinery is kept, not deleted: setting an explicit value still
    # pins the seat count, which is what you want for a controlled A/B, a
    # latency-bounded workload, or pool mode.
    max_concurrent_requests: Optional[int] = None
    # Concurrency architecture. "pool" (default) = N independent contexts,
    # one per slot — the proven production shape, but decode across contexts
    # NEVER overlaps usefully on Metal (one shared MTLCommandQueue) and
    # simultaneous submission trips the driver (see dev/archive/docs/CACHE_STATE.md).
    # "batched" = ONE context, max_concurrent_requests working sequences,
    # one llama_decode per step carrying a token per active stream — the
    # llama-server slot pattern, the only aggregate-throughput shape on
    # Metal. Batched requires resident_seq_cache + swa_full + kv_unified
    # and a non-hybrid model (validated at load / at backend init).
    decode_mode: str = "pool"
    # Max prompt tokens fed per step while other streams decode (prefill/
    # decode interleave). None => model.n_batch. Lower = snappier decode
    # latency for live streams while a long prompt joins; higher = faster
    # prompt ingestion.
    batched_prefill_chunk: Optional[int] = None
    # Batched pool accounting. A seat is prepared by FORKING a pinned head
    # (memory_seq_cp), and under kv_unified a fork shares the head's cells: N
    # seats behind one head hold the head ONCE plus each seat's own tokens.
    # Admission has always counted positions instead — every seat at its full
    # length, head included. That is exact for a short head under long
    # generations (the swarm) and N times too much for a long head under short
    # answers: Kippa's 21,621-token head needed 53,248 cells to admit two
    # streams, where 24 forks of it decode side by side in 32,768
    # (2026-11-22). True counts each pinned head once and each seat by what
    # lies beyond its fork, so n_ctx is sized head + seats x (question +
    # answer budget) + slack. Default False: the counting every existing
    # deployment, and every scheduler reading free_cells, was tuned against.
    # decode_mode batched only (the pool has one context per slot).
    count_shared_head_once: bool = False
    jit_concurrency_limit: Optional[int] = None  # null = pre-allocate all at startup
    # Persona assignment per pool slot (index = slot). Length must equal
    # max_concurrent_requests when set. Names must exist in the root
    # ``personas`` map (or be "default"). Absent => every slot carries the
    # default persona (prompt.persona_file / knowledge.tokens_bin) — exactly
    # the pre-persona behavior.
    slot_personas: Optional[List[str]] = None
    # Max seconds a request waits on the scaling gate (acquire + every
    # generation start) while a JIT scale-up/down runs. Distinct from
    # backend_timeout, which bounds the readiness wait, the slow-path
    # queue wait, and the drain INSIDE scaling operations — a waiter
    # must outlive drain + N warm-ups, so this is deliberately larger.
    scale_wait_timeout: int = 600
    # Min seconds a JIT instance must sit idle before the scaler may
    # reap it (one instance per tick, LRU first). The real thrash
    # protection — a recently-used instance can never be reaped.
    instance_idle_ttl: int = 600
    # Min seconds after a batch scale-up before the scaler may reap at
    # all (belt-and-braces on top of instance_idle_ttl). Test configs
    # lower this so reap cycles are observable in minutes, not hours.
    scale_down_cooldown: int = 300


class ToolsConfig(_StrictSection):
    """Configuration for tool-augmented inference."""

    enabled: bool = False
    max_iterations: int = 3
    # How the model is asked to write a tool call, and so how leniently one
    # is read (tools/protocol.py):
    #   "markup"  <tool_call>{"name": .., "params": {..}}</tool_call> in the
    #             answer. The first protocol, and the default.
    #   "json"    the same object as fenced JSON and nothing else, the form
    #             local models fall into unasked and the one Ouroboros's own
    #             prompts ask for. A fenced or bare JSON object that names a
    #             registered tool is then a call wherever it starts a line.
    # Either way a call written the OTHER way is still read; the setting says
    # which one the instructions teach.
    call_format: str = "markup"
    # Whether the tools may add a line of their own under the user's question
    # before the model reads it (tools/registry.py question_notes): what a
    # tool sees in the question at a glance, such as the cards it names
    # ("card_match", tools/card_lookup.py). Off by default: the model's
    # instructions have to say what such a line is.
    question_notes: bool = False

    @field_validator("call_format")
    @classmethod
    def _known_call_format(cls, value: str) -> str:
        if value not in ("markup", "json"):
            raise ValueError("tools.call_format must be 'markup' or 'json'")
        return value


class LoggingConfig(_StrictSection):
    """Configuration for interaction logging."""

    enabled: bool = False
    directory: Path = Path("./logs")


# Uncapped default for batched mode: the highest width MEASURED to allocate
# and decode clean (2026-07-26 ladder, 1->128, zero errors). NOT
# LLAMA_MAX_SEQ-minus-bands — an untested width is not a default.
DEFAULT_BATCHED_SEATS = 128
# Pool mode allocates a FULL KV context per slot, so "uncapped" there would be
# a memory bomb. Its safe default is a single slot.
DEFAULT_POOL_SLOTS = 1


def resolve_working_seats(resources) -> int:
    """Effective concurrent-request width from a resources object.

    Takes the resources object rather than the Config so it works with the
    lightweight namespace doubles the backend tests build — they set
    ``max_concurrent_requests`` explicitly, which is all this needs.
    """
    n = getattr(resources, "max_concurrent_requests", None)
    if n is not None:
        return n
    mode = getattr(resources, "decode_mode", "pool")
    return DEFAULT_BATCHED_SEATS if mode == "batched" else DEFAULT_POOL_SLOTS


class Config(_StrictSection):
    """Root configuration object containing all settings."""

    app: AppConfig
    graphql: GraphQLSecurityConfig = Field(default_factory=GraphQLSecurityConfig)
    model: ModelConfig
    prompt: PromptConfig
    generation: GenerationConfig
    knowledge: KnowledgeConfig
    resources: ResourcesConfig
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    logging: LoggingConfig
    # Named alternate static-head personas for multi-persona pooling (see
    # PersonaConfig). "default" is implicit — prompt.persona_file /
    # knowledge.tokens_bin — and may be omitted from (or overridden in) this
    # map. Absent map => single-persona behavior, all existing configs valid.
    personas: Dict[str, PersonaConfig] = Field(default_factory=dict)
    # How model.llama_backend got its value ("stated in the config", or "by
    # default" with the reason a default fell to the fork): for the boot log,
    # since a defaulted binding is not a line anyone can read in the file.
    _binding_note: str = PrivateAttr(default="")

    @model_validator(mode="before")
    @classmethod
    def _drop_documentation_keys(cls, data):
        # Unknown keys are refused (_StrictSection), but the top-level
        # DOCUMENTATION keys (DOC_ONLY_KEYS: tier, notes, results, ...) are
        # not configuration. _build_config strips them; this covers the
        # tools that validate a resolved raw dict directly (onboarding/
        # parity.py, slot_sweep.py, the dev probes: `Config(**raw)`).
        return _drop_doc_only_keys(data)

    @model_validator(mode="after")
    def _validate_head_images(self) -> "Config":
        """knowledge.images evaluates images into the pinned head: it needs a
        projector, and the batched engine's pin (the pool's warmup does not
        carry images)."""
        if not self.knowledge.images:
            return self
        if not self.model.mmproj_path:
            raise ValueError(
                "knowledge.images: true needs model.mmproj_path (the projector "
                "that reads the images)"
            )
        if self.resources.decode_mode != "batched":
            raise ValueError(
                "knowledge.images: true needs resources.decode_mode: batched "
                "(images are evaluated into the batched engine's pinned heads)"
            )
        return self

    @model_validator(mode="after")
    def _validate_decode_mode(self) -> "Config":
        """Batched decode preconditions (fail at load, not mid-run).

        The batched engine keeps every stream's KV resident in ONE context
        and forks persona heads via memory_seq_cp — that machinery is only
        sound with the resident cache active, and on SWA models only with
        swa_full + kv_unified (the same invariants resident_seq_cache
        already documents). Speculative drafts are per-Llama-instance and
        seq-0-coupled in the binding — incompatible by construction.
        Hybrid/recurrent rejection happens at backend init (architecture
        is unknowable from config).
        """
        mode = self.resources.decode_mode
        if mode not in ("pool", "batched"):
            raise ValueError(
                f"resources.decode_mode must be 'pool' or 'batched', got {mode!r}"
            )
        if mode == "pool" and self.working_seats > 4:
            # The alternating pool allocates ONE FULL llama context (weights-
            # shared, KV-independent) per concurrent slot. High concurrency is
            # the batched engine's job; a big pool is a memory bomb — the
            # 2026-07-24 system crash was decode_mode silently defaulting to
            # "pool" (key misplaced under model:) with max_concurrent 32:
            # 32 x 16GB KV contexts at n_ctx 262144 wired the machine to
            # death mid-allocation. Fail at load, name the fix.
            raise ValueError(
                f"decode_mode 'pool' with max_concurrent_requests="
                f"{self.working_seats}: the alternating "
                f"pool allocates a full KV context PER SLOT (> 4 is almost "
                f"certainly a misconfiguration — use decode_mode 'batched' "
                f"for high concurrency, or drop max_concurrent_requests)"
            )
        if (
            mode == "pool"
            and str(self.model.split_mode or "none").lower() == "tensor"
            and self.working_seats > 1
        ):
            # TENSOR SPLIT HOLDS ONE CONTEXT PER MODEL. llama.cpp's tensor-
            # parallel ("meta") backend aborts the process building a second
            # context on the same model — GGML_ASSERT(meta_buf_ctx->bufs[i]) in
            # ggml-backend-meta.cpp, measured 2026-09-29 on qwen3.8-27b at
            # 2 x 131072 with ~13 GB free a card, so it is not memory. The pool
            # allocates a context PER SEAT; the batched engine serves every
            # stream from one, which is why tensor-split muse runs 8 seats.
            raise ValueError(
                f"split_mode 'tensor' holds ONE llama context per model, and "
                f"decode_mode 'pool' with max_concurrent_requests="
                f"{self.working_seats} builds one per seat (llama.cpp aborts on "
                f"the second: GGML_ASSERT in ggml-backend-meta). Use one seat, "
                f"decode_mode 'batched', or split_mode 'layer'."
            )
        if self.model.hybrid_batched and mode != "batched":
            raise ValueError(
                "model.hybrid_batched only applies to decode_mode 'batched' "
                f"(got {mode!r}) — remove it or switch the decode mode"
            )
        if mode == "batched":
            # A hybrid in the restricted profile needs ONE context whose
            # sequences share cells (kv_unified) — not the resident stack: its
            # sessions full-replay, and swa_full means nothing to recurrent state.
            required = (
                ("kv_unified",)
                if self.model.hybrid_batched
                else ("resident_seq_cache", "swa_full", "kv_unified")
            )
            missing = [flag for flag in required if not getattr(self.model, flag)]
            if missing:
                raise ValueError(
                    "decode_mode 'batched' requires model."
                    + " + model.".join(missing)
                    + (
                        " (hybrid batched: one context, shared cells)"
                        if self.model.hybrid_batched
                        else " (resident single-context seq machinery)"
                    )
                )
            if self.model.speculative:
                raise ValueError(
                    "decode_mode 'batched' is incompatible with model.speculative "
                    "(the binding's draft state is per-instance and seq-0-coupled); "
                    "use model.speculative_type: dflash"
                )
            if self.resources.slot_personas is not None:
                logging.getLogger(__name__).warning(
                    "decode_mode 'batched' ignores resources.slot_personas — "
                    "every persona in `personas` is warmed as a pinned head and "
                    "any seat can serve any persona"
                )
        if self.model.n_ubatch is not None and not (
            1 <= self.model.n_ubatch <= self.model.n_batch
        ):
            raise ValueError(
                f"model.n_ubatch ({self.model.n_ubatch}) must be between 1 and model.n_batch "
                f"({self.model.n_batch})"
            )
        if (
            self.model.vision_image_max_tokens is not None
            and self.model.vision_image_max_tokens < 1
        ):
            raise ValueError("model.vision_image_max_tokens must be >= 1")
        if self.model.llama_backend not in ("auto", "fork", "ouro"):
            raise ValueError(
                "model.llama_backend must be 'auto', 'fork' or 'ouro', got "
                f"{self.model.llama_backend!r}"
            )
        handler_vision = (
            str(getattr(self.model, "vision_path", "auto") or "auto") == "handler"
        )
        if self.model.llama_backend == "auto":
            # ouro wherever it serves the config; the reason is kept for the
            # boot log (the choice is not a line in the config). N-gram
            # speculation, the third thing ouro lacks, is pool-only: the
            # batched check above already refused it.
            why = (
                "decode_mode pool"
                if mode != "batched"
                else "the handler vision path" if handler_vision else ""
            )
            self.model.llama_backend = "fork" if why else "ouro"
            self._binding_note = (
                f"by default: ouro_llama does not serve {why}" if why else "by default"
            )
        else:
            self._binding_note = "stated in the config"
        if self.model.llama_backend == "ouro":
            if mode != "batched":
                raise ValueError(
                    "model.llama_backend 'ouro' serves decode_mode 'batched' only "
                    "(pool mode's generation runs on the fork's Llama.generate, a "
                    "path the ouro bindings dropped); leave llama_backend unset "
                    "(a pool config then runs on the fork) or state 'fork'"
                )
            if self.model.speculative:
                raise ValueError(
                    "model.llama_backend 'ouro' has no n-gram speculation "
                    "(model.speculative); it was dropped"
                )
            if handler_vision:
                raise ValueError(
                    "model.vision_path 'handler' is the fork's chat-handler path; "
                    "llama_backend 'ouro' serves vision through the renderer-driven "
                    "private path (vision_path: auto) and batched vision"
                )
        elif (
            self.model.moe_stream
            or self.model.ouro_env
            or self.model.moe_stream_lean is not None
        ):
            raise ValueError(
                "model.moe_stream / model.ouro_env need llama_backend 'ouro' and a "
                "streaming bundle (the fork has no expert streaming)"
            )
        if self.model.moe_stream_slots is not None and self.model.moe_stream_slots < 1:
            raise ValueError("model.moe_stream_slots must be >= 1")
        if self.model.moe_stream_lean is not None and not (
            self.model.moe_stream and self.model.moe_stream_lean >= 0
        ):
            raise ValueError("model.moe_stream_lean needs moe_stream and a value >= 0")
        if self.model.speculative_type is not None:
            if self.model.speculative_type != "dflash":
                raise ValueError(
                    f"model.speculative_type {self.model.speculative_type!r} is not "
                    "supported (only 'dflash')"
                )
            if self.resources.decode_mode != "batched":
                raise ValueError(
                    "model.speculative_type 'dflash' requires decode_mode 'batched' "
                    "(the drafter mirrors the batched engine's single context)"
                )
            if not self.model.speculative_draft_model:
                raise ValueError(
                    "model.speculative_type 'dflash' needs model.speculative_draft_model"
                )
            if self.model.speculative_n_max < 1:
                raise ValueError("model.speculative_n_max must be >= 1")
            if (
                self.model.speculative_max_streams is not None
                and self.model.speculative_max_streams < 1
            ):
                raise ValueError(
                    "model.speculative_max_streams must be >= 1 (or unset: draft "
                    "at any load)"
                )
            scheme = self.model.speculative_scheme
            if scheme is not None:
                if not scheme:
                    raise ValueError(
                        "model.speculative_scheme is empty: give the block for one "
                        "stream writing first (or unset it)"
                    )
                bad = [
                    k for k in scheme if not 0 <= int(k) <= self.model.speculative_n_max
                ]
                if bad:
                    raise ValueError(
                        f"model.speculative_scheme {list(scheme)}: every block must be "
                        f"0 to speculative_n_max ({self.model.speculative_n_max}), "
                        "which sizes the rollback ring"
                    )
                if self.model.speculative_max_streams is not None:
                    raise ValueError(
                        "model.speculative_scheme and model.speculative_max_streams "
                        "both say where drafting stops: keep the scheme (its length "
                        "is the limit)"
                    )
        # An INERT flow cache. Since the M8 save_state-blob path was deleted
        # (2026-07-30) the flow cache is a seq-ops mechanism only, so without
        # the resident cache there is nothing to pin onto: the request takes
        # the retired branch, increments flow_fallbacks forever, and serves
        # from the static base. The flag reads as a feature and buys nothing.
        # Warned, not raised — resident is a REQUEST that the can_shift gate
        # may deny at load, so a config can be honestly written this way and
        # only discover the denial on the box.
        if self.model.flow_kv_cache and not self.model.resident_seq_cache:
            logging.getLogger(__name__).warning(
                "model.flow_kv_cache is ON but model.resident_seq_cache is OFF "
                "— the flow cache is seq-ops only since the blob path was "
                "retired, so it will serve from the static base and count a "
                "fallback on every request. Enable resident_seq_cache, or turn "
                "flow_kv_cache off."
            )
        return self

    @model_validator(mode="after")
    def _validate_session_strategy(self) -> "Config":
        """The session fallback must ALWAYS be armed (OPEN_TASKS §4).

        `session_turn` picks resident → full_replay → legacy save_state, in that
        order. Architecture is unknowable from config — `memory_can_shift()` can
        only be asked of a loaded model — so `resident_seq_cache: true` is a
        REQUEST that may be denied at load. When it is denied and
        `session_full_replay` is false, the turn lands on the legacy
        save_state path with nothing to catch it, and that path's rap sheet is
        why §4 retires it: a `SystemError: Negative size passed to
        PyBytes_FromStringAndSize` at deep context, save_state churn corrupting
        the static KV over a run, and a corrupted state RELOADED every
        subsequent turn (which uniquely explains "never recovers").

        So requesting resident does not excuse disarming the fallback — it is
        exactly the case that needs one. Since resident IGNORES
        `session_full_replay` when it is active, keeping it true costs nothing
        when resident works and saves the session when resident is refused.

        This closes the third branch §4 describes: rather than passing validation
        and silently running legacy, a config that could land there is refused at
        load, with the fix named."""
        if not self.model.session_full_replay:
            requested = self.model.resident_seq_cache
            why = (
                "resident_seq_cache is requested, but the can_shift gate may "
                "refuse it at load (interleaved-SWA without swa_full, or "
                "recurrent memory) and then this session has NO safe path left"
                if requested
                else "no other safe session path is configured"
            )
            raise ValueError(
                "model.session_full_replay: false selects the retired legacy "
                f"save_state session path — {why}. Set session_full_replay: true "
                "(it is ignored while the resident cache is active, so it costs "
                "nothing but arms the fallback). See OPEN_TASKS §4."
            )
        return self

    def resolve_persona(self, name: Optional[str]) -> "PersonaConfig":
        """The persona's file/bin pair, with "default"/None falling through to
        the legacy prompt/knowledge fields."""
        key = name or "default"
        if key in self.personas:
            return self.personas[key]
        if key == "default":
            return PersonaConfig(
                persona_file=self.prompt.persona_file,
                tokens_bin=self.knowledge.tokens_bin,
            )
        raise KeyError(f"unknown persona '{key}' (declared: {sorted(self.personas)})")

    # Uncapped default for batched mode: the highest width MEASURED to
    # allocate and decode clean (2026-07-26). Not LLAMA_MAX_SEQ (256) minus
    # bands — untested widths are not defaults.
    # Pool mode allocates a FULL KV context per slot, so "uncapped" there
    # would be a memory bomb; its safe default is a single slot.

    @property
    def working_seats(self) -> int:
        """Effective concurrent-request width, resolving the optional cap."""
        return resolve_working_seats(self.resources)

    def slot_persona_names(self) -> List[str]:
        """Persona name per pool slot, validated. Absent slot_personas =>
        every slot is "default" (pre-persona behavior)."""
        n = self.working_seats
        names = self.resources.slot_personas
        if names is None:
            return ["default"] * n
        if len(names) != n:
            raise ValueError(
                f"resources.slot_personas has {len(names)} entries but "
                f"max_concurrent_requests={n} — they must match"
            )
        for name in names:
            self.resolve_persona(name)  # raises on unknown
        return list(names)


# --------------------------------------------------------------------
# 2️⃣ Configuration Discovery and Loading
# --------------------------------------------------------------------


def get_config() -> Config:
    """
    Get the global configuration instance.

    Returns:
        Config: The loaded configuration object

    Raises:
        RuntimeError: If configuration is not available
    """
    if not hasattr(get_config, "_config"):
        raise RuntimeError("Configuration not initialized. Call load_config() first.")
    return get_config._config


def set_config(config: Config):
    """Set the global configuration instance."""
    get_config._config = config


class RemoteModelConfig(_StrictSection):
    """A REMOTE model registry entry (MULTI_MODEL_PLAN Phase 3).

    Remote entries live in configs/*.yaml alongside local configs and are
    recognized by a top-level ``provider`` key. They are always available
    (never swapped in/out) and support chat/completion ONLY — no KV
    sessions, no tokens_bin personas, no reasoning head-swap. The persona
    equivalent is ``system_file``: raw text sent as the system prompt.

    Unknown keys are refused (_StrictSection); the documentation keys are
    dropped first, as for Config (list_models validates the raw entry).
    Every field is documented in configs/boss/boss_reference.yaml.
    """

    provider: Literal["claude_cli", "openai_compat"]
    model: str  # provider-side model id (e.g. "claude-opus-4-8")
    system_file: Optional[Path] = None
    temperature_default: float = 0.7
    max_tokens_default: int = 1024
    timeout_s: float = 300.0
    # claude_cli: binary override (tests point this at a fake).
    claude_bin: str = "claude"
    # The entry's effort (0-100) for a request that sends none, mapped through
    # the provider's native points (claude_cli: inference/providers/claude_cli
    # CLAUDE_EFFORT — low 10 / medium 50 / high 75 / xhigh 90 / max 100;
    # openai_compat: OPENAI_EFFORT, cut to the entry's reasoning_efforts).
    # None = send no setting: the vendor's own default. Strict: an int, never a
    # name or a digit string (the same rule as ModelConfig.default_effort).
    # (Operator ruling A7, 2026-12-04; moved here from model_registry.BossConfig.)
    default_effort: Optional[int] = None
    # openai_compat only: the `reasoning_effort` levels the entry's server
    # accepts, from inference/providers/openai_compat OPENAI_EFFORT (none 0 /
    # minimal 5 / low 10 / medium 50 / high 75 / xhigh 100); a request resolves
    # among these only. None = low, medium, high (the most widely accepted
    # set); [] = the model does not reason, so nothing is ever sent (operator
    # 2026-12-04: "accept it the same way OpenAI API accepts a reasoning level").
    reasoning_efforts: Optional[List[str]] = None
    # DEPRECATED (transition, 2026-12-04): the old fixed `claude -p --effort`
    # level name. Still read — through formats/effort.LEGACY_NAMES, with a
    # warning — by inference/providers/native_effort.boss_default_effort when
    # default_effort is unset, and ignored (also with a warning) when both are
    # set. Write default_effort instead (xhigh = 90: the legacy table puts
    # xhigh at 100, Claude's max). No entry in this repo sets it. claude_cli
    # only: refused on openai_compat, which never read it.
    effort: Optional[str] = None
    # openai_compat: base URL including /v1 (e.g. http://localhost:1234/v1)
    # and an optional ENV VAR NAME holding the API key (never the key).
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _drop_documentation_keys(cls, data):
        return _drop_doc_only_keys(data)

    @field_validator("default_effort", mode="before")
    @classmethod
    def _validate_default_effort(cls, v):
        return _strict_default_effort(v)

    @model_validator(mode="after")
    def _validate_provider_fields(self) -> "RemoteModelConfig":
        if self.provider == "openai_compat" and not self.base_url:
            raise ValueError("openai_compat entries require base_url")
        return self

    @field_validator("reasoning_efforts", mode="before")
    @classmethod
    def _validate_reasoning_efforts(cls, v):
        # THE rule lives with the levels (the shim): known names, no repeats.
        from inference.providers.openai_compat import check_reasoning_efforts

        return check_reasoning_efforts(v)

    @model_validator(mode="after")
    def _effort_fields_fit_the_provider(self) -> "RemoteModelConfig":
        # Each refusal below is dead configuration that reads as live.
        if self.provider != "openai_compat":
            if self.reasoning_efforts is not None:
                raise ValueError(
                    "reasoning_efforts: an openai_compat field (claude_cli's levels "
                    "are fixed, CLAUDE_EFFORT; configs/boss/boss_reference.yaml); "
                    "remove it"
                )
            return self
        if self.effort:
            raise ValueError(
                f"effort: {self.effort!r} is the DEPRECATED fixed claude_cli level, "
                "never read for openai_compat; write default_effort: <0-100> "
                "(configs/boss/boss_reference.yaml)"
            )
        if self.reasoning_efforts == [] and self.default_effort is not None:
            raise ValueError(
                "default_effort: reasoning_efforts is [] (the model does not "
                "reason), so no effort is ever sent; remove one of them"
            )
        return self


class ActiveConfigView:
    """Live, read-only view of the active configuration.

    Attribute access resolves against ``get_config()`` AT CALL TIME, so a
    module can keep a convenient module-level ``config`` name without
    freezing the config at import — a frozen snapshot silently outlives a
    model swap (``swapModel`` replaces the global Config in-process).

    Never pass this object where a concrete Config is expected to be
    RETAINED (e.g. backend construction pins its config for its lifetime) —
    pass ``get_config()`` there instead.
    """

    __slots__ = ()

    def __getattr__(self, item: str):
        return getattr(get_config(), item)


# --------------------------------------------------------------------
# 3️⃣ Configuration Discovery
# --------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = BASE_DIR / "configs"
POINTER_FILE = BASE_DIR / "active_config.txt"


# Where a bare config name is looked up, in order. ROOT holds one servable
# config per model; boss/ holds remote-provider entries (consulted per-request,
# composing on top of whatever is resident); experiments/ holds variants built
# to answer a question. archive/ is DELIBERATELY ABSENT — retiring a config
# means it stops resolving by name, otherwise "archived" is just another
# namespace and the directory stops meaning anything.
SEARCH_DIRS = ("", "boss", "experiments")

# Top-level keys that are documentation, not configuration: the experiment's
# question and what the run answered. Stripped before validation because Config
# is extra="forbid" (every section is, since 2026-12-04: _StrictSection) —
# which is the right default, and the reason this list is explicit rather than
# a loosened model. `cache_strategy` is not here: the loader EXPANDS it
# (expand_cache_strategy) and pops it, so a raw dict that skipped the loader
# and still carries it is refused rather than served without its flags.
#
# `tier` is the standing record from TIER_RUBRIC v1.0 — the star, and the
# OBSERVED half a stripped artifact can never carry (speed, degeneration,
# behaviour under framework faults, where the backstop parked it). It lives in
# the config rather than a block comment because comments cannot be read back:
# a tier is data the next scheduler wants, and the 2026-07-29 batch had to
# reconstruct every arm's character by grepping run logs.
#
# Structure it as: `tier.status`, `tier.stars`, `tier.rubric`, `tier.judged`
# (blind half — absent until a fresh judge scores it) and `tier.observed`
# (operator half). Never merge the two: §7 of the rubric forbids a judge from
# seeing the observed half, and keeping them in one blob invites a leak.
DOC_ONLY_KEYS = ("results", "notes", "extends", "tier", "probe_verified_cache")


def _drop_doc_only_keys(data: Any) -> Any:
    """A raw top-level mapping minus the documentation keys, for the models'
    own before-validators. `extends` is KEPT (and so refused as unknown): the
    loader resolves the chain and removes it, so a dict that still carries it
    skipped inheritance and would validate without its parent's settings."""
    drop = [k for k in DOC_ONLY_KEYS if k != "extends"]
    if isinstance(data, dict) and any(k in data for k in drop):
        return {k: v for k, v in data.items() if k not in drop}
    return data


#: Directories under configs/ that are KINDS, not families: the root kind ("") never descends into them.
#: archive/ is a kind that never resolves (retiring a config means it stops answering to its name).
_KIND_DIRS = ("boss", "experiments", "archive")


def kind_configs(kind: str, root: Optional[Path] = None) -> list[Path]:
    """Every config of one kind ("" = root, "boss", "experiments", "archive"), FAMILY SUBFOLDERS INCLUDED
    (2026-10-15): a model with many variants is one folder, `<family>/<family>.yaml` its base. The root kind
    skips the other kinds' directories; hidden paths are skipped everywhere."""
    base_dir = root or CONFIGS_DIR
    top = base_dir / kind if kind else base_dir
    if not top.is_dir():
        return []
    out = []
    for p in top.rglob("*.yaml"):
        rel = p.relative_to(base_dir).parts
        if any(part.startswith(".") for part in rel):
            continue
        if not kind and rel[0] in _KIND_DIRS:
            continue
        out.append(p)
    return sorted(out)


def _kind_hits(base_dir: Path, kind: str, stem: str) -> list[Path]:
    """The configs of one kind a name addresses. A bare name is a FILE STEM anywhere in the kind (file names
    stay unique, so a folder is pure organisation, and `qwen3-next-80b-a3` is the stem of its family's base
    `qwen3-next-80b-a3/qwen3-next-80b-a3.yaml`). A name with a slash is a path inside the kind dir; one that
    names a FOLDER means that folder's base, `<folder>/<folder>.yaml`."""
    top = base_dir / kind if kind else base_dir
    if "/" in stem:
        exact = top / f"{stem}.yaml"
        if exact.is_file():
            return [exact]
        folder = top / stem
        base = folder / f"{folder.name}.yaml"
        return [base] if folder.is_dir() and base.is_file() else []
    return [p for p in kind_configs(kind, base_dir) if p.stem == stem]


def resolve_config_path(name: str, root: Optional[Path] = None) -> Optional[Path]:
    """Config name -> path, searching SEARCH_DIRS in order.

    Accepted forms (2026-10-15): a bare file stem (`qwen3-next-80b-a3-batched`), found in whichever folder
    holds it; a path inside a kind dir (`qwen3-next-80b-a3/qwen3-next-80b-a3-batched`, `.yaml` optional); a
    FAMILY name (`qwen3-next-80b-a3`), which is the stem of its folder's base by convention. File stems must
    be unique within a kind -- two configs answering to one name is an error, never a pick.

    Root wins on collision so a base always shadows a variant that copied its
    name. A name present in BOTH boss/ and experiments/ is an error rather than
    a silent pick — the two directories mean different things and guessing
    which one the operator meant is how a run measures the wrong config.

    ``root`` is a parameter rather than a hardcoded global so resolution stays a
    pure function of (name, root): the registry owns its own CONFIGS_DIR and
    passes it, which is what lets a test point a catalog at a tmpdir.
    """
    base_dir = root or CONFIGS_DIR
    stem = name.strip().removesuffix(".yaml").removesuffix(".yml").strip("/")
    if not stem:
        return None
    if "/" in stem and stem.split("/", 1)[0] in SEARCH_DIRS[1:]:
        kind, rest = stem.split(
            "/", 1
        )  # an explicit kind prefix: boss/..., experiments/...
        hits = _kind_hits(base_dir, kind, rest)
        if len(hits) > 1:
            raise ValueError(
                f"ambiguous config name {stem!r}: {[str(h) for h in hits]}"
            )
        return hits[0].resolve() if hits else None
    per_kind = [(d, _kind_hits(base_dir, d, stem)) for d in SEARCH_DIRS]
    for d, hits in per_kind:
        if len(hits) > 1:
            raise ValueError(
                f"ambiguous config name {stem!r} — {len(hits)} configs answer to it in "
                f"{d or 'the root'}: "
                + ", ".join(str(h.relative_to(base_dir)) for h in hits)
                + ". File names must be unique; rename one."
            )
    root_hits = per_kind[0][1]
    if root_hits:
        return root_hits[0].resolve()
    hits = [h for _, hs in per_kind[1:] for h in hs]
    if not hits:
        return None
    if len(hits) > 1:
        raise ValueError(
            f"ambiguous config name {stem!r} — found in "
            + " and ".join(str(p.relative_to(base_dir).parts[0]) for p in hits)
            + ". Rename one; a bare name must identify exactly one config."
        )
    return hits[0].resolve()


# WHICH MODEL IS SERVED IS PER-MACHINE STATE, not a property of the codebase.
# The server rewrites the pointer on every swap and the tier runner rewrites it
# per arm, so tracking it made every machine fight every other one — it blocked
# three rebases in an afternoon once a second machine started pushing. It is
# gitignored; this template is what a fresh clone gets, and a local edit to the
# pointer is invisible to git by design.
POINTER_TEMPLATE = BASE_DIR / "active_config.txt.example"


def _read_pointer_file() -> Optional[Path]:
    """Read the active configuration pointer, falling back to the template.

    A fresh clone has no pointer (it is gitignored), and raising there would
    mean the server cannot start until someone reads an error message. The
    template ships a working default instead; a machine that wants another
    model writes the real pointer and git never sees it.
    """
    for candidate in (POINTER_FILE, POINTER_TEMPLATE):
        if not candidate.is_file():
            continue
        name = candidate.read_text(encoding="utf-8").strip()
        if not name:
            continue
        if candidate is POINTER_TEMPLATE:
            logging.getLogger(__name__).warning(
                "No active_config.txt — falling back to the shipped default %r. "
                "Write llmvp/active_config.txt to choose another model.",
                name,
            )
        return resolve_config_path(name)
    return None


def _default_config_path() -> Path:
    """Determine the configuration file path using discovery rules."""
    # Check pointer file
    pointed = _read_pointer_file()
    if pointed:
        return pointed

    raise FileNotFoundError(
        "\n🚨 No configuration file could be located.\n"
        "Write llmvp/active_config.txt naming a file in ./configs/ "
        "(it is gitignored — the value is per-machine).\n"
        "llmvp/active_config.txt.example ships a working default and is "
        "used automatically when the pointer is absent."
    )


def section_fields(model_cls: type) -> dict:
    """field name -> nested model class, for fields that are config SECTIONS.

    A section is a field whose type IS a BaseModel — ``model:``, ``generation:``
    and friends. A field that merely CONTAINS models (``Dict[str,
    PersonaConfig]``) is a value: merging it per-key would let a child add a
    persona but never remove one, and "declare the set you want" is the more
    predictable rule.
    """
    import typing

    out = {}
    for name, field in getattr(model_cls, "model_fields", {}).items():
        ann = field.annotation
        # Unwrap Optional[X] ONLY. Unwrapping any generic would make
        # Dict[str, PersonaConfig] look like a section because PersonaConfig
        # appears among its args — and then a child could add a persona but
        # never remove one.
        if typing.get_origin(ann) is typing.Union:
            candidates = [a for a in typing.get_args(ann) if a is not type(None)]
        else:
            candidates = [ann]
        for cand in candidates:
            if isinstance(cand, type) and issubclass(cand, BaseModel):
                out[name] = cand
                break
    return out


# (config stem, base it extends or None, overridden key paths) for the config
# most recently loaded. See load_config for why this is recorded rather than
# only logged.
_LAST_RESOLUTION: tuple = ("", None, [])


def describe_resolution() -> Optional[str]:
    """One line naming what the active config inherited, or None if it is
    self-contained. Emitted by the startup path, which is the first moment
    logging is configured."""
    stem, base_name, overridden = _LAST_RESOLUTION
    if not base_name:
        return None
    return (
        f"🧬 Config {stem} extends {base_name} — overrides: "
        f"{', '.join(overridden) or '(none)'}"
    )


def _merge_over(
    base: dict, child: dict, model_cls: type = None, _path: str = ""
) -> tuple[dict, list[str]]:
    """Deep-merge ``child`` over ``base``. Returns (merged, overridden paths).

    KEY PRESENCE IS THE OVERRIDE SIGNAL, not value. A key the child declares
    wins even when its value is ``null``; a key the child omits is inherited.

    That distinction is the whole design, because this schema encodes meaning in
    ``None`` and the meaning is NOT uniform: ``temperature_floor: null`` means
    disabled, ``repetition_guard_enabled: null`` means ENABLED, the rope/yarn
    fields mean "do not pass this to llama.cpp at all", ``kv_preflight_gb``
    means 100. If merging compared values, a child could never take a field
    BACK to its default once a base had set it, and which behaviour it got
    instead would differ per field. Keying on presence makes ``null`` mean
    exactly "reset this to its own default" everywhere.

    SECTIONS MERGE; VALUES REPLACE — including dict-valued fields. Recursing
    into a value dict is a real bug, not a nicety: ``laguna-s-2.1-apex`` sets
    ``generation.logit_bias: {19: -inf}`` to ban ``</think>`` because thinking
    is OFF there, and a thinking variant that inherited that key per-key would
    silently ban the token it depends on. Same reasoning for lists.
    """
    sections = section_fields(model_cls) if model_cls is not None else {}
    merged = dict(base)
    overridden: list[str] = []
    for key, child_val in child.items():
        here = f"{_path}{key}"
        base_val = base.get(key)
        if (
            key in sections
            and isinstance(child_val, dict)
            and isinstance(base_val, dict)
        ):
            merged[key], sub = _merge_over(
                base_val, child_val, sections[key], f"{here}."
            )
            overridden.extend(sub)
        else:
            merged[key] = child_val
            if key not in base or base_val != child_val:
                overridden.append(here)
    return merged, overridden


#: How many `extends:` hops a chain may take (operator, 2026-10-15: one level forced every variant onto the
#: root base, so a model with two flavours -- instruct, coder -- could not share a base). Chains stay short;
#: `--explain-config` answers "what is this config" key by key, and `--export-config` prints it compiled.
MAX_EXTENDS_DEPTH = 4


def _resolve_extends(
    base_name: str, child_dir: Path, root: Optional[Path]
) -> Optional[Path]:
    """A parent named by `extends:`: the child's own folder first (a family is self-contained and movable),
    then the catalog."""
    stem = base_name.strip().removesuffix(".yaml").removesuffix(".yml")
    for local in (
        child_dir / f"{stem}.yaml",
        child_dir / stem / f"{Path(stem).name}.yaml",
    ):
        if local.is_file():
            return local.resolve()
    return resolve_config_path(stem, root)


def config_chain(
    cfg_path: Path, root: Optional[Path] = None
) -> list[tuple[Path, dict]]:
    """[(path, raw)] from the config up its `extends:` chain to the root base. A cycle, a chain deeper than
    MAX_EXTENDS_DEPTH and an unresolvable parent all fail loudly, naming the chain."""
    import yaml

    chain: list[tuple[Path, dict]] = []
    path = Path(cfg_path).resolve()
    while True:
        if any(path == p for p, _ in chain):
            names = " -> ".join(p.stem for p, _ in chain) + f" -> {path.stem}"
            raise ValueError(f"{Path(cfg_path).name}: extends cycle: {names}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path.name}: top level must be a mapping")
        chain.append((path, raw))
        base_name = raw.get("extends")
        if not base_name:
            return chain
        if len(chain) > MAX_EXTENDS_DEPTH:
            names = " -> ".join(p.stem for p, _ in chain)
            raise ValueError(
                f"{Path(cfg_path).name}: extends chain deeper than {MAX_EXTENDS_DEPTH} ({names} -> "
                f"{base_name}). Keep chains short: point a variant at a nearer base."
            )
        nxt = _resolve_extends(str(base_name), path.parent, root)
        if nxt is None:
            raise FileNotFoundError(
                f"{path.name}: extends {base_name!r}, which does not resolve"
            )
        path = nxt


def _merge_chain(chain: list[tuple[Path, dict]]) -> dict:
    merged: dict = {}
    for _p, raw in reversed(chain):
        merged, _ = _merge_over(
            merged, {k: v for k, v in raw.items() if k != "extends"}, Config
        )
    return merged


def _load_raw_with_inheritance(
    cfg_path: Path, root: Optional[Path] = None
) -> tuple[dict, Optional[str], list[str]]:
    """Read a config through its `extends:` chain (root base first, each child merged over its parent).

    Returns (raw dict ready for validation, immediate base name or None, the keys THIS config overrides
    relative to its parent's effective config).

    CHAINS, NOT ONE LEVEL (2026-10-15). One level was a readability rule: a chain is a graph to walk before
    you can say what a config is. The rule cost more than it saved -- a model with two post-trained
    flavours could not share one base -- and the question it protected now has tools:
    `api/main.py --explain-config NAME` (which file set every key) and `--export-config NAME` (the compiled
    config). Depth is capped at MAX_EXTENDS_DEPTH and a cycle is an error.
    """
    chain = config_chain(cfg_path, root)
    if len(chain) == 1:
        return chain[0][1], None, []
    parent = _merge_chain(chain[1:])
    child = {k: v for k, v in chain[0][1].items() if k != "extends"}
    merged, overridden = _merge_over(parent, child, Config)
    return merged, str(chain[0][1]["extends"]), overridden


def _provenance(
    prov: dict, child: dict, model_cls: type, src: str, path: str = ""
) -> None:
    """Record, per effective key path, the file that set it last (the same section rule as _merge_over)."""
    sections = section_fields(model_cls) if model_cls is not None else {}
    for key, val in child.items():
        here = f"{path}{key}"
        if key in sections and isinstance(val, dict):
            for k in [k for k in prov if k == here]:
                del prov[k]  # a section that was a plain value below becomes keyed
            _provenance(prov, val, sections[key], src, f"{here}.")
        else:
            for k in [k for k in prov if k.startswith(f"{here}.")]:
                del prov[k]  # a value replaces a whole section's keys
            prov[here] = src


def _flat_values(raw: dict, model_cls: type = None, path: str = "") -> dict:
    sections = section_fields(model_cls) if model_cls is not None else {}
    out = {}
    for key, val in raw.items():
        here = f"{path}{key}"
        if key in sections and isinstance(val, dict):
            out.update(_flat_values(val, sections[key], f"{here}."))
        else:
            out[here] = val
    return out


def explain_config(name: str, root: Optional[Path] = None) -> str:
    """Human-readable: the chain, then every effective key with the file that set it -- and the keys the
    cache_strategy shorthand fills in, marked as such. The answer to "what is this config".
    """
    import copy as _copy

    path = resolve_config_path(name, root)
    if path is None:
        raise KeyError(f"unknown model config {name!r}")
    base_dir = (root or CONFIGS_DIR).resolve()
    chain = config_chain(path, root)
    prov: dict = {}
    for p, raw in reversed(chain):
        _provenance(
            prov, {k: v for k, v in raw.items() if k != "extends"}, Config, p.stem
        )
    merged = _merge_chain(chain)
    expanded = _copy.deepcopy(merged)
    applied = expand_cache_strategy(expanded)
    values = _flat_values(expanded, Config)
    for k in values:
        if k not in prov:
            prov[k] = f"cache_strategy: {merged.get('cache_strategy')}"
    lines = [
        f"{path.stem}  ({path.relative_to(base_dir) if path.is_relative_to(base_dir) else path})"
    ]
    lines.append(
        "chain: "
        + " -> ".join(p.stem for p, _ in chain)
        + f"  ({len(chain)} file{'s' if len(chain) > 1 else ''})"
    )
    if applied:
        lines.append("cache_strategy fills: " + ", ".join(applied))
    width = max((len(k) for k in values), default=0)
    for k in values:
        v = values[k]
        shown = (
            repr(v)
            if not isinstance(v, (dict, list)) or len(repr(v)) <= 60
            else repr(v)[:57] + "..."
        )
        lines.append(f"  {k:<{width}} = {shown}   <- {prov.get(k, '?')}")
    return "\n".join(lines)


def export_config(
    name: str, root: Optional[Path] = None, *, full: bool = False
) -> dict:
    """The COMPILED config: the chain merged, this machine's model-path redirect applied and the
    cache_strategy shorthand expanded -- what the loader hands to validation, as one standalone mapping
    (`extends:` gone, no comments). `full` returns the VALIDATED config instead, every default filled in
    and the documentation-only keys dropped."""
    path = resolve_config_path(name, root)
    if path is None:
        raise KeyError(f"unknown model config {name!r}")
    raw, _base, _ovr = _resolve_raw_config(
        path, logging.getLogger("llm-mvp"), apply_n_ctx=False, root=root
    )
    raw = {k: v for k, v in raw.items() if k != "extends"}
    if full:
        return _build_config(raw).model_dump(mode="json")
    return raw


# --------------------------------------------------------------------
# cache_strategy — one key for the deployable shapes (S1-S3; S4 hybrid_batched, 2026-10-11)
# --------------------------------------------------------------------
#
# WHY (2026-07-30, from dev/caching/FEATURE_MATRIX.md): there are only THREE
# deployable strategies, but standing one up meant getting four interacting
# flags right across two sections, and every way of getting it wrong is SILENT.
# The audit that produced the matrix found, in a 20-config fleet: a flow cache
# enabled with nothing to pin onto, a reasoning head-swap declared on a model
# that architecturally cannot host it, and a stock band quietly dividing a
# per-seq window by twelve. Naming the shape once removes the class.
#
# WHAT IT DELIBERATELY DOES NOT SET: `swa_full`. That is ARCHITECTURE-
# determined, not strategy-determined, and conflating the two would be a
# regression rather than a convenience — glm (MLA) and hy3 (dense, 81 layers)
# both run resident with swa_full FALSE and are correct, while gemma and
# gpt-oss (SWA/iSWA) genuinely require it TRUE or their pinned prefixes corrupt
# at the window boundary. There is no strategy-level answer; state it per model
# and let the can_shift gate arbitrate at load.
#
# It is a REQUEST, like `resident_seq_cache` is: `memory_can_shift()` can still
# refuse at load and drop the model to replay. Read the EFFECTIVE strategy from
# health (`sessionStrategy` / `sessionCanShift`), never from this key.

CACHE_STRATEGIES: dict[str, dict[str, dict]] = {
    # S1 — the architecture-forced fallback. O(n^2) per session, and the only
    # shape available to models the can_shift gate refuses.
    "replay": {
        "model": {"resident_seq_cache": False, "session_full_replay": True},
        "resources": {"decode_mode": "pool"},
    },
    # S2 — the optimum for any model that supports it: every feature available.
    "resident": {
        "model": {
            "resident_seq_cache": True,
            "session_full_replay": True,
            "kv_unified": True,
        },
        "resources": {"decode_mode": "pool"},
    },
    # S3 — concurrency, bought by forfeiting the session flow-fork and the CoT
    # strip (sampling overrides and cold snapshots work since 2026-12-11; a
    # cold snapshot replays with the session's first turn).
    "batched": {
        "model": {
            "resident_seq_cache": True,
            "session_full_replay": True,
            "kv_unified": True,
        },
        "resources": {"decode_mode": "batched"},
    },
    # S4 — concurrency for HYBRID / recurrent models (dev/caching/HYBRID.md,
    # 2026-10-11): the batched engine's restricted memory profile; sessions
    # full-replay, since the resident cache's purge / strip / window are
    # surgery recurrent state refuses or silently corrupts.
    "hybrid_batched": {
        "model": {
            "resident_seq_cache": False,
            "session_full_replay": True,
            "kv_unified": True,
            "hybrid_batched": True,
        },
        "resources": {"decode_mode": "batched"},
    },
    # S4 on WINDOWED sliding-window caches (operator, 2026-12-01): the same
    # restricted profile for an SWA model that cannot afford full-size SWA caches
    # (gemma-4-12b on a 12 GB card: ~33 GB at 49k with swa_full). Whole-seq ops
    # only; the pressure rewind checks the window (batched_engine._rewind_seq).
    # The config states swa_full: false itself (architecture, never a strategy's).
    "windowed_batched": {
        "model": {
            "resident_seq_cache": False,
            "session_full_replay": True,
            "kv_unified": True,
            "hybrid_batched": True,
        },
        "resources": {"decode_mode": "batched"},
    },
}


def expand_cache_strategy(raw: dict) -> list[str]:
    """Expand a top-level `cache_strategy:` into the flags it stands for.

    Mutates `raw` in place and returns the list of settings it applied, for
    the boot log. A flag stated explicitly ALONGSIDE a contradicting strategy
    raises rather than picking a winner: two sources of truth for one decision
    is the shape that produced most of the defects this key exists to prevent.
    Restating a flag that AGREES is allowed and silent.
    """
    name = raw.pop("cache_strategy", None)
    if name is None:
        return []
    if name not in CACHE_STRATEGIES:
        raise ValueError(
            f"cache_strategy {name!r} is not one of "
            f"{sorted(CACHE_STRATEGIES)} — see dev/caching/FEATURE_MATRIX.md §1"
        )
    applied: list[str] = []
    for section, values in CACHE_STRATEGIES[name].items():
        sec = dict(raw.get(section) or {})
        for key, want in values.items():
            if key in sec and sec[key] != want:
                raise ValueError(
                    f"cache_strategy: {name!r} implies {section}.{key}={want!r}, "
                    f"but this config also sets {section}.{key}={sec[key]!r}. "
                    "Remove one — a strategy and a contradicting flag are two "
                    "sources of truth for the same decision."
                )
            if key not in sec:
                sec[key] = want
                applied.append(f"{section}.{key}={want}")
        raw[section] = sec
    return applied


def _override_n_ctx(raw_cfg: dict, log) -> None:
    """Per-MACHINE n_ctx override from $LLMVP_N_CTX. Silent when unset.

    n_ctx is the one model setting that is a property of the HOST, not the
    model: this repo's configs are shared between a 128GB M1 Ultra and a
    24GiB 3090, and muse-glimmer's 32768 was narrowed for the card — on the
    Mac the same model's probe-verified 131072 costs ~25.6GiB against a
    123.7GiB budget. Without an override the big machine silently inherits
    the small machine's ceiling: measured 2026-08-16, twenty
    windowed-resident drops in six hours of a tier arm, each evicting ~10k
    tokens from deep diagnosis sessions — including the seed those sessions
    were given (the static head survives; the seeded first turn does not).

    Same shape as LLMVP_MODELS_ROOT above: the config keeps the SAFE value
    (the one that cannot OOM anyone), and the roomier host opts up.
    """
    raw = os.environ.get("LLMVP_N_CTX", "").strip()
    if not raw:
        return
    block = raw_cfg.get("model")
    if not isinstance(block, dict):
        return
    try:
        want = int(raw)
    except ValueError:
        log.warning("LLMVP_N_CTX=%r is not an integer — ignored", raw)
        return
    ceiling = block.get("probe_verified_n_ctx") or block.get("model_max_context")
    if ceiling and want > int(ceiling):
        log.warning(
            "LLMVP_N_CTX=%d exceeds this model's verified ceiling %s — clamping",
            want,
            ceiling,
        )
        want = int(ceiling)
    if want != block.get("n_ctx"):
        log.warning("📐 n_ctx %s → %d (LLMVP_N_CTX)", block.get("n_ctx"), want)
        block["n_ctx"] = want


def _redirect_model_paths(raw_cfg: dict, log) -> None:
    """Re-root absent model paths onto $LLMVP_MODELS_ROOT, by basename.

    Only fires for a path that does NOT exist as written, so a correct config
    is never second-guessed. Silent when the variable is unset.
    """
    root = os.environ.get("LLMVP_MODELS_ROOT", "").strip()
    if not root:
        return
    base = Path(root).expanduser()
    # BOTH weights files live under `model:` — every config keeps mmproj_path
    # there. This used to look for a `vision:` section that no config has (and
    # that Config, being extra="forbid", could not even carry), so the
    # projector was never re-rooted: a redirected model.path booted a vision
    # model whose mmproj still pointed at the other machine's disk.
    for section, key in (("model", "path"), ("model", "mmproj_path")):
        block = raw_cfg.get(section)
        if not isinstance(block, dict) or not block.get(key):
            continue
        stated = Path(str(block[key])).expanduser()
        if stated.is_file():
            continue
        candidate = base / stated.name
        if candidate.is_file():
            log.warning(
                "📍 %s.%s %s is absent here — using %s (LLMVP_MODELS_ROOT)",
                section,
                key,
                stated,
                candidate,
            )
            block[key] = str(candidate)


def _resolve_raw_config(
    cfg_path: Path, log, *, apply_n_ctx: bool, root: Optional[Path] = None
) -> tuple[dict, Optional[str], list[str]]:
    """Read a config file into the raw dict Config() validates: inheritance,
    then the per-machine adjustments, then the cache-strategy shorthand.

    ONE LOADER FOR EVERY DOOR. Boot (load_config), hot-load of a secondary
    (resident_models.load) and swap (model_swap) all read configs; until
    2026-09-06 only boot ran this sequence, and the other two did
    `Config(**yaml.safe_load(fh))` — so `extends:` children could not be
    hot-loaded at all (extra="forbid" rejects the key) and LLMVP_MODELS_ROOT
    never applied to them. Live cost: `loadModel("paddle-ocr-vl")` on the
    second machine died at "cannot size weights at /home/lah-rb/models/…",
    the FIRST machine's path, with the redirect that exists for exactly this
    sitting unused one call away.

    `apply_n_ctx` is the one per-machine adjustment that is PRIMARY-ONLY:
    LLMVP_N_CTX is the host's ceiling for the model it SERVES, and applying
    it to a secondary would grow paddle's deliberately minimal 4096-token
    text pool to the host ceiling.
    """
    raw_cfg, base_name, overridden = _load_raw_with_inheritance(cfg_path, root)
    _redirect_model_paths(raw_cfg, log)
    if apply_n_ctx:
        _override_n_ctx(raw_cfg, log)
    _strategy = raw_cfg.get("cache_strategy")
    _applied = expand_cache_strategy(raw_cfg)
    if _applied:
        log.info("🧩 cache_strategy: %s → %s", _strategy, ", ".join(_applied))
    elif _strategy:
        log.info(
            "🧩 cache_strategy: %s (every implied flag already stated)",
            _strategy,
        )
    return raw_cfg, base_name, overridden


def _build_config(raw_cfg: dict) -> Config:
    """Validate a resolved raw dict, minus the documentation-only keys."""
    return Config(**{k: v for k, v in raw_cfg.items() if k not in DOC_ONLY_KEYS})


def load_named_config(
    name: str, *, apply_n_ctx: bool = False, root: Optional[Path] = None
) -> Config:
    """A registry NAME -> validated Config, through the same loader as boot.

    For hot-loading a secondary or validating a swap target. Never touches
    the served config (`set_config`) or the boot resolution record — those
    describe the primary. Unknown names raise KeyError with the message the
    models query points at.
    """
    log = logging.getLogger("llm-mvp")
    cfg_path = resolve_config_path(name, root)
    if cfg_path is None:
        raise KeyError(f"unknown model config {name!r} — see the models query")
    raw_cfg, base_name, overridden = _resolve_raw_config(
        cfg_path, log, apply_n_ctx=apply_n_ctx, root=root
    )
    if base_name:
        log.info(
            "🧬 Config %s extends %s — overrides: %s",
            cfg_path.stem,
            base_name,
            ", ".join(overridden) or "(none)",
        )
    return _build_config(raw_cfg)


def load_config(path: Optional[Path] = None) -> Config:
    """
    Load configuration from YAML file.

    Args:
        path: Optional explicit path to config file. If None, uses discovery.

    Returns:
        Config: The loaded and validated configuration object
    """
    log = logging.getLogger("llm-mvp")
    try:
        cfg_path = (path or _default_config_path()).expanduser().resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

        raw_cfg, base_name, overridden = _resolve_raw_config(
            cfg_path, log, apply_n_ctx=True
        )

        # A config used to be self-contained and greppable. Inheritance trades
        # that for concision, so the resolved shape has to be VISIBLE at boot —
        # the same lesson the RoPE overrides taught: a setting you cannot see
        # is a setting you cannot debug.
        #
        # RECORDED, not just logged. init_config() runs at MODULE IMPORT, before
        # the server calls logging.basicConfig, so a log call here reaches a
        # handlerless logger at WARNING and is simply lost — the first live run
        # on an inherited config found exactly that. The startup path re-emits
        # this via describe_resolution() once logging exists.
        global _LAST_RESOLUTION
        _LAST_RESOLUTION = (cfg_path.stem, base_name, list(overridden))
        if base_name:
            log.info(
                "🧬 Config %s extends %s — overrides: %s",
                cfg_path.stem,
                base_name,
                ", ".join(overridden) or "(none)",
            )

        # MODEL PATHS ARE PER-MACHINE, and the configs are shared. When a
        # second machine joined this branch it repointed the paths it uses to
        # its own filesystem and pushed them, so the Mac then booted an arm
        # into `/home/lah-rb/models/...` and the server died at
        # `Model path does not exist`. Two machines cannot both be right in one
        # tracked absolute path.
        #
        # LLMVP_MODELS_ROOT redirects by BASENAME when the configured path is
        # absent locally (applied inside _resolve_raw_config, for every door).
        # It never overrides a path that resolves — a machine whose config is
        # correct is untouched — so this is a fallback, not a policy, and
        # configs stay the single statement of WHICH weights a model uses.
        config = _build_config(raw_cfg)
        set_config(config)
        return config
    except Exception as exc:
        log.error(f"❌ Failed to load configuration: {exc}")
        raise


# --------------------------------------------------------------------
# 4️⃣ Configuration Initialization
# --------------------------------------------------------------------


def init_config() -> Config:
    """
    Initialize the global configuration.

    Returns:
        Config: The loaded configuration object

    Raises:
        RuntimeError: If configuration loading fails
    """
    try:
        return load_config()
    except Exception as exc:
        logging.getLogger("llm-mvp").error(
            f"❌ Configuration initialization failed: {exc}"
        )
        raise RuntimeError(f"Configuration could not be loaded: {exc}")


# Initialize configuration on module import
try:
    init_config()
except Exception:  # pragma: no cover
    logging.getLogger("llm-mvp").warning(
        "⚠️ Configuration initialization deferred. "
        "Call core.config.init_config() explicitly."
    )


def strip_prior_reasoning_effective(model_cfg: Any) -> bool:
    """The prior-turn reasoning strip policy, resolved across its two
    spellings (strip_prior_reasoning, else the legacy resident_strip_reasoning).
    Duck-typed so backend/test doubles without the new field keep working."""
    v = getattr(model_cfg, "strip_prior_reasoning", None)
    if v is None:
        v = getattr(model_cfg, "resident_strip_reasoning", False)
    return bool(v)
