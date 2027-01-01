#!/usr/bin/env python3
"""
Core Configuration System

This module handles all configuration loading and validation for the LLM MVP project.
It provides a centralized place for managing configuration schemas, discovery,
and global access patterns.
"""

import ipaddress
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Dict, Iterable, List, Literal, Optional, Tuple, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from core.routing_lean import lean_word, parse_lean

# --------------------------------------------------------------------
# 1️⃣ Configuration Models (Pydantic)
# --------------------------------------------------------------------


#: How far flash attention may be from the truth on a card: V = 1's output from 1, random V's from the
#: double-precision sum (relative). The attention gate judges by it, the boot asks for it, and
#: model.attention_error_accepted states what a config accepts beyond it. Patched, the worst of MiMo's shape was 0.0014
#: and 0.0007; the fault reads 0.12 to 0.89 (2026-12-25, RTX 3090).
ATTENTION_TOLERANCE = 0.02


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


#: A routing lean as a config states it: a number of logits or "resident" (core/routing_lean.py).
Lean = Annotated[Optional[float], BeforeValidator(parse_lean)]


#: The paths a vision request is served on: the serving model's batched
#: engine (a hot secondary's own engine too, since 2026-12-21), for every model
#: with a projector (model.mmproj_path). ModelConfig.vision_paths names a
#: model's. The private path (a single-sequence vision context per request,
#: the batched path's fallback and the only path of a model without
#: vision_batched) went on 2026-12-21 (operator: an image is priced once and its
#: tokens live in the model's KV); since then a batched request that fails is
#: the request's error, and the projector alone says whether a model serves
#: images (vision_batched, whose one useful value was true, went the same day).
VISION_PATHS = ("batched",)


# ── THE SPLIT: one streamed model served by more than one machine (2026-12-22) ──
# A MEMBER machine holds a fixed set of each layer's routed experts and works on
# them for the PRIMARY, the machine serving the config, which keeps the trunk,
# the routing and the slots (dev/moe_stream/split/). model.moe_stream_split is
# the switch, and ModelConfig.split reads it and its fields, once, for every
# reader: the loader's options, a member finding its own entry, the catalog
# (core/catalog_rules.py R5) and the boot.

#: What crosses the link to a member (model.moe_stream_split):
#:   activations  the member EVALUATES the experts it holds: each layer, the
#:                layer's input and the chosen experts' ids and weights go
#:                over, their weighted sum comes back.
#:   weights      the member SERVES its experts' BYTES, as a fourth member of
#:                the stripe (the shape measured beside it).
SplitMode = Literal["activations", "weights"]
#: The modes a loader is built for. weights waits for the loader's remote
#: chunk source; until then a config stating it is refused by name.
SPLIT_MODES_BUILT = ("activations",)
#: The mode whose member's set can follow the session
#: (model.moe_stream_split_follow): the member must evaluate what it holds.
SPLIT_FOLLOW_MODE = "activations"
#: How every refusal names a set that follows, which most configs do not state,
#: and the way out of it.
SPLIT_FOLLOWS = (
    "the member's set follows the session (model.moe_stream_split_follow, on "
    "unless a config states false)"
)
SPLIT_FIXED_REMEDY = "state model.moe_stream_split_follow: false for the fixed set"
#: The streaming loader's switches for the tiers its experts live in, each with
#: the field that states it (inference/moe_tiers.py): slots A LAYER. The switch
#: is LLMVP's to set, so ouro_env may not state one a second time.
HOST_SLOTS_SWITCH = "LLAMA_MOE_STREAM_HOST_SLOTS"
CARD_SLOTS_SWITCH = "LLAMA_MOE_STREAM_CARD_SLOTS"
PROMPT_SLOTS_SWITCH = "LLAMA_MOE_STREAM_PROMPT_SLOTS"
PROMPT_SUM_SWITCH = "LLAMA_MOE_STREAM_PROMPT_SUM"
PROMPT_CARDS_SWITCH = "LLAMA_MOE_STREAM_PROMPT_CARDS"
MOE_TIER_SWITCHES = {
    HOST_SLOTS_SWITCH: "moe_stream_host_gib",
    CARD_SLOTS_SWITCH: "moe_stream_slots",
    PROMPT_SLOTS_SWITCH: "moe_stream_prompt_slots",
    PROMPT_SUM_SWITCH: "moe_stream_prompt_sum",
    PROMPT_CARDS_SWITCH: "moe_stream_prompt_cards",
}
#: What a sweep over two cards needs beside its own switch: without it what the
#: cards send each other goes by way of the host, over the links the experts are
#: loaded through. moe_stream_prompt_cards: 2 sets both.
CUDA_P2P = "GGML_CUDA_P2P"
#: What a store in host memory reads a batch with (the loader refuses it otherwise).
SKIP_WAVES = "LLAMA_MOE_STREAM_SKIP_WAVES"
#: Where the primary listens for its members ("<its own IP address>:<port>").
#: Every reader and message takes the field's name from here.
SPLIT_LISTEN = "moe_stream_split_listen"
#: The fields the switch turns on, each refused without it; the first four
#: are required with it (Config._validate_the_split).
SPLIT_FIELDS = (
    SPLIT_LISTEN,
    "moe_stream_split_members",
    "moe_stream_split_member_models",
    "moe_stream_split_placement",
    "moe_stream_split_deadline_ms",
    "moe_stream_split_follow",
)
SPLIT_REQUIRED = SPLIT_FIELDS[:4]
#: How a member's entry in moe_stream_split_member_models names a MEMBER FILE
#: (onboarding/member_file.py: its own experts and no more of the model) and
#: not a whole GGUF's first part. Its placement says what the file holds.
SPLIT_MEMBER_FILE = ".member.gguf"
#: Member machines a split may name: more than one is not built.
SPLIT_MEMBERS_BUILT = 1
#: model.moe_stream_split_deadline_ms unstated, and the least it may state.
SPLIT_DEADLINE_MS = 2000
SPLIT_DEADLINE_MS_FLOOR = 100

IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def split_member_address(text: str) -> IPAddress:
    """A member's ``"<IP address>"``, the address it connects FROM (the member
    dials, the primary listens: the operator, 2026-12-22); ValueError saying
    what is wrong. An ADDRESS, never a host name: the primary takes a
    connection from exactly it, so it names the link (a name can resolve to
    another interface), and the catalog can read whether it is private (R5).
    No port: the one port of a split is the primary's (SPLIT_LISTEN)."""
    text = str(text)
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        raise ValueError(
            f"{text!r} is not an IP address: a member is named by the address it "
            "connects from, without a port (the port is the one the primary "
            f"listens on, model.{SPLIT_LISTEN}) and never by a host name (it can "
            "resolve to another link)"
        ) from None
    if address.is_unspecified:
        raise ValueError(
            f"{text!r} is the wildcard address: a member connects from one address"
        )
    return address


def split_endpoint(text: str) -> Tuple[IPAddress, int]:
    """The primary's ``"<IP address>:<port>"`` (SPLIT_LISTEN) as (address,
    port); ValueError saying what is wrong. An ADDRESS, never a host name, as
    a member's: the primary binds exactly it and the members dial exactly it.
    An IPv6 address is written in brackets. The wildcard address is refused:
    the primary listens on the link to its members, never on every
    interface."""
    text = str(text)
    host, sep, port = text.rpartition(":")
    if not sep or not host:
        raise ValueError(f"{text!r} is not <IP address>:<port>")
    bracketed = host.startswith("[") and host.endswith("]")
    if bracketed:
        host = host[1:-1]
    elif ":" in host:
        raise ValueError(
            f"{text!r} is an IPv6 address without brackets: write [<address>]:<port>"
        )
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(
            f"{text!r} names {host!r}, which is not an IP address: the "
            "primary binds it and the members dial it (a host name can resolve "
            "to another link)"
        ) from None
    if bracketed and address.version != 6:
        raise ValueError(f"{text!r} puts an IPv4 address in brackets")
    if not (port.isascii() and port.isdigit() and 1 <= int(port) <= 65535):
        raise ValueError(f"{text!r} has port {port!r}: a port is 1-65535")
    if address.is_unspecified:
        raise ValueError(
            f"{text!r} is the wildcard address: the primary listens on the link "
            "to its members, never on every interface"
        )
    return address, int(port)


def endpoint_text(address: IPAddress, port: int) -> str:
    """``<address>:<port>``, an IPv6 address in brackets."""
    host = f"[{address}]" if address.version == 6 else str(address)
    return f"{host}:{port}"


@dataclass(frozen=True)
class SplitMember:
    """One member machine, as the config names it."""

    index: int  # its place in moe_stream_split_members, member_models and the placement file's members
    address: IPAddress  # what it connects from
    model: Path  # its own copy of the weights, a path on that machine

    @property
    def runs_from_a_member_file(self) -> bool:
        return self.model.name.endswith(SPLIT_MEMBER_FILE)


class SplitMembershipError(ValueError):
    """The machine a member was started on is not exactly one of the split's
    members."""


@dataclass(frozen=True)
class Split:
    """A split streamed model as its config states it (ModelConfig.split)."""

    mode: SplitMode
    listen_address: IPAddress  # the primary's own: what it binds, what a member dials
    listen_port: int
    members: Tuple[SplitMember, ...]
    placement: Path  # absolute: a relative path is under the LLMVP directory (BASE_DIR)
    deadline_ms: int
    follow: bool = False  # the member's set follows the session's text

    @property
    def listen(self) -> str:
        return endpoint_text(self.listen_address, self.listen_port)

    def member_here(self, own_addresses: Iterable[str]) -> SplitMember:
        """The member this machine is, given its own interface addresses.
        Every machine of a split reads the SAME config: the primary serves it,
        and each member is started from it. A member connects only from the
        address its entry names, so that address is its identity: its entry is the one
        whose address is this machine's. The primary is in no entry (its
        weights are model.path, the members' are member_models)."""
        own = {ipaddress.ip_address(str(a)) for a in own_addresses}
        mine = [m for m in self.members if m.address in own]
        if len(mine) == 1:
            return mine[0]
        named = ", ".join(str(m.address) for m in self.members)
        if not mine:
            raise SplitMembershipError(
                f"this machine is no member of the split: none of its addresses "
                f"is a member's ({named})"
            )
        raise SplitMembershipError(
            "this machine holds the addresses of "
            f"{', '.join(str(m.address) for m in mine)}: a member is one machine"
        )


class KvGeometry(_StrictSection):
    """What the GGUF's header says of a model's attention cache, stated in the
    config so that a check on a machine without the file can price the load
    (catalog rule R8). ``layers``: the layers that keep an attention cache (a
    hybrid's recurrent ones do not; a layer a loop passes twice counts twice).
    ``layer_bytes``: K and V of one cell of the largest of them, KV heads x
    (key length + value length) x 2 at f16. ``weights_bytes``: the file's size
    or a little over, only where model.probe_verified_weights_bytes is not
    stated."""

    layers: int = Field(ge=1)
    layer_bytes: int = Field(ge=1)
    weights_bytes: Optional[int] = Field(None, ge=1)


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
    #   model_max_context = the MODEL max context: the trained per-stream
    #                       positional range (n_ctx_train). No single
    #                       stream — prompt, session, or window — may
    #                       exceed it, regardless of how large the pool
    #                       is. None => n_ctx (single-stream convention,
    #                       correct whenever n_ctx <= n_ctx_train).
    n_ctx: int
    model_max_context: Optional[int] = None
    n_gpu_layers: int
    # WHICH GPU, on a multi-device host. The default is llama.cpp's own,
    # split_mode LAYER on device 0 — the model is spread across EVERY visible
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
    main_gpu: int = Field(default=0, ge=0)
    # "none" | "layer" | "tensor" (spelling checked below). The memory
    # governor (core/resident_models.split_shares) prices layer and tensor
    # over every card, and "none" on main_gpu; on a host with one GPU every
    # mode is that GPU.
    # - layer: whole layers per card, run in turn (pipelined). It adds memory,
    #   not single-stream speed, and wins BATCHED PREFILL: 1.5–1.7x tensor on
    #   8 x 1k prompts on 2x 3090 (2026-09-28).
    # - tensor: llama.cpp's tensor parallelism; every card works on every
    #   layer. +48–60 % decode against one card on 2x 3090 + NVLink.
    # "row" was removed: the CUDA backend no longer provides split buffers, and
    # tensor replaces it.
    split_mode: Literal["none", "layer", "tensor"] = "layer"
    # Per-device proportions for split_mode layer or tensor (llama.cpp
    # tensor_split). Deterministic placement for the 3060 layer-split
    # experiment (2026-08-22): the default free-VRAM-proportional split
    # moves with whatever else is resident at load time, which makes an
    # OOM ladder unrepeatable.
    tensor_split: Optional[list] = None
    seed: int
    verbose: bool

    @field_validator("attention_error_accepted")
    @classmethod
    def _an_error_that_can_be_accepted(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not ATTENTION_TOLERANCE < v < 1:
            raise ValueError(
                f"model.attention_error_accepted ({v}) must lie between "
                f"{ATTENTION_TOLERANCE}, which every config is allowed, and 1, "
                "which is all of the attention"
            )
        return v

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
    # window. Required for the resident cache's pinned heads on SWA models like
    # gpt-oss-120b: without it the static prefix (~1809 tok) far exceeds the SWA
    # window, so a forked head is inconsistent at the window boundary and the
    # next decode fails with `llama_decode code -3`. Costs extra SWA-layer KV
    # memory (every context is unified, one cell pool for all sequences, which
    # bounds the cost). Off by default (dense models don't need it;
    # cache_strategy windowed_batched runs an SWA model without it). It sizes
    # that cache and does not keep its cells: inference/batched_engine.py, A
    # WINDOW LOST UNDER A CUT (2027-01-01).
    swa_full: bool = False
    # How attention reads the unified cache when several sequences write in one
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
    # where a draft pays moves with it.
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
    # Per-config ceiling (GB) on a load's predicted HOST-RAM bytes, checked
    # BEFORE anything is allocated (_kv_preflight): weights + KV on unified
    # memory, and wherever layers stay on the CPU or the cards cannot be
    # read; only the host-side bytes of a load whose layers all sit on
    # discrete cards, where each card is checked against its own memory
    # instead (_preflight_on_cards). Unset = 0.87 of physical memory, which
    # is also the hard ceiling: a value here or in OURO_KV_PREFLIGHT_GB
    # lowers the budget and never raises it past that. Read under swa_full
    # only; a windowed load is held to the machine's ceiling. A model with
    # its own budget declares it HERE rather than relying on an operator
    # remembering OURO_KV_PREFLIGHT_GB at launch — a launch-time ritual is a
    # landmine, and the requirement belongs with the config that has it.
    # Precedence: OURO_KV_PREFLIGHT_GB (operator override) > this > the
    # machine's ceiling.
    kv_preflight_gb: Optional[float] = None
    # Bytes of KV per token as MEASURED on this machine. Set only when the
    # header formula is known wrong for the architecture: it assumes swa_full
    # gives every layer a full-size cache, which over-predicts ~2x on
    # interleaved-SWA models (gemma-4). Re-arms the preflight against real
    # geometry rather than disabling it by inflating kv_preflight_gb.
    kv_bytes_per_token_measured: Optional[int] = None
    # The header's facts of the attention cache (KvGeometry above). Read by the
    # catalog's check alone (rule R8), which asks every config on the Mac for
    # it; a load reads the header itself.
    kv_geometry: Optional[KvGeometry] = None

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
    # falls back to the formula rather than trusting a stale pass. A ceiling
    # with no weights recorded (null) is bound to nothing, so it is not a
    # verification either: the formula decides (until 2026-12-20 such a value
    # skipped the preflight outright).
    probe_verified_n_ctx: Optional[int] = None
    probe_verified_weights_bytes: Optional[int] = None
    # llama.cpp's flash attention and logical batch. The defaults are
    # llama.cpp's own: flash attention AUTO, a 2048-token batch.
    # auto (llama.cpp decides) | on | off: the names ouro_llama's flash_attn
    # option takes; any other value is refused at load.
    flash_attn_type: Literal["auto", "on", "off"] = "auto"
    # The largest attention error this config accepts on a CUDA card, a
    # fraction (0.34: an output may be off by a third); None: none beyond
    # ATTENTION_TOLERANCE. The kernel loses attention over a long context at
    # some head shapes; where that is measured and a cap on the rows costs more
    # than it is worth, the config says so here (the operator, 2026-12-25, of
    # Gemma on the 3060: "I don't think the speed loss is worth the relatively
    # small difference in attention correctness"). It stands for no
    # measurement: the record beside the bundle must hold one for the shapes,
    # window and rows, no worse than this (inference/attention_record.py;
    # configs/reference.yaml C3).
    attention_error_accepted: Optional[float] = Field(default=None, strict=True)
    # logical prefill batch; at most n_ctx is passed (load_options)
    n_batch: int = Field(default=2048, ge=1)
    # Micro-batch (llama.cpp n_ubatch), at most n_batch (refused at load
    # otherwise; a config whose n_batch is below 512 states its n_ubatch). A
    # vision model with NON-CAUSAL image attention (gemma) must fit a whole
    # image in one micro-batch -- past it llama.cpp aborts the process (refused
    # upstream of the decode since 2026-12-01). The per-config choice
    # (operator, 2026-12-01): a model that fits its machine with room raises
    # n_ubatch to the projector's image budget (a larger compute buffer); a
    # tight one caps the image instead (vision_image_max_tokens <= n_ubatch,
    # what llama.cpp's own tools do).
    n_ubatch: int = Field(default=512, ge=1)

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
    # rope_scaling_type, by name (ouro_llama's rope_scaling_type option, which
    # maps each to llama.cpp's enum): none | linear | yarn | longrope; None =
    # unspecified, the GGUF's own. Any other value is refused at load.
    rope_scaling_type: Optional[Literal["none", "linear", "yarn", "longrope"]] = None
    rope_freq_base: Optional[float] = None
    rope_freq_scale: Optional[float] = None
    yarn_ext_factor: Optional[float] = None
    yarn_attn_factor: Optional[float] = None
    yarn_beta_fast: Optional[float] = None
    yarn_beta_slow: Optional[float] = None
    yarn_orig_ctx: Optional[int] = None
    # DFlash speculative decoding — BATCHED ENGINE ONLY (2026-10-02). A drafter
    # model (arch `dflash`) reads the target's hidden states at a few layers and
    # proposes up to speculative_n_max tokens per stream per step in one
    # non-causal pass; the target verifies them in the same batch (lossless in
    # distribution). Muse on two 3090s, tensor split: 59 -> 92-111 tok/s per
    # stream, +21% aggregate at 8 streams, pack quality unchanged
    # (dev/bench_spec_decode.py, dev/spec_dflash_smoke.py [removed 2026-12-13, last in 758bf24f]). Costs ~15% prefill
    # (layer-input extraction on every target decode) and the drafter's
    # weights + a KV cache the size of the target's cell count — q8_0 halves
    # it. n_max 3 measured best (7 slower everywhere; 15 wins only translation
    # and loses at 8 streams). Unset = plain decoding.
    speculative_type: Optional[str] = None  # "dflash"
    speculative_draft_model: Optional[str] = None
    # ── WHICH llama.cpp (dev/llama_bindings/PLAN.md) ─────────────────────
    # LLMVP's own bindings (llmvp/ouro_llama): a C shim compiled against one
    # llama.cpp tree into a bundle under ~/llmvp_backends/<name>
    # (llmvp.py --build-bundle). The bundle is `ouro_bundle`, else
    # $OURO_LLAMA_BUNDLE, else the machine's own default,
    # ~/llmvp_backends/default (a symlink to one bundle: one pointer per
    # machine swaps the llama.cpp its configs run on). Name a bundle here
    # only when the config needs one tree (a streaming bundle). One bundle per
    # process.
    ouro_bundle: Optional[str] = None
    # MoE expert STREAMING (a streaming bundle, ouro only; 2026-12-01, M5): routed
    # experts load from disk into a per-layer cache on the cards (llama.cpp PR
    # #25294 + dev/moe_stream's patches). slots = experts cached per layer
    # (llama-server's --moe-stream-cache Ns); io_threads / direct as its flags.
    # The slots are the CARDS'; a store in this machine's memory is
    # moe_stream_host_gib, below.
    moe_stream: bool = False
    moe_stream_slots: Optional[int] = None
    moe_stream_io_threads: Optional[int] = None
    moe_stream_direct: bool = False
    # A STORE OF EXPERTS IN THIS MACHINE'S MEMORY, evaluated by its CPU
    # (2026-12-26; inference/moe_tiers.py, dev/moe_stream/kimi_shape/): the
    # switch, in GiB. For a model whose always-on part fills the cards (the
    # operator, 2026-12-26: "So far our best evidence points to experts off the
    # cards on cpu lanes"). Set, moe_stream_slots (the few on the cards, 0
    # allowed) and moe_stream_prompt_slots are required. LLMVP makes whole slots
    # a layer of it from the header, counts it in the KV preflight beside the
    # loader's RAM cache, and refuses a bundle that cannot. NOT bit for bit the
    # cards' arithmetic: a CPU kernel rounds otherwise.
    moe_stream_host_gib: Optional[float] = None
    # SLOTS A PROMPT'S MICRO-BATCH IS SWEPT THROUGH: one pool A CARD, which all its
    # layers use in turn, beside the layers' own slots (not a count a layer, and
    # free of moe_stream_slots). Each takes one expert's bytes on every card. A
    # prompt then never goes to the CPU. Large
    # micro-batches (n_batch = n_ubatch, up to 4,096) are for them: each sweeps
    # a layer's experts once. None = in waves over the layers' own slots.
    moe_stream_prompt_slots: Optional[int] = None
    # How a prompt's sweep adds a layer's experts: "arriving", as each is
    # computed, in whole numbers (the same bits whatever the order, the pool or
    # the cards; at most 16 experts a token; no Metal version), or "ordered", as
    # the model adds them (every expert's rows kept until the layer's end: 0.8 GB
    # more of a card for Kimi at 4,096 tokens). None = the loader's default,
    # arriving (the operator ruled for it, 2026-12-26).
    moe_stream_prompt_sum: Optional[Literal["arriving", "ordered"]] = None
    # The cards a layer's sweep loads over: 1, its own, or 2 under a layer split
    # (MiMo at 4,096 tokens: 98.6 tok/s over one link, 161.3 over both, the same
    # bits). 2 also sets GGML_CUDA_P2P. A tensor split uses both anyway. None = 1.
    moe_stream_prompt_cards: Optional[Literal[1, 2]] = None
    # The ROUTING LEAN (NOT exact): the router favours experts already in the
    # slots, by this many logits, in both the routing and the read-ahead's guess
    # (LLAMA_MOE_STREAM_ROUTE_LEAN / _LOOKAHEAD_LEAN); on a split it favours the
    # member's experts too. None = exact. Its own field
    # so a lean config extends the base without restating its ouro_env (extends
    # replaces a nested map, it does not merge it). Since 2026-12-25 it is what
    # a request takes that states no lean of its own.
    moe_stream_lean: Lean = None
    # THE MOST A REQUEST MAY STATE, and the switch that lets one state a lean at
    # all (core/routing_lean.py; the operator, 2026-12-25: per request, missions
    # included, the range "at least the max level forcing no eviction"): a
    # number of logits, or "resident", under which no expert is loaded that is
    # not at hand (no number promises that). It needs moe_stream, a boot lean
    # within it, and a bundle that can change the lean of a loaded model (the
    # boot refuses any other by name). None = every request is served at
    # moe_stream_lean, and one that states another is refused.
    moe_stream_lean_max: Lean = None
    # THE SPLIT (2026-12-22, being built; see the block above SplitMode): a
    # second machine evaluates a fixed set of this streamed model's experts.
    # moe_stream_split is THE SWITCH: unset, the model runs here alone and no
    # moe_stream_split_* field may be stated; set, listen, members, member_models
    # and placement are required (Config._validate_the_split). The operator: "if a
    # config defines a multiple machines, we need to make all members be
    # present to run the config. ... An optional config field turns on the
    # logic in python and flip other fields to required when on." So no
    # fallback: a member absent at boot refuses the boot. Flat fields, as the
    # lean's, because `extends` replaces a nested map whole.
    moe_stream_split: Optional[SplitMode] = None
    # "<IP address>:<port>": the primary's own address and port, where it
    # listens and its members dial (split_endpoint). The members dial because a
    # Mac takes no inbound connection without its firewall's word (the operator,
    # 2026-12-22: "The secondary side dials seems like a good fit"). Its name is
    # SPLIT_LISTEN's.
    moe_stream_split_listen: Optional[str] = None
    # "<IP address>" a member machine, in order: what it connects from
    # (split_member_address).
    moe_stream_split_members: Optional[List[str]] = None
    # Each member's own copy of the weights (its GGUF's first part, or a member
    # file, SPLIT_MEMBER_FILE, whose placement says what it holds), an
    # absolute path on THAT machine, in the members' order. model.path is the
    # primary's: both machines read this one config.
    moe_stream_split_member_models: Optional[List[Path]] = None
    # The placement file (the placement tool's): which experts each member
    # holds, hashed in the boot handshake. Relative to the LLMVP directory, so
    # both machines' checkouts read the same file.
    moe_stream_split_placement: Optional[Path] = None
    # A member's reply later than this, or a broken connection, is a LOST
    # member (the request fails, the engine parks): a liveness bound, not a
    # speed one. None = SPLIT_DEADLINE_MS.
    moe_stream_split_deadline_ms: Optional[int] = None
    # THE MEMBER'S SET FOLLOWS THE SESSION (dev/moe_stream/split/FOLLOW.md):
    # every 16 tokens the primary swaps a few of the member's experts for ones
    # the running sequence uses. None = ON, with moe_stream_split: activations;
    # false = the placement's set, fixed (baselines, gates, a placement or a
    # bundle without what it needs). It needs one stream (as every split:
    # Config._validate_the_split), a placement file with a follow table (catalog
    # R5, and the boot) and a bundle with the capability moe_split_follow (the
    # boot); a split without one of them is refused and says to state false.
    # History: added 2026-12-22, off by default, because the fixed set fits
    # text it was not ranked on poorly; on by default since 2026-12-23 (the
    # operator: "merge it, unless you see a reason to keep it off I would
    # default to it being on") after the cards read +3 to +12 % tok/s exact and
    # +5 and +8 % under a lean of 0.5, with no cost the texts could show.
    moe_stream_split_follow: Optional[bool] = None
    # Environment for the bundle's loader, set in this process before the model
    # loads (the streaming patches read LLAMA_MOE_STREAM_* / GGML_* knobs at
    # load). Ouro only: the knobs belong to a bundle, and one bundle per process.
    ouro_env: Dict[str, str] = Field(default_factory=dict)
    speculative_n_max: int = 3
    # The drafter's KV cache type (its context's type_k / type_v).
    speculative_draft_cache_type: Literal["f32", "f16", "q8_0", "q4_0", "bf16"] = "q8_0"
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
    def _thinking_requires_availability(self):
        # An unavailable model cannot be "on": force the policy off so the
        # config cannot claim behavior the model cannot deliver.
        if not self.thinking_available and self.thinking != "off":
            self.thinking = "off"
        return self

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
    # Whether THIS model's chat template writes its family's post_system line
    # (2026-12-14, the owner: "Give the family a switch for the line"). Stated
    # by every config whose family marks the line per model
    # (formats/<family>.yaml system_block.post_system_per_model: tekken's
    # [MODEL_SETTINGS]{"reasoning_effort": ...}[/MODEL_SETTINGS], which
    # Mistral-Medium-3.5's template writes and Devstral-Small-2's does not);
    # refused for any other family. Read from the template, as the family's
    # other facts are. false: the line is never written (formats/effort.py
    # resolves an empty line).
    post_system_line: Optional[bool] = None
    # What a session does with a turn in which the FSM found no reasoning, on
    # a model whose family's template drops earlier reasoning
    # (drops_prior_reasoning; core/session_manager.py, THE TEMPLATE'S
    # HISTORY). "template" (the default): it is put back to the template's
    # form like every other turn. "as_decoded": it stays as the model decoded
    # it, its empty reasoning form included, and its answer is not decoded a
    # second time with the next turn. Measured per model (the session-history
    # gate's unreasoned arm, configs/reference.yaml step 3c), so it lives on
    # the model's config, not the family's. Read only through
    # keeps_unreasoned_turns; refused where drops_prior_reasoning is false.
    unreasoned_turns: Literal["template", "as_decoded"] = "template"

    # Per-flow static-prefix KV cache (OPT-IN, default off). A request carrying
    # a flow_cache_key + its static prefix (persona + fixed instructions) gets
    # that prefix's KV pinned on a reserved sequence of the resident cache on
    # first use (seq ops: memory_seq_cp), and later visits fork it, so only the
    # dynamic tail is prefilled — the per-flow generalization of the global
    # static buffer. Needs cache_strategy batched (the resident cache; warned at
    # load otherwise): the restricted profile allocates no flow band. LRU-bounded.
    flow_kv_cache: bool = False
    # Flows pinned at once (the band's seqs); 0 is refused at load.
    flow_kv_cache_max: int = Field(default=8, ge=1)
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
    # under load. 0 is refused at load: it would rebuild the context at every
    # idle check (interval) or after every request (seconds).
    context_refresh_interval: int = Field(default=75, ge=1)
    context_refresh_seconds: int = Field(default=1800, ge=1)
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
    # On the RESTRICTED profile (hybrid_batched) since 2026-12-15: a turn-0 or
    # stateless install is a whole-sequence fork (exact), a mid-session swap
    # the STALE-BODY splice (inference/batched_engine.py, HEAD SWAP ON THE
    # RESTRICTED PROFILE: an approximation, measured in
    # dev/effort_line/HYBRID_CHECK.md §3), each pinned level and the splice's
    # scratch sequence a recurrent state in the context (the boot logs the
    # band's cost). Refused at load where the level does not live in the head
    # (Config._refuse_a_head_swap_with_nothing_to_swap) and, once the model is
    # loaded, on a restricted cache without recurrent state or with a windowed
    # attention cache (where the splice was never measured). A cache that
    # copies whole sequences only (Kimi K3.1's, 2026-12-29) has the band and no
    # splice: a session keeps the head its first turn installed.
    reasoning_head_swap: bool = False
    # HEADS OF ONE LENGTH (2026-12-28, formats/head_padding.py): every effort
    # point's head filled up to the longest with the family's own filler
    # (formats/<family>.yaml system_block.head_filler), so that the swap above
    # can change a session's level where the heads differ in length (it keeps
    # the head otherwise). Off by default: a padded head is not the template's
    # bytes, and what that costs a model is measured first
    # (dev/effort_line/head_padding_arms.py). Refused where nothing would use it.
    reasoning_head_padding: bool = False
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
    # 1.40GB beside 19.65GB). What it DOES cost is its projector copies
    # (vision_encoders) and their encoders' compute buffers; an image's cells
    # live in the text pool (n_ctx), on a seat. (Until 2026-12-21 a private
    # single-seq context of vision_n_ctx per request too.) THE ONE SOURCE OF
    # TRUTH for vision since 2026-12-21: a model with a projector serves image
    # requests on the batched path, one without serves none (model.vision_batched,
    # which also had to say so, went that day). A config with head images
    # (knowledge.images) serves image requests too: no config uses head images
    # today, so that needs no special case.
    mmproj_path: Optional[Path] = None
    # The projector's image token budget (mtmd image_max_tokens); None = the
    # projector's own. Cap it at n_ubatch on a tight machine for a non-causal vision
    # model (see n_ubatch); a smaller budget means a lower-resolution image.
    vision_image_max_tokens: Optional[int] = None
    # ── BATCHED VISION (2026-08-26 build; dev/BATCHED_VISION doc) ──────
    # Vision requests go through the batched multi-seq text engine: image
    # embeddings are encoded by the model's projector copies and decoded onto
    # an ordinary working seat's seq, so N vision streams cost KV only — no
    # per-stream 1.2 GiB compute buffer. Served on the SERVING model's engine:
    # the primary, named or not, or a hot secondary (until 2026-12-21 any
    # request that named a model, the primary's own name included, went to the
    # private path). The only vision path since the private one went
    # (2026-12-21), for every model with a projector; a batched request that
    # fails is the request's error. (Until then model.vision_batched turned it
    # on; a config that still states it is refused by name.)
    # Cap on this model's concurrent batched-vision streams (the backend's
    # vision_streams semaphore, one per loaded model since 2026-12-21; it was
    # process-wide, sized by the first config that used it). Seats are the
    # hard bound; this keeps vision from starving text lanes of seats.
    vision_batched_max_streams: int = Field(default=3, ge=1)
    # The projector copies (mtmd ENCODER contexts) of this model's vision
    # path: ONE pool per loaded model (backend ``vision_encoders``), built at
    # the first vision request. A batched vision stream leases one copy for
    # its tokenize + encode + image install, so one copy serves one request
    # at a time (an encode is a ViT+projector forward writing the copy's own
    # scratch). Each copy uploads the whole projector (~0.9 GB for paddle's
    # mmproj) on the projector device; the memory governor and the preflight
    # count them. Fewer copies than vision_batched_max_streams queue their
    # encodes on the pool. Head images (knowledge.images) use a projector of
    # their own: their image budget is knowledge.image_max_tokens, fixed when
    # a copy is loaded.
    vision_encoders: int = Field(default=1, ge=1)
    # Offload the mtmd projector to the GPU. TRUE IS NOT "the model's GPU":
    # the projector does not follow main_gpu. Unless vision_projector_device
    # names a device, mtmd allocates on its DEFAULT device — device 0, the
    # first GPU. On a multi-GPU host that means a model pinned to card 1 still
    # puts its projector on card 0, and the memory governor charges it there
    # (resident_models.footprint_by_device).
    #
    # Set false to keep the projector in host RAM instead, which is the escape
    # hatch when device 0 is full: it costs image-encode speed, not fidelity.
    vision_projector_gpu: bool = True
    # ggml device NAME ("CUDA1"; Metal's is "MTL0"; case-insensitive) to put
    # the projector on, overriding the default-device behaviour above. The
    # backend passes it to mtmd as the ouro shim's "device" option for every
    # projector copy this model makes, and the governor charges that device.
    # A name that is not a GPU on this host, or a bundle whose shim predates
    # the option (cap mtmd_device) asked for anything but the first GPU, is
    # refused at load. None = mtmd's default (the first GPU). Ignored when
    # vision_projector_gpu is false.
    vision_projector_device: Optional[str] = None
    # Device memory the FIRST request on each vision path allocates and keeps,
    # in bytes: {path: {GPU index (main_gpu order): bytes}}, the paths
    # VISION_PATHS names (batched alone since 2026-12-21). The first request
    # builds the model's encoder pool (projector copies and their compute
    # buffers). Lazy, so a device's free memory does not show it until that
    # request has run. MEASURED: a device's free memory before and after the
    # first request at the largest image the model reads. The memory governor
    # (core/resident_models.py) holds it free for a loaded model until the
    # path has served, and charges it to a model it admits. A path the model
    # cannot serve (vision_paths) is refused; unstated, or None, it is priced
    # by formula: the encoder pool (projector copies plus
    # UNMEASURED_ENCODER_BYTES each, on the projector's device). Until
    # 2026-12-14 this was one {GPU: bytes} map for the model, and the first
    # request on either path cleared it: muse's first batched request left
    # nothing held for its private fallback's first (1.1 GiB a card). The
    # private path's figure went with that path (2026-12-21), refused by name.
    vision_first_request_bytes: Optional[Dict[Literal["batched"], Dict[int, int]]] = (
        None
    )
    # Reject an image larger than this rather than letting mtmd OOM. 32MB.
    vision_max_image_bytes: int = 33_554_432
    # Directories a vision request may read image PATHS from. Empty = paths are
    # refused entirely and only inline base64 is accepted. This is a security
    # boundary, not a convenience: without it the endpoint is an arbitrary file
    # read for anything that can reach the port.
    vision_image_roots: list[str] = Field(default_factory=list)

    @field_validator("split_mode", mode="before")
    @classmethod
    def _validate_split_mode(cls, v: Any) -> Any:
        if v is None:
            return None  # a stated null: refused by the field's type
        normalized = str(v).strip().lower()
        if normalized == "row":
            raise ValueError(
                "split_mode 'row' is no longer supported: llama.cpp's CUDA backend "
                "dropped split buffers ('device CUDA0 does not support split buffers'). "
                "Use 'tensor' (tensor parallelism, its replacement) or 'layer'."
            )
        allowed = {"none", "layer", "tensor"}
        if normalized not in allowed:
            raise ValueError(f"split_mode must be one of {sorted(allowed)}, got {v!r}")
        return normalized

    @field_validator("vision_first_request_bytes", mode="before")
    @classmethod
    def _validate_vision_first_request_bytes(cls, v: Any) -> Any:
        if v is None:
            return None
        shape = (
            "{batched: {0: <bytes>, 1: <bytes>}}: for each vision path the "
            "model serves, what its first request allocates on each GPU index"
        )
        if not isinstance(v, dict) or not v:
            raise ValueError(f"vision_first_request_bytes is {shape}; got {v!r}")
        if any(not isinstance(per_device, dict) for per_device in v.values()):
            raise ValueError(
                "vision_first_request_bytes is keyed by vision path since "
                f"2026-12-14, {shape}; got the one map {v!r}: measure each "
                "path's first request and state it under its path"
            )
        for path, per_device in v.items():
            if path not in VISION_PATHS:
                raise ValueError(
                    f"vision_first_request_bytes names {path!r}, which is no "
                    f"vision path (the paths are {', '.join(VISION_PATHS)})"
                )
            if any(
                not isinstance(d, int) or not isinstance(n, int) or d < 0 or n < 0
                for d, n in per_device.items()
            ):
                raise ValueError(
                    f"vision_first_request_bytes.{path} maps a GPU index (0, 1, "
                    f"...) to the bytes measured there; got {per_device!r}"
                )
        return v

    @property
    def vision_paths(self) -> tuple:
        """The vision paths this model can serve (VISION_PATHS' names): batched
        vision with a projector (mmproj_path), else none (since 2026-12-21: the
        private path went, and vision_batched with it)."""
        return VISION_PATHS if self.mmproj_path else ()

    @property
    def split(self) -> Optional[Split]:
        """The split this model is served as (moe_stream_split and its fields,
        Config._validate_the_split checks them at load), or None when the
        switch is unset. The one reader of its fields."""
        if self.moe_stream_split is None:
            return None
        members = tuple(
            SplitMember(i, split_member_address(text), Path(model))
            for i, (text, model) in enumerate(
                zip(
                    self.moe_stream_split_members,
                    self.moe_stream_split_member_models,
                    strict=True,
                )
            )
        )
        placement = Path(self.moe_stream_split_placement).expanduser()
        if not placement.is_absolute():
            placement = BASE_DIR / placement
        deadline = self.moe_stream_split_deadline_ms
        listen_address, listen_port = split_endpoint(getattr(self, SPLIT_LISTEN))
        return Split(
            mode=self.moe_stream_split,
            listen_address=listen_address,
            listen_port=listen_port,
            members=members,
            placement=placement,
            deadline_ms=SPLIT_DEADLINE_MS if deadline is None else deadline,
            follow=(
                self.moe_stream_split == SPLIT_FOLLOW_MODE
                if self.moe_stream_split_follow is None
                else self.moe_stream_split_follow
            ),
        )

    @model_validator(mode="after")
    def _first_request_figures_name_served_paths(self):
        """A first-request figure for a path the model cannot serve would be
        held free for a request that never comes."""
        stated = sorted(set(self.vision_first_request_bytes or {}))
        unserved = [path for path in stated if path not in self.vision_paths]
        if unserved:
            raise ValueError(
                f"vision_first_request_bytes states {', '.join(unserved)}, a "
                f"path this model cannot serve: it has no projector (mmproj_path)"
            )
        return self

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

    @model_validator(mode="after")
    def _post_system_line_fits_the_family(self):
        """``post_system_line`` is stated exactly by the configs of a family
        whose post_system line is per model (formats/<family>.yaml
        system_block.post_system_per_model). A family with no format yaml is
        the boot's error to report, as in the check above."""
        from formats.registry import load_schema

        try:
            schema = load_schema(self.family)
        except FileNotFoundError:
            return self
        per_model = bool(schema.system_block.post_system_per_model)
        if per_model and self.post_system_line is None:
            raise ValueError(
                f"model.post_system_line is required for family {self.family!r}: "
                "state whether this model's chat template writes the family's "
                f"post_system line (formats/{self.family}.yaml); read it from "
                "the template in the GGUF's header"
            )
        if not per_model and self.post_system_line is not None:
            raise ValueError(
                f"model.post_system_line is stated, but family {self.family!r} "
                "has no per-model post_system line "
                "(system_block.post_system_per_model): remove it"
            )
        return self

    @model_validator(mode="after")
    def _unreasoned_turns_need_a_template_that_drops(self):
        """``unreasoned_turns: as_decoded`` only on a model whose sessions put
        turns back (unreasoned_turns_refusal)."""
        why = unreasoned_turns_refusal(self, self.unreasoned_turns)
        if why:
            raise ValueError(why)
        return self


def drops_prior_reasoning(model_cfg: ModelConfig) -> bool:
    """Whether a session on this model puts each turn back to its template's
    history form (the turn rollback, design s-rollback 2026-12-14): true when
    the model can think (``thinking_available``) and its family's template
    writes an earlier answer without its reasoning (formats/<family>.yaml
    ``thinking.history: drop``). Thinking-off turns count: the generation
    prompt's closed form is not what such a template writes in history.

    The ONE resolver: the engine (spare sequences) and the session manager
    read this, never the family's field. There is no config override; the
    template rules (owner, 2026-12-14), and the session-history gate
    (``llmvp.py --session-history-gate``) measures it on the model.
    ``model_cfg`` is a config's ``model`` block. A family with no format yaml
    raises FileNotFoundError, as every render of it would."""
    if not model_cfg.thinking_available:
        return False
    from formats.registry import load_schema

    return load_schema(model_cfg.family).thinking.history == "drop"


def keeps_unreasoned_turns(model_cfg: ModelConfig) -> bool:
    """Whether a session on this model keeps a turn in which the FSM found no
    reasoning as decoded instead of putting it back to the template's form
    (2026-12-15; core/session_manager.py, THE TEMPLATE'S HISTORY): the model
    config's ``unreasoned_turns: as_decoded``, which load refuses unless
    drops_prior_reasoning is true. The ONE reader of the key, beside
    with_unreasoned_turns, its one writer: where the declaration lives (the
    model's config, not the family's: whether a model tolerates its empty
    reasoning form in history is measured on its weights) is this function's
    and the schema's business alone."""
    return model_cfg.unreasoned_turns == "as_decoded"


def unreasoned_turns_refusal(model_cfg: ModelConfig, value: str) -> Optional[str]:
    """Why ``model_cfg`` cannot state ``unreasoned_turns: value``, or None:
    "as_decoded" acts only where a session puts turns back
    (drops_prior_reasoning); anywhere else it would read as live and do
    nothing."""
    if value != "as_decoded":
        return None
    try:
        drops = drops_prior_reasoning(model_cfg)
    except FileNotFoundError:
        return (
            f"model.unreasoned_turns 'as_decoded': family {model_cfg.family!r} "
            "has no format yaml, so whether its template drops earlier "
            "reasoning cannot be read"
        )
    if drops:
        return None
    why = (
        "it cannot think (thinking_available: false)"
        if not model_cfg.thinking_available
        else f"its family's template keeps earlier reasoning "
        f"(formats/{model_cfg.family}.yaml thinking.history: keep)"
    )
    return (
        "model.unreasoned_turns 'as_decoded' keeps a turn with no reasoning as "
        "decoded instead of putting it back to the template's form, and a "
        f"session on this model puts no turn back: {why}, so every turn already "
        "stays as decoded. There is nothing for it to act on: remove it"
    )


def with_unreasoned_turns(config: "Config", value: str) -> "Config":
    """A copy of ``config`` whose model states ``unreasoned_turns: value``,
    refused as load refuses it (unreasoned_turns_refusal). For the
    session-history gate's unreasoned arm, which measures both values on one
    loaded model; no file is edited."""
    why = unreasoned_turns_refusal(config.model, value)
    if why:
        raise ValueError(why)
    model = config.model.model_copy(update={"unreasoned_turns": value})
    return config.model_copy(update={"model": model})


class PromptConfig(_StrictSection):
    """Configuration for prompt formatting.

    Most prompt formatting is now driven by the format schema
    (determined by model.family).  This section only holds the
    persona file path for developer instructions.
    """

    persona_file: Optional[Path] = None  # Path to SOUL.md or equivalent
    tools_file: Optional[Path] = None  # Path to tools definition file


def trained_window(model: "ModelConfig") -> int:
    """THE WINDOW the output default follows: the model's trained context,
    model.model_max_context (its GGUF header's <arch>.context_length), else
    n_ctx where a config states none (archive/ and tests: every live local
    config states it, catalog rule R1). Operator, 2026-12-20: "Windowed
    default makes the most sense."

    Not stream_context_limit, which n_ctx moves: the server
    clamps every budget to that window less the prompt (resolve_max_tokens,
    the batched engine's admission), so a default at the trained window
    serves whatever per-stream window the config's n_ctx gives the model: a
    raised n_ctx raises what an unbudgeted request may write, with nothing to
    restate."""
    return int(model.model_max_context or model.n_ctx)


class BelowWindow(_StrictSection):
    """Why generation.max_tokens_default sits below the window
    (trained_window). Operator, 2026-12-20: "If more agents running a smaller
    context is desired, that should be set and specified." The two halves of
    the written rule (reference.yaml, generation.max_tokens_default): what the
    limit protects, and what it costs. Catalog rule R1 holds it beside its
    value: stated in the file that states the value, and only where the value
    is below the window."""

    protects: str
    costs: str

    @field_validator("protects", "costs")
    @classmethod
    def _stated(cls, v: str) -> str:
        if not v.strip():
            raise ValueError(
                "generation.below_window says what the limit protects and what "
                "it costs: write it, or state no value below the window"
            )
        return v


class GenerationConfig(_StrictSection):
    """Configuration for text generation parameters."""

    # The completion budget of a request that names none (resolve_max_tokens).
    # Unstated, it is the window: trained_window, filled in by
    # Config._output_default_is_the_window. A config states a value only
    # below the window, with below_window saying why (catalog rule R1).
    max_tokens_default: Optional[int] = Field(None, ge=1)
    below_window: Optional[BelowWindow] = None
    # The sampling temperature of a request that names none; 0.0 is greedy.
    temperature_default: float = Field(0.7, ge=0)
    # Sampling settings. Each passes to the sampler (ouro_llama's
    # SamplingParams) under its own name, and the default here is the one
    # served. A zero is a setting: top_k 0 is no top-k limit, min_p 0.0 off.
    top_p: float = 0.95
    # REST /generate streams when the request does not say
    streaming_default: bool = False
    top_k: int = 40
    min_p: float = 0.05
    presence_penalty: float = 0.0
    # Neutral by default. If a model starts jamming on a token run, a small
    # bump (1.05-1.15) is the first lever to try before anything structural:
    # vendor guidance offers no default here, only a remedial range once
    # repetition is actually observed.
    repeat_penalty: float = 1.0

    # Shared lookback window for repeat/frequency/presence penalties
    # (llama.cpp penalty_last_n). The library default (64 tokens) is blind
    # to paragraph-scale repetition — the live qwen3 deliberation orbits
    # cycle at ~800 tokens (dev/qwen3_loop_research.md). Set ~2048 on
    # GDN-hybrid configs so presence/repeat penalties actually see the
    # cycle. None => library default (64). The degeneration retry widens
    # it to its own window (degen_retry_penalty_last_n).
    penalty_last_n: Optional[int] = None

    # DRY sampler (Don't Repeat Yourself) — the purpose-built long-period
    # repetition breaker: penalizes continuing a sequence that would extend
    # a match against earlier output, with penalty growing exponentially in
    # match length (multiplier * base^(len - allowed_length)). An ~800-token
    # verbatim cycle is astronomically penalized where classic penalties
    # (windowed, per-token) never fire. Enable on Qwen3 GDN-hybrid configs
    # (dry_multiplier ~0.8); 0 => off. The other three are passed to the
    # sampler only while DRY is on; -1 is the whole context.
    dry_multiplier: float = 0.0
    dry_base: float = Field(1.75, gt=0)
    dry_allowed_length: int = Field(2, ge=1)
    dry_penalty_last_n: int = -1

    # Frequency penalty (llama.cpp penalty_freq). Separate from presence:
    # scales with how OFTEN a token appeared, not merely whether it did.
    penalty_freq: float = 0.0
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
    # dev/qwen3_loop_research.md), with the penalties' lookback window
    # widened so presence sees a paragraph-scale cycle. Off by default.
    degen_retry_enabled: bool = False
    degen_retry_temperature: float = Field(1.0, gt=0)
    degen_retry_presence_penalty: float = Field(1.5, gt=0)
    degen_retry_penalty_last_n: int = Field(2048, ge=1)

    # Degenerate-repetition guard (see llmvp/inference/repetition.py). Aborts a
    # turn that collapses into token-level repetition (e.g. the Gemma-4 defect)
    # instead of letting it fill max_tokens (~1h hang). On by default for every
    # model; set ``repetition_guard_enabled: false`` per-config to disable. Not a
    # llama.cpp sampler param — sampler defaults are untouched.
    # A single token repeated repetition_max_run times in a row, or an exact
    # 2..repetition_max_cycle_period token block repeated
    # repetition_min_cycle_reps times back to back, is never legitimate
    # prose or code, and caps a degenerate turn at tens of tokens.
    repetition_guard_enabled: bool = True
    repetition_max_run: int = Field(48, ge=1)
    repetition_max_cycle_period: int = Field(8, ge=1)
    repetition_min_cycle_reps: int = Field(12, ge=1)

    # Long-cycle guard (see llmvp/inference/runaway_capture.py). The
    # repetition guard's horizon is 8-token cycles; live failure
    # (qwen3-next-coder menu turn) looped at paragraph scale — 130k+
    # tokens, 43 watchdog cancellations, text discarded. This guard runs
    # a structural distinct-chunk check every ~2k tokens, aborts the
    # turn through the same DegenerateGenerationError path, and dumps
    # the partial text to logs/runaway_captures/ for inspection.
    # Abnormally-ended generations (consumer cancel == agent watchdog)
    # are captured too.
    long_cycle_guard_enabled: bool = True

    # Session temperature floor. Deep multi-turn sessions are repetition
    # attractors (live-observed: degenerate generations at turn 5-6 on a
    # model NOT otherwise predisposed; sparse MoEs hit it earliest) — low
    # requested temperatures compound across accumulated KV. When set,
    # session turns at depth >= session_temp_floor_after_turn (2: the third
    # turn onward) are sampled at no less than the floor.
    # Completions and shallow turns honor the requested temperature
    # untouched. None => disabled.
    session_temp_floor: Optional[float] = None
    session_temp_floor_after_turn: int = Field(2, ge=0)

    # Global temperature floor — a per-model refusal to sample below
    # this value for ANY request (completions and all session turns).
    # Every observed live runaway sat in the 0.24-0.32 effective-temp
    # band (flow multipliers drive temps as low as t*0.1); a floor
    # raises the loop-escape probability whatever the underlying
    # trigger. Requests below the floor are raised to it. None =>
    # disabled. The session_temp_floor still applies on top for deep
    # turns (sequential max).
    temperature_floor: Optional[float] = None

    # The token record (inference/token_record.py): beside each reply, a
    # sidecar file under logging.directory with the exact token ids of the turn
    # and, for every token written, the 20 most likely tokens the model gave
    # there, their log-probabilities and the normaliser. ON unless a config
    # says false (the operator, 2026-12-25: "I would make sure it has a flag to
    # flip off, but default on like the other history tracking measures.").
    # Config._validate_the_token_record: where none can be kept, false is
    # stated.
    token_record: bool = True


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
    """One named static-head persona ("SOUL").

    A persona is a *static head*, not a config: family/stops/temperature stay
    global per-process; what differs is the persona text compiled into the
    static token stream. The batched engine pins every persona's head and any
    seat serves any persona — e.g. the agent SOUL and a simulated-user SOUL
    (tau-bench dual-LLM).
    """

    persona_file: Path  # the SOUL.md-equivalent source text
    tokens_bin: Path  # compiled static tokens for THIS persona (one bin each)


class AppConfig(_StrictSection):
    """Configuration for FastAPI application."""

    host: str = "0.0.0.0"
    port: int = 8008
    log_level: str = "info"
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    openai_shim: bool = False
    # Seconds: how long a request waits for a free seat before the busy error,
    # and how long the background launcher waits for the server to be ready.
    backend_timeout: int = 120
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
    # Most GraphQL tokens (the lexer's: names, punctuation, each string whole)
    # a document sent to the public face may hold. A longer one is refused
    # before it is validated: validation's cost grows with the square of a
    # document's fields, and 16,000 repeated fields held it for ~160 s
    # (2026-12-20). The site's documents are about 20 tokens. A prompt is one
    # token however long; public_prompt_chars bounds it.
    public_query_tokens: int = 200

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
        if self.public_query_tokens < 1:
            raise ValueError("app.public_query_tokens must be at least 1.")
        return self


class GraphQLSecurityConfig(_StrictSection):
    """Configuration for GraphQL security limits. The document's size has
    no limit here: the public face's is app.public_query_tokens."""

    max_query_depth: int = 10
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
    # latency-bounded workload, or a single-stream server.
    max_concurrent_requests: Optional[int] = None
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
    count_shared_head_once: bool = False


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

    enabled: bool = True
    directory: Path = Path("./logs")


# Uncapped default for batched mode: the highest width MEASURED to allocate
# and decode clean (2026-07-26 ladder, 1->128, zero errors). NOT
# LLAMA_MAX_SEQ-minus-bands — an untested width is not a default.
DEFAULT_BATCHED_SEATS = 128


def resolve_working_seats(resources) -> int:
    """Effective concurrent-request width from a resources object.

    Takes the resources section, not the whole Config.
    """
    n = resources.max_concurrent_requests
    if n is not None:
        return n
    return DEFAULT_BATCHED_SEATS


# ── Removed configuration, refused by name until every machine runs this ──
# The owner's decision ("fork drop as recommended", 2026-12-11) took out two
# things, nothing ported: pool decode mode with everything only it had, and
# the llama-cpp-python fork binding (LLMVP runs on ouro_llama only). Until
# then a config that still states a removed key, or a removed cache strategy,
# is REFUSED with one line naming it, the day it went and its equivalent,
# rather than silently dropped or left to the generic extra-field error. A key
# that was left with one legal value (decode_mode, session_full_replay,
# llama_backend, vision_path) is a removed key: stating even that value is
# refused, with "remove the line". One mechanism: the tables below,
# removed_refusals() and Config._refuse_removed.
# They go, as one block, once the 3060 box and the Mac run this code (the
# owner's criterion). The private vision path's keys (2026-12-21) joined the
# same mechanism and go by the same criterion.
#: removal -> (what went, the day, whose equivalent the tables name)
REMOVALS: Dict[str, tuple] = {
    "pool": ("pool mode", "2026-12-11", "batched"),
    "fork": ("the llama-cpp-python fork", "2026-12-11", "ouro_llama"),
    "vision": ("the private vision path", "2026-12-21", "batched vision"),
}
# (section, key) -> the equivalent, or None where there is none; "personas.*"
# is any entry of the personas map.
_DFLASH = "model.speculative_type: dflash (the batched engine's drafter)"
# The prior-turn reasoning strip's successor (2026-12-14): a session follows
# its family's template, stated once in the format spec (drops_prior_reasoning).
_HISTORY = (
    "the family's thinking.history (formats/<family>.yaml): its chat template "
    "decides, and no config key overrides it"
)
REMOVED_POOL_KEYS: Dict[tuple, Optional[str]] = {
    ("model", "speculative"): _DFLASH,
    ("model", "speculative_ngram_size"): _DFLASH,
    ("model", "speculative_num_pred"): "model.speculative_n_max (with " + _DFLASH + ")",
    ("model", "resident_session_flow_fork"): None,
    ("model", "resident_strip_reasoning"): _HISTORY,
    ("model", "strip_prior_reasoning"): _HISTORY,
    ("model", "drop_answerless_turns"): None,
    ("model", "session_full_replay"): None,
    ("resources", "decode_mode"): None,
    ("resources", "jit_concurrency_limit"): "resources.max_concurrent_requests",
    ("resources", "slot_personas"): "the personas map (any seat serves any persona)",
    ("resources", "scale_wait_timeout"): None,
    ("resources", "instance_idle_ttl"): None,
    ("resources", "scale_down_cooldown"): None,
    ("personas.*", "n_ctx"): "model.n_ctx (a persona is a head in the one context)",
}
REMOVED_FORK_KEYS: Dict[tuple, Optional[str]] = {
    ("model", "vision_handler"): (
        "model.family (the vision path renders the family's own prompt)"
    ),
    ("model", "ctx_checkpoints"): None,
    ("model", "llama_backend"): None,
    # The fork's mtmd chat handler was the one other value; "auto" and
    # "private" both named the private path, which was the only one past
    # batched vision until it went too (2026-12-21).
    ("model", "vision_path"): None,
    # The fork's ReasoningBudgetSampler; ouro_llama's sampling refuses a budget.
    ("generation", "reasoning_budget"): None,
    ("generation", "reasoning_start"): None,
    ("generation", "reasoning_end"): None,
}
# The private vision path (operator, 2026-12-21: "A vision adapter should be
# able to be priced once at the max native resolution that adaptor parses.
# Once it converts an image into tokens the tokens should be stored in the
# models KV cache"): its single-sequence contexts went with their window and
# their count, and so did the private member of the first-request figure. A
# section with a dot names a map inside a section. vision_batched went the same
# day: with the private path gone its one useful value was true, which the
# projector (mmproj_path) already says.
REMOVED_VISION_KEYS: Dict[tuple, Optional[str]] = {
    ("model", "vision_n_ctx"): (
        "model.n_ctx (an image's cells live in the text pool: n_ctx >= streams "
        "x (the largest image's cells + prompt + answer))"
    ),
    ("model", "vision_pool_size"): (
        "model.vision_batched_max_streams (each stream on a seat: "
        "resources.max_concurrent_requests)"
    ),
    ("model.vision_first_request_bytes", "private"): (
        "model.vision_first_request_bytes.batched"
    ),
    # Left with one useful value once the private path went: true. The
    # projector says it (operator, 2026-12-21).
    ("model", "vision_batched"): (
        "model.mmproj_path (a model with a projector serves images on the "
        "batched path; one without serves none)"
    ),
}
#: The pool cache strategies: name -> its batched equivalent.
REMOVED_CACHE_STRATEGIES: Dict[str, str] = {
    "replay": "hybrid_batched (full replay; windowed_batched on windowed caches)",
    "resident": "batched",
}


def removed_key_message(
    where: str, equivalent: Optional[str], removal: str = "pool"
) -> str:
    """The one line a removed key is refused with."""
    what, day, successor = REMOVALS[removal]
    tail = (
        f"the {successor} equivalent is {equivalent}"
        if equivalent
        else f"there is no {successor} equivalent: remove the line"
    )
    return f"{where} went with {what} on {day}; {tail}"


def _removed_block(data: dict, section: str) -> Any:
    """The raw value at ``section``, a dotted path of keys ("model",
    "model.vision_first_request_bytes"); None where any step is absent or
    not a map."""
    block: Any = data
    for part in section.split("."):
        if not isinstance(block, dict):
            return None
        block = block.get(part)
    return block


def removed_refusals(data: Any) -> List[str]:
    """Every refusal a raw config dict earns for what was removed (pool mode,
    the fork, the private vision path): a pool cache strategy and each removed
    key it states, one line each (empty when none)."""
    if not isinstance(data, dict):
        return []
    lines: List[str] = []
    strategy = data.get("cache_strategy")
    if isinstance(strategy, str) and strategy in REMOVED_CACHE_STRATEGIES:
        lines.append(
            removed_key_message(
                f"cache_strategy {strategy!r}",
                f"cache_strategy {REMOVED_CACHE_STRATEGIES[strategy]}",
            )
        )
    tables = (
        ("pool", REMOVED_POOL_KEYS),
        ("fork", REMOVED_FORK_KEYS),
        ("vision", REMOVED_VISION_KEYS),
    )
    for removal, table in tables:
        for (section, key), equivalent in table.items():
            if section == "personas.*":
                personas = data.get("personas")
                for name, entry in (personas or {}).items():
                    if isinstance(entry, dict) and key in entry:
                        lines.append(
                            removed_key_message(
                                f"personas.{name}.{key}", equivalent, removal
                            )
                        )
                continue
            block = _removed_block(data, section)
            if isinstance(block, dict) and key in block:
                lines.append(
                    removed_key_message(f"{section}.{key}", equivalent, removal)
                )
    return lines


#: The memory profiles the batched engine can run a model's one context in
#: (Config.cache_strategy).
CacheStrategy = Literal["batched", "hybrid_batched", "windowed_batched"]


class Config(_StrictSection):
    """Root configuration object containing all settings."""

    # The cache strategy: the memory profile the batched engine runs this
    # model's ONE context in (dev/caching/FEATURE_MATRIX.md). Required: no
    # profile is implied. The context is always unified (one cell pool the
    # sequences share, inference/load_options.py), so a band or a fork costs
    # ids, not window.
    #   batched           the full profile, for attention models. The static
    #                     head lives on its own sequence and is forked
    #                     (memory_seq_cp) onto each seat; a session appends to
    #                     its seat instead of re-prefilling (the resident cache:
    #                     KV stays live in the context, never serialized);
    #                     windowing, head splices and the flow, snapshot and
    #                     reasoning bands. Needs model.swa_full: true (refused at
    #                     load otherwise; free on a model without sliding-window
    #                     layers) and a model whose memory_can_shift() is true,
    #                     or an M-RoPE attention cache (the boot is refused
    #                     otherwise, naming the strategies that can serve it).
    #   hybrid_batched    the RESTRICTED profile, for a hybrid / recurrent model
    #                     (qwen3-next DeltaNet, the qwen3.5/3.8 GDN line;
    #                     dev/caching/HYBRID.md §4): seats fork / append / clear
    #                     whole sequences only, N streams a step. Probed on CPU,
    #                     CUDA and Metal (dev/hybrid_seq_ops_probe.py [removed 2026-12-13, last in 758bf24f]): those ops
    #                     hold, while a partial seq_cp and a front seq_rm are
    #                     ACCEPTED and corrupt the recurrent state silently, and
    #                     seq_add aborts the process on GDN. So the engine refuses
    #                     windowing, head splices and partial flow pins; sessions
    #                     run FULL REPLAY (no resident cache); no snapshot or
    #                     flow band is allocated (each reserved sequence costs a
    #                     whole recurrent state, 50-80 MB on the GDN qwens), and
    #                     a reasoning band only with model.reasoning_head_swap
    #                     (2026-12-15, a model whose level lives in its head).
    #   windowed_batched  the same restricted profile for a sliding-window model
    #                     on WINDOWED caches (swa_full: false, operator
    #                     2026-12-01): its whole-sequence ops are exact on a
    #                     window, the pressure rewind checks the window, and the
    #                     seq map adds reserve ids for the pinned heads'
    #                     out-of-window cells.
    # A DFlash drafter (model.speculative_type) works in the restricted profile.
    # Rejected draft rows are cut with a tail seq_rm: recurrent state accepts it
    # only for the last decode's rows inside a ring of state snapshots a
    # sequence (llama.cpp n_rs_seq, the qwen35 architectures), so the context is
    # asked for speculative_n_max + 1 and the engine drafts only when it was
    # granted (dev/rs_rollback_probe.py [removed 2026-12-13, last in 758bf24f]; 157 MB a seat at ring 4 on
    # Qwen3.8-27B). A windowed model without recurrent state needs no ring: each
    # cut is checked against the window the cache still holds (seq_pos_min <=
    # pos - window + 1; dev/llama_bindings/window_draft_cut_probe.py).
    # This names the profile asked for; health reports the effective session
    # strategy (sessionStrategy / sessionCanShift).
    cache_strategy: CacheStrategy
    # The server sections default to the settings every machine shares; a
    # config states only where it differs.
    app: AppConfig = Field(default_factory=AppConfig)
    graphql: GraphQLSecurityConfig = Field(default_factory=GraphQLSecurityConfig)
    model: ModelConfig
    prompt: PromptConfig
    generation: GenerationConfig
    knowledge: KnowledgeConfig
    resources: ResourcesConfig
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    # The file it was loaded from, by its stem, which is the name every door
    # takes (load_config and load_named_config set it); model.name is shared
    # between variants. "" for a config built from a mapping.
    _file_stem: str = PrivateAttr(default="")

    @property
    def file_stem(self) -> str:
        return self._file_stem

    # Named alternate static-head personas (see PersonaConfig): the batched
    # engine pins each one's head. "default" is implicit —
    # prompt.persona_file / knowledge.tokens_bin — and may be omitted from (or
    # overridden in) this map. Absent map => the default persona only.
    personas: Dict[str, PersonaConfig] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _drop_documentation_keys(cls, data):
        # Unknown keys are refused (_StrictSection), but the top-level
        # DOCUMENTATION keys (DOC_ONLY_KEYS: tier, notes, results, ...) are
        # not configuration. Dropped here, for the loader (_build_config) and
        # for the tools that validate a resolved raw dict directly
        # (onboarding/parity.py, slot_sweep.py, the dev probes: `Config(**raw)`).
        return _drop_doc_only_keys(data)

    @model_validator(mode="before")
    @classmethod
    def _refuse_removed(cls, data):
        # Pool decode mode and the llama-cpp-python fork were removed on
        # 2026-12-11, the private vision path on 2026-12-21: their keys and
        # the pool cache strategies are refused by name (REMOVED_POOL_KEYS,
        # REMOVED_FORK_KEYS, REMOVED_VISION_KEYS, REMOVED_CACHE_STRATEGIES),
        # one line each.
        lines = removed_refusals(data)
        if lines:
            raise ValueError("\n".join(lines))
        return data

    @property
    def restricted_profile(self) -> bool:
        """Whether cache_strategy names the restricted memory profile
        (hybrid_batched, windowed_batched: whole-sequence ops, sessions
        full-replay, no band but the persona heads) rather than the full one
        (batched)."""
        return self.cache_strategy != "batched"

    @model_validator(mode="after")
    def _output_default_is_the_window(self) -> "Config":
        """An unstated generation.max_tokens_default is the window
        (trained_window), derived here once the chain is merged and the host's
        n_ctx applied, so every reader of a generation block (resolve_max_tokens,
        the vision path, a secondary's own block) reads a number. A copy, so a
        generation block shared between configs never carries one model's
        window into another's."""
        if self.generation.max_tokens_default is None:
            self.generation = self.generation.model_copy(
                update={"max_tokens_default": trained_window(self.model)}
            )
        return self

    @model_validator(mode="after")
    def _validate_head_images(self) -> "Config":
        """knowledge.images evaluates images into the pinned head: it needs a
        projector (the batched engine's pin evaluates them)."""
        if not self.knowledge.images:
            return self
        if not self.model.mmproj_path:
            raise ValueError(
                "knowledge.images: true needs model.mmproj_path (the projector "
                "that reads the images)"
            )
        return self

    @model_validator(mode="after")
    def _validate_the_token_record(self) -> "Config":
        """generation.token_record is on by default, and a config on which
        nothing could be recorded says false, so that it is not silently
        without (2026-12-25). That is images in the pinned head: their rows
        have no token id, and they stand ahead of every prompt. Not refused: a
        projector (a text request is recorded whole, and an image's file says
        it is not), the tool path (each round is a generation with a record of
        its own), a drafter and a grammar (each token is sampled from a row of
        the model's own logits, and recorded there).

        And a config that keeps no interaction log opted out of keeping
        prompts, which a record does: it states which it wants (the operator,
        2026-12-25)."""
        if self.generation.token_record and self.knowledge.images:
            raise ValueError(
                "knowledge.images puts images in the pinned head, whose rows have "
                "no token id, so no request of this config can be recorded: state "
                "generation.token_record: false"
            )
        if (
            not self.logging.enabled
            and "token_record" not in self.generation.model_fields_set
        ):
            raise ValueError(
                "logging.enabled: false keeps no prompt in the interaction log, and "
                "a token record holds the prompt too: state generation.token_record "
                "(false to keep none either, true to keep them)"
            )
        return self

    @model_validator(mode="after")
    def _validate_batched_preconditions(self) -> "Config":
        """Batched decode preconditions, and the model fields that depend on
        one another (fail at load, not mid-run).

        The full profile (cache_strategy batched) keeps every stream's KV
        resident in ONE context and forks persona heads via memory_seq_cp:
        sound on SWA models only with full-size SWA caches (swa_full). The
        restricted profile needs neither (its sessions full-replay, and
        swa_full means nothing to recurrent state or a windowed cache). A
        model the strategy cannot serve is refused at backend init (the
        architecture is unknowable from config).
        """
        if not self.restricted_profile and not self.model.swa_full:
            raise ValueError(
                "cache_strategy batched requires model.swa_full: true (the "
                "resident seq machinery forks pinned heads; free on a model "
                "without sliding-window layers). A sliding-window model on "
                "windowed caches names cache_strategy windowed_batched "
                "(dev/caching/FEATURE_MATRIX.md §1)"
            )
        if self.model.n_ubatch > self.model.n_batch:
            raise ValueError(
                f"model.n_ubatch ({self.model.n_ubatch}) must be between 1 and model.n_batch "
                f"({self.model.n_batch})"
            )
        if (
            self.model.vision_image_max_tokens is not None
            and self.model.vision_image_max_tokens < 1
        ):
            raise ValueError("model.vision_image_max_tokens must be >= 1")
        self._validate_the_tiers()
        if self.model.moe_stream_lean is not None and not (
            self.model.moe_stream and self.model.moe_stream_lean >= 0
        ):
            raise ValueError("model.moe_stream_lean needs moe_stream and a value >= 0")
        most = self.model.moe_stream_lean_max
        if most is not None:
            if not self.model.moe_stream:
                raise ValueError(
                    "model.moe_stream_lean_max needs moe_stream: only a streamed "
                    "model has a routing lean"
                )
            if (self.model.moe_stream_lean or 0) > most:
                raise ValueError(
                    f"model.moe_stream_lean {lean_word(self.model.moe_stream_lean)} is "
                    f"above model.moe_stream_lean_max {lean_word(most)}"
                )
        if self.model.speculative_type is not None:
            if self.model.speculative_type != "dflash":
                raise ValueError(
                    f"model.speculative_type {self.model.speculative_type!r} is not "
                    "supported (only 'dflash')"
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
        # An INERT flow cache. The flow cache pins onto the flow band, which
        # the restricted profile does not allocate: every request serves from
        # the static base and counts a flow fallback. The flag reads as a
        # feature and buys nothing. Warned, not raised.
        if self.model.flow_kv_cache and self.restricted_profile:
            logging.getLogger(__name__).warning(
                "model.flow_kv_cache is ON but cache_strategy %s allocates no "
                "flow band — every request will serve from the static base and "
                "count a fallback. Turn flow_kv_cache off (the full profile, "
                "cache_strategy batched, is the one that pins flows).",
                self.cache_strategy,
            )
        return self

    def _validate_the_tiers(self) -> None:
        """Where a streamed model's experts live (inference/moe_tiers.py). What takes
        the GGUF's header is refused at the boot."""
        m = self.model
        host, prompt, slots = (
            m.moe_stream_host_gib,
            m.moe_stream_prompt_slots,
            m.moe_stream_slots,
        )
        for switch, field in MOE_TIER_SWITCHES.items():
            if switch in m.ouro_env:
                raise ValueError(
                    f"model.ouro_env states {switch}, which LLMVP sets from "
                    f"model.{field}: state the field"
                )
        for field, value in (
            ("moe_stream_host_gib", host),
            ("moe_stream_prompt_slots", prompt),
            ("moe_stream_prompt_sum", m.moe_stream_prompt_sum),
            ("moe_stream_prompt_cards", m.moe_stream_prompt_cards),
        ):
            if value is not None and not m.moe_stream:
                raise ValueError(
                    f"model.{field} needs model.moe_stream: true: it places a "
                    "streamed model's experts"
                )
        least = 1 if host is None else 0
        if slots is not None and slots < least:
            raise ValueError(f"model.moe_stream_slots must be >= {least}")
        if prompt is not None and prompt < 1:
            raise ValueError("model.moe_stream_prompt_slots must be >= 1")
        for field, value in (
            ("moe_stream_prompt_sum", m.moe_stream_prompt_sum),
            ("moe_stream_prompt_cards", m.moe_stream_prompt_cards),
        ):
            if value is not None and prompt is None:
                raise ValueError(
                    f"model.{field} needs model.moe_stream_prompt_slots: it says how "
                    "a prompt is swept through them"
                )
        if m.moe_stream_prompt_cards == 2:
            if m.split_mode != "layer":
                raise ValueError(
                    "model.moe_stream_prompt_cards: 2 needs model.split_mode: layer, "
                    f"not {m.split_mode}: a tensor split sweeps on every card already"
                )
            if CUDA_P2P in m.ouro_env:
                raise ValueError(
                    f"model.ouro_env states {CUDA_P2P}, which LLMVP sets from "
                    "model.moe_stream_prompt_cards: 2"
                )
        if host is None:
            return
        if not host > 0:
            raise ValueError("model.moe_stream_host_gib must be above 0")
        for field, value, why in (
            ("moe_stream_slots", slots, "the slots on the cards, 0 for none"),
            (
                "moe_stream_prompt_slots",
                prompt,
                "the card slots a prompt is swept through: the CPU would read it "
                "at about 2 tokens a second",
            ),
        ):
            if value is None:
                raise ValueError(
                    f"model.moe_stream_host_gib needs model.{field}: {why}"
                )
        if m.ouro_env.get(SKIP_WAVES) != "1":
            raise ValueError(
                f'model.moe_stream_host_gib needs {SKIP_WAVES}: "1" in '
                "model.ouro_env: without it every wave of a batch computes the "
                "pairs of all the others"
            )

    @model_validator(mode="after")
    def _validate_the_split(self) -> "Config":
        """``model.moe_stream_split``, the switch of a split streamed model
        (THE SPLIT, above SplitMode): unset, none of its fields may be stated
        (each would read as live and do nothing); set, the fields it needs are
        required and each is checked here, at load, so a split that cannot run
        is refused before any machine is asked. What spans files (the base it
        extends, the placement file, whether an address is private) is the
        catalog's (core/catalog_rules.py R5); what only a boot can know (the
        bundle's capability, the members' answers) the backend's."""
        m = self.model
        stated = [f"model.{f}" for f in SPLIT_FIELDS if getattr(m, f) is not None]
        if m.moe_stream_split is None:
            if stated:
                one = len(stated) == 1
                raise ValueError(
                    f"{', '.join(stated)} {'needs' if one else 'need'} "
                    "model.moe_stream_split, the switch: unset, the model runs on "
                    "this machine alone and no moe_stream_split_* field is read. "
                    f"Set the switch, or remove {'it' if one else 'them'}"
                )
            return self
        switch = f"model.moe_stream_split {m.moe_stream_split!r}"
        if m.moe_stream_split not in SPLIT_MODES_BUILT:
            raise ValueError(
                f"{switch} is not built yet (a member serving its experts' bytes "
                "needs the loader's remote chunk source): "
                f"{', '.join(SPLIT_MODES_BUILT)} is what a split runs"
            )
        if not m.moe_stream:
            raise ValueError(
                f"{switch} needs model.moe_stream: true: a split serves a "
                "streamed model's routed experts from a second machine"
            )
        missing = [f"model.{f}" for f in SPLIT_REQUIRED if getattr(m, f) is None]
        if missing:
            raise ValueError(
                f"{switch} needs {', '.join(missing)}: required once the switch "
                "is set"
            )
        if m.moe_stream_split_follow and m.moe_stream_split != SPLIT_FOLLOW_MODE:
            raise ValueError(
                "model.moe_stream_split_follow: true needs "
                f"model.moe_stream_split: {SPLIT_FOLLOW_MODE}, not "
                f"{m.moe_stream_split!r}: it moves the set of experts the member "
                "evaluates"
            )
        if not m.ouro_bundle:
            raise ValueError(
                f"{switch} needs model.ouro_bundle: the bundle with the split "
                "(capability moe_split) named, not left to the machine's default"
            )
        streams = self.resources.max_concurrent_requests
        if streams != 1:
            unset = " (unset: 128 seats)" if streams is None else ""
            raise ValueError(
                f"{switch} needs resources.max_concurrent_requests: 1, not "
                f"{streams!r}{unset}: a split serves one stream (more through a "
                "member is not built)"
            )
        try:
            split_endpoint(getattr(m, SPLIT_LISTEN))
        except ValueError as exc:
            raise ValueError(f"model.{SPLIT_LISTEN}: {exc}") from None
        members = m.moe_stream_split_members
        if not members:
            raise ValueError(
                "model.moe_stream_split_members is empty: name each member machine"
            )
        seen: Dict[Any, str] = {}
        for i, text in enumerate(members):
            try:
                address = split_member_address(text)
            except ValueError as exc:
                raise ValueError(
                    f"model.moe_stream_split_members[{i}]: {exc}"
                ) from None
            if address in seen:
                raise ValueError(
                    f"model.moe_stream_split_members names {address} twice "
                    f"({seen[address]!r}, {text!r}): an entry is one member "
                    "machine, and a member finds its entry by its address"
                )
            seen[address] = text
        if len(members) > SPLIT_MEMBERS_BUILT:
            raise ValueError(
                f"model.moe_stream_split_members names {len(members)} members: "
                f"more than {SPLIT_MEMBERS_BUILT} is not built yet"
            )
        models = m.moe_stream_split_member_models
        if len(models) != len(members):
            raise ValueError(
                f"model.moe_stream_split_member_models has {len(models)} "
                f"entries for {len(members)} member(s): one a member, in the "
                "members' order"
            )
        for i, path in enumerate(models):
            if not Path(path).is_absolute():
                raise ValueError(
                    f"model.moe_stream_split_member_models[{i}] {str(path)!r} is "
                    "not an absolute path: it is read on that member, not here"
                )
        deadline = m.moe_stream_split_deadline_ms
        if deadline is not None and deadline < SPLIT_DEADLINE_MS_FLOOR:
            raise ValueError(
                f"model.moe_stream_split_deadline_ms {deadline} is below "
                f"{SPLIT_DEADLINE_MS_FLOOR}: past it a member is LOST (no "
                "fallback), so it bounds liveness, not speed"
            )
        return self

    @model_validator(mode="after")
    def _refuse_a_padding_nothing_uses(self) -> "Config":
        """``model.reasoning_head_padding`` needs the swap it is for, a family
        with a filler, and a model that has more than one head."""
        if not self.model.reasoning_head_padding:
            return self
        from formats.effort import head_carries_level
        from formats.registry import load_schema

        field = "model.reasoning_head_padding"
        if not self.model.reasoning_head_swap:
            raise ValueError(
                f"{field} needs model.reasoning_head_swap: true: it makes heads "
                "one length for that swap, and nothing else uses it"
            )
        schema = load_schema(self.model.family)
        if not schema.system_block.head_filler:
            raise ValueError(
                f"{field}: family {self.model.family!r} declares no filler "
                "(formats/<family>.yaml system_block.head_filler)"
            )
        if not head_carries_level(schema, self.model):
            raise ValueError(
                f"{field}: every effort renders one head here "
                f"(thinking: {self.model.thinking!r}), so there is nothing to pad"
            )
        return self

    @model_validator(mode="after")
    def _refuse_a_head_swap_with_nothing_to_swap(self) -> "Config":
        """``model.reasoning_head_swap`` on the restricted profile only where
        the model's thinking level lives in its cached head
        (formats.effort.head_carries_level). Since 2026-12-15 the restricted
        profile honours the key (the stale-body splice,
        inference/batched_engine.py HEAD SWAP ON THE RESTRICTED PROFILE), and
        there every pinned level costs a recurrent state a sequence: on a
        family whose level lives in each turn's generation prompt (the GDN
        qwens, dev/caching/HYBRID.md §6) the band would cost that and swap
        nothing, so the load refuses it. (The full profile keeps its old
        reading: the key does nothing where there is nothing to swap.)"""
        if not (self.restricted_profile and self.model.reasoning_head_swap):
            return self
        from formats.effort import head_carries_level
        from formats.registry import load_schema

        try:
            schema = load_schema(self.model.family)
        except FileNotFoundError:
            raise ValueError(
                f"model.reasoning_head_swap: family {self.model.family!r} has no "
                "format yaml, so where its thinking level lives cannot be read"
            )
        if head_carries_level(schema, self.model):
            return self
        why = (
            "has no slot in the system head for an effort line"
            if not schema.effort_slot
            else "renders the same head at every effort point here (thinking: "
            f"{self.model.thinking!r}, the points' lines)"
        )
        raise ValueError(
            f"model.reasoning_head_swap is true on cache_strategy "
            f"{self.cache_strategy}, but this model's thinking level does not live "
            f"in its system head: family {self.model.family!r} {why}. The level is "
            "each turn's generation prompt, which already follows every request; a "
            "swap would pin a band of heads (a recurrent state each) and swap "
            "nothing. Remove the key"
        )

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

    @property
    def working_seats(self) -> int:
        """Effective concurrent-request width, resolving the optional cap."""
        return resolve_working_seats(self.resources)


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


def keep_nothing(raw: dict) -> dict:
    """A raw config made a measurement's (the onboarding gates and sweeps): no
    interaction log and no token record, whatever it states."""
    raw["logging"] = {"enabled": False}
    raw.setdefault("generation", {})["token_record"] = False
    return raw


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
# a loosened model.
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
# gitignored, and nothing stands in for it: until 2026-12-29 a tracked template
# named a model that was used where there was no pointer, so that a fresh clone
# would start without anyone reading an error. The operator overruled that the
# same day: "it assumes we ship a model which we do not. This should be a polite
# rejection instead of a loud fallback."


class NoActiveConfig(Exception):
    """This machine's pointer (POINTER_FILE) names no config, so a command that
    serves the machine's model cannot go on. ``reason`` finishes the sentence
    "llmvp/active_config.txt ..."; the message is the whole refusal, as the
    command prints it (``refused``)."""

    def __init__(self, reason: str) -> None:
        super().__init__(
            "LLMVP does not know which model this machine serves: "
            f"llmvp/active_config.txt {reason}.\n"
            "To choose one, write the name of a config under llmvp/configs/ "
            "into that file:\n"
            "  echo NAME > llmvp/active_config.txt"
        )


def refused(why: NoActiveConfig) -> int:
    """Say a refusal on stderr; the exit code of the command that was refused."""
    print(why, file=sys.stderr)
    return 2


def pointer_text() -> Optional[str]:
    """The pointer file as it stands, None where there is none: what a command
    that borrows the pointer keeps, to put back with ``set_pointer``."""
    return POINTER_FILE.read_text(encoding="utf-8") if POINTER_FILE.is_file() else None


def set_pointer(text: Optional[str]) -> None:
    """Make the pointer file read ``text``; None: there is no pointer file."""
    if text is None:
        POINTER_FILE.unlink(missing_ok=True)
    else:
        POINTER_FILE.write_text(text, encoding="utf-8")


def active_config_path() -> Path:
    """The config this machine's pointer names. NoActiveConfig when there is no
    pointer, it is empty, or no config answers to the name in it."""
    text = pointer_text()
    if text is None:
        raise NoActiveConfig("does not exist")
    name = text.strip()
    if not name:
        raise NoActiveConfig("is empty")
    path = resolve_config_path(name)
    if path is None:
        raise NoActiveConfig(
            f"names {name!r}, and no config under llmvp/configs/ answers to that name"
        )
    return path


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
    disabled, the rope/yarn fields mean "do not pass this to llama.cpp at all",
    ``kv_preflight_gb`` means the machine's own ceiling. If merging compared
    values, a child could never take a field BACK to its default once a base
    had set it, and which behaviour it got instead would differ per field.
    Keying on presence makes
    ``null`` mean exactly "reset this to its own default" for every field that
    takes null; a field that does not (a bool such as
    ``repetition_guard_enabled``) refuses a null, and a child states the value.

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
    """Human-readable: the chain, then every effective key with the file that set it. The answer to
    "what is this config".
    """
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
    values = _flat_values(_merge_chain(chain), Config)
    lines = [
        f"{path.stem}  ({path.relative_to(base_dir) if path.is_relative_to(base_dir) else path})"
    ]
    lines.append(
        "chain: "
        + " -> ".join(p.stem for p, _ in chain)
        + f"  ({len(chain)} file{'s' if len(chain) > 1 else ''})"
    )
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
    """The COMPILED config: the chain merged and this machine's model-path redirect applied -- what the
    loader hands to validation, as one standalone mapping
    (`extends:` gone, no comments). `full` returns the VALIDATED config instead, every default filled in
    and the documentation-only keys dropped."""
    path = resolve_config_path(name, root)
    if path is None:
        raise KeyError(f"unknown model config {name!r}")
    raw, _base, _ovr = _resolve_raw_config(
        path, logging.getLogger("llm-mvp"), root=root
    )
    raw = {k: v for k, v in raw.items() if k != "extends"}
    if full:
        return _build_config(raw).model_dump(mode="json")
    return raw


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
    cfg_path: Path, log, *, root: Optional[Path] = None
) -> tuple[dict, Optional[str], list[str]]:
    """Read a config file into the raw dict Config() validates: inheritance,
    then the model-path redirect.

    ONE LOADER FOR EVERY DOOR. Boot (load_config), hot-load of a secondary
    (resident_models.load) and swap (model_swap) all read configs; until
    2026-09-06 only boot ran this sequence, and the other two did
    `Config(**yaml.safe_load(fh))` — so `extends:` children could not be
    hot-loaded at all (extra="forbid" rejects the key) and LLMVP_MODELS_ROOT
    never applied to them. Live cost: `loadModel("paddle-ocr-vl")` on the
    second machine died at "cannot size weights at /home/lah-rb/models/…",
    the FIRST machine's path, with the redirect that exists for exactly this
    sitting unused one call away.

    n_ctx is the config's, on every door: a machine that runs a model at
    another n_ctx has a config of its own (`<model>-<host>.yaml`). The
    environment override LLMVP_N_CTX that set it per host went on
    2026-12-20 (operator: "a work around before it became to define a new
    config per machine").
    """
    raw_cfg, base_name, overridden = _load_raw_with_inheritance(cfg_path, root)
    _redirect_model_paths(raw_cfg, log)
    return raw_cfg, base_name, overridden


def _build_config(raw_cfg: dict, file_stem: str = "") -> Config:
    """Validate a resolved raw dict (Config drops the documentation-only keys
    itself), read from the file of that stem."""
    config = Config(**raw_cfg)
    config._file_stem = file_stem
    return config


def load_named_config(name: str, *, root: Optional[Path] = None) -> Config:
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
    raw_cfg, base_name, overridden = _resolve_raw_config(cfg_path, log, root=root)
    if base_name:
        log.info(
            "🧬 Config %s extends %s — overrides: %s",
            cfg_path.stem,
            base_name,
            ", ".join(overridden) or "(none)",
        )
    return _build_config(raw_cfg, cfg_path.stem)


def load_config(path: Optional[Path] = None) -> Config:
    """
    Load configuration from YAML file.

    Args:
        path: The config file. None: the one this machine's pointer names.

    Returns:
        Config: The loaded and validated configuration object

    Raises:
        NoActiveConfig: no path was given and the pointer names no config
    """
    log = logging.getLogger("llm-mvp")
    # Outside the try: a refusal is the command's whole message, not an error
    # to log here as well.
    cfg_path = path or active_config_path()
    try:
        cfg_path = cfg_path.expanduser().resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

        raw_cfg, base_name, overridden = _resolve_raw_config(cfg_path, log)

        # A config used to be self-contained and greppable. Inheritance trades
        # that for concision, so the resolved shape has to be VISIBLE at boot —
        # the same lesson the RoPE overrides taught: a setting you cannot see
        # is a setting you cannot debug.
        #
        # RECORDED, not just logged. The server loads its config before it
        # calls logging.basicConfig, so a log call here reaches a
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
        config = _build_config(raw_cfg, cfg_path.stem)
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
        NoActiveConfig: this machine's pointer names no config
        RuntimeError: If configuration loading fails
    """
    try:
        return load_config()
    except NoActiveConfig:
        raise
    except Exception as exc:
        logging.getLogger("llm-mvp").error(
            f"❌ Configuration initialization failed: {exc}"
        )
        raise RuntimeError(f"Configuration could not be loaded: {exc}")


# Importing this module loads no config. Until 2026-12-29 it called
# init_config() here, so every tool that imports it asked which model the
# machine serves, whether or not it needed one. The commands that serve that
# model call init_config() (api/main.py, preprocessing/cli.py,
# training/collect.py); every other one installs the config it was given.
