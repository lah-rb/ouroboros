"""The catalog rules: checks over every LIVE config, resolved, that one config's schema cannot see.

The schema (core/config.py) refuses a config that is wrong on its own: an unknown key, a removed one, two keys
that contradict each other. It cannot see a rule that spans files (a variant against its parent) or one the
new-model guide states for a kind of model (configs/reference.yaml's streamed-model steps). The operator
approved these rules on 2026-12-20 (R6 is the coordinating agent's, of 2026-12-25) as a test (tests/test_config_catalog_rules.py) and a flag
(`llmvp.py --check-configs`); both run `check_catalog` here.

Every config is read the way the server reads it: the loader's own chain and merge (`config_chain`,
`_merge_chain`) and its resolution and validation (`_resolve_raw_config`, `_build_config`), as
tests/test_config_strict.py loads the catalog. archive/ is exempt: its configs are not in service, and one
would be onboarded again if it were needed. A config that does not load stops the check, naming it.

Each finding names its rule and the record the rule comes from. A config a rule flags is fixed in the config
or taken to the operator: no rule here names a model it exempts.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import core.config as C
from core.model_registry import _EXCLUDED_NAMES

log = logging.getLogger("llm-mvp.catalog_rules")


class Rule(Enum):
    """The rules, by the ids the 2026-12-20 evaluation gave them (R3, the league, is not here: it is the tier
    reader's).
    """

    R1 = "R1"
    R2 = "R2"
    R4 = "R4"
    R5 = "R5"
    R6 = "R6"
    R7 = "R7"
    R8 = "R8"


#: The operator's ruling R1 enforces (2026-12-20), quoted in reference.yaml at generation.max_tokens_default.
WINDOW_RULING = (
    "Windowed default makes the most sense. If more agents running a smaller context is desired, that should "
    "be set and specified."
)

#: Each rule's title and the record it comes from, printed at the head of its group.
RULE_RECORDS = {
    Rule.R1: (
        "the output default is the window",
        "generation.max_tokens_default is the window, the trained context (model.model_max_context), unless "
        "a value below it states why in generation.below_window, in the same file (the operator, 2026-12-20: "
        f'"{WINDOW_RULING}"; reference.yaml, generation.max_tokens_default)',
    ),
    Rule.R2: (
        "stream settings survive a variant",
        "a variant that restates model.ouro_env keeps every knob its parent has; `extends` replaces the map "
        "whole, and the first lean configs silently lost all 19 knobs (056f8f2f; reference.yaml S5)",
    ),
    Rule.R4: (
        "the streamed-model checklist",
        "what every streamed (model.moe_stream) config states, from reference.yaml S3 and S5",
    ),
    Rule.R5: (
        "the split-model checklist",
        "what every split (model.moe_stream_split) config states, from reference.yaml at model.moe_stream_split",
    ),
    Rule.R6: (
        "an accepted attention error is each config's own",
        "a config that accepts an attention error (model.attention_error_accepted) states it in its own file: it is "
        "just above what was measured at that config's window (the coordinating agent's decision, 2026-12-25, not the "
        "operator's; reference.yaml C3)",
    ),
    Rule.R7: (
        "a head cache holds one head",
        "two configs on one knowledge.tokens_bin render the same head into it: the file is rebuilt by file times, not "
        "by what the head says, so the one that did not write it loads the other's without a word (glm-5.3-flash, "
        "2026-12-07; approved by the operator, 2026-12-31; reference.yaml, knowledge.tokens_bin)",
    ),
    Rule.R8: (
        "many sequences are counted and priced",
        "a config states resources.max_concurrent_requests (left out it is 128 seats), and one on the Mac that leaves "
        "llama.cpp's row gather on (model.kv_rows not false) fits that machine with the gather's buffer, a layer's K and "
        "V for the whole pool for every sequence, beside its weights and its KV (the coordinating agent's decision, "
        "2026-12-31, not the operator's, after gpt-oss-120b-a5-swarm-524k asked Metal for 160 GiB; reference.yaml, "
        "model.kv_rows)",
    ),
}


@dataclass(frozen=True)
class Finding:
    """One rule broken by one config.

    ``item`` is what the rule checked: R1's key (``model_max_context``, ``max_tokens_default``,
    ``below_window``), R2's map (``model.ouro_env``), or the key of R4's or R5's checklist item.
    ``keys`` are the settings at fault: the settings an R1 finding reads, the knobs an R2 variant drops, the
    settings an R4 or R5 item reads.
    ``message`` says what is wrong, naming the rule and its record."""

    rule: Rule
    config: str  # the config file, relative to the configs root
    item: str
    keys: tuple[str, ...]
    message: str

    def line(self) -> str:
        return f"{self.config}: {self.message}"


def live_configs(root: Optional[Path] = None) -> list[Path]:
    """Every config in service: what resolves by name (the root kind with its family folders, boss/,
    experiments/; core.config.SEARCH_DIRS), less the two annotated references the registry never lists.
    archive/ never resolves, so it is not here. The same set tests/test_config_strict.py loads, less
    archive/."""
    base = Path(root or C.CONFIGS_DIR)
    paths = [p for kind in C.SEARCH_DIRS for p in C.kind_configs(kind, base)]
    return sorted(p for p in paths if p.stem not in _EXCLUDED_NAMES)


# ── R1: the output default is the window ─────────────────────────────────────
#
# The window is the trained context (core/config.py trained_window), and an unstated max_tokens_default is it.
# So every live local config states model_max_context; a stated default at the window says nothing and one
# above it means nothing (the server clamps every budget to the per-stream window less the prompt); a value
# below it is "set and specified": generation.below_window says what it protects and what it costs, in the
# file that states the value, so a variant that restates the value restates why, and a variant that inherits
# both inherits them together. Experiments are held to it like any config (the operator, 2026-12-20: "Good
# practice going forward states a reason."). A stated null is the default: it states no value.


def _nearest_stating(
    chain: list[tuple[Path, dict]], section: str, key: str
) -> Optional[Path]:
    """The file nearest the config that states ``section.key`` (null included): the one the loader takes it
    from."""
    return next((p for p, raw in chain if _stated(raw, section, key)), None)


def _r1_window(
    cfg: C.Config, raw: dict, chain: list[tuple[Path, dict]], rel: str, base: Path
) -> list[Finding]:
    """One config against R1: its trained window stated, and its output default unstated or below the window
    with its allowance beside it."""
    title, _record = RULE_RECORDS[Rule.R1]
    out = []

    def finding(item: str, keys: tuple[str, ...], problem: str) -> None:
        out.append(
            Finding(
                Rule.R1,
                rel,
                item,
                keys,
                f"R1 ({title}, {item}): {problem}. reference.yaml, generation.max_tokens_default",
            )
        )

    if not _stated(raw, "model", "model_max_context"):
        finding(
            "model_max_context",
            ("model.model_max_context",),
            "states no model.model_max_context anywhere in its chain, so the window is n_ctx's: state the "
            "trained context, the GGUF header's <arch>.context_length (`llmvp.py --gguf-geometry <file>`)",
        )
    window = C.trained_window(cfg.model)
    # the validated values; a stated null is the default (the schema fills the window in)
    stated_null = (raw.get("generation") or {}).get("max_tokens_default") is None
    stated = None if stated_null else cfg.generation.max_tokens_default
    allowance = cfg.generation.below_window
    value_keys = ("generation.max_tokens_default", "model.model_max_context")
    if stated is not None and stated == window:
        finding(
            "max_tokens_default",
            value_keys,
            f"states max_tokens_default {stated}, the window: unstated, it is the window. Remove it",
        )
    elif stated is not None and stated > window:
        finding(
            "max_tokens_default",
            value_keys,
            f"states max_tokens_default {stated}, above the window {window}: the server clamps every budget "
            "to the per-stream window less the prompt. Remove it",
        )
    elif stated is not None and allowance is None:
        finding(
            "max_tokens_default",
            value_keys + ("generation.below_window",),
            f"states max_tokens_default {stated}, below the window {window}, with no generation.below_window "
            "saying what the limit protects and what it costs. State one, or remove the value",
        )
    elif stated is not None:
        at_value = _nearest_stating(chain, "generation", "max_tokens_default")
        at_allowance = _nearest_stating(chain, "generation", "below_window")
        if at_value != at_allowance:
            value_file, allowance_file = (
                p.relative_to(base).as_posix() for p in (at_value, at_allowance)
            )
            finding(
                "below_window",
                ("generation.max_tokens_default", "generation.below_window"),
                f"max_tokens_default {stated} is stated in {value_file} and its below_window in "
                f"{allowance_file}: the reason sits beside its value",
            )
    if allowance is not None and (stated is None or stated >= window):
        finding(
            "below_window",
            ("generation.below_window", "generation.max_tokens_default"),
            "states generation.below_window with no max_tokens_default below the window to allow. Remove it",
        )
    return out


# ── R2: stream settings survive a variant ────────────────────────────────────
#
# SCOPE: model.ouro_env only. `extends` replaces every value that is not a section whole (core/config.py
# _merge_over: "SECTIONS MERGE; VALUES REPLACE — including dict-valued fields"), and the other replaced maps
# are ones a variant drops keys from BY DESIGN: generation.logit_bias (laguna-s-2.1-apex-think lifts the
# `</think>` ban its parent sets, the case _merge_over's docstring names), personas ("declare the set you
# want", section_fields), the per-machine vision_first_request_bytes, and the documentation keys tier and
# probe_verified_cache (a variant's own runs and measurements). ouro_env is the loader's environment: a
# variant varies one knob, or its lean (model.moe_stream_lean is its own field so a lean need not restate the
# map), and never means to drop the knobs it does not repeat. model.kv_overrides is the same kind of map but
# has no record and no variant restates it; widening the rule to it is the operator's call.


def _r2_ouro_env(chain: list[tuple[Path, dict]], rel: str) -> list[Finding]:
    """A variant whose own file states model.ouro_env keeps every knob of its parent's resolved ouro_env."""
    own_model = chain[0][1].get("model")
    if len(chain) < 2 or not isinstance(own_model, dict):
        return []
    if "ouro_env" not in own_model:
        return []  # not restated: inherited whole
    parent = C._merge_chain(chain[1:])  # the parent as the loader resolves it
    parent_env = (parent.get("model") or {}).get("ouro_env") or {}
    # a mapping: the schema refuses anything else before the rules run
    child_env = own_model["ouro_env"]
    lost = tuple(sorted(set(parent_env) - set(child_env)))
    if not lost:
        return []
    title, record = RULE_RECORDS[Rule.R2]
    return [
        Finding(
            rule=Rule.R2,
            config=rel,
            item="model.ouro_env",
            keys=lost,
            message=(
                f"R2 ({title}): restates model.ouro_env without {len(lost)} knob(s) its parent "
                f"{chain[1][0].stem} resolves: {', '.join(lost)}. Restate them or drop the map. "
                f"Record: {record}"
            ),
        )
    ]


# ── R4: the streamed-model checklist ─────────────────────────────────────────
#
# The items of reference.yaml's S3/S5 that are facts about a resolved config. Each quotes its line
# (tests/test_config_catalog_rules.py holds every quote to reference.yaml, so a changed checklist fails the
# test until its rule moves with it). Items with a documented exception are judgment and are left out:
# moe_stream_direct (the Mac has no O_DIRECT), split_mode / tensor_split (layer split where tensor split is
# refused or holds less context; the Mac's one GPU), "the loader's 19 knobs, copied" (no pack for K-quant
# experts, no CUDA knobs on the Mac, per-model read-ahead), the choice of cache_strategy (the architecture's),
# and anything that needs the GGUF's headers or a boot; but one: SWEEP_ITEM reads the headers where the model is on
# this machine, since what it catches loads and is only slow (the operator, 2026-12-28).

STREAMED_IO_THREADS = 8
STREAMED_BATCH = 512
STREAMED_BACKEND_TIMEOUT_FLOOR = 1800


@dataclass(frozen=True)
class ChecklistItem:
    key: str
    quote: str  # the checklist's own words (reference.yaml, comment markers and line breaks removed)
    step: str
    reads: tuple[str, ...]
    # one config's check: what is wrong, or None. None for the item checked across configs (_r4_packs).
    check: Optional[Callable[[C.Config, dict], Optional[str]]] = None


def _stated(raw: dict, section: str, key: str) -> bool:
    block = raw.get(section)
    return isinstance(block, dict) and key in block


def _bundle(cfg: C.Config, raw: dict) -> Optional[str]:
    # the name is not checked: S3 and M2 say which bundle serves what (moe-stream-split on the rig, moe-stream-ds41
    # on the Mac), and a model may need a tree of its own
    if not cfg.model.ouro_bundle:
        return "model.ouro_bundle is not set (a streamed model needs its streaming bundle named)"
    return None


def _slots(cfg: C.Config, raw: dict) -> Optional[str]:
    if cfg.model.moe_stream_slots is None:
        return "model.moe_stream_slots is not set (the loader's default, not S1's arithmetic)"
    return None


def _io_threads(cfg: C.Config, raw: dict) -> Optional[str]:
    if cfg.model.moe_stream_io_threads != STREAMED_IO_THREADS:
        return f"model.moe_stream_io_threads is {cfg.model.moe_stream_io_threads!r}"
    return None


def _flash_attn(cfg: C.Config, raw: dict) -> Optional[str]:
    if cfg.model.flash_attn_type != "on":
        return f"model.flash_attn_type is {cfg.model.flash_attn_type!r}"
    return None


def _batch(cfg: C.Config, raw: dict) -> Optional[str]:
    m = cfg.model
    if m.moe_stream_prompt_slots is not None:
        # through prompt slots a micro-batch is one sweep of a layer's experts whatever its size
        fine = m.n_batch == m.n_ubatch and m.n_ubatch >= STREAMED_BATCH
    else:
        fine = m.n_batch == m.n_ubatch == STREAMED_BATCH
    if not fine:
        return (
            f"model.n_batch is {cfg.model.n_batch}, model.n_ubatch {cfg.model.n_ubatch}"
        )
    return None


#: What a prompt's waves are summed right by on two cards (reference.yaml S5).
WAVES_ON_TWO_CARDS = (
    C.SKIP_WAVES,
    "LLAMA_MOE_STREAM_WAVE_SUMK",
    "LLAMA_MOE_STREAM_WAVE_DEFER",
)


def _waves(cfg: C.Config, raw: dict) -> Optional[str]:
    if cfg.model.split_mode != "tensor":
        return None
    off = [k for k in WAVES_ON_TWO_CARDS if cfg.model.ouro_env.get(k) != "1"]
    if off:
        return f"model.split_mode is tensor and model.ouro_env does not state {', '.join(off)}: \"1\""
    return None


def _ram_cache(cfg: C.Config, raw: dict) -> Optional[str]:
    # the KV preflight counts a missing knob as 0 bytes (llama_cpp_backend.py, the expert-streaming preflight)
    if "LLAMA_MOE_STREAM_RAM_CACHE_GB" not in cfg.model.ouro_env:
        return "model.ouro_env has no LLAMA_MOE_STREAM_RAM_CACHE_GB (the KV preflight then counts 0 bytes)"
    return None


def _swa_full_stated(cfg: C.Config, raw: dict) -> Optional[str]:
    # stated, not a value: the value is the architecture's (S1: a model with neither recurrent state nor a
    # sliding window takes batched with swa_full true; a hybrid needs it true for the head swap)
    if not _stated(raw, "model", "swa_full"):
        return "model.swa_full is not stated anywhere in the chain (the schema's default is not a choice)"
    return None


def _windowed_swa(cfg: C.Config, raw: dict) -> Optional[str]:
    if cfg.cache_strategy == "windowed_batched" and cfg.model.swa_full:
        return "cache_strategy is windowed_batched with model.swa_full true"
    return None


def _flow_kv_cache(cfg: C.Config, raw: dict) -> Optional[str]:
    if cfg.model.flow_kv_cache:
        return "model.flow_kv_cache is true"
    return None


def _one_request(cfg: C.Config, raw: dict) -> Optional[str]:
    value = cfg.resources.max_concurrent_requests
    if value != 1:
        unset = " (unset: 128 seats)" if value is None else ""
        return f"resources.max_concurrent_requests is {value!r}{unset}"
    return None


def _backend_timeout(cfg: C.Config, raw: dict) -> Optional[str]:
    if cfg.app.backend_timeout < STREAMED_BACKEND_TIMEOUT_FLOOR:
        return f"app.backend_timeout is {cfg.app.backend_timeout}"
    return None


STREAMED_CHECKLIST: tuple[ChecklistItem, ...] = (
    ChecklistItem(
        "ouro_bundle",
        "ouro_bundle: moe-stream-split (S3; the Mac: moe-stream-ds41) · moe_stream: true",
        "S5",
        ("model.ouro_bundle",),
        _bundle,
    ),
    ChecklistItem(
        "moe_stream_slots",
        "moe_stream_slots (S1, S6)",
        "S5",
        ("model.moe_stream_slots",),
        _slots,
    ),
    ChecklistItem(
        "moe_stream_io_threads",
        "moe_stream_io_threads: 8",
        "S5",
        ("model.moe_stream_io_threads",),
        _io_threads,
    ),
    ChecklistItem(
        "flash_attn_type",
        "flash_attn_type: on",
        "S5",
        ("model.flash_attn_type",),
        _flash_attn,
    ),
    ChecklistItem(
        "n_batch",
        "n_batch = n_ubatch = 512",
        "S5",
        ("model.n_batch", "model.n_ubatch"),
        _batch,
    ),
    ChecklistItem(
        "waves",
        'Under split_mode: tensor SKIP_WAVES, WAVE_SUMK and WAVE_DEFER are "1"',
        "S5",
        ("model.split_mode", *(f"model.ouro_env.{k}" for k in WAVES_ON_TWO_CARDS)),
        _waves,
    ),
    ChecklistItem(
        "ram_cache",
        "RAM_CACHE_GB (96) is the host footprint the KV preflight counts",
        "S5",
        ("model.ouro_env.LLAMA_MOE_STREAM_RAM_CACHE_GB",),
        _ram_cache,
    ),
    ChecklistItem(
        "swa_full_stated",
        "State `swa_full: False`.",
        "S3",
        ("model.swa_full",),
        _swa_full_stated,
    ),
    ChecklistItem(
        "windowed_swa_full",
        "cache_strategy: windowed_batched (SWA, with swa_full: false)",
        "S5",
        ("cache_strategy", "model.swa_full"),
        _windowed_swa,
    ),
    ChecklistItem(
        "flow_kv_cache",
        "flow_kv_cache: false",
        "S5",
        ("model.flow_kv_cache",),
        _flow_kv_cache,
    ),
    ChecklistItem(
        "max_concurrent_requests",
        "max_concurrent_requests: 1",
        "S5",
        ("resources.max_concurrent_requests",),
        _one_request,
    ),
    ChecklistItem(
        "backend_timeout",
        "app.backend_timeout ≥ 1800",
        "S5",
        ("app.backend_timeout",),
        _backend_timeout,
    ),
)

#: The checklist item that spans configs: a pack is built from one GGUF (S2: --pack-experts --model <gguf
#: dir>), so configs serving different weights never name one pack. A config started as a copy of another
#: model's (S-steps: "Start a new config from configs/mimo-v2.6-pro/mimo-v2.6-pro.yaml") keeps its pack
#: unless someone changes it.
PACKED_ITEM = ChecklistItem(
    "packed",
    "LLAMA_MOE_STREAM_PACKED is THIS model's pack",
    "S5",
    ("model.ouro_env.LLAMA_MOE_STREAM_PACKED", "model.path"),
)


def _sweep(cfg: C.Config, raw: dict) -> Optional[str]:
    from inference import gguf_sizes
    from inference.moe_tiers import TiersRefused, refuse_a_sweep_over_the_cpu

    m = cfg.model
    if m.moe_stream_prompt_cards != 2 or not Path(m.path).is_file():
        return None  # not on this machine: the load says it (inference/moe_tiers.plan)
    try:
        refuse_a_sweep_over_the_cpu(m, gguf_sizes.expert_geometry(str(m.path)))
    except TiersRefused as exc:
        return str(exc)
    return None


SWEEP_ITEM = ChecklistItem(
    "prompt_cards",
    "moe_stream_prompt_cards: 2 is refused with an expert layer on the CPU",
    "S5",
    ("model.moe_stream_prompt_cards", "model.n_gpu_layers"),
    _sweep,
)


def _r4_message(item: ChecklistItem, problem: str) -> str:
    title, _record = RULE_RECORDS[Rule.R4]
    return f'R4 ({title}, {item.key}): {problem}. reference.yaml {item.step}: "{item.quote}"'


def _r4_streamed(cfg: C.Config, raw: dict, rel: str) -> list[Finding]:
    if not cfg.model.moe_stream:
        return []
    out = []
    for item in (*STREAMED_CHECKLIST, SWEEP_ITEM):
        problem = item.check(cfg, raw)
        if problem is not None:
            out.append(
                Finding(Rule.R4, rel, item.key, item.reads, _r4_message(item, problem))
            )
    return out


def _r4_packs(streamed: list[tuple[str, C.Config]]) -> list[Finding]:
    """Configs that name one pack serve one weights file (by file name: a machine's own path to the same
    file is the same weights)."""
    by_pack: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for rel, cfg in streamed:
        pack = cfg.model.ouro_env.get("LLAMA_MOE_STREAM_PACKED")
        if pack:
            weights = Path(cfg.model.path).name
            by_pack[os.path.normpath(pack)][weights].append(rel)
    out = []
    for pack, by_weights in sorted(by_pack.items()):
        if len(by_weights) < 2:
            continue
        for weights, configs in sorted(by_weights.items()):
            others = [
                f"{w} ({', '.join(cs)})"
                for w, cs in sorted(by_weights.items())
                if w != weights
            ]
            problem = (
                f"model.ouro_env.LLAMA_MOE_STREAM_PACKED {pack} is named here for {weights} and also "
                f"for {'; '.join(others)}"
            )
            for rel in configs:
                out.append(
                    Finding(
                        Rule.R4,
                        rel,
                        PACKED_ITEM.key,
                        PACKED_ITEM.reads,
                        _r4_message(PACKED_ITEM, problem),
                    )
                )
    return out


# ── R5: the split-model checklist ────────────────────────────────────────────
#
# The items reference.yaml lists at model.moe_stream_split that one config's schema cannot see (its own
# refusals are Config._validate_the_split's): the base the split extends, the placement file on disk, how far its
# addresses reach (whether the listen address is this machine's own is the boot's: the catalog is checked on every
# machine), and the folder a measurement's mode belongs in. Each quotes its line, as R4's do.
# The placement file is read for its mode, its members and whether it has files (dev/moe_stream/split/placement.py writes it), and
# for its follow table where the config needs one (inference/split_placement.check_follow_prior, the boot's reading
# too; there against the model's own expert count, here against the one the file states: no weights are read);
# its hash and the model's fingerprint are compared by the boot's handshake, where both machines answer.

#: The placement file's keys R5 reads: the mode it was made for and one entry a member.
PLACEMENT_KEYS = ("mode", "members")


@dataclass(frozen=True)
class SplitItem:
    key: str
    quote: str  # the checklist's own words (reference.yaml, model.moe_stream_split)
    reads: tuple[str, ...]
    # one split config's check (its config, its extends chain, its path under the configs root): what is wrong,
    # or None
    check: Callable[[C.Config, list[tuple[Path, dict]], str], Optional[str]]


def _split_base(
    cfg: C.Config, chain: list[tuple[Path, dict]], rel: str
) -> Optional[str]:
    # a proper end of the chain, resolved as the loader would resolve it, is the streamed base
    for k in range(1, len(chain)):
        model = C._merge_chain(chain[k:]).get("model") or {}
        if model.get("moe_stream") and model.get("moe_stream_split") is None:
            return None
    if len(chain) == 1:
        return "it extends nothing: a split config is a variant of the streamed base it splits"
    names = " -> ".join(p.stem for p, _raw in chain[1:])
    return f"nothing it extends ({names}) resolves as a streamed model without model.moe_stream_split"


def _split_placement(
    cfg: C.Config, chain: list[tuple[Path, dict]], rel: str
) -> Optional[str]:
    split = cfg.model.split
    stated = str(cfg.model.moe_stream_split_placement)
    where = (
        stated if Path(stated) == split.placement else f"{stated} ({split.placement})"
    )
    if not split.placement.is_file():
        return f"model.moe_stream_split_placement {where} does not exist"
    try:
        placement = json.loads(split.placement.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"model.moe_stream_split_placement {where} does not parse: {exc}"
    if not (
        isinstance(placement, dict)
        and isinstance(placement.get("mode"), str)
        and isinstance(placement.get("members"), list)
    ):
        return (
            f"model.moe_stream_split_placement {where} is no placement file: a JSON object with "
            f"{' and '.join(PLACEMENT_KEYS)} (a string, a list) expected"
        )
    if placement["mode"] != split.mode:
        return (
            f"model.moe_stream_split is {split.mode!r} and the placement file {where} was made for "
            f"{placement['mode']!r}"
        )
    if len(placement["members"]) != len(split.members):
        return (
            f"the placement file {where} names {len(placement['members'])} member(s), "
            f"model.moe_stream_split_members {len(split.members)}"
        )
    return None


def _split_member_file(
    cfg: C.Config, chain: list[tuple[Path, dict]], rel: str
) -> Optional[str]:
    files = [m.model for m in cfg.model.split.members if m.runs_from_a_member_file]
    if not files or _split_placement(cfg, chain, rel) is not None:
        return None  # an unread placement is that item's finding
    if "files" in json.loads(cfg.model.split.placement.read_text(encoding="utf-8")):
        return None
    return (
        f"a member runs from the member file {files[0].name}, and the placement file "
        f"{cfg.model.moe_stream_split_placement} has no files: name the one it was made for "
        "(dev/moe_stream/split/placement.py --with-file)"
    )


def _split_follow(
    cfg: C.Config, chain: list[tuple[Path, dict]], rel: str
) -> Optional[str]:
    if not cfg.model.split.follow or _split_placement(cfg, chain, rel) is not None:
        return None  # an unread placement is that item's finding
    from inference.split_placement import FollowPriorInvalid, check_follow_prior

    try:
        doc = json.loads(cfg.model.split.placement.read_text(encoding="utf-8"))
        check_follow_prior(doc, int(doc["model"]["n_expert"]))
    except FollowPriorInvalid as exc:
        problem = str(exc)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        problem = f"it does not read as a placement ({type(exc).__name__}: {exc})"
    else:
        return None
    return (
        f"{C.SPLIT_FOLLOWS}, and the placement file "
        f"{cfg.model.moe_stream_split_placement} does not serve it: {problem}. Make "
        f"the table (dev/moe_stream/split/placement.py), or {C.SPLIT_FIXED_REMEDY}"
    )


def _split_addresses(
    cfg: C.Config, chain: list[tuple[Path, dict]], rel: str
) -> Optional[str]:
    # ipaddress's private ranges: the RFC 1918 networks, loopback, unique-local IPv6 and the reserved ranges that
    # route nowhere (the documentation networks among them)
    split = cfg.model.split
    for name, addresses in (
        (C.SPLIT_LISTEN, [split.listen_address]),
        ("moe_stream_split_members", [m.address for m in split.members]),
    ):
        public = [str(a) for a in addresses if not (a.is_private or a.is_link_local)]
        if public:
            return (
                f"model.{name} names {', '.join(public)}, neither private nor link-local: the split's connection "
                "has no authentication beyond the member's address"
            )
    return None


def _split_weights_mode(
    cfg: C.Config, chain: list[tuple[Path, dict]], rel: str
) -> Optional[str]:
    if cfg.model.moe_stream_split == "weights" and not rel.startswith("experiments/"):
        return f"model.moe_stream_split is 'weights', a measurement, in {rel}"
    return None


SPLIT_CHECKLIST: tuple[SplitItem, ...] = (
    SplitItem(
        "base",
        "its chain holds a streamed base without the switch, what the switch-off gate and the exact reference "
        "run on",
        ("extends", "model.moe_stream", "model.moe_stream_split"),
        _split_base,
    ),
    SplitItem(
        "placement",
        "the placement file exists, parses, names as many members as the config and the same mode",
        (
            "model.moe_stream_split_placement",
            "model.moe_stream_split",
            "model.moe_stream_split_members",
        ),
        _split_placement,
    ),
    SplitItem(
        "member_file",
        "a member model that is a member file (*.member.gguf) goes with a placement file that says what it holds "
        "(its files)",
        (
            "model.moe_stream_split_member_models",
            "model.moe_stream_split_placement",
        ),
        _split_member_file,
    ),
    SplitItem(
        "follow",
        "unless moe_stream_split_follow is false, the placement file has a follow table, one number an expert for every "
        "layer a member holds experts of",
        ("model.moe_stream_split_follow", "model.moe_stream_split_placement"),
        _split_follow,
    ),
    SplitItem(
        "addresses",
        "the listen address and every member address is private or link-local, never public",
        (f"model.{C.SPLIT_LISTEN}", "model.moe_stream_split_members"),
        _split_addresses,
    ),
    SplitItem(
        "weights_mode",
        "weights only under configs/experiments/",
        ("model.moe_stream_split",),
        _split_weights_mode,
    ),
)


def _r5_split(cfg: C.Config, chain: list[tuple[Path, dict]], rel: str) -> list[Finding]:
    if cfg.model.moe_stream_split is None:
        return []
    title, _record = RULE_RECORDS[Rule.R5]
    out = []
    for item in SPLIT_CHECKLIST:
        problem = item.check(cfg, chain, rel)
        if problem is not None:
            message = (
                f"R5 ({title}, {item.key}): {problem}. "
                f'reference.yaml model.moe_stream_split: "{item.quote}"'
            )
            out.append(Finding(Rule.R5, rel, item.key, item.reads, message))
    return out


# ── R6: an accepted attention error is each config's own ─────────────────────

ACCEPTED = "attention_error_accepted"


def _r6_accepted_error(
    cfg: C.Config, chain: list[tuple[Path, dict]], rel: str
) -> list[Finding]:
    """An accepted error the config resolves to is stated in its own file."""
    accepted = cfg.model.attention_error_accepted
    if accepted is None or _stated(chain[0][1], "model", ACCEPTED):
        return []
    title, _record = RULE_RECORDS[Rule.R6]
    source = _nearest_stating(chain, "model", ACCEPTED)
    return [
        Finding(
            Rule.R6,
            rel,
            f"model.{ACCEPTED}",
            (f"model.{ACCEPTED}",),
            f"R6 ({title}): takes model.{ACCEPTED} {accepted} from {source.stem} through extends. State its own, just "
            "above what `llmvp.py --attention-gate` measures on this config, or null for none. reference.yaml C3",
        )
    ]


# ── R7: a head cache holds one head ──────────────────────────────────────────


def _heads(cfg: C.Config) -> list[tuple[str, dict]]:
    """Each head cache the config may write, and everything the config says about the head in it (what
    preprocessing/builder.py reads). Two models of one family are taken for one vocabulary: the same file lies at
    another path on another machine, and the cache's own header refuses another vocabulary's size.
    """
    from formats.effort import resolve_effort
    from formats.registry import load_schema

    m = cfg.model
    said = {
        "template": m.family,
        "resting effort": resolve_effort(load_schema(m.family), None, model_cfg=m).line,
        "padding": m.reasoning_head_padding,
        "BOS": m.template_bos,
        "tools": str(cfg.prompt.tools_file),
        "images": (cfg.knowledge.images, cfg.knowledge.image_max_tokens),
    }
    files = {"default": (cfg.prompt.persona_file, cfg.knowledge.tokens_bin)}
    files |= {n: (p.persona_file, p.tokens_bin) for n, p in cfg.personas.items()}
    return [
        (str(cache), {**said, "persona": str(persona)})
        for persona, cache in files.values()
    ]


def _r7_one_head(configs: list[tuple[str, C.Config]]) -> list[Finding]:
    """A config whose head is not that of the first config, in catalog order, on the same cache."""
    title, record = RULE_RECORDS[Rule.R7]
    first: dict[str, tuple[str, dict]] = {}
    findings = []
    for rel, cfg in configs:
        for cache, said in _heads(cfg):
            other, theirs = first.setdefault(cache, (rel, said))
            differ = [k for k in said if said[k] != theirs[k]]
            if not differ:
                continue
            findings.append(
                Finding(
                    Rule.R7,
                    rel,
                    "knowledge.tokens_bin",
                    ("knowledge.tokens_bin",),
                    f"R7 ({title}): shares {cache} with {other}, whose head differs ({', '.join(differ)}). Give it a file "
                    f"of its own. Record: {record}",
                )
            )
    return findings


# ── R8: many sequences are counted and priced ────────────────────────────────

#: Where the Mac's models lie, which is how a config says it is that machine's; the machine's memory; and the part of it a
#: load may take (llama_cpp_backend._PHYSICAL_SAFETY_FRACTION's default, the ceiling the boot's own preflight holds).
MAC_HOME = "/Users/"
MAC_MEMORY_BYTES = 128 * 2**30
MAC_LOAD_FRACTION = 0.87


def _r8_sequences(cfg: C.Config, rel: str) -> list[Finding]:
    """The boot's preflight prices the row gather too, from the file's header on the machine itself
    (LlamaCppBackend._row_gather_bytes, 2026-12-31); this catches the config before it gets there. A streamed model is left to its own arithmetic (S1) and its one seat (R4).
    """
    title, record = RULE_RECORDS[Rule.R8]

    def found(item: str, keys: tuple[str, ...], why: str) -> Finding:
        return Finding(Rule.R8, rel, item, keys, f"R8 ({title}): {why}. Record: {record}")  # fmt: skip

    m = cfg.model
    findings = []
    if cfg.resources.max_concurrent_requests is None and not m.moe_stream:
        seats = "resources.max_concurrent_requests"
        findings.append(
            found(
                seats,
                (seats,),
                f"{seats} is not stated, which is {C.DEFAULT_BATCHED_SEATS} seats: state the number",
            )
        )
    if not str(m.path).startswith(MAC_HOME) or m.moe_stream or m.kv_rows is False:
        return findings
    facts = m.kv_geometry
    weights = m.probe_verified_weights_bytes or (facts and facts.weights_bytes)
    geometry = "model.kv_geometry"
    if facts is None or not weights:
        missing = "the header's cache facts" if facts is None else "the weights' size"
        return findings + [
            found(
                geometry,
                (geometry, "model.probe_verified_weights_bytes"),
                f"the load cannot be priced: {missing} not stated ({geometry})",
            )
        ]
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    sequences = LlamaCppBackend(cfg, primary=True)._batched_seq_map().n_seq_max
    a_cell = m.kv_bytes_per_token_measured or facts.layers * facts.layer_bytes
    gather = facts.layer_bytes * m.n_ctx * sequences
    total = gather + weights + a_cell * m.n_ctx
    ceiling = MAC_MEMORY_BYTES * MAC_LOAD_FRACTION
    if total <= ceiling:
        return findings
    return findings + [
        found(
            "model.kv_rows",
            ("model.kv_rows", "model.n_ctx", "resources.max_concurrent_requests"),
            f"the row gather of {sequences} sequences over {m.n_ctx:,} cells takes {gather / 1e9:.1f} GB, with the "
            f"weights and the KV {total / 1e9:.1f} GB, over the {ceiling / 1e9:.1f} GB a load may take on the Mac: set "
            "model.kv_rows: false, or serve fewer seats or cells",
        )
    ]


# ── the catalog ──────────────────────────────────────────────────────────────


def check_catalog(root: Optional[Path] = None) -> list[Finding]:
    """Every live config through the loader, then the rules. Findings in catalog order, the cross-config
    ones last. A config the loader refuses raises, naming it: no rule can read a config that does not
    load (tests/test_config_strict.py owns why)."""
    base = Path(root or C.CONFIGS_DIR).resolve()
    findings: list[Finding] = []
    streamed: list[tuple[str, C.Config]] = []
    local: list[tuple[str, C.Config]] = []
    for path in live_configs(base):
        rel = path.relative_to(base).as_posix()
        try:
            raw, _base, _ovr = C._resolve_raw_config(path, log, root=base)
            if "provider" in raw:
                C.RemoteModelConfig(**raw)
                continue  # a remote entry: no model block for these rules to read
            cfg = C._build_config(raw)
            chain = C.config_chain(path, base)
        except Exception as exc:
            raise ValueError(
                f"{rel} does not load, so no catalog rule can read it: {exc}"
            ) from exc
        findings += _r1_window(cfg, raw, chain, rel, base)
        findings += _r2_ouro_env(chain, rel)
        findings += _r4_streamed(cfg, raw, rel)
        findings += _r5_split(cfg, chain, rel)
        findings += _r6_accepted_error(cfg, chain, rel)
        findings += _r8_sequences(cfg, rel)
        local.append((rel, cfg))
        if cfg.model.moe_stream:
            streamed.append((rel, cfg))
    findings += _r4_packs(streamed)
    findings += _r7_one_head(local)
    return findings


def format_findings(findings: list[Finding], checked: int) -> str:
    """One line a finding (its config, then its message: the rule and the record), grouped by rule under
    the rule's id and title."""
    lines = []
    for rule in Rule:
        mine = [f for f in findings if f.rule is rule]
        if not mine:
            continue
        title, _record = RULE_RECORDS[rule]
        lines.append(f"{rule.value}: {title}")
        lines += [f"  {f.line()}" for f in mine]
    configs = len({f.config for f in findings})
    if findings:
        lines.append(
            f"{len(findings)} finding(s) in {configs} of {checked} live configs"
        )
    else:
        lines.append(f"no findings in {checked} live configs")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Check every live config (archive/ exempt) against the catalog rules: R1, the output default "
            "is the window; R2, stream settings survive a variant; R4, the streamed-model checklist; R5, the "
            "split-model checklist; R6, an accepted attention error is each config's own; R7, a head cache holds one head; R8, many "
            "sequences are counted and priced. "
            "Exits 1 when a rule is broken."
        )
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=None,
        help="a configs tree to check instead of llmvp/configs (a snapshot, say); its archive/ is exempt too",
    )
    args = ap.parse_args(argv)
    root = args.root.resolve() if args.root else None
    findings = check_catalog(root)
    print(format_findings(findings, len(live_configs(root))))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
