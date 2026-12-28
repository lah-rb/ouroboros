"""Where a streamed model's routed experts live: the tiers a config states, as counts the loader takes (2026-12-26; dev/moe_stream/kimi_shape/).

A streamed mixture-of-experts model keeps some experts in SLOTS and reads the rest from the drive when a token wants them. Until this
module every slot was on a card (model.moe_stream_slots). A model whose always-on part fills the cards leaves room for a few, so there are
two more kinds:

    host slots     in this machine's memory, evaluated by its CPU (model.moe_stream_host_gib, the switch): the store that follows the text
    prompt slots   a pool on each card that a prompt's micro-batch is swept through, a layer at a time (model.moe_stream_prompt_slots):
                   a prompt wants nearly every expert of a layer, and the CPU would read it at about 2 tokens a second

A split's member (model.moe_stream_split) holds experts beside them all and is stated by its own fields.

THE CONFIG STATES INTENT: GiB of memory for the store, since that is what a machine has. ``plan`` reads what an expert weighs from the
GGUF's header and makes whole slots of it, the same number in every layer (the prompts' pool alone is a count a card, shared by its layers). What one config can get wrong by itself the schema refuses
(core/config.py); what takes the header is refused here, by name; whether the memory exists is the KV preflight's
(llama_cpp_backend._kv_preflight), which counts ``host_bytes`` with the loader's RAM cache.

THE LOADER READS ENVIRONMENT VARIABLES, so a bundle that has never heard of them would load another shape without a word. Hence two
checks: its library must name each switch the plan sets (before the weights load), and what its counters say it made must be the plan
(after).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from core.config import (
    CUDA_P2P,
    HOST_SLOTS_SWITCH,
    MOE_TIER_SWITCHES,
    PROMPT_CARDS_SWITCH,
    SKIP_WAVES,
)
from inference import gguf_sizes

GIB = 1024**3
#: What a prompt's sum in whole numbers has room for (the tree's build_moe_sweep).
MOST_ARRIVING = 16
#: Experts CUDA's kernels cannot skip a pair of (the tree's create_tensor, 2ee874efe).
UNQUANTIZED = frozenset({"F32", "F16", "BF16"})


class TiersRefused(RuntimeError):
    """The tiers a config states cannot be, or are not what the loader made."""


@dataclass(frozen=True)
class TierPlan:
    """Slots in each tier (a layer's; the prompts' are a card's), and the bytes of what is sized from them."""

    card: int
    host: int
    prompt: Optional[int]  # None: prompts are read through the card slots
    n_expert: int
    n_used: int
    host_bytes: int  # the store, in this machine's memory
    # the prompts' pool, on EACH card, whichever cards a sweep uses: under a layer split a card has the one pool for its own layers and, with
    # prompt_cards 2, for the other card's too
    prompt_bytes: int = 0
    prompt_cards: int = 1
    prompt_ordered: bool = False

    def health(self) -> dict:
        return {
            "card_slots": self.card,
            "host_slots": self.host,
            "prompt_slots": self.prompt or 0,
            "prompt_cards": self.prompt_cards if self.prompt else 0,
            "prompt_sum": (
                ("ordered" if self.prompt_ordered else "arriving")
                if self.prompt
                else None
            ),
            "experts": self.n_expert,
            "experts_used": self.n_used,
            "host_gib": self.host_bytes / GIB,
        }


def refuse_a_sweep_over_the_cpu(model: Any, g: Any) -> None:
    """model.moe_stream_prompt_cards: 2 with an expert layer off the cards (model.n_gpu_layers counts from the end, the output as one). The
    loader takes every device that holds expert layers for a card (the tree's src/llama-moe-sweep.cpp, make_pools), so the CPU would be
    one and be given half of a card's sweeps: slower than one card, and nothing says so. ``g``: gguf_sizes.expert_geometry's.
    """
    ngl = model.n_gpu_layers
    if model.moe_stream_prompt_cards != 2 or ngl < 0:
        return
    on_cpu = g.blocks + 1 - ngl
    off = sorted(il for il in g.layer_bytes if il < on_cpu)
    if off:
        layers = f"layer {off[0]}" if len(off) == 1 else f"layers {off[0]} to {off[-1]}"
        raise TiersRefused(
            f"{model.name}: model.moe_stream_prompt_cards: 2 with model.n_gpu_layers {ngl} leaves expert {layers} on the CPU, and the loader "
            "would count the CPU as a card and sweep half of another card's prompts on it. Leave the field out (each layer is swept where "
            "it lies), or put every expert layer on the cards"
        )


def plan(model: Any) -> Optional[TierPlan]:
    """The tiers of a config's model section; None when it states neither a store nor prompt slots. Raises TiersRefused."""
    gib, prompt = model.moe_stream_host_gib, model.moe_stream_prompt_slots
    if gib is None and prompt is None:
        return None
    path = str(model.path)
    try:
        g = gguf_sizes.expert_geometry(path)
    except (
        Exception
    ) as exc:  # noqa: BLE001 — whatever the reader raised, there is no count without it
        raise TiersRefused(
            f"{model.name}: the experts' size cannot be read from {path} ({type(exc).__name__}: {exc}), so "
            "model.moe_stream_host_gib and model.moe_stream_prompt_slots cannot be turned into slots"
        ) from exc
    a_slot = sum(g.layer_bytes.values())  # one expert in every layer
    if not a_slot:
        raise TiersRefused(
            f"{model.name}: {path} has no routed expert to place: a dense model"
        )
    host = int(gib * GIB // a_slot) if gib is not None else 0
    if gib is not None and host < g.n_used:
        raise TiersRefused(
            f"{model.name}: model.moe_stream_host_gib {gib:g} is {host} slots a layer, and the store must hold the "
            f"{g.n_used} experts a token uses: {g.n_used * a_slot / GIB:.2f} GiB at least"
        )
    if host > g.n_expert:
        raise TiersRefused(
            f"{model.name}: model.moe_stream_host_gib {gib:g} is {host} slots a layer, and a layer has {g.n_expert} experts: "
            f"{g.n_expert * a_slot / GIB:.2f} GiB hold them all"
        )
    refuse_a_sweep_over_the_cpu(model, g)
    card = model.moe_stream_slots
    for field, n in (("moe_stream_slots", card), ("moe_stream_prompt_slots", prompt)):
        if n is not None and n > g.n_expert:
            raise TiersRefused(
                f"{model.name}: model.{field} {n} is more than a layer's {g.n_expert} experts"
            )
    ordered = model.moe_stream_prompt_sum == "ordered"
    if prompt is not None and not ordered:
        if g.n_used > MOST_ARRIVING:
            raise TiersRefused(
                f"{model.name}: a prompt's sum as experts arrive holds {MOST_ARRIVING} experts a token, and this model uses "
                f"{g.n_used}: state model.moe_stream_prompt_sum: ordered"
            )
        from core.resident_models import is_unified_memory

        if is_unified_memory():
            raise TiersRefused(
                f"{model.name}: a prompt's sum as experts arrive has no Metal version: state model.moe_stream_prompt_sum: ordered"
            )
    pool = (prompt or 0) * max(
        g.layer_bytes.values()
    )  # a slot takes any layer's expert
    return TierPlan(
        card or 0,
        host,
        prompt,
        g.n_expert,
        g.n_used,
        host * a_slot,
        pool,
        model.moe_stream_prompt_cards or 1,
        ordered,
    )


def refuse_a_shape_that_cannot_load(model: Any, cards: Sequence[str]) -> None:
    """The shapes of a streamed model that the loader refuses, or that an older one computes wrongly without a word, by the model's header and
    this machine's ``cards`` (their device names). The conditions are the tree's own (kimi-mix 2ee874efe, 53ffb45ba, 9d2718717, 9c41d986c and
    make_pools). A header that cannot be read refuses nothing here: the loader says so itself.
    """
    try:
        g = gguf_sizes.expert_geometry(str(model.path))
    except Exception:  # noqa: BLE001
        return
    if not g.layer_bytes:
        return
    host, slots = model.moe_stream_host_gib is not None, model.moe_stream_slots
    skips = str(model.ouro_env.get(SKIP_WAVES, "0")) not in ("", "0")
    tensor = model.split_mode == "tensor"

    def refuse(why: str) -> None:
        raise TiersRefused(f"{model.name}: {why}")

    on_cuda = model.n_gpu_layers != 0 and any(c.startswith("CUDA") for c in cards)
    raw = sorted(g.types & UNQUANTIZED)
    skipped = bool(slots) if host else skips or model.moe_stream_split is not None
    if raw and on_cuda and skipped:
        refuse(
            f"its experts are {', '.join(raw)}, and on a CUDA card {SKIP_WAVES}, a split and card slots beside a store want quantized ones: "
            "CUDA's kernels for the others take a pair computed elsewhere for an expert and reach past the slots"
        )
    if g.biases and tensor:
        if host:
            refuse(
                "its experts have biases, which model.moe_stream_host_gib does not take under model.split_mode: tensor: split it by layers"
            )
        touched = min(g.n_expert, model.n_ubatch * g.n_used)
        if (
            slots is not None
            and touched > slots
            and model.moe_stream_prompt_slots is None
        ):
            refuse(
                f"its experts have biases, and a prompt of {model.n_ubatch} tokens a micro-batch runs in waves over {slots} slots, which add them "
                "wrongly under model.split_mode: tensor: state model.moe_stream_prompt_slots, or split it by layers"
            )
    if (
        model.moe_stream_split is not None
        and not host
        and slots is not None
        and slots < g.n_used
    ):
        refuse(
            f"a split needs card slots for the {g.n_used} experts a token uses, and model.moe_stream_slots is {slots}: the member would never "
            "be asked. State model.moe_stream_host_gib, or more slots"
        )
    if model.moe_stream_prompt_cards == 2 and len(cards) < 2:
        refuse(
            f"model.moe_stream_prompt_cards: 2 needs a layer split over two cards, and this machine shows {len(cards)}"
        )


def refuse_a_bundle_that_cannot(
    name: str, environment: Mapping[str, str], knows: Any, bundle: Any
) -> None:
    """Before the weights load: every switch the plan sets is one this bundle's library names (``knows(switch)``: False when
    it does not, None when that cannot be told), and its loader can say what it made (the counters).
    """
    from core.routing_lean import CAPABILITY
    from ouro_llama import UnsupportedOption

    if environment.get(PROMPT_CARDS_SWITCH) == "2" and not getattr(
        bundle, "cuda_p2p", False
    ):
        raise TiersRefused(
            f"{name}: model.moe_stream_prompt_cards: 2 needs {CUDA_P2P} in place when the bundle is loaded, and this process loaded its bundle "
            "for a config without it: start the server on this config"
        )
    missing = [
        s for s in environment if s in MOE_TIER_SWITCHES and knows(s) is not True
    ]
    if not missing and bundle.has(CAPABILITY):
        return
    man = getattr(bundle, "manifest", None) or {}
    lacks = (
        f"does not know {', '.join(missing)}"
        if missing
        else f"cannot say what it loaded (capability {CAPABILITY})"
    )
    raise UnsupportedOption(
        f"{name}: model.{MOE_TIER_SWITCHES[next(iter(environment))]} needs a bundle whose loader has the expert tiers, and this process's "
        f"bundle {getattr(getattr(bundle, 'path', None), 'name', '?')} ({man.get('tree', '?')} @ {str(man.get('commit', '?'))[:12]}) "
        f"{lacks}. Name one built with them (model.ouro_bundle), or leave the fields out"
    )


def refuse_other_tiers(
    name: str, wanted: TierPlan, counters: Mapping[str, Any]
) -> None:
    """After the load: what the loader says it made is the plan. Without a store the card slots are the loader's own option and
    not asked."""
    want = wanted.health()
    keys = ("card_slots", "host_slots", "prompt_slots") if wanted.host else ("prompt_slots",)  # fmt: skip
    if wanted.prompt is not None:
        keys += ("prompt_cards", "prompt_sum_ordered")
        want["prompt_sum_ordered"] = int(wanted.prompt_ordered)
    off = [f"{k} {counters.get(k)} (asked for {want[k]})" for k in keys if counters.get(k) != want[k]]  # fmt: skip
    if off:
        raise TiersRefused(
            f"{name}: the loader made other tiers than the config states: {', '.join(off)}. Served so, the model would run at "
            f"another speed and in other memory than anybody sized ({HOST_SLOTS_SWITCH} and its like)"
        )
