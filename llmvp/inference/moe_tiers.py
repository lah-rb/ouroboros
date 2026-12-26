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
from typing import Any, Mapping, Optional

from core.config import HOST_SLOTS_SWITCH, MOE_TIER_SWITCHES
from inference import gguf_sizes

GIB = 1024**3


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
    prompt_bytes: int = 0  # the prompts' pool, on EACH card

    def health(self) -> dict:
        return {
            "card_slots": self.card,
            "host_slots": self.host,
            "prompt_slots": self.prompt or 0,
            "experts": self.n_expert,
            "experts_used": self.n_used,
            "host_gib": self.host_bytes / GIB,
        }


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
            f"{model.name}: {path} has no routed expert to place: a dense model, or a trunk, whose experts are in its pack only"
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
    card = model.moe_stream_slots
    for field, n in (("moe_stream_slots", card), ("moe_stream_prompt_slots", prompt)):
        if n is not None and n > g.n_expert:
            raise TiersRefused(
                f"{model.name}: model.{field} {n} is more than a layer's {g.n_expert} experts"
            )
    pool = (prompt or 0) * max(
        g.layer_bytes.values()
    )  # a slot takes any layer's expert
    return TierPlan(card or 0, host, prompt, g.n_expert, g.n_used, host * a_slot, pool)


def refuse_a_bundle_that_cannot(
    name: str, environment: Mapping[str, str], knows: Any, bundle: Any
) -> None:
    """Before the weights load: every switch the plan sets is one this bundle's library names (``knows(switch)``: False when
    it does not, None when that cannot be told), and its loader can say what it made (the counters).
    """
    from core.routing_lean import CAPABILITY
    from ouro_llama import UnsupportedOption

    missing = [s for s in environment if knows(s) is not True]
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
    off = [f"{k} {counters.get(k)} (asked for {want[k]})" for k in keys if counters.get(k) != want[k]]  # fmt: skip
    if off:
        raise TiersRefused(
            f"{name}: the loader made other tiers than the config states: {', '.join(off)}. Served so, the model would run at "
            f"another speed and in other memory than anybody sized ({HOST_SLOTS_SWITCH} and its like)"
        )
