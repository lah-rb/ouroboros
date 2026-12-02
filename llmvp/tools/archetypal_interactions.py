"""
Archetypal Interactions Tool

Deterministic lookup for Kipukas KEAL means damage bonuses.
The 15×15 Archetypal Interactions Table encodes how each attacker
archetype modifier applies against each defender archetype.

Two tools are registered:

**keal_means_check** — KEAL means calculation: every attacker type ×
defender type, with itemised pairs and a summed total.  Works for both
single-pair lookups (arrays of length 1) and full multi-type matchups,
and for several KEAL means on either side at once (each attacker KEAL
means against each defender KEAL means, a total for each matchup).

**motive_check** — what two souls' motives do in a Final Blow: whether the
attacker adds 10, and which of the two principal effects (what a motive
fights to preserve) count, each on the side it belongs to.  With one motive
it tells everything that motive does; with none, all nine.  Given the two
souls' core adaptations as well, it adds their matchup and so gives the whole
Final Blow modifier in one call: a question about two named cards is then a
card lookup and this, which fits a loop that allows two calls.

Why motives have a calculator and not only a table.  A model given the table
read the +10 from it reliably, but put a principal effect on the wrong side
about one time in eight where both souls had one (a Society attacker against
a Set defender), and left one of the two out more often than that.  The
effects are a rule about SIDES: the tool is told who attacks and who defends,
and says which effects count and which do not.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from tools.registry import Tool, get_registry

# ------------------------------------------------------------------
# Canonical archetype names (display order)
# ------------------------------------------------------------------
ARCHETYPES: List[str] = [
    "Cenozoic",
    "Decrepit",
    "Angelic",
    "Brutal",
    "Arboreal",
    "Astral",
    "Telekinetic",
    "Glitch",
    "Magic",
    "Endothermic",
    "Avian",
    "Mechanical",
    "Algorithmic",
    "Energetic",
    "Entropic",
]

# Fast lowercase → canonical lookup
_CANONICAL: Dict[str, str] = {a.lower(): a for a in ARCHETYPES}
# Common misspelling in the rules themselves
_CANONICAL["decript"] = "Decrepit"

# ------------------------------------------------------------------
# Interaction table  —  _TABLE[defender][attacker] = modifier
# Row = defender, Column = attacker (matches the published table)
# ------------------------------------------------------------------
_RAW: Dict[str, List[int]] = {
    #                        Cen  Dec  Ang  Bru  Arb  Ast  Tel  Gli  Mag  End  Avi  Mec  Alg  Ene  Ent
    "Cenozoic": [0, 3, 1, 1, -1, 2, 2, -1, -1, 2, -3, -1, -2, 1, -3],
    "Decrepit": [-3, 0, 1, 2, 1, -1, -3, -2, 3, 1, 2, -1, -1, -1, 2],
    "Angelic": [-1, -1, -3, 3, 2, -3, -2, 1, 1, 1, -1, 2, 1, -1, -1],
    "Brutal": [-1, -2, -3, 3, 2, -1, -2, 1, 2, -1, -1, 2, 1, 1, 1],
    "Arboreal": [1, -1, -2, -2, 0, -3, -1, -2, 2, 1, 3, 1, -1, 3, 1],
    "Astral": [-2, 1, 3, 1, 3, 0, -1, 1, -1, -3, -2, -1, 2, -2, 1],
    "Telekinetic": [-2, 3, 2, 2, 1, 1, 0, -3, -3, -1, -1, -1, 1, -1, 2],
    "Glitch": [1, 2, -1, -1, 2, -1, 3, 0, -3, -3, 2, 1, -2, 1, -1],
    "Magic": [1, -3, -1, -2, -2, 1, 3, 3, 0, -1, 2, 1, 1, -2, -1],
    "Endothermic": [-2, -1, -1, 1, -1, 3, 1, 3, 1, 0, 1, 2, -2, -3, -2],
    "Avian": [3, -2, 1, 1, -3, 2, 1, -2, -2, -1, 0, 3, -1, 1, -1],
    "Mechanical": [1, 1, -2, -2, -1, 1, 1, -1, -1, -2, -3, 0, 3, 2, 3],
    "Algorithmic": [2, 1, -1, -1, 1, -2, -1, 2, -1, 2, 1, -3, 0, 3, -3],
    "Energetic": [-1, 1, 1, -1, -3, 2, 1, -1, 2, 3, -1, -2, -3, 0, 2],
    "Entropic": [3, -2, 1, -1, -1, -1, -2, 1, 1, 2, 1, -3, 3, -2, 0],
}

# Build indexed lookup: TABLE[defender_canonical][attacker_canonical] -> int
TABLE: Dict[str, Dict[str, int]] = {}
for defender, row in _RAW.items():
    TABLE[defender] = {ARCHETYPES[i]: v for i, v in enumerate(row)}


# ------------------------------------------------------------------
# Motives  —  the Motivation Anagram and the principal motive effects
# ------------------------------------------------------------------
# motive: (motive group, what it fights to preserve, the motive it adds 10
# against when it attacks).  The arrows never cross between the Practical
# and the Spectral motives.
MOTIVES: Dict[str, tuple] = {
    "Spirit": ("Spectral", "Society", "Possessor"),
    "Possessor": ("Spectral", "Self", "Conscience"),
    "Conscience": ("Spectral", "Set", "Spirit"),
    "Duty": ("Practical", "Society", "Sacrifice"),
    "Sacrifice": ("Practical", "Set", "Passion"),
    "Passion": ("Practical", "Set", "Service"),
    "Service": ("Practical", "Society", "Satisfaction"),
    "Satisfaction": ("Practical", "Self", "Survival"),
    "Survival": ("Practical", "Self", "Duty"),
}
# What a motive does by what it fights to preserve: (the side it counts on,
# the effect as the rules' table words it, what it means for a Final Blow,
# whose first win it nullifies).
PRINCIPAL_EFFECTS: Dict[str, tuple] = {
    "Society": (
        "attacker",
        "When attacking, nullifies the defender's first win",
        "the defender's first win is nullified: the first roll the attacker "
        "loses does not count",
        "defender",
    ),
    "Self": (
        "defender",
        "When defending, may attempt a retreat before the Final Blow",
        "the defender may attempt a retreat before the Final Blow",
        None,
    ),
    "Set": (
        "defender",
        "When defending, nullifies the attacker's first win",
        "the attacker's first win is nullified: the first roll the attacker "
        "wins does not count",
        "attacker",
    ),
}
_A = {"attacker": "an attacker's", "defender": "a defender's"}
_ROLE = {"attacker": "attacking", "defender": "defending"}
# The result names roles, and a model was seen to fill in an owner ("your
# Survival soul" for the opponent's). Said in the result itself, where it is
# read last.
_WHOSE = (
    "This tool does not know whose soul is whose. The attacking soul is the "
    "one giving the Final Blow, the defending soul the downed one receiving "
    "it: take 'your' and 'their' from the user's own words."
)
_MOTIVE_CANONICAL: Dict[str, str] = {m.lower(): m for m in MOTIVES}
_BEATEN_BY: Dict[str, str] = {beaten: m for m, (_, _, beaten) in MOTIVES.items()}
_NULLIFIED = (
    "A nullified first win does not count, and the Final Blow is rolled "
    "again: that side must win a second time."
)


def _motive(name: Any) -> str:
    """Return the canonical motive name or raise ValueError."""
    key = str(name).strip().lower()
    canonical = _MOTIVE_CANONICAL.get(key)
    if canonical is None:
        if key in _CANONICAL:
            raise ValueError(
                f"{_CANONICAL[key]} is an adaptation, not a motive: "
                "keal_means_check is the tool for adaptations."
            )
        raise ValueError(
            f"Unknown motive: {name!r}.  Valid motives: {', '.join(MOTIVES)}"
        )
    return canonical


def motive_row(name: str) -> Dict[str, str]:
    """Everything one motive does."""
    motive = _motive(name)
    group, preserve, beats = MOTIVES[motive]
    return {
        "motive": motive,
        "motive_group": group,
        "fights_to_preserve": preserve,
        "principal_effect": PRINCIPAL_EFFECTS[preserve][1],
        "adds_10_when_it_attacks": beats,
        "attacker_that_adds_10_against_it": _BEATEN_BY[motive],
    }


def check_motives(
    attacker_motive: str,
    defender_motive: str,
    attacker_core_adaptation: Any = None,
    defender_core_adaptation: Any = None,
) -> Dict[str, Any]:
    """What the two motives do in a Final Blow, each on its own side.

    The attacker adds 10 when its motive's arrow points at the defender's.
    A principal effect counts only on the side it names: the attacker's
    motive brings its effect when that is an attacker's (Society), the
    defender's when that is a defender's (Self, Set).

    With both souls' core adaptations, their matchup is added: a Final Blow
    compares the core adaptations as a KEAL means bout compares materials.
    """
    attacker, defender = _motive(attacker_motive), _motive(defender_motive)
    if bool(attacker_core_adaptation) != bool(defender_core_adaptation):
        raise ValueError(
            "Give both souls' core adaptations, or neither: one alone has "
            "nothing to be compared with."
        )
    a_group, a_preserve, a_beats = MOTIVES[attacker]
    d_group, d_preserve, d_beats = MOTIVES[defender]

    if a_beats == defender:
        bonus = 10
        reason = f"{attacker} adds 10 to its attack roll when it attacks {defender}."
    else:
        bonus = 0
        reason = f"No bonus: {attacker} adds 10 only when it attacks {a_beats}."
        if a_group != d_group:
            reason += f" {a_group} and {d_group} motives do not interact."
        if d_beats == attacker:
            reason += (
                f" {defender} would add 10 if IT were attacking {attacker}; "
                "defending, it adds nothing."
            )

    counts, does_not, nullified = [], [], []
    for side, motive, preserve in (
        ("attacker", attacker, a_preserve),
        ("defender", defender, d_preserve),
    ):
        effect_side, _, meaning, loses_first_win = PRINCIPAL_EFFECTS[preserve]
        if effect_side == side:
            counts.append(
                f"The {_ROLE[side]} soul's motive, {motive}, fights to preserve "
                f"{preserve}, so {meaning}."
            )
            if loses_first_win:
                nullified.append(loses_first_win)
        else:
            does_not.append(
                f"The {_ROLE[side]} soul's motive, {motive}, fights to preserve "
                f"{preserve}. That effect is {_A[effect_side]}: it does nothing "
                f"while {motive} is {_ROLE[side]}."
            )

    result: Dict[str, Any] = {
        "attacker": {
            "motive": attacker,
            "motive_group": a_group,
            "fights_to_preserve": a_preserve,
        },
        "defender": {
            "motive": defender,
            "motive_group": d_group,
            "fights_to_preserve": d_preserve,
        },
        "attack_roll_bonus": bonus,
        "bonus_reason": reason,
        "effects_that_count": counts,
        "effects_that_do_not_count": does_not,
    }
    if len(nullified) == 2:
        result["nullified_first_wins"] = (
            f"{_NULLIFIED} Here BOTH effects count: the attacker's first win and "
            "the defender's first win are each nullified, so each side must win a "
            "second time."
        )
    elif nullified:
        other = "attacker" if nullified[0] == "defender" else "defender"
        result["nullified_first_wins"] = (
            f"{_NULLIFIED} Here that is the {nullified[0]}; a single win is "
            f"still enough for the {other}."
        )
    if attacker_core_adaptation:
        a_core = _normalise(str(attacker_core_adaptation))
        d_core = _normalise(str(defender_core_adaptation))
        core = TABLE[d_core][a_core]
        result["core_adaptation_modifier"] = core
        result["attack_roll_modifier"] = core + bonus
        result["attack_roll_modifier_reason"] = (
            f"{a_core} attacking {d_core} is {core:+d}, and the motives add "
            f"{bonus}: {core + bonus:+d} to the attacker's roll in all, before "
            "any affinity bonus."
        )
    result["whose_souls"] = _WHOSE
    return result


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _normalise(name: str) -> str:
    """Return canonical archetype name or raise ValueError."""
    key = name.strip().lower()
    canonical = _CANONICAL.get(key)
    if canonical is None:
        if key in _MOTIVE_CANONICAL:
            raise ValueError(
                f"{_MOTIVE_CANONICAL[key]} is a motive, not an adaptation: "
                "motive_check is the tool for motives."
            )
        raise ValueError(
            f"Unknown adaptation: {name!r}.  " f"Valid adaptations: {', '.join(ARCHETYPES)}"
        )
    return canonical


# ------------------------------------------------------------------
# Core functions
# ------------------------------------------------------------------
def lookup_keal_damage_bonus(attacker: str, defender: str) -> int:
    """
    Single pair lookup.

    Returns the modifier applied to the attacker's roll when
    *attacker* archetype attacks *defender* archetype.
    """
    att = _normalise(attacker)
    dfd = _normalise(defender)
    return TABLE[dfd][att]


def calculate_keal_means_total(
    attacker_types: List[str],
    defender_types: List[str],
) -> Dict[str, Any]:
    """
    Full KEAL means interaction.

    Every attacker type is checked against every defender type.
    Returns ``{"pairs": [{"attacker": ..., "defender": ..., "modifier": int}, ...],
               "total_bonus": int}``.
    """
    pairs: List[Dict[str, Any]] = []
    total = 0
    for att_raw in attacker_types:
        att = _normalise(att_raw)
        for dfd_raw in defender_types:
            dfd = _normalise(dfd_raw)
            mod = TABLE[dfd][att]
            pairs.append({"attacker": att, "defender": dfd, "modifier": mod})
            total += mod
    return {"pairs": pairs, "total_bonus": total}


# ------------------------------------------------------------------
# Tool wrappers (string-in → string-out for registry)
# ------------------------------------------------------------------
def _keal_means_of(params: Dict[str, Any], side: str) -> List[Dict[str, Any]]:
    """One side's KEAL means, each as {"label", "adaptations"}: one from
    ``<side>_types`` (its adaptations; label None), or several from
    ``<side>_keal_means``, each a KEAL means as card_lookup gives it
    ({"name", "adaptations"}, "hearts" and the like ignored, a "card" naming
    its card) or a bare array of adaptations."""
    many = params.get(f"{side}_keal_means")
    if many is None:
        one = params.get(f"{side}_types")
        if one is None:
            raise ValueError(
                f"Give {side}_types (the adaptations of one KEAL means) or "
                f"{side}_keal_means (several KEAL means)."
            )
        if not isinstance(one, list):
            raise ValueError("attacker_types and defender_types must be arrays")
        return [{"label": None, "adaptations": one}]
    if not isinstance(many, list) or not many:
        raise ValueError(f"{side}_keal_means must be a non-empty array of KEAL means")
    out = []
    for i, means in enumerate(many):
        name = card = None
        if isinstance(means, dict):
            adaptations = means.get("adaptations")
            name, card = means.get("name"), means.get("card")
        else:
            adaptations = means
        if (
            not isinstance(adaptations, list)
            or not adaptations
            or not all(isinstance(a, str) for a in adaptations)
        ):
            raise ValueError(
                f"{side}_keal_means[{i}] needs its adaptations as an array of names"
            )
        label = str(name) if name else "-".join(_normalise(a) for a in adaptations)
        if card:
            label = f"{card}: {label}"
        out.append({"label": label, "adaptations": adaptations})
    return out


def _exec_check(params: Dict[str, Any]) -> str:
    """Execute KEAL means check tool: one KEAL means against one, or every
    attacker KEAL means against every defender KEAL means (the 2026-12-02
    extension: a question about which of several cards stands best against
    another spent a call on each of their KEAL means)."""
    try:
        attackers = _keal_means_of(params, "attacker")
        defenders = _keal_means_of(params, "defender")
        if attackers[0]["label"] is None and defenders[0]["label"] is None:
            return json.dumps(
                calculate_keal_means_total(
                    attackers[0]["adaptations"], defenders[0]["adaptations"]
                )
            )
        matchups = []
        for att in attackers:
            for dfd in defenders:
                result = calculate_keal_means_total(
                    att["adaptations"], dfd["adaptations"]
                )
                matchups.append(
                    {
                        "attacker": att["label"]
                        or "-".join(_normalise(a) for a in att["adaptations"]),
                        "defender": dfd["label"]
                        or "-".join(_normalise(a) for a in dfd["adaptations"]),
                        **result,
                    }
                )
        return json.dumps({"matchups": matchups})
    except ValueError as exc:
        return json.dumps({"error": str(exc)})


def _exec_motive_check(params: Dict[str, Any]) -> str:
    """Execute the motive check: a matchup, one motive, or all nine."""
    attacker = params.get("attacker_motive")
    defender = params.get("defender_motive")
    try:
        if attacker and defender:
            return json.dumps(
                check_motives(
                    attacker,
                    defender,
                    params.get("attacker_core_adaptation"),
                    params.get("defender_core_adaptation"),
                )
            )
        if attacker or defender:
            return json.dumps(
                {
                    "motive": motive_row(attacker or defender),
                    "next": (
                        "For what happens between two souls in a Final Blow, "
                        "call again with attacker_motive and defender_motive."
                    ),
                }
            )
        return json.dumps({"motives": [motive_row(m) for m in MOTIVES]})
    except ValueError as exc:
        return json.dumps({"error": str(exc)})


# ------------------------------------------------------------------
# Self-registration
# ------------------------------------------------------------------
def register() -> None:
    """Register archetypal interaction tools with the global registry."""
    registry = get_registry()

    registry.register(
        Tool(
            name="keal_means_check",
            description=(
                "Look up or calculate the KEAL means damage bonus.  "
                "Each KEAL means has up to 3 adaptations; every "
                "attacker type is compared against every defender type "
                "and the modifiers are summed.  For a single-pair lookup "
                "pass one-element arrays.  For several KEAL means on a "
                "side (several cards, or a card's every KEAL means) pass "
                "attacker_keal_means / defender_keal_means instead, as "
                "card_lookup gives them: every attacker KEAL means is "
                "checked against every defender KEAL means in one call."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "attacker_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of attacker KEAL means "
                            "adaptations (1-3 types)"
                        ),
                    },
                    "defender_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of defender KEAL means "
                            "adaptations (1-3 types)"
                        ),
                    },
                    "attacker_keal_means": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Instead of attacker_types: several KEAL means, "
                            "each {'card', 'name', 'adaptations'}"
                        ),
                    },
                    "defender_keal_means": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "Instead of defender_types: several KEAL means, "
                            "each {'card', 'name', 'adaptations'}"
                        ),
                    },
                },
                "required": [],
            },
            execute=_exec_check,
            notice=lambda params: "Working out the KEAL means bonus...",
        )
    )

    registry.register(
        Tool(
            name="motive_check",
            description=(
                "Look up what two souls' motives do in a Final Blow: "
                "whether the attacker adds 10 to its attack roll, and which "
                "principal effects (Society, Self, Set) count.  The attacker "
                "is the soul giving the Final Blow; the defender is the "
                "downed soul receiving it.  Give both souls' core "
                "adaptations too and the result has the whole attack roll "
                "modifier of the Final Blow.  Name one motive alone to see "
                "everything it does, or none to list all nine."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "attacker_motive": {
                        "type": "string",
                        "description": (
                            "Motive of the soul giving the Final Blow " "(e.g. 'Duty')"
                        ),
                    },
                    "defender_motive": {
                        "type": "string",
                        "description": (
                            "Motive of the downed soul receiving the Final "
                            "Blow (e.g. 'Sacrifice')"
                        ),
                    },
                    "attacker_core_adaptation": {
                        "type": "string",
                        "description": (
                            "Optional: core adaptation of the soul giving "
                            "the Final Blow (e.g. 'Avian')"
                        ),
                    },
                    "defender_core_adaptation": {
                        "type": "string",
                        "description": (
                            "Optional: core adaptation of the downed soul "
                            "(e.g. 'Angelic')"
                        ),
                    },
                },
                "required": [],
            },
            execute=_exec_motive_check,
            notice=lambda params: "Checking the motives...",
        )
    )


# Auto-register on import
register()
