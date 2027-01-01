"""The charters a mission has stored: what each cost, and how alike a goal's are."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from statistics import median, quantiles

from dev.guidance_replay.stored import Charter

#: The words in a row that count as one phrase.
PHRASE = 5


def _shared(old: Sequence[Hashable], new: Sequence[Hashable]) -> float:
    """The share of ``new``'s items that ``old`` has too, each matched once."""
    return (Counter(new) & Counter(old)).total() / len(new) if new else 0.0


def shared_lines(old: str, new: str) -> float:
    """The share of the new charter's lines that the old one had, spaces aside."""

    def lines(text: str) -> list[str]:
        return [" ".join(line.split()) for line in text.splitlines() if line.strip()]

    return _shared(lines(old), lines(new))


def shared_phrases(old: str, new: str) -> float:
    """The same for its phrases of five words: a line with one word changed is a new
    line, and most of its phrases are still the old ones."""

    def phrases(text: str) -> list[tuple[str, ...]]:
        words = text.lower().split()
        return [tuple(words[i : i + PHRASE]) for i in range(len(words) - PHRASE + 1)]

    return _shared(phrases(old), phrases(new))


def _spread(shares: Sequence[float]) -> str:
    low, _, high = quantiles(shares, n=4) if len(shares) > 1 else [shares[0]] * 3
    return (
        f"median {median(shares):.0%}, middle half {max(0, low):.0%} to "
        f"{min(1, high):.0%}, from {min(shares):.0%} to {max(shares):.0%}"
    ).replace("%", " %")


def about(charters: Sequence[Charter]) -> str:
    """What the charters of a stored run cost and how much of each was there before."""
    written = [c for c in charters if c.text and c.written]
    guided = [c for c in written if c.guided]
    lines = []
    for name, group in (("with guidance", guided), ("all", written)):
        if not group:
            continue
        efforts = Counter(c.effort for c in group)
        said = ", ".join(
            f"effort {e}" + (f" ({n})" if len(efforts) > 1 else "")
            for e, n in efforts.most_common()
        )
        lines.append(
            f"charters {name}, {len(group)}: a median of "
            f"{median(c.written for c in group):,.0f} tokens: "
            f"{median(c.reasoning for c in group):,.0f} of reasoning and "
            f"{median(c.written - c.reasoning for c in group):,.0f} of the charter's own "
            f"text (each its own median); reasoning is "
            f"{sum(c.reasoning for c in group) / sum(c.written for c in group):.0%} of "
            f"all they wrote; {said}"
        )
    of_goal: dict[str, list[Charter]] = defaultdict(list)
    for charter in written:
        of_goal[charter.goal_id].append(charter)
    pairs = [(a, b) for got in of_goal.values() for a, b in zip(got, got[1:])]
    if pairs:
        lines.append(
            f"a goal's charter against its charter before, {len(pairs)} pairs of "
            f"{sum(len(g) > 1 for g in of_goal.values())} goals, the share of the new one "
            "that the old one had (higher: more repeated work):"
        )
        for name, share in (("lines", shared_lines), ("phrases", shared_phrases)):
            shares = [share(a.text, b.text) for a, b in pairs]
            lines.append(f"  {name + ':':9}{_spread(shares)}")
    return "\n".join(lines)
