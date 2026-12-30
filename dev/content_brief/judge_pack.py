"""The blind reading pack of a run, and the count of its verdicts.

A pack holds one file per question and names no route, model or sample. What each item
is stands in the key, which is written outside the pack. A route A brief's proposals
are left out: they are not part of what an author would be told is decided.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from enum import Enum
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as student_t

from dev.content_brief import measures
from dev.content_brief.routes import (
    Arm,
    ArmReading,
    Cell,
    Decision,
    RouteError,
    Store,
    design_text,
    read_arm,
    write_json,
)
from dev.content_brief.texts import (
    JUDGE_AUDIT,
    JUDGE_DESIGN,
    JUDGE_README,
    JUDGE_RICHNESS,
    fill,
)


class Kind(str, Enum):
    RICHNESS = "richness"
    DESIGN = "design"
    AUDIT = "audit"


class Verdict(str, Enum):
    FIRST = "1"
    SECOND = "2"
    LEVEL = "level"


class Place(str, Enum):
    CONTRADICTION = "contradiction"
    UNOWNED = "unowned"
    DISPLAY_NAME = "display_name"
    DECLINED = "declined"


#: The kinds that count as an inconsistency. A second display name is what route A
#: invites, and a declined idea is one the design has answered: both are counted apart.
COUNTED = (Place.CONTRADICTION, Place.UNOWNED)

#: The comparisons, each read as the first arm against the second.
RICHNESS_PAIRS = (
    (Arm.ROUTE_A, Arm.TODAY),
    (Arm.ROUTE_B, Arm.TODAY),
    (Arm.ROUTE_A, Arm.ROUTE_B),
)
DESIGN_PAIRS = ((Arm.ROUTE_B, Arm.TODAY),)


# ── pairs ─────────────────────────────────────────────────────────────


def _brief_by_file(reading: ArmReading) -> str:
    if reading.brief is None:
        return reading.content
    return "\n\n".join(f"For {p}:\n{text}" for p, text in reading.brief.briefs.items())


def _declined(reading: ArmReading) -> str:
    lines = [
        f"- {d.idea}: {d.reason}"
        for d in reading.decisions or []
        if d.decision is Decision.DECLINED
    ]
    return "\n".join(lines) or "(none)"


def _cell_items(
    cell: Cell, objective: str, arms: dict[Arm, ArmReading], rng: random.Random
) -> list[tuple[dict, str, dict]]:
    """(key entry, item template, its texts) of every question a cell gives."""
    items = []
    where = {"label": cell.label, "objective": cell.objective, "sample": cell.sample}

    def words(arm: Arm) -> dict:
        reading = arms[arm]
        return {
            "content": measures.words(reading.content),
            "design": measures.words(design_text(reading.arch)),
        }

    for kind, template, pairs in (
        (Kind.RICHNESS, JUDGE_RICHNESS, RICHNESS_PAIRS),
        (Kind.DESIGN, JUDGE_DESIGN, DESIGN_PAIRS),
    ):
        for pair in pairs:
            if any(arm not in arms for arm in pair):
                continue
            first, second = rng.sample(pair, 2)

            def text(arm: Arm) -> str:
                reading = arms[arm]
                if kind is Kind.DESIGN:
                    return design_text(reading.arch)
                return reading.content

            entry = {
                "kind": kind.value,
                **where,
                "sides": {"1": first.value, "2": second.value},
            }
            texts = {
                "OBJECTIVE": objective,
                "FIRST": text(first),
                "SECOND": text(second),
            }
            items.append((entry, template, texts))
    for arm, reading in arms.items():
        entry = {
            "kind": Kind.AUDIT.value,
            **where,
            "arm": arm.value,
            "words": words(arm),
        }
        texts = {
            "OBJECTIVE": objective,
            "DESIGN": design_text(reading.arch),
            "DECLINED": _declined(reading),
            "BRIEF": _brief_by_file(reading),
        }
        items.append((entry, JUDGE_AUDIT, texts))
    return items


async def write_pack(store: Store, pack: Path, key: Path, seed: int) -> str:
    pack, key = pack.expanduser().resolve(), key.expanduser().resolve()
    if key.is_relative_to(pack):
        raise RouteError(f"the key {key} would be inside the pack")
    if pack.exists() and any(pack.iterdir()):
        raise RouteError(f"{pack} is not empty")
    if key.exists():
        raise RouteError(f"{key} exists")
    rng = random.Random(seed)
    items, left_out = [], []
    for cell in store.cells():
        arms = {}
        for arm in Arm:
            reading = await read_arm(store, cell, arm)
            if reading.unusable:
                left_out.append(
                    {
                        "label": cell.label,
                        "cell": str(cell),
                        "arm": arm.value,
                        "why": reading.unusable,
                    }
                )
            else:
                arms[arm] = reading
        items += _cell_items(cell, store.objective(cell.objective), arms, rng)
    if not items:
        raise RouteError("no sample can be judged")
    rng.shuffle(items)
    (pack / "items").mkdir(parents=True)
    (pack / "verdicts").mkdir()
    (pack / "README.md").write_text(JUDGE_README)
    entries = []
    for number, (entry, template, texts) in enumerate(items, 1):
        item_id = f"q{number:03d}"
        (pack / "items" / f"{item_id}.md").write_text(
            fill(template, ID=item_id, **texts)
        )
        entries.append({"id": item_id, **entry})
    write_json(key, {"seed": seed, "items": entries, "left_out": left_out})
    kinds = Counter(e["kind"] for e in entries)
    lines = [
        f"{len(entries)} items: " + ", ".join(f"{n} {k}" for k, n in kinds.items())
    ]
    lines += [f"left out: {x['cell']} {x['arm']}: {x['why']}" for x in left_out]
    return "\n".join(lines)


# ── tally ─────────────────────────────────────────────────────────────


def wilson(wins: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The 95 % Wilson interval of a share; (0, 1) with nothing to go on."""
    if n == 0:
        return 0.0, 1.0
    share, z2 = wins / n, z * z
    middle = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(share * (1 - share) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, middle - half), min(1.0, middle + half)


def sign_test(wins: int, losses: int) -> float:
    """The exact two-sided sign test's p; levels are not in it."""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def mean_interval(values: list[float]) -> tuple[float, float, float]:
    """The mean and its 95 % t interval; infinite with one value."""
    m = mean(values)
    if len(values) < 2:
        return m, -math.inf, math.inf
    half = float(student_t.ppf(0.975, len(values) - 1)) * stdev(values)
    half /= math.sqrt(len(values))
    return m, m - half, m + half


def _read_verdict(path: Path, entry: dict) -> Verdict | Counter:
    """A pair's verdict, or an audit's places by kind. Raises RouteError on anything
    the item did not offer."""
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise RouteError(f"{path.name} is not JSON: {e}") from e
    if not isinstance(data, dict) or data.get("id") != entry["id"]:
        raise RouteError(f"{path.name} does not answer {entry['id']}")
    if entry["kind"] != Kind.AUDIT.value:
        try:
            return Verdict(data.get("verdict"))
        except ValueError as e:
            raise RouteError(f"{path.name}: {e}") from e
    places = data.get("places")
    if not isinstance(places, list) or data.get("count") != len(places):
        raise RouteError(f"{path.name}: `count` is not the length of `places`")
    try:
        return Counter(Place(p["kind"]) for p in places)
    except (KeyError, TypeError, ValueError) as e:
        raise RouteError(f"{path.name}: a place of no known kind: {e!r}") from e


def read_verdicts(key: dict, directory: Path) -> dict[str, Verdict | Counter]:
    entries = {e["id"]: e for e in key["items"]}
    files = {p.stem: p for p in directory.iterdir()}
    unknown = sorted(p.name for p in files.values() if p.stem not in entries)
    unknown += sorted(p.name for p in files.values() if p.suffix != ".json")
    missing = sorted(set(entries) - set(files))
    if unknown or missing:
        raise RouteError(
            f"verdicts of no item: {unknown or 'none'}; items with no verdict: "
            f"{missing or 'none'}"
        )
    return {i: _read_verdict(files[i], e) for i, e in entries.items()}


def tally(key_path: Path, directory: Path) -> str:
    if not directory.is_dir():
        raise RouteError(f"{directory} is not a directory")
    key = json.loads(key_path.read_text())
    verdicts = read_verdicts(key, directory)
    order = {
        frozenset(a.value for a in pair): pair
        for pair in (*RICHNESS_PAIRS, *DESIGN_PAIRS)
    }
    won: dict[tuple, Counter] = defaultdict(Counter)
    audits: dict[tuple, dict[tuple, dict]] = defaultdict(dict)
    for e in key["items"]:
        verdict = verdicts[e["id"]]
        if e["kind"] == Kind.AUDIT.value:
            cell = (e["objective"], e["sample"])
            audits[e["label"], Arm(e["arm"])][cell] = {
                "counted": sum(verdict[p] for p in COUNTED),
                "places": verdict,
                "words": e["words"],
            }
            continue
        arm, other = order[frozenset(e["sides"].values())]
        if verdict is Verdict.LEVEL:
            result = "level"
        else:
            result = "win" if e["sides"][verdict.value] == arm.value else "loss"
        won[e["label"], e["kind"], arm, other][result] += 1

    lines = []
    for (label, kind, arm, other), c in sorted(won.items()):
        w, lost, level = c["win"], c["loss"], c["level"]
        low, high = wilson(w, w + lost)
        lines.append(
            f"{label}  {kind}: {arm.value} against {other.value}: {w} won, {lost} lost,"
            f" {level} level; of the decided {low:.0%} to {high:.0%} (95 % Wilson),"
            f" sign test p = {sign_test(w, lost):.3f}"
        )
    lines.append("")
    for (label, arm), cells in sorted(audits.items()):
        m, low, high = mean_interval([c["counted"] for c in cells.values()])
        each = {p: mean(c["places"][p] for c in cells.values()) for p in Place}
        lines.append(
            f"{label}  {arm.value}: {m:.2f} inconsistencies a sample"
            f" ({low:.2f} to {high:.2f}, n = {len(cells)}): "
            + ", ".join(f"{p.value} {each[p]:.2f}" for p in COUNTED)
            + "; counted apart: "
            + ", ".join(f"{p.value} {each[p]:.2f}" for p in Place if p not in COUNTED)
        )
        lines.append(
            f"{'':{len(label)}}  {'':{len(arm.value)}}  words:"
            f" content {mean(c['words']['content'] for c in cells.values()):.0f},"
            f" design {mean(c['words']['design'] for c in cells.values()):.0f}"
        )
        today = audits.get((label, Arm.TODAY), {})
        shared = sorted(set(cells) & set(today))
        if arm is not Arm.TODAY and shared:
            m, low, high = mean_interval(
                [cells[c]["counted"] - today[c]["counted"] for c in shared]
            )
            lines.append(
                f"{'':{len(label)}}  {'':{len(arm.value)}}  minus today, same sample:"
                f" {m:+.2f} ({low:+.2f} to {high:+.2f}, n = {len(shared)})"
            )
    lines += [
        f"not judged: {x['cell']} {x['arm']}: {x['why']}" for x in key["left_out"]
    ]
    return "\n".join(lines)
