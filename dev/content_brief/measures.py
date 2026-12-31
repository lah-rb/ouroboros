"""The automatic measures: what a design and a brief (or a concept) say, compared by
their words.

LEXICAL. A name is found by its spelling (an identifier's form, capitals in running
prose, an entry's id or name in the example data) and matched by its spelling. Two
names for one thing count as a drop and a new name unless they share a word, and a
plain lower-case name in prose is not seen at all. The numbers here say where to look;
the judge's reading (judge_pack.py) says what is true.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Iterator

import yaml

_IDENTIFIER = re.compile(
    r"\b(?:[a-z][a-z0-9]*(?:_[a-z0-9]+)+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b"
)
_WORD = r"[A-Z][a-z]+(?:[-'’][A-Za-z]+)*"
_CAPITALISED = re.compile(rf"\b{_WORD}(?: (?:(?:of|the) )*{_WORD})*")
#: What stands before a capital that says nothing: the start of a text or a sentence.
_SENTENCE_START = re.compile(r"(?:^|[.!?:;\n]|[-*•]|\d\.)[\s\"'“‘(\[`*]*$")
_FILE = re.compile(r"\b[\w./-]+\.(?:py|ya?ml|json|toml|txt|md|csv)\b")

#: Keys of an example entry whose value names the entry.
_ID_KEYS = ("id", "key", "slug", "code")
_NAME_KEYS = ("name", "title", "label", "display_name")

_NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
_QUANTITY = re.compile(
    rf"\b(\d+(?:\.\d+)?|{'|'.join(_NUMBER_WORDS)})[ -]([a-z]+)(?: ([a-z]+))?",
    re.IGNORECASE,
)
_NO_UNIT = frozenset(
    "a an and are as at be but by can each every for from has have in into is it its "
    "more most of on or other than that the their them these they this those to was "
    "were which who will with".split()
)


def normal(name: str) -> str:
    """The spelling two names are compared in: lower case, words split by one space."""
    split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    split = re.sub(r"['’]s\b", "", split)
    spelt = " ".join(re.findall(r"[a-z0-9]+", split.lower()))
    return spelt.removeprefix("the ")


def _singular(word: str) -> str:
    word = word.lower()
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def names_in(text: str) -> set[str]:
    """The identifiers and capitalised names of running text. A single capitalised
    word at the start of a sentence counts only if it is also written with a capital
    inside one."""
    text = _FILE.sub(" ", text)
    found = {m.group(0) for m in _IDENTIFIER.finditer(text)}
    inside: set[str] = set()
    for m in _CAPITALISED.finditer(text):
        if m.group(0) in found:
            continue
        name = re.sub(r"['’]s$", "", m.group(0))
        if _SENTENCE_START.search(text[: m.start()]):
            # The opening capital is the sentence's; what follows it is a name's.
            first, _, rest = name.partition(" ")
            if not rest:
                continue
            if first.lower() in _OPENERS or rest.startswith("the "):
                name = re.sub(r"^(?:(?:of|the) )+", "", rest)
        if name not in _NOT_NAMES:
            inside.add(name)
    return found | inside


_NOT_NAMES = frozenset({"None", "True", "False"})


_OPENERS = _NO_UNIT | frozenset(
    "all if no not one our some there we when where while you your".split()
)


def _parsed(example: str) -> Any:
    """The example data as data, or None when it does not parse (reported)."""
    try:
        return yaml.safe_load(example)
    except yaml.YAMLError:
        return None


def _entries(node: Any) -> Iterator[tuple[str, dict]]:
    """(name, fields) of every entry of example data that has a name of its own: an
    object with an id or name field, and an object with plain fields inside a mapping of
    objects, under its key."""
    if isinstance(node, list):
        for item in node:
            yield from _entries(item)
    elif isinstance(node, dict):
        for key in (*_ID_KEYS, *_NAME_KEYS):
            if isinstance(node.get(key), str):
                yield node[key], node
        for key, value in node.items():
            if _is_keyed_entry(node, value):
                yield str(key), value
            yield from _entries(value)


def _is_keyed_entry(parent: dict, value: Any) -> bool:
    return (
        isinstance(value, dict)
        and all(isinstance(v, dict) for v in parent.values())
        and any(not isinstance(v, (dict, list)) for v in value.values())
    )


def _keys(node: Any) -> Iterator[str]:
    if isinstance(node, list):
        for item in node:
            yield from _keys(item)
    elif isinstance(node, dict):
        for key, value in node.items():
            if not _is_keyed_entry(node, value):
                yield str(key)
            yield from _keys(value)


class UnreadableExample(ValueError):
    """A data file's example is there and is not data, so its identifiers are unknown."""


#: A value written as code: one lower-case word, or several joined by "_" or "-".
_CODED = re.compile(r"[a-z][a-z0-9]*(?:[_-][a-z0-9]+)*")


def _is_id_key(key: str) -> bool:
    return key in _ID_KEYS or key.endswith(("_id", "_ids"))


def _shown_name(entry: dict) -> str:
    names = (entry.get(k) for k in _NAME_KEYS)
    return next((n for n in names if isinstance(n, str)), "")


def _fixed_values(node: Any, path: str) -> Iterator[tuple[str, str, str]]:
    """(where, identifier, the name shown to a user or "") of example data, in order."""
    if isinstance(node, list):
        for item in node:
            yield from _fixed_values(item, path)
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        if _is_keyed_entry(node, value):
            where = f"{path or 'top level'}, the key of an entry"
            yield where, str(key), _shown_name(value)
            yield from _fixed_values(value, path)
            continue
        at = f"{path}.{key}" if path else str(key)
        for single in value if isinstance(value, list) else [value]:
            if key in _NAME_KEYS or isinstance(single, (dict, list, bool, type(None))):
                continue
            coded = isinstance(single, str) and _CODED.fullmatch(single)
            if coded or _is_id_key(str(key)):
                yield at, str(single), _shown_name(node) if key in _ID_KEYS else ""
        if isinstance(value, (dict, list)):
            yield from _fixed_values(value, at)


def identifier_table(design: dict) -> str:
    """The identifiers of a design's data (``routes.design_view``), by file.

    An identifier is what the example data gives as one: a key; the key of an entry in
    a mapping of entries; the value of an id field; and any other value written as code
    (`black`, `oat_biscuit`), because the program compares or looks up such a value. A
    name or title is not one, whatever its spelling. Identifiers that stand only in the
    prose of the notes or the state shapes are not found."""
    blocks = []
    for shape in design["data_shapes"]:
        if not shape["example"].strip():
            blocks.append(f"{shape['file']}\n- the design gives no example data")
            continue
        data = _parsed(shape["example"])
        if not isinstance(data, (dict, list)):
            raise UnreadableExample(f"the example of {shape['file']} is not data")
        lines = [shape["file"]]
        keys = list(dict.fromkeys(_keys(data)))
        if keys:
            lines.append("- keys: " + ", ".join(f"`{k}`" for k in keys))
        found: dict[str, list[str]] = {}
        for where, value, name in dict.fromkeys(_fixed_values(data, "")):
            shown = f"`{value}`" + (f" ({name})" if name else "")
            found.setdefault(where, []).append(shown)
        lines += [f"- {where}: {', '.join(v)}" for where, v in found.items()]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


@dataclass
class DesignNames:
    """The names a design fixes, apart from its code symbols (what its modules define
    and call, and its data keys), which a brief has no reason to repeat."""

    names: set[str]
    code_symbols: set[str]
    entries: list[tuple[str, dict]]
    unreadable_examples: list[str]


def design_names(design: dict) -> DesignNames:
    """Read from the design's stored form (``routes.design_view``)."""
    symbols: set[str] = set()
    for module in design["modules"]:
        symbols.update(module["defines"])
        for imported in module["imports_from"].values():
            symbols.update(imported)
    symbols.update(i["symbol"] for i in design["interfaces"])

    entries: list[tuple[str, dict]] = []
    unreadable = []
    for shape in design["data_shapes"]:
        if not shape["example"].strip():
            continue
        data = _parsed(shape["example"])
        if not isinstance(data, (dict, list)):
            unreadable.append(shape["file"])
            continue
        entries.extend(_entries(data))
        symbols.update(_keys(data))
        symbols.update(names_in(shape["structure"]))
    prose = [m["responsibility"] for m in design["modules"]] + [design["notes"]]
    for state in design["state_shapes"]:
        prose.append(state["structure"])
        symbols.update(re.findall(r"\w+", state["name"]))
        # `{shelf_id: int}`: a word before a colon is a key of the state.
        symbols.update(re.findall(r"(\w+)\s*:", state["structure"]))
    names = {n for n, _ in entries}
    for text in prose:
        names |= names_in(text)
    code = {normal(s) for s in symbols}

    def is_code(name: str) -> bool:
        """A code symbol, or prose about code: "Defines Tea", "Shelf Tea"."""
        spelt = normal(name)
        _, *rest = spelt.split() or [""]
        return not spelt or spelt in code or bool(rest) and set(rest) <= code

    entry_names = {n for n, _ in entries if normal(n) and normal(n) not in code}
    return DesignNames(
        names=entry_names | {n for n in names if not is_code(n)},
        code_symbols=symbols,
        entries=entries,
        unreadable_examples=unreadable,
    )


@dataclass
class NameComparison:
    """What became of the names of ``source`` in ``target``."""

    kept: list[str] = field(default_factory=list)
    renamed: list[tuple[str, str]] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)


def _alike(a: str, b: str) -> bool:
    """Two different spellings that may be one thing: a shared word of four letters or
    more, or nearly the same letters."""
    shared = {w for w in a.split() if len(w) > 3} & set(b.split())
    return bool(shared) or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def compare_names(source: set[str], text: str, others: set[str]) -> NameComparison:
    """Each name of ``source`` looked up in ``text``; one that is not there is paired
    with the most similar of ``others`` that ``source`` does not hold, if any is alike
    (a POSSIBLE rename)."""
    result = NameComparison()
    haystack = f" {normal(text)} "
    held = {normal(n) for n in source}
    free = {n: normal(n) for n in sorted(others) if normal(n) not in held}
    # One spelling once: the id `silver_needle` and the name "Silver Needle".
    for name in sorted({normal(n): n for n in sorted(source)}.values()):
        key = normal(name)
        if f" {key} " in haystack:
            result.kept.append(name)
            continue
        alike = [n for n, k in free.items() if _alike(key, k)]
        if alike:
            best = max(
                alike,
                key=lambda n: difflib.SequenceMatcher(None, key, free[n]).ratio(),
            )
            result.renamed.append((name, best))
        else:
            result.dropped.append(name)
    return result


def only_in(names: set[str], text: str) -> list[str]:
    """The names that ``text`` does not hold, one spelling each."""
    haystack = f" {normal(text)} "
    unique = {normal(n): n for n in sorted(names) if normal(n)}
    return sorted(n for k, n in unique.items() if f" {k} " not in haystack)


def quantities(text: str) -> dict[str, set[float]]:
    """{unit: the numbers stated of it}: "every 7 days" is 7 of "day"; "six leafy
    plants" is 6 of "leafy" and of "plant"."""
    out: dict[str, set[float]] = {}
    for m in _QUANTITY.finditer(text):
        raw = m.group(1).lower()
        value = float(_NUMBER_WORDS[raw] if raw in _NUMBER_WORDS else raw)
        for word in m.groups()[1:]:
            if word is None or word.lower() in _NO_UNIT:
                break
            out.setdefault(_singular(word), set()).add(value)
    return out


@dataclass(frozen=True)
class NumberDifference:
    """One quantity both texts state, with no value in common."""

    about: str
    design: list[float]
    brief: list[float]


def number_differences(design: dict, brief: str) -> list[NumberDifference]:
    """The numbers both state that differ: of an entry of the example data, a field's
    value against the numbers of the same unit in the brief's sentences on that entry;
    and of the design's prose, each unit against the same unit anywhere in the brief."""
    found = []
    sentences = re.split(r"(?<=[.!?;])\s+|\n+", brief)
    for name, fields in design_names(design).entries:
        about = " ".join(
            s for s in sentences if f" {normal(name)} " in f" {normal(s)} "
        )
        stated = quantities(about)
        for key, value in fields.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            for word in normal(key).split():
                numbers = stated.get(_singular(word))
                if numbers and float(value) not in numbers:
                    found.append(
                        NumberDifference(
                            f"{name}.{key}", [float(value)], sorted(numbers)
                        )
                    )
                    break
    prose = "\n".join(
        [m["responsibility"] for m in design["modules"]]
        + [s["structure"] for s in design["state_shapes"]]
        + [design["notes"]]
    )
    in_brief = quantities(brief)
    for unit, numbers in sorted(quantities(prose).items()):
        if unit in in_brief and not numbers & in_brief[unit]:
            found.append(
                NumberDifference(unit, sorted(numbers), sorted(in_brief[unit]))
            )
    return list({(normal(d.about), *d.design, *d.brief): d for d in found}.values())


# ── a written data file against its design's example ───────────────────


def _kind(node: Any) -> str:
    if isinstance(node, dict):
        return "map"
    if isinstance(node, list):
        return "list"
    if isinstance(node, bool):
        return "flag"
    if isinstance(node, (int, float)):
        return "number"
    return "nothing" if node is None else "text"


@dataclass(frozen=True)
class ShapeDifferences:
    """By key path (``teas[].name``): the example's keys that entries lack (how many, of
    how many), the keys the example does not have (how often), and the values of another
    kind (the example's kind, the file's). An empty value has no kind."""

    lacking: dict[str, tuple[int, int]]
    added: dict[str, int]
    kinds: dict[str, tuple[str, str]]


def _is_open_map(models: list[dict], found: list[dict], entry: bool) -> bool:
    """A map whose keys are data: entries by identifier, or plain values of one kind
    under keys that differ from one entry to the next. An ``entry`` itself (an item of a
    list or of a map by identifier) has fixed keys."""
    if any(_is_keyed_entry(m, v) for m in models for v in m.values()):
        return True
    if entry:
        return False
    values = [v for m in models for v in m.values()]
    plain = {_kind(v) for v in values} - {"nothing"}
    vary = len({frozenset(f) for f in found}) > 1
    return vary and len(plain) == 1 and not plain & {"map", "list"}


def shape_differences(example: Any, data: Any) -> ShapeDifferences:
    """What cannot be told from one example: whether a lacking key is optional, and
    whether a map with the same keys in every entry was meant to be open. Both are
    listed as differences."""
    out = ShapeDifferences({}, {}, {})

    def compare(models: list, found: list, path: str) -> None:
        wanted = {_kind(m) for m in models} - {"nothing"}
        for node in found:
            if wanted and _kind(node) not in wanted | {"nothing"}:
                out.kinds.setdefault(
                    path or "top level", ("/".join(sorted(wanted)), _kind(node))
                )
        model_items = [i for m in models if isinstance(m, list) for i in m]
        if model_items:
            items = [i for f in found if isinstance(f, list) for i in f]
            compare(model_items, items, f"{path}[]")
        model_maps = [m for m in models if isinstance(m, dict) and m]
        maps = [f for f in found if isinstance(f, dict)]
        if not model_maps or not maps:
            return
        if _is_open_map(model_maps, maps, path.endswith(("[]", ".*"))):
            values = [v for m in model_maps for v in m.values()]
            compare(values, [v for f in maps for v in f.values()], f"{path}.*")
            return
        prefix = f"{path}." if path else ""
        known = dict.fromkeys(str(k) for m in model_maps for k in m)
        for key in known:
            having = [f for f in maps if key in {str(k) for k in f}]
            if len(having) < len(maps):
                out.lacking[prefix + key] = (len(maps) - len(having), len(maps))

            def at(nodes: list[dict]) -> list:
                return [v for n in nodes for k, v in n.items() if str(k) == key]

            compare(at(model_maps), at(having), prefix + key)
        for f in maps:
            for key in map(str, f):
                if key not in known:
                    out.added[prefix + key] = out.added.get(prefix + key, 0) + 1

    compare([example], [data], "")
    return out


def _identifiers(data: Any) -> list[str]:
    """The entries' keys and the id fields' values of parsed data, in order."""
    return list(
        dict.fromkeys(
            value
            for where, value, _ in _fixed_values(data, "")
            if where.endswith("the key of an entry") or _is_id_key(where.split(".")[-1])
        )
    )


def _atoms(node: Any) -> Iterator[str]:
    """Every key and every plain value of parsed data, as text."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _atoms(value)
    elif isinstance(node, list):
        for item in node:
            yield from _atoms(item)
    elif node is not None:
        yield str(node)


def identifier_use(example: Any, data: Any) -> NameComparison:
    """What became of the example's identifiers in a file: there letter for letter, not
    there while the file has a new one that resembles it, or not there at all."""
    there = set(_atoms(data))
    fixed = _identifiers(example)
    free = [i for i in _identifiers(data) if i not in fixed]
    result = NameComparison()
    for name in fixed:
        if name in there:
            result.kept.append(name)
            continue
        alike = [n for n in free if _alike(normal(name), normal(n))]
        if alike:
            best = max(
                alike,
                key=lambda n: difflib.SequenceMatcher(None, name, n).ratio(),
            )
            result.renamed.append((name, best))
        else:
            result.dropped.append(name)
    return result


def declined_in(
    declined: list[str], kept: list[str], text: str
) -> tuple[dict[str, list[str]], list[str]]:
    """({a declined idea: its names found in ``text``}, the ideas that cannot be looked
    for). An idea is looked for by the names in it that no ``kept`` text has: most declined
    ideas are a behaviour of an entry that stays, and have no such name."""
    known = f" {' | '.join(map(normal, kept))} "
    haystack = f" {normal(text)} "
    found, blind = {}, []
    for idea in declined:
        own = sorted(n for n in names_in(idea) if f" {normal(n)} " not in known)
        if not own:
            blind.append(idea)
        hits = [n for n in own if f" {normal(n)} " in haystack]
        if hits:
            found[idea] = hits
    return found, blind


def entry_count(data: Any) -> int:
    return len({id(fields) for _, fields in _entries(data)})


def text_words(data: Any) -> int:
    """The words of a file's values, without its keys."""
    if isinstance(data, dict):
        return sum(text_words(v) for v in data.values())
    if isinstance(data, list):
        return sum(text_words(v) for v in data)
    return words(data) if isinstance(data, str) else 0


def words(text: str) -> int:
    return len(text.split())
