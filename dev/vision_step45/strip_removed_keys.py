#!/usr/bin/env python3
"""Strip the model keys vision step 5 removed from LLMVP configs (2026-12-21).

Vision step 5 (branch vision-private-path-removal) removed the private vision path
and, with it, four things a config could state under `model:`. Since then the
loader refuses each by name (core/config.py, REMOVED_VISION_KEYS):

  vision_batched                    the projector (mmproj_path) is the one switch
  vision_n_ctx                      the private context's window
  vision_pool_size                  the private contexts' count
  vision_first_request_bytes.private
                                    the private path's first-request figure

The config branches of steps 4 (vision-configs-mac, vision-configs-3060) were
written while those keys were live. Run this after merging them and the removal
branch; it strips the keys mechanically and keeps everything else:

  * a removed key's line goes, with its inline comment;
  * the comment block ATTACHED above it (the comment lines directly above, at the
    key's indentation, up to a blank or a non-comment line) goes ONLY when its
    first line is one of KEY_ONLY_COMMENTS, the blocks read on those branches
    that explain nothing but the removed key. Every other block is kept, and
    listed for review: such blocks describe the projector, the gating, the
    seats or a measurement, and stay true or need a human's edit, not a
    script's;
  * vision_first_request_bytes loses its `private` member, in flow form
    (`{batched: {...}, private: {...}}` -> `{batched: {...}}`) or block form;
    a figure left with no member becomes `null`, NOT absent, so a variant still
    overrides its parent's figure (absent, it would inherit another machine's).

Only the `model:` section is touched, and only keys at its own indentation. Every
config under llmvp/configs/ is read except archive/ (records kept as they ran:
the loader refuses them by name) and reference.yaml (the documentation, already
edited by hand). After stripping, every comment line that still names a removed
key, the private path, a fallback or the routing fix is listed for each config
the run changed, so the text that has become history can be checked by a person.

    cd <repo> && python dev/vision_step45/strip_removed_keys.py --check   # report only
    cd <repo> && python dev/vision_step45/strip_removed_keys.py           # strip
    cd <repo>/llmvp && PYTHONPATH=$PWD .venv/bin/python \\
        ../dev/vision_step45/strip_removed_keys.py --validate             # strip, then load

--check exits 1 when anything would change. --validate loads every config the
run changed through LLMVP's own loader (run it from llmvp/ with its venv) and
exits 1 if any is refused. Needs PyYAML (LLMVP's venv has it).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "llmvp" / "configs"

#: The model keys that went whole: their line goes.
REMOVED_KEYS = ("vision_batched", "vision_n_ctx", "vision_pool_size")
#: The figure whose `private` member went.
FIGURE = "vision_first_request_bytes"
PRIVATE = "private"
#: What a comment written while the private path was live may still say: a
#: removed key's name, the private path, its fallback, the routing fix of step
#: 4. Listed for the configs a run changes.
MENTIONS = re.compile(
    r"\b(vision_batched|vision_n_ctx|vision_pool_size)\b(?!_)"
    r"|private (path|vision|context)|fallback|routing fix",
    re.I,
)

#: First line (stripped) of each attached comment block that explains ONLY its
#: removed key, read on the config branches of 2026-12-21: the block goes with
#: the key. Any other block attached to a removed key is kept and listed.
KEY_ONLY_COMMENTS = {
    # vision-configs-mac 15c31289, qwen3.8-27b-cuda.yaml, above `vision_batched: false`
    "# Nor the base's batched vision (the Mac's, since 2026-12-21): with no "
    "projector there is no image to serve,": "qwen3.8-27b-cuda: why it stated false",
    # vision-configs-mac 15c31289, qwen3.8-27b-cuda-translate.yaml, above
    # `vision_batched: false` (the removal branch rewrote this file: its
    # projector went, so a merge keeps that branch's file and this is moot)
    "# Not the base's batched vision (the Mac's, since 2026-12-21) yet: the "
    "batched path has not been gated on": "qwen3.8-27b-cuda-translate: why it stated false",
}

_TOP = re.compile(r"^([A-Za-z_][^:#]*):")  # a top-level key
_MODEL = re.compile(r"^model:\s*(#.*)?$")
_MODEL_KEY = re.compile(r"^  ([A-Za-z_][A-Za-z0-9_]*):(.*)$")  # a key of `model:`


@dataclass
class Change:
    line: int  # 1-based, in the file as read
    before: str
    after: str | None  # None: the line went


@dataclass
class Report:
    path: Path
    changes: list = field(default_factory=list)
    kept_comments: list = field(
        default_factory=list
    )  # (key, first line no., first line)
    mentions: list = field(default_factory=list)  # (line no. after, text)

    @property
    def changed(self) -> bool:
        return bool(self.changes)


def _split_inline_comment(text: str) -> tuple[str, str]:
    """(value, `  # comment` or ""): a `#` after whitespace, outside quotes and
    braces, starts a YAML comment."""
    depth, quote = 0, None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "#" and depth == 0 and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip(), "  " + text[i:].rstrip()
    return text.rstrip(), ""


def _flow(value) -> str:
    """A figure in the configs' own flow form: {batched: {0: 1, 1: 2}}."""
    if value is None:
        return "null"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_flow(v)}" for k, v in value.items()) + "}"
    return str(value)


def _model_span(lines: list[str]) -> tuple[int, int] | None:
    """[start, end) of the `model:` section's body, or None."""
    start = None
    for i, line in enumerate(lines):
        m = _TOP.match(line)
        if m is None:
            continue
        if start is not None:
            return start, i
        if _MODEL.match(line):
            start = i + 1
    return (start, len(lines)) if start is not None else None


def _attached_comment(lines: list[str], at: int) -> tuple[int, int]:
    """[start, at): the comment lines directly above line ``at`` at a model
    key's indentation, up to a blank or any other line."""
    start = at
    while start > 0 and lines[start - 1].startswith("  #"):
        start -= 1
    return start, at


def strip(path: Path) -> tuple[list[str], Report]:
    """The stripped lines of ``path`` and what was done (nothing written)."""
    text = path.read_text()
    lines = text.splitlines()
    report = Report(path)
    span = _model_span(lines)
    if span is None:
        return lines, report
    lo, hi = span
    drop: set = set()  # indices that go
    replace: dict = {}  # index -> new line
    i = lo
    while i < hi:
        m = _MODEL_KEY.match(lines[i])
        if m is None:
            i += 1
            continue
        key, rest = m.group(1), m.group(2)
        # the key's block: the deeper-indented lines right below it
        end = i + 1
        while end < hi and lines[end].startswith("   ") and lines[end].strip():
            end += 1
        if key in REMOVED_KEYS:
            drop.update(range(i, end))
            c0, c1 = _attached_comment(lines, i)
            if c0 < c1:
                first = lines[c0].strip()
                if first in KEY_ONLY_COMMENTS:
                    drop.update(range(c0, c1))
                else:
                    report.kept_comments.append((key, c0 + 1, first))
        elif key == FIGURE:
            value, comment = _split_inline_comment(rest.strip())
            if value:  # flow form (or a scalar)
                figure = yaml.safe_load(value)
                if isinstance(figure, dict) and PRIVATE in figure:
                    figure = {k: v for k, v in figure.items() if k != PRIVATE}
                    new = f"  {FIGURE}: {_flow(figure or None)}{comment}"
                    replace[i] = new
            else:  # block form: members at a deeper indentation
                members = [
                    j
                    for j in range(i + 1, end)
                    if re.match(r"^    [A-Za-z_]+:", lines[j])
                ]
                kept_members = 0
                for n, j in enumerate(members):
                    stop = members[n + 1] if n + 1 < len(members) else end
                    if lines[j].strip().startswith(f"{PRIVATE}:"):
                        drop.update(range(j, stop))
                    else:
                        kept_members += 1
                if members and not kept_members:
                    replace[i] = f"  {FIGURE}: null{comment}"
        i = end
    out: list = []
    for j, line in enumerate(lines):
        if j in drop:
            report.changes.append(Change(j + 1, line, None))
            continue
        if j in replace:
            report.changes.append(Change(j + 1, line, replace[j]))
            out.append(replace[j])
            continue
        out.append(line)
    if report.changed:
        for n, line in enumerate(out, start=1):
            if line.lstrip().startswith("#") and MENTIONS.search(line):
                report.mentions.append((n, line.strip()))
    return out, report


def targets(paths: list[str]) -> list[Path]:
    if paths:
        return [Path(p).resolve() for p in paths]
    out = []
    for path in sorted(CONFIGS.rglob("*.yaml")):
        rel = path.relative_to(CONFIGS)
        if rel.parts[0] == "archive" or rel.name == "reference.yaml":
            continue
        out.append(path)
    return out


def validate(paths: list[Path]) -> list[str]:
    """Load each config through LLMVP's own loader: the refusals, by config."""
    import logging

    import core.config as C

    failures = []
    for path in paths:
        try:
            raw, _base, _over = C._resolve_raw_config(
                path, logging.getLogger("strip"), root=C.CONFIGS_DIR
            )
            if "provider" not in raw:
                C._build_config(raw)
        except Exception as exc:  # noqa: BLE001 -- reported, the run fails
            failures.append(f"{path}: {str(exc).splitlines()[0][:300]}")
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="*", help="configs (default: every live config)")
    ap.add_argument("--check", action="store_true", help="report, write nothing")
    ap.add_argument(
        "--validate",
        action="store_true",
        help="load every changed config through LLMVP's loader (run from llmvp/)",
    )
    a = ap.parse_args(argv)
    changed: list = []
    for path in targets(a.paths):
        lines, report = strip(path)
        try:
            shown = path.relative_to(REPO)
        except ValueError:
            shown = path
        if report.changed:
            changed.append(path)
            print(f"{shown}:")
            for c in report.changes:
                if c.after is None:
                    print(f"  -{c.line}: {c.before.strip()}")
                else:
                    print(f"  ~{c.line}: {c.before.strip()}  ->  {c.after.strip()}")
            if not a.check:
                path.write_text("\n".join(lines) + "\n")
        for key, n, first in report.kept_comments:
            print(f"  kept the comment above {key} at line {n} (review): {first[:100]}")
        for n, line in report.mentions:
            print(f"  {shown}:{n} comment to review: {line[:110]}")
    print(f"{len(changed)} config(s) {'would change' if a.check else 'changed'}")
    if a.check:
        return 1 if changed else 0
    if a.validate and changed:
        failures = validate(changed)
        for line in failures:
            print(f"REFUSED {line}")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
