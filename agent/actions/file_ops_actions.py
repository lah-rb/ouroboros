"""file_ops actions — the one write path for model-authored edits.

``write_edit`` writes every edit a model authored, whole files and splices
alike, through a table of guards per edit kind (``EDIT_GUARDS``): the
repair-mission path policy, elision on the authored text, retention for
whole-file writes, and the kind's syntax check. Its callers:
- ``guarded_write_file``, the whole-file entry: the rewrite /
  integrate_modules / refactor flows via ``action_apply_multi_file_changes``
  (the multi-file front door — parse a ``=== FILE: ===`` blob, write each
  block), the batch, session and swarm structural writers and the authored
  regression test;
- the four splice writers: ast_actions' symbol rewrite (write_patched_file)
  and insert (insert_new_symbol), frame_actions' frame splice, and
  data_ops_actions' data ops.
"""

from __future__ import annotations

import configparser
import logging
import os
import re
import tomllib
from dataclasses import dataclass
from typing import Any


from agent.markdown_fence import parse_file_blocks
from agent.models import StepInput, StepOutput

logger = logging.getLogger(__name__)


# ── Scaffolding parse floor ───────────────────────────────────────────
# Repo scaffolding (pyproject/tox/package.json/…) is load-bearing for
# graders and toolchains: an edit that leaves it syntactically invalid
# kills every downstream `pip install` / build (the swe-bench-fsspec
# parse_error — an invalid pyproject.toml at line 56 broke the grader's
# install). Deterministic floor: content written to a parseable config
# format must parse. Fail-safe: if the EXISTING file already doesn't
# parse (a templated yaml, a jinja config), the floor stands down — we
# only refuse to make a parseable file unparseable (or to create a new
# unparseable one).


def _parse_config(path: str, content: str) -> str | None:
    """Parse `content` per the file's format. Returns an error string, or
    None when it parses / the format isn't one we validate."""
    from agent.data_trace import DATA_EXTS, parse_data
    from agent.languages import ext_of

    name = os.path.basename(path).lower()
    ext = ext_of(name)
    if ext in DATA_EXTS:
        return parse_data(ext, content)[1] or None
    if ext == "ini" or name == "setup.cfg":
        try:
            configparser.ConfigParser().read_string(content)
        except Exception as e:
            return f"{type(e).__name__}: {e}"
    return None


# One prefix, applied once. Callers that want to name the file themselves must
# not add their own — the gate did, and shipped "pyproject.toml: pyproject.toml
# optional-dependencies…" to a model as its repair brief.
_MANIFEST_DEFECT = "pyproject.toml "


def _not_pep508(entries: Any) -> str | None:
    """The first entry that is not a valid PEP 508 requirement, quoted; else None.

    SHAPE IS NOT THE BAR EITHER. The check below used to stop at "each extras
    group must be a LIST", and that sentence went to the model as its brief.
    It complied exactly — `pytest = "^7.4"` became `pytest = ["^7.4"]` — which
    is a list, passes the shape check, and still stops `uv` dead:

        configuration error: `project.optional-dependencies.pytest[0]`
        must be pep508.  GIVEN VALUE: "^7.4"

    A necessary condition stated as if it were sufficient is an instruction to
    do the minimum. Validate the CONTENTS, and say the whole rule in the
    message, with an example that is itself a repair.
    """
    from packaging.requirements import InvalidRequirement, Requirement

    if not isinstance(entries, list):
        return None  # the shape checks own this case
    for e in entries:
        if not isinstance(e, str):
            return repr(e)
        try:
            Requirement(e)
        except InvalidRequirement:
            return f'"{e}"'
    return None


def _suggest_req(name: str, version: Any) -> str:
    """A copyable PEP 508 requirement for a mangled `name = "version"` pair.

    Poetry's `^7.4` / `~=7.4` / bare `7.4` all mean "this version or near it",
    and the caret's exact upper bound does not survive translation — so the
    suggestion uses `>=`, which is what a PEP 621 manifest would have said
    anyway. Falls back to the bare name when the value is not a version.
    """
    v = str(version).strip().lstrip("^~=<> ").strip('"')
    return f'"{name}>={v}"' if re.match(r"^\d[\w.\-+!]*$", v) else f'"{name}"'


def _defect_root_scalars(doc: dict) -> str | None:
    """Top-level keys must be tables. PEP 621 defines no scalar at the root."""
    scalars = [k for k, v in doc.items() if not isinstance(v, dict)]
    if not scalars:
        return None
    return _MANIFEST_DEFECT + (
        f"has top-level key(s) {', '.join(sorted(scalars))} — "
        f"PEP 621 defines only tables at the root ([project], [tool], "
        f"[build-system]). A dependency belongs in [project] dependencies "
        f"or optional-dependencies, not as a bare key."
    )


def _defect_dependencies(doc: dict) -> str | None:
    project = doc.get("project")
    if project is not None and not isinstance(project, dict):
        return _MANIFEST_DEFECT + "[project] is not a table"
    deps = (project or {}).get("dependencies")
    if deps is None:
        return None
    if not isinstance(deps, list):
        return _MANIFEST_DEFECT + (
            "[project] dependencies must be a list of PEP 508 requirement "
            'strings, e.g. dependencies = ["pytest>=7.4"].'
        )
    if bad := _not_pep508(deps):
        return _MANIFEST_DEFECT + (
            f"[project] dependencies contains {bad} which is not a PEP 508 "
            f"requirement. Write the package NAME with its version specifier "
            f'as one string, e.g. "pytest>=7.4" — not a bare version, and not '
            f"Poetry's caret syntax."
        )
    return None


def _defect_extras(doc: dict) -> str | None:
    """THE SHAPE THAT ACTUALLY SHIPPED. A bare `pytest = "^7.4"` appended to the
    file does NOT become a top-level key — TOML folds a trailing key into the
    LAST OPEN TABLE, so it landed inside [project.optional-dependencies] as an
    extras group named "pytest" whose value is a string. PEP 621 says every
    extras value is a LIST of requirement strings, and every entry in that list
    is a requirement — both halves are checkable exactly, and checking only the
    first half is what produced `pytest = ["^7.4"]`."""
    project = doc.get("project")
    extras = (
        (project or {}).get("optional-dependencies")
        if isinstance(project, dict)
        else None
    )
    if extras is None:
        return None
    if not isinstance(extras, dict):
        return _MANIFEST_DEFECT + "[project.optional-dependencies] must be a table"
    scalar = sorted(k for k, v in extras.items() if not isinstance(v, list))
    if scalar:
        # Spell the repair out with the OFFENDING name in it. The generic form
        # ("each group must be a list") is what produced `pytest = ["^7.4"]` —
        # technically compliant, still broken.
        g = scalar[0]
        return _MANIFEST_DEFECT + (
            f"optional-dependencies group(s) {', '.join(scalar)} map to a "
            f"scalar. Each group must be a list of PEP 508 requirement "
            f'strings, e.g. dev = ["ruff>=0.4.0"]. A bare '
            f'`name = "version"` line appended to the file lands here and '
            f"declares an extra named after the package instead of the "
            f"dependency. If {g} is meant to be a dependency, DELETE the "
            f"{g} group and add {_suggest_req(g, extras[g])} to [project] "
            f"dependencies — do not merely wrap the version in a list."
        )
    for group in sorted(extras):
        if bad := _not_pep508(extras[group]):
            return _MANIFEST_DEFECT + (
                f"optional-dependencies group {group} contains {bad} which "
                f"is not a PEP 508 requirement. Each entry is a package "
                f'NAME with its specifier, e.g. "pytest>=7.4". A group '
                f"named after a package whose only entry is a bare version "
                f"is a mangled dependency: DELETE the {group} group and add "
                f"{_suggest_req(group, (extras[group] or [''])[0])} to "
                f"[project] dependencies."
            )
    return None


def _defect_build_system(doc: dict) -> str | None:
    """[build-system] has a tiny fixed schema (PEP 517/518), so an unknown key
    there is unambiguous. It is also a common landing spot: TOML folds a
    trailing appended key into the LAST OPEN TABLE, and build-system is
    conventionally last in the file."""
    bs = doc.get("build-system")
    if not isinstance(bs, dict):
        return None
    unknown = sorted(set(bs) - {"requires", "build-backend", "backend-path"})
    if not unknown:
        return None
    return _MANIFEST_DEFECT + (
        f"[build-system] has unknown key(s) "
        f"{', '.join(unknown)} — PEP 518 defines only requires, "
        f'build-backend and backend-path. A bare `name = "version"` '
        f"line appended to the file lands in whichever table is last, "
        f"which declares nothing."
    )


def _defect_poetry_hybrid(doc: dict) -> str | None:
    if "project" not in doc or "poetry" not in (doc.get("tool") or {}):
        return None
    return _MANIFEST_DEFECT + (
        "mixes PEP 621 ([project]) with [tool.poetry] — the two declare "
        "dependencies differently and only one is read. This project's "
        "build-backend is setuptools, which reads [project]: DELETE the whole "
        "[tool.poetry] section and put the dependency in [project] dependencies."
    )


_PYPROJECT_CHECKS = (
    _defect_root_scalars,
    _defect_dependencies,
    _defect_extras,
    _defect_build_system,
    _defect_poetry_hybrid,
)


def _pyproject_defects(path: str, content: str) -> list[str]:
    """EVERY coherence defect, not merely the first.

    PARSING IS NOT THE BAR FOR A MANIFEST. `pyproject.toml` has a schema, and
    every way we have broken it parses cleanly:

      * a stray top-level key — `pytest = "^7.4"` appended after
        [project.optional-dependencies] by the module-frame editor, which can
        only express "add a module-level line". Valid TOML, declares nothing.
      * a well-SHAPED declaration whose contents are not requirements —
        `pytest = ["^7.4"]`, which is what the model wrote when this check
        told it only that the value had to be a list.
      * a Poetry/PEP 621 hybrid — [tool.poetry.dependencies] in a file whose
        [project] table and setuptools backend mean nothing reads it.

    All three shipped live on 2026-08-10 and all three passed the parse floor.
    The LAST TWO were on the file AT THE SAME TIME, which is why this returns a
    list: reporting one defect at a time costs a repair round each, invites a
    fix for one defect, and the gate then re-reports the next as though it were
    new — against a reopen ceiling of 3.
    """
    if os.path.basename(path).lower() != "pyproject.toml":
        return []
    try:
        doc = tomllib.loads(content)
    except Exception:
        return []  # the parse floor owns this case
    return [d for check in _PYPROJECT_CHECKS if (d := check(doc))]


def _pyproject_coherence_error(path: str, content: str) -> str | None:
    """The first defect, for the write floor — where one reason is enough to
    refuse. The gate wants them all; it calls _pyproject_defects."""
    defects = _pyproject_defects(path, content)
    return defects[0] if defects else None


def scaffold_parse_error(
    path: str, content: str, existing_content: str | None
) -> str | None:
    """The floor: an error string when `content` fails to parse for a
    validated config format AND the existing file (if any) parses — else
    None (write allowed)."""
    err = _parse_config(path, content)
    if err is None:
        # Parses — but a manifest can be well-formed and still incoherent.
        coherence = _pyproject_coherence_error(path, content)
        if coherence and not (
            existing_content and _pyproject_coherence_error(path, existing_content)
        ):
            return coherence
        return None
    if existing_content and _parse_config(path, existing_content) is not None:
        return None  # file was already unparseable (template) — stand down
    return err


# ── Repair-mission write guard ────────────────────────────────────────
# A repair mission FIXES existing code against a failing test the grader
# supplies. Two classes of write are not part of a code fix:
#   TEST files       — the grader supplies the failing test; block CREATION
#                      (pilot 1: django wrote its own test_*.py across 7 cycles).
#   CONFIG/CI/DOCS   — build/CI/meta/docs files; block CREATE *and* EDIT (a code
#                      repair never touches them). pytest-10081 leaked
#                      .github/workflows/ci.yml + CONTRIBUTING.md into its patch
#                      from the ENV-setup phase — the create-only guard missed
#                      the edits. Editing project config is never a fix.
# Editing an EXISTING SOURCE file is always allowed.
_TEST_PATH_RE = re.compile(r"(^|/)(tests?)(/|$)|(^|/)(test_[^/]*|[^/]*_test)\.py$")
# config/CI/docs by path fragment (case-insensitive) — always blocked on repair.
_CONFIG_CI_DOCS_RE = re.compile(
    r"(^|/)\.github/"  # workflows, ISSUE_TEMPLATE, FUNDING, …
    r"|(^|/)(contributing|changelog|readme|authors|history)\b"
    r"|(^|/)\.pre-commit-config\.ya?ml$"
    r"|(^|/)\.?codecov\.ya?ml$"
    r"|(^|/)\.readthedocs\.ya?ml$"
    r"|(^|/)\.travis\.ya?ml$"
    r"|(^|/)azure-pipelines\.ya?ml$"
    r"|(^|/)tox\.ini$|(^|/)\.gitignore$|(^|/)\.flake8$|(^|/)ruff\.toml$"
    r"|(^|/)\.python-version$|(^|/)makefile$|(^|/)gruntfile\.js$",
    re.IGNORECASE,
)
_CONFIG_NAMES = {  # exact basenames — build/package config
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "package.json",
}


async def _is_repair_mission(effects) -> bool:
    """True when the current mission is repair-profile (best-effort)."""
    if effects is None:
        return False
    try:
        from agent.actions.pipeline_actions import is_repair_profile

        return is_repair_profile(await effects.load_mission())
    except Exception:
        return False


def repair_write_reason(file_path: str) -> tuple[str | None, bool]:
    """Classify a write on a repair mission → ``(reason, block_edits)``.

    ``reason`` is set when the path is a test/config/CI/docs file a repair
    should not author (None → an ordinary source file, always allowed).
    ``block_edits`` is True for config/CI/docs (never part of a code fix →
    block CREATE and EDIT) and False for test files (block CREATE only)."""
    name = os.path.basename(file_path).lower()
    if (
        _CONFIG_CI_DOCS_RE.search(file_path)
        or name in _CONFIG_NAMES
        or (name.startswith("requirements") and name.endswith(".txt"))
    ):
        return (
            f"{file_path} is project config/CI/docs — a code repair never edits "
            "it. Fix the SOURCE that makes the failing test pass instead.",
            True,
        )
    if _TEST_PATH_RE.search(file_path):
        return (
            f"{file_path} is a test file — repair missions do not author tests "
            "(the grader supplies the failing test). Edit the SOURCE that the "
            "existing test exercises instead.",
            False,
        )
    return (None, False)


# ── Elision + symbol-surface guards (the byte ratio is not enough) ────
#
# A per-write byte ratio has no memory. Measured 2026-08-11: a 17,973-char /
# 17-method engine.py was reduced to a 2-method stub by a write that kept
# 24.2% of the bytes — four points above the 20% floor — and every write after
# it compared itself to the wreck and looked healthy at 59%. A file can be
# demolished in two legal steps.
#
# Two checks that do have memory of what the file WAS:
#   * elision — a body standing in for the parts it omits is not a file
#   * symbol surface — losing most of a module's defs/classes is a gut
#     regardless of how many bytes of docstring remain

# Abbreviation markers, matched case-insensitively. The one list: the write
# path and escalation's propose_fix both check against it.
ELISION_MARKERS = (
    "rest of file unchanged",
    "rest of the file unchanged",
    "rest of file omitted",
    "rest of the file omitted",
    "... rest of",
    "# ... (truncated)",
    "(rest unchanged)",
    "unchanged from the original",
    "implement this later",
    "code omitted",
    "(unchanged)",
)

# Keep at least this share of the file's top-level defs/classes. Deliberately
# generous: a legitimate refactor may drop a couple of helpers, but going 17
# symbols to 2 (12%) is a demolition whatever the byte count says.
_MIN_SYMBOL_RETENTION = 0.50


def elision_marker(content: str, replaced: str) -> str:
    """The first abbreviation marker in a text, or "" if it reads complete.

    ``replaced`` is the file the content is written over ("" for a new file).
    A marker on a line that file already holds (the same line, indentation
    aside) is the file's own code, not an elision: a file whose code says
    "(unchanged)" can still be rewritten whole, while a file holding no marker
    is held exactly as strictly as before (owner's ruling, 2026-12-13).
    """
    own = {ln.strip() for ln in replaced.splitlines()}
    low = "\n".join(ln for ln in content.splitlines() if ln.strip() not in own).lower()
    for m in ELISION_MARKERS:
        if m in low:
            return m
    return ""


def _symbol_surface(source: str) -> set[str]:
    """Top-level def/class names plus method names, for a python source.

    Names rather than a count, so a rename-heavy refactor that keeps the same
    number of symbols still reads as a replacement of the surface, and so the
    rejection can say WHICH symbols would vanish.
    """
    import ast as stdlib_ast

    try:
        tree = stdlib_ast.parse(source)
    except SyntaxError:
        return set()
    out: set[str] = set()
    for node in stdlib_ast.walk(tree):
        if isinstance(
            node,
            (stdlib_ast.FunctionDef, stdlib_ast.AsyncFunctionDef, stdlib_ast.ClassDef),
        ):
            out.add(node.name)
    return out


# ── Syntax checks, one per edit kind ──────────────────────────────────
# Each takes (path, content, existing) — existing is the file on disk, None
# when absent — and returns an error string, or None when the write may go.
# None is the strictest case: a file on disk can only make a check stand down.


def _python_floor(path: str, content: str, existing: str | None) -> str | None:
    """Rewritten symbols: a python file that parsed must still parse.

    patch's rewrite turn holds every splice to this as it lands (and keeps a
    splice into an already-broken file when the error lies outside the spliced
    body), so the write refuses nothing the walk accepted; it stands down when
    the file on disk does not parse either."""
    import ast as stdlib_ast

    if not path.endswith(".py"):
        return None
    try:
        stdlib_ast.parse(content)
    except SyntaxError as e:
        if existing is not None:
            try:
                stdlib_ast.parse(existing)
            except SyntaxError:
                return None
        return f"{e.msg} at line {e.lineno}"
    return None


def _python_parse(path: str, content: str, existing: str | None) -> str | None:
    """A new symbol: the file with it inserted parses (stdlib ast)."""
    import ast as stdlib_ast

    try:
        stdlib_ast.parse(content)
    except SyntaxError as e:
        return str(e)
    return None


def frame_parse_error(
    path: str, content: str, existing: str | None = None
) -> str | None:
    """A module frame spliced back around its bodies parses: Python via stdlib
    ast (precise, also when no path is known), other grammars via tree-sitter
    error nodes, an unknown grammar skipped."""
    import ast as stdlib_ast

    if path.endswith(".py") or not path:
        try:
            stdlib_ast.parse(content)
        except SyntaxError as e:
            return f"parse error after splice: {e}"
        return None
    from agent.repomap import parse_has_error

    if parse_has_error(path, content) is True:
        return "parse error after splice (tree-sitter error nodes)"
    return None


# ── The one write path ────────────────────────────────────────────────
#
# Every model-authored edit reaches disk through ``write_edit``: a whole
# generated file, or one of the four splices (patch's rewritten symbols,
# add_symbol's new symbol, patch_module's module frame, data_patch's data
# ops), or a module-level line taken out (remove_module_line). The writer computes the new content and the text the model authored
# for it, names its kind, and the guards in EDIT_GUARDS run in this order:
#   repair     path policy on a repair mission (repair_write_reason)
#   empty      a blank whole file is written only where an empty file means
#              something (_MAY_BE_EMPTY) and there is none on disk
#   elision    the AUTHORED text carries no abbreviation marker: the whole
#              body of a whole-file write, only the fragment of a splice, so a
#              marker already in the code around a splice never blocks it;
#              a marker on a line the file on disk already holds is its code
#   retention  symbol surface, then the byte ratio: whole-file writes only
#              (a splice keeps everything outside its fragment)
#   syntax     the kind's own check (_SYNTAX)
# then the write.

EDIT_WHOLE_FILE = "whole_file"
EDIT_SYMBOLS = "symbols"
EDIT_INSERT = "insert"
EDIT_FRAME = "frame"
EDIT_DATA_OPS = "data_ops"
EDIT_LINE_REMOVAL = "line_removal"

EDIT_GUARDS: dict[str, tuple[str, ...]] = {
    EDIT_WHOLE_FILE: ("repair", "empty", "elision", "retention", "syntax"),
    EDIT_SYMBOLS: ("repair", "elision", "syntax"),
    EDIT_INSERT: ("repair", "elision", "syntax"),
    EDIT_FRAME: ("repair", "elision", "syntax"),
    EDIT_DATA_OPS: ("repair", "elision", "syntax"),
    # Lines out, nothing in: no authored text for elision to read.
    EDIT_LINE_REMOVAL: ("repair", "syntax"),
}

# Files a project keeps empty on purpose: package and typing markers, a
# directory kept in git, a requirements list with nothing in it. Any other
# file a model answers with an empty code block is a reply with no file in it.
_MAY_BE_EMPTY = frozenset(
    {"__init__.py", "conftest.py", "py.typed", ".gitkeep", "requirements.txt"}
)

# kind -> (check, the refusal as the kind's writer reports it). The splice
# writers put their own prefix in front ("insert_new_symbol: ...",
# "splice failed (...) → rewrite", "data_patch deferring to rewrite: ...").
_SYNTAX: dict[str, tuple[Any, str]] = {
    EDIT_WHOLE_FILE: (
        scaffold_parse_error,
        "Scaffold parse floor: the new content for {path} does not parse ({err}). "
        "Fix the syntax — a broken config breaks every downstream install/build.",
    ),
    EDIT_SYMBOLS: (
        _python_floor,
        "Python parse floor: {path} would no longer parse ({err}).",
    ),
    EDIT_INSERT: (
        _python_parse,
        "generated code produced invalid syntax when spliced: {err}",
    ),
    EDIT_FRAME: (frame_parse_error, "{err}"),
    # Stands down for a file that did not parse before: a removal that leaves a
    # second stray line behind is still a step forward (2026-12-24).
    EDIT_LINE_REMOVAL: (
        _python_floor,
        "Python parse floor: {path} would no longer parse ({err}).",
    ),
    EDIT_DATA_OPS: (scaffold_parse_error, "patched {path} would not parse ({err})"),
}

# What a splice's authored fragment is, for its elision refusal.
_FRAGMENT = {
    EDIT_SYMBOLS: "rewritten symbol",
    EDIT_INSERT: "new symbol",
    EDIT_FRAME: "module frame",
    EDIT_DATA_OPS: "data values",
}


@dataclass(frozen=True)
class EditWrite:
    """What ``write_edit`` did. ``guard`` names the guard that refused
    ("repair", "elision", "retention", "syntax"), "write" for a write the
    effects failed, "" when written; ``error`` is the refusal a model is
    shown, or the effects' own error for a failed write."""

    written: bool
    guard: str = ""
    error: str | None = None


class _Existing:
    """The file on disk, read once and only when a guard asks."""

    def __init__(self, effects, path: str) -> None:
        self._effects, self._path = effects, path
        self._read = False
        self._text: str | None = None

    async def text(self) -> str | None:
        """The current content; None when the file is absent or empty."""
        if not self._read:
            self._read = True
            fc = await self._effects.read_file(self._path)
            if getattr(fc, "exists", False) and (fc.content or ""):
                self._text = fc.content
        return self._text


async def _repair_refusal(
    effects, path: str, existing: _Existing, repair_mode: bool | None
) -> str | None:
    """Config/CI/docs writes are refused outright on a repair mission (create
    OR edit — never part of a code fix); a new test file is refused (the
    grader supplies the test). Editing existing source is untouched."""
    if repair_mode is None:
        repair_mode = await _is_repair_mission(effects)
    if not repair_mode:
        return None
    reason, block_edits = repair_write_reason(path)
    if reason is None:
        return None
    if block_edits:
        logger.warning("Repair write guard rejected config/CI/docs write %s", path)
        return f"Repair write guard: {reason}"
    if await existing.text() is None:
        logger.warning("Repair write guard rejected NEW test file %s", path)
        return f"Repair write guard: {reason}"
    return None


async def _elision_refusal(
    kind: str, path: str, authored: str, existing: _Existing
) -> str | None:
    # Before any ratio, because an abbreviated body can be ANY size. The one
    # that destroyed engine.py kept 24.2% of the bytes and would pass every
    # threshold; what made it fatal was standing in for the 15 methods it
    # dropped. The code_author persona forbids placeholders; this is where
    # that becomes enforcement. The file on disk is read only when the
    # authored text holds a marker: a marker line it already holds is its code.
    marker = elision_marker(authored, "") and elision_marker(
        authored, await existing.text() or ""
    )
    if not marker:
        return None
    logger.warning(
        "Elision guard rejected write to %s: %s contains %r",
        path,
        _FRAGMENT.get(kind, "body"),
        marker,
    )
    if kind == EDIT_WHOLE_FILE:
        return (
            f"Elision guard: the content for {path} contains {marker!r}, so it "
            f"is a SUMMARY of a file rather than a file. Applying it would delete "
            f"everything the marker stands in for. Emit the complete file, or edit a "
            f"single named symbol instead."
        )
    what = _FRAGMENT[kind]
    return (
        f"Elision guard: the {what} for {path} contains {marker!r}, so it stands "
        f"in for code it does not contain. Applying it would delete everything the "
        f"marker stands in for. Emit the complete {what}."
    )


def _retention_refusal(
    path: str, content: str, existing: str, min_retention_ratio: float
) -> str | None:
    # SYMBOL SURFACE — the check with memory of what the file WAS. Bytes are
    # noisy (docstrings, comments); defs and classes are the thing other
    # modules import. Python only: _symbol_surface returns an empty set for
    # anything it cannot parse, and an empty BEFORE set disables the check
    # rather than failing open on a guess.
    if path.endswith(".py"):
        before = _symbol_surface(existing)
        if before:
            after = _symbol_surface(content)
            kept = len(before & after) / len(before)
            if kept < _MIN_SYMBOL_RETENTION:
                lost = sorted(before - after)
                logger.warning(
                    "Symbol-surface guard rejected write to %s: "
                    "%d→%d symbols (%.0f%% kept), losing %s",
                    path,
                    len(before),
                    len(after),
                    kept * 100,
                    ", ".join(lost[:8]),
                )
                return (
                    f"Symbol-surface guard: {path} would go from "
                    f"{len(before)} to {len(after)} definitions "
                    f"({kept:.0%} kept, minimum is "
                    f"{_MIN_SYMBOL_RETENTION:.0%}), losing "
                    f"{', '.join(lost[:8])}"
                    f"{' and others' if len(lost) > 8 else ''}. If you "
                    f"only meant to change part of this file, edit that "
                    f"symbol instead of replacing the file."
                )
    ratio = len(content) / len(existing)
    if ratio < min_retention_ratio:
        logger.warning(
            "Anti-gut guard rejected write to %s: %d→%d chars (%.0f%% retention)",
            path,
            len(existing),
            len(content),
            ratio * 100,
        )
        return (
            f"Anti-gut guard: {path} would shrink from "
            f"{len(existing)} to {len(content)} chars "
            f"({ratio:.0%} retention, minimum is {min_retention_ratio:.0%})."
        )
    return None


async def write_edit(
    effects,
    kind: str,
    path: str,
    content: str,
    authored: str,
    *,
    min_retention_ratio: float = 0.20,
    repair_mode: bool | None = None,
) -> EditWrite:
    """Write one model-authored edit through its kind's guards (EDIT_GUARDS).

    ``content`` is the whole new file; ``authored`` is the text the model
    wrote for it (the whole body for a whole-file write, the fragment for a
    splice), the only text the elision guard reads. ``repair_mode`` None
    resolves it from the mission. ``min_retention_ratio`` is the whole-file
    anti-gut floor; 0 turns retention off. Effects exceptions propagate.
    """
    existing = _Existing(effects, path)
    for guard in EDIT_GUARDS[kind]:
        error = None
        if guard == "repair":
            error = await _repair_refusal(effects, path, existing, repair_mode)
        elif guard == "empty":
            if not content.strip():
                old = await existing.text()
                if os.path.basename(path) not in _MAY_BE_EMPTY or (old or "").strip():
                    error = f"the code block was empty: {path} was not written"
        elif guard == "elision":
            error = await _elision_refusal(kind, path, authored, existing)
        elif guard == "retention":
            if min_retention_ratio > 0 and (old := await existing.text()) is not None:
                error = _retention_refusal(path, content, old, min_retention_ratio)
        elif guard == "syntax":
            # Every check is strictest with no file on disk; the file is read
            # only when the new content fails, to let the check stand down for
            # a file that was already broken.
            check, message = _SYNTAX[kind]
            err = check(path, content, None)
            if err:
                err = check(path, content, await existing.text())
            if err:
                logger.warning("%s write to %s refused: %s", kind, path, err)
                error = message.format(path=path, err=err)
        if error:
            return EditWrite(False, guard, error)
    wr = await effects.write_file(path, content)
    if getattr(wr, "success", False):
        return EditWrite(True)
    return EditWrite(False, "write", getattr(wr, "error", None))


async def guarded_write_file(
    effects,
    file_path: str,
    content: str,
    min_retention_ratio: float = 0.20,
    repair_mode: bool | None = None,
) -> tuple[bool, str | None]:
    """A generated whole-file body through ``write_edit``: the repair path
    policy, elision on the whole body, symbol surface and byte ratio against
    the file it replaces, and the scaffolding parse floor (content for a
    parseable config format must parse — never hand the grader/toolchain a
    broken pyproject). Returns ``(written, error)``: ``error`` is set on a
    guard rejection or a failed write, ``None`` on success.
    """
    out = await write_edit(
        effects,
        EDIT_WHOLE_FILE,
        file_path,
        content,
        content,
        min_retention_ratio=min_retention_ratio,
        repair_mode=repair_mode,
    )
    if out.written:
        return True, None
    if out.guard == "write":
        return False, f"Write failed for {file_path}: {out.error}"
    return False, out.error


# ── Multi-file front door ─────────────────────────────────────────────


async def action_name_edit_failure(step_input: StepInput) -> StepOutput:
    """End a write flow that wrote nothing, saying why.

    The write's own reason when a write was tried; otherwise the reason the
    model's turn gave no usable answer: the generation failed, was cut at its
    limit, or came back empty.

    Context optional: edit_failure, inference_error, inference_truncated,
        inference_tokens_generated.
    Publishes: edit_failure.
    """
    ctx = step_input.context
    refused = error = cut = ""
    if step_input.declares("edit_failure"):
        refused = str(ctx.get("edit_failure") or "").strip()
    if step_input.declares("inference_error"):
        error = str(ctx.get("inference_error") or "").strip()
    if step_input.declares("inference_truncated") and step_input.declares(
        "inference_tokens_generated"
    ):
        spent = ctx.get("inference_tokens_generated", 0)
        if ctx.get("inference_truncated"):
            cut = f"the reply was cut at its limit after {spent} tokens"
    if refused:
        cause = f"{refused} ({cut})" if cut else refused
    elif error:
        cause = f"the generation failed: {error}"
    else:
        cause = cut or "the model gave no answer"
    return StepOutput(
        result={"written": False},
        observations=f"Nothing was written: {cause}",
        context_updates={"edit_failure": cause},
    )


async def action_apply_multi_file_changes(step_input: StepInput) -> StepOutput:
    """Parse multi-file output and write each file through the guarded write.

    Expects context key containing text in the format:
        === FILE: path/to/file.py ===
        ```python
        content here
        ```

        === FILE: path/to/other.py ===
        ```python
        content here
        ```

    Also handles bare content (no code fences) after the FILE marker. A reply
    with neither a fence nor a marker holds no file, and nothing is written.

    Params:
        content_key: Context key containing the multi-file text (default: "integration_code")
        min_retention_ratio: Anti-gut threshold (default 0.20)

    Result: all_written, files_written, errors
    Publishes: files_changed, edit_failure (why nothing was written; "" when
    a file was)
    """
    effects = step_input.effects
    if effects is None:
        return StepOutput(
            result={"all_written": False, "files_written": 0, "errors": ["No effects"]},
            observations="No effects interface — cannot write files",
            context_updates={"files_changed": [], "edit_failure": "No effects"},
        )

    content_key = step_input.params.get("content_key", "integration_code")
    raw_text = step_input.context.get(content_key, "")

    # Also check inference_response if the content_key is empty
    if not raw_text:
        raw_text = step_input.context.get("inference_response", "")

    fallback_path = step_input.params.get("fallback_path", "")
    file_blocks = parse_file_blocks(raw_text, fallback_path=fallback_path)

    if not file_blocks:
        # parse_failed distinguishes "the response held no file at all"
        # from "the writes were refused/partial" — both leave files_written at
        # 0, and callers that route on the count alone cannot tell a contract
        # violation from a protected-file no-op. Additive: existing resolvers
        # keying on all_written/files_written are unaffected.
        return StepOutput(
            result={
                "all_written": False,
                "files_written": 0,
                "parse_failed": True,
                "errors": ["the reply held no file"],
            },
            observations="Could not parse any file blocks from the output",
            context_updates={
                "files_changed": [],
                "edit_failure": "the reply held no file",
            },
        )

    min_retention_ratio = float(step_input.params.get("min_retention_ratio", 0.20))
    # protect_existing (project_ops/env phase): CREATE missing files, never
    # REPLACE an existing non-empty one. On a brownfield repo the setup
    # planner regenerates scaffolding it deems "typical" (swe-bench-fsspec:
    # a Poetry pyproject.toml over the real hatch one — broke the grader's
    # install); the env phase's job is filling gaps, and targeted edits to
    # existing configs belong to the diagnosis-driven flows.
    protect_existing = bool(step_input.params.get("protect_existing", False))
    # Repair missions must not CREATE new test/scaffolding files (see
    # repair_write_reason). Resolve the profile once via the mission.
    repair_mode = await _is_repair_mission(effects)

    files_written = 0
    errors = []
    files_changed = []
    skipped_existing = []

    for file_path, content in file_blocks:
        try:
            if protect_existing:
                existing = await effects.read_file(file_path)
                if (
                    getattr(existing, "exists", False)
                    and (existing.content or "").strip()
                ):
                    skipped_existing.append(file_path)
                    logger.info(
                        "protect_existing: %s already present — not replaced", file_path
                    )
                    continue
            written_ok, err = await guarded_write_file(
                effects,
                file_path,
                content,
                min_retention_ratio,
                repair_mode=repair_mode,
            )
            if written_ok:
                files_written += 1
                files_changed.append(file_path)
                logger.debug("Wrote %s", file_path)
            elif err:
                errors.append(err)
        except Exception as e:
            errors.append(f"Error writing {file_path}: {e}")

    attempted = len(file_blocks) - len(skipped_existing)
    all_written = files_written == attempted and len(errors) == 0

    return StepOutput(
        result={
            "all_written": all_written,
            "files_written": files_written,
            "parse_failed": False,
            "total_files": len(file_blocks),
            "skipped_existing": len(skipped_existing),
            "errors": errors,
        },
        observations=f"Wrote {files_written}/{len(file_blocks)} files"
        + (f" ({len(skipped_existing)} existing protected)" if skipped_existing else "")
        + (f", errors: {errors}" if errors else ""),
        context_updates={
            "files_changed": files_changed,
            "edit_failure": "" if files_written else "; ".join(errors),
        },
    )
