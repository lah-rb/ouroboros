"""Module-frame editing: a structured module-fix router + an inference frame editor.

When a fix is module-class (a missing *module-level* line — an import, a script's
shebang, a ``source``/``set`` line), the symbol-scoped patch flow can't express it
— it only rewrites a named function/class body, where a top-level statement can
never live (this trapped Mistral in a 6× loop). This module keeps the project's
"deterministic routing + inference edits" split:

  • action_check_module_fix — pure reader of the diagnosis's structured
    ``module_fix`` declaration: validates the literal ``module_statement`` and
    routes per file type (imports for Python/Go/JS-TS, shebang/``source``/``set``
    for shell) — a routing decision; nothing is written here.
  • action_prepare_frame / action_rewrite_frame_turn / action_splice_frame —
    the INFERENCE frame editor. The model edits the file's non-symbol "frame"
    (docstring, imports, top-level statements, ``__main__``) while every
    function/class body is preserved verbatim and spliced back deterministically.
    The model chooses placement (guided by the per-language module_fix_placement
    hint); determinism lives in the routing and the pinned bodies. Any splice
    mismatch falls back to a full rewrite — never stuck, never corrupts a file.
  • action_remove_module_line — takes out a top-level line that is not code
    (tool markup a reply left in a file); no model turn.
"""

import ast as stdlib_ast
import io
import logging
import re
import textwrap
import tokenize
from enum import StrEnum

from agent import languages
from agent.markdown_fence import extract_code
from agent.models import StepInput, StepOutput
from agent.persistence.models import ModuleOperation, module_operation_of
from agent.repomap import extract_file_symbols
from agent.loader import load_prompt_text

logger = logging.getLogger(__name__)

# Distinctive sentinel that replaces a preserved symbol body in the frame view.
# The leading comment prefix is per-language (build_frame picks "#" / "//" so the
# placeholder is a real comment in the target file); the MARKER is constant, and
# _SENTINEL_RE matches it prefix-agnostically so splice round-trips any language.
_SENTINEL_MARKER = "⟦OUROBOROS-SYMBOL "
_SENTINEL_RE = re.compile(r"⟦OUROBOROS-SYMBOL (?P<name>[^⟧]+?)⟧")


def _import_present(content, statement):
    """True if an equivalent import already exists in content (idempotency)."""
    try:
        want = stdlib_ast.parse(statement).body[0]
    except (SyntaxError, IndexError):
        return False
    try:
        tree = stdlib_ast.parse(content)
    except SyntaxError:
        return statement.strip() in content
    want_names = {a.name for a in getattr(want, "names", [])}
    for node in tree.body:
        if isinstance(want, stdlib_ast.Import) and isinstance(node, stdlib_ast.Import):
            if want_names <= {a.name for a in node.names}:
                return True
        if isinstance(want, stdlib_ast.ImportFrom) and isinstance(
            node, stdlib_ast.ImportFrom
        ):
            if node.module == getattr(want, "module", None) and want_names <= {
                a.name for a in node.names
            }:
                return True
    return False


def _statement_present(file_path, content, statement):
    """True if the module-level statement already exists (idempotency).

    Python *single* imports get the precise AST check (handles ``import a, b``
    merging, ``from x import y`` aliasing). Everything else — a shell shebang, a
    ``source``/``set`` line, a multi-line Go ``import ( … )`` block — uses
    stripped-line equality: present iff every non-blank line of the statement
    already appears as a line in the file. That avoids the substring false
    positive a bare ``in`` would hit (e.g. ``# source x.sh`` in a comment) and is
    best-effort for multi-line blocks; the splice parse-gate is the final net.
    """
    stmt = (statement or "").strip()
    if not stmt:
        return False
    if file_path.endswith(".py"):
        try:
            body = stdlib_ast.parse(stmt).body
        except SyntaxError:
            body = []
        if len(body) == 1 and isinstance(
            body[0], (stdlib_ast.Import, stdlib_ast.ImportFrom)
        ):
            return _import_present(content, stmt)
    want = [ln.strip() for ln in stmt.splitlines() if ln.strip()]
    have = {ln.strip() for ln in content.splitlines() if ln.strip()}
    return bool(want) and all(ln in have for ln in want)


# ── Where a Python import sits ───────────────────────────────────────
#
# The import block is the place the Python placement rule names
# (languages.module_fix_placement_for_path: "with the other imports, after any
# `from __future__` imports and the module docstring"), read the way
# pycodestyle's E402 reads it: the leading top-level statements that are the
# docstring, imports, dunder assignments (`__all__`, `__version__`) and
# `if`/`try` blocks that hold imports (TYPE_CHECKING, optional dependencies).
# The first other statement ends it.


class ImportPlacement(StrEnum):
    """Where the bindings of a Python import statement sit in a module."""

    PLACED = "placed"  # each bound once, inside the import block
    MISPLACED = "misplaced"  # bound once, but below the import block
    DUPLICATED = "duplicated"  # bound by more than one top-level import
    MISSING = "missing"  # not bound by any top-level import


_IMPORT_NODES = (stdlib_ast.Import, stdlib_ast.ImportFrom)


def _import_keys(node) -> set[tuple]:
    """What one import node binds, keyed so equal bindings compare equal."""
    if isinstance(node, stdlib_ast.Import):
        return {("import", a.name, a.asname or "") for a in node.names}
    return {
        ("from", node.level, node.module or "", a.name, a.asname or "")
        for a in node.names
    }


def _in_import_block(index: int, node) -> bool:
    """True when top-level statement ``node`` at ``index`` does not end the
    import block (see the comment above ImportPlacement)."""
    if isinstance(node, _IMPORT_NODES):
        return True
    if (
        index == 0
        and isinstance(node, stdlib_ast.Expr)
        and isinstance(node.value, stdlib_ast.Constant)
        and isinstance(node.value.value, str)
    ):
        return True  # the module docstring
    if isinstance(node, (stdlib_ast.Assign, stdlib_ast.AnnAssign)):
        targets = node.targets if isinstance(node, stdlib_ast.Assign) else [node.target]
        return all(
            isinstance(t, stdlib_ast.Name)
            and t.id.startswith("__")
            and t.id.endswith("__")
            for t in targets
        )
    if isinstance(node, (stdlib_ast.If, stdlib_ast.Try, stdlib_ast.TryStar)):
        return any(isinstance(n, _IMPORT_NODES) for n in node.body)
    return False


def import_placement(file_path, content, statement) -> ImportPlacement | None:
    """Where ``statement`` (one or more Python import statements) stands in
    ``content``. None when there is no answer: not a ``.py`` file, a statement
    that is not made only of imports, or a file or statement that does not
    parse."""
    if not str(file_path).endswith(".py"):
        return None
    try:
        wanted = stdlib_ast.parse(textwrap.dedent(statement or "").strip()).body
        tree = stdlib_ast.parse(content)
    except SyntaxError:
        return None
    if not wanted or not all(isinstance(n, _IMPORT_NODES) for n in wanted):
        return None
    block_end = next(
        (i for i, n in enumerate(tree.body) if not _in_import_block(i, n)),
        len(tree.body),
    )
    states = []
    for key in set().union(*(_import_keys(n) for n in wanted)):
        at = [
            i
            for i, n in enumerate(tree.body)
            if isinstance(n, _IMPORT_NODES) and key in _import_keys(n)
        ]
        if not at:
            states.append(ImportPlacement.MISSING)
        elif len(at) > 1:
            states.append(ImportPlacement.DUPLICATED)
        elif at[0] >= block_end:
            states.append(ImportPlacement.MISPLACED)
        else:
            states.append(ImportPlacement.PLACED)
    for state in (
        ImportPlacement.MISSING,
        ImportPlacement.DUPLICATED,
        ImportPlacement.MISPLACED,
    ):
        if state in states:
            return state
    return ImportPlacement.PLACED


def statement_bindings(file_path, statement) -> set[str] | None:
    """The names a module-level ``statement`` binds in a Python file: what its
    imports bind (``import a.b`` binds ``a``, an ``as`` name its alias), its
    assignment targets and its def/class names. None when there is no answer:
    not a ``.py`` file, or a statement that does not parse."""
    if not str(file_path).endswith(".py"):
        return None
    try:
        body = stdlib_ast.parse(textwrap.dedent(statement or "").strip()).body
    except SyntaxError:
        return None
    names: set[str] = set()
    for node in body:
        if isinstance(node, _IMPORT_NODES):
            for a in node.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(
            node,
            (stdlib_ast.FunctionDef, stdlib_ast.AsyncFunctionDef, stdlib_ast.ClassDef),
        ):
            names.add(node.name)
        elif isinstance(node, (stdlib_ast.Assign, stdlib_ast.AnnAssign)):
            targets = (
                node.targets if isinstance(node, stdlib_ast.Assign) else [node.target]
            )
            for t in targets:
                names.update(
                    n.id for n in stdlib_ast.walk(t) if isinstance(n, stdlib_ast.Name)
                )
    return names


# Tokens that are no part of a statement.
_NO_STATEMENT_TOKENS = (
    tokenize.NL,
    tokenize.COMMENT,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
)


def _logical_line_rows(code):
    """The first and last source row of each logical line of ``code``, in
    order, as the tokenizer reads them: a statement in brackets over several
    rows is one line, comments and blank rows are none. Ends without a word
    where the tokenizer gives up."""
    first = None
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in _NO_STATEMENT_TOKENS:
                continue
            if first is None:
                first = tok.start[0]
            if tok.type == tokenize.NEWLINE:
                yield first, tok.start[0]
                first = None
    except (tokenize.TokenError, SyntaxError):
        return


def _one_import(statement) -> bool:
    """Whether ``statement`` is one import statement and nothing else."""
    try:
        body = stdlib_ast.parse(statement).body
    except SyntaxError:
        return False
    return len(body) == 1 and isinstance(body[0], _IMPORT_NODES)


def split_leading_imports(file_path, code) -> tuple[list[str], str]:
    """The import statements a symbol reply puts above its symbol, and the
    reply without them: ``(imports, rest)``, the rest dedented.

    The symbol edits (add_symbol, patch) splice a reply where the symbol
    goes, which is no place for an import (inside a class it binds a class
    attribute, at the end of a module it is E402). Their prompts ask for a
    needed import as leading lines, and file_ops hands those to the
    module-frame editor.

    The reply is read a statement at a time, each at its own indentation.
    The prompts ask for the import at column 0 and for the symbol at its
    indentation in the file, so above a method the two do not share one and
    the reply is no module a parser accepts whole.

    Python only. A reply with no leading import, or whose symbol under the
    imports does not parse, comes back unchanged."""
    if not str(file_path).endswith(".py"):
        return [], code
    lines = code.splitlines()
    imports: list[str] = []
    end = 0
    for first, last in _logical_line_rows(code):
        statement = textwrap.dedent("\n".join(lines[first - 1 : last])).strip()
        if not _one_import(statement):
            break
        imports.append(statement)
        end = last
    if not imports:
        return [], code
    rest = textwrap.dedent("\n".join(lines[end:])).strip("\n") + "\n"
    try:
        stdlib_ast.parse(rest)
    except SyntaxError:
        return [], code
    return imports, rest


# ── Frame build / splice (deterministic, model-free) ─────────────────
def build_frame(file_path, content):
    """Build the frame view + preserved bodies.

    Each TOP-LEVEL function/class body span is replaced by a single sentinel
    line (carrying its name + signature for the model's context); everything
    else (docstring, imports, top-level statements, ``__main__``) is verbatim.
    Returns (frame_text, preserved: {name: body}, ok, reason). ok=False (e.g.
    duplicate top-level names) means the caller should not frame-edit.
    """
    defs, _ = extract_file_symbols(file_path, content)
    syms = [
        d
        for d in defs
        if d.kind in ("function", "class")
        and not d.parent
        and d.line
        and d.end_line >= d.line
    ]
    names = [s.name for s in syms]
    if len(names) != len(set(names)):
        return content, {}, False, "duplicate top-level symbol names"

    prefix = languages.comment_prefix_for_path(file_path)  # "#" / "//" per language
    lines = content.splitlines(keepends=True)
    sym_by_start = {s.line: s for s in syms}
    preserved = {}
    out = []
    pos = 0  # 0-indexed line cursor
    n = len(lines)
    while pos < n:
        s = sym_by_start.get(pos + 1)
        if s is not None:
            preserved[s.name] = "".join(lines[s.line - 1 : s.end_line])
            sig = (s.signature or s.name).strip().replace("\n", " ")
            out.append(
                f"{prefix} {_SENTINEL_MARKER}{s.name}⟧ {sig}  (body preserved — keep this line)\n"
            )
            pos = s.end_line  # end_line is inclusive (1-indexed) → resume after it
        else:
            out.append(lines[pos])
            pos += 1
    return "".join(out), preserved, True, ""


def assemble_frame(model_frame, preserved):
    """Replace each sentinel line in the model's edited frame with its preserved
    body. Returns (content, ok, reason). ok=False → caller falls back to rewrite.

    Validates the sentinel round-trip: every preserved symbol's sentinel appears
    exactly once and no unknown sentinel appears.
    """
    out = []
    seen = set()
    for line in model_frame.splitlines(keepends=True):
        m = _SENTINEL_RE.search(line)
        if m:
            name = m.group("name").strip()
            if name not in preserved:
                return "", False, f"unknown symbol sentinel '{name}'"
            if name in seen:
                return "", False, f"duplicate sentinel '{name}'"
            seen.add(name)
            body = preserved[name]
            if not body.endswith("\n"):
                body += "\n"
            out.append(body)
        else:
            out.append(line)
    missing = set(preserved) - seen
    if missing:
        return "", False, f"missing sentinels: {sorted(missing)}"
    return "".join(out), True, ""


def splice_frame(model_frame, preserved, file_path=""):
    """``assemble_frame``, then the spliced file must parse (the frame kind's
    syntax check, ``file_ops_actions.frame_parse_error``: Python via stdlib ast,
    other languages via tree-sitter error nodes, unknown grammars skipped).
    Returns (content, ok, reason). For a caller that writes the result some
    other way than ``action_splice_frame`` (the swarm's contract assembly)."""
    from agent.actions.file_ops_actions import frame_parse_error

    content, ok, reason = assemble_frame(model_frame, preserved)
    if not ok:
        return content, ok, reason
    err = frame_parse_error(file_path, content)
    if err:
        return "", False, err
    return content, True, ""


def module_line_top_level(file_path, content, statement) -> bool:
    """Is ``statement`` a top-level line of the file — a line of its module
    frame (build_frame: the file outside every top-level function and class
    body), each of its lines found there? The frame editor's own notion of
    the module level, so it holds for any language build_frame reads. In a
    ``.py`` statement comment lines are guidance and are not looked for.
    False for an empty statement, a line inside a def or class, a line the
    file does not hold, and a file build_frame cannot frame."""
    lines = [ln.strip() for ln in str(statement or "").splitlines() if ln.strip()]
    if str(file_path).endswith(".py"):
        lines = [ln for ln in lines if not ln.startswith("#")]
    if not lines or not content:
        return False
    frame_text, _, ok, _ = build_frame(file_path, content)
    if not ok:
        return False
    frame = {
        ln.strip()
        for ln in frame_text.splitlines()
        if ln.strip() and not _SENTINEL_RE.search(ln)
    }
    return all(ln in frame for ln in lines)


# ── A top-level line that is not code ────────────────────────────────
#
# Tier arm tier_20261223-223111 (2026-12-24): a batch reply left its tool
# markup, `</parameter>`, as the last line of models.py. Three diagnoses named
# it for removal and each was declined, because the line was held to the rule
# for a line to ADD: executable code. A line to take out only has to be a line
# of the file. It is taken out here rather than by the whole-file rewrite that
# removes a line of code: no other code can depend on it, so taking it out is
# the whole change.


class LineRemoval(StrEnum):
    """What a ``remove`` of a line that is not code comes to."""

    TAKE_OUT = "take_out"  # held once at the top level, where the parser stops
    REFUSED = "refused"  # not in the file, or in more than one place
    NOT_HERE = "not_here"  # code, or not known to be the fault: other routes


def _syntax_error_line(source: str) -> int | None:
    """The 1-based line the parser stops at; None when the source parses."""
    try:
        stdlib_ast.parse(source)
    except SyntaxError as e:
        return e.lineno
    return None


def plan_line_removal(
    file_path: str, content: str, statement: str
) -> tuple[LineRemoval, str, str]:
    """``(verdict, new_content, reason)`` for taking ``statement`` out of a
    Python file whose line it is without being code. ``new_content`` is set
    for TAKE_OUT, ``reason`` for REFUSED.

    The statement's lines are matched as text (indentation and blank lines
    aside; comment lines are the diagnosis's guidance, as in
    module_line_top_level) against consecutive lines of the file. TAKE_OUT
    needs one match outside every top-level function and class, and the parser
    stopping on it.
    The second condition is what tells stray text from a fragment that is code
    where it stands (`if DEBUG:`, a closing bracket) and from a line that is
    only near the fault: those stay with the routes a line of code takes, as
    does a line held only inside a symbol."""
    wanted = [ln.strip() for ln in statement.splitlines() if ln.strip()]
    wanted = [ln for ln in wanted if not ln.startswith("#")]
    if (
        not str(file_path).endswith(".py")
        or not content
        or not wanted
        or _syntax_error_line("\n".join(wanted)) is None
    ):
        return LineRemoval.NOT_HERE, "", ""

    # Newlines only: str.splitlines also breaks at \f, which the parsers'
    # line numbers do not count.
    lines = re.findall(r"[^\n]*\n|[^\n]+", content)
    held = [(n, ln.strip()) for n, ln in enumerate(lines, 1) if ln.strip()]
    matches = [
        [n for n, _ in held[i : i + len(wanted)]]
        for i in range(len(held) - len(wanted) + 1)
        if [text for _, text in held[i : i + len(wanted)]] == wanted
    ]
    if not matches:
        return (
            LineRemoval.REFUSED,
            "",
            f"{file_path} does not hold the line to remove: {statement!r}",
        )
    in_symbol = {
        n
        for d in extract_file_symbols(file_path, content)[0]
        if d.kind in ("function", "class") and not d.parent and d.line
        for n in range(d.line, d.end_line + 1)
    }
    top_level = [m for m in matches if in_symbol.isdisjoint(m)]
    if len(top_level) > 1:
        at = ", ".join(str(m[0]) for m in top_level)
        return (
            LineRemoval.REFUSED,
            "",
            f"the line to remove from {file_path} stands in {len(top_level)} "
            f"top-level places (lines {at}): {statement!r}. Name it together "
            f"with a line next to it that must also go, or fix the file another "
            f"way",
        )
    if not top_level or _syntax_error_line(content) not in top_level[0]:
        return LineRemoval.NOT_HERE, "", ""
    gone = set(top_level[0])
    new = "".join(ln for n, ln in enumerate(lines, 1) if n not in gone)
    return LineRemoval.TAKE_OUT, new, ""


# ── Actions ──────────────────────────────────────────────────────────
def _param(step_input: StepInput, key: str) -> str:
    return step_input.params[key] or ""


def _held(step_input: StepInput, key: str) -> str:
    return step_input.context.get(key) or ""


def _not_module_fix(observation: str, **result) -> StepOutput:
    return StepOutput(
        result={"is_module_fix": False, **result},
        observations=observation,
        context_updates={
            "module_statement": "",
            "module_directive": "",
            "module_fix_symbol_continue": False,
        },
    )


# ── What a module_statement must be, and why ─────────────────────────
#
# A line to ADD must be executable code. How that came about:
#   * The module fix exists because the patch rewrites a named body, where a
#     top-level line can never live (the 6× loop in this module's header).
#     It began as one parsed Python import (baa824fa, 2026-06-10); 002fe193
#     (2026-06-18) opened it to any module-level line per file type, and kept
#     for `.py` that the statement parses: the editor is told to add it to the
#     frame as it stands. Other languages are held only by the parse check
#     after the splice.
#   * 2026-07-16, the bossgame rewrite loop (engine.py rewritten 360 times):
#     diagnoses put instructions into module_statement as comments. Comments
#     parse, so the instructions were written into the file and the second
#     half of the fix was dropped. Since bcb2e4b5 only the executable lines
#     are added, comments go to the directive as guidance, and a comments-only
#     statement is unusable; 5a6fdf3a put "executable code" in the prompt.
#   * 2026-08-20, the devstral floor rerun: 0 of 85 conclusions filled
#     module_statement, 52 wrote the import into change_spec as prose. This
#     path had nothing to work on 27 times and a one-line fix looped for about
#     100 minutes. c0417a8e put the field in the prompt's schema block: the
#     line itself has to be there, a description of it is not a statement.
#
# A line to REMOVE must be the file's own, at the top level. It need not be
# code. 70110211 (2026-12-12) added remove / replace and planned them "as for
# add", so the rule for lines going in was inherited by lines coming out, and
# its tests only took out lines that were code. The first line that had to go
# BECAUSE it is not code (`</parameter>`, 2026-12-24, tier_20261223-223111)
# was declined three times. Such a line must also stand in one place only
# (plan_line_removal: nothing but its text says which one is meant); a line of
# code held twice goes to the whole-file rewrite, which sees both.
#
# For every operation: a declarative config is declined (below), and comment
# lines in a `.py` statement are guidance, never the line itself.


def _plan_module_fix(
    target: str,
    file_content: str,
    stmt: str,
    operation: ModuleOperation = "add",
) -> tuple[str, str, str]:
    """``(code_stmt, directive, declined)`` for a module-level line of
    ``target``: the executable statement, the writer's directive, or — when
    the line cannot or need not be written — ``declined``, the reason
    (code_stmt and directive then empty).

    ``operation`` (ModuleOperation) is what happens to the line. ``add``: it
    goes in through the frame editor. Declined: a declarative config (it has
    no frame), a statement with no usable executable line, and a line already
    in place. For a Python import "in place" means bound once inside the
    import block (import_placement); one that is present but below other
    code, or present twice, is planned as a move. Other statements are in
    place when every line is already a line of the file (_statement_present).
    ``remove`` / ``replace``: the line comes out (for what the change spec
    names), which the whole-file rewrite does. It need not be code
    (2026-12-24): it is matched as text, and nothing splices it in. Only
    for a top-level line: action_check_module_fix decides that from the file
    (module_line_top_level) before it plans. Comment lines in a ``.py``
    statement are the diagnosis's guidance, not code: they go into the
    directive, not the splice.
    """
    # THE FRAME EDITOR IS FOR CODE. A DECLARATIVE MANIFEST HAS NO FRAME.
    # Its whole vocabulary is "add a module-level line", which in a config
    # file means appending a bare top-level key — syntactically valid and
    # semantically meaningless.
    #
    # Live twice, same shape, different files:
    #   * 2026-08-03 — "ensure the environment provides python and ruff" was
    #     reified as `assert shutil.which('python')` in parser.py.
    #   * 2026-08-10 — a Poetry dependency became the literal line
    #     `pytest = "^7.4"` appended AFTER [project.optional-dependencies] in
    #     a PEP 621 pyproject.toml. It parses as TOML, so the scaffold floor
    #     passed it, and it declares nothing. The correct manifest — clean
    #     PEP 621 with pytest in `dependencies` — had been written by
    #     project_ops and was never the thing that landed.
    #
    # Routing was taught to prefer project_ops for these (structural sweep
    # 08-03, functional b75, quality 08-10), but routing is a preference and
    # this is the floor: a config file never reaches the frame editor.
    if languages.is_declarative_config(target):
        return (
            "",
            "",
            f"module fix declined — {target} is a declarative config, not code; "
            f"it has no module frame (route to project_ops)",
        )

    # Diagnoses smuggle multi-part instructions into module_statement as
    # comment lines ("# Inside GameEngine.__init__: ..."). Comments parse
    # fine, so without this split the splice writes instructions-as-comments
    # into the file while the real second half of the fix is silently
    # dropped (2026-07-16 bossgame circular-import loop). Splice ONLY the
    # executable lines; carry the guidance into the editor directive.
    # Python-only: in shell files a leading-# line can be the fix itself
    # (shebang), and other languages don't use # comments.
    if target.endswith(".py"):
        lines = stmt.splitlines()
        guidance_lines = [ln for ln in lines if ln.lstrip().startswith("#")]
        code_stmt = "\n".join(
            ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")
        ).strip()
    else:
        guidance_lines = []
        code_stmt = stmt

    ok = bool(code_stmt) and bool(file_content)
    if ok and operation == "add" and target.endswith(".py"):
        # Python precision: a line to put in must at least parse as module-level
        # code (any number of statements — a multi-import is fine). Other languages skip
        # fragment-parsing here; the splice tree-sitter gate validates the result.
        try:
            parsed = stdlib_ast.parse(code_stmt)
            ok = bool(parsed.body)  # comments-only → no executable statements
        except SyntaxError:
            ok = False
    if not ok:
        logger.warning(
            "check_module_fix: kind=module_fix but module_statement %r "
            "has no usable executable statement for %s — falling through "
            "to symbol routing",
            stmt,
            target,
        )
        return (
            "",
            "",
            f"module_fix declared but statement unusable ({stmt!r}) — symbol routing",
        )

    if operation != "add":
        directive = (
            f"Remove the module-level line `{code_stmt}` from this file."
            if operation == "remove"
            else f"Replace the module-level line `{code_stmt}` as the change "
            f"asks; the file must not keep that line."
        )
        if guidance_lines:
            directive += (
                "\nDiagnosis guidance (context, not code to insert):\n"
                + "\n".join(guidance_lines)
            )
        return code_stmt, directive, ""

    placement = languages.module_fix_placement_for_path(target)
    where = f" Place it {placement}." if placement else ""
    state = import_placement(target, file_content, code_stmt)
    if state is ImportPlacement.PLACED or (
        state is None and _statement_present(target, file_content, code_stmt)
    ):
        return (
            "",
            "",
            (
                f"module-level line already present in the import block: {code_stmt}"
                if state is ImportPlacement.PLACED
                else f"module-level line already present: {code_stmt}"
            ),
        )
    if state is ImportPlacement.MISPLACED:
        directive = (
            f"The module-level line `{code_stmt}` is already in this file, but "
            f"below other code instead of with the imports. Move it.{where} "
            f"Delete it from where it is now: the file must hold it once."
        )
    elif state is ImportPlacement.DUPLICATED:
        directive = (
            f"The module-level line `{code_stmt}` appears more than once at "
            f"module level. Keep one copy.{where} Delete the others."
        )
    else:
        directive = (
            f"Add the missing module-level line `{code_stmt}` to this file.{where}"
        )
    if guidance_lines:
        directive += (
            "\nDiagnosis guidance (context, not code to insert):\n"
            + "\n".join(guidance_lines)
        )
    return code_stmt, directive, ""


async def action_check_module_fix(step_input: StepInput) -> StepOutput:
    """Pure reader of the diagnosis's structured module-fix declaration.

    Honored only when diagnosis_kind == "module_fix". The statement is planned
    by _plan_module_fix (validation, the placement check, the directive) and
    routed to the module-frame editor for any file type — a Python/Go/JS-TS
    import, a shell shebang/``source``/``set`` line. A declined plan (unusable
    statement, declarative config, line already in place) falls through to
    normal symbol routing. When the diagnosis also names a target_symbol,
    module_fix_symbol_continue routes the pass onward to symbol routing after
    the frame edit (multi-part fixes). A line the diagnosis says to remove or
    replace (module_operation) cannot go through the frame editor, which only
    adds or moves a line: when the file holds it at the top level
    (module_line_top_level, decided from the file), results
    ``module_operation`` and ``module_line_top_level`` route it to the
    whole-file rewrite, which takes the directive and the change spec and
    makes the whole change; any other line named for removal is not a module
    fix, and the dispatch takes symbol routing. A line to remove that is not
    code (plan_line_removal) goes to action_remove_module_line, or, when the
    file does not hold it or holds it in more than one place, fails the
    dispatch: result ``line_removal``, the reason in headline and bail_reason.
    Pure routing — no file is written here. Publishes is_module_fix, module_operation,
    module_line_top_level, and module_statement/directive/continue-flag.

    NOTE: this action is on file_ops' hot path — read_target routes EVERY
    existing-file edit through it — so the ``kind != "module_fix"`` early-return
    below must stay first and cheap.
    """
    kind = _param(step_input, "diagnosis_kind")
    if kind != "module_fix":
        return _not_module_fix("not declared a module fix")

    target = _param(step_input, "target_file_path")
    content = _param(step_input, "file_content")
    stmt = _param(step_input, "module_statement").strip()
    operation = module_operation_of(_param(step_input, "module_operation"))
    if operation == "remove":
        removal, _, refusal = plan_line_removal(target, content, stmt)
        if removal is LineRemoval.REFUSED:
            logger.warning("check_module_fix: %s", refusal)
            out = _not_module_fix(refusal, line_removal=removal.value)
            out.context_updates.update(headline=refusal, bail_reason=refusal)
            return out
        if removal is LineRemoval.TAKE_OUT:
            logger.info(
                "check_module_fix: %r is not code → taken out of %s", stmt, target
            )
            return StepOutput(
                result={
                    "is_module_fix": True,
                    "module_operation": operation,
                    "line_removal": removal.value,
                },
                observations=f"module-class fix (line that is not code): {stmt}",
                context_updates={
                    "module_statement": stmt,
                    "module_directive": "",
                    "module_fix_symbol_continue": False,
                },
            )
    if operation != "add" and not module_line_top_level(target, content, stmt):
        # The model's word does not decide: a line inside a function or class
        # (or not in the file at all) is a symbol fix, whatever operation the
        # reply named (the lint-policy probe, live4: replies "replaced"
        # indented lines of `smoke` and `other`, and twenty 3-turn patches
        # became 7-turn whole-file rewrites). Ordinary symbol routing takes it.
        return _not_module_fix(
            f"the line to {operation} is not a top-level line of {target}: "
            f"{stmt!r} — symbol routing",
            module_operation=operation,
            module_line_top_level=False,
        )
    code_stmt, directive, declined = _plan_module_fix(target, content, stmt, operation)
    if declined:
        return _not_module_fix(declined)
    if operation != "add":
        logger.info(
            "check_module_fix: %s the module-level line %s of %s → whole-file rewrite",
            operation,
            code_stmt,
            target,
        )
        return StepOutput(
            result={
                "is_module_fix": True,
                "module_operation": operation,
                "module_line_top_level": True,
            },
            observations=f"module-class fix ({operation}): {code_stmt}",
            context_updates={
                "module_statement": code_stmt,
                "module_directive": directive,
                "module_fix_symbol_continue": False,
            },
        )
    # Multi-part fixes: when the diagnosis ALSO names a concrete symbol to
    # change, the module line is only half the fix — after a successful
    # module-frame edit, file_ops routes onward to symbol routing (patch)
    # instead of finishing the pass. Symbol-less remainders can't do this
    # (patch structurally requires a target symbol).
    #
    # Unless the line itself binds the target (`from util import qty_of` for
    # target qty_of): then the line is the whole fix for that name. Continuing
    # found no definition of the name, sent it to add_symbol, and the model
    # defined it again beside the import (lint-policy probe, F821-smoke: an
    # F811 and a wrapper around a name util does not have).
    target_symbol = _param(step_input, "target_symbol").strip()
    bound = statement_bindings(target, code_stmt) or set()
    symbol_continue = bool(target_symbol) and target_symbol.split(".")[0] not in bound
    logger.info(
        "check_module_fix: module-class fix for %s → %s%s",
        target,
        code_stmt,
        " (+ symbol continuation)" if symbol_continue else "",
    )
    return StepOutput(
        result={"is_module_fix": True, "module_operation": operation},
        observations=f"module-class fix: {code_stmt}",
        context_updates={
            "module_statement": code_stmt,
            "module_directive": directive,
            "module_fix_symbol_continue": symbol_continue,
        },
    )


async def action_remove_module_line(step_input: StepInput) -> StepOutput:
    """Take a top-level line that is not code out of a Python file.

    The plan is plan_line_removal's, the one check_module_fix routed on. The
    write goes through ``write_edit`` (kind line_removal). The file did not
    parse before, and may still not parse after (a second stray line): it is
    written all the same, and the checks after the edit diagnose what is left.
    """
    from agent.actions.file_ops_actions import EDIT_LINE_REMOVAL, write_edit

    target = _param(step_input, "target_file_path")
    stmt = _held(step_input, "module_statement")
    removal, content, reason = plan_line_removal(
        target, _param(step_input, "file_content"), stmt
    )
    if removal is LineRemoval.TAKE_OUT:
        # The model authored none of the new content.
        out = await write_edit(
            step_input.effects, EDIT_LINE_REMOVAL, target, content, ""
        )
        if out.written:
            summary = f"Removed the line {stmt!r}, which is not code, from {target}"
            logger.info("remove_module_line: %s", summary)
            return StepOutput(
                result={"status": "success"},
                observations=summary,
                context_updates={"files_changed": [target], "edit_summary": summary},
            )
        reason = out.error or "the write failed"
    reason = f"{stmt!r} was not removed from {target}: {reason or removal.value}"
    logger.warning("remove_module_line: %s", reason)
    return StepOutput(
        result={"status": "failed"},
        observations=reason,
        context_updates={"headline": reason, "bail_reason": reason},
    )


async def action_next_import_fix(step_input: StepInput) -> StepOutput:
    """The next file whose symbol edit asked for an import it does not have.

    add_symbol and patch take a reply's leading import lines off the symbol
    (split_leading_imports) and publish them as ``needed_imports``: a list of
    ``{"file", "statement"}``. This action takes the first file's statements
    off that list, re-reads the file (the symbol edit has just written it) and
    plans the frame edit with _plan_module_fix, the planner check_module_fix
    uses. A file whose imports are already in place is skipped. Publishes the
    rest of the list, and for the file to edit: import_fix_file,
    import_fix_content, module_statement, module_directive. Result
    has_import_fix routes file_ops to the module-frame editor or on to
    validation; the list only shrinks, so the loop ends.
    """
    effects = step_input.effects
    pending = [
        p
        for p in (step_input.context.get("needed_imports") or [])
        if isinstance(p, dict) and p.get("file") and p.get("statement")
    ]
    skipped: list[str] = []
    while pending:
        path = str(pending[0]["file"])
        statements: list[str] = []
        for p in [p for p in pending if p["file"] == path]:
            if p["statement"] not in statements:
                statements.append(str(p["statement"]))
        pending = [p for p in pending if p["file"] != path]
        fc = await effects.read_file(path) if effects else None
        content = getattr(fc, "content", "") if getattr(fc, "exists", False) else ""
        code_stmt, directive, declined = _plan_module_fix(
            path, content, "\n".join(statements)
        )
        if declined:
            skipped.append(f"{path}: {declined}")
            continue
        logger.info("next_import_fix: %s needs %s", path, code_stmt)
        return StepOutput(
            result={"has_import_fix": True},
            observations=f"import for {path}: {code_stmt}",
            context_updates={
                "needed_imports": pending,
                "import_fix_file": path,
                "import_fix_content": content,
                "module_statement": code_stmt,
                "module_directive": directive,
            },
        )
    return StepOutput(
        result={"has_import_fix": False},
        observations="; ".join(skipped) or "no import asked for",
        context_updates={"needed_imports": []},
    )


async def action_prepare_frame(step_input: StepInput) -> StepOutput:
    """Build the frame view (bodies → sentinels) + preserve original bodies."""
    file_path = _held(step_input, "target_file_path")
    content = _held(step_input, "file_content")
    frame_text, preserved, ok, reason = build_frame(file_path, content)
    if not ok:
        logger.warning("prepare_frame: cannot frame-edit %s (%s)", file_path, reason)
    return StepOutput(
        result={"frame_ready": ok, "frame_reason": reason},
        observations=f"frame: {len(preserved)} bodies preserved" if ok else reason,
        context_updates={
            "frame_text": frame_text,
            "preserved_bodies": preserved,
        },
    )


_FRAME_INSTRUCTION = load_prompt_text("patch_module/frame_instruction")


def _frame_evidence(root_cause: str, change_spec: str) -> str:
    """The diagnosis behind a module fix, as a prompt block.

    file_ops.run_module_frame_edit has always passed `change_spec` and
    `root_cause` into patch_module, and patch_module read NEITHER — the
    frame editor worked from `module_directive` alone, which names the
    literal line to write but not why. Both fields whole (2026-09-26; the
    600-char caps cut a diagnosis mid-sentence); an empty return leaves the
    prompt byte-identical to the pre-wiring version for any fix that
    carried no diagnosis.
    """
    lines = []
    if root_cause.strip():
        lines.append(f"  Root cause: {root_cause.strip()}")
    if change_spec.strip():
        lines.append(f"  Required change: {change_spec.strip()}")
    if not lines:
        return ""
    return "\nThe diagnosis that led here:\n" + "\n".join(lines) + "\n"


async def action_rewrite_frame_turn(step_input: StepInput) -> StepOutput:
    """Single inference turn: the model edits the frame per the directive."""
    effects = step_input.effects
    frame_text = _held(step_input, "frame_text")
    directive = _held(step_input, "module_directive") or _held(
        step_input, "flow_directive"
    )
    evidence = _frame_evidence(
        _held(step_input, "root_cause"), _held(step_input, "change_spec")
    )
    # The step is not given the file's path, so the prompt names no language:
    # every frame is shown as a plain "file". It asked for the path in vain
    # until 2026-12-31; giving it would change the prompt.
    label, fence = languages.frame_label_and_fence("")
    prompt = _FRAME_INSTRUCTION.format(
        label=label,
        fence=fence,
        directive=directive,
        frame=frame_text,
        evidence=evidence,
    )

    model_frame = ""
    if effects:
        try:
            # EFFORT 50 (2026-12-04, measured: dev/effort_line/disputed_calls/
            # RESULTS.md), was undeclared (served default_effort). A blind panel
            # over muse at 10/50/75/100: every level spliced and made the change
            # on 10 of 10; 50 scored highest (9.40) on one scenario's import
            # placement, and 75 added nothing over 50 at 18 % more tokens.
            result = await effects.run_inference(
                prompt=prompt, config_overrides={"temperature": 0.2, "effort": 50}
            )
            if getattr(result, "error", None):
                logger.warning("rewrite_frame_turn inference error: %s", result.error)
            model_frame = extract_code(result.text or "")
        except Exception as e:  # noqa: BLE001
            logger.warning("rewrite_frame_turn failed: %s", e)

    ok = bool(model_frame.strip())
    return StepOutput(
        result={"frame_edited": ok},
        observations=(
            f"frame edit: {len(model_frame)} chars" if ok else "empty frame edit"
        ),
        context_updates={"model_frame": model_frame},
    )


async def action_splice_frame(step_input: StepInput) -> StepOutput:
    """Re-insert preserved bodies into the edited frame, validate, write.

    The write goes through ``write_edit`` (kind frame): the repair path policy,
    elision on the frame lines the model wrote (not the lines it was shown),
    the parse check. When the edit was for a Python import (``module_statement``),
    the result must hold it once, inside the import block (import_placement).
    A sentinel mismatch, a parse error, an elided frame or a misplaced or
    doubled import signals splice_failed=True so the flow falls back; a
    repair-guard refusal or a failed write ends the step failed.
    """
    from agent.actions.file_ops_actions import EDIT_FRAME, write_edit

    effects = step_input.effects
    file_path = _held(step_input, "target_file_path")
    model_frame = _held(step_input, "model_frame")
    preserved = step_input.context.get("preserved_bodies") or {}
    statement = _held(step_input, "module_statement")

    if not model_frame.strip():
        return StepOutput(
            result={"status": "full_rewrite_requested", "splice_failed": True},
            observations="empty frame edit → fall back to rewrite",
            context_updates={},
        )

    if effects:
        content, ok, reason = assemble_frame(model_frame, preserved)
    else:
        content, ok, reason = splice_frame(model_frame, preserved, file_path)
    if ok and statement:
        state = import_placement(file_path, content, statement)
        if state is not None and state is not ImportPlacement.PLACED:
            ok, reason = False, (
                f"after the edit `{statement}` is {state}; it must sit once "
                f"in the import block"
            )
    out = None
    if ok and effects:
        shown = set(_held(step_input, "frame_text").splitlines())
        authored = "\n".join(ln for ln in model_frame.splitlines() if ln not in shown)
        out = await write_edit(effects, EDIT_FRAME, file_path, content, authored)
        if out.guard in ("elision", "syntax"):
            ok, reason = False, out.error
    if not ok:
        logger.warning("splice_frame: %s → falling back to rewrite", reason)
        return StepOutput(
            result={"status": "full_rewrite_requested", "splice_failed": True},
            observations=f"splice failed ({reason}) → rewrite",
            context_updates={},
        )
    if out is not None and not out.written:
        return StepOutput(
            result={"status": "failed"},
            observations=(
                "frame splice write failed"
                if out.guard == "write"
                else f"frame splice refused: {out.error}"
            ),
            context_updates={},
        )

    logger.info(
        "splice_frame: module frame edited + bodies preserved for %s", file_path
    )
    return StepOutput(
        result={"status": "success"},
        observations=f"module frame edited: {file_path}",
        context_updates={
            "files_changed": [file_path],
            # file_ops' latch: one module-frame edit per dispatch.
            "module_frame_edited": True,
            "edit_summary": f"Edited module frame of {file_path} (bodies preserved)",
        },
    )


# ══════════════════════════════════════════════════════════════════════
# Traceback-eval fix localization (the pre-rewrite rung)
# ══════════════════════════════════════════════════════════════════════
#
# file_ops' symbol-routing ladder ends in a whole-file-rewrite catch-all:
# any dispatch without a diagnosis-named symbol regenerates the entire
# file. That fallback predates symbol-scoped patching ("models are
# reliable at full rewrites if the file fits") and is the expensive
# hammer of the escalation ladder — the single costliest call of the
# 2026-07-23 dense-mistral functional leg (9.4 min, 28% of the window)
# and the shape behind rewrites≈regressions across every greenfield run.
#
# This rung asks the model to READ the dispatch's error evidence (usually
# a traceback) and name the most likely target inside the current file,
# reusing the conclude-style structured contract file_ops already routes
# on. Deliberately an LLM eval, NOT a deterministic line→symbol lookup: a
# wrong deterministic pick would repeat identically forever, while an
# eval varies with the evidence and the diagnose flow still catches
# persistent misses. Fail-safe: no evidence, no parse, or a symbol the
# AST doesn't contain → whole-file rewrite exactly as before.

LOCALIZE_PROMPT = load_prompt_text("file_ops/localize")
# Added to it when the dispatch lets the file's own checks decide.
LOCALIZE_NO_CHANGE_PROMPT = load_prompt_text("file_ops/localize_no_change")

#: The scope that states nothing in the file should change.
NO_CHANGE_SCOPE = "no_change"


async def action_localize_fix_target(step_input: StepInput) -> StepOutput:
    """Evaluate error evidence → most likely in-file fix target.

    Context: symbol_table (from extract_symbol_bodies).
    Params: target_file_path, error_output, flow_directive, named_target and
    change_spec (a diagnosed target that is not a symbol name, e.g.
    ``<module>`` or a module-level line, and the change it asked for: evidence
    as much as a traceback, so the rung runs on it alone), own_checks_decide
    (the file's own checks can judge every finding behind this dispatch).
    Publishes: localized_symbol, localized_change_spec, module_statement,
    module_directive (when module-scope), edit_summary (when nothing changes).

    Result flags drive file_ops routing: localized_symbol_in_ast → patch,
    localized_module_fix → module-frame edit, or the whole-file rewrite for a
    remove / replace of a top-level line (module_line_top_level, from the
    file in context.target_file; the frame editor only adds or moves a line),
    localized_no_change → the file's checks, none → rewrite (the floor).

    NO CHANGE is an outcome of its own (2026-12-25). In the tier arm of
    2026-12-24 the localizer answered, rightly, that parser.py was correct and
    the fault lay in models.py; the reply could not say that, read as "no
    target", and the rewrite re-emitted the file byte-identical in 12 minutes.
    The model does not get the last word with it: the checks run again and the
    check policy decides. So it is offered, and taken, only under
    own_checks_decide. Where they cannot judge (a change a diagnosis asked for,
    a gate across files) the prompt does not mention it.
    """
    from agent.llm_json import parse_llm_json

    effects = step_input.effects
    params = step_input.params or {}
    file_path = str(params.get("target_file_path") or "")
    error_output = str(params.get("error_output") or "").strip()
    directive = str(params.get("flow_directive") or "")
    symbol_table = step_input.context.get("symbol_table") or []
    names = {s.get("name") for s in symbol_table if s.get("name")}
    named = str(params.get("named_target") or "").strip()
    if named:
        asked = str(params.get("change_spec") or "").strip()
        error_output = "\n\n".join(
            p
            for p in (
                f"The diagnosis named the target `{named}`, which is not a "
                f"symbol of {file_path}."
                + (f"\nThe change it asked for: {asked}" if asked else ""),
                error_output,
            )
            if p
        )

    fallthrough = StepOutput(
        result={
            "localized_symbol_in_ast": False,
            "localized_module_fix": False,
            "localized_no_change": False,
        },
        observations="Localization: no basis — whole-file path",
    )
    if not effects or not error_output or not names:
        return fallthrough

    # Each symbol with the lines it spans: the evidence names a line
    # (`feature.py:11: F821 ...`), and without the spans the localizer picked
    # the wrong function three times out of three in the lint-policy probe.
    def _span(s: dict) -> str:
        start, end = s.get("line"), s.get("end_line")
        if isinstance(start, int) and isinstance(end, int) and 0 < start <= end:
            return f", lines {start}-{end}" if end > start else f", line {start}"
        return ""

    sigs = "\n".join(
        f"  - {s['name']}  ({s.get('kind', '')}{_span(s)})  {s.get('signature', '')}"
        for s in symbol_table
        if s.get("name")
    )
    # Every symbol and the whole directive; the evidence is sized to the
    # window beside the rest of the prompt (agent/context_fit.py) — whole
    # when it fits, else its most recent part, where a traceback's fault
    # line sits. The fixed 60 symbols / 90-char signatures / 1,600 chars of
    # evidence (to 2026-09-26) hid the very lines the localizer needed.
    from agent.context_fit import measure, tail_view

    may_leave = params.get("own_checks_decide") is True

    def _prompt(evidence: str) -> str:
        text = LOCALIZE_PROMPT.format(
            file=file_path,
            directive=directive or "(none)",
            evidence=evidence,
            symbols=sigs,
        )
        if may_leave:
            text += "\n" + LOCALIZE_NO_CHANGE_PROMPT.format(file=file_path)
        return text

    (rest_tok,), _how = await measure(effects, [_prompt("")])
    prompt = _prompt(
        await tail_view(
            effects,
            error_output,
            used=rest_tok,
            label="the error evidence",
            step_name="localize",
        )
    )
    parsed: dict = {}
    for attempt in (1, 2):
        try:
            # EFFORT 50 (2026-12-04, measured: dev/effort_line/disputed_calls/
            # RESULTS.md), was undeclared (served default_effort). A blind panel
            # over muse at 10/50/75/100: 50 was right on 9 of 10 against 7 at
            # 10 (+2.1 ± 0.95 judge points), and 75/100 did no better (8 of 10).
            res = await effects.run_inference(prompt, {"effort": 50})
            got = parse_llm_json(getattr(res, "text", "") or "")
            if isinstance(got, dict) and (got.get("target_symbol") or got.get("scope")):
                parsed = got
                break
        except Exception as e:  # noqa: BLE001 — eval is advisory
            logger.warning("Localization attempt %d failed: %s", attempt, e)
    if not parsed:
        return fallthrough

    scope = str(parsed.get("scope") or "").strip().lower()
    symbol = str(parsed.get("target_symbol") or "").strip()
    change_spec = str(parsed.get("change_spec") or "")
    module_statement = str(parsed.get("module_statement") or "").strip()
    operation = module_operation_of(parsed.get("module_operation"))

    # An answer that also names a place to change is an edit: it takes the
    # routes below.
    if may_leave and scope == NO_CHANGE_SCOPE and not symbol and not module_statement:
        logger.info("Localization: %s → no change (its checks decide)", file_path)
        return StepOutput(
            result={
                "localized_symbol_in_ast": False,
                "localized_module_fix": False,
                "localized_no_change": True,
            },
            observations=f"Localized to no change in {file_path}",
            context_updates={
                "edit_summary": (
                    f"No change to {file_path}: {change_spec or 'no reason given'}"
                ),
            },
        )

    if scope == "module" and module_statement:
        # A remove / replace counts only for a top-level line of the file
        # (module_line_top_level); for any other line the operation is ignored
        # and the answer is a module-frame edit, as the rung's answers were.
        content = str(
            (step_input.context.get("target_file") or {}).get("content") or ""
        )
        top_level = operation != "add" and module_line_top_level(
            file_path, content, module_statement
        )
        logger.info(
            "Localization: %s → module-level line, %s%s (%s)",
            file_path,
            operation,
            "" if operation == "add" or top_level else " (not top level: ignored)",
            module_statement[:60],
        )
        if top_level:
            verb = "Remove" if operation == "remove" else "Replace"
            module_directive = f"{verb} the module-level line `{module_statement}`."
        else:
            module_directive = change_spec or directive
        return StepOutput(
            result={
                "localized_symbol_in_ast": False,
                "localized_module_fix": True,
                "localized_no_change": False,
                "module_operation": operation,
                "module_line_top_level": top_level,
            },
            observations=(
                f"Localized to module frame ({operation}): {module_statement[:60]}"
            ),
            context_updates={
                "module_statement": module_statement,
                "module_directive": module_directive,
                "localized_change_spec": change_spec,
            },
        )
    # Validate against the REAL AST — an invented symbol must not send the
    # patch flow into its bail loop.
    if symbol and symbol in names:
        logger.info("Localization: %s → symbol %s", file_path, symbol)
        return StepOutput(
            result={
                "localized_symbol_in_ast": True,
                "localized_module_fix": False,
                "localized_no_change": False,
            },
            observations=f"Localized to symbol {symbol}",
            context_updates={
                "localized_symbol": symbol,
                "localized_change_spec": change_spec,
            },
        )
    logger.info(
        "Localization: %s → no in-AST target (scope=%s, symbol=%r) — rewrite",
        file_path,
        scope,
        symbol[:40],
    )
    return fallthrough
