"""AST-aware editing actions — symbol extraction, selection, and rewriting.

Powers the ast_edit_session sub-flow: tree-sitter extracts symbols from
target files, presents them as a constrained menu, and the model rewrites
each selected symbol sequentially in a memoryful inference session.
"""

from __future__ import annotations

import ast as stdlib_ast
import json
import logging
import re
from typing import Any

from agent import languages
from agent.models import StepInput, StepOutput
from agent.repomap import extract_file_symbols, is_tree_sitter_available
from agent.markdown_fence import extract_code, why_no_code

logger = logging.getLogger(__name__)


def _ensure_parsed(value: Any) -> Any:
    """Ensure a value that may have been JSON-stringified through Jinja2 is parsed.

    When complex objects (lists/dicts) pass through flow input_map templates,
    they get serialized as Python repr strings or JSON strings. This helper
    safely parses them back to native types.
    """
    if isinstance(value, str) and value.strip():
        # Try JSON first
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            pass
        # Try Python literal eval for repr-style strings like "[{'key': 'val'}]"
        try:
            import ast

            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, dict)):
                return parsed
        except (ValueError, SyntaxError):
            pass
    return value


# ── extract_symbol_bodies ─────────────────────────────────────────────


# File extensions eligible for the surgical data-patch path (data_ops):
# YAML, TOML and JSON. A data file yields zero tree-sitter symbols, so it
# reaches the "no editable symbols" return below — that's where this flag routes
# file_ops to data_patch instead of a full rewrite.
# The data-patchable set lives in agent/languages.py (languages.is_data_patch).


def _data_patch_eligible(path: str) -> bool:
    return languages.is_data_patch(languages.ext_of(path))


def _build_symbol_table(file_path: str, file_content: str) -> list[dict[str, Any]]:
    """Extract the editable symbol table for one file.

    Shared by extract_symbol_bodies (the file_ops routing step) and
    load_next_file (the cross-file patch advance) so both produce
    identical entry shapes. Returns [] when tree-sitter is unavailable
    or the file has no editable symbols.
    """
    if not file_path or not file_content or not is_tree_sitter_available():
        return []

    defs, _refs = extract_file_symbols(file_path, file_content)

    # Filter to editable symbol kinds. "variable" covers module-level
    # assignments (things like _COMMAND_PATTERNS = [...]) — 88c showed
    # these need to be rewritable or add_symbol appends duplicates to
    # files that already contain the binding. The splicer handles them
    # via the same line-based replacement path as functions/classes
    # because _extract_python_tree_sitter now populates end_line and
    # byte offsets for variables. Imports are still excluded — rewriting
    # an individual import line is rarely the right fix (diagnose should
    # reach for rewrite of a block or patch of the importing function
    # instead).
    editable = [
        d for d in defs if d.kind in ("function", "method", "class", "variable")
    ]

    # Build symbol table with bodies extracted via line ranges.
    # Line-based extraction is more robust than byte offsets — line
    # boundaries never split mid-token or mid-docstring.
    content_lines = file_content.splitlines(keepends=True)
    symbol_table: list[dict[str, Any]] = []
    for sym in editable:
        qualified_name = f"{sym.parent}.{sym.name}" if sym.parent else sym.name
        if sym.line > 0 and sym.end_line >= sym.line:
            body = "".join(content_lines[sym.line - 1 : sym.end_line])
        else:
            body = ""
        symbol_table.append(
            {
                "name": qualified_name,
                "kind": sym.kind,
                "signature": sym.signature,
                "line": sym.line,
                "end_line": sym.end_line,
                "start_byte": sym.start_byte,
                "end_byte": sym.end_byte,
                "body": body,
                "parent": sym.parent,
            }
        )
    return symbol_table


_ACCESSOR_DECORATORS = ("setter", "getter", "deleter")


def _rebinds_on_purpose(node: Any) -> bool:
    """A Python definition that rebinds its name by design rather than
    replacing an earlier one: a property accessor (``@x.setter`` over
    ``def x``) or a ``typing.overload`` stub."""
    for d in getattr(node, "decorator_list", []):
        if (
            isinstance(d, stdlib_ast.Attribute)
            and isinstance(d.value, stdlib_ast.Name)
            and d.value.id == node.name
            and d.attr in _ACCESSOR_DECORATORS
        ):
            return True
        if (isinstance(d, stdlib_ast.Name) and d.id == "overload") or (
            isinstance(d, stdlib_ast.Attribute) and d.attr == "overload"
        ):
            return True
    return False


def _definition_count(
    file_path: str, file_content: str, symbol_table: list, target: str
) -> int:
    """How many definitions of ``target`` the file holds in the target's own
    scope: the module for a bare name, the class for ``Class.method``.

    Python is read with stdlib ast, where a definition that rebinds on purpose
    (_rebinds_on_purpose) does not count. A file that does not parse, and any
    other language, counts the symbol table's function, method and class
    entries of that name."""
    if file_path.endswith(".py"):
        try:
            body = stdlib_ast.parse(file_content).body
        except SyntaxError:
            body = None
        if body is not None:
            *parents, name = target.split(".")
            for parent in parents:
                cls = next(
                    (
                        n
                        for n in body
                        if isinstance(n, stdlib_ast.ClassDef) and n.name == parent
                    ),
                    None,
                )
                if cls is None:
                    return 0
                body = cls.body
            return sum(
                1
                for n in body
                if isinstance(
                    n,
                    (
                        stdlib_ast.FunctionDef,
                        stdlib_ast.AsyncFunctionDef,
                        stdlib_ast.ClassDef,
                    ),
                )
                and n.name == name
                and not _rebinds_on_purpose(n)
            )
    return sum(
        1
        for s in symbol_table
        if s.get("name") == target and s.get("kind") in ("function", "method", "class")
    )


def _name_bound_in_file(file_path: str, file_content: str, target: str) -> bool:
    """True when a Python file binds the bare name ``target`` somewhere other
    than as a definition the symbol table lists: an import, a local variable,
    a loop or ``with`` target, a parameter, an ``except ... as`` name. Such a
    name is in the file already, so it is not a symbol to add. False for a
    dotted target, another language, or a file that does not parse."""
    if "." in target or not file_path.endswith(".py"):
        return False
    try:
        tree = stdlib_ast.parse(file_content)
    except SyntaxError:
        return False
    for node in stdlib_ast.walk(tree):
        if isinstance(node, (stdlib_ast.Import, stdlib_ast.ImportFrom)):
            if any((a.asname or a.name.split(".")[0]) == target for a in node.names):
                return True
        elif isinstance(node, stdlib_ast.Name):
            if node.id == target and isinstance(node.ctx, stdlib_ast.Store):
                return True
        elif isinstance(node, stdlib_ast.arg):
            if node.arg == target:
                return True
        elif isinstance(node, stdlib_ast.ExceptHandler):
            if node.name == target:
                return True
    return False


def _lookup_symbol(symbol_table: list, qname: str) -> dict | None:
    """Resolve a (possibly qualified) symbol name against a symbol table.

    Tree-sitter may emit both plain and qualified forms (e.g.
    "pick_up_item" as a method AND "GameEngine.pick_up_item" — the
    unqualified name takes "parent: GameEngine"). Handles both forms so
    diagnose can reference by whichever convention it used.
    """
    if not qname or not symbol_table:
        return None
    by_name: dict[str, dict] = {}
    by_qualified: dict[str, dict] = {}
    for sym in symbol_table:
        if not isinstance(sym, dict):
            continue
        name = sym.get("name", "")
        parent = sym.get("parent") or ""
        if name:
            by_name[name] = sym
            if parent:
                by_qualified[f"{parent}.{name}"] = sym
            else:
                by_qualified[name] = sym
    # Prefer exact qualified match, then bare, then the "Class.method"
    # form where only the bare method name was extracted.
    hit = by_qualified.get(qname)
    if hit is not None:
        return hit
    hit = by_name.get(qname)
    if hit is not None:
        return hit
    if "." in qname:
        return by_name.get(qname.rsplit(".", 1)[1])
    return None


#: Names a diagnosis gives as its target symbol when it means the module and
#: no symbol in it (`<module>` is one too, and no identifier).
_MODULE_PLACEHOLDERS = frozenset({"module"})


async def action_extract_symbol_bodies(step_input: StepInput) -> StepOutput:
    """Extract the editable symbol table from the target file.

    Reads: context.target_file (path + content)
    Publishes: symbol_table (list of dicts)

    Each symbol_table entry:
        {
            "name": "GameEngine.process_command",
            "kind": "method",
            "signature": "def process_command(self, raw_input: str) -> str:",
            "line": 30,
            "end_line": 85,
            "start_byte": 450,
            "end_byte": 1820,
            "body": "def process_command(self, raw_input: str) -> str:\n    ...",
            "parent": "GameEngine"
        }

    """
    target_file = step_input.context.get("target_file", {})
    file_path = target_file.get("path", "")
    file_content = target_file.get("content", "")

    if not file_content or not file_path:
        return StepOutput(
            result={"symbols_extracted": 0},
            observations="No target file content available for symbol extraction",
            context_updates={"symbol_table": []},
        )

    if not is_tree_sitter_available():
        return StepOutput(
            result={
                "symbols_extracted": 0,
                "data_patch_eligible": _data_patch_eligible(file_path),
            },
            observations="tree-sitter not available — falling back to full rewrite",
            context_updates={"symbol_table": []},
        )

    # Extract the editable symbol table (shared helper with load_next_file).
    symbol_table = _build_symbol_table(file_path, file_content)

    if not symbol_table:
        return StepOutput(
            result={
                "symbols_extracted": 0,
                "data_patch_eligible": _data_patch_eligible(file_path),
            },
            observations=f"No editable symbols found in {file_path}",
            context_updates={"symbol_table": []},
        )

    # Phase D (patch redesign): check whether the diagnose-named
    # target_symbol is actually present in this file's AST. file_ops
    # uses this to decide between patch (symbol exists → rewrite its
    # body) and add_symbol (symbol missing → insert new). Reads the
    # input passed through from file_ops; empty string means diagnose
    # didn't name a symbol and the old AST-presence routing applies.
    target_symbol = (
        step_input.params.get("target_symbol", "")
        or step_input.context.get("target_symbol", "")
        or ""
    )
    target_symbol_in_ast = False
    if target_symbol:
        target_symbol_in_ast = any(s.get("name") == target_symbol for s in symbol_table)
    # Only a name (or a dotted name) can be a symbol to add: `<module>`, a
    # module-level line or a sentence describing a deletion is not one, and
    # file_ops routes such a target to localization instead of add_symbol.
    # Nor is the word a diagnosis writes for "the file itself", unless the
    # file defines a symbol of that name.
    target_symbol_is_identifier = (
        bool(target_symbol)
        and languages.is_symbol_name(file_path, target_symbol)
        and (target_symbol_in_ast or target_symbol not in _MODULE_PLACEHOLDERS)
    )
    # A target defined more than once (a stub or a second copy beside the real
    # one): patch rewrites one definition and cannot delete another, so
    # file_ops sends it to the whole-file rewrite.
    target_symbol_redefined = (
        target_symbol_in_ast
        and _definition_count(file_path, file_content, symbol_table, target_symbol) > 1
    )
    # A name the file binds without defining it as a symbol (an import, a
    # local, a parameter): not a symbol to add, so file_ops sends it to the
    # localization rung instead of add_symbol.
    target_name_bound = (
        bool(target_symbol)
        and not target_symbol_in_ast
        and _name_bound_in_file(file_path, file_content, target_symbol)
    )
    # A target the symbol edits take directly: a symbol name, defined once
    # (patched) or not at all and not otherwise bound (added). After a
    # module-frame edit file_ops continues only into such an edit.
    target_is_plain_symbol = (
        target_symbol_is_identifier
        and not target_symbol_redefined
        and not target_name_bound
    )

    return StepOutput(
        result={
            "symbols_extracted": len(symbol_table),
            "target_symbol_in_ast": target_symbol_in_ast,
            "target_symbol_named": bool(target_symbol),
            "target_symbol_is_identifier": target_symbol_is_identifier,
            "target_symbol_redefined": target_symbol_redefined,
            "target_name_bound": target_name_bound,
            "target_is_plain_symbol": target_is_plain_symbol,
        },
        observations=(
            f"Extracted {len(symbol_table)} editable symbols from {file_path}"
            + (
                f"; target_symbol={target_symbol!r} in_ast={target_symbol_in_ast}"
                f" identifier={target_symbol_is_identifier}"
                f" redefined={target_symbol_redefined}"
                f" bound={target_name_bound}"
                if target_symbol
                else ""
            )
        ),
        context_updates={"symbol_table": symbol_table},
    )


# ── start_edit_session ────────────────────────────────────────────────


async def action_start_edit_session(step_input: StepInput) -> StepOutput:
    """Start a memoryful inference session for the edit workflow.

    Opens a session, sends the initial context (file overview, task, mode),
    and returns the session ID.
    """
    effects = step_input.effects
    if not effects:
        return StepOutput.failed(
            "contract",
            "No effects interface — cannot start session",
            result={"session_started": False},
        )

    params = step_input.params
    file_path = params.get("file_path", step_input.context.get("file_path", ""))
    task_description = params.get("task_description", "")
    mode = params.get("mode", step_input.context.get("mode", "fix"))

    try:
        session_id = await effects.start_inference_session({"ttl_seconds": 600})
    except Exception as e:
        logger.error("Failed to start inference session: %s", e)
        return StepOutput.failed(
            "action",
            f"Failed to start inference session: {e}",
            result={"session_started": False},
        )

    # Send initial context to the session
    initial_prompt = (
        "You are a code editor. You will be shown a file's structure and asked "
        "to select which functions/classes to modify, then rewrite each one.\n\n"
        f"File: {file_path}\n"
        f"Task: {task_description}\n"
    )
    initial_prompt += f"Mode: {mode}\n"

    # ── Surface dependency signatures from file_context ──────────
    # The file_context projection provides import_deps with field_signatures
    # extracted from actual source code AST. Showing these gives the model
    # the constructor/function signatures of everything this file calls,
    # preventing blind editing where the model guesses at callee APIs.
    file_context = step_input.context.get("file_context")
    if isinstance(file_context, dict):
        import_deps = file_context.get("import_deps", [])
        dep_lines = []
        for dep in import_deps:
            if not isinstance(dep, dict):
                continue
            dep_file = dep.get("file", "")
            responsibility = dep.get("responsibility", "")
            if not dep_file:
                continue
            dep_lines.append(f"  {dep_file}: {responsibility}")
            # Show field signatures (class constructors)
            field_sigs = dep.get("field_signatures", {})
            if isinstance(field_sigs, dict):
                for cls_name, sig in field_sigs.items():
                    dep_lines.append(f"    {cls_name}({sig})")
            # Show top-level function signatures from symbol_bodies
            symbol_bodies = dep.get("symbol_bodies", {})
            if isinstance(symbol_bodies, dict):
                for sym_name, body in symbol_bodies.items():
                    # Extract just the def line for functions
                    if isinstance(body, str):
                        for line in body.splitlines():
                            stripped = line.strip()
                            if stripped.startswith("def "):
                                dep_lines.append(f"    {stripped}")
                                break
        if dep_lines:
            initial_prompt += (
                "\nDependency signatures (imports used by this file — READ ONLY):\n"
                + "\n".join(dep_lines)
                + "\n"
            )

        # File outline (Phase B1 — patch redesign): list all symbols in
        # this file with signatures + first-line docstrings so the model
        # sees what sibling methods exist. Prevents inventing parallel
        # methods (7e7's `.target`/`.direction` invention class) and
        # helps pick the right edit target when diagnose's suggestion
        # doesn't match exactly. Built from symbol_table that
        # extract_symbol_bodies already produced upstream.
        from agent.formatters import _format_file_outline

        symbol_table = step_input.context.get("symbol_table", []) or []
        outline_text = _format_file_outline(
            {"symbol_table": symbol_table, "target_file": file_path},
            namespaces={},
        )
        if outline_text:
            initial_prompt += "\n" + outline_text + "\n"

        # Data contracts: the architecture's data_shapes describe file
        # formats that loader/save/etc. are obligated to honor. Without
        # this, symbol-level edits can silently drift the contract        # (e.g. the b6c run, where the loader grew a required
        # `player_location` field that world.yaml never had). The
        # contract renderer produces a visually prominent MANDATORY
        # block, so the model treats key names as binding rather than
        # suggestive.
        from agent.renderers import render_data_contracts

        contract_text = render_data_contracts({"source": file_context}, namespaces={})
        if contract_text:
            initial_prompt += "\n" + contract_text + "\n"

    # Surface module-level imports — these are OUTSIDE all editable symbols
    # and cannot be changed by symbol-level rewrites. If the task requires
    # changing imports, the model should select "Full file rewrite" instead.
    file_content = step_input.params.get(
        "file_content", step_input.context.get("file_content", "")
    )
    if file_content:
        import_lines = [
            line
            for line in file_content.splitlines()
            if line.strip().startswith(("import ", "from "))
        ]
        if import_lines:
            initial_prompt += (
                "\nModule-level imports (OUTSIDE editable symbols — "
                "select 'Full file rewrite' if these need to change):\n"
                + "\n".join(f"  {line.strip()}" for line in import_lines)
                + "\n"
            )

    # Surface validation errors so the model knows what to fix
    validation_errors = step_input.context.get("validation_errors", "")
    if validation_errors:
        if isinstance(validation_errors, list):
            error_lines = []
            for err in validation_errors:
                if isinstance(err, dict):
                    name = err.get("name", "unknown check")
                    passed = err.get("passed", True)
                    if not passed:
                        stderr = err.get("stderr", "")
                        stdout = err.get("stdout", "")
                        output = stderr or stdout or "(no output)"
                        error_lines.append(f"  - {name}: {output}")
            if error_lines:
                initial_prompt += (
                    "\nValidation errors to fix:\n" + "\n".join(error_lines) + "\n"
                )
        elif isinstance(validation_errors, str) and validation_errors.strip():
            initial_prompt += f"\nValidation errors to fix:\n{validation_errors}\n"

    # NOTE: we deliberately do NOT send the initial prompt to the
    # model here — the "Acknowledge with 'ready'" ceremony that
    # used to live here was pure waste and, worse, required
    # max_tokens=20 to keep it cheap. That cap was catastrophic
    # for reasoning-model families: Nemotron-3-super (ChatML
    # prefilled thinking) spends thousands of tokens on reasoning
    # BEFORE emitting "ready", so the cap cut it mid-sentence,
    # producing outputs like
    # ``"We need to respond with 'eady' as per instruction..."``.
    #
    # We queue the seed as a session injection; the next real
    # inference in this session (begin_rewrite -> the rewrite turn)
    # consumes it via session_injections.consume(), so the seed and
    # that turn's prompt arrive as ONE inference. See
    # agent/session_injections.py for the pattern.
    from agent.session_injections import queue as queue_injection

    # Publish file_content and file_path into context so downstream steps
    # (rewrite_symbol, finalize) can access them without extra params.
    # (file_content already read above for import extraction)

    logger.info(
        "start_edit_session: publishing file_content type=%s len=%d | "
        "file_path=%r | from_params=%s from_context=%s",
        type(file_content).__name__,
        len(file_content) if isinstance(file_content, str) else -1,
        file_path,
        "file_content" in step_input.params,
        "file_content" in step_input.context,
    )

    # Queue the seed for the next real inference, which prepends it
    # via consume(). `selected_symbols` was seeded here for the
    # select_symbols menu loop; Phase C eliminated that loop
    # (patch.cue:76-79) and nothing reads the key any more.
    context_updates: dict[str, Any] = {
        "edit_session_id": session_id,
        "file_content": file_content,
        "file_path": file_path,
        "mode": mode,
    }
    queue_injection(context_updates, step_input.context, initial_prompt)

    return StepOutput(
        result={"session_started": True},
        observations=f"Edit session started: {session_id}",
        context_updates=context_updates,
    )


# ── prepare_next_rewrite ──────────────────────────────────────────────


def _bail_updates() -> dict[str, Any]:
    """Consistent context shape for prepare_next_rewrite's bail paths."""
    return {
        "rewrite_queue": [],
        "current_symbol": None,
        "cross_file_queue": [],
        "unresolved_symbols": [],
        "files_changed": [],
    }


async def action_prepare_next_rewrite(step_input: StepInput) -> StepOutput:
    """Pick the target symbol + seed the queues with any related symbols.

    Phase C (patch redesign): diagnose names the primary target_symbol
    that file_ops routed here. Phase E / 505 round extends that with an
    optional ``related_symbols`` list. Entries resolve against the
    current file's symbol table — same-file entries (bare names, or
    file-qualified ``path.py:Sym`` whose path matches the patch's
    file_path) seed rewrite_queue; file-qualified entries naming OTHER
    files are partitioned into cross_file_queue, which load_next_file
    drains after the current file's batch is written.

    Reads:
      context.target_symbol OR params.target_symbol — primary target
      params.related_symbols — list of qualified names to co-rewrite
      params.file_path — the current file (for same-file partitioning)
      context.symbol_table — AST-parsed symbols

    Publishes:
      current_symbol — the dict for the primary target
      rewrite_queue — list of dicts for co-dependent symbols in the
                      current file, drained FIFO after current_symbol.
      cross_file_queue — ordered [{"file": path, "symbols": [name, ...]}]
                         for entries living in other files.
      unresolved_symbols — entries that named nothing resolvable in the
                           current file. Surfaced in edit_summary by
                           finalize (no silent drops).
      files_changed — empty list; write_patched_file aggregates into it.
    """
    import os.path as _osp

    target_symbol = (
        step_input.context.get("target_symbol", "")
        or step_input.params.get("target_symbol", "")
        or ""
    )
    # related_symbols arrives via the step's params (patch.cue's
    # begin_rewrite declares {$ref: "input.related_symbols", default: []})
    related_raw = step_input.params.get("related_symbols", []) or []
    if isinstance(related_raw, str):
        # Defensive: collapse single-string to list.
        related_symbols = [s.strip() for s in related_raw.split(",") if s.strip()]
    elif isinstance(related_raw, list):
        related_symbols = [str(s).strip() for s in related_raw if str(s).strip()]
    else:
        related_symbols = []

    file_path = step_input.params.get(
        "file_path", step_input.context.get("file_path", "")
    )
    symbol_table = _ensure_parsed(step_input.context.get("symbol_table", []))

    if not target_symbol:
        return StepOutput(
            result={"has_next": False},
            observations="prepare_next_rewrite: no target_symbol in context",
            context_updates=_bail_updates(),
        )

    if not symbol_table:
        return StepOutput(
            result={"has_next": False},
            observations="prepare_next_rewrite: symbol_table empty",
            context_updates=_bail_updates(),
        )

    # Partition related_symbols: file-qualified entries (path:symbol)
    # naming a different file go to the cross-file queue; everything
    # else resolves against the current file's symbol table.
    norm_current = _osp.normpath(file_path) if file_path else ""
    local_names: list[str] = []
    cross_by_file: dict[str, list[str]] = {}
    cross_order: list[str] = []
    for entry in related_symbols:
        if ":" in entry:
            f_part, s_part = entry.split(":", 1)
            f_part, s_part = f_part.strip(), s_part.strip()
            if f_part and s_part and _osp.normpath(f_part) != norm_current:
                if f_part not in cross_by_file:
                    cross_by_file[f_part] = []
                    cross_order.append(f_part)
                cross_by_file[f_part].append(s_part)
                continue
            entry = s_part or entry
        local_names.append(entry)
    cross_file_queue = [{"file": f, "symbols": cross_by_file[f]} for f in cross_order]

    # Primary target: same single-symbol resolution as before.
    current = _lookup_symbol(symbol_table, target_symbol)
    if current is None:
        logger.warning(
            "prepare_next_rewrite: target_symbol %r not in symbol_table — "
            "file_ops routing should have caught this; falling through to bail",
            target_symbol,
        )
        return StepOutput(
            result={"has_next": False},
            observations=(
                f"Target symbol {target_symbol!r} not found in "
                f"{len(symbol_table)} extracted symbols"
            ),
            context_updates=_bail_updates(),
        )

    # Same-file related symbols: resolve each, record unresolvable.
    # Deduping against the primary and against earlier queue entries.
    # A symbol entry's name is its qualified name ("Class.method"), so the
    # name alone identifies it.
    queue: list[dict] = []
    primary_name = current.get("name", "")
    already_seen: set[str] = {primary_name}

    unresolved: list[str] = []
    for rname in local_names:
        sym = _lookup_symbol(symbol_table, rname)
        if sym is None:
            unresolved.append(f"{file_path}:{rname}" if file_path else rname)
            continue
        sname = sym.get("name", "")
        if sname in already_seen:
            continue
        already_seen.add(sname)
        queue.append(sym)

    obs_parts = [f"Prepared rewrite: {primary_name}"]
    if queue:
        qlist = ", ".join(s.get("name", "") for s in queue)
        obs_parts.append(f"queued {len(queue)} related: [{qlist}]")
    if cross_file_queue:
        obs_parts.append(
            "cross-file: "
            + ", ".join(f"{e['file']} ({len(e['symbols'])})" for e in cross_file_queue)
        )
    if unresolved:
        obs_parts.append(f"unresolved related_symbols: {unresolved}")
        logger.warning(
            "prepare_next_rewrite: %d related_symbols not in symbol_table: %s",
            len(unresolved),
            unresolved,
        )

    return StepOutput(
        result={"has_next": True},
        observations="; ".join(obs_parts),
        context_updates={
            "rewrite_queue": queue,
            "current_symbol": current,
            "cross_file_queue": cross_file_queue,
            "unresolved_symbols": unresolved,
            "files_changed": [],
        },
    )


async def action_load_next_file(step_input: StepInput) -> StepOutput:
    """Advance the cross-file patch batch to the next file.

    Pops entries off ``cross_file_queue`` until one yields a readable
    file with at least one resolvable symbol: reads it via
    effects.read_file, rebuilds the symbol table (same shape as
    extract_symbol_bodies), seeds current_symbol + rewrite_queue, and
    queues a session injection announcing the file switch so the
    memoryful edit session carries the cross-file contract forward.
    Files that can't be read or whose symbols all fail to resolve are
    recorded in unresolved_symbols (no silent drops) and skipped.

    Result: has_next (bool) — false when the queue is exhausted.
    Publishes: current_symbol, rewrite_queue, cross_file_queue,
               file_path, file_content, file_content_updated,
               symbol_table, unresolved_symbols
    """
    from agent.session_injections import queue as queue_injection

    effects = step_input.effects
    cross_file_queue = list(
        _ensure_parsed(step_input.context.get("cross_file_queue", [])) or []
    )
    unresolved = list(step_input.context.get("unresolved_symbols", []) or [])

    # Fold the data hop that just ran, if one did, into the walk's own record
    # (patch_data_file always returns to this step). The hop publishes
    # data_files_changed / data_edit and the NEXT hop would replace them, so
    # they are appended here and cleared: finalize reports every hop —
    # changed, no change needed, or not done (each a DataEdit).
    hop_files = list(step_input.context.get("data_hop_files") or [])
    hop_edits = list(step_input.context.get("data_hop_edits") or [])
    for f in step_input.context.get("data_files_changed") or []:
        if f and f not in hop_files:
            hop_files.append(f)
    edit = step_input.context.get("data_edit")
    if edit:
        hop_edits.append(edit)
    folded: dict[str, Any] = {
        "data_hop_files": hop_files,
        "data_hop_edits": hop_edits,
        "data_files_changed": [],
        "data_edit": {},
    }

    def _exhausted(observation: str) -> StepOutput:
        return StepOutput(
            result={"has_next": False},
            observations=observation,
            context_updates={
                "cross_file_queue": [],
                "unresolved_symbols": unresolved,
                "current_symbol": None,
                "rewrite_queue": [],
                **folded,
            },
        )

    if not effects:
        for entry in cross_file_queue:
            unresolved.extend(f"{entry['file']}:{s}" for s in entry.get("symbols", []))
        return _exhausted("load_next_file: no effects — cross-file entries dropped")

    while cross_file_queue:
        entry = cross_file_queue.pop(0)
        fpath = str(entry.get("file", ""))
        names = [str(s) for s in entry.get("symbols", []) if str(s)]
        if not fpath or not names:
            continue

        try:
            fc = await effects.read_file(fpath)
        except Exception as e:  # noqa: BLE001 - unreadable file → record + skip
            logger.warning("load_next_file: read failed for %s: %s", fpath, e)
            fc = None
        if fc is None or not getattr(fc, "exists", False) or not fc.content:
            unresolved.extend(f"{fpath}:{s}" for s in names)
            continue

        # DATA FILES TAKE THE DATA PATH (2026-08-06). A data file has no
        # symbol table — extract_file_symbols returns nothing for JSON/YAML —
        # so every requested name used to land in `unresolved` and the entry
        # was skipped with only an INFO line, while the flow reported
        # success. Observed live: a diagnosis named `world.json:monsters` in
        # related_symbols (lower the Stone Guard's health), the walk reached
        # world.json, resolved nothing, and the prescription evaporated.
        # The machinery for this already exists — the data_patch flow edits
        # a data file whole or walks it path-by-path — the walk just never
        # routed to it. Publish the file and the requested sections; the
        # flow's resolver branches to patch_data_file.
        from agent import languages as _languages

        if _languages.is_data_path(fpath):
            logger.info(
                "load_next_file: %s is a data file — routing %s to data_patch",
                fpath,
                names,
            )
            return StepOutput(
                result={"has_next": True, "is_data_file": True},
                observations=(
                    f"Cross-file batch: {fpath} is a data file — "
                    f"dispatching data_patch for sections {names}"
                ),
                context_updates={
                    "cross_file_queue": cross_file_queue,
                    "unresolved_symbols": unresolved,
                    "file_path": fpath,
                    "file_content": fc.content,
                    "data_sections": names,
                    # No symbol machinery for a data hop.
                    "current_symbol": None,
                    "rewrite_queue": [],
                    **folded,
                },
            )

        symbol_table = _build_symbol_table(fpath, fc.content)
        resolved: list[dict] = []
        seen: set[str] = set()
        for name in names:
            sym = _lookup_symbol(symbol_table, name)
            if sym is None:
                unresolved.append(f"{fpath}:{name}")
                continue
            squal = (
                f"{sym.get('parent')}.{sym.get('name')}"
                if sym.get("parent")
                else sym.get("name", "")
            )
            if squal in seen:
                continue
            seen.add(squal)
            resolved.append(sym)
        if not resolved:
            continue

        current, queue = resolved[0], resolved[1:]
        updates: dict[str, Any] = {
            "current_symbol": current,
            "rewrite_queue": queue,
            "cross_file_queue": cross_file_queue,
            "file_path": fpath,
            "file_content": fc.content,
            "file_content_updated": fc.content,
            "symbol_table": symbol_table,
            "unresolved_symbols": unresolved,
            **folded,
        }
        queue_injection(
            updates,
            step_input.context,
            f"[Now editing {fpath} — continue applying the same cross-file "
            f"contract described in the task.]",
        )
        return StepOutput(
            result={"has_next": True},
            observations=(
                f"Advanced to {fpath}: {len(resolved)} symbol(s) queued, "
                f"{len(cross_file_queue)} file(s) remaining"
            ),
            context_updates=updates,
        )

    return _exhausted(
        "Cross-file queue exhausted"
        + (f"; unresolved: {unresolved}" if unresolved else "")
    )


async def action_write_patched_file(step_input: StepInput) -> StepOutput:
    """Write the current file's accumulated splices to disk.

    Runs when the current file's rewrite queue drains — before
    advance_file moves the batch to the next file. Aggregates
    files_changed across the batch and records a per-file summary
    fragment (which symbols were rewritten) for finalize's
    edit_summary. The write goes through ``write_edit`` (kind symbols): the
    repair path policy, elision on the rewritten bodies, the python floor.

    Result: write_success (bool).
    Publishes: files_changed, edit_summary_parts
    """
    effects = step_input.effects
    file_path = step_input.context.get("file_path", "")
    file_content = step_input.context.get("file_content_updated", "")
    files_changed = list(step_input.context.get("files_changed", []) or [])
    summary_parts = list(step_input.context.get("edit_summary_parts", []) or [])
    already_rewritten = step_input.context.get("already_rewritten", {}) or {}

    if not effects or not file_path or not file_content:
        return StepOutput(
            result={"write_success": False},
            observations=(
                f"write_patched_file: nothing to write "
                f"(file_path={file_path!r}, content={len(file_content)} chars)"
            ),
            context_updates={
                "files_changed": files_changed,
                "edit_summary_parts": summary_parts,
            },
        )

    prefix = f"{file_path}:"
    rewritten = [k[len(prefix) :] for k in already_rewritten if k.startswith(prefix)]
    if not rewritten:
        # Every rewrite for this file was rejected — file_content_updated
        # still holds the original content. Skip the write so an unchanged
        # file isn't reported as changed; continue to the next file in the
        # batch (its symbols are independent of this file's failure).
        summary_parts.append(f"{file_path}: no rewrites landed (all rejected)")
        return StepOutput(
            result={"write_success": True},
            observations=f"No rewrites landed for {file_path} — skipping write",
            context_updates={
                "files_changed": files_changed,
                "edit_summary_parts": summary_parts,
            },
        )

    # The authored text is this file's rewritten bodies, not the code
    # around them: the write path's elision guard reads only that.
    from agent.actions.file_ops_actions import EDIT_SYMBOLS, write_edit

    authored = "\n".join(
        str(body) for k, body in already_rewritten.items() if k.startswith(prefix)
    )
    try:
        out = await write_edit(effects, EDIT_SYMBOLS, file_path, file_content, authored)
        write_success = out.written
        write_error = out.error
    except Exception as e:  # noqa: BLE001 - surfaced via result + summary
        write_success = False
        write_error = str(e)

    if write_success:
        files_changed.append(file_path)
        summary_parts.append(f"{file_path}: rewrote {', '.join(rewritten)}")
        observation = f"Wrote {file_path} ({len(file_content)} chars)"
    else:
        summary_parts.append(f"{file_path}: write FAILED ({write_error})")
        observation = f"Write failed for {file_path}: {write_error}"
        logger.error("write_patched_file: %s", observation)

    return StepOutput(
        result={"write_success": write_success},
        observations=observation,
        context_updates={
            "files_changed": files_changed,
            "edit_summary_parts": summary_parts,
        },
    )


# ── build_call_graph ─────────────────────────────────────────────────
#
# Phase B2 (patch redesign): produce a structural context block for the
# symbol about to be rewritten. Scans project .py files for callers of
# current_symbol (who uses this), extracts callees from current_symbol's
# body (what this invokes). Prevents the invention class of regressions
# (7e7's `.target`, 128's `CommandParser` import omission) by grounding
# the rewrite in the symbol's actual contract.


async def action_build_call_graph(step_input: StepInput) -> StepOutput:
    """Build a structural call-graph block for ``current_symbol``.

    Reads:
      context.current_symbol — dict with name, body, etc.
      context.symbol_table   — full target-file symbol list (for innermost caller resolution)
      context.file_path      — target file path (excluded from self-caller search)
      input.working_directory — project root; scan .py files here

    Publishes:
      context.call_graph_block — formatted text block, or empty string
        when no signal found. Rewrite templates interpolate this via
        {context.call_graph_block}.

    Ignores non-Python projects silently — the formatter returns empty
    for them, and the templates handle empty interpolation cleanly.
    """
    current_symbol = step_input.context.get("current_symbol")
    if not isinstance(current_symbol, dict):
        return StepOutput(
            result={"built": False},
            observations="No current_symbol in context — skipping call-graph build",
            context_updates={"call_graph_block": ""},
        )

    symbol_name = current_symbol.get("name", "")
    if not symbol_name:
        return StepOutput(
            result={"built": False},
            observations="current_symbol has no name — skipping call-graph build",
            context_updates={"call_graph_block": ""},
        )

    # Gather project files. working_directory comes through params (if
    # the step config passed it explicitly) or falls back to context.
    # Using pathlib for portability.
    from pathlib import Path

    working_dir = (
        step_input.params.get("working_directory")
        or step_input.context.get("working_directory")
        or ""
    )
    project_files: dict[str, str] = {}
    if working_dir:
        root = Path(working_dir)
        if root.is_dir():
            # Walk .py files. Cap at a reasonable count so a large repo
            # doesn't stall the flow — 200 files covers the challenge
            # project sizes we've been running comfortably, and well
            # beyond. We read at most 200 files; anything larger and
            # we'd want incremental tree-sitter indexing anyway.
            collected = 0
            for path in root.rglob("*.py"):
                # Skip common noise dirs — .venv, __pycache__, site-packages.
                rel = path.relative_to(root)
                parts = rel.parts
                if any(
                    p
                    in {
                        ".venv",
                        "venv",
                        "__pycache__",
                        "site-packages",
                        ".git",
                        "node_modules",
                    }
                    for p in parts
                ):
                    continue
                try:
                    content = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                project_files[str(rel)] = content
                collected += 1
                if collected >= 200:
                    break

    from agent.formatters import _format_call_graph

    target_file = step_input.context.get("file_path", "") or ""
    symbol_table = step_input.context.get("symbol_table") or []

    block = _format_call_graph(
        {
            "target_symbol": symbol_name,
            "target_file": target_file,
            "symbol_table": symbol_table,
            "project_files": project_files,
        },
        namespaces={},
    )

    return StepOutput(
        result={"built": True, "has_block": bool(block)},
        observations=(
            f"Call graph for {symbol_name}: "
            f"{'populated' if block else 'no signal'} "
            f"(scanned {len(project_files)} project files)"
        ),
        context_updates={"call_graph_block": block},
    )


# ── rewrite_symbol_turn ──────────────────────────────────────────────


def _render_wrapper_turn(
    step_input: StepInput, fallback_prompt: str
) -> tuple[str, dict[str, Any]]:
    """The prompt and the ``session_inference`` config of a turn-wrapper
    action (rewrite_symbol_turn, capture_bail_turn).

    The prompt is the step's turn rendered over the flow inputs and context
    (the step's pre_compute values are already in the context: the runtime
    runs them before a custom action), or `fallback_prompt` when the step has
    no turn. The config comes from the flow defaults, the step config, then
    the turn config: the temperature as written ("t*0.4" when none is; the
    effects resolve a relative ``t*N`` against the model's default, as on
    every runtime-owned turn) and the effort resolved by the runtime's own
    resolver (``agent.reasoning_router.resolve_effort``: the explicit cue
    value, ``OURO_REASONING_OFF``).
    """
    from agent.reasoning_router import resolve_effort
    from agent.runtime import render_turn_prompt

    turn = step_input.turn
    if turn is None:
        prompt = fallback_prompt
    else:
        # Flow inputs (change_spec, target_symbol, target_file_path, ...)
        # reach the template through the input namespace; without them every
        # ``{input.change_spec}`` rendered empty (the 902 run).
        namespaces = {
            "input": dict(step_input.inputs) if step_input.inputs else {},
            "context": dict(step_input.context),
            "meta": {
                "flow_name": step_input.meta.flow_name,
                "step_id": step_input.meta.step_id,
            },
        }
        prompt = render_turn_prompt(turn, namespaces)

    merged = {**(step_input.config or {})}
    if turn is not None and turn.config:
        merged.update(turn.config)
    temperature = merged.get("temperature")
    effort = resolve_effort(step_name=step_input.meta.step_id, step_config=merged)
    config: dict[str, Any] = {
        "temperature": "t*0.4" if temperature is None else temperature
    }
    if effort is not None:  # 0 is a request ("no thinking"), not an absence
        config["effort"] = effort
    return prompt, config


async def action_rewrite_symbol_turn(step_input: StepInput) -> StepOutput:
    """Rewrite one symbol in the memoryful session.

    Sends the current symbol body to the session, receives the rewritten
    version, splices it into the file content, and re-parses with tree-sitter
    to get updated byte offsets for remaining symbols.

    Step C Batch E: prompt construction moved to the attached #Turn
    declaration (see patch.cue's rewrite_symbol step). Kind-aware
    instruction selection happens via pre_compute emitting
    `context.kind_instruction_template` which the turn's instruction
    section resolves through a Ref-typed template field.

    The wrapper keeps what the schema can't express: kind-mismatch
    validation after inference + targeted correction re-prompt.
    """
    effects = step_input.effects
    session_id = step_input.context.get("edit_session_id", "")

    # ── Normal rewrite mode ──────────────────────────────────────
    current_symbol = _ensure_parsed(step_input.context.get("current_symbol"))
    queue = list(_ensure_parsed(step_input.context.get("rewrite_queue", [])) or [])
    file_content = step_input.context.get(
        "file_content_updated",
        step_input.context.get("file_content", ""),
    )
    # Also try to get from params (passed via input_map)
    if not file_content:
        file_content = step_input.params.get("file_content", "")
    file_path = step_input.params.get(
        "file_path", step_input.context.get("file_path", "")
    )
    mode = step_input.params.get("mode", step_input.context.get("mode", "fix"))

    if not effects or not session_id or not current_symbol or not file_content:
        # Detailed diagnostic logging — identify exactly which value is falsy
        missing = []
        if not effects:
            missing.append("effects=None")
        if not session_id:
            missing.append(f"session_id={session_id!r}")
        if not current_symbol:
            missing.append(
                f"current_symbol={type(current_symbol).__name__}:"
                f"{repr(current_symbol)[:200]}"
            )
        if not file_content:
            missing.append(
                f"file_content={type(file_content).__name__}:"
                f"{repr(file_content)[:200]}"
            )
        # Log what IS available for cross-reference
        logger.error(
            "rewrite_symbol_turn BAIL: missing=[%s] | "
            "context_keys=%s | params_keys=%s | "
            "file_content_type=%s len=%d | "
            "current_symbol_type=%s",
            ", ".join(missing),
            list(step_input.context.keys()),
            list(step_input.params.keys()),
            type(file_content).__name__,
            len(file_content) if isinstance(file_content, str) else -1,
            type(current_symbol).__name__,
        )
        return StepOutput.failed(
            "contract",
            f"BAIL: {', '.join(missing)}",
            result={"rewrite_success": False, "has_next": False},
        )

    # Build the rewrite prompt from the attached turn declaration.
    # The turn carries dynamic instruction template selection per
    # symbol kind via a Ref-typed template field (see pre_compute
    # select_rewrite_instruction_template).
    body = current_symbol.get("body", "")
    name = current_symbol.get("name", "unknown")
    kind = current_symbol.get("kind", "function")

    # Without a turn (patch.cue declares one): a minimal rewrite request.
    mode_guidance = {
        "fix": "Fix the specific issue described.",
        "refactor": "Improve structure while preserving behavior.",
    }.get(mode, "Apply the requested change.")
    prompt, session_config = _render_wrapper_turn(
        step_input,
        f"Rewrite this {kind}. Produce the COMPLETE new version.\n\n"
        f"Current implementation:\n```\n{body}\n```\n\n{mode_guidance}",
    )
    kind_label = "class" if kind == "class" else "function"

    # Pending session injections (the edit-session seed from
    # start_edit_session, file-switch notices in cross-file batches)
    # ride the first inference of this turn. ``injection_clears`` must
    # be merged into the context_updates of every return path after a
    # delivered inference, so the queue isn't replayed on later turns.
    # The exception path deliberately does NOT clear — delivery is
    # unconfirmed there, and re-delivering a notice beats losing it.
    from agent.session_injections import consume as consume_injections

    injection_clears: dict[str, Any] = {}

    async def _do_inference(p: str) -> str:
        """Run inference in the session and return stripped response text.

        No ``max_tokens`` override: rewrites of large function bodies
        must not be silently truncated mid-code by a fixed cap. Falls
        through to LLMVP's configured default (see
        config.generation.max_tokens_default on the active model).
        If the model ever genuinely runs away here, the
        truncated flag surfaces it — a silent cap was the failure
        mode we cannot afford on code output.
        """
        nonlocal injection_clears
        if not injection_clears:
            p, injection_clears = consume_injections(step_input.context, p)
        r = await effects.session_inference(
            session_id,
            p,
            dict(session_config),
        )
        return r.text.strip() if r.text else ""

    # Symbols that RESOLVED but produced no usable body. Distinct from
    # unresolved_symbols (never in the AST): these were found, queued, and
    # then lost — so without recording them the batch reports the same
    # success whether it applied 5 of 5 or 1 of 5. Observed 2026-08-09: a
    # dead inference session turned a 5-symbol patch into a 1-symbol patch
    # and finalize still returned success.
    dropped = list(step_input.context.get("dropped_rewrites", []) or [])

    try:
        response = await _do_inference(prompt)
    except Exception as e:
        logger.error("Rewrite turn failed for %s: %s", name, e)
        dropped.append(f"{name} (inference error: {str(e)[:80]})")
        return StepOutput(
            result={"rewrite_success": False, "has_next": len(queue) > 0},
            observations=f"Rewrite failed for {name}: {e}",
            context_updates={
                "current_symbol": queue.pop(0) if queue else None,
                "rewrite_queue": queue,
                "dropped_rewrites": dropped,
            },
        )

    # Extract code from response. Import lines the reply puts above the
    # symbol are not part of it: they go to the module-frame editor
    # (needed_imports, file_ops' next_import_fix), never into the splice.
    from agent.actions.frame_actions import split_leading_imports

    reply_imports: list[str] = []

    def _symbol_code(text: str) -> str:
        nonlocal reply_imports
        reply_imports, code = split_leading_imports(file_path, extract_code(text))
        return code

    new_body = _symbol_code(response)

    if not new_body.strip():
        cause = why_no_code(response)
        logger.warning("No rewrite for %s: %s", name, cause)
        has_next = len(queue) > 0
        dropped.append(f"{name} ({cause})")
        return StepOutput(
            result={"rewrite_success": False, "has_next": has_next},
            observations=f"No rewrite for {name}: {cause}",
            context_updates={
                **injection_clears,
                "current_symbol": queue.pop(0) if queue else None,
                "rewrite_queue": queue,
                "file_content_updated": file_content,
                "dropped_rewrites": dropped,
            },
        )

    # ── Structural validation: verify the replacement preserves symbol kind ──
    #
    # Use stdlib ast.parse to check the top-level node type of the LLM's
    # output. If a class was replaced with a function (or vice versa),
    # re-prompt once. If the retry also fails, reject the splice.

    kind_ok = _validate_symbol_kind(new_body, kind)

    if not kind_ok:
        logger.warning(
            "Symbol kind mismatch for %s: expected %s, got different node type — re-prompting",
            name,
            kind,
        )
        correction_prompt = (
            f"Your previous response produced a {_detect_kind(new_body) or 'unknown'} "
            f"but the symbol '{name}' is a {kind_label}. "
            f"You MUST produce a {kind_label} definition.\n\n"
            f"Produce the COMPLETE rewritten {kind_label} — nothing else:\n"
            f"```\n{body}\n```"
        )

        try:
            retry_response = await _do_inference(correction_prompt)
            new_body = _symbol_code(retry_response)
            kind_ok = (
                _validate_symbol_kind(new_body, kind) if new_body.strip() else False
            )
        except Exception as e:
            logger.warning("Re-prompt for kind correction failed: %s", e)
            kind_ok = False

        if not kind_ok:
            logger.error(
                "Symbol kind mismatch persists for %s after re-prompt — rejecting splice",
                name,
            )
            has_next = len(queue) > 0
            dropped.append(f"{name} (refused: the reply was not a {kind_label})")
            return StepOutput(
                result={"rewrite_success": False, "has_next": has_next},
                observations=f"Kind mismatch for {name}: expected {kind}, replacement is wrong type",
                context_updates={
                    **injection_clears,
                    "current_symbol": queue.pop(0) if queue else None,
                    "rewrite_queue": queue,
                    "file_content_updated": file_content,
                    "dropped_rewrites": dropped,
                },
            )

    # ── Scope-violation gate: reject multi-definition responses ──
    #
    # 88c audit found that when the LLM ignores ``scope: "symbol"``
    # and produces an entire file (or multiple top-level symbols)
    # in response to a single-symbol rewrite, the splicer pastes
    # that full content into the target's line range — creating
    # duplicate definitions. Python tolerates duplicates (second
    # def shadows the first) so the post-splice parse gate does
    # NOT catch this — files get written with shadowed symbols
    # that corrupt runtime behavior. 88c's _COMMAND_PATTERNS
    # triple definition via add_symbol was one route; an LLM
    # emitting the whole file through patch is the other.
    #
    # The fix: count top-level definitions in the replacement. The
    # model was asked to rewrite ONE symbol, so the output should
    # have exactly one top-level class / function / assignment. If
    # it has more, re-prompt once with the symbol's kind stated
    # explicitly and scope reinforced. If the retry also fails,
    # reject the splice — the file stays untouched and the step
    # reports failure (the flow's retry loop will handle it).
    #
    # Only gated on .py (stdlib ast is Python-only).
    if file_path.endswith(".py"):
        def_count = _count_top_level_defs(new_body)
        if def_count > 1:
            logger.warning(
                "Scope violation for %s: LLM emitted %d top-level definitions "
                "(expected exactly 1) — re-prompting",
                name,
                def_count,
            )
            scope_prompt = (
                f"Your previous response contained {def_count} top-level "
                f"definitions, but you were asked to rewrite ONLY the single "
                f"{kind_label} '{name}'. A full-file or multi-symbol response "
                f"would be spliced into the target's line range, creating "
                f"duplicate definitions that corrupt the file.\n\n"
                f"Produce ONLY the rewritten '{name}' {kind_label} — no "
                f"surrounding code, no other functions or classes. Exactly "
                f"one top-level definition (an import it needs may stand "
                f"above it):\n"
                f"```\n{body}\n```"
            )
            try:
                retry_response = await _do_inference(scope_prompt)
                retry_body = _symbol_code(retry_response)
                retry_count = (
                    _count_top_level_defs(retry_body) if retry_body.strip() else 0
                )
                retry_kind_ok = (
                    _validate_symbol_kind(retry_body, kind)
                    if retry_body.strip()
                    else False
                )
                if retry_count == 1 and retry_kind_ok:
                    new_body = retry_body
                    def_count = 1
                else:
                    logger.error(
                        "Scope violation persists for %s after re-prompt "
                        "(count=%d, kind_ok=%s) — rejecting splice",
                        name,
                        retry_count,
                        retry_kind_ok,
                    )
                    has_next = len(queue) > 0
                    dropped.append(
                        f"{name} (refused: the reply held {def_count} "
                        f"definitions, the retry {retry_count})"
                    )
                    return StepOutput(
                        result={"rewrite_success": False, "has_next": has_next},
                        observations=(
                            f"Scope violation for {name}: replacement had "
                            f"{def_count} top-level definitions; retry had "
                            f"{retry_count}; file left untouched"
                        ),
                        context_updates={
                            **injection_clears,
                            "current_symbol": queue.pop(0) if queue else None,
                            "rewrite_queue": queue,
                            "file_content_updated": file_content,
                            "dropped_rewrites": dropped,
                        },
                    )
            except Exception as e:
                logger.warning("Re-prompt for scope correction failed: %s", e)
                has_next = len(queue) > 0
                dropped.append(
                    f"{name} (refused: the scope retry failed: {str(e)[:80]})"
                )
                return StepOutput(
                    result={"rewrite_success": False, "has_next": has_next},
                    observations=(
                        f"Scope violation for {name}: retry failed with {e}; "
                        f"file left untouched"
                    ),
                    context_updates={
                        **injection_clears,
                        "current_symbol": queue.pop(0) if queue else None,
                        "rewrite_queue": queue,
                        "file_content_updated": file_content,
                        "dropped_rewrites": dropped,
                    },
                )

    # ── Indentation alignment ─────────────────────────────────────
    #
    # The LLM produces code at its "natural" indentation (column 0 for
    # a standalone function).  If the original symbol was indented (e.g.
    # a method inside a class), we must re-indent the replacement to
    # match.  Without this, methods can be ejected from their class body.
    start_line = current_symbol.get("line", 0)
    end_line = current_symbol.get("end_line", 0)

    if start_line >= 1:
        file_lines = file_content.splitlines(keepends=True)
        original_first_line = (
            file_lines[start_line - 1] if start_line <= len(file_lines) else ""
        )
        target_indent = _get_indentation(original_first_line)
        new_body = _reindent(new_body, target_indent)
        logger.debug(
            "Indentation alignment for %s: target=%r",
            name,
            target_indent,
        )

    # Splice the new body into the file content at line boundaries.
    #
    # Line-based splicing is more robust than byte-offset splicing:
    # line boundaries never cut mid-token, mid-docstring, or mid-comment.
    # Tree-sitter's line numbers (1-indexed, decorator-adjusted) give us
    # clean boundaries that align with how the LLM sees the code.
    if start_line < 1 or end_line < start_line:
        # Fallback to byte splice if line numbers are missing/invalid
        logger.warning(
            "Invalid line range for %s (%d-%d), falling back to byte splice",
            name,
            start_line,
            end_line,
        )
        start_byte = current_symbol.get("start_byte", 0)
        end_byte = current_symbol.get("end_byte", 0)
        content_bytes = file_content.encode("utf-8")
        new_body_bytes = new_body.encode("utf-8")
        updated_bytes = (
            content_bytes[:start_byte] + new_body_bytes + content_bytes[end_byte:]
        )
        updated_content = updated_bytes.decode("utf-8", errors="replace")
        # 1-indexed line span the new body occupies in updated_content — used
        # by the post-splice gate to tell "this splice is bad" from "this file
        # was already broken somewhere else".
        _body_start = (
            content_bytes[:start_byte].decode("utf-8", errors="replace").count("\n") + 1
        )
        _body_end = _body_start + max(len(new_body.splitlines()) - 1, 0)
    else:
        file_lines = file_content.splitlines(keepends=True)
        # start_line and end_line are 1-indexed; end_line is inclusive
        before = file_lines[: start_line - 1]
        after = file_lines[end_line:]

        # Ensure new_body ends with a newline so the splice doesn't
        # merge the last line of the new body with the first line after
        if new_body and not new_body.endswith("\n"):
            new_body += "\n"

        updated_content = "".join(before) + new_body + "".join(after)
        _body_start = len(before) + 1
        _body_end = _body_start + max(len(new_body.splitlines()) - 1, 0)

    # ── Post-splice parse gate ───────────────────────────────────
    #
    # Belt-and-suspenders: even with kind validation and indentation
    # alignment, splice can produce malformed output when the LLM
    # emits inconsistent indentation or drops structural lines. Parse
    # the full post-splice file and reject the splice if it doesn't
    # parse — the corruption goes into observations, the file is left
    # untouched, and the flow takes the reject branch the same as a
    # kind-mismatch rejection.
    #
    # Only gated on .py today because stdlib ast only parses Python.
    # If tree-sitter grammars for other languages are added later, a
    # corresponding per-language parse check should replace this one.
    #
    # NEUTRALISED FOR ALREADY-BROKEN FILES (2026-07-31). Parsing the WHOLE file
    # and reverting on ANY error made this guard a trap: it also reverted
    # splices that had genuinely REPAIRED their own symbol, whenever a
    # pre-existing error survived in a DIFFERENT symbol the editor could not
    # reach. Progress could never accumulate.
    #
    # gemma-4-31b, tier_20260731-050209 arm07: `game_engine.py` carried five
    # syntax errors — three inside `GameEngine.process_command`, and two that
    # WERE the `def` lines of two sibling helpers. All 51 repair attempts
    # targeted process_command, correctly. Fourteen of them fixed it and the
    # parse advanced to the siblings (lines 140-155); every one was thrown away,
    # restoring the original, so 37 later attempts restarted from a file an
    # earlier attempt had already partially repaired. Two hours, zero progress.
    # The unreachable symbols were also UNNAMEABLE — `def 8_world_rooms_get` —
    # so no symbol-scoped editor could ever have addressed them.
    #
    # The guard's real job is "do not let a splice corrupt a WORKING file", and
    # that is preserved exactly: if the file parsed before, any post-splice error
    # still reverts. What changes is the already-broken case — there, a splice is
    # rejected only when the error falls INSIDE the body it just wrote. An error
    # elsewhere is pre-existing damage this edit was never scoped to fix, and
    # keeping the improvement is strictly better than restoring the original.
    if file_path.endswith(".py"):
        try:
            stdlib_ast.parse(updated_content)
        except SyntaxError as e:
            pre_broken = False
            try:
                stdlib_ast.parse(file_content)
            except SyntaxError:
                pre_broken = True

            # Line span the splice actually wrote, set by BOTH assembly
            # branches above.
            body_start, body_end = _body_start, _body_end
            inside_new_body = (
                e.lineno is not None and body_start <= e.lineno <= body_end
            )

            if pre_broken and not inside_new_body:
                logger.warning(
                    "Post-splice parse still fails for %s at line %s, but the "
                    "file was ALREADY broken and the error is OUTSIDE the "
                    "spliced body (%s, lines %d-%d) — keeping the splice; "
                    "reverting would discard a real repair",
                    file_path,
                    e.lineno,
                    name,
                    body_start,
                    body_end,
                )
            else:
                logger.warning(
                    "Post-splice parse failed for %s (symbol %s): %s — "
                    "rejecting splice, keeping previous file_content",
                    file_path,
                    name,
                    e,
                )
                has_next = len(queue) > 0
                dropped.append(
                    f"{name} (refused: the spliced file does not parse: "
                    f"{e.msg} at line {e.lineno})"
                )
                return StepOutput(
                    result={"rewrite_success": False, "has_next": has_next},
                    observations=(
                        f"Splice rejected for {name}: post-splice parse error "
                        f"({e.msg} at line {e.lineno}). File unchanged."
                    ),
                    context_updates={
                        **injection_clears,
                        "current_symbol": queue.pop(0) if queue else None,
                        "rewrite_queue": queue,
                        # Preserve the pre-splice content — critical: do NOT
                        # publish the corrupted updated_content downstream.
                        "file_content_updated": file_content,
                        "dropped_rewrites": dropped,
                    },
                )

    # The splice moved everything below it: find the queued symbols again.
    # One that is no longer in the file is recorded as dropped (finalize
    # reports it and raises the warning), never spliced at its old lines.
    lost: list[str] = []
    if queue:
        queue, lost = _recalculate_queue_offsets(updated_content, file_path, queue)
        dropped.extend(
            f"{lost_name} (no longer in the file after {name} was rewritten)"
            for lost_name in lost
        )

    # Pop next symbol
    has_next = len(queue) > 0
    next_symbol = queue.pop(0) if has_next else None

    # 505 round — track what we just rewrote so later rewrites in
    # the same batch can see it. The turn template reads
    # ``context.already_rewritten`` (via a pre_compute formatter) to
    # render an "Other symbols changing in this same batch" block
    # that gives co-dependent rewrites visibility into their
    # neighbors' final shape. Empty until first successful rewrite.
    # Keys are file-qualified ("path.py:Class.method") so cross-file
    # batches stay unambiguous and write_patched_file can attribute
    # rewrites to the file being written.
    already_rewritten = dict(step_input.context.get("already_rewritten", {}) or {})
    # A symbol entry's name is its qualified name ("Class.method").
    qual = current_symbol.get("name", "")
    if qual:
        already_rewritten[f"{file_path}:{qual}" if file_path else qual] = new_body

    needed_imports = list(step_input.context.get("needed_imports") or []) + [
        {"file": file_path, "statement": s} for s in reply_imports
    ]
    return StepOutput(
        result={
            "rewrite_success": True,
            "has_next": has_next or next_symbol is not None,
        },
        observations=f"Rewrote {name} ({len(new_body)} chars)"
        + (f"; it needs {'; '.join(reply_imports)}" if reply_imports else "")
        + (f"; no longer in the file, dropped: {', '.join(lost)}" if lost else ""),
        context_updates={
            **injection_clears,
            "current_symbol": next_symbol,
            "rewrite_queue": queue,
            "file_content_updated": updated_content,
            "already_rewritten": already_rewritten,
            "needed_imports": needed_imports,
            "dropped_rewrites": dropped,
        },
    )


# ── Indentation alignment ────────────────────────────────────────────


def _get_indentation(line: str) -> str:
    """Return the leading whitespace of a line."""
    return line[: len(line) - len(line.lstrip())]


def _reindent(code: str, target_indent: str) -> str:
    """Re-indent a code block so its outermost structural line sits at *target_indent*.

    A "structural line" is the first non-blank, non-comment line that
    begins the symbol: a decorator (``@...``) if present, otherwise the
    ``def``/``async def``/``class`` statement. Using the decorator as
    the anchor when present is essential — the model often emits a
    decorator at one column and the ``def`` at another, and anchoring
    to ``def`` alone would hide the inconsistency and let malformed
    output through unchanged.

    Once the anchor is found, every line is shifted by the same delta
    (target_indent_length − source_indent_length), preserving relative
    indent between lines. This is a whitespace-character-preserving
    prefix operation — tabs stay tabs, spaces stay spaces. No attempt
    is made to normalize mixed-indent input; such input is left to the
    post-splice parse gate to catch.

    When source_indent == target_indent the shift is the identity on
    every line: a line that drifted from the anchor (a decorator at
    another column than its ``def``) stays as it is, and the post-splice
    parse gate refuses it.
    """
    if not code or not code.strip():
        return code

    lines = code.splitlines(keepends=True)

    # Find the anchor: first structural line (decorator or definition).
    source_indent: str | None = None
    for ln in lines:
        stripped = ln.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("@") or stripped.startswith(
            ("def ", "async def ", "class ")
        ):
            source_indent = _get_indentation(ln)
            break
    # Fallback: first non-blank line (covers pathological cases
    # where the LLM emitted no recognizable structural keyword).
    if source_indent is None:
        for ln in lines:
            stripped = ln.lstrip()
            if stripped and not stripped.startswith("#"):
                source_indent = _get_indentation(ln)
                break
    if source_indent is None:
        return code  # all blank/comments — nothing to do

    src_len = len(source_indent)
    result_lines: list[str] = []
    for ln in lines:
        if not ln.strip():
            # Preserve blank lines as-is
            result_lines.append(ln)
            continue
        current_indent = _get_indentation(ln)
        if current_indent.startswith(source_indent):
            # Normal case: line is at or deeper than source indent.
            # Replace the source prefix with the target prefix.
            result_lines.append(target_indent + ln[src_len:])
        elif source_indent.startswith(current_indent):
            # Line is *less* indented than the source. Rare in
            # well-formed output but safe to handle: shift to target
            # while preserving the "less indented than anchor" relation
            # relative to target_indent.
            delta = src_len - len(current_indent)
            if delta <= len(target_indent):
                result_lines.append(target_indent[:-delta] + ln.lstrip())
            else:
                # Can't preserve relation inside target_indent — bail
                # to anchor column. Parse gate will catch any true
                # breakage.
                result_lines.append(target_indent + ln.lstrip())
        else:
            # Unrelated indentation (mixed tabs/spaces, etc.). Leave
            # alone rather than corrupting; parse gate is the safety.
            result_lines.append(ln)

    return "".join(result_lines)


# ── Symbol kind validation helpers ────────────────────────────────────


def _symbol_already_bound(file_content: str, target_symbol: str) -> bool:
    """Ground-truth check: does ``target_symbol`` already exist in the file?

    Uses stdlib ast to bypass whatever tree-sitter extraction may have
    missed. Handles three name shapes:

    - ``Foo`` — looks at module-level FunctionDef/ClassDef/Assign/
      AnnAssign with that name.
    - ``Class.method`` — looks up the class, then scans its body for
      a method or attribute with the bare name.
    - Any other dotted form — conservatively returns False (let
      add_symbol proceed; better a spurious insertion than a silent
      miss in unusual cases).

    Returns False on parse failure — the splicer's post-splice parse
    gate will catch structural problems downstream.
    """
    try:
        tree = stdlib_ast.parse(file_content)
    except SyntaxError:
        return False

    if "." not in target_symbol:
        bare = target_symbol
        for node in tree.body:
            if isinstance(node, (stdlib_ast.FunctionDef, stdlib_ast.AsyncFunctionDef)):
                if node.name == bare:
                    return True
            elif isinstance(node, stdlib_ast.ClassDef):
                if node.name == bare:
                    return True
            elif isinstance(node, stdlib_ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, stdlib_ast.Name) and tgt.id == bare:
                        return True
            elif isinstance(node, stdlib_ast.AnnAssign):
                if isinstance(node.target, stdlib_ast.Name) and node.target.id == bare:
                    return True
        return False

    parent, _, bare = target_symbol.rpartition(".")
    # Single-level class lookup — nested classes aren't a common
    # diagnose target, and the routing above doesn't currently
    # synthesize deeper qualified names.
    if "." in parent:
        return False
    for node in tree.body:
        if isinstance(node, stdlib_ast.ClassDef) and node.name == parent:
            for child in node.body:
                if isinstance(
                    child, (stdlib_ast.FunctionDef, stdlib_ast.AsyncFunctionDef)
                ):
                    if child.name == bare:
                        return True
                elif isinstance(child, stdlib_ast.Assign):
                    for tgt in child.targets:
                        if isinstance(tgt, stdlib_ast.Name) and tgt.id == bare:
                            return True
                elif isinstance(child, stdlib_ast.AnnAssign):
                    if (
                        isinstance(child.target, stdlib_ast.Name)
                        and child.target.id == bare
                    ):
                        return True
            break
    return False


def _detect_kind(code: str) -> str | None:
    """Detect whether a code fragment defines a class, function, or variable.

    Uses stdlib ast.parse to find the top-level definition node.
    Skips decorators, comments, and blank lines — only looks at the
    actual node type. Returns "class", "function", "variable", or None if
    parsing fails or no definition is found.
    """
    try:
        tree = stdlib_ast.parse(code)
    except SyntaxError:
        return None

    for node in tree.body:
        if isinstance(node, stdlib_ast.ClassDef):
            return "class"
        if isinstance(node, (stdlib_ast.FunctionDef, stdlib_ast.AsyncFunctionDef)):
            return "function"
        # 88c fix — module-level assignments are valid rewrite targets
        # now that repomap extracts them with byte offsets. Both plain
        # `_X = [...]` and annotated `_X: T = [...]` count.
        if isinstance(node, (stdlib_ast.Assign, stdlib_ast.AnnAssign)):
            return "variable"

    return None


def _count_top_level_defs(code: str) -> int:
    """Count top-level definitions (class, function, variable assignments).

    Used by the scope-violation guard: an LLM asked to rewrite a single
    symbol should emit exactly one top-level definition. If it emits
    more, it ignored ``scope: "symbol"`` and produced a full-file or
    multi-symbol response — splicing that in place yields duplicate
    definitions that silently shadow each other (a Python file can
    have `def foo(): ...` twice and still parse). Post-splice parse
    gate won't catch this class of corruption.

    Imports are NOT counted — LLMs sometimes produce an import along
    with their target and those cases are handled acceptably by the
    splicer (the import goes inside the splice region; file still
    parses; worst case is a redundant import already-at-top-level).

    Returns 0 on parse failure (let the caller's existing parse-based
    rejection handle it).
    """
    try:
        tree = stdlib_ast.parse(code)
    except SyntaxError:
        return 0
    count = 0
    for node in tree.body:
        if isinstance(
            node,
            (
                stdlib_ast.ClassDef,
                stdlib_ast.FunctionDef,
                stdlib_ast.AsyncFunctionDef,
                stdlib_ast.Assign,
                stdlib_ast.AnnAssign,
            ),
        ):
            count += 1
    return count


def _validate_symbol_kind(code: str, expected_kind: str) -> bool:
    """Check that a code fragment's top-level definition matches the expected kind.

    Args:
        code: The LLM-generated replacement code.
        expected_kind: The original symbol's kind — "class", "function", "method", or "variable".

    Returns:
        True if the replacement's structural type matches the original.
        Also returns True if the code can't be parsed (give it the benefit
        of the doubt — tree-sitter validation downstream will catch real errors).
    """
    detected = _detect_kind(code)

    if detected is None:
        # Can't parse — let it through, downstream validation will catch errors
        return True

    # "method" is stored as a function in the AST — both map to "function"
    if expected_kind in ("function", "method"):
        return detected == "function"

    return detected == expected_kind


def _recalculate_queue_offsets(
    updated_content: str,
    file_path: str,
    queue: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Where each queued symbol is NOW, after a splice moved what follows it.

    The file is read again through _build_symbol_table, the one builder of
    queue entries, so every kind that can be queued (functions, methods,
    classes, and the class attributes and module-level assignments of kind
    "variable") is found again, matched by its qualified name.

    Returns (located, lost). A queued symbol that is no longer in the file
    (the rewrite before it removed or renamed it, or the file no longer
    yields symbols) is LOST and is never kept with its old line range: a
    splice at lines the symbol no longer occupies overwrites whatever stands
    there now and still parses (2026-12-13: a method lost its return and a
    class attribute landed inside it, both rewrites reporting success,
    because only functions, methods and classes were looked up again).
    """
    try:
        fresh = {
            sym["name"]: sym for sym in _build_symbol_table(file_path, updated_content)
        }
    except Exception as e:
        logger.warning("Failed to re-parse %s after a splice: %s", file_path, e)
        fresh = {}

    located: list[dict[str, Any]] = []
    lost: list[str] = []
    for item in queue:
        hit = fresh.get(item["name"])
        if hit is None:
            logger.warning(
                "Queued symbol %s is no longer in %s after the rewrite before "
                "it; it is dropped, not spliced at its old lines",
                item["name"],
                file_path,
            )
            lost.append(item["name"])
        else:
            located.append(hit)
    return located, lost


# ── finalize_edit_session ─────────────────────────────────────────────


def _spec_names_symbol(spec: str, ref: str) -> bool:
    """Does the change_spec actually ask for THIS symbol to change?

    `ref` arrives as "path.py:Class.method" or "path.py:function". Only the
    symbol's own name is matched — never the file, never the class alone,
    because a spec that says "in Game.handle_attack, ..." names the class of
    a dozen bystanders and would re-admit every false warning this exists to
    stop.

    Conservative on purpose: an EMPTY spec is treated as naming everything
    (caller-side guard), so a missing spec never silences a real loss. The
    cost of a false negative here is a lost warning about a genuinely dropped
    fix; the cost of a false positive is the 75% noise rate measured across
    two artifacts. Erring toward warning is the right asymmetry — this only
    filters when the spec is present AND clearly does not mention the symbol.
    """
    spec = (spec or "").strip()
    if not spec or not ref:
        return True

    # CODE TARGETS ONLY. A data-file ref is a SECTION ("world.json:monsters"),
    # and a spec routinely names the entity inside it rather than the section
    # — "In world.json, set guardian health <= 10" never says "monsters",
    # yet that is a real unapplied change. Every bystander measured was a
    # Python method; nothing was measured about data sections, so they keep
    # the old always-warn behaviour rather than inheriting a filter tuned on
    # a different addressing scheme. Caught by an existing test.
    head = str(ref).rsplit(":", 1)[0]
    if languages.is_data_path(head):
        return True

    tail = str(ref).rsplit(":", 1)[-1].strip()
    name = tail.rsplit(".", 1)[-1].strip()
    if not name:
        return True
    return re.search(rf"\b{re.escape(name)}\b", spec) is not None


async def action_finalize_edit_session(step_input: StepInput) -> StepOutput:
    """Close the edit session and assemble the batch's edit_summary.

    File writes happen per-file in write_patched_file as each file's
    rewrite queue drains — this step only closes the memoryful session
    and summarizes what the batch changed, including any related
    symbols that never resolved (no silent drops: unresolved entries
    ride edit_summary into the DirectiveReport).
    """
    effects = step_input.effects
    session_id = step_input.context.get("edit_session_id", "")
    files_changed = list(step_input.context.get("files_changed", []) or [])
    summary_parts = list(step_input.context.get("edit_summary_parts", []) or [])
    unresolved = list(step_input.context.get("unresolved_symbols", []) or [])
    dropped = list(step_input.context.get("dropped_rewrites", []) or [])

    # Data hops ride their own returns (data_files_changed / data_edit)
    # because the data_patch sub-flow's own `files_changed` return would
    # REPLACE the walk's accumulated list on publish — merged here instead.
    # Every hop the walk made: the ones advance_file folded (data_hop_*), plus
    # a last one still under the hop's own keys.
    from agent.actions.data_ops_actions import DataEdit

    for f in [
        *(step_input.context.get("data_hop_files") or []),
        *(step_input.context.get("data_files_changed") or []),
    ]:
        if f and f not in files_changed:
            files_changed.append(f)
    data_edits = [
        DataEdit(**e)
        for e in [
            *(step_input.context.get("data_hop_edits") or []),
            step_input.context.get("data_edit"),
        ]
        if e
    ]
    data_summary = "; ".join(e.text() for e in data_edits)

    if summary_parts:
        edit_summary = "AST-edited " + "; ".join(summary_parts)
    else:
        edit_summary = "No changes applied"
    if data_summary:
        edit_summary += f"; data: {data_summary}"
    if unresolved:
        edit_summary += f"; unresolved: {', '.join(unresolved)}"
    if dropped:
        edit_summary += f"; DROPPED (not rewritten): {', '.join(dropped)}"

    logger.info(
        "finalize_edit_session: files_changed=%s | session_id=%s | unresolved=%s"
        " | dropped=%s",
        files_changed,
        session_id[:12] if session_id else "none",
        unresolved,
        dropped,
    )

    # PARTIAL SUCCESS IS AN EVIDENCED FINDING, NOT A FOOTNOTE (operator,
    # 2026-08-06 — warning-queue producer #2). A batch that edited some
    # files while part of the prescription went unresolved used to record
    # that fact in an INFO line and a summary clause, then return SUCCESS —
    # observed live when `world.json:monsters` (lower the Stone Guard's
    # health) evaporated while three .py files were rewritten. Raise each
    # leftover ref on the evidenced-warning queue: the director diverts to
    # diagnose_issue with the evidence quoted, the queue de-duplicates while
    # pending, re-arms on recurrence, and abandons at the cap.
    #
    # ONLY on an otherwise-successful batch: a failed patch already
    # re-enters the goal's own diagnose loop, and a warning on top would
    # double-drive the same defect.
    #
    # DROPPED rewrites ride the SAME channel (2026-08-09). A symbol that
    # resolved, got queued, and then produced no body is lost exactly as
    # completely as one that never resolved — and it is harder to notice,
    # because nothing in the summary changes. It happened live: a session
    # the server reaped mid-generation turned a 5-symbol batch into a
    # 1-symbol batch, and finalize returned success. The TTL bug behind
    # that is fixed in llmvp; this is the part that makes the NEXT such
    # loss visible instead of silent.
    if (unresolved or dropped) and files_changed and effects:
        spec = str(step_input.context.get("change_spec") or "").strip()
        try:
            mission = await effects.load_mission()
        except Exception:  # noqa: BLE001 - the warning is best-effort
            mission = None
        if mission is not None:
            raised = 0
            for ref in unresolved:
                # A SYMBOL THE SPEC NEVER ASKED TO CHANGE IS NOT A LOST FIX.
                # Diagnoses routinely list a related symbol they only intend to
                # CALL — `_recalc_player_stats` and `Game.handle_restart` were
                # both named while the whole change sat inside handle_attack.
                # The walk resolves nothing to do, and the warning then claims
                # "that part of the diagnosed fix was NEVER APPLIED", which is
                # simply false.
                #
                # Measured across two artifacts: 6 of 8 of these were
                # bystanders. A channel that is 75% false trains its reader to
                # ignore it — and this one is read by the warning sweep, which
                # spent real cycles re-dispatching fixes for symbols nothing
                # wanted changed.
                if spec and not _spec_names_symbol(spec, str(ref)):
                    logger.info(
                        "finalize_edit_session: %s went unresolved but the "
                        "change_spec never names it — a bystander, not a lost "
                        "fix; no warning raised",
                        ref,
                    )
                    continue
                raised += bool(
                    mission.raise_warning(
                        kind="unresolved_edit_target",
                        subject=str(ref),
                        evidence=(
                            f"A patch batch changed {', '.join(files_changed)} "
                            f"but could not resolve `{ref}` — that part of the "
                            f"diagnosed fix was NEVER APPLIED, while the step "
                            f"reported success."
                            + (
                                f" The diagnosis's change_spec: {spec[:400]}"
                                if spec
                                else ""
                            )
                        ),
                        prescribed_fix=(
                            f"Apply the remaining change to `{ref}` (the rest "
                            f"of the batch already landed)."
                        ),
                        source_flow="patch",
                    )
                )
            for ref in dropped:
                raised += bool(
                    mission.raise_warning(
                        kind="dropped_edit_target",
                        subject=str(ref).split(" (")[0],
                        evidence=(
                            f"A patch batch changed {', '.join(files_changed)} "
                            f"but `{ref}` was NOT rewritten, so that symbol "
                            f"was left exactly as it was while the step "
                            f"reported success. The symbol resolved fine when "
                            f"the batch was prepared; the reason is in the "
                            f"parentheses."
                            + (
                                f" The diagnosis's change_spec: {spec[:400]}"
                                if spec
                                else ""
                            )
                        ),
                        prescribed_fix=(
                            f"Re-apply the change to `{str(ref).split(' (')[0]}` "
                            f"(the rest of the batch already landed)."
                        ),
                        source_flow="patch",
                    )
                )
            if raised:
                try:
                    await effects.save_mission(mission)
                except Exception:  # noqa: BLE001
                    logger.debug("finalize: could not persist warnings", exc_info=True)
                logger.warning(
                    "finalize_edit_session: %d incomplete edit target(s) queued "
                    "as evidenced warnings | unresolved=%s | dropped=%s",
                    raised,
                    ", ".join(str(u) for u in unresolved) or "-",
                    ", ".join(str(d) for d in dropped) or "-",
                )

    # End the inference session
    if effects and session_id:
        try:
            await effects.end_inference_session(session_id)
        except Exception as e:
            logger.warning("Failed to end session %s: %s", session_id, e)

    return StepOutput(
        result={"status": "success" if files_changed else "failed"},
        observations=edit_summary,
        context_updates={
            "files_changed": files_changed,
            "edit_summary": edit_summary,
        },
    )


# ── close_edit_session ────────────────────────────────────────────────


async def action_close_edit_session(step_input: StepInput) -> StepOutput:
    """Close the inference session without writing (no changes or full rewrite requested).

    End the inference session, return appropriate status.
    Uses params.return_status to set the status in result (defaults to "closed").
    This lets the parent flow's resolver match on the correct status.
    """
    effects = step_input.effects
    session_id = step_input.context.get("edit_session_id", "")
    # Allow the step YAML to configure what status to return
    return_status = step_input.params.get("return_status", "closed")

    if effects and session_id:
        try:
            await effects.end_inference_session(session_id)
        except Exception as e:
            logger.warning("Failed to end session %s: %s", session_id, e)

    return StepOutput(
        result={"status": return_status},
        observations=f"Edit session {session_id} closed (status={return_status})",
        context_updates={
            "edit_summary": "Edit session closed — no symbol changes applied",
        },
    )


# ══════════════════════════════════════════════════════════════════════
# Step C Batch E — capture_bail_turn (Site #10b)
# ══════════════════════════════════════════════════════════════════════


async def action_capture_bail_turn(step_input: StepInput) -> StepOutput:
    """Capture the model's bail reasoning as a free-text note.

    Narrow wrapper: renders the attached prose turn, calls
    session_inference, publishes the response text as ``bail_reason``.
    Replaces the former ``rewrite_symbol_turn`` ``bail_prompt: true``
    branch per Site #10b's record.
    """
    effects = step_input.effects
    session_id = step_input.context.get("edit_session_id", "")

    if not effects or not session_id:
        return StepOutput(
            result={"bail_reason_captured": False},
            observations="Cannot capture bail reason — no session",
            context_updates={
                "bail_reason": "No session available to capture reasoning"
            },
        )

    prompt, session_config = _render_wrapper_turn(
        step_input, "Explain in 1-2 sentences why this task cannot be completed."
    )
    try:
        # Temperature AND effort from the turn (patch.cue asks effort 0 here).
        result = await effects.session_inference(session_id, prompt, session_config)
        bail_reason = (
            result.text.strip() if result.text else "Model did not provide reasoning"
        )
    except Exception as e:
        logger.warning("Bail reason inference failed: %s", e)
        bail_reason = f"Failed to capture reasoning: {e}"

    return StepOutput(
        result={"bail_reason_captured": True},
        observations=f"Bail reason: {bail_reason[:200]}",
        context_updates={"bail_reason": bail_reason},
    )


# ── insert_new_symbol ────────────────────────────────────────────────
#
# Phase D (patch redesign): inserts a newly-authored symbol into an
# existing file at an AST-computed position. The sibling to
# ``rewrite_symbol_turn`` — same byte-precise splicing, but for
# additions rather than replacements.
#
# Placement inference, purely from the qualified name:
#   - Contains '.'  → parent is a class. Locate that class in the
#                     symbol_table; insert at end of its body (after
#                     the last method).
#   - No '.'       → top-level function. Append at end of file,
#                    but BEFORE any trailing ``if __name__`` block
#                    so we don't push the entry point past our new
#                    symbol.


async def action_insert_new_symbol(step_input: StepInput) -> StepOutput:
    """Insert a new symbol into an existing file and write to disk.

    Context required:
      file_path, file_content, symbol_table, target_symbol, inference_response

    The inference_response is the model's generated source for the new
    symbol — we run it through ``extract_code`` to strip
    fences and any surrounding commentary the model may have produced
    despite instruction. Placement is inferred from target_symbol.

    Publishes files_changed, edit_summary, file_content_updated. A
    failed insertion returns ``inserted=False`` with a diagnostic
    observation; the flow routes that to report_failure.
    """
    out = await _insert_new_symbol(step_input)
    if out.failure is None:
        return out
    why = out.failure.message
    return StepOutput.failed(
        out.failure.kind,
        why,
        result={"inserted": False},
        context_updates={"edit_failure": why},
    )


async def _insert_new_symbol(step_input: StepInput) -> StepOutput:
    file_path = step_input.context.get("file_path", "") or step_input.params.get(
        "file_path", ""
    )
    file_content = step_input.context.get("file_content", "") or ""
    symbol_table = step_input.context.get("symbol_table") or []
    target_symbol = step_input.context.get("target_symbol", "") or ""
    inference_response = step_input.context.get("inference_response", "") or ""
    working_dir = step_input.context.get(
        "working_directory", ""
    ) or step_input.params.get("working_directory", "")

    if not (file_path and file_content and target_symbol and inference_response):
        return StepOutput.failed(
            "contract",
            (
                "insert_new_symbol: missing required context "
                f"(file_path={bool(file_path)}, content={bool(file_content)}, "
                f"target_symbol={bool(target_symbol)}, response={bool(inference_response)})"
            ),
            result={"inserted": False},
        )

    # Strip code fences / commentary from the model's response. Import lines
    # the reply puts above the symbol are not part of it: they go to the
    # module-frame editor (needed_imports), never into the splice.
    from agent.actions.frame_actions import split_leading_imports

    reply_imports, symbol_code = split_leading_imports(
        file_path, extract_code(inference_response)
    )
    symbol_code = symbol_code.strip()
    if not symbol_code:
        return StepOutput.failed(
            "no_answer",
            f"insert_new_symbol: {why_no_code(inference_response)}",
            result={"inserted": False},
        )

    # ── Ground-truth presence check via stdlib ast ──────────────
    #
    # 88c regression fix. Tree-sitter's symbol_table can miss things
    # the target module does in fact define — notably module-level
    # assignments used to fall through that gap and land here, where
    # we'd append a new definition alongside an existing one. Three
    # stacked `_COMMAND_PATTERNS = ...` definitions shadowed each
    # other and broke parser.py.
    #
    # Before inserting, re-scan the file with stdlib ast and check
    # whether the target name is already bound. If it is, bail with a
    # diagnostic observation rather than silently producing a
    # duplicate. The Phase D routing upstream (file_ops) has also
    # been made variable-aware, so this is defense in depth: even if
    # symbol_table extraction regresses again, we won't corrupt a
    # file by appending duplicate bindings.
    #
    # Only gated on .py today — stdlib ast only parses Python. The
    # check is skipped for other languages; non-Python add_symbol is
    # rare and the Phase D gate does most of the work regardless.
    if file_path.endswith(".py"):
        already_defined = _symbol_already_bound(file_content, target_symbol)
        if already_defined:
            return StepOutput.failed(
                "refused",
                (
                    f"insert_new_symbol: {target_symbol!r} is already defined "
                    f"in {file_path} (stdlib ast ground truth). Aborting to "
                    f"avoid appending a duplicate definition. Route this "
                    f"change through patch instead."
                ),
                result={"inserted": False},
            )

    # ── Compute insertion point ─────────────────────────────────
    content_lines = file_content.splitlines(keepends=True)
    insertion_line: int | None = None  # 1-indexed; insertion goes BEFORE this line

    if "." in target_symbol:
        # Qualified name → method on a class. Find the class in
        # symbol_table and insert after its last child method.
        parent_name, _, _bare = target_symbol.rpartition(".")
        parent_entry = None
        for sym in symbol_table:
            if not isinstance(sym, dict):
                continue
            if sym.get("kind") == "class" and sym.get("name") == parent_name:
                parent_entry = sym
                break

        if parent_entry is None:
            return StepOutput.failed(
                "contract",
                (
                    f"insert_new_symbol: parent class {parent_name!r} not found in "
                    f"symbol_table for {file_path}"
                ),
                result={"inserted": False},
            )

        # Find the last method of this class by max end_line among
        # symbols whose parent matches parent_name.
        last_method_end: int | None = None
        for sym in symbol_table:
            if not isinstance(sym, dict):
                continue
            if sym.get("parent") == parent_name:
                el = sym.get("end_line")
                if isinstance(el, int) and (
                    last_method_end is None or el > last_method_end
                ):
                    last_method_end = el

        if last_method_end is not None:
            insertion_line = last_method_end + 1
        else:
            # Empty class body — insert right after the class signature.
            insertion_line = (parent_entry.get("line") or 0) + 1

        # Indent the generated code to one class-body level (4 spaces).
        # Defensive: only indent lines that aren't already indented — the
        # model might output either indented method form or bare def form.
        first_nonblank = next((ln for ln in symbol_code.splitlines() if ln.strip()), "")
        needs_indent = not first_nonblank.startswith((" ", "\t"))
        if needs_indent:
            symbol_code = "\n".join(
                ("    " + ln) if ln.strip() else ln for ln in symbol_code.splitlines()
            )

    else:
        # Top-level function. Append at end, but above any
        # `if __name__ == "__main__":` guard if present.
        guard_line: int | None = None
        for i, line in enumerate(content_lines, start=1):
            stripped = line.strip()
            if stripped.startswith("if __name__") and "__main__" in stripped:
                guard_line = i
                break
        insertion_line = (
            guard_line if guard_line is not None else len(content_lines) + 1
        )

    # ── Splice the new symbol into content_lines ────────────────
    if not symbol_code.endswith("\n"):
        symbol_code += "\n"
    # A blank line before the new symbol keeps the file readable.
    injection = "\n" + symbol_code + "\n"

    idx = max(0, (insertion_line or (len(content_lines) + 1)) - 1)
    new_content_lines = content_lines[:idx] + [injection] + content_lines[idx:]
    new_content = "".join(new_content_lines)

    # ── Write through the one write path ────────────────────────
    # Kind insert: the repair path policy, elision on the new symbol (not
    # the file around it), and the whole file with it inserted must parse.
    effects = step_input.effects
    if effects is None:
        return StepOutput.failed(
            "contract",
            "insert_new_symbol: no effects available for file write",
            result={"inserted": False},
        )

    from pathlib import Path

    from agent.actions.file_ops_actions import EDIT_INSERT, write_edit

    target_path = file_path
    if working_dir and not Path(file_path).is_absolute():
        target_path = str(Path(working_dir) / file_path)

    try:
        out = await write_edit(
            effects, EDIT_INSERT, target_path, new_content, symbol_code
        )
    except Exception as e:
        return StepOutput.failed(
            "action",
            f"insert_new_symbol: write raised: {e}",
            result={"inserted": False},
        )
    if not out.written:
        observation = (
            f"insert_new_symbol: write_file failed: {out.error or '(no error)'}"
            if out.guard == "write"
            else f"insert_new_symbol: {out.error}"
        )
        return StepOutput.failed("refused", observation, result={"inserted": False})

    edit_summary = (
        f"Inserted new symbol {target_symbol} into {file_path} "
        f"at line {insertion_line}"
    )
    if reply_imports:
        edit_summary += f"; it needs {'; '.join(reply_imports)}"
    return StepOutput(
        result={"inserted": True, "status": "success"},
        observations=edit_summary,
        context_updates={
            "files_changed": [file_path],
            "edit_summary": edit_summary,
            "needed_imports": [
                {"file": file_path, "statement": s} for s in reply_imports
            ],
        },
    )


# ── prepare_insert_context ──────────────────────────────────────────
#
# Phase D: synthesize the ``current_symbol`` dict the symbol-scope
# envelope expects from the turn renderer. Patch's pipeline gets this
# from ``action_prepare_next_rewrite`` (which works off the AST-parsed
# symbol_table). For add_symbol the named symbol isn't in the AST yet,
# so we fabricate the minimum: name + kind (method vs function vs
# class), inferred from the qualified name shape.


async def action_prepare_insert_context(step_input: StepInput) -> StepOutput:
    """Fabricate ``current_symbol`` from target_symbol for add_symbol.

    Context required: target_symbol (str)
    Publishes: current_symbol (dict with name + kind)

    Kind inference:
      - "Name.other"   → method (insertion goes into parent class body)
      - "Name"         → function (top-level)
      - Override via input.target_kind if the caller provides one
        (future: diagnose could signal "class" explicitly).
    """
    target_symbol = (
        step_input.context.get("target_symbol", "")
        or step_input.params.get("target_symbol", "")
        or ""
    )
    if not target_symbol:
        return StepOutput.failed(
            "contract",
            "prepare_insert_context: no target_symbol in context",
            result={"prepared": False},
        )

    explicit_kind = step_input.params.get("target_kind", "")
    if explicit_kind in ("method", "function", "class"):
        kind = explicit_kind
    elif "." in target_symbol:
        kind = "method"
    else:
        kind = "function"

    current_symbol = {
        "name": target_symbol,
        "kind": kind,
    }

    return StepOutput(
        result={"prepared": True},
        observations=(
            f"prepare_insert_context: synthesized current_symbol "
            f"name={target_symbol!r} kind={kind!r}"
        ),
        context_updates={"current_symbol": current_symbol},
    )


async def action_fetch_symbol_body(step_input: StepInput) -> StepOutput:
    """Fetch ONE symbol's full body for the rewrite drill-down menu (§21).

    The operator's scope-don't-truncate design: when a rewrite's context
    is not enough, the model goes ONE MENU DEEPER and pulls full symbols
    from related files by ``file.py:Symbol`` reference. This action is the
    fetch half — reads the CURRENT bytes via effects (container-routed,
    the rewrite-v3 rationale), resolves the ref through the rich symbol
    table, and accumulates bodies in context.

    Discipline mirrors diagnose's trace corrections: a malformed or
    unresolvable ref, a body too large to pull whole, or a body already
    pulled sets ``drilldown_feedback`` and counts a CORRECTION, never a PICK.
    Neither count is capped. The loop ends by construction: every pick adds
    a body not already pulled (the project's symbols are finite, and each
    body takes room in the window), and a correction right after a
    correction ends the drill-down (result ``refused_again``; the rewrite
    goes on with what was pulled), so the menu never repeats without one.

    Context: context_request_arg (the ref), working_directory,
             drilldown_bodies / drilldown_picks / drilldown_corrections /
             drilldown_feedback (non-empty: the last pull was refused)
    Publishes: drilldown_bodies, drilldown_picks, drilldown_feedback,
               drilldown_corrections
    """
    import os

    ctx = step_input.context
    effects = step_input.effects
    ref = str(ctx.get("context_request_arg") or "").strip()
    working_dir = str(
        ctx.get("working_directory") or step_input.inputs.get("working_directory") or ""
    )
    bodies: list = list(ctx.get("drilldown_bodies") or [])
    picks = int(ctx.get("drilldown_picks") or 0)
    corrections = int(ctx.get("drilldown_corrections") or 0)
    last_refused = bool(str(ctx.get("drilldown_feedback") or "").strip())

    def _correct(feedback: str) -> StepOutput:
        n = corrections + 1
        return StepOutput(
            result={"fetched": False, "refused_again": last_refused},
            observations=f"Drill-down correction {n}: {feedback[:120]}",
            context_updates={
                "drilldown_bodies": bodies,
                "drilldown_picks": picks,
                "drilldown_corrections": n,
                "drilldown_feedback": feedback,
            },
        )

    if not ref:
        return _correct(
            "Your pull_symbol choice carried no symbol_ref. Reply with "
            '{"choice": "pull_symbol", "symbol_ref": "file.py:Symbol"}.'
        )
    if ":" not in ref:
        return _correct(
            f"'{ref}' is missing the colon. The form is file.py:Symbol — "
            "e.g. ui.py:UI.prompt."
        )

    file_part, _, symbol_part = ref.partition(":")
    file_part, symbol_part = file_part.strip(), symbol_part.strip()
    content = ""
    if effects is not None:
        try:
            fc = await effects.read_file(
                os.path.join(working_dir, file_part) if working_dir else file_part
            )
            if getattr(fc, "exists", False):
                content = getattr(fc, "content", "") or ""
        except Exception:  # noqa: BLE001 — treated as file-not-found below
            content = ""
    if not content:
        return _correct(
            f"Could not read '{file_part}'. Use a path exactly as it appears "
            "in the repository map."
        )

    table = _build_symbol_table(file_part, content)
    sym = _lookup_symbol(table, symbol_part)
    if sym is None or not sym.get("body"):
        available = ", ".join(s.get("name", "?") for s in table if isinstance(s, dict))
        return _correct(
            f"No symbol '{symbol_part}' in {file_part}. Available: "
            f"{available or '(none — file has no extractable symbols)'}"
        )
    if any(b.get("body") == sym["body"] for b in bodies):
        return _correct(
            f"{ref} is already pulled: its body is under the symbols you "
            "already pulled. Pull another symbol, or proceed."
        )

    # Sized by the whole-if-it-fits rule against what the drill-down has
    # already pulled into the rewrite prompt (agent/context_fit.py).
    from agent import context_fit as cf

    (pulled,), _how = await cf.measure(
        effects, ["\n\n".join(str(b.get("body", "")) for b in bodies)]
    )
    f = await cf.fit(effects, sym["body"], used=pulled)
    if not f.whole:
        return _correct(
            f"{ref} is too large to pull whole here ({f.describe()}). Pull a "
            f"smaller symbol it calls instead — the file's outline:\n"
            f"{cf.code_index(file_part, content)}"
        )

    bodies.append({"ref": ref, "body": sym["body"]})
    picks += 1
    return StepOutput(
        result={"fetched": True, "refused_again": False},
        observations=f"Drill-down pick {picks}: {ref}",
        context_updates={
            "drilldown_bodies": bodies,
            "drilldown_picks": picks,
            "drilldown_corrections": corrections,
            "drilldown_feedback": "",
        },
    )
