"""Pre-compute formatter implementations.

Pre-compute formatters transform raw context data into prompt-ready strings.
Registered by name and invoked by loader.py before template rendering.
Signature: (params: dict, namespaces: dict) -> str
"""

from __future__ import annotations

from typing import Any, Callable

from agent.persistence.models import settled_statement

# ══════════════════════════════════════════════════════════════════════
# Pre-compute formatters
# ══════════════════════════════════════════════════════════════════════


def get_field(obj: Any, key: str, default: Any = "") -> Any:
    """``obj[key]`` for a dict, ``obj.key`` for a model object; ``default``
    when absent. Formatter sources arrive either way: a model object from a
    $ref into the mission, a plain dict from a projection or an LLM reply."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def format_architecture_summary(params: dict, namespaces: dict) -> str:
    arch = params.get("source")
    if not arch:
        return ""
    if isinstance(arch, dict):
        return (
            f"Import scheme: {arch.get('import_scheme', '?')}. "
            f"Run command: {arch.get('run_command', '?')}. "
            f"Modules: {', '.join(arch.get('creation_order', []))}."
        )
    elif hasattr(arch, "import_scheme"):
        modules = arch.canonical_files() if hasattr(arch, "canonical_files") else []
        return (
            f"Import scheme: {arch.import_scheme}. Run command: {arch.run_command}. "
            f"Modules: {', '.join(modules)}."
        )
    return str(arch)


def format_architecture_listing(params: dict, namespaces: dict) -> str:
    """The architecture's run settings, modules and interfaces. The source is
    an ArchitectureState (the mission's) or the LLM-emitted design dict, whose
    run settings sit under ``execution``."""
    arch = params.get("source")
    if not arch:
        return "No architecture available."
    if isinstance(arch, dict):
        ex = arch.get("execution", {})
        if not isinstance(ex, dict):  # model emitted execution as a str/list
            ex = {}
    elif hasattr(arch, "import_scheme"):
        # The object form carries the same fields, so the coherence critic sees
        # the run/smoke commands, working directory, and module file paths
        # verbatim (the fields the src/-vs-`python -m` mismatch is invisible
        # without). See design_gate plan §"starvation guard".
        ex = arch
    else:
        return ""
    lines = [
        f"Import scheme: {get_field(ex, 'import_scheme', '?')}",
        f"Run command: {get_field(ex, 'run_command', '?')}",
        f"Smoke command: {get_field(ex, 'smoke_command') or '(none)'}",
        f"Working directory: {get_field(ex, 'working_directory', 'project root')}",
        f"Package __init__.py files: {get_field(ex, 'init_files', False)}",
        "",
        "Modules (in creation order):",
    ]
    for mod in get_field(arch, "modules", []):
        lines.append(
            f"  - {get_field(mod, 'file', '?')}: {get_field(mod, 'responsibility')}"
        )
        if get_field(mod, "defines", None):
            lines.append(f"    Defines: {', '.join(get_field(mod, 'defines'))}")
        if get_field(mod, "imports_from", None):
            lines.append(f"    Imports from: {get_field(mod, 'imports_from')}")
    for iface in get_field(arch, "interfaces", []):
        lines.append(
            f"  - {get_field(iface, 'caller', '?')} → {get_field(iface, 'callee', '?')}: "
            f"{get_field(iface, 'symbol', '?')}({get_field(iface, 'signature')})"
        )
    return "\n".join(lines)


def format_critic_blueprint(params: dict, namespaces: dict) -> str:
    """The design critic's blueprint: the architecture listing, then the
    design's data files and its run-time files, each with how it comes to exist.

    The critic is asked whether everything the objective names has an owner.
    Shown modules only, it took a declared world.json for a file nobody writes
    and had the design grow a module that generates it (2026-12-25, from the
    tier arm of 2026-12-24). Its own rendering, not a longer listing: the
    listing is also the existing_architecture of the reconcile, replan and
    polish prompts.

    A file declared both ways is a run-time file, as it is for goal derivation
    and the structural sweep (transient_exact_names)."""
    from agent.actions.mission_actions import _norm_decl_path, transient_exact_names
    from agent.persistence.models import DataShapeContract

    listing = format_architecture_listing(params, namespaces)
    arch = params.get("source")
    if not arch or not listing:
        return listing
    shapes = [
        DataShapeContract.from_llm_dict(ds) if isinstance(ds, dict) else ds
        for ds in get_field(arch, "data_shapes", None) or []
    ]
    run_time = transient_exact_names(arch)

    def _entry(ds: Any) -> str:
        reader = f", read by {ds.consumed_by}" if ds.consumed_by else ""
        structure = f"\n    Structure: {ds.structure}" if ds.structure else ""
        return f"  - {ds.file}{reader}{structure}"

    built, written = [], []
    for ds in shapes:
        both = _norm_decl_path(ds.file) in run_time
        (written if both else built).append(_entry(ds))
    shown = {_norm_decl_path(ds.file) for ds in shapes}
    written += [
        f"  - {pattern}"
        for pattern in get_field(arch, "transient_files", None) or []
        if _norm_decl_path(pattern) not in shown
    ]
    return "\n".join(
        [
            listing,
            "",
            "Data files (the program reads them; the build writes each one as a "
            "file of its own, with the content the objective asks for):",
            *(built or ["  (none declared)"]),
            "",
            "Run-time files (the program writes them while it runs; the build "
            "does not write them and nobody authors their content):",
            *(
                written
                or [
                    "  (none declared; they are often recorded only once the "
                    "code exists, so this is not a gap)"
                ]
            ),
        ]
    )


def format_tooling_convention(params: dict, namespaces: dict) -> str:
    """Static statement of the project's run/packaging convention, so the
    design_gate coherence critic can judge run_command/import_scheme/path
    consistency WITHOUT any hardcoded layout rule (the judgment stays the LLM's).
    Sourced from the same run-from-source facts the env tooling detection uses
    (prompts/set_env/detect_tooling_rules.yaml)."""
    return (
        "Run/packaging convention for this project (judge the blueprint against it):\n"
        "  - The program is run FROM SOURCE, invoked from the WORKING DIRECTORY / "
        "project root. It is NOT installed (no pip/editable install, no build step) "
        "unless the blueprint itself declares that setup.\n"
        "  - So the run command and smoke command must resolve their entry point / "
        "imports from the file layout AS IT SITS ON DISK, relative to that working "
        "directory, with no install to bridge the paths.\n"
        "  - Python example: `python -m pkg.mod` resolves `pkg` from the working "
        "directory, so `pkg/` must sit directly under it — a package nested under a "
        "prefix like `src/pkg/` is NOT importable as `pkg` this way without an "
        "editable install or a PYTHONPATH including that prefix.\n"
        "  - This principle is language-agnostic: the entry point the run command "
        "names must exist at a path reachable under the declared layout + working "
        "directory when run from source."
    )


def format_drift_facts(params: dict, namespaces: dict) -> str:
    """Render the design_gate (mode:facts) drift dict as prose for the critic —
    whether files on disk drifted from the blueprint. Absent/empty facts render
    as a benign 'no drift' line (fresh design, nothing on disk yet)."""
    facts = params.get("source")
    if not isinstance(facts, dict) or not facts:
        return "Filesystem drift: none detected (fresh design; no files on disk yet)."
    if facts.get("drift_detected"):
        new = facts.get("new_files") or []
        return (
            "Filesystem drift: files exist on disk that the blueprint does NOT "
            "declare: "
            + (", ".join(new) if new else "(unspecified)")
            + " — the blueprint may be out of sync with the workspace."
        )
    return "Filesystem drift: none — the blueprint matches the workspace."


def format_prior_rejection(params: dict, namespaces: dict) -> str:
    """On a reconcile loop-back, render the prior critique's reason + grounded
    coherence_criteria from the architecture, so the critic (and the reconcile
    inference that reads the same key) see what was already flagged and must fix.
    Empty on the first pass, so the section drops."""
    arch = params.get("source")
    if not arch:
        return ""
    reason = str(getattr(arch, "coherence_reason", "") or "").strip()
    criteria = list(getattr(arch, "coherence_criteria", []) or [])
    if not reason and not criteria:
        return ""
    lines = ["## PRIOR COHERENCE REJECTION — already flagged, must be resolved"]
    if reason:
        lines.append(f"Reason: {reason}")
    if criteria:
        lines.append("Required fixes:")
        lines.extend(f"  - {c}" for c in criteria)
    return "\n".join(lines)


def format_feedback_block(params: dict, namespaces: dict) -> str:
    """Render an ops TaskState's last_feedback as a charter feedback block
    (empty on the first attempt) so the next run_session addresses it."""
    td = params.get("source")
    fb = str(getattr(td, "last_feedback", "") if td else "").strip()
    if not fb:
        return ""
    return f"## FEEDBACK FROM YOUR LAST ATTEMPT — address this\n{fb}"


def format_workspace_ledger(params: dict, namespaces: dict) -> str:
    """Render the ops mission's workspace_ledger (a rolling window of durable
    effects — installs, downloads, files, checks) as an "already done" block so
    plan_provision / plan_charter build on prior cycles instead of re-doing work.
    Empty on the first cycle."""
    ledger = params.get("source") or []
    rows = []
    for e in ledger[-12:]:
        kind = str(getattr(e, "kind", "") or "")
        desc = str(getattr(e, "description", "") or "").strip()
        status = str(getattr(e, "status", "") or "")
        if not desc:
            continue
        rows.append(f"- [{kind}] {desc}" + (f" — {status}" if status else ""))
    if not rows:
        return ""
    return (
        "## ALREADY DONE THIS MISSION (don't repeat — the container kept it)\n"
        + "\n".join(rows)
    )


def format_session_tail(params: dict, namespaces: dict) -> str:
    """A terminal session transcript, WHOLE, for a step that judges or derives
    from it.

    It used to cut to the last ``max_chars`` (2,000 by default) with no
    marker: derive_acceptance received a transcript that began mid-line,
    launch command gone (2026-09-25). A step that must fit a window now
    declares ``fit: "tail"`` on the section that shows it, and the runtime
    sizes it against the model's real window at render time. ``max_chars``
    is refused rather than ignored, so a character cut cannot come back
    quietly.
    """
    if "max_chars" in params:
        raise ValueError(
            'format_session_tail no longer cuts: declare fit: "tail" on the '
            "section that renders it"
        )
    return str(params.get("source") or "")


def strip_test_guidance(params: dict, namespaces: dict) -> str:
    """The evaluator's objective, with the TEST GUIDANCE block removed.

    Guidance rides flow_directive so the charter author receives it in-band
    — but the evaluator's problem section rendered the SAME directive, so
    every diagnosis-authored step became part of the standard the session
    was judged against. On hy3's quit goal the goalposts grew each round by
    exactly the steps the previous verdict provoked ("take sword, equip,
    move, then quit" judged as unmet objective components on a
    quit-capability goal). The evaluator judges the objective; the guidance
    is HOW to reach it, never WHAT must be true.
    """
    directive = str(params.get("source") or "")
    marker = "TEST GUIDANCE ("
    idx = directive.find(marker)
    objective = directive[:idx].rstrip() if idx >= 0 else directive
    # Same banner framing interact/test_objective_bounded gave the raw
    # directive — the evaluator's prompt shape is unchanged, only the
    # guidance block is gone.
    return f"---TEST OBJECTIVE---\n{objective}\n---END TEST OBJECTIVE---"


def format_completion_criteria(params: dict, namespaces: dict) -> str:
    """Render an ops TaskState's completion_criteria as the {"checks": [...]}
    JSON that action_run_validation_checks consumes (the ops definition-of-done
    fed to the reused check-runner each work cycle).

    Each check's command is wrapped as ``["/bin/sh", "-c", cmd]`` so it runs
    through a shell: the criteria are shell one-liners (quotes, pipes, ``$(...)``,
    ``[ ... ]``, ``&&``), but the effects' run_command execs argv with NO shell
    and the check-runner naive-splits a bare string — which mangles every
    non-trivial check (``grep -qE 'x'`` keeps the quotes literal; ``a | b``
    becomes args to ``a``). Passing a list skips the split and the shell parses
    the full line. Matches the ``/bin/sh -c`` convention in pipeline_actions.
    The stored criteria stay readable strings; only the rendered strategy wraps.
    """
    import json

    criteria = params.get("source") or []
    checks = []
    for c in criteria:
        if not isinstance(c, dict):
            continue
        cmd = c.get("command")
        if isinstance(cmd, str) and cmd.strip():
            checks.append({**c, "command": ["/bin/sh", "-c", cmd]})
        else:
            checks.append(c)
    return json.dumps({"checks": checks})


def format_existing_goals(params: dict, namespaces: dict) -> str:
    """Render the mission's current goals (type/status/description) so a
    brownfield planner sees what already exists and won't re-emit it."""
    goals = params.get("source") or []
    if not goals:
        return "No existing goals."
    lines = []
    for g in goals:
        gtype = getattr(g, "type", None) or (
            g.get("type") if isinstance(g, dict) else "?"
        )
        status = getattr(g, "status", None) or (
            g.get("status") if isinstance(g, dict) else "?"
        )
        desc = getattr(g, "description", None) or (
            g.get("description") if isinstance(g, dict) else ""
        )
        # First line only — placement hints can make descriptions multi-line.
        desc = str(desc).splitlines()[0] if desc else ""
        superseded = getattr(g, "superseded_by", None) or (
            g.get("superseded_by") if isinstance(g, dict) else ""
        )
        if superseded:
            # closed by the design pass against another goal (reopen_pairs.py)
            status = f"{status}, superseded by {superseded}"
        elif status == "complete":
            desc = settled_statement(get_field(g, "origin"), desc)
        lines.append(f"  - [{gtype}, {status}] {desc}")
    return "\n".join(lines)


def format_survey_goals(params: dict, namespaces: dict) -> str:
    """The functional survey's goals, one block per goal: its goal_id (every
    survey reply names a goal by it) and its whole description. An entry the
    survey confirmed (survey_actions.action_check_survey_evidence) also
    carries the turn and the lines the program printed there, which the
    regression-check derivation grounds its checks in."""

    def _indented(text: str) -> str:
        return "\n".join(f"    {line}" for line in str(text).splitlines())

    blocks = []
    for g in params.get("source") or []:
        if not isinstance(g, dict):
            continue
        block = [f"- goal_id: {g.get('id', '')}", _indented(g.get("description", ""))]
        if g.get("turn") is not None:
            block.append(f"  confirmed at turn {g['turn']}, where the program printed:")
            block.append(_indented(g.get("output_quote", "")))
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def format_failed_checks(params: dict, namespaces: dict) -> str:
    """The survey's dropped regression checks, one block per check: the goal
    it was written for, the command, its exit code and everything it printed
    (survey_actions.action_store_survey_acceptance's survey_failed_checks).
    The repair derivation reads why each failed off these."""
    blocks = []
    for c in params.get("source") or []:
        if not isinstance(c, dict):
            continue
        printed = "\n".join(
            str(s).rstrip("\n")
            for s in (c.get("stdout"), c.get("stderr"))
            if str(s or "").strip()
        )
        block = [
            f"- goal_id: {c.get('goal_id', '')}",
            f"  check: {c.get('command', '')}",
            f"  exit code: {c.get('return_code')}",
        ]
        if printed:
            block.append("  it printed:")
            block.append("\n".join(f"    {line}" for line in printed.splitlines()))
        else:
            block.append("  it printed nothing")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def format_mission_meta(params: dict, namespaces: dict) -> str:
    mission = params.get("mission")
    field = params.get("field", "")
    if not mission or not field:
        return ""
    current = mission
    for part in field.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        elif hasattr(current, part):
            current = getattr(current, part)
        else:
            return ""
        if current is None:
            return ""
    return str(current)


def format_project_file_list(params: dict, namespaces: dict) -> str:
    manifest = params.get("source") or {}
    if not manifest:
        # Explicit empty-dir marker: a greenfield prompt renders "Existing Files:
        # None" instead of dropping the section, so the dynamic tail (and the
        # format/recency cue placed after it) stays present, and the designer is
        # told plainly it's a fresh build.
        return "None"
    if isinstance(manifest, dict):
        return "\n".join(f"- {p}" for p in manifest.keys())
    if isinstance(manifest, list):
        return "\n".join(f"- {item}" for item in manifest)
    return str(manifest)


# Total rendered project-listing budget (Guard G2 backstop): one read's share of
# the serving window (agent/context_fit.py; was a fixed 40,000 chars). Beyond it
# the remaining files are listed by NAME — never dropped — and the agent traces
# or greps a path rather than reading a wall of skeletons.


def _listing_max_chars() -> int:
    from agent.context_fit import share_chars

    return share_chars()


# Sidecar suffixes mirror refinement_actions._VL_SIDECAR_SUFFIX /
# _AUDIO_SIDECAR_SUFFIX — kept in sync deliberately rather than imported,
# so formatters stay free of action-module imports.
_SIDECAR_SUFFIXES = (".vltext", ".transcript.txt")


def format_modality_sidecars(params: dict, namespaces: dict) -> str:
    """Only the VL/ASR digests from a project manifest — not the file list.

    action_scan_project runs _digest_modality_sidecars, which mutates the
    manifest so the model sees the readings (refinement_actions.py:440):
    a successful digest lands as manifest[<path>.vltext] = <text>, and a
    failure or a skipped-over-cap note lands under a "[...]" key.

    Rendering the whole manifest instead would repeat the file list that
    repo_file_index already carries authoritatively, at up to 40k chars.
    This carries the part nothing else does.
    """
    manifest = params.get("source") or {}
    if not isinstance(manifest, dict):
        return ""
    lines: list[str] = []
    for path, value in manifest.items():
        key = str(path)
        is_sidecar = key.endswith(_SIDECAR_SUFFIXES) or (
            key.startswith("[") and key.endswith("]")
        )
        if not is_sidecar:
            continue
        text = str(value or "").strip()
        if not text:
            continue
        lines.append(f"### {key}\n{text}")
    return "\n\n".join(lines)


def format_polish_findings(params: dict, namespaces: dict) -> str:
    """The blind consumer findings, as a list the triage step can route.

    Deliberately plain: triage decides the ROUTE and rewrites the wording, so
    anything added here (indices, classes as headings) is shape it would have
    to carry back out. The class rides along because a "quality" finding is
    rarely a design question.
    """
    # polish_findings arrives as the RAW FENCED JSON STRING conclude emitted,
    # not a parsed list — the gate's returns carry it through verbatim and
    # harvest parses it at the far end. Taking only lists here handed triage
    # an empty set, so it faithfully reported "the user reported nothing" and
    # harvest fell back to the untriaged findings: the whole step became a
    # silent no-op on its first live entry (2026-08-26).
    source = params.get("source")
    if isinstance(source, str):
        from agent.actions.polish_actions import _findings as _parse_findings

        source = _parse_findings(source)
    findings = source if isinstance(source, list) else []
    lines = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        text = str(finding.get("description") or finding.get("finding") or "").strip()
        if not text:
            continue
        cls = str(finding.get("class", "") or "").strip().lower()
        lines.append(f"- ({cls or 'functional'}) {text}")
    return "\n".join(lines) if lines else "(the user reported nothing)"


def format_pass_description_rules(params: dict, namespaces: dict) -> str:
    """What a functional goal's pass description is, for a sectioned prompt
    that asks for one (agent.goal_factory.pass_description_rules: the one
    text the design derivation, the directive planner and polish triage
    share). Params: ``basis``, what this step writes the description from,
    named in full; ``source``, the same in short. Both are required: the
    rules are read against them."""
    from agent.goal_factory import pass_description_rules

    missing = [k for k in ("basis", "source") if not str(params.get(k) or "").strip()]
    if missing:
        raise ValueError(
            f"format_pass_description_rules needs {' and '.join(missing)}: "
            "say what the pass description is written from"
        )
    return pass_description_rules(basis=params["basis"], source=params["source"])


def format_polish_verified_behaviors(params: dict, namespaces: dict) -> str:
    """Completed behavioural goals, as the polish gate triage's contention
    reference. Not the quality gate's list (format_quality_verified_behaviors,
    functional goals only): polish also holds completed quality goals settled.

    Behavioural only (functional/quality) and complete only: structural goals
    describe modules — the architecture block already covers them — and an
    incomplete goal commits the product to nothing yet. Without this list the
    settled-behaviour half of triage's contention trigger has nothing to check
    against, which is how "checkpoint near the boss" routed fix and broke the
    authored test pinning "continues from the point of death"."""
    source = params.get("source")
    goals = source if isinstance(source, list) else []
    lines: list[str] = []
    for g in goals:
        status, gtype = get_field(g, "status"), get_field(g, "type")
        desc = get_field(g, "description")
        if get_field(g, "superseded_by"):
            continue  # the design pass decided against it (reopen_pairs.py)
        if status == "complete" and gtype in ("functional", "quality"):
            text = str(desc or "").strip()
            if text:
                lines.append(f"- {settled_statement(get_field(g, 'origin'), text)}")
    return "\n".join(lines) if lines else "(none verified yet)"


def format_project_listing(params: dict, namespaces: dict) -> str:
    manifest = params.get("source") or {}
    if not manifest:
        return ""
    items = list(manifest.items())
    lines: list[str] = []
    total = 0
    budget = _listing_max_chars()
    for i, (filepath, sig) in enumerate(items):
        block = [f"- {filepath}"]
        if sig:
            # Indent every line of a multi-line signature (content snippet) so
            # each file's block reads cleanly.
            block += [f"    {sig_line}" for sig_line in str(sig).splitlines()]
        block_text = "\n".join(block)
        if lines and total + len(block_text) > budget:
            from agent.context_fit import name_list

            rest = [str(p) for p, _ in items[i:]]
            lines.append(
                f"… {len(rest)} more files, names only (trace a path to "
                f"inspect it): " + name_list(rest, budget)
            )
            break
        lines.append(block_text)
        total += len(block_text)
    return "\n".join(lines)


def format_project_docs(params: dict, namespaces: dict) -> str:
    """The product's own user-facing documentation, verbatim.

    ``source`` is shipped_docs, {path: the file's whole text}, as
    polish_actions.action_read_shipped_docs reads it (which files count as
    shipped documentation is decided there). Not the scan manifest: its
    values are signatures, and a markdown file's signature is its heading
    outline, which is all this rendered for five polish loops (2026-12-21).
    A product with no documentation renders the absence explicitly rather
    than an empty string — "this shipped with nothing to read" is a finding
    about the product, and a silent blank would read as a gathering failure
    instead.
    """
    shipped = params.get("source") or {}
    docs: list[tuple[str, str]] = []
    for filepath, content in shipped.items():
        body = str(content or "").strip()
        if body:
            docs.append((str(filepath), body))
    blocks: list[str] = []
    total = 0
    budget = _listing_max_chars()
    for i, (filepath, body) in enumerate(docs):
        block = f"--- {filepath} ---\n{body}"
        if blocks and total + len(block) > budget:
            # Never dropped silently: the rest by name and size, so the
            # reader knows what shipped and can read it directly.
            blocks.append(
                "… not shown here (read them directly): "
                + ", ".join(f"{p} ({len(b):,} chars)" for p, b in docs[i:])
            )
            break
        blocks.append(block)
        total += len(block)
    if not blocks:
        return "(The product shipped with no user-facing documentation.)"
    return "\n\n".join(blocks)


def format_questionnaire_report(params: dict, namespaces: dict) -> str:
    """The consumer's answers, paired with the questions they answered.

    Kept as Q/A pairs rather than a flattened block: the conclude step has to
    tell what a user actually said from what they were asked, and a run of
    unattributed prose makes the question's framing look like the user's own
    observation.
    """
    answers = params.get("source") or []
    if not isinstance(answers, list) or not answers:
        return "(The consumer answered no questions.)"
    blocks: list[str] = []
    for i, item in enumerate(answers, 1):
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip() or "(no answer given)"
        blocks.append(f"Q{i}. {q}\nA{i}. {a}")
    return "\n\n".join(blocks) if blocks else "(The consumer answered no questions.)"


#: What a stored search_findings holds when there is nothing to show: the
#: one-shot markers written on zero results (operations_actions.
#: action_store_search_findings) and on an escalation that returned no summary
#: (diagnosis_session_actions.action_store_goal_search_findings).
NO_FINDINGS = ("(no relevant", "(escalation produced no summary)")


def has_findings(text: str) -> bool:
    """Does a stored search_findings hold findings, not a no-findings marker?"""
    text = (text or "").strip()
    return bool(text) and not text.startswith(NO_FINDINGS)


def format_search_findings(params: dict, namespaces: dict) -> str:
    """Render stored exa findings (TaskState.search_findings) as an Observation
    block for the stuck-task charter. Empty/sentinel -> '' (section is when:-gated)."""
    mission = params.get("source")
    td = getattr(mission, "task_definition", None) if mission else None
    text = str(getattr(td, "search_findings", "") or "").strip() if td else ""
    if not has_findings(text):
        return ""
    return (
        "Observation (web search results for this stuck task — use them to find "
        "an approach you have not tried):\n\n" + text + "\n\n(End of observation.)"
    )


def format_chat_search_block(params: dict, namespaces: dict) -> str:
    """What happened to web search on this chat turn, for the compose step.

    - the server cannot search (no Exa key): says so;
    - the model chose to answer directly: '' (the section drops out);
    - a search ran and found nothing: names the query and says so;
    - a search found hits: every hit in full, numbered, with url and title.

    The compose prompt's role tells the model to ground and cite; this block
    only states what search did, so "searched and found nothing" can never
    read the same as "did not search".
    """
    if params.get("available") is False:
        return (
            "## WEB SEARCH\n\n"
            "Web search is unavailable on this server (no Exa key), so this "
            "answer comes from what you already know."
        )
    if str(params.get("choice") or "") != "web_search":
        return ""
    query = str(params.get("query") or "").strip()
    searched = (
        f'You searched the web for: "{query}"' if query else "You searched the web."
    )
    source = params.get("source")
    hits = [
        hit
        for hit in (source if isinstance(source, list) else [])
        if isinstance(hit, dict)
        and (str(hit.get("url", "")).strip() or str(hit.get("content", "")).strip())
    ]
    if not hits:
        return f"## WEB SEARCH\n\n{searched}\nThe search returned no results."
    blocks = []
    for i, hit in enumerate(hits, 1):
        url = str(hit.get("url", "")).strip()
        title = str(hit.get("title", "") or "").strip() or url
        content = str(hit.get("content", "")).strip()
        blocks.append(f"[{i}] {title}\n{url}\n\n{content}")
    return f"## WEB SEARCH RESULTS\n\n{searched}\n\n" + "\n\n---\n\n".join(blocks)


def format_quality_verified_behaviors(params: dict, namespaces: dict) -> str:
    """Render the verified-behaviors list from the quality_overview projection
    (completed functional goals only; the polish gate's list,
    format_polish_verified_behaviors, also counts completed quality goals).

    Fed to the quality gate's summarize turn with a do-not-relitigate
    rule: behaviors with a verified passing play-test must not be
    reported as untested or broken just because the latest UX session
    didn't happen to re-tour them — without this, "untested: X" findings
    re-open completed goals on every gate pass (the harvester's
    fix-didn't-hold logic) and verified work ping-pongs forever.
    """
    overview = params.get("source") or {}
    behaviors = overview.get("verified_behaviors") if isinstance(overview, dict) else []
    if not behaviors:
        return ""
    lines = ["Behaviors with a VERIFIED passing play-test:"]
    for b in behaviors:
        lines.append(f"- {b}")
    return "\n".join(lines)


def format_validation_results(params: dict, namespaces: dict) -> str:
    results = params.get("source") or []
    if not results:
        return "No validation results."
    lines = []
    for check in results:
        if not isinstance(check, dict):
            continue
        status = "PASS" if check.get("passed", False) else "FAIL"
        lines.append(f"- {check.get('name', '?')}: {status}")
        if not check.get("passed"):
            # Surface the command so a judge can see WHY it failed — a boolean
            # check (e.g. [ "$(cmd)" = "3" ]) emits no output of its own.
            cmd = check.get("command", "")
            if isinstance(cmd, list):
                # Unwrap ["/bin/sh", "-c", X] → X for readability.
                cmd = (
                    cmd[-1]
                    if len(cmd) >= 3 and cmd[0] in ("/bin/sh", "sh", "bash")
                    else " ".join(str(p) for p in cmd)
                )
            if cmd:
                lines.append(f"  command: {cmd}")
            for key in ("stdout", "stderr"):
                val = check.get(key, "")
                if val:
                    lines.append(f"  {key}: {val}")
    return "\n".join(lines)


# Per-turn terminal-output bounds for the rendered session view (Guard G3). The
# full output stays in mission state (history) and, past a threshold, in a file
# the agent's own shell can grep; only the PROMPT view is bounded, so a single
# chatty command (a build, a data dump) can't balloon the next prompt past the
# context window — the llama_decode overflow crash. Beyond the bound we show
# head+tail and TEACH the agent to re-query: it drives a real terminal, so
# `| grep` / `| tail` / a redirect IS the search tool (nothing is lost).
#
# The bounds follow the serving window (2026-09-26, agent/context_fit.py) in
# place of the fixed 8,000 / 2,500 chars: the current turn — which the agent
# needs whole to act on — may take the quarter-window share every other read
# gets; the recent prior turns that render in full divide that share between
# them. Formatters are synchronous, so they size against the window LLMVP
# last reported to a fit in this process.


def _last_turn_max() -> int:
    from agent.context_fit import share_chars

    return share_chars()


def _history_turn_max() -> int:
    return max(1, _last_turn_max() // _RECENT_TURNS_FULL)


_REQUERY_HINT = (
    "re-run with a filter to inspect fully — append `| grep PATTERN`, "
    "`| tail -100`, or redirect `> /tmp/out.txt 2>&1` then `grep PATTERN /tmp/out.txt`"
)


def bound_head_tail(text: str, keep: int, marker: Callable[[int], str]) -> str:
    """``text`` cut to ``keep`` characters: the first 60 % and the last 40 %,
    with ``marker(omitted chars)`` between them. Errors and banners sit at the
    top of most output and the final status at the bottom, so both ends stay.
    The caller decides whether the text needs cutting at all."""
    keep = max(0, keep)
    head = int(keep * 0.6)
    tail = keep - head
    return text[:head] + marker(len(text) - keep) + (text[-tail:] if tail else "")


def _bound_output(output: str, limit: int, saved_path: str | None = None) -> str:
    """Bound a single turn's output to head+tail with a re-query hint (G3). When
    the full output was persisted (interactive_actions._save_full_output), point
    the agent's shell straight at the file instead of the generic hint."""
    if not output or len(output) <= limit:
        return output
    approx_lines = output.count("\n") + 1
    hint = (
        f"full output saved to {saved_path} — `grep PATTERN {saved_path}` / `less {saved_path}`"
        if saved_path
        else _REQUERY_HINT
    )
    return bound_head_tail(
        output,
        limit,
        lambda omitted: f"\n\n… [{omitted} chars of ~{approx_lines} lines bounded — "
        f"{hint}] …\n\n",
    )


# Guard G4 — diagnose-style compact session display: only the most recent turns
# render in full (each G3-bounded); older turns collapse to a one-line action →
# outcome ledger (no output body), so a long session's REPLAY can't accumulate
# past the window. The agent re-queries an older turn's saved output (G3) if it
# needs more than the ledger.
_RECENT_TURNS_FULL = 6


def _turn_label(entry: dict) -> str:
    """What a prior turn did, as the session's history names it: the command
    it ran (`$ cmd`), or the file a write_file turn wrote — its text is the
    model's own previous reply, so the history names the file only."""
    cmd = entry.get("command") or entry.get("input", "")
    if entry.get("action") == "write_file":
        return f"write_file {cmd}"
    return f"$ {cmd}"


def _ledger_line(entry: dict) -> str:
    """A compact one-line summary of a prior turn — what ran + the outcome."""
    if entry.get("timed_out"):
        outcome = "TIMED OUT"
    elif entry.get("return_code", 0) != 0:
        outcome = f"exit {entry['return_code']}"
    else:
        out = (entry.get("output") or "").strip()
        first = out.splitlines()[0][:80] if out else ""
        outcome = f"ok — {first}" if first else "ok"
    saved = entry.get("output_file")
    tail = f"  [full: {saved}]" if saved else ""
    return f"[Turn {entry.get('turn', '?')}] {_turn_label(entry)}  → {outcome}{tail}"


def format_session_history(params: dict, namespaces: dict) -> str:
    history = params.get("source") or []
    if not history:
        return "No commands have been run yet."
    entries = [e for e in history if isinstance(e, dict)]
    cutoff = len(entries) - _RECENT_TURNS_FULL  # older than this → ledger
    last_idx = len(entries) - 1  # the most recent turn
    lines = []
    for i, entry in enumerate(entries):
        # The most recent turn renders in full as the ---Observation--- block
        # (format_last_turn — provably always paired with this formatter in
        # run_session). Collapse it to a one-line ledger entry here so its body
        # isn't duplicated into the prompt (leaner fresh tail per turn), while
        # still recording that the command ran (reinforces §8 acceptance).
        if i < cutoff or i == last_idx:
            lines.append(_ledger_line(entry))
            continue
        # Support both run_commands ('command') and interactive ('input') entries.
        lines.append(f"[Turn {entry.get('turn','?')}] {_turn_label(entry)}")
        if entry.get("output"):
            lines.append(
                _bound_output(
                    entry["output"], _history_turn_max(), entry.get("output_file")
                )
            )
        if entry.get("return_code", 0) != 0:
            lines.append(f"(exit code: {entry['return_code']})")
        if entry.get("timed_out"):
            lines.append("⚠️ TIMED OUT")
        lines.append("")
    return "\n".join(lines)


def format_last_turn(params: dict, namespaces: dict) -> str:
    """Frame the most recent terminal turn as the model's OWN command output.

    Without framing the model reads the output as ambient project context rather
    than the result of the command it just issued, and re-issues it — the e39
    re-request pathology (46-79%), which showed up in run_session as verbatim
    re-reads/re-runs. Naming the command ("your command `X`") is the acceptance
    signal: it WAS executed and this is its output, so don't re-run or re-read.

    DELIBERATELY NOT the ReAct ``Observation:`` / ``(End of observation.)``
    framing. Canary v2 showed that the strong "observation → done" finality made
    the model treat each command as complete and CLOSE the session early without
    verifying — corewars wrote a warrior 6× but ran the simulator 0× and closed
    claiming "win thresholds met" (a fabricated success). ReAct's Observation
    label primes the "Thought: I now know the answer → Finish" rhythm; we want
    the recognition (don't re-read) WITHOUT the done-signal. So: a neutral
    "Output of your command `X`" header and a plain "(end of output)" boundary —
    it bounds where the output ends and the menu resumes, nothing more.
    """
    history = params.get("source") or []
    if not history:
        return ""
    last = history[-1] if isinstance(history, list) else history
    if not isinstance(last, dict):
        return ""

    action = last.get("action", "")
    cmd = last.get("command") or last.get("input", "")
    output = last.get("output", "")
    turn = last.get("turn", "?")

    # First line of the command, bounded — heredocs/multi-line bodies would
    # bloat the acceptance label; the model already holds the full command in
    # its own prior turn, so the label only needs to be recognizable.
    cmd_one = (cmd.strip().splitlines()[0] if cmd.strip() else "")[:100]
    if cmd.strip().count("\n"):
        cmd_one += " …"

    if action == "send_input":
        header = f"Output after sending `{cmd_one}` to the program (Turn {turn}):"
    elif action == "read_output":
        header = f"Latest output read from the program (Turn {turn}):"
    elif action == "write_file":
        header = f"Result of writing `{cmd_one}` (Turn {turn}):"
    elif cmd_one:
        header = f"Output of your command `{cmd_one}` (Turn {turn}):"
    else:
        header = f"Output (Turn {turn}):"

    lines = [header, ""]
    if output:
        lines.append(_bound_output(output, _last_turn_max(), last.get("output_file")))
    if last.get("return_code", 0) != 0:
        lines.append(f"(exit code: {last['return_code']})")
    lines.append("")
    lines.append("(end of output)")
    return "\n".join(lines)


def value_text(params: dict, namespaces: dict) -> str:
    """``source`` as text, under the name its reader looks it up by: the
    code turn after a menu pick that names a file states that file as
    ``target_file_path``, the key the code envelope takes the file's format
    from (agent/turn_renderer.py ``_target_extension``)."""
    source = params.get("source")
    return "" if source is None else str(source)


def extract_field(params: dict, namespaces: dict) -> str:
    source = params.get("source")
    field = params.get("field", "")
    if source is None or not field:
        return ""
    if isinstance(source, dict):
        return str(source.get(field, ""))
    if hasattr(source, field):
        return str(getattr(source, field, ""))
    return ""


# ══════════════════════════════════════════════════════════════════════
# Research corpus formatters
# ══════════════════════════════════════════════════════════════════════


def format_aspect_definitions(params: dict, namespaces: dict) -> str:
    """Render the research plan's aspects for the tagging turn."""
    plan = params.get("source")
    aspects = getattr(plan, "aspects", None) or (
        plan.get("aspects") if isinstance(plan, dict) else None
    )
    if not aspects:
        return ""
    lines = ["Research aspects (tag papers against THESE names only):"]
    for a in aspects:
        name = getattr(a, "name", None) or (
            a.get("name") if isinstance(a, dict) else ""
        )
        desc = getattr(a, "description", None) or (
            a.get("description") if isinstance(a, dict) else ""
        )
        lines.append(f"- {name}: {desc or 'no description'}")
    return "\n".join(lines)


def format_catalog_batch(params: dict, namespaces: dict) -> str:
    """Render the catalog batch's papers (key, title, abstract) for tagging.

    ``only_untagged: true`` filters to records not yet cataloged — the
    fallback tag turn after the acquire tag lane re-prompts leftovers only.
    """
    batch = params.get("source") or []
    if params.get("only_untagged"):
        batch = [
            r
            for r in batch
            if not (isinstance(r, dict) and r.get("status") == "cataloged")
        ]
    if not batch:
        return ""
    blocks = []
    for rec in batch:
        if not isinstance(rec, dict):
            continue
        abstract = (rec.get("abstract") or "").strip() or "(no abstract — title only)"
        blocks.append(
            f"paper_key: {rec.get('paper_key', '?')}\n"
            f"title: {rec.get('title', '')}\n"
            f"abstract: {abstract[:1500]}"
        )
    return "\n\n".join(blocks)


# ══════════════════════════════════════════════════════════════════════
# Structural context formatters (Phase B — patch redesign)
# ══════════════════════════════════════════════════════════════════════


def _extract_docstring(body: str) -> str:
    """Pull the first docstring from a function/method/class body.

    Looks for the first triple-quoted string literal that appears
    immediately after a ``def``/``class`` line. Returns only the
    first line of the docstring, trimmed. Empty if no docstring.
    """
    if not body:
        return ""
    lines = body.splitlines()
    # Skip past def/class signature lines (may continue across multiple
    # lines for long signatures). Find the first line after the ':'
    # terminator of the signature.
    sig_done = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not sig_done:
            if stripped.endswith(":") and (
                stripped.startswith("def ")
                or stripped.startswith("async def ")
                or stripped.startswith("class ")
                or (
                    i > 0
                    and (stripped == ":" or ") -> " in stripped or "):" in stripped)
                )
            ):
                sig_done = True
                continue
            if not (
                stripped.startswith(("def ", "async def ", "class ", "@"))
                or stripped == ""
                or stripped.startswith(("(", ")", ","))
                or ":" in stripped
            ):
                # First non-signature, non-decorator line without ':'
                # probably means the signature is simpler than expected.
                sig_done = True
            else:
                continue
        # After signature
        if not stripped:
            continue
        if stripped.startswith(('"""', "'''")):
            # Extract first line of docstring
            quote = stripped[:3]
            inner = stripped[3:]
            if quote in inner:  # Single-line docstring
                return inner.split(quote, 1)[0].strip()
            return inner.strip() or (lines[i + 1].strip() if i + 1 < len(lines) else "")
        # First statement is not a docstring
        return ""
    return ""


def _format_file_outline(params: dict, namespaces: dict) -> str:
    """Render a file's symbol outline with signatures and docstrings.

    Given a ``symbol_table`` as produced by ``extract_symbol_bodies``,
    returns a compact outline block suitable for prompt injection:

        class GameEngine:
          __init__(self, world: World)
            Initialize engine with world data
          process_command(self, command: Command) -> Optional[bool]
          _handle_move(self, command: Command) -> str
            Handle direction command; return room description

    Params:
      symbol_table: list of dicts with name, kind, signature, body, parent.
      target_file (optional): filename to title the outline block with.
      highlight_symbol (optional): qualified name of a symbol to mark
        with an arrow; used when the caller knows the rewrite target.

    Returns empty string if the symbol_table is empty or malformed —
    callers render this as an optional section.
    """
    symbol_table = params.get("symbol_table") or []
    target_file = params.get("target_file", "") or ""
    highlight = params.get("highlight_symbol", "") or ""

    if not isinstance(symbol_table, list) or not symbol_table:
        return ""

    # Group by parent — classes collect their methods; free functions
    # live under parent="" at the top level.
    by_parent: dict[str, list[dict]] = {}
    classes: dict[str, dict] = {}
    for sym in symbol_table:
        if not isinstance(sym, dict):
            continue
        parent = sym.get("parent", "") or ""
        if sym.get("kind") == "class":
            classes[sym.get("name", "")] = sym
            by_parent.setdefault(sym.get("name", ""), [])
        else:
            by_parent.setdefault(parent, []).append(sym)

    lines: list[str] = []
    if target_file:
        lines.append(f"## File outline — {target_file}")
    else:
        lines.append("## File outline")
    lines.append("")

    # Classes first, with their methods nested
    for cls_name in sorted(classes):
        cls_sig = (
            classes[cls_name].get("signature", f"class {cls_name}").strip().rstrip(":")
        )
        marker = "  ← target" if cls_name == highlight else ""
        lines.append(f"{cls_sig}:{marker}")
        ds = _extract_docstring(classes[cls_name].get("body", ""))
        if ds:
            lines.append(f"    {ds}")
        for method in by_parent.get(cls_name, []):
            name = method.get("name", "")
            sig = (method.get("signature", "") or "").strip().rstrip(":")
            mark = "  ← target" if name == highlight else ""
            lines.append(f"  {sig}{mark}")
            ds = _extract_docstring(method.get("body", ""))
            if ds:
                lines.append(f"      {ds}")
        lines.append("")

    # Module-level (non-class) functions
    top_level = by_parent.get("", [])
    if top_level:
        for fn in top_level:
            name = fn.get("name", "")
            sig = (fn.get("signature", "") or "").strip().rstrip(":")
            mark = "  ← target" if name == highlight else ""
            lines.append(f"{sig}{mark}")
            ds = _extract_docstring(fn.get("body", ""))
            if ds:
                lines.append(f"    {ds}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _format_call_graph(params: dict, namespaces: dict) -> str:
    """Render the direct call graph for a target symbol.

    Given project files + a target symbol name, returns:

        ## Call graph — GameEngine._handle_move

        Called from:
          engine.py:process_command
              if action == Action.MOVE:
                  return self._handle_move(command)

        Calls into:
          self.current_room.get_exit(direction)
          self.rooms.get(exit_obj.target_room_id)
          self._describe_current_room()

    Params:
      target_symbol: qualified name (e.g. "GameEngine._handle_move").
      target_file: file where the target lives (filters callees from
        references collected inside the target's own body).
      symbol_table: list of dicts with body fields — used to locate
        the target's body for callee extraction.
      project_files: dict of {file_path: content} for cross-file
        caller search. If absent, only the target file is searched.

    Returns empty string when target_symbol is absent or no call
    sites are found — callers render as optional section.
    """
    target_symbol = (params.get("target_symbol", "") or "").strip()
    target_file = params.get("target_file", "") or ""
    symbol_table = params.get("symbol_table") or []
    project_files = params.get("project_files") or {}

    if not target_symbol:
        return ""

    # Extract the bare method/function name from a qualified name —
    # cross-file references typically don't carry the class qualifier.
    bare_name = target_symbol.rsplit(".", 1)[-1]

    # ── Find the target's body for callee extraction ────────────
    target_body = ""
    target_line_range: tuple[int, int] | None = None
    for sym in symbol_table:
        if isinstance(sym, dict) and sym.get("name") == target_symbol:
            target_body = sym.get("body", "") or ""
            line = sym.get("line")
            end_line = sym.get("end_line")
            if isinstance(line, int) and isinstance(end_line, int):
                target_line_range = (line, end_line)
            break

    # ── Find callers across project files ───────────────────────
    callers: list[tuple[str, str, str]] = []  # (file, context_line, snippet)

    # Build a simple search across project files. We look for the bare
    # name as a word, prefer hits that look like function calls
    # (`<name>(` pattern). Skip the target file's own body to avoid
    # listing the definition itself as a caller.
    import re

    call_pattern = re.compile(r"\b" + re.escape(bare_name) + r"\s*\(")
    for fp, content in project_files.items():
        if not isinstance(content, str) or not content:
            continue
        for i, line in enumerate(content.splitlines(), start=1):
            if not call_pattern.search(line):
                continue
            # Skip the def line itself
            stripped = line.strip()
            if stripped.startswith(("def ", "async def ")):
                continue
            # Skip lines within the target's own body (self-reference)
            if fp == target_file and target_line_range is not None:
                if target_line_range[0] <= i <= target_line_range[1]:
                    continue
            # Look up which symbol this caller line falls in, if we have
            # a symbol_table for this file. Prefer the innermost (smallest
            # line range) match — methods sit inside classes, and we want
            # the method as the caller, not the enclosing class.
            context = f"{fp}:{i}"
            if fp == target_file and symbol_table:
                best_range = None
                for sym in symbol_table:
                    if not isinstance(sym, dict):
                        continue
                    ln = sym.get("line")
                    el = sym.get("end_line")
                    if isinstance(ln, int) and isinstance(el, int) and ln <= i <= el:
                        span = el - ln
                        if best_range is None or span < best_range[0]:
                            best_range = (span, sym.get("name", "?"))
                if best_range is not None:
                    context = f"{fp}:{best_range[1]}"
            callers.append((fp, context, stripped))

    # Deduplicate by (context, snippet) — same call line twice would be rare
    # but possible after refactors
    seen: set[tuple[str, str]] = set()
    uniq_callers: list[tuple[str, str, str]] = []
    for c in callers:
        key = (c[1], c[2])
        if key not in seen:
            seen.add(key)
            uniq_callers.append(c)
    # Every call site (2026-09-26): the one that matters is as likely the
    # eleventh as the first, and a dropped site is invisible to the model.

    # ── Extract callees from target body ────────────────────────
    # Heuristic: look for `self.<name>(` and `<namespace>.<name>(` patterns.
    # Skip built-ins and dunders to keep signal-to-noise high.
    callees: list[str] = []
    seen_callees: set[str] = set()
    if target_body:
        # self.method(...) pattern
        self_method_pat = re.compile(r"self\.(\w+)\s*\(")
        # <name>.<method>(...) pattern, where <name> is not `self`
        attr_method_pat = re.compile(r"(\w+)\.(\w+)\s*\(")

        for line in target_body.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(
                ("#", "def ", "async def ", "class ")
            ):
                continue
            for m in self_method_pat.finditer(line):
                snippet = f"self.{m.group(1)}(...)"
                if snippet not in seen_callees:
                    seen_callees.add(snippet)
                    callees.append(snippet)
            for m in attr_method_pat.finditer(line):
                ns, meth = m.group(1), m.group(2)
                if ns in ("self", "cls"):  # handled above
                    continue
                if meth.startswith("__") and meth.endswith("__"):  # dunders
                    continue
                snippet = f"{ns}.{meth}(...)"
                if snippet not in seen_callees:
                    seen_callees.add(snippet)
                    callees.append(snippet)

    # ── Format the output block ─────────────────────────────────
    if not uniq_callers and not callees:
        return ""

    lines: list[str] = [f"## Call graph — {target_symbol}", ""]
    if uniq_callers:
        lines.append("Called from:")
        for _fp, context, snippet in uniq_callers:
            lines.append(f"  {context}")
            lines.append(f"    {snippet}")
        lines.append("")
    if callees:
        lines.append("Calls into:")
        for c in callees:
            lines.append(f"  {c}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ══════════════════════════════════════════════════════════════════════
# Multi-symbol patching (505 round) — already-rewritten context
# ══════════════════════════════════════════════════════════════════════


def _format_already_rewritten(params: dict, namespaces: dict) -> str:
    """Render the list of symbols already rewritten in this batch.

    When diagnose supplies ``related_symbols``, ``prepare_next_rewrite``
    seeds the queue with the primary target plus those related
    symbols. As ``rewrite_symbol_turn`` drains the queue, each
    successful rewrite appends its final body to
    ``context.already_rewritten`` under a file-qualified key
    ("path.py:Class.method" — rendered verbatim, so cross-file batches
    read naturally). This formatter reads that dict and renders it as a
    context block so subsequent rewrites in the same batch see what
    their co-dependents finalized to.

    Empty when no rewrites have landed yet (the first symbol in the
    queue sees nothing), or when diagnose didn't supply related
    symbols (single-symbol rewrites don't need this context).

    The turn template places this block BEFORE the current symbol so
    the model reads it as established context before authoring the
    next rewrite.
    """
    ctx = namespaces.get("context", {}) or {}
    already = ctx.get("already_rewritten") or {}
    if not already or not isinstance(already, dict):
        return ""

    lines = ["## Other symbols already changed in this batch", ""]
    lines.append(
        "These have been rewritten in this same edit session. "
        "Match the attribute names, method signatures, and return "
        "shapes they establish."
    )
    lines.append("")

    # Whole when they fit one read's share of the window; otherwise a
    # SKELETON (2026-09-26): every changed symbol is always named with its
    # signatures, and bodies are shown whole newest-first while they fit —
    # the rest as their outline. The 18-line cut hid exactly the method
    # signatures a later rewrite has to match, and a tail cut would drop the
    # EARLIEST rewrites; either is the patch silently disagreeing with the
    # diagnosis.
    from agent.context_fit import code_index, share_chars

    entries = [(q, b.rstrip()) for q, b in already.items() if b]
    budget = share_chars()
    whole: set[str] = set()
    used = 0
    for qname, body in reversed(entries):  # newest first
        if used + len(body) > budget and whole:
            break
        if used + len(body) <= budget:
            whole.add(qname)
            used += len(body)
    for qname, body in entries:
        lines.append(f"### {qname}")
        lines.append("")
        if qname in whole:
            lines.append("```python")
            lines.append(body)
            lines.append("```")
        else:
            path = qname.rpartition(":")[0] or "rewritten.py"
            outline = code_index(path, body) or "\n".join(
                ln
                for ln in body.splitlines()
                if ln.lstrip().startswith(("def ", "async def ", "class "))
            )
            lines.append(
                "(outline only — the whole body does not fit beside the newer "
                "rewrites; its signatures are what this rewrite must match)"
            )
            lines.append("```")
            lines.append(outline or body.splitlines()[0])
            lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ══════════════════════════════════════════════════════════════════════
# Step C Batch E — patch flow formatters
# ══════════════════════════════════════════════════════════════════════


def select_rewrite_instruction_template(params: dict, namespaces: dict) -> str:
    """Site #10a: dynamic template selection by symbol kind.

    Reads the symbol's `kind` field and emits the ID of the
    appropriate instruction template. The turn's instruction section
    uses `template: {$ref: "context.kind_instruction_template"}`
    to resolve this at render time.

    Unknown kinds fall back to the function template — less wrong
    than a class template for anything else.
    """
    kind = get_field(params.get("source"), "kind")
    if kind == "class":
        return "patch/rewrite_class_instruction"
    return "patch/rewrite_function_instruction"


# ══════════════════════════════════════════════════════════════════════
# Registry: pre_compute formatter name → function
# ══════════════════════════════════════════════════════════════════════

PRE_COMPUTE_FORMATTERS: dict[str, Any] = {
    "format_architecture_summary": format_architecture_summary,
    "format_architecture_listing": format_architecture_listing,
    "format_critic_blueprint": format_critic_blueprint,
    # The same listing under a second name, which the brownfield prompts use.
    "format_existing_architecture": format_architecture_listing,
    "format_tooling_convention": format_tooling_convention,
    "format_drift_facts": format_drift_facts,
    "format_prior_rejection": format_prior_rejection,
    "format_completion_criteria": format_completion_criteria,
    "format_feedback_block": format_feedback_block,
    "format_workspace_ledger": format_workspace_ledger,
    "format_session_tail": format_session_tail,
    "format_failed_checks": format_failed_checks,
    "strip_test_guidance": strip_test_guidance,
    "format_existing_goals": format_existing_goals,
    "format_survey_goals": format_survey_goals,
    "format_mission_meta": format_mission_meta,
    "format_project_file_list": format_project_file_list,
    "format_project_listing": format_project_listing,
    "format_polish_findings": format_polish_findings,
    "format_pass_description_rules": format_pass_description_rules,
    "format_polish_verified_behaviors": format_polish_verified_behaviors,
    "format_project_docs": format_project_docs,
    "format_questionnaire_report": format_questionnaire_report,
    "format_modality_sidecars": format_modality_sidecars,
    "format_search_findings": format_search_findings,
    "format_chat_search_block": format_chat_search_block,
    "format_validation_results": format_validation_results,
    "format_quality_verified_behaviors": format_quality_verified_behaviors,
    "format_aspect_definitions": format_aspect_definitions,
    "format_catalog_batch": format_catalog_batch,
    "format_session_history": format_session_history,
    "format_last_turn": format_last_turn,
    "extract_field": extract_field,
    "value_text": value_text,
    # Structural context formatters (Phase B — patch redesign)
    "format_file_outline": _format_file_outline,
    # Multi-symbol patching (505 round): renders the other symbols
    # already rewritten in this batch so the current rewrite sees
    # what its co-dependents finalized to.
    "format_already_rewritten": _format_already_rewritten,
    "select_rewrite_instruction_template": select_rewrite_instruction_template,
}
