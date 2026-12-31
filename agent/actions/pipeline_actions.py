"""New actions for the CUE flow pipeline.

These actions support the file_ops lifecycle (validation, retry budget)
and prepare_context (git summary). They're registered in the action registry
alongside existing actions.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import Any

from agent import check_policy, languages, pytest_output
from agent.actions.check_result import check_line, check_result
from agent.models import StepInput, StepOutput
from agent.persistence.manager import ENV_FILE, QUARANTINE_DIR
from agent.effects.protocol import command_output

logger = logging.getLogger(__name__)

#: The mission's environment config (validation commands per language,
#: interactive_prompt), workspace-relative: read and written through effects.
ENV_CONFIG_PATH = ENV_FILE


# ── Repair test loop (Phase B.5) ──────────────────────────────────────
# For a repair-profile brownfield goal, the repo's OWN failing tests are the
# ground truth: the verification, the interface spec (how the code is called),
# and the feedback loop. The retest proved every failing run had the right
# file/symbol but no working test-in-the-loop; langcodes won because 7 of 30
# turns were real pytest runs iterated to green. These helpers select the
# relevant test files from goal terms (via the unused search_files effect) and
# capture a baseline so downstream can (a) dispatch a deterministic pytest
# verification and (b) seed diagnose with the failing test's call signature.

_STOPWORDS = frozenset(
    "the a an and or but for with when then this that from into via must should "
    "make sure ensure fix add remove change update value values same produce "
    "produces produced correctly correct properly using use uses given return "
    "returns object objects method function class test tests case cases "
    # low-signal bug-report prose — present in the description, absent in code
    "missing broken incorrect wrong fails failing failed raise raises raised "
    "error errors bug issue does not doesnt implement implemented support "
    "supported handle handled expected actual instead currently".split()
)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_TEST_PATH_RE = re.compile(r"(^|/)(test_|tests?/|conftest)")


def extract_repair_terms_tiered(description: str) -> tuple[list[str], list[str]]:
    """(strong, weak) terms from a goal description.

    strong — quoted `literals` and CamelCase/snake_case/mixed-case identifiers
    (the names a test file would actually reference). weak — remaining
    lowercase prose words. The tiers matter: the corrected-retest miss came
    from weak words ("file", "open", "lines") polluting the grep alternation —
    big generic test files out-hit the right one on prose, so fsspec selected
    test_local/test_cached over test_dirfs and astropy selected
    test_c_reader/test_table over test_qdp. Search STRONG terms alone whenever
    any exist; weak is a fallback for identifier-free descriptions only.
    """
    strong: list[str] = []
    weak: list[str] = []
    seen: set[str] = set()

    def _add(t: str, bucket: list[str]) -> None:
        t = t.strip().strip(".")
        if not t or t.lower() in _STOPWORDS or len(t) < 3:
            return
        if t not in seen:
            seen.add(t)
            bucket.append(t)

    # Backticked literals first — highest signal (dotted paths, call exprs).
    for m in _BACKTICK_RE.finditer(description):
        for tok in _IDENT_RE.findall(m.group(1)):
            _add(tok, strong)
    # CamelCase / snake_case / has_underscore / mixed-case identifiers.
    for tok in _IDENT_RE.findall(description):
        if "_" in tok or not tok.islower() or not tok.isalpha():
            _add(tok, strong)
    # Lowercase content words (bounded) — weak tier.
    for tok in _IDENT_RE.findall(description):
        if len(weak) >= 8:
            break
        _add(tok, weak)
    # Every identifier (2026-09-26): the 13th can be the module name that
    # drives the module-match ranking. The weak tier stays bounded — prose
    # words are what polluted the grep, and they are only a fallback.
    return strong, weak


def extract_repair_terms(description: str) -> list[str]:
    """Flat view of the tiered extraction (strong first)."""
    strong, weak = extract_repair_terms_tiered(description)
    return strong + weak


def _is_test_path(path: str) -> bool:
    return bool(_TEST_PATH_RE.search(path)) and path.endswith(".py")


def _module_stems(terms: list[str]) -> set[str]:
    """Module-name stems (lowercased) worth matching a test file against: the
    identifier parts of the terms (e.g. a fix naming `sympy/geometry/point.py`
    or `Point.distance` → {'point','distance',...}). Case-insensitive — `Point`
    must match `test_point.py`. Extra stems are harmless: they only help when a
    test BASENAME equals one."""
    stems: set[str] = set()
    for t in terms:
        base = t.rsplit("/", 1)[-1].rsplit(".", 1)[0]  # path/ext tail
        for part in re.split(r"[^A-Za-z0-9]+", base):
            if len(part) >= 3 and part.isalpha():
                stems.add(part.lower())
    return stems


async def _grep_test_files(effects, terms: list[str]) -> list[str]:
    """Rank candidate test files. Primary key: MODULE-NAME MATCH — a test whose
    basename is test_<module> / <module>_test for a module named in the terms
    (sympy pilot: point.py's real regression lives in test_point.py, but plain
    term-hit ranking picked test_args/test_line and verified green against the
    wrong suite). Secondary key: term-hit count. Both glob patterns queried
    (LocalEffects expands non-recursively; container grep + mock fnmatch
    recurse; a double-hit counts consistently)."""
    if not terms:
        return []
    content_pattern = "|".join(re.escape(t) for t in terms)
    stems = _module_stems(terms)
    hits: dict[str, int] = {}
    for pattern in ("*.py", "**/*.py"):
        try:
            res = await effects.search_files(pattern, content_pattern=content_pattern)
        except Exception as e:  # noqa: BLE001
            logger.warning("repair-tests: search_files(%s) failed (%s)", pattern, e)
            continue
        for m in getattr(res, "matches", []) or []:
            fp = getattr(m, "file_path", "")
            if _is_test_path(fp):
                hits[fp] = hits.get(fp, 0) + 1

    def _module_match(fp: str) -> int:
        stem = os.path.basename(fp)[:-3]  # strip .py
        base = (
            stem[5:]
            if stem.startswith("test_")
            else (stem[:-5] if stem.endswith("_test") else stem)
        )
        return 1 if base in stems else 0

    # module-match first (desc), then hit count (desc), then path (stable).
    return [
        fp
        for fp, _ in sorted(
            hits.items(), key=lambda kv: (-_module_match(kv[0]), -kv[1], kv[0])
        )
    ]


async def _baseline(
    effects, test_files: list[str]
) -> tuple[str, list[str], bool, bool]:
    """Run the candidate suite once. Returns (command, failing_nodes,
    collect_ok, witnessed) — witnessed = the suite FAILS at baseline, i.e. it
    actually exhibits the defect this goal exists to fix."""
    command = "python -m pytest -q -x --no-header " + " ".join(test_files)
    failing_nodes: list[str] = []
    collect_ok = True
    try:
        # 90s: must fit inside the TB adapter's wall-clock park margin
        # (0.1 x deadline = ~100s) — a longer exec straddling the deadline gets
        # its container torn down mid-flight (the b5c 404 teardown race).
        base = await effects.run_command(["/bin/sh", "-c", command], timeout=90)
        out = command_output(base)
        # collect_ok False (pytest died before its tests: a collection error,
        # an internal error, a conftest that does not import) is the baseline
        # stand-down signal: a suite that can't collect at baseline can never
        # indict an edit. A timeout is no verdict at all: no nodes, collect_ok.
        failing_nodes = pytest_output.failed_nodes(out)
        collect_ok = not pytest_output.collection_broken(
            pytest_output.outcome_of(base), out
        )
    except Exception as e:  # noqa: BLE001 — baseline is best-effort
        logger.warning("repair-tests: baseline run failed (%s)", e)
        return command, [], True, True  # infra miss — don't reject the pick
    # A WITNESS is a named failing/errored test node or a broken collection —
    # NOT a bare nonzero exit code. The failing nodes (FAILED, node-level
    # ERROR) and the collection outcome are read above, so a nonzero rc with
    # none of those is noise (warnings-as-errors, session teardown, plugin exit
    # codes). Treating that as a witness dispatched a deterministic verify
    # against an effectively-green baseline — which, in SWE-bench (the failing
    # regression test is HELD OUT, so no in-repo test indicts THIS bug),
    # trivially "passed" and completed the goal with zero edits (pilot-3: 4
    # empty patches from django-10554/pylint-4551/4604/sympy). Without a real
    # witness the caller returns {} and the goal routes diagnose-first from the
    # problem statement instead.
    witnessed = bool(failing_nodes) or not collect_ok
    return command, failing_nodes, collect_ok, witnessed


async def derive_repair_tests(effects, goal_description: str) -> dict:
    """Select ≤2 relevant test files for a repair goal and baseline them.

    Returns {command, test_files, failing_nodes, collect_ok, derived: True},
    or {} when no candidate WITNESSES the defect (→ caller falls back to the
    LLM evaluator).

    THE WITNESS RULE: on a repair mission, a suite that is fully green at
    baseline cannot be the ground truth — the bug is unfixed, so the right
    tests must be failing. The corrected retest proved both halves live:
    fsspec/astropy selected green suites (weak-term pollution) and completed
    confidently wrong; langcodes selected a baseline-failing suite and
    RESOLVED. Strong terms are searched alone when any exist; a green first
    pick retries the next-ranked candidates once before falling back.
    """
    if effects is None:
        return {}
    strong, weak = extract_repair_terms_tiered(goal_description)
    ranked = await _grep_test_files(effects, strong if strong else weak)
    if not ranked and strong:
        ranked = await _grep_test_files(effects, weak)  # identifier miss — try prose
    if not ranked:
        return {}

    # Try up to two candidate pairs, requiring a baseline witness.
    for start in (0, 2):
        test_files = ranked[start : start + 2]
        if not test_files:
            break
        command, failing_nodes, collect_ok, witnessed = await _baseline(
            effects, test_files
        )
        if witnessed:
            return {
                "command": command,
                "test_files": test_files,
                "failing_nodes": failing_nodes,
                "collect_ok": collect_ok,
                "derived": True,
            }
        logger.info(
            "repair-tests: %s green at baseline — not a witness, trying next",
            test_files,
        )
    return {}


def is_repair_profile(mission) -> bool:
    return getattr(getattr(mission, "config", None), "task_profile", "") == "repair"


# Check and smoke output is kept WHOLE (2026-09-26). _cap_diagnostic cut it
# to 800-1,200 chars (a traceback kept head + tail); every prompt that
# renders it now sizes it to the serving window at render time
# (agent/context_fit.py) — the diagnosis seed, the escalation seed, and the
# patch/rewrite validation-error sections.


# Extensions that skip validation (non-code files)
_SKIP_EXTENSIONS = {
    "md",
    "txt",
    "csv",
    "cfg",
    "ini",
    "env",
    "gitkeep",
    "gitignore",
    "lock",
    "svg",
    "png",
    "jpg",
    "jpeg",
    "gif",
}

# Structured data files the program loads at runtime (world.yaml, save.json,
# pyproject.toml, …). These were previously skipped, so a malformed data file
# sailed through the structural gate and only broke at runtime — an expensive,
# often mis-diagnosed failure (e.g. Step-3.5/Qwen3-Next YAML breakages). We now
# give them a PARSE-VALIDITY check (the data analog of the Python syntax gate)
# via action_check_data_file. Parse-only — NOT style/lint — so a real
# malformation blocks the structural goal while formatting nits don't.
# The data-extension set now lives in agent/languages.py (languages.is_data).


async def _load_env_config(effects) -> dict:
    """Load ``.agent/env.json`` for the mission, returning {} on any failure.

    Read through the effects layer so the path resolves against the mission's
    working_directory — NOT the agent process cwd. (Reading it via a bare
    relative ``Path`` wrote/read the repo's own ``.agent/`` and cross-contaminated
    missions; effects.read_file is working_dir-scoped and traversal-safe.)"""
    if effects is None:
        return {}
    try:
        fc = await effects.read_file(ENV_CONFIG_PATH)
    except Exception:  # noqa: BLE001 - missing/unreadable env config → no config
        return {}
    if not getattr(fc, "exists", False):
        return {}
    try:
        return json.loads(getattr(fc, "content", "") or "") or {}
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning("Failed to parse .agent/env.json: %s", e)
        return {}


async def action_lookup_validation_env(step_input: StepInput) -> StepOutput:
    """Look up validation commands for a file extension from .agent/env.json.

    Returns env_found=true with validation_commands if the extension is known.
    Returns skip_validation=true for non-code files.
    Returns env_found=false if the extension is unknown (triggers set_env).
    """
    target = step_input.params.get("target", "")
    if not target:
        return StepOutput(
            result={"skip_validation": True},
            observations="No target file specified — skipping validation",
        )

    ext = languages.ext_of(target)

    if ext in _SKIP_EXTENSIONS:
        return StepOutput(
            result={"skip_validation": True},
            observations=f"Non-code file ({ext}) — skipping validation",
        )

    # Structured data files get a built-in parse-validity check (not env
    # commands, not set_env) — see action_check_data_file. Routed here before
    # the env lookup so it's consistent regardless of project tooling.
    if languages.is_data(ext):
        return StepOutput(
            result={"is_data_file": True},
            observations=f"Data file ({ext}) — parse-validity check",
        )

    env_config = await _load_env_config(step_input.effects)
    if ext in env_config:
        commands = env_config[ext]
        return StepOutput(
            result={"env_found": True},
            observations=f"Found validation config for .{ext}",
            context_updates={"validation_commands": commands},
        )

    return StepOutput(
        result={"env_found": False},
        observations=f"No validation config for .{ext} — set_env needed",
    )


# ── Post-install verification ─────────────────────────────────────────

# "PyYAML>=6.0", "requests[socks] ; python_version>'3.8'" -> the bare name.
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _declared_distributions(pyproject: str, requirements: str) -> list[str]:
    """Distribution names the project declares, from pyproject and/or
    requirements.txt.

    Distribution names are used deliberately rather than module names: the two
    routinely differ (PyYAML->yaml, beautifulsoup4->bs4), and a manifest
    declares the former. importlib.metadata resolves exactly that, so no
    name-mapping guesswork is needed.
    """
    names: list[str] = []
    if pyproject:
        try:
            import tomllib

            data = tomllib.loads(pyproject)
        except Exception:  # noqa: BLE001 — a malformed manifest is not our error
            data = {}
        deps = (data.get("project") or {}).get("dependencies") or []
        if isinstance(deps, list):
            names.extend(str(d) for d in deps)
    for line in (requirements or "").splitlines():
        line = line.strip()
        # Skip comments, blanks, and pip flags (-r, -e, --index-url, …).
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        names.append(line)
    out: list[str] = []
    for raw in names:
        m = _REQ_NAME_RE.match(raw)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


async def action_verify_project_env(step_input: StepInput) -> StepOutput:
    """Confirm the DECLARED dependencies are actually present.

    project_ops used to report success on "the install commands exited 0",
    which is not the same claim. The empty-venv run reported success on every
    cycle while nothing was installed, and that false success propagated into
    the workspace ledger ("[provision] … — success") where the next diagnosis
    read it as settled (dev/POOLSIDE_TRAP_ROOTCAUSE.md).

    Runs one probe in the interpreter the project will actually use — so it
    also catches an install that landed in a DIFFERENT interpreter than the one
    the program runs under, which is the failure this whole subsystem exists to
    prevent.

    Result:
        env_verified: bool — nothing declared, or everything declared is present
        missing: list[str] — declared distributions the interpreter cannot find
    """
    effects = step_input.effects
    if effects is None:
        return StepOutput(
            result={"env_verified": True, "missing": []},
            observations="No effects interface — skipping env verification",
        )

    async def _maybe_read(path: str) -> str:
        try:
            if not await effects.file_exists(path):
                return ""
            fc = await effects.read_file(path)
            return getattr(fc, "content", "") or ""
        except Exception:  # noqa: BLE001 — absence is the common case
            return ""

    declared = _declared_distributions(
        await _maybe_read("pyproject.toml"), await _maybe_read("requirements.txt")
    )
    if not declared:
        return StepOutput(
            result={"env_verified": True, "missing": []},
            observations="No declared dependencies to verify",
        )

    probe = (
        "import importlib.metadata as md, sys\n"
        "missing = []\n"
        "for name in sys.argv[1:]:\n"
        "    try:\n"
        "        md.distribution(name)\n"
        "    except Exception:\n"
        "        missing.append(name)\n"
        "print(','.join(missing))\n"
    )
    res = await effects.run_command(["python", "-c", probe, *declared], timeout=60)

    if res.return_code != 0:
        # The probe itself could not run — report unverified rather than
        # inventing a pass. A broken interpreter is exactly what we are looking
        # for here.
        logger.warning(
            "env verification probe failed (rc=%s): %s",
            res.return_code,
            (res.stderr or "")[:200],
        )
        return StepOutput(
            result={"env_verified": False, "missing": declared},
            observations=f"Could not verify {len(declared)} declared dependencies",
        )

    missing = [n for n in (res.stdout or "").strip().split(",") if n]
    if missing:
        logger.warning(
            "env verification: %d declared dependencies are NOT installed in the "
            "interpreter the project runs under: %s",
            len(missing),
            ", ".join(missing),
        )
    return StepOutput(
        result={"env_verified": not missing, "missing": missing},
        observations=(
            f"All {len(declared)} declared dependencies present"
            if not missing
            else f"Missing declared dependencies: {', '.join(missing)}"
        ),
    )


async def action_collect_env_field(step_input: StepInput) -> StepOutput:
    """Collect a named field from all language sections in .agent/env.json.

    Iterates every language section (e.g., "py", "js") in the env config,
    extracts the named field from each, and publishes a flat list of
    shell command strings. Used by project_ops to collect install_command
    from all languages for sequential execution via run_commands.

    Params:
        field: The key to extract from each lang section (e.g., "install_command")
        output_key: Context key to publish the collected list under
                    (default: "collected_commands")

    Result:
        commands_found: bool — whether any commands were collected
    Publishes:
        <output_key>: list of shell command strings
    """
    field = step_input.params.get("field", "install_command")
    output_key = step_input.params.get("output_key", "collected_commands")

    env_config = await _load_env_config(step_input.effects)
    if not env_config:
        return StepOutput(
            result={"commands_found": False},
            observations="No env config found",
            context_updates={output_key: []},
        )

    commands = []
    for lang, section in env_config.items():
        if isinstance(section, dict) and field in section:
            cmd = section[field]
            if cmd:
                # Convert command arrays to shell strings
                if isinstance(cmd, list):
                    cmd = " ".join(str(part) for part in cmd)
                commands.append(str(cmd))
                logger.info("Collected %s from %s: %s", field, lang, cmd)

    # Route Python dependency installs through uv so each project gets a clean,
    # isolated venv and the install lands in the SAME interpreter the framework
    # runs the program under. Bare `pip` is ambient and was silently installing
    # into the wrong (sometimes broken) interpreter while the program ran under
    # another — every interactive goal then failed regardless of code quality.
    if field == "install_command":
        commands = _uvize_install_commands(commands, env_config)

    return StepOutput(
        result={"commands_found": len(commands) > 0},
        observations=f"Collected {len(commands)} {field} command(s) from env config",
        context_updates={output_key: commands},
    )


def _uvize_install_commands(commands: list[str], env_config: dict) -> list[str]:
    """Rewrite Python installs to use uv and a per-project venv.

    - ``pip``/``pip3`` → ``uv pip`` (installs into the per-project venv).
    - ``pip install -e .`` → ``uv pip install -r pyproject.toml``. Editable
      installs BUILD the project, which fails for the common flat-layout (several
      top-level modules — setuptools refuses auto-discovery). The framework runs
      programs via ``python main.py`` from the project root, so only the declared
      DEPENDENCIES are needed; installing them from pyproject sidesteps the build.
    - Prepend ``uv venv --allow-existing`` for Python **only when a Python
      install will actually run into it**.
    Non-Python install commands (npm, cargo, …) pass through unchanged.

    THE VENV IS GATED ON A REAL INSTALL, NOT ON A ``py`` SECTION. It used to be
    seeded from ``isinstance(env_config.get("py"), dict)``, and ``syntax`` is a
    required field for every detected extension — so every Python project always
    has a ``py`` section. A model that omitted ``install_command`` (its own
    prompt calls that "optional") therefore produced NO commands, and this
    function still returned ``["uv venv --allow-existing --python 3.x"]``: venv
    creation with nothing after it. The caller computes ``commands_found`` AFTER
    this rewrite, so that lone line made the step report success while creating
    an EMPTY venv — which then shadowed a working system interpreter for every
    command and PTY for the rest of the mission (``local.py`` activates any
    ``.venv`` with a ``bin/python``). One 2h run lost ~50 minutes to the
    resulting blind diagnose loop; see dev/POOLSIDE_TRAP_ROOTCAUSE.md.

    An empty venv is strictly worse than no venv: the arm in that comparison
    that created none ran fine on system Python."""
    out: list[str] = []
    python_install = False
    for cmd in commands:
        toks = cmd.split()
        # Normalize bare pip → uv pip (the LLM may emit either, or `uv pip`).
        if toks and toks[0] in ("pip", "pip3"):
            toks = ["uv", "pip", *toks[1:]]
        # `python -m pip install …` is the third form models reach for.
        elif toks[:3] in (["python", "-m", "pip"], ["python3", "-m", "pip"]):
            toks = ["uv", "pip", *toks[3:]]
        # An editable project install (`... install -e .`) BUILDS the project,
        # which fails for the common flat-layout (several top-level modules —
        # setuptools refuses auto-discovery). The framework runs programs via
        # `python main.py` from the root, so install the declared DEPENDENCIES
        # from pyproject instead. Gated on a uv pip install so non-pip commands
        # that merely contain "-e" can't be clobbered.
        if toks[:3] == ["uv", "pip", "install"]:
            python_install = True
            if "-e" in toks[3:] or "--editable" in toks[3:]:
                toks = ["uv", "pip", "install", "-r", "pyproject.toml"]
        out.append(" ".join(toks))

    # A Python project that declared NO install command is the trap condition.
    # Say so — the step used to report success and move on, leaving the failure
    # to surface an hour later as a ModuleNotFoundError with no trace back here.
    if isinstance(env_config.get("py"), dict) and not python_install:
        logger.warning(
            "env detection produced a `py` section but NO Python install "
            "command; skipping venv creation so the system interpreter stays "
            "usable. Declared dependencies will NOT be installed — if the "
            "project imports third-party packages it will fail at startup."
        )

    if python_install:
        # Pin the venv to the interpreter the framework itself runs on.
        # Unpinned, uv discovers whatever PATH offers — live failure: the
        # macOS system Python 3.9.6, where the 3.10+ union/generic syntax
        # models routinely write parses (every syntax gate passes) but
        # raises TypeError at import. The smoke gate then fails forever
        # while diagnose flounders, because the code is CORRECT for any
        # modern interpreter (284 repair dispatches on one goal, live).
        pinned = f"{sys.version_info.major}.{sys.version_info.minor}"
        out.insert(0, f"uv venv --allow-existing --python {pinned}")
    return out


def _module_name_for(file_path: str, working_dir: str | None) -> str:
    """The dotted import name of a Python file ("" for anything else).

    Derived from the path RELATIVE to the workspace — the import check runs
    there. An absolute target (a diagnosis can name one) used to become
    ``private.tmp.tier.<arm>.engine``: every import check on it failed, and
    on 2026-09-22 a correct `take` handler was reported as a failed fix while
    the follow-up diagnosis rightly blamed the validator. Real paths are
    compared because /tmp is /private/tmp on macOS.
    """
    if not file_path.endswith(".py"):
        return ""
    path = file_path
    if working_dir and os.path.isabs(path):
        rel = os.path.relpath(os.path.realpath(path), os.path.realpath(working_dir))
        if not rel.startswith(".."):
            path = rel
    return path[: -len(".py")].replace(os.sep, ".").replace("/", ".").lstrip(".")


def _substitute_command(template, file_path: str, module_name: str) -> list | None:
    """Fill {file}/{module} placeholders in an env command template."""
    if isinstance(template, list):
        return [
            part.replace("{file}", file_path).replace("{module}", module_name)
            for part in template
        ]
    if isinstance(template, str):
        return (
            template.replace("{file}", file_path)
            .replace("{module}", module_name)
            .split()
        )
    return None


#: The check kinds action_run_validation_checks_from_env runs on every file it is
#: given, in this order (the smoke boot beside them depends on the mission): the
#: findings a file's own checks can judge again.
FILE_CHECK_KINDS = ("syntax", "import", "lint")


async def action_run_validation_checks_from_env(
    step_input: StepInput,
) -> StepOutput:
    """Execute validation commands from the env config.

    Runs formatter first (if configured), then syntax (required), import,
    and lint checks deterministically, for EVERY file the operation
    changed (params.files, falling back to the single dispatch target).
    Cross-file batches are Python-only today, so one env command set
    (selected by the target's extension) covers all files.
    No LLM involvement — commands come from .agent/env.json.
    """
    effects = step_input.effects
    commands = step_input.context.get("validation_commands", {})
    target = step_input.params.get("target", "")
    files_param = step_input.params.get("files", []) or []
    if isinstance(files_param, str):
        files_param = [files_param] if files_param else []
    files = [str(f) for f in files_param if str(f)] or ([target] if target else [])

    if not effects or not commands or not files:
        return StepOutput(
            result={"all_passing": True},
            observations="No commands, files, or effects — skipping",
            context_updates={"validation_results": []},
        )

    results = []
    syntax_failed = False
    has_issues = False

    working_dir = getattr(effects, "working_directory", None) or step_input.context.get(
        "working_directory"
    )
    for file_path in files:
        module_name = _module_name_for(file_path, working_dir)

        # ── Run formatter before validation (non-fatal) ──────────
        # If a formatter command is configured, run it to normalize
        # indentation, whitespace, and style before checks.
        fmt_cmd = _substitute_command(commands.get("formatter"), file_path, module_name)
        if fmt_cmd:
            try:
                await effects.run_command(fmt_cmd, timeout=30)
                logger.info("Formatter ran: %s", " ".join(fmt_cmd))
            except Exception as e:
                logger.warning("Formatter failed (non-fatal): %s — %s", fmt_cmd, e)

        for tier in FILE_CHECK_KINDS:
            cmd = _substitute_command(commands.get(tier), file_path, module_name)
            if not cmd:
                continue
            if tier == "lint":
                cmd = check_policy.lint_command(cmd)

            try:
                result = await effects.run_command(cmd, timeout=30)
                passed = result.return_code == 0
            except Exception as e:
                logger.warning("Validation command failed: %s — %s", cmd, e)
                passed = False
                result = type(
                    "R", (), {"stdout": "", "stderr": str(e), "return_code": 1}
                )()

            check = {
                "name": f"{tier}: {file_path}",
                "file": file_path,
                "passed": passed,
                "tier": tier,
                "required": tier == "syntax",
                "stdout": ((result.stdout) if hasattr(result, "stdout") else ""),
                "stderr": ((result.stderr) if hasattr(result, "stderr") else ""),
            }
            if tier == "lint" and not passed:
                found = check_policy.lint_findings(cmd, check["stdout"], file_path)
                if found:
                    check["findings"] = [f.model_dump() for f in found]
            results.append(check)

            if not passed:
                if tier == "syntax":
                    syntax_failed = True
                else:
                    has_issues = True

    # Build a human-readable formatted output string from the check
    # results so downstream consumers (e.g. the diagnose_issue flow
    # seeding prompt) can interpolate it directly as terminal output.
    # validation_results remains available as structured data for
    # consumers that need to reason over pass/fail tiers.
    # A lint row whose findings were read shows them, one line each.
    output_lines: list[str] = [check_policy.check_text(r) for r in results]
    # ── Smoke-boot check: does the program still start? ───────────
    # A syntactically valid edit can still break startup (the gate later
    # re-reports it and reopens goals — observed live: one bad edit
    # cascaded into 9 reopens). Once the program is KNOWN bootable
    # (environment_verified — during the structural phase it legitimately
    # isn't yet), every write re-runs the architecture's smoke command;
    # a failure routes into the same-dispatch self-correct loop instead
    # of surfacing N cycles later as behavioral symptoms.
    smoke_failed = False
    if not syntax_failed:
        smoke_cmd = ""
        smoke_baseline_ok = None
        try:
            mission = await effects.load_mission()
            if mission is not None and getattr(mission, "environment_verified", False):
                arch = getattr(mission, "architecture", None)
                smoke_cmd = (getattr(arch, "effective_smoke_command", "") or "").strip()
                smoke_baseline_ok = getattr(mission, "smoke_baseline_ok", None)
        except Exception:
            smoke_cmd = ""
        # BASELINE STAND-DOWN: the smoke command already failed on the
        # untouched repo (unbuilt brownfield checkout — swe-bench-astropy's
        # `import astropy` fails regardless of the edit). A check that failed
        # at baseline can never indict THIS edit; running it would route a
        # correct patch into the self-correct rewrite loop chasing an
        # unappeasable environmental failure (~290s of whole-file rewrites
        # observed). Skip it entirely and say so.
        if smoke_cmd and smoke_baseline_ok is False:
            output_lines.append(
                f"[SKIP] smoke_boot: {smoke_cmd} — failing at BASELINE "
                "(pre-existing, cannot indict this edit)"
            )
            smoke_cmd = ""
        if smoke_cmd:
            from agent.actions.mission_actions import (
                SMOKE_RESULT_STATE_KEY,
                apply_startup_verdict,
                program_fingerprint,
            )

            # The files the command runs on, fingerprinted BEFORE it runs: the
            # startup goal's re-verification reuses this result only while
            # the program is unchanged (mission_actions._smoke_pass_still_holds).
            fingerprint = await program_fingerprint(effects, mission)
            try:
                smoke = await effects.run_command(
                    ["/bin/sh", "-c", smoke_cmd], timeout=20
                )
                passed = smoke.return_code == 0 and not smoke.timed_out
            except Exception as e:
                smoke = type(
                    "R", (), {"stdout": "", "stderr": str(e), "return_code": 1}
                )()
                passed = False
            # The startup goal's own verdict (action_evaluate_deterministic_
            # result) also fails a clean exit whose output shows an error, so
            # the record carries both halves.
            errors = liveness_scan(
                f"{getattr(smoke, 'stdout', '')}\n{getattr(smoke, 'stderr', '')}"
            )
            await effects.write_state(
                SMOKE_RESULT_STATE_KEY,
                {
                    "command": smoke_cmd,
                    "exit_ok": passed,
                    "errors": errors,
                    "fingerprint": fingerprint,
                },
            )
            # This run IS the startup goal's check: the goal stays complete
            # through an edit that keeps the program starting and reopens when
            # one does not (apply_startup_verdict).
            if apply_startup_verdict(
                mission, passed and not errors
            ) and not await effects.save_mission(mission):
                logger.warning("Validation: the startup goal's verdict was not saved")
            row = check_result(
                f"smoke_boot: {smoke_cmd}",
                "",
                passed,
                stdout=getattr(smoke, "stdout", ""),
                stderr=getattr(smoke, "stderr", ""),
                tier="smoke",
            )
            results.append(row)
            if not passed:
                smoke_failed = True
                output_lines.append(check_line(row))
                output_lines.append(
                    "  The program no longer starts after this edit — the edit "
                    "must be corrected."
                )
            else:
                output_lines.append(f"[PASS] smoke_boot: {smoke_cmd}")

    validation_output = "\n".join(output_lines)

    # THE SHARED DECISION (agent/check_policy.py): the table, and the review
    # record of the goal this dispatch serves, that the structural sweep and
    # the re-certification decide with. `has_issues` is true for every
    # non-required failure, so file_ops routes on the block reason instead.
    # A one-pass kind blocking now has its pass spent HERE, where the finding
    # goes to the model for repair: the next check of this goal's work lets it
    # through with a note, so a finding the model leaves costs one pass, not a
    # loop.
    findings = check_policy.findings_of_rows(results)
    goal_id = str(step_input.params.get("goal_id", "") or "")
    goal, owner = None, None
    if goal_id and findings:
        try:
            owner = await effects.load_mission()
        except Exception as e:  # noqa: BLE001 — decided with no review record
            logger.warning("Validation: cannot load the mission (%s)", e)
        goal = next(
            (g for g in getattr(owner, "goals", None) or [] if g.id == goal_id), None
        )
        if goal is None:
            logger.warning(
                "Validation: goal %s is not in the mission; its review record "
                "cannot be read or spent",
                goal_id,
            )
    decision = check_policy.goal_verdict(goal, findings)
    review_spent = check_policy.spend(goal, decision.asks) if goal else []
    if review_spent and not await effects.save_mission(owner):
        logger.warning(
            "Validation: the spent %s pass of goal %s was not saved",
            "/".join(review_spent),
            goal_id,
        )

    return StepOutput(
        result={
            "all_passing": not syntax_failed and not has_issues and not smoke_failed,
            "syntax_failed": syntax_failed,
            "smoke_failed": smoke_failed,
            "has_issues": has_issues,
            # The blocking check kind ("syntax", "import", "lint", "smoke"),
            # or "" when nothing blocks.
            "block_reason": decision.block or "",
            # The one-pass kinds whose pass this check spent.
            "review_spent": review_spent,
        },
        observations=f"Validation: {sum(1 for r in results if r['passed'])}/{len(results)} checks passed",
        context_updates={
            "validation_results": results,
            "validation_output": validation_output,
        },
    )


def _parse_data_file(ext: str, content: str) -> tuple[bool, str]:
    """Return (parses_ok, detail) — parse-only validity for one data file
    (agent.data_trace.parse_data); an unrecognized extension passes with a
    note."""
    from agent.data_trace import DATA_EXTS, parse_data

    if ext not in DATA_EXTS:
        return True, f"unrecognized data ext '{ext}' — skipped"
    _, err = parse_data(ext, content)
    return not err, err


async def action_check_data_file(step_input: StepInput) -> StepOutput:
    """Parse-validity check for a structured data file (.yaml/.yml/.json/.toml).

    The data analog of the Python syntax gate: parse the file and report a
    single required ``syntax: <file>`` check, so the structural gate blocks a
    malformed data file exactly as it blocks a syntax error — instead of letting
    it pass and break (and get mis-diagnosed) at runtime. Parse-only, not
    style/lint. Output shape mirrors ``action_run_validation_checks_from_env``
    so the file_ops routing and the check policy (agent/check_policy.py) read it
    like any syntax check.
    """
    effects = step_input.effects
    target = step_input.params.get("target", "")
    ext = languages.ext_of(target)

    if not effects or not target:
        ok, detail = True, "no target/effects — skipped"
    else:
        try:
            fc = await effects.read_file(target)
            content = getattr(fc, "content", "") if getattr(fc, "exists", False) else ""
        except Exception as e:  # noqa: BLE001
            content, detail = "", f"could not read file: {e}"
        if not content:
            # Empty/unreadable: empty parses as valid for all three formats —
            # nothing structural to flag.
            ok, detail = True, locals().get("detail", "") or "empty file"
        else:
            ok, detail = _parse_data_file(ext, content)

    check = check_result(
        f"syntax: {target}", "", ok, stderr="" if ok else detail, tier="syntax"
    )
    check["file"] = target
    status = "PASS" if ok else "FAIL"
    validation_output = check_line(check)
    return StepOutput(
        result={
            "all_passing": ok,
            "syntax_failed": not ok,
            "has_issues": False,
        },
        observations=f"Data-file parse check ({ext or '?'}): {status}"
        + (f" — {detail}" if detail else ""),
        context_updates={
            "validation_results": [check],
            "validation_output": validation_output,
        },
    )


def _sanitize_env_commands(env_config: dict) -> list:
    """Resolve interpreters and verify tools in model-proposed check commands.

    Mutates ``env_config`` in place; returns human-readable adjustment notes.
    Walks every language block's command lists (syntax/import/lint/formatter/
    install_command — anything shaped like [argv0, ...]):

    - argv0 ``python``/``python3`` not on PATH → rewritten to
      ``sys.executable`` (the interpreter the agent itself runs under —
      guaranteed present, has py_compile, and ``-c`` imports resolve
      against the workspace cwd exactly as before).
    - any other argv0 not on PATH → the entry is REMOVED, but ONLY for
      gate-check keys (syntax/import/lint/formatter/typecheck): the gate
      skips a check it could never run instead of failing every file with
      FileNotFoundError. Non-check commands (install_command etc.) are
      left verbatim — installs have their own normalization machinery and
      may become runnable after provisioning.

    ``{file}``-style placeholders and non-command values are untouched.
    """
    import shutil as _shutil
    import sys as _sys

    check_keys = {"syntax", "import", "lint", "formatter", "typecheck"}
    notes: list = []

    def _fix_cmd(key, cmd):
        """Returns (new_cmd_or_None, note_or_None); None cmd = drop entry."""
        if not (isinstance(cmd, list) and cmd and isinstance(cmd[0], str)):
            return cmd, None
        tok0 = cmd[0]
        if _shutil.which(tok0) is not None:
            return cmd, None
        if tok0 in ("python", "python3"):
            return [_sys.executable] + cmd[1:], (
                f"interpreter {tok0!r} not on PATH — rewrote to sys.executable"
            )
        if key in check_keys:
            return None, (
                f"tool {tok0!r} not on PATH — dropped the check entry "
                f"(gate will skip it)"
            )
        return cmd, None

    for lang, block in list(env_config.items()):
        if not isinstance(block, dict):
            continue
        for key, val in list(block.items()):
            new_cmd, note = _fix_cmd(key, val)
            if note:
                notes.append(f"[{lang}.{key}] {note}")
            if new_cmd is None:
                del block[key]
            elif new_cmd is not val:
                block[key] = new_cmd
    return notes


async def action_persist_validation_env(step_input: StepInput) -> StepOutput:
    """Parse LLM-generated validation config and save to .agent/env.json.

    The inference response should be a JSON object mapping extensions
    to validation commands (syntax, import, lint). Commands are sanitized
    before persisting — see _sanitize_env_commands.
    """
    raw = step_input.context.get("inference_response", "")

    # Parse env config from inference response
    from agent.llm_json import parse_llm_json

    env_config = None
    if isinstance(raw, dict):
        env_config = raw
    elif isinstance(raw, str):
        env_config = parse_llm_json(raw)

    if not env_config or not isinstance(env_config, dict):
        return StepOutput(
            result={"env_saved": False},
            observations="Could not parse validation config",
        )

    # SANITIZE BEFORE PERSISTING (2026-08-03, the title-match root cause).
    # These commands are model-proposed and were persisted verbatim; a
    # config that named bare `python` on a python3-only macOS made every
    # syntax/import gate fail with "No such file or directory: 'python'" —
    # ten cycles of misdiagnosis, then an environment-assert reified into
    # the module frame. Resolve the interpreter and verify every tool at
    # WRITE time, so the gate never records a command this machine cannot
    # run: a missing python/python3 argv0 is rewritten to sys.executable;
    # any other missing tool drops that check entry loudly (the gate skips
    # what it cannot run — degraded validation beats false failure).
    notes = _sanitize_env_commands(env_config)
    for note in notes:
        logger.warning("env sanitize: %s", note)

    # Persist through the effects layer so .agent/env.json lands in the mission
    # working_directory (NOT the agent process cwd, which leaked a stray .agent/
    # into the repo and shared one env.json across all missions).
    effects = step_input.effects
    if effects is None:
        return StepOutput(
            result={"env_saved": False},
            observations="No effects available to persist env config",
        )

    # Merge with existing config if present (working-dir scoped read).
    existing = await _load_env_config(effects)
    if not isinstance(existing, dict):
        existing = {}
    existing.update(env_config)

    write = await effects.write_file(ENV_CONFIG_PATH, json.dumps(existing, indent=2))
    if not getattr(write, "success", False):
        err = getattr(write, "error", "") or "unknown"
        logger.error("Failed to write .agent/env.json: %s", err)
        return StepOutput(
            result={"env_saved": False},
            observations=f"Failed to write env config: {err}",
        )

    return StepOutput(
        result={"env_saved": True},
        observations=f"Saved validation config for: {', '.join(env_config.keys())}"
        + (f" ({len(notes)} command(s) sanitized)" if notes else ""),
        context_updates={"env_config": existing},
    )


async def action_log_validation_notes(step_input: StepInput) -> StepOutput:
    """Save non-blocking validation issues as mission notes.

    Reads validation_results from context, filters for non-passing
    non-required checks, and saves them as mission notes.
    """
    effects = step_input.effects
    results = step_input.context.get("validation_results", [])

    issues = [
        r
        for r in results
        if isinstance(r, dict)
        and not r.get("passed", True)
        and not r.get("required", False)
    ]

    if not issues or not effects:
        return StepOutput(
            result={"notes_logged": 0},
            observations="No non-blocking issues to log",
        )

    # Format issues into a note (a lint row shows its findings, one per line).
    lines = ["Validation issues (non-blocking):"]
    for issue in issues:
        shown = check_policy.detail(issue)
        if shown:
            lines.append(f"  - {issue.get('name', '?')}:")
            lines.extend(f"      {ln}" for ln in shown.splitlines())
        else:
            lines.append(f"  - {issue.get('name', '?')}: {issue.get('stderr', '')}")

    note_content = "\n".join(lines)

    # Tag the target file so _filter_notes_for_file surfaces these next time
    # the file is touched — the channel was WRITE-ONLY until 2026-08-02
    # (notes written, persisted, never selected into any prompt).
    target = str(step_input.context.get("target_file_path") or "").strip()
    try:
        await effects.push_note(
            content=note_content,
            category="lint_warning",
            tags=["lint", "non_blocking"] + ([target] if target else []),
        )
    except Exception as e:
        logger.warning("Failed to save validation notes: %s", e)

    return StepOutput(
        result={"notes_logged": len(issues)},
        observations=f"Logged {len(issues)} non-blocking validation issues as notes",
    )


# ── Dependency coverage check ────────────────────────────────────────

# Well-known dependency manifest filenames, in priority order.
# Language-agnostic: the LLM interprets contents, we just locate and read.
_DEP_MANIFEST_NAMES = [
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "Pipfile",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "Gemfile",
    "build.gradle",
    "build.gradle.kts",
    "pom.xml",
    "composer.json",
    "pubspec.yaml",
    "mix.exs",
    "Package.swift",
    "deno.json",
    "deno.jsonc",
]

# Source extensions worth scanning for imports now live in agent/languages.py
# (languages.is_source).


def _extract_import_lines(filepath: str, content: str) -> list[str]:
    """Extract import/require/use lines from source code.

    Language-agnostic grep — pulls lines that look like dependency
    declarations. The LLM handles the actual interpretation.
    Language-specific patterns (Rust 'use', Ruby 'require') are gated
    on file extension to avoid false positives from content text.
    """
    lines = []
    ext = languages.ext_of(filepath)
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        # Python: import X, from X import Y
        if stripped.startswith(("import ", "from ")) and ext in ("py", "pyx", ""):
            lines.append(stripped)
        # JS/TS: import ... from '...', require('...')
        elif ext in ("js", "ts", "jsx", "tsx", "mjs", "cjs", "") and (
            "require(" in stripped
            or (stripped.startswith("import ") and "from" in stripped)
        ):
            lines.append(stripped)
        # Rust: use X, extern crate X (only for .rs files)
        elif ext == "rs" and stripped.startswith(("use ", "extern crate ")):
            lines.append(stripped)
        # Go: import "X"
        elif ext == "go" and stripped.startswith("import "):
            lines.append(stripped)
        # Ruby: require 'X', require_relative 'X', gem 'X' (only for .rb files)
        elif ext in ("rb", "gemspec") and stripped.startswith(
            ("require ", "require_relative ", "gem ")
        ):
            lines.append(stripped)
    return lines


async def action_check_dependency_coverage(step_input: StepInput) -> StepOutput:
    """Check that imports in source files are covered by the dependency manifest.

    Language-agnostic: extracts import lines from all source files, reads
    dependency manifest file(s), and publishes both into context for an
    inference step to analyze. Does NOT do the analysis itself.

    Reads:
        context.project_manifest — {filepath: signature} from scan_project
        params.working_directory or input.working_directory

    Publishes:
        dep_check_imports     — deduplicated import lines grouped by file
        dep_check_manifest    — full text of the dependency manifest file(s)
        dep_check_skipped     — true if no manifest or no source files found
    """
    effects = step_input.effects
    project_manifest = step_input.context.get("project_manifest", {})

    if not effects or not project_manifest:
        return StepOutput(
            result={"dep_check_skipped": True},
            observations="No effects or project manifest — skipping dep check",
            context_updates={"dep_check_skipped": True},
        )

    # ── Find dependency manifest files ────────────────────────────
    manifest_files = []
    project_files = set(project_manifest.keys())

    for name in _DEP_MANIFEST_NAMES:
        # Check both root and common subdirectory patterns
        for candidate in project_files:
            basename = os.path.basename(candidate)
            if basename == name:
                manifest_files.append(candidate)

    if not manifest_files:
        return StepOutput(
            result={"dep_check_skipped": True},
            observations="No dependency manifest found — skipping dep check",
            context_updates={"dep_check_skipped": True},
        )

    # ── Read manifest file contents ───────────────────────────────
    manifest_contents: dict[str, str] = {}
    for mf in manifest_files:
        try:
            fc = await effects.read_file(mf)
            if fc.exists:
                manifest_contents[mf] = fc.content
        except Exception as e:
            logger.warning("Could not read manifest %s: %s", mf, e)

    if not manifest_contents:
        return StepOutput(
            result={"dep_check_skipped": True},
            observations="Could not read any manifest files",
            context_updates={"dep_check_skipped": True},
        )

    # ── Extract import lines from source files ────────────────────
    import_map: dict[str, list[str]] = {}
    for filepath in sorted(project_files):
        if not languages.is_source(languages.ext_of(filepath)):
            continue
        try:
            fc = await effects.read_file(filepath)
            if fc.exists and fc.content:
                imports = _extract_import_lines(filepath, fc.content)
                if imports:
                    import_map[filepath] = imports
        except Exception as e:
            logger.debug("Could not read %s for import scan: %s", filepath, e)

    if not import_map:
        return StepOutput(
            result={"dep_check_skipped": True},
            observations="No source files with imports found",
            context_updates={"dep_check_skipped": True},
        )

    # ── Format for prompt injection ───────────────────────────────
    import_lines = []
    for filepath, imports in import_map.items():
        # Test-tree files get a visible label so the coverage checker can
        # apply the dev-dependency rule (see quality_gate/check_deps):
        # a package imported ONLY by tests belongs in a dev dependency
        # group, never in the runtime `dependencies` list. Without the
        # label, an authored test's `import pytest` reads as a project
        # import and the "fix" poisons the manifest (deepseek 2026-08-22:
        # a text-adventure game shipped requiring pytest at install time).
        _parts = filepath.replace("\\", "/").split("/")
        _is_test = "tests" in _parts[:-1] or _parts[-1].startswith("test_")
        _label = " (TEST FILE — dev dependency scope)" if _is_test else ""
        import_lines.append(f"--- {filepath}{_label} ---")
        for imp in imports:
            import_lines.append(f"  {imp}")
    imports_text = "\n".join(import_lines)

    manifest_text_parts = []
    for mf, content in manifest_contents.items():
        manifest_text_parts.append(f"--- {mf} ---")
        manifest_text_parts.append(content)
    manifest_text = "\n".join(manifest_text_parts)

    # IS THE MANIFEST A DECLARATION SET AT ALL? Asked deterministically, here,
    # because the rung below asks an LLM to read the manifest TEXT and answer
    # "is pytest covered?" — and a manifest can answer yes to that while being
    # unusable. `pytest = "^7.4"` folded into [project.optional-dependencies]
    # contains the substring the LLM is looking for, parses as TOML, satisfies
    # the artifact's own `tomllib.load` syntax check, and stops `uv` dead.
    #
    # This is the write floor's blind spot by design: scaffold_parse_error
    # stands down when the file on disk is ALREADY incoherent, so that a broken
    # manifest never becomes unfixable. Standing down must not also mean
    # ceasing to notice — otherwise a repair that adds the right line without
    # removing the wrong one passes every check and the mission completes over
    # a manifest no toolchain can install.
    #
    # Costs no inference. Bounded like any gate failure: it files ONE goal by
    # signature, and the reopen/attempt ceilings end it.
    from agent.actions.file_ops_actions import _pyproject_defects

    # ALL of them, not the first. Reporting one defect at a time costs a repair
    # round each and invites a fix for one defect — live, the artifact carried a
    # non-PEP-508 extras entry AND a [tool.poetry] table simultaneously, against
    # a reopen ceiling of 3. No path prefix either: the message already names the
    # file, and adding one shipped "pyproject.toml: pyproject.toml
    # optional-dependencies…" to a model as its brief.
    manifest_defects = [
        err
        for mf, content in manifest_contents.items()
        for err in _pyproject_defects(mf, content)
    ]

    return StepOutput(
        result={"dep_check_skipped": False, "files_scanned": len(import_map)},
        observations=f"Extracted imports from {len(import_map)} files, "
        f"found {len(manifest_contents)} manifest(s)"
        + (f"; {len(manifest_defects)} incoherent" if manifest_defects else ""),
        context_updates={
            "dep_check_imports": imports_text,
            "dep_check_manifest": manifest_text,
            "dep_manifest_defects": manifest_defects,
            "dep_check_skipped": False,
        },
    )


# ── the dependency CLAIM, checked deterministically ───────────────────
#
# WHY THIS IS SEPARATE FROM check_dependency_coverage ABOVE: that one gathers
# evidence and hands it to an LLM to interpret, and it runs in quality_gate —
# i.e. AFTER the code is written, and only as a gate. This one asks the much
# narrower question the step that AUTHORS the manifest should be able to answer
# about its own output: does anything the code imports fail to appear in the
# manifest at all?
#
# The failure it exists for: a plan_setup run emitted `requires = []` alongside
# the claim "PyYAML is stdlib". Both halves were rendered as FILE CONTENT, so
# nothing could validate either — the claim was smuggled inside a config file.
# `yaml` is not in sys.stdlib_module_names, and this is a fact, not an opinion,
# so no inference call is needed to catch it.
#
# ADVISORY by design. Import-name to distribution-name is genuinely ambiguous
# (`import yaml` <- PyYAML, `import bs4` <- beautifulsoup4), so this normalizes
# both sides and accepts a substring match in either direction. That resolves
# PyYAML/yaml and python-dateutil/dateutil, and still misses bs4/beautifulsoup4.
# A miss here is a false alarm on a note, never a blocked phase.

_LOCAL_IMPORT_HINTS = ("src", "lib", "app", "tests", "test")


def _declared_names(manifest_text: str) -> set[str]:
    """Every identifier-ish token in the dependency manifest, normalized."""
    return {
        re.sub(r"[^a-z0-9]", "", tok.lower())
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9._-]{1,}", manifest_text or "")
    } - {""}


def _undeclared_imports(
    sources: dict[str, str], manifest_text: str, local_stems: set[str]
) -> list[str]:
    """Third-party module names imported by the code but absent from the manifest.

    Python only — ``sys.stdlib_module_names`` is what makes the check exact,
    and there is no equivalent for the other languages, so callers skip them
    rather than guess.
    """
    declared = _declared_names(manifest_text)
    stdlib = set(sys.stdlib_module_names)
    missing: set[str] = set()
    for path, text in sources.items():
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text or "")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                # level > 0 is an explicit relative import — always local.
                if node.level or not node.module:
                    continue
                roots = [node.module.split(".")[0]]
            else:
                continue
            for root in roots:
                norm = re.sub(r"[^a-z0-9]", "", root.lower())
                if not norm or root in stdlib or root in local_stems:
                    continue
                if root in _LOCAL_IMPORT_HINTS:
                    continue
                if any(norm in d or d in norm for d in declared):
                    continue
                missing.add(root)
    return sorted(missing)


# Import name -> distribution name where the two differ. Only the cases that
# actually recur; everything else falls back to the import name, which is right
# far more often than not. A wrong guess is corrected by the install step
# failing with the name in its message.
_IMPORT_TO_DISTRIBUTION = {
    "yaml": "PyYAML",
    "PIL": "Pillow",
    "cv2": "opencv-python",
    "sklearn": "scikit-learn",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
    "serial": "pyserial",
    "docx": "python-docx",
    "fitz": "PyMuPDF",
    "OpenSSL": "pyOpenSSL",
    "attr": "attrs",
    "jwt": "PyJWT",
}


async def _declare_dependencies(effects, paths: list, missing: list) -> list:
    """Add ``missing`` to a pyproject.toml [project] dependencies list.

    Returns the distribution names written, or [] when there is nothing this
    can safely edit — no pyproject, no [project] table, or a dependencies key
    already present (which means the manifest has an opinion and this must not
    overwrite it).
    """
    target = next((p for p in paths if os.path.basename(p) == "pyproject.toml"), None)
    if not target or effects is None:
        return []
    try:
        fc = await effects.read_file(target)
        text = getattr(fc, "content", "") or ""
    except Exception:  # noqa: BLE001
        return []
    if not text.strip() or "[project]" not in text:
        return []
    # An existing dependencies key is a STATEMENT. Appending to it needs a TOML
    # parse this action deliberately does not do, and silently rewriting a
    # populated list is how a correct manifest gets clobbered.
    for line in text.splitlines():
        if line.strip().startswith("dependencies"):
            return []
    dists = [_IMPORT_TO_DISTRIBUTION.get(m, m) for m in missing]
    body = "".join(f'    "{d}",\n' for d in dists)
    block = f"dependencies = [\n{body}]\n"
    out, inserted = [], False
    for line in text.splitlines(keepends=True):
        out.append(line)
        if not inserted and line.strip() == "[project]":
            out.append(block)
            inserted = True
    if not inserted:
        return []
    try:
        await effects.write_file(target, "".join(out))
    except Exception:  # noqa: BLE001 — a failed repair stays advisory
        return []
    logger.warning("📦 declared %s in %s", ", ".join(dists), target)
    return dists


#: The tag on the dependency claim's notes.
_DEP_CLAIM_TAG = "dependency_claim"


async def action_check_declared_dependencies(step_input: StepInput) -> StepOutput:
    """Advisory: report imports the dependency manifest does not account for.

    Reads context.project_manifest for the file list; skips cleanly when there
    is no manifest, no python sources, or nothing to say. Publishes
    ``undeclared_dependencies`` and pushes ONE note per distinct set of
    missing imports, so a re-run of project_ops with the same finding cannot
    spam the record and a new finding is still recorded.
    """
    effects = step_input.effects
    project_manifest = step_input.context.get("project_manifest") or {}
    if not effects or not project_manifest:
        return StepOutput(
            result={"dep_claim_skipped": True},
            observations="No effects or project manifest — dependency claim not checked",
            context_updates={"undeclared_dependencies": []},
        )

    paths = list(project_manifest.keys())
    manifest_text = ""
    for p in paths:
        if os.path.basename(p) in _DEP_MANIFEST_NAMES:
            try:
                fc = await effects.read_file(p)
                if getattr(fc, "exists", False):
                    manifest_text += (getattr(fc, "content", "") or "") + "\n"
            except Exception:  # noqa: BLE001 — unreadable manifest = nothing to check
                continue
    if not manifest_text.strip():
        return StepOutput(
            result={"dep_claim_skipped": True},
            observations="No dependency manifest — nothing to cross-check",
            context_updates={"undeclared_dependencies": []},
        )

    sources: dict[str, str] = {}
    for p in paths:
        if not p.endswith(".py"):
            continue
        try:
            fc = await effects.read_file(p)
            if getattr(fc, "exists", False):
                sources[p] = getattr(fc, "content", "") or ""
        except Exception:  # noqa: BLE001
            continue
    if not sources:
        return StepOutput(
            result={"dep_claim_skipped": True},
            observations="No python sources — dependency claim not checked",
            context_updates={"undeclared_dependencies": []},
        )

    local_stems = {os.path.basename(p)[:-3] for p in sources}
    local_stems |= {p.split("/")[0] for p in paths if "/" in p}
    missing = _undeclared_imports(sources, manifest_text, local_stems)
    if not missing:
        return StepOutput(
            result={"dep_claim_skipped": False, "undeclared_count": 0},
            observations=f"Dependency claim consistent across {len(sources)} file(s)",
            context_updates={"undeclared_dependencies": []},
        )

    # DECLARE IT, do not merely mention it. This was advisory because
    # import-name -> distribution-name is genuinely ambiguous, and that
    # reasoning was sound about the MAPPING and wrong about the COST. Measured
    # 2026-08-14: an arm imported `yaml` with no dependencies block, this check
    # fired correctly, the note said exactly what was wrong — and nothing read
    # it. `undeclared_dependencies` had no consumer anywhere in agent/ or
    # flows/, and the install step downstream derives its command FROM the
    # manifest, so it faithfully installed nothing. The model then diagnosed
    # the true root cause twice ("Declare PyYAML as a project dependency in
    # pyproject.toml"), was unheard, and degraded into moving the import
    # between files for nine cycles until the 2h wall.
    #
    # The ambiguity is real but its failure mode is BENIGN and LOUD: a wrong
    # distribution name fails at `uv pip install`, in the step immediately
    # after this one, with the name in the error. Silence fails quietly and
    # forever. So: write the declaration, prefer the known alias, and let the
    # installer be the judge.
    written = await _declare_dependencies(effects, paths, missing)

    summary = (
        ("dependency claim REPAIRED: declared " + ", ".join(written) + " — ")
        if written
        else "dependency claim unverified: "
    ) + (
        "the code imports "
        + ", ".join(missing)
        + " but the dependency manifest did not mention "
        + ("it" if len(missing) == 1 else "them")
        + (
            ". The declaration was added; the install step will report a wrong "
            "distribution name by failing on it."
            if written
            else ". Either add the distribution(s) or confirm the import is "
            "provided another way — 'it is in the standard library' is "
            "checkable and these are not in it."
        )
    )
    logger.warning("📦 %s", summary)
    mission = step_input.context.get("mission")
    if mission is None and effects is not None:
        try:
            mission = await effects.load_mission()
        except Exception:  # noqa: BLE001 — advisory only
            mission = None
    if mission is not None:
        from agent.persistence.models import NoteRecord

        # One note per distinct finding, known by the import names it records
        # (a typed field, never the note's words). The first finding is
        # usually REPAIRED, which writes the dependencies key; a later import
        # the manifest lacks cannot be repaired (this never edits a populated
        # list), and one note per mission left it only in the log (owner,
        # 2026-12-14: one note per distinct set of missing imports).
        already = any(n.undeclared_imports == missing for n in mission.notes)
        if not already:
            mission.notes.append(
                NoteRecord(
                    content=summary,
                    category="failure_analysis",
                    tags=[_DEP_CLAIM_TAG],
                    source_flow="project_ops",
                    undeclared_imports=missing,
                )
            )
            try:
                await effects.save_mission(mission)
            except Exception:  # noqa: BLE001
                pass
    return StepOutput(
        result={"dep_claim_skipped": False, "undeclared_count": len(missing)},
        observations=summary,
        context_updates={"undeclared_dependencies": missing},
    )


async def action_parse_dep_check_result(step_input: StepInput) -> StepOutput:
    """Parse the LLM's dependency coverage analysis.

    Reads context.inference_response (JSON from the check_deps prompt),
    determines if there are missing dependencies, and publishes structured
    results that the quality gate summarizer can act on.

    Expected LLM output format:
    {
        "missing_dependencies": ["pyyaml", "requests"],
        "details": [
            {"import": "yaml", "package": "pyyaml", "file": "loader.py"},
            ...
        ],
        "install_command": "uv add pyyaml requests"
    }
    or: {"missing_dependencies": []}
    """

    raw = step_input.context.get("inference_response", "")

    # THE DETERMINISTIC VERDICT OUTRANKS THE READ ONE. gather_dep_info already
    # decided whether each manifest is a usable declaration set; an LLM's
    # "pytest is covered" cannot overrule "this file declares nothing", and a
    # missing/unparseable LLM answer cannot suppress it either. Checked FIRST,
    # ahead of every fail-open below, because those are the paths a broken
    # manifest would otherwise slip through.
    defects = list(step_input.context.get("dep_manifest_defects") or [])
    if defects:
        # EVERY defect in the reason, numbered. The reason becomes the goal
        # description, which becomes the diagnosis brief — it is the only
        # channel to the model, so naming one defect while withholding another
        # spends a repair round per defect and re-reports the leftover as new.
        detail = (
            defects[0]
            if len(defects) == 1
            else " ".join(f"({i}) {d}" for i, d in enumerate(defects, 1))
        )
        return StepOutput(
            result={"deps_ok": False, "missing_count": len(defects)},
            observations="\n".join(
                ["Manifest is not a valid declaration set:", *defects]
            ),
            context_updates={
                "dep_coverage_result": {"missing_dependencies": [], "defects": defects},
                "dep_coverage_issues": defects,
                "gate_failure_reason": (
                    f"manifest is not a valid declaration set "
                    f"({len(defects)} defect(s)) — {detail}"
                ),
            },
        )

    # Parse JSON response
    from agent.llm_json import parse_llm_json

    result_data = None
    if isinstance(raw, str):
        result_data = parse_llm_json(raw)

    if not result_data or not isinstance(result_data, dict):
        return StepOutput(
            result={"deps_ok": True},
            observations="Could not parse dep check response — assuming OK",
            context_updates={"dep_coverage_result": {"missing_dependencies": []}},
        )

    missing = result_data.get("missing_dependencies", [])
    # Dev-scoped misses (packages imported only by test files — the gatherer
    # labels those and the prompt routes them here) still fail the gate, but
    # the filed fix names a DEV dependency group. Runtime `dependencies` is
    # an install-time contract with every consumer of the artifact; pytest
    # does not belong in it because a test imports it.
    missing_dev = result_data.get("missing_dev_dependencies", [])
    if not missing and not missing_dev:
        return StepOutput(
            result={"deps_ok": True},
            observations="All dependencies are declared in the manifest",
            context_updates={"dep_coverage_result": result_data},
        )

    # Missing deps found — format for quality gate failure
    details = result_data.get("details", [])
    install_cmd = result_data.get("install_command", "")

    issue_lines = []
    if missing:
        issue_lines.append(f"Missing dependencies: {', '.join(missing)}")
    if missing_dev:
        issue_lines.append(
            f"Missing DEV dependencies (test-only imports): "
            f"{', '.join(missing_dev)} — declare in a dev dependency group "
            f"(e.g. [dependency-groups] dev / uv add --dev), NOT in the "
            f"runtime dependencies list"
        )
    for d in details:
        issue_lines.append(
            f"  {d.get('file', '?')}: imports '{d.get('import', '?')}' "
            f"→ package '{d.get('package', '?')}'"
        )
    if install_cmd:
        issue_lines.append(f"  Fix: {install_cmd}")

    return StepOutput(
        result={
            "deps_ok": False,
            "missing_count": len(missing) + len(missing_dev),
        },
        observations="\n".join(issue_lines),
        context_updates={
            "dep_coverage_result": result_data,
            # Merge into validation_results so summarize sees it
            "dep_coverage_issues": issue_lines,
            # LOAD-BEARING (2026-08-10). This branch routes straight to
            # gate_fail, skipping the rung that builds quality_results — so
            # the harvester downstream sees NO findings and, before this,
            # completed the mission on a failed gate. Naming the reason here
            # is what lets it file a SPECIFIC goal ("declare pyyaml") instead
            # of a generic "the gate failed".
            "gate_failure_reason": (
                "undeclared dependencies — "
                + ", ".join(
                    [*missing] + [f"{m} (dev group — test-only)" for m in missing_dev]
                )
                + (" are" if len(missing) + len(missing_dev) != 1 else " is")
                + " imported but not in the manifest"
                + (f"; fix: {install_cmd}" if install_cmd else "")
            ),
        },
    )


# ── Generic LLM JSON parsing action ──────────────────────────────────


async def action_parse_inference_json(step_input: StepInput) -> StepOutput:
    """Parse JSON from the latest inference response and publish the fields
    the step names.

    Reads inference_response from context, parses it via parse_llm_json, and
    publishes each NAMED field as its own context key, so resolver conditions
    read typed values instead of matching raw text. A key the step does not
    name is dropped and noted: the reply is a model's text, and it must never
    write a key the flow routes on (an ``acceptance_ok`` in the evaluator's
    reply used to lift a failed acceptance check).

    Used by interact/parse_evaluation to extract goal_met as a boolean.

    Params:
        source_key: Context key to read raw text from (default: "inference_response")
        required_fields: Fields that must be present; a step names at least one
        optional_fields: Fields published when present (default: [])

    Publishes: the named fields found in the parsed JSON
    Result: parsed=True/False, plus each published field
    """
    from agent.llm_json import parse_llm_json

    source_key = step_input.params.get("source_key", "inference_response")
    required_fields = step_input.params.get("required_fields") or []
    optional_fields = step_input.params.get("optional_fields") or []
    if not required_fields:
        raise ValueError(
            f"{step_input.meta.flow_name}.{step_input.meta.step_id}: "
            "parse_inference_json publishes the fields its step names, and "
            "this step names no required_fields"
        )

    raw = step_input.context.get(source_key, "")
    if not raw:
        return StepOutput(
            result={"parsed": False},
            observations=f"No content in {source_key}",
        )

    data = parse_llm_json(raw)
    if not isinstance(data, dict):
        return StepOutput(
            result={"parsed": False},
            observations=f"Could not parse JSON from {source_key}",
        )

    missing = [f for f in required_fields if f not in data]
    if missing:
        return StepOutput(
            result={"parsed": False, "missing_fields": missing},
            observations=f"Parsed JSON missing required fields: {missing}",
        )

    fields = {f: data[f] for f in (*required_fields, *optional_fields) if f in data}
    dropped = sorted(set(data) - set(fields))
    if dropped:
        logger.warning(
            "%s.%s: the reply carried fields the step does not name, dropped: %s",
            step_input.meta.flow_name,
            step_input.meta.step_id,
            dropped,
        )
    return StepOutput(
        result={"parsed": True, **fields},
        observations=f"Parsed {len(fields)} fields from {source_key}"
        + (f"; dropped unnamed: {dropped}" if dropped else ""),
        context_updates=fields,
    )


# ── Deterministic evaluation ─────────────────────────────────────────

# Error patterns that indicate failure even when exit code is 0 — consolidated
# into the shared liveness predicate (oracle_actions) so this deterministic eval
# and the oracle rungs scan for the SAME error-strings (was a duplicated list).
from agent.actions.oracle_actions import liveness_scan  # noqa: E402


async def action_evaluate_deterministic_result(step_input: StepInput) -> StepOutput:
    """Evaluate a deterministic run_commands result without inference.

    Checks exit code (via all_passed) and scans terminal_output for
    error patterns. Publishes goal_met, summary, and headline — same
    keys as the inference-based parse_evaluation step, so downstream
    routing and report compilation work identically.

    Context required: terminal_output, all_passed
    Inputs (optional): goal_id — used to read the goal's should-raise contract.
    Publishes: goal_met, summary, headline
    """
    terminal_output = step_input.context.get("terminal_output", "")
    all_passed = step_input.context.get("all_passed", False)

    # Scan for error patterns in output
    found_errors = liveness_scan(terminal_output)
    # Pytest error idioms — NOT Python tracebacks, so the shared pattern list
    # misses them: a fixture/setup error run ("fixture 'mocker' not found",
    # the ==== ERRORS ==== bar, collection errors) was graded goal_met when
    # the exit-code capture also missed it (the b5d fsspec false success —
    # the mission completed confidently while the grader still failed).
    # The command is the goal's own and its status here is the terminal's
    # (a settled PTY reports 0), so pytest's report lines are read instead.
    for pat, label in (
        ("= ERRORS =", "pytest ERRORS"),
        ("' not found\n", "pytest missing fixture"),
        ("ERROR at setup", "pytest setup error"),
    ):
        if pat in terminal_output and label not in found_errors:
            found_errors.append(label)
    if pytest_output.collection_evidence(terminal_output):
        found_errors.append("pytest collection error")
    if "fixture '" in terminal_output and "not found" in terminal_output:
        if "pytest missing fixture" not in found_errors:
            found_errors.append("pytest missing fixture")

    # Should-raise contract (opt-in — GoalRecord.expected_error, set by the
    # diagnose CONCLUDE). When a fix's success criterion is that some input the
    # code used to accept must now be REJECTED by raising, the named exception
    # is the PASS signal, not a regression. Without this, a deliberately-
    # propagated exception trips the blanket _FAILURE_PATTERNS fail — the flask
    # should-raise false-fail. Scoped to THIS goal via goal_id: a normal goal
    # (empty expected_error) is completely unaffected.
    expected_error = ""
    goal_id = str((step_input.inputs or {}).get("goal_id", "") or "")
    effects = step_input.effects
    if goal_id and effects is not None:
        try:
            mission = await effects.load_mission()
            goal = next(
                (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id),
                None,
            )
            if goal is not None:
                expected_error = str(getattr(goal, "expected_error", "") or "").strip()
        except Exception:
            expected_error = ""

    # Match the exception WITH its colon (e.g. "ValueError:") — this is exactly
    # the message-bearing form _FAILURE_PATTERNS blanket-fails on, i.e. an
    # exception that actually fired and propagated. It deliberately does NOT
    # match pytest's "DID NOT RAISE <class 'ValueError'>" (no colon), so a
    # should-raise test that failed because nothing raised is still correctly
    # graded a failure.
    _exc = expected_error.rstrip(":")
    raised = bool(_exc) and f"{_exc}:" in terminal_output
    if raised:
        # The required exception fired — drop it (and the traceback a propagated
        # exception prints) from the failure signals so the contract isn't read
        # as a bug. Other, unrelated errors stay and still fail the goal.
        found_errors = [
            e
            for e in found_errors
            if e != _exc and e != "Traceback (most recent call last)"
        ]

    # Determine goal_met
    if raised and not found_errors:
        # Should-raise contract met: the required exception was raised and
        # nothing ELSE went wrong. A deliberately-propagated exception yields a
        # non-zero exit + traceback tokens — both expected here — so this
        # supersedes the exit-code / error-scan checks below.
        goal_met = True
        summary = f"Should-raise contract met: {expected_error} raised as required."
    elif not all_passed:
        goal_met = False
        summary = "Command exited with non-zero status."
        if found_errors:
            summary += f" Errors detected: {', '.join(found_errors)}"
        elif terminal_output:
            # Show tail of output for context
            tail = terminal_output.strip().splitlines()[-3:]
            summary += " Output tail: " + " | ".join(tail)
    elif found_errors:
        goal_met = False
        summary = (
            f"Command exited 0 but output contains errors: "
            f"{', '.join(found_errors)}"
        )
    elif not terminal_output.strip():
        # Exit 0 but no output at all — could be fine (silent success)
        # or could mean the command didn't actually run. Accept it.
        goal_met = True
        summary = "Command completed with exit code 0 (no output)."
    else:
        goal_met = True
        summary = "Command completed successfully with exit code 0."

    # Derive a compact headline — parse_evaluation's inference path
    # produces one via the eval JSON, but the deterministic path never
    # had this (b75 regression: 40 reports with empty headlines blocking
    # the before/after regression diffing across retry cycles).
    #
    # For failures, extract the first error-looking line from the
    # terminal tail — that's the signal most useful for regression
    # detection. For successes, use a fixed short string.
    if goal_met:
        headline = "Command ran to success exit 0"
    else:
        headline = _derive_failure_headline(terminal_output, found_errors)

    return StepOutput(
        result={"goal_met": goal_met},
        observations=summary,
        context_updates={
            "goal_met": goal_met,
            "summary": summary,
            "headline": headline,
        },
    )


def _derive_failure_headline(terminal_output: str, found_errors: list[str]) -> str:
    """Extract a ~10-15 word headline from failure evidence.

    Prefers the last exception line if present (e.g.
    ``TypeError: non-default argument follows default argument``),
    falling back to the first detected error pattern + tail line,
    then to a generic string. The goal is a stable signal that
    changes when the underlying failure changes — the regression-
    detection machinery compares consecutive reports' headlines.
    """
    lines = [ln.strip() for ln in terminal_output.splitlines() if ln.strip()]
    # Look for a Python exception line: something like
    # "ModuleNotFoundError: No module named 'foo'"
    for ln in reversed(lines[-15:]):
        # Heuristic: CamelCase word starting a line followed by ":"
        # covers Python's stdlib + most common exceptions.
        if ":" in ln and ln[0:1].isupper():
            head, _, tail = ln.partition(":")
            if head.isalpha() and len(head) <= 40 and len(ln) <= 140:
                return ln[:140]
    # Fallback 1: use found_errors + last output line
    if found_errors and lines:
        return (f"{found_errors[0]} — {lines[-1][:90]}")[:140]
    # Fallback 2: just the tail
    if lines:
        return lines[-1][:140]
    return "Command failed with no diagnostic output"


# ══════════════════════════════════════════════════════════════════════
# Per-goal grounded acceptance checks (ops definition-of-done port)
# ══════════════════════════════════════════════════════════════════════
# A functional goal's "definition of done" was the goal description alone,
# judged by the interact evaluator's goal_met. These three actions add the
# ops-side machinery per GOAL: derive shell acceptance checks ONCE, grounded
# in the explored session (interact's derive_acceptance step), store them
# tighten-only on the goal, run them each verification pass, and fold the
# result into the evaluator's verdict as a deterministic TIGHTENER — the
# checks can veto a credulous goal_met, never certify a goal on their own,
# and zero checks means the evaluator judges alone (no vacuous verification).


async def action_gate_goal_acceptance(step_input: StepInput) -> StepOutput:
    """LOAD the goal's stored acceptance checks (no pre-pass derivation).

    Runs before the evaluator on every verification pass: publishes the
    stored checks so run_acceptance_checks enforces them as a regression
    guard, and reports whether the goal still needs its check DERIVED
    (functional/quality AND not yet grounded). Derivation itself happens
    only on the SUCCESS branch, after a genuine pass (see arm_acceptance /
    store_goal_acceptance) — this action never triggers it.

    Inputs: goal_id.  Context: workspace_snapshot (optional: the cold floor
    of the authored-test run at the attempt ceiling).
    Result: has_checks, needs_derive.
    Publishes: mission, goal_acceptance_checks, acceptance_needs_derive.
    """
    effects = step_input.effects
    goal_id = str(step_input.inputs.get("goal_id", "") or "")
    try:
        mission = await effects.load_mission() if effects else None
    except Exception:
        mission = None
    goal = next(
        (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
    )
    if goal is None or getattr(goal, "type", "") not in ("functional", "quality"):
        return StepOutput(
            result={"has_checks": False, "needs_derive": False},
            observations="goal-acceptance: no eligible goal — evaluator judges alone",
            context_updates={
                "goal_acceptance_checks": [],
                "acceptance_needs_derive": False,
            },
        )
    checks = list(getattr(goal, "acceptance_checks", None) or [])
    # ── ATTEMPT CEILING on an authored test ──────────────────────────
    # The quarantine in action_reconcile_acceptance only fires when the
    # evaluator returns goal_met=true WHILE the check fails. A test that is
    # unsatisfiable AND sits on a goal whose behaviour also fails never
    # reaches that step at all: goal_met=false ends the round, the conflict
    # counter never moves, and the goal loops until the wall.
    #
    # Observed live (gpt-oss-medium, 2026-08-09): a well-scoped victory-screen
    # test whose scenario could not win the fight (it never equipped the boss
    # weakness) sat at 8 failed attempts and 3 escalations with conflicts
    # stuck at 2, while four other goals waited at zero. That is the
    # 51-retest immortalization returning through the door the quarantine
    # does not cover.
    #
    # So bound it on EFFORT as well as contradiction: past the ceiling the
    # authored check goes advisory and the dispute is raised, exactly as the
    # quarantine would have. Nothing is deleted; the test stays readable.
    if getattr(goal, "authored_test", None) and checks:
        # FIX attempts: a rejected diagnosis (§20.2) is booked on the goal so
        # it reaches the stuck-goal escalation, but it edited nothing and is
        # no evidence about the test. Nor is a round that crashed.
        from agent.flow_facts import flow_role

        attempts = sum(
            1
            for a in (getattr(goal, "failed_attempts", None) or [])
            if flow_role(a.flow) != "diagnose" and not a.crashed
        )
        armed = [
            c
            for c in checks
            if c.get("source") == "authored" and c.get("required", True)
        ]
        # RUN IT BEFORE CALLING IT RED (FIX_LIST tier_20260924 §15.1/§15.2).
        # The ceiling used to demote on the attempt COUNT alone and write
        # "has stayed RED" into the warning without running anything. Live
        # 2026-09-29 the test was GREEN, and the warning's diagnosis spent 59
        # minutes confirming that. A green test at the ceiling is not the
        # blocker — leave it armed; the evidence states what the run showed.
        observed = (
            await _run_authored_checks(
                effects,
                mission,
                armed,
                snapshot=step_input.context.get("workspace_snapshot"),
            )
            if armed and attempts >= _AUTHORED_ATTEMPT_CEILING
            else None
        )
        if observed is not None and observed["passed"]:
            logger.info(
                "goal-acceptance: authored test GREEN at the attempt ceiling "
                "(%d fix attempts, '%s') — not demoted; the goal is blocked "
                "elsewhere",
                attempts,
                goal.description[:50],
            )
        elif observed is not None:
            from agent.actions.authored_test_actions import authored_test_exhibit
            from agent.persistence.models import WarningRecord

            exhibit = await authored_test_exhibit(effects, goal)
            for c in armed:
                c["required"] = False
            mission.pending_warnings.append(
                WarningRecord(
                    kind="authored_test_unsatisfied",
                    subject=str(
                        getattr(goal, "authored_test", {}).get("path") or goal.id
                    )[:120],
                    evidence=(
                        f"The authored regression test for "
                        f"'{goal.description[:70]}' was run at the attempt "
                        f"ceiling ({attempts} fix attempts) and did not pass:\n"
                        f"{observed['report']}\n"
                        f"The behaviour never passed either, so the "
                        f"contradiction quarantine could not fire. Either the "
                        f"fix is genuinely out of reach, or the test cannot "
                        f"reach the state it asserts (e.g. it drives a "
                        f"scenario that cannot succeed)."
                        + (f"\n\n{exhibit}" if exhibit else "")
                    ),
                    prescribed_fix=(
                        "Read the test and decide which: repair the code, or "
                        "correct the test's scenario. It has been demoted to "
                        "advisory so the goal is no longer blocked by it."
                    ),
                    source_flow="gate_goal_acceptance",
                )
            )
            logger.warning(
                "goal-acceptance: authored test DEMOTED after %d fix attempts "
                "without passing ('%s') — goal was blocked, not contradicted",
                attempts,
                goal.description[:50],
            )
            if effects:
                try:
                    await effects.save_mission(mission)
                except Exception:  # noqa: BLE001 - never break the rung
                    logger.debug("goal-acceptance: save failed", exc_info=True)
            checks = list(goal.acceptance_checks or [])
    needs = acceptance_needs_derive(goal)
    return StepOutput(
        result={"has_checks": bool(checks), "needs_derive": needs},
        observations=(
            f"goal-acceptance: {len(checks)} stored check(s)"
            + (" — will derive after a pass" if needs else "")
        ),
        context_updates={
            "mission": mission,
            "goal_acceptance_checks": checks,
            "acceptance_needs_derive": needs,
        },
    )


def acceptance_needs_derive(goal: Any) -> bool:
    """Whether a goal's regression checks are derived after its next pass:
    not yet grounded, no authored test, and derivation attempts left. Read by
    interact's gate (action_gate_goal_acceptance) and, per goal, by the
    survey's batch store (survey_actions.action_store_survey_acceptance)."""
    # An AUTHORED test outranks derivation (v13): it was probed red against the
    # broken code, so deriving a replay check on top of it would only re-add the
    # brittle layer it replaced. Gated on authored_test rather than on
    # acceptance_grounded because reconcile RESETS grounded on any disarm — an
    # unrelated derived check wearing out would otherwise re-arm derivation on a
    # goal that already has a real test.
    return (
        not bool(getattr(goal, "acceptance_grounded", False))
        and not bool(getattr(goal, "authored_test", None))
        and int(getattr(goal, "acceptance_derive_attempts", 0) or 0)
        < _ACCEPTANCE_DERIVE_MAX
    )


async def action_store_goal_acceptance(step_input: StepInput) -> StepOutput:
    """VALIDATE the derived acceptance checks against the just-passed state,
    then merge the survivors onto the goal (ground_goal_acceptance).

    Context: mission, inference_response, workspace_snapshot (optional: the
    pre-session listing, so the probe's cold floor also sets aside what this
    session wrote).  Inputs: goal_id.
    Publishes: mission, goal_acceptance_checks.
    """
    from agent.actions.operations_actions import _parse_completion_criteria

    effects = step_input.effects
    mission = step_input.context.get("mission")
    goal_id = str(step_input.inputs.get("goal_id", "") or "")
    goal = next(
        (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
    )
    if goal is None:
        return StepOutput(
            result={"criteria_count": 0},
            observations="goal-acceptance: no goal",
            context_updates={"goal_acceptance_checks": []},
        )
    candidates = _parse_completion_criteria(
        str(step_input.context.get("inference_response", ""))
    )
    grounding = await ground_goal_acceptance(
        effects,
        goal,
        candidates,
        snapshot=step_input.context.get("workspace_snapshot"),
    )
    obs = grounding.observation
    if effects:
        await effects.save_mission(mission)
    merged = goal.acceptance_checks
    return StepOutput(
        result={"criteria_count": len(merged)},
        observations=obs,
        context_updates={"mission": mission, "goal_acceptance_checks": merged},
    )


async def action_run_goal_acceptance(step_input: StepInput) -> StepOutput:
    """Run a goal's ACCEPTANCE checks: run_validation_checks' parsing, order,
    short-circuit and verdict, every check on the cold floor
    (agent/actions/cold_floor.py; operator 2026-12-19: every run of an
    acceptance check happens there). interact's screen after each session
    (run_acceptance_checks) and the probe at a check's creation
    (ground_goal_acceptance) both run through here.

    Context: validation_strategy, workspace_snapshot (optional: the
    pre-session listing, so the state-like files this session wrote are set
    aside too).  Params: max_checks.  Publishes: validation_results.
    """
    from agent.actions.refinement_actions import action_run_validation_checks

    return await action_run_validation_checks(
        step_input,
        cold=True,
        snapshot=step_input.context.get("workspace_snapshot"),
    )


@dataclass(frozen=True)
class Grounding:
    """What ground_goal_acceptance did with one goal's candidates: the
    observation for the step, and each candidate it dropped with what the
    check printed and returned (the survey's repair derivation shows those
    to the model; interact derives again after the goal's next pass)."""

    observation: str
    dropped: tuple[dict, ...] = ()


async def ground_goal_acceptance(
    effects: Any, goal: Any, candidates: list, *, snapshot: list[str] | None
) -> Grounding:
    """Validate a goal's derived checks against the just-passed state and
    merge the survivors onto it (TIGHTEN-ONLY union by command); returns the
    observation and the dropped candidates (Grounding). The one body behind interact's single store
    (action_store_goal_acceptance) and the survey's per-goal batch store
    (survey_actions.action_store_survey_acceptance). The caller saves.

    Runs only after a genuine pass (interact: goal_met AND acceptance_ok; the
    survey: a confirmation its quote proved), so a correct check MUST exit 0
    against the current working dir right now. Each candidate is probed via
    the SAME runner the regression pass uses (format_completion_criteria +
    run_goal_acceptance, so identical /bin/sh -c wrapping), on the same
    cold floor every later run of it gets (agent/actions/cold_floor.py;
    ``snapshot`` is the session's pre-session listing, so what the session
    wrote is set aside too); any that does
    not pass NOW — a SyntaxError command, a missing binary, a mis-grounded
    grep — is dropped and logged. This is why no error-vs-fail classification
    is needed: a broken/mis-grounded check simply fails the known-good state
    and never gets armed. Grounding is claimed ONLY when at least one check
    armed: an empty result counts an attempt instead, and derivation re-arms
    after the next pass up to _ACCEPTANCE_DERIVE_MAX (grounding on empty
    dressed verdict-only goals as verified — every goal the next consumer
    entry re-reported on the qwen3.8 campaign was grounded-empty, and none of
    the check-carrying ones were).
    """
    from agent.formatters import format_completion_criteria

    # Validate-on-create: probe each candidate against the known-good state.
    survivors = list(candidates)
    dropped = 0
    failed: list[dict] = []
    if candidates and effects:
        probe_strategy = format_completion_criteria(
            {"source": [{**c, "required": False} for c in candidates]}, {}
        )
        context: dict = {"validation_strategy": probe_strategy}
        if snapshot is not None:
            context["workspace_snapshot"] = snapshot
        probe = await action_run_goal_acceptance(
            StepInput(
                effects=effects,
                context=context,
                params={"max_checks": max(len(candidates), 1)},
            )
        )
        results = probe.context_updates.get("validation_results") or []
        survivors = []
        for i, cand in enumerate(candidates):
            row = results[i] if i < len(results) else None
            if row is not None and row.get("passed"):
                survivors.append(cand)
            else:
                dropped += 1
                failed.append(
                    {
                        "command": str(cand.get("command", "")),
                        "return_code": (row or {}).get("return_code"),
                        "stdout": str((row or {}).get("stdout") or ""),
                        "stderr": str((row or {}).get("stderr") or ""),
                    }
                )
                logger.warning(
                    "goal-acceptance: dropped non-passing check (rc=%s): %s | %s",
                    (row or {}).get("return_code"),
                    str(cand.get("command", ""))[:120],
                    str((row or {}).get("stderr", ""))[:200],
                )

    merged = list(getattr(goal, "acceptance_checks", None) or [])
    seen = {c.get("command") for c in merged}
    added = 0
    for c in survivors:
        if c["command"] not in seen:
            merged.append(c)
            seen.add(c["command"])
            added += 1
    goal.acceptance_checks = merged
    if merged:
        goal.acceptance_grounded = True
        obs = (
            f"goal-acceptance: {len(merged)} check(s) "
            f"(+{added} grounded, {dropped} dropped as non-passing)"
        )
    else:
        # NOT grounded. Claiming grounding on zero checks dressed verdict-only
        # goals as verified — the durable vacuous-verification rule applied to
        # grounding. Count the attempt instead; the gate re-arms derivation
        # after the NEXT pass until _ACCEPTANCE_DERIVE_MAX, then the evaluator
        # judges alone exactly as before — but the record shows it.
        goal.acceptance_derive_attempts = (
            int(getattr(goal, "acceptance_derive_attempts", 0) or 0) + 1
        )
        obs = (
            f"goal-acceptance: derivation produced NO armed checks "
            f"({dropped} dropped) — not grounding; attempt "
            f"{goal.acceptance_derive_attempts}/{_ACCEPTANCE_DERIVE_MAX}, "
            f"evaluator judges alone this pass"
        )
        logger.warning(obs)
    return Grounding(observation=obs, dropped=tuple(failed))


_ACCEPTANCE_DISARM_K = 2  # behavior-refutes-check disarm threshold (cf _SHAPE_REFUTE_K)
# Empty-derivation ceiling: a model that produced zero armed checks twice —
# from two DIFFERENT passing sessions — will not on the third try, and each
# try is an expensive inference (measured up to 27k output tokens). Past the
# cap the evaluator judges alone, as before, but the goal record says so.
_ACCEPTANCE_DERIVE_MAX = 2
# An AUTHORED test is never disarmed — at this many contradictions it is
# demoted to advisory and the dispute is raised as a warning. Higher than the
# disarm threshold because a check with a verified negative control deserves
# more benefit of the doubt than one derived from a transcript.
_AUTHORED_QUARANTINE_K = 3
# Failed fix attempts after which an authored test that has NEVER passed goes
# advisory regardless of what the evaluator said. The contradiction quarantine
# above needs goal_met=true to fire; this covers the case where the behaviour
# fails too, which is the only way an authored test can immortalize a goal.
# Four gives the fixer a fair run (the stuck-goal escalation has fired twice
# by then) without letting one goal eat a run's remaining wall.
_AUTHORED_ATTEMPT_CEILING = 4


async def _run_authored_checks(
    effects, mission, checks: list[dict], *, snapshot: list[str] | None
) -> dict:
    """Run each authored check once, as acceptance would — on the cold floor
    (agent/actions/cold_floor.py; ``snapshot`` as cold_floor takes it) — and
    report it.

    Returns ``{"passed": bool, "report": str, "unrun": int, "outcomes":
    [pytest_output.Outcome, ...]}`` (one outcome per check, in order: an
    authored check is a plain pytest command, see authored_test_actions.
    _safe_command). ``passed`` is True only when every check ran and exited 0.
    A check that could not be run at all is NOT a pass — the ceiling exists so
    an unrunnable or red test cannot block a goal forever — but it is counted
    in ``unrun`` (outcome DID_NOT_RUN) and the report says it could not run
    rather than calling it red. The output is kept whole: the warning it feeds
    is read by a diagnosis.
    """
    from agent.actions.cold_floor import ColdFloorError, cold_floor

    passed = True
    unrun = 0
    lines: list[str] = []
    outcomes: list[pytest_output.Outcome] = []

    def _unrun(command: str, why: str) -> None:
        nonlocal passed, unrun
        passed = False
        unrun += 1
        outcomes.append(pytest_output.Outcome.DID_NOT_RUN)
        lines.append(f"$ {command or '(no command)'}\n(could not be run{why})")

    if effects is None:
        for c in checks:
            _unrun(str(c.get("command", "") or ""), "")
    else:
        async with cold_floor(effects, mission, snapshot) as floor:
            for c in checks:
                command = str(c.get("command", "") or "")
                if not command:
                    _unrun(command, "")
                    continue
                try:
                    res = await floor.run(
                        ["/bin/sh", "-c", command],
                        timeout=int(c.get("timeout", 30) or 30),
                    )
                except ColdFloorError:
                    raise  # the floor's own failure is the framework's: loud
                except Exception as e:  # noqa: BLE001 - report, never break the gate
                    _unrun(command, f": {e}")
                    continue
                rc = getattr(res, "return_code", 1)
                out = command_output(res).strip()
                if rc != 0:
                    passed = False
                outcomes.append(pytest_output.outcome_of(res))
                lines.append(f"$ {command}\nexit {rc}\n{out}".rstrip())
    return {
        "passed": passed,
        "report": "\n\n".join(lines),
        "unrun": unrun,
        "outcomes": outcomes,
    }


async def _quarantine_authored_file(effects, path: str, who: str) -> None:
    """RELOCATE a retired authored test to .agent/quarantine/ (best-effort).
    Left in tests/ it is harness residue wearing project clothes: it keeps
    `pytest tests/` red in the deliverable, and scanners treat its imports as
    project imports (a 2026-08-22 quality gate added pytest to a game's
    runtime dependencies that way). .agent/ is excluded from staging, scans
    and judging."""
    if not path:
        return
    try:
        await effects.makedirs(QUARANTINE_DIR, exist_ok=True)
        mv = await effects.run_command(
            ["mv", path, f"{QUARANTINE_DIR}/{path.rsplit('/', 1)[-1]}"]
        )
        if getattr(mv, "return_code", 1) != 0:
            logger.warning(
                "%s: could not relocate quarantined test %s (left in place): %s",
                who,
                path,
                str(getattr(mv, "stderr", ""))[:200],
            )
    except Exception as e:  # noqa: BLE001 — relocation is best-effort
        logger.warning("%s: quarantine relocation failed for %s: %s", who, path, e)


# What identifies WHICH assertion a pytest red stopped at: the failure site
# (`file.py:LINE: Error`) and the first `E` line beneath it.
_E_LINE_RE = re.compile(r"(?m)^E\s+(.*)$")


def _failure_signature(output: str) -> tuple[str, str, str]:
    """(first failing node, first failure site, first E line) of a pytest
    run — empty strings for whatever the output lacks."""
    nodes = pytest_output.failed_nodes(output)
    sites = pytest_output.failure_sites(output)
    e_line = _E_LINE_RE.search(output or "")
    return (
        nodes[0] if nodes else "",
        f"{sites[0][0]}:{sites[0][1]}: {sites[0][2]}" if sites else "",
        e_line.group(1).strip() if e_line else "",
    )


def _same_failure(red_before: str, red_after: str) -> bool:
    """True when two reds stopped at the same node, site and message — the
    test never reached what changed between them (FIX_LIST tier_20260924
    §1.1: commit 6131's test was red at line 56 before and after the fix)."""
    a, b = _failure_signature(red_before), _failure_signature(red_after)
    return bool(a[0]) and a == b


def _harness_red(output: str) -> bool:
    """True when a red never reached an assertion — a broken test harness.

    The quarantine's whole premise is that a FAILING ASSERTION disagreeing with
    a green behavioural evaluator is evidence the assertion is wrong. A test
    that died in setup asserts nothing, so it is evidence of nothing, and
    letting it advance the conflict counter is how a harness bug retires a
    correct test. Shares its exception set with the arming probe, which now
    refuses to arm these in the first place — this is the backstop for tests
    armed before that gate existed, and for a harness that only breaks later
    (a data file moved, a dependency dropped).
    """
    from agent.actions.authored_test_actions import _environment_red

    return bool(_environment_red(output or ""))


async def action_apply_acceptance_verdict(step_input: StepInput) -> StepOutput:
    """Fold the acceptance-check run into a deterministic verdict for the
    evaluator. acceptance_ok means "no deterministic objection" — with zero
    checks run it is vacuously True and acceptance_summary stays EMPTY (the
    vacuous-verification rule: never render 0 checks as evidence of passing);
    a required failure makes it False, which vetoes the evaluator's goal_met
    in parse_evaluation's resolver.

    Context: validation_results (optional).
    Publishes: acceptance_ok, acceptance_summary.
    """
    from agent.formatters import format_validation_results

    results = list(step_input.context.get("validation_results") or [])
    if not results:
        return StepOutput(
            result={"acceptance_ok": True, "checks_run": 0},
            observations="goal-acceptance: no checks ran — evaluator judges alone",
            context_updates={"acceptance_ok": True, "acceptance_summary": ""},
        )
    ok = all(r.get("passed") for r in results if r.get("required", True))
    summary = format_validation_results({"source": results}, {})
    return StepOutput(
        result={"acceptance_ok": ok, "checks_run": len(results)},
        observations=(
            f"goal-acceptance: {'PASS' if ok else 'FAIL'} ({len(results)} check(s))"
        ),
        context_updates={"acceptance_ok": ok, "acceptance_summary": summary},
    )


async def action_reconcile_acceptance(step_input: StepInput) -> StepOutput:
    """Reached only when the evaluator returned goal_met=true but a required
    acceptance check FAILED (parse_evaluation's middle rule). The behavior
    passed while the stored check objects — the check is REFUTED BY BEHAVIOR (a
    brittle exact-grep an intentional edit broke, or a stateful check run in a
    new context), NOT a real regression (a real regression keeps goal_met=false
    and never routes here). Increment each failing check's per-goal conflict
    counter; disarm (remove from acceptance_checks) any that reach
    _ACCEPTANCE_DISARM_K; recompute the verdict over the survivors. now_ok=True
    (the goal completes) iff every failing check was disarmed this pass — else
    the counter advanced and disarm follows on a later pass. Mirrors the
    shape_refutes suppression and is the SOLE self-healing path for a grounded
    check (which never re-derives), so a false positive cannot immortalize a
    goal.

    Context: mission, validation_results.  Inputs: goal_id.
    Publishes: mission, now_ok, acceptance_ok.
    """
    from agent.persistence.models import NoteRecord

    effects = step_input.effects
    mission = step_input.context.get("mission")
    goal_id = str(step_input.inputs.get("goal_id", "") or "")
    results = list(step_input.context.get("validation_results") or [])
    goal = next(
        (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
    )
    if goal is None or not results:
        return StepOutput(
            result={"now_ok": False},
            observations="reconcile: no goal/results — keeping the veto",
            context_updates={"now_ok": False, "acceptance_ok": False},
        )

    def _key(row: dict) -> str:
        # run_acceptance_checks renders commands as ["/bin/sh","-c",cmd] via
        # format_completion_criteria, so the row's command is that list; the
        # stored acceptance_checks[].command is the raw cmd (the last element).
        raw = row.get("command")
        return raw[-1] if isinstance(raw, (list, tuple)) and raw else str(raw)

    failed = [r for r in results if r.get("required", True) and not r.get("passed")]
    # AUTHORED tests are exempt from disarm (v13). Disarm exists to wear out
    # mis-grounded REPLAY checks — checks derived from a transcript, never
    # verified against anything. An authored test was probed RED against the
    # broken code and green after the fix, so it has a negative control the
    # evaluator does not; deleting it because two LLM verdicts disagreed would
    # silently destroy the only ground truth on the goal. Quarantine instead
    # (below): demote to advisory and route the contradiction to a human/fixer.
    by_command = {str(c.get("command", "")): c for c in (goal.acceptance_checks or [])}

    def _is_authored(key: str) -> bool:
        return by_command.get(key, {}).get("source") == "authored"

    disarmed: set[str] = set()
    quarantined: set[str] = set()
    advisory: set[str] = set()  # authored + already quarantined = no veto left
    harness: set[str] = set()  # red on its own setup — not a contradiction at all
    # What each failing check printed this round, for the warning's reader.
    printed: dict[str, str] = {}
    for row in failed:
        k = _key(row)
        printed[k] = f"{row.get('stdout', '') or ''}\n{row.get('stderr', '') or ''}"
        # A CONTRADICTION IS AN ASSERTION THAT DISAGREES WITH THE EVALUATOR.
        # A test that never reached its assertion contradicts nothing — it is
        # red on its own harness, and counting that as evidence against the
        # test is how three CORRECT tests got disarmed on 2026-08-10. All three
        # `os.chdir`-ed into a temp dir to isolate their writes, so the
        # product's relative `open("world.yaml")` raised FileNotFoundError in
        # setup; the behaviour they asserted was present and passing the whole
        # time (verified after the run — the save DID contain every key they
        # checked). The conflict counter must not advance on those rounds, or
        # a harness bug wears down a test that was right.
        if _is_authored(k) and _harness_red(
            f"{row.get('stdout', '')}\n{row.get('stderr', '')}"
        ):
            harness.add(k)
            continue
        goal.acceptance_conflicts[k] = goal.acceptance_conflicts.get(k, 0) + 1
        if _is_authored(k):
            if by_command.get(k, {}).get("required", True) is False:
                # Already quarantined on an earlier round. It is advisory now:
                # no second warning, and it must not re-acquire the veto.
                advisory.add(k)
            elif goal.acceptance_conflicts[k] >= _AUTHORED_QUARANTINE_K:
                quarantined.add(k)
            continue
        if goal.acceptance_conflicts[k] >= _ACCEPTANCE_DISARM_K:
            disarmed.add(k)

    if harness or quarantined:
        # Read the test BEFORE it is moved: the diagnosis this warning opens
        # cannot trace into .agent/, and without the source it guessed (§1.4).
        from agent.actions.authored_test_actions import authored_test_exhibit

        exhibits = {
            k: await authored_test_exhibit(effects, goal, printed.get(k, ""))
            for k in (harness | quarantined)
        }

    if harness:
        from agent.persistence.models import WarningRecord

        for k in harness:
            mission.pending_warnings.append(
                WarningRecord(
                    kind="authored_test_harness_broken",
                    subject=str(
                        (getattr(goal, "authored_test", None) or {}).get("path") or k
                    )[:120],
                    evidence=(
                        f"The authored regression test for "
                        f"'{goal.description[:70]}' is red on its own SETUP — "
                        f"it never reaches the assertion, so it neither "
                        f"confirms nor contradicts the behaviour. Most often "
                        f"the test changes the working directory and the "
                        f"program then cannot find its own data files. "
                        f"Command: {k[:200]}."
                        + (f"\n\n{exhibits[k]}" if exhibits.get(k) else "")
                    ),
                    prescribed_fix=(
                        "Repair the TEST, not the code: the behaviour it "
                        "asserts has not been measured yet. It keeps its veto "
                        "and its conflict count is unchanged — a harness bug "
                        "is not evidence against the assertion."
                    ),
                    source_flow="reconcile_acceptance",
                )
            )
            logger.warning(
                "reconcile: authored test on '%s' is red on its HARNESS, not "
                "its assertion — conflict NOT counted",
                goal.description[:50],
            )

    if quarantined:
        from agent.persistence.models import WarningRecord

        for k in quarantined:
            check = by_command.get(k, {})
            check["required"] = False
            mission.pending_warnings.append(
                WarningRecord(
                    kind="authored_test_contradicted",
                    # The acceptance-check dict has no `path` — only the
                    # authored_test record does, so this read always fell back
                    # to the raw pytest command and every quarantine warning
                    # was subject-lined with 90 characters of invocation where
                    # a filename belongs.
                    subject=str(
                        (getattr(goal, "authored_test", None) or {}).get("path") or k
                    )[:120],
                    evidence=(
                        f"The authored regression test for "
                        f"'{goal.description[:70]}' has now failed while the "
                        f"behavioural evaluator returned goal_met=true "
                        f"{_AUTHORED_QUARANTINE_K} times. Command: {k[:200]}. "
                        f"Either the test asserts something the code no longer "
                        f"owes, or the behaviour is passing for the wrong "
                        f"reason and the evaluator is being fooled."
                        + (f"\n\n{exhibits[k]}" if exhibits.get(k) else "")
                    ),
                    prescribed_fix=(
                        "Read the test and decide which side is wrong: correct "
                        "the code, or correct the test. It has been demoted to "
                        "advisory (it no longer vetoes completion) and moved to "
                        ".agent/quarantine/ so it stays readable without "
                        "shipping in the artifact."
                    ),
                    source_flow="reconcile_acceptance",
                )
            )
            # RELOCATE, don't just demote. A quarantined test left in tests/
            # is harness residue wearing project clothes: it keeps `pytest
            # tests/` red in the deliverable, and downstream scanners treat
            # its imports as project imports — the 2026-08-22 deepseek run's
            # quality gate saw `import pytest` in an abandoned test and
            # "fixed" it by adding pytest to the game's RUNTIME dependencies.
            # .agent/ is already excluded from staging, scans, and judging,
            # and the pending warning above names the new location.
            _qpath = str((getattr(goal, "authored_test", None) or {}).get("path") or "")
            await _quarantine_authored_file(effects, _qpath, "reconcile")
            logger.warning(
                "reconcile: QUARANTINED authored test on '%s' after %d "
                "behaviour contradictions",
                goal.description[:50],
                _AUTHORED_QUARANTINE_K,
            )

    if disarmed:
        goal.acceptance_checks = [
            c
            for c in (goal.acceptance_checks or [])
            if c.get("command") not in disarmed
        ]
        for k in disarmed:
            goal.acceptance_conflicts.pop(k, None)
            mission.notes.append(
                NoteRecord(
                    content=(
                        f"regression check DISARMED on '{goal.description[:70]}': "
                        f"behavior passed (goal_met) while this check failed "
                        f"{_ACCEPTANCE_DISARM_K}x -> refuted by behavior. "
                        f"Removed: {k[:160]}"
                    ),
                    category="failure_analysis",
                    tags=["regression", "disarm", goal.finding_signature or goal.id],
                    source_flow="reconcile_acceptance",
                )
            )
            logger.info("reconcile: disarmed check on '%s'", goal.description[:50])

        # A DISARMED CHECK MUST BE REPLACED, NOT JUST REMOVED (operator,
        # 2026-08-06 — the deferred "component 3"). Grounding is one-shot
        # (`needs_derive = not grounded`), so without this reset the
        # completion round skips re-derivation and the goal finishes with
        # fewer checks than it earned — in the observed case ZERO, which
        # takes it out of the regression sweep entirely: future edits could
        # silently break it with no auto-reopen, ever. Resetting grounded
        # (and saying so in context for THIS round's arm_acceptance) makes
        # the now_ok completion round — which is a genuine behavioural pass
        # with the transcript in hand — derive a FRESH check grounded in
        # the CURRENT world. Derive-after-pass stays inviolate; the stale
        # assumption is replaced instead of leaving a guard hole.
        goal.acceptance_grounded = False

    # A quarantined authored test is advisory from here on, so it no longer
    # holds the veto — otherwise the goal it was written to certify could never
    # complete again.
    resolved = disarmed | quarantined | advisory
    now_ok = not [r for r in failed if _key(r) not in resolved]
    if effects:
        await effects.save_mission(mission)
    updates: dict = {"mission": mission, "now_ok": now_ok, "acceptance_ok": now_ok}
    # Veto marker (operator, 2026-08-07): this step is only reachable when
    # BEHAVIOUR PASSED and a deterministic replay check failed. When the
    # round still ends failed (check not yet worn out), the report carries
    # acceptance_vetoed so the sweep dispatches a plain RETEST instead of a
    # full diagnosis — the checks were meant as a replay guard ("does the
    # same session still work"), not a testing standard, and a veto is
    # never evidence of a code defect.
    if not now_ok:
        updates["acceptance_vetoed"] = True
    # Re-derivation replaces a disarmed REPLAY check. A goal that already
    # carries an authored test doesn't need one — it has the better guard.
    if disarmed and not getattr(goal, "authored_test", None):
        updates["acceptance_needs_derive"] = True
    return StepOutput(
        result={
            "now_ok": now_ok,
            "disarmed": len(disarmed),
            "quarantined": len(quarantined),
        },
        observations=(
            f"reconcile: {len(disarmed)} disarmed, {len(failed)} failing, "
            f"now_ok={now_ok}"
            + (
                " — grounding reset, fresh check derives on this pass"
                if disarmed and not getattr(goal, "authored_test", None)
                else ""
            )
            + (
                f" — {len(quarantined)} AUTHORED test(s) quarantined "
                "(demoted to advisory, warning raised)"
                if quarantined
                else ""
            )
        ),
        context_updates=updates,
    )
