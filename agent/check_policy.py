"""What a failed check means: the one function the gates ask.

The rules are config: ``check_policy`` in flows/shared/check_policy.cue,
compiled into flows/compiled.json and read here through agent.flow_facts. One
rule per check kind (the ``tier`` of a check row); lint's rule is refined per
ruff rule code. Each rule says whether a failure blocks the goal, how many
repair passes it gets before the goal proceeds with the finding recorded as a
note, and what the model is shown.

Three sites decide with :func:`verdict`, so the same findings and the same
review record give the same answer on each:

- the write flow (file_ops ``run_checks``,
  pipeline_actions.action_run_validation_checks_from_env), with the review
  record of the goal the dispatch serves;
- the structural sweep (a goal's last report: auto-completion, the one-pass
  directive, the triage burst's candidates) through :func:`block_reason`;
- the verify-only re-certification of a reopened goal (mission_actions).

A one-pass rule's pass is spent when its finding is put to the model for
repair (the flag is set when the question is asked, not when it is answered,
so an unfixable finding costs one look and cannot loop). The goal records one
pass per kind: ``REVIEW_FLAGS``.

Lint findings are read from ruff's JSON output (its documented machine
format): :func:`lint_command` asks a ``ruff check`` command for it and
:func:`lint_findings` reads it. :func:`finding_text` builds the line the model
is shown for a finding; :func:`detail` is every site's way to it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from agent.flow_facts import registry
from agent.persistence.models import CheckFinding

logger = logging.getLogger(__name__)

#: The compiled.json entry holding the rules (flows/shared/check_policy.cue).
POLICY_KEY = "check_policy"

#: A blocking rule's pass count when it blocks every time it is found.
UNTIL_FIXED = "until_fixed"

#: The goal field that records a kind's spent pass. A rule can take one pass
#: only for a kind listed here (the record is a flag: one pass).
REVIEW_FLAGS: dict[str, str] = {
    "import": "import_reviewed",
    "lint": "lint_reviewed",
}

#: What a rule shows the model for a failure.
SHOWN_OUTPUT = "output"
SHOWN_FINDINGS = "findings"


class CheckPolicyError(RuntimeError):
    """The check_policy table is malformed, or a finding names a kind it has
    no rule for."""


@dataclass(frozen=True)
class CheckRule:
    """One rule. ``passes`` is None when the rule blocks until fixed, else
    the passes before the goal proceeds (0 for a rule that does not block)."""

    blocks: bool
    passes: int | None
    shown: str = SHOWN_OUTPUT

    @property
    def until_fixed(self) -> bool:
        return self.blocks and self.passes is None


@dataclass(frozen=True)
class CheckPolicy:
    """The table: kinds in precedence order, a rule per kind, per-code rules."""

    order: tuple[str, ...]
    rules: dict[str, CheckRule]
    codes: dict[str, dict[str, CheckRule]] = field(default_factory=dict)

    def rule_for(self, finding: CheckFinding) -> CheckRule:
        """The rule deciding ``finding``: its code's rule when the table has
        one, else its kind's. A kind the table does not know is an error."""
        kind = finding.kind
        if kind not in self.rules:
            raise CheckPolicyError(
                f"no check_policy rule for check kind {kind!r} "
                f"(flows/shared/check_policy.cue knows: {', '.join(self.order)})"
            )
        by_code = self.codes.get(kind, {})
        if finding.code and finding.code in by_code:
            return by_code[finding.code]
        return self.rules[kind]


def _rule(raw: dict, where: str, shown: str) -> CheckRule:
    blocks = raw.get("blocks")
    passes = raw.get("passes")
    if not isinstance(blocks, bool):
        raise CheckPolicyError(f"{where}: blocks must be true or false")
    if passes == UNTIL_FIXED:
        passes = None
    elif not isinstance(passes, int) or isinstance(passes, bool) or passes < 0:
        raise CheckPolicyError(f"{where}: passes must be 0, 1 or {UNTIL_FIXED!r}")
    if blocks != (passes != 0):
        raise CheckPolicyError(f"{where}: a rule blocks exactly when passes is not 0")
    return CheckRule(blocks=blocks, passes=passes, shown=shown)


def load(raw: Any) -> CheckPolicy:
    """Build the table from its compiled form, failing loudly on a malformed
    one (CUE checks the shape; this checks what the goal can record)."""
    rows = raw.get("rules") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or not rows:
        raise CheckPolicyError(f"{POLICY_KEY}.rules must be a non-empty list")
    order: list[str] = []
    rules: dict[str, CheckRule] = {}
    codes: dict[str, dict[str, CheckRule]] = {}
    for row in rows:
        kind = str((row or {}).get("kind") or "")
        where = f"{POLICY_KEY} rule {kind!r}"
        if not kind or kind in rules:
            raise CheckPolicyError(f"{where}: every rule needs its own kind")
        shown = str(row.get("shown") or "")
        if shown not in (SHOWN_OUTPUT, SHOWN_FINDINGS):
            raise CheckPolicyError(f"{where}: shown must be output or findings")
        rule = _rule(row, where, shown)
        by_code = {
            str(code): _rule(spec, f"{where} code {code}", shown)
            for code, spec in (row.get("codes") or {}).items()
        }
        for c, r in [(None, rule), *by_code.items()]:
            if r.passes not in (None, 0) and kind not in REVIEW_FLAGS:
                raise CheckPolicyError(
                    f"{where}{f' code {c}' if c else ''}: passes {r.passes} needs a "
                    f"review record on the goal, which exists only for "
                    f"{', '.join(REVIEW_FLAGS)}"
                )
            if r.passes not in (None, 0, 1):
                raise CheckPolicyError(
                    f"{where}: the goal records one pass per kind; passes "
                    f"{r.passes} cannot be kept"
                )
        order.append(kind)
        rules[kind] = rule
        codes[kind] = by_code
    return CheckPolicy(order=tuple(order), rules=rules, codes=codes)


_loaded: CheckPolicy | None = None
_override: CheckPolicy | None = None


def current() -> CheckPolicy:
    """The table in force: an :func:`override` when one is active, else
    flows/compiled.json's (read once per process)."""
    global _loaded
    if _override is not None:
        return _override
    if _loaded is None:
        _loaded = load(registry(POLICY_KEY))
    return _loaded


@contextlib.contextmanager
def override(policy: CheckPolicy) -> Iterator[CheckPolicy]:
    """Decide with ``policy`` instead of the compiled table while the block
    runs (the lint-policy probe makes every lint code block this way)."""
    global _override
    before, _override = _override, policy
    try:
        yield policy
    finally:
        _override = before


# ── The decision ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class CheckVerdict:
    """What a set of findings means for a goal with a given review record.

    ``block``: the first kind (in the table's order) with a finding that
    blocks now, or None (the goal may proceed). ``until_fixed``: some
    finding of that kind blocks every time. ``asks``: the one-pass kinds
    blocking now (their pass is spent when the finding is put to the model).
    ``blocking`` / ``notes``: the findings that block now / that the goal
    proceeds with, recorded as a note.
    """

    block: str | None
    until_fixed: bool
    asks: tuple[str, ...]
    blocking: tuple[CheckFinding, ...]
    notes: tuple[CheckFinding, ...]


def verdict(
    findings: Iterable[CheckFinding], reviewed: Iterable[str] = ()
) -> CheckVerdict:
    """THE decision every site makes: which of ``findings`` block, given the
    kinds whose pass the goal has already spent (``reviewed``)."""
    policy = current()
    spent = set(reviewed)
    blocking: list[CheckFinding] = []
    notes: list[CheckFinding] = []
    until_fixed_kinds: set[str] = set()
    asks: list[str] = []
    for f in findings:
        rule = policy.rule_for(f)
        if rule.until_fixed:
            blocking.append(f)
            until_fixed_kinds.add(f.kind)
        elif rule.blocks and f.kind not in spent:
            blocking.append(f)
            if f.kind not in asks:
                asks.append(f.kind)
        else:
            notes.append(f)
    blocked = {f.kind for f in blocking}
    block = next((k for k in policy.order if k in blocked), None)
    return CheckVerdict(
        block=block,
        until_fixed=block in until_fixed_kinds,
        asks=tuple(k for k in policy.order if k in asks),
        blocking=tuple(blocking),
        notes=tuple(notes),
    )


def reviewed_kinds(goal: Any) -> frozenset[str]:
    """The kinds whose one pass ``goal`` has spent (None: no goal, none)."""
    if goal is None:
        return frozenset()
    return frozenset(k for k, f in REVIEW_FLAGS.items() if getattr(goal, f, False))


def spend(goal: Any, kinds: Iterable[str]) -> list[str]:
    """Record the pass of each of ``kinds`` on ``goal``; returns the kinds
    newly spent (the caller persists the goal when there are any)."""
    spent: list[str] = []
    for kind in kinds:
        flag = REVIEW_FLAGS.get(kind)
        if flag and not getattr(goal, flag, False):
            setattr(goal, flag, True)
            spent.append(kind)
    return spent


def goal_verdict(goal: Any, findings: Iterable[CheckFinding]) -> CheckVerdict:
    """:func:`verdict` with ``goal``'s own review record."""
    return verdict(findings, reviewed_kinds(goal))


def block_reason(goal: Any, findings: Iterable[CheckFinding]) -> str | None:
    """Why a structural goal must not auto-complete yet (the blocking kind),
    or None to complete: the sweep's, the batch booking's and the report
    attachment's question."""
    return goal_verdict(goal, findings).block


def pass_terms(v: CheckVerdict, kind: str) -> str:
    """What happens to ``kind``'s blocking findings after this ask, in the
    words a directive gives the model: derived from the same rules
    :func:`verdict` applies, so the text says what the code does."""
    policy = current()
    mine = [f for f in v.blocking if f.kind == kind]
    hard = sorted({f.code or kind for f in mine if policy.rule_for(f).until_fixed})
    soft = sorted({f.code or kind for f in mine if not policy.rule_for(f).until_fixed})
    parts: list[str] = []
    if hard:
        parts.append(
            f"{', '.join(hard)} block{'s' if len(hard) == 1 else ''} the goal "
            f"until fixed: it does not proceed while "
            f"{'it remains' if len(hard) == 1 else 'any remains'}."
        )
    if soft:
        parts.append(
            f"{', '.join(soft)} get{'s' if len(soft) == 1 else ''} ONE pass: "
            f"if you leave {'it' if len(soft) == 1 else 'them'}, the goal "
            f"proceeds and {'it is' if len(soft) == 1 else 'they are'} recorded "
            f"as a note."
        )
    return " ".join(parts)


# ── Check rows → typed findings ───────────────────────────────────────


def findings_of_rows(rows: Iterable[dict]) -> list[CheckFinding]:
    """The typed findings of a list of check rows (validation_results): one
    per lint finding read, else one per failed row with a tier. Rows with no
    tier are not gate checks (an acceptance replay, a quality probe)."""
    out: list[CheckFinding] = []
    for row in rows or []:
        if not isinstance(row, dict) or row.get("passed") or not row.get("tier"):
            continue
        read = row.get("findings")
        if read:
            out.extend(CheckFinding(**f) for f in read)
        else:
            out.append(
                CheckFinding(kind=str(row["tier"]), file=str(row.get("file") or ""))
            )
    return out


# ── Lint findings: ruff's JSON output ─────────────────────────────────


def _ruff_check_at(cmd: list[str]) -> int | None:
    """Index of the ``check`` subcommand when ``cmd`` runs ``ruff check``
    (``ruff check``, ``python -m ruff check``, ``uv run ruff check``)."""
    for i, tok in enumerate(cmd[:-1]):
        if os.path.basename(str(tok)) == "ruff" and cmd[i + 1] == "check":
            return i + 1
    return None


def lint_command(cmd: list[str]) -> list[str]:
    """The lint command as the gate runs it: a ``ruff check`` reports its
    findings in ruff's JSON format (unless the command already names an
    output format), so :func:`lint_findings` can read their rule codes."""
    at = _ruff_check_at(cmd)
    if at is None or any(str(a).startswith("--output-format") for a in cmd):
        return list(cmd)
    return [*cmd[: at + 1], "--output-format=json", *cmd[at + 1 :]]


def lint_findings(cmd: list[str], stdout: str, file: str) -> list[CheckFinding] | None:
    """The findings of a failed lint run, or None when they cannot be read
    (not a ruff check, or output that is not ruff's JSON): the lint kind's
    own rule then decides, with the raw output shown."""
    if _ruff_check_at(cmd) is None:
        return None
    try:
        data = json.loads(stdout or "")
    except ValueError:
        logger.warning("lint: %s gave output that is not ruff JSON", " ".join(cmd))
        return None
    if not isinstance(data, list) or not data:
        return None
    out: list[CheckFinding] = []
    for d in data:
        if not isinstance(d, dict):
            return None
        loc = d.get("location") or {}
        out.append(
            CheckFinding(
                kind="lint",
                file=file,
                code=str(d.get("code") or ""),
                line=int(loc.get("row") or 0),
                message=str(d.get("message") or ""),
            )
        )
    return out


# ── What the model is shown ───────────────────────────────────────────


def finding_text(f: CheckFinding) -> str:
    """One finding as the model is shown it: ``file:line: CODE message``."""
    where = f"{f.file}:{f.line}" if f.line else f.file
    text = " ".join(p for p in (f.code, f.message) if p)
    return f"{where}: {text}" if text else where


def detail(row: dict) -> str | None:
    """A failed check row's detail when its kind's rule shows findings and
    the row carries them (one :func:`finding_text` per line); None means the
    row is shown by its output."""
    if row.get("passed") or not row.get("findings"):
        return None
    tier = str(row.get("tier") or "")
    rule = current().rules.get(tier)
    if rule is None or rule.shown != SHOWN_FINDINGS:
        return None
    return "\n".join(finding_text(CheckFinding(**f)) for f in row["findings"])


def check_text(row: dict) -> str:
    """A check row as the gates print it: ``[PASS|FAIL] name``, then its
    findings, or its stdout and stderr."""
    lines = [f"[{'PASS' if row.get('passed') else 'FAIL'}] {row.get('name', '?')}"]
    shown = detail(row)
    if shown:
        lines.extend(f"  {ln}" for ln in shown.splitlines())
    else:
        if row.get("stdout"):
            lines.append(f"  stdout: {row['stdout']}")
        if row.get("stderr"):
            lines.append(f"  stderr: {row['stderr']}")
    return "\n".join(lines)


def notes_text(notes: Iterable[CheckFinding]) -> str:
    """The note a goal proceeds with: the findings it carries."""
    return "Validation findings the goal proceeds with (non-blocking):\n" + "\n".join(
        f"  - {f.kind}: {finding_text(f)}" for f in notes
    )
