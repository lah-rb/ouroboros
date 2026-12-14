"""Actions for the ``data_patch`` sub-flow — surgical data edits via ``data_ops``.

When ``file_ops`` sees a data file (no AST symbols), it routes here instead of a
full-file rewrite. ``translate_data_ops_turn`` turns the prose ``change_spec`` +
the file's data shape + its current content into structured ``DataOp``s and
dry-runs them; ``apply_data_ops`` writes the patched text. Any miss
(unparseable, no valid ops, patch won't re-apply, result won't parse, write
fails) publishes ``full_rewrite_requested`` so the parent falls back to the
rewrite — the path is strictly additive.

YAML, TOML and JSON all round-trip. The format is decided by ``detect_fmt`` and
carried into the prompt, because the ops a model should reach for differ: a TOML
table and a YAML mapping address identically but do not LOOK alike, and the
model is shown the real file.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pydantic import BaseModel

from agent.data_ops import DataOp, detect_fmt, patch_text
from agent.llm_json import parse_llm_json
from agent.models import StepInput, StepOutput
from agent.schema_extract import extract_data_skeleton
from agent.loader import load_prompt_text

logger = logging.getLogger(__name__)

DATA_OPS_PROMPT = load_prompt_text("data_patch/translate")


def _param(step_input: StepInput, key: str, default: str = "") -> Any:
    """params (resolved $refs) first, then context — the established read order."""
    val = step_input.params.get(key)
    if val in (None, ""):
        val = step_input.context.get(key, default)
    return default if val is None else val


def _coerce_ops(parsed: Any) -> list[DataOp]:
    """Validate LLM JSON into DataOps; drop malformed entries."""
    raw = parsed.get("ops") if isinstance(parsed, dict) else parsed
    if not isinstance(raw, list):
        return []
    ops: list[DataOp] = []
    for o in raw:
        if not isinstance(o, dict):
            continue
        name = str(o.get("op", "")).lower()
        path = o.get("path", "")
        if (
            name not in ("set", "add", "remove", "move")
            or not isinstance(path, str)
            or not path
        ):
            continue
        ops.append(
            DataOp(
                op=name,  # type: ignore[arg-type]
                path=path,
                value=o.get("value"),
                from_=o.get("from") or o.get("from_"),
            )
        )
    return ops


# THE HOP'S OWN RECORD (FIX_LIST tier_20260924 §9.1 / §9.3). data_patch has two
# callers. file_ops, when the data file IS the diagnosed target, falls back to
# a whole-file rewrite on anything but success. The patch walk, when the file
# was named beside a code change, rejoins its queue whatever happened — and
# until now learned NOTHING from the hop: the outcome was returned through
# aliased `returns` the runtime never unpacked for a parent, so even a hop
# that wrote the file was missing from the patch's files and summary, and one
# that did nothing vanished. Every outcome is now published as `data_edit`, a
# DataEdit (and `data_files_changed` when the file was written), keys only the
# walk reads, so file_ops' own edit_summary is never touched by a hop the
# rewrite then supersedes.
class DataEdit(BaseModel):
    """What one data_patch run did to its file (the context key ``data_edit``):
    ``changed`` it (``detail``: the ops applied), found ``no_change`` needed
    in it, or left it ``not_done`` (``detail``: the reason, in both)."""

    file: str
    outcome: Literal["changed", "no_change", "not_done"]
    detail: str

    def text(self) -> str:
        """The hop as the patch walk's edit_summary states it."""
        if self.outcome == "changed":
            return f"{self.detail} on {self.file}"
        if self.outcome == "no_change":
            return f"no change needed in {self.file} — {self.detail}"
        return f"NOT DONE on {self.file} — {self.detail}"


def _defer(reason: str, path: str = "") -> StepOutput:
    return StepOutput(
        result={"status": "full_rewrite_requested"},
        observations=f"data_patch deferring to rewrite: {reason}",
        context_updates=(
            {
                "data_edit": DataEdit(
                    file=path, outcome="not_done", detail=reason
                ).model_dump()
            }
            if path
            else {}
        ),
    )


async def action_translate_data_ops_turn(step_input: StepInput) -> StepOutput:
    """Translate the prose change_spec → structured DataOps, validate, and
    dry-run them. Publishes ``data_patched_text`` + ``ops_ready`` on success;
    otherwise ``full_rewrite_requested``."""
    effects = step_input.effects
    path = str(_param(step_input, "target_file_path"))
    change_spec = str(
        _param(step_input, "change_spec") or _param(step_input, "flow_directive")
    )

    fmt = detect_fmt(path)
    content = str(_param(step_input, "file_content"))
    if not content and effects is not None and path:
        try:
            fc = await effects.read_file(path)
            content = getattr(fc, "content", "") or ""
        except Exception:  # noqa: BLE001
            content = ""
    if not content:
        return _defer("no file content", path)
    if effects is None:
        return _defer("no effects available", path)

    skeleton = extract_data_skeleton(content, path) or "(shape unavailable)"

    def _render(current: str) -> str:
        return DATA_OPS_PROMPT.format(
            fmt=fmt.value,
            change_spec=change_spec or "(none given)",
            skeleton=skeleton,
            path=path,
            current=current,
        )

    # The current file WHOLE when it fits beside the rest of this prompt (the
    # whole-if-it-fits rule, agent/context_fit.py); else its entries by
    # pointer, two levels deep, so the ops can still name precise paths. It
    # replaces an 8,000-char threshold that dropped the file to the skeleton.
    from agent import context_fit as cf

    (rest,), _how = await cf.measure(effects, [_render("")])
    f = await cf.fit(effects, content, used=rest)
    current = (
        content
        if f.whole
        else (
            f"(the file is too large to show whole here: {f.describe()}. Its "
            f"entries by pointer — name precise paths from these:)\n"
            + cf.data_overview(path, content)
        )
    )
    prompt = _render(current)

    try:
        # EFFORT 10 (2026-12-04, measured: dev/effort_line/disputed_calls/
        # RESULTS.md), was undeclared (served default_effort). A blind panel
        # over muse at 10/50/75/100: all 40 runs patched correctly and scored
        # identically (9.30), so the cheapest level wins (13 % fewer tokens,
        # 18 % less time than 50). A miss still falls back to the rewrite.
        res = await effects.run_inference(prompt, {"effort": 10})
        text = getattr(res, "text", "") or ""
    except Exception as e:  # noqa: BLE001
        logger.debug("data-ops translation inference failed", exc_info=True)
        return _defer(f"translation inference failed ({type(e).__name__})", path)

    # AN ERRORED INFERENCE NEVER RAN — say so. The effect reports some
    # failures on the result instead of raising: live 2026-09-26 the call
    # came back "All inference instances are busy" (patch's edit session held
    # the only seat; failing fast there is by design), the empty text parsed
    # to zero ops, and the step booked it as "no valid data ops produced" —
    # an infrastructure failure recorded as a model outcome (FIX_LIST
    # tier_20260924 §9.2).
    error = str(getattr(res, "error", "") or "").strip()
    if error and not text.strip():
        return _defer(f"translation inference failed: {error}", path)

    parsed = parse_llm_json(text)
    ops = _coerce_ops(parsed)
    logger.info(
        "data_patch %s: model proposed %d op(s): %s",
        path,
        len(ops),
        "; ".join(f"{o.op} {o.path}" for o in ops[:8]) or "(none)",
    )
    if not ops and isinstance(parsed, dict) and parsed.get("no_change") is True:
        # The file was named beside the change, not as part of it (live: a
        # code-only fix listed two world.json entries as related context, and
        # the only empty answer this turn could give was "needs full
        # rewrite"). A stated outcome of its own, so the walk can book it and
        # a real miss is not hidden behind it.
        reason = str(parsed.get("reason", "") or "").strip() or "no reason given"
        return StepOutput(
            result={"status": "no_change"},
            observations=f"data_patch: no change needed in {path} — {reason}",
            context_updates={
                "data_edit": DataEdit(
                    file=path, outcome="no_change", detail=reason
                ).model_dump()
            },
        )
    if not ops:
        return _defer("no valid data ops produced", path)

    patched = patch_text(content, fmt, ops)
    if not patched.ok:
        reasons = "; ".join(r for _op, r in patched.failed)[:160] or "ops did not apply"
        return _defer(reasons, path)

    # APPLIED IS NOT CHANGED. Every op can succeed and still net to nothing —
    # setting a key to the value it already holds, re-adding an entry that is
    # already there. Live: the walker reported "1 surgical op" on a manifest and
    # rewrote it byte-for-byte, file_ops called that a successful edit, and the
    # quality sweep completed the goal on it. Defer to the rewrite instead: it
    # is the stronger tool, and this is precisely the case where the surgical
    # path has demonstrated it has nothing to offer.
    if patched.text == content:
        return _defer(
            f"{len(patched.applied)} op(s) applied but the file is unchanged — "
            f"the edit was a no-op",
            path,
        )

    return StepOutput(
        result={"ops_ready": True},
        observations=f"data_patch: {len(patched.applied)} surgical op(s) on {path}",
        context_updates={
            "data_patched_text": patched.text,
            "data_ops_summary": f"{len(patched.applied)} op(s)",
            "data_ops_authored": _authored_values(ops),
        },
    )


def _authored_values(ops: list[DataOp]) -> str:
    """The values the model wrote into the file, one per line: the text the
    write path's elision guard reads for a data edit."""
    out = []
    for o in ops:
        if o.value is None:
            continue
        out.append(
            o.value
            if isinstance(o.value, str)
            else json.dumps(o.value, ensure_ascii=False, default=str)
        )
    return "\n".join(out)


async def action_apply_data_ops(step_input: StepInput) -> StepOutput:
    """Write the dry-run-validated patched text. Deterministic; no inference.

    The write goes through ``write_edit`` (kind data_ops): the repair path
    policy, elision on the values the ops wrote (``data_ops_authored``), and
    the scaffolding parse floor (a patched toml/json/yaml/ini must still parse
    — never hand the grader/toolchain a broken config). Every refusal defers
    to the rewrite."""
    from agent.actions.file_ops_actions import EDIT_DATA_OPS, write_edit

    effects = step_input.effects
    path = str(_param(step_input, "target_file_path"))
    text = str(step_input.context.get("data_patched_text", ""))
    if not text or not path:
        return _defer("no patched text/path", path)
    if effects is None:
        return _defer("no effects available", path)
    try:
        existing = await effects.read_file(path)
        existing_content = (
            existing.content if getattr(existing, "exists", False) else None
        )
        # Second guard on the same rule as translate_ops, at the point of
        # WRITE: the dry-run ran against the content translate_ops was handed,
        # and the file on disk is what actually matters. A write that changes
        # nothing must not be reported as an edit — file_ops treats a data_patch
        # success as a landed change and the quality sweep completes the goal on
        # it, so a no-op here closes a goal that nothing has fixed.
        if existing_content is not None and text == existing_content:
            return _defer(f"{path} is already byte-identical — nothing to write", path)
        authored = str(step_input.context.get("data_ops_authored", "") or "")
        out = await write_edit(effects, EDIT_DATA_OPS, path, text, authored)
    except Exception as e:  # noqa: BLE001
        return _defer(f"write raised ({type(e).__name__})", path)
    if out.guard == "write":
        return _defer(f"write failed ({out.error or ''})", path)
    if not out.written:
        return _defer(str(out.error), path)

    summary = str(step_input.context.get("data_ops_summary", "data patch"))
    return StepOutput(
        result={"status": "success"},
        observations=f"data_patch wrote {path}",
        context_updates={
            "files_changed": [path],
            "edit_summary": f"data_ops: {summary} on {path}",
            "data_files_changed": [path],
            "data_edit": DataEdit(
                file=path, outcome="changed", detail=summary
            ).model_dump(),
        },
    )
