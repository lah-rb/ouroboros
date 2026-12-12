"""Escalate one decision to the boss model -- the code_core escalation call, for any pipeline action.

WHY (operator, 2026-10-12). Decisions about oversized documents (is a 300-page thesis worth OCR; which
chapters does the corpus keep) go to Sonnet "the same way we call it during escalation in code core": the
escalate flow's `do_consult` is a stateless inference with `model: "boss-sonnet"`, which LLMVP routes to
one `claude -p` turn (llmvp/configs/boss/boss-sonnet.yaml, inference/providers/claude_cli.py). This module
is that call plus the guards a LANE needs and a one-off consult did not:

  * A provider limit is not a verdict. The CLI's route answers a limit in TEXT ("You've hit your usage
    limit"); is_provider_limit() catches it in the reply and in the error, and the call reports
    `limited` instead of handing the text to a parser that would book it as an answer.
  * A limit LATCHES for a cooldown (default 1 h): retrying a limited route spends quota on refusals.
  * A daily cap per purpose bounds what a runaway queue can spend.
  * Every call is counted per purpose and day, tokens included, in one state file.

Callers own their prompt, their parser and what they book; they never book anything when `ok` is False.
A caller that makes its call some other way (the synth flow sends its cloud units through LLMVP's routed
domain) uses the same three guards by hand: admit() before the call, note_call() with its outcome.

TWO PATHS (operator, 2026-10-12):
  * escalate()       -- code_core's consult: one tool-less turn through LLMVP (boss-sonnet). Sealed on
                        purpose: code_core measures LOCAL coding performance, so the boss gives advice and
                        never does the work.
  * escalate_agent() -- the pipeline's reader: `claude -p` run directly, with READ-ONLY tools (Read, Grep,
                        Glob) in a working directory, for decisions about documents too big to paste whole.
                        The scraper measures nothing about local coding, and a model that reads selectively
                        beat one call over a pasted packet (the 2026-10-11 oversize review was tool-using
                        agents; one call over a packet planned the same cuts worse and wrote ~5 minutes of
                        output per document against the subscription -- dev/bench_oversize_cut.py).
Both share the latch, the daily caps and the accounting.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agent.actions.cloud_limits import is_provider_limit
from agent.knobs import knob
from agent.paths import repo_root
from agent.roles import ROLE_DEFAULTS, role

#: The models are the mission's roles (agent/roles.py): `corpus_judge` for escalate(), `reader` for
#: escalate_agent(), each an LLMVP boss entry (llmvp/configs/boss/). LLMVP owns the boss models: the reader
#: takes its model id, effort and CLI from that entry and names no model of its own (operator, 2026-10-16 --
#: it had silently kept "claude-sonnet-5" after the bosses moved to 5.5). The TOOLS stay the reader's
#: policy: read-only.
AGENT_TOOLS = ("Read", "Grep", "Glob")
_LLMVP_CONFIGS = os.path.join(repo_root(), "llmvp", "configs")
STATE_PATH = ".agent/cloud_escalation.json"
LATCH_COOLDOWN_S = 3600


@dataclass
class Escalation:
    ok: bool
    text: str = ""
    error: str = ""
    limited: bool = (
        False  # a provider limit (or the latch / daily cap): try again later, never a verdict
    )
    skipped: str = ""  # why no call was made
    seconds: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


async def _read_state(effects: Any) -> dict:
    try:
        fc = await effects.read_file(STATE_PATH)
        raw = (
            getattr(fc, "content", fc) or ""
        )  # FileContent (exists=False -> "") or a plain string
        st = json.loads(raw) if raw else {}
    except Exception:  # noqa: BLE001 -- a missing or torn state file starts fresh
        st = {}
    return st if isinstance(st, dict) else {}


async def _write_state(effects: Any, st: dict) -> None:
    st["updated_at"] = datetime.now(timezone.utc).isoformat()
    await effects.write_file(
        STATE_PATH, json.dumps(st, indent=1, sort_keys=True) + "\n"
    )


def latched(st: dict, purpose: str, now: float | None = None) -> str:
    """The latch reason when `purpose` is latched (a provider limit inside its cooldown), else ''."""
    lt = (st.get("latch") or {}).get(purpose) or {}
    until = float(lt.get("until") or 0)
    return (
        str(lt.get("reason") or "provider limit")
        if until > (now or time.time())
        else ""
    )


async def escalate(
    effects: Any,
    prompt: str,
    *,
    purpose: str,
    daily_cap: int,
    model: str = "",
    max_tokens: int = 1024,
    temperature: float = 0.2,
    cooldown_s: float = LATCH_COOLDOWN_S,
) -> Escalation:
    """One stateless call to the boss model for `purpose`, inside its latch and daily cap. `model`: the
    LLMVP boss entry, default the mission's corpus_judge role.

    max_tokens and temperature are passed as the escalate flow passes them; the claude_cli route ignores
    both (the CLI has no flags for them) and its config's timeout_s bounds the call."""
    model = model or role("corpus_judge", effects)["model"]
    refused = await admit(effects, purpose, daily_cap)
    if refused:
        return refused
    t0 = time.time()
    try:
        res = await effects.run_inference(
            prompt,
            {"model": model, "max_tokens": max_tokens, "temperature": temperature},
        )
    except (
        Exception
    ) as exc:  # noqa: BLE001 -- an escalation never takes the caller down
        res = None
        err = f"{type(exc).__name__}: {exc}"
    else:
        err = str(getattr(res, "error", "") or "")
    text = "" if res is None else str(getattr(res, "text", "") or "")
    out = Escalation(
        ok=bool(text.strip()) and not err,
        text=text,
        error=err[:500],
        seconds=round(time.time() - t0, 1),
        tokens_in=int(getattr(res, "prompt_tokens", 0) or 0) if res is not None else 0,
        tokens_out=(
            int(getattr(res, "tokens_generated", 0) or 0) if res is not None else 0
        ),
    )
    return await _settle(effects, purpose, out, cooldown_s)


async def would_admit(effects: Any, purpose: str, daily_cap: int) -> str:
    """ "" when a call for `purpose` would go out now, else why not (latched, or the day's cap). Counts
    nothing: a lane asks before it spends local work on a call the cap or the latch would refuse.
    """
    st = await _read_state(effects)
    why = latched(st, purpose)
    if why:
        return f"latched: {why}"
    if int(((st.get("calls") or {}).get(purpose) or {}).get(_today(), 0)) >= int(
        daily_cap
    ):
        return f"daily cap {daily_cap} reached"
    return ""


async def admit(effects: Any, purpose: str, daily_cap: int) -> Escalation | None:
    """None when a call may go out (and it is counted), else the refusal: latched, or the day's cap."""
    st = await _read_state(effects)
    why = latched(st, purpose)
    if why:
        return Escalation(ok=False, limited=True, skipped=f"latched: {why}")
    calls = st.setdefault("calls", {}).setdefault(purpose, {})
    day = _today()
    if int(calls.get(day, 0)) >= int(daily_cap):
        return Escalation(
            ok=False, limited=True, skipped=f"daily cap {daily_cap} reached"
        )
    calls[day] = int(calls.get(day, 0)) + 1
    await _write_state(
        effects, st
    )  # count BEFORE the call: a crash mid-call still spends the cap
    return None


async def latch_reason(effects: Any, purpose: str) -> str:
    """The latch reason while `purpose` is latched, else ''."""
    return latched(await _read_state(effects), purpose)


async def note_call(
    effects: Any,
    purpose: str,
    *,
    limited: bool,
    reason: str = "",
    tokens_in: int = 0,
    tokens_out: int = 0,
    cooldown_s: float = LATCH_COOLDOWN_S,
) -> None:
    """Book the outcome of one admitted call: a provider limit latches `purpose` for `cooldown_s` (with
    `reason`); any other outcome adds the call's tokens to the day's account."""
    st = await _read_state(effects)
    if limited:
        st.setdefault("latch", {})[purpose] = {
            "until": time.time() + cooldown_s,
            "reason": reason[:200],
            "at": datetime.now(timezone.utc).isoformat(),
        }
    else:
        tok = (
            st.setdefault("tokens", {})
            .setdefault(purpose, {})
            .setdefault(_today(), [0, 0])
        )
        tok[0] += tokens_in
        tok[1] += tokens_out
    await _write_state(effects, st)


async def _settle(
    effects: Any, purpose: str, out: Escalation, cooldown_s: float
) -> Escalation:
    """Latch a provider limit, else account the call's tokens."""
    err, text = out.error, out.text
    # A limit in the ERROR or at the head of the REPLY (a limit answers short; a real answer that merely
    # mentions "rate limit" further in is not one).
    if is_provider_limit(err) or (
        not err and is_provider_limit(text[:400]) and len(text) < 600
    ):
        out.ok, out.limited = False, True
        await note_call(
            effects, purpose, limited=True, reason=err or text, cooldown_s=cooldown_s
        )
        return out
    await note_call(
        effects,
        purpose,
        limited=False,
        tokens_in=out.tokens_in,
        tokens_out=out.tokens_out,
    )
    return out


def _claude_bin() -> str:
    """The CLI on this machine: OUROBOROS_CLAUDE_BIN, else PATH, else ~/.local/bin (the installer's)."""
    configured = knob("OUROBOROS_CLAUDE_BIN")
    if configured:
        return configured
    local = os.path.expanduser("~/.local/bin/claude")
    return shutil.which("claude") or (local if os.access(local, os.X_OK) else "claude")


def boss_entry(name: str, configs: str = "") -> dict:
    """An LLMVP boss entry by name, read through its `extends:` chain the way LLMVP reads it
    (llmvp/core/model_registry.remote_config): boss/ first, then the configs root; each child's keys over
    its parent's. Raises ValueError for a missing entry, a cycle, or one that is not a claude_cli boss.
    """
    import yaml

    root = configs or _LLMVP_CONFIGS
    merged: dict = {}
    seen: list[str] = []
    here = os.path.join(root, "boss")
    while name:
        if name in seen or len(seen) > 4:
            raise ValueError(
                f"boss entry {seen[0]!r}: extends cycle or chain too deep ({seen})"
            )
        seen.append(name)
        path = next((os.path.join(d, f"{name}.yaml") for d in (here, os.path.join(root, "boss"), root)
                     if os.path.isfile(os.path.join(d, f"{name}.yaml"))), "")  # fmt: skip
        if not path:
            raise ValueError(f"boss entry {name!r} not found under {root}")
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        merged = {**{k: v for k, v in raw.items() if k != "extends"}, **merged}
        here, name = os.path.dirname(path), str(raw.get("extends") or "")
    if merged.get("provider") != "claude_cli" or not merged.get("model"):
        raise ValueError(
            f"boss entry {seen[0]!r} is not a claude_cli entry with a model"
        )
    return merged


#: Claude's points on the effort line, restated from LLMVP's own table
#: (llmvp/inference/providers/claude_cli.py CLAUDE_EFFORT; pinned equal by
#: tests/test_reader_effort.py): every level thinks, so 0 serves "low".
CLAUDE_EFFORT_POINTS: tuple[tuple[int, str], ...] = (
    (10, "low"),
    (50, "medium"),
    (75, "high"),
    (90, "xhigh"),
    (100, "max"),
)


def claude_effort_level(effort: int) -> str:
    """The `claude -p --effort` level for an effort 0-100: the nearest point, a
    tie to the higher (the effort line's rule, formats/effort.py)."""
    return min(CLAUDE_EFFORT_POINTS, key=lambda p: (abs(p[0] - int(effort)), -p[0]))[1]


def reader_cli(boss: str = "") -> tuple[str, str, str]:
    """(CLI binary, model id, effort) of a reader's boss entry (default: the reader role's default; a
    caller with the mission's effects passes `role("reader", effects)["model"]`). The entry's claude_bin
    when it exists on this machine (boss entries carry the Mac's path), else OUROBOROS_CLAUDE_BIN / PATH /
    ~/.local/bin.

    The effort is the entry's `default_effort` (an int on the effort line:
    llmvp/configs/boss/boss_reference.yaml) mapped to Claude's level, "medium" when the entry sets none.
    """
    e = boss_entry(boss or ROLE_DEFAULTS["reader"]["model"])
    configured = str(e.get("claude_bin") or "")
    binary = (configured if configured and os.path.isabs(configured) and os.access(configured, os.X_OK)
              and not knob("OUROBOROS_CLAUDE_BIN") else _claude_bin())  # fmt: skip
    if e.get("default_effort") is not None:
        effort = claude_effort_level(int(e["default_effort"]))
    else:
        effort = "medium"
    return binary, str(e["model"]), effort


def agent_command(prompt: str, *, max_turns: int, boss: str = "") -> list[str]:
    """The reader's argv: print mode, READ-ONLY tools pre-approved and nothing else askable (dontAsk), no
    MCP servers, no session left behind. Tool access is scoped to the working directory by the CLI. The
    model and effort are the boss entry's (`boss`, default the reader role's default).
    """
    binary, model, effort = reader_cli(boss)
    return [
        binary, "-p", prompt, "--model", model, "--output-format", "json",
        "--max-turns", str(int(max_turns)), "--effort", effort,
        "--tools", ",".join(AGENT_TOOLS), "--allowedTools", *AGENT_TOOLS, "--permission-mode", "dontAsk",
        "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--no-session-persistence",
    ]  # fmt: skip


async def escalate_agent(
    effects: Any,
    prompt: str,
    *,
    purpose: str,
    daily_cap: int,
    working_dir: str,
    max_turns: int = 40,
    timeout_s: int = 1200,
    cooldown_s: float = LATCH_COOLDOWN_S,
    boss: str = "",
) -> Escalation:
    """One read-only agent run for `purpose`, inside its latch and daily cap. `prompt` should be SHORT (the
    command line is logged): point the reader at a brief file inside `working_dir`. The reply is the run's
    final message; a run that ends without one (turns spent, an error) is not ok. `boss`: the LLMVP boss
    entry whose model runs it (default the mission's reader role)."""
    boss = boss or role("reader", effects)["model"]
    refused = await admit(effects, purpose, daily_cap)
    if refused:
        return refused
    t0 = time.time()
    res = await effects.run_command(
        agent_command(prompt, max_turns=max_turns, boss=boss),
        working_dir=working_dir,
        timeout=timeout_s,
    )
    text, err, tin, tout = "", "", 0, 0
    try:
        data = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        data = {}
    if isinstance(data, dict) and data:
        text = str(data.get("result") or "")
        u = data.get("usage") or {}
        tin = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                "cache_read_input_tokens"))  # fmt: skip
        tout = int(u.get("output_tokens") or 0)
        if data.get("is_error") or data.get("subtype") not in (None, "success"):
            status = data.get("api_error_status")
            err = (f"[{data.get('subtype')}]" + (f" [api_error_status={status}]" if status else "")
                   + f" {text}").strip()  # fmt: skip
    if res.timed_out:
        err = f"timed out after {timeout_s} s"
    elif not data:
        err = f"exit {res.return_code}: {(res.stdout or res.stderr or '')[-400:]}"
    out = Escalation(ok=bool(text.strip()) and not err, text=text, error=err[:500],
                     seconds=round(time.time() - t0, 1), tokens_in=tin, tokens_out=tout)  # fmt: skip
    return await _settle(effects, purpose, out, cooldown_s)
