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
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agent.actions.cloud_limits import is_provider_limit

BOSS_MODEL = "boss-sonnet"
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
    model: str = BOSS_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    cooldown_s: float = LATCH_COOLDOWN_S,
) -> Escalation:
    """One stateless call to the boss model for `purpose`, inside its latch and daily cap.

    max_tokens and temperature are passed as the escalate flow passes them; the claude_cli route ignores
    both (the CLI has no flags for them) and its config's timeout_s bounds the call."""
    st = await _read_state(effects)
    why = latched(st, purpose)
    if why:
        return Escalation(ok=False, limited=True, skipped=f"latched: {why}")
    day = _today()
    calls = st.setdefault("calls", {}).setdefault(purpose, {})
    if int(calls.get(day, 0)) >= int(daily_cap):
        return Escalation(
            ok=False, limited=True, skipped=f"daily cap {daily_cap} reached"
        )
    calls[day] = int(calls.get(day, 0)) + 1
    await _write_state(
        effects, st
    )  # count BEFORE the call: a crash mid-call still spends the cap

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
    # A limit in the ERROR or at the head of the REPLY (a limit answers short; a real answer that merely
    # mentions "rate limit" further in is not one).
    if is_provider_limit(err) or (
        not err and is_provider_limit(text[:400]) and len(text) < 600
    ):
        out.ok, out.limited = False, True
        st = await _read_state(effects)
        st.setdefault("latch", {})[purpose] = {
            "until": time.time() + cooldown_s,
            "reason": (err or text)[:200],
            "at": datetime.now(timezone.utc).isoformat(),
        }
        await _write_state(effects, st)
        return out
    st = await _read_state(effects)
    tok = st.setdefault("tokens", {}).setdefault(purpose, {}).setdefault(day, [0, 0])
    tok[0] += out.tokens_in
    tok[1] += out.tokens_out
    await _write_state(effects, st)
    return out
