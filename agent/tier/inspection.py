"""Inspection of a tier arm past its wall, and the report a person judges by.

TIER_RUBRIC v2 §2 (ruling 2026-12-12): an arm's wall is an inspection point,
not a kill. When an arm reaches it, the runner reads what the arm is doing from
sources it can read without disturbing it, writes one plain-text report in the
run's directory, and lets the arm run on until the operator answers with
``ouroboros.py tier judge continue | stop``. With no answer the arm keeps
running and is inspected again at the next point (``next_inspection_s``).

The evidence, all read-only:

- the server's peek (``llmvp/core/peek.py``; the query ``ouroboros.py llmvp
  peek`` sends): every generation in flight, its age, its length and its newest
  text, read twice PEEK_GAP_S apart so growth is observed, not inferred;
- the server's health (the agent watchdog's query): phase, prompt size, tokens
  generated, seconds since the last token;
- the mission's own state: ``mission.json`` (status, goals) and its history
  store (``agent/history/reader.py``: the cycle and flow in progress, the last
  step recorded, the last completed turn);
- the arm's authored files, run log and degeneration count, which the runner
  already reads.

A report states evidence and decides nothing. The one decision the runner still
takes without a person is the jam bound (``observe``, JAM_INSPECTIONS).
"""

from __future__ import annotations

import glob
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

#: The two answers to an inspection (``ouroboros.py tier judge <answer>``).
JUDGEMENTS = ("continue", "stop")

#: Between the two peeks of one inspection. The slowest serving config measured
#: (GLM-5.3 full, about 1.1 tok/s) adds some 60 tokens in a minute, so a
#: generation that is producing shows growth inside it.
PEEK_GAP_S = 60

#: Inspection points after the wall, in arm time. MiMo's build turn (about 100k
#: tokens over four to five hours, the case this protocol was ruled for) adds
#: 5-8k tokens in half an hour, so growth and a stall read plainly, and a person
#: gets at most two reports an hour.
INSPECT_EVERY_S = 1800

#: The jam bound. An in-flight generation that had already produced text and
#: shows no new character at this many consecutive inspections is jammed, and
#: the runner stops the arm. Two inspections INSPECT_EVERY_S apart mean at least
#: 31 minutes with nothing new (from the first read of the first to the second
#: read of the second); the slowest config measured makes about 2,000 tokens in
#: that time, so a generation that is working cannot show it. A generation with
#: no text yet never counts: reading a long prompt looks the same (GLM-5.3 full
#: read a 12,764-token prompt for 14 minutes before its first token, 2026-12-07).
JAM_INSPECTIONS = 2

#: The newest characters of each generation's thinking and answer in a report.
REPORT_TAIL_CHARS = 400
#: The repetition evidence: how often the newest REPEAT_PROBE_CHARS characters
#: occur earlier in the last REPEAT_WINDOW_CHARS of the same channel.
REPEAT_WINDOW_CHARS = 4000
REPEAT_PROBE_CHARS = 200
#: A peek or health read slower than this is reported as unanswered.
READ_TIMEOUT_S = 30

#: Peek's state for a generation still decoding (llmvp/core/peek.py).
GENERATING = "generating"


def stamp(epoch: Optional[float] = None) -> str:
    """Local time to the second, the form STATE.json's records carry."""
    return time.strftime(
        "%Y-%m-%dT%H:%M:%S", time.localtime(time.time() if epoch is None else epoch)
    )


def next_inspection_s(leg_s: float, wall_s: float) -> float:
    """The leg time of the first inspection point after ``leg_s``: the wall,
    then every INSPECT_EVERY_S past it. A resumed arm keeps its place on this
    schedule because its leg clock carries the time it had already run."""
    if leg_s < wall_s:
        return wall_s
    steps = int((leg_s - wall_s) // INSPECT_EVERY_S) + 1
    return wall_s + steps * INSPECT_EVERY_S


# ── reading the server ────────────────────────────────────────────────


def read_peek(endpoint: str, tail: int) -> list[dict]:
    """Every generation in flight (the peek query's rows), each text cut to its
    last ``tail`` characters (the ``*Chars`` fields keep the full lengths).
    Raises when the server does not answer."""
    from agent.effects.inference import _join_errors, graphql_sync
    from agent.llmvp_cli import PEEK_QUERY

    env = graphql_sync(
        endpoint,
        PEEK_QUERY,
        {"id": None, "tail": tail, "recent": False},
        timeout=READ_TIMEOUT_S,
    )
    if env.get("errors"):
        raise RuntimeError(_join_errors(env["errors"]))
    return list((env.get("data") or {}).get("peek") or [])


def read_health(endpoint: str) -> dict:
    """The server's generation progress (the agent watchdog's health query).
    Raises when the server does not answer."""
    from agent.effects.inference import (
        HEALTH_QUERY_WATCHDOG,
        _join_errors,
        graphql_sync,
    )

    env = graphql_sync(endpoint, HEALTH_QUERY_WATCHDOG, timeout=READ_TIMEOUT_S)
    if env.get("errors"):
        raise RuntimeError(_join_errors(env["errors"]))
    return dict((env.get("data") or {}).get("health") or {})


# ── the generations ───────────────────────────────────────────────────


@dataclass
class Generation:
    """One generation in flight at an inspection, from its two peeks."""

    key: str
    elapsed_s: float
    now: str  # peek's phase of the newest text: thinking, answer, none, unsplit
    thinking_chars: int
    answer_chars: int
    raw_chars: int
    # Characters added between the two reads; None = it started between them.
    grew: Optional[int]
    # Characters added since the previous inspection's second read; None = it
    # was not in flight then (or this is the arm's first inspection).
    since_prev: Optional[int]
    # Consecutive inspections at which it showed no new character (0 = it is
    # producing, or has no text yet).
    stalls: int
    # Earlier occurrences of its newest REPEAT_PROBE_CHARS characters in the
    # last REPEAT_WINDOW_CHARS of ``repeat_channel``.
    repeats: int
    repeat_channel: str
    thinking: str  # newest REPORT_TAIL_CHARS
    answer: str

    @property
    def jammed(self) -> bool:
        return self.stalls >= JAM_INSPECTIONS


def _repetition(row: dict) -> tuple[str, int]:
    """(channel, earlier occurrences of its newest REPEAT_PROBE_CHARS chars)."""
    channel = row.get("now") if row.get("now") in ("thinking", "answer") else ""
    if not channel:
        channel = "answer" if row.get("answer") else "thinking"
    text = str(row.get(channel) or "")[-REPEAT_WINDOW_CHARS:]
    if len(text) < 2 * REPEAT_PROBE_CHARS:
        return channel, 0
    probe = text[-REPEAT_PROBE_CHARS:]
    return channel, text[:-REPEAT_PROBE_CHARS].count(probe)


def observe(
    first: list[dict], second: list[dict], prev: dict[str, tuple[int, int]]
) -> tuple[list[Generation], list[str]]:
    """The generations in flight at the second read, and the keys in flight at
    the first read that were gone by the second (they ended in between).

    ``prev`` maps a key to its (raw chars, stalls) at the previous inspection.
    A generation is stalled at this inspection when it has text and added no
    character between the two reads; its stall count continues the previous
    one only when it also added nothing since that inspection. JAM_INSPECTIONS
    consecutive stalls is the jam bound."""
    before = {
        str(r.get("key")): int(r.get("rawChars") or 0)
        for r in first
        if r.get("state") == GENERATING
    }
    gens: list[Generation] = []
    for row in second:
        if row.get("state") != GENERATING:
            continue
        key = str(row.get("key"))
        raw = int(row.get("rawChars") or 0)
        grew = None if key not in before else raw - before[key]
        last = prev.get(key)
        since = None if last is None else raw - last[0]
        if raw > 0 and grew == 0:
            stalls = (last[1] if last is not None and since == 0 else 0) + 1
        else:
            stalls = 0
        channel, repeats = _repetition(row)
        gens.append(
            Generation(
                key=key,
                elapsed_s=float(row.get("elapsedSeconds") or 0.0),
                now=str(row.get("now") or ""),
                thinking_chars=int(row.get("thinkingChars") or 0),
                answer_chars=int(row.get("answerChars") or 0),
                raw_chars=raw,
                grew=grew,
                since_prev=since,
                stalls=stalls,
                repeats=repeats,
                repeat_channel=channel,
                thinking=str(row.get("thinking") or "")[-REPORT_TAIL_CHARS:],
                answer=str(row.get("answer") or "")[-REPORT_TAIL_CHARS:],
            )
        )
    seen = {g.key for g in gens}
    return gens, [k for k in before if k not in seen]


def tracks(gens: list[Generation]) -> dict[str, tuple[int, int]]:
    """What the next inspection compares against: (raw chars, stalls) a key."""
    return {g.key: (g.raw_chars, g.stalls) for g in gens}


# ── the mission ───────────────────────────────────────────────────────


def mission_evidence(work: Path, doc: dict) -> dict:
    """What the mission's own records say: ``doc`` is its mission.json; the
    history store under ``work/.agent`` gives the latest cycle, step and
    completed turn of the latest run. A store that cannot be read is reported,
    never raised."""
    goals = [g for g in (doc.get("goals") or []) if isinstance(g, dict)]
    out: dict[str, Any] = {
        "status": str(doc.get("status") or "unreadable"),
        "goals_done": sum(1 for g in goals if g.get("status") == "complete"),
        "goals_total": len(goals),
        "cycles_booked": int(doc.get("cycles_consumed") or 0),
    }
    try:
        from agent.history import reader

        agent_dir = str(work / ".agent")
        if not reader.has_history(agent_dir):
            out["history_error"] = "no history store yet"
            return out
        run_id = reader.latest_run_id(agent_dir)
        if run_id is None:
            out["history_error"] = (
                "the history store holds no run the reader can list"
                + (
                    " (the workspace path has glob characters, which "
                    "agent/history/reader.py does not escape)"
                    if glob.has_magic(agent_dir)
                    else ""
                )
            )
            return out
        events = reader.load_events(agent_dir, run_id, include_turns=False)
        cycles = [e for e in events if e.get("event_type") == "cycle_start"]
        steps = [e for e in events if e.get("event_type") in ("step_start", "step_end")]
        if cycles:
            c = cycles[-1]
            out["cycle"] = {
                "cycle": c.get("cycle"),
                "flow": c.get("flow"),
                "at": c.get("wall_time"),
            }
        if steps:
            s = steps[-1]
            out["step"] = {
                "event": s.get("event_type"),
                "flow": s.get("flow"),
                "step": s.get("step"),
                "next": s.get("resolver_decision"),
                "at": s.get("wall_time"),
            }
        turns = reader.load_turns(agent_dir, run_id, with_content=False)
        if turns:
            t = turns[-1]
            out["turn"] = {
                "flow": t.get("flow"),
                "step": t.get("step"),
                "cycle": t.get("cycle"),
                "at": t.get("wall_time"),
                "generated_tokens": t.get("generated_tokens"),
                "truncated": t.get("truncated"),
                "degenerate": t.get("degenerate"),
            }
    except Exception as exc:  # noqa: BLE001 — a report must never stop the runner
        out["history_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


# ── the inspection and its report ─────────────────────────────────────


@dataclass
class Inspection:
    """Everything one inspection read, and when the next one is."""

    n: int
    at: float  # epoch seconds, after the second read
    arm_min: int  # minutes the arm has run, every leg included
    over_min: int  # minutes past its wall
    wall: str
    next_at: float  # epoch seconds of the next inspection point
    next_arm_min: int
    generations: list[Generation] = field(default_factory=list)
    ended: list[str] = field(default_factory=list)
    peek_error: str = ""
    health: dict = field(default_factory=dict)
    health_error: str = ""
    mission: dict = field(default_factory=dict)
    files: int = 0
    newest_file: Optional[tuple[str, float]] = None  # (path in the tree, mtime)
    degen_total: int = 0
    degen_since: Optional[int] = None  # None at the arm's first inspection
    run_log_tail: str = ""

    @property
    def jammed(self) -> list[Generation]:
        return [g for g in self.generations if g.jammed]


def _dur(seconds: float) -> str:
    s = max(0, int(seconds))
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m"
    return f"{s}s"


def _clock(epoch: float) -> str:
    return time.strftime("%H:%M", time.localtime(epoch))


def _ago(iso: Any, now: float) -> str:
    """``iso`` (a history wall_time) as a local clock time and its age."""
    try:
        when = datetime.fromisoformat(str(iso))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        epoch = when.timestamp()
    except (TypeError, ValueError):
        return str(iso or "?")
    return f"{_clock(epoch)} ({_dur(now - epoch)} ago)"


def _generation_phrase(g: Generation, n: int) -> str:
    if g.jammed:
        text = (
            f"JAMMED: {g.key} showed no new character at {g.stalls} inspections "
            f"in a row ({g.raw_chars:,} chars); the runner stops this arm"
        )
    elif g.stalls:
        since = f" or since inspection {n - 1}" if g.since_prev == 0 else ""
        text = (
            f"no new character in {PEEK_GAP_S}s{since} ({g.raw_chars:,} chars, "
            f"stall {g.stalls} of {JAM_INSPECTIONS} toward the jam bound)"
        )
    elif g.raw_chars == 0:
        text = (
            f"no text yet after {_dur(g.elapsed_s)} (reading its prompt, or "
            f"stuck before its first token)"
        )
    elif g.grew is None:
        text = f"started between the two reads, {g.raw_chars:,} chars"
    else:
        since = (
            f", +{g.since_prev:,} since inspection {n - 1}"
            if g.since_prev is not None
            else ""
        )
        text = (
            f"producing: +{g.grew:,} chars in {PEEK_GAP_S}s{since} "
            f"({g.raw_chars:,} in {_dur(g.elapsed_s)})"
        )
    if g.repeats:
        text += (
            f"; the newest {REPEAT_PROBE_CHARS} chars of its {g.repeat_channel} "
            f"occur {g.repeats}x earlier in the last {REPEAT_WINDOW_CHARS:,}"
        )
    return text


def headline(insp: Inspection) -> str:
    """One line of evidence: the generations, the mission, the guards."""
    parts: list[str] = []
    if insp.peek_error:
        parts.append(f"peek unanswered ({insp.peek_error[:80]})")
    elif not insp.generations:
        parts.append(
            "no generation in flight"
            + (f" ({len(insp.ended)} ended between the reads)" if insp.ended else "")
        )
    parts += [_generation_phrase(g, insp.n) for g in insp.generations]
    m = insp.mission
    mission = f"mission {m.get('status', '?')}, goals {m.get('goals_done', 0)}/{m.get('goals_total', 0)}"
    if m.get("cycle"):
        mission += f", cycle {m['cycle'].get('cycle')} {m['cycle'].get('flow')}"
    parts.append(mission)
    if insp.degen_since:
        parts.append(
            f"{insp.degen_since} degenerate abort(s) since inspection {insp.n - 1}"
        )
    elif insp.degen_since is None and insp.degen_total:
        parts.append(f"{insp.degen_total} degenerate abort(s) in the arm")
    return "; ".join(parts)


def _section(title: str) -> str:
    return f"\n── {title} " + "─" * max(4, 66 - len(title))


def render_report(
    insp: Inspection,
    *,
    arm: str,
    league: str,
    position: str,
    run_dir: Path,
    judgements: list[dict],
    stop_grace_s: int,
) -> str:
    """The report a person reads to decide whether the arm goes on."""
    now = insp.at
    lines = [
        f"TIER ARM INSPECTION {insp.n}: {arm} (arm {position}, {league})",
        f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))} · run {run_dir.name}",
        f"the arm has run {insp.arm_min} min, {insp.over_min} past its {insp.wall} wall",
        "",
        f"HEADLINE: {headline(insp)}",
    ]

    lines.append(
        _section(f"Generations in flight (peek, two reads {PEEK_GAP_S}s apart)")
    )
    if insp.peek_error:
        lines.append(f"the server did not answer peek: {insp.peek_error}")
    elif not insp.generations:
        lines.append("none")
    for g in insp.generations:
        lines += [
            f"{g.key}  running {_dur(g.elapsed_s)}  now={g.now}",
            f"  {_generation_phrase(g, insp.n)}",
            f"  length: thinking {g.thinking_chars:,} / answer {g.answer_chars:,} "
            f"chars ({g.raw_chars:,} raw)",
            f"  [thinking, newest {REPORT_TAIL_CHARS} chars]",
            "  " + (g.thinking.replace("\n", "\n  ") if g.thinking else "(none)"),
            f"  [answer, newest {REPORT_TAIL_CHARS} chars]",
            "  " + (g.answer.replace("\n", "\n  ") if g.answer else "(none)"),
        ]
    if insp.ended:
        lines.append(f"ended between the two reads: {', '.join(insp.ended)}")

    lines.append(_section("Server health"))
    if insp.health_error:
        lines.append(f"the server did not answer health: {insp.health_error}")
    else:
        h = insp.health
        line = (
            f"phase {h.get('generationPhase', '?')} · request {h.get('requestId') or '-'}"
            f" · prompt {int(h.get('promptTokens') or 0):,} tok"
            f" · {int(h.get('tokensGenerated') or 0):,} generated"
        )
        if h.get("secondsSinceLastToken") is not None:
            line += f" · last token {h['secondsSinceLastToken']}s ago"
        if h.get("expectedEvalSeconds") is not None:
            line += f" · prompt read expected within {h['expectedEvalSeconds']}s"
        if h.get("engineActiveStreams") is not None:
            line += f" · {h['engineActiveStreams']} stream(s)"
        lines.append(line)

    m = insp.mission
    lines.append(_section("Mission"))
    lines.append(
        f"status {m.get('status', '?')} · goals {m.get('goals_done', 0)}/"
        f"{m.get('goals_total', 0)} complete · cycles booked at parks "
        f"{m.get('cycles_booked', 0)}"
    )
    if m.get("history_error"):
        lines.append(f"history: {m['history_error']}")
    if m.get("cycle"):
        c = m["cycle"]
        lines.append(
            f"in progress: cycle {c.get('cycle')}, flow {c.get('flow')}, "
            f"started {_ago(c.get('at'), now)}"
        )
    if m.get("step"):
        s = m["step"]
        nxt = f" -> {s['next']}" if s.get("next") else ""
        lines.append(
            f"last step recorded: {s.get('event')} {s.get('flow')}/{s.get('step')}"
            f"{nxt} at {_ago(s.get('at'), now)}"
        )
    if m.get("turn"):
        t = m["turn"]
        flags = [k for k in ("truncated", "degenerate") if t.get(k) is True]
        lines.append(
            f"last completed turn: {t.get('flow')}/{t.get('step')} (cycle "
            f"{t.get('cycle')}), ended {_ago(t.get('at'), now)}, "
            f"{int(t.get('generated_tokens') or 0):,} tokens"
            + (f", {' '.join(flags)}" if flags else "")
        )
    else:
        lines.append("last completed turn: none recorded in this run")
    if insp.newest_file:
        path, mtime = insp.newest_file
        lines.append(
            f"last file written: {path} at {_clock(mtime)} ({_dur(now - mtime)} ago)"
            f" · {insp.files} authored files"
        )
    else:
        lines.append("last file written: none (no authored files)")

    lines.append(_section("Guards"))
    since = (
        f", {insp.degen_since} since inspection {insp.n - 1}"
        if insp.degen_since is not None
        else ""
    )
    lines.append(f"degenerate aborts: {insp.degen_total} in the arm{since}")
    lines.append("run log, last lines:")
    lines += ["  " + ln for ln in (insp.run_log_tail or "(empty)").splitlines()]

    lines.append(_section("Judgement"))
    if insp.jammed:
        lines += [
            "JAMMED. The runner is stopping this arm: mission pause, then terminate "
            f"if it has not parked within {stop_grace_s // 60} min. Its status will "
            "read `jammed`. No answer is needed.",
        ]
    else:
        nxt = f"~{_clock(insp.next_at)} (arm minute {insp.next_arm_min})"
        lines += [
            "This arm is past its wall and keeps running until it is answered:",
            f"  ouroboros.py tier judge continue   let it run on; next inspection {nxt}",
            "  ouroboros.py tier judge stop       stop it now: mission pause, then "
            f"terminate if it has not parked within {stop_grace_s // 60} min; "
            "recorded stopped_after_inspection",
            f"No answer: it keeps running and is inspected again {nxt}.",
        ]
    lines.append(
        f"Jam bound: a generation with text that shows no new character at "
        f"{JAM_INSPECTIONS} consecutive inspections ({INSPECT_EVERY_S // 60} min "
        f"apart) is stopped by the runner as jammed."
    )
    if judgements:
        given = "; ".join(
            f"inspection {j.get('inspection')}: {j.get('answer')} ({j.get('by')}, "
            f"arm minute {j.get('arm_min')})"
            for j in judgements
        )
        lines.append(f"Answers so far: {given}")
    else:
        lines.append("Answers so far: none")
    return "\n".join(lines) + "\n"
