#!/usr/bin/env python3
"""The goal admission step (agent/goal_admission/), measured on a finished mission.

Every goal the mission added is put to the step as the proposal it was, beside the goals
as they stood then (world.py). Its verdicts are set beside a person's reading of the
same goals (reference.json), which is a reference and not the truth: ``show`` prints
every disagreement with both readings and the model's stated reason.

    P=dev/goal_admission/replay.py
    python $P plan --mission WORKSPACE/.agent --write-tps 60 --write-tps 100 [--out DIR]
    python $P reuse --mission WORKSPACE/.agent --from OLD --out DIR
    python $P run  --mission WORKSPACE/.agent --endpoint URL --label MODEL --out DIR \\
                   [--concurrency 2] [--only 90,91,150]
    python $P show --mission WORKSPACE/.agent --out DIR

The mission is only read. DIR must lie outside the repository: it holds the mission's
text and every call whole (prompt, reply, the model's thinking, token counts). ``run``
never repeats a finished call, so it can be stopped and started again; a call made with
another wording is refused, and wants a new DIR. ``plan`` loads nothing and asks nobody;
with the DIR of a run it prices only what is left, at the lengths the run has had.
``reuse`` copies the first turn's calls of an earlier run whose first prompt was the
same, so that a change of the second prompt alone asks the second turn alone.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.context_fit import estimate_tokens, serving_window  # noqa: E402
from agent.effects.inference import InferenceEffect  # noqa: E402
from agent.effects.protocol import FailureKind, InferenceResult  # noqa: E402
from agent.goal_admission import step  # noqa: E402
from agent.goal_admission.contract import (  # noqa: E402
    AddCriteria,
    New,
    Reverses,
    Same,
    Verdict,
)
from agent.goal_admission.proposal import nameable  # noqa: E402
from agent.goal_admission.step import (  # noqa: E402
    Admission,
    AdmissionFailed,
    Ask,
    EndpointFailed,
    PromptTooLarge,
    AdmissionRequest,
    Turn,
)
from agent.goal_wording import headline  # noqa: E402
from agent.persistence.models import DirectiveReport, made_by  # noqa: E402
from dev.goal_admission.world import Case, WorldError, load_cases  # noqa: E402

REFERENCE = Path(__file__).with_name("reference.json")

#: The reference's words for the four verdicts.
READINGS: dict[type, str] = {
    New: "new",
    AddCriteria: "extends",
    Same: "repeats",
    Reverses: "reverses",
}
FAILED, NOT_RUN = "failed", "not run"

# What ``plan`` takes a reply to be until a run has replies of its own: the mean of the
# mission's own model over the replay of 2026-12-31, thinking included.
NOMINATE_TOKENS = 10600
DECIDE_TOKENS = 7500
#: How fast it read the prompts of that mission's triage and planner turns.
READ_TPS = 1400
#: The goals a decision is assumed to be shown, when none were named yet.
ASSUMED_CANDIDATES = 3


class ReplayError(RuntimeError):
    """The tool cannot go on: a bad argument, or files that do not belong together."""


# ── the saved calls ───────────────────────────────────────────────────


class NotSaved(Exception):
    """A call that has not been made yet."""


class Store:
    """A run's directory: ``calls/<goal>/<turn>-<attempt>.json`` and ``run.json``."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        if self.root.is_relative_to(ROOT):
            raise ReplayError(f"{root} must lie outside the repository")

    def path(self, case: Case, request: AdmissionRequest) -> Path:
        name = f"{request.turn.value}-{request.attempt}.json"
        return self.root / "calls" / f"{case.index:03}" / name

    def saved(self, case: Case, request: AdmissionRequest) -> dict | None:
        path = self.path(case, request)
        if not path.exists():
            return None
        call = json.loads(path.read_text())
        if call["digest"] != request.digest:
            raise ReplayError(
                f"{path} was made with another wording or other settings; use a new "
                "directory"
            )
        return call

    def save(self, case: Case, request: AdmissionRequest, call: dict) -> None:
        _write(self.path(case, request), call)

    def begin(self, label: str) -> None:
        path = self.root / "run.json"
        if path.exists():
            before = json.loads(path.read_text())["label"]
            if before != label:
                raise ReplayError(f"{self.root} is a run with the label {before!r}")
            return
        _write(path, {"label": label})

    def written(self, turn: Turn) -> list[int]:
        """The tokens each saved call of ``turn`` took to write."""
        paths = self.root.glob(f"calls/*/{turn.value}-*.json")
        return [json.loads(p.read_text())["generated_tokens"] for p in paths]


def reuse(old: Store, new: Store, cases: Sequence[Case]) -> tuple[int, int]:
    """Copy the first turns of ``old`` that were asked what they would be asked now.
    Returns how many proposals were copied and how many were not."""
    new.begin(json.loads((old.root / "run.json").read_text())["label"])
    copied = 0
    for case in cases:
        request = step.nominate_request(case.proposal, case.goals)
        first = old.path(case, request)
        if not first.exists():
            continue
        if json.loads(first.read_text())["digest"] != request.digest:
            continue
        for path in first.parent.glob(f"{Turn.NOMINATE.value}-*.json"):
            target = new.path(case, request).with_name(path.name)
            _write(target, json.loads(path.read_text()))
        copied += 1
    return copied, len(cases) - copied


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    part.replace(path)


def _as_result(call: dict) -> InferenceResult:
    kind = call["failure"]
    return InferenceResult(
        text=call["reply"],
        tokens_generated=call["generated_tokens"],
        truncated=call["truncated"],
        error=kind,
        failure=FailureKind(kind) if kind else None,
    )


def _from_store(store: Store, case: Case) -> Ask:
    async def ask(request: AdmissionRequest) -> InferenceResult:
        call = store.saved(case, request)
        if call is None:
            raise NotSaved(request.turn.value)
        return _as_result(call)

    return ask


# ── run ───────────────────────────────────────────────────────────────


def _asking(store: Store, client: Any, case: Case) -> Ask:
    """Answer from the saved call, or make it and save it. A call the endpoint failed on
    is not saved: it is the server's fault and is made again by the next run."""
    live, kept = step.asker(client), _from_store(store, case)

    async def ask(request: AdmissionRequest) -> InferenceResult:
        try:
            return await kept(request)
        except NotSaved:
            pass
        started = time.monotonic()
        result = await live(request)
        if result.error and result.failure is not FailureKind.DEGENERATE:
            return result
        call = {
            "digest": request.digest,
            "goal": case.goal_id,
            "turn": request.turn.value,
            "attempt": request.attempt,
            "config": request.config_overrides,
            "seconds": round(time.monotonic() - started, 2),
            "prompt_tokens": result.prompt_tokens,
            "generated_tokens": result.generated_tokens
            or result.degenerate_tokens
            or result.tokens_generated,
            "reasoning_tokens": result.reasoning_tokens,
            "temperature_used": result.temperature,
            "truncated": result.truncated,
            "failure": result.failure.value if result.failure else None,
            "reply": result.text,
            "thinking": await client.fetch_thinking(result.request_id),
            "prompt": request.text,
        }
        store.save(case, request, call)
        return result

    return ask


async def run(
    store: Store,
    client: Any,
    cases: Sequence[Case],
    label: str,
    *,
    concurrency: int = 1,
    only: Collection[int] | None = None,
) -> None:
    """Make every call that is not saved yet, ``concurrency`` proposals at a time."""
    _, reported = await serving_window(client)
    if not reported:
        raise ReplayError("the endpoint does not answer with its window: is it up?")
    store.begin(label)
    wanted = [c for c in cases if only is None or c.index in only]
    if only is not None and len(wanted) != len(only):
        raise ReplayError("--only names a goal the mission did not add")
    seats = asyncio.Semaphore(concurrency)
    stopped = asyncio.Event()

    async def one(case: Case) -> None:
        async with seats:
            if stopped.is_set():
                return
            try:
                said = _said(await _admission(_asking(store, client, case), case))
            except BaseException:
                stopped.set()
                raise
            print(f"{case.index:03}  {said}", flush=True)

    for done in await asyncio.gather(*map(one, wanted), return_exceptions=True):
        if isinstance(done, BaseException):
            raise done


async def _admission(ask: Ask, case: Case) -> Admission | AdmissionFailed:
    try:
        return await step.admit(
            ask, case.proposal, case.goals, _reports_of(case), case.session
        )
    except AdmissionFailed as e:
        return e


def _reports_of(case: Case) -> step.ReportsOf:
    async def reports(goal_id: str) -> Sequence[DirectiveReport]:
        return case.archived[goal_id]

    return reports


def _said(got: Admission | AdmissionFailed) -> str:
    if isinstance(got, AdmissionFailed):
        return f"{FAILED} ({got})"
    named = _named(got.verdict)
    return READINGS[type(got.verdict)] + (f" {named}" if named else "")


def _named(verdict: Verdict) -> str:
    return "" if isinstance(verdict, New) else verdict.goal


# ── show ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Reading:
    reading: str
    #: Indexes of the earlier goals that would each have been a fair answer.
    goals: tuple[int, ...]
    goal_id: str


class Reference:
    def __init__(self, path: Path):
        try:
            data = json.loads(Path(path).read_text())
        except FileNotFoundError as e:
            raise ReplayError(f"{path} does not exist") from e
        self.strictness: str = data["strictness"]
        self.readings = {
            int(i): Reading(r["reading"], tuple(r.get("goals", ())), r["id"])
            for i, r in data["readings"].items()
        }

    def counts(self) -> dict[str, int]:
        return dict(Counter(r.reading for r in self.readings.values()))

    def check(self, cases: Sequence[Case]) -> None:
        """Raise unless this reads exactly the goals of ``cases``."""
        for case in cases:
            row = self.readings.get(case.index)
            if row is None or row.goal_id != case.goal_id:
                raise ReplayError(
                    f"the reference does not read goal {case.index} of this mission"
                )


@dataclass(frozen=True)
class Judged:
    """One case: the reference's reading and the step's."""

    case: Case
    reading: str
    goals: tuple[int, ...]
    got: Admission | AdmissionFailed | None

    @property
    def given(self) -> str:
        if self.got is None:
            return NOT_RUN
        if isinstance(self.got, AdmissionFailed):
            return FAILED
        return READINGS[type(self.got.verdict)]

    @property
    def agrees(self) -> bool:
        return self.given == self.reading

    def _indexes(self, ids: Collection[str]) -> list[int]:
        return [i for i, g in enumerate(self.case.goals) if g.id in ids]

    @property
    def named(self) -> int | None:
        """The index of the goal the verdict names."""
        if not isinstance(self.got, Admission) or isinstance(self.got.verdict, New):
            return None
        return self._indexes([self.got.verdict.goal])[0]

    @property
    def candidates(self) -> list[int]:
        if not isinstance(self.got, Admission):
            return []
        return self._indexes(self.got.candidates)

    @property
    def same_goal(self) -> bool | None:
        """Whether both name the same earlier goal; None when either names none."""
        if self.named is None or not self.goals:
            return None
        return self.named in self.goals


async def judge(
    store: Store, cases: Sequence[Case], reference: Reference
) -> list[Judged]:
    reference.check(cases)
    judged = []
    for case in cases:
        try:
            got = await _admission(_from_store(store, case), case)
        except NotSaved:
            got = None
        row = reference.readings[case.index]
        judged.append(Judged(case, row.reading, row.goals, got))
    return judged


def refusals(judged: Sequence[Judged]) -> dict[tuple[str, str], list[int]]:
    """The cases of each refused reply, by the verdict it gave and the cause."""
    found: dict[tuple[str, str], list[int]] = {}
    for j in judged:
        for refusal in j.got.refusals if j.got else ():
            key = (refusal.verdict or "no verdict", refusal.cause.value)
            found.setdefault(key, []).append(j.case.index)
    return found


def _share(part: int, whole: int) -> str:
    return f"{part} of {whole}" + (f" ({part / whole:.0%})" if whole else "")


def table(judged: Sequence[Judged], reference: Reference) -> str:
    """The agreement, then every disagreement with both readings."""
    asked = [j for j in judged if j.got is not None]
    names = list(READINGS.values())
    heads = [*names, FAILED]
    counts = Counter((j.reading, j.given) for j in asked)
    lines = [
        f"The reference's strictness: {reference.strictness}",
        "",
        f"{len(asked)} of {len(judged)} proposals asked about.",
        "",
        f"{'reference / step':<18}" + "".join(f"{h:>10}" for h in heads),
    ]
    for name in names:
        row = "".join(f"{counts[name, h]:>10}" for h in heads)
        lines.append(f"{name:<18}{row}")

    old = [j for j in asked if j.reading != "new"]
    new = [j for j in asked if j.reading == "new"]
    both = [j for j in asked if j.same_goal is not None]
    lost = [j for j in old if not set(j.goals) & set(j.candidates)]
    lines += [
        "",
        f"same verdict:                         "
        f"{_share(sum(j.agrees for j in asked), len(asked))}",
        f"not new, and kept from being filed:   "
        f"{_share(sum(j.given in names[1:] for j in old), len(old))}",
        f"new, and filed:                       "
        f"{_share(sum(j.agrees for j in new), len(new))}",
        f"both name a goal, and the same one:   "
        f"{_share(sum(bool(j.same_goal) for j in both), len(both))}",
        f"not new, and its goal never compared: {_share(len(lost), len(old))}",
    ]
    refused = refusals(asked)
    lines += ["", f"REPLIES REFUSED ({sum(map(len, refused.values()))}), by verdict"]
    for (verdict, cause), cases in sorted(refused.items()):
        where = ", ".join(map(str, cases))
        lines.append(f"  {verdict:<13}{cause:<23}{len(cases):>3}  in {where}")
    apart = [j for j in asked if not j.agrees or j.same_goal is False]
    lines += ["", f"DISAGREEMENTS ({len(apart)})"]
    for j in apart:
        lines += ["", *_disagreement(j)]
    return "\n".join(lines)


def _disagreement(j: Judged) -> list[str]:
    def quoted(i: int) -> str:
        return f"      {i:03} {headline(j.case.goals[i])}"

    p = j.case.proposal
    lines = [
        f"{j.case.index:03} {p.description.splitlines()[0]}",
        f"    filed by the {made_by(p.origin, p.round, p.at)}",
        f"    reference: {j.reading}",
        *map(quoted, j.goals),
    ]
    if isinstance(j.got, AdmissionFailed):
        return [*lines, f"    step: {FAILED}, {j.got}"]
    verdict = j.got.verdict
    lines.append(f"    step: {j.given}")
    if j.named is not None:
        lines.append(quoted(j.named))
    for field, said in verdict.model_dump(exclude={"verdict", "goal"}).items():
        lines.append(f"      {field}: {said if said is not None else 'none'}")
    lines.append(f"      compared with: {', '.join(map(str, j.candidates))}")
    return lines


# ── plan ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Price:
    calls: int
    read: int
    written: int
    #: The largest prompt, in tokens.
    largest: int

    def seconds(self, write_tps: float, read_tps: float) -> float:
        return self.written / write_tps + self.read / read_tps


def price(
    cases: Sequence[Case],
    reference: Reference,
    store: Store | None,
    *,
    nominate_tokens: int,
    decide_tokens: int,
) -> Price:
    """The calls not yet saved, each asked once. The prompts are the real ones; where a
    case's candidates are not known, the reference's goals stand in for them, filled up
    with the latest goals. The length of a reply is the run's median, or assumed."""
    reference.check(cases)
    length = {Turn.NOMINATE: nominate_tokens, Turn.DECIDE: decide_tokens}
    for turn in Turn:
        if store and (had := store.written(turn)):
            length[turn] = round(statistics.median(had))
    prompts, written = [], 0
    for case in cases:
        for request in _expected(case, reference):
            if store and _any_saved(store, case, request.turn):
                continue
            prompts.append(estimate_tokens(request.text))
            written += length[request.turn]
    return Price(len(prompts), sum(prompts), written, max(prompts, default=0))


def _any_saved(store: Store, case: Case, turn: Turn) -> bool:
    return any(store.root.glob(f"calls/{case.index:03}/{turn.value}-*.json"))


def _expected(case: Case, reference: Reference) -> list[AdmissionRequest]:
    can = nameable(case.goals)
    likely = [case.goals[i] for i in reference.readings[case.index].goals]
    for goal in reversed(can):
        if len(likely) >= ASSUMED_CANDIDATES:
            break
        if goal not in likely:
            likely.append(goal)
    return [
        step.nominate_request(case.proposal, case.goals),
        step.decide_request(case.proposal, likely, case.archived, case.session),
    ]


def _plan_text(p: Price, write: Sequence[float], read_tps: float) -> str:
    lines = [
        f"{p.calls} calls to make, each proposal two; one more for each refused reply.",
        f"to read:  {p.read:,} tokens (estimated from the real prompts), the longest "
        f"prompt {p.largest:,}",
        f"to write: {p.written:,} tokens (assumed until a run has replies)",
        f"reading at {read_tps:g} tokens a second:",
    ]
    for tps in write:
        minutes = p.seconds(tps, read_tps) / 60
        lines.append(
            f"  writing at {tps:g} a second: {minutes:,.0f} minutes, one call at a time"
        )
    return "\n".join(lines)


# ── the command line ──────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, help: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help)
        p.add_argument(
            "--mission", type=Path, required=True, help="its .agent directory"
        )
        p.add_argument("--reference", type=Path, default=REFERENCE)
        return p

    p = command("plan", "print the calls and what they would cost")
    p.add_argument("--write-tps", type=_positive(float), action="append", required=True)
    p.add_argument("--read-tps", type=_positive(float), default=READ_TPS)
    p.add_argument("--nominate-tokens", type=_positive(int), default=NOMINATE_TOKENS)
    p.add_argument("--decide-tokens", type=_positive(int), default=DECIDE_TOKENS)
    p.add_argument("--out", type=Path, help="a run whose saved calls are not priced")

    p = command("reuse", "copy the first turns of a run that asked them the same")
    p.add_argument("--from", dest="old", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    p = command("run", "make the calls that are not saved yet")
    p.add_argument("--endpoint", required=True, help="LLMVP's GraphQL URL")
    p.add_argument("--label", required=True, help="the model's name in the results")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--concurrency", type=_positive(int), default=1)
    p.add_argument("--only", type=_indexes, help="goals to ask about: 90,91,150")

    p = command("show", "print the agreement and every disagreement")
    p.add_argument("--out", type=Path, required=True)
    return ap


def _positive(kind: type) -> Any:
    def read(text: str) -> Any:
        value = kind(text)
        if value <= 0:
            raise argparse.ArgumentTypeError(f"{text} is not above zero")
        return value

    return read


def _indexes(text: str) -> set[int]:
    return {int(part) for part in text.split(",")}


async def _run_command(args: argparse.Namespace, cases: Sequence[Case]) -> None:
    client = InferenceEffect(endpoint=args.endpoint)
    try:
        await run(
            Store(args.out),
            client,
            cases,
            args.label,
            concurrency=args.concurrency,
            only=args.only,
        )
    finally:
        await client.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cases = load_cases(args.mission)
        reference = Reference(args.reference)
        if args.command == "plan":
            cost = price(
                cases,
                reference,
                Store(args.out) if args.out else None,
                nominate_tokens=args.nominate_tokens,
                decide_tokens=args.decide_tokens,
            )
            print(_plan_text(cost, args.write_tps, args.read_tps))
        elif args.command == "reuse":
            copied, not_copied = reuse(Store(args.old), Store(args.out), cases)
            print(
                f"{copied} first turns copied; {not_copied} to be asked, as their "
                "prompt is another or was never asked."
            )
        elif args.command == "run":
            asyncio.run(_run_command(args, cases))
        else:
            print(
                table(asyncio.run(judge(Store(args.out), cases, reference)), reference)
            )
    except (ReplayError, WorldError, EndpointFailed, PromptTooLarge) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
