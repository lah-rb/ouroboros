#!/usr/bin/env python3
"""The data files an author writes from each arrangement of design and content.

routes.py measures briefs and designs. Nobody meets those: a user meets the data file
that an author wrote from them. This tool takes the saved designs, briefs and concepts of
a routes.py run, has the same model write every data file of each arrangement with
production's own prompt for one file, and measures the files.

THE ARRANGEMENTS of a cell (model, objective, sample):

    today, route_a, route_a2, route_c   the arm's design; the arm's briefs stand where
                                        production puts a brief
    route_b                             the design built on the concept; the concept
                                        stands where the brief stands
    route_b_framed                      the same design and concept under a new frame
                                        (texts.ROUTE_B_FRAME)

A brief stands twice in production's prompt: in the file's directive ("Create X with
content: ...") and in the content canon among the design decisions. In route_b the
concept takes both places of the file being written and is not repeated for the other
data files. The frame replaces the canon; its file has the directive production gives a
file without a brief, so the concept stands once.

THE FILTER of route_b_framed. A concept is prose, so a declined idea cannot be cut out
of it by code. The design's ``concept_decisions`` are read instead, and every declined
idea is listed, with its reason, as not part of the design. A design whose list cannot be
read has no route_b_framed: it is reported and left out.

WHAT DIFFERS FROM A MISSION, in every arrangement alike:
  - Data files only, in the order the structural sweep creates them; each one sees the
    data files before it, as there. The code files, which would come first, are not
    written; a data file's prompt does not show code.
  - One round for a file. The turn's own retries are made; a mission would ask for a
    file that is still missing again, in a later round.
  - A mission normally writes all files in one batch first. This is the prompt for a
    file written on its own.

    P=dev/content_brief/authored.py
    python $P plan  --from RUN --out DIR --label MODEL [--arrangement NAME ...]
    python $P run   --from RUN --out DIR --label MODEL --endpoint URL [--concurrency 2]
                    [--author SERVED_NAME] [--max-tokens N]
    python $P show  --from RUN --out DIR
    python $P pairs --from RUN --out DIR --pack PACK --key KEY.json --seed 1 \\
                    [--audit file | cell] [--arrangement NAME ...]
    python $P tally --key KEY.json --verdicts PACK/verdicts

RUN is routes.py's directory and is only read. DIR is this tool's own, outside the
repository; one DIR takes both models. ``run`` never repeats a finished call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import paths, runtime  # noqa: E402
from agent.actions.mission_actions import (  # noqa: E402
    _get_sweep_files,
    data_file_directive,
)
from agent.data_trace import parse_data  # noqa: E402
from agent.effects.inference import InferenceEffect  # noqa: E402
from agent.effort import reasoning_off  # noqa: E402
from agent.loader import load_compiled  # noqa: E402
from agent.markdown_fence import parse_file_blocks  # noqa: E402
from agent.persistence.models import MissionState  # noqa: E402
from agent.projections import project_file_context  # noqa: E402
from agent.reasoning_router import resolve_effort  # noqa: E402
from dev.content_brief import measures  # noqa: E402
from dev.content_brief.routes import (  # noqa: E402
    ARM_STEPS,
    CHARS_PER_TOKEN,
    Arm,
    Cell,
    ConceptDecision,
    Decision,
    NotAskable,
    Outcome,
    Request,
    RouteError,
    Runner,
    Step,
    Store,
    _checked_name,
    _positive,
    data_files_of,
    design_text,
    design_view,
    make_call,
    planned_mission,
    read_arm,
    reply_of,
    write_json,
)
from dev.content_brief.texts import (  # noqa: E402
    ROUTE_B_FRAME,
    ROUTE_B_FRAME_DECLINED,
    fill,
)

FLOW = "create"
AUTHOR_STEP = "generate_content"


class Arrangement(str, Enum):
    TODAY = "today"
    ROUTE_A = "route_a"
    ROUTE_A2 = "route_a2"
    ROUTE_B = "route_b"
    ROUTE_C = "route_c"
    ROUTE_B_FRAMED = "route_b_framed"


#: The arm of the first run whose design and content an arrangement is made of.
SOURCE_ARM = {
    Arrangement.TODAY: Arm.TODAY,
    Arrangement.ROUTE_A: Arm.ROUTE_A,
    Arrangement.ROUTE_A2: Arm.ROUTE_A2,
    Arrangement.ROUTE_B: Arm.ROUTE_B,
    Arrangement.ROUTE_C: Arm.ROUTE_C,
    Arrangement.ROUTE_B_FRAMED: Arm.ROUTE_B,
}


# ── What the author is asked ──────────────────────────────────────────


@dataclass(frozen=True)
class Arranged:
    """One arrangement of one cell: the mission after planning, the data files in the
    order they are created, and the content that goes with the design."""

    arrangement: Arrangement
    mission: MissionState
    files: list[str]
    #: Each file's brief; empty for an arrangement that has the concept instead.
    briefs: dict[str, str]
    concept: str
    #: The design's account of the concept; empty for a design built without one.
    decisions: list[ConceptDecision]


async def arrange(source: Store, cell: Cell, arrangement: Arrangement) -> Arranged:
    """Raises NotAskable when the first run left nothing to write from."""
    arm = SOURCE_ARM[arrangement]
    reading = await read_arm(source, cell, arm)
    if reading.unusable:
        raise NotAskable(reading.unusable)
    if arrangement is Arrangement.ROUTE_B_FRAMED and reading.decisions is None:
        raise NotAskable("the design has no readable concept_decisions")
    design = source.call(cell, ARM_STEPS[arm][0])
    mission = await planned_mission(source.objective(cell.objective), design["reply"])
    wanted = {f["file_path"] for f in data_files_of(mission.architecture)}
    files = [f for f in _get_sweep_files(mission.architecture) if f in wanted]
    if not files:
        raise NotAskable("the design has no data file to write")
    return Arranged(
        arrangement,
        mission,
        files,
        reading.brief.briefs if reading.brief else {},
        "" if reading.brief else reading.content,
        reading.decisions or [],
    )


def framed_canon(concept: str, decisions: list[ConceptDecision], file: str) -> str:
    """The new frame for one file: the concept, and by code what of it was declined."""
    ideas = [
        f"- {d.idea} ({d.reason})" for d in decisions if d.decision is Decision.DECLINED
    ]
    declined = fill(ROUTE_B_FRAME_DECLINED, IDEAS="\n".join(ideas)) if ideas else ""
    return fill(ROUTE_B_FRAME, FILE=file, DECLINED=declined, CONCEPT=concept)


def frame(arranged: Arranged, file: str) -> str:
    return framed_canon(arranged.concept, arranged.decisions, file)


def author_request(arranged: Arranged, file: str, workspace: str) -> Request:
    """The create flow's call for one file, as runtime._execute_turn_inference makes it
    (a test holds the two equal), with ``workspace`` holding the files already there."""
    framed = arranged.arrangement is Arrangement.ROUTE_B_FRAMED
    mission = arranged.mission.model_copy(deep=True)
    mission.config.working_directory = workspace
    shapes = mission.architecture.data_shapes
    for shape in shapes:
        shape.content_brief = arranged.briefs.get(shape.file, "")
        if shape.file == file and not arranged.briefs and not framed:
            shape.content_brief = arranged.concept
    shape = next(s for s in shapes if s.file == file)
    inputs = {
        "mission_id": mission.id,
        "goal_id": "",
        "target_file_path": file,
        "flow_directive": data_file_directive(
            file, shape.consumed_by, shape.content_brief
        ),
        "file_context": project_file_context(mission, {"target_file": file}),
    }
    flow = load_compiled(paths.flows_dir())[FLOW]
    step = flow.steps[AUTHOR_STEP]
    step_input = runtime._build_step_input(step, AUTHOR_STEP, flow, {}, inputs)
    spaces = runtime._namespaces(
        inputs, dict(step_input.context), flow.flow, AUTHOR_STEP
    )
    runtime._run_step_pre_compute(step, step_input, spaces)
    if framed:
        # No shape has a brief here, so what production renders is the notes alone.
        notes = spaces["context"]["design_canon"]
        parts = [notes, frame(arranged, file)]
        spaces["context"]["design_canon"] = "\n\n".join(p for p in parts if p)
    prompt = runtime.render_turn_prompt(step.turn, spaces)
    if "(Not shown, being over one read's share" in prompt:
        raise RouteError(f"{file}: a brief is too long to be shown whole")
    config = {**flow.defaults.config, **step.turn.config}
    overrides = {k: config[k] for k in runtime._SAMPLING_KEYS if k in config}
    effort = resolve_effort(AUTHOR_STEP, config)
    if effort is not None:
        overrides["effort"] = effort
    return Request(prompt, overrides)


def _turn_tries() -> int:
    return load_compiled(paths.flows_dir())[FLOW].steps[AUTHOR_STEP].turn.retries + 1


def file_in(reply: str, file: str) -> str | None:
    """The file the write step would put at ``file``; None when the reply has none."""
    return dict(parse_file_blocks(reply, fallback_path=file)).get(file)


# ── The saved files ───────────────────────────────────────────────────


class FileKey(NamedTuple):
    arrangement: Arrangement
    file: str


class AuthoredStore(Store):
    """calls/<label>/<objective>/s<k>/<arrangement>/<file, '/' as '__'>.json"""

    def call_path(self, cell: Cell, step: FileKey) -> Path:
        where = self.root / "calls" / cell.label / cell.objective / f"s{cell.sample}"
        name = step.file.replace("/", "__")
        return where / step.arrangement.value / f"{name}.json"


def _put(workspace: str, file: str, content: str) -> None:
    root = Path(workspace).resolve()
    path = (root / file).resolve()
    if not path.is_relative_to(root):
        raise RouteError(f"the design puts a data file outside the project: {file}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


async def make_file_call(
    client: Any, what: str, request: Request, bound: int | None = None
) -> dict:
    """The author's call with the turn's retries: an empty reply is asked again, one cut
    at the token limit or ended as degenerate is not.

    ``bound``: the run's limit on a reply's tokens, for a server whose seats share one
    pool: there a stream reserves all it may write, and a reply without a limit keeps
    every other seat waiting. It is no part of the request, since a reply it did not
    cut is the reply the request gets. One it did cut is no reply: the run stops."""
    asked = request
    if bound is not None:
        limited = {**request.config_overrides, "max_tokens": bound}
        asked = replace(request, config_overrides=limited)
    attempts: list[dict] = []
    for _ in range(_turn_tries()):
        made = await make_call(client, what, asked, 1)
        attempts += made["attempts"]
        if bound is not None and attempts[-1]["truncated"]:
            raise RouteError(
                f"the {what} reply reached the run's bound of {bound:,} tokens: "
                "run again with a larger --max-tokens, or with none"
            )
        if made["reply"].strip():
            return {**made, "attempts": attempts}
        if attempts[-1]["truncated"] or attempts[-1]["degenerate_reason"]:
            break
    return {"outcome": Outcome.BARREN.value, "reply": "", "attempts": attempts}


class AuthorRunner(Runner):
    """Writes the files a directory does not hold yet, one arrangement after another."""

    def __init__(
        self,
        source: Store,
        store: AuthoredStore,
        client: Any,
        arrangements: Sequence[Arrangement],
        concurrency: int,
        bound: int | None = None,
    ) -> None:
        super().__init__(store, client, concurrency)
        self.source = source
        self.arrangements = arrangements
        self.bound = bound

    async def _file_call(self, cell: Cell, key: FileKey, request: Request) -> dict:
        saved = self.store.finished(cell, key, request)
        if saved is not None:
            return saved
        what = f"{key.arrangement.value} {key.file}"
        made = await make_file_call(self.client, what, request, self.bound)
        saved = {
            **asdict(cell),
            "arrangement": key.arrangement.value,
            "file": key.file,
            "digest": request.digest,
            "request": asdict(request),
            "concurrency": self.concurrency,
            "bound": self.bound,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            **made,
        }
        write_json(self.store.call_path(cell, key), saved)
        last = saved["attempts"][-1]
        print(
            f"{cell} {what}: {saved['outcome']}, {last['reasoning_tokens']:,} + "
            f"{last['answer_tokens']:,} tokens, {last['seconds']:.0f} s",
            flush=True,
        )
        return saved

    async def _cell(self, cell: Cell) -> None:
        for arrangement in self.arrangements:
            try:
                arranged = await arrange(self.source, cell, arrangement)
            except NotAskable as e:
                print(f"{cell} {arrangement.value}: not asked: {e}", flush=True)
                continue
            with tempfile.TemporaryDirectory() as workspace:
                for file in arranged.files:
                    request = author_request(arranged, file, workspace)
                    key = FileKey(arrangement, file)
                    saved = await self._file_call(cell, key, request)
                    content = file_in(reply_of(saved) or "", file)
                    if content is not None:
                        _put(workspace, file, content)


def cells_of(source: Store, label: str) -> list[Cell]:
    source.served_model(label)
    cells = [c for c in source.cells() if c.label == label]
    return sorted(cells, key=lambda c: (c.sample, c.objective))


async def run(
    source: Store,
    store: AuthoredStore,
    client: Any,
    label: str,
    arrangements: Sequence[Arrangement],
    concurrency: int = 1,
    author: str | None = None,
    bound: int | None = None,
) -> None:
    """``bound``: see make_file_call. ``author``: the served name of the model that is to write the files, when it is
    not the serving that made the designs (the same model on another machine or in
    another quantisation). The endpoint must serve exactly that, and the files' store
    records it; one label's files come from one serving."""
    if reasoning_off():
        raise RouteError("OURO_REASONING_OFF is set: no call would carry its effort")
    cells = cells_of(source, label)
    served, wrote = await client.active_model(), source.served_model(label)
    if author is not None and served != author:
        raise RouteError(f"the endpoint serves {served!r}; the run names {author!r}")
    if author is None and served != wrote:
        raise RouteError(
            f"the endpoint serves {served!r}; {label!r} was designed by {wrote!r}"
            " (--author names another serving of the same model)"
        )
    store.put_model(label, served)
    runner = AuthorRunner(source, store, client, arrangements, concurrency, bound)
    await runner.run(cells)


# ── Reading the files back ────────────────────────────────────────────


@dataclass(frozen=True)
class AuthoredReading:
    """The files of one arrangement of one cell, and why any of them is missing."""

    arranged: Arranged
    files: dict[str, str]
    missing: dict[str, str]


async def read_files(
    source: Store, store: AuthoredStore, cell: Cell, arrangement: Arrangement
) -> AuthoredReading:
    """Raises NotAskable as ``arrange`` does, and RouteError when a call is not made."""
    arranged = await arrange(source, cell, arrangement)
    files, missing = {}, {}
    for file in arranged.files:
        call = store.call(cell, FileKey(arrangement, file))
        if call is None:
            raise RouteError(
                f"{cell} has no {arrangement.value} {file} yet; finish `run` first"
            )
        reply = reply_of(call)
        content = file_in(reply or "", file)
        if reply is None:
            missing[file] = "the author wrote nothing"
        elif content is None:
            missing[file] = "the reply holds no such file"
        else:
            files[file] = content
    return AuthoredReading(arranged, files, missing)


# ── show ──────────────────────────────────────────────────────────────

BLIND_SPOTS = """\
What code can tell of a file, and what it cannot:
  parses        by the file's extension. A file that parses may still hold nonsense.
  structure     key by key against the design's one example: keys that entries lack, keys
                it does not have, values of another kind. It cannot tell an optional key
                from a forgotten one, nor always a map whose keys are free from one whose
                keys are fixed; a rule that stands only in the structure's prose is not
                checked.
  identifiers   those of the example, letter for letter: kept, perhaps respelt (a new one
                resembles it) or gone. A gone one may be a sample entry that was rightly
                left out. For the whole arrangement: identifiers written with "_" in the
                design's modules, state and notes that no file has; many are names of
                code, which a data file does not need.
  declined      a declined idea's own names in the file. An idea with no name of its own
                (most are a behaviour) cannot be looked for, and neither can one retold
                in other words.
  size          entries that have a name, and words in values. More is not better."""


def file_measures(arranged: Arranged, file: str, content: str) -> dict:
    """The measures of one written file; ``error`` alone when it does not parse."""
    data, error = parse_data(Path(file).suffix.lstrip(".").lower(), content)
    if not error and not isinstance(data, (dict, list)):
        error = f"it holds {type(data).__name__}, not a map or a list"
    if error:
        return {"error": " ".join(error.split())}
    arch = arranged.mission.architecture
    example_text = next(s.example for s in arch.data_shapes if s.file == file)
    example = measures._parsed(example_text) if example_text.strip() else None
    comparable = isinstance(example, (dict, list))
    by_decision = {
        decision: [d.idea for d in arranged.decisions if d.decision is decision]
        for decision in Decision
    }
    found, blind = measures.declined_in(
        by_decision[Decision.DECLINED],
        [*by_decision[Decision.KEPT], design_text(arch)],
        content,
    )
    return {
        "error": "",
        "shape": measures.shape_differences(example, data) if comparable else None,
        "ids": measures.identifier_use(example, data) if comparable else None,
        "declined": found,
        "not_looked_for": blind,
        "entries": measures.entry_count(data),
        "words": measures.text_words(data),
    }


def prose_identifiers(arranged: Arranged) -> set[str]:
    """The identifiers with an underscore that the design's prose names and that are
    neither its code's nor its data's keys."""
    names = measures.design_names(design_view(arranged.mission.architecture)).names
    return {n for n in names if "_" in n and not n.endswith(("_id", "_ids"))}


def _listed(values: Any) -> str:
    return ", ".join(str(v) for v in values) or "-"


def _file_lines(file: str, m: dict) -> list[str]:
    if m["error"]:
        return [f"      {file}: DOES NOT PARSE: {m['error']}"]
    lines = [f"      {file}: {m['entries']} entries, {m['words']} words"]
    shape, ids = m["shape"], m["ids"]
    if shape is None:
        lines.append(
            "         the design's example is not data; structure not compared"
        )
    else:
        lacking = [f"{k} ({n} of {of})" for k, (n, of) in shape.lacking.items()]
        kinds = [f"{k}: {a} -> {b}" for k, (a, b) in shape.kinds.items()]
        for what, values in (
            ("keys lacking", lacking),
            ("keys added", list(shape.added)),
            ("another kind", kinds),
        ):
            if values:
                lines.append(f"         {what}: {_listed(values)}")
        respelt = [f"{a} -> {b}" for a, b in ids.renamed]
        lines.append(
            f"         identifiers kept {len(ids.kept)}, perhaps respelt:"
            f" {_listed(respelt)}; gone: {_listed(ids.dropped)}"
        )
    for idea, names in m["declined"].items():
        lines.append(f"         declined, but named: {_listed(names)} ({idea})")
    return lines


def _who_wrote(source: Store, store: AuthoredStore) -> list[str]:
    """For each label, the serving that made the designs and the one that wrote the
    files: they differ when a run named its author."""
    lines = []
    for label in sorted({cell.label for cell in store.cells()}):
        designed, wrote = source.served_model(label), store.served_model(label)
        lines.append(
            f"{label}: designs by {designed}, files by "
            + (
                "the same serving"
                if wrote == designed
                else f"{wrote} (ANOTHER SERVING)"
            )
        )
    return lines


async def show(source: Store, store: AuthoredStore) -> str:
    lines = [BLIND_SPOTS, "", *_who_wrote(source, store)]
    totals: dict[tuple[str, Arrangement], list[dict]] = {}
    for cell in store.cells():
        lines += ["", f"== {cell}"]
        for arrangement in Arrangement:
            head = f"   [{arrangement.value}]"
            try:
                reading = await read_files(source, store, cell, arrangement)
            except (NotAskable, RouteError) as e:
                lines.append(f"{head} not measured: {e}")
                continue
            lines.append(head)
            rows = totals.setdefault((cell.label, arrangement), [])
            for file, why in reading.missing.items():
                lines.append(f"      {file}: MISSING: {why}")
                rows.append({"error": why})
            for file, content in reading.files.items():
                m = file_measures(reading.arranged, file, content)
                lines += _file_lines(file, m)
                rows.append(m)
            whole = "\n".join(reading.files.values())
            gone = measures.only_in(prose_identifiers(reading.arranged), whole)
            lines.append(f"      in the design's prose, in no file: {_listed(gone)}")
            declined = [
                d.idea
                for d in reading.arranged.decisions
                if d.decision is Decision.DECLINED
            ]
            kept = [
                d.idea
                for d in reading.arranged.decisions
                if d.decision is Decision.KEPT
            ]
            text = design_text(reading.arranged.mission.architecture)
            blind = measures.declined_in(declined, [*kept, text], "")[1]
            if blind:
                lines.append(f"      declined, cannot be looked for: {_listed(blind)}")
    lines += [
        "",
        "== Totals",
        "   model / arrangement: files that parse, files whose entries have all of the "
        "example's keys and no other,",
        "   example identifiers kept / perhaps respelt / gone, declined ideas named; a "
        "file's mean entries and words",
    ]
    rank = {a: n for n, a in enumerate(Arrangement)}
    for (label, arrangement), rows in sorted(
        totals.items(), key=lambda i: (i[0][0], rank[i[0][1]])
    ):
        good = [r for r in rows if not r["error"]]
        shaped = [r for r in good if r["shape"] is not None]
        exact = [r for r in shaped if not (r["shape"].lacking or r["shape"].added)]
        ids = [
            sum(len(getattr(r["ids"], what)) for r in shaped)
            for what in ("kept", "renamed", "dropped")
        ]
        line = (
            f"   {label} {arrangement.value:14} {len(good)} of {len(rows)} parse,"
            f" {len(exact)} of {len(shaped)} keep the keys,"
            f" {ids[0]} / {ids[1]} / {ids[2]},"
            f" {sum(len(r['declined']) for r in good)} declined"
        )
        if good:
            line += (
                f"; {statistics.mean(r['entries'] for r in good):.1f} entries,"
                f" {statistics.mean(r['words'] for r in good):.0f} words"
            )
        lines.append(line)
    return "\n".join(lines)


# ── plan ──────────────────────────────────────────────────────────────

#: The tokens of one written data file, without reasoning. The one measured is the
#: world file of the December tier run of Qwen 3.8: 16,263 characters, some 5,000 tokens,
#: for a design with a single data file. The stored designs have about two on average.
FILE_TOKENS = 2_500


@dataclass(frozen=True)
class Speeds:
    """Tokens a second as the first run measured them. ``two_seats`` is what two calls at
    a time wrote together, over the time either was running; None if it never ran so."""

    read: float | None
    write: float | None
    two_seats: float | None


def measured_speeds(calls: list[dict]) -> Speeds:
    attempts = [a for c in calls for a in c["attempts"]]
    timed = [a for a in attempts if a["decode_ms"]]
    # A prompt with a shared head is read from the cache in part, so its speed is not
    # one; the calls that read a design in one piece give the lowest figures.
    reads = [
        a["prompt_tokens"] / a["prefill_ms"] * 1000
        for c in calls
        if c.get("step")
        in (
            Step.QUALIFIED_BRIEF.value,
            Step.FIXED_ID_BRIEF.value,
            Step.RECONCILED_BRIEF.value,
        )
        for a in c["attempts"]
        if a["prefill_ms"]
    ]
    spans, written = [], 0
    for c in calls:
        if c["concurrency"] == 2:
            end = datetime.strptime(c["saved_at"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
            spans.append((end - sum(a["seconds"] for a in c["attempts"]), end))
            written += sum(a["generated_tokens"] for a in c["attempts"])
    busy, last = 0.0, 0.0
    for start, end in sorted(spans):
        busy += max(0.0, end - max(start, last))
        last = max(last, end)
    return Speeds(
        statistics.median(reads) if reads else None,
        (
            sum(a["generated_tokens"] for a in timed)
            / sum(a["decode_ms"] for a in timed)
            * 1000
            if timed
            else None
        ),
        written / busy if busy else None,
    )


def _all_calls(store: Store, label: str) -> list[dict]:
    where = store.root / "calls" / label
    return [json.loads(p.read_text()) for p in sorted(where.rglob("*.json"))]


async def plan(
    source: Store,
    store: AuthoredStore,
    label: str,
    arrangements: Sequence[Arrangement],
    file_tokens: int,
) -> str:
    first = _all_calls(source, label)
    speeds = measured_speeds(first)
    if speeds.write is None:
        raise RouteError(f"the saved calls of {label!r} hold no writing speed")
    own = _all_calls(store, label)
    if own:
        each = statistics.mean(
            sum(a["generated_tokens"] for a in c["attempts"]) for c in own
        )
        basis = f"the mean of this model's {len(own)} saved files"
    else:
        designs = [
            a for c in first if c["step"] == Step.DESIGN.value for a in c["attempts"]
        ]
        ratio = sum(a["generated_tokens"] for a in designs) / max(
            1, sum(a["answer_tokens"] for a in designs)
        )
        each = file_tokens * ratio
        basis = (
            f"ASSUMED: {file_tokens:,} for the file, and reasoning in the proportion of"
            f" this model's designs (x {ratio:.1f}; those ran at effort 100, this at 75)"
        )
    calls: Counter = Counter()
    read: Counter = Counter()
    held: Counter = Counter()
    left_out = []
    for cell in cells_of(source, label):
        for arrangement in arrangements:
            try:
                arranged = await arrange(source, cell, arrangement)
            except NotAskable as e:
                left_out.append(f"  not asked: {cell} {arrangement.value}: {e}")
                continue
            with tempfile.TemporaryDirectory() as workspace:
                unwritten = 0
                for file in arranged.files:
                    request = author_request(arranged, file, workspace)
                    key = FileKey(arrangement, file)
                    # After a file that is not written yet the prompt is not final.
                    if unwritten:
                        saved = store.call(cell, key)
                    else:
                        saved = store.finished(cell, key, request)
                    if saved is not None:
                        held[arrangement] += 1
                        content = file_in(reply_of(saved) or "", file)
                        if content is not None:
                            _put(workspace, file, content)
                        continue
                    calls[arrangement] += 1
                    # An earlier data file stands in the prompt twice.
                    read[arrangement] += len(request.text) / CHARS_PER_TOKEN
                    read[arrangement] += 2 * unwritten * file_tokens
                    unwritten += 1
    lines = [f"{label}, served as {source.served_model(label)}"]
    for a in arrangements:
        lines.append(
            f"  {a.value:14} {calls[a]:3} calls  reads ~{read[a]:9,.0f}"
            f"  writes ~{calls[a] * each:9,.0f}"
            + (f"  ({held[a]} saved)" if held[a] else "")
        )
    lines += left_out
    n, reading = calls.total(), read.total()
    writing = n * each
    lines += [
        f"  {n} calls, ~{reading:,.0f} tokens to read, ~{writing:,.0f} to write",
        f"  a call writes {each:,.0f} tokens: {basis}",
    ]
    read_seconds = reading / speeds.read if speeds.read else 0.0
    said = f"reading at {speeds.read:,.0f}" if speeds.read else "reading NOT counted"
    one = (read_seconds + writing / speeds.write) / 60
    lines.append(
        f"  one seat: {one:,.0f} min (writing at {speeds.write:.1f} tok/s, {said})"
    )
    if speeds.two_seats is None:
        lines.append(
            f"  two seats: not measured for this model; between {one / 2:,.0f} min (each"
            f" seat as fast as one alone) and {one:,.0f} min (no gain)"
        )
    else:
        two = writing / speeds.two_seats / 60
        lines.append(
            f"  two seats: {two:,.0f} min (the two together wrote"
            f" {speeds.two_seats:.1f} tok/s in the first run, reading included)"
        )
    return "\n".join(lines)


# ── Command line ──────────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    count = _positive(int)

    def command(name: str, help: str, model: bool = False):
        p = sub.add_parser(name, help=help)
        p.add_argument(
            "--from", dest="source", type=Path, required=True, help="routes.py's run"
        )
        p.add_argument("--out", type=Path, required=True, help="the files' directory")
        if model:
            p.add_argument("--label", required=True, help="the model's name in the run")
        return p

    def arrangements(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--arrangement",
            type=Arrangement,
            action="append",
            choices=list(Arrangement),
            help="only this one; may be given more than once (default: all)",
        )

    p = command("plan", "print the calls a run would make and their price", model=True)
    arrangements(p)
    p.add_argument("--file-tokens", type=count, default=FILE_TOKENS)
    p = command("run", "write the files that are not saved yet", model=True)
    arrangements(p)
    p.add_argument("--endpoint", required=True, help="LLMVP's GraphQL URL")
    p.add_argument("--concurrency", type=count, default=1, help="cells at a time")
    p.add_argument(
        "--author",
        help="the served name that writes the files, when it is another serving of "
        "the designs' model; recorded with the files",
    )
    p.add_argument(
        "--max-tokens",
        type=count,
        help="a limit on each reply, for seats that share one pool; a reply that "
        "reaches it stops the run and is not saved",
    )
    command("show", "print what code can measure of the files")
    p = command("pairs", "write the blind reading pack and its key")
    arrangements(p)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True, help="outside the pack")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--audit",
        choices=("file", "cell"),
        default="file",
        help="one audit for each file, or one for all files of an arrangement's sample",
    )
    p = sub.add_parser("tally", help="count the verdicts of a pack")
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--verdicts", type=Path, required=True)
    return ap


async def _run_command(args: argparse.Namespace, *where: Any) -> None:
    client = InferenceEffect(endpoint=args.endpoint)
    try:
        await run(
            *where,
            client,
            args.label,
            args.arrangement,
            args.concurrency,
            args.author,
            args.max_tokens,
        )
    finally:
        await client.close()


def _command(args: argparse.Namespace) -> str:
    from dev.content_brief import authored_pack

    if args.command == "tally":
        return authored_pack.tally(args.key, args.verdicts)
    source, store = Store(args.source), AuthoredStore(args.out)
    if source.root == store.root:
        raise RouteError("--out is the first run's directory, which is only read")
    if args.command == "show":
        return asyncio.run(show(source, store))
    if args.command == "pairs":
        return asyncio.run(
            authored_pack.write_pack(
                source,
                store,
                args.pack,
                args.key,
                args.seed,
                args.audit == "cell",
                args.arrangement or list(Arrangement),
            )
        )
    _checked_name(args.label, "--label")
    args.arrangement = args.arrangement or list(Arrangement)
    if args.command == "plan":
        return asyncio.run(
            plan(source, store, args.label, args.arrangement, args.file_tokens)
        )
    asyncio.run(_run_command(args, source, store))
    return "every file is saved"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    args = _parser().parse_args(argv)
    try:
        print(_command(args))
    except RouteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # authored_pack imports this module by its package name; run that one copy.
    from dev.content_brief.authored import main as _main

    sys.exit(_main())
