"""Effects that answer every call of a smoke run, each in all the ways a real
one can: the one tried least at that step."""

from __future__ import annotations

import json
import re
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.actions.authored_test_actions import is_test_file
from agent.effects.mock import MockEffects
from agent.effects.protocol import (
    CommandResult,
    DownloadResult,
    FailureKind,
    HttpResult,
    InferenceResult,
)
from agent.models import StepInput, TurnDefinition
from agent.persistence.models import MissionState
from agent.smoke.corpus import ABSTRACT, DOC
from agent.smoke.replies import replies_to

#: What can go wrong with a reply, for every asking of a step in one run.
_BAD_REPLIES = ("nothing", "nonsense", "refused", "cut")


@dataclass(frozen=True)
class Running:
    """The step running, and the step that runs its flow."""

    flow: str = ""
    step: str = ""
    turn: TurnDefinition | None = None
    given: StepInput | None = None
    within: "Running | None" = None

    def then(self, flow: str, step: str, turn: Any, given: StepInput) -> "Running":
        """The step that starts after this one, or inside it."""
        at: Running | None = self
        while at is not None and at.flow != flow:
            at = at.within
        outer = self if at is None and self.flow else (at.within if at else None)
        return Running(flow, step, turn, given, outer)


running: ContextVar[Running] = ContextVar("running", default=Running())


_TRACEBACK = """Traceback (most recent call last):
  File "plots.py", line 13, in due
KeyError: 'next'
"""
_HITS = """Title: Dates in Python
URL: https://oa.example/dates
Published: N/A
Author: N/A
Highlights:
Compare two dates with <=."""
_LINTER = re.compile(r"\b(ruff|flake8|lint|mypy|black)\b")


def _read_out(paper: str) -> str:
    """What the page and figure readers report of a paper, a line each."""
    pages = {"pages": 2, "md_chars": len(DOC), "verified_pages": 2}
    rates = {"numeric_match_rate": 1.0, "span_pass_rate": 1.0}
    figures = {"figs_total": 2, "described": 2, "remaining": 0, "unreadable": 0}
    told = {"paper_key": paper, **pages, **rates, **figures}
    return json.dumps({**told, "md_path": f"databank/markdown/{paper}.md"}) + "\n"


_PAGE = '<html><a href="https://oa.example/1.pdf">PDF</a></html>'


def _found(url: str) -> dict:
    """What a catalog of papers says: one paper, as each of them shapes it."""
    name = "Lichens on slate, part 9"
    ids = {"DOI": "10.1000/lichen9"}
    semantic = {
        "paperId": "s9",
        "title": name,
        "abstract": ABSTRACT,
        "year": 2021,
        "venue": "Stone",
        "authors": [{"name": "A. Moss"}],
        "externalIds": ids,
        "openAccessPdf": {"url": "https://oa.example/9.pdf"},
    }
    if "semanticscholar" in url:
        return {"data": [semantic]}
    place = {"pdf_url": "https://oa.example/9.pdf", "source": {"display_name": "Stone"}}
    work = {
        "id": "https://openalex.org/W9",
        "doi": "https://doi.org/10.1000/lichen9",
        "title": name,
        "publication_year": 2021,
        "primary_location": place,
        "best_oa_location": {**place, "url_for_pdf": "https://oa.example/9.pdf"},
        "oa_locations": [{"url_for_pdf": "https://oa.example/9.pdf"}],
        "authorships": [],
        "ids": {"openalex": "W9"},
        "referenced_works": [],
        "is_oa": True,
    }
    return {**work, "results": [work]}


class Choices:
    """Which way each call is answered: the one tried least at that step, and
    something wrong only ``faults`` times a run, where it has not been tried."""

    def __init__(self) -> None:
        self.tried: Counter = Counter()
        self.begin(0)

    def begin(
        self, faults: int, only_in: str = "", script: dict[str, str] | None = None
    ) -> None:
        """Start a run; with ``only_in``, calls go wrong in that flow alone.
        ``script``: "flow.step call" -> the way that call goes, or
        "outer.step/flow.step call" where another step runs the flow."""
        self.script = script or {}
        self.faults = faults
        self.only_in = only_in
        self.held: dict[tuple, str] = {}

    def pick(self, call: str, ways: list[str], wrong: tuple[str, ...] = ()) -> str:
        now = running.get()
        outer = (now.within.flow, now.within.step) if now.within else ("", "")
        at = (*outer, now.flow, now.step, call)
        here = f"{now.flow}.{now.step} {call}"
        told = self.script.get(f"{outer[0]}.{outer[1]}/{here}", self.script.get(here))
        if told is not None:
            self.tried[at, told] += 1
            return told
        if at in self.held:
            return self.held[at]
        if self.only_in and now.flow != self.only_in:
            wrong = ()
        untried = [w for w in wrong if not self.tried[at, w]]
        if untried and self.faults > 0 and self.tried[at, ways[0]]:
            self.faults -= 1
            self.held[at] = untried[0]  # it goes wrong the same way all run long
            way = untried[0]
        else:
            way = min(ways, key=lambda w: self.tried[at, w])
        self.tried[at, way] += 1
        return way


class World(MockEffects):
    """MockEffects that choose how each call is answered (``Choices``)."""

    def __init__(
        self,
        choices: Choices,
        mission: MissionState | None,
        files: dict[str, str],
        root: Path,
        window: int = 32768,
    ) -> None:
        pool = {"poolSize": 4, "kvPoolTokens": 4 * window}
        super().__init__(files=files, mission=mission, pool_health=pool)
        self.window = window
        self.choices = choices
        self.working_directory = str(root)
        if mission is not None:
            mission.config.working_directory = str(root)
        # Some actions look at the workspace itself.
        for path, text in files.items():
            self._on_disk(path, text)

    def session_tokens(self, session_id: str) -> int:
        return 400 * len(self._mock_sessions.get(session_id) or [])

    def _record(self, method: str, args: dict, result: Any) -> None:
        """Nobody reads the calls of a smoke run."""

    async def cache_health(self) -> dict:
        return {"nCtxSeq": self.window}

    def _on_disk(self, path: str, text: str) -> None:
        file = (Path(self.working_directory) / path).resolve()
        if not file.is_relative_to(Path(self.working_directory).resolve()):
            raise ValueError(f"{path} is outside the smoke's workspace")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def _here(self, path: str) -> str:
        """``path`` as the files are kept: from the workspace."""
        inside = str(path).removeprefix(self.working_directory).lstrip("/")
        return inside.removeprefix("./") or "."

    async def read_file(self, path):
        return await super().read_file(self._here(path))

    async def file_exists(self, path):
        return await super().file_exists(self._here(path))

    async def list_directory(self, path=".", recursive=False):
        return await super().list_directory(self._here(path), recursive)

    async def write_file(self, path, content):
        here = self._here(path)
        self._on_disk(here, content)
        return await super().write_file(here, content)

    async def append_file(self, path, content):
        result = await super().append_file(self._here(path), content)
        self._on_disk(self._here(path), self._files[self._here(path)])
        return result

    async def workspace_log(self):
        way = self.choices.pick("record", ["older", "of now", "not kept"])
        tests = [path for path in self._files if is_test_file(path)]
        command = "/bin/sh -c python -m pytest -q " + " ".join(tests)

        def changed(*paths: str, by: str = "", round: int = 0) -> dict:
            tree = {"changed": [*paths], "first": not round, "by": by}
            return {**tree, "round": f"smoke/{round}", "before": "c0ffee"[:round]}

        log = [
            changed(".agent/mission.json"),
            changed(*self._files, by="build_structure", round=1),
            {"command": command, "passed": True},
            changed("water.py", by="patch", round=2),
        ]
        return {"older": log, "of now": log[:3], "not kept": None}[way]

    async def run_command(self, command, working_dir=None, timeout=30):
        text = " ".join(command)
        told = {
            "passes": CommandResult(0, "", "", text),
            "prints": CommandResult(0, "beans\n", "", text),
            "fails": CommandResult(1, "", _TRACEBACK, text),
            "missing": CommandResult(127, "", "command not found", text),
            "hangs": CommandResult(124, "", "", text, timed_out=True),
        }
        wrong = ("fails", "warns", "missing", "hangs")
        way = self.choices.pick("command", ["passes", "prints"], wrong)
        if way == "warns":  # the linters alone complain
            way = "fails" if _LINTER.search(text) else "passes"
        result = told[way]
        papers = dict.fromkeys(re.findall(r"lichen\d", text))
        if papers and result.return_code == 0:  # the readers of pages and figures
            result.stdout = "".join(_read_out(paper) for paper in papers)
        self._record("run_command", {"command": command}, result)
        return result

    def _reply(self, prompt: str) -> InferenceResult:
        now = running.get()
        useful = replies_to(now.flow, now.step, now.turn, now.given, prompt)
        kind = "menu" if "## Options" in prompt else "reply"
        way = self.choices.pick(kind, list(useful), _BAD_REPLIES)
        if way == "refused":
            return InferenceResult(
                text="",
                tokens_generated=0,
                finished=False,
                error="the server is busy",
                failure=FailureKind.BUSY,
            )
        text = {"nothing": "", "nonsense": "I would rather not say."}.get(way)
        if text is None:
            text = useful.get(way) or next(iter(useful.values()))
        if way == "cut":
            text = text[: len(text) // 2]
        return InferenceResult(
            text=text,
            tokens_generated=len(text.split()),
            finished=way != "cut",
            truncated=way == "cut",
        )

    async def run_inference(
        self, prompt, config_overrides=None, static_prefix=None, flow_key=None
    ):
        result = self._reply((static_prefix or "") + prompt)
        self._record("run_inference", {"prompt": prompt[:100]}, result)
        return result

    async def session_inference(self, session_id, prompt, config_overrides=None):
        result = self._reply(prompt)
        self._mock_sessions.setdefault(session_id, []).append({"prompt": prompt})
        self._record("session_inference", {"session_id": session_id}, result)
        return result

    async def start_inference_session(self, config=None, from_snapshot=None, domain=""):
        if self.choices.pick("session", ["opens"], ("none",)) == "none":
            raise RuntimeError("no free session")
        return await super().start_inference_session(config, from_snapshot, domain)

    async def mcp_connect(self, server_name, server_command=None):
        if self.choices.pick("terminal", ["opens"], ("none",)) == "none":
            raise RuntimeError("the terminal server is down")
        return await super().mcp_connect(server_name, server_command)

    async def mcp_call_tool(self, connection_id, tool_name, arguments=None, timeout=60):
        result = await super().mcp_call_tool(
            connection_id, tool_name, arguments, timeout
        )
        if tool_name == "web_search_exa":
            way = self.choices.pick("search", ["found"], ("nothing",))
            return {"content": _HITS if way == "found" else ""}
        if tool_name == "send_input":
            wrong = ("exits", "fails", "hangs")
            way = self.choices.pick("program", ["answers"], wrong)
            result = {
                "answers": {"output": "beans\n", "status": "settled", "exit_code": 0},
                "exits": {"output": "bye\n", "status": "process_exited"},
                "fails": {"output": "KeyError", "status": "settled", "exit_code": 1},
                "hangs": {"output": "", "status": "timeout"},
            }[way]
        return result

    async def http_request(
        self, method, url, *, params=None, headers=None, json_body=None, timeout=30.0
    ):
        way = self.choices.pick("http", ["found"], ("nothing", "down", "busy"))
        result = {
            "found": HttpResult(status=200, url=url, json_data=_found(url), text=_PAGE),
            "nothing": HttpResult(status=404, url=url),
            "down": HttpResult(status=0, url=url, error="no connection"),
            "busy": HttpResult(status=429, url=url),
        }[way]
        self._record("http_request", {"method": method, "url": url}, result)
        return result

    async def http_download(self, url, path, **more):
        if self.choices.pick("download", ["comes"], ("missing",)) == "missing":
            return DownloadResult(success=False, url=url, path=path, status=404)
        await self.write_file(path, f"%PDF-1.4 {DOC}")
        return await super().http_download(url, path)
