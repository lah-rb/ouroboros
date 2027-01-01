"""What a model could answer to each prompt of the smoke: every option of a
menu, and for a document the examples its prompt gives, in the made-up
project's own names.

A step whose prompt tells its reply in words alone has it written here
(``_BY_STEP``, ``_BY_WORDS``).
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from agent.models import StepInput, TurnDefinition
from agent.smoke.project import ENV, FILES, PLOTS

Reply = str | Callable[[str], str]


def _fenced(value: Any) -> str:
    return f"```json\n{json.dumps(value)}\n```"


#: What a reply says under a field of this name.
_SAID = {
    "path": "plots.py",
    "file": "plots.py",
    "target_file": "plots.py",
    "target_file_path": "plots.py",
    "symbol": "Garden.due",
    "target_symbol": "Garden.due",
    "symbol_ref": "plots.py:Garden.due",
    "entry_ref": "plots.json:/plots/beans",
    "command": "python water.py due",
    "text": "due",
    "query": "how to compare dates in Python",
    "question": "Is the premise of these attempts wrong?",
    "reason": "All there is to see was seen.",
}


def _diagnosis(**fields: Any) -> dict:
    return {
        "target_file": "plots.py",
        "target_symbol": "Garden.due",
        "root_cause": "The day is compared the wrong way round.",
        "change_spec": "Compare `plot['next'] <= day`.",
        "kind": "code_fix",
        "module_statement": "",
        "related_symbols": ["plots.py:describe"],
        "recommended_flow": "file_ops",
        **fields,
    }


_LINE = {"target_symbol": "", "kind": "module_fix"}
_DIAGNOSES = [
    _diagnosis(),
    _diagnosis(**_LINE, module_statement="import datetime"),
    _diagnosis(**_LINE, module_statement="import json", module_operation="replace"),
    _diagnosis(**_LINE, module_statement="import os", module_operation="remove"),
    _diagnosis(recommended_flow="project_ops"),
    _diagnosis(recommended_flow="retest", test_guidance="Type `due`."),
    _diagnosis(target_symbol="Garden.absent"),
]


_GOAL = re.compile(r"goal_id: (\S+)")


def _confirmed(prompt: str) -> str:
    """Every goal the prompt lists, shown by what the program printed."""
    goals = dict.fromkeys(_GOAL.findall(prompt))
    seen = [
        {
            "goal_id": goal,
            "verdict": "confirmed",
            "turn": 0,
            "output_quote": "beans",
            "note": "The dry plot was printed.",
        }
        for goal in goals
    ]
    return _fenced({"headline": "It works.", "summary": "Played it.", "goals": seen})


def _checks(prompt: str) -> str:
    goals = dict.fromkeys(_GOAL.findall(prompt))
    check = {"command": "python water.py due | grep -q beans", "description": "due"}
    return _fenced({"checks": [{"goal_id": g, **check} for g in goals] or [check]})


def _frame(prompt: str) -> str:
    """The frame shown, with one import more."""
    shown = prompt.rsplit("Frame:\n```\n", 1)[-1].rsplit("\n```", 1)[0]
    return f"```python\nimport datetime\n{shown}\n```"


def _tags(prompt: str) -> str:
    from agent.smoke.corpus import ABSTRACT, ASPECT

    tag = {"aspect": ASPECT, "relevance": "exact", "justification": ABSTRACT[:-1]}
    return _fenced({key: [tag] for key in re.findall(r"\blichen\d\b", prompt)})


#: Written apart, so that no linter takes it for a class of this file.
_CLASS = "class " + "Garden:"

_STUBS = '''```python
# === FILE: plots.py ===
"""The garden's plots."""

import json


<Garden>
    """The plots of one file."""

    path: str

    def __init__(self, path: str) -> None:
        """Read the plots at `path`."""
        ...

    def due(self, day: int) -> list[str]:
        """The plots to water on `day`."""
        ...


def describe(name: str, plot: dict) -> str:
    """One plot in a line.

    >>> describe("beans", {"every": 2})
    'beans: every 2 days'
    """
    ...
```

```python
# === FILE: water.py ===
"""The command line."""

import sys

from plots import Garden, describe


def main(argv: list[str]) -> int:
    """Print every plot, or with `due` the dry ones."""
    ...


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```'''.replace("<Garden>", _CLASS)


def _admits(**verdict: Any) -> Callable[[str], str]:
    """Goal admission's two turns: the goals near the proposal, then a verdict,
    on the goal the prompt shows first."""

    def reply(prompt: str) -> str:
        listed = re.search(r"^- (\S+) \((?:functional|quality), ", prompt, re.M)
        if "## The goals the project has\n" in prompt and listed:
            return _fenced({"candidates": [listed.group(1)]})
        shown = re.search(r"^=== GOAL (\S+) [^\n]*\n([^\n]+)", prompt, re.M)
        on = {}
        if shown and verdict["verdict"] != "new":
            on = {"goal": shown.group(1), "requirement": shown.group(2)}
        return _fenced({"about": "what `due` prints", **on, **verdict})

    return reply


_BODIES = {
    "Garden": _CLASS
    + '''
    """The plots of one file."""

    path: str

    def __init__(self, path: str) -> None:
        """Read the plots at `path`."""
        self.path = path
        self.plots = json.load(open(path))["plots"]

    def due(self, day: int) -> list[str]:
        """The plots to water on `day`."""
        return [name for name, plot in self.plots.items() if plot["next"] <= day]''',
    "describe": '''def describe(name: str, plot: dict) -> str:
    """One plot in a line.

    >>> describe("beans", {"every": 2})
    'beans: every 2 days'
    """
    return f"{name}: every {plot['every']} days"''',
    "main": '''def main(argv: list[str]) -> int:
    """Print every plot, or with `due` the dry ones."""
    print(Garden("plots.json").due(3) if argv else describe)
    return 0''',
}


def _symbol(prompt: str) -> str:
    """The body of the symbol a worker is given, the last one its prompt names."""
    name = max(_BODIES, key=lambda n: prompt.rfind(f"`{n}`"))
    return f"```python\n{_BODIES[name]}\n```"


_ORIENTATION = """---ORIENTATION---
This is a planner for watering a garden. Run `python water.py`.
---END ORIENTATION---

---QUESTIONNAIRE---
```json
{"questions": ["Did you see which plots were dry?", "What would you change first?"]}
```
---END QUESTIONNAIRE---"""

_NEEDS = {"missing_dev_dependencies": [], "details": [], "install_command": ""}

_TEST = (
    _fenced(
        {
            "path": "tests/test_due.py",
            "language": "python",
            "command": "python -m pytest -q --no-header tests/test_due.py",
        }
    )
    + "\n\n```python\nfrom plots import Garden\n\n\ndef test_due():\n"
    '    assert Garden("plots.json").due(3) == ["beans"]\n```'
)

#: step -> its replies, ahead of those read from its prompt.
_BY_STEP: dict[str, list[Reply]] = {
    "author_contracts": [_STUBS],
    "write_brief": [_ORIENTATION],
    "merge_reflect": [
        _fenced({"sufficient": False, "gaps": ["How do dates compare to ints?"]}),
        _fenced({"sufficient": True, "gaps": []}),
    ],
    "detect_tooling": [_fenced(ENV)],
    "analyze_deps": [
        _fenced({**_NEEDS, "missing_dependencies": []}),
        _fenced({**_NEEDS, "missing_dependencies": ["six"]}),
    ],
    # The gate reads an object, its prompt asks for a list (see
    # tests/test_smoke_reaches.py).
    "plan_checks": [
        _fenced({"checks": [{"command": "python -m py_compile water.py"}]}),
        _fenced([{"command": "python -m py_compile water.py"}]),
    ],
    "admit_proposals": [
        _admits(verdict="new", why="It is another behaviour."),
        _admits(verdict="same", failing=None),
        _admits(verdict="reverses", why="It asks for silence."),
    ],
    "summarize": [
        _fenced({"verdict": "pass", "blocking_issues": [], "summary": "It works."}),
        _fenced(
            {
                "verdict": "fail",
                "blocking_issues": [
                    {
                        "issue": "`due` prints nothing",
                        "class": "functional",
                        "repro": ["due"],
                        "expected": "beans",
                    },
                    {
                        "issue": "`water` marks no plot",
                        "class": "functional",
                        "repro": ["water beans"],
                        "expected": "beans are not due",
                    },
                    {"issue": "A comma is missing.", "class": "quality"},
                ],
                "summary": "One fault.",
            }
        ),
    ],
    "fan_out_workers": [_symbol],
    "probe_generate": ["```python\nprint('PASS')\n```"],
    "derive_checks": [_checks],
    "repair_checks": [_checks],
    "rewrite_frame": [_frame],
    "author_test": [_TEST],
    "tag_papers": [_tags],
    "acquire": [_tags],
    "pack_data": [_fenced({"growth_mm_per_year": 0.5, "years": 12})],
    "translate_ops": [
        _fenced(
            {
                "ops": [{"op": "set", "path": "/plots/beans/every", "value": 3}],
                "reason": "Beans want water every third day.",
            }
        ),
        _fenced({"ops": [], "no_change": True, "reason": "It is right as it is."}),
        _fenced({"ops": [], "reason": "needs full rewrite"}),
    ],
    "generate_round": [
        _fenced(
            {
                "templates": [
                    {
                        "structure": "field_note",
                        "prompt": "Field note: {species} was measured at",
                        "completion": " {growth} a year.",
                    }
                ]
            }
        )
    ],
    "fan_out_triage": [
        _fenced(
            {
                "confident": True,
                "root_cause": "A bracket is missing.",
                "target_symbol": "Garden.due",
                "change_spec": "Close the bracket.",
                "diagnosis_kind": "fix",
                "module_statement": "",
                "related_symbols": [],
            }
        )
    ],
    "run_localize": [
        _fenced(
            {
                "target_symbol": symbol,
                "scope": scope,
                "module_statement": line,
                **({"module_operation": "replace"} if operation else {}),
                "change_spec": "The dry plots are listed.",
            }
        )
        for symbol, scope, line, operation in (
            ("Garden.due", "symbol", "", False),
            ("", "module", "import datetime", False),
            ("", "module", "import json", True),
            ("", "no_change", "", False),
            ("", "file", "", False),
        )
    ],
    "diagnose_issue.conclude": [_fenced(d) for d in _DIAGNOSES],
    "escalate.conclude": [
        _fenced({"outcome": "resolved", "summary": "The day is compared now."}),
        _fenced({"outcome": "deferred", "summary": "It is still open."}),
    ],
    "conclude_route": [
        _fenced({"flow_set": s, "profile": "plain", "findings": "One file."})
        for s in ("code_core", "ops")
    ],
    "fan_out_content": ["```json\n" + FILES["plots.json"] + "```"],
}
#: words of a prompt -> the replies to it.
_BY_WORDS: dict[str, list[Reply]] = {
    "Copy each `goal_id` exactly": [_confirmed],
}
#: (step, option) -> what more the chosen option's object holds.
_WITH_OPTION: dict[tuple[str, str], list[dict]] = {
    ("investigate", "conclude"): [*_DIAGNOSES, {}],
}

# ── read from the prompt ─────────────────────────────────────────────

_EXAMPLE = re.compile(r"```(?:json)?[ ]*\n([\[{].*?)\n\s*```", re.S)
_OPTION = re.compile(
    r"^- \*\*(?P<key>[^*]+)\*\*(?: \((?:optional )?argument: `(?P<arg>[^`]+)`\))?", re.M
)
_CHOICES = re.compile(r'"(\w+)"\s*:\s*((?:"[\w \-]+"\s*\|\s*)+"[\w \-]+")')


def _in_our_names(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        return {k: _in_our_names(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_in_our_names(v, key) for v in value]
    return _SAID.get(key, value) if isinstance(value, str) else value


def _variants(example: Any, prompt: str) -> list[Any]:
    """The example in this project's names, then with each truth turned round,
    each list emptied and each named choice taken."""
    ours = _in_our_names(example)
    found = [ours, example]
    if isinstance(ours, dict):
        for key, value in ours.items():
            if isinstance(value, bool):
                found.append({**ours, key: not value})
            elif isinstance(value, list) and value:
                found.append({**ours, key: []})
        for key, words in _CHOICES.findall(prompt):
            if key in ours:
                for word in re.findall(r'"([^"]+)"', words):
                    found.append({**ours, key: word})
    return found


def _menu(step: str, prompt: str) -> dict[str, str]:
    shown = prompt.rsplit("## Options", 1)[-1]
    found = {}
    for option in _OPTION.finditer(shown):
        key, arg = option["key"], option["arg"]
        reply = {"choice": key}
        if arg:
            reply[arg] = _SAID.get(arg, "plots.py")
        for n, more in enumerate(_WITH_OPTION.get((step, key), [{}])):
            found[f"{key} {n}"] = json.dumps({**reply, **more})
    return found


_FUNCTION = """def {name}(self, day):
    return [name for name, plot in self.plots.items() if plot["next"] <= day]
"""


def _code(turn: TurnDefinition, given: StepInput) -> dict[str, str]:
    response, held = turn.response, {**given.context, **given.inputs}
    if response.scope == "symbol":
        name = str(held.get("target_symbol") or "due").split(".")[-1]
        body = _FUNCTION.format(name=name)
        return {
            "code": f"```python\n{body}```",
            "importing": f"```python\nimport datetime\n\n{body}```",
        }
    target = str(held.get("target_file_path") or "plots.py")
    blocks = []
    for file in [target] if response.language else FILES:
        mark = "" if file.endswith(".json") else f"# === FILE: {file} ===\n"
        kind = file.rsplit(".", 1)[-1]
        blocks.append(f"````{kind}\n{mark}{FILES.get(file, PLOTS)}````")
    return {"code": "\n\n".join(blocks)}


def replies_to(
    flow: str,
    step: str,
    turn: TurnDefinition | None,
    given: StepInput | None,
    prompt: str,
) -> dict[str, str]:
    """Every useful reply to a prompt by a name for it, the plainest first."""
    if turn is not None and turn.is_menu and "## Options" in prompt:
        return _menu(step, prompt)
    written = list(_BY_STEP.get(f"{flow}.{step}") or _BY_STEP.get(step, []))
    for words, replies in _BY_WORDS.items():
        if words in prompt:
            written += replies
    texts = [reply if isinstance(reply, str) else reply(prompt) for reply in written]
    if not texts and turn is not None and turn.response_shape == "code":
        return _code(turn, given)
    for example in _EXAMPLE.findall(prompt):
        try:
            value = json.loads(example)
        except ValueError:
            continue
        texts += [_fenced(v) for v in _variants(value, prompt)]
    if not texts:
        texts = ["The plots are listed, and the dry ones are due (https://oa.example)."]
    return {f"reply {n}": text for n, text in enumerate(dict.fromkeys(texts))}
