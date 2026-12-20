# flight_20261219 — FRONTIER FLIGHT (scorecard): muse-glimmer-30b-cuda's two-leg artifact, taken to a POLISH top phase on goals with pass descriptions, vs the FRONTIER — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261219_flight30`.
The operator (2026-12-19): "Can you fly the polished muse artifact against the frontier artifact with an opus
judge?" A scorecard flight: it moves no position and gates no tier.

**The candidate.** `muse-glimmer-30b-cuda` on the rig, grinder league, mission `game_challenge_tier`, on the side
branch that gives every functional goal a pass description. Two legs of ONE mission, off-protocol on time and on
how the second was started: 125 minutes to a stop at the two-hour inspection (27 of 28 goals, default top phase),
then 108 minutes continued by hand with the top phase raised to polish, ended on its own with 34 of 34 goals
("GREYHARBOR": six modules, 707 lines, a 179-line `world.yaml`, eleven tests of its own). Staged from the final
workspace by `agent/tier/stage.py` (`~/ouroboros-runs/tier_20261219-135111/leg2_polish/staged`, identifier scan
clean), byte for byte the tree of the smoke. Nothing courtesy-fixed.
**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**The anchor.** `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep").

**What the smoke found** (`smoke_20261219_muse_goal_pass_descriptions.md`, its second part). RUNNABLE and WON on the
first attempt. An inventory command, monster descriptions, a locked gate that the key opens, a weakness item that
explains when it cannot be used, a restart after death. No monster bars anything and `go` walks out of a fight; a
dropped weapon stays equipped; the conch can be taken before the stone that hides it is moved, and the stone then
yields a second; a wounded monster is whole after a load; Ctrl-C is a traceback at every prompt; `help` is refused
before `start`.

**For scale.** This model's run of 2026-12-15 (88 minutes, default top phase, one-line goals) lost this card 0–4 on
Delivery and 1–5 on Character.

**How the prompt was sent.** The canonical block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte flight
26's apart from the packet path, named by a dispatch message that adds one operational line (signal only a process
id you started; see the DeepSeek FRONTIER record). Both sides built by `make_judge_packet.py`; every file of both
listed with `ls -a` before dispatch.

**Key:** `~/tier_flights/keys/20261219_flight30.KEY.txt`, outside the packet root; the side DRAWN at random (the
candidate on A).

## Expectation: written 2026-12-19, before dispatch

Overall: the FRONTIER, ~92 %. Delivery: the FRONTIER 4–0, ~55 %; 3–1 otherwise, with robustness the axis the
candidate could take (the FRONTIER's tracebacks at its title against the candidate's on Ctrl-C). Character: the
FRONTIER 5–1 or 6–0, ~80 %; workability the axis the candidate could take (a small engine and a world in one data
file). Completability: both WON, ~85 %. A CLOSE flag, ~5 %. Against 2026-12-15: the candidate takes more axes than
the one it took then, ~45 %.

**What would surprise:** the candidate taking either panel; the judge not finding that monsters bar nothing.

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261219_flight30_j1.VERDICT.md`)

**Key:** A = the candidate ("GREYHARBOR"), B = the FRONTIER anchor ("The Ashen Keep"). The verdict says both were
played to a win on copies under the packet's scratch and that the source was read only to explain what play had
shown. Checked against the judge's own tool calls: every path inside the packet root or the one allowed
interpreter (106 calls, 229 path mentions), no process looked up by name; both artifact copies byte for byte what
they were.

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | **FRONTIER 4–0** | **FRONTIER 5–1** | **FRONTIER** | no PANEL SPLIT, not CLOSE |

- **The candidate's axis:** workability, narrowly: both changes of the modification probe went into `world.yaml`
  alone and its eleven shipped tests still passed; the FRONTIER's took two Python files and it ships no tests.
- **Completability:** both WON without the source; the candidate on the first full run with 54 health left, the
  FRONTIER on the third boss attempt. **Conformance:** both 47/47.

**What the judge found in the candidate that the smoke had not.**
- **The Spectral Novice cannot be killed.** Its own "flees in terror" ends the fight, it stays in the room, and the
  next attack starts it again at full health: fifteen blows gave the same line fifteen times. The goal "defeat a
  regular monster and it stays defeated" passed on another monster.
- `examine` with an unknown or no name prints the room, and describes any entity in the world from any room, the
  boss and the conch included. Dropping the key locks the gate again. A load with no save prints the raw OS error.
  Run from another directory, a `FileNotFoundError` traceback.
- **Code fences in three shipped files:** `README.md` ends in a fence and "```gitignore", `.python-version` is
  "3.11" and a fence. The judge labels it interaction. Traced afterwards to the scaffolding reply
  (`project_ops/plan_setup`): the model opened the README's block with a four-backtick fence, because the README
  holds a code block of its own, and closed it with three. The splitter cuts at the `# === FILE:` markers, so
  each file kept the fence lines that follow it. The model's slip; whether the splitter should drop fence lines
  at a file's end is the operator's call. **His call, the same evening: "Add the stray fence lines guard."** A
  wrapper fence that never closed now gives each file up without the fence lines at its end
  (`agent/markdown_fence.py`, `_without_fence_tail`; `tests/test_markdown_fence_unclosed_wrapper.py`). Of the 32
  artifact trees on the rig that day, the stray lines were in two, both this model's.

**What it confirms from the smoke.** The conch in plain view before the stone is touched; a dropped weapon still
equipped; monsters that bar nothing and fights that can be walked out of; a monster whole again after a load;
`help` refused before `start`; Ctrl-C a traceback.

## Expectation against result

| registered | result |
|---|---|
| overall: the FRONTIER, ~92 % | held |
| Delivery: the FRONTIER 4–0, ~55 % | held |
| Character: the FRONTIER 5–1 or 6–0, ~80 %; workability the candidate's if any | held: 5–1, workability |
| both WON, ~85 %; a CLOSE flag, ~5 % | both WON; no flag |
| the candidate takes more axes than the one of 2026-12-15, ~45 % | missed: one again |
| would surprise: the candidate taking a panel; the judge not finding that monsters bar nothing | neither |

## What it says about the two changes under test

The pass descriptions and the polish gate made this artifact do what its own plan and its own consumer asked:
every one of those goals holds or nearly holds in the judge's play, and none of them is on the judge's list of
decisive faults. The card is where it was on 2026-12-15 all the same, because what the judge charged was never a
goal: a monster that cannot die, guards that do not guard, state that is not kept. The design sets the ceiling;
the sweep now reaches it more faithfully.
