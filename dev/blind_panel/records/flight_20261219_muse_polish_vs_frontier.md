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
