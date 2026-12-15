# flight_20261215 — FRONTIER FLIGHT: muse-glimmer-30b on the rig (session-history build) vs the FRONTIER ("The Ashen Keep") — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261215_flight12`.
The operator (2026-12-15): "Go ahead and have muse's artifact judged against the guardian, then tentatively, the
frontier artifact." The GUARDIAN flight was won the same day, 4–0 / 5–1 (`flight_20261215_muse_rig_vs_guardian.md`);
§6 flies the FRONTIER next, for the scorecard.

**The candidate.** `muse-glimmer-30b-cuda`, grinder league, `game_challenge_tier`, the tree at `f6166f35`, batch
`~/ouroboros-runs/tier_20261215-113115` arm01 ("Sunken City of Aelindra"), mission completed in 88 minutes of the
2-hour wall, nothing courtesy-fixed. **Machine:** the rig, 2x RTX 3090 (24 GiB each, NVLink), the DFlash drafter
on, bundle `fork-b11372`.

**The anchor.** `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep", Claude Sonnet in one
shot): no local machine.

**How the prompt was sent.** As flight 11: `FLIGHT_PROMPT.md`'s block filled in by script into the packet root's
`FLIGHT_PROMPT.txt`, byte for byte the same apart from the packet path.

**Key:** `~/tier_flights/keys/20261215_flight12.KEY.txt`, outside the packet root; the side SET, not drawn (the
candidate sat A in flight 11).

## Expectation: written 2026-12-15 14:29, before dispatch

Overall: the FRONTIER. Delivery: the FRONTIER 3–1 or 4–0 (its persistence is exact and everything it offers works;
the candidate's mid-combat heal is closed to a player; robustness could go either way, since the FRONTIER tracebacks
at its title, quit and restart prompts and the candidate on Ctrl-C). Character: the FRONTIER by a majority, with
workability or craft the candidate's likeliest axes.

**What would surprise:** the candidate taking a panel, or a CLOSE flag. (MiMo lean 1 took this anchor 2–1 with
three CLOSE flags; GLM-5.3 lost to it 3–1 / 5–1.)

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261215_flight12_j1.VERDICT.md`)

**Key:** A = the FRONTIER anchor, B = the candidate.

**OVERALL: the FRONTIER. Delivery FRONTIER 4–0 · Character FRONTIER 5–1. No PANEL SPLIT, no CLOSE flag.** As
expected before dispatch.

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | FRONTIER | nearly every verb works in and out of combat; the candidate refuses every printed item name in a fight, its boss phase is inert, dropped gear stays equipped, monsters cannot be examined |
| A2 state integrity | FRONTIER | round-trips everything but the phase-two attack bonus; the candidate saves ghost equipment and can destroy its key |
| A3 robustness | FRONTIER | tracebacks only at end of input on three secondary prompts; the candidate tracebacks on Ctrl-C, from another directory and at the dialogue prompt, and consumes the key silently |
| A4 delivered scope | FRONTIER | 9 rooms, 7 item kinds, three working monster behaviours plus poison, a boss phase that changes the fight, NPCs that react; against 8 rooms, 5 items, a key gate, behaviour flags and an inert phase |
| B5 ambition | FRONTIER | a shield brace, a frenzy, poison, a resistance that flips into a weakness, a double strike; the candidate reached further in architecture (data-driven world, choice trees, tests) and stopped at flags in the design |
| B6 imagination | FRONTIER | the grieving lord and "flame remembers flame", against one terse line a room |
| B7 felt play | FRONTIER | tense fights (the judge died three times) and NPCs worth a second visit; the candidate's combat is fixed arithmetic and its boss falls without the weakness item |
| B8 craft | FRONTIER | sectioned help, aliases, partial names, a reason on every refusal; the candidate wants full names, has no shortcuts and refuses its own printed names in a fight |
| B9 workability | **candidate** | one data-file edit with no code, a loader that checks its data, five passing tests; the FRONTIER's content lives in code and it has no tests |
| B10 documentation | FRONTIER | covers running, every command, what a save holds and the layout (its map is mirrored); the candidate's is a list of modules |

**Both artifacts WON with the judge**, without source knowledge, and both score 47/47. The candidate's game can be
won without its weakness item; the FRONTIER's cannot.

**New on the candidate** (beyond the GUARDIAN flight's list): `equip shortsword` while holding the sword answers
"You don't have that item."; started from another directory it tracebacks on `data/world.yaml`; the internal ids a
fight accepts can be read from `saves/save.json`.

**On the FRONTIER, for the anchor's record:** a flee from the boss in phase two, then save and load, brings him back
in phase two without his attack bonus (`monsters.py` raises it at the phase change, `game.py` saves only the
phase); a wrong-shaped save prints "Game loaded" and starts a new game; a healing draught used at full health is
consumed for 0.

**Scorecard for the rig record:** GUARDIAN won 4–0 / 5–1 (flight 11), FRONTIER lost 0–4 / 1–5 (this flight). Tier 1.
The 2026-08-15 Mac record beat the GUARDIAN by the same counts and lost to the FRONTIER by the same counts. The
operator (2026-12-15): "Go ahead and take today's updates to muse's tier performance." The four muse configs'
`tier:` stubs carry this run from that word on, and `TIER_JUDGEMENTS.md` has the entry.
