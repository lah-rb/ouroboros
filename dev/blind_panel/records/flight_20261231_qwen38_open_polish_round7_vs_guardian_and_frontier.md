# Flights 51 and 52 (2026-12-31): the open polish arm's artifact as it stood before its eighth round beats the GUARDIAN 4–0 / 5–1 and loses to the FRONTIER, Delivery 2–2 · Character 1–5, "significant", not close

The operator, 2026-12-31, shown the arm cycling on a goal of its eighth polish round and that round's findings beside
the earlier ones: "I think with these changes we will want to hold the artifact here. Revert it to the before round 8
polish opened and have it judged."

**The artifact.** "ASHEN HOLLOW", made by `qwen3.8-27b-cuda` (Qwen 3.8 27B on the rig) in the open-ended polish arm
`tier_20261220-225153` (mission `game_challenge_tier_polish_open`): the workspace at the arm's own history commit
`0eaee6d`, 2026-12-30 18:35, two minutes before the eighth polish round's consumer session began. At that point the
arm had run about 3,976 minutes, 140 goals of 140 were complete, and seven polish rounds had been worked through.
Eight modules and `world.json`, 6,451 lines, with 28 test files of its own. The arm is paused and held; its live
workspace, which carries the eighth round's partial edits, was not touched.

**How the tree was taken.** `git archive` of that commit out of the arm's history repository, the `.agent` directory
stripped by the staging tool (`python -m agent.tier.stage`, identifier scan clean), staged as
`staged_round7_20261231/arm01`. One file was set aside before staging: a `save.json` that the quality gate's own
play session had left at 18:32 and that the mission lists as a transient file it deletes at the next session. It is
the harness's and not the model's, as the anchors' leftover saves were (LADDER.md, the anchor correction of
2026-08-03).

**Smoke (a light one, mine, unblinded, on a copy).** It starts and takes commands; a scripted route (three monsters,
the boss in both forms with the bell) ends in VICTORY; `status` and `look` answer after the victory. Nothing
courtesy-fixed. I did not probe saves or bad input; both judges did.

**How they were flown.** `ouroboros.py tier flight`, one judge each, `claude-opus-5-6` as the stream reported it, each
in its own sandbox, TIER_RUBRIC v2.2, the side drawn (the challenger was A in flight 51 and B in flight 52).
Expectations: `~/tier_flights/keys/20261231_flight51.RECORD.md` and `…flight52.RECORD.md`.

## Flight 51: the GUARDIAN

| | |
|---|---|
| Delivery | **the challenger 4–0** (A1 "near"; A2, A3, A4 "significant") |
| Character | **the challenger 5–1** (B5 "significant"; B6, B7 "far"; B8 "significant, mixed"; B10 "near"; B9 workability to the GUARDIAN, "significant, mixed") |
| gate | BOTH COMPLETE |
| overall | **the challenger, "significant"**; decided by B7, B6, B5, A4 |
| flags | none |

143.9 s, 1.51 USD (estimate). The judge's one charge on the challenger's working surface: it offers to continue
after a dead save is loaded and does not. Workability went to the GUARDIAN on "a 3,101-line engine" against small
handlers.

**Pre-registered:** the challenger about 90 %; Delivery 4–0 about 60 %; Character 6–0 or 5–1 about 75 %; no CLOSE
about 90 %. All held.

## Flight 52: the FRONTIER

| axis | to | margin | the judge's reason |
|---|---|---|---|
| A1 working surface | FRONTIER | near | nearly everything works in both; the FRONTIER adds inventory and mid-fight equip and examine |
| A2 state integrity | FRONTIER | near, mixed | the FRONTIER keeps a wounded monster's health through save and load; the challenger resets a fled fight, though it can save inside one |
| A3 robustness | challenger | near | the challenger never crashed; the FRONTIER has two traceback edges |
| A4 delivered scope | challenger | near, mixed | guard, telegraphs, topics and continue against an extra room, more gear and poison |
| B5 ambition | challenger | near | telegraph-and-counter combat, a stagger finish, topic dialogue |
| B6 imagination | FRONTIER | significant | "B's prose is buried in repeated bell text" |
| B7 experience | FRONTIER | significant, mixed | the FRONTIER's secret is discovered and its boss is tense; the challenger "spoils the answer at the start and its boss falls in two commands" |
| B8 craft | FRONTIER | significant | the challenger "needs full item names, lacks inventory and is cluttered" |
| B9 workability | FRONTIER | significant, mixed | easy data and tests, but "a 3,101-line special-cased engine" |
| B10 documentation | FRONTIER | far | the challenger's README "is only enough to run it" |

**Delivery 2–2 · Character FRONTIER 5–1 · gate BOTH COMPLETE · overall the FRONTIER, "significant"**, decided by B7,
B6, B8 and B9. No flag: not close, and no split (Delivery is level). 307.1 s, 1.58 USD (estimate). Both 47/47,
NEAR-FULL. The challenger gave no traceback in any probe, its 55 shipped tests pass, and a room, a weapon and a
damage value were added through `world.json` alone with an old save still loading.

**Pre-registered:** the challenger about 60 %; a CLOSE flag about 40 %; Delivery to the challenger about 65 %;
Character 3–3 or 4–2 to the challenger about 60 %. **Missed, all four.** Held: robustness to the challenger,
workability and documentation to the FRONTIER, both complete. I had read seven rounds of polish as depth; the judge
read what they added as clutter.

## What is recorded

- **`qwen3.8-27b-cuda` is tier 1, provisional** (§9: one artifact; an open-ended polish arm held at its seventh
  round), on flight 51.
- **No tier 0:** it did not take the FRONTIER's overall.
- **What the two cards say about the polish rounds.** The charges that cost it the FRONTIER flight are the residue
  of remedies: guidance repeated until it buries the prose, the answer told at the start, a boss that falls in two
  commands once the cue is given, an engine grown to 3,101 lines of special cases. The consumers of rounds 2, 5, 6
  and 8 had said the same of the guidance, while those of rounds 1, 3, 4 and 7 had asked for more of it. A one-build
  structural artifact of another model took this FRONTIER's overall 2–1 the day before (flight 49).
