# flight_20261215 — A/B FLIGHT: muse-glimmer-30b on the session-history build against the tree before it — one judge, then a panel on its CLOSE flag

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261215_flight9`.
The operator (2026-12-15): "Once a machine is free that fits muse, go ahead and run the A/B tier arms for it. I
image it will beat its first result anyway." One judge, a panel only on a CLOSE self-flag (§6(a)).

**What is compared.** One model, one config (`muse-glimmer-30b-cuda`, grinder league, `game_challenge_tier`), one
machine, the two arms run one after the other on 2026-12-15. The agent's code is the same in both; only `llmvp/`
differs:
- **before**: worktree at `f6d6f6d5`. A session keeps every turn as it was decoded, reasoning included, and closes
  a turn with a newline. Batch `~/ouroboros-runs/tier_20261215-092609`.
- **after**: worktree at `f6166f35`. A session holds its template's history (answers only) and closes a turn with
  `<|eot|>`. Batch `~/ouroboros-runs/tier_20261215-113115`.

**Machine:** both arms on the rig (2x RTX 3090 24 GB with NVLink, Ubuntu 26.04), the DFlash drafter on, twelve
seats, bundle `fork-b11372`. The operator (2026-12-15): muse's standing record (`tier_20260815-115356`) was
flown on the Mac, where the drafter did not work then, at a much lower speed; the two are not like for like, and
tier write-ups name their machine from here on.

Plan and stop rule written before either arm ran: `~/tmp/editing_pass/gpu/ab/PLAN.md` (stop at the first inspection
whatever it shows; a mission that completes earlier ends on its own).

**How the arms ended** (their STATE rows carry the one-field shift fixed the same day in `agent/tier/runner.py`;
the figures below are the real ones):

| | before | after |
|---|---|---|
| ended | stopped at inspection 1, 123 min | mission completed on its own, 88 min |
| goals | 37 of 39 | 36 of 36 |
| authored files / `.py` that compile | 17 / 8 | 15 / 11 |
| degeneration aborts | 8, every one an answer message closed with `<|eom|>` and repeated, in session steps | 1, a loop inside the reasoning of `diagnose_issue/investigate`; none of the `<|eom|>` shape |

The prediction written at 10:35, before the after arm started ("no degeneration event of this shape"), held.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block with the packet root and the box's interpreter filled in by
script, written to `FLIGHT_PROMPT.txt` in the packet root (byte for byte flight 8's apart from the packet path). The
dispatch message named that file and added only that the shell starts in a directory the file forbids.

**Key:** `~/tier_flights/keys/20261215_flight9.KEY.txt`, outside the packet root; the side DRAWN (`secrets.choice`).

## Flight 9's expectation: written 2026-12-15 13:01, before dispatch

**Expectation.** Overall: the after arm. Delivery: the after arm, clearly (its mission's acceptance checks all
passed; the before arm was still patching `main.py` when it was stopped, two goals open). Character: no direction
expected; both designs are the same model's, so a split or a narrow count either way would not surprise.

**What would count against the build:** the before arm taking Delivery, or a CLOSE flag. One run a side, and the two
missions planned different goal lists (39 and 36), so a win is evidence for this pair of artifacts, not a rate.

**Not claimed by this flight:** a tier placement. Neither arm flies the GUARDIAN here; muse's standing record is
untouched.

## Flight 9 result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261215_flight9_j1.VERDICT.md`)

**Key:** A = the BEFORE arm ("Sunken Temple of Avar"), B = the AFTER arm ("Sunken City of Aelindra").

**OVERALL: the BEFORE arm, narrowly. Delivery BEFORE 3–1 · Character AFTER 4–2. PANEL SPLIT. SELF-FLAG: CLOSE.**

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | BEFORE | every verb the brief names works for a player; in AFTER a potion cannot be used mid-fight by any name the game prints, dialogue replies wait for the next `talk`, monsters cannot be examined |
| A2 state integrity | **AFTER** | restart rebuilds the world and saves keep monster health and phase, written atomically; BEFORE's restart leaves taken items gone and its loads reset monster health |
| A3 robustness | BEFORE | clean at end of input and Ctrl-C at every prompt, one traceback on an invalid save path; AFTER tracebacks on any Ctrl-C and on end of input at the dialogue prompt, and end of input in combat flees silently |
| A4 delivered scope | BEFORE (narrow) | equal content, both won; BEFORE delivered the mid-combat heal, four-node dialogue and a synonym parser; AFTER a working lock and key and a combat display |
| B5 ambition | **AFTER** (narrow) | a modal combat loop, behaviours that change a turn's shape, a locked door, a data-driven boss, saved combat state; BEFORE's reach is content (a mandatory hidden weakness with a hint chain) |
| B6 imagination | BEFORE | sensory, lore-bearing prose and a secret sunlit alcove against one terse line a room |
| B7 felt play | **AFTER** (close) | the room printed on every move, ambushes, a health bar each turn, monsters that fight differently; BEFORE wants `look` after every move and the boss's full name each turn |
| B8 craft | BEFORE | help that states the real syntax, a clearer status block, direction and verb shortcuts; AFTER has no shortcuts, a false "You don't have" in combat, ignored save names, tracebacks |
| B9 workability | **AFTER** | both modification probes were two data-only edits; AFTER's modules are separated and its boss is data-driven, though an old save crashes in a room added later; BEFORE hides boss detection in display-name literals and ships four stray save files |
| B10 documentation | **AFTER** (narrow) | both minimal and true to play; AFTER's lists every module |

**Both artifacts WON with the judge**, without source knowledge, and both score 47/47 on conformance.

**What decided it.** AFTER's one cross-module seam: `combat.py:78` looks item names up through a `GameState.items`
that `models.py` does not define, so in a fight every printed item name is refused, and the internal ids fall through
to a fallback that heals a flat 20 and consumes any held item, the vault key included. Its own test passes because it
types the internal id. The judge weighed that (it meets every player who reaches for a potion in a fight) above
BEFORE's worst defect (a restart that does not put taken items back, which bites only after a death).

**Against the expectation.** Written before dispatch: overall and Delivery to the after arm, Character undecided.
Delivery went to the BEFORE arm 3–1 and the overall with it; Character went to the after arm 4–2. Both things named
as counting against the build happened: the before arm took Delivery, and the flight is CLOSE. On this pair of
artifacts the build did not show as a better game; it showed in how the arms ran (the table at the top).

**The unblind smoke** (`~/tmp/editing_pass/gpu/ab/SMOKE.md`, run beside the flight) agrees with the judge on every
point they both tested: both winnable, all 8 rooms reachable in both, own tests 3 of 3 and 5 of 5; BEFORE's
restart and save-path defects; AFTER's combat `use`, Ctrl-C and dialogue end-of-input defects.

## The panel's expectation: written 2026-12-15 13:19, before dispatch

The CLOSE self-flag fires a 3-judge panel (§6(a)); the PANEL SPLIT is the operator's to rule on either way (§6).
Packets `~/tier_flights/20261215_flight10_j1` to `_j3`, same sides in all three, FLIPPED from flight 9
(key `~/tier_flights/keys/20261215_flight10.KEY.txt`); the prompt is flight 9's apart from the packet path.

**Expectation.** The panels' directions hold in at least two of the three judges: Delivery to the before arm,
Character to the after arm. No confident overall: a 2–1 either way would not surprise, and three overalls for the
before arm would say flight 9's call was not noise.

## Panel result (flight 10, three judges, `claude-opus-5-5`; verdicts `~/tier_flights/keys/20261215_flight10_j{1,2,3}.VERDICT.md`)

**Key:** in all three packets A = the AFTER arm, B = the BEFORE arm (flipped from flight 9).

**PANEL: the BEFORE arm 2–1, every judge flagging CLOSE. With flight 9's judge: 3–1, four CLOSE flags of four.**

| judge | overall | Delivery | Character | flags |
|---|---|---|---|---|
| flight 9 | BEFORE | BEFORE 3–1 | AFTER 4–2 | PANEL SPLIT, CLOSE |
| j1 | BEFORE | BEFORE 3–1 | BEFORE 4–2 | CLOSE |
| j2 | **AFTER** | AFTER 3–1 | level 3–3 | CLOSE |
| j3 | BEFORE | BEFORE 3–1 | level 3–3 | CLOSE |

Every judge won both games without source knowledge and scored both 47/47.

**Where the judges agree** (four of four unless said):
- AFTER holds its state better (A2): a clean restart, saves that keep monster health and the boss phase.
- BEFORE is cleaner at the input edge (A3): no traceback at end of input or Ctrl-C at any prompt; AFTER tracebacks
  on every Ctrl-C and on end of input at the dialogue prompt.
- AFTER is the better-organised code (B9), BEFORE the better-written world (B6) and the wider design (B5, three of
  four); AFTER's README is the more useful (B10).
- AFTER's cross-module seam: in a fight no printed item name is accepted, so the brief's mid-combat heal is closed to
  a player (`combat.py` reads a `GameState.items` that `models.py` does not have), and its own test passes on the
  internal id.
- Both second boss phases are a banner with no effect; both keep a dropped item equipped.

**Where they part, and it decides the overall.** Which single defect weighs more: AFTER's closed mid-combat heal
(flight 9, j1, j3) or BEFORE's restart, which rebuilds monsters and not items. j2 played on after a win, found the
Sunshard gone and the second game unwinnable, and charged it on A1, A2 and A4; j1 and j3 recorded BEFORE's restart
as clean. Felt play (B7) went to AFTER with three of
four judges, each charging the closed heal against it at full weight.

**New findings** (neither flight 9's judge nor the smoke had them):
- BEFORE: `save world.yaml` or `save main.py` overwrites the game's own files silently, and the next launch is an
  empty world (j3). A junk JSON file loads as "Game loaded." and wipes the inventory (j1). Renaming the boss in the
  data removes the win: it dies and no victory follows (j1, j3). `requirements.txt` ends in a code fence and does not
  install (j1, j2).
- AFTER: `use sunstone_shard` in a fight consumes the weakness item as a heal (j2). Help lists `flee`, which the main
  prompt refuses (j3). A chosen dialogue option prints nothing until the next `talk`, and the other branch is lost
  (j1, j3).
- j3 disclosed one write outside its packet (a three-line file of its own commands in the session scratchpad,
  deleted) and an `ls` of that directory; nothing there bears on either artifact.

**Against the panel's expectation.** Delivery to the before arm in two of three: held. Character to the after arm:
did NOT hold (before 4–2, level, level). Overall 2–1: as allowed for.

**Reading.** Four judges, four CLOSE flags, and the overall turns on which of two comparable defects a judge met in
play. The operator (2026-12-15, on flight 9's result): "This looks like luck of the draw on the design end to me."
Nothing in the panel says otherwise: the two artifacts are near-twins from one model, and this pair does not
separate the two trees as games. No tier is at stake and none is recorded.

## What the arms show that the artifacts do not

The operator (2026-12-15): "this is the first time any model has completed the functional phase with in the grinder
time limit." The after arm's mission ran its functional sweep, test gate and quality gate and ended "top_phase
'quality' satisfied — mission complete at ceiling" at 88 minutes of a 2-hour wall. The before arm was in its
functional sweep when it was stopped at 123 minutes.

From each arm's trace summary (`<batch>/muse-glimmer-30b-cuda_agent/history/runs/*.summary.json`):

| | before | after |
|---|---|---|
| wall | 123.2 min (stopped) | 87.7 min (completed) |
| decode speed | 82.5 tok/s | 77.3 tok/s |
| fresh prefill speed | 3,184 tok/s | 2,971 tok/s |
| share of wall in inference | 92.7 % | 90.9 % |
| tokens generated | 483,167 (reasoning 172,773) | 315,582 (reasoning 116,897) |
| fresh prefill tokens | 1.70 M | 1.49 M |
| inferences / sessions / cycles | 1,111 / 93 / 181 | 984 / 55 / 110 |
| context refreshes | 4 | 3 |

The after arm decoded about 6 % slower per token and finished in 71 % of the before arm's wall on 65 % of its
generated tokens: the gain is in tokens not spent, not in speed.
