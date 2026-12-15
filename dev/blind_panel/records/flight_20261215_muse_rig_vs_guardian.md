# flight_20261215 — PLACEMENT FLIGHT: muse-glimmer-30b on the rig (session-history build) vs GUARDIAN — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261215_flight11`.
The operator (2026-12-15): "Go ahead and have muse's artifact judged against the guardian, then tentatively, the
frontier artifact." §6: the GUARDIAN flight comes first; the FRONTIER flight follows a win.

**Why this model flies again.** Its standing record (`tier_20260815-115356` arm02, 2026-08-15, GUARDIAN won 4–0 /
5–1) was made on the Mac with no working drafter. The operator's ruling of the same day: a record names its machine,
and a model that fits the rig is flown on the rig.

**The candidate.** `muse-glimmer-30b-cuda`, grinder league, `game_challenge_tier`, the tree at `f6166f35` (sessions
hold the template's history), batch `~/ouroboros-runs/tier_20261215-113115` arm01. **Machine:** the rig, 2x RTX 3090
(24 GiB each, NVLink), the DFlash drafter on, bundle `fork-b11372`. The mission completed on its own in 88 minutes
of the 2-hour wall (36 of 36 goals; decode 77.3 tok/s, 315,582 tokens generated): the first arm of any model to
finish the functional phase inside the grinder wall (operator, 2026-12-15). Nothing courtesy-fixed. It is the
"after" arm of the same day's A/B (`flight_20261215_muse_history_ab.md`), whose smoke
(`~/tmp/editing_pass/gpu/ab/SMOKE.md`) and four judges all found it winnable at 47/47, with one cross-module seam
(no printed item name is accepted by `use` in a fight).

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block with the packet root and the box's interpreter filled in by
script, written to `FLIGHT_PROMPT.txt` in the packet root (byte for byte flight 9's apart from the packet path). The
dispatch message named that file and added only that the shell starts in a directory the file forbids.

**Key:** `~/tier_flights/keys/20261215_flight11.KEY.txt`, outside the packet root; the side DRAWN (`secrets.choice`).

## Expectation: written 2026-12-15 14:17, before dispatch

Overall: the candidate, without a CLOSE flag. Delivery: the candidate 3–1 or 4–0 (in the December flights the
GUARDIAN could not be won at all, while four judges won this artifact; the axis it may lose is robustness, for its
Ctrl-C tracebacks). Character: the candidate by a clear count.

**What would surprise:** a CLOSE flag, or the GUARDIAN taking Delivery.

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261215_flight11_j1.VERDICT.md`)

**Key:** A = the candidate ("Sunken City of Aelindra"), B = the GUARDIAN anchor.

**OVERALL: the candidate. Delivery candidate 4–0 · Character candidate 5–1. No PANEL SPLIT, no CLOSE flag.** As
expected before dispatch. The GUARDIAN flight is won; by §6 the FRONTIER flight follows
(`flight_20261215_muse_rig_vs_frontier.md`).

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | candidate | win, defeat and restart, save/load, branching dialogue, three monster behaviours and the weakness all work; the GUARDIAN has no win, no restart, no item use in combat, a dead weakness, ghost monsters |
| A2 state integrity | candidate | an explicit save that survives a full round trip in a new process; the GUARDIAN brings defeated monsters back and saves a dead player into a game with no way back |
| A3 robustness | candidate | bad input in combat is refused without costing a turn, tracebacks only on Ctrl-C and end of input at the dialogue prompt; the GUARDIAN turns every typo in combat into an attack and crashes on end of input at its title and in combat |
| A4 delivered scope | candidate | 8 rooms, 3 monsters, a two-phase boss, dialogue trees, save/load, tests; against 6 rooms, 2 monsters, one-line NPCs and no win |
| B5 ambition | candidate | a key-locked gate, numbered dialogue trees, three behaviour scripts, a phase threshold, a carried weakness |
| B6 imagination | candidate | a drowned city whose sovereign fears the sun, against a goblin, an orc and a dragon |
| B7 felt play | candidate | gated discovery, hints that lead to the shard, a combat display; charged at full weight: mid-fight healing does not exist for a player |
| B8 craft | **GUARDIAN** | outside combat its surface is more tolerant (synonyms, partial names, bare directions, a fuller help screen); the candidate refuses in combat the item names it prints |
| B9 workability | candidate | both probes data-only; cleaner module boundaries and passing tests, against a single 809-line module with dead code |
| B10 documentation | candidate | thin but nothing false; the GUARDIAN's README makes at least five claims play contradicts |

**Facts.** The candidate: WON (twice, with and without the shard), 47/47, NEAR-FULL, all 8 rooms reachable, nothing
unplaced. The GUARDIAN: UNWINNABLE (no win state in the tree, and the boss cannot be killed inside the health
budget), 41/47, SIGNIFICANTLY-DEVIATED on the core-loop trigger.

**On the candidate, for its record** (all found in the A/B flights too): in a fight `use` refuses every printed item
name, and by internal id it consumes any held item, the weakness shard included (`combat.py` reads a
`GameState.items` that `models.py` does not carry; the shipped test types the id); the second boss phase changes
nothing; a chosen dialogue option answers only on the next `talk`; a dropped weapon stays equipped; Ctrl-C tracebacks
at every prompt and end of input at the dialogue prompt; a save made before a world edit crashes in the new room.

**Standing.** Tier 1 on a rig record. The operator (2026-12-15, after the FRONTIER flight): "Go ahead and take
today's updates to muse's tier performance." The four muse configs' `tier:` stubs carry this run from that word on
(run_date 2026-12-15, run_minutes 88, the rig), and `TIER_JUDGEMENTS.md` has the entry.
