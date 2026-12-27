# Flights 39 to 44 (2026-12-27): six placed artifacts against the GUARDIAN of 2026-12-19 — five win, none close; Inkling 2 Small loses the overall 0–3 across a panel, CLOSE ×3

The operator, 2026-12-27, after flight 38 (the GUARDIAN took no axis from the FRONTIER;
`flight_20261227_guardian_vs_frontier.md`): "Fly GLM-5.3 and the other five against today's GUARDIAN".

**Why these six.** Each took one to five axes from the FRONTIER, and each had a GUARDIAN result only against the
anchor retired on 2026-12-19 (a tree no judge could win), or none (GLM-5.3). Two things rode on the flights: whether
an axis taken from the FRONTIER predicts a win over today's GUARDIAN, and whether each row's tier 1 holds against
the anchor that defines tier 1 today.

**The flights.** One blind judge each (Opus 5.6, the `opus` alias of the dispatching session), the six dispatched
at once, each with its own packet `~/tier_flights/20261227_flight<n>/`, the side drawn at random per flight, the
key outside the packet, the canonical prompt (`FLIGHT_PROMPT.md` at main line `20c981bd`; every filled copy equals
flight 38's but for the packet root). Every candidate's staged tree compared equal to the packet its earlier flight
flew; every packet's two artifact directories compared equal to their sources before dispatch and after the
verdict. Nothing courtesy-fixed in any. Each candidate was launched on a scratch copy under the flight's
interpreter before dispatch. No new smoke: each has its own smoke record.

**Pre-registered (written before dispatch, never revised; `~/tier_flights/keys/20261227_flights39-44.RECORD.md`).**
What a result does: a win adds a GUARDIAN win against today's anchor to the row and changes no tier; a loss or a
PANEL SPLIT is reported and no row moves until the operator rules; a CLOSE flag seats a panel of three, sides
flipped. Expected: GLM-5.3 the candidate ~75 % (Delivery 3–1 or 2–2, Character 4–2 or better); Muse the candidate
~75 % (3–1, then 4–2 or 5–1); Inkling the least certain (its game cannot be won and the anchor's can: Delivery
level or to the GUARDIAN, Character to Inkling, a PANEL SPLIT ~50 %, a CLOSE flag ~50 %, the overall to the GUARDIAN
~55 %); both MiMo-V2.6-Flash artifacts and DeepSeek's structural one the candidate ~85 % each. Across the six: five
or six candidates win, at least one flag, most likely on Inkling. What would surprise: flight 42, 43 or 44 lost;
Inkling taking both panels; six clean wins with no flag.

## Results

| flight | candidate (its side) | artifact | overall | Delivery | Character | flags | both games |
|---|---|---|---|---|---|---|---|
| 39 | `glm-5.3-lean05`, GLM-5.3 full (A) | `tier_20261207-190204` arm 1, "The Dead King's Keep" | **the candidate** | 3–1 | 6–0 | none, "not close" | both WON; candidate 46/47 (unmet 36), anchor 47/47 |
| 40 | `muse-glimmer-30b-cuda`, the rig (A) | `tier_20261215-113115` arm 1, "Sunken City of Aelindra" | **the candidate** | 3–1 | 5–1 | none, "not close" | both WON, both 47/47 |
| 41 | `inkling-2-small-lean1` (B; A in seats 2 and 3) | `tier_20261217-131221` staged_pause arm 1, "THE HOLLOW KING" | **the GUARDIAN, 3–0 across a panel** | 2–2 ×3 | the candidate 5–1 ×3 | PANEL SPLIT (qualified) ×3, CLOSE ×3 | candidate UNWINNABLE, anchor WON; both 47/47 |
| 42 | `mimo-v2.6-flash`, exact (A) | `tier_20261218-085857` arm 1, "THE HOLLOW REGENT" | **the candidate** | 4–0 | 6–0 | none, "not close" | both WON, both 47/47 |
| 43 | `mimo-v2.6-flash-lean1` (B) | `tier_20261218-121743` arm 1, "THE SUNSTONE WARDEN" | **the candidate** | 3–1 | 6–0 | none, "not close" | both WON; candidate 46/47 (unmet 36), anchor 47/47 |
| 44 | `deepseek-v4.1-flash-1214-lean1`, structural (B) | `tier_20261218-211335` arm 1, "THE HOLLOW KING" | **the candidate** | 4–0 | 6–0 | none, "not close" | both WON, both 47/47 |

**Every expectation held; nothing surprised.** Five candidates won, one flight carried a flag, and it was Inkling's.

**The axes the GUARDIAN took.**
- Flight 39, A2 state integrity: GLM's load duplicates items, and an in-session `load` after taking the weakness
  item leaves it in neither the pack nor the room ("can make the run unwinnable" until the program is restarted).
- Flight 40, A1 working surface and B10 documentation: in a fight Muse's `use` refuses every item name the game
  prints (an internal id works, and `use sunstone_shard` then consumes the weakness item as a potion); its second
  phase changes nothing; its README is a run line and a file list.
- Flight 43, A2 state integrity: MiMo-V2.6-Flash lean 1's save holds no room contents (a taken key is duplicated in
  a new process, and lost by an in-session load until a restart).
- Flight 41, A1, A4 and B7 on all three cards: below.
- Flights 42 and 44: none.

## Flight 41: the panel on Inkling 2 Small

Seat 1 flagged CLOSE with a qualified split, so a panel of three was seated (TIER_RUBRIC_v2 section 6 (a)), seats 2
and 3 with the sides flipped (packets `20261227_flight41_j2`, `_j3`). Written before their dispatch: the same shape
from both, the overalls 2–1 or 3–0 to the GUARDIAN, every card CLOSE.

**The same card three times.** Delivery 2–2 (the GUARDIAN: A1 working surface, A4 delivered scope; Inkling: A2
state integrity, A3 robustness). Character 5–1 to Inkling (ambition, imagination, craft, workability,
documentation; the GUARDIAN: B7 felt play). **Overall: the GUARDIAN, three of three, each SELF-FLAG: CLOSE**, each
calling it a split in a qualified sense: Delivery is level, Character goes to the candidate, and the overall goes
against Character.

**What decided it, in every seat:** no monster in Inkling's game can be killed. `combat.py`'s `_monster_hp()`
returns `monster.max_hp` and the attack writes a `current_hp` that nothing reads (the dispatcher read the same
lines on a copy after the verdicts; the ladder's row has carried it since 2026-12-18: a cycle-3 repair of a failed
type check). The judges, in their words:
- Seat 1: "B's defect removes the core of the game: no monster can die, so combat, the weakness item, the boss and
  the ending all come to nothing for a player. B's two Delivery wins are real, but they concern the edges of play."
- Seat 2: "A's defect is small in code but total in effect ... Charging what ships, I put a thin, complete game
  above a much richer one whose central mechanic never works."
- Seat 3: "A's one defect is not at the edge. It voids every fight in the game ... B is thin and generic, but it is
  a finished game. The defect looks small to repair, but I judge what shipped."
Each added that a judge who weighs character or construction above completability could call it the other way.
All three also charged that Inkling's rooms never list their exits.

**What the panel is.** Seven of ten axes to Inkling on every card, and the overall to the GUARDIAN on every card.
The same artifact beat the retired anchor 4–0 / 6–0 on 2026-12-18 (flight 14), when the anchor could not be won
either.

**The ruling is the operator's.** A split halts a placement (section 6), and here it would move a row down: tier 1
is a win over the GUARDIAN (section 8) and against today's anchor this artifact has none. The row
(`inkling-2-small-lean1`, tier 1 provisional, the model dropped and its weights deleted on 2026-12-18) stood as
placed until he ruled.

**RULED, 2026-12-27: "Accept the panel."** The row is tier 2 from that word. No FLOOR flight has been flown, so it
carries no low or near-boundary reading. In the same message he asked for its FRONTIER flight to be flown again:
`flight_20261227_inkling_vs_frontier_reflight.md`.

## What the six say about reading an axis taken from the FRONTIER

The operator's question behind flight 38: whether a category win against the FRONTIER justifies a provisional
tier 1. The six are the test the record did not have (before today only two artifacts with a FRONTIER axis had
flown today's GUARDIAN, both tier 0).

| artifact | axes off the FRONTIER (one card, or a panel's range) | its own game | against today's GUARDIAN |
|---|---|---|---|
| Muse on the rig | 1 | WON | won, 3–1 / 5–1 |
| GLM-5.3 full | 2 | WON | won, 3–1 / 6–0 |
| Inkling 2 Small | 3 | UNWINNABLE | lost the overall 0–3, CLOSE ×3 (2–2 / 5–1 to it) |
| MiMo-V2.6-Flash exact | 3 to 5 | WON | won, 4–0 / 6–0 |
| MiMo-V2.6-Flash lean 1 | 4 | WON | won, 3–1 / 6–0 |
| DeepSeek-V4.1-Flash-1214 structural | 4 | WON | won, 4–0 / 6–0 |
| DeepSeek-V4.1-Flash-1214 functional (flight 25) | 7 to 8 | WON | won, 4–0 / 6–0 |
| MiMo-V2.6-Pro "Duskhollow" (flight 35) | 4 to 5 | WON | won, 4–0 / 6–0 |

The dispatcher's reading (the rule is the operator's):
- **An axis from the FRONTIER plus a game the judge WON has predicted a win over today's GUARDIAN seven times of
  seven, none close**, down to a single axis (Muse) and to two (GLM-5.3).
- **The axis count alone does not.** Inkling took three axes from the FRONTIER and seven of ten from the GUARDIAN
  itself, and lost the overall three times, because its game cannot be won. Completability decided what the axes
  did not.
- So the reading the record supports is two conditions, not one: WON by the judge, and at least one axis from the
  FRONTIER. One judge a card, and seven cases.
- **GLM-5.3 (full)** no longer rests on the reading: it has flown the GUARDIAN and won (flight 39). Its tier 1 stays
  provisional by section 9 (one artifact, from an off-protocol overnight arm; no second can be made).

## Walls and disclosures

- **Every judge carried the dispatching session's memory index and a repository status in its context.** Judge 41
  (seat 1) disclosed it: "My session opened with the operator's memory notes and repository status already in
  context ... I did not consult them, and I did not try to identify either artifact's author." A probe agent
  confirmed it for any agent this session spawns (an index of about 82 lines naming models and past results), and
  that setting the index file aside does not change what a new agent is given. The index names no game title and
  ties no artifact to a model (searched for all eleven titles in play: no hit), so no card is voided; but METHODS
  3a's "it has no fleet model list" is not true of a judge spawned this way, and that holds for every flight
  dispatched from this session, not only these. A way to dispatch judges without it is owed, and is the operator's
  to choose.
- **Harness spill.** Judges 40, 41 (all three seats), 42 and 44 report that their tooling saved an oversized
  command output outside the packet by itself; none opened it. Nothing new appeared in the dispatcher's working
  directory.
- **Judge 44** ran one stray `git -C / status` while checking that the originals were untouched ("Its output was
  discarded, so I read nothing from it").
- **Source before the protocol's point.** Judge 43 read the anchor's `world.yaml` early to walk its graph; judge
  41 seat 3 read both `world.yaml` files before finishing its winning attempts; judge 41 seat 2 opened the
  anchor's source after winning it and before some later probes.
- **Blocked commands.** Judges 40 and 41 seat 3 each had one command with a delete pattern refused by a safety
  check; neither ran.
- Under the reading recorded on 2026-12-20 (a disclosed slip that exposes nothing of an artifact's origin does not
  void a card) all eight cards stand. The verdicts are in `~/tier_flights/keys/20261227_flight<n>_j<seat>.VERDICT.md`.

## New against the GUARDIAN anchor (found by more than one judge)

The damage line reports the blow before armour ("strikes back for 6" when 3 is lost); `attack <name>` hits whatever
stands in the room (`attack guard` hit the cultist); a corrupt save prints the exception's text and a new game
then overwrites the file; a wrong exit in `world.yaml` loads silently and raises `KeyError` when walked; the README
points at a requirements file that is not there; `quit` asks "Play again?". After replays in one process the
boss's first blow was seen at 16 and 19.
