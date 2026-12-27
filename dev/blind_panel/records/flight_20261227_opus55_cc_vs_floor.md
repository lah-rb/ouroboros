# Flight 46 (2026-12-27): the Claude Code build by Opus 5.5 against the FLOOR, the first flight on the v2.2 card — all ten axes to the build, "total" on three, the gate ONLY the build

The operator, 2026-12-27, accepting "total" as the name of the top margin step: "Total looks like it is worth
accepting. Fly the opus artifact against the floor, and total should see use." In the two prototype rounds the top
step had been used on none of 70 axis calls under its tuned definition: nothing in the three artifacts flown fails
an axis's job entirely.

**Flight.** Out of band: a perspective artifact against the bottom anchor. It places nothing and moves no row.
Packet `~/tier_flights/20261227_flight46`: A = the Claude Code build by Claude Opus 5.5
(`anchors/v2.0/frontier-candidate-cc-opus55-20261219`, "Hollowmere: The Hollow King"), B = the FLOOR anchor
(`anchors/v2.0/floor-devstral-20260820`), the side drawn, the key outside the packet. The card is TIER_RUBRIC v2.2
(this branch at `87126141`): the packet's RUBRIC.md is v2.2 and the prompt is FLIGHT_PROMPT.md with its two
placeholders filled. One blind judge, Opus 5.6 (the `opus` alias of the dispatching session).

**What has to be read into it.**
- **The judge is not the one the operator asked for on 2026-12-20** ("fable ... is the model I would want to judge
  the opus artifacts"). He named no judge for this flight and the standing default (an Opus subagent) was used. An
  Opus judge on an Opus build is the family caveat of section 5 at its sharpest. Against the FLOOR the direction
  was not in question; the margins are what a same-family judge could inflate. **Told, he ruled (2026-12-27): "You
  ran the correct judge in this case. As you stated, the direction was not in question and the bias if anything
  highlighted how the judge could apply 'total'."** The card stands as flown.
- Every judge spawned from the dispatching session carries its memory index in context
  (`flight_20261227_six_vs_todays_guardian.md`).

**Before dispatch: the FLOOR anchor could not start.** The launch check on a scratch copy met `FileNotFoundError:
world.yaml`. The artifact's own `.gitignore` ignores `*.yaml`, so the world file was never committed when the
anchor was frozen on 2026-08-20; it existed only on the Mac. It was recovered from the Mac's original staged tree,
restored (`4ac3b111`; the anchor's PROVENANCE.md has the account), and the packet's FLOOR side rebuilt. On a copy
it then started, took an item by its internal id only, and `save` raised `NameError`: its recorded defects.

**Pre-registered (before the repair and before dispatch; `~/tier_flights/keys/20261227_flight46.RECORD.md`):** the
build COMPLETES, the FLOOR BLOCKED on steps 2, 3 and 4, the gate ONLY the build and deciding; all ten axes to the
build; "total" on two to four axes (A2 ~80 %; A1 or B7 ~50 % each; B8 ~40 %), the rest "far" with at most two at
"significant" (B9, B5); the overall "total" (~55 %) or "far". What would surprise: "total" unused, any axis to the
FLOOR, a step ruled against the FLOOR's recorded defects, a CLOSE flag.

## Result (verdict `~/tier_flights/keys/20261227_flight46_j1.VERDICT.md`)

**OVERALL: the build, margin "total". THE GATE DECIDES, and the judge's own weighing agrees. Delivery 4–0 ·
Character 6–0. No PANEL SPLIT, not CLOSE.** Every expectation held.

**The main job.**

| step | the Opus build | the FLOOR |
|---|---|---|
| 1 new game | done | done |
| 2 win by play and be told so | done: "VICTORY … Hollowmere is free. … Foes defeated 4 of 4" | **cannot**: the boss dies ("You defeated the The Dark Sovereign!") and play returns to the prompt; no win state exists in the tree |
| 3 save, leave, load, carry on | done: the title's Continue lists the save; stats, gear, map and dead monsters come back | **cannot**: `save` and `load` each end the program with `NameError` |
| 4 die and take the restart | done: "YOU HAVE FALLEN … [R] Restart …", a clean start | **cannot**: "You have been defeated." and play continues at "Health: -6"; `new` resets the player and not the world |
| **state** | **COMPLETES** | **BLOCKED** (steps 2, 3, 4) |

Conformance: the build 47/47, NEAR-FULL; the FLOOR 36/47, SIGNIFICANTLY-DEVIATED on both triggers.

**The card.**

| axis | choice | margin | the judge's reason, shortened |
|---|---|---|---|
| A1 working surface | the build | **total** | everything it offers works; the FLOOR's documented movement, item names, save, load, status and flee all fail |
| A2 state integrity | the build | **total** | a full round trip; the FLOOR crashes on save and on load, and `new` keeps the old world |
| A3 robustness | the build | far | clean refusals almost everywhere; the FLOOR crashes on its own verbs and misreads its own help syntax, though unknown words and bad exits are refused cleanly |
| A4 delivered scope | the build | far | a complete game; eight walkable rooms with one-command fights and no ending |
| B5 ambition | the build | far | four enemy behaviours, telegraphs and counters, a two-phase boss, conditional dialogue; one shared fight loop and a double-damage locket |
| B6 imagination | the build | far | a specific world, distinct voices, an earned ending; stock gothic with a few pleasant room lines |
| B7 felt play | the build | **total** | tense fights and people who change how you play; the FLOOR hides its items, monsters and exits and settles each fight in one line |
| B8 craft | the build | far | accurate help, health bars, aliases, a map; help that teaches a movement form that fails, printed names refused |
| B9 workability | the build | significant | both took the probe in one data file; clean behaviour classes and a useful suite against broken seams and failing tests |
| B10 documentation | the build | far | a README that matched play and explains extension; one that claims flee, status, talk to, go north and saving, all contradicted by play |
| **gate** | ONLY the build | | it decided the overall; own weighing agreed |
| **overall** | the build | **total** | decided by: the gate, and independently A1, A2, B7, B5 |

**The top step in use.** Three axes of ten, and the overall: the first use of "total" on any card. Each is a
case of the definition and not of confidence: on A1, A2 and B7 the FLOOR has nothing to set against the winner
(nothing persists at all; a player cannot find or name an item; fights are one line). Where the FLOOR still does
part of the axis's job the judge stopped at "far" (A3: it refuses unknown words cleanly; A4: its rooms can be
walked) and at "significant" on B9, where its data file took the probe as well as the build's did.

**New against the Opus build:** bytes on standard input that are not UTF-8 raise a traceback (a typist will not
meet it); the throne hall says its doors shut for "a fight to the end" and `flee` still leaves it; `get the sword
and draught` is not understood; one of its 60 tests asserts the literal text of a weapon's attack and fails when
the number is changed. The judge read its README, which carries a walkthrough, before playing, and says every step
used was also given in play.

**New against the FLOOR:** `if "defeated" in result` also matches "You have been defeated.", so dying removes
the monster; `status` and `flee` are in its README and not in its parser; `talk to knight` is read as a person
called "to knight"; it raises on end of input. The rest is in its PROVENANCE.md. The judge passed its id-only
parser only by reading the source, and says so.

**Walls.** The judge's harness saved two overflowing outputs outside the packet and moved one hung helper process
to the background; the judge opened none of it. Both artifact directories compare equal to their trees after the
verdict. Under the reading of 2026-12-20 the card stands.
