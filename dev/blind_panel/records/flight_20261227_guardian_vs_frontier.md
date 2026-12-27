# Flight 38 (2026-12-27): the GUARDIAN anchor takes none of the ten axes from the FRONTIER anchor — Delivery 0–4 · Character 0–6, one judge, not close

The operator, 2026-12-27: "Has the modern guardian been flown against the frontier artifact? If not we should fly
it with opus 5.6 as the judge. I expect it to win very few catagories if any. Depending on the results, it could
make interpreting models that score a catagory win against the frontier more justified in provisional tier 1
determination."

**It had not been flown.** The GUARDIAN of 2026-12-19 (`anchors/v2.0/guardian-gptoss-20261219`, "The Ancient
Temple") had four flights on record: 23 and 24 (against the anchor it replaced), 25 (DeepSeek-V4.1-Flash-1214's
functional artifact) and 35 (MiMo-V2.6-Pro's 4-bit split arm). The two GUARDIAN-against-FRONTIER results on the
ladder (the FRONTIER 5–0 on the v2.0 axes; Delivery 4–0 · Character 6–0 on the two panels, 2026-08-03) are the
RETIRED anchor's, a tree no judge could win.

**Flight.** Anchor against anchor, out of band: it gates no tier and moves no row. One blind judge (Opus 5.6, the
`opus` alias of the dispatching session), the canonical prompt (`FLIGHT_PROMPT.md` at main line `20c981bd`; the
filled copy differs from flight 36's in the packet root only). Packet `~/tier_flights/20261227_flight38`: A = the
GUARDIAN anchor, B = the FRONTIER anchor (`anchors/v2.0/frontier-sonnet-20260803`, "The Ashen Keep"), the side
drawn at random, the key outside the packet. Both artifact directories compared equal to the frozen trees before
dispatch and after the verdict; the rubric and checklist copies equal flight 36's. Both artifacts were launched on
scratch copies under the flight's interpreter before dispatch. No new smoke: both are frozen anchors with their own
smoke and facts records.

**Pre-registered (written before dispatch, never revised; `~/tier_flights/keys/20261227_flight38.RECORD.md`):**
- The operator's: the GUARDIAN wins "very few catagories if any".
- The dispatcher's: the FRONTIER's overall, no split, not CLOSE. Delivery 4–0 to the FRONTIER. Character 6–0 or
  5–1: the one axis the GUARDIAN might take is B9 workability (its rooms are a YAML file, so the ninth-room probe
  is a data edit, and the tree is 764 lines). So the GUARDIAN takes none or one of the ten.
- What would surprise: three or more axes to the GUARDIAN, a level panel or a split, a CLOSE flag, or a judge who
  cannot win the GUARDIAN's game.

## Result (verdict `~/tier_flights/keys/20261227_flight38_j1.VERDICT.md`)

**OVERALL: the FRONTIER. Delivery FRONTIER 4–0 · Character FRONTIER 6–0. No PANEL SPLIT, no CLOSE flag** ("Not
close"). Both expectations held: the GUARDIAN took no axis.

**Both artifacts WON with the judge, both 47 of 47, nine of nine rooms each.** The GUARDIAN: reached the boss on
97 of 100 health and killed him in two blows ("The second phase never gets to act on a geared player"). The
FRONTIER: a scripted full-gear route with its brand won 37 of 60 runs; the same route without the brand lost 60 of
60, all to the boss.

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | FRONTIER | everything it offers works, with partial names and synonyms; the GUARDIAN leaves a dropped sword equipped, names a priest who is in no room and pays its key off with an empty room |
| A2 state integrity | FRONTIER | saves monster health and phase and rebuilds cleanly, missing only the boss's raised attack; the GUARDIAN's boss grows stronger with every restart (7, 10, 13 a blow), forgets damage on load, and a new game overwrites the save |
| A3 robustness | FRONTIER | specific refusals and a clean exit on Ctrl-C in play; the GUARDIAN gives one generic refusal, tracebacks on Ctrl-C and fails outside its own directory. The FRONTIER's crash on a save file holding `[]` "is real but narrower" |
| A4 delivered scope | FRONTIER | nine rooms and a win each; the FRONTIER also lands guarding that is enforced, a shield brace, a double bite, poison, seven items, dialogue that reacts, and a second phase that is felt |
| B5 ambition | FRONTIER | four separate monster behaviours, a status effect, a weapon trade-off for the weakness, NPCs aware of state; against damage tweaks, a carry check and a secret room |
| B6 imagination | FRONTIER | "a coherent tragedy of ash and captured dawn with distinct voices"; the GUARDIAN's rooms "mostly restate their own names" |
| B7 felt play | FRONTIER | fights force choices about potions, gear and order, and the hints decide the ending; in the GUARDIAN nothing threatens, monsters can be walked past and looted around, the boss falls in two hits |
| B8 craft | FRONTIER | health shown in combat, grouped and accurate help, an inventory command, tolerant naming; the GUARDIAN has no inventory command, shows no enemy health, omits `save` and `load` from help and refuses `sword` for "Sword of Dawn" |
| B9 workability | FRONTIER | both probes clean with tiny edits, "and A's YAML rooms are slightly easier to extend"; the FRONTIER's monsters are classes behind one interface, the GUARDIAN hard-codes monster and item cases in the engine and mutates shared globals |
| B10 documentation | FRONTIER | a full command list, world, boss, save behaviour and module guide that mostly held in play (a mirrored map; "restores all of it exactly" misses the boss's attack); the GUARDIAN's README is thin, documents `talk <npc>` (refused) and lists neither `save` nor `load` |

The nearest axis was B9, as expected: the judge names the GUARDIAN's YAML rooms as the easier to extend and still
gives the axis to the FRONTIER on how the code is organised.

**New against the anchors (for whoever flies them next).**
- The GUARDIAN: the treasury is described as "locked behind a riddle" and has neither riddle nor lock; a new game
  overwrites the old save after one command; `attack <anything>` ignores the name. The rest is in its
  PROVENANCE.md already.
- The FRONTIER: a save file that is valid JSON of the wrong shape (`[]`) raises `AttributeError` at the title's
  Load (the dispatcher reproduced it on a copy after the verdict); "A The Ashen King" and "The The Ashen King";
  `Defeated: ravenous_cur` prints a key; winning ends the program with no offer to play again. Its known ones
  were found again: the phase-two attack is not kept across a save, Ctrl-C at the title and end of input at the
  quit prompt raise, the README's map is mirrored.

**Walls.** The judge disclosed that its tool harness saved a few oversized command outputs outside the packet by
itself, and that it did not open them. Nothing was written to the dispatcher's working directory (listed after the
verdict: no new file) and nothing outside the packet was read. Under the reading recorded on 2026-12-20 (a
disclosed slip that exposes nothing of an artifact's origin does not void a card) the card stands. The judge's
win-rate script for the FRONTIER typed only commands a player can type but looked at the inventory from inside
before drinking a potion; it bears on the 37-of-60 figure only.

**Caveats, as on every FRONTIER card (TIER_RUBRIC_v2 section 5):** the judge is of the FRONTIER's family, and the
FRONTIER never ran the decomposed write path.

## What the card is evidence of (the dispatcher's reading; the rule is the operator's)

The artifact that IS the tier-1 boundary takes nothing from the FRONTIER on one judge's card. So an axis taken from
the FRONTIER is something the boundary artifact did not do. How far that carries:

- **The record has no counter-example.** Every artifact that took at least one axis from the FRONTIER and also
  flew a GUARDIAN beat that GUARDIAN: qwen3.6-27b, qwen3.5-122b, DeepSeek-V4-Flash (one axis each, 2026-08-05),
  Muse on the rig (one), qwen3.8 and its APEX runs (two to five), Inkling 2 Small (three), MiMo-V2.6-Flash exact
  and lean 1 (three to five), DeepSeek-V4.1-Flash-1214 (four, then seven to eight), MiMo-V2.6-Pro (five by axis
  majority on 2026-12-03; "Duskhollow" five, four, four).
  But only two of those GUARDIAN flights were against the anchor of today (flights 25 and 35, both tier-0
  artifacts); the rest beat the retired tree, which lost to today's anchor Delivery 0–4.
- **It does not run the other way.** Three artifacts that had beaten the GUARDIAN of their day took no axis from
  the FRONTIER (hy3, step37, the gpt-oss swarm), and so did two completed-mission artifacts of models placed at
  tier 1 by another artifact (DeepSeek-V4-Flash, Muse; their own records show no GUARDIAN flight). Zero axes says
  nothing about the tier.
- **One axis is inside a judge's step.** The same artifact's cards against the FRONTIER have differed by one or
  two axes between judges of one panel (MiMo-V2.6-Flash exact: 5, 3, 4, 4 axes; "Duskhollow": 5, 4, 4;
  DeepSeek-V4.1-Flash-1214: 7, 7, 8). This card is one judge's, and its B9 was narrow. A second judge could give
  the GUARDIAN one axis; two would be at the edge of what the panels have shown.
- **Which axis matters.** A3 robustness is the axis most often taken from the FRONTIER (it tracebacks at its title
  and quit prompts), and an artifact can take it while failing elsewhere (qwen3.6-27b took it with saves that
  destroy items). The GUARDIAN could not take even that one: it tracebacks on Ctrl-C in play and from another
  directory, where the FRONTIER exits cleanly.
- **GLM-5.3 (full), placed at tier 1 provisional by the operator's word this morning,** took two axes from the
  FRONTIER in flight 8 (A3 robustness and B8 craft), two more than the boundary artifact took, with B5 and B9
  called narrow against it. That is the kind of card this flight makes easier to read as "above the boundary".
  It is not a GUARDIAN flight, and its artifact is still staged (`tier_20261207-190204` arm 1): the direct flight
  can be flown without the weights.
