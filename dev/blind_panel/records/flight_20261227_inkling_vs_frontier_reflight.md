# Flight 45 (2026-12-27): Inkling 2 Small's artifact against the FRONTIER again — the same card as flight 13, axis for axis (the FRONTIER, Delivery 3–1 · Character 4–2; Inkling: A3, B6, B9)

The operator, 2026-12-27, after ruling "Accept the panel." on flight 41 (Inkling lost the overall to today's
GUARDIAN 0–3, CLOSE ×3): "I am now suspiscious of inkling having taken the frontier axis as reported earlier. Can
you refly that artifact against the frontier and compare the original results to the new flight results?"

## The two flights

| | flight 13 (2026-12-18) | flight 45 (2026-12-27) |
|---|---|---|
| the two trees | `tier_20261217-131221` staged_pause arm 1 ("THE HOLLOW KING") and `anchors/v2.0/frontier-sonnet-20260803` | the same: both packet directories compare equal to flight 13's |
| the candidate's side | A (set) | B (set: the other side) |
| judge | one, `claude-opus-5-5` | one, Opus 5.6 (the `opus` alias of the dispatching session) |
| prompt | `FLIGHT_PROMPT.md` of that day | the same but for one added wall (the scratchpad line of 2026-12-18) |
| rubric and checklist copies | v2.1 | the checklist identical; the rubric adds the tier-0 ruling of 2026-12-19 (changelog, sections 5, 6, 8); the axes' text (section 7) is the same |
| the judge's context | this session's memory index, which could not yet hold a flight of this model (it had flown none) | the same index, which now has one line saying this model "lost to the FRONTIER 1-3 / 2-4": the tallies, no game, no axis |

**Pre-registered (written before dispatch; `~/tier_flights/keys/20261227_flight45.RECORD.md`):** the FRONTIER, not
close (~90 %); A3 to Inkling again ~80 %, B6 ~65 %, B9 ~60 %, any other axis below 20 %; Inkling with two to four
axes, the identical card ~35 %. What would surprise: one axis or none, five or more, a CLOSE flag. And how it would
be read: an axis given by both judges on facts that reproduce stands; an axis the two split on is a judgment call
between two cards.

## The comparison

**The same ten votes.** Overall the FRONTIER, "not close", no split, no flag, both times. Inkling's game
UNWINNABLE and the FRONTIER's WON, both 47/47, both times.

| axis | flight 13 | flight 45 | the second judge's reason, shortened |
|---|---|---|---|
| A1 working surface | FRONTIER | FRONTIER | everything listed works through to victory; Inkling's `attack` can never kill anything |
| A2 state integrity | FRONTIER | FRONTIER | saves the whole world, with one phase-2 slip; Inkling does not track monster health at all |
| A3 robustness | **Inkling** | **Inkling** | no tracebacks and strict save checks; the FRONTIER crashes on Ctrl-D at two prompts and on malformed saves |
| A4 delivered scope | FRONTIER | FRONTIER | three distinct fights, a two-phase boss and a win landed; Inkling's combat, phase 2 and ending did not |
| B5 ambition | FRONTIER | FRONTIER | lasting poison, bracing, frenzy, resistance and weakness, dialogue that reacts to deeds and items; Inkling's topic menus and rhythm attacks "are a smaller design" |
| B6 imagination | **Inkling** | **Inkling** | the sold dawn, the black water and the drowned lord "form a more distinctive, unified myth than A's well-written but familiar ash keep" |
| B7 felt play | FRONTIER | FRONTIER | tense fights, healing choices that matter; Inkling's player hits immortal monsters and gets no exits |
| B8 craft | FRONTIER | FRONTIER | shows exits, foe health and combat options; Inkling hides exits, always shows full monster health, prints "the The Hollow King" |
| B9 workability | **Inkling** | **Inkling** | both probe changes data-only in one validated file, logic apart from input and output; "The missing health field is a real repair job, so this is narrow" |
| B10 documentation | FRONTIER | FRONTIER | much fuller, with a mirrored map and one slightly false claim; Inkling's README is brief and does not say its fights cannot be won |
| **tallies** | Delivery 3–1 · Character 4–2 | Delivery 3–1 · Character 4–2 | |

Both judges put the same caveat on B9 (the first: "A's monster-HP seam is a real counterweight"; the second:
"narrow").

## What the agreement is worth

- **The tallies alone are not a clean replication.** The second judge's context held the line "lost to the FRONTIER
  1-3 / 2-4", and it returned 1–3 / 2–4. That line could have anchored a count.
- **The axes are.** The line names no axis. Ten independent forced choices can make 1–3 / 2–4 in sixty ways (one of
  four Delivery axes, two of six Character axes); the second judge returned the first judge's three, each with the
  first judge's reason.
- **The facts under two of the three reproduce without any judge** (the dispatcher, on scratch copies, while flight
  45 flew):
  - A3: Inkling's game gave no traceback on end of input or Ctrl-C at five kinds of prompt (title, main prompt,
    inside a conversation, after a blow, after `quit`) and refused five malformed save files each with a named
    reason. The FRONTIER's game raised on both at its title and at its quit confirmation, and on two wrong-shaped
    saves (`[]`, `{"player": 5}`); it was clean at its main prompt, in a conversation and in a fight.
  - B9: in Inkling's tree a tenth room and a weapon change were made in `world.yaml` alone, save and load worked in
    the new room, and a misspelled exit was refused at startup by name ("room 'village_square' exit 'east' points
    to undefined room 'village_innn'"). In the FRONTIER's tree rooms are `add(...)` calls in `world.py` and weapons
    are in `items.py`; a misspelled exit loads silently and raises `KeyError` when walked.
  - B6 is a judgment of the writing; nothing reproduces it but another reader.
- **Three more judges saw the same strengths the same day against a different opponent.** Flight 41's panel gave
  Inkling A3, B6 and B9 (and A2, B5, B8, B10) over the GUARDIAN on every card.

**So the earlier report stands: this artifact took robustness, imagination and workability from the FRONTIER.**
What flight 41 changed is what those axes mean. All three are properties a game can have while its fights never
end: clean exits and save checks, a myth, a data file behind a validating loader. Neither FRONTIER card was close,
and both judges gave every axis that depends on the game working to the FRONTIER. An axis taken from the FRONTIER
says the artifact does that one thing better than a clean one-shot; it says nothing about whether the game can be
won, which is what decided the GUARDIAN panel.

## New in this flight

- The FRONTIER: a save that names an unknown room raises `KeyError` at the title's Load (reproduced by the
  dispatcher on a copy: `player.location` set to `nowhere`).
- Inkling: with the sword raised so one blow kills, ordinary monsters die and the boss "still reset, announcing
  phase 2 on every blow while continuing to use his phase-1 attack"; no load option on its title screen; going west
  from the forest reaches the inn, and the inn has no east exit.

## Walls and disclosures

- The memory index in the judge's context, as above and as in every flight dispatched from this session
  (`flight_20261227_six_vs_todays_guardian.md`).
- The judge "read all of A's source before its winning runs, not only to explain a failure" (A is the FRONTIER).
- Its tooling saved oversized outputs outside the packet by itself; it did not open them. One cleanup command was
  refused by a safety check. Nothing was written to the dispatcher's working directory, and both artifact
  directories compare equal to their sources after the verdict.
- It noted that the packet's `INSTRUCTIONS.md` describes judging one artifact alone, and followed the flight prompt.
  That file is written by `make_judge_packet.py` for solo scoring and has been in every flight's packet.
- Under the reading of 2026-12-20 the card stands. Verdict: `~/tier_flights/keys/20261227_flight45_j1.VERDICT.md`.
