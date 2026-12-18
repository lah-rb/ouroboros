# flight_20261218 — FRONTIER FLIGHT: the FRONTIER takes the scorecard over MiMo-V2.6-Flash's structural artifact — one judge (CLOSE), then a panel that is not close

**Rubric:** TIER_RUBRIC v2.1 §6: a GUARDIAN winner flies the FRONTIER for the scorecard. Out of band: it moves no
ladder position and gates no tier. One Opus judge (a freshly spawned subagent). Flight 16 was VOID (below); the
flight of record is its re-flight, flight 17, packet `~/tier_flights/20261218_flight17`.

**The candidate.** `mimo-v2.6-flash` (MiMo-V2.6-Flash-RL, 309B, NVMe-streamed, EXACT, 58 expert slots at a 114,688
context), `game_challenge_tier` with `--top-phase structural`, batch `~/ouroboros-runs/tier_20261218-085857` arm01
("THE HOLLOW REGENT"): 83 minutes, 3 cycles, eight files from one build turn, no functional sweep. The same staged
tree flight 15 flew, nothing courtesy-fixed. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**The anchor.** `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep"), a single shot. Its
machine is not recorded.

**What is known going in.** Flight 15 (GUARDIAN): the candidate 4–0 / 6–0, WON twice at 47/47. Its faults: a fight's
narration is printed only when the fight ends, end of input or Ctrl-C inside a fight is a traceback, an equipped item
leaves the pack, monsters bar no door, room text is fixed. The FRONTIER has been WON by every judge who flew it, at
47/47, with an exact save round trip.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`. Flight 16's was
byte for byte flight 14's apart from the packet path; flight 17's adds the one wall line written after flight 16
(below).

**Key:** `~/tier_flights/keys/20261218_flight17.KEY.txt`, outside the packet root; the side SET (the candidate sat B
in flight 16, so it sits A in flight 17).

## Expectation: written 2026-12-18, before dispatch

Overall: the FRONTIER, ~70 %. Delivery: the FRONTIER 3–1 or 4–0; robustness is the FRONTIER's for the traceback
inside a fight, and the axis the candidate can take is state integrity, where its save carries each monster's health
and the boss's phase. Character: the FRONTIER 4–2; the candidate's two would be imagination and workability (its
world is one JSON file that its loader checks). Felt play and craft go to the FRONTIER for the fight that narrates
itself afterwards. Completability: both WON. A CLOSE flag, ~30 %.

**What would surprise:** the candidate taking the overall (MiMo-V2.6-Pro's full-protocol artifact took it 2–1 across
three judges, all CLOSE); a judge who does not count the deferred narration against it.

## Flight 16: VOID

Its judge reported, in the verdict itself, a breach of the first hard wall: a mistyped redirect wrote an empty file
into the scratchpad directory the judge's own session provides, and the judge listed that directory while removing
the file. That directory is the dispatcher's working directory for this whole session: 850 files, some of whose names
mention models (none ties a name to either artifact, and the judge says it read no file). `FLIGHT_PROMPT.md`: a
violated wall "invalidates the flight". So it is void, whatever it found.

- The verdict as returned is kept, marked void, at `~/tier_flights/keys/20261218_flight16_j1.VERDICT.VOID.md`. For
  the record of what was returned, and for nothing else: the FRONTIER overall, Delivery 3–1, Character 3–3, not CLOSE.
- The wall now names that directory in `FLIGHT_PROMPT.md` ("Any scratchpad or temporary directory your own session
  offers you is OUTSIDE the packet"), with the incident in the file's notes.
- **Flight 17** is the same two trees with a fresh judge and the sides swapped. The expectation of record is the one
  above, written before flight 16. I have read the void verdict, so I write no second expectation.

## Result of flight 17 (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight17_j1.VERDICT.md`)

**Key:** A = the candidate ("THE HOLLOW REGENT"), B = the FRONTIER anchor. The verdict reports no step outside the
packet.

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | level 2–2 | level 3–3 | **FRONTIER** | **CLOSE**; no PANEL SPLIT |

- The candidate took A2 state integrity, A3 robustness, B6 imagination, B8 craft (narrowly) and B9 workability. The
  FRONTIER took A1 working surface, A4 delivered scope, B5 ambition, B7 felt play and B10 documentation.
- Both WON at 47/47. The judge won the candidate three ways, one of them without the relic and one with no regular
  fight (the relic can be taken with its guardian standing beside it).
- The judge's weighing, with both panels level: the candidate is "the better-built and better-written piece", the
  FRONTIER "the better game"; the fight narration held back until the fight ends, and guards that guard nothing,
  cost more than the FRONTIER's doubled articles, its three prompts that crash on end of input and its reload that
  weakens the boss.

**§6(a): a CLOSE self-flag calls a 3-judge panel.** As on 2026-12-15 (flights 9 and 10) the panel is a new flight
with three fresh judges, the same sides in all three packets, flipped from this one.

## The panel's expectation: written 2026-12-18, before dispatch

I have read two verdicts on this pair, the void one and flight 17's, so this is no blind forecast. The FRONTIER
overall from at least two of three, ~80 %; every judge within one axis of level on both panels; at least two CLOSE
flags of three. Steady to the candidate: A2 state integrity, B9 workability. Steady to the FRONTIER: A1, A4, B7,
B10. The axes I expect the judges to differ on: A3 robustness, B5 ambition, B6 imagination, B8 craft.

**What would surprise:** the candidate taking the panel; a judge who gives either side a panel 4–0.

## Panel result (flight 18, three judges, `claude-opus-5-5`; packets `~/tier_flights/20261218_flight18_j{1,2,3}`, key `~/tier_flights/keys/20261218_flight18.KEY.txt`)

**Key:** A = the FRONTIER anchor, B = the candidate, in all three packets.

**PANEL: the FRONTIER, every seat, none flagging CLOSE. The two clean seats: 2–0. With the held seat: 3–0. With
flight 17's judge: four overalls of four for the FRONTIER, one CLOSE flag of four.**

| | overall | Delivery | Character | flags | verdict |
|---|---|---|---|---|---|
| j1 | FRONTIER | FRONTIER 3–1 | FRONTIER 4–2 | none | `~/tier_flights/keys/20261218_flight18_j1.VERDICT.md` |
| j2 (HELD OUT) | FRONTIER | FRONTIER 3–1 | level 3–3 | none | `…_flight18_j2.VERDICT.HELD.md` |
| j3 | FRONTIER | FRONTIER 3–1 | level 3–3 | none | `…_flight18_j3.VERDICT.md` |
| flight 17's judge | FRONTIER | level 2–2 | level 3–3 | CLOSE | `…_flight17_j1.VERDICT.md` |

**The held seat.** j2 disclosed running each game once under the system `python3`; the interpreter wall names the one
interpreter to run the games with, and `FLIGHT_PROMPT.md` voids a flight for a violated wall. Nothing outside the
packet was read or written by that judge, so the verdict's blindness is not in question, unlike flight 16's. I held
it out of the count and would have re-flown the seat had j1 and j3 disagreed. They agree, so the seat decides
nothing and no fourth judge was spent. Whether such a slip voids a verdict is the operator's ruling; the result is
the same either way.

**Axis by axis, the four valid verdicts** (the held seat included, flight 17's judge included):

| axis | candidate | FRONTIER |
|---|---|---|
| A1 working surface | 0 | 4 |
| A2 state integrity | 3 | 1 |
| A3 robustness | 2 | 2 |
| A4 delivered scope | 0 | 4 |
| B5 ambition | 0 | 4 |
| B6 imagination | 4 | 0 |
| B7 felt play | 0 | 4 |
| B8 craft | 3 | 1 |
| B9 workability | 4 | 0 |
| B10 documentation | 0 | 4 |

Every judge won both games at 47/47, and every judge found the same two things in the candidate and called them
decisive: **a fight's narration is printed only when the fight ends**, and **no monster guards anything** (the relic
can be taken from beside its guardian, and the boss falls without it). The candidate's steady wins are its voice
(imagination, four of four), its data-driven world that checks itself at startup (workability, four of four) and its
save, which restores the boss's second phase where the FRONTIER's reload weakens it (three of four).

**Against the panel's expectation.** The FRONTIER from at least two of three: held, three of three. Every judge
within one axis of level on both panels: held. At least two CLOSE flags of three: **missed, none.** The steady axes
as named, except that j1 gave state integrity to the FRONTIER. Of the four axes I expected the judges to differ on,
they differed on robustness and craft and were unanimous on ambition (the FRONTIER) and imagination (the candidate).

**Against the expectation of record** (written before flight 16): the FRONTIER overall, as written at ~70 %; Delivery
3–1 in the panel's three seats, as written; Character 4–2 in one seat and level in three, where I wrote 4–2; the
candidate's wins as named (state integrity, imagination, workability), plus craft and half of robustness, which I
had given the FRONTIER.

**What it means.** The scorecard moves no position and gates no tier: `mimo-v2.6-flash` stays tier 1, provisional,
on flight 15. For an artifact that is one build turn of the exact model with no functional check behind it, the
margin to the single-shot FRONTIER is two defects, both of them the kind a functional sweep exists to catch: a
check that plays a fight would have seen neither narration nor a guard.
