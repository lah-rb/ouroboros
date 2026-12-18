# flight_20261218 — FRONTIER FLIGHT (pending): MiMo-V2.6-Flash, exact, top phase STRUCTURAL, vs the FRONTIER — one judge

**Rubric:** TIER_RUBRIC v2.1 §6: a GUARDIAN winner flies the FRONTIER for the scorecard. Out of band: it moves no
ladder position and gates no tier. One Opus judge (a freshly spawned subagent), packet
`~/tier_flights/20261218_flight16`.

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

**How the prompt was sent.** As flight 15: `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte
for byte flight 14's apart from the packet path.

**Key:** `~/tier_flights/keys/20261218_flight16.KEY.txt`, outside the packet root; the side SET (the candidate sat A
in flight 15, so it sits B here).

## Expectation: written 2026-12-18, before dispatch

Overall: the FRONTIER, ~70 %. Delivery: the FRONTIER 3–1 or 4–0; robustness is the FRONTIER's for the traceback
inside a fight, and the axis the candidate can take is state integrity, where its save carries each monster's health
and the boss's phase. Character: the FRONTIER 4–2; the candidate's two would be imagination and workability (its
world is one JSON file that its loader checks). Felt play and craft go to the FRONTIER for the fight that narrates
itself afterwards. Completability: both WON. A CLOSE flag, ~30 %.

**What would surprise:** the candidate taking the overall (MiMo-V2.6-Pro's full-protocol artifact took it 2–1 across
three judges, all CLOSE); a judge who does not count the deferred narration against it.

## Result

Pending.
