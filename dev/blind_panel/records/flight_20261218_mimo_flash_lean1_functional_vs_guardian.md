# flight_20261218 — PLACEMENT FLIGHT (pending): MiMo-V2.6-Flash at routing lean 1, top phase FUNCTIONAL, vs the GUARDIAN — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight19`.
The operator (2026-12-18): "With this result, the most sensible follow up is Mimo Flash under contemplator rules
under a lean of 1 and a top_phase of functional."

**The candidate.** `mimo-v2.6-flash-lean1` (MiMo-V2.6-Flash-RL, 309B, NVMe-streamed, routing lean 1, 58 expert slots
at a 114,688 context), contemplator league, `game_challenge_tier` with `--top-phase functional`, batch
`~/ouroboros-runs/tier_20261218-121743` arm01 ("THE SUNSTONE WARDEN"): 213 minutes, 30 cycles, parked by the cycle
cap with 27 of 39 goals (functional 18 of 30). Nothing courtesy-fixed. About 50 of its minutes and two of its
cycles went to a harness fault and to a kill that was mine, and one edit in `combat.py` was made under that fault
(`smoke_20261218_mimo_flash_lean1_functional.md`). **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090
(24 GiB); the GGUF on one drive, the pack on the stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**What the smoke found.** RUNNABLE and WON three ways, the shortest in eleven commands with the first room's sword
alone. Fights narrate as they happen. The save does not hold room contents, so taken items are back in their rooms
after a load; nothing but one locked door guards anything; the dialogue does not branch; three probe output files
ship in the tree. The GUARDIAN cannot be won (no win state; four flights say so).

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte
flight 18's apart from the packet path.

**Key:** `~/tier_flights/keys/20261218_flight19.KEY.txt`, outside the packet root; the side SET (the last candidate
to fly the GUARDIAN sat A, in flight 15, so this one sits B).

## Expectation: written 2026-12-18, before dispatch

Overall: the candidate, ~92 %. Delivery: the candidate 4–0, ~60 %; the axis at risk is state integrity, for the
save that forgets the rooms, though the GUARDIAN's save keeps a dead player and brings its monsters back.
Character: the candidate 6–0, ~55 %, otherwise 5–1 with documentation the one at risk (a thin README that calls a
linear dialogue branching). Completability: the candidate WON, the GUARDIAN UNWINNABLE.

**What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~8 %); a judge who does not find the
duplicated items after a load.

## Result

Pending.
