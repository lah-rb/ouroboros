# flight_20261218 — PLACEMENT FLIGHT: Inkling 2 Small at routing lean 1, its arm stopped at cycle 18 of 30, vs the GUARDIAN — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight14`.
The operator (2026-12-18), on flight 13's result: "That is probably too many misses to justify running its size and
speed, so we can judge it against the guardian then delete the weights in favor of testing something else."

**The candidate.** `inkling-2-small-lean1` (Inkling 2 Small, 594B, NVMe-streamed, routing lean 1, 17 expert slots at a
114,688 context), contemplator league, `game_challenge_tier`, the agent at `0fbeb5dd`, batch
`~/ouroboros-runs/tier_20261217-131221` arm01 ("THE HOLLOW KING"), stopped by the operator at cycle 18 of 30 after
799 minutes of its own time: the same staged tree flight 13 flew (`staged_pause_20261218/arm01`), nothing
courtesy-fixed. With the model dropped, the pause is the arm's end. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce
RTX 3090 (24 GiB), the weights on the three-drive stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**Order.** §6 flies the GUARDIAN first and the FRONTIER after a win; here the FRONTIER flew first on the operator's
instruction (flight 13: lost, Delivery 1–3, Character 2–4). This flight is the one that places the tier.

**What the smoke and flight 13 found.** The artifact runs and cannot be won: since a cycle-3 repair of a failed type
check no monster loses health; the build turn's own line wins the game
(`smoke_20261218_inkling2_small_pause.md`). The GUARDIAN cannot be won either (no win state in its tree; flights of
2026-12-03 and 2026-12-15).

**How the prompt was sent.** As flight 13: `FLIGHT_PROMPT.md`'s block filled in by script into the packet root's
`FLIGHT_PROMPT.txt`, byte for byte flight 13's apart from the packet path. The dispatch message names that file and
adds only that the shell starts in a directory the file forbids.

**Key:** `~/tier_flights/keys/20261218_flight14.KEY.txt`, outside the packet root; the side SET, not drawn (the
candidate sat A in flight 13, so it sits B here).

## Expectation: written 2026-12-18 08:56, before dispatch

Overall: the candidate. Delivery: the candidate 3–1 (the GUARDIAN has no win, no restart, a dead weakness and
monsters that come back on load, and it crashes on end of input; the candidate's save, dialogue, items and exits
from every prompt all hold). The axis I expect it to lose is A1 working surface: in the GUARDIAN an ordinary monster
can at least be killed, and in the candidate none can. Character: the candidate 5–1, craft the GUARDIAN's again
(synonyms, bare directions, partial names). Completability: both UNWINNABLE.

**What would surprise:** the GUARDIAN taking Delivery or the overall; a PANEL SPLIT. A CLOSE flag would not surprise
much (two games that cannot be won, ~25 %).

## Result

Pending.
