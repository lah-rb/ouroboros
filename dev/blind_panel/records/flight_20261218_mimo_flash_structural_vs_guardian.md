# flight_20261218 — PLACEMENT FLIGHT (pending): MiMo-V2.6-Flash, exact, top phase STRUCTURAL, vs the GUARDIAN — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight15`.
The operator (2026-12-17): "If I had realized that Mimo v2.6 flash's speed would be stand alone for nvme streaming I
would have had it run a tier placement on Ouroboros." Then (2026-12-18): "Go ahead and start flashes run with a top
phase of structural." Asked at the arm's pause how to pick it back up, he chose to end it at structural.

**The candidate.** `mimo-v2.6-flash` (MiMo-V2.6-Flash-RL, 309B, NVMe-streamed, EXACT, 58 expert slots at a 114,688
context), contemplator league, `game_challenge_tier` with `--top-phase structural`, the agent at `d8551e0e`, batch
`~/ouroboros-runs/tier_20261218-085857` arm01 ("THE HOLLOW REGENT"): 83 minutes, 3 cycles, all eight files from one
build turn of 53,982 tokens, no gate failed, no repair turn, no functional sweep. Nothing courtesy-fixed.
**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**What the smoke found** (`smoke_20261218_mimo_flash_structural.md`). RUNNABLE and WON on two routes. A fight's
narration is printed only when the fight ends; end of input or Ctrl-C inside a fight is a traceback; an equipped item
leaves the pack; `examine` knows items only; room text is fixed. The GUARDIAN cannot be won (no win state in its
tree; flights of 2026-12-03, 2026-12-15 and 2026-12-18).

**How the prompt was sent.** As flights 13 and 14: `FLIGHT_PROMPT.md`'s block filled in by script into the packet
root's `FLIGHT_PROMPT.txt`, byte for byte flight 14's apart from the packet path. The dispatch message names that
file and adds only that the shell starts in a directory the file forbids.

**Key:** `~/tier_flights/keys/20261218_flight15.KEY.txt`, outside the packet root; the side SET, not drawn (the last
candidate sat B in flight 14, so this one sits A).

## Expectation: written 2026-12-18, before dispatch

Overall: the candidate, ~90 %. Delivery: the candidate 4–0, ~65 % (a game that is won, restarts and saves everything
against one with no win state, no restart and monsters that come back on load); if an axis goes to the GUARDIAN it
is robustness, for the traceback inside a fight, though the GUARDIAN crashes on end of input too. Character: the
candidate 5–1 or 6–0; the axis at risk is craft, where the fight that narrates itself only afterwards is the one
thing a player meets in the first minutes. Completability: the candidate WON, the GUARDIAN UNWINNABLE.

**What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~10 %); a judge who does not find the
deferred narration.

## Result

Pending.
