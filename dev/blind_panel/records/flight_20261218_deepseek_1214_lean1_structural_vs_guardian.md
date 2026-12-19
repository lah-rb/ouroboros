# flight_20261218 — PLACEMENT FLIGHT (pending): DeepSeek-V4.1-Flash-1214 at routing lean 1, top phase STRUCTURAL, vs the GUARDIAN — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight21`.
The operator (2026-12-18): "When the arm starts, make its top_phase structural for the tentative placement."

**The candidate.** `deepseek-v4.1-flash-1214-lean1` (DeepSeek-V4.1-Flash-1214, NVMe-streamed, routing lean 1, 29
expert slots at a 114,688 context, no temperature floor, every thinking turn at effort 75), contemplator league,
`game_challenge_tier` with `--top-phase structural`, batch `~/ouroboros-runs/tier_20261218-211335` arm01 ("THE
HOLLOW KING"): 84 minutes, 3 cycles, ended on its own with 9 of 9 structural goals from one build turn of 45,981
tokens. Nothing courtesy-fixed. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one
drive, the pack on the stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**What the smoke found** (`smoke_20261218_deepseek_1214_lean1_structural.md`). RUNNABLE and WON by the route its
characters describe, with 4 of 30 health left. Monsters bar the way, fights narrate as they happen, the save holds
everything including room contents, six broken saves are refused with a reason each, end of input and Ctrl-C exit
cleanly at every prompt. Its faults are cosmetic: a warned blow that lands with its warning, a guarded stone that
can be lifted from under its guard, a thin margin. The GUARDIAN cannot be won (no win state; five flights say so).

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte
flight 20's apart from the packet path. Both sides were built by `make_judge_packet.py`; their rubric, checklist
and instructions are byte-identical to flight 19's, and side B's artifact to flight 19's GUARDIAN side.

**Key:** `~/tier_flights/keys/20261218_flight21.KEY.txt`, outside the packet root; the side SET (the last candidate
to fly the GUARDIAN sat B, in flight 19, so this one sits A).

## Expectation: written 2026-12-18, before dispatch

Overall: the candidate, ~93 %. Delivery: the candidate 4–0, ~75 %; if an axis goes it is delivered scope. Character:
the candidate 6–0, ~60 %, otherwise 5–1 with experience the one at risk (a boss fight whose margin punishes one
wrong turn with a restart). Completability: the candidate WON, ~85 %; the GUARDIAN UNWINNABLE. Conformance: the
candidate 45 or more of 47.

**What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~5 %); a traceback found in the candidate.

## Result

Pending: the judge is dispatched once this section is committed.
