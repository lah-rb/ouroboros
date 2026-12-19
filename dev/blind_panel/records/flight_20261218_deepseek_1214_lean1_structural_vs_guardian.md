# flight_20261218 — PLACEMENT FLIGHT: DeepSeek-V4.1-Flash-1214 at routing lean 1, top phase STRUCTURAL, beats the GUARDIAN (Delivery 4–0 · Character 6–0) — one judge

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

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight21_j1.VERDICT.md`)

**Key:** A = the candidate ("THE HOLLOW KING"), B = the GUARDIAN anchor. The verdict says both games were played in
the packet's scratch and the artifact trees were not touched. Checked against the judge's own tool calls: every
path in them is inside the packet root or is the one allowed interpreter (98 calls, 187 path mentions, none
outside).

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | **candidate 4–0** | **candidate 6–0** | **candidate** | no PANEL SPLIT, not CLOSE |

- **Completability:** the candidate WON; the GUARDIAN UNWINNABLE (no win state, the sixth flight to say so).
- **Conformance:** the candidate 47/47, NEAR-FULL; the GUARDIAN 41/47, SIGNIFICANTLY-DEVIATED.
- **Tier:** §8, beat the GUARDIAN: **tier 1, provisional** (§9: one artifact, and at a structural top phase: the
  operator's "tentative placement").

**What the judge found in the candidate that the smoke had not.**
- **The win needs the sunstone twice, and nothing in the game says it can be used again.** The judge died twice at
  the King, once with him at 5 health, read `combat.py` to explain the deaths, saw the stone is never used up,
  raised it twice and won. By the judge's arithmetic the line with one stone and then the sword cannot win: it
  needs 31 health at the King's door and the best case is 25. Charged on experience at full weight; the axis still
  went to the candidate. My smoke won the same way and for the same reason: I had read `combat.py` before the
  winning run, and wrote that the game is won "by the route its two characters describe". They say when to raise
  the stone, not that it must be raised twice. Corrected in the smoke record.
- **A wounded monster's health is not saved:** the knight at 17 of 24 was back at 24 after a load. My smoke wrote
  that the save holds everything. Corrected there too.
- Take, drop, examine and status cost no turn inside a fight. The smith says the blade "will glance off" the King
  and it does its full 9. Room texts do not change after a kill.

**What the judge found in the GUARDIAN,** as in every flight: no win state, a weakness gated on a slot its item
cannot occupy, every monster placed twice, a dead console script, defeated monsters back after a relaunch, a dead
player saved and resumed at −4 health, four traceback paths, every command inside a fight but `flee` carried out
as an attack.

## Expectation against result

| registered | result |
|---|---|
| overall: the candidate, ~93 % | held |
| Delivery: the candidate 4–0, ~75 % | held |
| Character: the candidate 6–0, ~60 %; experience the axis at risk | held, 6–0. Experience was the axis the judge weighed longest, for the reason I named (the margin) and one I had not seen (the stone must be reused and nothing says so) |
| the candidate WON, ~85 %; the GUARDIAN UNWINNABLE | held, though the judge needed the source once to win |
| conformance: the candidate 45 or more of 47 | held: 47 |
| would surprise: the GUARDIAN taking a panel; a CLOSE flag; a traceback in the candidate | none happened |
