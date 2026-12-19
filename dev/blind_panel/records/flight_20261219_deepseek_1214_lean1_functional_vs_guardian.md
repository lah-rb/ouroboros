# flight_20261219 — PLACEMENT FLIGHT: DeepSeek-V4.1-Flash-1214 at routing lean 1, top phase FUNCTIONAL, vs the GUARDIAN of 2026-12-19 — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261219_flight25`.
The first flight of any candidate against `guardian-gptoss-20261219`, the anchor since today on the operator's word.

**The candidate.** `deepseek-v4.1-flash-1214-lean1` (DeepSeek-V4.1-Flash-1214, NVMe-streamed, routing lean 1, 29
expert slots at a 114,688 context, no temperature floor, the cached head at effort 100), contemplator league,
`game_challenge_tier` with `--top-phase functional`, batch `~/ouroboros-runs/tier_20261219-001445` arm01 ("THE
SUNKEN KEEP"): 814 minutes, 30 cycles, parked by the cycle cap with 34 of 41 goals (functional 26 of 33, every one
passed on its first test). Nothing courtesy-fixed. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090
(24 GiB); the GGUF on one drive, the pack on the stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20261219` ("The Ancient Temple", gpt-oss-120b-a5 on
the Mac, Apple M1 Ultra, 128 GiB). WON at 47 of 47 by two judges today; its known defects are in its
`PROVENANCE.md`.

**What the smoke found** (`smoke_20261219_deepseek_1214_lean1_functional.md`). RUNNABLE and WON on the second
attempt without the source, at 7 of 30 health. Monsters with behaviours a player sees, a boss whose second phase
matters, no traceback on any probe, thirteen broken saves refused or loaded without one. A flee leaves the player
beside a living guard out of combat, free to take what it guards and walk its exit; a key opens nothing; two items
do nothing; a wounded monster is whole after a flee.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte
flight 24's apart from the packet path. Both sides built by `make_judge_packet.py`; every file of both artifacts
listed with `ls -a` before dispatch.

**Key:** `~/tier_flights/keys/20261219_flight25.KEY.txt`, outside the packet root; the side SET (the last candidate
to fly the GUARDIAN sat A, in flight 24, so this one sits B).

## Expectation: written 2026-12-19, before dispatch

Overall: the candidate, ~88 %. Delivery: the candidate 4–0, ~50 %; otherwise 3–1 with state integrity the axis at
risk (a wounded monster whole again after a flee; a save made beside a living guard); robustness to the candidate,
~90 %. Character: the candidate with at least four of six, ~85 %; 6–0, ~35 %; at risk craft (the wording slips),
workability and documentation. Completability: the candidate WON, ~80 %; the GUARDIAN WON, ~90 %. The judge finds
that a flee defeats a guard, ~60 %. A CLOSE flag, ~10 %.

**What would surprise:** the GUARDIAN taking either panel; a traceback in the candidate.

The arm's own registration gave "against the GUARDIAN, if it is flown: wins, ~80 %". That was written against the
anchor of August, retired today; the figures above are for the new one.
