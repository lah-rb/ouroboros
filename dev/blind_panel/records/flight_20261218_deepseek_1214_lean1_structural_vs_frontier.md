# flight_20261218 — FRONTIER FLIGHT (pending): DeepSeek-V4.1-Flash-1214 at routing lean 1, top phase STRUCTURAL, vs the FRONTIER — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight22`.
The operator (2026-12-18): "Go ahead and run a judge against the frontier." A scorecard flight: it moves no tier.

**The candidate.** `deepseek-v4.1-flash-1214-lean1` (DeepSeek-V4.1-Flash-1214, NVMe-streamed, routing lean 1, 29
expert slots at a 114,688 context, no temperature floor, every thinking turn at effort 75), contemplator league,
`game_challenge_tier` with `--top-phase structural`, batch `~/ouroboros-runs/tier_20261218-211335` arm01 ("THE
HOLLOW KING"): 84 minutes, 3 cycles, 9 of 9 structural goals from one build turn of 45,981 tokens. Nothing
courtesy-fixed. Tier 1, provisional, by flight 21. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090
(24 GiB); the GGUF on one drive, the pack on the stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep"). Its machine is not
recorded.

**What is known of the candidate going in** (`smoke_20261218_deepseek_1214_lean1_structural.md`, flight 21). WON,
47 of 47 by flight 21's judge, no traceback on any probe, monsters bar the exits, fights narrate as they happen,
the save holds everything but a wounded monster's health. The win needs the sunstone twice and the game does not
say it can be used again; the margin is thin; eight rooms and two characters with three lines each.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte
flight 21's apart from the packet path. Both sides were built by `make_judge_packet.py`; their rubric, checklist
and instructions are byte-identical to flight 20's, and side A's artifact to flight 20's FRONTIER side.

**Key:** `~/tier_flights/keys/20261218_flight22.KEY.txt`, outside the packet root; the side SET (the last candidate
to fly the FRONTIER sat A, in flight 20, so this one sits B).

## Expectation: written 2026-12-18, before dispatch

Overall: the FRONTIER, ~55 %. Delivery: level 2–2, ~45 %, or the FRONTIER 3–1, ~35 %: the candidate takes
robustness, the FRONTIER delivered scope and less surely working surface, and state integrity is a coin (each
side's reload changes a monster). Character: level 3–3, ~45 %: the candidate craft, workability and documentation;
the FRONTIER ambition and felt play; imagination the coin. A CLOSE flag, ~45 %. Completability: the FRONTIER WON;
the candidate WON, ~75 %.

**What would surprise:** either side taking both panels outright; the candidate losing robustness.

## Result

Pending: the judge is dispatched once this section is committed.
