# flight_20261219 — HEAD-TO-HEAD: DeepSeek-V4.1-Flash-1214 lean 1 (functional arm) vs MiMo-V2.6-Pro lean 1 (arm 1), the head of the contemplator league — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261219_flight28`.
The operator (2026-12-19), after the candidate took the FRONTIER's scorecard with one judge (flight 26): "Fly 2 opus
judges on Deepseeks artifact, one against the frontier artifact the other against Mimo v2.6 pro's artifact."

**What this flight is.** §6's flight against the nearest ladder neighbour "when league-top standing is at stake".
§6(b) calls a panel of three where a flight decides a league-top position; this is one judge on the operator's
word, so it is recorded as one judge's reading and the standing stays the operator's to rule.

**Key** (`~/tier_flights/keys/20261219_flight28.KEY.txt`, outside the packet root; the side DRAWN at random):
- **A** = `deepseek-v4.1-flash-1214-lean1`, the functional arm as shipped,
  `~/ouroboros-runs/tier_20261219-001445/staged/arm01/alpha` ("THE SUNKEN KEEP"): 814 minutes, 30 cycles, 34 of 41
  goals. Nothing courtesy-fixed. Machine: Theseus-Wilhelm, 2x NVIDIA GeForce RTX 3090 (24 GiB).
- **B** = `mimo-v2.6-pro-lean1` arm 1, `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha` ("Gullmourne
  Light"), position 1 of the contemplator league: the tree that flew flights 2, 4, 5, 6 and 7. Its machine is the
  same rig; its wall was six hours, off-protocol.

**What is known going in.** Both have beaten a GUARDIAN 4–0 / 6–0 and both have taken the FRONTIER's card from at
least one judge. The candidate: no traceback on any probe, a README that matches play, a world in one checked data
file; a flee that leaves the player beside the guard, three inert items, a fled monster whole again. MiMo's: WON at
47/47, saves that round-trip, no traceback; a dialogue-routing seam, a duplicate item name that cannot be resolved,
a README written for a different game.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte
flight 26's apart from the packet path. Both sides built by `make_judge_packet.py`; every file of both listed with
`ls -a` before dispatch.

## Expectation: written 2026-12-19, before dispatch

Overall: the candidate, ~55 %. Delivery: neither side 4–0, ~75 %; state integrity to MiMo, ~60 %. Character:
documentation to the candidate, ~85 %; workability to the candidate, ~60 %. A CLOSE flag, ~45 %. Both WON, ~85 %.

**What would surprise:** either side taking both panels without losing an axis.
