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

## Result, judge 1 (`claude-opus-5-5`; verdict `~/tier_flights/keys/20261219_flight28_j1.VERDICT.md`)

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 (candidate on A) | **candidate 3–1** | level 3–3 | **MiMo** | **SELF-FLAG: CLOSE** |

- **Delivery:** working surface, state integrity (narrowly) and robustness to the candidate; delivered scope to
  MiMo.
- **Character:** craft, workability and documentation to the candidate; ambition, imagination and felt play to MiMo.
- **Completability:** both WON without the source. **Conformance:** both 47/47.
- **The judge's reason for the overall:** "A is the better-built, more robust and more honestly documented program,
  and every system it offers works. B reaches much further and delivers more working game." It weighted MiMo's
  delivered scope and felt play over the candidate's polish and code quality "by a margin that is within noise".
  The overall runs against the one panel that points anywhere; the judge says so and does not call it a split,
  Character being level.

**What the judge found.** In MiMo's: the dialogue seam again (after the first reply every numbered choice indexes
the opening node's options; `bye` always works); an item the Gull-Witch steals is gone for good if the player
flees; a heal at full health inside a fight is consumed for nothing and costs a turn; the enemy's health is never
shown in a fight; the README describes another game and a wrong save path. Three gate puzzles that work end to
end, NPCs that react to what the player carries, a weakness item sealed behind a guardian. In the candidate: the
three inert items and the unsealed door; a flee that lets the player loot a room and walk past its guard; a save
made in the throne room after a flee loads back into the fight; the bell in plain view in the third room, its use
named in help.

**The wall.** No file outside the packet was read or written (188 calls, 261 path mentions). One process-level
incident: to send its Ctrl-C probes the judge listed processes by name, found flight 27's game among them, and read
that process's working directory and state under `/proc` (which showed the other packet's scratch path and nothing
of either artifact's origin) before signalling only its own. Flight 27's judge sent a SIGINT by name at the same
minute; its target ignored it and nothing in this judge's play shows an effect.

## Expectation against result (judge 1)

| registered | result |
|---|---|
| overall: the candidate, ~55 % | **missed: MiMo, CLOSE** |
| neither side 4–0 on Delivery, ~75 % | held: the candidate 3–1 |
| state integrity to MiMo, ~60 % | missed: to the candidate, narrowly |
| documentation to the candidate, ~85 %; workability, ~60 % | both held |
| a CLOSE flag, ~45 % | flagged |
| both WON, ~85 % | held |
| would surprise: a side taking both panels without losing an axis | did not happen |

## Judges 2 and 3: registered 2026-12-19, before dispatch

§6(a): the CLOSE flag calls a panel of three, and §6(b) would for a league-top position. Two more Opus judges, each
with its own packet (`~/tier_flights/20261219_flight28_j2`, `_j3`), the candidate on side B in both (j2 set
opposite to judge 1; j3 by a random draw), the prompt byte for byte judge 1's apart from the packet path. Keys
`~/tier_flights/keys/20261219_flight28_j2.KEY.txt`, `_j3.KEY.txt`. The dispatch message carries the one added line
described in the FRONTIER record (signal only a pid you started).

**Expectation.** The panel's overall: MiMo, ~55 % (one judge in hand). Each new judge: Delivery to the candidate,
~70 %; MiMo with at least three of six on Character, ~75 %; documentation to the candidate, ~90 %; ambition and
imagination to MiMo, ~75 % each. At least one of the two flags CLOSE, ~70 %. The three do not agree on the overall,
~55 %.
