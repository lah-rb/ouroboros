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

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261219_flight25_j1.VERDICT.md`)

**Key:** A = the GUARDIAN anchor ("The Ancient Temple"), B = the candidate ("THE SUNKEN KEEP"). The verdict says both
games were won in play before any source was read, in copies under the packet's scratch. Checked against the
judge's own tool calls: every path in them is inside the packet root or is the one allowed interpreter, apart from
`/bin/bash` named twice as a shell (106 calls, 176 path mentions). Two of its commands ran in the background; the
judge reports that their launcher kept a log outside the packet and that it never opened it.

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | **candidate 4–0** | **candidate 6–0** | **candidate** | no PANEL SPLIT, not CLOSE |

- **Completability:** both WON without the source. The candidate on the judge's second attempt (the first died with
  the King at 6 health); the GUARDIAN on the first.
- **Conformance:** both 47/47, NEAR-FULL.
- **Tier:** §8, beat the GUARDIAN: **tier 1**. It is this config's second artifact past a GUARDIAN: the structural
  one beat the anchor of August (flight 21), this one the anchor that replaced it today. It is also the first
  placement of this epoch made against an anchor that can be won.

**What the judge found in the candidate that the smoke had not.**
- Dialogue position survives a save and load; a dropped weapon is unequipped; `world.json` is checked at start and a
  mistyped exit is refused by name. The GUARDIAN keeps a dropped sword equipped and fails on a mistyped exit only
  when a player walks it.
- The acolyte says "Steel will not do it" and steel does 6 a blow to the King. Room prose still describes a monster
  and an item after both are gone. `attack` with another name inside a fight strikes the current monster. The phase
  label lags one line.

**The flee.** The judge "fled past two guardians" on the winning run and reported it as play. It charged the flee
only for the monster's health being whole afterwards, and called that the smaller state fault of the two games. My
smoke called the same route the artifact's one large defect. On felt play the judge found the boss fight "a
resource puzzle I lost by 6 HP"; the guards a player can walk around did not weigh against it.

**What the judge found in the GUARDIAN,** all of it in `PROVENANCE.md`: the opened wall and the boss's damage lost
on load, the boss stronger after each restart, a dropped sword still equipped, tracebacks at end of input and
Ctrl-C, exact full names required, no inventory command, monsters that guard nothing, a boss that falls in two
blows.

## Expectation against result

| registered | result |
|---|---|
| overall: the candidate, ~88 % | held |
| Delivery: the candidate 4–0, ~50 %; state integrity the axis at risk; robustness to the candidate, ~90 % | held, 4–0; state integrity went to the candidate on the GUARDIAN's larger faults |
| Character: at least four of six, ~85 %; 6–0, ~35 % | 6–0. None of craft, workability, documentation was close |
| the candidate WON, ~80 %; the GUARDIAN WON, ~90 % | both held |
| the judge finds that a flee defeats a guard, ~60 % | found and used, not charged as a fault |
| a CLOSE flag, ~10 % | none |
| would surprise: the GUARDIAN taking a panel; a traceback in the candidate | neither happened |
