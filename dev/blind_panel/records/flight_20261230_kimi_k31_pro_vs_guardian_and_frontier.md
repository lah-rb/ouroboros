# Flights 48 and 49 (2026-12-30): Kimi K3.1 Pro's structural artifact takes the GUARDIAN 4–0 / 6–0, then the FRONTIER's overall 2–1 across a panel, CLOSE ×3, PANEL SPLIT ×2 — the operator's ruling owed

The operator, 2026-12-30, shown the smoke: "Can you start a tier judgement on the final Kimi artifact?"

**The artifact.** `tier_20261229-234551/staged/arm01`, "ASHES OF THE LAST DAWN", made by
`kimi-k3.1-pro-mix-d-split-lean05` (Kimi K3.1 Pro, NVMe-streamed, split with the Mac, routing lean 0.5) in a
contemplator arm with the top phase at STRUCTURAL: 1,107 minutes, 3 cycles, nine files from one build turn, no gate
failed, no repair, no functional phase. Smoke: `smoke_20261230_kimi_k31_pro_split_lean05_structural.md` (RUNNABLE,
won three ways).

**How they were flown.** `ouroboros.py tier flight` (the first two flights through the command outside its
validation): each judge a headless Claude Code process in a sandbox that shows it only its packet, model
`claude-opus-5-6` as the stream reported it, CLI 2.1.301, TIER_RUBRIC v2.2, the side drawn, the key outside the
packet. Both sides were launched in the sandbox before any judge started; the challenger ends cleanly at end of
input, both standards end in a traceback there, which is their known behaviour. The sandbox probe passed on every
seat. Nothing courtesy-fixed. The records with the expectations are `~/tier_flights/keys/20261230_flight48.RECORD.md`
and `20261230_flight49.RECORD.md`; the verdicts, cards and compressed streams are beside them.

## Flight 48: the GUARDIAN

One judge, the challenger on side B, 125.5 s, 1.21 USD (estimate).

| | |
|---|---|
| Delivery | **the challenger 4–0** (A1 to A4, all "significant") |
| Character | **the challenger 6–0** (B5, B6, B7 "far"; B8, B10 "significant"; B9 "near, mixed") |
| gate | BOTH COMPLETE; it decided nothing |
| overall | **the challenger, "far"**; decided by B7, B5, B6, A2 |
| flags | none |

Both 47/47, NEAR-FULL. The judge won the challenger with the relic and without it and found no traceback, no silent
misreading and no dead feature. What it charged the challenger: one room's text promises a stair to the north where
there is no exit; the README leaves out `save`, `load`, `inventory` and `choose` and carries another title than the
title screen; a save made before a room is added to the data file is refused afterwards. What it charged the
GUARDIAN: the boss is back at full health and in its first form after a load, every turn's autosave overwrites a
manual save, the boss grows stronger with each replay in one session, a dropped sword stays equipped, monsters guard
nothing, a traceback at the title on end of input, a damaged save overwritten.

**Pre-registered** (written before the judge; the stamp inside the text reads 19:45, the flight file's own time is
19:42 MST): the challenger takes the overall, about 90 %; Delivery 4–0 about 60 % or 3–1 about 30 %; Character 6–0
about 65 %, else 5–1; no CLOSE flag, about 95 %; nothing found broken in the challenger, about 75 %. **All held.**
The two faults the judge found in the challenger's text and README I had not seen in the smoke.

## Flight 49: the FRONTIER, a panel of three

Seat j1 flew alone and flagged CLOSE; seats j2 and j3 were then seated with the sides flipped, each with a packet of
its own, and flew at once.

| seat | challenger's side | overall | Delivery | Character | flags | decided by | time, cost |
|---|---|---|---|---|---|---|---|
| j1 | A | **the challenger, "near"** | the challenger 4–0 | 3–3 | CLOSE | A3, A2, B5 | 380.5 s, 1.73 USD |
| j2 | B | **the challenger, "near"** | the challenger 4–0 | the FRONTIER 4–2 | CLOSE, PANEL SPLIT | A2, A3, B5, B8 | 181.0 s, 1.89 USD |
| j3 | B | **the FRONTIER, "near"** | the challenger 4–0 | the FRONTIER 4–2 | CLOSE, PANEL SPLIT | B7, B10, B6 | 337.9 s, 1.81 USD |

**The panel's overall: the challenger, 2–1.** Gate BOTH COMPLETE on every card; both 47/47, NEAR-FULL, on every card.

Axis by axis (who took it, and each seat's margin in seat order):

| axis | j1 | j2 | j3 |
|---|---|---|---|
| A1 working surface | challenger, near | challenger, near | challenger, near |
| A2 state integrity | challenger, significant | challenger, significant | challenger, significant |
| A3 robustness | challenger, significant | challenger, significant | challenger, significant |
| A4 delivered scope | challenger, near, mixed | challenger, near, mixed | challenger, near, mixed |
| B5 ambition | challenger, near, mixed | challenger, significant | challenger, near, mixed |
| B6 imagination | FRONTIER, near, mixed | FRONTIER, significant | FRONTIER, near, mixed |
| B7 experience | FRONTIER, significant, mixed | FRONTIER, near, mixed | FRONTIER, significant, mixed |
| B8 craft | challenger, near, mixed | challenger, significant | challenger, near |
| B9 workability | challenger, near | FRONTIER, near, mixed | FRONTIER, near, mixed |
| B10 documentation | FRONTIER, significant | FRONTIER, significant | FRONTIER, significant, mixed |

Nine axes of ten went the same way on all three cards. The tenth is workability: the two seats that gave it to the
FRONTIER both cite that adding a room to the challenger's data file makes its older saves unreadable, while the
FRONTIER's survive.

**What the three judges agree on.**
- The challenger is the sturdier program. It restores a save taken inside a fight exactly; the FRONTIER refuses a
  save inside a fight and loses the boss's phase-two attack on a reload. The challenger gave no traceback in any
  probe; the FRONTIER gives one at end of input and on damaged saves.
- The FRONTIER is the better-told adventure. Its people have history and a voice where the challenger's "recite
  tactics"; its weakness is found through hints and decides a tense last fight, where the challenger's relic is
  handed over early and the game is won without it.
- The FRONTIER's README is the fuller one; the challenger's omits commands.

**Where they part.** Seats j1 and j2 weigh what is present through a whole session (state, failures, the surface);
seat j3 weighs felt play, since both games can be finished and the FRONTIER's faults "sit mostly at the edges".
Seat j1 said of its own card: "A judge who puts felt play first could fairly call this for B."

**Pre-registered, seat j1** (before any judge of this flight): the overall a coin, the challenger about 50 %; a CLOSE
flag about 45 %; Delivery 2–2 about 45 % or 3–1 to the challenger about 30 %; A3 to the challenger about 85 %; A2 to
the challenger about 55 %; A4 to the FRONTIER about 65 %; Character 3–3 about 40 %. **Held:** the overall inside the
coin, CLOSE, A3, A2, Character 3–3. **Missed:** Delivery was 4–0, which I had not named, and A4 went to the
challenger on every card.

**Pre-registered, the panel** (after j1's card, before j2 and j3): the challenger keeps the overall across the panel
about 80 % (3–0 about 30 %, 2–1 about 50 %); Delivery to the challenger on both new cards about 80 %, with A2 and A3
on each; Character 3–3 or to the FRONTIER on the new cards about 70 %; a CLOSE flag from a new seat about 75 %; a
card that splits its panels about 35 %. **All held**; both new cards split, where I had given one about a third.

## What is recorded, and what waits

- **Tier 1, provisional** (§9: one artifact, from a structural top phase), on flight 48: no flag, no split.
- **No tier 0.** TIER_RUBRIC §6: a PANEL SPLIT halts the placement, and no tier is recorded on it until the operator
  rules. He can accept the panel's overall as called, or make the call himself. The first artifact to take the
  FRONTIER's overall also did it 2–1 across a panel with CLOSE ×3 (2026-12-03), and was promoted by his word.
- The FRONTIER's known tailwind applies as written in §8: the judges are of its family.

## The ruling (2026-12-30, the same evening)

Shown the panel, the operator asked for one more take before ruling: "I understand the delima for the Kimi artifact. My take
is it is probably safer to assume that the felt misses are easier to rectify than the gap in design. Let's fly the Kimi
artifact against the sonnet 5.5 artifact for another take." That was flight 50 (`flight_20261230_kimi_k31_pro_vs_sonnet_cc.md`:
the build took it 3–0, with ambition three times). Shown both: "I think this is easy to claim a tier 0 win."

**`kimi-k3.1-pro-mix-d-split-lean05` is tier 0**, with a tally of one artifact past the FRONTIER of one flown. A tier-0
row is never provisional (LADDER.md, "TIER 0").
