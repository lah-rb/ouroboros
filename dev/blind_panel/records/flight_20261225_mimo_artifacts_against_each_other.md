# MiMo-V2.6-Pro's artifacts on this mission, flown against each other (2026-12-25)

Two sets of out-of-band flights from one day, kept together because they answer one question: what the always-on
part (Q8_0 or 4-bit), the split with the Mac, and plain sampling each do to an artifact. No anchor, no tier, no row
is at stake in any of them; one Opus 5.6 judge a flight (the `opus` alias of the dispatching session), a panel of
three on a CLOSE self-flag, sides drawn unless a panel seat flips them. Packets under `~/tier_flights/20261225_*`,
keys and the dispatcher's working records in `~/tier_flights/keys/`. What follows is those working records as
written, expectations before verdicts.

The order they give, by direct flights:

1. replay_A (Q8_0, rig alone, raw build answer, 12-25)
2. replay_B (Q8_0, split, raw)
3. "Duskhollow" (4-bit, split, the arm `tier_20261223-223111`'s own design, close to raw)
4. "Gullmourne Light" finished (Q8_0, rig alone, 12-02, the first tier-0 artifact)
5. judged_raw (Q8_0, rig alone, raw, 12-02: the build answer "Gullmourne Light" was repaired from)
6. replay_D (4-bit, split, raw)

The parts are interleaved, the two answers of one serving shape stand first and fifth, and "Duskhollow" is another
design than the other five. Nothing here measures what the 4-bit part costs; it bounds how much one artifact can say.

---

## PART 1: Replay flights R1 to R3 (2026-12-25): three build-turn outputs of ONE prompt, judged blind against each other

Not a tier flight: no ladder move, no anchor. The operator, 2026-12-25 06:30: "Can you have opus 5.6 judge the three
artifacts produced against each other while we wait on the last artifact to finish up?"

**What is flown.** The judged arm's build prompt (tier_20261202-111805, turn df47e44685c747e7, 6,961 tokens) gave three
answers under three serving shapes; each answer's ten fenced files were written out as they stand, with NO repair cycle,
no environment phase and no later phases (the judged arm's own final artifact had those; its RAW build answer is what
flies here, so the three are at the same stage):
- judged_raw: MiMo-V2.6-Pro, Q8_0 always-on part, rig alone, lean 1, 2026-12-02 (3,317 lines);
- replay_D: 4-bit always-on part, split with the Mac, lean 1, 2026-12-24/25 (3,353 lines);
- replay_B: Q8_0 always-on part, split with the Mac, lean 1, 2026-12-25 (2,447 lines).
Key: 20261225_replay_flights.key. Packets: ~/tier_flights/20261225_replay_R{1,2,3}/ (make_judge_packet.py, identifier
scan clean; FLIGHT_PROMPT.txt is the canonical block, identical to flight 34's but for the root). One Opus judge a flight.

**Smoke (mine, unblind, light):** each starts, takes start / look / inventory / status / help / north / an unknown word
and end of input with no traceback. I did NOT play any of them to a win, try save and load, or probe combat and dialogue.

**Expectation, written before dispatch:** the same design three times, so CLOSE flags and verdicts decided by seam
defects a raw build answer still carries. replay_B is a quarter smaller and I expect it to lose both panels to the
other two (R2 to judged_raw, R3 to replay_D). R1 (replay_D against judged_raw) I expect CLOSE with no confident
direction; the judged arm's raw answer failed one seam gate in game.py (Game.__init__) that its arm repaired later.
What would surprise me: a clear win for replay_B, or any artifact unwinnable.

## Verdicts as they came in (2026-12-25 morning), unblinded by the key

- R1 (A replay_D, B judged_raw): OVERALL judged_raw, Delivery 2-2, Character replay_D 5-1, SELF-FLAG CLOSE. A panel is
  seated for the flag (R1b, R1c: sides flipped), by TIER_RUBRIC_v2 section 6.
- R2 (A judged_raw, B replay_B): OVERALL replay_B, Delivery 4-0, Character 5-1, not close.
- R3 (A replay_B, B replay_D): OVERALL replay_B, Delivery 4-0, Character 3-3, not close.
- My expectation missed: I wrote that replay_B would lose both of its flights. It won both.
- Wall disclosures: each judge reports that its session's tooling saved oversized command output (the rubric, the
  checklist, one source file) outside the packet, and that it did not open those copies.

## The panel on R1's CLOSE flag (sides flipped), and the standing

- R1b (A judged_raw, B replay_D): OVERALL judged_raw, Delivery 2-2, Character replay_D 4-2, CLOSE.
- R1c (A judged_raw, B replay_D): OVERALL judged_raw, Delivery 2-2, Character replay_D 5-1, CLOSE.
- Panel on judged_raw against replay_D: judged_raw 3-0 across judges, CLOSE x3; Delivery level in all three, Character
  to replay_D in all three (5-1, 4-2, 5-1). Every judge gave the same reason for going against the Character tally:
  replay_D's monsters never take a turn (combat.py's monster_turn is never called from game.py) and its death path
  crashes (`__RULE`), which empties the central loop; judged_raw's faults (every valid load crashes on `nnpcs`, dialogue
  numbers answer the entry menu, two poultices lock each other) sit beside a loop that works.
- Standing of the three raw build answers: replay_B (Q8_0, split) first, clearly, over both; judged_raw (Q8_0, alone)
  over replay_D (4-bit, split), close.
- One sample a shape, one design, raw answers with no repair phase: not a tier result and not a verdict on a shape.
- Not recorded in LADDER.md or TIER_JUDGEMENTS.md: no arm, no anchor, no tier at stake. The judges' full records are
  their final messages in the session of 2026-12-25; the decisive findings are summarised above.

## Replay A (the published Q8_0 part on the rig alone, config mimo-v2.6-pro-lean1-164k), ended 2026-12-25 10:41

The same shape as the judged turn of 2026-12-02 but for the window (163,840 with 9 slots against 114,688 with 12), so
it is the first repeat of a shape. Turn 141e79baa0374cb2 in the copy workspace; files in
~/tmp/replays_20261224/artifacts/replay_A (ten fenced files, 3,278 lines, all parse, world.json loads, no stray markup;
a paragraph of notes follows the last fence). Smoke (mine, light): starts, takes start / look / inventory / status /
help / north / an unknown word and end of input with no traceback. NOT judged: nobody asked for a fourth flight.

| | judged (Q8, alone, 12-02) | A (Q8, alone, 12-25) | B (Q8, split) | D (4-bit, split) |
|---|---|---|---|---|
| reasoning tokens | 71,558 | 86,125 | 89,531 | 95,803 |
| answer tokens | 31,058 | 31,278 | 24,207 | 31,473 |
| generated | 102,616 | 117,403 | 113,738 | 127,276 |
| "Hmm" per 10,000 chars of reasoning | 6.2 | 8.7 | 7.5 | 13.1 |
| check marks per 10,000 chars | 5.1 | 7.3 | 12.0 | 14.3 |
| tok/s over the turn | 6.14 | 5.29 | 9.57 | 10.32 |

Reading: two turns of the same shape differ by a fifth in reasoning length (71,558 and 86,125), so the three Q8 turns
span 71,558 to 89,531 and the 4-bit turn sits 7 % above the longest of them: length does not separate the parts. The
"Hmm" rate is the one measure on which the 4-bit turn stands outside all three Q8 turns (13.1 against 6.2, 7.5, 8.7);
one 4-bit sample. The rig alone is slower at 9 slots than it was at 12 (5.29 against 6.14 tok/s).

## Replay A flown against the other three (R4 to R6), 2026-12-25 late morning

The operator: "Have replay A judged and placed amoung the artifacts". Three flights, one Opus judge each, sides drawn
at random (key: R4 to R6 in 20261225_replay_flights.key), packets ~/tier_flights/20261225_replay_R{4,5,6}/ built as R1
to R3 were (identifier scan clean, the canonical block). A panel of three only on a CLOSE self-flag.

**Expectation, written before dispatch.** I have not probed replay A beyond the light smoke. It is the same design at
the same size as judged_raw and replay_D (3,278 lines against 3,317 and 3,353), so:
- R5 (against replay_B): replay_B takes it, Delivery clearly, as it did against the other two full-size answers.
- R4 (against judged_raw): CLOSE, no confident direction; decided by whichever carries the worse seam defect.
- R6 (against replay_D): replay_A, if its combat loop is wired, since replay_D's monsters never take a turn; CLOSE
  otherwise.
What would surprise me: replay_A over replay_B, or replay_A unwinnable.

## Verdicts R4 to R6 as they came in, unblinded by the key

- R6 (A replay_A, B replay_D): OVERALL replay_A, Delivery 3-1 (replay_D took A2 state integrity, narrowly), Character
  3-3 (replay_D: ambition, imagination, workability; replay_A: experience, craft, documentation). No split, not CLOSE.
  Both WON, both 47/47, both 10 of 10 rooms. Decisive: replay_D's monsters never take a turn (`monster_turn` called
  nowhere) and ordinary death crashes (`__RULE`), as its first three judges found; replay_A is a complete game that
  can be won and lost (10 wins and 7 deaths in 20 scripted runs with the shard, 0 wins without it). replay_A's faults:
  a stolen item is destroyed on a flee (the same defect replay_B carries), a save naming an unknown room raises, a
  new NPC needs an entry in a second table. Wall disclosure as before (three oversized outputs saved outside the
  packet by the session, not opened).
- R5 (A replay_B, B replay_A): OVERALL replay_A, Delivery 3-1 (replay_B took A3 robustness), Character 4-2 (replay_B:
  workability, documentation). No split, not CLOSE. Both WON, both 47/47, all rooms reachable. Decisive: replay_B's
  shard burst can carry the boss past its second phase without the phase ever showing (about 15 % of wins show it
  when the shard is used after three blows), its combat health readout is unreachable, and its stolen-key loss is
  always fatal before the vault; replay_A lands more of the same design (topics, showing items, scenery, monster
  condition, the lantern chain) and its final fight works every time. Against replay_A: help claims "any place name
  works" (false), stale text, Ctrl-C raises, a new NPC crashes. AGAINST MY EXPECTATION: I wrote that replay_B would
  take this one clearly.
- R4 (A judged_raw, B replay_A): OVERALL replay_A, Delivery 4-0, Character 5-1 (judged_raw: ambition, narrowly). No
  split, not CLOSE. Both WON, both 47/47, 10 of 10 rooms. Decisive, as judged_raw's earlier judges found: every load
  of a valid save crashes (`nnpcs`) and numbered dialogue answers the entry menu; replay_A round-trips a save byte
  for byte and its conversations answer what is asked. Against replay_A: Ctrl-C raises, "any place name works" is
  false, stale text. AGAINST MY EXPECTATION: I wrote CLOSE with no confident direction.

## Standing of the four raw build answers (2026-12-25, one judge a flight except the panel on R1)

1. replay_A (Q8_0, rig alone, 2026-12-25): over judged_raw 4-0 / 5-1, over replay_B 3-1 / 4-2, over replay_D
   3-1 / 3-3; none close.
2. replay_B (Q8_0, split): over judged_raw 4-0 / 5-1, over replay_D 4-0 / 3-3; none close.
3. judged_raw (Q8_0, rig alone, 2026-12-02): over replay_D 3-0 across a panel, all three CLOSE.
4. replay_D (4-bit, split).
The order is consistent across all six pairs (no cycle). The three Q8_0 answers stand above the one 4-bit answer;
the nearest pair (judged_raw and replay_D) was close. One sample a shape, one design, raw answers with no repair
phase: the two answers of the SAME shape (judged_raw and replay_A) sit first and third, so sampling moves an answer
at least as far as the split or the quantisation did here. My expectations missed twice on replay_A (R4, R5).
Not recorded in LADDER.md or TIER_JUDGEMENTS.md: no arm, no anchor, no tier at stake.

---

## PART 2: Placement flights P1 to P5 (2026-12-25): "Duskhollow" among MiMo's own artifacts

The operator, after the 4-bit split arm was judged: "Where does this artifact place in the Mimo Q4, Q8, split
ladder?" It had been flown against the anchors only. Five flights, one Opus judge each, sides drawn (key:
20261225_place_flights.key), the canonical block, packets ~/tier_flights/20261225_place_P{1..5}/. A panel of three
only on a CLOSE self-flag. Not tier flights: no anchor, no row.

The field: the four raw build answers of the judged arm's build prompt (standing: replay_A, Q8 rig alone 12-25;
replay_B, Q8 split; judged_raw, Q8 rig alone 12-02; replay_D, 4-bit split) and the FINISHED artifact of that arm
("Gullmourne Light", tier_20261202-111805/staged/arm01, Q8 rig alone, with its repair and setup phases, the tier-0
artifact). "Duskhollow" is another design (the 4-bit arm's own), close to a raw build answer plus a README.

What common opponents already say: against the Haiku build "Duskhollow" and replay_B both scored 0-4 / 2-4 and
"Gullmourne Light" 1-3 / 2-4; against the FRONTIER "Duskhollow" went 3-0 (all close) and "Gullmourne Light" 2-1 (all
close).

**Expectation, written before dispatch.**
- P1 (replay_A): replay_A, on Delivery; its faults are small and "Duskhollow" has the dead menu numbers and the save
  crashes.
- P2 (replay_B): CLOSE, no confident direction.
- P3 (judged_raw): "Duskhollow"; every load crashes in judged_raw and its menus misroute.
- P4 (replay_D): "Duskhollow", clearly; replay_D's monsters never act and death crashes.
- P5 ("Gullmourne Light" finished): CLOSE, leaning "Gullmourne Light" on Delivery and craft.
So my guess at its place: second or third of six, beside replay_B. What would surprise me: a win over replay_A, or a
loss to replay_D.

## Verdicts as they came in, unblinded by the key

- **P4 (A "Duskhollow", B replay_D):** OVERALL "Duskhollow", Delivery 3-1 (replay_D: A3 robustness, narrowly),
  Character 2-4 to replay_D (ambition, imagination, craft, workability; "Duskhollow": experience, documentation).
  PANEL SPLIT, not CLOSE: "A delivers more; B reaches further." Decisive: replay_D's monsters never take a turn and
  dying crashes; "Duskhollow" is a complete game with fights that can kill. Against "Duskhollow": dead menu numbers,
  save tracebacks, `take all` handles one item, a second poultice is refused as "already have". As expected in
  direction; I wrote "clearly" and the Character panel went to replay_D.
- **P3 (A judged_raw, B "Duskhollow"):** OVERALL "Duskhollow", Delivery 4-0, Character 3-3 (judged_raw: ambition,
  imagination, craft; "Duskhollow": experience, workability, documentation). No split, not CLOSE. Decisive: judged_raw
  cannot load any save it writes (`nnpcs`), its dialogue numbers go stale after the first pick, and two poultices
  with one display name lock each other; "Duskhollow" round-trips its saves and its one dead surface (bare dialogue
  numbers) is refused visibly with a documented route. As expected.
- **P5 (A "Gullmourne Light" finished, B "Duskhollow"), judge 1:** OVERALL "Duskhollow", Delivery 1-3 ("Gullmourne
  Light": state integrity, robustness, scope; "Duskhollow": working surface), Character 4-2 to "Duskhollow"
  (experience, craft, workability, documentation; "Gullmourne Light": ambition, imagination). PANEL SPLIT, SELF-FLAG:
  CLOSE. The finished Q8 artifact still carries two faults of its raw answer (dialogue numbers resolve against the
  opening menu after the first pick; two poultices with one display name lock each other, escaped only with an
  internal id), and its README is for another game ("Crown of Embers", a dying keep; saves "in saves/"). A PANEL IS
  SEATED for the flag: judges 2 and 3, sides flipped (packets 20261225_place_P5_j2 and _j3).
- **P2 (A replay_B, B "Duskhollow"):** OVERALL replay_B, Delivery 3-1 ("Duskhollow": A2 state integrity), Character
  5-1 ("Duskhollow": B10 documentation). No split, not CLOSE. Decisive against "Duskhollow": every conversation offers
  a menu that rejects its own numbers, every corrupt save and a slash in a slot name end the run, `continue` misses
  named saves, the key does nothing; replay_B's conversations, puzzles and error handling work as presented, and its
  one serious fault (a stolen item erased on a flee) needs a narrow sequence. AGAINST MY EXPECTATION: I wrote CLOSE
  with no confident direction.
- **P1 (A "Duskhollow", B replay_A):** OVERALL replay_A, Delivery 3-1 ("Duskhollow": A2 state integrity), Character
  5-1 ("Duskhollow": B10 documentation). No split, not CLOSE. The same card as P2. New against "Duskhollow": the gate
  message goes stale (lists anchors already dead). Against replay_A: the Gull-Witch's theft followed by a flee deletes
  the item (here the quest lantern), monsters heal on a flee, no README. As expected.
- **P5, judge 3 (A "Duskhollow", B "Gullmourne Light" finished; sides flipped):** OVERALL "Duskhollow", Delivery 1-3
  ("Duskhollow": working surface), Character 4-2 to "Duskhollow" (experience, craft, workability, documentation).
  PANEL SPLIT, SELF-FLAG: CLOSE. The same card as judge 1. The judge died in "Gullmourne Light"'s boss fight at 7 HP
  holding two unusable poultices, and found a stray `self.nnpcs` still in its game.py.
- **P5, judge 2 (A "Duskhollow", B "Gullmourne Light" finished; sides flipped):** OVERALL "Gullmourne Light", Delivery
  2-2 ("Duskhollow": working surface, state integrity), Character 4-2 to "Gullmourne Light" (ambition, imagination,
  craft, workability; "Duskhollow": experience, documentation). No split, SELF-FLAG: CLOSE. "A judge who weighs B's
  dialogue and healing faults more heavily could reasonably call this for A." This judge also met "Gullmourne
  Light"'s theft-then-flee item loss.

## The panel on P5 and where "Duskhollow" places (2026-12-25)

- Panel against the finished "Gullmourne Light": "Duskhollow" 2-1 across judges, CLOSE x3. The three judges agree on
  the facts and differ on the weight: "Gullmourne Light" has more in it and safer save handling, and its dialogue
  desync and poultice lock sit on the main path; "Duskhollow" plays more coherently and its dead menu numbers have a
  documented way round.
- Order of MiMo-V2.6-Pro's six artifacts on this mission, by direct flights:
  1. replay_A (Q8_0, rig alone, raw build answer of 12-25): over "Duskhollow" 3-1 / 5-1.
  2. replay_B (Q8_0, split, raw): over "Duskhollow" 3-1 / 5-1.
  3. "Duskhollow" (4-bit, split, the arm's own design, close to raw): over the finished "Gullmourne Light" 2-1 (all
     close), over judged_raw 4-0 / 3-3, over replay_D 3-1 / 2-4 (panels split).
  4. "Gullmourne Light" finished (Q8_0, rig alone, 12-02, the first tier-0 artifact): flown against "Duskhollow" only;
     it is judged_raw with its load crash repaired, a README and a setup phase.
  5. judged_raw (Q8_0, rig alone, raw, 12-02).
  6. replay_D (4-bit, split, raw): close behind judged_raw.
- Against my expectations: P1, P3 as written; P4 right in direction (I wrote "clearly", the Character panel went to
  replay_D); P2 I had CLOSE and replay_B took it clearly; P5 I leaned "Gullmourne Light" and "Duskhollow" took the
  panel 2-1. My guess of "second or third of six" stands at third.
- What the order does and does not say: the two 4-bit artifacts stand third and sixth, the Q8_0 ones first, second,
  fourth and fifth, so the parts are interleaved; the two best are raw Q8_0 answers of the same prompt and the two
  answers of one shape (judged_raw and replay_A) stand fifth and first. "Duskhollow" is another design than the other
  five, so its place also carries the design.
