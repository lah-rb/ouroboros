# flight_20261220 — PERSPECTIVE FLIGHTS (scorecards): the two tier-0 artifacts against the Claude Code build by Sonnet 5.5 — two panels of three, both 2–1 to the Sonnet build, every card CLOSE or split

**Rubric:** TIER_RUBRIC v2.1. Opus judges (freshly spawned subagents), one a packet. The operator (2026-12-20):
"Go ahead and fly the sonnet 5.5 artifact against Deepseek and Mimo". Scorecards out of band, as flights 31 and 32
were: they gate no tier, move no position and add nothing to a tier-0 tally's count. Each flight began with ONE
judge; each first judge flagged CLOSE, which calls a panel of three (§6(a)), registered before its judges flew.

**The perspective artifact.** `dev/blind_panel/anchors/v2.0/frontier-candidate-cc-sonnet55-20261219` ("The Hollow
Crown"): one headless Claude Code run by Claude Sonnet 5.5 on 2026-12-19 whose whole prompt was the mission
statement, 5.7 minutes, 9 turns, 44,234 output tokens. ONE file of 1,221 lines, no README, no tests.

**The two local artifacts**, both made on the rig (2x NVIDIA GeForce RTX 3090), both tier 0:
- **Flight 33:** `deepseek-v4.1-flash-1214-lean1`, "THE SUNKEN KEEP" (`~/ouroboros-runs/tier_20261219-001445/staged/arm01`).
- **Flight 34:** `mimo-v2.6-pro-lean1[c]`, arm 1, "Gullmourne Light" (`~/ouroboros-runs/tier_20261202-111805/staged/arm01`).

**Caveats, as on a FRONTIER verdict.** The judges are Opus and the perspective artifact is Claude's: the known
tailwind is for it. It was built by an agent that ran its own code; the local artifacts came out of the decomposed
pipeline. It is one model's one run.

**How the prompts were sent.** The canonical block in each packet root's `FLIGHT_PROMPT.txt` (flight 30's text
apart from the packet path), named by a dispatch message that adds the operational line (signal only a pid you
recorded; look up no process by name). Every side built by `make_judge_packet.py` with a clean identifier scan and
listed with `ls -a` before dispatch.

**Packets and sides** (keys in `~/tier_flights/keys/`, outside the packet roots):

| judge | packet | the local artifact sat on | how the side was chosen |
|---|---|---|---|
| 33 j1 | `20261220_flight33` | A | DRAWN |
| 33 j2 | `20261220_flight33_j2` | B | SET opposite judge 1 |
| 33 j3 | `20261220_flight33_j3` | B | DRAWN |
| 34 j1 | `20261220_flight34` | B | DRAWN |
| 34 j2 | `20261220_flight34_j2` | A | SET opposite judge 1 |
| 34 j3 | `20261220_flight34_j3` | A | DRAWN |

## Expectations: written before each dispatch

**Before the first judges (`080429d4`).** Flight 33, overall: the Sonnet build, ~60 %; Delivery to it 3–1 or 4–0,
~60 %; DeepSeek takes workability, ~80 %, and documentation, ~75 %; a CLOSE flag, ~35 %. Flight 34, overall: the
Sonnet build, ~70 %; Delivery to it 3–1 or 4–0, ~70 %; MiMo takes ambition or imagination, at least one, ~75 %;
documentation to the Sonnet build, ~55 %; a CLOSE flag, ~30 %. Both: every artifact WON, ~85 %; the Sonnet build
at 47 of 47, ~60 %. Surprises: a local artifact taking the Delivery panel; the Sonnet build taking workability
from DeepSeek; a judge unable to win the Sonnet build.

**Before flight 34's judges 2 and 3 (`e1aecbf3`).** The Sonnet build takes at least two of three overalls, ~65 %;
MiMo takes Character on at least two cards, ~70 %; the Sonnet build takes Delivery on all three, ~75 %; at least
one more CLOSE flag, ~70 %; at least one more PANEL SPLIT, ~60 %. Surprises: a judge giving MiMo the Delivery
panel; a judge not finding the dialogue seam.

**Before flight 33's judges 2 and 3 (`8f2ca7df`).** DeepSeek's artifact takes at least two of three overalls,
~55 %; workability and documentation to DeepSeek on all three cards, ~85 %; ambition and felt play to the Sonnet
build on all three, ~65 %; Delivery to the Sonnet build on at least one of the two cards to come, ~50 %; at least
one more CLOSE flag, ~75 %. Surprises: a judge who carries both potions and does not charge the lock; either
artifact not WON.

## Result (six judges, all `claude-opus-5-5`; verdicts `~/tier_flights/keys/20261220_flight3{3,4}_j{1,2,3}.VERDICT.md`)

### Flight 33 — DeepSeek's "THE SUNKEN KEEP": **the Sonnet build 2–1 across judges**

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | level 2–2 | DeepSeek 4–2 | **DeepSeek** | CLOSE |
| j2 | the Sonnet build 4–0 | DeepSeek 4–2 | **the Sonnet build** | PANEL SPLIT, not CLOSE |
| j3 | the Sonnet build 3–1 | level 3–3 | **the Sonnet build** | CLOSE |
| by axis majority | the Sonnet build 3–1 | DeepSeek 4–2 | | |

- **Unanimous:** state integrity, delivered scope, ambition and felt play to the Sonnet build; imagination,
  workability and documentation to DeepSeek.
- **Two of three:** working surface to the Sonnet build; robustness and craft to DeepSeek.

### Flight 34 — MiMo's "Gullmourne Light": **the Sonnet build 2–1 across judges**

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | the Sonnet build 3–1 | MiMo 4–2 | **the Sonnet build** | PANEL SPLIT, CLOSE |
| j2 | the Sonnet build 3–1 | MiMo 4–2 | **MiMo** | PANEL SPLIT, CLOSE |
| j3 | the Sonnet build 3–1 | MiMo 4–2 | **the Sonnet build** | PANEL SPLIT, CLOSE |
| by axis majority | the Sonnet build 3–1 | MiMo 4–2 | | |

- **Unanimous:** working surface, state integrity, robustness and felt play to the Sonnet build; delivered scope,
  ambition, imagination and workability to MiMo.
- **Two of three:** craft to the Sonnet build; documentation to MiMo.
- The three cards are the same card. Only the overall differs, and each judge says the call is close.

**Completability and conformance.** Every artifact WON on every card, none with knowledge from the source; every
artifact 47 of 47 on every card.

**The PANEL SPLITS.** Four of the six cards split: Delivery to the Sonnet build, Character to the local artifact.
By §6 a split is the operator's to rule where a tier or a row hangs on it; nothing hangs on a perspective flight.
It is recorded as the finding it is: both local artifacts are judged the richer design and the better thing to
work in, and the lesser game to play.

## The walls

Checked against each judge's own tool calls (bounded parse; the transcripts not read): 97 to 203 calls a judge; no
process looked up by name and no `/proc` read by any; every artifact copy in every packet byte for byte what it
was. Three disclosed steps outside a packet:

- **Flight 33 j2, the deciding card of its panel:** to test the Sonnet build's "Python 3.8+" claim the judge
  listed `/usr/bin/python3*` and then PARSED both artifacts' files, in its scratch, with a second interpreter
  (`~/.pyenv/shims/python3.11`, `ast.parse` only; neither game was run with it). The prompt allows one
  interpreter. Nothing about either artifact's origin was exposed, and the finding it produced (the claim is
  false) was reached by two other judges from the grammar alone. **Whether such a slip voids a verdict was a ruling
  left open on 2026-12-18, and it mattered here: without this card the panel stands 1–1.** The operator, after
  the panels: **"These results look fair as is."** The card stands, and so does the panel.
- **Flight 34 j1:** the same listing of `/usr/bin/python3*`, and no second interpreter.
- **Flight 33 j1:** one `cd` into the system's temporary directory and straight back, nothing run or written.

## What the judges found

**In the Sonnet build** (none of it stopped a win):
- **Two potions with one name.** The inn's potion and the innkeeper's gift are the same item twice; once both are
  carried, `use`, `drop` and `examine` all answer "Which do you mean? Be more specific." and nothing resolves it.
  Four of the six judges hit it, on the ordinary route, and it locks 50 health of healing in the boss fight. It
  is the same class of seam as MiMo's poultices. My smoke missed it.
- The advertised `?` alias never fires (the tokenizer strips it). A hint names a "carving on the mantel" that
  cannot be examined. `[L]oad` on the victory screen does nothing. A telegraphed blow is silently replaced when
  the same hit crosses into the second phase.
- **Working in it:** adding a room makes every existing save refuse to load; a room written without a `features`
  key is a traceback on `examine`; a mistyped exit is a `KeyError` in play; a weapon's number is repeated in its
  prose. Its "Python 3.8+" claim is false (a quoting form that needs 3.12).
- **For it, unanimously:** every monster telegraphs and can be braced against; the boss cannot be hurt until the
  stone, found by examining an altar, breaks his ward; saves round-trip even inside a fight; wounds survive a
  flee.

**In DeepSeek's artifact:** the flee that leaves the player standing beside a passive guard, free to loot the
room and walk past (all three judges; one calls it "a free bypass of every guardian"); monsters whole again after
a flee; three inert items and a sealed door that is only prose; fights that are "fixed arithmetic"; a help screen
that names the weakness; "the The Drowned Bell". For it: the world and its idea, a README that matches play, and a
data-driven engine whose loader names a bad exit at startup and still loads an old save after an edit.

**In MiMo's artifact:** the conversation menu that answers from the node the conversation opened on (all three)
and the two poultices that cannot be told apart (all three), both on record since 2026-12-03; fights that show no
enemy health; a README for another game. For it: the three gated progressions, the item-stealing witch, the
examinable scenery, the world.

## Expectation outcome
- **First judges.** Flight 33: the overall MISSED on the first card (DeepSeek) and the Delivery line MISSED
  (level); workability and documentation HELD; the CLOSE flag I gave ~35 % came. Flight 34: the overall, Delivery
  and MiMo's ambition-or-imagination line HELD; documentation MISSED (to MiMo, on two cards of three in the end);
  the CLOSE flag I gave ~30 % came. Every artifact WON and the Sonnet build at 47 of 47: HELD. Nothing on the
  surprise list happened.
- **Flight 34's panel.** Every line HELD: two of three overalls, Character to MiMo on all three cards, Delivery to
  the Sonnet build on all three, two more CLOSE flags, two more splits; all three judges found the dialogue seam.
- **Flight 33's panel.** The overall MISSED: I gave DeepSeek ~55 % to take two of three and it took one.
  Workability and documentation to DeepSeek on all three, ambition and felt play to the Sonnet build on all
  three, Delivery to the Sonnet build on both remaining cards, one more CLOSE flag: HELD. On the surprise list:
  judge 3 does not report the potion lock, and its record does not say whether it carried both.
- After under-calling the Haiku flights' margins I raised my confidence, and these were the close ones.

## Reading
Against the Haiku build the two tier-0 artifacts lost plainly; against the Sonnet build they are level with it:
each took one card of three and the Character panel by axis majority. What separates the two Claude builds is
what the smaller one shipped and the larger one did not: tests, a README, and no item that cannot be named. The
Sonnet build's lead is in what a player meets in a fight (telegraphs, a weakness that gates, saves that hold);
the local artifacts' is in the world and in the code. The same seam class decided cards on both sides of flight
34: an item that cannot be told from its twin. The caveats stand over all of it: Opus judges on a Claude artifact,
and one run. The operator, after reading them: "These results look fair as is."
