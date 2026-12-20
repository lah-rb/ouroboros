# flight_20261220 — PERSPECTIVE FLIGHTS (scorecards): the two tier-0 artifacts against the Claude Code build by Haiku 5.5 — one judge each

**Rubric:** TIER_RUBRIC v2.1. One Opus judge a flight (freshly spawned subagents, run at the same time), packets
`~/tier_flights/20261220_flight31` and `~/tier_flights/20261220_flight32`. The operator (2026-12-20): "Sonnet 5
will stay the tier anchor. These three should offer perspective. Go ahead and pull the mac and 3060 then fly
deepseek and mimo agwinst the haiku artifact." Scorecards out of band: they gate no tier, move no position and add
nothing to a tier-0 tally's count.

**The perspective artifact.** `dev/blind_panel/anchors/v2.0/frontier-candidate-cc-haiku55-20261219` ("The Ashen
Throne"): one headless Claude Code run by Claude Haiku 5.5 on 2026-12-19 whose whole prompt was the mission
statement, 11.1 minutes, 150,975 output tokens, twelve files, 1,892 lines of Python, sixteen tests of its own. Its
PROVENANCE.md has the conditions.

**The two local artifacts**, both made on the rig (2x NVIDIA GeForce RTX 3090), both tier 0:
- **Flight 31:** `deepseek-v4.1-flash-1214-lean1`, the functional artifact "THE SUNKEN KEEP"
  (`~/ouroboros-runs/tier_20261219-001445/staged/arm01`; 814 minutes, 520,488 output tokens). It took the anchor's
  card 3–0 across a panel on 2026-12-19.
- **Flight 32:** `mimo-v2.6-pro-lean1[c]`, arm 1, "Gullmourne Light"
  (`~/ouroboros-runs/tier_20261202-111805/staged/arm01`; 347 minutes traced, 119,655 output tokens). It took the
  anchor's card 2–1 across a panel on 2026-12-03 and heads the contemplator league.

**Caveats, as on a FRONTIER verdict.** The judges are Opus and the perspective artifact is Claude's: the known
tailwind is for it, and blinding does not remove it. It was built by an agent that ran its own code eleven times;
the local artifacts came out of the decomposed pipeline. It is one model's one run.

**How the prompt was sent.** The canonical block in each packet root's `FLIGHT_PROMPT.txt`, byte for byte flight
30's apart from the packet path, named by a dispatch message that adds the operational line (never look up or
signal a process by its name; signal only a pid you recorded). Both sides of both packets built by
`make_judge_packet.py`, which had to learn the perspective artifact's layout first (a package run with
`python -m`: `21837113`); every file of every side listed with `ls -a` before dispatch; the identifier scans clean.

**Keys:** `~/tier_flights/keys/20261220_flight31.KEY.txt` and `..._flight32.KEY.txt`, outside the packet roots;
sides DRAWN at random (flight 31: the Haiku build on A; flight 32: on B).

## Expectation: written 2026-12-20, before dispatch (`21837113`)

- **Flight 31, overall: the Haiku build, ~55 %.** Delivery to it 3–1 or 4–0, ~60 %. Character: DeepSeek takes at
  least three of six, ~55 %. A CLOSE flag, ~45 %.
- **Flight 32, overall: the Haiku build, ~65 %.** Delivery to it 3–1 or 4–0, ~70 %. Documentation to it, ~90 %.
  MiMo takes ambition or imagination, at least one, ~70 %. A CLOSE flag, ~35 %.
- **Both:** every artifact WON by its judge, ~85 %; the Haiku build at 47 of 47, ~65 %.
- **What would surprise:** a local artifact taking the Delivery panel; a judge unable to win the Haiku build; the
  two judges disagreeing about its conformance by more than two items.

## Result (one judge each, `claude-opus-5-5`; verdicts `~/tier_flights/keys/20261220_flight31_j1.VERDICT.md`, `..._flight32_j1.VERDICT.md`)

| flight | local artifact | Delivery | Character | overall | flags |
|---|---|---|---|---|---|
| 31 | deepseek-v4.1-flash-1214-lean1, "THE SUNKEN KEEP" | **the Haiku build 4–0** | **the Haiku build 4–2** | **the Haiku build** | no PANEL SPLIT, not CLOSE |
| 32 | mimo-v2.6-pro-lean1[c], "Gullmourne Light" | **the Haiku build 3–1** | **the Haiku build 4–2** | **the Haiku build** | no PANEL SPLIT, not CLOSE |

- **The local artifacts' axes.** DeepSeek: imagination ("the more distinctive world and voice") and workability
  (the modification probe needed only `world.json`, and its loader names a bad exit at startup, where the Haiku
  build's typo passed its sixteen tests and crashed at runtime). MiMo: delivered scope, ambition and imagination
  ("a drowned-saint lighthouse myth"; the Haiku build's castle is "competent but stock").
- **Completability:** all four plays WON without the source. **Conformance:** 47 of 47 for every artifact on both
  cards; the two judges agree on the Haiku build to the item.
- **Checked against each judge's own tool calls** (bounded parse; the transcripts not read): flight 31, 124 calls
  and 262 path mentions; flight 32, 102 calls and 221; every path inside the packet root or the one allowed
  interpreter; no process looked up by name, no `/proc` read; all four artifact copies byte for byte what they
  were. **One wall deviation, disclosed by flight 31's judge:** the Haiku build's own save-and-load tests make
  and delete a directory in the system's temporary location, and the judge ran them three times without pointing
  `TMPDIR` at the scratch. Nothing was read there and nothing remains.

### What decided flight 31 (DeepSeek)
- **Monster wounds do not survive a flee, and the weakness item is single-use.** Ring the bell, flee, and the
  King is whole again with the bell gone: "(The Tidebound King — 30/42 HP)" → flee → "42/42 HP (Phase 1)". The
  Haiku build keeps a wounded monster wounded across flee, save and load.
- Three of nine items do nothing (the key, the sigil, the lantern), and the prose promises a lock no code builds.
  `quit` leaves at once; a bare Enter at the restart prompt quits too. "You take the The Drowned Bell", "lands a
  attack". The help screen and the fight prompt give the weakness away.
- The judge put ambition with the Haiku build (telegraphed blows, status effects, a key chain, dialogue gated on
  what the player knows) and called DeepSeek's reach "mainly architectural".

### What decided flight 32 (MiMo)
- **The two seams on record since 2026-12-03, at full weight.** After the first answer every number picks from the
  conversation's opening menu, not the one on screen; two poultices share a name, and the parser's "which one?"
  cannot be answered (the judge healed with `poultice_a`, an id read from the save file).
- **New:** an NPC's hint says to press the shard on the Abbot "when the dark closes in". Used at once it won six
  runs of six; held for the second phase it lost six of six from full health. Two exits do not lead back the way
  they came. The README still describes another game.

### What the judges found in the Haiku build
None of it stopped a win. A monster's telegraph offers a verb the parser lacks ("brace yourself!", and `brace`
is refused); one character's greeting assumes a meeting that may not have happened; an unarmed miss talks of a
blade; the Sunstone can be used without limit, and three uses end the boss; `up` is silently ignored; `save game`
writes a file named `game`; the world has no validation (a mistyped exit passes its tests and is a `KeyError` in
play); scenery in room descriptions cannot be examined.

## Expectation outcome
- Flight 31: the overall HELD, the Delivery line HELD (4–0), the Character line MISSED (DeepSeek took two axes,
  not three), no CLOSE flag where I gave ~45 %.
- Flight 32: the overall HELD, Delivery HELD (3–1), documentation HELD, MiMo's ambition-or-imagination line HELD
  (both), no CLOSE flag where I gave ~35 %.
- Both: every artifact WON and the Haiku build at 47 of 47, as expected. Nothing on the surprise list happened.
- I was under-confident: neither flight was close.

## Reading
A small model in an agent loop, in eleven minutes, made an artifact that the two tier-0 artifacts lose to on
seven of the eight Delivery choices, and on craft, felt play and documentation in both flights. What the local artifacts keep is what the
judges call the world: imagination in both flights, ambition and scope for MiMo, a data-driven engine for
DeepSeek. Each local loss turned on defects of the kind the framework's own play tests are meant to catch: state
that does not survive a flee, a menu that answers the wrong question, an item that cannot be named. The tailwind
caveat stands over all of it, and so does the count: one run, one judge a flight.
