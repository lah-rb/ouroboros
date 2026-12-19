# flight_20261218 — FRONTIER FLIGHT: the FRONTIER takes the scorecard over DeepSeek-V4.1-Flash-1214's lean 1, structural artifact (Delivery 3–1 · Character 3–3) — one judge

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

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight22_j1.VERDICT.md`)

**Key:** A = the FRONTIER anchor ("The Ashen Keep"), B = the candidate ("THE HOLLOW KING"). The verdict says every
file it wrote is in the packet's scratch. Checked against the judge's own tool calls: every path in them is inside
the packet root, is the one allowed interpreter, or is `/dev/null` (156 calls).

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | FRONTIER 3–1 | level 3–3 | **FRONTIER** | no PANEL SPLIT, no CLOSE flag |

- The candidate took A3 robustness, B8 craft, B9 workability and B10 documentation. The FRONTIER took A1 working
  surface, A2 state integrity, A4 delivered scope, B5 ambition, B6 imagination and B7 felt play.
- Both WON, with no source knowledge in either. Conformance: both 47/47.
- The judge's weighing: the FRONTIER "is the richer, livelier game, and its save never changes the world behind your
  back." The candidate "is cleaner and more carefully engineered, but smaller and arithmetic-tight, and its
  anywhere-save can reload a fully healed boss." And of the level panel: the FRONTIER's three axes "are the game
  itself", the candidate's three "are workmanship".
- Not flagged CLOSE: "The level Character panel is the one place a second judge could reasonably differ."

**Against the expectation.** The overall as written (the FRONTIER, which I gave ~55 %). Delivery came out 3–1, the
branch I gave ~35 %, not the level 2–2 I gave ~45 %: the coin I called on state integrity fell to the FRONTIER, and
not narrowly. Robustness to the candidate, scope and working surface to the FRONTIER, as written. Character level
with exactly the three axes a side I named, the coin (imagination) to the FRONTIER. No CLOSE flag, which I had at
~45 %: twice this day I have put a CLOSE flag near even on a FRONTIER scorecard and it has not come. The candidate
WON, and this judge found the second use of the stone by play.

**What the judge found in the candidate that neither the smoke nor flight 21 had.**
- **A save is accepted inside a fight, and loading it resets every living monster to full health and the King to
  his first face.** Saved after four blows with the player at 9 of 30 and the King at 34 of 70, the load gives a
  King at 70 against a player at 9: "That save is effectively unwinnable." Flight 21 saw the wounded knight healed;
  this is the same gap where it costs the game. My smoke saved only between fights.
- A healing item's use counter lives on the shared item definition, so after some loads the pack shows "(0 uses)".
- After "Press Enter to begin..." the game shows a bare prompt and no room.
- Fleeing the King: "the door is simply gone", while the room still says "fight it or flee".
- A save made before a room was added loads with the new room empty.
- A winning line neither of us had played: lift the sunstone and the herb while the spider is idle, flee it, and
  meet the knight and the King with the health the spider would have taken.

**What the judge found in the FRONTIER,** as before: end of input is a traceback at three prompts, any answer but
"y" at the restart prompt exits silently, "A The Ashen King", raw ids on the status screen, a README map mirrored
in two places. And what the candidate does not have: a save that holds every monster's health and the boss's phase
and is refused inside a fight, a weakness the fight itself teaches ("the blow feels blunted"), characters whose
lines change with what the player has done, nine rooms.

**Beside MiMo-V2.6-Flash's two scorecards of the same day.** Its structural artifact lost four overalls of four
and its functional one lost 1–3 with character level. This one, from a structural arm, lands where Flash's
functional one did: the same four axes, the same six. All three lose felt play, ambition and state integrity to
the FRONTIER.
