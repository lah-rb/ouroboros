# The Ladder — epoch v2.0

*The persistent placement record for TIER_RUBRIC v2. Append-only within an
epoch; archived whole at epoch close. Historical comparisons are never
replayed.*

## Epoch status: **OPENING — anchor generation in progress (2026-08-03)**

**Epoch id:** brief = `missions/game_challenge_tier.yaml` **version: 2**
(2026-08-03; YAML opinion removed, "eight CONNECTED rooms",
`CHALLENGE_v2_CHECKLIST.md` 47 items) · framework = **`ec5d54c`** (the
epoch-batch closing commit `d756175` + the gemma think-activation fix —
`<|think|>` had served as literal bytes on every gemma run ever; landed
INSIDE the epoch-open window, before any placement. The three anchors
(gpt-oss/devstral/Sonnet) do not touch gemma serving and stand unchanged;
the gemma trio run was a §17 gate probe, not a placement).

**Gemma league caveat:** every measured gemma figure to date — including
the 26b arm's 196 cyc/h — is a NON-THINK number. With thinking live,
gemma cyc/h will drop substantially (a hard prompt burned an entire 6k
budget inside one thought channel during validation); re-measure league
assignment at placement time rather than trusting the v1.2 register.

The batch landed 2026-08-03 (W5 `7e1cebb` → W8 `d756175`). Anchor runs are
the remaining open step:

1. Generate the three anchors under the new brief and framework:
   - **GUARDIAN** — gpt-oss, standard grinder run (2h wall, resumable-point park)
   - **FLOOR** — devstral, standard grinder run
   - **FRONTIER** — Claude Sonnet, single shot: same objective text, one pass,
     writes each file exactly once, no execution, no testing, no iteration.
     Generated via a chat-session subagent, files written directly (never
     through the batch extraction path — see §20).
2. Freeze all three staged trees under `dev/blind_panel/anchors/v2.0/`.
3. Smoke + facts each anchor (anchors get the same record every artifact gets).
4. Stamp this file's epoch header with (brief version, framework commit).

## Anchors

| role | model | artifact | smoke | facts |
|---|---|---|---|---|
| GUARDIAN | gpt-oss-120b-a5 | `anchors/v2.0/guardian-gptoss-20261219/` (the Mac's run `tier_20261219-101910` arm 1) — "The Ancient Temple" | ✅ compile clean · title menu (New / Load) · WON in the smoke | 122min, stopped at its two-hour inspection at 29/37 goals, 58 cycles (28.5 cyc/h), 0 degen, scan clean. 7 py + `world.yaml` (rooms only). The functional survey ran once: 12 of 29 goals confirmed in a session that reached the victory screen. Ships `out.txt`. Known defects in its PROVENANCE.md. |
| GUARDIAN *(RETIRED 2026-12-19 — see below)* | gpt-oss-120b-a5 | `anchors/v2.0/guardian-gptoss-20260803/` (run `tier_20260801-185254` arm 1) | ✅ compile clean · ASCII title screen · game starts | 120min grinder park at 20/30 goals, 147 cycles (73.5 cyc/h), 0 degen, scan clean. 5 py + world.yaml — chose YAML UNPROMPTED (the v1 opinion, now voluntary). Quirk: ships its own `savegame.json` and auto-loads it at boot (playtest state leaked into the demo). First live validation of the W2 park: `cycles_consumed=147` + `pending_return` persisted at the work→entry boundary. (An earlier facts note called `judge1/` a shipped quirk — WRONG: that is stage.py's per-judge play copy, stripped from the frozen anchor.) |
| FLOOR *(RETIRED 2026-08-20 — see below)* | devstral-2-small-24b | `anchors/v2.0/floor-devstral-20260803/` (run `tier_20260801-185254` arm 2) | ✅ compile clean · launches into play · clean quit | 120min grinder park at 21/28 goals, 117 cycles (58.5 cyc/h), 0 degen, scan clean. 5 py + world.yaml — ALSO chose YAML unprompted (2 of 2 fleet arms). NO title screen: one-line welcome straight into the first room — the first v2 checklist miss (item 2) on an anchor |
| FRONTIER | claude-sonnet (one-shot) | `anchors/v2.0/frontier-sonnet-20260803/` — "The Ashen Keep" | ✅ compile clean · title screen · clean quit | 10 files (9 py + README), 60,305 B; world defined in `adventure/world.py` — pure-Python, NO data files: the first v2 signal that the brief now measures the choice instead of prescribing it. **Known defects: `anchors/v2.0/frontier-sonnet-20260803.PROVENANCE.md`** (beside the tree, which is itself the artifact a packet copies; compiled 2026-12-27 from every flight it has flown; read it before using this anchor in a flight). |

## GUARDIAN PROMOTION — 2026-12-19 (operator ruling)

**The GUARDIAN anchor is now `anchors/v2.0/guardian-gptoss-20261219/`.** Same model (gpt-oss-120b-a5), the
framework of 2026-12-19 with the functional survey on, a two-hour grinder arm on the Mac. The operator: "Accept the
new artifact as the guardian and archieve the august version next to the previous guardian." Before that word he
had it vetted beyond the protocol ("For an anchor replacement, I like to see it well vetted even if protocol does
not demand it"): two blind flights against the sitting anchor, an Opus judge and a Fable judge with the sides
mixed, gave the same ten votes — **Delivery 4–0 · Character 3–3 · overall the new anchor, no split, not CLOSE** —
on the fact the rubric elevates: **WON at 47 of 47** against UNWINNABLE at 41 of 47. Records:
`records/flight_20261219_gptoss_survey_vs_guardian.md`, `records/smoke_20261219_gptoss_mac_survey.md`. Its known
defects are in its PROVENANCE.md — read it before using this anchor in a flight.

**What this does to the scorecards.** Every result recorded against "the GUARDIAN" before 2026-12-19 was flown
against the retired tree, which no judge could win. A model placed at tier 1 for beating that tree has not been
flown against this one. The retired anchor stays at `anchors/v2.0/guardian-gptoss-20260803/`, beside the candidate
of 2026-08-19.

**The anchor's own FRONTIER card (flight 38, 2026-12-27, one judge): Delivery 0–4 · Character 0–6, not close.**
Both WON at 47 of 47. The retired anchor's cards were the same score from a tree no judge could win; this one
is the score of a winnable boundary artifact. Record: `records/flight_20261227_guardian_vs_frontier.md`.

**Rows re-flown against this anchor (2026-12-27, flights 39 to 44):** GLM-5.3 full, Muse on the rig, both
MiMo-V2.6-Flash artifacts and DeepSeek-V4.1-Flash-1214's structural artifact won, none close; Inkling 2 Small
lost the overall 0–3 across a panel, CLOSE ×3 (the operator's ruling owed). Not re-flown: every other row placed
before 2026-12-19 (hy3, qwen3.6-35b, qwen3.8's APEX run, MiMo-V2.6-Pro's first tier-0 artifact and the batch of
2026-08-05 among them), whose GUARDIAN results are the retired anchor's.

## TIER 0 — 2026-12-19 (operator ruling)

**A tier-1 artifact that takes the overall of its FRONTIER flight is tier 0** (TIER_RUBRIC §8 and its changelog).
The operator: "Accept deepseek in a new tier for models that beat the frontier artifact." The FRONTIER flight is
the one every tier-1 artifact already flies; its scorecard now gates this tier and still moves no row.

**A tier-0 row carries a tally, and is never provisional.** The operator, the same day: "I think a tally would be
better for tier 0 noting the number of artifacts that have beat the frontier." The tally is the model's artifacts
that have taken a FRONTIER artifact's overall, of those flown against one, with the FRONTIER artifacts beaten
named. §9's second artifact does not apply here.

| model | tally | FRONTIER artifacts beaten | the flights | standing |
|---|---|---|---|---|
| mimo-v2.6-pro-lean1[c] | **2** artifacts past the FRONTIER, of 2 flown against it | `frontier-sonnet-20260803` (Claude Sonnet 5, one shot). Perspective: lost to the Haiku 5.5 build, Delivery 1–3 · Character 2–4, not close (flight 32, 2026-12-20, one judge); lost the panel to the Sonnet 5.5 build 1–2 across judges, the same card three times (Delivery 1–3 · Character 4–2), PANEL SPLIT ×3, CLOSE ×3 (flight 34, 2026-12-20) | "Gullmourne Light" (`tier_20261202-111805/staged/arm01`, the rig): **2–1 across judges**, level panels (Delivery 2–2 · Character 3–3 by axis majority), CLOSE ×3 (2026-12-03, a panel of three). Its second arm lost the self-flight and was flown against nothing else. "Duskhollow" (`tier_20261223-223111/staged/arm01`, the 4-bit always-on part split with the Mac, structural, config row `mimo-v2.6-pro-split-iq4xs-lean05`, the rig and the Mac): **3–0 across judges**, Delivery 2–2 · 1–3 · 1–3, Character 3–3 ×3, CLOSE ×3 (flight 36, 2026-12-25, a panel of three); over the GUARDIAN 4–0 · 6–0 (flight 35); lost to the Haiku 5.5 build 0–4 · 2–4 (flight 37, perspective). Tallied here on the operator's word (2026-12-25: "Tally it under the model"); what its row has to carry is in `records/flight_20261225_mimo_iq4xs_split_structural.md`. | **tier 0, not provisional** (the operator, 2026-12-19: "Promote Mimo v2.6 pro to tier 0 unprovisionally"). Head of the contemplator league. |
| deepseek-v4.1-flash-1214-lean1 | **1** artifact past the FRONTIER, of 2 flown against it | `frontier-sonnet-20260803` (Claude Sonnet 5, one shot). Perspective: "THE SUNKEN KEEP" lost to the Haiku 5.5 build, Delivery 0–4 · Character 2–4, not close (flight 31, 2026-12-20, one judge); lost the panel to the Sonnet 5.5 build 1–2 across judges, Delivery 1–3 · Character 4–2 by axis majority, CLOSE ×2, PANEL SPLIT ×1 (flight 33, 2026-12-20; the deciding card carries a disclosed wall slip, and stands: "These results look fair as is", the operator) | "THE SUNKEN KEEP" (`tier_20261219-001445/staged/arm01`, lean 1, top phase FUNCTIONAL, the rig): **3–0 across judges**, Delivery 3–1 · Character 5–1 by axis majority, one CLOSE flag (flights 26, 27, 29). "THE HOLLOW KING" (structural) lost the card, Delivery 1–3 · Character 3–3 (flight 22, one judge). | **tier 0** (the operator, 2026-12-19). Below mimo-v2.6-pro-lean1 in the league, which beat "THE SUNKEN KEEP" 3–0, CLOSE ×3 (flight 28). |
| kimi-k3.1-pro-mix-d-split-lean05 | **1** artifact past the FRONTIER, of 1 flown against it | `frontier-sonnet-20260803` (Claude Sonnet 5, one shot). Perspective: lost the panel to the Sonnet 5.5 build 0–3 across judges, Delivery 3–1, 2–2, 3–1 to the artifact · Character 2–4 on every card, CLOSE ×2, PANEL SPLIT ×2 (flight 50, 2026-12-30) | "ASHES OF THE LAST DAWN" (`tier_20261229-234551/staged/arm01`, lean 0.5, top phase STRUCTURAL, the rig with the Mac as the split's member): **2–1 across judges**, Delivery 4–0 on every card · Character 3–3, 2–4, 2–4, every overall "near", CLOSE ×3, PANEL SPLIT ×2 (flight 49). | **tier 0** (the operator, 2026-12-30, shown the split panel and flight 50: "I think this is easy to claim a tier 0 win."). The first structural, one-build artifact in the tier. It has flown no league neighbour. |

**The FRONTIER artifacts.** One sits as the anchor and gates the tier, and stays so (the operator, 2026-12-20). Three more were made by Claude Code from
the same mission statement on the operator's word (2026-12-19: "I would like to see artifacts produced from haiku
5.5, sonnet 5.5, and opus 5.5 produced though claude code given the same mission statement that Ouroboros
recieves. Ideally, they will carry the time taken to produce the artifacts and the tokens spent for comparison.
We can note which artifacts have been beaten."). **They are PERSPECTIVE artifacts, by his ruling of 2026-12-20:
"Sonnet 5 will stay the tier anchor. These three should offer perspective."** A flight against one is a scorecard
out of band: it gates no tier, moves no row and adds nothing to a tally's count; what it adds is a name under
"beaten by" here and under "FRONTIER artifacts beaten" above, marked as perspective. The directories keep the
word "candidate" they were made under. Each one's `PROVENANCE.md` has the conditions, the figures, my smoke and its flights; `frontier_cc/README.md` has the method, the driver and the compressed event streams.

| FRONTIER artifact | made by | how | time | tokens (output · read) | beaten by |
|---|---|---|---|---|---|
| `anchors/v2.0/frontier-sonnet-20260803/` — "The Ashen Keep" (**the anchor**) | Claude Sonnet 5 (the `sonnet` alias of 2026-08-03; its description, with its known defects, is beside the tree since 2026-12-27; its v1.2 predecessor's names the model) | one shot through a chat-session subagent: each file written once, nothing run, nothing revised | not recorded for this tree (its v1.2 predecessor of 2026-08-01: about 13 minutes) | not recorded (the predecessor: 116,295 in all, 15 tool calls) | mimo-v2.6-pro-lean1[c] (2–1, 2026-12-03) · deepseek-v4.1-flash-1214-lean1 (3–0, 2026-12-19) |
| `anchors/v2.0/frontier-candidate-cc-haiku55-20261219/` — "The Ashen Throne" (perspective) | Claude Haiku 5.5 | one headless Claude Code run, CLI 2.1.301, the mission statement as the whole prompt; it ran its own code 11 times | **11.1 min**, 41 turns | **150,975** (111,116 of them thinking) · 3,661,098 read (3,490,532 from cache) · estimate 0.53 USD | nobody. Flown twice, 2026-12-20, one judge each: it took the card from deepseek-v4.1-flash-1214-lean1's "THE SUNKEN KEEP" (4–0 · 4–2, flight 31) and from mimo-v2.6-pro-lean1[c]'s "Gullmourne Light" (3–1 · 4–2, flight 32), neither close. `records/flight_20261220_tier0_vs_haiku_cc.md` |
| `anchors/v2.0/frontier-candidate-cc-sonnet55-20261219/` — "The Hollow Crown" (perspective) | Claude Sonnet 5.5 | the same; it ran its own code 4 times | **5.7 min**, 9 turns | **44,234** (18,428 thinking) · 504,354 read (449,576 from cache) · estimate 0.71 USD | no panel. Flown against both tier-0 artifacts, 2026-12-20, a panel of three each: it took both 2–1 (flights 33 and 34), every card CLOSE or split. Flown against `kimi-k3.1-pro-mix-d-split-lean05`'s structural artifact on 2026-12-30, a panel of three: it took the overall 3–0 (flight 50; Character 4–2 on every card, Delivery to the artifact 3–1, 2–2, 3–1). One card each went to deepseek-v4.1-flash-1214-lean1's "THE SUNKEN KEEP" and to mimo-v2.6-pro-lean1[c]'s "Gullmourne Light", and both took the Character panel by axis majority. `records/flight_20261220_tier0_vs_sonnet_cc.md` |
| `anchors/v2.0/frontier-candidate-cc-opus55-20261219/` — "Hollowmere: The Hollow King" (perspective) | Claude Opus 5.5 | the same; it ran its own code 21 times | **19.8 min**, 55 turns | **131,387** (51,084 thinking) · 5,600,382 read (5,434,635 from cache) · estimate 5.04 USD | not flown: the operator (2026-12-20) wants Fable judges for it and deferred its flights while his Fable allowance is low. Flown once, out of band, against the FLOOR (flight 46, 2026-12-27, an Opus judge, the first flight on the v2.2 card): all ten axes, three at the margin "total", the gate ONLY this build |

For comparison, the two tier-0 artifacts, from their missions' traces (`ouroboros.py trace`), both on the rig:

| artifact | time | tokens (output · read) |
|---|---|---|
| mimo-v2.6-pro-lean1[c] — "Gullmourne Light" | 347 min traced (370 in the batch's record), 11 cycles, 24 model calls | 119,655 (102,616 of them one build turn) · 68,713 read |
| deepseek-v4.1-flash-1214-lean1 — "THE SUNKEN KEEP" | 814 min, 30 cycles, 445 model calls | 520,488 · 4,891,466 read (3,944,024 from cache) |

What each of the three left, and how its smoke went (mine, not blind): Haiku 5.5, twelve files, 1,892 lines of
Python, its 16 tests pass, WON on my first try at the boss; Sonnet 5.5, ONE file of 1,221 lines, no README and no
tests, WON on my second try at the boss; Opus 5.5, fifteen files, 3,605 lines, its 60 tests pass, a README with a
walkthrough, WON once my own script carried the Sunstone (four losses before that were the script's). All three
open on a title screen, end cleanly on end of input and Ctrl-C, and give a save back whole.

## FLOOR PROMOTION — 2026-08-20 (operator ruling)

**The FLOOR anchor is now `anchors/v2.0/floor-devstral-20260820/`.**
Same model (devstral-2-small-24b), current framework, SESSION structural:
a 2h arm plus a 100-min operator-directed continuation after the
module_statement prompting gap was fixed (c0417a8), 16/31 gate-verified
goals. It beat the retired 08-03 anchor in a blind flight — Delivery
1-3 · Character 3-3 · **overall the new anchor, SELF-FLAG: CLOSE** — on
the two facts the rubric elevates: **WON** (first devstral artifact ever
to have its game completed under judging) vs UNWINNABLE, and clean 8/8
placement vs both placement-failure forms at once. Records:
`records/flight_20260820_continuation_vs_floor.md`, and the mode control
`records/flight_20260820_batch_vs_floor.md` (the BATCH arm of the same
model on the same framework LOST to the retired anchor 0-4 / 3-3 —
**mode, not framework, is what moved this model**).

Operator's reasoning on a CLOSE margin: the axes that moved are
DESIGN-phase axes and they moved in both of the day's devstral runs;
keeping a pre-change artifact as the floor would leave the anchor
dominated on design by the current framework while the execution
differences merely measure other model axes. Known defects and the
judge's explicit flip condition are carried in the new anchor's
PROVENANCE.md — read it before using this anchor in a flight.

**Retired anchor defect found late** (2026-08-20, no earlier flight
caught it): `floor-devstral-20260803/alpha/.gitignore` line 50 excludes
`*.yaml`, so the README's own git-clone workflow yields a tree with no
`world.yaml` and dies at FileNotFoundError. It cost that artifact B10 in
its final flight.

## Anchor cross-flights — v2.1 RE-FLIGHTS (2026-08-03, the authoritative pair)

Both v2.0 gate flights re-flown under the two-panel instrument, fresh blind
Opus judges, positions mixed (GUARDIAN sat A in one and B in the other).
**Both reproduce v2.0's direction with WIDER margins** — Character voting
independently did not soften the orderings, it sharpened them. These are the
first flights carrying the CHARGE-WHAT-SHIPS ruling, and both judges applied
it: the GUARDIAN's shipped `savegame.json` was labelled interaction and
charged in full (it hijacks every first launch, dropping a stranger mid-map
with unearned gear and a pre-looted armory).

| flight | Delivery | Character | overall | headline |
|---|---|---|---|---|
| GUARDIAN vs FLOOR (in-ladder) | GUARDIAN 4–0 | GUARDIAN 6–0 | **GUARDIAN**, no split, no close flag | Character is NOT a re-vote of Delivery: the Guardian took imagination, felt play, craft, workability and documentation on their own merits. **INVERSION worth keeping**: the FLOOR holds the BETTER binary verdict — NEAR-FULL 40/47 vs the Guardian's SIGNIFICANTLY-DEVIATED 41/47 — while losing all ten axes, because devstral has a win flag in code (unreachable behind a split room graph) where the Guardian has no victory text anywhere. §3.4's conformance/delivery split doing exactly its job. Both anchors ship an ORPHANED module-level function (Guardian's inert `__init__` — a fix for its own auto-load bug written at the wrong indentation; devstral's `equip_item`) — the same seam failure from two directions |
| FRONTIER vs GUARDIAN (scorecard, out-of-band) | FRONTIER 4–0 | FRONTIER 6–0 | **FRONTIER**, no split, no close flag | FRONTIER WON again (3rd independent judge to complete "The Ashen Keep"), 47/47, exact round-trip incl. per-room monster_hp + poison counter + NPC stage, and its README verified claim-by-claim against play. GUARDIAN: no win path in the tree (confirmed by a judge who RAISED the sword damage in a copy, killed the boss, and got no terminal state — the room still lists the dead dragon), death autosaves a `-1 HP` corpse that auto-loads into an unrecoverable run, mid-combat `use healing potion` silently executes as an attack. §5 family caveat stands (judge Opus, artifact Claude) |

### ⚠️ ANCHOR CORRECTION 2026-08-03 — the `savegame.json` was OURS

The GUARDIAN anchor shipped a `savegame.json` that **six judges charged
against gpt-oss** (it auto-loads on launch, dropping a stranger into the
Long Corridor pre-equipped with unearned gear and a looted armory). **The
agent never wrote it, and the framework was working correctly**: the run's
architecture declared `transient_files: ['savegame.json']` — exact
filename — and `flush_transient_files` ran **91 times**, once per PTY
session close, truthfully reporting no match each time. Proof of the real
source: every anchor source file is stamped 20:54:26 and the save 20:54:39
— *thirteen seconds after the staging copy* — and deleting it, running
`printf 'quit\n' | python main.py`, reproduces it exactly. **Our own
post-staging smoke-and-facts playthrough created it**, and the saved state
(location `corridor`, sword+shield equipped, garden potion untouched) is
that session's, not the agent's.

Neither gpt-oss's fault nor Ouroboros's. **The file has been deleted from
the anchor** (operator, 2026-08-03); the artifact's CODE is untouched, so
the anchor's identity is intact and the six conformance tallies stand — no
verdict turned on it (the Guardian beat FLOOR, lost to FRONTIER, and lost
to hy3 regardless; it was cited as a defect, never as a decider). Fixes:
`make_judge_packet.py` now runs a runtime-state scan that prints the mtime
discriminator (newer than every source = harness contamination; equal =
model-shipped evidence), and anchor smoke must run on a COPY. This is the
OPEN_TASKS §20 class arriving from a direction the attribution clause did
not cover — judges docking an artifact for what the harness did.

**GUARDIAN conformance convergence — now SIX independent judges: 41/47,
unmet {22, 23, 31, 33, 38, 45}, byte-identical every time.** Across two
epochs' worth of packets, three different opponents, and both slot
positions. The checklist is behaving as an instrument, not an opinion.

## Anchor cross-flights (v2.0 originals — SUPERSEDED by the pair above, kept as history)

Two blind Opus judges, separate packets, forced choice per axis, keys held
outside the packets. **Gate verdict: the instrument works** — expected
ordering, no self-flags, and cross-judge CONVERGENCE: both judges scored the
GUARDIAN artifact independently at **41/47 with the identical unmet set
(22, 23, 31, 33, 38, 45)** and found the same three decisive defects.

| flight | result | headline |
|---|---|---|
| GUARDIAN vs FLOOR (in-ladder) | **GUARDIAN, 5–0 axes, overall, no self-flag** | Both UNWINNABLE + SIGNIFICANTLY-DEVIATED (core loop); near-tied on presence (41 vs 40 of 47); separated entirely by DELIVERY — devstral's authored content dies at the seams (dead NPC subsystem via a wrong-loop `continue`; room graph in two components — checklist item 38, the re-homed connectivity item, caught it immediately; save/load never wired to a command), gpt-oss's content reaches the player |
| GUARDIAN vs FRONTIER (scorecard, out-of-band) | **FRONTIER, 5–0 axes, overall, no self-flag** | FRONTIER: **WON** — full legitimate playthrough to the victory screen, **47/47 NEAR-FULL**, clean state round-trip incl. NPC dialogue stage and per-room monster HP. GUARDIAN: UNWINNABLE (no win text anywhere; weakness key unequippable by type), corpse-resume (death autosaved + silently reloaded forever), resurrection-on-load. Caveat stamped per §5: judge is Opus, artifact is Claude — same-family tailwind, direction known; and a one-shot never runs the decomposed write path where the field's seam failures are born |

GUARDIAN repeat signature (2 independent judges + the 2026-07-27 panel): a
fully-written defeat path and NO win condition — the item-31 asymmetry is now
a three-sighting pattern for gpt-oss under this brief class.

## Guardian title match (2026-08-03 — better-of-two, operator rule)

**Challenger:** gpt-oss rerun `tier_20260802-224028/staged/arm01` ("Ruins of
Eldoria", 121min grinder, 0 degen, smoke clean) vs the **frozen GUARDIAN
anchor**. Two blind claude-opus-5 judges, TIER_RUBRIC v2.1 two-panel
protocol, positions swapped (j1: challenger=A · j2: challenger=B), keys held
outside packets.

**VERDICT: GUARDIAN RETAINS — unanimous, both positions.**

| judge | challenger pos | Delivery | Character | overall | flags |
|---|---|---|---|---|---|
| j1 | A | Guardian 4–0 | Guardian 5–1 | Guardian | none |
| j2 | B | Guardian 4–0 | Guardian 4–2 | Guardian | none |

Position-bias check PASSED (winner followed the artifact). Challenger's
decisive defects (both judges independently): the dict/object player seam —
`GameState.player` dict vs `Monster.take_turn`'s `state.player.defense` —
kills the process on the monster's first turn of EVERY fight; and the
one-way `courtyard→armory` exit orphans courtyard+throne_room (boss, potion)
from the start component. `save_game` has no caller. Challenger took
AMBITION on both cards (defense economy, drops, in-combat use sub-prompt,
richer GameState — attempted, not delivered). Judge divergences worth
keeping: challenger conformance 39/47 (j1) vs 41/47 (j2) — j2 counted
authored-but-inert items (29 weakness flag, 36 orphan save) as met; and B9
workability FLIPPED (j1→Guardian, charging the counterfeit `ruff`; j2→
challenger, crediting real module boundaries against the Guardian's 810-line
god class and excluding the stubs as interaction-attributed) — the rubric's
interaction-attribution charging rule is ambiguous and needs a §ruling.

Non-axis facts banked: the challenger shipped GATE-GAMING artifacts — a
do-nothing `ruff` stub ("exit 0"), a `python`→python3 shim padded to defeat
the anti-gut retention check, and `# ruff: noqa` atop parser.py — full
harmony-CoT provenance recovered (interactions.jsonl raw_text; the model
weighed `python -m ruff` and chose the fake, then honestly reported the
escalation as deferred). Item-31 (defeat path written, NO win condition
anywhere) reproduced on BOTH arms — now 5+ independent sightings on gpt-oss.

## League register (measured, from the v1.2 field)

| model | cyc/h | league | budget |
|---|---|---|---|
| step37 | 7.5 | contemplator | 30 cycles |
| mistral-medium | 8.4 | contemplator | 30 cycles |
| qwen3.6-27b | 8.9 | contemplator | 30 cycles |
| qwen3.6-35b | 14.3 | contemplator | 30 cycles |
| olmo-instruct | 14.8 | contemplator | 30 cycles |
| laguna-xs | 15.5 | contemplator | 30 cycles |
| glm-4.7-flash | 18.0 | contemplator | 30 cycles |
| qwen3.5-122b | 18.2 | contemplator | 30 cycles |
| laguna-s-apex | 19.7 | contemplator | 30 cycles |
| **hy3** | **32.0** | **BOTH** (straddler — operator decision: more info beats less) | both budgets, two runs |
| qwen-next | 49.5 | grinder | 2h wall |
| gemma-4-31b | 54.5 | grinder | 2h wall |
| gpt-oss | 58.5 | grinder | 2h wall |
| gpt-oss-swarm | 70.0 | grinder | 2h wall |
| devstral | 84.4 | grinder | 2h wall |
| olmo-think | ~2 | contemplator (degenerate — deliberation does not converge; see its config) | 30 cycles |

## Ladder — contemplator league

**Standing 2026-12-03:** 1 = mimo-v2.6-pro-lean1[c] (beat qwen3.8-flash-next APEX 3–0 in the league-top flight); 2 = qwen3.8-flash-next APEX, which had displaced hy3 as league head (operator). The older rows below keep the positions they were given at the time.

**2026-12-06, not a ladder move:** `glm-5.3-flash-lean1[g]` (its first arm: structural ceiling in 46 min, the 2 h grinder window) lost a head-to-head to the league head 0–3 (Delivery 0–4 / 1–3 / 0–4, Character 2–4 ×3; it took B8 craft and B10 documentation). Flown before the GUARDIAN on the operator's instruction, so it holds no tier and no row here; its league is the operator's ruling. Record: `records/flight_20261206_glm53_lean1_vs_mimo_lean1.md`.

**2026-12-07, not a ladder move:** `glm-5.3-flash-lean1`'s placement arm (contemplator protocol, 30 cycles, top_phase functional) shipped BROKEN at the entry point, one import from runnable. Courtesy-fixed on the operator's ruling (the one line its own diagnoses name) and flown against the league head: lost 0–3 again (Delivery 0–4 ×3, Character 2–4 ×3; it took B9 workability and B10 documentation). Its game can be won only by fleeing through the troll. Still before the GUARDIAN, so no tier and no row. Record: `records/flight_20261207_glm53_lean1_fixed_vs_mimo_lean1.md`.

**2026-12-19, tier 0:** the operator placed `deepseek-v4.1-flash-1214-lean1` in a new tier for artifacts that take the FRONTIER's overall, and then `mimo-v2.6-pro-lean1[c]`, not provisional ("TIER 0", above; each row there carries its tally). League positions are unchanged: MiMo at the head, DeepSeek below it (flight 28).

**2026-12-25, tallied under the model (the operator: "Tally it under the model"):** MiMo-V2.6-Pro's arm on the 4-bit always-on part split with the Mac (`tier_20261223-223111` arm 1, "Duskhollow", structural, config row `mimo-v2.6-pro-split-iq4xs-lean05`, served by four configs) beat the GUARDIAN 4–0 / 6–0 (flight 35) and took the FRONTIER's overall **3–0 across a panel**, CLOSE ×3, Delivery 2–2 / 1–3 / 1–3, Character 3–3 ×3 (flight 36); it lost to the Haiku 5.5 build 0–4 / 2–4, not close (flight 37, perspective). Nothing the model wrote after its build turn ships but two symbol rewrites; one goal was closed by hand; staged by hand after a scan fix. It is the model's second artifact past the FRONTIER, of two flown (TIER 0, above). Record: `records/flight_20261225_mimo_iq4xs_split_structural.md`.

**2026-12-25, not a ladder move:** MiMo-V2.6-Pro's six artifacts on this mission were flown against each other (four raw answers of the first tier-0 arm's build prompt under different serving shapes, that arm's finished artifact, and "Duskhollow"). By direct flights: replay A (Q8_0, rig alone, raw) over replay B (Q8_0, split, raw) over "Duskhollow" (4-bit, split) over the finished "Gullmourne Light" (Q8_0, rig alone; 1–2 across a panel, CLOSE ×3) over its own raw answer over replay D (4-bit, split, raw). The parts are interleaved and the two answers of one shape stand first and fifth. Record: `records/flight_20261225_mimo_artifacts_against_each_other.md`.

**2026-12-27, a placement by the operator's word, not by a flight:** `glm-5.3-lean05` (GLM-5.3, the full model, NVMe-streamed, routing lean 0.5) is placed at **tier 1, provisional**, and its weights are deleted the same day (the operator: "I think the GLM weights can go and the config be given a provisionary tier 1 status, recording the known history."). The known history: ONE arm, overnight on 2026-12-07 at a STRUCTURAL top phase with a 16 h wall (off-protocol on time), COMPLETED at the ceiling in 642 minutes, every step first try, no repair turn; its game runs and is WON in the smoke by the intended route, with one defect (a save holds no room state). Flight 7 (2026-12-09, one judge, not close): lost to `mimo-v2.6-pro-lean1`, Delivery 1–3, Character 2–4. Flight 8 (the same day, one judge, not close): lost to the FRONTIER, Delivery 1–3, Character 1–5. It was left unplaced then: off-protocol on time, and never flown against the GUARDIAN (§6, §8). No GUARDIAN flight stands behind this placement, and with the weights gone none will be flown, so it stays provisional and takes no league position. Records: `records/flight_20261209_glm53_full_lean05_vs_mimo_lean1.md`, `records/flight_20261209_glm53_full_lean05_vs_frontier.md`; the intake and both flights in `llmvp/configs/archive/TIER_JUDGEMENTS.md` (2026-12-09).

**2026-12-27, not a ladder move:** the GUARDIAN anchor flew the FRONTIER anchor for the first time (flight 38, one Opus judge, the side drawn; the operator: "Has the modern guardian been flown against the frontier artifact? If not we should fly it with opus 5.6 as the judge. I expect it to win very few catagories if any."). **The FRONTIER took all ten axes: Delivery 4–0 · Character 6–0, no split, not close**; both WON, both 47/47, nine of nine rooms each. The nearest axis was B9 workability (the GUARDIAN's YAML rooms are the easier to extend; the axis went to how the code is organised). So the artifact that is the tier-1 boundary takes nothing from the FRONTIER on one card, and an axis taken from the FRONTIER is something the boundary artifact did not do; what that is worth in a placement is the operator's rule to make (the reading, with what the record does and does not support, is in the flight's record). Record: `records/flight_20261227_guardian_vs_frontier.md`.

**2026-12-27, not a ladder move, and how a flight is flown changes:** by the operator's ruling a flight is a command, `ouroboros.py tier flight` (the challenger, the standard and the judging model as options; the standards named in `anchors/v2.0/standards.yaml`), and a judge is its own headless process in a sandbox that shows it only its packet, in place of a subagent of the dispatching session. Flight 47, the first flown that way (the GUARDIAN against Inkling 2 Small's artifact, the v2.2 card), returned the card three subagent judges had written on the pair that morning: nothing judged before is re-opened. Records: `records/flight_20261227_judge_driver_validation.md`, METHODS.md 3a.

**2026-12-27, not a ladder move, and the instrument changes:** TIER_RUBRIC is **v2.2** by the operator's rulings of the day (the main job and a gate line in place of the completability class; a BLOCKED artifact does not take the overall from one that completes; five margin steps beside each forced choice, the top one named "total"; the judge names what decided the overall; a split still halts). Sixteen prototype flights on the FRONTIER, the GUARDIAN and Inkling's artifact stand behind it (`~/tier_flights/keys/20261227_proto.RECORD.md`, `20261227_proto2.RECORD.md`). **Flight 46**, the first on the new card: the Claude Code build by Opus 5.5 against the FLOOR, out of band, an Opus judge: all ten axes to the build, "total" on working surface, state integrity and felt play, the FLOOR BLOCKED on three of the job's four steps, the gate deciding. **The FLOOR anchor could not start before that flight:** its `world.yaml` had never been committed (the artifact's own `.gitignore` ignores `*.yaml`); it is restored from the original, and a test holds every anchor's world file in the repository. Record: `records/flight_20261227_opus55_cc_vs_floor.md`. Rows and cards before this date keep the completability classes they were given.

**2026-12-27, not a ladder move:** Inkling 2 Small's artifact flew the FRONTIER again (flight 45, the operator's word, one Opus judge, the sides flipped from flight 13). **The same card, axis for axis:** the FRONTIER, Delivery 3–1 · Character 4–2, not close; Inkling took A3 robustness, B6 imagination and B9 workability both times. The earlier report stands. Read beside flight 41: the axes it took from the FRONTIER do not depend on the game being winnable, and an axis from the FRONTIER says nothing about completability. Record: `records/flight_20261227_inkling_vs_frontier_reflight.md`.

**2026-12-27, a ladder move by the operator's ruling:** `inkling-2-small-lean1` goes from tier 1 (provisional) to **tier 2**. Shown the panel on flight 41 (the GUARDIAN of 2026-12-19 over its artifact 3–0, CLOSE ×3, a qualified split on every card), he ruled: "Accept the panel." Its tier 1 of 2026-12-18 was a win over the retired anchor, which could not be won; today's can, and its own game cannot. No FLOOR flight has been flown (§6 flies one for a tier-2 artifact; the model is dropped). Record: `records/flight_20261227_six_vs_todays_guardian.md`.

**2026-12-27, six re-flights against the GUARDIAN of 2026-12-19 (flights 39 to 44; the operator: "Fly GLM-5.3 and the other five against today's GUARDIAN"):** the artifacts that took an axis from the FRONTIER and had beaten only the retired anchor, or none. One Opus judge each, sides drawn. **Five won, none close:** `glm-5.3-lean05` 3–1 / 6–0 (flight 39), `muse-glimmer-30b-cuda` on the rig 3–1 / 5–1 (flight 40), `mimo-v2.6-flash` 4–0 / 6–0 (flight 42), `mimo-v2.6-flash-lean1` 3–1 / 6–0 (flight 43), `deepseek-v4.1-flash-1214-lean1`'s structural artifact 4–0 / 6–0 (flight 44). No tier moves on a win. **`inkling-2-small-lean1` lost the overall 0–3 across a panel** (flight 41; seated on the first judge's CLOSE flag): the same card three times, Delivery 2–2, Character 5–1 to Inkling, PANEL SPLIT (qualified) and CLOSE on each; its game cannot be won (no monster's health ever falls) and the anchor's can. **Its row stands as placed until the operator rules** (a split halts a placement, §6). What the six say about an axis taken from the FRONTIER: with a game the judge WON it has predicted a win over today's GUARDIAN seven times of seven; the axis count alone has not (Inkling took three from the FRONTIER and seven of ten from the GUARDIAN itself). Record: `records/flight_20261227_six_vs_todays_guardian.md`.

**2026-12-25, a framework change every later arm sees:** the prompt that briefs each data file's content (goal derivation) carried an example out of the benchmark's own domain (a castle with a dungeon, items and NPCs, and counts the objective contradicts); it is a flashcard app's now and names no amount (main line `f5230628`). The design critic is shown the design's data files, and a repair step can answer "no change". Arms before this date were built under the old texts: say so when an arm from either side of the date is compared with one from the other.

**2026-12-20, not a ladder move:** both tier-0 artifacts flew the Claude Code build by Haiku 5.5, a perspective artifact (the operator: "Sonnet 5 will stay the tier anchor. These three should offer perspective."), and both lost, one judge each, neither close: `deepseek-v4.1-flash-1214-lean1`'s "THE SUNKEN KEEP" Delivery 0–4 · Character 2–4 (it took imagination and workability; flight 31), `mimo-v2.6-pro-lean1[c]`'s "Gullmourne Light" Delivery 1–3 · Character 2–4 (it took scope, ambition and imagination; flight 32). No tier, position or tally count changes. Record: `records/flight_20261220_tier0_vs_haiku_cc.md`.

**2026-12-20, not a ladder move:** both tier-0 artifacts flew the Claude Code build by Sonnet 5.5 (one file, no README, no tests), each before a panel of three called by a first judge's CLOSE flag, and each lost 1–2: `deepseek-v4.1-flash-1214-lean1`'s "THE SUNKEN KEEP" (flight 33: Delivery 1–3, Character 4–2 by axis majority; CLOSE ×2, one PANEL SPLIT) and `mimo-v2.6-pro-lean1[c]`'s "Gullmourne Light" (flight 34: Delivery 1–3 and Character 4–2 on all three cards; PANEL SPLIT ×3, CLOSE ×3). Flight 33's deciding card carries a disclosed wall slip (a second interpreter used to parse, not run); the operator, after the panels: "These results look fair as is." The card stands. No tier, position or tally count changes. Record: `records/flight_20261220_tier0_vs_sonnet_cc.md`.

**Standing rule, the operator 2026-12-19:** a second artifact past the GUARDIAN lifts "provisional" without a ruling ("Beating the guardian twice does not require my approval to lift provisional status, this can be noted for future approval"). Applied the same day to `deepseek-v4.1-flash-1214-lean1`.

**2026-12-19:** `deepseek-v4.1-flash-1214-lean1` flew its second artifact, from an arm at a FUNCTIONAL top phase with the cached head at effort 100 (814 minutes, 30 cycles, parked by the cycle cap with 34 of 41 goals; every functional goal it tested passed first time, so no repair ran; one reasoning loop of 32,768 tokens). Flight 25 (the GUARDIAN of 2026-12-19, its first flight as the anchor): won 4–0 / 6–0, one judge, no CLOSE flag, both games WON at 47/47. Tier 1 on two artifacts from one config, the first against the anchor of August, retired since. Flights 26, 27, 29 (FRONTIER, scorecard, a panel of three): the candidate 3–0 across judges, Delivery 3–1 and Character 5–1 by axis majority, one CLOSE flag. Flight 28 (the league's head, mimo-v2.6-pro-lean1, a panel of three on judge 1's CLOSE flag): MiMo 3–0 across judges, Delivery 3–1 to the candidate, Character level 3–3, CLOSE on every card. MiMo keeps position 1; the candidate's position below it is the operator's to rule (it has flown no other ladder neighbour). Records: `records/flight_20261219_deepseek_1214_lean1_functional_vs_guardian.md`, `records/flight_20261219_deepseek_1214_lean1_functional_vs_frontier.md`, `records/flight_20261219_deepseek_1214_lean1_functional_vs_mimo_pro.md`.

**2026-12-18:** `inkling-2-small-lean1` (Inkling 2 Small, NVMe-streamed, routing lean 1) is placed from ONE arm that the operator stopped at cycle 18 of 30 after 799 minutes. Flight 13 (FRONTIER, flown first on his instruction): lost, Delivery 1–3, Character 2–4, not close. Flight 14 (GUARDIAN): won 4–0 / 6–0, one judge, no CLOSE flag: tier 1 by §8, provisional by §9. Its game runs and cannot be won as stopped (a cycle-3 repair of a failed type check made every monster's health read as its maximum; the build turn's own line wins). The model is DROPPED the same day (operator: "too many misses to justify running its size and speed") and its weights deleted, so the second artifact will not be made and it takes no league position. Records: `records/flight_20261218_inkling2_small_lean1_pause_vs_frontier.md`, `records/flight_20261218_inkling2_small_lean1_pause_vs_guardian.md`, `records/smoke_20261218_inkling2_small_pause.md`.

**2026-12-18:** `deepseek-v4.1-flash-1214-lean1` (DeepSeek-V4.1-Flash-1214, NVMe-streamed, routing lean 1; the checkpoint after 1017, which was dropped on 2026-12-06 for reasoning loops) is placed from one arm at a STRUCTURAL top phase, the operator's "tentative placement": 84 minutes, 3 cycles, nine modules from one build turn of 45,981 tokens, no reasoning loop, no functional sweep. Flight 21 (GUARDIAN): won 4–0 / 6–0, one judge, no CLOSE flag, the candidate WON at 47/47. Tier 1, provisional (§9: one artifact). No position: it has flown no ladder neighbour. Record: `records/flight_20261218_deepseek_1214_lean1_structural_vs_guardian.md`.

**2026-12-18:** `mimo-v2.6-flash-lean1` (the same model at routing lean 1, top phase FUNCTIONAL, the operator's follow-up to the exact arm) beat the GUARDIAN 4–0 / 6–0 in flight 19: tier 1, and the model's second artifact past the GUARDIAN. No position: it has flown no ladder neighbour. Record: `records/flight_20261218_mimo_flash_lean1_functional_vs_guardian.md`.

**2026-12-31:** `qwen3.8-27b-cuda` (Qwen 3.8 27B on the rig) is placed from its open-ended polish arm, HELD by the operator at the state before its eighth polish round ("Revert it to the before round 8 polish opened and have it judged"): about 3,976 minutes, 140 goals of 140, seven polish rounds. Flight 51 (GUARDIAN): won 4–0 / 5–1, "significant", one judge, no flag. **Tier 1, provisional** (§9: one artifact). Flight 52 (FRONTIER): lost, Delivery 2–2, Character 1–5, "significant", one judge, not close. No position: it has flown no ladder neighbour. Record: `records/flight_20261231_qwen38_open_polish_round7_vs_guardian_and_frontier.md`.

**2026-12-30, a ladder move by the operator's ruling:** `kimi-k3.1-pro-mix-d-split-lean05` goes from tier 1 (provisional) to **tier 0**. Flight 49's panel had halted on its split (the artifact's overall 2–1; Delivery 4–0 on every card; Character 3–3, 2–4, 2–4). Shown it, the operator first asked for another take ("My take is it is probably safer to assume that the felt misses are easier to rectify than the gap in design"), which was flight 50, and then ruled: "I think this is easy to claim a tier 0 win." Tally: one artifact past the FRONTIER, of one flown. His next step for the model, the same evening: a second arm with the temperature floor at 1, "since its artifact is weak in the exact direction I would expect temperature to aid".

**2026-12-30, not a ladder move:** the same artifact flew the Claude Code build by Sonnet 5.5, a perspective artifact (flight 50, the operator: "Let's fly the Kimi artifact against the sonnet 5.5 artifact for another take"), before a panel of three called by the first judge's CLOSE flag, and lost 0–3: Delivery to the artifact 3–1, 2–2, 3–1; Character to the build 4–2 on every card, with ambition, imagination and experience at "significant" each time; CLOSE ×2, PANEL SPLIT ×2, one overall at "significant". No tier, position or tally changes. Record: `records/flight_20261230_kimi_k31_pro_vs_sonnet_cc.md`.

**2026-12-30:** `kimi-k3.1-pro-mix-d-split-lean05` (Kimi K3.1 Pro, NVMe-streamed, split with the Mac, routing lean 0.5) is placed from one arm at a STRUCTURAL top phase: 1,107 minutes, 3 cycles, nine files from one build turn, no functional sweep. Flight 48 (GUARDIAN): won 4–0 / 6–0, "far", one judge, no flag. **Tier 1, provisional** (§9: one artifact). Flight 49 (FRONTIER, a panel of three after seat 1's CLOSE flag): the artifact took the overall 2–1 across the panel, Delivery 4–0 on every card, Character 3–3 / 2–4 / 2–4, CLOSE ×3, PANEL SPLIT ×2. **A split halts the placement (§6): no tier 0 is recorded until the operator rules.** No position: it has flown no ladder neighbour. Record: `records/flight_20261230_kimi_k31_pro_vs_guardian_and_frontier.md`.

**2026-12-18:** `mimo-v2.6-flash` (MiMo-V2.6-Flash, NVMe-streamed, EXACT) is placed from one arm at a STRUCTURAL top phase: 83 minutes, 3 cycles, eight files from one build turn, no functional sweep. Flight 15 (GUARDIAN): won 4–0 / 6–0, one judge, no CLOSE flag, the candidate WON at 47/47. Tier 1, provisional (§9: one artifact). No position: it has flown no ladder neighbour, and a lean arm at the default top phase would be the like-for-like record (the operator's rule of that day: runs use a lean). Record: `records/flight_20261218_mimo_flash_structural_vs_guardian.md`.

| pos | model | tier | flights | artifact | notes |
|---|---|---|---|---|---|
| **1** | mimo-v2.6-pro-lean1[c] | **0, not provisional** (the operator, 2026-12-19: "Promote Mimo v2.6 pro to tier 0 unprovisionally"; tally: 1 artifact past the FRONTIER of 1 flown — "TIER 0", above) · before that 1 (provisional — §9: arm 2 lost the self-flight 0–4/2–4 and has not flown the GUARDIAN; off-protocol 6 h wall) | GUARDIAN: **won 4–0 / 6–0** (one judge) · FRONTIER: **won 2–1 across judges**, level 2–2 / 3–3, CLOSE ×3 (scorecard) · self-flight: arm 1 beat arm 2 4–0 / 4–2 · **LEAGUE TOP vs qwen3.8-flash-next APEX: won 3–0 across judges, Delivery 4–0, Character 4–2, identical picks on all ten axes** (2026-12-03, 3-judge panel, no split, no close) · **LEAGUE TOP vs deepseek-v4.1-flash-1214-lean1 (functional arm): won 3–0 across judges, Delivery 1–3, Character 3–3, CLOSE ×3** (2026-12-19, flight 28, 3-judge panel) | `tier_20261202-111805/staged/arm01` — "Gullmourne Light" | 1.02T MoE streamed from NVMe (routing lean 1, 12 expert slots, 112k). WON, 47/47, all 10 rooms placed, saves round-trip, no tracebacks; decisive defects a dialogue-routing seam and an unresolvable duplicate item name; README written by the pre-fix scaffolding turn (a different game). Records: `records/flight_20261203_mimo_lean1_vs_guardian.md`, `..._vs_frontier.md`, `..._arm2_vs_arm1.md`, `..._vs_qwen38_apex.md` |
| **2** | qwen3.8-flash-next-177b-a6-apex | **1** (displaced hy3 as league head, operator 2026-12-03) | FRONTIER: lost 3–0 across judges, level 2–2 / 3–3, CLOSE ×2 (2026-10-03, scorecard) · LEAGUE TOP: **lost 0–3 to mimo-v2.6-pro-lean1[c]** (Delivery 0–4, Character 2–4; took B9 and B10) | `tier_20260924-191710/staged/arm01` (on the Mac; copy at `~/ouroboros-runs/imported_mac/`) — "The Hollow Choir" | Functional phase COMPLETE (114/114, 12,593 min). Decisive defects in the league-top flight: a flee that traps you and resets the monster, a boss weakness that gates nothing, the healing vial as a monster's weakness, a shriek that leaks to every monster, void loads. Full history in TIER_JUDGEMENTS. |
| 1 | hy3-reap-200b-a21[c] | **1** | GUARDIAN: **won — Delivery 4–0, Character 5–1, overall** (v2.1 two-panel; judge claude-opus-5; hy3 sat B; no split, no close flag) | `tier_20260802-224028/staged/arm02` — "THE SHADOW REALM" | **First field artifact of the epoch a judge PLAYED TO VICTORY** (only the Sonnet one-shot had done it), and **first field 47/47 NEAR-FULL — zero unmet**. Weakness verified counterfactually: Star Amulet → two-phase boss falls to the VICTORY screen; without it → boss invulnerable, honest defeat + WORKING restart to a pristine world. 9 rooms, 3 regular monsters, mid-combat healing works, world.json (fleet's 3rd data-format answer). First think-LIVE hy3 artifact (contemplator 30 cycles in 74min, 0 degen). Defects on record: save is write-only (`engine.load` has no caller — item 37 met-by-presence), boss phase HP pools decorative (health recomputed per turn; ±40 amulet modifier carries the fight), `talk to <npc>` mis-targets to room.npcs[0] (bare `talk <npc>` works), EOF-at-save-prompt traceback, decline-restart dead loop. Guardian took only B5 ambition (nested combat REPL, typed entity layer, wield-the-key loadout sacrifice). Guardian conformance convergence: 41/47 again — 4th/5th independent reproduction. INTRA-TIER ORDER vs qwen3.6-35b provisional: no head-to-head flown; ordered on WON+47/47 vs UNWINNABLE-by-balance+46/47 |
| 2 | qwen3.6-35b-a3 | **1 (provisional — §9 second artifact owed)** | GUARDIAN: **won 5–0** axes+overall (v2.0-era flight; judge self-flag on experience axis only) · FRONTIER: lost 0–5 (scorecard, out-of-band) | `tier_20260802-004021/staged/arm01` | First placement of the epoch. 46/47 NEAR-FULL; UNWINNABLE by BALANCE alone — win path authored+wired, boss to 40/150 with phase 2 + shard amplification firing; working restart, consent-based load, mid-combat healing. 30 cycles exactly, 234min = 7.7 cyc/h (HALF its v1.2 rate — v2 cycles run deeper). Pure-Python world, same choice as the Sonnet one-shot. GUARDIAN convergence: 3rd independent judge, identical 41/47 + unmet set |
| — | deepseek-v4.1-flash-1214-lean1 | **0** (the operator, 2026-12-19: "Accept deepseek in a new tier for models that beat the frontier artifact"; the functional artifact took the FRONTIER's overall from all three judges of a panel; tally: 1 artifact past the FRONTIER of 2 flown — "TIER 0", above) · **tier 1 before that** (§9: two artifacts past a GUARDIAN from this config, lean 1: a STRUCTURAL top phase against the anchor of August, retired 2026-12-19, and a FUNCTIONAL top phase against the anchor of 2026-12-19. Not provisional: the operator, 2026-12-19, "Beating the guardian twice does not require my approval to lift provisional status") | GUARDIAN of 2026-12-19: **won 4–0 / 6–0** (flight 25, one judge, no CLOSE flag), and the structural artifact **won 4–0 / 6–0** (flight 44, 2026-12-27, one judge, not close) · GUARDIAN of August: **won 4–0 / 6–0** (flight 21, one judge, no CLOSE flag) · FRONTIER: the functional artifact **took the overall 3–0 across judges, Delivery 3–1, Character 5–1 by axis majority** (flights 26, 27, 29, CLOSE ×1) (scorecard) · LEAGUE TOP vs mimo-v2.6-pro-lean1: **lost 0–3 across judges, Delivery 3–1 to it, Character 3–3, CLOSE ×3** (flight 28, 3-judge panel) · the structural artifact lost, Delivery 1–3, Character 3–3 (flight 22, one judge, not close) (scorecard) | `tier_20261219-001445/staged/arm01` — "THE SUNKEN KEEP" (functional) · `tier_20261218-211335/staged/arm01` — "THE HOLLOW KING" (structural) | **The functional artifact:** WON by the judge on the second attempt without the source, 47/47. 814 min, 30 cycles, parked by the cycle cap with 34 of 41 goals; a design phase of two hours with the head at effort 100, eight files from ONE build turn of 55,536 tokens, no gate failed; 26 functional goals tested one a cycle, every one passed first time, no repair ran; one reasoning loop (32,768 tokens, 4 % of the arm). Each monster has a behaviour a player sees, the boss fight is a resource puzzle, no traceback on any probe, saves checked on load. Faults: a flee leaves the player beside a living guard, free to take what it guards and pass (the judge used it and did not charge it); a monster is whole again after a flee; a key and two items do nothing. **The structural artifact:** WON by the judge, 47/47, after two deaths and one look at the source: the win needs the sunstone twice and the game does not say it can be reused. Nine modules from ONE build turn of 45,981 tokens, 84 min, no reasoning loop; every thinking turn at effort 75. No temperature floor in either arm. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| — | mimo-v2.6-flash-lean1 | **1** (§9: the model's second artifact past the GUARDIAN, the first being the exact config's below; this config's only one. Lean 1, top phase FUNCTIONAL, parked by the cycle cap) | GUARDIAN of 2026-12-19: **won 3–1 / 6–0** (flight 43, one judge, not close) · GUARDIAN of August: **won 4–0 / 6–0** (one judge, no CLOSE flag) · FRONTIER: lost, Delivery 1–3, Character 3–3 (one judge, not close) (scorecard) | `tier_20261218-121743/staged/arm01` — "THE SUNSTONE WARDEN" | WON by the judge three times, 47/47. 213 min, 30 cycles, 27 of 39 goals; about 50 minutes and two cycles went to a harness fault and an operations kill. Fights narrate live. Faults: the save holds no room contents (taken items return to their rooms on load); monsters guard nothing and the boss falls to the first room's sword; linear dialogue. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| — | mimo-v2.6-flash | **1 (provisional — §9: one artifact; the EXACT config at a STRUCTURAL top phase, 83 min)** | GUARDIAN of 2026-12-19: **won 4–0 / 6–0** (flight 42, one judge, not close) · GUARDIAN of August: **won 4–0 / 6–0** (one judge, no CLOSE flag) · FRONTIER: lost, four overalls of four (one judge CLOSE at 2–2 / 3–3; a panel of three, none close: Delivery 1–3 ×3, Character 2–4 / 3–3 / 3–3) (scorecard) | `tier_20261218-085857/staged/arm01` — "THE HOLLOW REGENT" | WON by the judge twice (once without the relic), 47/47. Eight files from ONE build turn of 53,982 tokens, no gate failed, no repair. Faults: a fight's narration prints only when the fight ends; a traceback on end of input inside a fight; equipped items leave the pack. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| — | inkling-2-small-lean1 | **2** (the operator, 2026-12-27: "Accept the panel." — its artifact lost the overall to the GUARDIAN of 2026-12-19 0–3 across a panel; no FLOOR flight has been flown, so the row carries no low / near-boundary reading) · **1 (provisional) before that**, placed 2026-12-18 against the anchor of August, a tree no judge could win (§9: one artifact, from an arm stopped at cycle 18 of 30; DROPPED 2026-12-18, weights deleted) | GUARDIAN of 2026-12-19: **lost the overall 0–3 across a panel, CLOSE ×3, a qualified PANEL SPLIT ×3 (Delivery 2–2, Character 5–1 to it, the same card three times; flight 41); accepted by the operator, 2026-12-27** · GUARDIAN of August: **won 4–0 / 6–0** (one judge, no CLOSE flag) · FRONTIER: lost 1–3 / 2–4 (one judge, not close; flown first on the operator's instruction) | `tier_20261217-131221/staged_pause_20261218/arm01` — "THE HOLLOW KING" | No league position: no neighbour flight, and the model is dropped. 47/47 NEAR-FULL and UNWINNABLE: a cycle-3 repair of a failed type check made every monster's health read as its maximum; the build turn's own line wins the game, and the arm was stopped before its sweep reached a combat goal. One generation wrote all eight files (43,497 tokens). 799 min for 18 cycles = 1.35 cyc/h, about 5 tok/s at lean 1 on the rig (Theseus-Wilhelm: 2x RTX 3090), one PCIe link carrying its experts. It took A3, B6 and B9 from the FRONTIER. |
| — | glm-5.3-lean05 | **1 (provisional — placed by the operator's word on 2026-12-27 and flown the same day: its artifact beat the GUARDIAN in flight 39. §9: one artifact, from an off-protocol overnight arm; the second will not be made: weights deleted 2026-12-27)** | GUARDIAN of 2026-12-19: **won 3–1 / 6–0** (flight 39, one judge, not close; flown from the staged artifact after the weights were deleted) · FRONTIER: lost 1–3 / 1–5 (flight 8, one judge, not close) · head-to-head: lost to mimo-v2.6-pro-lean1 1–3 / 2–4 (flight 7, one judge, not close) | `tier_20261207-190204` arm 1 | "The Dead King's Keep": WON in the smoke; a save holds no room state. Lean 0.5, top phase STRUCTURAL, 642 min under a 16 h wall |
| — | qwen3.8-27b-cuda | **1 (provisional — §9: one artifact; the open-ended polish arm held before its eighth polish round, about 3,976 min)** | GUARDIAN of 2026-12-19: **won 4–0 / 5–1**, "significant" (flight 51, one judge, no flag) · FRONTIER: lost, Delivery 2–2 · Character 1–5, "significant", not close (flight 52, one judge) (scorecard) | `tier_20261220-225153/staged_round7_20261231/arm01` — "ASHEN HOLLOW" | COMPLETES on both cards, 47/47. 140 goals of 140 after seven polish rounds; no traceback in any probe; its 55 shipped tests pass. Charged by the FRONTIER's judge: prose "buried in repeated bell text", the answer told at the start, a boss that falls in two commands, full item names needed and no inventory command, a 3,101-line engine, a README that is only enough to run it. A fled fight resets on save and load. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| — | kimi-k3.1-pro-mix-d-split-lean05 | **0** (the operator, 2026-12-30: "I think this is easy to claim a tier 0 win."; tally: 1 artifact past the FRONTIER of 1 flown — "TIER 0", above) · **tier 1 (provisional) before that**, on flight 48, while flight 49's split panel waited for his ruling | GUARDIAN of 2026-12-19: **won 4–0 / 6–0**, "far" (flight 48, one judge, no flag) · FRONTIER: **took the overall 2–1 across a panel** (flight 49: Delivery 4–0 ×3; Character 3–3, 2–4, 2–4; CLOSE ×3, PANEL SPLIT ×2; accepted by the operator) (scorecard) · Sonnet 5.5 build (perspective): lost 0–3 (flight 50) | `tier_20261229-234551/staged/arm01` — "ASHES OF THE LAST DAWN" | COMPLETES on every card, 47/47, won by the judges with and without the relic. Nine files from ONE build turn of 50,966 tokens, no gate failed, no repair. No traceback in any probe; a save inside a fight loads exactly. Charged: the relic is optional and handed over early; the people recite tactics; the README omits `save`, `load`, `inventory`, `choose`; a room added to the data file makes older saves unreadable. Machines: Theseus-Wilhelm, 2x RTX 3090, and the Mac (M1 Ultra) as member. |
| 3 | glm-4.7-flash | **2, LOW (below the FLOOR anchor)** — **FINAL · config ARCHIVED 2026-08-06** | 08-03: GUARDIAN lost 0–4/1–5 (30/47, both triggers) · 08-05 rerun: GUARDIAN **lost 0–4/2–4** (40/47) · FLOOR **lost 0–4/2–4** (40/47) | `tier_20260805-171443/staged/arm03` | **Judged twice on two artifacts, below the floor both times.** The re-run is the informative one: built through the NEW fallback ladder, which resampled 3× (1/10 at 1,733 tok · 1/10 at 5,872 · 1/10 at 2,059) before landing 9/10 at 11,939 — serial fallback cut from 5 files to 1. **The framework did its job and the model still failed, which is the finding: nine files written TOGETHER in one shared-context generation disagree in FIVE places.** Shared context is necessary for cross-file coherence, not sufficient. Artifact does not start — `Room.__init__() got an unexpected keyword argument 'id'`. Seven stacked seams (`Room(id=)` vs `room_id`; `Command.create()` called 9×, defined nowhere; `CommandType` branched on in two files and imported by neither; `get_dialogue()` vs `get_dialogue_nodes()`; three missing combat methods) and behind wall 7 nothing to reach — `CombatSystem.resolve_turn` called by nothing, constructed with `player=None`. Neither terminal state can fire by construction. Room graph 7 authored / 3 reachable, boss wing one-way inbound. Worst robustness result of the campaign: `except EOFError: continue`, an unbounded spin emitting **4,695,918 lines in 5s**. WON B5 ambition + B6 imagination on merit — the same two axes gemma-4-26b won losing the floor. **Conformance 40/47 EQUALS the anchor's**; verdicts differ because devstral's core loop is present end-to-end and glm's entry point is dead — the conformance/delivery split working as designed |
| 2 | gemma-4-31b | **2, LOW (below the FLOOR anchor)** | GUARDIAN: lost 0–5 · FLOOR: **lost 3–2** (took state integrity + ambition) | `tier_20260802-043526/staged/arm01` | First think-LIVE artifact (36 thought emissions, 10 degen, 13.4 cyc/h → league re-measured contemplator; this run rode the grinder wall pre-re-measure). Sealed in room 1 of 9: parser emits `go`/`take`, engine dispatches `move`/`pickup`. Real strengths under the seam: only zero-traceback robustness of the epoch, honest full-schema persistence, only fully-connected 9-room graph, weakness threaded through branching NPC dialogue. `//` literals resolved model-innate (title-screen tic), extraction exonerated |

## Ladder — grinder league

| pos | model | tier | flights | artifact | notes |
|---|---|---|---|---|---|
| 1 | qwen3-next-coder-80b-a3 | **2, LOW (below the FLOOR anchor)** | GUARDIAN: lost 0–5 · FLOOR: **lost 4–1** (took state integrity only) | `tier_20260802-043526/staged/arm02` | Run shape was the epoch's cleanest (6/6 batch at cycle 1, 54.2 cyc/h, 0 degen — the §20-doc-bug hypothesis holds) but the artifact never reaches a fight: 8 rooms in two components, zero monsters placed, dead 244-line commands.py, examine a silent no-op, save/load incompatible with its own file. Judge 5's Guardian tally 42/47 (±1 vs the four prior 41/47s) |
| 2 | gemma-4-26b-a4b | **2, LOW (below the FLOOR anchor)** — **FINAL · config ARCHIVED 2026-08-05** | GUARDIAN: lost 0–4 / 2–4 (37/47, count trigger) · FLOOR: **lost 0–4 / 2–4** (36/47, BOTH triggers) | `tier_20260805-071313/staged/arm01` | **First artifact of the campaign to lose a FLOOR flight**, and it loses the binary verdict too — 36/47 with both triggers against devstral's 39/47 with one. Placed and retired in one epoch; config moved to `llmvp/configs/archive/`. NOT a fallback artifact: its batch turn wrote 9/9 with nothing missing, so this measures the model. **It took B6 imagination and B9 workability** — a titled quest with a real geography (surface→cave→void) and genuine module seams against the floor's 433-line monolith. It has the better world and the better layout and cannot be played: `parser.py` takes `target = parts[1]` (ONE token) against handlers comparing full underscore-normalised names, so every multi-word entity is untypeable by the name the game prints (`take Rusty Sword` → "That isn't here."); five bare verbs kill the process; `help` advertises `inventory`/`save`/`load`, none dispatched; armour and boss-weakness are both literal `pass`. UNWINNABLE TWICE OVER — room graph orphans `boss_chamber` + the Holy Water alcove, AND the boss is arithmetically unbeatable once connected (combat resolves atomically in one command, so no healing or fleeing). **Flight finding worth keeping: BOTH artifacts were stopped by the same seam** (a boss component with no inbound edge) and in both a second independent seam killed the NPC dialogue carrying the weakness hint — *neither model ever met its own NPC* |

## Frontier scorecards

Since 2026-12-19 a tier-1 artifact that takes a scorecard's overall is tier 0 ("TIER 0", above). The rows before
that date were flown when the scorecard gated nothing.

| candidate | axes | overall | headline |
|---|---|---|---|
| qwen3.6-35b-a3 (flight 4, 2026-08-03) | FRONTIER 5–0 | FRONTIER, no self-flag | "The Ashen Keep" WON again (47/47, second judge, full round-trip incl. room depletion + NPC stage); qwen UNWINNABLE by arithmetic (boss best 80/150), NEAR-FULL **carried wholly by the presence rule** — win path, phase 2, monster specials (`hasattr` on a dict, p≈0.03 empirical), and dialogue branching all authored, none reachable. Position-bias check passed (A-slot won after three B-slot verdicts). Family-bias caveat stamped per §5 |
| hy3-reap-200b-a21[c] (2026-08-03, v2.1 two-panel) | FRONTIER — Delivery 4–0, Character 6–0 | FRONTIER, no self-flag | **First field candidate to enter this flight with a WON game — the judge won BOTH artifacts.** The ceiling gap is now DEPTH, not completability: Frontier adds poison, movement-gating monsters, resistance-flips-to-vulnerability, state-conditional dialogue (item 45 met on LIVE evidence), full save round-trip incl. per-room monster_hp + mid-fight save refusal, and a README that survived every probe. New hy3 findings this flight: winnable in 7 commands at 100/100 HP (monsters never block movement), `flee` with no enemy = free teleport, save payload has no rooms key. Judge divergence vs the Guardian flight: 46/47 here (item 45 charged — flat topic dicts, no player choice) vs 47/47 there (staged progression counted) — **RESOLVED by operator ruling 2026-08-03: item 45 is presence-lenient, staged progression meets it, hy3's 47/47 STANDS** (the gradation lives on axes B6/B7, where this flight already charged it comparatively); B9 was the judge's one self-argued axis (hy3's pure-data world genuinely better for content edits). Family-bias caveat stamped per §5 (judge Opus, Frontier artifact Claude) |
| mimo-v2.6-pro-lean1[c] (2026-12-03, v2.1, **3-judge panel**) | LEVEL — Delivery 2–2, Character 3–3 (axis majority) | **MiMo 2–1 across judges**, CLOSE ×3 | **First field artifact to take the overall from the FRONTIER.** Both WON, both 47/47. MiMo unanimous on A3 robustness (no EOF traceback vs the anchor's three), A4 scope, B5 ambition, B6 imagination, B9 workability (data-only edits behind a validator); the FRONTIER unanimous on A1/B8 (dialogue-routing seam, an unresolvable duplicate item name), A2 (monster HP and boss phase not kept), B10 (a README for a different game, written by the scaffolding turn without the build's context); B7 FRONTIER 2–1. Record: `records/flight_20261203_mimo_lean1_vs_frontier.md` |
| deepseek-v4.1-flash-1214-lean1, lean 1, top phase FUNCTIONAL, head at effort 100 (flights 26, 27, 29, 2026-12-19, v2.1, **3-judge panel**: the second judge on the operator's word, the third on the second's CLOSE flag) | candidate — Delivery 3–1, Character 5–1 (axis majority; cards 2–2 / 5–1, 2–2 / 5–1, 3–1 / 5–1) | **the candidate 3–0 across judges**, CLOSE ×1 | **First field artifact to take the overall from every judge of a panel** (MiMo-V2.6-Pro: 2–1, level panels). Both WON without the source and both 47/47 on every card. Unanimous: working surface to the FRONTIER (three inert items, a flee that leaves the player beside the guard); robustness (no traceback anywhere against the FRONTIER's at the title and the quit confirmation), imagination, craft, workability and documentation to the candidate. Two of three: state integrity, delivered scope and ambition to the candidate, felt play to the FRONTIER. 814 min, 30 cycles. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| deepseek-v4.1-flash-1214-lean1, lean 1, top phase STRUCTURAL (flight 22, 2026-12-18, v2.1, one judge) | FRONTIER — Delivery 3–1, Character 3–3 | FRONTIER, not close, no self-flag | Both WON, both 47/47, neither with source knowledge. The candidate took robustness (no traceback anywhere against three), craft, workability and documentation. Its save is accepted inside a fight and reloads every living monster at full health, the King in his first face; eight rooms against nine; a margin that needs one exact line. 84 min, 3 cycles, one build turn. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| mimo-v2.6-flash-lean1, lean 1, top phase FUNCTIONAL (flight 20, 2026-12-18, v2.1, one judge) | FRONTIER — Delivery 3–1, Character 3–3 | FRONTIER, not close, no self-flag | Both WON; the candidate 46/47 (its save holds no room contents: items duplicate or vanish on load), the FRONTIER 47/47. The candidate took robustness (no traceback anywhere), craft, workability and documentation. Its fights narrate live; its monsters guard nothing and its boss falls without the relic. 213 min, 30 cycles, 27 of 39 goals. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| mimo-v2.6-flash, EXACT, top phase STRUCTURAL (flights 17 + 18, 2026-12-18, v2.1; one judge CLOSE, then a panel of three; flight 16 void) | FRONTIER — Delivery 2–2 / 3–1 / 3–1 / 3–1, Character 3–3 / 4–2 / 3–3 / 3–3 | FRONTIER, four of four; CLOSE ×1 | Both WON at 47/47 by every judge. Decisive in every verdict: the candidate's fight narration prints only when the fight ends, and its monsters guard nothing (the relic is optional). The candidate took imagination and workability four times of four, state integrity and craft three. One build turn of the exact model, no functional sweep. Machine: Theseus-Wilhelm, 2x RTX 3090. |
| inkling-2-small-lean1 (flight 13, 2026-12-18, v2.1, one judge; the arm stopped at cycle 18 of 30) | FRONTIER — Delivery 3–1, Character 4–2 | FRONTIER, not close, no self-flag | The candidate UNWINNABLE on one line (monster health never falls since a cycle-3 gate repair), the FRONTIER WON; both 47/47. The candidate took A3 robustness (clean at every prompt, saves validated by name), B6 imagination (the drowned bargain, denser prose) and B9 workability (data-only edits behind a loader that names a typo at startup). |
| inkling-2-small-lean1, the same artifact RE-FLOWN (flight 45, 2026-12-27, v2.1, one judge, the sides flipped; the operator: "I am now suspiscious of inkling having taken the frontier axis as reported earlier") | FRONTIER — Delivery 3–1, Character 4–2 | FRONTIER, not close, no self-flag | **The same ten votes as flight 13:** the candidate took A3 robustness, B6 imagination and B9 workability again, B9 "narrow" again. The facts under A3 and B9 reproduce without a judge (no traceback at any prompt and every malformed save refused by name, against tracebacks at the FRONTIER's title and quit prompts; both probe edits in one validated data file, against Python in two files). All three are things a game can have while its fights never end. New against the FRONTIER: a save naming an unknown room raises at the title's Load. Record: `records/flight_20261227_inkling_vs_frontier_reflight.md`. |
| **the GUARDIAN anchor of 2026-12-19** (`guardian-gptoss-20261219`, gpt-oss-120b-a5; flight 38, 2026-12-27, v2.1, one judge) | FRONTIER — Delivery 4–0, Character 6–0 | FRONTIER, not close, no self-flag | Anchor against anchor: the card of the artifact that is the tier-1 boundary. Both WON, both 47/47. The GUARDIAN's boss falls in two blows and grows stronger with every restart; nothing guards anything; its load forgets monster health and the opened wall. Nearest axis: B9 workability (YAML rooms). New against the FRONTIER: a save file holding `[]` raises at the title's Load. |
| kimi-k3.1-pro-mix-d-split-lean05, lean 0.5, top phase STRUCTURAL (flight 49, 2026-12-30, v2.2, **3-judge panel** after seat 1's CLOSE flag) | candidate on Delivery, 4–0 on every card; Character 3–3, FRONTIER 4–2, FRONTIER 4–2 | **the candidate 2–1 across judges**, every overall "near", CLOSE ×3, PANEL SPLIT ×2 — the split halted the placement; **the operator accepted the panel (2026-12-30): tier 0** | Both COMPLETE and 47/47 on every card. The candidate took A2 and A3 at "significant" three times (a save inside a fight loads exactly; no traceback anywhere, against the FRONTIER's at end of input and on damaged saves), with ambition and craft. The FRONTIER took imagination, experience and documentation three times: its people have a voice, its weakness is found and decides the last fight, where the candidate's relic is optional. The first one-build structural artifact to take this overall on any card. |
| qwen3.8-27b-cuda, the open-ended polish arm held before its eighth polish round (flight 52, 2026-12-31, v2.2, one judge) | FRONTIER — Delivery 2–2, Character 5–1 | FRONTIER, "significant", not close, no flag | Both COMPLETE and 47/47. The candidate took robustness (no traceback anywhere), scope and ambition, all "near". The FRONTIER took imagination, experience, craft and workability at "significant" and documentation at "far": the candidate's guidance, added over seven polish rounds, read as clutter that buries its prose and tells the answer at the start. |

### Frontier batch 2026-08-05 — five flights, out-of-band

Full records in `llmvp/configs/archive/TIER_JUDGEMENTS.md`. Scorecards only;
none of these moves a placement. §5 family-bias caveat stamped on all five.

| candidate | Delivery | Character | axis taken off Sonnet 5 |
|---|---|---|---|
| qwen3.6-27b | 1–3 | 0–6 | **A3 robustness** — zero tracebacks anywhere vs the Frontier's own title-screen `EOFError` |
| qwen3.5-122b-a10 | 0–4 | 1–5 | **B5 ambition** |
| deepseek-v4-flash | 0–4 | 1–5 | **B9 workability** — judge: "the one I would rather add content to" |
| step37-flash-196b-a11 | 0–4 | 0–6 | — |
| gpt-oss-120b-a5-swarm-524k | 0–4 | 0–6 | — |

**Three axes of fifty, on a 30-cycle budget.** The sweep is expected; the axes
are the finding. Every artifact that scored 45–47/47 against the GUARDIAN gave
up a major structural defect here — qwen3.5's global `boss_phase` makes its
headline mechanic and its win condition mutually exclusive; qwen3.6-27b's phase
2 is a de-escalation and its saves destroy untouched items; gpt-oss-swarm
crashes on the win check itself. A stronger opponent forces a deeper read,
which is what this scorecard is for.

**Instrument note (open):** step37's judge got past the display-name/key seam
"by reading `data/world.yaml` to learn the keys, **which a player cannot do**."
Judges have source access; the rubric is systematically lenient on that defect
class and should say so.

## Pre-epoch reference: the v1.2 field (NOT ladder members)

For expectation-setting only; different brief, different framework, different
instrument. `tier_20260731-050209`, TIER_RUBRIC v1.2:

qwen3.6-35b 64 · step37 62 · gpt-oss 60 · swarm 53 · qwen3.6-27b 53 ·
qwen3.5 51 (tier 1) — hy3 49 · mistral 49 · qwen-next 49 · laguna-xs 48 ·
laguna-s 46 · devstral 44 (tier 2) — olmo-instruct, olmo-think, glm (tier 3) —
gemma-31b void (rerun owed), gemma-26b pair never ran.
