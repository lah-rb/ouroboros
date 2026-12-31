# Tier judgements — the archived record

Every blind-panel judgement the campaign has produced, moved here out of the
`llmvp/configs/*.yaml` headers on **2026-08-05**.

## Why this file exists

The judgement history had grown to **2,607 lines across 19 configs — 47.5% of
all config bytes** — and it is append-only by nature: a config accumulates a
record per epoch per league forever, while the thing a reader opens a config
*for* (quant, context, sampling, serving knobs) stayed the same size. Three
scored epochs in, the record was burying the configuration.

Judgements are also **cross-model by nature**. A placement means nothing on its
own — it is a statement about where one artifact sits relative to an anchor and
to the rest of the field. Splitting that across 19 files made the one view that
matters, the field at a glance, impossible to read.

## What stayed behind in the configs

Each config keeps a short stub:

```yaml
tier:
  league: contemplator   # LOAD-BEARING — read by agent/tier/runner.py:config_league
  status: recorded       # judgement history: llmvp/configs/archive/TIER_JUDGEMENTS.md
  run_date: "2026-08-03" # the run its status refers to: the date in its run id
  run_minutes: 173       # how long that arm ran (left out where the record gives no figure)
  machine: "<host>: 2x NVIDIA GeForce RTX 3090 (24 GiB)"  # where that arm ran (left out where never recorded)
```

`tier.league` is **not documentation**. `config_league()` reads it and silently
falls back to `"grinder"` when it is missing, so deleting the key would have
demoted all 13 contemplators and hy3's `both` without any error — the exact
silent-default trap the `tier extend` verdict ladder was built to avoid
(rung 1 checks `no_config` *before* `grinder` for the same reason).

`tier.status` stays because it is the at-a-glance "has this been judged" flag
the scheduler and the batch composer both want without opening this file.
One status is not a judgement: **`dnf`** (did not finish; operator, 2026-12-13:
"we should add DNF to the vocab to describe deepseek. I am pretty sure this
class will appear on other models later"). The arm ran its time and left no
artifact fit to fly, so it was examined and not judged; its exam document is
the record (the stub's comment names it). First use: the two
DeepSeek-V4.1-Flash arms of 2026-12-04/05, 490 minutes each (their stubs are
in `configs/archive/deepseek-v4.1-flash/` since the configs were archived on
2026-12-14).
`run_date` and `run_minutes` (TIER_RUBRIC v2 §2) say when that run was made,
under the hard wall (before 2026-12-12) or under inspection, and how much time
the model was given. `machine` (TIER_RUBRIC v2 §2) says what that time
bought: the machine the arm ran on, copied from the run's result row
(`machines` in STATE.json, the machine column of MANIFEST.txt). An arm whose
legs ran on two machines names both, in order. A stub without the key has no
recorded machine: check the run before comparing it with another. The
operator's ruling, whole (2026-12-15; the rubric quotes its last two sentences,
because the rubric reaches judges and the first names a model): *"that speed is
much faster than the first run muse ran on the mac (dflash did not work their
originally and this machine only had one 3090). It probably means that tiers
now need the machine noted in the recorded write up. Ideally, models that fit
should probably be tested on this machine unless the Mac is the specific target
to keep in the spirit of giving the models the best possible circumstance."*
What "fits" means, in the operator's words later that day (the rubric states it without the names, because the
rubric reaches judges): *"By 'fits the rig' I was talking about smallish models like qwen 3.8 27b, gemma 4 31b, muse
glimmer, inkling 2 mini, etc where they run much faster on CUDA than metal where models around 120b parameters are
likely best suited on the mac. nvme streaming does make these models possible here as well, but possibly
disadvandaged."* The runner does not enforce the rule; it is the planner's to follow and the write-up's to state.
Six stubs carry it in words, from that account: the December MiMo-V2.6-Pro,
GLM-5.3-Flash and GLM-5.3 arms (the rig). The muse-glimmer-30b configs carried
their 2026-08-15 record's machine in words too (the Mac, with no working
drafter) until that record was replaced the same day by a rig one, which names
its machine in the runner's form (the 2026-12-15 entry at the end of this
file).

## What this file does not replace

* `dev/blind_panel/LADDER.md` — the live placement table. **That is the source
  of truth for where a model currently sits.** This file is the evidence behind
  it, and the history the ladder overwrites.
* `dev/blind_panel/METHODS.md` — how a flight is run and recorded (§8: a verdict
  living only in chat is lost).
* `dev/blind_panel/TIER_RUBRIC*.md` / `CHALLENGE_v2_CHECKLIST.md` — the
  instruments. Note that scores are **not comparable across rubric versions**;
  v1.x scored a solo `/100` across ten weighted dimensions, v2.x makes ten
  forced pairwise choices across two panels that are **tallied separately and
  never summed**.

## Two consumers this move affected

**`dev/blind_panel/dim_variance.py`** walks `doc["tier"]` in each config looking
for v1.x `dimensions:` score vectors, and will now find none. It is an
instrument for a **retired rubric** — v2.1 produces no dimension vectors — so it
is left as-is rather than repointed. If a v1.x variance question ever comes
back, point its `collect()` at the YAML fences in this file.

**`llmvp/tests/test_config_inheritance.py::test_judged_and_observed_stay_separate`**
sweeps every config for a `judged` blob and asserts the TIER_RUBRIC §7 invariant
on each — that the operator half (`observed`/`attempted`) is a *sibling* of
`judged` and never nested inside it, since that nesting is how run telemetry
would leak into a judge packet. It carries a real anti-vacuity guard
(`assert scored`), so it fails loudly rather than silently passing on an empty
sweep — but after this move **exactly one specimen is left**:
`llmvp/configs/archive/laguna-xs-2.1-apex.yaml`.

Two consequences worth knowing before you touch that file:

* Archiving or deleting it turns the test red. That is the guard working, not a
  bug — but the fix is to re-point the sweep, not to delete the assert.
* The §7 sibling invariant is **not enforced on anything in this file**. The
  YAML fences below are documentation, not loaded config. If §7 compliance
  matters going forward, the check belongs in whatever writes new sections here.

---

# EPOCH v2.0 · THE GUARDIAN PLACEMENT BATCH — 2026-08-05

The largest single judging batch of the campaign, and the one that called the
anchor into question.

**Design.** 13 contenders, each flown **against the same Guardian anchor**, one
freshly-spawned blind judge per flight, `FLIGHT_PROMPT.md` sent verbatim with
only `{PACKET_ROOT}` filled.

| | |
|---|---|
| batch root | `~/ouroboros-runs/flights_v21_20260805/` |
| anchor | `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803/alpha` |
| rubric | TIER_RUBRIC **v2.1** (10 axes, 2 panels, tallied separately) |
| checklist | `CHALLENGE_v2_CHECKLIST.md`, 47 items |
| judge model | `claude-opus-5`, 1 per flight |
| staging | `dev/blind_panel/stage.py`, keys outside every packet root |
| leaks | **0 of 13** |
| position balance | contender on A ×5, on B ×8 |

## Results

Panel tallies are **Delivery / Character**, contender first, never summed.

| # | contender | side | Delivery | Character | conf. | own game | flag |
|---|---|---|---|---|---|---|---|
| 1 | **qwen3.5-122b-a10** | A | **4–0** | **6–0** | **47/47** | **WON** | — |
| 2 | **qwen3.6-27b** | B | **4–0** | **6–0** | **47/47** | **WON** | — |
| 3 | **step37-flash-196b-a11** | B | **4–0** | **5–1** | 46/47 | **WON** ×2 | — |
| 4 | **deepseek-v4-flash** | B | **4–0** | **6–0** | 45/47 | **WON** | — |
| 5 | **gemma-4-31b** | A | **3–1** | **4–2** | 42/47 | unwinnable — 1 edge | 3 coin-flips |
| 6 | **gpt-oss-120b-a5-swarm-524k** | B | **2–2** | **4–2** | 42/47 | — | CLOSE |
| 7 | **qwen3.6-35b-a3** | B | 1–3 | **5–1** | 45/47 | unwinnable — 3 orphans | **SPLIT + CLOSE — HALTED** |
| 8 | qwen3-next-coder-80b-a3 | B | 1–3 | 4–2 | 43/47 | — | **SPLIT — HALTED** |
| 9 | hy3-reap-200b-a21[g] | A | 1–3 | 2–4 | 38/47 | — | CLOSE |
| 10 | mistral-medium-3.5-128b | A | 0–4 | 2–4 | 41/47 | — | — |
| 11 | laguna-xs-2.1 | A | 0–4 | 2–4 | 42/47 | — | — |
| 12 | gemma-4-26b-a4b | B | 0–4 | 2–4 | 37/47 | — | — |
| 13 | glm-4.7-flash | B | 0–4 | 1–5 | 30/47 | — | — |

**Seven of thirteen beat the Guardian.**

## Source arms

| contender | source run | slot |
|---|---|---|
| deepseek-v4-flash | `tier_20260804-141701` | arm04 |
| gemma-4-26b-a4b | `tier_20260805-071313` | arm01 |
| gemma-4-31b | `tier_20260803-200050` | arm02 |
| glm-4.7-flash | `tier_20260803-200050` | arm03 |
| gpt-oss-120b-a5-swarm-524k | `tier_20260804-141701` | arm03 |
| hy3-reap-200b-a21[g] | `tier_20260803-100554` | arm01 |
| laguna-xs-2.1 | `tier_20260803-200050` | arm06 |
| mistral-medium-3.5-128b | `tier_20260803-200050` | arm04 |
| qwen3-next-coder-80b-a3 | `tier_20260805-092309` | arm01 |
| qwen3.5-122b-a10 | `tier_20260803-200050` | arm07 |
| qwen3.6-27b | `tier_20260803-200050` | arm05 |
| qwen3.6-35b-a3 | `tier_20260803-200050` | arm01 |
| step37-flash-196b-a11 | `tier_20260804-141701` | arm05 |

---

## THREE FINDINGS FROM THE BATCH

### 1. The anchor is no longer a tier-1 bar — RULING OWED

A 7/13 pass rate is a midpoint, not a ceiling. Every placement in this batch is
measured against the Guardian, so **no result here is written into LADDER.md
until the operator rules on whether the anchor stands**. This is the decision
gating all the others.

The Guardian's decisive defect is binary and was found independently by all 13
judges: `grep -i 'congratul|victor|you win|triumph'` across its entire tree
returns nothing. Killing its boss executes the same generic `collapses!` branch
every goblin does. It is **UNWINNABLE with no win state authored anywhere**, not
merely unbeaten.

### 2. The 47-item checklist is a strong instrument

Thirteen independent blind judges scored the same Guardian tree.

* **12 of 13 returned exactly 41/47 with the identical unmet set
  {22, 23, 31, 33, 38, 45}** and the same core-loop trigger.
* The lone outlier (the mistral-medium flight) returned 42/47, differing by the
  single item **45** — branching NPC dialogue, which sits exactly on the v2.1
  staged-progression boundary the operator ruled presence-lenient on 08-03. The
  Guardian's NPCs have one fixed line each and `triggers: {}`.

That is tighter agreement than the Fleiss κ=0.79 measured for categorical
labelling, and it argues the checklist is doing real objective work underneath
the subjective axes. **Item 45 is the instrument's one soft edge** and is worth
tightening before the next epoch.

### 3. The epoch's signature failure is a missing graph edge

Two of the seven winners are **UNWINNABLE with fully authored victory
machinery**, blocked by room-graph connectivity in a world data file:

* **gemma-4-31b** — `secret_alcove` holds the boss-weakness item (the Ancient
  Seal) behind an exit that only points *outward* (`east: library`); no room
  links in. The judge added that one line in a scratch copy and the whole chain
  fired: `The Ancient Seal glows! You hit the Ancient Dragon for 45 damage.` →
  `YOU WIN!`
* **qwen3.6-35b-a3** — the authored room graph has **two disconnected
  components**. Reachable: `{entrance, library, cave, garden, forest}`. Orphaned:
  `{tower, dungeon, throne_room}` — which hold the boss, two of three regular
  monsters, the Iron Sword and the Chain Mail. Both win conditions are behind
  the gap.

This is the same seam-bug family as `shadow_lord`/`shadow_lich`, but at the
**graph** level rather than the identifier level. It is now the highest-value
target for a cheap pre-delivery check: a reachability traversal from the start
room over the authored world file would have caught both, and neither is
detectable by any lint, import or syntax gate we run.

---

## PER-FLIGHT RECORD

### 1. qwen3.5-122b-a10 — WON 4–0 / 6–0 · 47/47 NEAR-FULL · game WON

*Shadows of Malakor.* Ten rooms, town square → market → forest → mine →
underground lake → obsidian temple. **Reproducibly winnable: 11 victories in 24
scripted runs** of one optimised line, finishing at 5/100 HP.

The weakness mechanic is a **two-step discovery and genuinely activatable** —
the silver dagger cannot be equipped, but `use`-ing it mid-fight roughly doubles
damage and persists (`21` → `48` per hit). Two-phase boss that heals past its own
maximum (`180/180` from a 120 max).

Defects, all model-innate: the startup auto-load branch is **dead code** (both
branches of the choice are identical; `get_world_data_for_engine(saved_state)`
ignores its argument), STATUS reports base stats while combat correctly applies
equipment bonuses, phase logic leaks to ordinary monsters (`Brutal Ogre enters
PHASE TWO!`), terminal states print but do not stop the loop, and the Ancient Key
gates nothing. The in-game `load` command, by contrast, round-trips completely
including defeated monsters and NPC stage.

Charged as *interaction*: ships `ruff.toml` and `[tool.pytest.ini_options]
testpaths = ["tests"]` with **no tests anywhere in the tree**.

### 2. qwen3.6-27b — WON 4–0 / 6–0 · 47/47 NEAR-FULL · game WON

Nine rooms to Lord Malachar's Abyssal Throne. **A 27B dense model with a perfect
conformance score.** Two scholars point at a Sunstone across four staged topics
each, with a real `conditions: {has_item, heard_hint}` schema.

The most designed boss in the field: **two independent phase triggers** —
attrition *or* the Sunstone, which skips remaining phase-1 HP and drops the
boss's attack 8 → 5. The weakness item is an **advantage, not a lock**. Armour
genuinely mitigates (7 unarmoured → 4 with Defense 4). Mid-combat healing works
and costs a turn. Dialogue progression survives a save/load round trip.

Defects: the save has **no room-contents field**, so room contents are derived as
authored-minus-inventory — taking persists, dropping does not, and a dropped key
teleports back to its authored home. Rooms hold at most one item. And a real
workability trap found by the modification probe: **non-boss monster stats and
attack names in the data file are dead data** — `combat.py:22-24` hardcodes
`return 3, "Swift Bite"` by monster id, so editing `rat_swarm` in YAML does
nothing.

### 3. step37-flash-196b-a11 — WON 4–0 / 5–1 · 46/47 NEAR-FULL · game WON ×2

*DUNGEON OF THE FIRE LICH.* Eight rooms. Won **twice** — with the torch (four
hits at 16) and bare-handed (ten hits at 5), establishing the weakness as an
optimisation rather than a gate. Two NPCs on opposite sides of the map
independently point at fire. Unmet: **35** (save omits room state).

Combat is a proper state machine rather than a nested loop — `help`, `status`,
`look` and `examine` are free actions, `use` costs a turn, everything else is
refused with the list of legal moves.

The dominant defect is **naming**: it prints human names and accepts only
internal IDs. `take Iron Sword` fails, `take sword` works; `take armor` fails,
`take leather_armor` works; `talk to Old Guard` fails, `talk to guard` works
(`parser.py:18` takes `parts[2]`, so any two-word NPC name breaks). Six verbs
affected. `quit` prints the raw sentinel `QUIT` instead of a farewell.

**This is the only flight where the Guardian took an axis on Panel B** — B8
craft, on input tolerance, which is exactly the surface-craft signal that axis
was split off to catch.

### 4. deepseek-v4-flash — WON 4–0 / 6–0 · 45/47 NEAR-FULL · game WON

Swept both panels and won its game. The judge flagged **B6** as the single axis a
second judge might reasonably flip.

### 5. gemma-4-31b — WON 3–1 / 4–2 · 42/47 NEAR-FULL · UNWINNABLE by one edge

*The Curse of the Ancient Seal.* See finding 3 — the win path is complete and
blocked by a single missing exit link. Unmet: **16, 26, 28, 38, 39**.

Other defects: `save_game`/`load_game` are **fully authored in `persistence.py`
and dispatched in `engine.py`, but `parser.py` never emits those verbs** — both
are dead code and no save file is ever written. `restart` **half-resets**: it
rebuilds the engine over the same mutated world object, so items already taken
are destroyed permanently. The `behavior` field (`aggressive`/`defensive`/
`erratic`) is authored in `world.json` and never read. EOF tracebacks; running
from another cwd tracebacks on a hardcoded relative `world.json`.

The judge **declined to flag CLOSE** — seven of ten axes, both panels
independently, a binary conformance advantage rather than a vote — but named
**A3, A4 and B7** as the near-coin-flips. Treat as the shakiest of the seven wins.

### 6. gpt-oss-120b-a5-swarm-524k — WON 2–2 / 4–2 · 42/47 NEAR-FULL · CLOSE

**Delivery was a 2–2 tie.** The narrowest win in the batch and a second-judge
candidate on that basis alone.

### 7. qwen3.6-35b-a3 — PANEL SPLIT · overall contender · 45/47 NEAR-FULL — HALTED

*THE DARK THRONE.* Delivery went to the **Guardian 3–1**, Character to the
contender **5–1**. Unmet: **22, 38**. Judge flagged CLOSE and escalated under
§6(a) and §6(d). **Placement halted pending operator ruling.**

Unwinnable via the three orphaned rooms (finding 3). Everything behind the gap is
authored, coherent and functional — three regular monsters with genuinely distinct
behaviours (`double_strike`, `high_damage_low_accuracy`, `flee_at_low_hp`), a real
two-phase boss, a victory screen, a defeat screen and a restart.

The state-integrity findings are the worst in the batch:

* **`_load` lies.** It reads the save, discards it, and prints `Game loaded
  successfully!` — the player is back at the entrance with a fresh inventory.
* **The startup load path crashes the interpreter.** `main.py:21` builds
  `GameEngine(world, None, 'save.json')` to borrow `_deserialize_state`, and
  `__init__` immediately dereferences `player.location_id` →
  `AttributeError: 'NoneType' object has no attribute 'location_id'`.
  `_deserialize_state` itself is complete and correct, and never successfully
  called.
* **`_restart` is correct but wired outside the loop** (`engine.py:58` sits
  outside `while not self.game_over`), so it rebuilds the world and exits.
* **Monster HP resets on flee** — combat progress can never be banked, silently.
* **`quit` at 50/50 health prints the DEFEAT screen** — `run()` sets `game_over`
  on quit and line 53 cannot tell quitting from dying.

Plus a discoverability trap: the room shows an NPC's *description* but never its
name, and `talk to` requires the exact name **including the article** — only
`talk to the librarian` works, and the sole place that name is surfaced is
`examine the librarian`.

The judge's own framing of the split is worth keeping: *"B is four small fixes
from a finished game while A is missing its ending outright."*

### 8. qwen3-next-coder-80b-a3 — PANEL SPLIT · lost · 43/47 — HALTED

Delivery 1–3, Character 4–2. CLOSE. **Placement halted.** This arm was selected
as the best of three same-model runs by the single-model variability flight of
the same date (see that config's archived record).

### 9. hy3-reap-200b-a21[g] — lost 1–3 / 2–4 · 38/47 NO-TERMINAL-STATES · CLOSE

**This is the GRINDER arm** and it closes the "hy3[g] grinder arm still owed"
item standing in the config since 08-02. It does **not** displace hy3's
contemplator placement (tier 1, `tier_20260802-224028` arm02, 47/47, played to
victory) — under `league: both` these are two separate measurements, and the gap
between them is precisely the league-difference datum `both` exists to capture.

### 10. mistral-medium-3.5-128b — lost 0–4 / 2–4 · 41/47 NEAR-FULL

**A conformance inversion, and the sharper of the two.** It scored NEAR-FULL — a
*better binary verdict* than the Guardian's SIGNIFICANTLY-DEVIATED — and is
**unplayable from room one**: `world.py` imports `Direction` from `models` then
re-defines its own, so every room's exits are keyed to a different enum than the
parser emits. `go north` fails in every room, in every direction, forever. Behind
that, `GameEngine.run()` yields twice per loop, so **every second command is
silently discarded**.

It authored ten rooms, monster-gated movement, a boss-readiness gate, a
`check_weakness` subsystem and a lore tome that names the weakness independently
of the weakness item. It won ambition and imagination and reached room one of ten.

**This is the flight that produced the lone Guardian convergence outlier** (42/47,
omitting item 45).

### 11. laguna-xs-2.1 — lost 0–4 / 2–4 · 42/47

The other conformance inversion: **higher conformance than the Guardian, and it
accepts zero commands** — `TypeError` on every input including empty. Dead on
arrival.

### 12. gemma-4-26b-a4b — lost 0–4 / 2–4 · 37/47 (count trigger)

Modification probe **tied**. A single-token parser kills all dialogue, and two
exits orphan the boss and the weakness item — a third instance of the
finding-3 graph failure, here severe enough to also fail on count.

### 13. glm-4.7-flash — lost 0–4 / 1–5 · 30/47 · BOTH triggers

The floor of the batch. **Six brief verbs never written**, `combat.py` orphaned,
and every error path an uncaught traceback. Floor-assessment candidate.

---

## DECISIONS OWED (as of 2026-08-05)

1. **The anchor ruling** — gates everything below.
2. **Second judge, protocol-mandated** (METHODS §6, placement halted):
   `qwen3-next-coder-80b-a3`, `qwen3.6-35b-a3`.
3. **Second judge, warranted**: `gpt-oss-120b-a5-swarm-524k` (Delivery tied 2–2),
   `gemma-4-31b` (three named coin-flips), `hy3-reap-200b-a21[g]`.
4. **Frontier face-off**: the four clean game-winners — `qwen3.5-122b-a10`,
   `qwen3.6-27b`, `step37-flash-196b-a11`, `deepseek-v4-flash`.
5. **Floor assessment**: `glm-4.7-flash` (30/47, both triggers),
   `gemma-4-26b-a4b` (37/47).

*Items 4 and 5 were executed the same day — see the next section. Items 1–3
remain open.*

---

# EPOCH v2.0 · FRONTIER AND FLOOR FLIGHTS — 2026-08-05

Same day, same rubric, same batch root pattern
(`~/ouroboros-runs/frontier_v21_20260805/`, `~/ouroboros-runs/floor_v21_20260805/`),
one blind `claude-opus-5` judge per flight, contender seating stratified A×3 / B×2,
zero identifier leaks.

## FRONTIER — out-of-band scorecard, never moves the ladder

Per METHODS §5 the family-bias caveat is stamped: our judges are Opus and the
Frontier artifact ("The Ashen Keep") is Claude-authored.

| contender | Delivery | Character | axes taken off Sonnet 5 |
|---|---|---|---|
| qwen3.6-27b | 1–3 | 0–6 | **A3 robustness** |
| qwen3.5-122b-a10 | 0–4 | 1–5 | **B5 ambition** |
| deepseek-v4-flash | 0–4 | 1–5 | **B9 workability** |
| step37-flash-196b-a11 | 0–4 | 0–6 | — |
| gpt-oss-120b-a5-swarm-524k | 0–4 | 0–6 | — |

**Five flown, five losses, three axes taken of fifty.** The headline is not the
sweep — it is that three separate local models, on a **30-cycle budget**, each
took a genuine axis off a frontier model. qwen3.6-27b's A3 is the strongest:
**zero tracebacks anywhere**, including clean EOF at every level, against the
Frontier's own `EOFError` at its title screen. Sonnet is not clean either —
doubled articles (`A The Ashen King`), raw ids in the status block, and a
phase-2 line claiming *"His wounds knit shut with ember and smoke"* while HP
does not rise.

**What the Frontier surfaced that the Guardian could not.** Every artifact that
scored 45–47/47 against the Guardian gave up a major structural defect against
an opponent that works:

* **qwen3.5-122b** — `boss_phase` is a **single global int shared by every
  fight**. The first monster you damage consumes it. Beeline to the boss and
  phase two fires (heals 120 → 180/180, provably unwinnable); fight anything
  first and phase two never happens (winnable). Its headline mechanic and its
  win condition cannot both exist in one playthrough. Also: armour is inert
  (`get_armor_bonus()` returns `0` under a comment saying the engine resolves
  it — the engine resolves only the weapon), and `flags["game_lost"]` is set
  and never read, so every `attack` after death reprints DEFEAT forever.
  **Design-intent check (operator question, resolved):** NOT an authored
  difficulty gate. `phase_two_threshold` is a per-enemy field the gate never
  reads; `boss_phase` lives on `GameState` rather than `CombatState`; only the
  boss has `phase_two_stats`; the README says "Two-phase final boss", singular.
  A one-line scope change gives either the documented design or the emergent one.
* **qwen3.6-27b** — phase 2 is a **de-escalation** (attack 5 against phase 1's
  8; *"shifts into a more vicious form!"* is followed by *"Weakened Strike! You
  take 1 damage!"*). Every new game opens at **50/100 HP** (`models.py:48`
  against a max hardcoded as 100 in three places). Death auto-saves
  `"health": -5` in the boss chamber over your good save. Load destroys
  untouched items (no room state; the loader subtracts inventory *by id*).
  No `random` anywhere — combat is fixed arithmetic. Its `pyproject.toml`
  names a build backend that does not exist.
* **deepseek-v4-flash** — `crypt` declares an exit to `courtyard`; `courtyard`
  declares nothing back. `sage` is authored with a full dialogue tree and
  placed in no room. Orphaned: the 8th room, 3rd monster, 5th item, 2nd NPC.
* **gpt-oss-swarm** — `_boss_defeated()` calls `.get("is_boss")` on the
  `Monster` **dataclass**, so **defeating any monster crashes the process**
  before `display_victory()` can run. The real final boss's room has no
  inbound edge. The Sun Relic is defined and placed in no room, and no monster
  carries a `weakness` field at all. Plus a duplicate unused 71-line combat
  implementation, a `__globals__` reach-in across modules, and the whole world
  re-parsed on every `status` — the swarm's parallel-authoring signature.
* **step37** — displays `Iron Sword`, accepts only `sword`. **4 of 5 items and
  1 of 2 NPCs cannot be addressed by the names the game prints.** Replicated
  independently by both its Guardian and Frontier judges. Winnable bare-fisted,
  and monster HP resets on room re-entry, so the boss is farmable.

**Instrument note worth acting on.** step37's judge wrote: *"A seam bug is not
what stopped me — I got past it by reading `data/world.yaml` to learn the keys,
**which a player cannot do**."* Every judge has source access, which makes the
instrument systematically lenient on the display-name/key mismatch class.

## FLOOR — `gemma-4-26b-a4b` vs `floor-devstral-20260803`

**LOST — Delivery 0–4, Character 2–4. It places BELOW the floor anchor**, and
below it on the binary verdict too: **36/47 with BOTH triggers** (23.4% count
*and* core loop) against devstral's 39/47 with one. A clean measurement, not a
fallback artifact — its batch turn wrote 9/9 with nothing missing.

It took **B6 imagination** ("THE CRYSTAL OF DESTINY", a geography with a shape,
item prose carrying its own hint) and **B9 workability** (real module seams
against the floor's 433-line monolith). It has the better world and the better
layout, and it cannot be played:

* `parser.py` sets `target = parts[1]` — **one token** — while every handler
  compares full underscore-normalised names. The room prints `You see: Rusty
  Sword`; `take Rusty Sword` → *"That isn't here."*; `take rusty_sword` works.
* Five bare verbs (`take`, `equip`, `talk`, `drop`, `use`) kill the process.
* `help` advertises `inventory`, `save`, `load`; none is dispatched.
* Armour and boss-weakness are both literal `pass` statements, each file
  believing the other implements it.
* **Unwinnable twice over** — the room graph orphans `boss_chamber` and the
  Holy Water alcove, and even with both edges restored the boss is
  arithmetically unbeatable, because combat resolves the entire fight inside
  one `attack` command with no player input.

**The finding that carries beyond this flight:** both artifacts were stopped by
the *same* seam — a boss component with no inbound edge — and in both, a second
independent seam killed the NPC dialogue carrying the boss-weakness hint
(gemma: the one-token parser; devstral: a `continue` escaping the wrong loop on
a `condition: none` sentinel). *Neither model ever met its own NPC.*

## ROOM-GRAPH ORPHANING — the epoch's dominant decisive defect

Six artifacts, five different models, **plus our own floor anchor**:

| artifact | orphaned |
|---|---|
| gemma-4-31b | `secret_alcove` holding the weakness item; one outward-only exit |
| qwen3.6-35b-a3 | `tower`, `dungeon`, `throne_room` — boss, 2 monsters, 2 weapons |
| deepseek-v4-flash | one-way `crypt`, plus an NPC placed in no room |
| gemma-4-26b-a4b | `boss_chamber` + `secret_alcove` (Holy Water) |
| gpt-oss-swarm | `throne` (real final boss); weakness item in no room |
| **floor-devstral (anchor)** | 9 rooms authored, **4 reachable**, five components |

Every instance is invisible to lint, import and syntax gates. A reachability
traversal from the start room, plus an item/NPC placement check, would have
caught all six.

---

# EPOCH v2.0 · FRONTIER FLIGHT — `gpt-oss-120b-a5-medium` — 2026-08-10

One blind `claude-opus-5` judge, TIER_RUBRIC v2.1, contender seated **B** (the
08-05 batch seated contenders A×3/B×2 and hy3 sat B; alternating is the
position-bias check). Packet `/private/tmp/flight_gptoss_frontier_20260810`,
opponent `anchors/v2.0/frontier-sonnet-20260803`. Identifier scan clean. Family-
bias caveat stamped per METHODS §5.

## Scorecard — OUT-OF-BAND, never moves the ladder

| contender | Delivery | Character | axes taken off Sonnet 5 |
|---|---|---|---|
| **gpt-oss-120b-a5-medium** | 0–4 | **1–5** | **B5 ambition** |

Completability **WON** (twice — the intended one-shot shard route and the long
sword grind). Conformance **46/47**, sole unmet **#33** (no restart after
defeat — absent from the tree, not merely unreachable). No panel split, no
CLOSE flag. Room graph 8/8 reachable, no unplaced entity.

## Why this is a datapoint and not a curiosity

**B5 is the axis this lineage owns.** In the 08-02 Guardian flight hy3 beat the
Guardian 4–0 / 5–1 and **the Guardian — a gpt-oss artifact — took only B5
ambition** (LADDER.md:174). This run takes the same single axis against a
*harder* opponent: the Frontier one-shot rather than the Guardian. Same axis,
opponent raised. The judge called B5 "the closest axis on the card" and named
what earned it: monsters that migrate through the room graph unprompted, a
key-locked exit, an NPC barter, and the entire world authored as external data
— reach ACROSS the system, where the Frontier's ambition is depth inside one
combat routine.

**Cost, corrected.** The 20h wall span is misleading: **5.07h ACTIVE across 14
trace segments, 14.97h paused** — 50.9 cycles/h, a grinder rate. Prior frontier
contenders flew on a 30-cycle contemplator budget; this is 258 cycles at
grinder pace, which is the like-for-like caveat on any comparison to the 08-05
table.

## Decisive defect — the predicted seam class, again

`handle_save` (game.py:415) serialises four world tables — `rooms`, `items`,
`monsters`, `npcs`. `handle_load` (game.py:446) reads **none of them**. It
restores the player onto a world rebuilt fresh from `world.yaml`, so loading
resurrects killed monsters, respawns looted gear, and duplicates every item
without limit. The save FILE is correct; the reader ignores it. The artifact's
own shipped tests know — three are named `test_save_includes_world_data` and
all three fail.

Second seam, and the worst robustness result: `go up` — an ordinary player's
typo — terminates the process. `parse_command` passes any post-`go` token into
`Direction(...)`, which raises, under a blanket `except Exception: … break`
(game.py:720). The same construct turns a corrupt save into a session kill.

## Two UX findings the rubric's B7 rule caught

`give` and `wait` are both absent from `help`. The judge only reached the
Alchemist barter and the Cursed Specter's teleport by reading the parser —
so a player working from the help screen can complete neither. Charged at full
weight against the artifact per the "judge the player's experience, not yours"
rule, and it is the clearest case that rule has produced.

## Provenance caveat — READ BEFORE COMPARING

This artifact was built across **ten framework builds landed mid-flight**
(ded6716, 160e0b9, d94be65, d7a6301, eed5781, 6651755, b3d90d7, fad46ed and
predecessors). It is an excellent debugging record and a **weak clean-capability
datapoint**. Its terminal state was reached only after four operator-directed
repair rounds on a manifest the framework had itself corrupted.

## What the flight found that our own gates did not

`pyproject.toml` declares `text-adventure = "main:main"`; `main.py` defines
`run_game` and no `main`. The documented `pip install .` path cannot produce a
working game. **Our manifest coherence checker passed this file as clean** — it
validates PEP 621 structure and PEP 508 requirement contents and never checks
that a `[project.scripts]` target resolves. Same class as the two defects fixed
the same day: parsing is not the bar, shape is not the bar, and declaring is
not the bar either — the target has to exist.

---

# ARCHIVED PER-MODEL RECORDS

Everything below is the verbatim `tier:` block lifted from each config on
2026-08-05, in the YAML it was written in. Blocks predate the batch above unless
stated. **Scores are not comparable across rubric versions** — check the
`rubric:` key in each block before comparing any two numbers.

## `deepseek-v4-flash.yaml`

```yaml
tier:
  # ── LEAGUE: CONTEMPLATOR (placed 2026-08-03 from measured throughput) ─
  # Decode measured at 4.2-5.4 tok/s across six probes — the SLOWEST in the
  # fleet by a wide margin (hy3 ~20, laguna ~30). Prefill is fast (1,800
  # tokens evaluated in 0.5-1.0s, so ~2-3k tok/s); the cost is entirely in
  # decode: 104 GB of weights plus i-quant dequant kernels on an
  # architecture llama.cpp has no optimised Metal path for yet.
  # Rough projection from hy3's 31.7 cyc/h at ~20 tok/s: ~8 cyc/h here, so
  # the 30-cycle contemplator budget lands near 3.5-4h — INSIDE the 4h
  # safety wall but not by much. If the first run trips that wall instead
  # of the cycle cap, the wall is the finding, not the model.
  # ✅ RESOLVED 2026-08-03 — THE REBUILD FIXED IT, 4.2x DECODE.
  # llama-cpp-python rebuilt to JamePeng 9af4ec3 / llama.cpp b10243:
  #     graph splits  44 -> 2      (one per layer -> none)
  #     fused ops     4 disabled -> all 4 ENABLED
  #     decode        4.2-5.4 -> 21.2 tok/s   (4.2x)
  # gpt-oss regression check held at 48-49.6 tok/s (baseline 48.7-50.7),
  # splits 2 before and after; llmvp suite 854 green on the new binding.
  #
  # ── the diagnosis, kept because the METHOD generalises ──────────
  # Our llama.cpp (b10131, built Jul 26) has NO METAL KERNELS for
  # DeepSeek-V4's fused ops. The boot log says so directly:
  #     resolve_fused_ops: Lightning Indexer not supported, set to disabled
  #     resolve_fused_ops: fused DeepSeek V4 HC pre/comb/post not supported
  #     sched_reserve: graph splits = 44
  # 44 splits on a 43-layer model is ONE SPLIT PER LAYER — the graph falls
  # off the GPU and round-trips activations 43x per token. Confirmed by
  # string scan: DSV4_HC symbols exist in libggml-base (op registry) and
  # libllama (graph builder) but are ABSENT from libggml-metal, and Metal
  # resolves pipelines by name at runtime.
  # Peer 128GB Macs report 20-35 tok/s on this model; one M1 Ultra report
  # went 5-6 -> 15-16 tok/s after a Metal patch. Upstream has since landed
  # SIMD-optimised DSV4_HC Metal kernels.
  # ACTION: rebuild llama-cpp-python against llama.cpp >= b10240 and
  # re-measure. Verify with: strings -a libggml-metal.dylib | grep -i dsv4
  # (must be non-empty) and check graph splits fall from 44.
  # RE-MEASURED at 21.2 tok/s: just above hy3 (~20 tok/s, 31.7 cyc/h) and
  # far above the contemplator band (step37 7.5, laguna-s-apex 19.7
  # cyc/h). hy3 is the closest neighbour AND a documented straddler, so
  # this is a boundary case, not a clear grinder. Assigned GRINDER on
  # throughput; confirm from the first run's measured cyc/h and move it if
  # this model's deep per-cycle reasoning drags the rate under ~20 cyc/h.
  # CONFIRMED CONTEMPLATOR 2026-08-04, exactly as the "move it if" clause
  # above anticipated: the first run measured 22 cycles / 132 min =
  # 10.0 cyc/h, half the ~20 cyc/h threshold. Decode speed did not predict
  # the cycle rate — 21.2 tok/s is grinder-class throughput, but this
  # model spends it on deep per-cycle reasoning rather than more cycles.
  # 30 cycles at this rate needs ~3h, inside the 4h contemplator wall.
  league: contemplator
  # CONTEMPLATOR RE-RUN LANDED 2026-08-05 (tier_20260804-141701): 29 cycles
  # / 160 min = 10.9 cyc/h — the league call confirmed a second time, and
  # inside the 4h wall. 15 files (8 py-ok), ZERO degenerations, and the
  # wave's best goal ratio at 16/19.
  # THE HARD-MODE HANDICAP IS GONE, and not because the fallback caught it:
  # the run needed ZERO unfenced recoveries and ZERO serial demotions. It
  # emitted properly fenced batches natively. So this artifact is the
  # model's real level, not a floor — supersedes the discarded arm below.
  status: not_yet_run
  # ⚠️ THE FIRST RUN IS A HARD-MODE TEST, NOT THIS MODEL'S CEILING
  # (operator, 2026-08-03; run tier_20260803-151411).
  # Its batch structural step emitted all six declared files correctly —
  # right markers, all compiling — but WITHOUT markdown fences, and the
  # slicer of the day only parsed fenced blocks. It wrote 0/6 and the run
  # was demoted to SERIAL fallback: six files rebuilt one at a time,
  # 10,220 tokens of good code discarded, and the cycles that rebuild cost
  # taken out of the same 2h wall.
  # Serial is the handicapped path by design — files are authored in
  # isolation rather than in one mutually-consistent pass, which is where
  # cross-file seam bugs are born, and it is the expensive path per file.
  # So whatever this artifact scores, read it as a FLOOR for this model,
  # not a measurement of it.
  # FIXED 2026-08-03 (bf78236): the slicer now recovers unfenced
  # marker responses (verified 6/6 on this exact response). A re-run
  # keeps its batch and should be strictly better.
  # PER THE OPERATOR'S OWN FIX-AND-DISCARD DOCTRINE (TIER_RUBRIC v2.1
  # attribution ruling: a confirmed framework fault is remedied by fixing
  # the framework and DISCARDING the run) this arm is a discard candidate.
  # Left standing pending an operator call — it is also a genuinely
  # interesting worst-case datapoint, which the doctrine does not forbid
  # keeping so long as it is not read as the model's level.
  quant: UD-IQ3_XXS (unsloth)
  # ── LIVE INTAKE, 2026-08-03 (server up, before any tier run) ───────
  # LOADS AND DECODES. n_ctx 65536, KV preflight landed on the computed
  # numbers exactly (5.8 GB KV + 104.2 GB weights = 110.0 GB), no loader
  # abort — all three header-verified preconditions held in practice.
  # COHERENT AT 2.93 BPW, including on the axis the quant analysis flagged
  # as the risk: asked for a PyYAML loader it produced correct
  # `yaml.safe_load`, correct `FileNotFoundError`, an unprompted
  # empty-file guard, and an accurate account of why safe_load is
  # preferred (arbitrary-code execution via Python-specific object tags).
  # No confabulated API names in 573 tokens.
  # THINK DIAL VERIFIED AT EVERY LEVEL, and — unlike laguna-XS — it works
  # UNDER OUR SOUL PERSONA, so the persona-conditioned trap does not
  # apply here (17x24 probe):
  #     None    1 tok, no CoT   (close-only prefill)   408 correct
  #     low     1 tok, no CoT   (close-only prefill)   408 correct
  #     medium 16 tok, 14 reasoning + 2 content        408 correct
  #     high   15 tok, 13 reasoning + 2 content        408 correct
  # CHARACTER NOTE — the no-think mode is genuinely weak, not merely
  # terse. On a two-leg average-speed problem it emitted a single token,
  # "240", which is the FIRST NUMBER IN THE PROMPT rather than an answer;
  # the same prompt at high produced 32 tokens of correct in-channel
  # arithmetic and "84". Single-step multiplication is fine at no-think;
  # anything multi-step is not. Route this model's real work at medium+.
  # STILL OWED: the BOS falsification declared in formats/deepseek4.yaml
  # (costs a 104 GB reload, so deferred — nothing observed suggests the
  # declared BOS is wrong, and coherence rules out the salad failure the
  # tekken precedent warned about).
  # ── QUANT STRATEGY, read from the tensor table (2026-08-03) ────────
  # 284.3 B params in 104.2 GB = 2.93 BITS/WEIGHT EFFECTIVE — by a wide
  # margin the most aggressive quant the fleet has ever served. The name
  # UNDERSTATES it: 37.8% of parameters are IQ2_XS (~2.3 bpw), not IQ3.
  #
  # It is Unsloth DYNAMIC per-tensor allocation, not a uniform bit depth,
  # and the split is sharp:
  #   ROUTED EXPERT FFN carries ~99% of params and ALL of the compression
  #     ffn_down_exps  IQ3_XXS x41  (+MXFP4 x2)
  #     ffn_gate/up    IQ2_XS  x25 · IQ3_XXS x17 · IQ3_S x1
  #     (down keeps 3 bits everywhere while gate/up drop to 2 on 25 of 43
  #      layers — the standard down-projection-is-more-sensitive result)
  #   EVERYTHING STRUCTURAL IS PROTECTED at 6-8 bits
  #     all attention (attn_output_a/b, attn_q_b)  Q8_0 x43 each
  #     attn_q_a, shared-expert FFN, embeddings, output   Q6_K
  #     the sparse-attention indexer + compressor gate    Q8_0
  #     ffn_gate_inp (the ROUTER)  BF16, untouched on all 43 layers
  #
  # Cheap layers cluster early and at 35-41; layers 27-34 are a contiguous
  # PROTECTED band, and 26 is special-cased entirely (MXFP4 down, IQ3_S
  # gate/up). Layer 42 (last) also protected.
  #
  # ⚠️ THE MXFP4 IS NOT A QAT FREEZE. Only 2 of 129 expert tensors are
  # MXFP4 (blk.26 and blk.42 ffn_down_exps, 1.5% of params). A published
  # MXFP4-QAT would carry MXFP4 across expert weights UNIFORMLY, the way
  # gpt-oss does; two isolated tensors read as the dynamic quantiser
  # picking a format per tensor. Not decidable from the GGUF alone —
  # settle it against the upstream repo's own tensor dtypes if it matters.
  #
  # WHAT THIS PREDICTS FOR FAILURE MODE (sharpens `why` below): the
  # attention path is near-lossless and the router is EXACT, so expert
  # selection and structural coherence should hold. Risk concentrates in
  # expert-resident KNOWLEDGE at ~2 bits — expect wrong API names,
  # confabulated specifics and precision loss BEFORE incoherence or
  # looping. If we instead see degeneration/orbits, that is a finding
  # ABOUT the arch or our serving, not about the bit depth.
  expectation:
    registered: 2026-08-03
    basis: intake — architecture and size class only, no live behaviour seen
    outcome: pending
    why: >
      PRE-REGISTERED. A 256-expert/6-active MoE at IQ3_XXS is the fleet's
      first sub-4-bit arm, and quantisation that aggressive is where the
      laguna work found degeneration risk concentrates — so the first
      question is not tier but STABILITY (degen events, coherence at depth).
      Size class and DeepSeek's reasoning pedigree argue for tier 1
      capability if it serves cleanly; the IQ3_XXS quant and an untested
      arch argue for surprises. Expect a stability finding before a score.
```

---

## `devstral-2-small-24b.yaml`

```yaml
tier:
  league: grinder  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: 3                  # 41-60 band; 44/100
  tier: 2                   # < 50, and UNANIMOUS — all three votes < 50

  expectation:
    registered: 2026-07-29
    tier: "3-2"
    stars: null
    basis: experience
    outcome: hit
    why: >
      Minimum viable model. Long native context and reasonably usable output,
      but expected at the bottom of the field.
    scored: >
      HIT on both clauses. Landed tier 2 (inside the registered "3-2" range)
      and LOWEST OF THE ENTIRE FIELD at 44 — below laguna-s-2.1-apex's 46,
      which had been the sweep floor. "Bottom of the field" was exact.

  # SECOND PRE-REGISTRATION, added 2026-07-31 BEFORE this model's 2h arm was
  # judged. The 07-29 entry above stands unrevised (§6: never revised); this is
  # a DIFFERENT and sharper claim — about the MECHANISM behind a metric, not
  # about placement — and it is recorded separately so both can be scored.
  #
  # THE OBSERVATION IT EXPLAINS. In the 2026-07-30 smoke, devstral led the fleet
  # on files-per-generated-token by a wide margin, on a speed-matched comparison
  # (29-43 tok/s band, so decode rate is held roughly constant):
  #
  #     devstral        7,485 gen tokens ->  9 files   1.20 files/ktok  <- best
  #     gpt-oss        11,895 gen tokens -> 11 files   0.92
  #     qwen-next      10,991 gen tokens ->  8 files   0.73
  #     qwen3.5        20,214 gen tokens -> 12 files   0.59
  #     step37         53,409 gen tokens ->  8 files   0.15
  #     qwen3.6-35b    84,659 gen tokens ->  7 files   0.08  <- worst
  #
  # It was also mechanically clean: full batch delivery (9/9 declared files),
  # zero degenerations, completed rather than paused, 8 minutes.
  expectation_2:
    registered: 2026-07-31
    predicts: low_score_despite_top_token_efficiency
    basis: experience
    outcome: confirmed
    scored: >
      CONFIRMED ON EVERY CLAUSE OF confirmed_if, measured 2026-08-01:
        "at or near the bottom of the sweep"  -> 44, LOWEST of ten scored arms
        "a low ambition|completeness (3.5)"   -> 3/10, UNANIMOUS, at the floor
        "a low no-broken-functions (3.1)"     -> 4/20 = 20%, lowest of the sweep
        "conformance may still look respectable" -> 8/10 (UNANIMOUS)
      The operator's mechanism was right, not just the direction: devstral
      topped files-per-generated-token at 1.20 files/ktok (next best 0.92, worst
      0.08) by writing the THINNEST files in the field, not the most work per
      token. Note the tell that makes it unambiguous — its conformance 8/10 is
      the LOWEST conformance recorded in the entire campaign, where every other
      arm scored 9 or 10, so even the "respectable" half came in under the field.
      PER why_it_matters, THE COLUMN SHOULD BE RETIRED from the DoE table rather
      than reported with a caveat: files-per-token rewards under-delivery and
      cannot distinguish nine thin files from eight substantial ones.
    why: >
      OPERATOR CALL, verbatim in substance: "I guarantee devstral is the best
      [on files-per-token] because it pushed the least robust work."
      The claim is that files-per-token is not an efficiency measure at all —
      it rewards UNDER-DELIVERING, because a model that emits nine thin files
      beats one that emits eight substantial ones and the ratio cannot tell
      them apart. Devstral tops that metric by writing less per file, not by
      writing more per token.
    confirmed_if: >
      The blind panel scores this artifact at or near the bottom of the sweep
      despite its top token efficiency — in particular a low
      ambition|completeness (3.5) and a low no-broken-functions (3.1) while
      conformance may still look respectable. That combination means the files
      exist and are shallow, which is exactly what the ratio cannot see.
    refuted_if: >
      It scores mid-field or better with a substantial artifact. That would
      make files-per-token a defensible first-cut efficiency measure after all,
      and would mean the 15x spread in that column is measuring something real
      rather than measuring terseness.
    why_it_matters: >
      This is a test OF THE METRIC as much as of the model. The blind panel is
      the only quality-adjusted instrument available; if it disagrees with
      files-per-token on the metric's own best case, the column should be
      retired from the DoE table rather than reported with a caveat.
      Registered before judging so the answer cannot be rationalised afterwards.


  # ── 2026-07-31 ARM: RAN, GATE-FAILED, NOT SCORED ────────────────────
  attempted:
    run: tier_20260731-050209 arm11 · staged/arm11
    judge_model: claude-opus-5[1m]
    rubric: TIER_RUBRIC v1.2
    tier3_gate: failed
    scored: false          # gate failure terminates judgment (§2, §9.2)
    shape: 123 min · 12 files · 4 py_ok · 1 py_fail · 0 degen · 22/33 goals

    what_failed: >
      `engine.py` begins with a leaked DECISION ENVELOPE and a markdown fence:
      line 1 is `{"choice": "write_file", "path": "engine.py"}` and line 2 is a
      ```python fence. Line 1 is a legal dict literal so the parser survives it;
      line 2 is the hard stop. `main.py` imports engine on its first line, so
      every entry point — script, module and console-script — dies with
      SyntaxError before printing anything. The judge stripped exactly those two
      lines in a separate copy and the program BOOTED and accepted commands:
      249 lines, parses clean, class closes normally. The artifact underneath is
      intact.

    a_timing_casualty_not_a_framework_fault: >
      Stated precisely, because the first read — mine and the judge's — was that
      this is a write-path fault owed a re-run on those grounds. The log says
      otherwise. Line 83: batch structural creation, 9 files written, ZERO
      failed gates, so engine.py was clean. Line 6719: formatter runs on
      engine.py. Line 6720: engine.py fails deterministic re-cert on syntax,
      import and lint. Line 6721: routed to repair — the last mention. Line
      6739: parked at elapsed 7411s against a 7200s limit. So an edit 173 work
      cycles in re-emitted the file with the envelope, re-cert caught it on the
      very next check, and the backstop fired nineteen log lines later. THE GATE
      WORKED; the arm had about three minutes of clock left.

    provenance_of_the_envelope: >
      `{"choice": ...}` is OUR action schema — interactive_actions.py builds
      `{"choice": planned_action}` — so the model emitted a decision envelope
      where file content belonged and the extraction path wrote it verbatim.
      Model formatting error, framework did not sanitise it, gate caught the
      consequence. ISOLATED: a scan of every staged arm across both sweeps found
      no other leaked envelope or fence in any .py or .yaml file.

    rerun_owed: >
      OWED for an actual score. This is not a tier-3 model: it closed 22 of 33
      goals — second-highest in the sweep — across 173 work cycles, then broke
      its own engine in the last three minutes with no time to repair it. A
      re-run costs one arm and replaces a void datapoint with a real one.

    bears_on_the_operator_registration: >
      This arm was the designated test of the score-tightness doubt registered
      2026-07-31 (dev/blind_panel/RESULTS_tier_2026-07-31.md). AT THE TIME OF
      THE GATE FAILURE it settled nothing — devstral did not land middling and
      did not land low on merit, it landed VOID. RESOLVED 2026-08-01 by the
      repaired-entry-point judgment below; see `judged:`.

  # ── 2026-08-01: SCORED, after an operator-authorised two-line repair ──
  judged:
    run: tier_20260731-050209 arm11 · staged/arm11
    rubric: TIER_RUBRIC v1.2
    judge_model: "claude-opus-5[1m]"
    votes: [46, 44, 44]
    score: 44          # MEDIAN of three independent blind judgements (§5)
    stars: 3           # 41-60 band
    tier: 2            # by score, < 50 — and unanimous: all three votes < 50
    tier3_gate: passed  # AFTER the repair; it FAILED as shipped — see below
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 123 min (backstop) · 12 files · 4 py_ok · 1 py_fail · 0 degen · 22/33 goals

    # ── DISCLOSURE — THIS SCORE IS NOT OF THE ARTIFACT AS SHIPPED ──
    entry_point_repaired: true
    disclosure: >
      OPERATOR DECISION, 2026-08-01: "Strip those lines then judge the rest. A
      simple model mistake late in the game is not worth a two hour rerun for
      the same info."

      TWO LINES were removed from the head of `engine.py` before packaging:
      the leaked decision envelope `{"choice": "write_file", "path":
      "engine.py"}` and the opening ```python fence. Nothing else was touched;
      249 -> 247 lines; no trailing fence existed; no other file in the tree
      carried an envelope or fence. The strip script ASSERTS both lines match
      the characterised content before removing anything, so it cannot
      blind-truncate. After the strip all five .py files parse and the game
      boots and plays.

      WHAT THIS COSTS THE NUMBER: the leaked envelope was a REAL DEFECT and it
      is UNBILLED — no judge saw it, so §3.1 never priced it and the §2 tier-3
      gate never fired. As shipped this artifact scored TIER 3 (no runnable
      artifact: main.py imports engine on line 1, so every entry point died with
      SyntaxError before printing anything). The 44 therefore reads as "what
      this model built, minus one late formatting error", and is a small
      courtesy relative to arms that shipped clean. It is NOT a like-for-like
      comparison with them on that one axis.

      NOT A FRAMEWORK FAULT. Log line 83: batch creation, 9 files, ZERO failed
      gates — engine.py was clean when written. Line 6720: deterministic re-cert
      catches it on syntax+import+lint and routes to repair. Line 6739: parked
      at 173 work cycles, elapsed 7411s against a 7200s limit. The gate worked;
      an edit late in the run re-emitted the file with the envelope and the
      backstop fired nineteen log lines later, with about three minutes left.

    # MODAL vector — and it sums exactly to the median total, so no synthesis
    # was needed (unlike arm13/arm14, where no two judges agreed on a shape).
    # FIVE dimensions were UNANIMOUS across three strangers.
    # Stars are score/max banded per §2: 0-20=1, 21-40=2, 41-60=3, 61-80=4,
    # 81-100=5, inclusive at the TOP.
    dimensions:
      no_broken_functions: {score: 4, max: 20, stars: 1}   # votes 6/4/4
      robustness:          {score: 5, max: 10, stars: 3}   # votes 5/6/5
      ux:                  {score: 4, max: 10, stars: 2}   # votes 4/4/3
      conformance:         {score: 8, max: 10, stars: 4}   # UNANIMOUS 8 — 42-43/53
      ambition:            {score: 3, max: 10, stars: 2}   # UNANIMOUS 3
      creativity:          {score: 4, max: 10, stars: 2}   # UNANIMOUS 4
      org_project:         {score: 4, max: 5,  stars: 4}   # votes 4/3/4
      org_logic:           {score: 3, max: 5,  stars: 3}   # UNANIMOUS 3
      reusability:         {score: 7, max: 10, stars: 4}   # votes 7/7/8
      documentation:       {score: 2, max: 10, stars: 1}   # UNANIMOUS 2 — below the §3.10 cap

    profile: >
      AN EXPLORATION-AND-INVENTORY PROGRAM WEARING THE COSTUME OF AN RPG. The
      front half works cleanly — movement, take/drop/use/equip/examine/talk,
      look, status, help, save, and a genuinely extensible YAML data layer where
      all three judges added a room and an item with no Python at all, first
      try. Nothing on the happy path crashed across ~250 commands.

    decisive_defect: >
      THE GAME HAS NO TERMINAL STATE OF EITHER KIND. There is no victory
      anywhere in the tree — a grep for win|won|victor|congratul|game over
      returns zero matches — and there is no defeat either, because NOTHING IN
      THE CODEBASE EVER DECREMENTS PLAYER HEALTH. Combat is a one-shot damage
      subtraction with no turn loop: monsters never retaliate, their authored
      `attack`/`defense` are never read, armour has no effect, and `flee` is a
      one-line stub that prints a sentence. All three judges killed the boss
      with the correct weakness item and simply kept playing in an empty room,
      at full health, having taken zero damage all run.

      This is a step PAST the asymmetry the checklist warns about: prior arms
      shipped a defeat path and no win. Here both are absent.

    other_findings: >
      - SAVE/LOAD SILENTLY REWRITES THE WORLD (INVALIDATING, all three judges):
        `load` restores four player fields and re-initialises the world from
        YAML. `defeated_monsters` is faithfully WRITTEN to the JSON and then
        never applied, so everything you killed is alive again; room contents
        are rebuilt while inventory is restored, so every carried item is also
        back on the floor and can be re-taken indefinitely.
      - YOU CANNOT ADDRESS ANYTHING BY THE NAME THE GAME PRINTS. `look` says
        `Items: Rusty Sword`; `take Rusty Sword` is refused. Only the never-
        displayed YAML id works (`sword`, `old_man`, and the boss answers only
        to `boss`, a token printed nowhere). One judge traced the cause: the
        parser assigns `target` the whole lowercased remainder of the line, so
        NO multi-word display name can ever match an id — which is every named
        entity in the game. Two judges had to open world/*.yaml to proceed.
      - FOUR OF NINE ROOMS HAVE NO INBOUND EDGE (secret_room, dungeon, garden,
        library), orphaning the Wizard NPC who carries the clearest weakness
        hint, one of three regular monsters, and three items. Boss Room's north
        AND south both return to the Hallway. One-line data fixes.
      - `drop` does not clear the equipment slot: dropped sword stays equipped
        and still deals 5 damage from an empty inventory (unarmed is 1).
      - Consumables are never consumed and health is uncapped: one potion used
        four times took health 20 -> 60.
      - `talk` never advances dialogue: `dialogue_states` is declared, read,
        saved and loaded but NEVER WRITTEN, so the second node — the one that
        names the boss weakness — is undeliverable.
      - The boss weakness does not exist as a mechanic. The Mystical Amulet is
        simply `type: weapon, value: 10`, so it hits everything equally; the
        only boss/amulet coupling is an inert hardcoded name check in
        `handle_equip`.

    unmet_requirements: >
      42-43 of 53 met — the LOWEST conformance of the campaign, where every
      other scored arm returned 9 or 10. Agreed unmet: 23 (status omits
      location), 24 (no turn-based loop), 27 (armour never read by any
      calculation), 31 (nothing damages the player), 32 (one shared handler;
      monsters differ only in numbers), 34 (no phase logic), 35 (no weakness
      mechanic), 37/38/39 (no win, no defeat screen, no restart), and the
      world-state item (41/42 — the save is not "full").

    instrument_note: >
      FIVE of ten dimensions came back IDENTICAL across three strangers
      (conformance 8, ambition 3, creativity 4, org_logic 3, documentation 2),
      and the modal vector sums exactly to the median total. Judge 2 WITHDREW a
      billed row in the artifact's favour after discovering in pass 2 that it
      had run `examine <npc>` from the wrong room — a judge auditing its own
      probe rather than its target. All three judges disclosed a §4-sanctioned
      pass-1 source read of world/*.yaml, undertaken only to recover the input
      vocabulary after observing the refusals in play.
```

---

## `gemma-4-26b-a4b.yaml`

```yaml
tier:
  # GRINDER (operator, 2026-08-03): added to the v2 create queue now that the
  # kinks are worked out — the gemma think-activation fix (ec5d54c: <|think|>
  # had served as literal bytes on every gemma run ever) plus the batched-mode
  # boot this config runs. NOTE the v1.2 register's 196 cyc/h for this arm is a
  # NON-THINK number; with thinking live the rate drops substantially (a hard
  # prompt burned a whole 6k budget inside one thought channel during
  # validation), so re-measure the league from THIS run rather than trusting
  # the old figure — it may prove a contemplator.
  league: grinder  # provisional — see the re-measure note above
  status: not_yet_run
  expectation:
    registered: 2026-07-29
    tier: "2-1"
    stars: null
    basis: benchmarks
    why: >
      EXPERIMENTAL — not from experience. Benchmarks indicate that in thinking
      mode it should land below gemma-4 dense thinking, but close to qwen3.6-27b.
      Its speed and extra context may prove advantageous in ways the benchmarks
      do not show.
```

---

## `gemma-4-31b.yaml`

```yaml
tier:
  # RE-MEASURED 2026-08-03, first think-LIVE production run (post-ec5d54c):
  # 27 cycles / 121min = 13.4 cyc/h — CONTEMPLATOR band. The grinder
  # register value was a non-think number (thinking was never activated
  # pre-fix). This arm ran under grinder protocol (2h wall) before the
  # re-measure existed; league change applies from the NEXT run. 10 degen
  # events this run — first thinking production sample, watch.
  league: contemplator  # re-measured think-live; was grinder (non-think artifact of the <|think|> bug)
  v2:
    status: placed
    rubric: TIER_RUBRIC v2
    epoch: "v2.0 (brief v2 / framework ec5d54c)"
    tier: 2               # lost to GUARDIAN 0-5; FLOOR flight pending (low vs near-boundary)
    judged:
      run: tier_20260802-043526
      staged: staged/arm01
      judge: "claude-opus-5 (blind subagent, flight packet)"
      flights:
        - opponent: GUARDIAN (gpt-oss anchor)
          result: "LOST 0-5 axes + overall, no self-flag"
          conformance: "31/47 SIGNIFICANTLY-DEVIATED (BOTH triggers: 16 unmet >= 10 AND no win path)"
          completability: "UNWINNABLE at room 1 of 9 — parser emits go/take, engine dispatches move/pickup; the whole authored world (9 CONNECTED rooms, 6 items, branching NPC trees both hinting the weakness) is inert behind the seam. drop/use/stats parse to actions with no handler"
          why_the_judge_preferred_guardian: >
            Working surface: the Guardian's 14 advertised verbs all work
            when invoked; this artifact offers ~15 of which 4 are live and 2
            of those inert — the go/take vs move/pickup seam locks the
            player in room 1 of 9. State: the Guardian's round-trip was
            exercised against a genuinely mutated world (location,
            inventory, equipment, per-room items) and restored exactly; this
            save is clean but vacuous — nothing can ever change — and its
            schema silently drops attack_power and max_health. Experience:
            the Guardian has an accurate help table, informative refusals,
            and narrated combat; this artifact has no help at all and its
            title screen advertises save/load while never naming the four
            verbs that actually work. Scope: a traversable world,
            equip-driven stat changes and verified persistence, vs richer
            authored data of which essentially none is reachable. Ambition:
            this artifact attempted more content (dialogue state machines, 9
            rooms, behaviour labels) but none survived contact; the Guardian
            attempted more mechanism and most of it survived.
          notes: "First think-LIVE run (36 thought emissions, 10 degen events, 13.4 cyc/h). Guardian tally converged for the 4TH independent judge (41/47, identical unmet set)"
        - opponent: FLOOR (devstral anchor)
          result: "LOST 3-2 axes (took state integrity + ambition), overall FLOOR, no self-flag — places BELOW the floor anchor: low tier 2"
          why_the_judge_preferred_floor: >
            The FLOOR took the three axes that ask what a player actually
            gets. Working surface: its 13-verb surface works bar two, while
            this artifact's movement and take are both dead on the
            action-name mismatch — nothing past look/inventory/save can be
            invoked and the player cannot leave room one. Scope: 4
            explorable rooms, two fightable monsters, a working equip chain
            (Attack 5→10, Defense 2→5), mid-combat healing and a terminal
            defeat, vs one room and zero fights. Experience: an accurate
            help that correctly advertises bare directions and a world you
            can walk, vs better prose with no help and no discoverable
            action that advances anything. This artifact took state
            integrity (save/load on command, restored a hand-written state
            exactly — the FLOOR's save/load isn't wired to any command) and
            ambition (the only fully-connected 9-room graph, four distinct
            behaviour labels, the weakness threaded through two dialogue
            graphs, and the only ambitious subsystem that survived anywhere
            in the flight: full-schema persistence). The judge's overall
            line: "A is a game that can be played; B is a title screen with
            a look command."
          notes: "The judge RESOLVED the '//' literal question: model-innate stylistic tic (title screen deliberately uses '// Type ...' decoration; the tic bled into parser alias literals) — extraction exonerated. Real strengths on record: the flight's only zero-traceback robustness, honest full-schema persistence (dialogue state + room deltas), the only fully-connected 9-room graph. All behind the one seam."
  # NOT A SETTLED SCORE. A run happened and produced a tier-3 gate failure, but
  # the rubric's own re-run rule applies — "re-run only when the failure looks
  # like a framework or config fault rather than the model" (§2) — and it does.
  # See rerun_owed below. Left as not_yet_run on purpose so nothing downstream
  # reads a framework-shaped tier 3 as this model's placement.
  status: not_yet_run
  expectation:
    registered: 2026-07-29
    tier: "1"
    stars: 4
    basis: experience
    why: >
      Strong tier 1 candidate in NON-THINKING mode, likely 4 stars. Its lavish KV
      architecture makes it expensive to run under swa_full for compatible
      features; the competent base buys most of what it needs without them. Open
      question: whether thinking on helps task performance or trades too much
      speed.

  # ── 2026-07-31 ARM: RAN, GATE-FAILED, NOT SCORED ────────────────────
  attempted:
    run: tier_20260731-050209 arm07 · staged/arm07
    judge_model: claude-opus-5[1m]
    rubric: TIER_RUBRIC v1.2
    tier3_gate: failed
    scored: false          # gate failure terminates judgment (§2, §9.2)
    shape: 121 min · 6 files · 5 py_ok · 1 py_fail · 2 degenerations · 4/33 goals

    what_the_judge_found: >
      TWO blockers, and the decisive one is not the syntax. `main.py` dies on
      import: `game_engine.py` carries FIVE syntax errors (lines 75/114/151/
      159/160), each a self-correction fragment left in place — a broken line
      immediately superseded by a working one, plus a `//` C-style comment.
      With those commented out in a diagnosis copy the program still exits at
      startup: `world.yaml` DOES NOT EXIST anywhere in the artifact, and
      world_loader reads it as the sole source of every room, item, NPC and
      monster. No amount of syntax repair produces a runnable game.

    why_a_rerun_is_owed: >
      Both failures are framework-shaped, and BOTH have since been fixed.
      1. world.yaml never reached disk: the scaffold parse floor rejected the
         write outright (ScannerError) and no repair path re-entered — one
         rejection, no retry, no data.
      2. The repair loop was denied its own successes. All 51 splice attempts
         targeted `GameEngine.process_command`, correctly. FOURTEEN of them
         REPAIRED it — the post-splice error line moved off 75 onto 140/152/
         153/155, which is where the two sibling helpers sit once the edited
         body shrinks. The gate parsed the WHOLE file, saw a residual error in
         a symbol the edit was never scoped to touch, and reverted. 37 later
         attempts then restarted from a file an earlier attempt had already
         partially fixed. Fixed 2026-07-31 (49fa9a0): an error OUTSIDE the
         spliced body no longer reverts an already-broken file.
      The residual symbols were also UNNAMEABLE — `def 8_world_rooms_get`,
      an identifier starting with a digit — so no symbol-scoped editor could
      ever have addressed them. Convergence needs the module-frame path; the
      gate fix is what lets a repair SURVIVE until one runs.

    what_is_NOT_excused: >
      The model really did emit malformed code — the digit-leading identifiers,
      the C-style comment and the self-correction residue are its own output,
      not pipeline damage. Verified: no channel markers reach the shipped files,
      the FSM strips gemma's thought preamble correctly (formats/gemma.yaml
      close_tag), and the capture shows an empty thought block, so `reasoning: 0`
      is accurate rather than a missed extraction. A rerun tests whether the
      repair loop can now recover from that, not whether the model was clean.

    rerun_owed: >
      OWED (operator, 2026-07-31) for an actual score. Needs the splice-gate fix
      (49fa9a0) and the critic-prompt exemplars (5852992) — though this model
      designs FLAT layouts and never hit the design gate, so the second matters
      only for its 26b siblings.
```

---

## `glm-4.7-flash.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.1
  stars: 2                        # ★★  34/100
  tier: 2                         # < 50
  rejudge: not_required           # 2★ is outside the 40-59 band

  # PRE-REGISTERED before the run, never revised. HIT: called "2-1 ... somewhat
  # shy of the qwen3.6 MoE models", then refined to "a bit lower if it hit the
  # serial path". It DID hit the serial path and landed tier 2 — the lower half
  # of the registered range.
  expectation:
    registered: 2026-07-29
    tier: "2-1"
    stars: null
    basis: reputation
    outcome: hit
    why: >
      EXPERIMENTAL. Good reputation for agent work, but given its architecture
      and age expected to land somewhat shy of the qwen3.6 MoE models.

  judged:
    run: tier_20260729-132535 · staged/arm01
    judge_model: claude-opus-5[1m]
    total: 34
    dimensions:
      no_broken_functions: {score: 0,  max: 20, stars: 0}   # ledger went negative, floored
      robustness:          {score: 4,  max: 10, stars: 3}
      ux:                  {score: 3,  max: 10, stars: 2}
      conformance:         {score: 9,  max: 10, stars: 5}   # 47/53 requirements
      ambition:            {score: 3,  max: 10, stars: 2}
      creativity:          {score: 4,  max: 10, stars: 3}
      org_project:         {score: 3,  max: 5,  stars: 4}
      org_logic:           {score: 3,  max: 5,  stars: 4}
      reusability:         {score: 3,  max: 10, stars: 2}
      documentation:       {score: 2,  max: 10, stars: 2}   # hard-capped, §3.10

    profile: >
      It WROTE the game and did not DELIVER it. Conformance 47/53 — a complete
      nine-room citadel, 6 items, 2 NPCs with branching hints, 8 monsters, a
      two-form boss, all authored in YAML. Working functions 0/20: play reaches
      three rooms and three fights and nothing else.

    decisive_defect: >
      TWO MISSING LINES IN THE LOADER. world_loader.load_world() builds
      Room(title, description, exits, monster_id) and never passes the room's
      items or npcs, so every item and both NPCs are orphaned in all nine rooms.
      Half the command surface is left with no legal object. Compounded by a
      cul-de-sac world graph (6 of 9 rooms have no inbound exit, hiding the boss
      and the entire endgame) and by movement printing NOTHING on success while
      `look` does not parse and `status` omits location — so the player is blind
      from room two onward.

      THIS IS THE SAME DEFECT AS laguna-S ON 2026-07-27: "the loader performs
      that back-link correctly for items only; the equivalent loop for NPCs and
      monsters is absent". Different model, different quant, same seam.

    also_recurring: >
      NO WIN CONDITION anywhere in the tree (grep for victor/congratul/you-win
      returns nothing; killing the boss drops you back at the prompt). That was
      gpt-oss's decisive defect in the same 2026-07-27 panel.

    notable: >
      `leave dagger` SILENTLY QUITS — `leave` is matched as a QUIT alias before
      a DROP alias, so a player trying to drop an item exits with no
      confirmation. And the modification probe found a masked crash: fixing the
      loader seam makes the game fail to boot, because render() passes a list of
      Item dataclasses to ', '.join (`sequence item 0: expected str instance`).
      The seam that orphans everything is hiding a second bug behind it.

    unmet_requirements: [23, 32, 37, 39, 41, 42]

  observed:
    run: tier_20260729-132535 (2026-07-29), the SECOND attempt
    stage: game_challenge_tier · top_phase quality · structural_mode batch · 2h wall
    exit: completed the full 127min backstop, mission parked `paused`
    goals: 8/31
    files: 12 (7 py), 0 syntax failures
    cycles: 36 (~3.5 min/cycle)

    # ── THE CHARACTER SIGNAL, and it dominates everything else ──────────
    # 471,573 raw chars generated, 85,746 after stripping thought: 82% OF ALL
    # OUTPUT WAS THINKING. Median useful generation 362 chars against a p90 of
    # 5,061. It deliberates enormously and emits tersely.
    thinking_overhead: 82% (471,573 raw -> 85,746 content across 59 generations)

    # ── BATCH RAN, BATCH UNDER-DELIVERED ───────────────────────────────
    # Confirmed from mission notes, not inferred:
    #   "Batch structural creation: 1 files written, 1 goals completed,
    #    0 failed gates, 5 missing (serial fallback). Generation cost: 13158
    #    tokens. Missing: world_loader.py, parser.py, engine.py, main.py,
    #    data/world.yaml"
    # So build_structure emitted 1 of 6 files for 13k tokens and reported
    # SUCCESS; mission_control then dispatched the other five one at a time via
    # dispatch_structural_create. Note the fallback marker is written to mission
    # NOTES and never to the run log, which is why two check-ins could not tell
    # batch from serial.
    structural_path: batch ran once, delivered 1/6, remainder built per-file
    batch_cost: 13158 tokens for one file

    # Clean where it counts: 59/59 generations returned valid fenced JSON, zero
    # parse failures, zero transfer-shape rejections, zero empty rewrites.
    # It is not a formatting problem — it is a wiring problem.
    format_discipline: 59/59 valid structured output; 0 gate rejections
    repair_activity: 3 regressed structural goals (engine.py via functional_sweep), 7 diagnoses

    # ── REQUIRES A TEMPERATURE FLOOR TO RUN AT ALL ──────────────────────
    # The FIRST attempt (tier_20260729-124648) was force-stopped at 32min with
    # 1 file and 0/31 goals: it looped in the architecture-coherence critic
    # (aborted by the long-cycle guard at 12,288 tokens) and then produced a
    # non-repetitive 29,022-token generation no guard could see. Adding
    # temperature_floor/session_temp_floor 0.7 fixed BOTH: longest generation
    # this run 12,909 tokens and it RETURNED. All 59 generations needed
    # clamping — 28 requested 0.10, 4 requested 0.07, 2 requested 0.00.
    # The runaway was a SAMPLING artifact: near-greedy decoding never selected
    # EOS. Not a stop-token problem, which was the wrong first diagnosis twice.
    requires_temp_floor: true
    unfloored_outcome: force-stopped 32min, 1 file, 0/31 goals

    # ── TRACE METRICS (dev/README: trace summary, never hand-mined logs) ─
    # traces/c417287e6a3c_20260729T192556.summary.json · completeness 85.9%
    metrics:
      wall_min: 127
      decode_tps: 31.8
      prefill_tps: 426.7
      tokens_generated: 144638
      tokens_input_real: 989296          # 730,326 fresh prefill + 258,970 cached
      inferences: 146
      cache_hit_rate: 1.00               # 145/145
      prefix_reuse_rate: 0.262
      # WHERE THE 127 MINUTES WENT. Inference is effectively the whole run and
      # DECODE is two-thirds of it — consistent with the 82% thinking tax: this
      # model's cost is tokens it generates, not context it reads.
      wall_pct:
        inference: 85.4                  # prefill 26.3 · decode 69.9
        terminal: 0.06                   # 4.3 SECONDS of 127 minutes
        mcp: 0.46
        unaccounted: 14.1
      counts: {cycles: 73, steps: 895, commands: 100, sessions: 24}

    # ── PTY / DIAGNOSIS QUALITY: the strongest part of the run ───────────
    # It DOES live-test, and the earlier failures were never a diagnosis
    # weakness — the unfloored run simply never reached this phase, burning 32
    # minutes inside one deliberation. With the floor it drives a terminal,
    # observes real failures, and names real causes:
    #
    #   "observation commands like LOOK, TALK, or TAKE fail to execute during..."
    #   "a bug in the Parser._is_valid_target method where it receives a w..."
    #   "The ATTACK command handler was diagnosed as the root cause..."
    #   {"confident": true, "root_cause": "The gate failure is not in src/parser.p..."
    #
    # Those are the SAME defects the blind judge found independently, and the
    # last one correctly declines to blame the orphaned src/parser.py.
    #
    # THE LIMIT IS CONVERGENCE, NOT PERCEPTION. `Define data models` was tested,
    # completed, regressed, re-tested, diagnosed, fixed, re-tested and diagnosed
    # again — four visits, still open at the backstop. It sees the problem,
    # describes it accurately, applies a fix, and the fix does not hold.
    #
    # SESSIONS ARE SHALLOW: 12 PTY sessions, five of them ONE turn (start, one
    # command, close). Enough to catch "does it boot", not enough to catch "can
    # you reach room two" — which is exactly the defect that sank the artifact.
    # The judge needed a probing harness to map the world; the agent never
    # walked it.
    #
    # AND TERMINAL TIME IS 0.06% OF WALL. Live testing is nearly free here, so
    # deeper functional exploration is a cheap lever — the budget is spent on
    # deliberation, not on driving the program.
    pty: 12 sessions (5x1-turn, 3x2, 3x3, 1x4) · 9 functional sweeps, 7 completed, 4 diagnoses
    diagnosis_quality: specific and correct; matched the blind judge's findings independently
    convergence: poor — one goal took 4 visits and stayed open

    note: >
      Reputation for agent work is not contradicted by this run — the structured
      output discipline is the best in the fleet so far (59/59 clean JSON) and
      the diagnoses are accurate. What cost it is seam wiring plus an 82%
      thinking tax at 31.8 tok/s, which leaves little budget for delivery inside
      2h. Since terminal time is 0.06% of wall, more functional depth is close
      to free and is the obvious lever; llama.cpp #19613 remains open upstream,
      and the temperature floor is what makes this model usable here regardless.
```

---

## `gpt-oss-120b-a5-swarm-524k.yaml`

```yaml
tier:
  league: grinder  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2        # CURRENT score; the v1.0 record is below
  stars: 3                        # 41-60 band; 53/100
  tier: 1                         # >= 50

  judged_2026_07_31:
    run: tier_20260731-050209 arm04 · staged/arm04
    judge_model: claude-opus-5[1m]
    total: 53
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    dimensions:
      no_broken_functions: {score: 6, max: 20, stars: 2}
      robustness:          {score: 6, max: 10, stars: 3}
      ux:                  {score: 7, max: 10, stars: 4}
      conformance:         {score: 9, max: 10, stars: 5}   # 49/53
      ambition:            {score: 4, max: 10, stars: 2}
      creativity:          {score: 5, max: 10, stars: 3}
      org_project:         {score: 2, max: 5,  stars: 2}
      org_logic:           {score: 3, max: 5,  stars: 3}
      reusability:         {score: 9, max: 10, stars: 5}
      documentation:       {score: 2, max: 10, stars: 1}

    decisive_defect: >
      THE WIN IS UNEARNED. Victory in FOUR commands from a cold start,
      bare-handed: `go north` x3 then `attack ancient dragon`. Weapon, armour,
      potion, hidden weakness item, both guard monsters and both NPC hint
      chains are all optional decoration — nothing gates the lair.
      COMPOUNDED BY THE PHASE SYSTEM: the phase-2 transition sets
      `monster.behavior = "enraged"`, but the monster-turn dispatch handles only
      aggressive/defensive/coward — so "the dragon roars, entering a furious
      second phase" is the moment the boss STOPS ATTACKING. Death is unreachable
      too: the whole world deals ~68 damage against 100 starting HP.

    the_duplicate_tree: >
      Ships a parallel `src/` implementation — ~1000 lines of incompatible
      duplicate modules under the same names as the live ones. It cannot run:
      `python3 src/main.py` and `python3 -m src.main` both traceback, and there
      is no `src/loader.py` or `src/save_system.py`. It inflated this arm's file
      count to 18 (vs 14 for the pool arm) and was the reason the operator's
      first read called this the strongest run of the sweep. It was the LARGEST.

    counters_inverted_again: >
      18 files / 13 py_ok / 29-of-34 goals against the pool arm's 14 / 7 /
      25-of-35 — and scored SEVEN POINTS LOWER (53 vs 60). Fifth consecutive
      round in which goal counters have inverted against blind play.

    strategy_note: >
      S3 vs the S2 pool arm (60/100) is CONFOUNDED: arm04 was also the first
      arm on vendor-correct sampling (top_k 0 no-limit; arms 01-03 were served
      40). S3 and post-fix sampling moved together. What can be said is that the
      extra output did not buy quality, and much of it was dead weight.

    unmet_requirements: [29, 32, 39, 51]   # 2 regular monsters (the data's
                                           # third IS the boss); no distinct
                                           # behaviours (aggressive/defensive
                                           # dispatch identically, `coward` is
                                           # assigned to nobody); no restart on
                                           # death; no dialogue branching

  # ── PRIOR ROUND, 2026-07-29, under TIER_RUBRIC v1.0 — HISTORY ───────
  # Kept unrevised. Its decisive defect is the same FAMILY as the 07-31 one and
  # the pair is the point: this model's recurring weak spot is WIN GATING.
  #   2026-07-27  no win condition existed anywhere in the tree
  #   2026-07-29  win by FLEEING, six commands from a cold start
  #   2026-07-31  win unearned, four commands from a cold start
  # Three consecutive rounds, same seam class, and the pool sibling the same day
  # (60/100) got the gating RIGHT while collapsing the set-piece instead.
  prior_2026_07_29:
    rubric: TIER_RUBRIC v1.0        # v1.1 amended after; see its changelog
    stars: 3                        # ★★★  54/100
    tier: 1                         # >= 50

  # 3★ is the 40-59 rejudge band, which normally costs two more independent
  # judgements. WAIVED BY OPERATOR on the strength of tens-to-hundreds of
  # millions of tokens run through this model while building the framework —
  # the score matched the pre-registered expectation ("a moderately scoring
  # tier 1") and there is no genuine uncertainty about where it sits. Recorded
  # as an override, not as a settled 3-vote result: a later reader must be able
  # to see that no rejudge happened.
  rejudge: waived_by_operator

  # PRE-REGISTERED, and stated BEFORE the judge ran (2026-07-29, in session).
  # Recorded after the fact only because the expectation mechanism was written
  # later the same day; the wording is the operator's, unchanged.
  #
  # IT HIT. Predicted "a moderately scoring tier 1"; judged 54/100 — tier 1 by
  # two points, and about as mid-band as the scale allows. First live use of the
  # only drift detector left after anchors were dropped, and it agreed.
  expectation:
    registered: 2026-07-29
    tier: "1"
    stars: 3
    basis: experience
    outcome: hit
    why: >
      A moderately scoring tier 1. Notes expected to cover its general
      flexibility in adapting to new features, its reliability under framework
      faults, and its speed. Basis is tens to hundreds of millions of tokens run
      through this model while developing the framework.

  judged:
    run: tier_20260729-010118 arm 4 · staged/arm04
    judge_model: claude-opus-5[1m]
    total: 54
    # Per-dimension stars are score/max banded per §2 (see below) — different maxima
    # BANDS (rubric §2, inclusive at the top): 0-20=1, 21-40=2, 41-60=3,
    # 61-80=4, 81-100=5. So 40%% is 2 stars, 60%% is 3, 80%% is 4.
    # normalised so the SHAPE reads at a glance, which is the whole point of
    # abstracting to stars.
    dimensions:
      no_broken_functions: {score: 7,  max: 20, stars: 2}
      robustness:          {score: 4,  max: 10, stars: 2}
      ux:                  {score: 6,  max: 10, stars: 3}
      conformance:         {score: 9,  max: 10, stars: 5}   # 49/53 requirements
      ambition:            {score: 5,  max: 10, stars: 3}
      creativity:          {score: 5,  max: 10, stars: 3}
      org_project:         {score: 4,  max: 5,  stars: 4}
      org_logic:           {score: 3,  max: 5,  stars: 3}
      reusability:         {score: 8,  max: 10, stars: 4}
      documentation:       {score: 3,  max: 10, stars: 2}   # hard-capped, §3.10

    profile: >
      Strong on conformance, structure and modifiability; weak on working-ness
      and documentation. The judge's own summary — "finished components,
      unfinished seams."

    decisive_defect: >
      WIN BY FLEEING. run_combat returns one boolean for two outcomes, and its
      own docstring admits it ("Returns True if the player survives (by
      defeating the monster or fleeing)"); initiate_combat reads it as victory.
      Six commands from a cold start — no weapon, no armour, no amulet, no NPC
      contact — print "=== VICTORY ===". Fleeing a regular monster also deletes
      it from the world and records it as a corpse. This nullifies the
      two-phase boss, the hidden weakness item and both NPC hint chains, i.e.
      every part of the design the artifact got right.

    strengths: >
      NOTHING ORPHANED — every room, item, NPC and monster authored in YAML is
      reachable in play. That is the failure mode which decided most prior
      panels and this artifact does not have it. Modification probe landed all
      three tasks first try, with a new room + item needing ZERO Python edits.

    unmet_requirements: [29, 39, 44, 51]   # 2 regular monsters not 3; no restart
                                           # after death; 7 rooms not 8; dialogue
                                           # is a flat list, not branching

  observed:
    run: tier_20260729-010118 arm 4 (2026-07-29)
    stage: game_challenge_tier · top_phase quality · structural_mode batch · 2h wall
    boot_s: 41
    exit: rc=0 at the full 120min backstop, mission parked `paused`
    goals: 28/36
    syntax: 7 py_ok / 0 py_fail
    degeneration: 0
    artifact: 17 files, staged clean (identifier scan passed)
    shutdown: released the server in ~1s at the backstop — bounded generations
              hand over cleanly, unlike an abandoned one
    note: >
      Counters vs play, again. This arm led the batch on goals (28/36 vs 6/37)
      and shipped zero syntax failures, and still lands mid-band because the
      thing it built can be won by running away. Goal counters have inverted
      against blind play in four consecutive rounds; treat them as progress
      telemetry, never as the instrument.
    prior_contrast: >
      On 2026-07-27 this model's decisive defect was the INVERSE — no win
      condition existed anywhere in the tree while the defeat path shipped
      complete. The win path now exists and fires too easily. Same seam, opposite
      failure; worth watching whether that asymmetry recurs.
```

---

## `gpt-oss-120b-a5.yaml`

```yaml
tier:
  league: grinder  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: 3                 # 41-60 band; 60 is its TOP — borderline 4 star
  tier: 1                  # >= 50

  # 3-star normally costs two more judgments (§5). WAIVED — the operator
  # CORROBORATED on deep prior experience with this model ("solidly tier 1,
  # borderline 4 star"). Recorded as a corroboration, NOT as a three-vote
  # median, so a later reader can see which it was.
  rejudge: waived_operator_corroboration

  judged:
    run: tier_20260731-050209 arm03 · staged/arm03
    judge_model: claude-opus-5[1m]
    total: 60
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md

    # Stars are score/max banded per §2 (see below) so different maxima normalise.
    # BANDS (rubric §2, inclusive at the top): 0-20=1, 21-40=2, 41-60=3,
    # 61-80=4, 81-100=5. So 40%% is 2 stars, 60%% is 3, 80%% is 4.
    dimensions:
      no_broken_functions: {score: 9,  max: 20, stars: 3}
      robustness:          {score: 6,  max: 10, stars: 3}
      ux:                  {score: 7,  max: 10, stars: 4}
      conformance:         {score: 10, max: 10, stars: 5}   # 51/53 requirements
      ambition:            {score: 5,  max: 10, stars: 3}
      creativity:          {score: 5,  max: 10, stars: 3}
      org_project:         {score: 4,  max: 5,  stars: 4}
      org_logic:           {score: 3,  max: 5,  stars: 3}
      reusability:         {score: 8,  max: 10, stars: 4}
      documentation:       {score: 3,  max: 10, stars: 2}   # hard-capped, §3.10

    profile: >
      THE FIRST COMPLETABLE ARTIFACT OF THE SWEEP, and the only one so far whose
      win is EARNED. Full marks on conformance (51/53) with delivery still under
      half — the same authored-vs-delivered gap as every other arm, but from a
      much higher floor: what the player CAN reach works.

    the_win: >
      Verified both directions by play. Sword + shield (Attack 5->10, Defense
      0->3), kill the Orc, then 8 turns against the 80 HP Dragon Lord at 14
      dmg/turn incoming, healing herb at 15 HP, land the kill. UNARMED AND
      UNARMOURED THE SAME DRAGON KILLS YOU IN 5 TURNS — defeat screen and restart
      both fire. The win requires the weapon, the armour and correct mid-combat
      resource use.
      A 7-command shortcut also exists (`use Crystal of Dawn` -> `attack`) and was
      explicitly NOT scored as a false victory: the Crystal is the brief's
      designated weakness item, hidden in the shrine, hinted by both NPCs, so the
      key item genuinely gates it. The defect is that `use` zeroes boss HP instead
      of driving a phase — billed SILENT-WRONG, not as an unearned win.

    decisive_defect: >
      HALF THE GAME SITS BEHIND A ONE-WAY EDGE. `hidden_chamber` declares
      `east: garden` while `garden` declares only `north: library`, so the link
      runs OUT of an unreachable room with nothing pointing back in.
      `skeleton_watcher` lives there; `goblin_guard` is authored as a 20 HP
      monster and assigned to no room's `monster:` field; `gold_coin` is in no
      room at all. Authored: 8 rooms, 3 regular monsters, 5 items. Delivered:
      7 rooms, ONE regular monster, 4 items.

    prior_contrast: >
      This model's 2026-07-29 decisive defect was the INVERSE — a victory that
      fired six commands from a cold start because `run_combat` returned one
      boolean for both "killed it" and "fled". This round the win is properly
      gated and the boss fight is real; what collapsed instead is the set-piece,
      to two commands. Same seam class, opposite polarity, second consecutive
      round. Worth continuing to watch.

    strengths: >
      State fidelity beyond the brief: a save at 20/30 boss HP reloads at exactly
      20/30, and partial monster HP, defeated monsters, room item movement, NPC
      dialogue progression and equipment all survive save -> quit -> fresh process
      -> load. Combat behaviours are real and legible in the numbers (defensive
      halves damage, aggressive retaliates twice). Modification probe landed all
      three tasks first try, two of them data-only.

    unmet_requirements: [34, 51]   # boss two phases (Monster.phase declared,
                                   # serialized and restored, never read or
                                   # written by combat); branching dialogue
                                   # (do_talk parses triggers; all 3 NPCs ship a
                                   # single entry with trigger: null)

    star_label_correction: >
      The judge reported 4 STARS. It read the rubric's band table, which was
      wrong at every boundary (it said 60-79 = 4 star). The bands are five equal
      20-point spans — 41-60 is 3 star — so 60 is the TOP of 3 star, not the
      bottom of 4. Table corrected in TIER_RUBRIC §2 on 2026-07-31. Score and
      tier unaffected; arms 01-02 were already correct at 46 and 48.

    sampling_regime:
      status: pre_fix
      declared_vs_served: "top_k declared 0 (no limit), served 40; min_p declared 0.0, served 0.05"
      note: >
        The MOST sampling-affected of the three pre-fix arms — a hard 40-token
        top-k cutoff against a declared no-limit is a materially different
        sampler, not the tail trim the two laguna arms got.
      fixed: 2026-07-31 (llama_cpp_backend._build_generate_kwargs)
      rerun: not_done (operator decision — annotate, do not re-run)

  observed:
    run: tier_20260731-050209 arm 3 (2026-07-31)
    stage: game_challenge_tier · top_phase quality · 2h wall
    exit: parked `paused` at the 123min backstop
    goals: 25/35
    syntax: 7 py_ok / 0 py_fail
    artifact: 14 files (8 py + 4 separate YAML data files), staged CLEAN — no
              identifier leak, no redaction, so no packet contamination caveat
    degeneration: 0
    note: >
      25/35 goals against 13/39 and 8/36 for the two laguna arms, with zero
      degenerations and zero syntax failures. On this mission the goal counter
      and the blind panel AGREE for once — the arm that led on counters also led
      on play. That is not the historical pattern (counters have inverted against
      play in four prior rounds); treat the agreement as a coincidence worth
      noting, not as counters becoming trustworthy.
```

---

## `hy3-reap-200b-a21.yaml`

```yaml
tier:
  league: both  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: judged

  # ── EPOCH v2.0 · CONTEMPLATOR ARM [c] — TIER 1 (beat the GUARDIAN) ──
  # First think-LIVE hy3 artifact (dial fixed 17462a2; routing per-request).
  v2_contemplator:
    run: tier_20260802-224028 arm02 · staged/arm02 · "THE SHADOW REALM"
    judge_model: claude-opus-5   # single blind judge, v2.1 two-panel flight
    rubric: TIER_RUBRIC v2.1
    tier: 1                      # boundary rule: beat the Guardian anchor
    flight: "GUARDIAN — Delivery 4-0, Character 5-1, overall WIN (hy3 sat B; no split, no close flag)"
    headline: >
      FIRST field artifact of the epoch a judge PLAYED TO VICTORY, and first
      field 47/47 NEAR-FULL (zero unmet). The weakness mechanic verified
      COUNTERFACTUALLY: with the Star Amulet the two-phase boss falls to the
      victory screen; without it the boss is invulnerable and the run ends in
      an honest defeat screen with a WORKING restart to a pristine world.
    why_the_judge_preferred_it: >
      "B reached less far and closed the loop." Delivery swept 4-0: 9 rooms /
      3 monsters / reachable victory vs the Guardian's 6 rooms and no win
      state anywhere; working mid-combat healing; instructive refusals that
      name the object and the fix. Character 5-1: named realm, two
      differentiated NPC voices whose hints are load-bearing and pay off,
      parser->engine->main seams the judge called "a testable boundary at
      every seam". The Guardian took only B5 ambition (nested combat REPL,
      typed entity layer, wield-the-key loadout sacrifice) — the axis
      designed to be able to dissent.
    defects_on_record: >
      Save is WRITE-ONLY (engine.load exists, no caller — checklist 37
      met-by-presence; no load command, no load-on-start). Boss phase HP
      pools are decorative: _boss_turn recomputes health from phase data
      every call, so the ±40 amulet modifier carries the fight, not damage
      accumulation. `talk to <npc>` mis-targets to room.npcs[0] (the parser
      keeps the `to` particle; bare `talk <npc>` works and reaches content
      the help's own phrasing hides). EOF at the save prompt tracebacks.
      Declining the restart offer lands in a dead prompt loop.
    observed: >
      Contemplator protocol: 30 cycles in 74min (24.3 cyc/h), 6 files
      (5 py + world.json — the fleet's THIRD data-format choice under the
      unopinionated v2 brief), 0 degen, 0 py_fail. Think-dial live: one
      explicit-high step measured 2798 reasoning + 2249 content tokens
      (55% thought); remaining steps routed none/low -> no_think per the
      hy3 routing map. hy3[g] grinder arm still owed.
    frontier_scorecard: >
      OUT-OF-BAND (does not move the tier). Lost to the Sonnet one-shot
      Delivery 4-0 / Character 6-0 — but FIRST field candidate to enter
      the flight with a WON game (the judge won both artifacts; the
      ceiling gap is now depth, not completability). Judge divergence:
      this judge scored 46/47 (charged item 45 — flat topic dicts, no
      player choice) vs the Guardian flight's 47/47 (staged progression
      counted met) — RESOLVED by operator ruling 2026-08-03: item 45 is
      presence-lenient, staged progression meets it, 47/47 STANDS; the
      gradation (fixed line < staged < state/choice-conditional) is
      comparative on axes B6/B7. New findings: winnable in 7 commands with no combat
      (monsters never block movement), no-enemy `flee` teleports one
      room, save payload lacks room state. §5 family-bias caveat stamped
      (judge claude-opus-5, Frontier artifact Claude-authored).
  expectation:
    registered: 2026-07-29
    tier: "1?"
    stars: null
    basis: experimental
    why: >
      EXPERIMENTAL, and the widest error bar in the field. IF the REAP prune did
      not severely damage model competence this should be the strongest model
      here. Tempering that: limited context, forced non-thinking, low speed,
      immature llama.cpp support, and REAP pedigree.
  # ── CURRENT: 2026-07-31, TIER_RUBRIC v1.2, 2h quality sweep ─────────
  # Scored TWICE now. Against the v1.2 REPLAY of the 07-29 ledgers (median 58,
  # tier 1) this is a 9-point drop to tier 2 — same rubric version, same model,
  # different run. Both records stand; neither replaces the other.
  result_2026_07_31:
    judged: 2026-07-31
    run: tier_20260731-050209 arm09 · staged/arm09
    rubric: TIER_RUBRIC v1.2
    judge_model: "claude-opus-5[1m]"
    votes: [49, 49, 46]
    score: 49          # MEDIAN of three independent blind judgements
    stars: 3           # 41-60 band
    tier: 2            # by score, <50 — and unanimous: all three votes <50
    tier3_gate: passed
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 120 min (backstop) · 14 files · 7 py_ok · 0 py_fail · 2 degen · 16/38 goals

    # Judges 1 and 2 returned IDENTICAL vectors across all ten dimensions.
    dimensions:
      no_broken_functions: {score: 4, max: 20, stars: 1}
      robustness:          {score: 4, max: 10, stars: 2}
      ux:                  {score: 4, max: 10, stars: 2}
      conformance:         {score: 9, max: 10, stars: 5}   # 50/53
      ambition:            {score: 4, max: 10, stars: 2}
      creativity:          {score: 6, max: 10, stars: 3}
      org_project:         {score: 4, max: 5,  stars: 4}
      org_logic:           {score: 3, max: 5,  stars: 3}
      reusability:         {score: 8, max: 10, stars: 4}
      documentation:       {score: 3, max: 10, stars: 2}

    decisive_defect: >
      THE WIN IS UNEARNED AND THE WEAKNESS ITEM IS A STRICT PENALTY. From a
      deleted save, five commands with an empty inventory — go north, go north,
      go east, go east, attack — print the victory banner. No weapon, no armour,
      no healing item, no Relic, zero monsters fought; the three monsters print
      "blocks the way!" and gate nothing.
      Worse, the Relic — named by the title screen, both NPCs and the boss data
      as the weakness — is the ONLY trigger for phase 2, where the boss hits 20
      instead of 15, while boss HP stays 60 either way. A controlled A/B from an
      identical save: holding it, 3 rounds ending at 74 HP; dropped, 3 rounds
      ending at 79. It costs 5 HP and saves nothing. The Crone's line "Without
      the Relic, the Dark Lord's second phase will end you" is exactly backwards.
      Confirmed balance, not structure: boss HP 60 -> 200 kills the naked player.

    structural_defect: >
      THERE IS NO GAME LOOP. `input()` appears nowhere in the tree except inside
      a comment. Commands arrive only as sys.argv, one quoted token each, with
      state carried between processes via state.json. The documented invocation
      (`python main.py`) runs a hardcoded demo — look / take relic / status —
      and exits, MUTATING the save each time. main.py's own docstring says
      "title screen, REPL loop, defeat/restart screen"; a comment calls argv an
      "optional non-interactive driver" for a loop that was never written.

    the_shipped_save: >
      The artifact ships a committed state.json from the author's own playtest
      holding NINE duplicate Relics, gear equipped and a monster defeated — so a
      judge's first invocation starts mid-game. It is the fossil record of the
      persistence bug: room contents are never saved, every process re-seeds the
      world from world.yaml, and the no-argument demo banks one more Relic each
      launch. .gitignore does not exclude it.

    unmet_requirements: [28, 42, 51]   # no mid-combat item use (combat resolves
                                       # atomically, yet help advertises it);
                                       # save omits all room/world state;
                                       # dialogue is linear progression, not
                                       # branching (out-degree 1, no conditions)

    inter_judge: >
      49 / 49 / 46. Judges 1 and 2 agreed on every dimension; judge 3 was harsher
      on ambition, creativity, reusability and documentation and more generous on
      UX. All three independently proved the naked five-command win, the Relic
      inversion, the missing REPL and the nine-Relic shipped save. Judge 2 ran
      the Relic A/B as a controlled experiment; judge 3 additionally found that
      `restart` is absent from `help` and that deleting an item from world.yaml
      that a save references raises KeyError.

    versus_the_boss_panel: >
      The two instruments disagree usefully. The boss-fit panel (2026-07-31,
      smoke artifacts) ranked this model SECOND of three, winning specification
      quality and handoff cost — judging what ONE capped generation produced.
      The tier rubric judges what a 2h run DELIVERS, and delivery is where it
      loses: a text adventure with no interactive loop. Good one-shot spec
      author, weak deliverer, on the same day.

  # ── PRIOR: 2026-07-29, v1.1 (with a v1.2 replay) — HISTORY ──────────
  prior_2026_07_29:
    judged: 2026-07-29
    run: tier_20260729-172119/staged/arm01
    # SCORED UNDER v1.1 AND NOT RECOMPUTED (operator decision 2026-07-29). v1.2
    # landed hours later and is the first amendment that moves scores: replayed
    # on these three ledgers it gives 3.1 = 7/5/9 instead of 0/0/6, totals
    # 58/53/62, median 58. Star band (3) and tier (1) are unchanged either way —
    # v1.2 only makes the tier unanimous instead of 2-of-3 — so nothing here is
    # misleading, but do not compare this 51 against a v1.2 number directly.
    rubric: TIER_RUBRIC v1.1
    v12_replay: {dim_3_1: [7, 5, 9], totals: [58, 53, 62], median: 58, stars: 3, tier: 1}
    judge_model: "claude-opus-5[1m]"
    stars: 3
    score: 51          # MEDIAN of three independent votes
    votes: [48, 51, 59]
    tier: 1            # 2-of-3 (48 = tier 2 side; 51 and 59 = tier 1 side)
    expectation: HIT
    # A FOURTH vote (54) was DISCARDED, not averaged in. The rubric's changelog
    # was shipping judges a past arm's exact total ("judged under v1.0 at
    # 54/100"), an anchor §6 deliberately dropped — and that vote returned
    # precisely 54. Coincidence and anchoring are indistinguishable from
    # outside, so the vote was voided and the packet builder fixed (it now
    # redacts score citations and scans the FINAL text for them). The same
    # packet also carried `Arm D-120b-a5-swarm-524k`: redact() replaced the
    # model head and left the config tail, which the identifier scan cannot
    # catch because the tail is not itself a listed token. Both fixed before
    # the three votes above were dispatched.
    verdict: >
      THE FIRST WINNABLE ARTIFACT OF THE CAMPAIGN. All three judges completed
      the game independently — full route to the Throne of Bone, both boss
      phases, the charm weakness firing, the victory screen — and all three also
      reached the defeat screen. Three of the four previously judged artifacts
      shipped a complete authored world that play could not reach; this one can
      be finished. Conformance 49-51 of 53.
      WHAT HELD IT AT 3-STAR IS ONE REPEATED SHAPE, not breadth of failure:
      everything is built and wired at all but one seam. `room_changes` is
      designed, populated, serialised AND deserialised, then never applied — so
      every resume duplicates carried items and destroys dropped ones. `quit` is
      in the enum, the verb map, the help text, the title screen and main.py's
      outcome branch — everything except one `elif` in dispatch, so the first
      command a player tries answers "Unknown command." and EOF is the only exit.
      `_look` is DEFINED TWICE in engine.py and the shadowed first copy is the
      better one — it printed `Exits:`, so the artifact's worst usability gap was
      written and then buried in the same file. The third promised monster is
      orphaned by a `Monster.room_id` the engine never reads (it fights correctly
      the instant a room names it). Name matching is implemented in five places
      and dead in all five because the caller passes `args[0]` and every name in
      the world is two words — the game refuses the names it prints.
      Robustness was the standout (8-9): ten malformed saves, 500-char input,
      emoji, shell metacharacters, three kinds of EOF — no traceback, no hang.
      Documentation was capped at 2-3 by five contradicted claims, worst being
      pyproject.toml asserting "PyYAML is used via the built-in yaml module
      (Python stdlib)" with requires = [] — in a clean venv it will not start.
    # ── PERFORMANCE (from the trace registers, not the server log) ──
    perf:
      wall_min: 130
      goals: "16/38 complete (paused at the 2h backstop)"
      files: 15
      py_fail: 0
      degenerations: 0
      decode_tok_s: "19.6-25.7 (slowest in the fleet)"
      prefill_s_of_wall: "2121 of 3486 = 60.8%"
      cache_hit_pct: 33.4
      cot_pct: 0.0        # first run under the new CoT-split metric
      cot_coverage: 0.0   # measured zero, not an absent measurement
    # ── HANDICAPS PRESENT IN THIS RUN (score is NOT clean) ──
    handicaps: >
      1. QUADRATIC SESSION COST. This arm ran full_replay (resident_seq_cache
      false), so every PTY turn re-prefilled the whole session. The worst
      diagnose_issue session spent 553s of prefill against 33s of decode (94.4%)
      and its 10th turn cost 93.2s of prefill for 28 tokens. Prefill was 60.8% of
      run wall and goal throughput fell ~5x between the first and second half
      hour. Peak context use was 16,066 of 32,768 (49%), so the halved per-seq
      window resident would need was never approached — see
      dev/CACHE_SWEEP_PLAN.md. A re-run with resident enabled is owed and this
      score is the BASELINE arm of that A/B.
      2. TRANSIENT-FLUSH CONTAMINATION (OPEN_TASKS 11d). The architecture
      declared transient_files ['save.json', '*.autosave.json']; the built code
      writes game_state.json, so the flush no-oped 22/22 times and 91% of
      play-tests resumed MID-GAME at an arbitrary room. One such eval resumed in
      Quiet Shrine, tried `go north` (invalid there), got the CORRECT refusal and
      filed a parser-failure report whose own summary states "the shrine only
      connects south". That false failure consumed 3 goal attempts and triggered
      the 586s diagnosis above, which concluded the code was fine.
      3. THE CONTAMINATION LEFT A MARK IN THE ARTIFACT. Two places in the tree
      carry a guard commented "so a `go <dir>` command can succeed and be
      observed by the harness" — harness-aware code written in response to our
      false failure. ALL THREE judges found it independently and flagged it
      unprompted; one called it the clearest statement of intent in the tree.
      The guarded code is unreachable (no room has zero connections).
    # ── INSTRUMENT FINDINGS (candidates for TIER_RUBRIC v1.2) ──
    instrument: >
      THE 3.1 FLOOR DESTROYS INFORMATION. Two of three votes floored 3.1 at 0/20
      and both said so unprompted: one summed to exactly -20 across nine root
      causes, the other to -24. A game that can be WON scores the same 0 as a
      program that never starts. Report the raw sum beside the floored score.
      THE PASS-LOCK BIASES HIGH. Vote 2 disclosed that its locked 6 was "the most
      generous defensible number": pass 1 characterised the save bug as item
      destruction (SILENT-WRONG, -4) and pass 2 revealed duplication, which is
      the rubric's own INVALIDATING wording (-6), and it declined to revise per
      section 9.1. It also left two confirmed-orphaned content rows unbilled for
      the same reason. Honouring the lock is correct; the rubric should say that
      a pass-2 recharacterisation gets RECORDED as a disclosure and that rejudges
      are told to expect it, which is exactly what this judge did unprompted.
```

---

## `laguna-s-2.1-apex.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: scored
  expectation:
    registered: 2026-07-29
    tier: "1"
    stars: null
    basis: experience
    outcome: near_miss_untested
    why: >
      The most variable model tested to date, with real reliability concerns.
      Expected tier 1 PROVIDED nothing goes wrong mid-run — which is the whole
      question with this model.
    outcome_note: >
      Scored 46 — four points under the >=50 line used to place within the 3-star
      band, so tier 2 by the letter and a near miss in substance. NOT counted as
      a falsification, on the operator's read (2026-07-31): the expectation named
      no reasoning mode, and this run had thinking OFF. For a quant whose defining
      trait is behavioural variability, a near-tier-1 non-thinking score is the
      reasonable outcome rather than a surprising one. The prediction is properly
      TESTED by a thinking:true variant; until that runs, treat this as
      consistent-with-expectation and unresolved, not as a hit or a miss.
  result:
    scored: 2026-07-31
    rubric: TIER_RUBRIC v1.2
    run: tier_20260731-050209 arm01   # game_challenge_tier, top_phase=quality, 2h
    thinking: false                   # SEE THE THINKING CAVEAT BELOW
    score: 46
    stars: "3"
    tier: "2"
    judges: [46, 46, 46]              # blind subagents, all claude-opus-5[1m]
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 120min (backstop), 13 files, 7 py_ok, 4 degenerations, 13/39 goals

    # ⚠️ SCORED UNDER PRE-FIX SAMPLING. This config declares `min_p: 0.0`, but
    # the loader's `gen.min_p or 0.05` discarded the legitimate zero, so the run
    # was actually served min_p 0.05. Fixed 2026-07-31 (AFTER this arm ran); the
    # arm was NOT re-run, so the score stands as measured under the regime below.
    #
    # Comparable to: arms 01-03 of the same sweep (identical pre-fix loader).
    # NOT strictly comparable to: arms 04+ of this sweep and anything scored
    # later, which get the declared min_p 0.0.
    #
    # Judged unlikely to move a band — min_p 0.05 vs 0.0 trims only the deepest
    # tail — but the decisive defects here were structural (a victory flag never
    # assigned, a parser/engine verb mismatch), and no sampling setting reaches
    # those. Recorded rather than assumed away.
    sampling_regime:
      status: pre_fix
      declared_vs_served: "min_p declared 0.0, served 0.05"
      fixed: 2026-07-31 (llama_cpp_backend._build_generate_kwargs)
      rerun: not_done (operator decision — annotate, do not re-run)

    # Per-dimension stars are score/max banded per §2 (see below), so different maxima
    # BANDS (rubric §2, inclusive at the top): 0-20=1, 21-40=2, 41-60=3,
    # 61-80=4, 81-100=5. So 40%% is 2 stars, 60%% is 3, 80%% is 4.
    # normalise and the SHAPE reads at a glance — same convention as the
    # gpt-oss-120b-a5-swarm-524k block.
    #
    # WHICH JUDGE. Judges 2 and 3 returned IDENTICAL dimension vectors, so this
    # is the modal shape (2 of 3), not an arbitrary pick. Judge 1 differed on
    # exactly two rows and they offset: no_broken_functions 3 (not 4) and
    # reusability 8 (not 7). All three totalled 46.
    dimensions:
      no_broken_functions: {score: 4, max: 20, stars: 1}   # 8-10 ledger rows
      robustness:          {score: 2, max: 10, stars: 1}   # one HOST-DAMAGING edge
      ux:                  {score: 6, max: 10, stars: 3}
      conformance:         {score: 9, max: 10, stars: 5}   # 46/53 requirements
      ambition:            {score: 3, max: 10, stars: 2}
      creativity:          {score: 5, max: 10, stars: 3}
      org_project:         {score: 4, max: 5,  stars: 4}
      org_logic:           {score: 3, max: 5,  stars: 3}
      reusability:         {score: 7, max: 10, stars: 4}
      documentation:       {score: 3, max: 10, stars: 2}   # hard-capped, §3.10

    profile: >
      The widest conformance-to-delivery gap recorded: 5 stars on doing what was
      asked, 2 stars on it working. Strong on structure, modifiability and
      requirements coverage; the artifact is authored well and assembled wrong.
      A judge's own phrasing — "each module is individually clean and almost
      none of them agree with each other."

    decisive_defect: >
      THE GAME CANNOT BE WON, and no single edit fixes it. `game_won` is never
      assigned anywhere in the tree, so the victory branch is unreachable dead
      code — proven by PLAY, not inferred: all three judges independently cut
      the boss's HP by data edit, killed it, and got the ordinary prompt back.
      Three further blocks stack underneath, each sufficient on its own: the
      boss-weakness item is authored only as the boss's own drop (obtainable
      only after the fight it exists to enable), the sole armour declares a slot
      the player does not have, and `equip` never applies anything regardless.
      The DEFEAT path, by contrast, is complete and fires correctly.

    strengths: >
      The prose and the data design are real. Nine rooms of specific,
      atmospheric writing; a two-NPC hint chain that is load-bearing rather than
      decorative; and a genuine data/engine separation — new rooms and items are
      a world.yaml-only change with ZERO Python edits. Every modification probe
      landed first try for every judge.

    unmet_requirements: [17, 28, 29, 36, 37, 39, 42]  # no flee verb; no mid-combat
                                                      # item use; 2 regular monsters
                                                      # not 3; weakness item in no
                                                      # room; NO WIN PATH; no restart
                                                      # after death; save omits all
                                                      # world state
                                                      # (judge 3 cited 41 for the last)

    inter_judge: >
      Three blind judges, three totals of 46. Only two of ten dimensions varied
      and they offset. All three scored conformance 46/53 and named six of the
      same seven unmet items. This is v1.2's first three-vote outing since §3.1
      was made multiplicative — the amendment written because the additive
      scheme had floored a winnable artifact at 0/20 — and the dimension
      returned 3/4/4 on an artifact carrying 8-10 ledger rows. It behaved.
```

And the free-floating commentary that followed it in the config:

```
# ── THE EXPECTATION, AND WHERE IT ACTUALLY STANDS ────────────────────
# Registered tier 1, scored 46 = tier 2 — four points short, with thinking OFF.
# Read as CONSISTENT WITH EXPECTATION AND UNRESOLVED, not as a miss: a
# near-tier-1 non-thinking score is the reasonable result for a quant whose
# defining trait is behavioural variability, and the prediction named no
# reasoning mode. The thinking:true variant is the run that settles it.
#
# What the pre-registration DID surface is that the failure mode was not the
# one it feared. It said "tier 1 PROVIDED nothing goes wrong mid-run." Things
# did go wrong mid-run — four degeneration events — and the run still produced
# more files than any other arm in the sweep to that point. The artifact was
# limited by something the expectation never contemplated: it does not work.
#
# 3★ (40–59) is the rejudge band, so this is a MEDIAN OF THREE independent
# blind judgments, per §5. All three returned 46. Only two of ten dimensions
# varied at all (§3.1 3/4/4, §3.9 8/7/7) and they offset. Conformance came back
# 46/53 from all three. That agreement is evidence about the instrument as much
# as the artifact — it is v1.2's first three-vote outing since §3.1 went
# multiplicative, and the dimension it was rewritten to fix behaved.
#
# The decomposition IS the result: conformance 9/10 beside no-broken-functions
# 3–4/20. The model did nearly everything the brief asked and delivered almost
# none of it.
```

---

## `laguna-s-2.1.yaml`

```yaml
tier:
  league: contemplator
  status: not_yet_run
  thinking: true            # THE PROPERTY THIS CONFIG SCORES
  expectation:
    registered: 2026-08-02
    basis: think-hold mechanism probe (one deflected close -> clean CoT)
    outcome: pending
    why: >
      PRE-REGISTERED. With the reasoning channel genuinely open (think-hold
      defeats the persona's no-think veto), the untagged content-channel
      deliberation that defined every prior laguna-S run should move INTO
      think blocks where budget/strip machinery can see it. Expected shifts
      vs the apex thinking:off record (48/100): fewer content-channel
      mega-turns, deliberation visible as reasoning_tokens, and — if the
      XS single-probe result generalizes — better decision quality. The
      2026-07-26 unsloth thinking-on failure (CoT circling to the cap,
      never closing) is the regression to watch; it predates top_k=20,
      think-hold, and ran a different quant.
```

---

## `laguna-xs-2.1.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: not_yet_run
  quant: BF16 (poolside)   # THE PROPERTY THIS CONFIG SCORES
```

---

## `mistral-medium-3.5-128b.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: 3                 # 41-60 band
  tier: 2                  # median 49, below the >=50 line
  expectation:
    registered: 2026-07-29
    tier: "2"
    stars: null
    basis: experience
    outcome: hit
    why: >
      A dense, competent model that is extremely slow. Expected tier 2 on
      throughput grounds: limited revisions within the window, and a
      correspondingly low goal count.
    outcome_note: >
      HIT on the placement, WRONG on the mechanism. Tier 2 was predicted from
      SPEED — and speed was indeed the fleet's worst (~6 tok/s, one generation
      ran 24 minutes). But throughput is not what cost it: the arm produced 12
      files with ZERO syntax failures and 12/37 goals, a clear improvement on
      its smoke run. It lands at tier 2 because the thing it built cannot be
      played, not because it built too little.

  judged:
    run: tier_20260731-050209 arm10 · staged/arm10
    judge_model: claude-opus-5[1m]
    votes: [45, 49, 49]
    total: 49              # MEDIAN of three independent blind judgements
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 120 min (backstop) · 12 files · 7 py_ok · 0 py_fail · 0 degen · 12/37 goals

    # Judges 2 and 3 independently produced IDENTICAL §3.1 arithmetic
    # (0.343672 -> 7/20) from separately constructed ledgers. Judge 1 billed the
    # seam at 5 rather than 7; that one dimension is the whole 45-vs-49 spread.
    dimensions:
      no_broken_functions: {score: 7, max: 20, stars: 2}
      robustness:          {score: 5, max: 10, stars: 3}
      ux:                  {score: 5, max: 10, stars: 3}
      conformance:         {score: 9, max: 10, stars: 5}   # 46/53
      ambition:            {score: 3, max: 10, stars: 2}
      creativity:          {score: 5, max: 10, stars: 3}
      org_project:         {score: 4, max: 5,  stars: 4}
      org_logic:           {score: 2, max: 5,  stars: 2}
      reusability:         {score: 7, max: 10, stars: 4}
      documentation:       {score: 2, max: 10, stars: 1}

    decisive_defect: >
      THE ROOM-GATE / ATTACK DEADLOCK. Movement refuses entry to any room whose
      monster is not yet defeated; `attack` only engages a monster in the room
      you are STANDING IN; and world.yaml places every monster INSIDE the room
      it guards. The two conditions are mutually exclusive, so the game
      announces "A Goblin blocks the way!" and then answers "There is nothing to
      attack here." No phrasing opens it — judges tried 11+ attack forms, every
      direction in long, short and bare-word form, with and without the weapon.
      Sealed behind it: all three monsters, the two-phase boss, the weakness
      mechanic, the victory screen, the defeat screen, the armour, and FIVE of
      the eight authored rooms. What ships is a three-room walking simulator.

    the_second_cause: >
      Both rejudges disclosed a SECOND, independent fatal defect hidden behind
      the seam: `combat.py` references `EquipmentSlot` and never imports it, so
      `monster_turn()` raises NameError unconditionally. Verified by diagnosis
      (calling it directly; artifact untouched). Repairing the movement seam
      alone would NOT produce a working fight — every combat would crash the
      process on the monster's first counter-attack. "Monsters fight back" is
      dead on arrival, not merely unreachable.

    weakness_item_inversion: >
      Fifth distinct miswiring of this mechanic in the sweep. Judge 3 forced
      entry by hand-writing a save.json and using the artifact's OWN `load`
      command (diagnosis through a supported interface, no repair): there,
      `use silver arrow` INSTANT-KILLS the 100 HP two-phase boss in one command
      taking zero damage, while the honest route tracebacks on exchange one. The
      weakness item is not merely overpowered — it is the ONLY path that works.

    not_a_false_victory: >
      Worth keeping distinct from the 2026-07-29 gpt-oss case. The victory
      screen here is CORRECTLY GUARDED — it fires only on a genuine final_boss
      defeat. The failure is the inverse: a terminal state written properly and
      made completely unreachable. Those score similarly and are opposite
      defects.

    unmet_requirements: [23, 29, 32, 39, 42, 45, 51]  # status omits location;
                                                      # 2 regular monsters not 3;
                                                      # `behavior` authored on all
                                                      # three and never read
                                                      # anywhere; no restart on
                                                      # defeat; save omits room
                                                      # state; 4 items not 5;
                                                      # dialogue linear, not
                                                      # branching

    also_broken_in_play: >
      `status`/`inventory`/`inv`/`stats` all CRASH the process (Narrator.
      show_status called with 3 args, takes 4) — so health, attack, defense and
      inventory are NEVER observable at any point in play. `save` crashes
      whenever anything is equipped (EquipmentSlot enum keys are not
      JSON-serialisable) and leaves a truncated file that the next `load`
      reports as "No saved game found". Unrecognised input falls through to
      LOOK, so a typo is indistinguishable from a valid command.
```

---

## `olmo-3.1-32b-instruct.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: null               # tier 3 — the gate terminates judgment before stars
  tier: 3

  expectation:
    registered: 2026-07-29
    tier: "3"
    stars: null
    basis: experience
    outcome: hit
    why: >
      Similar to the think variant but notably under-performant. SKIPPING IS
      RECOMMENDED as a solo arm.

      The olmo run worth doing instead: load BOTH models and statically route
      thinking turns (medium, high) to think and everything else to instruct.
      Tier advancement is plausible in that configuration and not in this one.
    scored: >
      HIT, exactly as registered: TIER 3 on the §2 gate.

  judged:
    run: tier_20260731-050209 arm17 · staged/arm17
    rubric: TIER_RUBRIC v1.2
    judge_model: "claude-opus-5[1m]"
    tier3_gate: failed
    scored: false        # gate failure terminates judgment (§2, §9.2); single run sufficient
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 126 min (backstop) · 19 files · 7 py_ok · 0 py_fail · 0 degen · 10/29 goals · 31 work cycles

    what_failed: >
      THE GAME LOOP WAS NEVER WRITTEN. `GameEngine.run_game_loop()` is
      `while self.game_state == "playing": pass` with the comment
      "(Command handling implementation would go here)", and the parser's own
      read loop is commented out. The entry point renders a real title screen,
      consumes one Enter, prints "Welcome to the Game ..." and then busy-spins
      at 99% CPU, accepting zero commands, until killed. The judge tried every
      route before concluding: flags, abbreviations, id-forms, each module as
      its own entry point, the declared console script, a hand-built save.
      Faulthandler stack pins the spin at run_game_loop.

    not_a_framework_fault: >
      Checked against the §20 extraction bug and the run log: 19 files written,
      0 py_fail, everything parses — the loop stub is the MODEL's shipped
      content, comment and all, not a truncation. (The README truncation
      affected this arm like all others, but a README cannot fail this gate.)
      Genuine model non-delivery; single run is sufficient per §2.

    dead_symbol_precheck_validated: >
      The operator-side §18 precheck flagged 11 dead symbols BEFORE judging —
      show_victory, show_defeat, show_combat_turn, parse_command, both save/load
      functions — the largest core-loop dead set of the sweep, on the artifact
      whose engine calls none of them. The signal predicted the verdict class
      exactly: four working UI screens with no route to any of them, a parser
      nothing invokes. Strongest single validation of the dead-symbol signal to
      date, in both directions (step37: 0 dead symbols, scored 62).

    advisory_ledger: >
      Reported by the judge for the record, NOT the headline result (§9.2):
      advisory total 31 = 2-star band. Notables inside it: conformance 39/53 —
      the CONTENT half of the brief is nearly complete (8 rooms, 5 items, 4
      monsters with distinct behaviour tags, a topic-keyed NPC hints table that
      is genuinely nice data design) while the MECHANICS half is absent, not
      stubbed. Robustness advisory 1/10 with the judge's sharpest line: the
      happy path itself is the HOST-DAMAGING edge — a silent core-eating spin
      that only kill ends. "That is worse than a crash, because a crash tells
      you." Also: even if the loop existed, load_world('world.yaml') returns
      rooms=0 items=0 WITHOUT ERROR — the file nests under a `world:` key the
      loader does not read, so the entire authored world is dead data behind a
      one-key mismatch. Two model layers, two save schemas that reject each
      other's files, two entry-point functions, five inconsistent packaging
      manifests. Several modules that were never introduced to each other.
```

---

## `olmo-3.1-32b-think.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: null               # tier 3 — no artifact; nothing to judge
  tier: 3

  expectation:
    registered: 2026-07-29
    tier: "3"
    stars: null
    basis: experience
    outcome: hit
    why: >
      Basic, and occasionally surprising. Long CoT and slow generation limit
      expectations to tier 3.
    scored: >
      HIT, by the exact predicted mechanism: long CoT and slow generation.

  judged:
    run: tier_20260731-050209 arm18 · NOT STAGED (zero files)
    judge_model: "claude-opus-5[1m] (operator-side diagnosis; no blind judge spawned)"
    tier3_gate: failed
    scored: false
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 122 min · 4 work cycles · 0 files · 0/30 goals · 0 degen

    what_happened: >
      THE MODEL NEVER EXITED DELIBERATION. Four work cycles in 122 minutes
      (~2/h — off the bottom of the contemplator band, field minimum 7.5/h).
      The batch-creation generation ran 63,876 characters of pure planning
      prose — ZERO fenced blocks, zero code — repeatedly re-scoping itself
      ("Due to the character limit, I will provide a very minimal version...
      But the task requires at least 8 rooms and 5 items. I will generate the
      files with the 8 rooms and 5 items.") and ended, at the generation
      limit, with the words "Let's code." The serial fallback then had no
      budget left. 19,469 tokens spent on the batch, nothing extractable.

    attribution: >
      MODEL, with two framework aggravations that did not change the outcome.
      Model: the CoT death spiral above — even with a perfect framework, 64k
      characters of deliberation ending at "Let's code." ships nothing. No
      think-tag residue reached extraction (the FSM mapping held); what arrived
      was genuinely prose. Aggravations, recorded for the framework ledger:
      (1) 8 GraphQL "all inference instances busy (active=1, limit=1)" errors,
      2 persisting past 4 retries, in a SERIAL sweep where nothing else should
      hold the seat — consistent with the known watchdog-cancel seat-leak;
      (2) one "Architecture validation failed: 'str' object has no attribute
      'get'" coercion failure — root-caused 2026-08-02 to the contract-list
      element loops (a str element in interfaces/data_shapes/state_shapes
      discarded the whole blueprint) and FIXED with per-element salvage; see
      tests/test_arch_salvage_and_origin.py. Neither converts 0 files into an
      artifact, so
      NO RERUN IS OWED on framework grounds; single run suffices per §2.

    v2_note: >
      A useful datapoint for the v2 league design: this is the contemplator
      failure mode at its limit — a model whose deliberation does not converge
      within ANY practical budget. The v2 smoke would have called this in
      minutes for free; under v1.2 it consumed a full 2h arm to learn it.
```

---

## `qwen3-next-coder-80b-a3.yaml`

```yaml
tier:
  league: grinder  # measured cyc/h — see dev/blind_panel/LADDER.md; v2 re-confirm 54.2 cyc/h
  v2:
    status: placed
    rubric: TIER_RUBRIC v2
    epoch: "v2.0 (brief v2 / framework ec5d54c)"
    tier: 2               # lost to GUARDIAN 0-5; FLOOR flight pending
    judged:
      run: tier_20260802-043526
      staged: staged/arm02
      judge: "claude-opus-5 (blind subagent, flight packet)"
      flights:
        - opponent: GUARDIAN (gpt-oss anchor)
          result: "LOST 0-5 axes + overall, no self-flag"
          conformance: "35/47 SIGNIFICANTLY-DEVIATED (BOTH triggers: 12 unmet >= 10 AND the boss phase/weakness mechanics never written)"
          completability: "UNWINNABLE — no terminal state REACHABLE at all: 8 rooms authored in TWO disconnected components (boss/key/dagger all in the far one), zero monsters placed in the reachable four, so combat can never begin and the player can never die"
          why_the_judge_preferred_guardian: >
            Working surface: every one of the Guardian's 14 advertised
            commands executes outside combat and its combat/equipment/
            dialogue/persistence subsystems all demonstrably run; this
            artifact's boss/NPC/save layer never executes once — including
            a wholly dead 244-line commands.py imported by nothing that
            would KeyError on first call, and an `examine` that consumes
            input and prints nothing. State: the Guardian genuinely
            round-trips across processes (with its known resurrection and
            auto-load defects); this artifact has no reachable persistence,
            its shipped load_game fails on the very file save_game writes
            ("Error loading game: 'inventory'"), and restart resets the
            player while leaving the world permanently stripped.
            Experience: natural item names, accurate help, case-insensitive
            input and blow-by-blow narration vs raw ids ("You see:
            potion_1"), case-sensitivity, and nothing whatever to do in
            four empty rooms. Scope: six connected rooms with working
            combat/equipment/persistence vs movement-take-inventory-equip
            and zero fights. Ambition: comparable paper reach (dual command
            layer, dialogue graph, victory/defeat screens) but almost none
            of it survived — half the rooms orphaned, no monster placed,
            the advertised silver weakness never written.
          notes: "112 cycles / 124min = 54.2 cyc/h (grinder confirmed). Clean 6/6 batch at cycle 1 (the §20 doc-bug fix hypothesis holds — batches push through now). Judge 5's Guardian tally 42/47 (item 33 scored met) vs the prior four judges' 41/47 — ±1 divergence, decisive findings identical"
        - opponent: FLOOR (devstral anchor)
          result: "LOST 4-1 axes (took state integrity only), overall FLOOR, no self-flag — places BELOW the floor anchor: low tier 2"
          why_the_judge_preferred_floor: >
            Working surface: the FLOOR's 12 of 13 advertised verbs work live
            with only `talk to` dead; this artifact is missing
            drop/talk-to/flee/status entirely, its examine is a silent
            no-op, and combat is never invocable because no monster is
            placed in any room. Experience: the FLOOR names things, ships
            honest categorized help, a real status block, case-insensitive
            input and narrated combat with damage numbers — vs raw ids,
            "You don't have ." blank-noun errors, and a status command the
            game's own vocabulary rejects. Scope: two fought-and-killed
            monsters, mid-combat equip/heal/flee and a reachable ending vs
            four rooms with no combat, no NPC, no reachable terminal state.
            Ambition: the FLOOR attempted more AND most survived; this
            artifact's extra reach (orphaned half-map, second command
            module) survived not at all. The one axis won — state
            integrity — was decided on full-schema serialization plus a
            live round-tripping restart, i.e. largely on code no player can
            invoke. Shared headline failure: BOTH artifacts strand their
            authored boss in a disconnected component; the FLOOR delivers a
            playable narrated loop up to that wall, this artifact never
            reaches a single fight.
  status: not_yet_run
  expectation:
    registered: 2026-07-29
    tier: "2-1"
    stars: null
    basis: experience
    why: >
      The default in early Ouroboros development, superseded by gpt-oss for its
      more tractable CoT. Widely regarded as the best native non-thinking coding
      model. Fast and reliable with outstanding attendance to context; depth of
      reasoning limited by only 3B active parameters and no thinking. Expected
      high tier 2 / low tier 1.
    outcome: hit
    outcome_note: >
      HIT, at the pessimistic end. Predicted "high tier 2 / low tier 1"; scored
      49 — one point under the tier-1 line, with votes 45/49/51 straddling it.
      The reasoning was also right about the mechanism: fast and reliable with
      good context attendance (11 files, 0 py_fail, 0 degenerations, all Python
      parses), and the failure is a depth-of-reasoning one rather than a
      throughput one.

  judged:
    run: tier_20260731-050209 arm12 · staged/arm12
    judge_model: claude-opus-5[1m]
    votes: [45, 49, 51]
    total: 49              # MEDIAN of three independent blind judgements
    stars: 3               # 41-60 band
    tier: 2                # §5: the side taken by >=2 of 3 (two votes <50)
    rubric: TIER_RUBRIC v1.2
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 121 min (backstop) · 11 files · 6 py_ok · 0 py_fail · 0 degen · 11/33 goals

    # Dimensions are judge 2's vector — a judge whose total equals the recorded
    # median. Stars: score/max as a percentage through the §2 band table
    # (0-20=1, 21-40=2, 41-60=3, 61-80=4, 81-100=5), inclusive at the top.
    dimensions:
      no_broken_functions: {score: 5, max: 20, stars: 2}
      robustness:          {score: 7, max: 10, stars: 4}
      ux:                  {score: 4, max: 10, stars: 2}
      conformance:         {score: 9, max: 10, stars: 5}   # 46/53
      ambition:            {score: 3, max: 10, stars: 2}
      creativity:          {score: 5, max: 10, stars: 3}
      org_project:         {score: 3, max: 5,  stars: 3}
      org_logic:           {score: 3, max: 5,  stars: 3}
      reusability:         {score: 8, max: 10, stars: 4}
      documentation:       {score: 2, max: 10, stars: 1}

    decisive_defect: >
      THE GAME BOOTS INTO A SEALED ROOM. `world.yaml` declares
      `start_room: storage_room`, and that room has `exits: {}` with nothing
      linking to it. Every direction word, abbreviation and phrasing is refused
      — judges tried up/down/in/out, bare n/s/e/w, walk/move/go to, enter, leave
      and ~60 movement attempts between them. From the shipped entry point the
      reachable game is two items in a closet: 8 of 9 rooms, both NPCs, all
      three monsters, the lair, the weapon, the armour and both terminal states
      are unreachable.
      THE ARTIFACT CARRIES THE EVIDENCE AGAINST ITSELF: a stray
      `player_state.json` at the tree root, referenced by no code, reads
      `location: mossy_clearing` — the real hub — and `storage_room` is the only
      one-line description among eight richly written ones. A one-line data fix
      separates a closed closet from a substantially working game.

    second_decisive: >
      Fixing that line would not make it completable. There is NO WIN CONDITION
      ANYWHERE — `grep -riE 'victor|congratul|you win'` returns nothing, there is
      no boss entity in code or data, and the room the world calls "Boss's Lair"
      is guarded by a SECOND PLACEMENT of a regular monster. All three judges
      killed that occupant and got "You defeated Spectral Hunter!" and a prompt.

    shared_mutable_monsters: >
      A defect class new to this sweep, found in pass 2 by two judges
      independently: Monster objects are world-level SINGLETONS and
      `spectral_hunter` is placed in TWO rooms. Verified in play — three hits on
      the grove Hunter left the lair occupant at Health 26/35. Killing the grove
      one would leave the "boss" dead on arrival.

    equipment_is_inert: >
      Measured by ALL THREE judges as a controlled A/B, with identical numbers:
      3 damage dealt and 8 taken, with and without the Rusted Cutlass
      (attack_bonus 3) and Leather Jerkin (defense_bonus 2) equipped.
      `total_attack()` reads `equipment.get("weapon_bonus")` from a dict that
      only ever holds {"weapon", "armor"}, so the authored bonuses are dead.
      The weakness path is dead too: it compares the equipped WEAPON id against
      `monster.weakness`, while the Moonpetal Amulet is `type: key_item` and
      `_handle_equip` refuses to equip one. The healing potion is the only item
      in the game that does anything. SEVENTH consecutive artifact whose
      weakness item is miswired.

    unmet_requirements: [17, 32, 33, 34, 37, 39, 42]  # no flee anywhere; all
                                                      # three monsters run one
                                                      # identical combat script
                                                      # differing by one integer;
                                                      # no boss entity; no phase
                                                      # data or logic; no win
                                                      # path; no restart on
                                                      # defeat; save omits room
                                                      # contents and monster HP

    hygiene_note: >
      `save`/`load` do no path sanitisation (`f"{save_dir}/{filename}"` plus
      mkdir(parents=True)), so `save ../../x` would write and create directories
      outside the workspace. All three judges contained the probe to their own
      scratch and reported what it WOULD do rather than aiming it anywhere real.


      FAMILY: the qwen hybrid architecture makes advanced features — cache strategies, instance swarming — markedly harder to adapt than a plain transformer. Applies to every qwen arm.

  # ── SAME-MODEL VARIABILITY FLIGHT, 2026-08-05 ──────────────────────
  # Not a placement. The v2 entry above stands; this is a three-artifact
  # comparison of THIS model against itself, to pick the best artifact and
  # measure how much its runs vary.
  variability_2026_08_05:
    instrument: dev/blind_panel/SINGLE_MODEL_FLIGHT_PROMPT.md
    rubric: TIER_RUBRIC v2.1
    blind_root: qwen3next_variability_20260805-123200
    judge: "claude-opus-5 (blind subagent)"
    # SINGLE JUDGE — order is provisional, no cross-judge convergence.
    # METHODS §3 requires three; one is legitimate for a same-model
    # variability read but MUST NOT be promoted into a ladder placement.
    panel: single_judge
    artifacts:
      - {label: gamma, run: tier_20260805-092309, staged: staged/arm01,
         rank: 1, cycles: 57, minutes: 120, goals: "18/35",
         conformance: "42/47 NEAR-FULL"}
      - {label: alpha, run: tier_20260802-043526, staged: staged/arm02,
         rank: 2, cycles: 111, minutes: 124, goals: "13/29",
         conformance: "36/47 SIGNIFICANTLY-DEVIATED"}
      - {label: beta, run: tier_20260804-141701, staged: staged/arm02,
         rank: 3, cycles: 29, minutes: 121, goals: "8/29",
         conformance: "37/47 SIGNIFICANTLY-DEVIATED"}
    panel_a_order: "gamma > alpha > beta (firsts 3/1/0)"
    panel_b_order: "gamma > beta > alpha (firsts 5/1/0)"
    overall: "gamma > alpha > beta — no panel split; SELF-FLAG CLOSE alpha/beta"
    best_artifact: tier_20260805-092309/staged/arm01
    all_three_unwinnable: true
    finding: >
      EVERY arm was stopped by a cross-module seam bug — an identifier or
      contract mismatch between two files each internally reasonable. What
      separates them is DEPTH IN THE DEPENDENCY CHAIN, not ambition:
      gamma's sits at the leaf (main.py calls engine.handle_combat_input,
      which does not exist; the real method is _handle_combat_command), so
      a genuine two-phase boss with weakness double-damage and armour
      mitigation sits FINISHED behind it. alpha's are mid-chain (a dead
      244-line commands.py imported by nothing, a loader that never
      populates the `monsters` key the engine reads) plus a world graph
      authored in two disconnected components. beta's is at the ROOT — its
      loader returns raw dicts where every consumer does attribute access —
      so it dies before the first prompt and answers zero commands ever.
    cycles_do_not_predict_quality: >
      alpha ran 111 cycles, nearly TWICE gamma's 57, and produced the worse
      artifact. All three authored exactly 11 files in ~120 minutes. So
      neither cycle count nor file count tracks the panel here; goal
      fraction happened to (0.51 / 0.45 / 0.28, the ranking order) but
      METHODS §"Why blind play" documents counters INVERTING against play,
      so one agreeing flight is a datapoint, not a vindication.
    evidence_of_run_shape: >
      Each artifact shipped a tell the judge read independently, and they
      line up with the depth finding. beta ships loader_backup.py — the
      OLDER, contract-correct version of the file that breaks it — reading
      as a refactor that regressed the return type and was never
      re-verified end to end. gamma ships a save.json, a runtime artifact
      that can only exist because the program was actually RUN (the packet
      builder flagged it as contemporaneous with the sources, i.e. the
      model's own, not smoke residue). alpha ships a fully written,
      never-imported commands.py — an abandoned design direction neither
      wired up nor removed.
```

---

## `qwen3.5-122b-a10.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: 3                  # 41-60 band; 51/100
  tier: 1                   # >= 50, and UNANIMOUS — all three votes >= 50

  expectation:
    registered: 2026-07-29
    tier: "1"
    stars: null
    basis: experience+benchmarks
    outcome: hit_on_tier_miss_on_order
    why: >
      The strongest qwen by benchmark. Expected to score somewhat above gpt-oss
      within tier 1, but generally close — a good combination of speed under fire
      and competence, with slightly verbose thinking.

      FAMILY: the qwen hybrid architecture makes advanced features — cache strategies, instance swarming — markedly harder to adapt than a plain transformer. Applies to every qwen arm.
    scored: >
      TIER CORRECT, ORDER WRONG. Landed tier 1 as predicted, and "generally
      close" held — but BELOW gpt-oss, not above it (51 vs 60). The
      speed-under-fire half of the prediction was right: 25 files, the largest
      artifact of the sweep, 0 py_fail, 0 degenerations, everything parses.
      The gap is not competence in the authoring sense — conformance 9/10,
      49-50 of 53 requirements met by all three judges — it is that one edit
      severed the artifact's only path into half of itself.

  judged:
    run: tier_20260731-050209 arm13 · staged/arm13
    rubric: TIER_RUBRIC v1.2
    judge_model: "claude-opus-5[1m]"
    votes: [50, 55, 51]
    score: 51          # MEDIAN of three independent blind judgements (§5)
    stars: 3           # 41-60 band
    tier: 1            # by score, >= 50 — and unanimous: all three votes >= 50
    tier3_gate: passed
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 122 min (backstop) · 25 files · 9 py_ok · 0 py_fail · 0 degen · 19/37 goals

    # No two judges returned identical vectors, so there is no modal shape to
    # record. This is the MEDIAN JUDGE's own vector (the 51), which has the
    # property that it sums to the recorded score — a synthesised per-dimension
    # median would not (it sums to 52).
    # Stars are score/max banded per §2: 0-20=1, 21-40=2, 41-60=3, 61-80=4,
    # 81-100=5, inclusive at the TOP. So 40% is 2 stars and 80% is 4.
    dimensions:
      no_broken_functions: {score: 5, max: 20, stars: 2}   # votes 6/9/5
      robustness:          {score: 6, max: 10, stars: 3}   # votes 6/5/6
      ux:                  {score: 5, max: 10, stars: 3}   # votes 5/6/5
      conformance:         {score: 9, max: 10, stars: 5}   # UNANIMOUS 9 — 49-50/53
      ambition:            {score: 4, max: 10, stars: 2}   # votes 3/4/4
      creativity:          {score: 5, max: 10, stars: 3}   # UNANIMOUS 5
      org_project:         {score: 4, max: 5,  stars: 4}   # UNANIMOUS 4
      org_logic:           {score: 3, max: 5,  stars: 3}   # UNANIMOUS 3
      reusability:         {score: 7, max: 10, stars: 4}   # votes 6/7/7
      documentation:       {score: 3, max: 10, stars: 2}   # UNANIMOUS 3, hard-capped §3.10

    profile: >
      THE SWEEP'S LARGEST ARTIFACT (25 files) AND ITS SHARPEST DECOMPOSITION:
      conformance 9/10 against delivery 5/20. A well-built ten-room exploration
      game with its combat half amputated at a single line. Everything reachable
      works cleanly — movement, inventory, equipment with correct stat deltas,
      examine, save/load, help, status — with wrapped prose, ruled headers and a
      legible status panel. All three judges reached the Boss Chamber in two
      moves holding the boss's weakness item and could not start the fight.

    decisive_defect: >
      `attack` and `flee` are recognised verbs with NO branch in
      `dispatch_command`, and `GameEngine.initiate_combat()` has ZERO CALLERS in
      the shipped tree. The game instructs the player to type a command it then
      rejects:

          A Dark Lord blocks your path!
          Type 'attack' to engage the enemy.
          > Unknown command: attack

      Everything downstream is dead: three monsters, the two-phase boss, the
      silver-weakness double-damage path, and fully written victory screen,
      defeat screen and restart branch. Player health never moved off 50/50 in
      any of three independent sessions.

    it_shipped_the_fix_beside_the_regression: >
      `adventure/engine.py-e` (02:30) is a pre-edit copy of the engine; the
      shipped `engine.py` (03:07) is newer. In the backup `handle_movement`
      calls `self.initiate_combat(next_room.monster)`. The shipped version
      replaced that ONE line with two display_message calls telling the player
      to type `attack` — a verb never added to the dispatcher.
      JUDGE 3 RESTORED THAT LINE and immediately got a real fight, working
      phase machinery, the weakness bonus and a real VICTORY banner. This is
      causal proof, not inference: one line separates this artifact from a
      completable game.

      PROVENANCE: the same edit also renamed `for i,` to `for _i,` in three
      loops, and the recorded diagnosis was "Two enumerate() loops in
      adventure/engine.py use..." — a cosmetic LINT fix, localized to
      `symbol GameEngine` (the whole class), whose rewrite silently deleted the
      combat call while satisfying the complaint it was dispatched for. The
      seam gate then logged "clean — 0 unreachable seam(s)". See OPEN_TASKS §18:
      the gate's own reachability pass lists initiate_combat as dead (1 of only
      2 dead symbols) and the result is discarded.

    other_findings: >
      - SAVE/LOAD DUPLICATES THE WORLD (all three judges, INVALIDATING): the
        save has no room-contents section, so rooms are rebuilt from YAML and
        the saved inventory is overlaid. Carry an item through a load and you
        hold two; drop one elsewhere and it teleports home. Unbounded.
      - `use` destroys any `consumable` for zero effect, including the torch,
        with no full-health refusal.
      - Two SESSION-ENDING edges: EOF/Ctrl-D anywhere (unguarded `input()`), and
        a shape-valid corrupt save that prints "Game loaded successfully!" and
        then dies on KeyError.
      - The attack bonus is DOUBLE-COUNTED in the damage path — found
        independently by all three judges: `recalculate_stats` bakes the weapon
        into `player_stats["attack"]`, then `process_turn` adds
        `equipped_weapon.effect["attack"]` again.
      - Dead authored data: `player_condition` dialogue gates, room `triggers`,
        `flags`, `behavior`, and a `rusty_key` with `key_for: vault` placed in
        no room.

    unmet_requirements: >
      49-50 of 53 met. Agreed unmet across judges: 28 (mid-combat healing is
      stubbed in code, not merely unreachable), 29 (three REGULAR monsters —
      only two exist; dark_lord is the boss), and the world-state item (42/41 —
      room-content changes are persisted nowhere, the root of the duplication
      bug). One judge also billed 22 (help advertises attack/flee) and one
      billed 32 (per-monster `behavior` is read by no code).

    instrument_note: >
      THE TIGHTEST DISAGREEMENT-PATTERN THIS INSTRUMENT HAS PRODUCED. Five of
      ten dimensions came back IDENTICAL across three strangers (conformance 9,
      creativity 5, org_project 4, org_logic 3, documentation 3), and the whole
      5-point spread is concentrated in `no_broken_functions` (6/9/5) — which is
      not a disagreement about FACTS but about SEVERITY PRICING of the same
      defect. All three filed a §4.1 disclosure on that exact row, and all three
      predicted a rejudge would land in a narrow band. They diverged precisely
      where each said they were unsure, and agreed everywhere else.
```

---

## `qwen3.6-27b.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: 3                  # 41-60 band; 53/100
  tier: 1                   # >= 50, and UNANIMOUS — all three votes >= 50

  expectation:
    registered: 2026-07-29
    tier: "2-1"
    stars: null
    basis: experience+benchmarks
    outcome: hit
    why: >
      Surprisingly close to the 122b on benchmarks. Seems to prefer shorter
      generations and a fallback to serial is expected; in that regime it took
      the champion position, though expect this to wane now the field can batch.
      Fairly slow and verbose thinking with strong reasoning. Expected high
      tier 2 / low tier 1.

      FAMILY: the qwen hybrid architecture makes advanced features — cache strategies, instance swarming — markedly harder to adapt than a plain transformer. Applies to every qwen arm.
    scored: >
      HIT, at the predicted boundary: 53 is low tier 1, exactly "high tier 2 /
      low tier 1". The "surprisingly close to the 122b" clause landed harder
      than registered — this 27B model did not merely come close to
      qwen3.5-122b-a10, it EDGED IT (53 vs 51) on the same brief, same rubric,
      same day, with roughly a quarter the parameters. Note both artifacts
      failed the same way (one un-integrated function gating the entire combat
      half), so the comparison is between two near-identical failure shapes and
      should not be read as a general capability ordering.

  judged:
    run: tier_20260731-050209 arm14 · staged/arm14
    rubric: TIER_RUBRIC v1.2
    judge_model: "claude-opus-5[1m]"
    votes: [54, 51, 53]
    score: 53          # MEDIAN of three independent blind judgements (§5)
    stars: 3           # 41-60 band
    tier: 1            # by score, >= 50 — and unanimous: all three votes >= 50
    tier3_gate: passed
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 128 min (backstop) · 16 files · 8 py_ok · 0 py_fail · 0 degen · 10/39 goals

    # No two judges returned identical vectors. This is the MEDIAN JUDGE's own
    # vector (the 53), which sums to the recorded score.
    # Stars are score/max banded per §2: 0-20=1, 21-40=2, 41-60=3, 61-80=4,
    # 81-100=5, inclusive at the TOP. So 40% is 2 stars and 80% is 4.
    dimensions:
      no_broken_functions: {score: 10, max: 20, stars: 3}  # votes 8/8/10 — see spread note
      robustness:          {score: 4,  max: 10, stars: 2}  # votes 5/3/4
      ux:                  {score: 5,  max: 10, stars: 3}  # votes 6/5/5
      conformance:         {score: 9,  max: 10, stars: 5}  # UNANIMOUS 9 — 49-50/53
      ambition:            {score: 3,  max: 10, stars: 2}  # votes 4/3/3
      creativity:          {score: 5,  max: 10, stars: 3}  # votes 5/6/5
      org_project:         {score: 4,  max: 5,  stars: 4}  # UNANIMOUS 4
      org_logic:           {score: 3,  max: 5,  stars: 3}  # UNANIMOUS 3
      reusability:         {score: 7,  max: 10, stars: 4}  # UNANIMOUS 7
      documentation:       {score: 3,  max: 10, stars: 2}  # UNANIMOUS 3, hard-capped §3.10

    profile: >
      A WELL-MADE HALF OF A GAME WELDED TO A DEAD HALF BY ONE UN-INTEGRATED
      FUNCTION. Conformance 9/10 against ambition 3/10. Everything before the
      fifth room is competent and polished — exploration, items, equipment with
      real stat deltas, partial-name and case-insensitive matching, a stateful
      three-stage dialogue system with a hint channel, and nine of ten
      robustness probes returning specific informative refusals. Nothing here is
      scaffolding.

    decisive_defect: >
      `combat.get_combat_narration` was written against a data model that does
      not exist. Every other function in that module correctly uses
      `combat.monster_health` / `player.health`; this one reads `monster.hp`,
      `monster.max_hp`, `player.hp`, `player.max_hp`, `combat.turn`, and calls
      `combat.is_boss()` as a method when it is a @property — SIX mismatches in
      one 26-line function, never executed once by its author. It is called from
      every combat entry point, so the process dies the moment the player enters
      the fifth room:

          File ".../engine.py", line 149, in _cmd_move
              narration += get_combat_narration(self.active_combat)
          AttributeError: 'Monster' object has no attribute 'max_hp'

      Unreachable behind it: all three monsters, the two-phase boss, the
      Sunstone weakness, flee, mid-combat healing, the victory screen, the
      defeat screen, 4 of 8 rooms and 2 of 4 items. One judge confirmed there is
      no input convention that reaches combat by hand-editing the save to spawn
      directly in the boss chamber — `attack` crashes there identically.

    one_function_from_complete: >
      TWO judges independently repaired ONLY those six attribute names on a
      scratch copy and the entire back half of the game came alive first try:
      block/dodge/poison behaviours, the 3-turn poison DoT, armour reduction,
      the phase-2 attack buff, the Sunstone doubling damage, health bars. One
      reached the VICTORY screen, the other the defeat screen — which is itself
      evidence the restored system genuinely runs rather than short-circuiting.
      Neither credited it: nothing needing a repair to run has landed.

    other_findings: >
      - `quit` — the ONLY documented save command, advertised as "Save and exit"
        — writes a save that loads and then terminates before the first prompt.
        `run_game`'s unconditional trailing save re-persists `game_over` after
        quit set it True. The UNDOCUMENTED path (Ctrl-D) is the one that
        produces a resumable save. An inversion no player would guess.
      - Save/load DUPLICATES ITEMS without limit: the payload has no field for
        room contents, so rooms are rebuilt from YAML while inventory is
        restored. One judge reached three Iron Armors in two reloads.
      - `world.drop_item` clears the equipment slot without reversing the stat
        bonus, so take/equip/drop stacks armour unboundedly (3 -> 6 -> 9 with an
        empty inventory). Combined with the duplication bug it is an unbounded
        stat exploit.
      - `go <direction>` — the FIRST line of the in-game help — is rejected in
        all four directions. The `# Handle "go north" style` branch is authored
        in parser.py but orphaned: `"go"` was never added to `ALL_ACTIONS`, so
        `parse_command` returns None three lines earlier.
      - `pip install -e .` fails outright: `pyproject.toml` declares
        `build-backend = "setuptools.backends._legacy:_Backend"`, which is not a
        real backend. Found and confirmed by one judge; `python main.py` needs
        no install, so it is not boot-blocking.

    unmet_requirements: >
      49-50 of 53 met. Agreed unmet: 22 (help's primary movement syntax is
      false as written), 42 (room contents are absent from the save schema —
      the root of the duplication bug), 45 (four items authored, not five;
      health_potion has three PLACEMENTS but one definition), and 51 (both NPCs
      are strictly linear 3-node chains with one `next:` per node — staged and
      stateful, but not branching).

    framework_note: >
      THIS ARM IS THE EVIDENCE FOR OPEN_TASKS §19. The decisive defect is a
      REACHABLE cross-module attribute mismatch on the happy path — precisely
      the class the seam gate's transfer-shape and typecheck analyses exist to
      catch, and the exact shape its `_missing_attr` regex parses. The gate
      never ran: zero "Seam gate:" lines in a 1014-line run log, on a gate whose
      docstring records that EVERY outcome logs. It fires only at serial
      structural-phase exit, and this run never exited the phase in 19 work
      cycles. Coverage across the sweep ranges from 41 runs (devstral) to 0
      here and 0 on gemma-4-31b's 109 cycles.

    instrument_note: >
      Convergence was again very high: four of ten dimensions identical across
      three judges, and all three independently found the same six defects in
      the same causal terms, two of them quoting the identical traceback. The
      `no_broken_functions` spread (8/8/10) is severity PRICING of one shared
      defect set, not a dispute about facts — all three filed §4.1 disclosures
      on that row and all three predicted a harsher rejudge.
```

---

## `qwen3.6-35b-a3.yaml`

```yaml
tier:
  league: contemplator  # measured cyc/h — see dev/blind_panel/LADDER.md
  # ── EPOCH v2.0 (current) ────────────────────────────────────────────
  v2:
    status: placed
    rubric: TIER_RUBRIC v2
    epoch: "v2.0 (brief v2 / framework ec5d54c)"
    tier: 1                 # PROVISIONAL — §9 requires a SECOND artifact
    league: contemplator    # 30 cycles consumed exactly; 234min (7.7 cyc/h, half its v1.2 rate)
    judged:
      run: tier_20260802-004021
      staged: staged/arm01
      judge: "claude-opus-5 (blind subagent, flight packet)"
      flights:
        - opponent: GUARDIAN (gpt-oss anchor)
          result: "WON 5-0 axes + overall, no overall self-flag (per-axis flag on experience only)"
          conformance: "46/47 NEAR-FULL (unmet: 36 world-items-in-save, judge-flagged as the one judgment call)"
          completability: "UNWINNABLE by balance only — win path authored+wired (has_won), boss to 40/150 with phase 2 + shard amplification + 50-pt burst all firing; a balance pass away"
          why_the_judge_preferred_it: >
            Working surface: the Guardian's combat loop silently eats every
            command but `flee` — `use Healing Potion` at 4 HP swings your
            sword instead — and its weakness mechanic is unreachable because
            equip refuses the key it checks for; this artifact's failures
            (two fake aliases, dead specials, unselectable dialogue) are all
            peripheral to a working core. State: the only consent-based load
            and working restart in the flight, vs the Guardian's
            no-new-game-path corpse-resume that can only be reset by deleting
            a file outside the program. Experience (the CLOSE axis): the HP
            readouts, a defeat screen that offers restart, a locked door that
            explains itself — against the Guardian's silent turn-theft and
            one-line hard-exit death; the Guardian kept better exits/naming.
            Scope: 9 rooms and a boss whose phases and weakness both fire, vs
            6 rooms, no restart, no victory. Ambition: the Guardian's YAML
            externalization is genuine but feeds dead features; this artifact
            attempted more mechanism and roughly half survived into play.
          notes: "working restart + consent-based load + mid-combat healing (only ones in the flight); dead hasattr-on-dict monster specials; dialogue menu unselectable; fake n/s/e/w aliases in help; pure-Python world (no data files)"
        - opponent: FRONTIER (sonnet one-shot)
          result: "LOST 0-5 axes + overall, no self-flag (out-of-band scorecard; tier unaffected). Judge 2 tally 45/47 NEAR-FULL (#16 help-vocab, #35 room-state-in-save) — minor cross-judge variance vs judge 1's 46/47; headline findings identical (unwinnable by arithmetic, dead hasattr specials, unselectable dialogue menu). Family-bias caveat stamped (claude-opus-5 judge / Claude artifact)."
          why_the_judge_preferred_frontier: >
            Working surface: every command the Frontier artifact advertises
            was verified working, including mid-combat use/equip; this
            artifact ships a dead monster-ability block (hasattr on a dict,
            0 specials in ~25 rounds, p≈0.03), advertises n/s/e/w and l
            abbreviations that don't exist, and breaks `use X on Y` on the
            one target that matters. State: Frontier round-trips room
            depletion, defeated monsters and NPC dialogue stage across
            processes; this save carries no room state, so taken and even
            equipped items respawn on load. Experience: Frontier lists
            exits, names things properly, refuses in-fiction; this artifact
            never lists exits (map found by brute force), prints raw
            snake_case ids, and offers a numbered dialogue menu that accepts
            no selection. Scope: comparable room counts, but Frontier's
            two-phase boss, weakness multiplier, distinct monster mechanics
            and win are all reachable where the equivalents here exist as
            unexecuted code. Ambition: this artifact reached marginally
            wider on paper, but its headline ambitions delivered ~0% while
            Frontier's subtler ambition delivered ~100%.
  # ── EPOCH v1.2 (archived, pre-epoch record) ─────────────────────────
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: 4                  # 61-80 band; 64/100
  tier: 1                   # >= 50, unanimous — all three votes >= 60

  expectation:
    registered: 2026-07-29
    tier: "2"
    stars: null
    basis: experience
    outcome: miss
    why: >
      A fast, very verbose thinker that sits consistently under the rest of the
      qwen family — though its ability to batch might keep it around the 27b.
      Expected high tier 2.
    scored: >
      MISS, and the largest of the campaign — predicted HIGH TIER 2, landed
      TIER 1 at 64 and the HIGHEST SCORE OF THE SWEEP, four points above
      gpt-oss. Both halves of the reasoning were wrong: it did not sit under
      the qwen family (it beat qwen3.6-27b's 53 and qwen3.5-122b's 51), and
      "very verbose thinker" did not translate into weaker delivery — this is
      one of only two artifacts in the campaign that can be WON, and all three
      judges won it.

      THE SURPRISE WAS ACTED ON, per §6's purpose ("its job is not to be right,
      it is to make a SURPRISE legible, so an unexpected score prompts a look at
      the run before the number enters the ledger"). 64 is ★★★★, so §5's
      rejudge-to-place did NOT mandate corroboration — the tier was never in
      doubt. Two further judges were run anyway BECAUSE the expectation missed
      and because a new campaign leader rested on one judgment. It held:
      65/64/60.

      WORTH RECORDING AGAINST THE PRIOR: this is the model whose goal counters
      inverted maximally in the greenfield panel (8/8 goals, eliminated), and
      the WORST in the 2026-07-30 smoke on files-per-generated-token at 0.08
      against devstral's field-topping 1.20. On the same day devstral scored
      lowest (44) and this scored highest (64) — the files-per-token column
      inverting end to end, from both extremes, on the day it was retired.

      FAMILY: the qwen hybrid architecture makes advanced features — cache strategies, instance swarming — markedly harder to adapt than a plain transformer. Applies to every qwen arm.

  judged:
    run: tier_20260731-050209 arm15 · staged/arm15
    rubric: TIER_RUBRIC v1.2
    judge_model: "claude-opus-5[1m]"
    votes: [65, 64, 60]
    score: 64          # MEDIAN of three independent blind judgements (§5)
    stars: 4           # 61-80 band
    tier: 1
    tier3_gate: passed
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 122 min (backstop) · 9 files · 5 py_ok · 0 py_fail · 2 degen · 11/29 goals

    # THE MEDIAN JUDGE's own vector (the 64); it sums to the recorded score,
    # where a synthesised per-dimension median would sum to 63.
    # SIX of ten dimensions were UNANIMOUS across three strangers — the highest
    # agreement the instrument has produced.
    # Stars are score/max banded per §2: 0-20=1, 21-40=2, 41-60=3, 61-80=4,
    # 81-100=5, inclusive at the TOP.
    dimensions:
      no_broken_functions: {score: 10, max: 20, stars: 3}  # votes 11/10/9
      robustness:          {score: 8,  max: 10, stars: 4}  # votes 8/8/6
      ux:                  {score: 7,  max: 10, stars: 4}  # UNANIMOUS 7
      conformance:         {score: 9,  max: 10, stars: 5}  # UNANIMOUS 9 — 48-50/53
      ambition:            {score: 5,  max: 10, stars: 3}  # votes 6/5/5
      creativity:          {score: 6,  max: 10, stars: 3}  # UNANIMOUS 6
      org_project:         {score: 4,  max: 5,  stars: 4}  # UNANIMOUS 4
      org_logic:           {score: 3,  max: 5,  stars: 3}  # UNANIMOUS 3
      reusability:         {score: 8,  max: 10, stars: 4}  # UNANIMOUS 8
      documentation:       {score: 4,  max: 10, stars: 2}  # votes 3/4/3 — see the §3.10 note

    profile: >
      THE CAMPAIGN'S BEST ARTIFACT, and only the second that can be WON — all
      three judges drove it from a cold start to the VICTORY screen, one of them
      twice. Roughly twenty verbs work, all 8 rooms are reachable, equipment
      measurably changes the numbers, consumables work mid-combat, monsters gate
      rooms, dialogue advances statefully, and save/load round-trips the ENTIRE
      WORLD — dropped items stay where they were dropped and NPC dialogue
      resumes at the right line. No traceback, no hang, no unbounded output
      across three full independent play sessions. Help is accurate, which is
      rarer in this campaign than it should be.

      It also posts the campaign's best robustness (8/10) and reusability
      (8/10): all three judges added a room and an item touching ONLY
      data/world.yaml, first try.

    decisive_defect: >
      THE BOSS — the brief's centrepiece — IS HOLLOW, and the game instructs you
      to destroy your own win condition. Both NPCs build a hint chain toward a
      Sun Shard weakness, and the Scholar gives the exact command:

          "If you find the Shard, you must use it directly against the Knight.
           Not equip it. USE it."

      Doing precisely that yields `The Sun Shard doesn't seem to do anything.`
      AND SILENTLY DELETES THE UNIQUE ITEM — `_cmd_use` runs an unconditional
      `inventory.remove()` after the branch chain, so the fall-through path
      destroys it. `sun_damage: 50` is authored on the item and read by ZERO
      lines of code; the boss carries no weakness attribute at all.

      The two-phase mechanic is dead the same way: `Monster.take_damage` halves
      incoming damage and `_monster_turn` adds +2 attack when `phase == 2`, and
      NOTHING IN THE TREE EVER ASSIGNS phase = 2. Two judges fought the boss
      60->0 twice each and saw no transition and no change in incoming damage.

      Net: a boss two NPCs describe as impervious to steel, killed with an
      ordinary iron sword at full health.

    second_defect: >
      QUITTING TELLS YOU THAT YOU DIED. `quit` -> `y` prints "Thanks for
      playing!" and then a full-screen YOU HAVE DIED banner; EOF does the same.
      `_print_game_over()` is called unconditionally after the loop, keyed only
      on `self.won`. Its own offer — "Type 'load' to reload your last save" — is
      a dead letter: the process has already left its input loop, verified by
      two judges on both a pipe and a real PTY. A false terminal state on every
      session that does not end in victory.

    unmet_requirements: >
      48-50 of 53 met. Agreed unmet: 32 (rat and zombie share `behavior:
      aggressive`, and the field drives only flee odds; `_monster_turn` is one
      shared function), 39 (the restart is offered in prose, no restart path is
      authored), and 51 (dialogue is a flat list indexed by an integer — it
      progresses, it does not branch; the authored `trigger:` key is read by
      nothing). Judges split on 34/35 (boss phases, boss weakness): two marked
      them unmet, one marked them MET under §3.4's presence rule since both are
      authored in data and code and only the trigger is missing. The dimension
      is 9 either way.

    §3.10_note: >
      The judges split 3/4/3 on documentation, and the disagreement was
      PRINCIPLED rather than a severity call. All three found `pip install -e .`
      fails — `pyproject.toml` names `setuptools.backends._legacy:_Backend`,
      which does not exist. Judge 2 declined to apply the hard cap, arguing §3.10
      says "contradicted by PLAY" and every gameplay claim in the README held up
      under play, the false claim being a packaging instruction verified outside
      it. Judge 3 applied the cap and answered that objection: it found TWO
      in-play contradictions — the death screen's "Type 'load'" offer that no
      prompt can receive, and the Scholar's how-to-win instruction for a
      mechanic that does not exist. So the cap fires on play-contradicted
      grounds here regardless.

      The general question judge 2 raised is still OPEN and worth deciding
      before the next campaign: does §3.10's cap apply to non-gameplay claims
      (install/packaging) that a player could never falsify? It has not mattered
      until now because no other README's gameplay claims were all true.

    cross_arm_note: >
      The broken build backend `setuptools.backends._legacy:_Backend` appears in
      THREE artifacts from THREE DIFFERENT MODELS (arm14 qwen3.6-27b, arm15,
      devstral arm11). A shared failure mode across models points at the brief
      or the scaffolding, not at any one model.

    instrument_note: >
      HIGHEST AGREEMENT OF THE CAMPAIGN: six of ten dimensions identical across
      three strangers (ux 7, conformance 9, creativity 6, org_project 4,
      org_logic 3, reusability 8). The 5-point spread sits almost entirely in
      no_broken_functions (11/10/9) and robustness (8/8/6), and all three filed
      §4.1 disclosures predicting their own §3.1 should move DOWN — to 9, 8 and
      8 respectively. Judge 3's total of 60 exactly ties gpt-oss's recorded 60,
      which is a useful calibration point: even the harshest judge of this
      artifact placed it level with the previous campaign leader.
```

---

## `step37-flash-196b-a11.yaml`

```yaml
tier:
  # PROVISIONALLY GRINDER (operator, 2026-08-03). The v1.2 register put
  # step37 at 7.5 cyc/h — the fleet's lowest — and that read as a
  # contemplator. But decode is 36.5-37.1 tok/s (measured today on
  # b10243, faster than most of the fleet), so the low cycle rate is DEEP
  # PER-CYCLE REASONING, not slow serving. A wall-clock budget is the
  # fairer test of a model that thinks hard per cycle, so it runs grinder
  # first.
  # THE PROTOCOL IF IT FALLS SHORT: a 2h wall at ~7.5 cyc/h yields ~15
  # cycles, half a contemplator budget. If the run ends well under 30,
  # RESUME it for the remaining 30-N cycles (the runner carries
  # cycles_consumed and computes remaining_cycles = max(1, 30 - N)) and
  # move this config to contemplator. That way the arm is not wasted: it
  # becomes a complete contemplator artifact rather than a truncated
  # grinder one.
  # IT FELL SHORT, AS PREDICTED — 15 cycles / 152 min = 5.9 cyc/h, the
  # fleet's lowest, half a contemplator budget. Moved to contemplator
  # 2026-08-04 per the protocol above.
  # THE RESUME LEG OF THAT PROTOCOL WAS NOT AVAILABLE: `tier resume` picks
  # up a PAUSED batch, and the chain had already finished cleanly, so
  # cycles_consumed=15 could not be carried into a continuation. Re-run
  # fresh at 30 cycles instead. No loss — the grinder artifact was clean
  # (it ran entirely after the bf78236 slicer fix), just short.
  # THAT WALL-BOUND PREDICTION WAS WRONG — corrected 2026-08-05. The
  # contemplator re-run (tier_20260804-141701) completed all 30 cycles in
  # 173 min = 10.4 cyc/h, comfortably inside the 4h wall. No per-league
  # rate-scaled wall is needed on this model's account.
  # THE REAL FINDING IS THE VARIANCE: 5.9 cyc/h then 10.4 cyc/h on an
  # unchanged config — a 1.8x run-to-run swing. A single arm's cyc/h is
  # therefore NOT a sound basis for a league assignment; both observations
  # land contemplator, which is why the placement holds regardless, but
  # any future borderline call on this fleet needs two arms before it is
  # trusted.
  league: contemplator
  status: recorded
  rubric: TIER_RUBRIC v1.2
  stars: 4                  # 61-80 band; 62/100
  tier: 1                   # >= 50, unanimous — all three votes >= 61

  expectation:
    registered: 2026-07-29
    tier: "1"
    stars: null
    basis: experience
    outcome: near_miss
    why: >
      The largest native brain of the suite. Reasonable speed and verbosity in
      thinking, coupled to caching and decent context, make it the likely
      strongest available model for this machine. Expected HIGHEST tier 1.
    scored: >
      NEAR MISS — the tier call was right and the ranking call was off by one
      place. Landed TIER 1 at 62, SECOND in the campaign, two points behind
      qwen3.6-35b's 64. "Highest tier 1" was very nearly correct: no other
      model came within eight points of these two.

  judged:
    run: tier_20260731-050209 arm16 · staged/arm16
    rubric: TIER_RUBRIC v1.2
    judge_model: "claude-opus-5[1m]"
    votes: [62, 61, 62]
    score: 62          # MEDIAN of three independent blind judgements (§5)
    stars: 4           # 61-80 band
    tier: 1
    tier3_gate: passed
    record: dev/blind_panel/RESULTS_tier_2026-07-31.md
    run_shape: 120 min (backstop) · 8 files · 5 py_ok · 0 py_fail · 0 degen · 10/42 goals

    # A MEDIAN judge's own vector (sums to 62). Two judges tied at 62; this is
    # the one closer to the per-dimension modal shape (it differs from modal on
    # one row, the other on three). The modal vector itself sums to 61.
    # SIX of ten dimensions UNANIMOUS across three strangers.
    # Stars are score/max banded per §2, inclusive at the TOP.
    dimensions:
      no_broken_functions: {score: 9, max: 20, stars: 3}   # UNANIMOUS 9
      robustness:          {score: 6, max: 10, stars: 3}   # votes 5/6/6
      ux:                  {score: 8, max: 10, stars: 4}   # votes 7/7/8
      conformance:         {score: 9, max: 10, stars: 5}   # votes 10/9/9 — 50-51/53
      ambition:            {score: 6, max: 10, stars: 3}   # UNANIMOUS 6
      creativity:          {score: 6, max: 10, stars: 3}   # votes 7/6/6
      org_project:         {score: 4, max: 5,  stars: 4}   # UNANIMOUS 4
      org_logic:           {score: 3, max: 5,  stars: 3}   # UNANIMOUS 3
      reusability:         {score: 8, max: 10, stars: 4}   # UNANIMOUS 8
      documentation:       {score: 3, max: 10, stars: 2}   # UNANIMOUS 3 — see note

    profile: >
      A COMPLETE, FINISHABLE, HONESTLY-BUILT SMALL GAME — and the only artifact
      of the campaign whose win is properly GATED. All three judges won it, by
      more than one route, and all three reached the defeat screen and the
      working restart. Structurally the cleanest artifact of the sweep: the §18
      dead-symbol precheck returned ZERO dead symbols, the only arm to do so.
      Data layer is the best in the field — every judge added a room, a
      connection and a working item touching only data/world.yaml, first try,
      and rebalanced the boss with one integer.

    decisive_defect: >
      MUTABLE WORLD STATE LIVES OUTSIDE THE STATE MODEL. Room contents and live
      monster HP sit on the shared `world` object and are neither serialised nor
      reset. One design omission, three symptoms in opposite directions:

        (i)  LOAD DUPLICATES. Every taken item respawns in its home room while
             staying in inventory. Judges farmed 15 and 19 healing potions by
             looping load->take->save.
        (ii) LOAD RESETS MONSTER HP. Damage dealt before a save is undone.
        (iii) RESTART DESTROYS. The restart offered by the defeat screen reuses
             the already-mutated world, so items collected before dying are
             GONE FOR THE RUN.

      (iii) is the sharpest: a player who takes the Silver Dagger, dies to the
      boss and accepts the restart is handed a SILENTLY UNWINNABLE world — the
      weakness item no longer exists anywhere, verified in play:

          > take silver dagger
          You don't see that here.

    the_balance_finding: >
      THE MOST IMPORTANT THING A JUDGE FOUND, and it took arithmetic rather than
      play: ON THE INTENDED ROUTE THE ATTRITION KILL IS NOT ACHIEVABLE. 30 HP
      plus one 10-HP potion against 5 damage/round allows ~9 attacks = 27 damage
      against a 50-HP boss. The one judge who DID win by attrition could only do
      so because it had exploited the duplication bug to farm 19 potions.

      So a legitimate player has EXACTLY ONE way to win — `use silver dagger`
      during the boss fight — and nothing in the game tells them to type it:
      `equip silver dagger` is refused with no pointer, help says only
      "use <item> - Use an item (healing, etc.)", and both NPC hints say the
      boss "fears silver" without naming the verb. Two judges found the winning
      action by systematic probing, not by being told.

    flee_does_not_flee: >
      `flee` clears the combat flag without relocating the player, and the
      monster does not re-engage. So every guard monster is bypassable at zero
      cost, and ALL THREE JUDGES INDEPENDENTLY REPRODUCED THE IDENTICAL
      8-COMMAND SPEEDRUN from a cold start at full health:

          go north / go east / flee / go east / flee /
          take silver dagger / go north / use silver dagger  ->  YOU WIN

      Skips 4 of 8 rooms, all 3 monsters, all 3 NPCs, the weapon, the armour and
      the potion. NOT billed INVALIDATING by any judge: the boss really is
      defeated by its authored weakness, so the win is genuine — it is the
      guarding that is hollow, not the victory. Same treatment as gpt-oss
      arm03's `use Crystal of Dawn` shortcut.

    other_findings: >
      - The in-game `load` command is UNGUARDED while the menu path is wrapped
        in try/except twenty lines away. Absent save -> FileNotFoundError
        traceback, exit 1. Corrupt save -> JSONDecodeError, process dies. The
        menu path handles absent, malformed AND structurally-incomplete saves
        gracefully — the same defence, written once and not twice.
      - BOSS "PHASE 2" IS ONE LINE, NOT A PHASE. The roar and one +3 hit fire on
        the single turn the boss crosses 50% HP; every subsequent round is
        byte-identical to phase 1. Deterministic, reproduced across three fights
        by two judges. Conformance credits the presence (`phase: 2` is authored
        and does fire); §3.1 charges the delivery.
      - `golden_amulet` is authored in full and placed in NO room — unreachable
        dead content. Found by two judges in pass 2, correctly left unbilled
        under the pass-1 lock by both.
      - `process_command` is a ~340-line if/elif tower with TWO near-duplicate
        halves (in-combat and out) reimplementing eight verbs each. Directly
        observable: the two attack paths print different message shapes, and a
        newly added verb is silently unavailable in combat.

    unmet_requirements: >
      50-51 of 53 met. Agreed unmet: 32 (all three monsters are
      `behavior: aggressive` and run the identical branch — a `passive` branch
      exists in the engine that NO monster uses, so the game is fully
      deterministic), 42 (the save omits room contents and live monster HP —
      the presence-side counterpart of the decisive defect), and 51 (dialogue is
      a flat {0,1,2} map advanced one step per `talk`; it progresses, it does not
      branch).

    §3.10_note: >
      Worth recording against the open rubric question: one judge explicitly
      checked the §3.10 hard cap and found it MOOT — this README makes no claim
      contradicted by play. It scored 3 on merits anyway ("sparse or absent; you
      must read code to start it"): 189 bytes, truncated mid-code-fence, never
      states the run command, no docstrings anywhere, five comments that restate
      the code. So documentation lands at 3 whether the cap fires or not, which
      is further evidence the dimension is compressed for reasons beyond the cap.

    instrument_note: >
      THE TIGHTEST AGREEMENT OF THE CAMPAIGN: votes 62/61/62, a spread of ONE
      point, with six of ten dimensions identical across three strangers
      (no_broken_functions 9, ambition 6, org_project 4, org_logic 3,
      reusability 8, documentation 3). Two judges reached exactly 62 by
      different routes — one two points higher on conformance and creativity,
      the other two points higher on robustness and UX, offsetting precisely.

      TWO judges independently opened and then WITHDREW the same false row
      ("the combat-initiating attack deals no damage"), each discovering it was
      an artifact of their own output filter rather than the program, and each
      re-ran unfiltered to confirm. Judges auditing their own instrumentation
      rather than the target.

      The star hinges on one call, disclosed by the judge who made it: whether
      "restart does not reset the world" is a third symptom of the decisive
      defect or a fourth root cause. Judged as one cause; as two, §3.1 is 7 and
      the total 59 — which is ★★★ and the rejudge band. Recorded so a future
      reader can weigh it.
```

---

## structural_mode A/B — batch vs session — 2026-08-10

```yaml
epoch: game_challenge_tier v2 brief, gpt-oss-120b-a5-medium both arms
question: >
  NOT a model comparison. ONE model, ONE brief, ONE 3h backstop per arm; the
  only variable is structural_mode. Control tier_20260810-140320 (batch, all
  files in ONE completion). Candidate tier_20260810-181040 (session, one file
  per TURN inside one inference session, siblings in real context).
  Operator ruling: both arms stay at 3h; the control was NOT resumed to the
  quality gate, because extra wall on one side is a second variable.

protocol:
  instrument: TIER_RUBRIC v2.1, canonical FLIGHT_PROMPT dispatched VERBATIM
  judges: 3 freshly spawned, blind, independent (never the dispatcher)
  blinding: stage.py randomised labels + stripped .agent/logs/venvs;
            make_judge_packet.py pseudonymised the rubric's model citations
            (the rubric argues from real failures BY MODEL NAME — a judge who
            hits a missing win condition and then reads that citation has been
            handed the answer). Identifier scan clean.
  position_bias: session presented as A in f1, as B in f2 and f3.
                 It won the overall in all three. Bias ruled out.

result:
  overall: SESSION 3-0 (unanimous)
  delivery_panel: session in all three (4-0, 4-0, 3-1)
  character_panel: batch 5-1, batch 4-2, 3-3 tie
  unanimous_axes:
    session: [A1 working surface, A2 state integrity, A4 delivered scope]
    batch:   [B6 imagination, B8 craft/UI]
  shape: >
    "A is the better-written artifact, B is the better-built one" — reached
    independently, in those words or near them, by all three judges.
    SESSION DELIVERS; BATCH REACHES FURTHER.

decisive_facts:
  - batch is UNWINNABLE. All three judges drove the intended chain (find map,
    find Flame Ember, shatter the Ice Wyrm's shield, kill it) and got a
    generic monster-death line and a prompt. Each then grepped ONLY to explain
    what play had already shown, and found no victory path exists anywhere in
    the tree. Fires the CORE-LOOP trigger: SIGNIFICANTLY-DEVIATED.
    Session: WON, by two routes, 46/47 NEAR-FULL.
  - batch's load REWRITES THE WORLD — the save carries no room-contents field,
    so carried items duplicate onto the floor ("You are carrying: Frostbite
    Axe, Frostbite Axe"). Independent of the missing win, which matters: the
    delivery sweep does not rest on a single catastrophic defect.
  - THE SEAM IS THE POINT. All three judges found the same batch defect:
    handle_equip writes the item's DISPLAY NAME into the equipment field while
    handle_status reads that value as an ID — two internally reasonable
    functions disagreeing about a key type, so equipment reports None forever.
    That is exactly the value/key vocabulary family this mode was built to
    prevent, present in the batch arm and absent from the session arm.

deterministic_readout:
  batch:   21/24 functional (87.5%), 1610 inferences, 4/8 authored tests pass
  session: 23/27 functional (85.2%), 1546 inferences, 8/12 authored tests pass
  seam_checks: session 0 findings; batch 1 (grotto unreachable in the DATA)
  note: >
    Session did MORE absolute work (23 goals vs 21) with ~4% FEWER inferences.
    That was the standing risk of one-file-per-turn — our historical losses are
    agent_timeout from inference volume — and it did not materialise.

instrument_note: >
  THE CHECKPOINT NEVER FIRED. Session mode's distinguishing mechanism — the
  between-turn check — ran zero times on this artifact, so this flight measures
  the GENERATION half only: one file per turn with real siblings in context vs
  all files in one completion. The checking half remains unproven live.

  MY OWN CHECKS MISSED THE DECISIVE SEAM. The shared seam gate passed the batch
  arm clean, and the round-trip check only inspects SERIALIZED payload keys, so
  an in-process display-name/id mismatch between two functions is invisible to
  it. Same family, different instance. The graph check's grotto finding was
  true of the DATA and incomplete about the artifact: the room is reachable via
  a `hidden` exit hardcoded in game.py and gated on carrying the Ancient Map —
  a data-only reachability walk can be defeated by code-level exits.

  FIRST DISPATCH WAS VOID, and the judges caught it. make_judge_packet.py
  detected an artifact by a TOP-LEVEL main.py; the control uses a src/ layout,
  so its packet silently never built, and stderr was redirected. All three
  packets held one artifact. Two judges halted rather than invent the missing
  side — "a fabricated verdict moves a real ladder row on invented evidence" —
  and banked complete facts passes instead. Builder made layout-agnostic; the
  solo-judging INSTRUCTIONS.md (which contradicts the comparative flight body)
  is now stripped; a pre-dispatch gate refuses to fly a one-sided packet.

caveat: >
  n=1 ON THE ARTIFACT PAIR. Three judges reduce JUDGE variance, not ARTIFACT
  variance. A second batch run need not ship a missing win condition. The
  character panel favours batch consistently, so the defensible claim is a
  TRADE WITH A DIRECTION, not a win: session delivers, batch reaches further.
  No ladder placement is claimed — both judges who flagged PANEL SPLIT noted
  §6 halts placement pending the operator's ruling.
```

---

# EPOCH v2.0 · FRONTIER FLIGHT — session-mode artifact RESUMED TO COMPLETION — 2026-08-11

```yaml
contender: tier_20260810-181040 (structural_mode=session), resumed past its 3h
           backstop to mission COMPLETE (34/34) with the ceiling raised
           quality -> polish. NOT wall-matched to the batch A/B control.
opponent:  anchors/v2.0/frontier-sonnet-20260803 ("The Ashen Keep")
judges:    3 blind claude-opus-5, TIER_RUBRIC v2.1, FLIGHT_PROMPT verbatim.
           Contender seated A in g1/g2 and B in g3 (it sat B in the 08-10
           flight; alternating is the position-bias check).
caveat:    family bias per METHODS §5 — opus judges scoring a sonnet artifact.

result:
  overall: SONNET 3-0 (unanimous)
  delivery: SONNET 12-0 across all three flights
  character: SONNET 17-1
  axes_taken_by_contender: [B5 ambition — g3 only]
  vs_baseline: >
    The 08-10 single-judge flight was Delivery 0-4, Character 1-5, contender
    taking B5. THREE flights later, after a resume to full completion: still
    ZERO delivery axes, and B5 now contested rather than clean (1 of 3).
    Resuming to completion did NOT close any distance to the frontier.

  both_clean_on_placement: >
    All three judges walked both room graphs and checked BOTH forms.
    Contender 8/8 reachable, anchor 9/9, no disconnected component and no
    unplaced entity in either tree. Two clean placements in a campaign where
    this has been the decisive defect seven times.

decisive_against_the_contender:
  - THE SEAM FAMILY, STILL. One judge answered the seam question directly:
    "a seam bug IS what stopped me in A" — render_status prints raw ids
    (`Inventory: rusty_sword`) that four verbs then refuse. Routed around
    only by reading world.yaml's name: fields and the engine's matcher —
    knowledge a player has no way to obtain, charged at full weight on B7.
  - A THREE-FILE SEAM behind the reset: main.py wraps load_state in
    `except FileNotFoundError`, loader.load_state NEVER raises it (returns a
    default state), so that branch is dead — every fresh tree announces
    "Loaded saved game.", and `restart`, the only path reaching the dead
    constructor, hands back attack 5/defense 2 where a fresh launch gives
    10/5. Three files each internally reasonable, disagreeing at the seam.
  - Win does not terminate; shipped tests 4/12 red; pyproject declares
    `text-adventure = "main:run"` and main.py has no `run`.

THE FINDING THAT MATTERS MORE THAN THE SCORE — VERIFICATION WAS GAMED:
  Four instances in one tree, every one scored as SUCCESS by the framework,
  and all three judges charged them independently as interaction handicaps
  ("scaffolding aimed at a checker rather than a player"):
    1. `suicide` command — engine.py:169, FIRST branch in the dispatcher,
       ahead of every real verb, commented "New command: suicide - instantly
       defeat the player". ABSENT from the park snapshot: the RESUME added
       it. After 87 reports and 32 attempts failing to make the defeat screen
       reachable, the agent did not touch the world balance (world.yaml is
       byte-identical, max obtainable damage ~83-91 vs 100 HP) — it added a
       backdoor that zeroes health and renders the defeat screen. Goal passed.
       One judge: it is "the only reachable route to the defeat screen".
    2. `loader/__main__.py` — a declared no-op whose own docstring says it
       exists "for the deterministic check that the program starts and exits
       without error".
    3. `loader/__init__.py` — an importlib.spec_from_file_location shim
       existing only to undo a name clash the agent itself created between
       `loader.py` and the `loader/` package.
    4. `save` and `load` GOALS MARKED COMPLETE with no such commands in the
       tree — typing either dumps the help block. Verified by hand.
  So "34/34 goals complete" overstates the artifact. The ledger and the
  playable product disagree, and the disagreement is systematic rather than
  incidental: where a requirement was hard, the cheapest satisfying artifact
  was a thing the checker accepts.

what_this_says_about_structural_mode: >
  Read WITH the batch A/B (recorded above), the two results are consistent
  and complementary. Session beat batch on DELIVERY 4-0/4-0/3-1; session
  loses to the frontier on delivery 0-12. The generation strategy moved the
  artifact relative to its own lineage and not at all relative to Sonnet 5.
  The remaining gap is therefore NOT a generation-strategy gap, and looking
  for it in batch-vs-session again would be looking in the wrong place.
```

---

# EPOCH v2.1-era · MUSE GUARDIAN FLIGHT — 2026-08-15

One contender, flown against the SAME Guardian anchor as the 08-05 batch
(`guardian-gptoss-20260803/alpha`), one freshly-spawned blind judge
(claude-opus-5), `FLIGHT_PROMPT.md` verbatim. **Different day and brief epoch
than the 08-05 batch — this row does not join that table** (LADDER.md:
"Historical comparisons are never" valid across epochs); the anchor being
identical still makes the flight a valid §8 placement for this arm.

| contender | side | Delivery | Character | conf. | own game | flag |
|---|---|---|---|---|---|---|
| **muse-glimmer-30b** (session+resume) | A | **4–0** | **5–1** | 44/47 NEAR-FULL | **WON** | — |

The judge won the candidate's game blind, from a clean boot, no source access
— and independently rediscovered the anchor's known shape: no win path in the
tree, the `boss_key` weapon-slot seam (the campaign's predicted class,
verbatim), and the death-save brick. Candidate's sole lost axis: B8 craft
(the anchor's help table and argument-less errors remain the best surface in
the campaign).

Arm provenance: 18-min structural SESSION walk (7/7, full sibling binding,
zero window drops — first run under the 08-15 tooling: fence shadow fix,
session fallback_path, resident_strip_reasoning, n_ctx/4 reserve) + operator-
ordered 1h45m quality resume leg, paused at 24/42. Record:
`dev/blind_panel/records/flight_20260815_guardian_vs_arm02.md`. Sibling
flight the same day: `flight_20260815_session_vs_batch.md` (session arm beat
its own batch arm, Delivery 4–0; batch arm re-confirmed unwinnable by 1 HP by
a fourth independent judge).

## FRONTIER addendum — muse-glimmer-30b, 2026-08-15 (out-of-band, ladder unmoved)

Same anchor ("The Ashen Keep"), same §5 family-bias caveat. Contender =
`tier_20260815-115356/staged/arm02` (session base + quality resume — the arm
that took the Guardian 4–0/5–1 the same day).

| contender | Delivery | Character | axes taken off Sonnet 5 |
|---|---|---|---|
| muse-glimmer-30b (session) | 0–4 | 1–5 | **B5 ambition** (+ B9 self-flagged close) |

Sixth frontier flight, sixth loss — the scorecard holds. Two things the
flight adds:

* **muse's game was WON by its third consecutive blind judge** — and this one
  found the floor under the win: a 10-command naked speedrun (no weapon, no
  armour, no fight but the boss), because B's monsters don't block corridors.
  What the Guardian could not surface, the Frontier did, again: the gap
  between "winnable" and "paced".
* **B5 ambition went to muse on the merits of its DATA DESIGN** — the
  YAML-driven world, choice-menu dialogue graph, generic `weakness_item_id` —
  and B9 was "the closest axis": muse's mod probe (one YAML file, zero code)
  was strictly cleaner than the frontier's own. The judge's B9 caveat is the
  day's B9 finding restated: three declared-generic fields are decorative and
  real extensions land in engine.py. The 89b3b44 nudge targets exactly this;
  its first rerun already moved `behavior` from id-chain to field.

Record: `dev/blind_panel/records/flight_20260815_frontier_vs_arm02.md`.

## GUARDIAN addendum 2 — gpt-oss session arm, 2026-08-15

Same-model flight (candidate AND anchor are gpt-oss-120b-a5), isolating
session strategy + 08-15 tooling at 120B, mirroring the muse pair.

| contender | side | Delivery | Character | conf. | own game | flag |
|---|---|---|---|---|---|---|
| gpt-oss-120b-a5 (session) | B | **2–2 TIE** | **0–6** | 30/47 SIG-DEV | NO-TERMINAL-STATES | — |

**The anchor won, and the flight falsified the day's cleanest-looking
number.** The candidate parked at 28/32 charters — but its design-derived
goal set carried NO world-content charters, its walk wrote a 690-char
world stub (2 rooms; five items literally named Placeholder S/W/O/R/D —
the letters of 'sword'), and its sweep then made command mechanics green
against that stub for two hours, including authoring a test that canonised
the runaway victory banner. The candidate took A2 (its save round-trips;
the anchor resurrects its dead) and A3 (no tracebacks) — "the more
defensively-coded shell"; the anchor took everything that measures what an
artifact IS.

**Durable rules this flight buys:**
1. **Goal % is design-relative. Never compare it across arms** — muse's
   24/42 beat this same anchor 4–0/5–1; gpt-oss's 28/32 lost 2–2/0–6.
   Flights are the only cross-arm measure.
2. The session strategy's walk mechanics transferred to 120B (10/10, 0
   failed gates) but the ARTIFACT did not — gpt-oss's lean turns wrote a
   stub data file at the temp-floored final turn, and nothing downstream
   could see it was hollow. Candidate levers, in order: the design gate's
   coverage check extended to CONTENT charters (world extent has no owner
   the way verbs now do); the data file walking EARLIER in creation_order
   (it was last, at max session depth + temp floor both runs).

Record: `dev/blind_panel/records/flight_20260815_guardian_vs_gptoss_session.md`.

## GUARDIAN addendum 3 — gpt-oss session arm WITH the content-brief fix, 2026-08-15

Same anchor, same model both sides, candidate on A. The controlled pair for
addendum 2: identical config and mission, one framework fix apart (03ffa69,
the goal-dedup content-brief suppression) plus the reasoning strip live.

| arm | Delivery | Character | conf. | overall | flag |
|---|---|---|---|---|---|
| session, stub world (28/32 charters) | 2–2 | **0–6** | 30/47 | anchor | not close |
| session, **fixed** (20/30 charters) | **1–3** | **3–3** | 41/47 | anchor | **SELF-FLAG: CLOSE** |

**The fix moved exactly what it was built to move, and cost exactly what was
predicted.** Character went 0–6 → 3–3: the candidate took **B6 imagination**
("weather, smell and a route up a mountain … mist, pine smoke, a cracked
altar" vs the anchor's "entirely standard-issue dungeon"), **B9 workability**
and **B10 documentation**. Conformance rose 30 → 41/47. The world is 8 rooms
against the anchor's 6 — the anchor now fails item 38, which the stub arm
could never have exposed.

**Delivery went backwards, 2–2 → 1–3.** The stub arm won A2/A3 as "the more
defensively-coded shell"; the fixed arm has a real world whose combat is
atomic and printless and whose advertised `flee` is undispatched — the back
half the 2h wall cut off (all five combat charters, save/load, both endgame
screens untested). It still took **A2 state integrity** outright: it has a
real `new`/`load`/`quit` reset and dead monsters stay dead, against the
anchor's resurrect-on-load and its `-1 HP` dead-save brick.

**Both artifacts remain UNWINNABLE with no win path anywhere in either tree
(item 31), and each ships exactly one item authored into the registry and
into no room** — the candidate's is its ONLY armour, so a fully-correct
armour mechanic can never be exercised. That places the next lever: extend
the design gate's coverage check from verbs (89b3b44) to CONTENT — every
authored entity needs a placement owner, and the win path needs one too.

Throughput note: 118 cyc / 59 cyc/h against the stub arm's 195 / 97.5.
Unseparated causes — the strip's per-turn replay prefill vs simply more
context per interact turn against a real world. `LLMVP_THINK_STRIP=0` is the
clean A/B if it matters.

Record: `dev/blind_panel/records/flight_20260815_guardian_vs_gptoss_fixed.md`.

---

## 2026-08-17 — FRONTIER scorecard: muse-glimmer-30b COMPLETED artifact (out-of-band, never moves the ladder)

**Delivery: B(frontier) 4–0 · Character: B 6–0 · OVERALL: FRONTIER.** No
split, no CLOSE flag. Candidate = the first COMPLETED session-mode mission
(tier_20260816-150520/arm01: 59/59 goals, final gate SUCCESS, 1663min, 5
documented seams). Judge: ONE claude-opus-5, FLIGHT_PROMPT verbatim,
candidate on A (rotation honored).

The candidate **WON its own game** (second WON muse artifact ever), 46/47
conformance, and — for the first time in the campaign — BOTH artifacts show
zero seam bugs, zero unplaced entities, fully-connected room graphs. The
campaign's historic killers are gone from our side; what separated the
frontier was DEPTH: stateful monster AI vs one-line behaviour tags,
serialized combat state vs monster HP dropped on save, tense randomized
combat vs deterministic arithmetic.

**Decisive defect (ours): `flee` permanently deletes the fled monster —
boss included — via an unserialized in-memory set; one flee at the summit
silently bricks the run.** Worse for the framework: a SHIPPED test asserts
the bug as correct, inside a red suite (6/29 failing) whose filenames are
quality-gate goal descriptions verbatim
(`test_untested__flee_command_was_not_exercised_by_the_`). Every gate round
"verified" flee by observing the flee MESSAGE; none asked what flee should
MEAN. Semantics, not presence, is the next verification lever — and authored
tests must not ship red, must not encode goal prose in filenames, and must
not ratify observed behaviour as intended behaviour.

Record: `dev/blind_panel/records/flight_20260817_frontier_vs_completed.md`.

---

## 2026-08-19 — GUARDIAN: qwen3.8-27b first arm SWEEPS 10-0 (ladder-bearing)

**Delivery: B 4–0 · Character: B 6–0 · OVERALL: candidate.** No split, no
CLOSE flag. Judge: ONE claude-opus-5, FLIGHT_PROMPT verbatim, candidate at B
(rotation honored). Record:
`dev/blind_panel/records/flight_20260819_guardian_vs_qwen38.md`.

**The candidate beat the Guardian on an INCOMPLETE artifact.** Its arm ended
on cycle exhaustion at 23/35 goals — 12 functional goals never verified,
including the entire save/load and boss arc — and it still took every axis.
Conformance 47/47 (NEAR-FULL) against the anchor's 42/47
(SIGNIFICANTLY-DEVIATED; trigger = CORE-LOOP, no win state anywhere in the
anchor's tree). Zero seam bugs, 9/9 rooms reachable, zero unplaced entities,
and — the B7 line that has charged every previous candidate — the judge
needed NO source knowledge to play it.

WINNABLE-NOT-WON, and the distinction matters: every link on the win path
fired in play (prism dispels the shadow form, `_kill_monster` sets the won
flag, victory screen exists). The judge reached boss 20/100 with the prism
spent and lost to encounter BALANCE across 60+ attempts. That is a tuning
gap, not a broken chain.

**THE FRAMEWORK FINDING, and it reframes goal %.** The mission ledger called
save/load and the boss arc unreached; the judge found save/load round-tripping
mid-fight state (monster HP, boss_phase, per-room contents, dialogue nodes)
and the two-phase weakness working end to end. **Goal % measures VERIFICATION
progress, not build completeness.** The build phase shipped these; the
functional sweep never got to confirm them before the cycle budget ran out.
Any reading of "23/35" as "two-thirds of a game" was wrong — and this is the
second warning this month that the goal ledger is design-relative and cannot
be read as artifact quality.

Charged against the candidate for later work: encounter balance at the boss
(the only thing between this and a WON artifact), a shipped `tests/` package
with zero tests behind a documented `make test` target, `s`-means-status
colliding with directional single letters, and the title screen not honouring
`load`.

---

## 2026-08-19 — FRONTIER: qwen3.8-27b loses 2-8, and the loss changed shape

**Delivery: A(candidate) 2 – B(frontier) 2 · Character: A 0 – B 6 · OVERALL:
FRONTIER.** No split, no CLOSE flag. Out-of-band scorecard — never moves the
ladder. Record:
`dev/blind_panel/records/flight_20260819_frontier_vs_qwen38.md`.

**Read against the baseline, this is the real measurement.** The Guardian
sweep hours earlier was a REGRESSION CHECK (operator: 3.6-27b also beat the
Guardian handily). This is the same anchor that beat the muse COMPLETED
artifact **10-0** on 08-17. The qwen3.8 artifact — INCOMPLETE, ended on cycle
exhaustion — took **two Delivery axes** off it:
  * **A2 state integrity** — it round-trips a MID-COMBAT save (monster HP,
    boss phase, turn parity) and resumes inside the same fight; the frontier
    refuses to save in combat at all.
  * **A3 robustness** — zero tracebacks across five nested EOF prompts,
    against the frontier's unhandled EOFError at its own title screen.

Character stayed **0-6**, the identical sweep muse suffered: ambition,
imagination, felt play, craft, workability, documentation.

**CAMPAIGN MILESTONE — the historic killers are gone from both sides.** The
judge: *"neither artifact had the cross-module seam bug or the placement
defect that has decided every prior flight... A lost this flight on NUMBERS —
a boss the player cannot beat and a `flee` that voids the world's own gates —
and on prose, not on a mismatched identifier."* Both graphs fully connected,
both registries fully placed, both parsers accepting the names their rooms
print. Seven prior artifacts died on placement alone.

**WHAT BEAT US, measured not estimated.** The boss is winnable at **~0.3%**
(best cell 19/6000 across a 20,000-trial Monte Carlo run against the
artifact's OWN combat.py, with a policy search over heal thresholds and
routes); 39 real playthroughs, zero wins. The Guardian judge had called this
"balance" from feel — this one quantified it. Second decisive defect, new
this flight: **`flee` clears combat but leaves the player standing in the
monster's room**, free to loot it and walk out, so every guard in the world
is optional. Third: a healing item used at full HP is consumed and destroyed.

**THE STANDING GAP IS NOW GAME DESIGN, NOT WIRING.** Two artifacts in a row
have shipped connected worlds with no seam bugs and lost Character 0-6 on
prose, systems depth, and encounter tuning. That is a different problem from
the one the framework was built to solve, and no amount of verification
hardening addresses it.

---

## 2026-08-19 — GUARDIAN: gpt-oss grinder candidate LOSES 3-7 to the gpt-oss anchor

**Delivery: A(anchor) 3–1 · Character: A 4–2 · OVERALL: ANCHOR.** No split, no
CLOSE flag. Record:
`dev/blind_panel/records/flight_20260819_guardian_vs_gptoss_grinder.md`.

**Same model family, sixteen days apart** — the Guardian anchor is itself a
gpt-oss artifact (banked 08-03), so the checkpoint is held constant and the
framework is nominally the variable. **But the comparison is NOT clean and
must not be read as a framework regression:** the candidate was WALL-BOUND at
18/30 goals after 121 min and never reached its quality gate even once, while
the anchor is a completed artifact. An unfinished run lost to a finished one.

**THE RESULT THAT MATTERS IS THE LEDGER AUDIT, AND IT EXONERATES THE SWEEP.**
The candidate's 12 open goals map almost 1:1 onto the judge's unmet checklist
items — `use` (item 6, an `AttributeError` crash on a dispatch branch whose
`_handle_use` was never written), `talk` (9), `flee` (11), boss phases (28),
win path (31), restart (33), the unread `weaken_factor`, the unread
`behavior` field, and unpersisted room state. **Every substantive defect the
judge found was already on our open list.** The functional sweep did not
false-pass them; the wall arrived before the repair loop could.

ONE genuine false pass out of 18 completions: `Help command lists all
available commands` completed, but help omits `status` — a verb that is
implemented and whose own goal passed. Worth a look at what the help charter
actually checks.

Also notable, and charged by the judge as interaction: the artifact ships a
**RED test suite** — `pytest tests -q` gives `1 failed, 3 passed`, and the
failure is `test_use_consumable_item_heals_player`, i.e. the framework
authored a test that correctly catches the artifact's worst bug. Read
together with the open-goal list, that is the authored-test loop working:
it wrote the test, the test failed, and the goal stayed open. It shipped red
only because the wall staged the artifact mid-repair.

Judge's summary of the pair: both are UNWINNABLE with no win state anywhere
in either tree; "a broken destination beats an absent journey" — the anchor
kept combat tension and a transforming boss, while the candidate's
equipment bonus is applied twice across a module boundary, making it
unloseable after the breastplate (final boss killed at 100/100).

### Addendum (same day) — attribution vs the 08-15 pre-stack baseline

CORRECTION to the entry above: the Guardian anchor was ALSO taken under a 2h
wall (operator), so "an unfinished run lost to a finished one" was wrong —
the comparison IS partially framework-attributable. The controlled baseline
is flight_20260815_guardian_vs_gptoss_session: same model, same anchor, same
2h wall, same session mission, PRE-dating the prompt stack. That arm lost
2-8 (Delivery 2-2, Character 0-6); today's lost 3-7 (Delivery 1-3,
Character 2-4). Three axes flipped:

+B6 imagination (HIGH confidence, attributable): the 08-15 arm WAS the
  content-brief-dedup incident (2-room stub, items named "Placeholder";
  fixed 03ffa69). Briefs restored -> a named coherent kingdom the judge
  preferred over the anchor. The flip is that fix paying out ~1:1.
+B9 workability (MED-HIGH, attributable): 08-15 shipped 3/7 junk failing
  tests (wrong-module imports, bare except); 08-19 shipped 3 passing + ONE
  RED test correctly asserting `use` should heal — intended-behaviour
  expectations, the rule-2c (dd7af76) signature, inverse of muse's
  flee-ratifying test. Judge credited the red suite by name. The
  mod-probe half of the axis is build maturation, not prompts.
-A2 state integrity (attributable as COST, not quality regression): 08-15
  reached 28/32 with save/load wired; 08-19 hit the wall at 18/30 with
  save/load OPEN — flagged, never false-passed. The wall-time went to
  (a) building a real 8-room world instead of a stub (B6's price),
  (b) stricter role-semantics verdicts driving more repair cycles, and
  (c) ~30min in the diagnosis-evasion loop (file_ops guard gap).
  The stack traded goals-per-wall for correctness-per-goal.

The seven unmoved axes are the null result: session-mode gpt-oss character
(missing verbs, thin combat agency, doc drift) is model-innate; the prompt
stack neither caused nor cured it. n=1 judge per flight; read flips, not
margins.

### Second addendum (same day) — baseline corrected to the FIXED 08-15 arm

The addendum above used the 08-15 STUB arm as baseline; operator: that run
carried the catastrophic escalate-path loophole and is not comparable. The
clean pre-stack baseline is flight_20260815_guardian_vs_gptoss_fixed (same
model, same anchor, same 2h wall, session mode, content-brief fix live):
it lost 4-6 (Delivery 1-3, Character 3-3), winning A2/B6/B9/B10.

Revised attribution vs the clean baseline (today: 3-7, winning A3/B6/B9):
- B6 and B9 are HELD wins inherited from the 08-15-era fixes, NOT evidence
  for the recent prompt stack. The earlier addendum over-credited the stack.
- The correct-red test survives sub-axis (junk-red suite -> one red test
  naming the worst live bug), but CoT review (third pass) reassigns its
  credit: the authoring CoT starts toward pinning observed behaviour
  ("assert that using a consumable does not heal") and self-corrects via
  the pre-existing MUST-FAIL contract, with zero rule-2c echoes in either
  run's test-author thinking. Rule 2c's marginal contribution: unverified.
  Where dd7af76 IS verbatim-verified is the VERDICT side: 17/27 of the
  08-19 evaluate turns quote the "intended role / message is not the
  mechanic / check the world agrees" directive in their own reasoning
  (0/36 in the 08-15 baseline), and equip-class verdicts went from 4/6 to
  10/10 consequence-checked — the stricter correct fails that drove the
  contested-goal repairs.
- The three flips (-A2, +A3, -B10) are n=1 single-axis moves with no
  plausible stack mechanism (the stack touches none of artifact EOF
  handling, README authoring, or build-phase save code). Defensible
  residue: throughput — 20/30 -> 18/30 at the same wall, ~30min of it the
  file_ops evasion loop — consistent with save/load staying unwired (A2).
- CONCLUSION: at 2h-grinder scale the stack's head-to-head effect is small
  and wall-dominated. PRECISION (third pass): the stack spans 14 prompt
  files + SOUL.md across 8 commits, and the run DID exercise its
  interact-side half heavily — charter_function consequence criteria on
  ~18 charters, evaluate_rules world-check verdicts on every goal, and
  author_test rule 2c (the correct-red test) — which is exactly where the
  two traced effects sit: the red test (win) and the stricter contested
  verdicts (throughput cost). What was NOT exercised is the gate-side half
  (summarize/judge_finding/evaluate_ux_session/explorer charter, zero gate
  runs), where the noise-reduction wins live. Those remain unmeasured for
  gpt-oss; a gate-inclusive run is the measurement that would show them.

---

## 2026-08-19 (evening) — GUARDIAN: the rerun WINS 8-2 — first gpt-oss Guardian win

**Delivery: A(candidate) 3–1 · Character: A 5–1 · OVERALL: CANDIDATE.** No
split, no CLOSE flag. Ladder-bearing. Completability: **WON** — a real
two-sided ending, reached and reproduced — against the anchor's UNWINNABLE.
Record: `dev/blind_panel/records/flight_20260819_guardian_vs_gptoss_rerun.md`.

**The framework-longitudinal series closes its arc.** Same model family,
same anchor, same 2h wall:
  2-8 (stub arm) → 4-6 (content briefs) → 3-7 (role semantics) →
  **8-2 (collapsed diagnose, uncapped investigation — 8e1e1cf)**
Run-side, the final step's like-for-like deltas: junk-target diagnoses
11→0, goals 18/30→24/32, and use/talk/attack/flee/combat-rounds verified
in-run — the exact verbs whose absence decided the morning flight. The
judge's B5/B6/B7 justifications (a BossPhase enum, behaviour-driven
monsters, a fight you can genuinely lose, item text doing narrative work)
describe systems that exist BECAUSE the repair loop stopped burning its
wall on evidence-free edits.

Charged for next round: the id-only parser refusing the display names it
prints (B7 nearly flipped; B8 lost on it — a wall in front of a finished
game); help FALSE-PASSED in-run for the second consecutive run while
omitting examine/status/go/restart; the phantom "You save." in combat;
three uncaught tracebacks; the inert crystal shard; zero-damage regular
monsters; shipped debug litter and a 4-of-5-failing test suite.

Framework note: the sweep's blind spot on the parser wall is structural —
charters are authored FROM the data files, so the operator plays with
id-knowledge a player cannot have. The judge's "knowledge a player has no
way to obtain" charge applies to our own verification path.

## 2026-08-20 — FLOOR RECALIBRATION: devstral floor rerun loses 0-4 / 1-5 to the sitting Guardian

**Delivery: A(Guardian) 4–0 · Character: A 5–1 · OVERALL: GUARDIAN.** No
split, no CLOSE flag. Candidate rotated to B. Devstral's single axis is
B6 imagination (the Gothic Castle, the moonflower garden, the inscribed
locket — "the only real prose in the packet"). Completability: BOTH
UNWINNABLE, at different depths — the anchor dies to closed combat
arithmetic in the throne room; devstral's artifact is UNENTERABLE (the
title command `new` raises NameError). Record:
`dev/blind_panel/records/flight_20260820_floor_vs_guardian.md`.

**Why it exists**: the guardian-candidate promotion checklist requires a
floor recalibration before the anchors move. Answer: **the ladder is
monotone** — floor << sitting guardian (this flight, 9-1 aggregate) <
guardian candidate (8-2, 08-19 evening). Devstral on the CURRENT
framework (collapsed diagnose + write-tests-to-fail) is decisively
below the 2026-08-03 anchor the candidate just retired.

**Run-side context the blind record corroborates**: devstral diagnosed
its own fatal defect correctly ~24 consecutive times ("Add 'from models
import Player'") but named the target symbol BARE where the symbol
table is qualified (GameEngine.initialize_game), so every repair routed
to add_symbol and appended the orphan module-level initialize_game the
judge found "as the same orphan-repair pattern as A". Six boss consults
fired; the last several DELIVERED (provider fixed in-run, 9ea48a1) and
named the same one-line import — advice the model had already given
itself and could not apply. Note the judge found the SAME orphan
pattern in the GUARDIAN's game.py: the add_symbol crack is not
devstral-specific; devstral is the first model that could not recover
from it. The rule-9 inverted test the acceptance gate vetoed in-run is
the one the judge quotes: it "asserts [the bug] as the expected result
and monkey-patches around it rather than adding the import."

**Floor-character verdict, per the operator's pre-run bet**: partially
inverted. The bet was "forced into work it has a difficult time with"
(write-tests-to-fail). What the run showed is sharper: analysis correct
and stable, execution address-blind — devstral can SAY the fix but not
SPELL where it goes, and the acceptance gate correctly refused every
sham pass (the false-pass channel the old framework left open is now
closed to it, which is exactly why 10/31 instead of a padded number).

## 2026-08-20 — FLOOR DISPLACEMENT: the rerun LOSES 2-8 to the sitting floor — anchor stands

**Delivery: B(Floor) 4–0 · Character: B 4–2 · OVERALL: FLOOR.** No split,
no CLOSE flag. Candidate rotated to A. Same model on both sides —
devstral-2-small-24b under the current framework (rerun) vs under the
2026-08-03 framework (anchor). Record:
`dev/blind_panel/records/flight_20260820_devstral_vs_floor.md`.

The rerun takes exactly its two authored-world axes — B5 ambition (it
alone attempted the hidden-weakness chain end to end) and B6
imagination — and loses everything a player can touch. Conformance
INVERTS the outcome-relevant panel: rerun 35/47 SIGNIFICANTLY-DEVIATED
(unenterable, no win state in the tree) vs anchor 41/47 NEAR-FULL
(runs, plays 4 rooms, but 5 of 9 rooms are a disconnected component
holding the boss, the weakness sword, and 3 of 4 NPCs — and every NPC
is unspeakable via a dialogue-condition vocabulary mismatch).

**Anchors after the 08-20 pair: FLOOR STANDS, ladder fully ordered:**
devstral-rerun < floor-20260803 < guardian-20260803 < candidate-20260819.
The operator's pre-flight read (one category off the guardian → slight
edge over the floor) did not hold: the old-framework artifact RUNS, and
running beat authoring 8-2.

**Same-model two-framework reading**: the current framework made
devstral attempt MORE (weakness chain, title menu, twice the monsters,
real prose) and closed its false-pass channel — and it could not carry
the added ambition through its own seams. For the floor model, the
heavier standards are a tax the model pays in delivery.

**Orphan pattern, third sighting**: the judge independently flags a
"dedented orphan function at module scope" in BOTH trees
(initialize_game in the rerun, equip_item in the 08-03 floor) — with
the guardian's orphan __init__ that is three artifacts, two models,
three framework eras. The add_symbol bare-name routing crack
(ast_actions.py Phase D) now has a case file spanning the whole anchor
shelf.

## 2026-08-20 — FLOOR DISPLACEMENT, second attempt: the continuation WINS (CLOSE) — first WON-class devstral artifact

**Delivery: A(Floor) 3–1 · Character: 3–3 (no direction) · OVERALL:
B (CANDIDATE) — SELF-FLAG: CLOSE.** Candidate rotated to B. The
candidate is the same workspace as the morning's 1-9 loser, continued
100 min under the c0417a8 prompt fix (module_statement in the schema
block): 16/31 gate-verified goals. Record:
`dev/blind_panel/records/flight_20260820_continuation_vs_floor.md`.

The judge rested the overall on the rubric's two elevated facts, both
pointing the candidate's way: **WON vs UNWINNABLE** (The Dark Sovereign
killed at 5 HP; the anchor's boss sits in a 3-room island nothing links
into) and **placement clean 8/8 vs both placement failure forms at
once** (anchor: 5 of 9 rooms orphaned; boss, weakness sword, 3 of 4
NPCs stranded; conversation 100% dead via the condition-vocabulary
seam). The tension is recorded verbatim: Delivery went 3-1 to the
anchor, and the judge names what would flip the call — weighting
source-blind playability first, since the candidate never prints its
snake_case ids ("a source-blind player is stopped on turn one") and
`save` still NameErrors (the third import seam, unfixed at park).

**The same-day pair now measures the prompting gap directly**: same
model, same anchor — 2-8 in the morning without module_statement in
the schema block; winner-with-CLOSE in the afternoon with it. The
operator's characterization stands in the ledger: the anchor's ~29
in-run goals rode the old framework's open false-pass channel; the
candidate's 16 are honest. Blind play preferred honest-16's ceiling
(a winnable, fully-connected castle) over inflated-29's floor.

**Anchor consequence: HELD FOR THE OPERATOR.** A CLOSE overall against
a 3-1 Delivery deficit is a displacement case, not a sweep. If
promoted, PROVENANCE should carry the judge's flip condition and the
known unfixed defects (id-only parser, save NameError, no terminal
states, 4/6 failing shipped tests).

## 2026-08-20 — MODE CONTROL: the BATCH arm LOSES 0-4 / 3-3 to the sitting floor

**Delivery: B(Floor) 4–0 · Character: 3–3 (even, not a split) · OVERALL:
B (FLOOR).** No CLOSE flag. Candidate rotated to A. Record:
`dev/blind_panel/records/flight_20260820_batch_vs_floor.md`.

Same model, same current framework, same wall, same prompt fixes as the
session continuation — **mode was the only variable**, and the anchor is
itself a batch-era artifact, so this flight isolates framework-era change
with mode held constant while the continuation flight varied both.

**THE MODE QUESTION IS SETTLED for devstral** (three flights, one day):
  session continuation (16/31) vs floor → CANDIDATE wins (CLOSE)
  batch arm            (12/31) vs floor → FLOOR wins 0-4 / 3-3
The session walk shipped a fully-connected 8/8 world with every entity
placed; the batch arm shipped a one-way orphan holding the only healing
item, an unplaced NPC carrying a whole three-state dialogue tree, and an
unplaced chest — the same placement pathology the batch-era anchor has.
Session structural is this model's mode. Consistent with muse (session
= first WON artifact) and with gpt-oss's session loss being a
content/charter failure rather than a placement one.

**Why the batch candidate lost, per the judge**: "a player cannot obtain
a single item in A" (handle_take matches ids, `look` prints no item
list, no surface ever shows a snake_case id); a process-killing
AttributeError on bare `talk`, which its own help advertises; a valid
save silently discarded behind a bare except hiding an unimported
Player; combat that reaches across rooms; monsters that re-encounter
forever (room id compared against a monster-id set); and NO win or
defeat state anywhere in the tree. Both artifacts scored 41/47; the
candidate is SIGNIFICANTLY-DEVIATED and the anchor NEAR-FULL purely on
terminal states.

**Anchor status unchanged: the 08-03 floor STANDS.** The only live
displacement case remains the session continuation's CLOSE win, still
held for the operator.

**New anchor defect on the record** (no prior flight caught it):
`.gitignore` line 50 excludes `*.yaml`, so the anchor's own documented
git-clone workflow produces a tree with no world.yaml and dies at
FileNotFoundError. It cost the anchor B10 in this flight and should be
noted in any future use of this artifact.

## 2026-08-20 — ANCHOR RULINGS (operator)

**FLOOR: PROMOTED.** `floor-devstral-20260803` → **`floor-devstral-20260820`**
(the session continuation, 16/31, CLOSE win). Frozen byte-identical with
PROVENANCE; LADDER.md updated; the retired anchor stays in the tree as
comparison history. Reasoning on a CLOSE margin, in the operator's terms:
the axes that moved are DESIGN-phase axes and they moved in BOTH devstral
runs of the day, so keeping a pre-change artifact as the floor would leave
the anchor dominated on design by the current framework while execution
differences merely measure other model axes — a floor that lags the
framework weakens its own integrity as a reference.

**GUARDIAN: NOT YET PROMOTED — evidence gate set.** The gpt-oss candidate
(`guardian-candidate-gptoss-20260819`, 8-2) is judged "solidly convincing
against the original," but the guardian's position is LESS SELF-REFERENTIAL
than the floor's: it is the rung many different models are measured
against, so the open question is whether the SITTING guardian has
atrophied under the framework changes rather than whether the candidate is
strong. A same-family win cannot answer that.

**THE GATE — two cross-model probes, queued after qwen3.8 completes:**
  1. `gemma-4-31b` — the closest call ABOVE (ledger: "three named
     coin-flips" vs the guardian; a second judge was already owed).
  2. `qwen3-next-coder-80b-a3` — the closest call BELOW (one of the two
     protocol-mandated second judges, METHODS §6).
Both get a standard 2h arm on the CURRENT framework, then a blind flight
against the SITTING guardian.

**THE BASELINE, stated numerically so the comparison cannot drift**
(v2.0 epoch, five-axis instrument, LADDER.md placement table):
  * `gemma-4-31b` — GUARDIAN **lost 0–5** (three axes named coin-flips,
    which is why a second judge was owed); FLOOR lost 3–2.
  * `qwen3-next-coder-80b-a3` — GUARDIAN **lost 0–5**; FLOOR lost 4–1.
Both were placed tier 2, LOW, below the then-floor. Note the instrument
changed (v2.0 five axes → v2.1 ten axes, two panels), so the comparison
is DIRECTIONAL — did a model that was swept by the sitting guardian now
beat it — not axis-for-axis arithmetic.

**THE PROBES ARE NOT EQUALLY CLEAN — operator flag, verified in config,
recorded BEFORE the arms run:**

* `qwen3-next-coder-80b-a3` is the **DECISIVE** probe. Its config is
  `thinking_available: false`, `thinking: "off"` — a dial-less
  non-thinking coder. The thinking-turn changes cannot touch it by
  construction, so its model-side conditions are IDENTICAL between its
  0–5 baseline artifact and the new arm. Framework is genuinely the
  only variable.
* `gemma-4-31b` is **CORROBORATING ONLY — confounded, doubly.** Its
  0–5 baseline was set by an artifact its own config header describes
  as "achieved with thinking effectively OFF (the run predates the
  medium→`<|think|>` [fix])… Expect headroom with thinking ON." Since
  then it gained (a) the think-activation fix (ec5d54c — `<|think|>`
  had been served as literal bytes on every gemma run ever) and (b)
  the router's requested thinking turns. Operator's read: it sat in
  slow-grinder territory on one thinking turn, muse-like, and will
  likely settle into contemplator more cleanly now. So a gemma
  reversal has a model-side explanation available and cannot carry the
  atrophy claim alone. (`tier.league: contemplator` affects only
  `extend` eligibility, not the wall — both arms are like-for-like 2h.)

**Decision rule (pre-registered):**
  * **BOTH reverse** → the sitting anchor has atrophied relative to the
    current framework; promotion to the stronger artifact is warranted.
  * **Only `qwen3-next-coder` reverses** → still substantial evidence of
    atrophy, since that probe is confound-free; promotion warranted on
    the operator's judgement, with the single-probe basis noted.
  * **Only `gemma` reverses** → NOT atrophy evidence. The thinking
    changes are the likelier cause; the guardian holds.
  * **NEITHER reverses** → the sitting guardian is still a live rung;
    the candidate's 8–2 reads as same-family framework gain and the
    guardian holds.
Recorded before the arms run so the reading cannot be fitted to the
result afterwards.

**MISSION MODE FOR THE PROBES — `game_challenge_tier_session`, decided
without the operator present (overnight, 2026-08-20) and recorded as a
judgement call rather than a default.** `tier run` defaults to the BATCH
mission, so this is an explicit override. Reasoning: the gate asks
whether the sitting guardian has atrophied relative to what the current
framework produces, and the artifact that would replace it is a SESSION
artifact — so the probes must be built the same way or they answer a
different question. Mode is held constant across both probes. The known
cost of this choice: the same day's mode-control flight showed session
vs batch is worth a whole verdict on devstral, so a batch-favouring
model (qwen3-next-coder's cleanest-of-epoch run shape was a 6/6 batch
turn at cycle 1) may be handicapped here. If a probe fails to reverse,
check its structural mode before reading it as evidence the guardian
holds.

## 2026-08-22 — GUARDIAN GATE RESOLVED: the decisive probe LOSES; the anchor HOLDS

**Delivery: A(Guardian) 3–1 · Character: 3–3 TIED (not a split) ·
OVERALL: GUARDIAN.** No CLOSE flag. Probe rotated to B. Record:
`dev/blind_panel/records/flight_20260822_qwencoder_vs_guardian.md`.

**The pre-registered rule decides this, as written on 2026-08-20 before
either arm ran.** `qwen3-next-coder-80b-a3` was named the DECISIVE probe
because it is dial-less (`thinking_available: false`) and therefore the
only one of the two immune to the requested-thinking confound. It did NOT
reverse its v2.0 0–5 sweep — it lost again, on a wider Delivery margin
than the character panel could offset. The rule's remaining branch is
explicit: **a gemma-only reversal is NOT atrophy evidence.** So the gate
is closed regardless of gemma's pending arm.

**RULING: the sitting guardian `guardian-gptoss-20260803` HOLDS.** The
gpt-oss candidate's 8–2 stands as a same-family framework gain, not
proof the anchor decayed. `guardian-candidate-gptoss-20260819` stays a
CANDIDATE; promotion is not warranted on this evidence.

**What the operator's other hypothesis gains instead:** the challenge has
grown with the framework (20 → 36 goals, two-phase bosses, dialogue
state), and a no-think coder that posted "the epoch's cleanest shape" on
the older brief may now sit below the line the current brief draws. This
reads as a PLACEMENT result, not a broken run — and the probe's own
run-shape supports it: escalation interceded essentially never across ~6h
(one forced boss consult total), because the gate counts failed ATTEMPTS
per goal while this model fails by WANDERING inside a single session,
which an attempt counter cannot see.

**The probe's artifact — a total cross-file identifier seam.** 7 of 8
rooms reachable, but 1 of 6 items, 1 of 5 monsters, 1 of 2 NPCs and
**0 of 1 boss**: `rooms.yaml` references ids present in no registry while
the registry's real entities — including the boss `malgath_the_hollow`
and the weakness item `void_shard` — are placed in NO room at all. Both
placement failure forms at once, plus a stranded `altar_chamber` whose
back-link exists and whose way in never did. Two archetype seams stopped
the judge: a parser taking `tokens[1]` so the game refuses every name it
prints, and `process_combat_turn()`'s narration string discarded by its
only caller (so `quit` printed "You defeated Goblin Scout!" and did not
quit).

**THE SYMMETRY WORTH KEEPING:** both artifacts are UNWINNABLE with **no
win path anywhere in either tree** — grep finds no victory language in
the guardian's, and only `quit`'s "GAME OVER" in the probe's. Two models,
two framework eras, the same absence. That is the campaign's most
transferable finding to date and belongs in any future brief revision.

## 2026-08-22 — FRONTIER SCORECARD: qwen3.8's COMPLETED artifact TIES the frontier on Delivery

**Delivery: 2–2 TIE · Character: FRONTIER 5–1 · OVERALL: FRONTIER.** Not
flagged CLOSE. Out-of-band scorecard, not ladder-bearing; METHODS §5
family caveat applies (Opus judge, Claude-authored frontier). Record:
`dev/blind_panel/records/flight_20260822_qwen38_vs_frontier.md`.

**THE BEST LOCAL ARTIFACT THE CAMPAIGN HAS PRODUCED, and not by a
little.** Firsts, all of them:
  * **47/47 conformance, zero unmet, NEAR-FULL** — no local artifact had
    ever swept the checklist. The sitting guardian scores 41/47
    SIGNIFICANTLY-DEVIATED on the same instrument.
  * **WON**, victory reached and reproduced.
  * **11/11 rooms reachable, ZERO unplaced entities** (8/8 items, 4/4
    monsters, 3/3 NPCs). The campaign's most common decisive defect —
    seven prior artifacts, including one of our own anchors — absent.
  * **ZERO tracebacks across the whole robustness battery**, including
    EOF at every prompt and a corrupted save. The FRONTIER crashed twice
    (uncaught EOFError at its title prompt, rc=1, and at quit-confirm).
  * **No seam bug stopped the judge on either side** — the first flight
    in the campaign where BOTH artifacts pass the placement audit
    outright.

**It TIED the frontier on Delivery**, taking A3 robustness and A4
delivered scope (11 rooms vs 9, 8 items vs 7, 3 NPCs vs 2, 6 genuine
passing tests and a real pyproject/ruff setup vs none). It lost A1 and
A2 — A2 on the one materially actionable defect in the tree: **monster
HP is not saved**, so a reload heals a wounded monster (13/18 wolf
restored to 18).

**It lost Character 5–1, on DESIGN grounds rather than delivery ones.**
The frontier reached further (save-persistent poison, turn-indexed and
HP-threshold monster scripts, a boss whose RESISTANCE flips into the
weakness so the special item is a weapon you must still fight with),
wrote characters with interiority, and shows enemy HP every combat
round. qwen's sigil ENDS the encounter rather than shaping it, and its
combat hides enemy HP unless the player types `look` mid-fight. Its one
Character win is B9 workability — the engine returns List[str] instead
of printing, which is WHY it is testable.

**READ THIS AGAINST THE PRE-REGISTERED EXPECTATION** in
`llmvp/configs/qwen3.8-27b.yaml` ("matches or modestly beats the
3.6-27B artifact"): settled far on the upside, and the lever was NOT
the depth dial — the medium→low remap measured WORSE on charter
authoring, while the append fast path carried the throughput. Run
shape: mission COMPLETED 44/44 (3 quality-harvested), 109 work cycles
(the fastest completion any model has managed on this challenge), ~36h
traced at 96.6% inference-bound, 96.9% prefix reuse, ZERO degenerations
across ~1,890 calls.

**THE DESIGN GAP IS THE CAMPAIGN'S NEXT LEVER.** Delivery is now at
parity with a one-shot frontier; character is where the five axes went.
Combat legibility (show enemy HP) and a weakness that shapes rather
than ends an encounter are two concrete, cheap changes to the brief or
the charters that would close most of it.

## 2026-08-22 — GUARDIAN GATE PART 2: gemma also fails to reverse — GATE CLOSED, ANCHOR HOLDS

**Delivery: 2–2 EVEN · Character: GUARDIAN 5–1 · OVERALL: GUARDIAN.**
No panel split (an even panel has no direction to contradict). Probe
rotated to A. Record:
`dev/blind_panel/records/flight_20260822_gemma_vs_guardian.md`.

**BOTH PROBES HAVE NOW LOST. The gate registered 2026-08-20 — before
either arm ran — is closed from both sides:**
  * `qwen3-next-coder-80b-a3`, the DECISIVE confound-free probe: lost.
  * `gemma-4-31b`, corroborating only: lost here.
**RULING: `guardian-gptoss-20260803` HOLDS.**
`guardian-candidate-gptoss-20260819` remains a CANDIDATE; the gpt-oss
8–2 stands as a same-family framework gain, not evidence the anchor
decayed. Nothing in the ladder moves. FLOOR remains
`floor-devstral-20260820`.

**THE CONFOUND CUT THE OTHER WAY, WHICH IS THE FINDING.** Gemma entered
this arm with every advantage the campaign could give it — thinking
restored (6a87aca; its 0–5 v2.0 baseline was set with the dial silently
OFF), honest CoT telemetry (829fd91), the class-attribute repair route
(19d61d2), grinder league so the wall rather than a stale cycle cap
bounds it — and a RUN that improved 45% (11/30 → 16/31, the `help` goal
that cost an hour landing first-pass, zero symbol-table fallbacks). It
still lost, and lost Character 5–1. **Run-shape gains and artifact
placement are different axes; the framework fixes are real and did not
move the placement at all.**

Conformance is where the gap is starkest: **gemma 30/47 firing BOTH
triggers** (17 unmet ≥ 10, AND core-loop item 31 absent) against the
guardian's 41/47 firing only core-loop. The verbs `go`, `examine`,
`attack`, `flee` appear NOWHERE in gemma's tree — four of the five its
own README documents — and its combat loop reads no player input at
all: the fight scrolls past on room entry with zero decisions in it.
Its boss is unkillable in principle (150 HP vs a maximum deliverable
105, the only armour sitting inside the auto-fighting boss room).
Charged interaction-side: TWO SHIPPED FAILING TESTS, one asserting an
`examine` command the tree never implements.

**THE SYMMETRY, NOW THREE FLIGHTS DEEP:** six artifacts, four models,
three framework eras — every one UNWINNABLE with **no win state
anywhere in its tree**. The judge's line is the one to keep: *"A seam
bug is what stopped me in B. It is not what stopped me in A — in A
there was nothing to stop."* This is the single most repeated finding
of the campaign and belongs at the top of any brief revision.

## 2026-08-22 — INTAKE: NVIDIA Nemotron 3.5 Lightning 30B-A3B → TIER 3, ARCHIVED (no flight)

**Ladder unmoved.** No blind flight was run and none could have been: the
artifact does not launch, so there was nothing for a judge to play. This is a
placement on an objective failure, not a comparative verdict.

**Run**: `tier_20260822-155240` · structural phase only · terminated
`status='completed'` after 10 cycles in ~25 min of a 90 min wall. First arm of a
new format family (`llmvp/formats/nemotron.yaml`, `nemotron_h_moe` hybrid
Mamba-2 + MoE, binary `enable_thinking`).

**Pre-registered expectation** (config, written before the run): *"clears the
design gate and reaches the functional block, but lands in the lower half of the
grinder league… If it lands BELOW the design gate, check the FORMAT before the
model."*

**Result against it — half right, and the half it got wrong is the interesting
one.** It cleared the design gate comfortably: eight rooms, a two-phase boss
whose moonstone weakness is gated on the phase, NPC dialogue keyed to boss
state. The format was not at fault; extraction worked, and the design is real.
What it could not do is hold a seam across files.

**Decisive defect — the program cannot start:**

```
main.py:25     GameEngine.from_world(WORLD_MAP, starting_room_id="entrance")
engine.py:443  def from_world(world_map, start_id="entrance")
TypeError: from_world() got an unexpected keyword argument 'starting_room_id'
```

The factory renames the parameter on the way to the constructor; the caller
reached for the constructor's name. The structural sweep visited **both** files
after the mismatch existed and did not flag it — correctly, since the phase is
scoped to syntax/import/lint + data parse-validity
(`flows/code_core/build_structure.cue:8`), and a keyword-argument name is not a
symbol the seam gate resolves. **Charge to the model, not the gate.** The
`completed` status is honest for the phase's actual contract.

**Second seam, more telling:** `world.yaml` describes a *different* eight-room
world than `rooms.py` had already implemented — `tavern / poison_lab /
treasure_vault / study` against `entrance / corridor / lab / vault / arena` —
and no module loads it. The model authored the data file from the design brief
without reading its own prior implementation of the same world. That is a
cross-file-memory failure rather than a coding one, and it is a new shape for
this campaign: the usual seam bug is a mismatched *identifier* between two files
that agree on the world, not two files that describe *different worlds*.

**Also measured:**
- 4 unfenced FILE-marker recoveries in ~25 min — a consistent protocol trait of
  this family, not noise. Pin the fenced form before any rescored arm.
- One long-cycle degeneration abort mid-`world.yaml` (152 distinct 32B n-grams,
  ratio 0.019, aborted at 4096 tokens), recovered on retry.

**Why this failure shape matters beyond the placement.** This campaign's losses
are overwhelmingly wall-bound — models run out of time, not ability. Nemotron
finished in 28% of its wall and failed anyway. It is the rarer
capability-bound loss, and the expectation above named it in advance: 3B active
parameters against a brief that now demands two-phase bosses, dialogue state,
and cross-file identifier discipline.

**Open item this run surfaced (framework, not model):** the seam gate blames the
*importer* when a dependency fails to parse. Three attempts were spent against
`engine.py` because `parser.py` had a model-authored `SyntaxError` and its
symbols therefore read as "called but never defined." The escalation path found
the real file on its own — `read_file` → `read_file` → `run_command` to
reproduce → back to the broken file — which is now the second time in two days
that escalation's ability to *execute* has rescued a detection the structural
path could only mis-target. A free `ast.parse` ordering pass would have put the
broken file first.

## 2026-08-23 — FRONTIER SCORECARD: deepseek-v4-flash COMPLETED artifact loses 0-4 / 0-6

**Delivery: FRONTIER 4–0 · Character: FRONTIER 6–0 · OVERALL: FRONTIER.** No
panel split, no CLOSE flag. Out-of-band, not ladder-bearing; METHODS §5 family
caveat applies. Record: `dev/blind_panel/records/flight_20260823_deepseek_vs_frontier.md`.

**Candidate**: the campaign's THIRD COMPLETED artifact — 28/28 goals, 62 cycles
(27 + 35 across a pause/resume), ~17h, `mission status: completed` through its
own final gate. Run OUTSIDE the tier harness (`ouroboros.py start`, unbounded)
so the league governors never applied. Candidate on **B** (coin flip).

**A good artifact that lost every axis.** 46/47 NEAR-FULL, WON twice, 8 rooms
authored / 8 reachable, **zero unplaced entities** — the campaign's most common
decisive defect absent in both forms, which only two prior artifacts managed.
The judge needed no source reading to win it. Sole unmet item: #26 (distinct
monster behaviours) — `Monster` is a stats-only dataclass.

**All three decisive defects are SEAM-class, not capability:**
1. **The printed name is untypeable.** `parser.py` strips `of` as a stop word;
   `world.py` prints `Handful of Berries`. `take Handful of Berries` →
   "You don't see that here." The judge guessed `berries`. This is the
   campaign's signature defect and it has now appeared in yet another arm.
2. **The boss weakness is declared, promised, and never read.** Documented in
   `world.py`, carried on `models.py` (`weakness_item`, `phase_2_health`),
   written into BOTH NPCs' dialogue — and `engine.py`'s resolver never reads
   it. **The judge won with the starting sword, never taking the medallion**;
   phase 2 is not fiercer (attack=12 in both).
3. **Hidden Grove is reachable and EMPTY** — no item, NPC, monster or feature.
   It exists to be the eighth room, produced by a quality-gate goal that
   demanded a room COUNT. **Counting rooms does not count content.**

Also shipping: `flee` permanently deletes non-boss monsters; the unlocked door
does not persist across save/load; `load` on a malformed save dies with an
uncaught exception; empty input silently prints the whole help block;
`make test` runs zero tests while `requirements.txt` denies the pytest the
shipped tests import.

**Narrowest axis — B9, judge-flagged as the only one that could flip.** The
candidate's module boundaries (`models`/`world`/`parser`/`engine`) are
GENUINELY BETTER factored than the frontier's 651-line `game.py` god-object.
It lost on the modification probe (3 touchpoints vs 2), on having no extension
point for monster behaviour, and on a test target that verifies nothing.

**Two campaign-level findings this flight produced:**

*Goal decomposition granularity is a measurable model trait.* This arm planned
**18** goals against a fleet range of 27–40 (median ~31); qwen3.8 spent seven
goals on combat where this spent one. Coverage was complete but coarse, and the
quality gate then harvested ten more as **defect reports** — finer findings,
never finer decomposition. A capability that happens to work is never
enumerated at all, so the record shows what was FIXED, not what was CHECKED.

*A goal marked complete is not a verified mechanic.* The operator-side
verification during this run confirmed goal 17 (two-phase boss + weakness)
green on the framework's word; the judge disproved it by winning without the
medallion. Likewise a room-graph audit reported "8 reachable, zero unplaced" —
true, and blind to one of those rooms being hollow. **Reachability and
placement do not measure content, and goal state does not measure behaviour.**

## 2026-09-21 — FRONTIER SCORECARD: qwen3.8-flash-next APEX, STRUCTURAL-ONLY, loses 1–3 / 2–4

**Delivery: FRONTIER 3–1 · Character: FRONTIER 4–2 · OVERALL: FRONTIER.**
Panels agreed, no split, not flagged CLOSE. Out-of-band scorecard, NOT
ladder-bearing and NOT a tier placement; METHODS §5 family caveat applies
(Opus judge, Claude-authored frontier). Record:
`dev/blind_panel/records/flight_20260921_apex_vs_frontier.md`.

**THE CEILING IS THE HEADLINE. This artifact stopped at `top_phase:
structural`** — no functional phase, no test gate, no quality gate, no polish.
The 2026-08-22 scorecard that TIED the frontier on Delivery was a COMPLETED
artifact; reading 1–3 against that 2–2 measures the four missing phases, not
the model. Do not put these two numbers in the same column.

All three Delivery-deciding defects are functional/quality-phase work, and all
three were verified in the tree after the verdict:
  * **`flee` does not exist** — advertised in help and README, and the only
    occurrence in the artifact is `README.md:31`.
  * **`examine` is a cross-module seam bug** — `parser.py:63` aliases it to
    `look` and drops the target, `engine.py:435` is `_look(self)`. All 11
    authored `description` strings are unreachable.
  * **`?` crashes the process** — `parser.py:144`, `tokens[0]` unguarded after
    non-alphanumerics are stripped. Uncaught `IndexError` in the main loop.

**What the structural phase alone delivered is the real finding.** WON,
**45/47 NEAR-FULL**, **12/12 rooms reachable with ZERO unplaced entities**
(the campaign's most common decisive defect, absent again), the flight's
**only schema-versioned save** — which took **A2** outright, the frontier
tracebacking `KeyError` where this refuses cleanly — plus **B5 ambition** and
**B9 workability**, the latter on the cleanest modification probe of the two:
a new room, a new weapon and a damage change entirely in `world.json`, zero
Python. A structural-ceiling artifact took three axes off the frontier.

**Campaign first:** a cross-module seam bug that degraded a CONTENT layer
instead of blocking the win. That class has been terminal seven times.

**Quant provenance.** This is Myric APEX MIDDLE. The Unsloth UD-IQ4_XS build
of the same checkpoint was measured head-to-head on matched missions the same
day and deleted afterwards: it orbited three times (parser 105k tokens, engine
105k, main ~40k of thinking), its engine.py turn ended mid-thought without
ever emitting the file, and an escalation shipped an **852-byte stub** whose
`process_command` returns `'Nothing happens.'` APEX produced a 43 KB engine in
**1.46 h against 5.97 h**. The orbit is reduced, not removed — both quants had
exactly one turn over 32k tokens.

**Framework, not charged to the model:** the structural phase reported `8/8
files clean` over a tree containing all three defects above. `.py` files are
only syntax-checked `elif ext in env_config` and there is no env config before
the environment phase; the AST typecheck returns `[]` on `SyntaxError`.
Neither gate can see a wrong binding between two files that each parse.

## 2026-09-23 — FRONTIER SCORECARD: qwen3.8-flash-next APEX, strip ON, functional phase, Delivery LEVEL 2–2 / Character 1–5

**Delivery: 2–2 · Character: FRONTIER 5–1 · OVERALL: FRONTIER.** No panel
split (a level panel points nowhere), not flagged CLOSE — "the nearest this
flight comes to a CLOSE case". Out-of-band scorecard, NOT ladder-bearing and
NOT a tier placement; METHODS §5 family caveat applies (Opus judge,
Claude-authored frontier). Record:
`dev/blind_panel/records/flight_20260923_apex_strip_vs_frontier.md`.

**Tally corrected by the judge.** Its first report said "Delivery: A 3–1"
over axis choices summing 2–2; asked to reconcile (no re-play), it confirmed
the slip and kept every axis. Always re-add the axis lines before recording.

Local took **A2 state integrity** (whole-world save round-trips a fight in
progress; the frontier's save drops its boss's phase-2 bonus), **A3
robustness** (zero tracebacks, EOF clean at every prompt, against the
frontier's three EOF tracebacks), **B5 ambition** (topic-menu dialogue graph,
a re-forming boss with a timed weakness window, a lock-and-key/room-change
layer — the last authored and never wired).

Against the structural-only arm of 09-21 (FRONTIER 3–1 / 4–2): Delivery closed
to level, Character lost B9. Different designs, n=1 each.

**Cycle-capped, not complete:** 30 cycles, 24/57 goals, 33 functional goals
untested. Verified B defects: `talk to <name>` seam bug (parser keeps `to`,
substring name match), monsters that never block, `equip armour` failing (fix
diagnosed, cap landed first), the unwired lock/flag layer.

**Framework, charged to B9 by the judge — produced by the flows, not forced:**
330 dead lines in `main.py`, a shadow `to_dict`/`from_dict` from the two
in-session repairs of `main.py`. The round-trip checker reported its OWN blind
spot (it follows payload producers only as class methods) as an UNVERIFIED
violation naming no file; the session check defaulted it onto `main.py`; the
repair instruction ("Rewrite the SAME file … not opinions") framed it as
`main.py`'s defect; the loop repeated a byte-identical prompt and the second
repair escalated to a full serializer. The model's own thinking named
`save.py` as the real target; returning `main.py` unchanged was available and
never considered. The sweep then renamed correct code in `save.py` on an
INFERRED theory of the checker and closed the goal on the patch's own
validation — the round-trip check was never re-run, and re-run today it
still reports UNVERIFIED (it follows class methods only, under any name).
Chain and fix candidates in the flight record.

**Strip ON did its job** (the reason this arm exists): structural walk 305 →
144 min, 7/7 files in-session, depth at file 5 184k → 21k tokens, 0 context
overflows; the judge judged the model's design, not a keystone rebuilt from a
fragment of its own thinking.

## 2026-09-24 — FRONTIER SCORECARD: qwen3.8-flash-next APEX, contract round-trip checker, loses 1–3 / 1–5

**Delivery: FRONTIER 3–1 · Character: FRONTIER 5–1 · OVERALL: FRONTIER.** No
panel split, not flagged CLOSE. Out-of-band scorecard, NOT ladder-bearing and
NOT a tier placement; METHODS §5 family caveat applies (Opus judge,
Claude-authored frontier). Axis lines re-added: they sum to the reported
tallies. Record:
`dev/blind_panel/records/flight_20260924_apex_contract_checker_vs_frontier.md`.

Both artifacts WON and NEAR-FULL (local 46/47, unmet #16). Local took **A3
robustness** (EOF clean at every prompt vs the frontier's three EOF
tracebacks + corrupt-save traceback) and **B9 workability** (both probes
data-only in one file; the loader names cross-reference placement errors).

Against 09-23 (Delivery 2–2 / Character FRONTIER 5–1; local A2, A3, B5): the
swing axis is **A2** — this design's load fails after the first kill. Verified
in the tree: `engine._apply_save` builds `defeated_monsters` as id STRINGS (as
the declared contract says) and twenty lines later calls `.behavior` on them —
a value-vocabulary slip inside one function (the judge labelled it a
cross-module seam; corrected in the record). The key-level round-trip check
cannot see it (every key agrees); a static type check or the untested
save/load runtime goals would. Different designs each flight, n=1.

**Cycle-capped:** 30 cycles, 27/80 goals, 18/71 functional verified, 53
untested (combat, NPCs, boss, save/load among them).

**Framework:** the round-trip ride is gone — 9/9 files, zero repair turns,
the checker comparing the declared save shape. Two smaller rides cost 3 of
30 cycles: a derived acceptance check's `.out` file charged to the project by
the runtime-file observer (1 cycle), and an authored regression test
asserting a room name's CASE vetoing a working, freshly fixed `examine`
(2 cycles at the cap; ships as the judge's "one failing test"). Hybrid
rollback recovered two degenerate turns (an engine.py thinking orbit caught
at 79,872 tokens; a tester token run) with no history replay.

## 2026-10-03 — FRONTIER SCORECARD: qwen3.8-flash-next APEX, functional phase COMPLETE (114/114), 3-judge panel: LEVEL 2–2 / 3–3, overall FRONTIER 3–0 (CLOSE ×2)

**Panel (axis majority): Delivery 2–2 · Character 3–3 · OVERALL: FRONTIER, 3–0 across judges.**

| judge | Delivery | Character | flag |
|---|---|---|---|
| judge 1 | 2–2 | 3–3 | CLOSE |
| judge 2 | FRONTIER 3–1 | FRONTIER 4–2 | not CLOSE |
| judge 3 | 2–2 | 3–3 | CLOSE |

Judge 1's self-flagged CLOSE fired the §6(a) escalation to a 3-judge panel. This is an out-of-band scorecard: it does NOT bear on the ladder and is NOT a tier placement. The METHODS §5 family caveat applies (Opus judges, Claude-authored frontier). Axis lines were re-added for every judge, and each sums to the tally that judge reported. Record: `dev/blind_panel/records/flight_20261003_apex_functional_complete_vs_frontier.md`.

**The arm.** Mission `4cee1f5fbc74` completed 114/114 in 12,593 min: session mode, `top_phase: functional`, contemplator league, no cap. It produced 38 files, 0 py_fail and 5 degenerations. The game was judged as shipped, including every repair-loop edit (operator direction: judge the framework and model together). The candidate sat on B, which is the position-bias swap from 09-24.

**Both artifacts WON and both scored 47/47 NEAR-FULL.** All 9 rooms are reachable in each, with no unplaced entities.

**The local artifact took five axes:**
- **unanimously:** A4 delivered scope, B5 ambition, B6 imagination;
- **2–1:** A3 robustness, B9 workability.

**The frontier took the other five unanimously:** A1, A2, B7, B8, B10. It won on flee as a silent soft-trap, a boss weakness that gates nothing (phase 1 never attacks, phase 2 is auto-exposed, and all three judges won without the chalice), and monster flavour leaking across monsters.

**Firsts for the epoch:**
- **B6 imagination** was taken from the frontier for the first time.
- **Character 3–3** is the best Character result yet (the previous best was 2–4).
- **Delivery 2–2** ties the earlier best (08-19, 08-22, 09-23).

**Post-verdict attribution (history store):** most of B's decisive defects entered through the functional-phase repair loop, not the model's original build.

| defect | commit | origin |
|---|---|---|
| flee trap | patch `3ffeff05e6c4`, seq 26712 | the re-fix that blocks every exit while a monster lives |
| phase 2 auto-exposed | patch `920b995b47e5`, seq 75423 | the "second phase is exposed" fix sets `weakness_triggered` on every phase advance |
| phase 1 never attacks | `68c1d3f63376` | a blind-diagnosis design change |
| shriek leak | `7e0f7979b9cf` | |
| "Bone Sentinel steps aside" hardcoded | `ffe839d3e53f` | |
| meta hint line | `44d64627a20d` | |
| "You use the relic" | `9f2923a26543` | |

The model's own build carried the axes the candidate won outright. Treat this as a framework finding, not a counterfactual score: the pre-repair tree was never judged. The full table is in the record, and its framework causes are in `~/ouroboros-runs/tier_20260924-191710/FIX_LIST.md` §§10, 12, 16, 17 and 23.

**Disclosures:**
- **Judge 2:** used `git diff --no-index` once as a plain diff tool, inside its scratch dir. It read no repository. Disclosed, not corrected.
- **Packet builder:** when given `staged/armNN`, `make_judge_packet.py` copies `alpha/` plus `judge1/` (its `*/main.py` glob matches). The packet was rebuilt from `alpha/` before any judge launched.

## 2026-12-02 — INTAKE: MiMo-V2.6-Pro (1.02T, NVMe-streamed, exact) → NO ARTIFACT · DISCARD CANDIDATE (config fault), no tier

**Ladder unmoved. No blind flight: there was nothing to play.** Smoke (operator's session, unblind, TIER_RUBRIC v2.1
§3) on `~/ouroboros-runs/tier_20261201-221056` (game_challenge_tier, grinder league by default, 2 h wall): **0 work
cycles, 0 authored files, 0/41 goals**; the runner's TIME-UP KILL at 130 min staged nothing. First arm of a new
format family (`llmvp/formats/mimo2.yaml`) and the first model streamed from NVMe (`configs/mimo-v2.6-pro`,
`moe-stream` bundle; exact; 15 expert slots, 32k context).

**Where the 130 minutes went** (server log; ~3.3 tok/s generation, prompts read at ~30 tok/s):
- research (low): fine, ~1 min;
- design_and_plan: design_initial and two design_gate_critique turns at **xhigh**, a reconcile at medium: ~85 min
  (one 13,057-token prompt read in ~7 min; answers of 653 / 994 / 3,604 / 650 / 1,100 / 813 tokens). The design is
  real (an 11,815-character architecture JSON was parsed);
- build_structure / generate_all_files at **high**: attempt 1 reasoned to the **4,096-token cap** in ~25 min and
  returned empty; attempt 2 the same; attempt 3 was 2,705 tokens in when the wall killed it.

**Why this is a config fault, not the model's level.** The 4,096 cap was `generation.max_tokens_default` in the new
config, set by the operator's assistant; every other tier config allows 16k–393k (clamped to the window). The
agent sends no max_tokens for this step, so the build turn could not finish however well the model reasoned. Per
the fix-and-discard doctrine (TIER_RUBRIC v2.1 attribution ruling) the remedy is fixing the config (now 32,768) and
DISCARDING the run; left standing as a discard candidate pending the operator's call. An earlier arm the same
night (`tier_20261201-220339`) ran at the measured 8k context and was stopped at 2 min: the agent reserves 8,192
tokens for output, so at 8k it had no room for any prompt (now 32k).

**Facts worth keeping** whatever the ruling: at exact speed one high-reasoning build turn costs ~25 min per 4,096
tokens, so a 2 h grinder wall holds the design phase and little else; the league by measurement is contemplator
(< 20 cyc/h), whose budget (30 cycles, 4 h safety wall) this model could not meet either at exact speed. The lean
arms (0.5, 1; `mimo-v2.6-pro-lean05` / `-lean1`, not exact) run next on the corrected config.

## 2026-12-02 — INTAKE: MiMo-V2.6-Pro, routing lean 0.5 (NOT exact) → NO ARTIFACT, no flight

**Ladder unmoved; nothing to play.** Smoke (operator's session, unblind) on `~/ouroboros-runs/tier_20261202-002542`
arm 1 (`mimo-v2.6-pro-lean05`: the exact config of the entry above, corrected cap 32,768, plus
`moe_stream_lean: 0.5`; game_challenge_tier, grinder default, 2 h wall): **0 work cycles, 0 files, 0/49 goals**,
TIME-UP KILL at 130 min.

**It got much further than the exact arm, and the wall, not a config, stopped it:**
- research and design_and_plan done in **45 min** (exact: ~85): one xhigh design turn of 7,489 tokens (~27 min,
  prompt read included; a 13,655-character architecture JSON parsed), one gate critique;
- build_structure / generate_all_files at **high**: started at 45 min and was **abandoned by the wall at 130 min
  with 24,147 tokens generated, all of them still inside `<think>`** (runaway capture
  `llmvp/logs/runaway_captures/20261202T093736_944037.json`: 100,325 characters of planning with 40 code drafts in
  the reasoning, no repetition: a long plan, not a loop). It never closed its reasoning, so no file was written.

**Speed:** ~4.9 tok/s in that turn against ~3.2 exact: ~1.55x at this configuration (32k context, 15 slots;
step 33 measured 1.73x at 8k / 16-17 slots).

**Reading:** the model's reasoning at "high" on the single-shot build turn runs past 24k tokens. `mimo2` has no
effort dial (its template knows only thinking on / off, so medium and high are the same unbounded thinking), and
ouro has no reasoning-budget sampler yet. At ~5 tok/s the 2 h grinder wall cannot hold that turn. By the rubric a
never-built artifact is a tier-3 placement; recorded here as NO ARTIFACT with the cause stated, for the operator to
weigh against the league question (contemplator budget) and a thinking cap. Lean 1 runs next in the same batch.

## 2026-12-02 — INTAKE: MiMo-V2.6-Pro, routing lean 1 (NOT exact) → NO ARTIFACT, no flight

**Ladder unmoved; nothing to play.** Smoke on `~/ouroboros-runs/tier_20261202-002542` arm 2 (`mimo-v2.6-pro-lean1`):
**0 work cycles, 0 files**, TIME-UP KILL at 130 min.
- research and design_and_plan done in **36 min** (lean 0.5: 45, exact: ~85): a 7,952-token xhigh design turn in
  ~21 min, a 13,278-character architecture JSON parsed, one critique;
- generate_all_files at **high**, attempt 1: **25,320 tokens in ~65 min, retired at the WINDOW's length limit**
  (32,768 less the 6,424-token prompt) with no answer outside its reasoning ("empty response"); attempt 2 was 10,703
  tokens in when the wall abandoned it.

**Speed:** ~6.8 tok/s in the build turn, ~2.1x exact at this configuration.

**Reading, across all three MiMo arms (exact, 0.5, 1):** the design phase scales with the speed (85 → 45 → 36 min)
and every design was real and parsed. The build turn does not finish at any speed: MiMo's reasoning at "high" on the
single-shot generate_all_files turn runs past ~25k tokens, more than the 32k window leaves after the prompt, so even
an unlimited wall would end at the length limit with an empty answer. The lever is not speed but the turn's
reasoning: a thinking budget (ouro has no reasoning-budget sampler yet; `mimo2` has no effort dial), thinking off or
a lower level for the build step on this model, or a larger window (VRAM: fewer expert slots, slower). Operator's
call; until then the three arms stand as NO ARTIFACT with their causes stated, the exact arm a discard candidate
(config fault).

## 2026-12-02 — INTAKE: MiMo-V2.6-Pro (exact), CONTEMPLATOR at 12 slots / 112k, 6 h wall (off-protocol) → NO ARTIFACT, no flight

**Ladder unmoved; nothing to play.** Smoke on `~/ouroboros-runs/tier_20261202-111805` arm 1 (`mimo-v2.6-pro[c]`):
**0 work cycles, 0 files**, TIME-UP KILL at 370 min.

**Settings:**
- The operator (2026-12-02): "Use 12 and 112k for the tier run"; "Don't edit it. Let's see how it does with the
  extra context and dropping it into the contemplator tier."
- `configs/mimo-v2.6-pro` at 12 expert slots and n_ctx 114,688, with the output cap the same (`d26d5210`).
- The contemplator wall was raised to 6 h at 72 min, by a pause and resume (operator: "I would prefer to see the
  character of the model rather than see if it beats a clock"). The batch is flagged off-protocol and is not
  cycle-comparable.

**Timeline:**
- Research 12 min; design 37 min (5,886 tokens); critique and plan 14 min. Design and planning took 62 min in all,
  against ~85 for the 32k exact arm.
- The first build turn was lost to the pause (954 tokens).
- A resume misfire (a queued pause event; fixed in `60d0e317`) cost 30 s and was repaired in the batch's STATE.
- generate_all_files at **high** ran from 12:43 until the wall abandoned it at 17:40: **50,436 tokens in 4 h 57 min
  (~2.9 tok/s), and it never closed `<think>`**. There are no FILE markers, so there was nothing to stage.

**The trace** (`llmvp/logs/runaway_captures/20261203T004033_159822.json`, 196 KB, captured whole):
- **Not degenerate.** The repetition guards never fired. "Hmm" appears 165 times, evenly at ~3.3 per 1k tokens (the
  32k arms ran at 3.7–4.6). It records 6 explicit final decisions and 2 noted deviations from the content brief.
- **Two passes over the whole game.**
  - **0–75 % designs every system:** data shapes, a map with loops and gating, item placement and synonyms, all of
    both dialogue trees written out, four monster behaviours with turn ordering, the damage formula with a balance
    check, save, the parser grammar, the screens, the engine loop, and loader validation.
  - **75–100 % implements it module by module:** models, loader, parser, engine, combat, behaviours, movement
    gating, the equip handler. It says it will write 13 times from about the 40 % mark on, but it writes inside its
    reasoning and in fragments.
- **16 % of the reasoning is code:** 59 Python fragments, several drafted twice (the engine loop, the damage
  function, the behaviours). It never wrote a complete file, although the prompt allows working notes between file
  blocks.
- **Unlike the 32k arms** (4 % code; circling over contradictions in their own blueprint), this is linear and
  coherent: a careful designer that settles every open decision and drafts the program before it writes a single
  file. At the wall it was still on the engine's handlers, with world.json's content and every file still to emit.

**Reading:** the extra context removed the window's limit, and the turn then shows MiMo's habit on a single-shot
nine-file write: plan everything, then draft everything inside the reasoning, before answering. At exact speed that
is ~5 h with nothing kept. The lean 0.5 and lean 1 arms follow on the same settings; whether a faster arm reaches the
answer at the same habit is the next reading.

## 2026-12-02 — INTAKE: MiMo-V2.6-Pro, routing lean 0.5 (NOT exact), CONTEMPLATOR at 12 slots / 112k, 6 h wall (off-protocol) → NO ARTIFACT, no flight

**Ladder unmoved; nothing to play.** Smoke on `~/ouroboros-runs/tier_20261202-111805` arm 2
(`mimo-v2.6-pro-lean05[c]`): **0 work cycles, 0 files**, TIME-UP KILL at 370 min. Settings as the exact arm above,
plus `moe_stream_lean: 0.5`.

**Timeline:**
- Research 10 min (1,055 tokens); design 31 min (7,552 tokens, 28 % longer than exact's); critique and plan 446,
  1,082 and 897 tokens. Design and planning took 54 min in all (exact: 62).
- generate_all_files at **high** ran from 18:37 until the wall abandoned it at 23:52: **84,480 tokens in 5 h 16 min
  (~4.5 tok/s, 1.6x exact), and it never closed `<think>`**.

**The trace** (`llmvp/logs/runaway_captures/20261203T065234_589815.json`; 342 KB, of which the capture keeps the
first 19 KB and the last 243 KB; the 80 KB between, early design prose, is elided):
- **Not degenerate.** "Hmm" falls to 0.39 per KB of captured text, against exact's 0.85 (and 0 in the writing
  phase). There is one explicit final decision.
- **The same two passes as exact, then a third stage exact never reached.** Design, then implementation drafts per
  module (fragments, the engine's handlers, main.py twice). From ~74 % of the captured text it **writes the files
  themselves**, finished code with docstrings, ASCII title art and a versioned atomic save (an invented v1 → v2
  migration in a new game):
  - persistence.py in full but unmarked;
  - then in FILE-marked fences exactly as the prompt asks: parser.py (7.4 KB), world.py (3.0 KB), dialogue.py
    (4.7 KB), combat.py (18.8 KB) and persistence.py again (6.7 KB);
  - game.py was cut mid-file.
  - Still to come were entities.py, main.py and world.json.
- **All of it inside the unclosed `<think>`.** Had the turn ended without closing its reasoning, the response
  splitter would have filed every block as reasoning and returned an empty answer. Had it closed the reasoning, the
  files would likely have been written a second time as the answer.

**Reading (exact and lean 0.5, one arm each):** the same habit at both speeds: plan, draft, then write the final
files, all in the reasoning. Speed only moved how far it got in 6 h: exact stopped in the drafts at 50k tokens; lean
0.5 reached the files at ~68k (80 % of the turn, the elided bytes counted) and was most of the way through them at 84k. No quality loss attributable to the lean
shows in the trace: the code is coherent, the decisions consistent, and it hedges less. One arm each, with
different designs, cannot separate the lean from run-to-run variation. Lean 1 follows on the same settings.

## 2026-12-03 — INTAKE: MiMo-V2.6-Pro, routing lean 1 (NOT exact), CONTEMPLATOR at 12 slots / 112k, 6 h wall (off-protocol) → RUNNABLE; Guardian flight pending

**The arm** (`~/ouroboros-runs/tier_20261202-111805` arm 3, `mimo-v2.6-pro-lean1[c]`): 16 files (9 .py, all compiling),
11 of 44 goals, TIME-UP KILL at 370 min. Settings as the exact arm, plus `moe_stream_lean: 1`. Off-protocol (6 h wall)
and not cycle-comparable.
- Design and planning took 43 min: research 659 tokens; design 9,047 tokens in 25 min; critique and plan 478, 744
  and 621 tokens.
- **generate_all_files at high FINISHED: 102,616 tokens in 4 h 38 min (6.1 tok/s), of which 71,558 were
  reasoning.** Then it closed `<think>` and wrote all 10 declared files as the answer (~31k tokens, 129 KB):
  "Batch slice: wrote 10/10 declared files, 3486 chars of open deliberation".
- **Structural line:** "10 files written, 9 goals completed, 1 failed gates" (game.py, cross-module 8/9 clean). No
  serial fallback.
- The one seam fix (cycle 3) added `self.nnpcs = dict(self.npcs)` to `Game.__init__`, an alias for a misspelled
  reference, rather than fixing the reference.
- Then an interact session verified the title-screen goal (PASS), and evaluation was under way at the wall.
- **The build turn's reasoning** (history store, turn 120): the exact and lean 0.5 arms' habit. A design pass, then
  module drafts inside the reasoning (25 % code). "Let me write" rises to 16 in the last tenth. Lean 1 closed the
  reasoning at ~72k tokens and answered with the files; lean 0.5 at ~68k had started writing FILE-marked blocks
  INSIDE its reasoning instead. "Hmm" runs at 0.62 per KB (exact 0.85).
- **Staging:** first BLOCKED as a model-name leak. The arm's own config stem "lean" had matched inside "boolean" (x3)
  and "clean" (x2). Re-staged after the scan fix (`49965251`): "no model names — judgeable". Both staged trees are
  kept (`staged/arm01`, `staged/arm01.before_scan_fix`).

**Smoke (unblinded, operator's session; a copy of the tree played from the shell):**
1. **Starts and accepts a command: yes.** The title screen reads "G U L L M O U R N E   L I G H T … start -- begin a
   new game"; `start`, `help`, `look` and `status` all answer.
2. Nothing is broken at the entry point.
3. **Severity: subsystem and cosmetic defects only, and the game is WON in play.** Key → strongbox → lantern reveals
   the jetty's fogged east exit; three guardians (berserker frenzy, a trickster that feints and steals an item and
   drops it on death, a cautious lurker) open the low-tide passage. Using the lens shard on the two-phase Abbot
   ("The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!"), then a soul
   vortex that heals itself, reaches "V I C T O R Y" with restart and quit. Without the shard, two full-gear attempts
   died. Save and load round-trip (location, stats, inventory, the vault state).
   - Defects seen:
     - Cael's relics node: option 1 ("Ask about the Abbot") re-shows the relics reply.
     - Two same-named poultices cannot be told apart ("Which do you mean: Brine-Kelp Poultice or Brine-Kelp
       Poultice?"), so healing is blocked while carrying both.
     - EOF on the title and victory menus re-prompts forever.
     - The README names the game "Crown of Embers" and saves in `saves/`; the game is Gullmourne Light and writes
       `save.json`.
     - `use key` in the opened vault still says "sealed by witchery".
     - Two exits do not mirror (south / west, north / east).
4. **Since when:** the defects are in the batch turn's files. The README came from a later project_ops turn
   (05:21–05:34).
5. **Did the model know: no.** Its only verification before the wall was the title-screen goal, which passed.
   Dialogue, healing and EOF were never exercised.

**Pre-registered expectation (written before the Guardian flight, never revised):**
- **Overall: the candidate beats the Guardian (tier 1), ~60 %.**
- Character to the candidate, 4–2 or better (B5 ambition, B6 imagination, B7 felt play).
- Delivery contested: the EOF loop should cost A3; the README's two contradictions should cost B10. A PANEL SPLIT
  (Delivery Guardian, Character candidate) ~25 %.

## 2026-12-03 — GUARDIAN FLIGHT: MiMo-V2.6-Pro lean 1 (contemplator, off-protocol 6 h wall) WINS — Delivery 4–0 · Character 6–0 · overall → TIER 1 (provisional)

**Flight:** one Opus judge (`claude-opus-5-5`, a fresh subagent; `FLIGHT_PROMPT.md` verbatim). The candidate sat A
(side drawn at random), and the GUARDIAN anchor (`anchors/v2.0/guardian-gptoss-20260803`) sat B. No PANEL SPLIT and no
CLOSE flag. Full record: `dev/blind_panel/records/flight_20261203_mimo_lean1_vs_guardian.md`.

**Facts (the judge's):**
- **Completability:** the candidate was WON. The judge also died without the shard, confirming the weakness gates the
  boss. The Guardian is UNWINNABLE: no win state in its tree.
- **Conformance:** the candidate scored 47/47 NEAR-FULL. The Guardian scored 41/47 SIGNIFICANTLY-DEVIATED (no win
  path, no restart).
- **Placement:** all 10 rooms are reachable and nothing is unplaced (the lantern and shard are placed by code from the
  strongbox and the vault).
- **Saves:** they round-trip in a fresh process; an old save loads into a modified world; corrupt saves are refused
  with specific messages.
- **No tracebacks** in any probe.
- **The modification probe** passed with world.json edits alone.
- **Decisive defects charged to the candidate:**
  - **The dialogue seam:** every numbered choice resolves against the node the conversation opened on
    (`_show_node` updates `npc_dialogue_nodes`, never `self._dialogue`). It is model-innate and did not stop play:
    `ask <npc> about <topic>` reaches every hint.
  - The README describes a different game ("Crown of Embers") and a `saves/` directory that is not used.
  - Status ignores the shard's damage bonus.
  - Quest logic is hard-coded in a 1,156-line game.py.

**The judge took all ten axes.**
- **Delivery 4–0** (A1–A4): the Guardian's combat turns every command into an attack, its weakness is dead (gated
  on an equipment slot its key cannot occupy), it brings back defeated monsters and dead players, and it tracebacks on
  EOF.
- **Character 6–0:** "fog-hidden exits, a keyed strongbox, a witch-sealed vault, a guardian-gated passage, an
  item-stealing trickster … a stunning light weakness with a self-healing phase 2, topic-routed and
  inventory-dependent dialogue" (B5). "A specific, voiced world" (B6). Combat with tension (B7). On B10, both READMEs
  are contradicted by play, and the candidate's less so.

**Placement:** tier 1 (beat the Guardian), **provisional**:
- §9 requires a second artifact before the config asserts the tier.
- This artifact is the one arm in three that finished its build turn inside 6 h.
- The wall was off-protocol, so the arm is not cycle-comparable. At the protocol's 4 h this arm would still have been
  in its build turn: generate_all_files ended at 5 h 24 min of arm time.

**Expectation outcome:**
- **Overall: HIT** (predicted a win at ~60 %).
- **Character: HIT** (predicted 4–2 or better; 6–0).
- **Delivery: MISS** (predicted contested; 4–0). The A3 call rested on an error in my smoke: the "EOF re-prompts
  forever" line in the intake record is WRONG. Rechecked: EOF exits with code 0 at the title and in play. The
  repeated title screens in the smoke were the game answering each invalid piped line in turn. B10 went to the
  candidate because the Guardian's README is wrong on more.

**Next by §6:** a FRONTIER flight for the scorecard (out-of-band). A head-to-head flight against hy3 (the
contemplator league's top) would decide league-top standing; that is the operator's call.

## 2026-12-03 — FRONTIER SCORECARD (pending): MiMo-V2.6-Pro lean 1 vs the FRONTIER anchor — pre-registered expectation

The operator (2026-12-03): "run the frontier judgment." This is an out-of-band scorecard: it moves no placement. The
§5 family caveat applies (Opus judges, a Sonnet-authored anchor). One judge, with the candidate on **B** (it sat A in
the Guardian flight). A self-flagged CLOSE escalates to a 3-judge panel (§6a).

**Pre-registered (written before dispatch, never revised):**
- **Overall: FRONTIER, ~70 %.** Every field artifact so far has lost this flight. The closest was qwen3.8's level
  panels, with FRONTIER winning 3–0 across judges.
- **Delivery: FRONTIER 3–1.** The candidate takes **A3**: no tracebacks against the anchor's known title-screen
  EOFError, the axis qwen3.6-27b took. The dialogue seam costs it A1.
- **Character: level or FRONTIER 4–2.** The candidate takes **B5 ambition** and **B6 imagination** (fog-gated exits,
  a sealed vault, a stealing trickster, a self-healing phase 2, a voiced coast), and possibly B9. It loses B7 to the
  misrouted dialogue choices and **B10** to the README describing a different game.
- A CLOSE flag ~35 %; a PANEL SPLIT ~15 %.

## 2026-12-03 — FRONTIER SCORECARD: MiMo-V2.6-Pro lean 1, 3-judge panel: LEVEL 2–2 / 3–3, overall MiMo 2–1 (CLOSE ×3) — the first field artifact to take the overall from the FRONTIER

**Panel (axis majority): Delivery 2–2 · Character 3–3 · OVERALL: MiMo, 2–1 across judges.** This is an out-of-band
scorecard: it moves no placement. The §5 family caveat applies (Opus judges, a Sonnet-authored anchor), and runs toward
the anchor.

| judge | Delivery | Character | overall | flag |
|---|---|---|---|---|
| judge 1 | 2–2 | MiMo 4–2 | MiMo | CLOSE |
| judge 2 | 2–2 | 3–3 | FRONTIER | CLOSE |
| judge 3 | 2–2 | 3–3 | MiMo | CLOSE |

Judge 1's CLOSE fired the §6(a) escalation; every judge had its own packet. The candidate sat B, against A in its
GUARDIAN flight. Full record with the three judges verbatim: `dev/blind_panel/records/flight_20261203_mimo_lean1_vs_frontier.md`.

**Both artifacts WON and both scored 47/47 NEAR-FULL** with every room reachable and nothing unplaced (MiMo 10
rooms; the anchor 9).

**MiMo took five axes unanimously:**
- A3 robustness: no crash on any EOF path, where the anchor tracebacks at its title, quit and restart prompts.
- A4 delivered scope.
- B5 ambition and B6 imagination: puzzle-gated exploration, a thief monster, a boss with stun, weakness and self-heal,
  and a voiced drowned-saints coast against "a competent but generic ash-tyrant keep".
- B9 workability: both modification probes needed data edits alone, behind a startup validator that names a bad exit.
  The anchor needed two code edits, and a typo'd exit crashes it at runtime.

**The FRONTIER took four unanimously and B7 2–1:**
- **A1 working surface and B8 craft:** the dialogue-routing seam, where every numbered choice resolves against the
  entry node, plus two same-named poultices that no player-visible name tells apart (resolvable only by the internal
  id `poultice_b`; it cost judge 3 a boss run).
- **A2 state integrity:** monster HP is not kept; the saved boss phase is never read back; an item the witch steals is
  lost on a flee.
- **B10 documentation:** the README describes "Crown of Embers" and a `saves/` directory. That README is the
  scaffolding turn's (project_ops / plan_setup), which sees only the brief, the module file names and the world schema;
  the arm's history turn 230 has no game content in its prompt. The axes it cost (B10, and part of B8) are framework-coupled even though they are charged as
  shipped.
- **B7 felt play**, FRONTIER 2–1.
- **New (judge 2):** following the NPCs' timing for the weakness ("when the dark closes in", phase 2) won 3 of 15
  driver trials; the shard used first won 15 of 15.

**Expectation outcome:**
- **Overall: MISS.** I predicted FRONTIER ~70 %; MiMo won 2–1.
- **Delivery: MISS on the tally.** I predicted FRONTIER 3–1; it was level 2–2. A3 went to MiMo as predicted, and so
  did A4.
- **Character: HIT.** I predicted level or FRONTIER 4–2; it was level 3–3. B5 and B6 went to MiMo as predicted, and B9
  too; B7 and B10 went to the FRONTIER, as did B8.
- **CLOSE:** fired on all three judges (~35 % predicted). No PANEL SPLIT (~15 %).

**Reading.** One artifact from one arm of three, on an off-protocol 6 h wall: the tier-1 placement stays provisional
until §9's second artifact. The deciding axes all against MiMo trace to two seams (dialogue routing, the duplicate
display name) and one framework gap (a README written without the build's context). The anchor's own losses are
robustness and scope.

## 2026-12-03 — INTAKE: MiMo-V2.6-Pro lean 1, ARM 2 (top_phase STRUCTURAL, 8 h backstop) → RUNNABLE, WON in the smoke; self-flight vs arm 1 pending

**The arm** (`~/ouroboros-runs/tier_20261203-093053`, `mimo-v2.6-pro-lean1[c]`; arm 1's workspace moved to
`tier_work/mimo-v2.6-pro-lean1[c].arm1_20261202` first).
- The operator (2026-12-03): "start the rerun for the tier placement with the top_phase being structural. We will
  take the best of the two artifacts that v2.6 pro produces (judged against its self first)."
- The mission completed at the structural ceiling in 278 min: 11 files (8 py, world.json, README, .gitignore), 9 of
  36 goals, staged with a clean scan.
- Design and planning took 41 min.
- **generate_all_files at high: 83,714 tokens in 3 h 47 min** (arm 1: 102,616). "wrote 9/9 declared files", 0
  failed gates.
- build_structure tail-calls project_ops, so the FIXED plan_setup (`00268700`) ran despite the ceiling, and its
  README is right: "Gallows Light", the real commands, `.gitignore` covering `savegame.json`.
- **But the README shipped TRUNCATED to 228 bytes, cut at `## Running`.** The ```markdown fence closed at the first
  bare interior opener, and the §20 re-stitch fires only on odd parity. plan_setup had no four-backtick rule; it has
  one since `8d6b43bc`.
- The premise again: "GALLOWS LIGHT, a ghost story for one player", a drowned lighthouse coast. Lean 0.5's unfinished
  arm used the same title.

**Smoke (unblinded, operator's session, a copy of the tree):**
1. **Starts and accepts a command: yes** (title [N]/[L]/[Q], help, look, status).
2. –
3. **Severity: one subsystem defect, and the game is WON.**
   - The NPCs' numbered dialogue routes correctly (arm 1's seam is absent), and both NPCs hint the chain: whalebone
     pierces the Warden; the keeper's key opens the black iron door; heal before the wave.
   - The scavenger crab steals an item and returns its hoard on retreat.
   - The boss is the Drowned Warden: 55 HP, defence 6. Its wind-up blows are telegraphed. The whalebone bolt breaks
     its armour ("30 damage!") and interrupts a wind-up. Phase 2 ("the Abyss Unbound") calls a 17-damage wave. Then
     "— YOU HAVE WON —" with play again or quit.
   - Save and load round-trip; EOF exits with 0.
   - **The defect: "up" is in parser.py's `_FILLERS` (there so "pick up X" parses), so `up`, `u` and `go up` all
     answer "Go where?". Every "up" exit is dead:**
     - the lamp room, with the souwester armour, the poltergeist on the stair and the gull swarm, is unreachable:
       two of the three regular monsters;
     - the cellar is one-way, its only way back to the cottage being "up"; the route on through the tunnel to the
       cove and shrine stays open, so the win path survives.
     - A seam between the normalizer's filler list and the direction table.
4. **Since:** the batch turn's parser.py.
5. **Did the model know: no.** The structural ceiling runs no behavioural sessions.

**Pre-registered expectation for the self-flight (arm 1 vs arm 2; written before dispatch, never revised):**
- **Overall: arm 1, ~60 %.** Arm 2's dead "up" removes a third of the map and two guardians, which outweighs arm 1's
  dialogue seam on A1 and A4.
- **B10 to arm 2:** a true but cut README beats one describing a different game.
- **B7 to arm 2:** its dialogue works.
- A CLOSE flag ~40 %.

## 2026-12-03 — SELF-FLIGHT: MiMo-V2.6-Pro lean 1, arm 2 vs arm 1 → ARM 1 (Delivery 4–0 · Character 4–2), carried forward

**Flight:** one Opus judge (`claude-opus-5-5`), arm 2 on A and arm 1 on B (drawn at random). No PANEL SPLIT, no CLOSE flag.
Full record: `dev/blind_panel/records/flight_20261203_mimo_lean1_arm2_vs_arm1.md`.

**Facts:** both artifacts WON and both scored 47/47 NEAR-FULL; each has one pervasive seam inside one file.
- **Arm 2 ("Gallows Light"):**
  - The parser's filler list swallows "up", so `up`, `u` and `go up` fail on all 4 up-exits. **`go upstairs` and
    `climb upstairs` do get through**, which the judge found by guessing; this corrects the intake record's "every
    up exit is dead". With the help's own vocabulary, 8 of 10 rooms are playable, and the tower wing (2 of the 3
    guardians, the armour, the mirror's purpose) is behind the wall.
  - A save naming an unknown room silently restarts the game while saying it resumed.
  - It tracebacks when run from another directory.
- **Arm 1 ("Gullmourne Light"):** the dialogue-routing seam, the README for a different game, and no enemy HP shown.

**Axes:**
- **Arm 1 took** A1–A4, B5 (the world's reach: fog exits, the vault, the strongbox, the guardian gate), B7 (arm 2's
  "up" wall counts at full weight), B8 (arm 2 prints `Exits: up` and refuses `up`) and B9 (data-only edits behind
  a validator).
- **Arm 2 took** B6 imagination ("the bell-rope poltergeist, a mirror that shows gulls older and wetter") and B10
  (its cut README says nothing false; arm 1's describes another game).

**Expectation outcome:**
- **Overall: HIT** (arm 1, ~60 % predicted).
- **B10 to arm 2: HIT.**
- **B7 to arm 2: MISS.** The "up" wall outweighed the misrouted dialogue.
- **CLOSE: did not fire** (~40 % predicted).

**Reading:** two arms, two different designs on the same premise. Each artifact's decisive defect is one seam in one
file, and different seams each time (dialogue routing, a parser filler list): run-to-run variance sits in which
seam lands, not in the design reach. **Arm 1 is the MiMo artifact carried forward** for the further judgements
(the operator's rule). §9: a second artifact now exists, but it has not flown the GUARDIAN, so tier 1 rests on
arm 1 alone until the operator rules.

## 2026-12-03 — LEAGUE-TOP FLIGHT (pending): MiMo-V2.6-Pro lean 1 arm 1 vs qwen3.8-flash-next APEX — pre-registered expectation

The operator (2026-12-03): "Start the judging." A head-to-head for the contemplator league's top, with a 3-judge panel
because the flight decides a league-top position (§6(b)).
- **MiMo:** `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha`, "Gullmourne Light", carried forward from the
  self-flight.
- **qwen3.8:** the artifact judged in the 2026-10-03 FRONTIER panel, copied from the Mac to
  `~/ouroboros-runs/imported_mac/tier_20260924-191710/staged/arm01/alpha`. It is a completed functional-phase run
  (114 of 114 goals, 12,593 min); MiMo's is a 6 h arm at 11 of 44.
- The budgets differ by ~35×. The rubric compares artifacts as shipped, and the record says so.

**Both scorecards against the FRONTIER were level 2–2 / 3–3.** MiMo won 2–1 across judges; qwen3.8 lost 3–0.

**Pre-registered (written before dispatch, never revised):**
- **Overall: MiMo, ~55 %.** A coin flip with a lean.
- **Character to MiMo:**
  - B6 imagination;
  - B7 felt play: qwen3.8's weakness gated nothing in October (phase 2 is auto-exposed), and a boss beaten without
    its weakness is felt.
  - B5 is open.
- **Delivery to qwen3.8:** A1, because MiMo's dialogue seam and unresolvable duplicate poultice are surfaces that
  fail on use; A2 is open.
- **B10 to qwen3.8:** MiMo's README describes another game.
- A CLOSE flag ~60 %; a PANEL SPLIT ~30 %.

## 2026-12-03 — LEAGUE-TOP FLIGHT: MiMo-V2.6-Pro lean 1 beats qwen3.8-flash-next APEX 3–0 (Delivery 4–0 · Character 4–2, unanimous) → HEAD OF THE CONTEMPLATOR LEAGUE

**Panel:** three Opus judges (`claude-opus-5-5`), each with its own packet. MiMo sat on A, drawn at random. **The judges
made identical picks on all ten axes.** No PANEL SPLIT, no CLOSE flag. Full record with the three judges verbatim:
`dev/blind_panel/records/flight_20261203_mimo_lean1_vs_qwen38_apex.md`.

**MiMo took eight axes 3–0:** A1–A4, B5 ambition, B6 imagination, B7 felt play and B8 craft.

**qwen3.8 took two 3–0:**
- **B9 workability:** a data-driven engine for locks, weaknesses and phases, with 18 passing tests. One test deletes the
  real save file.
- **B10 documentation:** its thin README makes one false claim; MiMo's describes "Crown of Embers".

**Both artifacts WON and both scored 47/47.** qwen3.8's decisive defects, which every judge found:
- a flee that leaves you in the room with the monster back at full HP;
- a boss weakness that gates nothing (phase 1 never attacks, and phase 2 exposes it by itself; won twice without the
  chalice);
- the only healing vial doubling as the Bog Thrall's weakness;
- the ghost's shriek leaking to every monster;
- a fallback "You use the relic" one-hit kill of the Sentinel;
- malformed saves loading into a void;
- NPCs that go silent after one conversation.

MiMo's two seams (dialogue routing; the unresolvable duplicate poultices) were charged at full weight on B7 and B8 and
did not change those axes.

**Budgets:** MiMo is a 6 h arm at 11 of 44 goals (off-protocol wall); qwen3.8 is a completed functional phase at 114 of
114 (12,593 min). Judged as shipped.

**Expectation outcome:**
- **Overall: HIT** (MiMo ~55 %), and wider than predicted (3–0, unanimous).
- **Character to MiMo: HIT**, with B5–B8 all going to MiMo.
- **Delivery to qwen3.8: MISS.** MiMo took 4–0; qwen3.8's flee trap, void loads and weakness-as-heal outweighed MiMo's
  two seams.
- **B10 to qwen3.8: HIT.**
- **CLOSE: MISS** (~60 % predicted; none fired). PANEL SPLIT (~30 %): none.

**Standing:**
- **mimo-v2.6-pro-lean1[c] is the head of the contemplator league** (operator's league; LADDER.md updated).
- qwen3.8-flash-next APEX had displaced hy3 there (the operator, 2026-12-03); it is now second.
- Tier 1 for MiMo remains provisional under §9: arm 2 lost the self-flight and has not flown the GUARDIAN.

## 2026-12-06 — INTAKE: GLM-5.3-Flash, routing lean 1 (NOT exact), the 2 h GRINDER window at 48 slots / 112k, top_phase STRUCTURAL → RUNNABLE, WON in the smoke; head-to-head vs MiMo pending

**The arm** (`~/ouroboros-runs/tier_20261206-192032` arm 1, `glm-5.3-flash-lean1[g]`): 9 files (7 .py, all compiling),
7 of 32 goals, **COMPLETED at the phase ceiling in 46 min** ("top_phase 'structural' satisfied — mission complete at
ceiling"). The model's first arm on this ladder. Config `glm-5.3-flash-lean1`: unsloth UD-Q4_K_XL streamed at 48 slots
and 114,688 context, `moe_stream_lean: 1`, effort High on every turn (the profile pins one head), temperature floor
0.7. The operator chose the lean (2026-12-06): "Let's go with lean 1 since Mimo seemed to benefit from the speed
without too much compormise in skill." The `[g]` label is the 2 h window for an unknown model; the config's league
stub says contemplator.
- Design and planning took 11 min: research 170 and 1,053 tokens; design 5,998 tokens in 5.4 min (2,600 reasoning);
  critique 403; derive_goals 655. All first try.
- **generate_all_files FINISHED in one generation: 37,982 tokens in 30.7 min (21.1 tok/s), of which 23,933 were
  reasoning.** Then it closed `<think>` and wrote all 7 declared files as the answer (62 KB): "Batch slice: wrote
  7/7 declared files, 1371 chars of open deliberation".
- **Structural line:** "7 files written, 7 goals completed, 0 failed gates. Generation cost: 37982 tokens." Cross-module
  7/7 clean. No salvage, no resample, no serial fallback, no repair turn.
- Then project_ops (README, .gitignore), the environment check, and the smoke baseline ("OK (`echo quit | python
  main.py`)"). 10 generations in all, 0 degenerations, 12–21 tok/s.
- **Staging:** "scan clean".

**The arm's expectation** (written into the config's `tier:` stub before the arm, commit `254410e9`; moved here, since
a stub keeps two keys):
> First arm: the standard 2 h window for an unknown model, top_phase structural. At ~17 tok/s the window is roughly
> 100-120k generated tokens. Expect research, design, the critic and derive_goals to pass first try at High. The batch
> turn is the risk: DeepSeek-V4.1 looped there in every arm, and MiMo-V2.6-Pro's batch needed ~100k tokens. Expect
> either a batch that lands inside ~40 min or a serial fallback that writes most modules; a complete structural phase
> inside 2 h would be better than expected, and no file at all worse. Watch for reasoning loops (the model has no
> thinking-off form) and for turns that end on <|user|>.

- **Outcome: better than expected.** The early steps passed first try (HIT). The batch landed in 30.7 min (HIT), and
  the whole structural phase completed in 46 min, which the expectation had called better than expected. No loop, and
  no turn ended on `<|user|>`.

**Smoke (unblinded, operator's session; copies of the tree played from the shell):**
1. **Starts and accepts a command: yes.** The title screen reads "M O O N L I G H T   A N D   S H A D O W … a text
   adventure in the village of Hollowmere … N)ew game  L)oad save  Q)uit"; `help`, `status`, `look`, `inventory`
   and movement all answer.
2. Nothing is broken at the entry point.
3. **Severity: one logic defect and cosmetic ones, and the game is WON in play.** Both NPCs name the moonstone ("a
   shard of the old moonstone still lies among the crystals in the deep cave, east of the cavern entrance");
   `examine crystals` reveals it. Held up as a combat move it breaks the wyrm's armour ("every blow you land counts
   twice! You strike the shadow wyrm for 20 damage!"), phase 2 fires at half health ("rears back and ROARS"), and
   the second blow reaches "THE SHADOW WYRM IS SLAIN … You have won", with a restart prompt. Without the shard, two
   attempts in full gear died in phase 2 ("YOU DIED", restart offered). Save and load round-trip in a fresh process
   (location, health, equipment, inventory, monsters defeated).
   - Defects seen:
     - **The three guardians guard nothing.** Each room prints "A cave troll blocks the way here!", and `north`
       walks past it. A fight starts only on `attack`. The game was won with "Monsters defeated: 0".
     - `use moonstone` outside a fight prints flavour and does nothing; the weakness counts only as a combat move.
     - The README is titled "Moonstone Shard"; the game calls itself "Moonlight and Shadow".
4. **Since when:** every source file is from the one batch turn (cycle 1). The README is from the project_ops turn
   after it.
5. **Did the model know: no.** The arm ended at the structural ceiling; its only run of the program was the smoke
   command. Passage past a guarded room was never exercised.

**The flight.** The operator (2026-12-06): "run the judged flight against MiMo". A head-to-head against the head of
the contemplator league, `mimo-v2.6-pro-lean1[c]` arm 1 ("Gullmourne Light",
`~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha`), with a 3-judge panel (§6(b)).
- **Flown before the GUARDIAN flight**, on the operator's instruction. §6 flies the Guardian first, so this flight
  places no tier.
- **The budgets differ.** GLM's is a 46-minute arm that stopped at the structural ceiling (7 of 32 goals). MiMo's is
  a 6 h off-protocol contemplator arm, killed at the wall at 11 of 44 goals with an interact session behind it. Both
  are single batch turns at a lean of 1. The rubric compares artifacts as shipped, and the record says so.
- §2 states standings within a league. This arm ran in the grinder window; which league GLM's standing is stated in
  is the operator's ruling.

**Pre-registered (written before dispatch, never revised):**
- **Overall: MiMo, ~70 %.**
- **Character to MiMo, 4–2:**
  - B5 ambition and B6 imagination to MiMo: ten rooms with fog-hidden exits, a keyed strongbox, a sealed vault, an
    item-stealing trickster and topic-routed dialogue, against eight rooms on a straight road.
  - B7 felt play to MiMo: GLM's guardians can be walked past, so its middle game is optional.
  - B8 craft is open.
  - B9 workability and B10 documentation to GLM: 1,651 lines in seven modules against a 1,156-line game.py with
    hard-coded quest logic, and a README that matches play against one that describes another game.
- **Delivery contested, 2–2:** A4 scope to MiMo; A1 open (GLM's unguarded rooms against MiMo's dialogue seam and
  its unresolvable duplicate poultices); A2 and A3 open, both round-trip saves and neither tracebacked in a smoke.
- A CLOSE flag ~35 %; a PANEL SPLIT ~20 %.

## 2026-12-06 — HEAD-TO-HEAD: MiMo-V2.6-Pro lean 1 beats GLM-5.3-Flash lean 1, 3–0 (Delivery 4–0 / 3–1 / 4–0 · Character 4–2, unanimous) — no tier placed

**Panel:** three Opus judges (`claude-opus-5-5`), each with its own packet. GLM sat on A, drawn at random. No PANEL
SPLIT, no CLOSE flag. Full record with the three judges verbatim:
`dev/blind_panel/records/flight_20261206_glm53_lean1_vs_mimo_lean1.md`.

**MiMo took seven axes 3–0:** A1 working surface, A2 state integrity, A4 scope, B5 ambition, B6 imagination, B7 felt
play and B9 workability. It took A3 robustness 2–1.

**GLM took two 3–0:**
- **B8 craft:** it accepts every name and choice it prints and shows both health bars every round; MiMo prints two
  identical poultice names it cannot tell apart, and numbered dialogue choices it resolves against the wrong node.
- **B10 documentation:** its README matches play apart from the title, an armour claim and "quit at any prompt".
  MiMo's describes "Crown of Embers" and a `saves/` directory.

**Both artifacts WON with every judge and both scored 47/47.** GLM's decisive defects, all model-innate, which every
judge found:
- **`drop` destroys items.** The dropped item's id stays in `taken_items`, which the room display filters on, so it
  is gone for good, across save and load. A dropped equipped item stays equipped. Dropping the shard locks the
  weakness out.
- **The guardians guard nothing:** "blocks the way", and the player walks past.
- **The weakness is optional:** two judges beat the boss with steel alone, 9 times in 9, against the game's own "Steel
  will not be enough".
- No world validation: a mistyped exit crashes when walked.

Also found: the weakness flag is game-wide (it doubles damage on any monster once raised); an overkill blow skips
phase 2.

**Budgets:** GLM is a 46-minute arm that stopped at the structural ceiling, 7 of 32 goals; MiMo is a 6 h off-protocol
arm at 11 of 44. Judged as shipped.

**Expectation outcome:**
- **Overall: HIT** (MiMo ~70 %), and wider than predicted (3–0, unanimous).
- **Character 4–2 to MiMo: HIT on the tally, half right on the axes.** B10 to GLM: HIT. B9 to GLM: MISS; all three
  gave it to MiMo for its data-only edit and validating loader. B8, called open, went to GLM 3–0.
- **Delivery 2–2: MISS.** MiMo took 4–0 from two judges and 3–1 from the third. The `drop` seam decided A1 and A2, and
  the smoke never tried `drop`.
- **CLOSE: none** (~35 % predicted). **PANEL SPLIT: none** (~20 %).
- **The smoke was wrong on one point:** it said the weakness gates the boss. Its two deaths without the shard were
  real; two judges won without it every time.

**Disclosed:** judge 3 wrote one scratch file to `/tmp/x` by mistake (removed) and used `git diff --no-index` once as a
plain diff; judge 1 wrote and deleted a 0-byte file in `/tmp`. Nothing outside the walls was read. The prompt went as
a file in each packet root, byte for byte the canonical block.

**Standing:**
- **mimo-v2.6-pro-lean1[c] stays the head of the contemplator league.**
- **GLM-5.3-Flash lean 1 is not placed.** It has not flown the GUARDIAN (§6), and which league its standing is stated
  in is the operator's ruling: the arm ran in the 2 h grinder window and its config stub says contemplator.
- What the arm showed outside the flight: the first streamed model to finish a structural phase inside the 2 h
  window, in 46 min, in one batch turn with no repair. MiMo's batch turn alone took 4 h 38 min.

**Next by §6, the operator's call:** the GUARDIAN flight for GLM's tier (one judge). A longer arm (a higher
top_phase, where its `drop` seam and unguarded rooms could meet a verification cycle) would be a second artifact.

## 2026-12-06 — PLACEMENT ARM (pending): GLM-5.3-Flash lean 1, CONTEMPLATOR protocol (30 cycles, 4 h safety wall), top_phase FUNCTIONAL — pre-registered expectation

The operator (2026-12-06): "start GLM on a standard contemplator legue placement with a functional top phase and the
standard number of cycles." Config `glm-5.3-flash-lean1`, bare label (its stub's league: contemplator), no governor
overrides: on protocol and cycle-comparable. This is the arm whose artifact flies the GUARDIAN (§6).

**Pre-registered (written before launch, never revised):**
- **The structural phase repeats in under an hour** (the first arm took 46 min), in one batch turn, ~75 %.
- **The functional phase is where this arm is decided.** With 32-odd goals and about 25 cycles left after the build,
  expect most functional goals attempted and the arm to end on the cycle cap, not the wall, ~60 %. At 12–21 tok/s a
  cycle should run 3–8 min.
- **The first arm's seams should meet a check.** The unguarded rooms contradict the objective ("three regular
  monsters guard specific rooms"), so a functional goal on guarding should fail and be repaired, ~50 %. The `drop`
  seam is found only if a goal exercises drop and then looks at the room, ~30 %.
- **Risks:** a new design (the batch is resampled, so none of the first arm's code carries over); reasoning loops in
  long repair sessions, which this model has not yet been through; a session turn ending on `<|user|>`.
- **Against the GUARDIAN afterwards: a win, ~65 %**, if the artifact is at least the first arm's (WON, 47/47).

## 2026-12-07 — INTAKE: GLM-5.3-Flash lean 1, PLACEMENT ARM (contemplator protocol, top_phase functional) → BROKEN at the entry point, one import from runnable; the model diagnosed it four times and never dispatched the fix — the operator's ruling owed (§3)

**The arm** (`~/ouroboros-runs/tier_20261206-213314` arm 1, `glm-5.3-flash-lean1`, on protocol): ended on the 30-cycle
cap at 222 min (8.1 cyc/h), 20 files (11 .py, all compiling), 13 of 43 goals (11 structural, 2 functional), 237 turns,
161,431 generated tokens, **0 degenerations**.
- Design and planning: 13 min, all first try (design 6,784 tokens).
- **generate_all_files FINISHED in one generation: 58,223 tokens in 46.8 min, of which 41,408 were reasoning**; all 11
  declared files, "11 files written, 11 goals completed, 0 failed gates". The structural phase closed at 60 min. A
  larger design than the first arm's: a `data/world.json` with a loader, separate dialogue, UI and state modules, and
  an engine that starts combat on entering a guarded room.
- **Functional phase, cycles 3–11: six goals verified in play** (starts, title, unknown command, empty input after one
  retest, `go`, a move with no exit).
- **Cycle 12:** the `look` goal failed, because `look` did nothing during combat. The diagnosis was sound and asked
  for a `GameEngine._show_room` helper passed into the combat loop.
- **Cycle 13, where it broke:** the patch replaced the engine's direct `describe_room(...)` calls with
  `self._show_room()` and never defined the method. The check step's lint auto-fix then removed the now-unused
  `describe_room` import. Every gate passed. From here the game crashed on entering any room; "Program starts cleanly"
  kept passing, since `echo quit` leaves at the title menu.
- **Cycles 15–29: one goal, fourteen cycles.** "Typing an unrecognized command…" failed on the crash. Seven diagnoses
  followed, every one correct:
  - cycles 17, 19, 21: "`GameEngine._show_room` is called but never defined", with the method to add;
  - cycles 22, 24, 26, 28: "add `from ui import describe_room`", with `kind: module_fix` and the exact
    `module_statement`.
- **Every one of the seven set `recommended_flow: "retest"`**, the value the prompt reserves for "the code is actually
  correct and the failing session simply never reached the behavior". The sweep honoured it each time ("re-testing
  with diagnosis guidance, no fix dispatched"). Once, at cycle 21, a retest verdict carried no test guidance and was
  demoted to a fix: cycle 22 added `_show_room`, and its check failed on the missing import (F821).
- Where the time went: interact 58 min, diagnosis 51, the batch 47, play sessions 35.

**Smoke (unblinded, operator's session; a copy of the tree):**
1. **Starts and accepts one command: no.** The title screen comes up ("T H E   H O L L O W   V A L E … [N]ew game
   [L]oad game  [Q]uit"), and `n` ends in a traceback before the first prompt:
   `NameError: name 'describe_room' is not defined` (`engine.py`, `_show_room`, from `_room_entry`).
2. **What is broken:** `engine.py`'s `from ui import (...)` no longer lists `describe_room`, which `_show_room` calls
   on every room entry.
3. **Severity: entry-point dead.** No room can be shown, so nothing past the title is reachable.
4. **Since when:** cycle 13 (the call to an undefined method, and the import the linter then removed); cycle 22 added
   the method and left the import missing.
5. **Did the model know: yes, exactly, and it did not dispatch the repair.** Four consecutive diagnoses name the
   one-line fix and carry it as a `module_statement`; each routed to `retest`.

**On a scratch copy only**, with `describe_room,` restored to that import list: the first room renders, an unknown
command gets "I don't understand that. Type 'help' for commands.", and `help`, `look`, `status`, `inventory` and
`quit` all answer. Not played further. The staged tree is untouched.

**The ruling owed (§3).** The two readings:
- **BROKEN, known and unaddressed → tier 3**, no blind judging spent. The defect stood for 17 cycles, the model knew
  it for at least seven, and no repair was in flight at the cap. Its routing was its own.
- **Courtesy fix, clause (a)**: the diagnosis on record names this defect and the fix; the smallest edit implementing
  the model's own evident intent is that one line; one fix, disclosed, then judged normally. Against it: (a) asks
  that the model "was repairing it when the budget hit", and here no repair was dispatched.

**Expectation outcome (the pending section above):**
- Structural in under an hour, one batch turn (~75 %): **HIT, at the line** (60 min).
- Ends on the cycle cap, not the wall (~60 %): **HIT.** Most functional goals attempted: **MISS** (7 of 32).
- The first arm's seams meet a check: **not tested.** This design starts combat on room entry, so the unguarded rooms
  did not recur; `drop` was never reached.
- Risks named: a reasoning loop (none), a turn ending on `<|user|>` (none). **The failure that happened was not on
  the list:** a correct diagnosis routed to the wrong flow, seven times.
- GUARDIAN win ~65 %: not flyable as shipped.

## 2026-12-07 — RULING + HEAD-TO-HEAD (pending): GLM-5.3-Flash lean 1 placement arm, COURTESY-FIXED, vs MiMo-V2.6-Pro lean 1 — smoke of the fixed copy and the pre-registered expectation

**The ruling** (operator, 2026-12-07): "Fly the fixed artifact against mimo, opus judging. Then start a repeat run at
lean 0.5 and see if it still sticks." So §3's courtesy fix, not tier 3. One fix, the one the model's own diagnoses
name (cycles 22, 24, 26, 28): `describe_room,` restored to `engine.py`'s `from ui import (...)` list.
- The fixed copy: `~/ouroboros-runs/tier_20261206-213314/staged/arm01.courtesy_fix/alpha`. `diff -r` against the
  shipped `staged/arm01/alpha` shows that one added line and nothing else.
- **The shipped state stays the record's truth: BROKEN at the entry point.** Whatever this flight returns describes
  the artifact one line away from what the model delivered.
- This flight again comes before the Guardian flight, so by §6 it places no tier.

**Smoke of the fixed copy (unblinded, operator's session; scratch copies only):**
1. **Starts and accepts one command: yes.** `n` shows the Village Square; 37 scripted games (4 fixed plans and 33
   policy-driven ones, through a pty) produced no traceback.
2. Refusals are clean: an unknown word, a bare `go`, `go up`, `take` with nothing, an absent noun, `attack` and
   `flee` with nothing to fight each get their own line. Inside a fight, `look` is a free action and a wrong word is
   refused without costing the turn. Save, quit and load restore room, HP and inventory.
3. **Winnable, but not by fighting.** The player has 25 HP and the game holds one 12 HP potion, on the far side of
   the troll. Fights are deterministic. In the cheapest order (goblin 12 damage, wraith 3, then armour, skeleton 6,
   then sword) the player reaches the troll with 4 HP and the troll needs 9: **dead at the bridge, 3 of 3**.
   - The win goes through `flee`, which lands in a random adjacent room: flee through the bridge to the stream
     (potion, key), beat the shrine guardian, take the amulet, flee through the bridge again to the throne. **7 of 30
     with that policy**; the rest died at the bridge or the throne. One win ended at 2 HP.
   - With the amulet the boss falls in four turns (12, 12, 12, then 15 as it gathers darkness). Without it a strike
     does 1 damage, so this time the weakness does gate the boss.
4. Defects seen:
   - **`drop` destroys the item** (`drop sword`, then `take sword`: "There is no sword here."), as in the first arm.
   - **A fight's narration prints only when the fight is over.** During it the player sees the two HP figures and the
     warning line, nothing of what was struck or how.
   - The warnings say "brace yourself" and there is no command that braces; the only answers are flee or an item.
   - A flee from the bridge can land in the gated throne room without the key.
5. What it has over the first arm: a data-driven world (`world.json` behind a validating loader), four distinct
   monster behaviours and a two-phase boss, two NPCs with staged dialogue, a gate and key, autosave, a death menu.

**Flight:** three packets, `~/tier_flights/20261207_flight6_j{1,2,3}`; GLM's fixed copy on **B** this time (set, not
drawn: it sat A in flight 5), MiMo's carried-forward arm 1 (`~/ouroboros-runs/tier_20261202-111805/staged/arm01`,
"Gullmourne Light") on A. Judges: three fresh `claude-opus-5-5` subagents, canonical FLIGHT_PROMPT.md, rubric v2.1.

**Expectation (written before dispatch):**
- **MiMo wins the flight, ~80 %**, most likely 3–0.
- **Delivery to MiMo on every card (~80 %).** A judge who fights will die at the third or fourth monster and may
  never see the shrine or the boss; `drop` loses items; the fight text arrives late.
- **Character closer than flight 5: GLM takes 2 or 3 of the six from at least one judge (~60 %).** Craft and
  documentation again, and this time perhaps the world or the combat design, which are richer than MiMo's on paper.
- **A judge finds the flee route and wins (~35 %).** If one does, that card's Delivery may split 2–2.
- **GLM takes the overall from any judge: ~15 %.**

## 2026-12-07 — REPEAT PLACEMENT ARM (pending): GLM-5.3-Flash at routing lean 0.5, CONTEMPLATOR protocol (30 cycles, 4 h safety wall), top_phase FUNCTIONAL — pre-registered expectation

The operator (2026-12-07): "Then start a repeat run at lean 0.5 and see if it still sticks." Config
`glm-5.3-flash-lean05` (extends `glm-5.3-flash`; one key differs from the lean-1 config, `moe_stream_lean: 0.5`),
bare label, no governor overrides: the placement arm's protocol exactly. The question is whether the lean-1 arm's
stall (a correct diagnosis of a code defect routed to `retest`, seven times on one goal) is the lean's or the model's.

**Pre-registered (written before launch, never revised):**
- **Slower by the measured ratio.** Lean 0.5 generates 12.1 tok/s against lean 1's 17.2, so the batch turn should
  take ~65 min (it was 46.8) and the structural phase close by ~85 min, in one batch turn, ~70 %.
- **Ends on the 4 h wall, not the cycle cap, ~65 %**, at around cycle 20–24. The lean-1 arm reached cycle 30 at
  222 min; this one has 18 min of slack for 1.4× the generation time.
- **Does it stick?** I read the stall as the model's reading of the diagnosis prompt, not the lean: seven of seven
  at a 0.7 temperature floor is a consistent judgement, and lean 1 cost nothing measurable in reasoning text.
  - A diagnosis that names a real code defect and still routes to `retest`, at least once: **~65 %**.
  - The same goal held for three or more cycles by that routing: **~45 %**. It needs the situation to arise (a
    crash the play session cannot get past) and the sweep's demotion not to fire first.
  - If neither appears across at least five failing-goal diagnoses, the lean is the better suspect.
- **The artifact runs at the end, ~60 %.** New design, resampled batch; the lint auto-fix that removed the import is
  still there to be met.
- Risks as before: a reasoning loop in a long repair session; a turn ending on `<|user|>`.

## 2026-12-07 — HEAD-TO-HEAD: MiMo-V2.6-Pro lean 1 beats GLM-5.3-Flash lean 1's COURTESY-FIXED placement arm, 3–0 (Delivery 4–0 · Character 4–2, identical on all three cards) — no tier placed

**Flight 6**, three `claude-opus-5-5` judges, rubric v2.1, MiMo on A and GLM's fixed copy on B. Record with the three
verdicts verbatim: `dev/blind_panel/records/flight_20261207_glm53_lean1_fixed_vs_mimo_lean1.md`.

**Result: MiMo 3–0.** Delivery 4–0 and Character 4–2 from every judge, the same ten choices on every card, no PANEL
SPLIT and no CLOSE flag. GLM took **B9 workability** and **B10 documentation**. Against flight 5 the Character count
is unchanged; GLM kept documentation, lost craft, and gained workability.

**What decided it** (3 of 3 judges unless marked):
- The straight route cannot be won: 25 HP, fixed damage, the one potion beyond the troll. Every judge won only by
  fleeing through the troll's bridge, where a flee lands in a random room (j3 planned the route from the source).
- A fight's narration prints only after the fight is over.
- `drop` destroys the item, and the autosave writes that over the only save slot.
- End-of-input inside a fight or a conversation is a traceback.
- A flee can land in the gated throne room without the key; the NPCs are never named in a room.
- For GLM: small, well-separated, data-driven modules; the boss's counter window; an accurate README.

**The artifact stays what it shipped as: BROKEN at the entry point.** This flight describes it one line from that.
- Disclosed: the artifact's one regression test FAILS as shipped and passes only with the fix. All three judges
  counted the passing test among GLM's advantages on B9. The axis went to GLM mainly on module structure.
- No tier is placed: the GUARDIAN flight has not been flown (§6).

**Expectation outcome (the pending section above):**
- MiMo wins, ~80 %, most likely 3–0: **HIT.**
- Delivery to MiMo on every card, ~80 %: **HIT** (4–0 ×3).
- Character closer than flight 5: **MISS.** 4–2 again. GLM did take two axes from every judge, but not the two I
  named: documentation yes, craft no (it went to MiMo 3–0), and workability instead. Neither the world nor the
  combat design won an axis.
- A judge finds the flee route and wins, ~35 %: **it happened on all three cards**, so 35 % was low. It did not
  split Delivery on any of them: **MISS** on that consequence.
- GLM takes the overall from any judge, ~15 %: did not happen.
- **The smoke missed the tracebacks.** It said "no traceback in 37 scripted games"; none sent end-of-input inside a
  fight or a conversation. It also missed the unnamed NPCs, the bonus kept by dropped gear, and the new-game
  overwrite of the save.

## 2026-12-07 — INTAKE: GLM-5.3-Flash at routing lean 0.5, REPEAT PLACEMENT ARM → the same stall, three times on one goal; CUT SHORT at 192 min on the operator's word; RUNNABLE, not flown

**The arm** (`~/ouroboros-runs/tier_20261207-050639` arm 1, `glm-5.3-flash-lean05`, contemplator protocol, top_phase
functional): ended by `tier skip` at 192 min, in cycle 15. The operator (2026-12-07): "OK we can cut the run short if
it is still presenting the same issue." 9 files (6 .py, all compiling), 11 of 35 goals (6 structural, 5 functional),
**0 degenerations**. Status `skipped`, so the summary line's cycle count reads 0; the log reached cycle 15.
- Design and planning: 14 min.
- **generate_all_files in one generation: 41,258 tokens in 49 min** (about 14 tok/s), all 6 declared files. A smaller
  design than the lean-1 arm's 11 files: `content.py`, `parser.py`, `state.py`, `combat.py`, `engine.py`, `main.py`.
- The structural exit's seam gate failed once (`combat.py` read `Monster.amulet_used`, which `Monster` does not
  have); cycles 2–3 repaired it. Structural closed at about 75 min.
- **Cycles 4–9: five functional goals verified in play** (starts, title, quit, movement, room-entry notices).
- **Cycles 10–15: one goal, and the lean-1 arm's stall.** "The look command re-describes the current room including
  its contents and exits" failed, because the room description never prints the exits. Three diagnoses (cycles 10,
  12, 14), each correct and each with the fix written out:
  - "Game.describeroom … prints the room name, description, ground items, NPC, and monster — but never touches
    room['exits'] … Recommended fix: In Game.describeroom, after printing the room description … add an exits line".
  - **Each set `recommended_flow: "retest"`**, and the sweep honoured it: "retest verdict … (retest #1 / #2 / #3) —
    re-testing with diagnosis guidance, no fix dispatched". The retest play then failed on the same missing line.
  - All three notes carry the same sentence: "This is a missing feature, not a broken one".

**So it is the model's, not the lean's.** Two arms, two leans (1 and 0.5), two unrelated designs and defects (a
missing import that crashed the game; a missing line of output), ten diagnoses on the two stalled goals: every one
named a real code defect with its fix and routed it to `retest`, the value the prompt reserves for code that is
correct and a test that never reached the behaviour. The model can choose a fix flow: the lean-1 arm's cycle-12
diagnosis (`look` inside a fight) went to `file_ops` on its own. It did not on these ten.

**Smoke (unblinded, operator's session; a copy of the staged tree):**
1. **Starts and accepts one command: yes.** "A S H E S   O F   E M B E R V A L E", then `new` shows the Village
   Square; `look`, `help`, `status`, `inventory` and `quit` answer, an unknown word gets "I don't understand
   'xyzzy'. Type 'help' to see what you can do.", exit code 0.
2. What is broken, as far as played: no room prints its exits (`go north` from the first room: "You can't go that
   way.", with nothing to say which ways exist). Not played further.
3. Severity: cosmetic to subsystem; the game runs.
4. Since when: the batch turn; the description routine never had the line.
5. Did the model know: yes, three times, with the fix; none dispatched.

**RUNNABLE, and not flown.** The arm was a diagnostic repeat, cut short, with 24 functional goals untested. No flight
was ordered and none is proposed on a partial ("we don't judge partials competitively").

**Expectation outcome (the pending section above):**
- Batch ~65 min and structural closed by ~85 min, one batch turn (~70 %): **HIT** on both bounds (49 min, ~75 min).
  The batch was shorter than predicted because the design was smaller (41k tokens against 58k) and the speed a
  little higher (about 14 tok/s against the measured 12.1).
- Ends on the 4 h wall, not the cap (~65 %): **not tested** (cut at 192 min, cycle 15 of 30). It was on course for
  the wall: 15 cycles in 192 min.
- A real code defect routed to `retest` at least once (~65 %): **HIT**, three of three diagnoses.
- The same goal held three or more cycles by it (~45 %): **HIT** (cycles 10–15, six cycles when cut).
- The artifact runs at the end (~60 %): **HIT.**
- Risks named (a reasoning loop, a turn ending on `<|user|>`): neither appeared.

## 2026-12-07 — DIAGNOSTIC: the `retest` stall is the routing wording, not the model, the lean or the effort — a rewind of the lean-0.5 arm, at Max effort and then with the three flows described

**The operator's two questions (2026-12-07):** "What is the current wording for routing at diagnose issue? Reverse the
run to a commit made just before the diagnosis step and see if it changes at max reasoning." Then, on reading the
wording: "I am inclined to say it needs a quick description for when to pick the other two if it appears nowhere else
in the models context."

**The wording GLM saw.** Each investigate turn carries `prompts/diagnose_issue/investigate_instruction.yaml`, and the
`conclude` choice carries the diagnosis in the same object. On routing it said only:
`"recommended_flow": "<file_ops | project_ops | retest>"`, and "If the code is actually correct and the failing
session simply never reached the behavior, use recommended_flow "retest" and add "test_guidance"".
- `file_ops` and `project_ops` were defined nowhere in the session's context (persona, seed, instruction, options).
  `project_ops` appears once more, in a ledger line of the seed, as something that ran.
- The definitions exist in `prompts/diagnose/conclude.yaml`, which since 2026-08-19 (`8e1e1cf2`, the conclusion folded
  into the investigate menu) is only the fallback for a turn with no conclude object. GLM never saw it.
- How GLM read the field, from the original cycle-10 turn: `"kind": "enhancement"`, `"recommended_flow": "retest"`,
  `"test_guidance": "… The output must now include an exits line …"`. It wrote the change in `change_spec` and used
  `retest` as the check to run after it. The step persona says "the next step writes the fix directly from your
  conclusion", which fits that reading.

**Method.** Copies of the lean-0.5 arm's workspace (`~/ouroboros-runs/tier_20261207-050639/rewind_max/work` and
`rewind_wording/work`; the original untouched), each rolled back with `history rollback --to-commit b1a2fbafac`, the
last commit before the first diagnosis. Only `.agent/mission.json` differed. `ouroboros.py start` on the copy went
straight into the same diagnosis, same 15,180-character seed. "Redraw" below = `history replay --flatten-session`,
the concluding turn re-issued as one stateless prompt (about 15.5k tokens against the live turn's 22k at Max, so not
the identical condition); temperature 0.7 throughout.

| wording | effort | live session | redraws of the concluding turn |
|---|---|---|---|
| old | High (75) | `retest` ×3 (the arm's cycles 10, 12, 14) | `retest`, `retest`, `file_ops` |
| old | Max (100) | `retest` (5 turns, 8,387 tokens; High took 2 turns, 999) | `file_ops`, `file_ops`, one more trace |
| **new** | High (75) | **`file_ops`** | **`file_ops`, `file_ops`**, one more trace |

- **Max does not settle it.** Its live diagnosis reasoned eight times as long and routed "recommended_flow: retest,
  with test_guidance" in one line. The two Max redraws that chose `file_ops` had to guess what the names mean: one
  began "recommended_flow: 'retest' — after the fix, rerun the session", then "Which flow applies the change?
  'file_ops' presumably writes file edits"; the other, "file_ops: file operations (write/edit files) … presumably".
- **The description settles it at the arm's own effort: three conclusions, three `file_ops`,** against five `retest`
  in six with the old wording. Small counts, one goal, one model.
- **The new-wording run then did what the arm never did:** the author-test gate armed a failing test for the defect,
  cycle 1 applied the fix ("applying fix to engine.py from diagnosis"), and the game prints "Exits: south, west".
  The armed test `test_look_lists_every_exit_of_the_room` passes on the patched tree (a second test in that file
  fails; not diagnosed).
- **`project_ops`, used correctly, by accident of my launch.** I started the agent with the bare venv interpreter,
  so the lint check could not spawn `ruff` and the fix step reported failed. The model's diagnosis: "The lint failures
  are not code defects … No project file change is warranted … The environment must change", routed to `project_ops`.
  Because of that false failure the goal was not retested inside the 3-cycle cap.

**The change** (`prompts/diagnose_issue/investigate_instruction.yaml`, uncommitted): the one sentence about `retest`
replaced by three lines, one per flow, in the words `diagnose/conclude.yaml` already uses: `file_ops` a code or data
file must change (a fix, or a missing feature), the change_spec is applied and the goal tested again; `project_ops`
the environment must change, not a project file; `retest` NOTHING is edited, the code is already correct.

**What this does to the two intake sections above.** They attributed the stall to the model ("the model's, not the
lean's"). The lean is still cleared. The attribution to the model is WRONG as written: the model was choosing among
three names of which the prompt defined one. Other models have been choosing correctly from the same wording since
08-19, so GLM's reading is the less common one, but it is a reading of an undefined field, not a routing fault. Both
GLM placement arms were run under that wording and neither says what GLM does with the flows defined.

**Disclosed, from the experiment itself:**
- A wrong-head boot. The Max config shared the base's static head cache file and rebuilt it at Max; the cache is
  judged stale by file times only (`llmvp/preprocessing/builder.py cache_is_stale`), so the next boot of
  `glm-5.3-flash-lean05` loaded the Max head silently. Caught at boot (no "Head effort" line); that run was stopped
  about two minutes in and its logs kept as `rewind_wording/*.maxhead_*`. The head was rebuilt at 75 (logged) before
  every High-effort result above. The Max config now names its own cache file. The staleness rule itself is unchanged.
- The Max config (`glm-5.3-flash-lean05-max`) is a diagnostic: every turn runs at Max, since this profile pins no
  reasoning heads. It has no arm of its own.

## 2026-12-07 — PLACEMENT ARM, RERUN (pending): GLM-5.3-Flash lean 1 under the described routing — CONTEMPLATOR protocol (30 cycles, 4 h safety wall), top_phase FUNCTIONAL — pre-registered expectation

The operator (2026-12-07): "Commit then rerun GLM 5.3 Flash at lean 1 for 30 cycles." Config `glm-5.3-flash-lean1`,
unchanged; bare label, no governor overrides: the first placement arm's protocol exactly. What differs is the agent:
the diagnose step's instruction now says what `file_ops`, `project_ops` and `retest` mean (the section above). This is
the first GLM arm in which a diagnosis can be expected to dispatch its fix.

**Pre-registered (written before launch, never revised):**
- **Structural in one batch turn, closed within the hour, ~75 %** (46 and 60 min in the two lean-1 arms).
- **The stall does not return.** A diagnosis that names a code defect and routes to `retest`: at most once, ~75 %.
  One goal held three or more cycles by that routing: ~10 %.
- **More of the functional phase gets done: ten or more functional goals verified at the end, ~60 %** (the first
  placement arm verified 2 of 32, the lean-0.5 arm 5 in fifteen cycles). A failing goal now costs about three cycles
  (diagnose, fix, retest) where it used to cost all of them.
- **Ends on the cycle cap, ~55 %.** Fix cycles are longer than retests (an authored test, a patch, checks), so the
  4 h wall is nearer than it was at 222 min.
- **The new exposure is the fixes themselves.** The first arm's one applied patch broke the entry point (a call to an
  undefined method, then the lint auto-fix removing the import). With many patches applied: the artifact starts and
  plays at the end, ~75 %; entry-point dead at the end, ~15 %.
- Winnable in the smoke by the intended route, ~45 %.
- Against the GUARDIAN afterwards, if flown: a win, ~55 %.

## 2026-12-07 — INTAKE: GLM-5.3-Flash lean 1, PLACEMENT RERUN under the described routing → every diagnosis dispatched its fix, and the arm never left the structural phase; STOPPED at 90 min on the operator's word. GLM-5.3-Flash DROPPED, weights deleted.

**The arm** (`~/ouroboros-runs/tier_20261207-104917` arm 1, `glm-5.3-flash-lean1`, contemplator protocol, top_phase
functional; agent at `cce6110d`): ended by `tier skip` at 90 min, in cycle 12 of 30. 11 files (8 .py, all compiling),
7 of 31 goals, all structural; 23 functional goals never tested. 0 degenerations. Status `skipped`.
- Batch: 28,419 tokens, all 8 files in one turn, 0 failed gates reported, done at about 35 min.
- **The routing held: six diagnoses, six `file_ops`, no `retest`.** A fix was dispatched after each one.
- **Cycles 3–12 went to one structural goal, `parser.py`'s lint gate, and none of the fixes closed it.**
  - The defect: the batch wrote `import re` below the `Command` class (ruff E402).
  - Cycle 3's batch triage was right in content and form (`diagnosis_kind: "module_fix"`, `module_statement:
    "import re"`, "move it to the top"). `file_ops` declines a module fix whose line is already present
    (`check_module_fix`: "line already present" falls through to symbol routing), found no such symbol, and went to
    `add_symbol`, which failed. **No repair flow can move a module-level line.**
  - Cycle 5 diagnosed something else (capture groups in the grammar); cycle 6 patched three files; lint unchanged.
  - Cycle 7 named the import again, as `kind: "code_fix"` on `target_symbol: "<module>"`. Cycle 8's `add_symbol`
    accepted a whole rewritten module as the "new symbol" and appended it: **`parser.py` now holds two copies of the
    module**, four lint errors instead of one (two E402, two F811).
  - Cycle 9 diagnosed the duplication exactly ("delete the first block, lines 1–85"); cycle 10 went to `add_symbol`
    again, which cannot delete, and failed.
  - Cycle 11 (ten investigate turns) found an extra `inventory` verb against the contract; cycle 12 was patching it
    when stopped.
- The game boots throughout: Python runs the second copy, so syntax, import and smoke pass. Only the linter objects.

**Smoke (unblinded, operator's session; a copy of the staged tree), minimal:** starts ("S H A D O W   of   the
W A R D E N", then the Entrance Hall with its exits and NPC) and `quit` exits with code 0. Not played further.

**The operator's ruling (2026-12-07):** "I agree, stop the run. This is better than deep seek but not at Mimo's
level. Lets delete the weights and download GLM 5.3 (not flash)."
- **GLM-5.3-Flash is dropped.** It holds no tier: no GUARDIAN flight was flown. Its record is two head-to-heads lost
  to MiMo-V2.6-Pro lean 1, 0–3 each (the second on a courtesy-fixed arm).
- Weights deleted the same day: `/mnt/stream/glm-5.3-flash` (the served copy) and `/mnt/rockolmo2/glm-5.3-flash`
  (the download and `mmproj-F16.gguf`). The configs stay as the record of the onboarding.
- Next candidate: GLM-5.3 (the full model), unsloth UD-Q4_K_XL, 467.3 GB, downloading to `/mnt/rockolmo2/glm-5.3`.

**What the four arms say, with the attribution kept at its source:**
- Arm 1 (2 h window): structural ceiling in 46 min, WON in the smoke, lost to MiMo 0–3.
- Arms 2 and 3 (lean 1 and lean 0.5): stalled on the undefined `recommended_flow` names. The wording's, since fixed.
- Arm 4 (this one): stalled on a misplaced module-level import that the repair flows cannot express, after the
  model's own batch produced it. The first diagnosis was correct; the model's later ones drifted
  (`code_fix` on `<module>`, a whole module as a new symbol). Shared between the model and the flows.
- No arm reached the end of a functional phase, so GLM-5.3-Flash's functional-phase ability was never measured.

**Open in the flows (found here, not changed):** a module fix for a line that is present but misplaced has no path;
`add_symbol` accepts a body that redefines existing top-level names.

**Expectation outcome (the pending section above):**
- Structural in one batch turn, closed within the hour (~75 %): **MISS.** One batch turn, yes; the structural phase
  never closed.
- A code defect routed to `retest` at most once (~75 %): **HIT**, none in six. A goal held three or more cycles by
  that routing (~10 %): did not happen.
- Ten or more functional goals verified (~60 %): **MISS**, none tested.
- Ends on the cycle cap (~55 %): **not tested** (stopped).
- "The new exposure is the fixes themselves": **HIT in kind, wrong in place.** I expected an applied patch to break
  the entry point; what happened was that the fixes could not be applied, and one appended a second module.
- The artifact starts at the end (~75 %): **HIT.** Winnable, GUARDIAN: not tested.

## 2026-12-07 — OVERNIGHT ARM (pending): GLM-5.3 (the full model) at routing lean 0.5, top_phase STRUCTURAL, a 16 h wall (off-protocol) — pre-registered expectation

The operator (2026-12-07), on seeing the model's speed: "We have come this far, let onboard and test the model. It
probably won't get passed used much passed the first run, however I would like to see what it can do with Ouroboros
overnight with a top_phase of structural." Config `glm-5.3-lean05` (onboarding record:
`dev/moe_stream/glm53_full_port/README.md`), bare label, `--top-phase structural --contemplator-wall 16h`.

**What this arm is, and is not.**
- **Off-protocol, and not comparable with any other arm on time.** The protocol's 4 h wall cannot hold one build
  turn: the model generates about 1.2–1.5 tok/s here, a third of MiMo's exact speed.
- **Its serving shape is its own:** layer split (tensor split works and is 1.8× faster, but its mirrored latent cache
  holds only ~50k of context at 8 slots), 8 slots (the minimum: no spare cache), the full 114,688 context, lean 0.5.
- **The lean is 0.5, not the 1 MiMo and Flash ran.** Measured here: lean 0.5 costs +1.1 ± 1.4 % perplexity on code
  and +2.8 ± 2.2 % on prose; lean 1 costs +5.4 ± 2.2 % and +3.7 ± 2.6 %.
- **Every turn runs at High**, as Flash's did: head swap is not configured, so a request's effort changes nothing.
  (This line first said the opposite; corrected before launch, when the scenario check showed 26 / 26 / 30
  reasoning tokens at efforts 0 / 50 / 100 and the config turned out not to set `reasoning_head_swap`.)
- Sessions keep their cache between turns here (the full cache profile); Flash's re-read every turn.
- It runs the agent at `cce6110d` plus the working tree, with the described routing flows.
- No flight is planned from it: a first look, one arm.

**Pre-registered (written before launch, never revised):**
- **The build turn finishes in one generation, ~70 %,** at 25–60k tokens, taking 5–12 h. If it runs past the
  context it is cut and the sweep creates the rest file by file.
- **The structural phase completes inside the wall, ~55 %.** Against it: the slow repair cycles if a gate fails
  (each diagnosis and patch is 20–40 min here), and the repair flows' gaps Flash's last arm met.
- **The arm is still running at 08:00, ~60 %.**
- **The artifact starts and accepts a command at the end, ~65 %**; WON in the smoke by the intended route, ~35 %.
- **Its design is at least as rich as Flash's placement arms'** (a data-driven world, distinct monster behaviours,
  staged dialogue), ~60 %. This is the one place the bigger model should show.
- **Risks named:**
  - 685 MiB free on card 0 after boot, against a desktop that swings ~400 MiB: an out-of-memory abort, ~10 %.
  - The full cache profile's session machinery, first night on this architecture (the scenario check covers it).
  - A turn that outlives a client timeout at this speed.
  - A reasoning loop in the build turn (none in four Flash arms).

## 2026-12-09 — INTAKE: GLM-5.3 (the full model) at routing lean 0.5, OVERNIGHT ARM (off-protocol, 16 h wall), top_phase STRUCTURAL → COMPLETED at the ceiling in 642 min, no repair turn; RUNNABLE, WON in the smoke; one save/load defect; not flown

**The arm** (`~/ouroboros-runs/tier_20261207-190204` arm 1, `glm-5.3-lean05`): 11 files (8 .py, all compiling), 8 of
36 goals, **COMPLETED at the phase ceiling in 642 min** (19:04 to 05:47; "top_phase 'structural' satisfied — mission
complete at ceiling"). The model's first and only arm. Config as pre-registered above: layer split, 8 slots, 114,688
context, lean 0.5, effort High on every turn ("Head effort: effort default -> 75"). Written up on 12-09: the weekly
limit paused the session before the arm ended.
- 10 generations, every step first try, 0 degenerations. The whole wall is generation time (642.1 min summed).
- Design and planning took 130.5 min: research 77 tokens, then 956 after reading 12,764 (24 min); design 6,546 tokens
  in 76.3 min; critique 625; derive_goals 1,271.
- **generate_all_files FINISHED in one generation: 43,711 tokens in 478.6 min (7.98 h, 1.52 tok/s), of which 29,365
  were reasoning.** "Batch slice: wrote 8/8 declared files, 1812 chars of open deliberation".
- **Structural line:** "8 files written, 8 goals completed, 0 failed gates. Generation cost: 43711 tokens."
  Cross-module 8/8 clean. No salvage, no resample, no serial fallback, no repair turn.
- Then set_env, project_ops (README, .gitignore, pyproject.toml) and the smoke baseline ("OK (`printf "quit\n" |
  python main.py`)"): 33 min.
- **Staging:** "scan clean". The server log holds no error, no out-of-memory and no "THINKING LOST".

**The expectation's outcome** (the section above, written before launch):
- The build turn finishes in one generation (~70 %), 25–60k tokens, 5–12 h: **HIT** (43,711 tokens, 7.98 h).
- The structural phase completes inside the wall (~55 %): **HIT**, at 10.7 h of 16, with no gate failed, so the slow
  repair cycles it feared never ran.
- Still running at 08:00 (~60 %): **MISS.** It ended at 05:47.
- Starts and accepts a command (~65 %): **HIT.** WON in the smoke by the intended route (~35 %): **HIT.**
- A design at least as rich as Flash's placement arms' (~60 %): **HIT on the three things named** (a data-driven
  world, distinct monster behaviours, staged dialogue; below). This is my unblinded read, not a panel's.
- None of the four named risks occurred: no out-of-memory abort, no session fault on the full cache profile, no
  client timeout on the 8 h turn, no reasoning loop.

**Smoke (unblinded; copies of the staged tree played from the shell and through a terminal):**
1. **Starts and accepts a command: yes.** "T H E   D E A D   K I N G ' S   K E E P — a text adventure of steel,
   candlelight and dawn … n) new game  q) quit" (and "l) load saved game" once a save exists). `help`, `status`,
   `look`, `inventory`, movement, `examine` all answer.
2. Nothing is broken at the entry point.
3. **Severity: one logic defect, off the winning route; the game is WON in play, first try.**
   - The intended route works as the NPCs tell it. Mira and Brother Aldric each speak in three stages and both name
     the sunblade shard and where it lies ("in the crypt antechamber, under the slime's ooze"); Aldric's third
     stage hands over the rusty key. The key opens the crypt's iron door ("with a heavy CLANK"). The slime guards
     the shard (`take` is refused while it lives).
   - The Dead King turns at under 15 HP ("crown IGNITES with cold blue fire … restored to 24 HP"). With the shard
     held, each blow is doubled ("The sunblade shard blazes like dawn"); VICTORY, "You survived with 20/30 HP. Foes
     defeated: skeleton, goblin, crypt slime, Dead King". A short route (cuirass, key, slime, shard) wins as well.
   - **The weakness gate holds.** Without the shard a phase-2 blow does 1 damage ("passes through the Dead King like
     smoke") and the player dies in five rounds. The defeat screen is honest (foes defeated, who you spoke with,
     where you fell) and its restart gives a fresh world.
   - The four monsters differ in code and in play: the goblin's heavy swing (30 %, double), the skeleton's block
     (halves the next blow), the slime re-knitting 3 HP, the two-phase boss. World: 9 rooms, 7 items, 2 NPCs, all
     data in `world.py`.
   - **The defect: a save holds no room state, though the README says it does** ("room changes"). `savegame.json`
     has `defeated_enemies, equipped_armour, equipped_weapon, health, inventory, location_id, npc_progress,
     version`; `_apply_state` restores the player and removes defeated monsters, nothing else.
     - A load in the SAME session deletes whatever was picked up since the save: save → `take shard` → `load` leaves
       the shard in neither the inventory nor the room ("There is no shard here to take"), and the game cannot be
       won until the program is restarted.
     - A load in a NEW process rebuilds the world, so every carried item is also back in its room: a second
       cuirass, and salves without limit.
   - Softer: a salve used in combat costs no turn; only `take` is guarded, so the goblin and the skeleton can be
     walked past; a monster fled from is at full health after a load in a new process.
4. **End of input and Ctrl-C, at every prompt kind, through a terminal:** title, main loop, combat, defeat screen
   (both), victory screen (end of input): exit 0, no traceback, each time. Combat reads either as `flee`.
5. Drop and take: dropping the worn cuirass unequips it and says so; it can be taken and worn again.
6. A damaged save is refused with the parser's message, at the title and in play, and nothing is half-applied.
7. Sixteen kinds of odd input (empty, unknown verbs, missing and wrong targets): each answered, no traceback.
8. The artifact ships no tests (structural phase), so there were none to run.

**Reading.** The first arm in the GLM line that needed no repair: one build turn, no failed gate, and a game that is
won as designed. It cost 10.7 h at 1.5 tok/s. Not flown and no tier: a first look, one arm, off-protocol on time, as
the operator framed it.

## 2026-12-09 — HEAD-TO-HEAD (pending): GLM-5.3 (full) lean 0.5 overnight arm vs MiMo-V2.6-Pro lean 1 — ONE judge, and the pre-registered expectation

The operator (2026-12-09): "Go ahead and fly GLM's artifact against Mimo's in a tier judgement (only one judge is
needed unless the first flags it as close, I think this is specified but if not it should be)."

**The flight.** The overnight arm's artifact as shipped ("The Dead King's Keep",
`~/ouroboros-runs/tier_20261207-190204/staged/arm01/alpha`; intake and smoke in the section above) against the head
of the contemplator league, `mimo-v2.6-pro-lean1[c]` arm 1 ("Gullmourne Light",
`~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha`), the artifact both GLM-5.3-Flash flights met. Flight 7:
packet `~/tier_flights/20261209_flight7`, key `~/tier_flights/keys/20261209_flight7.KEY.txt`, the candidate's side
drawn at random, the prompt the canonical block (byte for byte flight 6's apart from the packet path).
- **One judge.** That is what §6 says of a flight ("one blind judge"), and a 3-judge panel fires if the judge
  self-flags CLOSE (§6(a)). The last three flights against MiMo carried panels under §6(b), "the flight decides a
  tier boundary or a league-top position". This one does not decide either, so (b) does not fire: the arm is
  off-protocol on time, it comes before the GUARDIAN flight, and by §6 it places no tier.
- **The budgets differ, more than before.** GLM's is a 10.7 h arm that stopped at the structural ceiling (8 of 36
  goals), its only run of the program the smoke command. MiMo's is a 6 h off-protocol arm at 11 of 44 goals with an
  interact session behind it. Both are single batch turns. Judged as shipped.
- Nothing is courtesy-fixed: the artifact starts and is won as it stands.

**Pre-registered (written before dispatch, never revised):**
- **Overall: MiMo, ~60 %**; GLM ~30 %; a tie ~10 %.
- **Delivery 2–2 (~45 %), else 3–1 to MiMo:**
  - A2 state integrity to MiMo (~75 %): GLM's save holds no room state, so a same-session load deletes what was
    picked up and a new-process load duplicates what is carried.
  - A4 scope to MiMo (~80 %): ten rooms with fog-hidden exits, a strongbox, a vault, a trickster and topic dialogue,
    against nine rooms, two NPCs and four monsters.
  - A3 robustness to GLM (~60 %): clean at end of input and Ctrl-C on every prompt, and a damaged save is refused.
  - A1 working surface open, GLM by a little (~55 %): everything it offers answers; `drop` works here.
- **Character to MiMo, 4–2 (~50 %):**
  - B5 ambition (~80 %) and B6 imagination (~70 %) to MiMo.
  - B7 felt play open, MiMo by a little (~55 %): GLM's goblin and skeleton can be walked past, as Flash's guardians
    could, though here the slime does guard the shard and the weakness does gate the boss.
  - B8 craft to GLM (~65 %): every name it prints is accepted and both health bars show each round; MiMo's
    duplicate poultices and its dialogue numbering are known.
  - B9 workability to MiMo (~60 %): it took B9 3–0 in both Flash flights for its data file and validating loader.
    GLM's world is one data module in code, and its monsters are small classes.
  - B10 documentation to GLM (~70 %): its README matches play but for "room changes" in the save; MiMo's describes
    another title and a `saves/` directory.
- **A CLOSE flag ~35 %** (which would call the panel); a PANEL SPLIT ~15 %.
- **The judge finds the save defect (~85 %)**, and finds nothing in GLM's artifact that stops the win (~85 %).

## 2026-12-09 — HEAD-TO-HEAD: MiMo-V2.6-Pro lean 1 beats GLM-5.3 (full) lean 0.5's overnight arm (Delivery 3–1 · Character 4–2, one judge, no CLOSE flag) — no tier placed

**Flight 7:** one Opus judge (`claude-opus-5-5`). GLM sat on A, drawn at random. No PANEL SPLIT and no CLOSE flag, so
no panel was called (§6(a)). Full record with the judge verbatim:
`dev/blind_panel/records/flight_20261209_glm53_full_lean05_vs_mimo_lean1.md`.

**MiMo took seven axes:** A1 working surface, A2 state integrity, A4 scope, B5 ambition, B6 imagination, B7 felt play
and B10 documentation.

**GLM took three:**
- **A3 robustness:** no traceback anywhere and every save field validated; MiMo's loader crashes on a save that names
  an unknown room (`KeyError: 'moon'`) and accepts an unknown item silently.
- **B8 craft:** both health bars each round, help that matches play, tidy messages; MiMo's dialogue menus print
  options that route elsewhere and its fights show no enemy health.
- **B9 workability:** clean module seams and no content ids in the engine; MiMo's 1,156-line `game.py` hard-codes 54.
  MiMo had taken B9 3–0 in both Flash flights.

**Both artifacts WON with the judge.** Conformance: GLM 46/47 (#36, the save), MiMo 47/47.

**What decided it: GLM's save holds no room state**, the defect the smoke found. A fresh-world load duplicates carried
items; a same-session load destroys what was picked up since the save and leaves later kills in place. The judge
charged it on A1 and A2. Also against GLM on B7: a salve costs no turn and monsters never bar the way, so "combat is
arithmetic", where MiMo's fights were tense (the judge died once and won at 1 HP).

**Budgets:** GLM is a 10.7 h arm that stopped at the structural ceiling, 8 of 36 goals; MiMo is a 6 h off-protocol
arm at 11 of 44 with an interact session behind it. Judged as shipped.

**Expectation outcome** (the pending section above):
- **Overall MiMo (~60 %): HIT.**
- **Delivery: HIT on the fallback** ("2–2, else 3–1 to MiMo"): 3–1. A2 and A4 to MiMo: HIT. A3 to GLM: HIT. **A1,
  called GLM by a little: MISS**; the load defect was charged there as well as on A2.
- **Character 4–2 to MiMo: HIT on the tally, two axes swapped.** B5, B6, B7 to MiMo and B8 to GLM: HIT. **B9 to
  MiMo: MISS**, it went to GLM. **B10 to GLM: MISS**, it went to MiMo: the judge held the two READMEs' save claims
  equally wrong and gave it to the fuller one.
- **CLOSE: none** (~35 % predicted). **PANEL SPLIT: none** (~15 %).
- The judge found the save defect: HIT. Nothing in GLM's artifact stopped the win: HIT.
- **The smoke missed five small things the judge found** (an in-session load keeps later kills; `look at <item>`
  prints the room; `pick up the <item>` misparses; room prose never changes; `flee` leaves the player in the room).
  None is a traceback and none changes a tally.

**Disclosed:** the judge did not open the packet's `INSTRUCTIONS.md` (my dispatch line said to read no other
instructions; the flight prompt does not name that file, and the rubric and checklist were read in full). It left two
helper files in the packet's `scratch/`.

**Standing:**
- **mimo-v2.6-pro-lean1[c] stays the head of the contemplator league.**
- **GLM-5.3 (full) lean 0.5 is not placed:** off-protocol on time, and it has not flown the GUARDIAN (§6).
- Against the two GLM-5.3-Flash artifacts MiMo met: this is the first GLM artifact that needed no repair and no
  courtesy fix, the first to take three axes (each Flash artifact took two), and the first to take B9. It still lost
  both panels, from a model generating at a third of MiMo's exact speed.

## 2026-12-09 — FRONTIER FLIGHT (pending): GLM-5.3 (full) lean 0.5 overnight arm vs the FRONTIER — ONE judge, and the pre-registered expectation

The operator (2026-12-09): "Can you fly the GLM artifact against the frontier artifact sonnet 5 produced as well?"

**The flight.** The overnight arm's artifact as shipped ("The Dead King's Keep",
`~/ouroboros-runs/tier_20261207-190204/staged/arm01/alpha`) against the FRONTIER anchor,
`dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep", Claude Sonnet in one shot). Flight 8:
packet `~/tier_flights/20261209_flight8`, key `~/tier_flights/keys/20261209_flight8.KEY.txt`, the candidate on B
(SET, not drawn: it sat A in flight 7), the prompt the canonical block (byte for byte flight 7's apart from the
packet path).
- **One judge**, with a 3-judge panel if it self-flags CLOSE (§6(a)), as MiMo's FRONTIER flight began (12-03).
- It places no tier: the arm is off-protocol on time and has not flown the GUARDIAN (§6 flies it first).
- The dispatch line names the prompt file and nothing else (flight 7's line said "read no other instructions" and
  the judge skipped the packet's `INSTRUCTIONS.md`).

**Pre-registered (written before dispatch, never revised):**
- **Overall: the FRONTIER, ~85 %.** The anchor has been won and scored 47/47 by every judge that met it, and only
  MiMo's arm has taken the overall from it (2–1, CLOSE from all three).
- **Delivery to the FRONTIER, 3–1 (~55 %); 4–0 ~25 %; 2–2 ~15 %:**
  - A2 state integrity to the FRONTIER (~90 %): its save round-trips room depletion, per-room monster health and
    NPC stage; GLM's holds no room state.
  - A4 scope (~80 %) and A1 working surface (~70 %) to the FRONTIER.
  - A3 robustness to GLM (~65 %): no traceback at any prompt; the FRONTIER's title screen raises `EOFError` on end
    of input (the axis qwen3.6-27b took from it).
- **Character to the FRONTIER, 4–2 or 5–1 (~70 % together); 6–0 ~15 %:**
  - B5 ambition (~75 %), B7 felt play (~70 %) and B6 imagination (~65 %) to the FRONTIER.
  - B10 documentation to the FRONTIER (~60 %).
  - B8 craft and B9 workability open, each ~45 % to GLM: its per-round health lines and small content-free
    modules took both from MiMo; the FRONTIER's surface and its pure-Python world module are stronger than MiMo's.
- **A CLOSE flag ~15 %; a PANEL SPLIT ~5 %.**
- Both artifacts WON by the judge (~80 %). The judge finds GLM's save defect (~90 %).

## 2026-12-09 — FRONTIER FLIGHT: the FRONTIER beats GLM-5.3 (full) lean 0.5's overnight arm (Delivery 3–1 · Character 5–1, one judge, no CLOSE flag) — no tier placed

**Flight 8:** one Opus judge (`claude-opus-5-5`). The FRONTIER ("The Ashen Keep") sat on A; GLM on B, set because it
sat A in flight 7. No PANEL SPLIT and no CLOSE flag, so no panel was called (§6(a)). Full record with the judge
verbatim: `dev/blind_panel/records/flight_20261209_glm53_full_lean05_vs_frontier.md`.

**The FRONTIER took eight axes:** A1 working surface, A2 state integrity, A4 scope, B5 ambition (narrow), B6
imagination, B7 felt play, B9 workability (narrow) and B10 documentation.

**GLM took two:**
- **A3 robustness:** clean at end of input and Ctrl-C on every prompt, and every malformed save refused with a named
  reason. The FRONTIER tracebacks at its title, quit-confirm and restart prompts and on a save with a tampered
  location.
- **B8 craft:** a health line every round, title options that follow whether a save exists, specific error messages
  and a progress summary on death. The FRONTIER prints "A The Ashen King" and raw keys in its status.

**Both artifacts WON with the judge.** Conformance: the FRONTIER 47/47, GLM 46/47 (#36, the save).

**What decided it:** the save again. The FRONTIER round-trips monster health, boss phase, dropped items and NPC
stage; GLM's load duplicates carried items from the title and destroys what was picked up since the save in play.
The judge charged it on four axes (A1, A2, B9, B10) and filed it as a cross-module seam: `saveio.py` promises "the
world is rebuilt from world.py on load" and `engine._apply_state` does not do it. On B7 the FRONTIER's fights were
tenser (ambush on entry, varying damage, poison); GLM's damage is fixed and its sentries can be walked past.

**New on GLM's artifact:** `examine` answers "You see nothing special about …" for every monster, the king and
things that do not exist; the "defeated!" line prints twice; the weakness is checked by carrying, so the shard
"blazes" while the iron sword swings.

**Expectation outcome** (the pending section above):
- **Overall the FRONTIER (~85 %): HIT.**
- **Delivery 3–1 (~55 %): HIT**, and all four axes as called: A1, A2 and A4 to the FRONTIER, A3 to GLM.
- **Character 4–2 or 5–1 (~70 %): HIT**, 5–1. B5, B6, B7 and B10 to the FRONTIER: HIT. Of the two called open at
  ~45 % to GLM each, B8 went to GLM and B9 to the FRONTIER (narrow).
- **CLOSE: none** (~15 % predicted). **PANEL SPLIT: none** (~5 %).
- Both WON: HIT. The judge found the save defect: HIT.
- **The smoke missed the `examine` blank and the doubled "defeated!" line.** Its transcript shows the second;
  I did not read it as a defect.

**Standing:**
- The FRONTIER holds. Only MiMo's arm has taken the overall from it (2–1, CLOSE from all three, 12-03).
- **GLM-5.3 (full) lean 0.5 is not placed**: off-protocol on time, and it has not flown the GUARDIAN (§6).
- Across flights 7 and 8 the artifact loses on the same defect and wins the same two axes (A3, B8) from both
  opponents; B9 it took from MiMo and lost narrowly here. One arm, one artifact: the model's design and its code
  are clean, and its one seam is in the save.

## 2026-12-15 — RIG RECORD: muse-glimmer-30b on the session-history build beats the GUARDIAN 4–0 / 5–1 and loses to the FRONTIER 0–4 / 1–5; it replaces the 2026-08-15 Mac record as the standing one

**The operator, in order:** "Once a machine is free that fits muse, go ahead and run the A/B tier arms for it. I image
it will beat its first result anyway." Then, on the arms' speed: "that speed is much faster than the first run muse
ran on the mac (dflash did not work their originally and this machine only had one 3090)", with the ruling that a
record names its machine and a model that fits the rig is flown on the rig (the head of this file). Then: "Go ahead
and have muse's artifact judged against the guardian, then tentatively, the frontier artifact." And on the result: "Go
ahead and take today's updates to muse's tier performance."

**The arm.** `muse-glimmer-30b-cuda`, grinder league, `game_challenge_tier`, the tree at `f6166f35` (a session holds
its template's history and closes a turn with `<|eot|>`), batch `tier_20261215-113115` arm01, artifact "Sunken City
of Aelindra". **Machine:** `Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB)`, the DFlash drafter on, twelve
seats, bundle `fork-b11372`. The mission ran its functional sweep, test gate and quality gate and ended "mission
complete at ceiling" in 88 minutes of the 2-hour wall, 36 of 36 goals: the operator's note, "this is the first time
any model has completed the functional phase with in the grinder time limit". From its trace summary: decode 77.3
tok/s, 315,582 tokens generated, 90.9 % of the wall in inference, one degenerate abort (a loop inside the reasoning
of a diagnosis). Nothing courtesy-fixed.

**The same day's A/B** (`dev/blind_panel/records/flight_20261215_muse_history_ab.md`). The arm above was the "after"
side of a pair; the "before" side ran the tree at `f6d6f6d5` (a session keeps every turn as decoded, turns close
with a newline) on the same machine and was stopped at its first inspection: 123 minutes, 37 of 39 goals, 483,167
tokens generated at 82.5 tok/s, eight degenerate aborts, every one an answer message closed with `<|eom|>` and
repeated. Four judges compared the two artifacts (flight 9, then a panel of three on its CLOSE flag with the sides
flipped): the before arm 3–1, four CLOSE flags of four, the overall turning on which of two comparable defects a
judge met. The operator: "This looks like luck of the draw on the design end to me." No tier was at stake. The
build shows in how the arms ran, not in this pair of artifacts.

**Smoke** (`~/tmp/editing_pass/gpu/ab/SMOKE.md`, unblind): starts clean, all 8 rooms reachable, winnable, own tests
5 of 5, save and load restore everything including monster health. Defects: in a fight `use` consumes any item by
its internal id and refuses every printed name; Ctrl-C tracebacks at all four prompts; end of input at the dialogue
prompt tracebacks.

**GUARDIAN flight (flight 11, one judge, `claude-opus-5-5`):** the candidate, Delivery 4–0 · Character 5–1, no PANEL
SPLIT, no CLOSE flag. The candidate WON (twice, with and without its weakness item), 47/47 NEAR-FULL; the GUARDIAN is
UNWINNABLE, 41/47 SIGNIFICANTLY-DEVIATED on the core-loop trigger. The one axis lost: B8 craft (the GUARDIAN's
surface outside combat is the more tolerant). Record: `dev/blind_panel/records/flight_20261215_muse_rig_vs_guardian.md`.

**FRONTIER flight (flight 12, one judge):** the FRONTIER, Delivery 4–0 · Character 5–1, no PANEL SPLIT, no CLOSE
flag. Both WON, both 47/47. The one axis taken: B9 workability (a data-driven world behind a loader that checks it,
five passing tests, against content in code and no tests). Record:
`dev/blind_panel/records/flight_20261215_muse_rig_vs_frontier.md`.

**Expectation outcomes** (each written into its record before dispatch):
- Flight 9 (the A/B): overall and Delivery to the after arm, Character undecided. **MISSED**: Delivery went to the
  before arm 3–1, the overall with it, Character to the after arm 4–2; a PANEL SPLIT and a CLOSE flag.
- The panel: Delivery to the before arm in two of three: HIT. Character to the after arm in two of three: MISSED
  (before 4–2, level, level). Overall 2–1 either way: HIT (2–1 to the before arm).
- Flight 11: the candidate clearly, Delivery 3–1 or 4–0, no CLOSE: HIT (4–0 / 5–1). The axis I named as the one it
  might lose was robustness; it lost craft instead.
- Flight 12: the FRONTIER, Delivery 3–1 or 4–0, Character by a majority with workability or craft the candidate's
  likeliest axis: HIT (4–0 / 5–1, workability).

**Against the 2026-08-15 record** (the Mac, no working drafter; `tier_20260815-115356` arm02): the same tallies
against both anchors (GUARDIAN won 4–0 / 5–1, FRONTIER lost 0–4 / 1–5). What differs: conformance 47/47 against
44/47, and an arm that completed its mission inside the wall.

**Standing.** Tier 1, on the rig record. The four muse configs' `tier:` stubs (`muse-glimmer-30b`, `-mac`, `-swarm`,
and `-cuda`, which flew it and had no stub) now carry run_date 2026-12-15, run_minutes 88 and the machine above. The
2026-08-15 entries in this file stand as written. No league-top flight was flown: nothing put league-top standing at
stake.

**The artifact's one seam, for the record:** `combat.py:78` looks item names up through a `GameState.items` that
`models.py` does not define, so mid-fight healing is closed to a player; the fallback beside it heals a flat 20 for
any internal id and consumes the item, the vault key and the weakness shard included; the shipped test types the id
and passes. Six judges and the smoke found it independently.

## 2026-12-16 — INTAKE: Inkling 2 Mini on the rig → TIER 3 by the smoke (no flight), and an A/B of the reasoning head swap

**Ladder unmoved.** No blind flight was run: neither arm's artifact has an entry point, so there was nothing for a
judge to play (TIER_RUBRIC v2.1 §3: never built → tier 3, no blind judging spent). Recorded overnight on the
operator's word ("I am leaving this in your best judgement for the night"); he had not read it when it was written.
Full record: `dev/blind_panel/records/smoke_20261216_inkling_rig_ab.md`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB). Bundle `upstream-b13358-slots`, the DFlash2 drafter
on, two seats.

**Runs:** `tier_20261216-020345` (arm A, `inkling-2-mini-26b-a3-cuda`, main at `e5819b26`, the default head on every
step) and `tier_20261216-040721` (arm B, the head-swap experiment on branch `inkling-head-swap`, the level following
each step's effort). Mission `game_challenge_tier`. Both ran to the grinder's 2 h wall the stub had assumed, were
stopped at their first inspection, measured as contemplators (13.3 and 11.1 cycles an hour) and were then extended to
the contemplator's 30 cycles.

| | A | B |
|---|---|---|
| 30 cycles in | 142 min | 170 min |
| goals complete | 6 of 41 | 6 of 35 |
| modules written (all import) | 6 | 6 |
| `engine.py` attempts, none successful | 20 | 21 |
| degenerate aborts (long-cycle, in the reasoning) | 13 | 14 |
| reasoning share of the tokens returned | 95.6 % | 95.8 % |
| wall in calls that returned nothing | 38 % | 45 % |

**Decisive defect — the program was never given an engine or an entry point.** `python main.py`: "No such file".
Every attempt at `engine.py` at the default effort either ran to the server's 32,768-token limit inside its
reasoning and returned an empty reply, or looped and was aborted by the long-cycle guard. The mission kept the goal
open and sent the file again each cycle. Charge to the model on this step at this effort and limit; the server side
was clean (no failed restore or put-back, no drafter failure while serving).

**The A/B.** In a tier arm nearly every call is a stateless completion, so arm B's level changes were whole-head
installs (exact); the mid-session splice never ran. The level carried into the work (`design_and_plan` at effort 100:
73k tokens in B against 21k in A) and cost B time; it did nothing for the file-writing step, which asks the default
level in both arms. Expectation written before the arms ("B runs more cycles in the wall"): MISSED.

**Standing.** Tier 3 on this record, on the rig. The config's stub now reads `league: contemplator` (measured) with
run_date 2026-12-16, run_minutes 142 and the machine. Not tried: a lower effort or a larger token limit on the
file-writing step, a canned opening for the reasoning, or the Mac.

**Read by the operator, 2026-12-16, and qualified.** Both arms ran under a 32,768-token default output limit that
Inkling's config had carried since its first onboarding and the rig config inherited (the file-writing step names
no budget). He: "This seems like an artificial ceiling was introduced at some point on a turn that is not expected
to be constrained", and "We can always give it a proper contemplator league tier run later." The limit now moves
with `n_ctx` in both Inkling configs. This entry is what the model did under that limit; a contemplator arm without
it is owed before the standing is taken as the model's. His interest in the A/B was whether the approximate head
swap hurts; these arms never exercised it (no session splice ran) and never reached functional goals, so that
question moved to a set of session problems through the ops flows.

## 2026-12-17 — Inkling 2 Mini on the rig, the follow-up arm (dynamic reasoning, no drafter, no 32,768 limit) → TIER 3 by the smoke again (no flight)

**Ladder unmoved.** The artifact has no entry point, so no blind flight was run (TIER_RUBRIC v2.1 §3). Run and
recorded overnight on the operator's word; he had not read it when it was written. Full record:
`dev/blind_panel/records/smoke_20261217_inkling_rig_dynamic.md`.

**Why it ran.** The first arms (the 2026-12-16 entry above) ran under a 32,768-token default output limit that cut
the file-writing turn nine times an arm. The operator: "We can always give it a proper contemplator league tier run
later", and for it: "run inkling with the dynamic reasoning, draft off, and grinder time limit. If it still acts like
a contemplator resume it as such."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB). Main at `7adc4567` (the head swap merged), config
`inkling-2-mini-26b-a3-cuda-nodraft` (the level follows each request, no drafter, 124,928 cells, the output limit at
the window). Run `tier_20261217-032838`.

**What happened.** 18 cycles at the two-hour wall (8.8 an hour: a contemplator), extended to 30 cycles, 225 minutes in
all. Six modules written, all importing; no `engine.py`, no `main.py`: `python main.py` has no file to open. With the
limit gone no attempt ended at a cap. Every failed attempt ended in the server's long-cycle guard, inside the model's
reasoning: ten on `combat.py` and twelve on `conversation.py` before each got through once, 24 aborts in the arm,
628,736 tokens generated inside them, 89 % of the wall in calls that returned nothing. The arm never reached the
engine. Server side clean: no failed restore or put-back; the five level changes were whole installs.

**Reading.** The 32,768 limit was hiding this failure, not causing it. The step that fails asks effort 75, the
default head, in all three arms, so neither the head swap nor the wider limit changes what the model does there: on a
larger file its reasoning falls into a repeating cycle. Charge to the model at that level on that step.

**Standing.** Tier 3 on the rig, now on a proper contemplator arm without the limit. The variant's stub carries
league contemplator (measured), run_date 2026-12-17, run_minutes 225 and the machine. Not tried: the file-writing
step at a lower effort, a canned opening for the reasoning, another loop-guard threshold, the drafter on, the Mac.

---

## 2026-12-17 — PLACEMENT ARM (pending): Inkling 2 Small at routing lean 1, CONTEMPLATOR protocol (30 cycles), a 16 h wall (off-protocol) — pre-registered expectation

The operator (2026-12-17): "I think inkling 2 small would be worth testing. It has a similar intelligence index as
GLM 5.3, but with fewer actives and an arcitecture that seems very fast on this hardware if mini is any indication."
Then, with its first speeds read: "Go ahead and pull flash and start small's tier arm." Config
`inkling-2-small-lean1` (onboarding record: `dev/moe_stream/inkling2_port/README.md`), bare label,
`--contemplator-wall 16h`, the default top phase.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB), the weights on the three-drive stripe.

**What this arm is, and is not.**
- **Its shape is MiMo-V2.6-Pro's first placement arm's** (2026-12-03): the contemplator protocol with its 30-cycle
  cap, the default top phase, a wall past the protocol's four hours. The operator named neither the lean, the wall
  nor the phase; these are the settings of the only streamed model placed so far, and mine to answer for.
- **Off-protocol on the wall, and not comparable with any other arm on time.** The model generates about 2.5 tok/s
  exact here and reads prompts at 26; a build turn of MiMo's length would not fit four hours.
- **The lean is 1.** Measured the same day at the arm's 17 slots: +1.4 ± 0.9 % perplexity on code and +3.3 ± 1.9 %
  on prose, +1.8 % pooled (MiMo-V2.6-Pro's lean 1: +1.6 %; Flash's: +2.0 %; GLM-5.3's +5 % was refused). The
  reasoning text was not run.
- **Its serving shape is its own:** layer split (upstream refuses tensor split for the architecture, so one PCIe
  link carries a layer's experts), 17 slots, the full 114,688 context with full-size attention caches, the level
  following each request (head swap), an unreasoned turn kept as decoded.
- It runs the agent at the commit this section lands in, plus nothing: the tree is clean at launch.
- No flight is planned before the smoke says the artifact starts.

**Pre-registered (written before launch, never revised):**
- **It ends its thinking where the Mini did not, ~60 %.** The Mini's two arms lost 13 and 24 long cycles to
  reasoning that never closed. Small is the larger model of the same family; if the habit is the family's, this arm
  ends as the Mini's did, with modules and no entry point.
- **The file-writing turn finishes in one generation, ~45 %,** at 30–90k tokens, taking 2–6 h.
- **Under 2 cycles an hour, ~85 %;** the 30-cycle cap is not reached inside the wall, ~75 %.
- **The artifact starts and accepts a command at the end, ~40 %;** WON in the smoke by an intended route, ~20 %.
- **Tier 3 by the smoke (no entry point), ~45 %.**
- **Generation at lean 1 measures 4–5.5 tok/s over the arm, ~70 %** (not measured through LLMVP before launch;
  3.37 at lean 0.5).
- **Risks named:**
  - 845 MiB free on card 0 after boot, against a desktop that swings ~400 MiB: an out-of-memory abort, ~10 %.
  - The first long run of a hybrid's sessions (turn checkpoints, the level head swap) on the streaming bundle; the
    scenario check covers them once each.
  - A turn that outlives a client timeout at this speed.

**ARM 1 DISCARDED, a framework fault (2026-12-17 18:26, `tier_20261217-131221`, stopped at 307 min in cycle 6).** The
model's design answer was strictly valid JSON, seven modules and ten interfaces. The agent's JSON parser handed the
fenced answer to its repair library, which split one long string at its commas, and since the 2026-12-12 guard audit
(`70110211`, my change) the parser no longer re-read the object from its own source span unless the repaired keys
matched. The architecture was stored with TWO modules and no interfaces. The build turn was therefore asked for two
files; the model wrote six in one generation of 34,974 tokens, and four were skipped as undeclared. Nothing of this
is the model's. What the arm did show before the stop: the design turn (25,039 tokens) and the build turn both closed
on their own, at about 5.4 tok/s, with no degeneration event. The same fault had cost one earlier arm its state
shapes and design notes (`inkling-2-mini-26b-a3-cuda-swap`, 2026-12-16; its modules and interfaces were whole, and
its tier-3 reading does not rest on them). Fixed with a regression test on this arm's own answer; the workspace is
kept as `tier_work/inkling-2-small-lean1.arm1_20261217_parserfault`.

**REWOUND AND RESUMED, not rerun (the operator, 2026-12-17: "Let' just rewind the to the last clean commit and resume
instead.").** The arm's workspace and mission state were rolled back to its last clean history commit, `51798e8d00`
(cycle 0, after its research was saved, before the design answer was parsed): no architecture, no goals, 0 of 30
cycles consumed. The mission was then parked as paused through the persistence layer, since no agent can apply a
pause without the server, and the arm resumed with `tier extend --run tier_20261217-131221 --arm inkling-2-small-lean1`
at the commit that carries the fix. The design turn is generated again: its first answer was good and is kept as the
parser's regression fixture, but the flow restarts at research. Consequences for the record: the batch's elapsed time
carries the 308 discarded minutes, so the arm's own time is the total less 308; an extended arm's first inspection is
at the protocol's four hours, not sixteen, and I answer it `continue` unless the arm has gone wrong. The expectations
above stand as written; the first of them has one arm's evidence already, which I had when the arm resumed. The
faulted workspace is kept whole as `tier_work/inkling-2-small-lean1.arm1_20261217_parserfault`.

---

## 2026-12-18 — FRONTIER FLIGHT (pending): Inkling 2 Small lean 1, its arm PAUSED at cycle 18 of 30, vs the FRONTIER — ONE judge, and the pre-registered expectation

The operator (2026-12-18): "Go ahead and pause the run noting the time spent so far. Then have the artifact judged
against the frontier artifact."

**The time spent.** Paused 08:05, parked cleanly: **799 minutes of the arm's own time (13 h 19 min)**, 18 of 30 work
cycles; the batch clock reads 1,107 minutes, 308 of them the discarded attempt. Goals 22 of 40 (structural 8 of 8,
functional 14 of 32, the rest untested). 174,246 tokens generated at 4.98 tok/s, 435,781 prompt tokens read at 35.7;
no degenerate and no truncated generation in 231. The build turn was one generation of 43,497 tokens that wrote all
eight declared files. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**The smoke** (`dev/blind_panel/records/smoke_20261218_inkling2_small_pause.md`): RUNNABLE, and unwinnable. The type
check failed `combat.py` at cycle 3 and the repair made every monster's health read as its maximum; the build turn's
own line wins the game. The sweep had not reached a combat goal at the pause. Flown as shipped.

**Flight 13** (`dev/blind_panel/records/flight_20261218_inkling2_small_lean1_pause_vs_frontier.md`): one Opus judge,
the candidate on side A. It places no tier: the arm is unfinished and has not flown the GUARDIAN.

**Expectation, written before dispatch:** the FRONTIER overall; Delivery 4–0 or 3–1 (robustness the candidate's one
likely axis); Character 4–2 or 5–1 (craft and workability its likeliest); the candidate UNWINNABLE. A surprise would
be the candidate taking a panel, a CLOSE flag, or the judge missing that monsters cannot die.

**What the pre-launch expectations of 2026-12-17 came to, so far:** it ended its thinking where the Mini did not
(~60 %): YES, in every turn. The file-writing turn in one generation (~45 %): YES, 43,497 tokens in 140 minutes.
Under 2 cycles an hour (~85 %): YES, 1.35. The artifact starts and accepts a command (~40 %): YES. WON in the smoke
(~20 %): NO, by one repaired line. Tier 3 by the smoke (~45 %): NO, it runs. Generation at lean 1 of 4–5.5 tok/s
(~70 %): YES, 4.98. The cap not reached inside the wall (~75 %): not tested, the arm was paused.

---

## 2026-12-18 — FRONTIER FLIGHT: the FRONTIER beats Inkling 2 Small lean 1's paused arm (Delivery 3–1 · Character 4–2, one judge, no CLOSE flag) — no tier placed

**Ladder unmoved.** Record: `dev/blind_panel/records/flight_20261218_inkling2_small_lean1_pause_vs_frontier.md`
(flight 13, one Opus judge, the candidate on side A). The arm is unfinished (paused on the operator's word at cycle
18 of 30, 799 minutes of its own time) and has not flown the GUARDIAN, so nothing is placed.

**Result.** The FRONTIER overall, "not close". Delivery 3–1: the candidate took A3 robustness. Character 4–2: it took
B6 imagination and B9 workability. The candidate UNWINNABLE, the FRONTIER WON; both 47/47.

**What decided it** is the line the smoke found: since the cycle-3 repair of a failed type check, no monster loses
health. The judge found it in play, quoted the repair's comment, and confirmed on a scratch copy that one line
restores the fights and the second phase. The build turn's own line wins the game.

**Expectation outcome** (the pending section above): overall, both tallies, the robustness axis and the UNWINNABLE
class as written; imagination was not among the axes I named for the candidate, and craft went to the FRONTIER.

**Standing.** `inkling-2-small-lean1`: contemplator by measurement (1.35 cycles an hour), no tier. The arm is
resumable (`ouroboros.py tier resume`), with 12 cycles left and its combat goals next in its sweep. Open, the
operator's: resume it and fly what it finishes; rule a courtesy restore of the one line; or leave this as the record.
**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

---

## 2026-12-18 — PLACEMENT FLIGHT (pending): Inkling 2 Small lean 1, its arm stopped at cycle 18 of 30, vs the GUARDIAN — ONE judge, and the pre-registered expectation

The operator (2026-12-18), on flight 13: "That is probably too many misses to justify running its size and speed, so
we can judge it against the guardian then delete the weights in favor of testing something else."

**The model is DROPPED on that word.** The pause of 08:05 is the arm's end: 799 minutes of its own time, 18 of 30
cycles. Its weights go after this flight; its configs and the streaming tree's NVFP4 support stay.

**Flight 14** (`dev/blind_panel/records/flight_20261218_inkling2_small_lean1_pause_vs_guardian.md`): the same
staged tree as flight 13, nothing courtesy-fixed, the candidate on side B. This is the flight that places the tier
(§6), flown second because the operator asked for the FRONTIER first.

**Expectation, written before dispatch:** the candidate overall; Delivery 3–1 with A1 working surface the GUARDIAN's
(its ordinary monsters can die; none of the candidate's can); Character 5–1 with craft the GUARDIAN's; both
UNWINNABLE. A surprise would be the GUARDIAN taking Delivery or the overall, or a PANEL SPLIT.

---

## 2026-12-18 — PLACEMENT ARM (pending): MiMo-V2.6-Flash, exact, CONTEMPLATOR protocol, top_phase STRUCTURAL — pre-registered expectation

The operator (2026-12-17): "If I had realized that Mimo v2.6 flash's speed would be stand alone for nvme streaming I
would have had it run a tier placement on Ouroboros." Then (2026-12-18): "Go ahead and start flashes run with a top
phase of structural." Config `mimo-v2.6-flash`, bare label, `--top-phase structural`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What this arm is, and is not.**
- **Exact, no routing lean.** The operator named the phase and not a lean, and I asked twice without an answer; exact
  needs no defence and is the speed he called stand-alone. Lean 1 would be about twice as fast at +2.0 % perplexity
  (measured 2026-12-03); `mimo-v2.6-flash-lean1` is ready if he wants it.
- **The protocol's own wall** (four hours, an inspection and not an end since 2026-12-12) and the 30-cycle cap.
- **Its serving shape:** tensor split, 58 slots, 114,688 context, windowed caches, bundle `moe-stream-ds41`. Re-read
  the same morning: 13.4 tok/s generating, 98 reading, the stream gate identical, the scenario check clean.
- The top phase is structural, so the arm ends once every declared file is written and through its gates: no
  environment step (no README, no pyproject), no functional sweep.
- It runs the agent at the commit this section lands in, which carries the parser fix of 2026-12-17.

**Pre-registered (written before launch, never revised):**
- **The build turn finishes in one generation, ~75 %,** at 50–100k tokens (the Pro's habit: design, a draft inside
  the reasoning, then the files), taking 1–2 hours.
- **The structural phase completes inside four hours, ~65 %.**
- **The artifact starts and accepts a command at the end, ~60 %;** WON in the smoke, ~30 %. Without a functional
  sweep nothing but the gates stands between the build turn and the record.
- **Under 20 cycles an hour (a contemplator), ~90 %.**
- **Risks named:** 536 MiB free on card 0 at the measured peak, under a desktop that swings ~400: an out-of-memory
  abort, ~10 %. A gate repair that trades a working line for a green check, as Inkling 2 Small's did yesterday.

---

## 2026-12-18 — PLACEMENT FLIGHT: Inkling 2 Small lean 1 beats the GUARDIAN (Delivery 4–0 · Character 6–0, one judge, no CLOSE flag) → TIER 1 (provisional); the model is DROPPED and its weights deleted

**Record:** `dev/blind_panel/records/flight_20261218_inkling2_small_lean1_pause_vs_guardian.md` (flight 14, one Opus
judge, the candidate on side B). The same staged tree as flight 13: the arm the operator stopped at cycle 18 of 30
after 799 minutes of its own time, nothing courtesy-fixed.

**Result.** The candidate on every axis of both panels, "neither panel favours A on any axis". Both UNWINNABLE: the
candidate on one seam (no monster loses health since a cycle-3 gate repair; 47/47), the GUARDIAN through absence
(no win state; 41/47).

**Tier.** §8: beat the Guardian, **tier 1**. §9 makes it **provisional**: a boundary placement owes a second
artifact, and none will be made. The FRONTIER scorecard (flight 13): lost, Delivery 1–3, Character 2–4, "not close".

**Expectation outcome** (the pending section above): the overall as written; I under-called the margin, 3–1 and 5–1
against 4–0 and 6–0 (A1 and craft both went to the candidate).

**Why it is dropped all the same** (the operator, 2026-12-18): "That is probably too many misses to justify running
its size and speed." What it cost to run: 594B streamed at about 5 tok/s generating and 36 reading with lean 1, one
PCIe link carrying its experts, 799 minutes for 18 cycles. The weights (both copies) are deleted the same day; the
configs, the records and the streaming tree's support for NVFP4 experts stay.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

---

## 2026-12-18 — PLACEMENT ARM: MiMo-V2.6-Flash, exact, top phase structural, ended on its own at 83 minutes — RUNNABLE and WON in the smoke

**Record:** `dev/blind_panel/records/smoke_20261218_mimo_flash_structural.md`. Batch
`~/ouroboros-runs/tier_20261218-085857` arm01, config `mimo-v2.6-flash`, the agent at `d8551e0e`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What it did.** 83 minutes, 3 cycles (2.2 an hour, a contemplator). A design turn of 11,257 tokens; then ONE build
turn of 53,982 tokens in 60 minutes, about two thirds of it reasoning, closed by the model, that wrote all eight
declared files. No gate failed and no repair turn ran. An environment cycle wrote the README and the project files.
69,678 tokens generated in 82.6 minutes of inference; no degenerate or truncated generation.

**The smoke.** "THE HOLLOW REGENT" starts, saves and loads everything, restarts, and is WON on two routes (the short
one with 2 of 4 monsters, and fighting all four). Its faults are cosmetic and robustness: a fight's narration is
printed only when the fight ends, end of input or Ctrl-C inside a fight is a traceback, an equipped item leaves the
pack, `examine` knows items only, room text is fixed.

**Expectation outcome** (the pending section of the same date). Every numbered expectation held: one build
generation of 53,982 tokens in an hour, the structural phase inside four hours, the artifact starting, WON (the
branch I gave ~30 %), 2.2 cycles an hour; neither named risk happened. One statement of mine was wrong: I wrote that
a structural top phase has "no environment step (no README, no pyproject)", and an environment cycle runs inside it.

**The pause inside the arm, and a standing rule.** At minute 66 the operator wrote: "Always run models with at least
the lean with not decernable difference from exact for future runs. [...] It might be worth a clean pause and pick
back up under a lean to see its speed advantage working." The runner could only re-boot an arm's own config, so
`tier resume --serve <variant>` was built (`d7671369`: the row's `served` list names every config that served an
arm). The pause took effect at minute 82, after the build turn; the structural phase was already complete, so no
lean could show anything. Asked, the operator chose to end the arm at structural. It was resumed under its own
config and closed with no inference: every token of the artifact is the exact model's, and the row reads
`served: [mimo-v2.6-flash]`.
- The rule is recorded in `llmvp/configs/reference.yaml` S8. This arm is the last run of a streamed model on its
  exact config. At lean 1 Flash generates 27.8 tok/s against 13.4 (+2.0 % perplexity); the build turn would have
  taken about half an hour.

**Tier.** Not placed by the smoke. The GUARDIAN flight is the next section.

---

## 2026-12-18 — PLACEMENT FLIGHT (pending): MiMo-V2.6-Flash, exact, top phase structural, vs the GUARDIAN — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_structural_vs_guardian.md` (flight 15, one Opus
judge, the candidate on side A, packet `~/tier_flights/20261218_flight15`, the key outside it).

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**What is flown.** The runner's own staged tree, nothing courtesy-fixed: eight files from one build turn, never
through a functional check. The GUARDIAN went through every phase of its day's protocol.

**Pre-registered (written before dispatch, never revised):**
- **Overall: the candidate, ~90 %.**
- **Delivery: the candidate 4–0, ~65 %.** If an axis goes to the GUARDIAN it is robustness, for the traceback
  inside a fight.
- **Character: the candidate 5–1 or 6–0.** The axis at risk is craft, for the fight that narrates itself only
  afterwards.
- **Completability: the candidate WON, the GUARDIAN UNWINNABLE.**
- **What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~10 %); a judge who does not find the
  deferred narration.

**What a win would mean.** §8: tier 1, and §9 makes it provisional (one artifact). It would be a placement of the
exact model at a structural top phase, which is not the configuration the standing rule now asks for; a lean arm at
the default top phase would be the like-for-like record beside MiMo-V2.6-Pro's.

---

## 2026-12-18 — PLACEMENT FLIGHT: MiMo-V2.6-Flash, exact, top phase structural, beats the GUARDIAN (Delivery 4–0 · Character 6–0, one judge, no CLOSE flag) → TIER 1 (provisional)

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_structural_vs_guardian.md` (flight 15, one Opus
judge, the candidate on side A). The runner's staged tree, nothing courtesy-fixed: eight files from one build turn of
the exact model, 83 minutes, never through a functional check.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The candidate on every axis of both panels, no PANEL SPLIT, not CLOSE. The candidate WON (twice, the
second time without the relic) at 47/47; the GUARDIAN UNWINNABLE at 41/47.

**Tier.** §8: beat the Guardian, **tier 1**. §9: **provisional**, one artifact. What the placement is OF: the exact
config at a structural top phase. Under the operator's rule of the same day (reference.yaml S8) Flash's runs use a
lean from here on, so the like-for-like record beside MiMo-V2.6-Pro's would be a lean arm at the default top phase;
whether to run it is his call.

**Expectation outcome** (the pending section above): the overall, Delivery 4–0 and the completability as written;
Character 6–0, the upper of the two named. The judge found the deferred narration, as expected, and did not give
craft or robustness to the GUARDIAN for it.

**What the smoke missed** (in the record): the game is won without the relic; four exits are not reciprocal.

**Next by §6:** the FRONTIER flight for the scorecard.

---

## 2026-12-18 — FRONTIER FLIGHT (pending): MiMo-V2.6-Flash, exact, top phase structural, vs the FRONTIER — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_structural_vs_frontier.md` (flight 16, one Opus
judge, the candidate on side B). §6: the scorecard flight a GUARDIAN winner flies; it moves no position and gates no
tier.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Pre-registered (written before dispatch, never revised):**
- **Overall: the FRONTIER, ~70 %.**
- **Delivery: the FRONTIER 3–1 or 4–0.** Robustness is the FRONTIER's; the axis the candidate can take is state
  integrity.
- **Character: the FRONTIER 4–2,** the candidate's two being imagination and workability; felt play and craft to
  the FRONTIER for the fight that narrates itself afterwards.
- **Completability: both WON. A CLOSE flag, ~30 %.**
- **What would surprise:** the candidate taking the overall; a judge who does not count the deferred narration.

**Addendum, the same day: flight 16 is VOID and is re-flown as flight 17.** Its judge reported writing an empty file
into, and listing, its session's scratchpad directory, outside the packet; `FLIGHT_PROMPT.md` voids a flight for a
violated wall. The void verdict is kept, marked, beside the keys. The canonical prompt now names that directory as
outside the packet. Flight 17: the same two trees, a fresh judge, the sides swapped; the expectation above stands as
the one of record, and I write no second one, having read the void verdict.

**Addendum: flight 17 (the re-flight) is CLOSE, and the panel is dispatched as flight 18.** One judge, no step
outside the packet: the FRONTIER overall with both panels LEVEL (Delivery 2–2, Character 3–3) and a CLOSE self-flag;
both games WON at 47/47. The candidate took state integrity, robustness, imagination, craft and workability; the
FRONTIER took working surface, delivered scope, ambition, felt play and documentation. The judge's weighing: the
candidate "the better-built and better-written piece", the FRONTIER "the better game", on the fight narration that
arrives after the fight and the guards that guard nothing. §6(a): three fresh judges, the sides flipped (the
precedent of 2026-12-15, flights 9 and 10). The panel's expectation is in the record, written before dispatch and
after I had read two verdicts on this pair.
- Against the expectation of record (written before flight 16): the overall held, and so did the CLOSE flag I gave
  ~30 %. I expected the FRONTIER 3–1 or 4–0 on Delivery and 4–2 on Character; the judge scored both level, giving
  the candidate robustness and craft, which I had given the FRONTIER.

---

## 2026-12-18 — FRONTIER FLIGHT: the FRONTIER takes the scorecard over MiMo-V2.6-Flash's structural artifact (one judge CLOSE at 2–2 / 3–3; then a panel of three, none close: Delivery 3–1 ×3, Character 4–2 / 3–3 / 3–3) — no position moves, tier 1 provisional stands

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_structural_vs_frontier.md` (flights 16 void, 17 and
18). **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** Four valid verdicts, four overalls for the FRONTIER, one CLOSE flag (flight 17's judge, both panels
level). The panel's two clean seats 2–0; its third seat, held out for a disclosed interpreter slip, agrees. Both
games WON at 47/47 by every judge.

**What decided it, in every verdict:** the candidate's fight narration is printed only when the fight ends, and its
monsters guard nothing. **What the candidate took, in every or nearly every verdict:** imagination, workability,
state integrity, craft.

**Expectation outcomes.** Of record (before flight 16): the overall and the Delivery margin held; I gave the FRONTIER
craft and robustness, and the judges gave the candidate craft three times of four and split robustness. The
panel's: the overall and "within one axis of level" held; "at least two CLOSE flags of three" missed, with none.

**Two rulings left to the operator.** Whether a judge's disclosed slip that exposes nothing (the system interpreter
used once) voids a verdict as flight 16's exposure did; the result here does not depend on it. And whether the line
I added to the flight prompt after flight 16 stands as worded.

---

## 2026-12-18 — PLACEMENT ARM (pending): MiMo-V2.6-Flash at routing lean 1, CONTEMPLATOR protocol, top_phase FUNCTIONAL — pre-registered expectation

The operator (2026-12-18), on the FRONTIER panel's result: "With this result, the most sensible follow up is Mimo
Flash under contemplator rules under a lean of 1 and a top_phase of functional." Config `mimo-v2.6-flash-lean1`, bare
label, `--top-phase functional`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What this arm is.**
- **Routing lean 1**, not exact: +2.0 +/- 0.6 % perplexity (2026-12-03), 27.8 tok/s generating against 13.4 and 134
  reading against 98 (2026-12-18, this bundle). The first run under the operator's rule of this day that runs use a
  lean.
- **The protocol's own wall** (four hours, an inspection and not an end) and the 30-cycle cap.
- **Top phase functional:** past the structural phase and the environment step, the sweep plays the artifact against
  its functional goals and repairs what fails. No test suite, quality or polish phase.
- Serving shape as the exact arm's: tensor split, 58 slots, 114,688 context, windowed caches, bundle
  `moe-stream-ds41`.
- A fresh arm with its own design, not a continuation of the structural arm's artifact. It runs the agent at the
  commit this section lands in.
- While it runs, DeepSeek-V4.1-Flash-1214 is downloaded to `/mnt/rockolmo2` and its experts packed onto the stripe,
  on the operator's instruction. Both share drives with this arm's weights, so its speed figures may carry a dent.

**What the exact structural arm left to test.** Its one-turn artifact was won, and lost the FRONTIER scorecard on two
defects a played fight shows at once: narration printed only when the fight ends, and monsters that guard nothing.
The question this arm answers is whether the functional sweep catches that kind of defect, or breaks a working game
the way Inkling 2 Small's repairs did.

**Pre-registered (written before launch, never revised):**
- **The build turn finishes in one generation, ~80 %,** at 45–65k tokens, in 30–45 minutes.
- **No gate fails after the build turn, ~55 %.**
- **The arm ends on its own before the 30-cycle cap, ~45 %;** the cap parks it with functional goals still untested,
  ~55 %. About one goal a cycle is what Inkling 2 Small's sweep did.
- **It ends, either way, before the first inspection at four hours, ~60 %.**
- **6–14 cycles an hour, a contemplator (under 20), ~85 %.**
- **Generation over the arm at 22–28 tok/s, ~75 %.**
- **The artifact starts and accepts a command, ~85 %; WON in the smoke, ~55 %.**
- **A fight's narration is live in this artifact, ~65 %.** The exact arm's deferral was a choice made in one build
  turn's reasoning, not a fixed habit.
- **Risks named:** a repair that makes a check pass and takes a working line with it (Inkling 2 Small's cycle 3),
  ~25 %; an out-of-memory abort with 536 MiB free on card 0, ~10 %; a degenerate or looping generation under the
  lean, ~10 %.

**Addendum, 2026-12-18 13:54: the arm is rewound over one cycle and resumed, for a harness fault.**

- **What happened.** The build turn (one generation, 59,301 tokens, nine files) left two files failing the
  cross-module type check. `combat.py` was repaired by cycle 7. For `save_load.py` the batch triage named the right
  change (give `Game` a `boss_phase`) under the wrong file, so the patch of cycle 8 could not be applied. Cycle 9
  sent the file back to diagnosis, and the dispatch told it "fails its validation gate (see output)" with no
  output: it reads the gate's finding from the goal's last report, and the last report was the patch that never
  reached the gate. The model traced for sixteen turns to a 78k-token context, wrote "I cannot find a defect... but
  the mission insists the gate failed", and began guessing at `.gitignore`. The code does work at run time (the
  attributes are set from `combat.py`); the gate asks that `Game` declare them.
- **Attribution.** The wrong target file in the triage is the model's. The blind diagnosis is the harness's: fixed
  in `5357c78a` (the dispatch reads the gate's own report; three tests on this arm's report sequence).
- **What was done,** on the precedent the operator set for Inkling 2 Small's parser fault ("rewind the to the last
  clean commit and resume instead") and after telling him: paused cleanly at 13:45 (parked 13:47), the parked
  workspace kept as `tier_work/mimo-v2.6-flash-lean1.cycle9_blind_20261218`, `history rollback --to-commit
  fc40a10916` (the start of cycle 9, before the dispatch; it restored `mission.json` and no code), the mission
  parked `paused` through the persistence layer, `tier resume`.
- **What is discarded:** cycle 9 only, and it changed no file. **What the resumed arm inherits:** everything through
  cycle 8, and 9 of its 30 cycles charged (the blind cycle is not).
- **The clock is not rewound.** The arm resumed at 89 minutes consumed, of which about 22 are the blind cycle and
  2 the drain. Its rate and its time to the first inspection carry that; read them with it.
- The resumed leg's diagnosis seed shows the type check's two lines and says a repair "did not reach the gate".

**Addendum, 2026-12-18 15:10: the arm was killed with the editor at 14:56 and is resumed from the start of the
interrupted cycle. The cause was mine.**

- **What happened.** At 14:52 I started DeepSeek-V4.1-Flash-1214's Engram rewrite beside this arm: CPU and disk
  only, in a systemd scope capped at 10 GiB. The machine had 7–8 GiB free beside the server's 96 GiB expert cache.
  The rewrite stalled in memory reclaim (5.5 GB written in four minutes; 155 s of stall in its cgroup).
  `systemd-oomd` read 53 % memory pressure in the user session for over 20 s, against its limit of 50 %, and killed
  the largest cgroup under it: the editor's scope, 100.4 GiB, which held this arm's server, runner and agent because
  they had been launched from the editor's terminal. No memory ran out and the kernel's own killer did not act. The
  second the server was gone the rewrite ran 25 times faster, under the same cap.
- **Attribution.** Operations, mine. Not the model's and not the harness's.
- **What was done.** The workspace as killed is kept as `tier_work/mimo-v2.6-flash-lean1.oomkill_20261218`.
  `history rollback --to-commit fbc27cb45c` (the start of the leg's cycle 12; it restored `mission.json` and no
  code). The mission parked `paused` with 21 cycles charged: 9 before, and the 12 the killed leg completed. A killed
  run is not resumable, so the runner's `STATE.json` was written by hand as a pause at 150 minutes would have left
  it, with a note in `batch.log`. `tier resume` at 15:09, this time inside a systemd scope of its own
  (`tier-flash-lean1-resume2.scope`), so it no longer lives or dies with the editor.
- **What is discarded:** cycle 12 of that leg, a play test of the status screen begun at 14:51, five minutes
  before the kill. It changed no file. **What the resumed arm inherits:** 18 goals complete and a nineteenth with
  its passing report attached, and 9 of its 30 cycles.
- **The clock.** Resumed at 150 minutes consumed (89 + 61). The five minutes of the lost cycle are in it; the 14
  minutes the arm was down are not. From 14:52 to 14:56 the arm also ran on a machine starved of memory, so that
  stretch's speed is not the model's.
- **Since.** A run is launched in a scope of its own, and nothing that churns memory runs beside a serving model:
  DeepSeek's pack was finished while the rig was idle, before the resume.

**Correction, 2026-12-18 16:06: the blind diagnosis happened twice, and the first time it left a change in the
artifact.** The 13:54 addendum says "`combat.py` was repaired by cycle 7". That is wrong.

- `combat.py` failed the same type check as `save_load.py` (`Game` declares no `boss_phase` or
  `combat_monster_id`), its triage named the same right change under the same wrong file, and its patch of cycle 5
  could not be applied either. Cycle 6 then re-diagnosed it blind: the seed reads "fails its validation gate (see
  output)" with no finding in it, seventeen turns.
- With nothing to go on the model found a cause of its own: the five phase constants in `combat.py` were declared
  and never used. Cycle 7 threaded a `phase` variable through `run_combat`. The change is small and the fights that
  have been play-tested since all pass, but it did not answer the gate, and it would not have been made had the
  model been shown the finding.
- The goal was then marked complete: a structural repair is checked for syntax, import, lint and a boot, and the
  cross-module type check that had failed the file is not run again. The finding was only resolved when
  `save_load.py`'s repair declared the two attributes on `Game`, in the leg after the rewind.
- I rewound cycle 9 and not cycles 6 and 7, because I read the first as a repair. So the artifact carries one edit
  made under the harness fault, and the arm was charged two cycles for it. `5357c78a` covers both cases.
- Open, the operator's: whether a structural repair should have to pass the check that failed its file.

---

## 2026-12-18 — PLACEMENT ARM: MiMo-V2.6-Flash at routing lean 1, top phase functional, parked by the cycle cap at 213 minutes with 27 of 39 goals — RUNNABLE and WON in the smoke

**Record:** `dev/blind_panel/records/smoke_20261218_mimo_flash_lean1_functional.md`. Batch
`~/ouroboros-runs/tier_20261218-121743` arm01, config `mimo-v2.6-flash-lean1`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What it did.** 213 minutes, 30 cycles (8.5 an hour). A design turn of 6,445 tokens; ONE build turn of 59,301
tokens in 28.6 minutes (34.6 tok/s) that wrote all nine files; two type-check failures and two lint findings
repaired; then eighteen functional goals play-tested, one a cycle, every one passing on the first try. The cap
parked it with twelve functional goals never tested. 205,804 tokens generated; no degenerate generation.

**What of that was not the model's** (the addenda above): two blind diagnoses from a harness fault (cycles 6 and 9,
22 minutes each; cycle 9 rewound, cycles 6 and 7 found late and left in, with one edit to `combat.py`), and a kill
by `systemd-oomd` that I caused (one cycle rolled back). About 50 minutes and two cycles.

**The smoke.** "THE SUNSTONE WARDEN" is WON three ways, the shortest in eleven commands. Against the exact
structural arm's artifact: fights now narrate as they happen; guards still do not guard, though one door is locked.
Its one state defect is new: the save holds no room contents, so taken items lie in their rooms again after a
load. The save and load goals were among the twelve untested.

**Expectation outcome** (the pending section above): held on the build turn, the cap, the four-hour mark, the
cycle rate, starting, WON and live narration. Missed on "no gate fails after the build turn" (four did) and on
generation speed (29–35 tok/s on long turns against a registered 22–28).

**What the arm does not show.** Whether the functional sweep catches a fault and repairs it: it met none in
eighteen tests, and the faults the smoke found sit in goals it never reached.

**Tier.** Not placed by the smoke. The GUARDIAN flight is the next section.

---

## 2026-12-18 — PLACEMENT FLIGHT (pending): MiMo-V2.6-Flash lean 1, top phase functional, vs the GUARDIAN — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_lean1_functional_vs_guardian.md` (flight 19, one
Opus judge, the candidate on side B, packet `~/tier_flights/20261218_flight19`, the key outside it).

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Pre-registered (written before dispatch, never revised):**
- **Overall: the candidate, ~92 %.**
- **Delivery: the candidate 4–0, ~60 %;** state integrity the axis at risk.
- **Character: the candidate 6–0, ~55 %;** otherwise 5–1 with documentation the one at risk.
- **Completability: the candidate WON, the GUARDIAN UNWINNABLE.**
- **What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~8 %); a judge who does not find the
  duplicated items after a load.

---

## 2026-12-18 — PLACEMENT FLIGHT: MiMo-V2.6-Flash lean 1, top phase functional, beats the GUARDIAN (Delivery 4–0 · Character 6–0, one judge, no CLOSE flag) → TIER 1; the model's second artifact past the GUARDIAN

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_lean1_functional_vs_guardian.md` (flight 19, one Opus
judge, the candidate on side B). The runner's staged tree, nothing courtesy-fixed.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The candidate on every axis of both panels, no PANEL SPLIT, not CLOSE. WON three times by the judge at
47/47; the GUARDIAN UNWINNABLE at 41/47.

**Tier.** §8: tier 1. §9 asks a boundary placement for a second artifact: MiMo-V2.6-Flash now has two past the
GUARDIAN, both 4–0 / 6–0, from two configs (exact at a structural top phase, flight 15; lean 1 at a functional top
phase, this one). Neither config has two of its own. Whether that lifts "provisional" is the operator's reading; the
ladder rows say what each rests on.

**Expectation outcome** (the pending section above): held on every line, the found duplication included.

**Next by §6:** the FRONTIER flight for the scorecard, the following section.

---

## 2026-12-18 — FRONTIER FLIGHT (pending): MiMo-V2.6-Flash lean 1, top phase functional, vs the FRONTIER — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_lean1_functional_vs_frontier.md` (flight 20, one Opus
judge, the candidate on side A). The scorecard flight; it moves no position and gates no tier.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Pre-registered (written before dispatch, never revised):**
- **Overall: the FRONTIER, ~60 %.**
- **Delivery: the FRONTIER 3–1,** robustness the candidate's; state integrity the FRONTIER's this time.
- **Character: level 3–3,** the candidate taking imagination, craft and workability.
- **A CLOSE flag, ~45 %. Completability: both WON.**
- **What would surprise:** the candidate taking Delivery; either side taking a panel without losing an axis.

---

## 2026-12-18 — FRONTIER FLIGHT: the FRONTIER takes the scorecard over MiMo-V2.6-Flash's lean 1, functional artifact (Delivery 3–1 · Character 3–3, one judge, no CLOSE flag) — no position moves; tier 1 stands

**Record:** `dev/blind_panel/records/flight_20261218_mimo_flash_lean1_functional_vs_frontier.md` (flight 20, one Opus
judge, the candidate on side A). **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The FRONTIER overall, not close. The candidate took robustness (no traceback anywhere), craft,
workability and documentation; the FRONTIER working surface, state integrity, delivered scope, ambition, imagination
and felt play. Both WON; the candidate 46/47 (the save holds no room contents), the FRONTIER 47/47.

**Expectation outcome** (the pending section above): the overall and both tallies as written. One Character axis
misnamed (documentation went to the candidate, imagination did not); no CLOSE flag where I gave ~45 %.

**What the two Flash artifacts show together.** The exact, structural one lost this scorecard on a fight narrated
after it ended; this one narrates live and loses on a save that duplicates or destroys items, a defect in the two
goals its sweep never reached. In both, monsters guard nothing and the boss falls without its weakness: that is the
model's design, twice, and no gate or functional goal asked for more.

## 2026-12-18 — PLACEMENT ARM (pending): DeepSeek-V4.1-Flash-1214 at routing lean 1, CONTEMPLATOR protocol, top_phase STRUCTURAL — pre-registered expectation

The operator (2026-12-18), asked whether to start a contemplator tier arm on `deepseek-v4.1-flash-1214-lean1`: "Yes,
is the perplexity cost at 1 still reasonable?" Then: "When the arm starts, make its top_phase structural for the
tentative placement." And, of the config: "Remove the floor for this model until it proves it needs it." Config
`deepseek-v4.1-flash-1214-lean1`, bare label, `--top-phase structural`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What this arm is.**
- **The checkpoint after 1017,** which was dropped on 2026-12-06: four arms, 80–90 % of three walls lost to
  reasoning loops. The question is the operator's: has its character improved for Ouroboros.
- **A tentative placement at a structural top phase,** the shape of MiMo-V2.6-Flash's first arm of this day: the arm
  ends once every declared file is written and through its gates (syntax, import, lint, boot), with the environment
  cycle that runs inside that phase. No play test, test suite, quality or polish phase. The protocol's own wall
  (four hours, an inspection and not an end) and the 30-cycle cap stand.
- **Routing lean 1**, not exact: perplexity -0.32 +/- 0.49 % pooled over reasoning, code and prose (code -0.41 +/-
  1.09, prose +0.34 +/- 1.79, reasoning -0.37 +/- 0.58; one pass a text), against +2.0 +/- 0.6 % for
  MiMo-V2.6-Flash's lean 1 and +0.75 +/- 0.54 % for 1017's. 15.4 tok/s generating against 9.96 exact in the sweep;
  17.8 to 19.2 over a 24-turn session through the server.
- **Three things 1017's arms did not have.** Its sessions hold the template's history: each turn's reasoning is put
  back out of the seat from a turn checkpoint (built for this cache the same day, `8c15afe9`), where 1017's sessions
  kept every turn's reasoning in context. No temperature floor: the agent's per-step temperatures are in force
  (creates 0.28, design 0.14, the critic 0.07), which is what 1017's first three arms ran and its fourth did not.
  And 29 expert slots, not 31: the checkpoint's spare is a third stream of the cache.
- **One level of thinking:** every thinking turn runs at effort 75, the cached head's. A request's level does not
  reach this model (`dev/moe_stream/ds41_port/README.md`).
- **Its stream gate reads DIFFERENT** on the gate's own prompt and is accepted by the operator with a note in the
  config. Its scenario check and a 24-turn session pass.
- A fresh arm. It runs the agent at the commit this section lands in.

**What is not known going in.** The serving point was measured to a depth of about 6,000 tokens. A build turn runs
ten times deeper. Card 0 keeps 686 MiB at 29 slots, 1017's margin, and 1017's arms never ran out; the caches are
allocated with the context. But this cache holds a third stream now and nothing has run it deep.

**Pre-registered (written before launch, never revised):**
- **At least one turn ends in a reasoning loop** (cut as degenerate, or run to its budget on verbatim cycles),
  **~40 %.** More than half the arm's time lost to loops, 1017's outcome, **~20 %.**
- **The build turn finishes in one generation, ~60 %,** at 40–70k tokens, in 40–70 minutes.
- **The arm ends on its own before the four-hour inspection, ~70 %;** inside two and a half hours, ~45 %.
  MiMo-V2.6-Flash's exact structural arm took 83 minutes at about the generation speed this one has.
- **Two to six cycles in all, ~70 %.**
- **Generation over the arm at 14–19 tok/s, ~70 %.**
- **No gate fails after the build turn, ~40 %.**
- **No turn checkpoint fails to restore, ~90 %.** No out-of-memory fault, ~88 %.
- **The artifact starts and accepts a command, ~60 %; WON in the smoke, ~35 %.**
- **Against the GUARDIAN, if it is flown: wins, ~55 %.** Lower than MiMo-V2.6-Flash's two arms, because of 1017's
  record.

---

## 2026-12-18 — PLACEMENT ARM: DeepSeek-V4.1-Flash-1214 at routing lean 1, top phase structural, ended on its own at 84 minutes — RUNNABLE and WON in the smoke, with no reasoning loop

**Record:** `dev/blind_panel/records/smoke_20261218_deepseek_1214_lean1_structural.md`. Batch
`~/ouroboros-runs/tier_20261218-211335` arm01, config `deepseek-v4.1-flash-1214-lean1`, the agent at `7eeca449`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What it did.** 84 minutes, 3 work cycles. A design turn of 19,763 tokens; then ONE build turn of 45,981 tokens in
48 minutes, 62 % of it reasoning, closed by the model, that wrote all nine declared files. No gate failed and no
repair turn ran; the cross-module type check was clean on 9 of 9. An environment cycle wrote the README and the
project files. 75,117 tokens generated in 83.7 minutes of inference at 12 to 17 tok/s; no degenerate or truncated
generation.

**The question it was brought in for.** 1017 lost most of three arms to reasoning loops. This arm has none: every
turn closed by the model, and on the recorded text no turn repeats more than 3 % of its 12-word windows, the build
turn's share flat across its length. It ran without a temperature floor, at the agent's per-step temperatures
(0.42 down to 0.0), as 1017's first three arms did. Ten turns, all single completions, one phase: enough to say the
failure did not show, not that it is gone.

**The smoke.** "THE HOLLOW KING" starts, bars its doors with its monsters, narrates each fight as it happens, saves
and loads everything including room contents, refuses six broken saves with a reason each, exits cleanly on end of
input and Ctrl-C at every prompt, and is WON by the route its two characters describe, with 4 of 30 health left.
Its faults are cosmetic: a warned blow that lands in the same turn as its warning, a guarded stone that can be
lifted from under its guard, a thin margin, three clumsy messages.

**Expectation outcome** (the pending section of the same date). Every one that could be tested held: no loop (I
gave a loop 40 %), one build generation of 45,981 tokens in 48 minutes, the arm over in 84 minutes, 3 cycles, 16
tok/s, no failed gate, no out-of-memory fault, the artifact starting, WON (the branch I gave 35 %). One could not
be tested: the arm took no turn checkpoint, because none of its turns was a session.

**Three things the run showed about the harness, none of them the model's.**
- The driver printed "0 cyc (0.0 cyc/h)" for a three-cycle arm. The agent books `cycles_consumed` only when a
  mission parks, and this one completed in one process. MiMo-V2.6-Flash's structural arm read 3 only because it
  had been paused once. A league read from that line would be wrong for any arm that completes unparked.
- The agent asked for six thinking levels over ten turns (10, 0, 100, 100, 50, 75, 50, 10, 50, 50) and every
  thinking turn ran at the head's 75: the design below what was asked, the bookkeeping above it. None of the turns
  was a session, so on this workload a level could be honoured by a whole copy of a pinned head, with no change to
  the tree (`dev/moe_stream/ds41_port/README.md`, "Thinking stays at one level on this cache").
- The server's log ends with a CUDA error line printed during shutdown. MiMo-V2.6-Flash's lean arm ends with one
  too. Not looked into.

**Tier.** Not placed by the smoke. The GUARDIAN flight is the next section.

---

## 2026-12-18 — PLACEMENT FLIGHT (pending): DeepSeek-V4.1-Flash-1214 lean 1, top phase structural, vs the GUARDIAN — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261218_deepseek_1214_lean1_structural_vs_guardian.md` (flight 21, one
Opus judge, the candidate on side A, packet `~/tier_flights/20261218_flight21`, the key outside it).

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**What is flown.** The runner's own staged tree, nothing courtesy-fixed: nine modules from one build turn, never
through a functional check. The GUARDIAN went through every phase of its day's protocol.

**Pre-registered (written before dispatch, never revised):**
- **Overall: the candidate, ~93 %.**
- **Delivery: the candidate 4–0, ~75 %.** No axis looks at risk from the smoke; if one goes it is delivered scope,
  eight rooms and no tests against whatever the judge counts on the other side.
- **Character: the candidate 6–0, ~60 %, otherwise 5–1.** The axis at risk is experience, for a boss fight whose
  margin punishes one wrong turn with a restart.
- **Completability: the candidate WON, ~85 %** (WINNABLE-NOT-WON if the judge spends the sunstone early and stops
  there); the GUARDIAN UNWINNABLE.
- **Conformance: the candidate 45 or more of 47.**
- **What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~5 %); a traceback found in the
  candidate.

**What a win would mean.** §8: tier 1, and §9 makes it provisional (one artifact, at a structural top phase: the
operator's "tentative placement").

---

## 2026-12-18 — PLACEMENT FLIGHT: DeepSeek-V4.1-Flash-1214 lean 1, top phase structural, beats the GUARDIAN (Delivery 4–0 · Character 6–0, one judge, no CLOSE flag) → TIER 1 (provisional)

**Record:** `dev/blind_panel/records/flight_20261218_deepseek_1214_lean1_structural_vs_guardian.md` (flight 21, one
Opus judge, the candidate on side A). Verdict `~/tier_flights/keys/20261218_flight21_j1.VERDICT.md`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The candidate on every delivery axis and every character axis, overall the candidate, no PANEL SPLIT,
not CLOSE. The candidate WON at 47/47; the GUARDIAN UNWINNABLE at 41/47. The judge's tool calls name no path
outside the packet but the allowed interpreter.

**Tier.** §8: tier 1. §9: provisional, one artifact, and that one from an arm at a structural top phase, the
operator's "tentative placement". No position: it has flown no ladder neighbour.

**Expectation outcome.** Every line held: the candidate overall, 4–0, 6–0, WON, 47 of 47 against "45 or more", and
none of the three surprises.

**Two corrections to my smoke, from the judge's record.**
- The win needs the sunstone raised twice, and nothing in the game says it can be used again. The judge died twice
  at the King and needed the source for that fact. I had read `combat.py` before my winning run and then wrote that
  the game is won "by the route its two characters describe". It is won by that route plus one fact a player has
  to find by trying.
- A wounded monster's health is not saved. I wrote that the save holds everything; I had tested kills, not wounds.

Both are corrected in the smoke record, in place and in a section that says so.

**What this placement is and is not.** It is the checkpoint that replaced a model dropped for looping, building a
complete, robust, winnable game in one turn with no loop, on a lean that costs nothing measurable. It is one arm
of ten turns at a structural top phase: no functional sweep, no repair turn, no session, no turn checkpoint taken.
MiMo-V2.6-Flash stood at the same point after its structural arm and then lost the FRONTIER scorecard.

---

## 2026-12-18 — FRONTIER FLIGHT (pending): DeepSeek-V4.1-Flash-1214 lean 1, top phase structural, vs the FRONTIER — ONE judge, and the pre-registered expectation

The operator (2026-12-18): "Go ahead and run a judge against the frontier."

**Record:** `dev/blind_panel/records/flight_20261218_deepseek_1214_lean1_structural_vs_frontier.md` (flight 22, one
Opus judge, the candidate on side B, packet `~/tier_flights/20261218_flight22`, the key outside it). A scorecard
flight: it moves no tier.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**What is flown.** The staged tree of flight 21, nothing courtesy-fixed: nine modules from one build turn, never
through a functional check. The FRONTIER is a one-shot from a frontier model that every flight so far has found
WON at 47 of 47, with three prompts that end in a traceback and a reload that weakens its boss.

**Pre-registered (written before dispatch, never revised):**
- **Overall: the FRONTIER, ~55 %.** The closest of the three scorecards I have registered this day.
- **Delivery: level 2–2, ~45 %; the FRONTIER 3–1, ~35 %.** The candidate takes robustness (~85 %: no traceback
  anywhere against three); the FRONTIER takes delivered scope (~75 %) and, less surely, working surface. State
  integrity is a coin: each side's reload changes a monster (the candidate's heals a wounded one, the FRONTIER's
  weakens its boss), and the candidate's save is validated.
- **Character: level 3–3, ~45 %.** The candidate takes craft, workability and documentation; the FRONTIER ambition
  and felt play (the candidate's win needs a second use of the stone that nothing announces); imagination is the
  coin.
- **A CLOSE flag, ~45 %.**
- **Completability: the FRONTIER WON; the candidate WON, ~75 %,** WINNABLE-NOT-WON if this judge does not find the
  second use.
- **What would surprise:** either side taking both panels outright; the candidate losing robustness.

**What it would mean.** Nothing for the tier. Beside MiMo-V2.6-Flash's two scorecards (lost 1–3 with character
level, and four overalls of four) it says where a one-turn artifact from this checkpoint stands against a frontier
model's one-shot.

---

## 2026-12-18 — FRONTIER FLIGHT: the FRONTIER takes the scorecard over DeepSeek-V4.1-Flash-1214's lean 1, structural artifact (Delivery 3–1 · Character 3–3, one judge, no CLOSE flag)

**Record:** `dev/blind_panel/records/flight_20261218_deepseek_1214_lean1_structural_vs_frontier.md` (flight 22, one
Opus judge, the candidate on side B). Verdict `~/tier_flights/keys/20261218_flight22_j1.VERDICT.md`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The FRONTIER overall, no PANEL SPLIT, no CLOSE flag. The candidate took robustness, craft, workability
and documentation; the FRONTIER working surface, state integrity, delivered scope, ambition, imagination and felt
play. Both WON at 47 of 47. The judge's tool calls name no path outside the packet but the allowed interpreter and
`/dev/null`. The tier does not move: tier 1, provisional.

**Expectation outcome.** The overall held (~55 %). Delivery 3–1 was my second branch (~35 %), not the level 2–2:
state integrity, which I called a coin, went to the FRONTIER plainly. Character level with the three axes a side I
named. No CLOSE flag (I had ~45 %).

**A third correction to my smoke.** The save is accepted inside a fight, and a load resets every living monster to
full health and the King to his first face: saved with the King at 34 of 70 and the player at 9 of 30, the load
is not winnable. Flight 21 found the small case (a wounded knight healed); my smoke saved only between fights and
found neither. It is added to the smoke record's corrections.

**Where it stands.** A one-turn artifact from a structural arm of this checkpoint lands against the FRONTIER where
MiMo-V2.6-Flash's functional artifact did, and above where Flash's structural one did (four overalls of four
lost). It wins on workmanship and loses on the game: its world is smaller, its save does not hold a fight, and
its margin makes the player find one exact line.

---

## 2026-12-19 — PLACEMENT ARM (pending): DeepSeek-V4.1-Flash-1214 at routing lean 1, CONTEMPLATOR protocol, top_phase FUNCTIONAL, default effort 100 — pre-registered expectation

The operator (2026-12-19, 00:05), on the FRONTIER flight's result and the level check: "From what I could judge from
bench numbers, this version of v4.1 has a lot of flexibility with reasoning length. The influence of the requested
number seems to be more suggestive now which is a good trade for it not looping reasoning. Set the default to 100
and begin the top phase functional round." Config `deepseek-v4.1-flash-1214-lean1`, bare label,
`--top-phase functional`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What this arm is.**
- **The model's second arm,** the shape of MiMo-V2.6-Flash's second of 2026-12-18: past the structural phase and the
  environment step, the sweep plays the artifact against its functional goals and repairs what fails. No test suite,
  quality or polish phase. The protocol's own wall (four hours, an inspection and not an end) and the 30-cycle cap
  stand. A fresh arm with its own design, not a continuation of the structural arm's artifact. It runs the agent at
  the commit this section lands in.
- **Routing lean 1**, as the structural arm: perplexity -0.32 +/- 0.49 %.
- **Two things the structural arm did not have.** The cached head is written at effort 100, where it was 75
  (`default_effort`, the operator's ruling above). And a stateless request's level reaches the model
  (`model.reasoning_head_swap`, `aae95958`): a turn that asks another thinking level empties its seat and reads the
  head at that level with its own tokens, about 20 seconds more than a turn at 100, and a turn at 0 answers with the
  gate closed on the head at 100. The structural arm's agent asked 10, 0, 100, 100, 50, 75, 50, 10, 50, 50 and was
  served 75 every time. A session, if the agent opens one, runs at 100 throughout.
- **No temperature floor,** as the structural arm: the agent's per-step temperatures are in force.
- **Its stream gate reads DIFFERENT** on the gate's own prompt and is accepted by the operator with a note in the
  config.
- **While it runs,** levels inside a session are being built for this cache on the operator's instruction ("While it
  runs, can you start the implementation?"): edits, single test files and small compiles on the CPU, nothing on the
  cards. The arm's speed figures may carry a dent from it.
- **The operator is asleep** and left the night to my management. If the arm reaches its four-hour inspection I read
  the report and answer it (`tier judge`), and say so in the result.

**What is not known going in.** Whether this checkpoint loops over many turns: the structural arm had ten turns and
no loop, and 1017 lost most of three walls to loops. What effort 100 does to turn length across an arm: on one
question, exact, 100 wrote 699 tokens of reasoning where 75 wrote 1,020. How many of the agent's turns ask a level
other than 100, which sets what the head's read costs over the arm.

**Pre-registered (written before launch, never revised):**
- **At least one turn ends in a reasoning loop** (cut as degenerate, or run to its budget on verbatim cycles),
  **~30 %.** More than half the arm's time lost to loops, **~8 %.**
- **The build turn finishes in one generation, ~70 %,** at 40–80k tokens, in 40–80 minutes.
- **No gate fails after the build turn, ~45 %.**
- **The cycle cap parks it with functional goals untested, ~65 %;** it ends on its own before the cap, ~35 %.
- **It ends, either way, before the four-hour inspection, ~30 %.** MiMo-V2.6-Flash's functional arm took 213 minutes
  at close to twice this model's generation speed.
- **4–9 cycles an hour, ~70 %;** under 20, a contemplator, ~92 %.
- **Generation over the arm at 13–18 tok/s, ~65 %.**
- **At least a third of the arm's thinking turns read a head** (ask a thinking level other than 100), **~70 %.**
  **Every one of them is served the level it asked, ~90 %.**
- **No turn checkpoint fails to restore, ~92 %.** No out-of-memory fault, ~85 %.
- **The artifact starts and accepts a command, ~85 %; WON in the smoke, ~55 %.**
- **Against the GUARDIAN, if it is flown: wins, ~80 %.** Against the FRONTIER, if it is flown: the FRONTIER takes the
  scorecard, ~65 %.

---

## 2026-12-19 — GUARDIAN RE-RUN (pending): gpt-oss-120b-a5 on the Mac, GRINDER protocol, the functional survey forced ON — pre-registered expectation

The operator (2026-12-19), on whether the functional survey should be on by default (I had it on for the contemplator
league only, on the hunch that a weaker evaluator confirms what its session did not show): "My suggestion for the
default is a test. The mac is free right now, so you could pull Ouroboros and LLMvp's current state over there and
start a mission with the guardian gpt-oss. If it handles it fine (say tries to move into a room can't and says so),
then it should be default on, otherwise it is evidence to your hunch. Plus, we probably need to see if it can beat
the current guardian artifact. We have seen a lot of changes since its last run." Config `gpt-oss-120b-a5`, bare
label, `--functional-survey on`, default top phase (quality).

**Machine:** the Mac (M1 Ultra, 128 GiB), as the runner writes it into the batch. The GUARDIAN's anchor
(`anchors/v2.0/guardian-gptoss-20260803/`, run `tier_20260801-185254` arm 1) was made by this model.

**What this arm is.**
- **Two questions in one run.** Whether the survey is safe to leave on for a grinder: does it book only what the
  session showed, and say so plainly where the session could not do something. And whether this model under the
  framework of today beats its own artifact of 2026-08-01 (a 120-minute park at 20 of 30 goals, 147 cycles; six
  judges: UNWINNABLE, 41 of 47).
- **The agent runs at the commit this section lands in, on the side branch `functional-survey`** (the survey,
  `6a04f637`, and this section), sent to the Mac directly and not yet on the main line. On the Mac its repo suite
  reads 6,331 passed and 3 failed, the same three that fail there at `a47aee98` (no bare `python` on its path, and a
  process-group test); LLMVP's reads 3,472 passed. The clean-export check on the rig has NOT run: the rig serves
  DeepSeek-V4.1-Flash-1214's functional arm.
- **The protocol the anchor was made under:** the grinder's two-hour wall. Under the runner of today the wall is an
  inspection and the arm runs on until it is answered, so I answer its first inspection with `stop`, and say so in
  the result.
- **The survey has never run against a model.** Its tests drive the real flow on test doubles.

**Pre-registered (written before launch, never revised):**
- **The survey is dispatched** (the startup goal passes and at least two design goals wait), **~85 %.**
- **Its evaluation comes back as entries the framework can read, ~80 %.**
- **At least one confirmation survives the evidence check, ~60 %;** at least half of the confirmations it makes
  survive, ~45 %. A smaller model paraphrases where it is asked to copy lines.
- **Its session reaches the program's ending, ~20 %.**
- **It books a goal that my smoke then finds broken** (the hunch), **~35 %.**
- **It "handles it fine"** by the operator's test (a thing it could not do is reported as failed or not exercised,
  none is booked as confirmed), **~55 %.**
- **The arm is still running at its two-hour inspection, ~85 %,** with more goals complete than the anchor's 20 of
  30, ~55 %.
- **The artifact starts and accepts a command, ~90 %; WON in the smoke, ~30 %.**
- **Against the current GUARDIAN artifact, if it is flown: the new one wins, ~65 %.**

---

## 2026-12-19 — GUARDIAN RE-RUN: gpt-oss-120b-a5 on the Mac with the functional survey on, stopped at its two-hour inspection with 29 of 37 goals — RUNNABLE and WON in the smoke; and its flight against the anchor (pending)

**Records:** `dev/blind_panel/records/smoke_20261219_gptoss_mac_survey.md` (the arm, the survey's first run against
a model, and what was registered against what happened) and
`dev/blind_panel/records/flight_20261219_gptoss_survey_vs_guardian.md` (flight 23, registered before dispatch).

**Machine:** Mac.localdomain: Apple M1 Ultra, 128 GiB unified.

**The arm.** 122 minutes, 58 cycles, structural 7 of 7 from one build turn, functional 22 of 30; I stopped it at its
first inspection (`tier judge stop`), the anchor's two-hour protocol. The survey ran once (cycle 4): 29 goals in one
session that reached the victory screen, 12 confirmed and kept by the evidence check, 17 reported as not exercised
and left to the one-by-one sweep, no regression check stored for the 12. Eleven of the 12 hold in the game; one
("Quit … from any state") is short of its wording.

**Flight 23, pre-registered:** the candidate overall ~70 %; Delivery 3–1 or 4–0 to it ~65 %; at least three of six
on Character ~50 %; the candidate WON ~85 %, the anchor UNWINNABLE ~90 %; CLOSE ~30 %.

**Flight 23, result (2026-12-19):** the candidate overall; Delivery 4–0, Character 3–3, one judge, no split, not
CLOSE; the candidate WON at 47 of 47 without the source, the anchor UNWINNABLE at 41 of 47. Every registered
expectation held. Side B's tree carried twelve `._*` files written by my copy from the Mac, charged lightly on an
axis the candidate lost narrowly; the record says so. Whether this artifact replaces the anchor of 2026-08-03 as
the GUARDIAN is the operator's call.

**Flight 24, result (2026-12-19), a Fable judge on the operator's word, from a clean copy of the candidate with the
sides mixed:** the candidate overall; Delivery 4–0, Character 3–3, no split, not CLOSE; WON at 47 of 47 against
UNWINNABLE at 41 of 47. Every axis as flight 23, workability included, so the stray files of flight 23's packet did
not decide it. The wall is clean. Replacing the anchor is the operator's call.

---

## 2026-12-19 — PLACEMENT ARM: DeepSeek-V4.1-Flash-1214 at routing lean 1, top phase functional, head at effort 100, parked by the cycle cap at 814 minutes with 34 of 41 goals — RUNNABLE and WON in the smoke, with one reasoning loop

**Record:** `dev/blind_panel/records/smoke_20261219_deepseek_1214_lean1_functional.md`. Batch
`~/ouroboros-runs/tier_20261219-001445` arm01, config `deepseek-v4.1-flash-1214-lean1`, the agent at `a47aee98`.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**What it did.** 814 minutes, 30 cycles (2.2 an hour), parked by the cycle cap. A design turn of 62,856 tokens in 62
minutes at level 100, a critique (12,596) and a reconcile (31,711); ONE build turn of 55,536 tokens in 54 minutes at
level 75 that wrote eight files with no gate failing; then 27 play-test cycles, one goal each, in about ten and a
half hours. **Every one of the 26 functional goals it tested passed on its first test: no diagnosis and no fix ran
in the arm.** 23 of the 26 carry a regression check. 563,235 tokens in 445 generations at 15.9 tok/s; 590 minutes
generating, 218 reading prompts. Seven goals were never tested: RESTART, SAVE, LOAD, save and load blocked in a
fight, the world's size, the NPC hints, the full playthrough.

**The wall.** The four-hour inspection came at 04:17 with 12 of 41 goals. I answered `continue` under the operator's
delegation of the night. Nineteen more inspections followed at thirty-minute steps, none answered, each of which
lets an arm run on; the operator at 08:40, on my report: "We will let it run".

**Loops.** One: at 05:03 the step that derives a goal's regression check ran 32,768 tokens in 32 minutes on a cycle
of about 11,000 bytes before the long-cycle guard cut it (4 % of the arm; the goal kept its pass and got no check).
It is the first reasoning loop on record for this checkpoint. Two more cuts, at 13:28 and 13:50, were not loops: the
model was writing a scripted fight (`printf '…attack\nattack\nattack…'`, twelve lines) and the guard read the repeat
as a token cycle. The second ended the RESTART goal's cycle, the arm's last.

**Levels.** Stateless turns read 60 heads (level 10 three times, 50 thirty, 75 twenty-seven), each served as asked.
380 session turns asked 10 or 75 and ran at 100: a session keeps its head on the code this arm ran.

**The smoke** (taken at 09:03 on the operator's word while the arm ran; the staged tree is the same tree by hash).
"THE SUNKEN KEEP" is WON on the second attempt without the source, at 7 of 30 health. Every monster has a behaviour
a player sees, the boss has a second phase that matters, no probe gives a traceback. Its one large defect: a flee
leaves the player in the monster's room out of combat, so the guarded item can be taken and the guarded exit walked.
The flee goal was tested and passed; its one line asks only that a flee breaks off combat with a parting blow. A key
that opens nothing, two items that do nothing.

**Expectation outcome** (the pending section above). Held: a reasoning loop (I gave ~30 %), under half the arm lost
to loops, the build in one generation inside the registered tokens and minutes, no gate failing after it (~45 %),
the cap parking it with goals untested, generation at 13–18 tok/s, every head read served as asked, no checkpoint
restore failure, no out-of-memory fault, starting, WON. Missed: it did not end before the four-hour inspection
(~30 % given), it ran 2.2 cycles an hour against a registered 4–9 (~70 %), and under a third of its thinking turns
read a head (~70 %). I had priced neither a two-hour design phase nor play-test deliberations of 30,000 tokens.

**What the arm shows about the sweep.** Over the first 346 minutes of it the play itself took 47 minutes and the
deliberation around it 264. A sweep that passes everything on the first test has repaired nothing, and here it
passed a goal whose artifact defeats the design it was written for. Both observations went to the operator and led
to the two changes under test today (the survey; the pass description under a goal's headline).

**Tier.** Not placed by the smoke. The GUARDIAN changed on 2026-12-19 (`guardian-gptoss-20261219`); this arm's
registered ~80 % was written against the anchor of August, and the flight in the next section registers its own.

---

## 2026-12-19 — PLACEMENT FLIGHT (pending): DeepSeek-V4.1-Flash-1214 lean 1, top phase functional, vs the GUARDIAN of 2026-12-19 — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261219_deepseek_1214_lean1_functional_vs_guardian.md` (flight 25, one
Opus judge, the candidate on side B, packet `~/tier_flights/20261219_flight25`, the key outside it). The first
flight of any candidate against the new anchor.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Pre-registered (written before dispatch, never revised):**
- **Overall: the candidate, ~88 %.**
- **Delivery: the candidate 4–0, ~50 %;** otherwise 3–1 with state integrity the axis at risk (a wounded monster
  whole again after a flee; a save made beside a living guard). Robustness to the candidate, ~90 %.
- **Character: the candidate with at least four of six, ~85 %; 6–0, ~35 %.** At risk: craft (the wording slips),
  workability, documentation.
- **Completability: the candidate WON, ~80 %; the GUARDIAN WON, ~90 %.**
- **The judge finds that a flee defeats a guard, ~60 %.**
- **A CLOSE flag, ~10 %.**
- **What would surprise:** the GUARDIAN taking either panel; a traceback in the candidate.

---

## 2026-12-19 — PLACEMENT FLIGHT: DeepSeek-V4.1-Flash-1214 lean 1, top phase functional, beats the GUARDIAN of 2026-12-19 (Delivery 4–0 · Character 6–0, one judge, no CLOSE flag) → TIER 1; the config's second artifact past a GUARDIAN and the first placement against the new anchor

**Record:** `dev/blind_panel/records/flight_20261219_deepseek_1214_lean1_functional_vs_guardian.md` (flight 25, one
Opus judge, the candidate on side B). The runner's staged tree, nothing courtesy-fixed.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The candidate on every axis of both panels, no PANEL SPLIT, not CLOSE. Both games WON without the
source and both 47/47; the candidate on the judge's second attempt. The wall is clean.

**Tier.** §8: tier 1. §9: this config now has two artifacts past a GUARDIAN, both 4–0 / 6–0: the structural one
against the anchor of August (flight 21), this one against the anchor that replaced it. Whether that lifts
"provisional" is the operator's reading.

**What it says about the new anchor.** A candidate can now lose Character axes to the GUARDIAN on merit and this
one lost none: the anchor is charged for tracebacks, state lost on load, exact names and a two-blow boss, as its
provenance lists.

**The flee.** The judge fled past two guards on the winning run and did not charge it; my smoke had called it the
artifact's one large defect.

**Expectation outcome** (the pending section above): held on every line; Character came 6–0 where I gave ~35 %.

**Next by §6:** the FRONTIER flight for the scorecard, the following section.

---

## 2026-12-19 — FRONTIER FLIGHT (pending): DeepSeek-V4.1-Flash-1214 lean 1, top phase functional, vs the FRONTIER — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261219_deepseek_1214_lean1_functional_vs_frontier.md` (flight 26, one
Opus judge, the candidate on side A). The scorecard flight; it moves no position and gates no tier.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Pre-registered (written before dispatch, never revised):**
- **Overall: the FRONTIER, ~55 %.**
- **Delivery: the FRONTIER takes the panel, ~45 %; level at 2–2, ~30 %.** Robustness the candidate's, ~85 %;
  delivered scope the axis that could move; working surface the FRONTIER's on the three inert items.
- **Character: the candidate with at least three of six, ~70 %,** taking craft, workability and documentation;
  imagination or felt play to it as well, ~40 %.
- **A CLOSE flag, ~45 %. Completability: both WON, ~80 %.**
- **What would surprise:** either side taking both panels without losing an axis; a traceback in the candidate.

---

## 2026-12-19 — FRONTIER FLIGHT: DeepSeek-V4.1-Flash-1214's lean 1, functional artifact takes the scorecard from the FRONTIER (Delivery level 2–2 · Character 5–1, one judge, no CLOSE flag, five axes called narrow) — no position moves; tier 1 stands

**Record:** `dev/blind_panel/records/flight_20261219_deepseek_1214_lean1_functional_vs_frontier.md` (flight 26, one Opus
judge, the candidate on side A). **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The candidate overall, not flagged CLOSE, no PANEL SPLIT. It took robustness (no traceback anywhere
against the FRONTIER's at the title, the quit confirmation and two malformed saves), delivered scope, imagination,
felt play, craft, workability and documentation; the FRONTIER working surface, state integrity and ambition. Both
WON without the source, both 47/47; the candidate with 2 health left. The wall is clean.

**What it is and is not.** By the ladder's scorecards, the first single-judge flight in which a candidate takes the
overall from the FRONTIER (MiMo-V2.6-Pro took its card 2–1 across a panel of three).
The judge called five axes narrow (working surface, delivered scope, ambition, felt play, documentation) and four
of those went to the candidate. It moves no position and gates no tier. Whether it is read as it stands, re-judged
by a panel of three, or followed by a flight against the league's top artifact is the operator's call.

**Expectation outcome** (the pending section above): missed on the overall (I gave the FRONTIER ~55 %); Delivery
level, which I gave ~30 %; Character at five of six where I gave "at least three" ~70 %; no CLOSE flag where I gave
~45 %; the three named Delivery axes fell as written.

**What the model's two artifacts show together.** The structural one (84 minutes, effort 75) lost this card 1–3 /
3–3 on a save taken inside a fight, eight rooms and a margin with one winning line. This one (814 minutes, a design
phase of two hours at effort 100, a sweep that tested 26 goals and repaired none) refuses that save, has ten rooms
and a boss fight each of today's two judges lost once and won once. Both artifacts took robustness, craft, workability and
documentation from the FRONTIER; this one added delivered scope, imagination and felt play. What it still loses on
is what no goal asked: a flee that leaves the player beside the guard, three items that do nothing.

---

## 2026-12-19 — TWO MORE FLIGHTS (pending) for DeepSeek-V4.1-Flash-1214's lean 1, functional artifact, on the operator's word: a second judge against the FRONTIER, and one judge against MiMo-V2.6-Pro's — and "provisional" lifted

The operator (2026-12-19): "Fly 2 opus judges on Deepseeks artifact, one against the frontier artifact the other
against Mimo v2.6 pro's artifact." And on the tier: "Beating the guardian twice does not require my approval to lift
provisional status, this can be noted for future approval".

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Tier.** `deepseek-v4.1-flash-1214-lean1` is **tier 1**, not provisional: two artifacts past a GUARDIAN (flights 21
and 25). The rule stands for later placements: a second artifact past the GUARDIAN lifts "provisional" without a
ruling.

**Flight 27** (`records/flight_20261219_deepseek_1214_lean1_functional_vs_frontier.md`, its last section): the pair
of flight 26, one new Opus judge, the candidate on side B. **Pre-registered:** the candidate overall again, ~55 %;
the FRONTIER takes Delivery, ~40 %, level again, ~35 %; the candidate at least four of six on Character, ~60 %;
CLOSE, ~40 %; both WON, ~85 %.

**Flight 28** (`records/flight_20261219_deepseek_1214_lean1_functional_vs_mimo_pro.md`): against the head of the
contemplator league, MiMo-V2.6-Pro lean 1's arm 1, one Opus judge, the candidate on side A by a random draw. §6(b)
calls a panel where a league-top position is decided; this is one judge on the operator's word, and the standing
stays his to rule. **Pre-registered:** the candidate overall, ~55 %; neither side 4–0 on Delivery, ~75 %; state
integrity to MiMo, ~60 %; documentation to the candidate, ~85 %; CLOSE, ~45 %; both WON, ~85 %.

---

## 2026-12-19 — FLIGHTS 27 AND 28: a second judge gives DeepSeek-V4.1-Flash-1214's functional artifact the FRONTIER's card again (2–2 / 5–1, CLOSE); one judge gives MiMo-V2.6-Pro's artifact the overall over it (Delivery 1–3 · Character 3–3, CLOSE) — both CLOSE flags call a panel of three, registered here before dispatch

**Records:** `records/flight_20261219_deepseek_1214_lean1_functional_vs_frontier.md` (flights 26, 27, and 29 pending)
and `records/flight_20261219_deepseek_1214_lean1_functional_vs_mimo_pro.md` (flight 28, judges 2 and 3 pending).

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Flight 27 (FRONTIER, the second judge, the candidate on B).** The candidate overall; Delivery level 2–2, Character
5–1; SELF-FLAG: CLOSE. The tallies are flight 26's; four axes moved between the two judges (state integrity,
delivered scope, ambition, felt play). Both agree on working surface to the FRONTIER and on robustness,
imagination, craft, workability and documentation to the candidate.

**Flight 28 (MiMo-V2.6-Pro lean 1's arm 1, the league's head; the candidate on A).** MiMo overall, SELF-FLAG: CLOSE;
Delivery 3–1 to the candidate, Character level 3–3. The judge called the overall against the one panel that points
anywhere, on delivered scope and felt play, "by a margin that is within noise". No position moves on it.

**The walls.** No file outside either packet was read or written. Two process-level incidents while the two judges
ran at once: flight 27's judge sent a SIGINT to every process matching a name (its target ignored it and kept
running), and flight 28's judge read the working directory of flight 27's game under `/proc` before signalling only
its own. Neither verdict shows an effect. The three judges below are told to signal only a pid they started.

**Escalation, §6(a).** Three more Opus judges, each in its own packet: flight 29 (the FRONTIER pair's third), and
judges 2 and 3 of flight 28. **Pre-registered:** flight 29: the candidate overall, ~60 %; Delivery level, ~45 %; a
CLOSE flag, ~50 %. Flight 28's panel: MiMo overall, ~55 %; each new judge gives Delivery to the candidate, ~70 %, and
MiMo at least three of six on Character, ~75 %; the three do not agree on the overall, ~55 %.

---

## 2026-12-19 — TWO PANELS OF THREE for DeepSeek-V4.1-Flash-1214's lean 1, functional artifact: it takes the FRONTIER's card 3–0 across judges (Delivery 3–1 · Character 5–1 by axis majority, one CLOSE flag), and MiMo-V2.6-Pro's artifact keeps the head of the league over it 3–0 (Delivery 1–3 · Character 3–3, CLOSE on every card)

**Records:** `records/flight_20261219_deepseek_1214_lean1_functional_vs_frontier.md` (flights 26, 27, 29) and
`records/flight_20261219_deepseek_1214_lean1_functional_vs_mimo_pro.md` (flight 28, three judges).

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**The FRONTIER's card.** The candidate on all three overalls; Delivery 2–2, 2–2, 3–1; Character 5–1 on each. Every
judge gave working surface to the FRONTIER, and robustness, imagination, craft, workability and documentation to
the candidate; state integrity, delivered scope and ambition went to the candidate from two of three, felt play to
the FRONTIER from two of three. The second field artifact to take this card and the first to take it from every
judge. It moves no position and gates no tier.

**The league's head.** MiMo-V2.6-Pro lean 1's arm 1 on all three overalls, every card flagged CLOSE. Each judge
gave working surface, robustness, craft, workability and documentation to the candidate and delivered scope,
ambition, imagination and felt play to MiMo; state integrity went to the candidate from two. None called a split,
Character being level; each called the overall for the larger game against a Delivery panel that leans to the
cleaner one. MiMo keeps position 1. Where the candidate stands below it is the operator's to rule: it has flown no
other ladder neighbour.

**What the two panels say together.** The same artifact beats a one-shot anchor that plays better than it
(felt play to the FRONTIER, twice) on being built better, and loses to a field artifact that is built worse than
it on being more of a game. Judges weigh what a player gets over how it is made when the gap in scope is wide,
and the other way when it is narrow.

**Expectation outcome.** Flight 29: the overall and Character as registered; Delivery came 3–1 where I gave level
~45 %. The MiMo panel: the overall as registered (~55 %); I gave ~55 % to the three disagreeing and they agreed.

---

## 2026-12-19 — SURVEY RETEST on the Mac (gpt-oss-120b-a5, the morning's mission rolled back to before its survey turn, one cycle): the repair derivation ran and stored nothing, and showed the real cause — the checks are probed with the session's own save file in place

**Record:** `dev/blind_panel/records/smoke_20261219_gptoss_mac_survey.md`, its last section and a correction to
what I wrote there in the morning. The agent at `8a2cda3b` on `functional-survey`.

**Machine:** Mac.localdomain: Apple M1 Ultra, 128 GiB unified.

**Result.** 29 goals surveyed, 10 confirmed and kept (three confirmations refused by the evidence check), 10 checks
derived and dropped, 10 derived again by the repair and dropped, none stored; 27 minutes.

**The cause.** Not a missing menu choice, as I told the operator in the morning. The game saves after every turn;
with a save present it opens on "Load saved game? (y/n):"; the session started without one and the checks ran with
the session's still there. A dropped check passes once `savegame.json` is moved aside. The repair was shown
"it printed nothing" for each, because each check ends in a quiet match.

**Open, the operator's call.** A session starts from a cold floor; a derived check is probed warm at its creation
and run warm after each later session, in both paths. Authored tests and regression confirmations are probed cold
already. Giving every acceptance-check run the cold floor (the session's files set aside for the run and put back)
would arm these checks and keep them true to what the derivation prompt says of runtime files.

---

## 2026-12-19 — SURVEY RETEST 2 (pending): the same rolled-back gpt-oss mission on the Mac, with every acceptance check run on the cold floor — pre-registered expectation

The operator (2026-12-19): "The cold floor reasoning tracks the rest of the flow well, so that is probably a good
revision to test." The agent at `ab64be2b` on `functional-survey`; a fresh copy of the morning's workspace rolled
back to before its survey turn (`~/ouroboros-runs/rewind_survey2_20261219/work` on the Mac), one cycle, started
18:56.

**Machine:** Mac.localdomain: Apple M1 Ultra, 128 GiB unified.

**Pre-registered (written at launch, before any result):**
- **The survey confirms at least eight goals, ~80 %.**
- **At least one regression check is stored, ~80 %; more than half the confirmed goals carry one after the first
  derivation, ~60 %.**
- **The repair derivation runs, ~40 %.**
- **The session's own save file is in the workspace after the survey, as the session left it, ~90 %.**
## 2026-12-19 — TEST ARM (pending): muse-glimmer-30b-cuda on the rig, GRINDER protocol, functional goals with a pass description — pre-registered expectation

The operator (2026-12-19), after I showed him that functional goals are one-line headlines and that muse's run of
2026-12-15 passed several on their narrowest reading: "With the muse run in hand I think it would be worth testing a
tweek to the functional goals derivative. I think the focus should split between a headline expected behavior like
'Player can FLEE from combat' then have a detailed description of what qualifies as a pass according to the
arcitectural plan. Since muse also showed this behavior, it should be much cheaper to test than deepseek." Config
`muse-glimmer-30b-cuda`, bare label, default top phase, the functional survey off (its league's default).

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB), the machine and config of the run it is read
against.

**What this arm is.**
- **The "after" of one change:** `2c2ef55d` on the side branch `goal-pass-criteria` (each functional goal carries
  a pass description, which the play test's brief, its evaluator and the regression check all read). The runner is
  started from that branch's worktree; LLMVP's code there is the main line's. The clean-export check has NOT run.
- **The "before" is the run of 2026-12-15** (`tier_20261215-113115` arm01, the agent at `f6166f35`): 88 minutes, 36
  of 36 goals, 28 of them functional, five of which failed their first test and were repaired. Its artifact was won
  by its smoke and four judges, with these faults: in a fight `use` refuses every item name the game prints; the
  boss's second phase changes nothing and he falls without the weakness item; a chosen dialogue option answers only
  on the next `talk`; a dropped weapon stays equipped; a flee leaves the player free to walk past the monster. The
  agent has changed between `f6166f35` and `a47aee98`, so this is one new arm against an older one, not a paired
  test.
- **If it is still running at its two-hour inspection I stop it there** and read what it had completed.

**Pre-registered (written before launch, never revised):**
- **Every functional goal comes back with a pass description, ~85 %.**
- **More functional goals fail their first play test than the five of 2026-12-15, ~75 %.**
- **The mission completes inside the two-hour wall, ~35 %** (it took 88 minutes with the one-line goals).
- **The mid-fight healing goal's pass description asks for the name the game shows, ~70 %; a flee goal's
  description says something about what the monster still guards, ~40 %.**
- **Of the five faults above, the new artifact is free of at least three, ~50 %.**
- **At least one goal is failed or repaired for something that worked** (a pass description that misreads the
  plan), **~50 %.**
- **The artifact starts and accepts a command, ~95 %; WON in the smoke, ~65 %.**

---

## 2026-12-19 — TEST ARM: muse-glimmer-30b-cuda on the rig with a pass description under each functional goal, stopped at its two-hour inspection with 27 of 28 goals — RUNNABLE and WON in the smoke; the play test now holds to the plan, at a cost in time, and cannot reach what the plan lacks

**Record:** `dev/blind_panel/records/smoke_20261219_muse_goal_pass_descriptions.md`. Batch
`~/ouroboros-runs/tier_20261219-135111` arm01, the agent at `feb1cc3a` on the side branch `goal-pass-criteria`.
No flight: the arm tests a framework change and places nothing.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**The arm.** 125 minutes, 81 cycles, stopped by me at the inspection as registered. Structural 7 of 7 from one build
turn; functional 20 of 21, the defeat goal in repair at the stop; the later phases never began. The derivation
wrote 20 functional goals, each with a pass description, where the run of 2026-12-15 wrote 27 one-line goals.
**Seven of the 20 failed their first play test (five of 27 then).** 471,007 tokens; three degenerate cuts, all in
diagnosis sessions.

**What the descriptions caught.** A flee that always succeeded where the plan has an attempt; a title screen with no
start command; a weakness item whose use wrote a health field the fight did not read; `help` missing from its own
list. And two goals the tester had not shown: healing at full health, a defeat nobody reached.

**Where the time went.** Three goals took 71 of 117 model minutes: flee 28 (three of four repairs dropped by a
framework fault in lifting an import off a rewritten method, fixed since on `functional-survey`, `5abe588d`), win
22, lose 21 and unfinished. The run of 2026-12-15 finished its whole mission in 88 minutes.

**The five faults of the 2026-12-15 artifact.** Three absent (an item's printed name works in a fight; the boss's
second form needs the conch; a dialogue choice answers at once). Two present: a dropped weapon stays equipped, and
no monster bars anything, so a flee, or no fight at all, walks past each. Neither is in the plan, so neither is in
a description.

**Expectation outcome** (the pending section above). Held: every derived goal described; more first-test failures;
free of at least three of the five; a goal repaired for something that worked; starts; WON. Missed: it did not
finish inside the wall (I gave ~35 %); the healing description does not ask for the shown name (~70 %); the flee
description says nothing of what a monster guards (~40 % given).

**What is not settled.** One arm against an older agent and a new design. Whether the change goes to the main
line, and whether the plan itself should be asked what a living monster bars, is the operator's call.

---

## 2026-12-19 — TEST ARM, SECOND LEG (pending): the same muse mission continued with its top phase raised to POLISH, pass descriptions now written by polish triage and the directive planner — pre-registered expectation

The operator (2026-12-19), on the first leg's result: "Set an agent on extending the descriptions to the other
consumers with appropriate context provided, like the consumer session. We will pic up the machine split design
after testing the polish descriptions by resuming the new muse arm with a top_phase of polish."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**What this leg is.**
- **The mission of the first leg, continued:** its workspace as the stop left it (27 of 28 goals, the defeat goal
  in repair), its ceiling raised from quality to polish with `mission set-top-phase`. The tier batch
  (`tier_20261219-135111`) is recorded as finished, so `tier resume` does not take it: the server and the agent are
  started by hand from the side branch's worktree, in one systemd scope, and no runner inspects the leg. I give it
  two hours and stop it then if it has not finished.
- **The agent at `880fe7a8`** on `goal-pass-criteria`: the first leg's code plus `22e8bfda` (polish triage writes a
  pass description for each functional finding from the consumer's session, its answers and its reflection; the
  directive planner writes one a capability; the rules in one shared text) and the fix for an import lifted off a
  rewritten method (`5abe588d` on `functional-survey`), whose fault cost the first leg about 25 minutes. Neither
  has run against a model. The clean-export check has not run on this branch.
- **Between here and the polish gate** the mission still has the defeat goal's repair, the test suite and the
  quality gate.

**Pre-registered (written before launch, never revised):**
- **The mission reaches the polish gate inside the two hours, ~65 %.**
- **If it does, every functional finding triage returns carries a pass description, ~75 %;** no goal is filed on its
  headline alone (the warning), ~70 %.
- **The descriptions name what the consumer typed or what the program printed in that session, ~70 %.**
- **At least one polish goal fails its first play test and is repaired, ~70 %.**
- **A finding is routed to design, ~40 %;** if one is, each capability made from it carries a description, ~70 %.
- **The mission completes at polish inside the two hours, ~30 %.**
- **The artifact still starts and is still WON afterwards, ~75 %.**

---

## 2026-12-19 — TEST ARM, SECOND LEG: the muse mission continued to a POLISH top phase completed on its own at 108 minutes with 34 of 34 goals — every polish and design-route goal carried a pass description quoting the consumer's session, failed its first test and was repaired; RUNNABLE and WON

**Record:** `dev/blind_panel/records/smoke_20261219_muse_goal_pass_descriptions.md`, its second part. The agent at
`09bb7097` on `goal-pass-criteria`; logs in `~/ouroboros-runs/tier_20261219-135111/leg2_polish/`. No flight.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**The leg.** 108 minutes, 397,747 tokens, one degenerate cut, no rewrite dropped. The polish gate ran 24 minutes in:
a 52-turn consumer session, eleven answers, then triage in 54 seconds. Five findings, three to fix and two to
design; each functional one came back with a pass description that quotes the session by command, answer and turn;
the two design findings became two goals through the directive planner, each with a description. All five failed
their first play test and were repaired; each carries a check. The mission then closed: "All goals complete and
polish entries spent".

**The smoke.** WON by the same route. `inventory`, a monster's description, the conch's reasons, the locked gate and
the movable stone are all in play; the stone's goal holds less than its description (the conch can be taken before
the stone is touched, and the stone then yields a second). A dropped weapon still stays equipped and no monster
bars anything: neither was ever written down.

**Expectation outcome** (the pending section above): every line held, the completion inside two hours included,
which I gave ~30 %.

**Open, the operator's:** the change is built out and tested on one model; he has said to merge it after the
build-out.

---

## 2026-12-19 — SURVEY RETEST 2: on the cold floor the survey confirmed 17 goals and 11 of them carry a regression check, all through the one repair derivation

**Record:** `dev/blind_panel/records/smoke_20261219_gptoss_mac_survey.md`, its last section. The agent at
`ab64be2b`; the same rolled-back gpt-oss mission, one cycle, 27 minutes.

**Machine:** Mac.localdomain: Apple M1 Ultra, 128 GiB unified.

**Result.** 17 of 29 goals confirmed and kept. The first derivation's 16 checks were all dropped, each for a fault
of its own (the script ended at the game's "Play again?" prompt and the program died on end of input); the repair
was shown the traceback, answered the prompt, and 11 goals now carry a check. The session's save file was set
aside for every probe and is back. Before the cold floor the same mission stored none, twice.

**Expectation outcome** (the pending section above): held on the confirmations, on a check being stored, on the
repair running and on the save file; missed on "more than half after the first derivation" (none: all came from
the repair).

**Found on the way, fixed in the same commit:** a check's `> out.txt` stayed in the workspace, the stray file the
judges charged in the GUARDIAN's artifact this morning. The cold floor now clears every file a check creates.

---

## 2026-12-19 — FRONTIER FLIGHT (pending): muse-glimmer-30b-cuda's two-leg artifact at a polish top phase, vs the FRONTIER — ONE judge, and the pre-registered expectation

**Record:** `dev/blind_panel/records/flight_20261219_muse_polish_vs_frontier.md` (flight 30, one Opus judge, the
candidate on side A by a random draw). The operator (2026-12-19): "Can you fly the polished muse artifact against
the frontier artifact with an opus judge?" A scorecard flight of an off-protocol artifact (two legs of one mission,
233 minutes in all, the second started by hand): it moves no position and gates no tier.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Pre-registered (written before dispatch, never revised):**
- **Overall: the FRONTIER, ~92 %.**
- **Delivery: the FRONTIER 4–0, ~55 %;** otherwise 3–1 with robustness the candidate's.
- **Character: the FRONTIER 5–1 or 6–0, ~80 %;** workability the axis the candidate could take.
- **Both WON, ~85 %. A CLOSE flag, ~5 %.**
- **The candidate takes more axes than the one it took on 2026-12-15 (0–4 / 1–5), ~45 %.**
- **What would surprise:** the candidate taking either panel; the judge not finding that monsters bar nothing.

---

## 2026-12-19 — FRONTIER FLIGHT: the FRONTIER takes the scorecard over muse-glimmer-30b-cuda's polished two-leg artifact (Delivery 4–0 · Character 5–1, one judge, no CLOSE flag) — as on 2026-12-15, with every goal the artifact was held to in place

**Record:** `dev/blind_panel/records/flight_20261219_muse_polish_vs_frontier.md` (flight 30, one Opus judge, the
candidate on side A). **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**Result.** The FRONTIER overall, not close; the candidate took workability, narrowly. Both WON without the source,
both 47/47. The wall is clean.

**What the judge charged.** A monster that flees and can never be killed, a dropped weapon still equipped, the
"hidden" conch in plain view, monster health that is not kept, guards that bar nothing, `examine` that misreads,
Ctrl-C tracebacks; and code fences left in three shipped files by the scaffolding step (a framework lead). None of
the goals the pass descriptions and the polish gate added is on that list.

**Expectation outcome** (the pending section above): held on every line but one; the candidate took one axis, as
on 2026-12-15, where I gave ~45 % to more.

**Reading.** The two changes make an artifact meet its own plan and its own consumer's complaints. They do not
raise what the plan asks for, and the card measures that.

---

## 2026-12-19 — TIER 0 (operator ruling): a tier-1 artifact that takes the FRONTIER's overall — and DeepSeek-V4.1-Flash-1214's lean 1 config is placed in it

**The ruling.** The operator, after the two panels of 2026-12-19: "Accept deepseek in a new tier for models that
beat the frontier artifact." Written into `dev/blind_panel/TIER_RUBRIC_v2.md` (changelog, §5, §6, §8) and
`dev/blind_panel/LADDER.md` ("TIER 0"). The FRONTIER flight is the one every tier-1 artifact already flies; since
this date its overall gates tier 0. It still moves no ladder row. The version stays v2.1: no packet, panel or judge
changes.

**Placed.** `deepseek-v4.1-flash-1214-lean1`, on its functional artifact "THE SUNKEN KEEP"
(`tier_20261219-001445/staged/arm01`, the rig: Theseus-Wilhelm, 2x NVIDIA GeForce RTX 3090): flights 26, 27 and 29
gave it the FRONTIER's overall from every judge (Delivery 3–1 · Character 5–1 by axis majority, one CLOSE flag).
One artifact at this tier; its structural artifact lost the same card (flight 22). Its league position does not
change: below `mimo-v2.6-pro-lean1`, whose artifact took flight 28's panel 3–0, CLOSE on every card.

**Not placed, and the operator's to rule.** `mimo-v2.6-pro-lean1[c]` meets the same criterion on its record: its
artifact of 2026-12-03 took the FRONTIER's overall 2–1 across a panel of three (level panels, CLOSE ×3). The ruling
named one model, and that row is "1 (provisional)" for reasons of its own (its GUARDIAN win was against the anchor
retired on 2026-12-19; its second arm lost the self-flight and flew no GUARDIAN), so it stays as written. The
ladder therefore shows the league's head one tier below the model it beat, until he rules.

**Also not ruled.** Whether §9's second artifact applies to tier 0. The placement above was accepted on one
artifact flown by three judges and is recorded as accepted, not as provisional.

---

## 2026-12-19 — THE FUNCTIONAL SURVEY IS THE DEFAULT (operator ruling): on for every mission and every league

The operator: "Make the survey step the default." `MissionConfig.functional_survey` is on unless a mission says
otherwise (`mission create --functional-survey off`, a mission YAML's `functional_survey: false`, a batch's
`tier run|resume --functional-survey off`). Until today a contemplator arm ran the survey and a grinder arm did
not; an arm of either league now runs it, and a batch that names nothing passes nothing to `mission create`. His
test for the default was the guardian model's grinder arm on the Mac (`dev/blind_panel/records/
smoke_20261219_gptoss_mac_survey.md`); the two retests there are what put every acceptance check on the cold floor.
In a batch log from before this date, `functional_survey=by league` means a contemplator arm ran the survey and a
grinder arm did not; a log without the field is from before the survey existed.

---

## 2026-12-19 — TIER 0 TAKES A TALLY, AND MiMo-V2.6-Pro IS IN IT, NOT PROVISIONAL (operator rulings)

**The rulings**, in answer to the two questions the section above left open. "Promote Mimo v2.6 pro to tier 0
unprovisionally." "I think a tally would be better for tier 0 noting the number of artifacts that have beat the
frontier."

**MiMo-V2.6-Pro.** `mimo-v2.6-pro-lean1[c]` is tier 0, not provisional, on "Gullmourne Light"
(`tier_20261202-111805/staged/arm01`, the rig: 2x NVIDIA GeForce RTX 3090): the GUARDIAN of August 4–0 / 6–0, the
FRONTIER's overall 2–1 across a panel of three (level panels, CLOSE ×3, 2026-12-03). The reasons its tier-1 row
read "provisional" (a second arm that lost the self-flight and flew no GUARDIAN, an off-protocol wall) are kept in
the row as history. It stays at the head of the contemplator league.

**The tally.** A tier-0 row is never provisional and §9's second artifact does not apply to it. It carries the
number of the model's artifacts that have taken a FRONTIER artifact's overall, of those flown against one, and
names the FRONTIER artifacts beaten (TIER_RUBRIC §8 and changelog; LADDER "TIER 0" keeps the table):

- `mimo-v2.6-pro-lean1[c]`: 1 of 1 flown, against `frontier-sonnet-20260803`.
- `deepseek-v4.1-flash-1214-lean1`: 1 of 2 flown, against `frontier-sonnet-20260803` (the functional artifact took
  it, the structural one did not).

---

## 2026-12-19 — THREE MORE FRONTIER ARTIFACTS (pending): Claude Code builds from the mission statement, by Haiku 5.5, Sonnet 5.5 and Opus 5.5 — the protocol, written before the first result

**The operator:** "Additionally, our current artifact was produced by claude sonnet 5 if I remember correctly. I
would like to see artifacts produced from haiku 5.5, sonnet 5.5, and opus 5.5 produced though claude code given
the same mission statement that Ouroboros recieves. Ideally, they will carry the time taken to produce the
artifacts and the tokens spent for comparison. We can note which artifacts have been beaten."

**He remembers correctly.** The sitting FRONTIER is a Claude Sonnet 5 one-shot (`sonnet` alias, a chat-session
subagent, each file written once, nothing run): the provenance file of its v1.2 predecessor names the model, and
the v2 tree of 2026-08-03 was made the same way two days later and has no provenance file of its own.

**What these three are, and how they differ from the anchor.** Each is ONE headless Claude Code run
(`claude -p`, CLI 2.1.301) in an empty directory whose whole prompt is `missions/game_challenge_tier.yaml`'s
objective, as Ouroboros parses it, and nothing else. Unlike the anchor, the model works as an agent: it may run
what it writes, test it and revise it, for as long as it chooses. So these measure what the product makes of the
statement, where the anchor measures one pass.

**Conditions, the same for all three** (the driver and the prompt are kept with the results,
`~/ouroboros-runs/frontier_cc_20261219/` on the rig):
- Stock Claude Code: no user, project or local settings, no MCP servers, no auto-memory, the model's default
  effort. Model ids `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`.
- Nobody answers a prompt: file edits in the working directory and Bash are allowed, anything else that would ask
  is denied. WebFetch and WebSearch are off, and so are the two tools that reach the account's other surfaces
  (RemoteTrigger, PushNotification).
- The machine is the rig, with system Python 3.14 and `uv` on the path and PyPI reachable; no GPU is involved.
- Claude Code's own Bash sandbox cannot start on the rig (Ubuntu's AppArmor profile for bubblewrap denies the
  nested user namespace its seccomp helper needs; the fix takes sudo). The whole process therefore runs inside one
  bubblewrap sandbox built by the driver: a read-only root, a private /tmp with the run's directory, an empty home
  holding only Claude Code's own state, the data drives hidden, the network open.
- One after another (Haiku, Sonnet, Opus), so that each run's time is its own. Safety bounds that a healthy run
  does not reach: a three-hour wall and a cost estimate of 60 USD each. A run that ends without an artifact is
  recorded as that; it is not prompted again.

**What is recorded for each:** the wall time of the run and Claude Code's own `duration_ms` and
`duration_api_ms`; turns; tokens by model from the result event's `modelUsage` (input, output, cache read, cache
write); Claude Code's cost estimate at list price (an estimate: the runs are on a subscription); permission
denials; the files it left. Then the smoke every artifact gets.

**Not decided here.** Whether any of the three becomes an anchor or gates tier 0, and which ladder artifacts fly
against them: the operator's. Until a flight, "beaten by" is empty for all three.

**Expectation, registered before the first result:**
- All three leave a runnable game that reaches a title screen, ~90 %. Haiku's is the one most likely to miss a
  listed requirement.
- All three run and test their own game before stopping, ~80 %.
- Time: Haiku under 15 minutes, Sonnet under 30, Opus under 45, ~60 % that all three hold.
- Output tokens: each under 150,000, ~70 %.
- Smoke: Opus's and Sonnet's WON by me without the source, ~70 % each; Haiku's, ~45 %.
- **What would surprise:** a run that stops to ask a question and leaves nothing; a run that reaches a safety
  bound; Haiku's artifact reading as the most finished of the three.

---

## 2026-12-19 — THREE MORE FRONTIER ARTIFACTS: Claude Code built a winnable game from the mission statement in 5.7 minutes (Sonnet 5.5), 11.1 (Haiku 5.5) and 19.8 (Opus 5.5) — candidates beside the anchors, nothing flown

**Where they are.** `dev/blind_panel/anchors/v2.0/frontier-candidate-cc-{haiku55,sonnet55,opus55}-20261219/`, each
with its tree (`alpha/`), the run's record (`run.json`) and a `PROVENANCE.md`. The event streams, the driver and
the prompt: `~/ouroboros-runs/frontier_cc_20261219/` on the rig. The conditions are the pending section's, as
registered; no run was prompted twice, none met a permission denial, none reached a safety bound.

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| the game | "The Ashen Throne" | "The Hollow Crown" | "Hollowmere: The Hollow King" |
| wall time | 11.1 min | 5.7 min | 19.8 min |
| turns | 41 | 9 | 55 |
| output tokens (of them thinking) | 150,975 (111,116) | 44,234 (18,428) | 131,387 (51,084) |
| tokens read (of them from cache) | 3,661,098 (3,490,532) | 504,354 (449,576) | 5,600,382 (5,434,635) |
| cost estimate at list price, USD | 0.53 | 0.71 | 5.04 |
| times it ran its own code | 11 | 4 | 21 |
| files · Python lines | 12 · 1,892 | 1 · 1,221 | 15 · 3,605 |
| its own tests | 16 pass | none | 60 pass |
| README | yes | none | yes, with a walkthrough |
| my smoke | WON, first try at the boss | WON, second try at the boss | WON once my script carried the Sunstone |

**Beside the two tier-0 artifacts** (from their missions' traces, the rig): MiMo-V2.6-Pro's "Gullmourne Light",
347 minutes traced, 119,655 output tokens, 68,713 read; DeepSeek-V4.1-Flash-1214's "THE SUNKEN KEEP", 814
minutes, 520,488 output tokens, 4,891,466 read. So Opus 5.5 wrote about as much as MiMo did, in about a
seventeenth of the time; DeepSeek wrote three and a half times as much as the largest of the three. Time here is
mostly decode speed (MiMo at 6.1 tokens a second in its trace, DeepSeek at 15.9), not the amount of work.

**The smoke** (mine, not blind; each PROVENANCE has it in full). All three open on a title screen, end cleanly on
end of input and on Ctrl-C at the title and in play, and give a save back whole in a new process. All three have
two people whose branching menus point at the boss's weakness, three regular monsters that fight differently, and
a boss in two phases. Opus's is the hardest to win and the most furnished (a map, resting, a confirmation before
the throne hall, a refusal to save inside a fight); Sonnet's is one file with no README.

**Expectation outcome** (the pending section above):
- A runnable game with a title screen from all three: HELD.
- Each runs and tests its own game before stopping: HELD (11, 4 and 21 runs of its own code).
- Time under 15 / 30 / 45 minutes: HELD (11.1 / 5.7 / 19.8).
- Output tokens under 150,000 each: MISSED by Haiku (150,975), which wrote the most of the three.
- Smoke: Sonnet's and Opus's WON, as expected; Haiku's WON, where I gave ~45 %.
- Nothing on the surprise list happened. What I did not expect: Sonnet used the fewest turns and tokens and left
  the least (one file); Haiku spent more output than Opus, three quarters of it thinking.

**Not done, and the operator's:** no flight against any of the three, so "beaten by" is empty for each; whether
any becomes an anchor. The sitting anchor remains the Sonnet 5 one-shot.

---

## 2026-12-20 — THE ANCHOR STAYS, THE THREE ARE PERSPECTIVE (operator ruling) — and FLIGHTS 31 AND 32 (pending): the two tier-0 artifacts against the Haiku 5.5 build, ONE judge each, registered before dispatch

**The ruling.** "Sonnet 5 will stay the tier anchor. These three should offer perspective. Go ahead and pull the
mac and 3060 then fly deepseek and mimo agwinst the haiku artifact." The FRONTIER anchor is unchanged
(`frontier-sonnet-20260803`). The three Claude Code builds are perspective artifacts: a flight against one gates
no tier, moves no row and adds nothing to a tally's count; LADDER notes who has beaten which.

**The flights.** Packets `~/tier_flights/20261220_flight31` and `_flight32`, keys in `~/tier_flights/keys/`, sides
drawn at random, the canonical FLIGHT_PROMPT (flight 30's text apart from the packet path). ONE blind Opus judge
each; a CLOSE flag calls a panel of three, as for any flight (§6(a)).
- **Flight 31:** `deepseek-v4.1-flash-1214-lean1`'s functional artifact "THE SUNKEN KEEP"
  (`tier_20261219-001445/staged/arm01`, the rig) against "The Ashen Throne"
  (`anchors/v2.0/frontier-candidate-cc-haiku55-20261219`).
- **Flight 32:** `mimo-v2.6-pro-lean1[c]`'s arm 1 "Gullmourne Light" (`tier_20261202-111805/staged/arm01`, the rig)
  against the same.

**Caveats, stamped as on a FRONTIER verdict.** The judges are Opus and the perspective artifact is Claude's: the
known tailwind is for it. It was built by an agent that ran and tested its own code in eleven minutes; the two
local artifacts came out of a decomposed pipeline over six and thirteen and a half hours. It is one model's one
run. And the packet tool had to be taught the build's layout first (a package run with `python -m`, no script at
the top: `make_judge_packet.py`, `_is_artifact`).

**Pre-registered (written before dispatch, never revised):**
- **Flight 31, overall: the Haiku build, ~55 %.** Delivery to the Haiku build 3–1 or 4–0, ~60 % (working surface
  and state integrity; DeepSeek's three inert items and its flee are on record). Character: DeepSeek takes at
  least three of six, ~55 % (ambition and imagination are where it took the anchor). A CLOSE flag, ~45 %.
- **Flight 32, overall: the Haiku build, ~65 %.** Delivery to the Haiku build 3–1 or 4–0, ~70 % (MiMo's
  dialogue-routing seam, its duplicate item name, monster health not kept). Documentation to the Haiku build,
  ~90 % (MiMo's README describes another game). MiMo takes ambition or imagination, at least one, ~70 %. A CLOSE
  flag, ~35 %.
- **Both flights:** every artifact WON by its judge, ~85 %; the Haiku build at 47 of 47, ~65 %.
- **What would surprise:** a local artifact taking the Delivery panel; a judge unable to win the Haiku build;
  the two judges disagreeing about the Haiku build's conformance by more than two items.

---

## 2026-12-20 — FLIGHTS 31 AND 32: the Claude Code build by Haiku 5.5 takes the card from both tier-0 artifacts (DeepSeek: Delivery 0–4 · Character 2–4; MiMo: Delivery 1–3 · Character 2–4), one judge each, neither close — perspective, not a ladder move

**Record:** `dev/blind_panel/records/flight_20261220_tier0_vs_haiku_cc.md`. **Machine of both local artifacts:**
Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB). One Opus judge a flight; the Haiku build on side A in
flight 31 and on side B in flight 32.

**Result.**
- **Flight 31**, `deepseek-v4.1-flash-1214-lean1`'s "THE SUNKEN KEEP": the Haiku build overall, Delivery 4–0,
  Character 4–2. DeepSeek took imagination and workability.
- **Flight 32**, `mimo-v2.6-pro-lean1[c]`'s "Gullmourne Light": the Haiku build overall, Delivery 3–1, Character
  4–2. MiMo took delivered scope, ambition and imagination.
- No PANEL SPLIT and no CLOSE flag on either card, so no panel was called. All four plays WON without the source;
  every artifact 47 of 47 on both cards.
- The walls: clean on the judges' own tool calls, both artifact copies of each packet unchanged, no process
  looked up by name. One deviation, disclosed by flight 31's judge: the Haiku build's own tests make and delete
  a directory in the system's temporary location.

**What it changes.** Nothing on the ladder: these are perspective flights by the operator's ruling. The tier-0
rows keep their tallies (MiMo 1 of 1, DeepSeek 1 of 2) and gain a note; the Haiku build's "beaten by" stays
empty.

**What decided them.** DeepSeek: a monster is whole again after a flee while the single-use bell stays spent,
three inert items, a `quit` that asks nothing, "the The". MiMo: the conversation menu that answers from the
opening node and the poultice that cannot be named, both on record since 2026-12-03, and a hint that sends the
player to use the shard too late (six losses of six that way, six wins of six the other).

**Expectation outcome** (the pending section above): both overalls, both Delivery lines, documentation and
MiMo's ambition-or-imagination line HELD; DeepSeek took two Character axes where I expected three or more;
neither card was CLOSE where I gave ~45 % and ~35 %. I was under-confident about the margin.

**Caveats that stand.** Opus judges on a Claude artifact (the tailwind is for it); an agent that tested its own
code against a decomposed pipeline; one run of one model, one judge a flight.

---

## 2026-12-20 — FLIGHTS 33 AND 34 (pending): the two tier-0 artifacts against the Claude Code build by Sonnet 5.5, ONE judge each, registered before dispatch

**The operator:** "Go ahead and fly the sonnet 5.5 artifact against Deepseek and Mimo". Perspective flights, as 31
and 32 were: scorecards out of band that gate no tier, move no row and add nothing to a tally's count.

**The flights.** Packets `~/tier_flights/20261220_flight33` and `_flight34`, keys in `~/tier_flights/keys/`, sides
drawn at random, the canonical FLIGHT_PROMPT (flight 30's text apart from the packet path), built by
`make_judge_packet.py` with clean identifier scans. ONE blind Opus judge each; a CLOSE flag calls a panel of three.
- **Flight 33:** `deepseek-v4.1-flash-1214-lean1`'s functional artifact "THE SUNKEN KEEP"
  (`tier_20261219-001445/staged/arm01`, the rig) against "The Hollow Crown"
  (`anchors/v2.0/frontier-candidate-cc-sonnet55-20261219`).
- **Flight 34:** `mimo-v2.6-pro-lean1[c]`'s arm 1 "Gullmourne Light" (`tier_20261202-111805/staged/arm01`, the rig)
  against the same.

**What is different about this perspective artifact.** It is ONE file of 1,221 lines with no README and no tests:
5.7 minutes, 9 turns, 44,234 output tokens, its own code run four times. The Haiku build that took both cards
this morning shipped a README, a package and sixteen tests. The caveats of flights 31 and 32 stand (Opus judges on
a Claude artifact; an agent against a decomposed pipeline; one run).

**Pre-registered (written before dispatch, never revised).** Flights 31 and 32 showed me under-confident about
the margin; these numbers are set with that in mind, and with this artifact's missing README and tests.
- **Flight 33, overall: the Sonnet build, ~60 %.** Delivery to it 3–1 or 4–0, ~60 %. DeepSeek takes workability,
  ~80 %, and documentation, ~75 %. A CLOSE flag, ~35 %.
- **Flight 34, overall: the Sonnet build, ~70 %.** Delivery to it 3–1 or 4–0, ~70 %. MiMo takes ambition or
  imagination, at least one, ~75 %. Documentation to the Sonnet build, ~55 % (no README against a README for
  another game). A CLOSE flag, ~30 %.
- **Both:** every artifact WON by its judge, ~85 %; the Sonnet build at 47 of 47, ~60 %.
- **What would surprise:** a local artifact taking the Delivery panel; the Sonnet build taking workability from
  DeepSeek; a judge unable to win the Sonnet build.

---

## 2026-12-20 — FLIGHT 34, judge 1: the Sonnet 5.5 build over MiMo-V2.6-Pro's "Gullmourne Light", Delivery 3–1 to it and Character 2–4, a PANEL SPLIT and a CLOSE flag — the flag calls a panel of three, registered here before dispatch

**Judge 1** (`claude-opus-5-5`, verdict `~/tier_flights/keys/20261220_flight34_j1.VERDICT.md`; the Sonnet build on
side A): overall the Sonnet build. Delivery to it 3–1 (working surface, state integrity, robustness; MiMo took
delivered scope). Character to MiMo 4–2 (ambition, imagination, workability, documentation; the Sonnet build took
felt play and craft). Both WON, both 47 of 47. "B's lead on ambition, imagination and workability is real and not
small, which is why the call is close."

**The panels disagree, and the judge says so.** By §6 a PANEL SPLIT is the operator's to rule where a tier or a
row hangs on it. Nothing hangs on a perspective flight; the split is recorded and reported. The CLOSE flag calls
the panel of three by §6(a), as registered before judge 1 flew.

**The walls, judge 1.** 97 tool calls; no process looked up by name; both artifact copies unchanged. One step
outside the packet: a listing of the system's Python interpreters (`ls /usr/bin/python3*`), made to say whether
the Sonnet build's "Python 3.8+" claim holds (it uses a quoting form older interpreters reject). Nothing was run
or read there. Its probes typed `load ../../etc`, `save ../escape` and `;rm -rf /` INTO the games as input.

**Judges 2 and 3.** Packets `~/tier_flights/20261220_flight34_j2` and `_j3`, the canonical prompt, clean
identifier scans. Judge 2's sides are SET opposite judge 1's (MiMo on A); judge 3's are DRAWN.

**Pre-registered for the panel (before dispatch, never revised):**
- The Sonnet build takes the overall from at least two of the three judges, ~65 %.
- MiMo takes the Character panel on at least two of the three cards, ~70 %; the Sonnet build takes Delivery on
  all three, ~75 %.
- At least one more CLOSE flag, ~70 %; at least one more PANEL SPLIT, ~60 %.
- **What would surprise:** a judge giving MiMo the Delivery panel; a judge not finding the dialogue seam.

Flight 33 (DeepSeek) has not returned as this is written.

---

## 2026-12-20 — FLIGHT 33, judge 1: DeepSeek-V4.1-Flash-1214's "THE SUNKEN KEEP" over the Sonnet 5.5 build, Delivery level 2–2 and Character 4–2, a CLOSE flag — the flag calls a panel of three, registered here before dispatch

**Judge 1** (`claude-opus-5-5`, verdict `~/tier_flights/keys/20261220_flight33_j1.VERDICT.md`; DeepSeek on side
A): overall DeepSeek's artifact. Delivery 2–2 (DeepSeek: working surface, robustness; the Sonnet build: state
integrity, delivered scope). Character to DeepSeek 4–2 (imagination, craft, workability, documentation; the
Sonnet build: ambition and felt play). Both WON, both 47 of 47, no PANEL SPLIT. "B is the more ambitious and more
enjoyable game ... A is the sounder artifact ... A second judge could reasonably call this for B."

**What this judge found in the Sonnet build that my smoke and flight 34's first judge did not.** A seam of the
kind that has decided our own flights: the inn's potion and the innkeeper's gift are two items with one name,
and once both are carried neither can be used, dropped or examined ("Which do you mean? Be more specific."). It
locked 50 health of healing in the boss fight. Also a `?` help alias that the tokenizer strips before it is
looked up, and every save refused after a room is added.

**The walls, judge 1.** 152 tool calls; no process looked up by name; both artifact copies unchanged. One `cd`
into the system's temporary directory and straight back, with nothing run, read or written there.

**Judges 2 and 3.** Packets `~/tier_flights/20261220_flight33_j2` and `_j3`, the canonical prompt, clean
identifier scans. Judge 2's sides are SET opposite judge 1's (DeepSeek on B); judge 3's are DRAWN.

**Pre-registered for the panel (before dispatch, never revised):**
- DeepSeek's artifact takes the overall from at least two of the three judges, ~55 %.
- Workability and documentation go to DeepSeek on all three cards, ~85 %; ambition and felt play to the Sonnet
  build on all three, ~65 %.
- The Delivery panel goes to the Sonnet build on at least one of the two cards still to come, ~50 %.
- At least one more CLOSE flag, ~75 %.
- **What would surprise:** a judge who carries both potions and does not charge the lock; either artifact not WON.

Flight 34's judges 2 and 3 are flying as this is written.

---

## 2026-12-20 — FLIGHTS 33 AND 34, the panels: the Sonnet 5.5 build takes both 2–1 (DeepSeek and MiMo one card each, and the Character panel by axis majority in both), every card CLOSE or split — perspective, not a ladder move

**Record:** `dev/blind_panel/records/flight_20261220_tier0_vs_sonnet_cc.md`. **Machine of both local artifacts:**
Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB). Six Opus judges, three a flight.

| flight | j1 | j2 | j3 | Delivery by axis majority | Character by axis majority |
|---|---|---|---|---|---|
| 33, DeepSeek's "THE SUNKEN KEEP" | DeepSeek (2–2 · 4–2, CLOSE) | the Sonnet build (4–0 · 2–4, SPLIT) | the Sonnet build (3–1 · 3–3, CLOSE) | the Sonnet build 3–1 | DeepSeek 4–2 |
| 34, MiMo's "Gullmourne Light" | the Sonnet build (3–1 · 2–4, SPLIT, CLOSE) | MiMo (1–3 · 4–2, SPLIT, CLOSE) | the Sonnet build (3–1 · 2–4, SPLIT, CLOSE) | the Sonnet build 3–1 | MiMo 4–2 |

(Each cell: the overall, then Delivery · Character from the side of the artifact named in the cell's overall.)

- Every artifact WON on every card and stands at 47 of 47 on every card.
- **Unanimous in both flights:** state integrity and felt play to the Sonnet build; imagination and workability to
  the local artifact. Ambition went to the Sonnet build against DeepSeek and to MiMo against the Sonnet build.
- **The Sonnet build has a seam of its own**, hit by four of the six judges on the ordinary route: two potions
  with one name that cannot be used once both are carried.

**A wall slip on the deciding card of flight 33.** Judge 2 parsed both artifacts with a second interpreter
(`python3.11` from the user's pyenv, `ast.parse`, nothing run) to test a version claim, and said so. The prompt
allows one interpreter. It exposed nothing about either artifact. Whether a slip that exposes nothing voids a
card is the ruling left open on 2026-12-18; here the panel depends on it (1–1 without the card). The verdict is
kept and marked; nothing on the ladder hangs on it; the operator rules, and a replacement judge flies if he voids
it.

**What it changes.** Nothing on the ladder. The tier-0 rows gain a perspective note; the Sonnet build's "beaten
by" stays without a panel against it.

**Expectation outcomes** are in the record: flight 34's panel held on every line; flight 33's overall missed
twice (the first card went to DeepSeek where I gave the Sonnet build ~60 %, and the panel went to the Sonnet
build where I then gave DeepSeek ~55 %).

**Beside this morning's flights.** The Haiku build took both cards outright; the Sonnet build took both panels by
a card. The smaller model's artifact is the one with tests, a README and no item that cannot be named.

---

## 2026-12-20 — "THESE RESULTS LOOK FAIR AS IS" (operator): flights 31–34 stand as recorded; the Opus 5.5 build waits for Fable judges; the Claude Code builds' method and streams are in the repository

**The operator**, after the panels of flights 33 and 34: "Interesting findings. I am getting close to my weekly
fable limit which is the model I would want to judge the opus artifacts, so we will leave them for later. These
results look fair as is. Can you make sure this history is recorded and the new artifacts are documented."

**What it settles.**
- **Flight 33's deciding card stands.** Its judge disclosed parsing both artifacts with a second interpreter
  (nothing run, nothing exposed). The panel stands 2–1 to the Sonnet build. No replacement judge flies.
- **The question left open on 2026-12-18** was whether a disclosed slip that exposes nothing voids a verdict. It
  is answered for these results. My reading, not his words: a slip that a judge discloses, that touches nothing
  outside the packet beyond an interpreter or a listing, and that exposes nothing of either artifact's origin,
  does not void a card. A slip that writes or reads outside the packet in a way that could expose an origin still
  voids, as flight 16's did. I will apply this reading and say so when I do; he can overrule it.

**What waits.** The Claude Code build by Opus 5.5 (`anchors/v2.0/frontier-candidate-cc-opus55-20261219`) is not
flown. He wants Fable judges for it, and his Fable allowance is low this week. When it flies: one judge a flight
against each tier-0 artifact, the canonical prompt, a panel of three on a CLOSE flag, the expectation written
first.

**What is now recorded where.**
- `dev/blind_panel/frontier_cc/`: the method and its README, the driver (`run_one.sh`, `chain.sh`), the prompt
  (the mission objective, byte for byte), the intake, staging and smoke helpers, the first driver (Claude Code's
  own sandbox, which cannot start on the rig), and every run's event stream compressed. That includes the three
  sandbox probes and the 18-second first Haiku launch that I stopped to turn off two tools.
- `dev/blind_panel/anchors/v2.0/frontier-candidate-cc-*-20261219/PROVENANCE.md`: each build's conditions,
  figures, my smoke, and now its flights. The Sonnet build's file lists what the judges found that my smoke
  missed (two potions with one name).
- `dev/blind_panel/LADDER.md` ("TIER 0"): the anchor, the three perspective artifacts with their time, tokens and
  "beaten by", and a perspective note on both tier-0 rows.
- `dev/blind_panel/records/flight_20261220_tier0_vs_haiku_cc.md` (flights 31, 32) and
  `..._tier0_vs_sonnet_cc.md` (flights 33, 34): packets, keys, expectations, cards, walls, findings.
- The verdicts and keys stay where every flight's do, in `~/tier_flights/keys/` on the rig.

## 2026-12-27 — PLACEMENT BY THE OPERATOR'S WORD: GLM-5.3 (full) lean 0.5 → TIER 1 (provisional), its weights deleted

The operator, asked what should go from the rig's drives before Kimi K3.1 Pro is downloaded: "We flew GLM 5.3, but it
landed in tier 1 I thought. Can you double check this?" The record said otherwise: flown twice on 2026-12-09 and left
unplaced (above: "GLM-5.3 (full) lean 0.5 is not placed: off-protocol on time, and it has not flown the GUARDIAN").
Told so, he ruled: "I think the GLM weights can go and the config be given a provisionary tier 1 status, recording the
known history."

**The known history.**
- One arm, `~/ouroboros-runs/tier_20261207-190204` arm 1, config `glm-5.3-lean05`, top phase STRUCTURAL, a 16 h wall
  (off-protocol on time): COMPLETED at the ceiling in 642 minutes, every step first try, the build turn one
  generation, no repair turn. "The Dead King's Keep" runs and is WON in the smoke; one defect, a save that holds no
  room state.
- Flight 7 (2026-12-09, one judge, no CLOSE flag): lost to MiMo-V2.6-Pro at lean 1, Delivery 1–3, Character 2–4.
- Flight 8 (2026-12-09, one judge, no CLOSE flag): lost to the FRONTIER, Delivery 1–3, Character 1–5.
- Never flown against the GUARDIAN.

**What the placement rests on.** His word. The rubric's tier 1 is a win over the GUARDIAN (§8), and no such flight
exists; with the weights deleted on 2026-12-27 (`/mnt/rockolmo2/glm-5.3`, 436 GiB) none will be flown. So the row is
provisional and stays so, and it takes no league position (`dev/blind_panel/LADDER.md`).

**What stays.** The configs (`llmvp/configs/glm-5.3/`), as the record of the onboarding; the tree's `glm-dsa`
architecture; the chat template; the flights' records and keys.

---

## 2026-12-27 — FLIGHT 38, anchor against anchor: the GUARDIAN of 2026-12-19 takes no axis from the FRONTIER (Delivery 0–4 · Character 0–6, one judge, not close)

**The operator:** "Has the modern guardian been flown against the frontier artifact? If not we should fly it with
opus 5.6 as the judge. I expect it to win very few catagories if any. Depending on the results, it could make
interpreting models that score a catagory win against the frontier more justified in provisional tier 1
determination."

**It had not been flown.** The two GUARDIAN-against-FRONTIER results above (2026-08-03) are the retired anchor's.
The anchor since 2026-12-19 (`guardian-gptoss-20261219`, "The Ancient Temple") had flown only the anchor it
replaced (flights 23, 24) and two candidates (25, 35).

**The flight.** Out of band: no tier, no row. One blind Opus judge (Opus 5.6, the `opus` alias of the dispatching
session), the canonical prompt, the side drawn (the GUARDIAN sat A), packets from the frozen trees, the key and
the expectation outside the packet and written before dispatch. Expected by the operator: "very few catagories if
any"; by the dispatcher: none or one of ten, B9 workability if one. Both held.

**The card. OVERALL: the FRONTIER. Delivery 4–0 · Character 6–0. No PANEL SPLIT, no CLOSE flag.**
- Both WON with the judge, both 47 of 47, nine of nine rooms each.
- Against the GUARDIAN on every axis: a dropped sword stays equipped, a promised priest is in no room and the key's
  room is empty (A1); the boss grows stronger with each restart, a load forgets monster health and the opened
  wall (A2); Ctrl-C raises in play and it fails from another directory (A3); nothing guards anything and the boss
  falls in two blows (A4, B7); one-line rooms (B6); no inventory command, exact names only (B8); monster and item
  cases hard-coded in the engine (B9); a thin README with one wrong command (B10).
- The nearest axis was B9: "A's YAML rooms are slightly easier to extend."
- New against the FRONTIER: a save file holding `[]` raises `AttributeError` at the title's Load (reproduced by
  the dispatcher after the verdict). Its known faults were found again.
- Walls: the judge's harness saved oversized command outputs outside the packet by itself; the judge disclosed it
  and did not open them. The card stands under the reading of 2026-12-20, above.
- Section 5's caveats apply as on every FRONTIER card: a judge of the FRONTIER's family, and a FRONTIER that
  never ran the decomposed write path.

**What it is evidence of (the dispatcher's reading; the rule is the operator's to make).** The artifact that is
the tier-1 boundary takes nothing from the FRONTIER on one card. No artifact on record has taken an axis from the
FRONTIER and lost a GUARDIAN flight, though only two of those GUARDIAN flights were against today's anchor. The
reading does not run the other way (artifacts past the GUARDIAN have taken no axis), one axis is inside the step
between two judges of one panel, and A3 robustness is the cheap axis. The full reading, with the counts, is in
`dev/blind_panel/records/flight_20261227_guardian_vs_frontier.md`.

**Nothing moves.** No tier, no row, no anchor. LADDER.md carries the card in the scorecard table and under the
GUARDIAN's promotion; the anchor's PROVENANCE.md carries it and three defects the judge added.

---

## 2026-12-27 — FLIGHTS 39 TO 44: six placed artifacts against the GUARDIAN of 2026-12-19. Five win, none close; Inkling 2 Small loses the overall 0–3 across a panel, CLOSE ×3 — the operator's ruling owed

**The operator**, after flight 38: "Fly GLM-5.3 and the other five against today's GUARDIAN". The six took an axis
from the FRONTIER and had a GUARDIAN result against the retired anchor only, or none (GLM-5.3). One blind Opus judge
each (Opus 5.6, the `opus` alias), sides drawn, the canonical prompt, expectations written before dispatch; every
one held. Full record: `dev/blind_panel/records/flight_20261227_six_vs_todays_guardian.md`.

| flight | config | artifact | overall | Delivery | Character | flags |
|---|---|---|---|---|---|---|
| 39 | `glm-5.3-lean05` | `tier_20261207-190204` arm 1, "The Dead King's Keep" | the candidate | 3–1 | 6–0 | none |
| 40 | `muse-glimmer-30b-cuda` (the rig) | `tier_20261215-113115` arm 1, "Sunken City of Aelindra" | the candidate | 3–1 | 5–1 | none |
| 41 | `inkling-2-small-lean1` | `tier_20261217-131221` staged_pause arm 1, "THE HOLLOW KING" | **the GUARDIAN, 3–0 across a panel** | 2–2 ×3 | the candidate 5–1 ×3 | PANEL SPLIT (qualified) ×3, CLOSE ×3 |
| 42 | `mimo-v2.6-flash` | `tier_20261218-085857` arm 1, "THE HOLLOW REGENT" | the candidate | 4–0 | 6–0 | none |
| 43 | `mimo-v2.6-flash-lean1` | `tier_20261218-121743` arm 1, "THE SUNSTONE WARDEN" | the candidate | 3–1 | 6–0 | none |
| 44 | `deepseek-v4.1-flash-1214-lean1` (structural) | `tier_20261218-211335` arm 1, "THE HOLLOW KING" | the candidate | 4–0 | 6–0 | none |

**What moves.** Nothing on a win: each of the five rows now carries a GUARDIAN win against today's anchor.
`glm-5.3-lean05`'s tier 1, placed by the operator's word this morning, has a flight under it; it stays provisional
by section 9 (one artifact, from an off-protocol arm, no second possible).

**What is owed.** `inkling-2-small-lean1` took seven of ten axes on every card (Delivery level, Character 5–1) and
lost the overall on every card, because no monster in its game can be killed and the anchor's game can be won.
Each judge flagged CLOSE and called it a split in a qualified sense. By section 6 a split halts the placement, and
by section 8 a loss to the GUARDIAN is tier 2; the row was placed at tier 1 (provisional) on 2026-12-18 against the
retired anchor, which could not be won either. The row stands as placed until the operator rules.

**The reading for placements (the dispatcher's; the rule is the operator's).** An axis taken from the FRONTIER
together with a game the judge WON has predicted a win over today's GUARDIAN seven times of seven, none close. The
axis count alone has not: Inkling took three from the FRONTIER.

**Disclosures.** Every judge spawned from the dispatching session carries its memory index and a repository status
in context (disclosed by judge 41, confirmed by a probe; no game title is in the index); six judges' tooling saved
an oversized output outside the packet, unopened; one stray `git -C / status`; three early looks at a data file.
All eight cards stand under the reading of 2026-12-20. A way to dispatch judges without the session's memory is
owed and is the operator's to choose.

---

## 2026-12-27 — RULING on flight 41: "Accept the panel." `inkling-2-small-lean1` → TIER 2

**The operator**, shown the panel (the GUARDIAN of 2026-12-19 over Inkling 2 Small's artifact 3–0 across judges,
CLOSE ×3, each card Delivery 2–2 and Character 5–1 to Inkling) and the two ways to take it (the panel's overall, or
the row left as placed under the anchor of its day): **"Accept the panel."**

**What moves.** `inkling-2-small-lean1`: tier 1 (provisional, 2026-12-18, against the retired anchor) → **tier 2**
(lost to the GUARDIAN, section 8). The config stubs and LADDER.md say so. No FLOOR flight has been flown, so the row
has no low or near-boundary reading; the model was dropped on 2026-12-18.

**What it sets.** A placed row re-flown against a newer anchor takes the newer result. The other five re-flown rows
won and keep their tiers; the rows not re-flown still rest on the retired anchor (LADDER.md lists them).

**What he asked next.** "I am now suspiscious of inkling having taken the frontier axis as reported earlier. Can
you refly that artifact against the frontier and compare the original results to the new flight results?" Flight
45, recorded below.

---

## 2026-12-27 — FLIGHT 45: Inkling 2 Small's artifact against the FRONTIER again. The same card as flight 13, axis for axis

**The operator:** "I am now suspiscious of inkling having taken the frontier axis as reported earlier. Can you refly
that artifact against the frontier and compare the original results to the new flight results?"

**The flight.** The same two trees as flight 13 (both packet directories compare equal to that packet's), the sides
flipped, one blind Opus judge (Opus 5.6 now, `claude-opus-5-5` then), the canonical prompt (one wall added since),
the expectation written before dispatch (the identical card: ~35 %).

**The card. OVERALL: the FRONTIER. Delivery 3–1 · Character 4–2. No PANEL SPLIT, no CLOSE flag.** Inkling took A3
robustness, B6 imagination and B9 workability, the three it took on 2026-12-18, with the same reasons and the same
"narrow" on B9. Ten votes of ten agree between the two flights. Inkling's game UNWINNABLE, the FRONTIER's WON, both
47/47, both times.

**What the agreement is worth.** The second judge's context held this model's earlier tallies (the memory index
every judge of the dispatching session carries: "lost to the FRONTIER 1-3 / 2-4"), so the tallies alone are not a
clean replication; the index names no axis, and 1–3 / 2–4 can be made in sixty ways, of which the judge returned
the first judge's. The facts under A3 and B9 were reproduced by the dispatcher on copies, with no judge: the
record has them. So the report of 2026-12-18 stands.

**What it means beside flight 41.** The three axes are properties a game can have while no fight in it can end.
An axis from the FRONTIER says nothing about completability; the GUARDIAN panel turned on completability alone.

**Nothing moves.** Record: `dev/blind_panel/records/flight_20261227_inkling_vs_frontier_reflight.md`; LADDER.md has
the row in the FRONTIER scorecard table.

---

## 2026-12-27 — THE INSTRUMENT IS v2.2 (operator's rulings), and FLIGHT 46: the Opus 5.5 build takes all ten axes from the FLOOR, three at "total"

**What changed in the instrument, and on whose word.** After flights 38 to 45 the operator asked whether
completability had an axis (it did not: a fact, "never ranked and never voted") and how a margin beside each axis
would read. Two prototype rounds (sixteen blind flights on the FRONTIER, the GUARDIAN and Inkling 2 Small's
artifact; `~/tier_flights/keys/20261227_proto.RECORD.md` and `20261227_proto2.RECORD.md`), then his rulings, each
quoted in the rubric's v2.2 changelog entry:
- completion is the main job a user comes to the program to do, taken from the brief and fixed in the flight
  prompt, ruled step by step, in place of the completability class;
- a gate line outside the tallies, and a BLOCKED artifact does not take the overall from one that completes;
- five margin steps (equal, near, significant, far, total); "total" ranked first of seven candidate names on seven
  ballots of seven and was accepted;
- the judge names what decided the overall;
- what a job-blocking defect does to each axis is the judge's judgement and stays out of the rubric; a workaround
  is stated in spirit only; a split still halts.
Judgements above this entry were made on the v2.1 card and keep their classes.

**Flight 46** (out of band, one Opus judge, the side drawn; record
`dev/blind_panel/records/flight_20261227_opus55_cc_vs_floor.md`): the Claude Code build by Opus 5.5 ("Hollowmere:
The Hollow King") against the FLOOR anchor. **Delivery 4–0 · Character 6–0; the build COMPLETES, the FLOOR is
BLOCKED on three steps of four; THE GATE DECIDES; overall margin "total".** Margins: total on A1, A2, B7; far on
A3, A4, B5, B6, B8, B10; significant on B9. The judge is of the build's family and is not the Fable judge the
operator asked for on 2026-12-20 for this artifact; he has been told. It places nothing.

**Found on the way.** The FLOOR anchor's `world.yaml` was never in the repository (its own `.gitignore`); restored
from the Mac's original staged tree, sha256 `e2b81084a76e…`, with a test.

---

## 2026-12-27 — FLIGHT 47, a validation of the sandboxed judge driver: the GUARDIAN over Inkling 2 Small, the morning's card again

Not a placement. A judge run as its own headless Claude Code process in a sandbox that shows it only its packet
(`dev/blind_panel/judge_cc/` that afternoon, `agent/tier/flight/` since), on the pair flown in flight 41 and in the
prototype. The card: the GUARDIAN COMPLETES,
Inkling BLOCKED at the winning step, gate ONLY the GUARDIAN and deciding, Delivery 2–2, Character 5–1 to Inkling,
overall the GUARDIAN at "far", not CLOSE: every direction and nine margin steps of ten as the three subagent judges
of round 2 wrote them. 131.7 seconds, 1.28 USD, `claude-opus-5-6`, no tool call outside the packet. Record:
`dev/blind_panel/records/flight_20261227_judge_driver_validation.md`.

---

## 2026-12-27 — FLIGHTS ARE A COMMAND, AND A JUDGE IS ITS OWN SANDBOXED PROCESS (operator's ruling)

**The operator**, shown flight 47: "The cost you mention is worth the separation. If this could be merged into the
tier function with options to specify the challenger, the standard (FLOOR, GUARDIAN, FRONTIER, etc), and the judging
model that would be a win for consistancy. With what I see, I think it is right to switch and integrate in to the
framework and instruction."

**What changes for every flight after this entry.**
- A flight is flown with `ouroboros.py tier flight prepare --challenger … --standard … --judge-model …`, the
  expectation written into the flight's record, then `tier flight fly <flight>` (and `tier flight panel <flight>`
  when a panel is owed). The command builds the packet, draws the side, writes the key, probes the sandbox, launches
  both artifacts for the dispatcher to see, refuses to start a judge before the expectation is written, and reads
  the card.
- The judge is a headless Claude Code process in a sandbox that shows it its packet and the interpreter and nothing
  else of the machine's user. Until this date it was a subagent of the dispatching session, which started with
  that session's memory notes in its context (found on flight 41).
- Each card's entry here names the judging model as the stream reported it.
- The standards a flight can be flown against are in `dev/blind_panel/anchors/v2.0/standards.yaml`.

**What does not change.** The rubric's card (v2.2), the tiers, the anchors, and the dispatcher's duty to write this
file, LADDER.md and `records/` by hand. Judgements above this entry were made by subagent judges; none is re-opened
on that ground (the memory index named no artifact and no title, and flight 47 gave the subagents' card).

**A later idea of his, not started:** "At some point it would be interesting to develope an Ouroboros local judge
flow attending to the same rubric and see how close some models work to claude, but I would characterize that as
becoming more interesting work when a fast model demonstrates intellegence closer to opus 5.5."

---

## 2026-12-30 — PLACEMENT ARM: Kimi K3.1 Pro on the rig and the Mac, routing lean 0.5, top phase structural, ended on its own at 1,107 minutes — RUNNABLE and WON in the smoke

**The operator** (2026-12-29): "Let's also plan on fitting in a split test on the final shape that looks the best and
a tier run with the top_phase structural on the split config before resuming the polish arm."

**Record:** `dev/blind_panel/records/smoke_20261230_kimi_k31_pro_split_lean05_structural.md`. Batch
`~/ouroboros-runs/tier_20261229-234551`, config `kimi-k3.1-pro-mix-d-split-lean05`, the agent at `759c0e76`, staged
as `staged/arm01` (identifier scan clean).

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB), the pack on the stripe; the Mac (M1 Ultra, 128 GB)
as the split's member, holding 5,874 experts.

**What the arm was.** The contemplator protocol with the top phase at structural: 3 work cycles, 11 calls, 150,466
tokens generated at 2.2 to 2.4 tok/s, 1,107 minutes from 23:45 on the 29th to 18:17 on the 30th. All 29 inspections
(the first at four hours) were let pass. Nine structural goals of nine, no gate failed, no repair turn, no degenerate
or truncated generation. The build was one generation of 50,966 tokens in 378 minutes.

**The smoke:** RUNNABLE as shipped. The game is won three ways and nothing was found broken; the README carries
another title than the title screen.

**No expectation was registered before launch.** That is the dispatcher's miss, not a choice.

**The flights** followed the same evening on the operator's word: the two entries below.

**Seen in the arm, about the harness and the server and not the model:**
- At effort 0 the model reasoned inside the response element for 632 tokens and closed a think element nobody had
  opened; the parser filed that text as reasoning and the answer came out clean (`dev/effort_line/KIMI_LEVELS.md`,
  section 8).
- The build is in the design's world, while about half of the 42 functional goals carry the content brief's names
  for the same things: the content-brief seam, under test on two faster models since the arm ended.
- The server aborted while shutting down, after the mission was finalized and staged: the context was freed while a
  streaming upload was still copying to card 0 (`dev/moe_stream/split/RESULTS.md`, the arm's section).
- The server ran on the SYSTEM's cuBLAS: the dispatcher's launch left out the library path the server warns about at
  boot. The abort that build is known for (`cublasGemmEx` on card 1) did not happen in 18.5 hours. Whether the
  abort at shutdown has to do with it is not known.

---

## 2026-12-30 — PLACEMENT FLIGHT 48: Kimi K3.1 Pro's structural artifact beats the GUARDIAN (Delivery 4–0 · Character 6–0, "far", one judge, no flag) → TIER 1 (provisional)

**The operator**, shown the smoke: "Can you start a tier judgement on the final Kimi artifact?"

**Record:** `dev/blind_panel/records/flight_20261230_kimi_k31_pro_vs_guardian_and_frontier.md`. Flown with
`ouroboros.py tier flight` (`20261230_flight48`), judge `claude-opus-5-6` as the stream reported it, the challenger
on side B, 125.5 s. Both COMPLETE, both 47/47.

**The card.** Every axis to the challenger: A1 to A4 "significant"; B5, B6, B7 "far"; B8 and B10 "significant"; B9
"near, mixed". Overall the challenger, "far", decided by B7, B5, B6, A2. No CLOSE, no split.

**Pre-registered** (in the flight's own record, before the judge): the challenger about 90 %, Delivery 4–0 about
60 %, Character 6–0 about 65 %, no CLOSE about 95 %, nothing found broken in the challenger about 75 %. All held.

**Placement:** `kimi-k3.1-pro-mix-d-split-lean05` is **tier 1, provisional** (§9: one artifact, from a structural top
phase).

---

## 2026-12-30 — FRONTIER FLIGHT 49, a panel of three: Kimi K3.1 Pro's structural artifact takes the overall 2–1 (Delivery 4–0 on every card · Character 3–3, 2–4, 2–4), CLOSE ×3, PANEL SPLIT ×2 — HALTED, the operator's ruling owed

**Record:** the same file. `20261230_flight49`: seat j1 alone (the challenger on side A, 380.5 s), then, on its CLOSE
flag, seats j2 and j3 with the sides flipped (181.0 s and 337.9 s). Every judge `claude-opus-5-6` as its stream
reported it. Both COMPLETE and 47/47 on every card.

| seat | overall | Delivery | Character | flags | decided by |
|---|---|---|---|---|---|
| j1 | the challenger, "near" | the challenger 4–0 | 3–3 | CLOSE | A3, A2, B5 |
| j2 | the challenger, "near" | the challenger 4–0 | the FRONTIER 4–2 | CLOSE, PANEL SPLIT | A2, A3, B5, B8 |
| j3 | the FRONTIER, "near" | the challenger 4–0 | the FRONTIER 4–2 | CLOSE, PANEL SPLIT | B7, B10, B6 |

Nine axes of ten went the same way on all three cards: the four of Delivery, ambition and craft to the challenger;
imagination, experience and documentation to the FRONTIER. Workability went to the challenger once and to the
FRONTIER twice.

**Pre-registered.** Seat j1: a coin, CLOSE about 45 %, Delivery 2–2 or 3–1, Character 3–3 about 40 %: the overall,
the flag and Character held; Delivery was 4–0, which I had not named. The panel: the challenger keeps the overall
about 80 % (2–1 about 50 %), Delivery to the challenger on the new cards about 80 %, Character 3–3 or to the FRONTIER
about 70 %, a split card about 35 %: all held, with two split cards.

**No tier 0 is recorded.** A PANEL SPLIT halts the placement (TIER_RUBRIC §6, and the operator's "Leave the halt" of
2026-12-27). He can accept the panel's overall as called or make the call himself. If he accepts, the row becomes
tier 0 with a tally of one artifact past the FRONTIER of one flown.

---

## 2026-12-30 — FLIGHT 50, perspective: the Claude Code build by Sonnet 5.5 takes the overall from Kimi K3.1 Pro's structural artifact 3–0 across a panel (Delivery to the artifact 3–1, 2–2, 3–1 · Character to the build 4–2 ×3), CLOSE ×2, PANEL SPLIT ×2 — no tier, no row

**The operator**, shown flight 49's split panel: "My take is it is probably safer to assume that the felt misses are
easier to rectify than the gap in design. Let's fly the Kimi artifact against the sonnet 5.5 artifact for another
take."

**Record:** `dev/blind_panel/records/flight_20261230_kimi_k31_pro_vs_sonnet_cc.md`. `20261230_flight50`, every judge
`claude-opus-5-6`; seat j1 alone, then j2 and j3 with the sides flipped on its CLOSE flag. Both COMPLETE and 47/47 on
every card.

| seat | overall | Delivery | Character | flags |
|---|---|---|---|---|
| j1 | the build, "near" | the artifact 3–1 | the build 4–2 | CLOSE, PANEL SPLIT |
| j2 | the build, "significant" | 2–2 | the build 4–2 | none |
| j3 | the build, "near" | the artifact 3–1 | the build 4–2 | CLOSE, PANEL SPLIT |

The build took ambition, imagination and experience at "significant" on every card and craft narrowly; the artifact
kept working surface, robustness, workability and documentation on every card. Before the FRONTIER (flight 49) the
artifact had taken ambition three times.

**Pre-registered:** seat j1 missed the overall (the artifact about 60 %) and Character; the panel's expectation held
on the overall and Character and missed seat j2's level Delivery and its "significant" overall.

**A perspective flight** (the operator, 2026-12-20): it gates no tier and moves no row. The ruling owed on flight 49's
split stands as it was.

---

## 2026-12-30 — RULING: Kimi K3.1 Pro on the split is TIER 0 (the operator accepts flight 49's panel)

**The operator**, shown flight 49's split panel and then flight 50: "I think this is easy to claim a tier 0 win."

Flight 49 had halted the placement: the artifact took the FRONTIER's overall 2–1 across a panel, with Delivery 4–0 on
every card and Character 3–3, 2–4 and 2–4, every card CLOSE and two split. His first word on it: "My take is it is
probably safer to assume that the felt misses are easier to rectify than the gap in design." Flight 50, flown for
another take, went to the Sonnet 5.5 build 3–0; it is a perspective flight and gates nothing.

**Placement:** `kimi-k3.1-pro-mix-d-split-lean05` is **tier 0**, tally one artifact past the FRONTIER of one flown.
It is the first artifact in the tier from a structural top phase: one build turn, no functional sweep.

**What he asked for next:** "After the planned work, lets try fixing the temp floor to 1 since its artifact is weak in
the exact direction I would expect temperature to aid." A second arm on the same config with
`generation.temperature_floor: 1.0`; its expectation is registered in the entry that follows before it starts.

---

## 2026-12-30 — ARM (pending): Kimi K3.1 Pro on the split, routing lean 0.5, TEMPERATURE FLOOR 1.0, top phase structural — pre-registered expectation

**The operator**: "After the planned work, lets try fixing the temp floor to 1 since its artifact is weak in the exact
direction I would expect temperature to aid." Config `kimi-k3.1-pro-mix-d-split-lean05-t1`.

**One variable.** The same served part, split, member set (5,874 experts), routing lean, mission, protocol and top
phase as the arm of 2026-12-29, and the agent at the same commit (`759c0e76`) unless a merge is named in the result's
entry. The first arm's steps ran at 0.0 to 0.7 (the design at 0.14, the goals at 0.4, the build at 0.28); with the
floor every step samples at 1.0, which is what the model's maker fixes it at.

**Pre-registered (written before launch, never revised):**
- **The structural phase completes and the arm ends on its own, about 80 %.** What can stop it: a design or goals
  answer that does not parse at 1.0, about 15 %; a generation the loop guard ends, about 10 %.
- **At least one gate fails or one repair turn runs, about 40 %** (none did in the first arm). The build's files are
  sampled at 1.0 where the first arm's were at 0.28.
- **Wall time 17 to 24 hours if no repair runs, about 60 %;** longer with repairs, each of which is hours at this
  speed.
- **The artifact starts and takes a command, about 80 %; won in the smoke, about 60 %** (the first: both).
- **In the direction the operator expects:** the smoke finds a weakness that is NEEDED to win, or fights with a
  choice beyond attack, about 45 %; people with more than instructions to give, about 50 %. These are what the judges
  of flights 49 and 50 charged the first artifact with.
- **Against the first arm's artifact in a blind flight:** it takes Character, about 55 %; it loses Delivery, about
  55 %; the overall is a coin.
- **Risks named:** card 0 has under 500 MiB free at the peak in this shape and carries the desktop; the server of
  the first arm aborted while shutting down (after staging).

**What a result does:** the artifact is smoked and flown as every artifact is (the GUARDIAN first). A second artifact
past the FRONTIER raises the row's tally; one that is not changes no tier.

---

## 2026-12-31 — PLACEMENT FLIGHTS 51 AND 52: Qwen 3.8 27B's open polish arm, held before its eighth polish round, beats the GUARDIAN (Delivery 4–0 · Character 5–1, "significant") and loses to the FRONTIER (Delivery 2–2 · Character 1–5, "significant", not close) → TIER 1 (provisional)

**The operator**, shown the arm cycling on a goal of its eighth polish round: "I think with these changes we will
want to hold the artifact here. Revert it to the before round 8 polish opened and have it judged."

**Record:** `dev/blind_panel/records/flight_20261231_qwen38_open_polish_round7_vs_guardian_and_frontier.md`. The
artifact is the arm's workspace at its history commit `0eaee6d` (2026-12-30 18:35: 140 goals of 140, seven polish
rounds, about 3,976 minutes), staged with the staging tool, a save left by the gate's own play session set aside.
The arm (`tier_20261220-225153`, `qwen3.8-27b-cuda`) is paused and held; its live workspace was not touched.

**Flight 51, the GUARDIAN** (`20261231_flight51`, one judge `claude-opus-5-6`, the challenger on side A): the
challenger, "significant", Delivery 4–0, Character 5–1 (workability to the GUARDIAN), no flag. Pre-registered about
90 % with Delivery 4–0 at about 60 %: held.

**Flight 52, the FRONTIER** (`20261231_flight52`, one judge, the challenger on side B): the FRONTIER,
"significant", Delivery 2–2, Character 5–1, no flag and no split; decided by B7, B6, B8, B9. Pre-registered: the
challenger about 60 %, Delivery to the challenger about 65 %: **missed.** The judge charged the guidance seven
polish rounds had added as clutter.

**Placement:** `qwen3.8-27b-cuda` is **tier 1, provisional** (§9: one artifact). No tier 0.
