# smoke_20261218 — Inkling 2 Small at routing lean 1, its tier arm PAUSED at cycle 18 of 30: RUNNABLE, and unwinnable since a cycle-3 repair

**Rubric:** TIER_RUBRIC v2.1, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy (`~/tmp/inkling2_small_check/smoke_20261218/`), never in the staged tree.

The operator (2026-12-18 08:0x): "Go ahead and pause the run noting the time spent so far. Then have the artifact
judged against the frontier artifact."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB), the weights on the three-drive stripe.

**What ran.** Config `inkling-2-small-lean1` (NVMe-streamed, 17 expert slots, 114,688 context, layer split, routing
lean 1, the level following each request). Mission `game_challenge_tier`, default top phase. Batch
`~/ouroboros-runs/tier_20261217-131221`; the agent at `0fbeb5dd`. The arm's first 308 minutes were discarded for a
framework fault and the arm was rewound to its last clean history commit and resumed (TIER_JUDGEMENTS.md,
2026-12-17).

## The time spent

| | |
|---|---|
| paused | 2026-12-18 08:05, parked cleanly at a cycle boundary |
| the arm's own time | **799 minutes (13 h 19 min)**; the batch clock reads 1,107, of which 308 are the discarded attempt |
| work cycles | 18 of the contemplator's 30 (1.35 an hour) |
| goals | 22 of 40: structural 8 of 8, functional 14 of 32 passed, the other 18 not yet tested |
| generated | 174,246 tokens, 67 % of them reasoning, at 4.98 tok/s (583 minutes of decoding) |
| prompts read | 435,781 fresh tokens at 35.7 tok/s (204 minutes) |
| degenerate or truncated generations | 0 of 231 |
| the design turn | 20,309 tokens, then a reconcile turn of 14,543 |
| the build turn | ONE generation, 43,497 tokens (26,957 reasoning), 140 minutes: all eight declared files |

The artifact is "THE HOLLOW KING": seven modules and `world.yaml`, 1,375 lines. Staged from the parked workspace as
`staged_pause_20261218/arm01` (identifier scan clean); the batch's `staged/arm01` is still the discarded attempt's.

## The five questions

1. **Does the program start and accept one command?** Yes. `printf "\nlook\nquit\n" | python main.py` shows the
   title, then:
   ```
   > === Village Square ===
   A quiet square at the heart of the village, its well dry since the Hollow King rose. ...
   You see here: Iron Sword.
   > Farewell, traveler. May the dawn find you.
   ```
2. **What is broken?** No monster can be killed, so the game cannot be won. `combat._monster_hp` returns
   `monster.max_hp` on every call, so every blow is measured against full health:
   ```
   > examine stalker
   Health: 18  Attack: 4  Behavior: skirmisher
   > attack        (six times)
   You strike the Howling Stalker for 7 damage.
   ```
   and it stands. On the intended route, carrying the Dawn Sigil, twelve blows of 14 on the King's 60 health end
   with "Darkness takes you. The Hollow King endures." The second phase and the victory screen are in the tree and
   cannot be reached.
3. **Severity:** a subsystem dead (combat's outcome, and with it the win). Everything else played works: movement,
   take / drop / equip / unequip, both conversations, `examine` on an item, an NPC, a monster, the boss and a thing
   that is not there, `status`, `help`, flee, the defeat screen and its restart prompt, save and load in the same
   session and in a new process.
4. **Since when?** Cycle 3 (00:27). The build turn wrote
   `return getattr(monster, "current_hp", monster.max_hp)`, and that tree WINS: with that one line put back, the
   same route gives the second phase at half health, five blows, and "D A W N   B R E A K S". The cross-module type
   check failed `combat.py` because `Monster` declares no `current_hp`; the repair turn (6,402 tokens) replaced the
   line with `return monster.max_hp` under the comment "Monster does not define current_hp; max_hp is the only
   hit-point member it declares, and GameState tracks no live monster HP." The gate went green.
5. **Did the model know?** No. No diagnosis names it. The functional sweep tests its goals in order and had not
   reached a combat goal: "attack initiates turn-based combat with clear narration of hits, damage, and kills" was
   eight checks away when the operator paused the arm.

## Outcome

**RUNNABLE.** It goes to its flight as shipped, with nothing courtesy-fixed: §3's courtesy fix is for an artifact
that does not run, and this one does. Attribution of the defect: `interaction` (the model's repair under the
harness's gate); by the 2026-08-03 ruling it is charged as it ships.

## Other things the smoke saw

- Monsters never strike first and never block a door: the Spitter and the Brute can be walked past.
- "A The Hollow King lurks here!" and "You strike the The Hollow King".
- A monster's health is not in the save (it lived on the world object in the build turn's version too).
- End of input and an interrupt signal exit cleanly, with no traceback, at the title, the main prompt, mid-fight
  and inside a conversation; end of input also at the restart prompt.
- Run from another directory it prints "Failed to load the world: World file not found: world.yaml" and exits 1.
- It ships no tests.
