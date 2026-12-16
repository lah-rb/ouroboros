# smoke_20261216 — Inkling 2 Mini's first tier arms, on the rig: an A/B of the reasoning head swap. Both arms fail the smoke (the game was never given an entry point): TIER 3 by §3, no blind flight

**Rubric:** TIER_RUBRIC v2.1. Stage 0 (the smoke, unblinded, by the model in the operator's chat session) decided
both arms; §3: "BROKEN, known and unaddressed (or never built) → TIER 3 ... No blind judging is spent." No judge
packet was built, no flight was flown, and the GUARDIAN was not flown.

The operator (2026-12-15): "Let's also schedule an A/B run on this box for Inkling (never tier judged before) with
the thinking head swap mechanics." On the drafter the same evening: "Validate first". Before the arms: "I am leaving
this in your best judgement for the night." This record was written that night; the operator had not read it.

**Machine:** Theseus-Wilhelm, 2x NVIDIA GeForce RTX 3090 (24 GiB), the form the runner wrote into both batches.

**What is compared.** One model (Inkling 2 Mini, `Inkling-2-Mini-APEX-I-Balanced.gguf`), one mission
(`game_challenge_tier`), one machine, the two arms run one after the other on 2026-12-16. Both: bundle
`upstream-b13358-slots` (llama.cpp upstream b13358 plus our slot-placement commit), two seats, layer split
[11.9, 13.1], the DFlash2 drafter (three drafted tokens while one stream writes). The agent's code is the same in
both trees (`git diff` over `agent/ tools/ flows/ missions/` is empty).
- **A**: the main checkout at `e5819b26`, config `inkling-2-mini-26b-a3-cuda`, 115,712 cells. On the restricted
  profile the head is always the default point's ("Thinking effort level: 0.9"); only the think gate follows a
  step's effort. Batch `~/ouroboros-runs/tier_20261216-020345`.
- **B**: worktree `~/Repos/ouroboros-inkling-b` at `876da709` (branch `inkling-head-swap`, an experiment, not in
  main), config `inkling-2-mini-26b-a3-cuda-swap` = A's config with `reasoning_head_swap: true`, 114,688 cells (at
  115,712 its pinned heads left the second card under the 1 GiB line). The level follows each step's effort:
  10 → "0.2", 50 → "0.7", 75 → "0.9", 100 → "0.99". Batch `~/ouroboros-runs/tier_20261216-040721`.

Plan, stop rule and expectations written before either arm ran: `~/tmp/editing_pass/gpu/iab/PLAN.md`.

## League: measured, not the stub's

Both configs carried `league: grinder`, an assumption from the decode speed (no arm had ever run). Both arms
therefore ran to the grinder's 2 h wall and were stopped at their first inspection, as the plan said. Their measured
rates, 13.3 and 11.1 cycles an hour, are a contemplator's (§2: under 20). A contemplator's budget is 30 work cycles,
so after the two-hour stops, and before any artifact was looked at for judging, both stubs were set to
`contemplator` and each arm was given its unspent cycles with `tier extend` (A 27 → 30, B 23 → 30). The two-hour
artifacts are kept in `~/tmp/editing_pass/gpu/iab/at_2h/`.

## How the arms ended

| | A (default head) | B (the level follows the effort) |
|---|---|---|
| at the 2 h stop | 27 cycles, 122 min, goals 6 of 41, 9 files, 12 degenerate aborts | 23 cycles, 124 min, goals 6 of 35, 6 files, 11 degenerate aborts |
| at the 30-cycle cap | 142 min (12.7 cyc/h), goals 6 of 41, 9 files, 13 degenerate aborts | 170 min (10.6 cyc/h), goals 6 of 35, 6 files, 14 degenerate aborts |
| authored files | `models world parser combat saveload ui` (911 lines), `README.md`, `pyproject.toml`, `.gitignore` | `models parser state dialogue combat loader` (764 lines) |
| every authored module imports | yes, 6 of 6 | yes, 6 of 6 |
| `engine.py`, `main.py` | never written | never written (nor `world.json`) |
| tokens returned to the agent | 420,804, of them 95.6 % reasoning | 432,120, of them 95.8 % reasoning |
| inference calls: returned / returned nothing | 29 / 13 | 32 / 14 |
| wall inside calls that returned nothing | 53.9 min (38 %) | 76.3 min (45 %) |
| decode speed over what was returned | 82.0 tok/s | 80.0 tok/s |
| `design_and_plan` | 3 calls, 3.8 min, 21,440 tokens | 7 calls, 22.4 min, 73,036 tokens |
| `create` (one file a call) | 27 calls, 130.4 min, 356,929 tokens | 27 calls, 139.5 min, 323,703 tokens |
| sessions opened in the arm | 1 | 0 |

Figures: each batch's `STATE.json` and the agent's run summaries (`<arm>_agent/history/runs/*.summary.json`, two
legs an arm). The degenerate aborts are all the server's long-cycle guard ("long-cycle repetition ... aborted after
N generated tokens", N between 10,240 and 32,768), every one inside the model's reasoning.

## The smoke (§3's five questions)

**A** (`staged/arm01/alpha`, copied to `~/tmp/iab_smoke_20261216/A`):
1. *Does it start and accept one command?* No. `python main.py` (the README's and the architecture's run command):
   "can't open file '.../main.py': [Errno 2] No such file or directory", exit 2.
2. *What is broken?* The game has no engine and no entry point. `pyproject.toml` lists `engine` and `main` among its
   modules; neither file exists.
3. *Severity?* Entry point dead: never built.
4. *Since when?* From the start. The batch build wrote one file of eight before its generation was cut at 32,768
   tokens; the serial path then wrote `world`, `parser`, `combat`, `saveload` and `ui` (the last on its third try, at
   02:30) and attempted `engine.py` in every one of the remaining 20 cycles: 11 attempts were aborted by the
   long-cycle guard and 9 returned "empty reply, generation stopped at the token limit". `main.py` was never reached.
5. *Did the model know?* The mission did: the engine and entry-point goals stayed incomplete and the sweep sent the
   same file again each cycle. No repair of another kind was dispatched, and none was available to it.

**B** (`staged/arm01/alpha`, copied to `~/tmp/iab_smoke_20261216/B`):
1. No. `python main.py` (its architecture's run command): the same "No such file", exit 2.
2. No engine, no entry point, and no `world.json` for its loader to read.
3. Entry point dead: never built.
4. From the start. Six modules were written in the first cycles; `engine.py` was then attempted 21 times: 12 aborted
   by the long-cycle guard, 9 empty at the token limit.
5. As for A.

**Outcome, both arms: BROKEN, never built → TIER 3.** Not eligible for the courtesy fix: there is no mechanical edit
that implements a file the model never wrote, and the defect is not a boundary mistake (twenty cycles saw it).

## What the head swap did in a real arm

- In a tier arm nearly every model call is a stateless completion (A opened one session, B none), so in arm B every
  level change was a whole-head install on a completion, which is exact. The approximate mid-session splice (the
  stale-body splice) never ran in the arm. Arm B's server log at two hours: 10 installs (3 at effort 10, 3 at 50, 4
  at 100), 0 splices, no line of a head kept for a failed copy.
- The level did carry into the work: `design_and_plan`, which asks effort 100, reasoned for 73,036 tokens over 22.4
  minutes in B against 21,440 tokens over 3.8 minutes in A. The steps that ask 10 or 50 are a small share of an arm
  (`set_env` 426 tokens in B against 1,906 in A).
- `create`, where both arms spent over 130 minutes, asks effort 75, the default head: the two arms ran the same
  level there, and both failed there in the same way.
- The drafter beside the turn checkpoints, in a real arm: arm B's two-hour log ends at 562,787 drafted, 395,682
  accepted (0.70; loops draft well), 0 failures, 0 lost sequences. Arm A at 55 minutes read 283,798 drafted, 0.66, 0
  failures. Arm B's two-hour log and both arms' extension logs carry no failed restore or put-back and no drafter
  failure while serving. The one drafter failure line in those logs is at arm B's server shutdown (07:21:14: the
  backend closed with a generation still in flight, the drafter's step met a closed context, and CUDA then reported
  "context is destroyed"); it is after the arm's last cycle. Not looked into.

## Expectations (written before the arms) against what happened

1. *B runs more cycles in the wall and generates fewer tokens a cycle.* **MISSED.** At two hours A had 27 cycles and B
   23; at 30 cycles B took 170 minutes to A's 142. The level that matters most to an arm's clock is the highest one
   (effort 100 on design), which B honours and A does not.
2. *Quality: no confident prediction; if anything B at least as complete and the flight CLOSE.* **NOT TESTED**: no
   flight. On the facts, both completed six goals.
3. *No put-back, restore or drafter failures; B's copy-failed and pending-cut counters at 0.* **HIT** on the logs
   that exist (arm A's two-hour server log is lost, see the limits); the shutdown line above is outside the arm.
4. *Both arms show some reasoning loops; clearly more in B would point at the stale body.* Both show them (13 and 14
   aborts); the stale body never came into play (no splice ran).

## Reading

Inkling 2 Mini did not build a runnable artifact on this rig in either arm. What stopped it is one step: writing the
engine in a single completion. At the default effort ("0.9") its reasoning on that file either ran to the server's
32,768-token limit with no answer or fell into a repetition loop the guard aborted, twenty times in A and twenty-one
in B. About 96 % of everything it returned was reasoning, and 38 to 45 % of the wall went into calls that returned
nothing. Following the step's effort changed how long it thought about design and nothing about that step. One run a
side; no claim about run-to-run variance.

## Limits of this record

- **Both arms ran under a 32,768-token default output limit.** The file-writing step names no budget, so the
  server's default applied, and Inkling's config carried `generation.max_tokens_default: 32768` from its first
  onboarding (the maker's "we recommend setting limits on output tokens"); the rig config inherited it although
  `reference.yaml` says the default moves with `n_ctx`. Nine of each arm's engine attempts ended at that limit with
  the reasoning still moving. The operator (2026-12-16): "This seems like an artificial ceiling was introduced at
  some point on a turn that is not expected to be constrained", and: "We can always give it a proper contemplator
  league tier run later." The limit was moved to the pool the same day. So this record says what the model did under
  that limit; it is not the model's standing without it.
- One run a side. The league was mis-assumed, so the arms were stopped at two hours and resumed to the 30-cycle cap
  about two and a half hours (A) and twenty minutes (B) later; a resumed arm boots its server again.
- Arm B's pool was 0.9 % smaller than A's, and its pinned heads take about 8k of those cells.
- Arm A's two-hour server log is lost: the extend's boot truncated it before a copy was taken (the runner opened an
  arm's server log for writing at every boot; fixed the same morning, `agent/tier/runner.py` `_keep_earlier_leg`).
  A's drafter figures above are from a reading taken at 55 minutes; its token and time figures are from the agent's
  own summaries, which are complete. Arm B's two-hour log was copied in time.
- No blind judging, so nothing here ranks the two partial artifacts against each other.
- Not tried, and not for this record to decide: a lower effort or a larger token limit on the file-writing step, a
  canned opening for the reasoning (the operator's observation of 2026-12-15 on how this model behaves with its gate
  closed), or the Mac, where the model first served.
