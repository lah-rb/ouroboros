# smoke_20261217 — Inkling 2 Mini's tier follow-up on the rig: dynamic reasoning, no drafter, no 32,768 limit. The smoke fails again (no engine, no entry point): TIER 3, no blind flight

**Rubric:** TIER_RUBRIC v2.1. Stage 0 (the smoke, unblinded, by the model in the operator's chat session) decided
it; §3: never built → tier 3, no blind judging spent. No judge packet, no flight, the GUARDIAN not flown.

The operator (2026-12-16), on the first arms' record (`smoke_20261216_inkling_rig_ab.md`): "We can always give it a
proper contemplator league tier run later. My main concern is the 32k token limit ... an artificial ceiling ... on a
turn that is not expected to be constrained." Then: "For the tier follow up run inkling with the dynamic reasoning,
draft off, and grinder time limit. If it still acts like a contemplator resume it as such." Run and recorded
overnight on his word ("it is up to you to check on and keep things going forward"); he had not read it when it was
written.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB), as the runner wrote it into the batch.

**What ran.** Main at `7adc4567` (the reasoning head swap merged). Config `inkling-2-mini-26b-a3-cuda-nodraft`:
bundle `upstream-b13358-slots`, the level following each request (`reasoning_head_swap`), no drafter, 124,928 cells,
two seats, the default output limit at the window, `unreasoned_turns: as_decoded`. Mission `game_challenge_tier`.
Batch `~/ouroboros-runs/tier_20261217-032838`. Plan and expectation written before the arm:
`~/tmp/editing_pass/gpu/t/PLAN.md`.

**Protocol as run.** The stub read grinder, on the operator's word, so the arm ran to the two-hour wall. At the first
inspection (123 minutes) it had 18 cycles, 8.8 an hour: a contemplator's rate (§2: under 20). It was stopped, the
stub set to contemplator, and `tier extend` resumed it at once for the 12 cycles left of a contemplator's 30. (The
script's own cycle reading at the wall said 0, because the mission books its cycles when it parks; the decision is
the same on the real 18.)

## How it ended

| | this arm (2026-12-17) | first arm A (12-16, default head, drafter, 32,768 limit) | first arm B (12-16, head swap, drafter, 32,768 limit) |
|---|---|---|---|
| 30 cycles in | 225 min (8.0 cyc/h) | 142 min (12.7) | 170 min (10.6) |
| goals complete | 5 of 38 | 6 of 41 | 6 of 35 |
| modules written (all import) | 6, 1,445 lines | 6, 911 lines | 6, 764 lines |
| `engine.py`, `main.py` | never written, never reached | never written | never written |
| generations aborted by the loop guard | 24 | 13 | 14 |
| generations ended at the token limit with no answer | 0 | 9 | 9 |
| wall inside calls that returned nothing | 200 of 225 min (89 %) | 38 % | 45 % |
| tokens returned to the agent | 85,081, of them 73 % reasoning | 420,804, 96 % | 432,120, 96 % |
| tokens generated inside the aborted calls | 628,736 | not counted then | not counted then |

Figures: the batch's `STATE.json`, the agent's run summaries (two legs), the run log. All 24 aborts are the server's
long-cycle guard inside the model's reasoning, after 8,192 to 47,104 tokens each; seven ran past 32,768.

## The smoke (§3's five questions)

1. *Does it start and accept one command?* No. `python main.py` (its architecture's run command): "can't open file
   '.../main.py': [Errno 2] No such file or directory", exit 2. Copy smoked: `~/tmp/inkling_tier_smoke_20261217/art`.
2. *What is broken?* There is no engine and no entry point. Six modules exist and import cleanly: `models`, `world`,
   `parser`, `save`, `combat`, `conversation`.
3. *Severity?* Entry point dead: never built.
4. *Since when?* From the start. The batch build returned nothing (one generation, ten minutes, aborted). The serial
   path wrote `models`, `world`, `parser` and `save` at the first attempt each, then spent eleven attempts on
   `combat.py` (ten aborted as loops, the eleventh wrote it) and thirteen on `conversation.py` (twelve aborted, the
   thirteenth wrote it as the cycle budget ran out). `engine.py` and `main.py` were never attempted.
5. *Did the model know?* The mission did: those goals stayed open and the sweep sent the same file again each cycle.

**Outcome: BROKEN, never built → TIER 3.** No courtesy fix applies (there is no file to fix).

## Expectation (written before the arm) against what happened

1. *A contemplator again.* **HIT**: 8.8 cycles an hour at the wall, 8.0 over the run.
2. *More likely than not, still no runnable entry point at the wall; near even over 30 cycles.* No entry point at
   either mark. How it failed was not what I wrote: I expected some attempts to finish in the room the old limit had
   denied and some to loop later. None ended at a limit; every failed attempt ended in the loop guard, between 12,288
   and 47,104 tokens, and the arm never got as far as the engine.
3. *The design turns reason longer than the first arm A's.* **MISSED**: `design_and_plan` took 15,437 tokens over
   6.3 minutes in three calls (first arm A 21,440; first arm B 73,036).
4. *Health.* **HIT**: no failed restore or put-back, no KV-pressure line, one scheduled context refresh. The five
   level changes were whole-head installs on stateless completions (one at effort 10, two at 50, two at 100); no
   session, so no splice.

## Reading

Removing the 32,768 limit and letting the level follow the request did not get Inkling 2 Mini to a runnable artifact
on this rig. The limit was hiding the failure, not causing it: with room to go on, the reasoning on each larger file
goes into a repeating cycle and the guard ends it, ten to twelve times a file, before one attempt gets through. The
file-writing step asks effort 75, the default "0.9" head, in every arm so far, so the head swap has had nothing to
change where the arms fail. 89 % of this arm's wall went into generations that returned nothing. One run; no claim
about run-to-run variance.

## Limits of this record

- One run. The league was set from the arm's own rate at the wall and the arm resumed within a minute, but a resumed
  arm boots its server again (the first leg's server log is kept beside the second: `..._server.leg1.log`).
- No blind judging: nothing here ranks this partial artifact against the first two.
- Not tried, and not for this record to decide: the file-writing step at a lower effort (the ops A/B showed effort-10
  turns at the "0.2" head reason far less, with better outcomes there), a canned opening for the reasoning (the
  operator's observation of 2026-12-15), a different loop-guard threshold, the drafter on, or the Mac.
