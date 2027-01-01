# Hybrid check: head swap, splice and graft on recurrent models (2026-12-04)

Two claims about hybrid models were checked against the §25 work, both code lines and the configs. Paths are
repo-relative on the box. "Mac:" marks the Mac's own repo line, read over SSH without writing anything.

**Verdicts**
- **Claim 1 is partly true.**
  - A turn-0 head install works on hybrids.
  - A mid-session splice is impossible, and so is a token-level graft inside a head. No checkpoint changes that: the
    only exact mid-session route is to replay the whole body.
- **Claim 2 holds on the box, but its premise is wrong on the Mac.** The swap is unreachable on both, and for four
  separate reasons, not one.
- **No workaround for a hybrid splice or graft exists on either line.** The workaround that does exist is §25(d)'s
  design: one head per level, forked at turn 0, and a replay to change level mid-session. It is measured but not
  wired.

## 1. Claim 1: what works on a hybrid, and what it costs

| operation | on a hybrid | evidence | cost |
|---|---|---|---|
| **Turn-0 install** (whole-seq fork of a pinned per-level head) | **works, exact** | §25(d) H1 (`dev/hybrid_probe_results/think_swap_0p8b_cpu.jsonl` rows 1–2; `dev/caching/HYBRID.md` §6): max \|Δlogit\| 0.97 / 1.02 against a monolithic prefill, argmax held. N0's chunking alone reaches 0.69–0.85. Whole-seq fork is in the stateless subset on CPU, CUDA and Metal for both families (HYBRID.md §3). On Inkling the recurrent part also copies cleanly (`head_cost_probe/RESULTS.md`). | 0.07–0.11 ms, against 874–910 ms to prefill the head. Memory: each pinned level holds a whole recurrent state: 20–79 MB at 619 tokens on GDN / DeltaNet (HYBRID.md §1), ~113 MiB on qwen4exp (606f00ee), ~3.7 MiB on Inkling (Mac boot: 25.6 MiB for 7 sequences, Mac: `configs/inkling-2-mini-26b-a3/inkling-2-mini-26b-a3.yaml` header §5). |
| **Mid-session splice** (front `seq_rm` + whole `seq_cp`) | **silently wrong**: the body is lost, not kept stale | §25(d) H2: `pos_max` after the splice is the head's end (415). Logits are off by 4.8 / 7.6 / 8.3 at 49 / 392 / 1,176 history tokens. S4 refuses it: `llmvp/inference/batched_engine.py:2122-2125`; Mac: `batched_engine.py:2340-2343`. | — |
| **Mid-session via a checkpoint** | **no help** | Turn checkpoints (606f00ee, `llmvp/inference/turn_checkpoint.py:14-25`) save the recurrent state at the LAST turn boundary, one per instance, and that state was computed under the old head. A checkpoint at the head boundary is simply the pinned head. Either way the body must be recomputed under the new head. | — |
| **Mid-session replay** (clear, fork the other head, re-prefill the history) | **works, exact** | §25(d) H3: 0.94 / 0.58 / 0.67 | the WHOLE body every time, not only the turns since a checkpoint: 117 / 828 / 2,734 ms, ~2.3 ms per history token (CPU, 0.8B). For scale, the Mac's S4 rewind replays 125k tokens in ~7 min (memory note mac-qwen3-next-sizing). |
| **Token-level graft inside a head** | **impossible on the recurrent half** | No state exists for "the head tokens after the change, under the old prefix" to keep. A partial `seq_cp` is accepted and silently wrong on every backend (HYBRID.md §3: 3.66–14.3 logits). | — |
| **Prefix-pinned head creation** (pin the prefix up to the first changed token, whole-seq fork, eval to the head's end) | **works, exact** | `head_cost_probe.py:109-137`, run on Inkling 2 Mini. Inkling is a hybrid: `inkling2_loop` is in `llm_arch_is_hybrid` (`~/build/moe_stream_ds41/llama.cpp/src/llama-arch.cpp:1520`), and the Mac boot logs "🧬 Hybrid/recurrent model detected". Same top token, max Δlogit 1.35 / 0.90. | every token from the change to the head's end. When the line ends the head (Inkling's `post_system`), this costs the same as a graft. When the line opens the head, it is about a full head: qwen38's `reasoning_prefix` is the first thing in its system block (`llmvp/formats/qwen38.yaml:107-109`), as are gpt-oss's and DeepSeek-V4.1's lines. |

**On the claim's wording.** "Accumulates across the whole sequence" fits GDN and DeltaNet: every qwen hybrid and
qwen4exp. Inkling's recurrent part is a short convolution, a window of recent inputs. Its splice error has not been
measured. The code refuses the same operations on every hybrid either way.

## 2. Claim 2: qwen3.8 and the head swap

- **Box: true.** Since 01251bfd (2026-12-01), every qwen3.8 config is S4:
  - `qwen3.8-27b.yaml:90` and `qwen3.8-flash-next-177b-a6-apex.yaml:105` set it, and their children inherit it by
    `extends`;
  - S4 means resident off (`llmvp/core/config.py:1959-1967`);
  - the backend forces `_reasoning_head_swap = False` (`llama_cpp_backend.py:4335-4345`);
  - no reasoning band is allocated (`:1596-1607`).
- **Mac: the premise is wrong.** 01251bfd and the effort line (38195ce5) are not on the Mac's line.
  - Mac qwen3.8-27b sets no `cache_strategy`, so it takes the defaults `resident_seq_cache: false` and
    `decode_mode: pool` (Mac: `core/config.py:362, 848`): S1 replay, one seat.
  - flash-next is `cache_strategy: replay` (Mac: `qwen3.8-flash-next-177b-a6-apex.yaml:104`).
  - The swap is off there all the same: `_reasoning_head_swap` requires `_resident_requested` (Mac:
    `llama_cpp_backend.py:445-449`; box: `:482-487`).
- **2026-12-31: still off on Qwen 3.8, now on purpose.** For one evening the swap was on in every live config of it that thinks, with
  the 27B's heads padded to one length. The level does not follow a later turn there (section 9), so every request is served the top
  level again, as every stored measurement was, and the padding was taken out of this family.
- **Three more reasons hold on both lines, so "no resident cache" is not the only bar:**
  1. Every qwen3.8 config runs `thinking: "on"` or `"off"`, which serves one point to every request
     (`llmvp/formats/effort.py:17-23`; `qwen3.8-27b.yaml:116-117`).
  2. No hybrid config sets `reasoning_head_swap`. The 13 configs that set it, the same set on both machines (plus
     `reference.yaml`), are gemma, gpt-oss, mistral, muse and step37.
  3. qwen38's heads are 18 / 44 / 56 tokens long, so a splice would be refused on length anyway (HEAD_SWAP.md §4).
- **Reachable on any hybrid config today: no, on either machine.**
  - The Mac does have S2 resident hybrids: the qwen3-next base (`resident_seq_cache: true`, Mac:
    `qwen3-next-80b-a3.yaml:42`) and the Inkling base (`cache_strategy: resident`, :120; boot "Resident-seq cache
    ACTIVE (memory_can_shift=True)").
  - Neither sets the swap. The Mac serves the S4 qwen3-next child (`active_config.txt`).
- **What §25(d) concluded** (1e82f561; HYBRID.md §6, §8.6):
  - Gate families (qwen) need no head work: the level lives in each turn's prefill.
  - Head-dial hybrids should keep one head sequence per level and fork it at turn 0: "Never splice a recurrent seat."
  - A mid-session switch costs a replay.
  - "Nothing is owed until one arrives." Two have arrived since:
    - qwen38's head is a partial switch: with no sentence, 4 of 8 open-gate turns thought (HEAD_SWAP.md §5);
    - Inkling (Mac, 2026-11-22) takes its effort number in the head.

## 3. Workarounds on file

| mechanism | head swap? | where |
|---|---|---|
| One head per level, forked at turn 0; replay on a mid-session change (§25(d)) | yes: install exact; switch = body replay. **Not wired:** replay sessions always restore the persona static (`llmvp/core/session_manager.py:843-844`), and the swap branch runs only for resident sessions (`:766-816`) | design and measurement on both lines (shared history); code on neither |
| Turn rollback, a PARTIAL_ONLY recurrent checkpoint per turn (606f00ee, built on the Mac line, merged here in 08d1d07a) | no: it rolls back the last turn only (strip, drop, repair, rewind), and is "none" on batched seats (box `:3442`; Mac `:3290`), so S4 rewinds fall back to replay (`session_manager.py:1795-1803`) | both |
| Recurrent rollback ring `n_rs_seq` (8dc8138a, 78b3ab29, c7ee1a06, d33feaea) | no: it reaches back speculative_n_max + 1 tokens of the last decode, for rejected drafts | Mac only. The box still refuses a drafter on a hybrid (`config.py:1112-1117`) |
| The binding's `HybridCheckpointCache` (`ctx_checkpoints`) | no: it is keyed by prefix, so the changed line invalidates every checkpoint after it. It is also off (`llama_cpp_backend.py:70-73`) and was not ported to ouro (62ccd897) | — |
| Prefix-pinned head creation (`head_cost_probe.py`) | creates a head for a new value exactly. It replaces the graft on hybrids. | box dev probe only |

**A "stale-body" hybrid splice: measured 2026-12-15 on one small GDN model, wired nowhere.** The idea: the hybrid
counterpart of the attention splice's stale body. The attention half takes the new head's cells and keeps the body's
(computed under the old head); the recurrent half keeps its state as it stands at the body's end, so it keeps reading
the old line. It needs no state capture: two copies llama.cpp accepts build it,
`seq_cp(new head -> fresh seat, whole)` then `seq_cp(old seat -> fresh seat, head_len, end)`, because a ranged copy
gives the attention half the cells in the range and the recurrent half the source's tail state.

Probe: `stale_body_probe.py` (CPU, teacher-forced, 8 threads; rows in `stale_body_probe/`). Two heads of equal token
count that differ in one line the answer is read from ("reply with exactly: BLUE-17" / "RED-42"), the line at the
head's end or start, a body of answered turns, then the trigger. Max |Δlogit| against an exact replay under the new
head, over the answer's tokens (end / start):

| way | Qwen3.5-0.8B (GDN hybrid), body 74 / 402 / 1,230 / 3,526 tokens | Qwen3-0.6B (plain transformer), same bodies |
|---|---|---|
| leave the old head | 10.1 / 9.6 / 9.6 / 9.4 (says BLUE-17) | 20.5 / 18.0 / 19.4 / 17.5 |
| llama.cpp's splice (front `seq_rm` + whole `seq_cp`: §1's row) | 5.4 / 6.0 / 5.6 / 5.6 end; 3.7 / 4.2 / 4.1 / 4.1 start | 0.9 / 0.9 / 0.8 / 0.7 (on a plain transformer this IS the stale-body splice) |
| stale-body splice | 1.4 / 0.7 / 0.6 / 0.6 end; 1.1 / 0.9 / 0.5 / 0.5 start (says RED-42) | 0.9 / 0.9 / 0.6 / 1.0 |
| floor: the same two-copy assembly with the head unchanged | 0.34-0.53 | 0.60-0.89 |

- On this model the stale-body splice is at the floor from a body of about 1,200 tokens and up to one logit above it
  at 74: the recurrent state's reading of the old line fades as the body grows. It answers with the new head's value at
  every size.
- llama.cpp's own splice is wrong on the hybrid for the reason §1 gives (`pos_max` after it is the head's end), and
  right on the plain transformer.
- A second pair with a line the model does not obey ("Reasoning effort: low" / "high") moves the logits by about 1.0
  between the two exact runs, so it cannot tell the ways apart; it shows only llama.cpp's splice (2.1-4.7).
- A codeword is read out of the head by attention; a thinking level is a disposition, and part of it could live in
  the recurrent state. The GDN qwens carry their level in the turn and cannot answer that. Inkling can: below.

**The level itself, on Inkling 2 Mini 26B (Mac, Metal, the family's own heads; same day).** `--config
inkling-2-mini-26b-a3 --efforts A,B --free 1200`: the heads are the renderer's at two points of the effort line (10 =
"Thinking effort level: 0.2", 100 = "0.99"; 108 tokens each, the number at token 106), the body is answered turns in
the family's history form, three reasoning asks, bodies of 407 and 3,025 tokens. Reasoning tokens each way wrote on
its own (greedy, to the first thinking-close; `>1200` = still reasoning at the cap):

| swap | ask, body | leave the old head | exact replay under the new head | stale-body splice |
|---|---|---|---|---|
| 10 → 100 | 1, 407 / 3,025 | 162 / 126 | 647 / 228 | 728 / 272 |
| 10 → 100 | 2, 407 / 3,025 | 465 / 347 | 526 / 900 | 581 / 689 |
| 10 → 100 | 3, 407 / 3,025 | 421 / 545 | >1200 / >1200 | >1200 / 1,016 |
| 100 → 10 | 1, 407 / 3,025 | 647 / 228 | 162 / 126 | 169 / 167 |
| 100 → 10 | 2, 407 / 3,025 | 526 / 900 | 465 / 347 | 365 / 478 |
| 100 → 10 | 3, 407 / 3,025 | >1200 / >1200 | 421 / 545 | 463 / 481 |

- **The level takes.** In all twelve cases the stale-body splice reasons on the new head's side of the old one, in
  both directions: the recurrent state's reading of the old number does not hold the level back. (Inkling's
  recurrent part is a short convolution; a GDN model's level in the head is still unmeasured, and no such family is
  in the fleet.)
- Against the exact replay, over 64 teacher-forced positions: the stale-body splice is 4.5-9.3 logits at most
  (median 1.6-2.6); leaving the old head is 10.0-13.4 (median 2.7-4.1). The same two-copy assembly with the head
  unchanged is itself 1.8-7.1 at most from a straight run on this backend, so the splice sits at about the
  assembly's own floor there. (On the 0.8B GDN on CPU that floor was 0.34-0.53.)
- **On this tree llama.cpp's own splice is refused, not silently wrong.** The Mac's bundle (fork-b12625) accepts the
  front `seq_rm` and the whole `seq_cp`, and then refuses the next decode: "the tokens of sequence 0 in the input
  batch have inconsistent sequence positions ... it is required that the sequence positions remain consecutive".
  On the rig's fork-b11372 it warns and runs (§1's row).
- One model, greedy, three asks. Nothing is wired: the restricted profile still pins no reasoning band and refuses
  the splice.
- **Wired later on 2026-12-15** (an experiment branch then, in main since 2026-12-17: §8; notes in
  `~/tmp/test_audit/apply/z-hybridswap_progress.md`): with `model.reasoning_head_swap` the restricted profile pins
  the band and one splice scratch sequence, installs a level's head whole at turn 0 and on stateless completions, and
  swaps mid-session by this stale-body splice (assembled on the scratch, verified, moved onto the seat); llama.cpp's
  own splice stays refused. The three changes below are what it does.

**What to use:** one pinned head per distinct line, a turn-0 install, a stateless install per request, and a replay
(or option (b)'s keep-the-head) for mid-session changes. To make it reachable on S4, three changes are needed:
1. allocate a reasoning band (one recurrent state per line);
2. let installs past `:4340`, which today turns off both install and splice; the splice refusal at
   `batched_engine.py:2122` should stay;
3. have a replay session's restore fork the level's head rather than the persona static.

## 4. Corrections to the effort-line docs

1. **HEAD_SWAP.md:22**, "A stateless completion renders both halves from the same effort, so they always agree."
   - This holds only where the swap is in play: resident, `reasoning_head_swap` on, and equal lengths.
   - Everywhere else, which includes every hybrid config today, a stateless completion keeps `default_effort`'s head
     and only the gate follows the request: pool `llama_cpp_backend.py:3182-3208`, batched `:6386-6414` ("refused
     (batched preconditions)", logged at debug).
   - It is moot on qwen3.8 (one point by policy). It applies to a per_request head-dial hybrid such as the Mac's
     Inkling configs.
2. **HEAD_SWAP.md:40-42**, "qwen3.8 is hybrid (no resident cache), DeepSeek runs a windowed cache".
   - Being a hybrid does not mean having no resident cache: qwen3-next and Inkling are hybrids that grant
     `memory_can_shift` and run S2 on the Mac.
   - The GDN qwens are refused resident by IMROPE, and the M-RoPE exception excludes hybrids
     (`llama_cpp_backend.py:4278-4284`).
   - qwen3.8 is S4 on the box and S1 on the Mac.
   - DeepSeek-V4.1's `windowed_batched` is the same S4 flag (`config.py:1973-1981`, `hybrid_batched: true`), and
     `DEEPSEEK41` is in llama.cpp's `llm_arch_is_hybrid` in the ds41 tree (`llama-arch.cpp:1516`). I did not confirm
     from a boot log that LLMVP reports it as hybrid.
3. **HEAD_SWAP.md:207**, "qwen3.8 and DeepSeek: unequal, so turn 0 only".
   - On today's configs the answer is none: S4 forces the swap off, and qwen3.8's policy pins one point.
   - As a design statement it is right: on a hybrid, a turn-0 install is the only cheap swap.
4. **RESULTS.md:40-41**, "so a mid-session splice between any two values is legal."
   - Equal length is necessary, not sufficient: Inkling is a hybrid.
   - What equal length makes legal is a turn-0 install or a stateless install.
   - S4 refuses a mid-session splice.
   - On an S2 resident pool config (the Mac's Inkling base), the splice would run unguarded: see §5.
5. **RESULTS.md:18-21**, the table.
   - "Swap of a pinned value into the live seq" is a whole-seq replace (`head_cost_probe.py:155-160`): the turn-0
     install, not the mid-session splice.
   - "KV per pinned value 0.2–0.6 MB" leaves out the whole recurrent state each pinned seq holds: ~3.7 MiB on
     Inkling, and 20–79 MB on GDN qwens. The GDN figure is why S4 pins no band.
6. **RESULTS.md:64-65**, "Pins could then be made on demand, with an LRU cap".
   - On S4 there is no band, and the swap is forced off.
   - Today only an S2 config could hold such pins (the Mac's Inkling base). The Mac line also has no effort line yet.
7. **QUESTIONS.md**: claim 2's sentence is not in it. #6, "DeepSeek's windowed cache cannot swap heads at all", is
   right in effect. The gate that does it is S4 plus resident off (see 2).

## 5. Side findings on the hybrid paths

- **A latent hazard on both lines.** The pool path's swap gate and splice never check `_is_hybrid`:
  - box: `llama_cpp_backend.py:482-487` and `:3110-3149`;
  - Mac: `:445-449` and `:2995`.

  If `reasoning_head_swap: true` were set on an S2 resident hybrid (the Mac's Inkling base, or its qwen3-next
  base / coder), every mid-session splice would run unguarded. §25(d) measured that operation as silently wrong on
  GDN. This is the same class as HYBRID.md §8.1 (the unchecked strip and window on S2 qwen3-next). Gate it on
  `_is_hybrid` before any such config ships.
- **The strip override on qwen3.8-flash-next has been inert on the box since 01251bfd.**
  - The override is `strip_prior_reasoning: true` at :210.
  - S4 sets turn rollback to none (`:3442`). The boot warns that prior-turn CoT will accumulate (`:2018-2022`), and
    `reference.yaml:153-156` records it.
  - The 09-23 A/B that justified the override (walk 305 → 144 min, depth 184k → 21k) ran on pool replay with partial
    rollback.
  - The Mac's flash-next still runs replay, so it still strips.

## 6. The stale-body splice in real sessions: an A/B over six ops problems (2026-12-16)

The operator (2026-12-16): "For inkling, the main interest is proving that the slightly incorrect head swap for
thinking levels does not noticibly effect performance. We would have needed to hit functional goals to see this.
Perhaps a few problems through ops is the better target for this A/B."

**What ran.** Inkling 2 Mini on the rig (2x RTX 3090, bundle `upstream-b13358-slots`, the DFlash2 drafter on). Arm A:
main at `0052de25`..`70748a22` (no change to any Inkling or engine file between them), config
`inkling-2-mini-26b-a3-cuda`: the head is always the default level. Arm B: the experiment branch as it then stood
(unmerged), the same config with `reasoning_head_swap: true`: the level follows each turn, by a whole install on a
stateless completion and by the stale-body splice (§3) inside a session. Six self-contained terminal tasks through
the `ops` flow set, whose work cycle runs in one inference session with turns at efforts 10, 50 and 75, each with an
independent verifier of the final working directory; two repetitions an arm, 24 runs, bounds 15 minutes and 6 cycles.
The agent ran from the main checkout in both arms; only the server differed. Plan and criterion written before the
runs. Everything: `~/tmp/editing_pass/gpu/ops_ab/` (`PLAN.md`, `runs/aggregate.md`, `runs/kept_map.json`).

| | A (default head) | B (level follows the turn) |
|---|---|---|
| verifier passes | 12 of 12 | 12 of 12 |
| missions the agent marked done | 9 of 12 | 11 of 12 |
| wall, all runs | 4,844 s | 2,189 s |
| work cycles | 29 | 18 |
| tokens generated | 243,070 | 111,347 |
| degenerate turns (the server's loop guards) | 7 | 0 |
| splices / whole installs | none | 39 / 36 |
| level changes not made | none | 7 of 46 |
| failed restores, put-backs, drafter steps | 0 | 0 |

**Reading.** No drop: both arms passed every run, so these problems are too easy to separate the arms on outcome, and
the result bounds only a large effect. The splice itself ran 39 times in live sessions with no failed copy, restore
or put-back, and no turn that followed a level change degenerated, was cut, errored, came back empty or was retried.
Arm B's speed is mostly the level and not the splice: its effort-10 turns run at "0.2" where arm A reasons at "0.9"
on every turn, and all seven of arm A's degenerate turns were at 0.9.

**The seven level changes that did not happen.** With the drafter on, a seat can still have a drafted step's
rejected rows waiting in its rollback ring when the next turn asks another level (llama.cpp applies such a cut at the
seat's next decode). The splice then refuses (the branch's pending-cut guard: copying the seat would carry the state
from before that cut) and the turn keeps the head it had. Four `judge_step` and three `reground_criteria` turns at
effort 75 ran at "0.2" that way; the next turn spliced. All five runs they were in passed. By the plan's own rule
this is a failure kind arm A cannot have, so the pre-registered criterion is NOT fully met. Which turns leave a cut
waiting was not traced (arm B dropped 15 checkpoints after turns with nothing to put back, the likely place). An
exact way to make such a change (clear the seat and replay its history under the new head) is not built.

**Not shown.** Any small or moderate effect on quality (12 runs an arm, all passing). Whether arm B's shorter
reasoning right after a splice (spliced 0.9 judges: median 605 characters against arm A's 1,128) is the stale body or
its different session history; identical stateless 0.9 calls matched across the arms (6,097 against 6,349). What the
kept heads would cost on harder problems. One warning seen once, in arm B, on code main shares ("generated span
mismatch: 25 generated, -1383 in KV"), not looked into.

## 7. The same A/B on three hard ops problems, with the refresh fallback (2026-12-16, afternoon)

The operator, on §6: "This is a good start, but I would like to see it run on a smaller subset of hard problems. As
far as the fall back is concerned, is the issue something that could be corrected with a retry or refresh then
retry?" And on the long reasoning the wider output limit now allows: "The longer reasoning is expected on this model
and makes this the perfect value case study."

**The fallback.** A retry alone cannot correct a refused level change: the rejected-draft cut is applied only at the
seat's next decode, and the head has to change before the turn decodes anything. A refresh does: the seat is cleared
(the pending cut goes with its cells), the new head is forked whole, and the session replays its history under it,
which is exact. Built on the experiment branch that afternoon (`HeadSplice.REPLAYED`, health `reasoningHeadReplays`).
Checked first on three §6 problems, arm B: 10 splices, 1 replay (the turn re-read 14,978 tokens of history, 17.3 s
to its first token, completed; the session's four later turns normal), no kept head, no failure.

**The matrix.** Arm A main at `9398b5be`, arm B the experiment branch with that fallback; same machine, bundle, drafter and configs
as §6, both Inkling configs now with their default output limit at the window. Eight hard candidates were
calibrated on arm A (one run each): three were too easy (0.99-1.0 in one or two cycles), one went nowhere, one was
left out for a slower one; kept: `h3_orders` (messy order data, 113 graded field checks), `h7_dates` (70 date
queries), `h8_payroll` (112 payroll cases). Verifiers are graded (the fraction of hidden cases passed). Bounds 25
minutes and 10 cycles; two repetitions an arm (three would have passed the five-hour budget), blocks A, B, A, B.
Everything: `~/tmp/editing_pass/gpu/ops_ab/round2/` (`PLAN2.md`, `runs/aggregate2.md`, `runs/cost2.md`).

| graded score, rep 1 / rep 2 | A (default head) | B (level follows the turn) |
|---|---|---|
| h3_orders | 0.832 / 0.832 | 1.000 / 0.938 |
| h7_dates | 0.771 / 1.000 | 0.971 / 1.000 |
| h8_payroll | 0.955 / 1.000 | 1.000 / 1.000 |
| mean of six | 0.898 | 0.985 |
| full passes | 2 of 6 | 4 of 6 |
| missions the agent marked done | 1 of 6 | 5 of 6 |
| mean wall a run | 1,500 s | 835 s |
| mean tokens spent a run (aborted turns included) | 116,666 | 46,913 |
| reasoning tokens, all runs | 610,191 | 178,325 |
| graded score per 1,000 tokens / per minute | 0.0077 / 0.036 | 0.0210 / 0.071 |
| turns aborted by the loop guards | 16 | 1 |
| turns cut at a limit | 6 | 1 |
| splices / installs / replays / kept heads | none | 30 / 41 / 3 / 0 |
| failed restores, put-backs, decodes, drafter steps | 0 | 0 |

**Where the cost goes** (turns / tokens spent / seconds, all six runs an arm):

| requested effort, kind of call | A | B |
|---|---|---|
| 10, session turn | 133 / 156,523 / 2,241 s | 157 / 77,376 / 1,719 s |
| 50, session turn | 7 / 2,934 / 153 s | 7 / 912 / 175 s |
| 50, stateless | 26 / 1,774 / 34 s | 21 / 1,140 / 35 s |
| 75, session turn | 31 / 170,272 / 2,609 s | 42 / 25,626 / 908 s |
| 75, stateless | 26 / 368,494 / 3,585 s | 21 / 176,424 / 1,905 s |

The ops flows never ask effort 100. Past 32,768 tokens in one turn: arm A twice in the matrix (a stateless plan
aborted by the loop guard at 55,296; a session turn cut at the pool's end at 83,382 after 1,064 s) and three times
in calibration (two aborted at 51,200 and 59,392, one completed at 67,420 after 726 s); arm B never.

**Reading.** On hard problems the head swap, splice and refresh included, did not lower outcomes: arm B's mean
graded score is above arm A's, in about half the wall and 40 % of the tokens. Six runs a side on three problems:
weak to moderate evidence, and arm A's own spread is wide on one problem (0.771 and 1.000, 1.000 in calibration) and
zero on another (0.832 three times: one rule its solution never gets). The gain is mostly the LEVEL: arm B's routine
terminal-step turns run at "0.2" where arm A reasons at "0.9" on every turn, often past its 8,192-token turn limit
or into a loop. It is not a measure of the splice in isolation. Every graded miss in either arm is ordinary model
code. The three replays (two `judge_step` at 75, one `sanity_plausibility` at 50) completed and their sessions went on
normally.

**The one fault only arm B can have.** In one run a `judge_step` turn was cut by KV pressure at 512 tokens with no
content: the session had grown to 104,805 cells and admission promised it the 8,216 cells that the four pinned level
heads were holding (on a hybrid each is a whole copy on its own sequence, and the free-space sum did not visit them).
The run still scored 1.0. Fixed on the experiment branch the same evening (the band is counted on the restricted
profile), not yet rerun on the cards. By the plan's rule ("no failure kind arm B has and arm A lacks") that condition
was not met; the other two were.

**Not shown.** The splice's effect apart from the level's. Any effect smaller than arm A's own spread. Effort-100
turns. How the uncounted band behaved in longer sessions before the fix.

## 8. Landed in main (2026-12-17)

The operator, on §7: "This looks good enough to accept and merge. Apply 1 and 3. When complete run 2". Item 1: the
session-history gate builds its cold seats on the head the session ran on (it stood them on the default head, so the
state arm's part (b) failed on every swap config with nothing wrong), and a session whose head moved mid-way is
reported NOT RUN for (b), with the splice and replay counts, since a spliced session is not a cold prefill by design.
Item 3: the experiment was rebuilt as six commits on main, each green alone from a clean export, the last tree equal
to the experiment's. Item 2, on the cards from that series (Inkling 2 Mini, the rig, bundle
`upstream-b13358-slots`; records `~/tmp/editing_pass/gpu/m/`):

- **Swap and drafter, 114,688 cells.** Session-history self-test and verdict / stream / state pass, (b) and both
  drafted parts bit-identical; stream gate plain identical and drafted-against-undrafted passing (367 of 367
  clear-margin positions); parity identical. A 21-minute one-user soak (160 requests, 55 splices) and a 21-minute
  two-user soak (228 requests, 87 splices): no error, every restore good, every thinking turn on the head it asked,
  the drafter restarted after each of the 142 splices with no failure. Lowest free memory 1,468 / 1,041 MiB.
- **The stream gate's session arm fails on a swap config, and not because of the swap.** Its 64 greedy tokens part
  from llama-completion's at one word whose top-two margin is 0.08 logits; the same effort-100 head with the swap off
  fails at the same word with the roles reversed, and the rig config on its 0.9 head passes. The arm's strict text
  identity has no room for a near tie; not changed. Loosened on 2026-12-17 (the operator: "Clean up and loosen";
  `llmvp/onboarding/stream_gate.py`, THE SESSION ARM): where the texts part, llama-completion's tokens are
  teacher-forced through the session and each must be LLMVP's top token or within 0.5 logits of it. On this rig's
  configs it now passes at a near tie (" simple" over " benign" by 0.038 logits with the drafter, 0.207 without), and
  a seeded fault (llama-completion asked to count to thirty) fails at " thirty", 14.9 logits under " forty".
- **A second accounting gap, fixed in the series.** A turn that could never fit above the seat and the pinned level
  heads was queued behind nothing and failed after 30 s as retriable, its message leaving the band out. The band now
  counts in the admission floor: such a turn is refused at once with the cells named. A turn near the pool's end is
  sized to what is really free (pool less slack, seat and band).
- **Swap without the drafter.** With the band pinned the rig holds 124,928 cells with 1 GiB free on both cards after
  two-seat use (1,052 / 1,223 MiB; 125,440 dips to 993). At 124,928: the same gates with the same results, both
  24-turn cost arms passing (effort 100 at about 72 tok/s), a 21-minute soak with no error.

## 9. Qwen 3.8 27B: the padded heads, and whether the level follows a splice (2026-12-31, the rig)

Config `qwen3.8-27b-cuda-tensor` (UD-IQ4_XS, tensor split, bundle `plain-b13358`) at `2dbb482c`, the target alone (no server, no
drafter), greedy. Records: `~/tmp/effort_checks_20261231/`. The operator had expected it to hold: "I expect the padded heads to work
on qwen since the method was initially developed and tested on this model. This is likely just an implementation miss."

**What holds.**
1. The padding works as built: heads of one length, no visible harm in a small test.
2. A head put under a session's body (the stale-body splice, what the server does) does NOT carry this model's level.
3. Reading the history again under the new head does, by construction. It is exact and costs about 20 s at the median session.

### The padding

**Taken out the same night**, since no config serves the heads it was for; this is what it measured. The feature for this family is commit `68429af8`, the probe with its
`low_filler` arm and the served configs as they were measured are commit `2dbb482c`. `splice_parts.py` fills its own heads in the same places.

Token counts as planned: 38 fillers for medium and for thinking-off, 12 for the brief head. `head_padding_arms.py`, four short prompts:

| arm | KL | first choice the same | positions parted | tags whole | own log-probability, nats a token |
|---|---|---|---|---|---|
| medium + 38 (`max_filler`) | 0.0097 | 98.1 % | 5 of 339 | 4 of 4 | -0.004 |
| brief + 12 (`low_filler`) | 0.0065 | 97.4 % | 5 of 236 | 4 of 4 | -0.014 |
| thinking-off + 38 (`off_fillers`) | 0.0054 | 95.4 % | 2 of 50 | 4 of 4 | -0.016 |

- **The floor was not zero but 0.0002, 0.0003 and 0.00002**, printed to four places. It reads the same prompt cut into two decodes and
  then the same continuation: the arithmetic of one prompt boundary, which these cards nearly repeat bit for bit. On Kimi, where
  the rule "within twice the floor" was written, it was 0.001 to 0.003. The arm does what it says; **the rule was wrong for a
  machine that repeats itself**, and no change to a prompt could pass it here.
- **A scale that exists on both sides: positions whose first choice changes along a greedy text.** Another chunking of the same
  prompt (`noise_B` below) changes 5 of 1,152 (0.4 %); the fillers 12 of 625 (1.9 %); changing the level itself, 10 against 100, 64
  of 768 (8.3 %). So the fillers do more than arithmetic noise and about a quarter of what a level does. (Other prompts, so a scale and not a
  test.)
- **Verdict:** no reason found to expect harm. Every sum is right, no tag broke, no filler was written, and the KL is that of
  Kimi's 68 fillers (0.0046), which the operator accepted. It is not proof: four prompts of 53 to 93 tokens, greedy, no long session.
- Reasoning lengths moved both ways (39 to 35, 46 to 40, 13 to 35, 95 to 59 tokens, four unchanged).

### The level under a splice

`stale_body_probe.py --config`, three asks, bodies of 408 and 3,027 tokens. The ways: **old_A** the session left alone under its old
head; **exact_B** head and history read again under the new one, the reference; **noise_B** the same in chunks of 96, the noise;
**check_AA** the splice's two copies with the OLD head put back, the assembly's own cost; **stale_body** the splice, new head over the
old body's cells and recurrent state; **llama_splice** the new head's cells AND recurrent state over the old body's cells, so the
recurrent layers have forgotten the conversation (the server never does this).

Median |difference| in logits from exact_B, and first choices changed, of 384 positions a pair:

| way | 10 to 100 | 100 to 10 | 10 to 50 |
|---|---|---|---|
| noise_B | 0.29 / 0 | 0.23 / 2 | 0.21 / 3 |
| old_A (nothing changed) | 2.20 / 36 | 3.98 / 28 | 2.77 / 14 |
| check_AA | 2.21 / 37 | 3.94 / 28 | 2.78 / 14 |
| **stale_body** | **1.76 / 25** | **3.99 / 25** | **1.67 / 10** |
| llama_splice | 2.38 / 15 | 2.43 / 12 | 2.35 / 22 |

- **How the reply opens.** At 100 this model starts "We need answer ...", at 10 "Let me work through ..." or "The user is asking ...".
  Between 10 and 100 stale_body opened the OLD way in 12 of 12, llama_splice the new way in 12 of 12. (10 to 50 mostly opens alike;
  where it does not, stale_body went one each way.)
- **How long it writes.** One ask of the three separates the levels (the lamp's decay). Whole replies in tokens, cap 1,500, at 408 / 3,027:

| swap | old_A | exact_B | stale_body |
|---|---|---|---|
| 10 to 100 | 288 / 314 | 1,500+ / 1,500+ | 730 / 1,500+ |
| 100 to 10 | 1,500+ / 1,500+ | 288 / 314 | 1,500+ / 1,500+ |
| 10 to 50 | 288 / 314 | 842 / 1,453 | 268 / 305 |

- So four of the six stayed at the old level, one went part of the way, one followed. On the other two asks the lengths do not rank the
  levels at all, exact_B included.
- **Why, as far as it shows.** 48 of the 64 layers are recurrent, and their state is the old head's. llama_splice changes that state and the
  opening changes with it; stale_body changes the attention cells alone and it does not. The same as Kimi K3.1 (KIMI_LEVELS.md §3); Inkling's
  recurrent part is a short convolution that forgets its head, and there the level took (section 3).
- **Read the medians, not the maxima.** check_AA, with no head changed, is 0.6 to 4.4 from old_A at most in 16 cases, and 11.9 and 8.5 in
  two. Its replies open as old_A's: the assembly is sound.
- The probe's "reasoning tokens" are empty here (it looks for a channel's closing token, which this family does not declare): the lengths
  are whole replies. Three asks, greedy, one body text: weak on sizes, clear on direction.

### What was measured before, and on which model

Nothing of this kind on the 27B is on record. What is:
- **2026-10-11, Qwen3.5-0.8B, CPU** (`dev/caching/HYBRID.md` §6): heads PADDED to 416 tokens on the same architecture (qwen35). Installing one at turn 0
  was right, a mid-session splice (llama.cpp's own) "silently wrong", a replay right, at 49, 392 and 1,176 tokens of history. Its
  conclusion: "Never splice a recurrent seat." This is likely what the operator remembers; the method it found good is the replay.
- **2026-12-04, Qwen3.8-27B** (HEAD_SWAP.md §5): which head under which gate thinks. Whole prompts, no session, no splice.
- **2026-12-15, Qwen3.5-0.8B, CPU** (section 3): the stale-body splice, bodies of 74 to 3,526 tokens. It carried a CODEWORD, which attention reads out of the head. The
  level line there was made up, and moved the logits by 1.0 in all, so it could not tell the ways apart. Section 3 said then that a level "is a disposition, and part of it
  could live in the recurrent state". It does.
- **2026-12-15 to 17, Inkling 2 Mini** (sections 3, 6 to 8): the level took, and the splice was merged on that model's evidence.

### What the server does, and what a replay costs

- A later turn at another level takes the splice. Only when the drafter's last step left rejected rows waiting is the seat cleared and the history read again,
  which is exact (`reasoning_head_replays`). On Inkling that was 7 of 46 changes and 3 of 33 (sections 6 and 7); on this model it is not counted. So the drafter
  does not make the level right, it makes it right now and then.
- **The read speed of this config**, from the stored arm's log (`tier_20261220-225153`, calls that read 4,000 tokens or more): about 1,200 tokens a second.

| one re-read before a session's last turn | sessions | history, median / p90 / most | seconds, median / p90 / most |
|---|---|---|---|
| play test, then its verdict | 425 | 25,600 / 84,300 / 231,700 | 21 / 70 / 193 |
| diagnosis, then its conclusion (some are escalations) | 202 | 25,400 / 60,100 / 94,900 | 21 / 50 / 79 |

- For the whole arm: 3.7 hours on play-test sessions that lasted 11.5, and 1.5 on diagnoses that lasted 8.6. (That arm thought at the top level on
  every turn; sessions whose routine turns are brief will be shorter, and so will their histories.)
- A session pays once a CHANGE of sentence, not once a turn: 10, 10, 75 is one. A turn at 0 changes nothing.
- A replay takes a head of any length, so with it the padding serves nothing.

### The operator's ruling: no history is read again for a level (2026-12-31, about 22:00)

> I would prefer not to reread history as it can be very expensive even with good speed. Since this is looking like a more global problem
> for hybrids, (I assume Deepseek as well), it can wait until the Kimi strategies are tested. I now recomend using the faster Qwen 3.8 27B
> as the canary instead of Kimi for the planned tests. I thought we proved that this worked in ops sessions for Deepseek though.

So the re-read is not built, and the strategies planned for Kimi are tried on this model first (the canary, below).

**What is served meanwhile: the top level for every request**, on the 27B's configs and Flash-Next, as every stored measurement was made. The operator, about 23:15:

> Serving Qwen 3.8 27B at max on the rig with dflash and ideally swarm is fine, just not as economical as it could be. It still represents a strong fast model well
> like this.

The Mac's sixteen-seat config keeps what it serves: no thought at 0, and the low sentence whatever else is asked.

### DeepSeek-V4.1-Flash-1214: what is on record

**The ops sessions were Inkling 2 Mini's** (sections 6 and 7, 2026-12-16), not DeepSeek's. What DeepSeek has is of 2026-12-19
(`dev/moe_stream/ds41_port/README.md`, "A session changes level"; raw files in `dev/moe_stream/results/ds1214_20261219/session_levels/`):

1. **The probe of this section, on DeepSeek** (`probe_100_10.json`, exact routing, 100 to 10, two asks, bodies of 613 and 2,023 tokens,
   64 positions each). The README quotes only its one-token-a-pass control (`probe1_100_10.json`, one case). All four cases, median
   |difference| in logits from exact_B, and first choices changed:

   | ask / body | noise_B | old_A | **stale_body** | free reply, tokens: old_A / exact_B / stale_body |
   |---|---|---|---|---|
   | 1 / 613 | 0.73 / 0 | 1.89 / 1 | **1.16 / 2** | 323 / 521 / 289 |
   | 1 / 2,023 | 0.80 / 1 | 2.03 / 2 | **1.37 / 1** | 274 / 319 / 368 |
   | 2 / 613 | 0.67 / 1 | 1.88 / 3 | **1.01 / 1** | 481 / 308 / 440 |
   | 2 / 2,023 | 0.71 / 1 | 1.84 / 3 | **0.94 / 5** | 492 / 453 / 381 |

2. **One served session**, lean 1, seven turns at 10, 10, 100, 50, none, 0, 50, history up to 2,705 tokens: `effortPoint` as asked each time, no reasoning
   at 0, the code word of turn one recalled at turn seven. `effortPoint` says which head was put in place, not that the model followed it. Each turn
   had its own question, and there was no second session at one level to set it beside.

**Is it the same kind of evidence?** (1) is the same instrument, so yes in kind: 256 positions where Qwen has 384 a pair, one direction, no history past 2,023 tokens. What it says:
- **The splice moved the next turn toward the new level in all four cases**: its distance from the exact read is 51 to 68 % of what leaving the old head in place gives
  (here, on Qwen, 80 %, 100 % and 60 %), and that noise alone is 36 to 39 %. Part of the way, where Qwen's 100 to 10 went none.
- **It cannot say that the model then THINKS at the new level, because the level did not show there even when read exactly.** Every reply, at 100 and at 10,
  opens "We need answer", so there is no opening to read; and the exact reply at 10 was longer than the old head's at 100 in two of four. The stateless
  check of the day before found the same (75 wrote 1,020 tokens of reasoning, 100 wrote 699).

**Inside or outside the problem?** Outside its cause, as far as is known: what held the level on Qwen and Kimi is a recurrent state that has read the old
head and carries it on without end, and DeepSeek-V4.1 has none. llama.cpp files its memory with the recurrent ones, but it is attention over raw and compressed
rows (`llama-kv-cache-dsv4.h`: what it keeps besides is the compressor's buffer of the last few rows), and the new head's rows can be read by every later token. What stays stale is the body's rows. So neither "it works" nor "it fails" is proven.
**Not shown by any record:** the level in the length or the manner of a reply after a splice; a raise; a history above 2,705 tokens; a level against the same history read exactly in a served session;
quality. The README says as much ("Not measured").

**The models with attention alone** (gpt-oss, Muse, Gemma, Mistral) have no such state either, and are outside by the same reasoning. On record:
- June 2026: 16 alternating turns and a 54-minute agent run on gpt-oss, 237 swaps in 13 sessions of up to 39 turns, "0 corruption". That is that the memory stayed whole.
  No table of reasoning by level after a swap was found.
- 2026-12-04, gemma-4-12b (HEAD_SWAP.md §5): a session that went from off to 100 thought again after the splice, in both repeats, and did not under the off head. The plainest proof on file that
  a level follows there, and it is on and off, not depth.
- Nothing of either kind for Muse or Mistral was found.

### The canary: the Kimi screen's comparison on this model

`splice_parts.py` (from branch `kimi-tail-copy`) now runs a config that is not streamed, on the plain hybrid memory, with heads rendered at two efforts. It came
through its own identity checks on a tiny random model of this architecture, on the CPU; it has not been run on the 27B.

- **Arms:** `old` the head kept; `splice` what the server does; `head` (N of 0), `tail:512`, `tail:2048`, `tail:8192`, `tail:16384` the last N tokens read again; `replay` the reference; `replay2` the
  same with other seeds; `noise:256` the same in smaller decodes, the scale.
- **Why such N.** A tail starts from the NEW head's own recurrent state, so the level is there at N of 0 (`head` is the `llama_splice` above, which opened the new way 12 of 12). N buys
  back the conversation, which 48 of 64 layers have otherwise forgotten; Kimi's 32 and 128 cannot ask that of 25,000 to 84,000 tokens. At 1,200 tokens a second:

  | N | 512 | 2,048 | 8,192 | 16,384 | all, median session | all, p90 |
  |---|---|---|---|---|---|---|
  | seconds | under 1 | 1.7 | 6.8 | 13.7 | 21 | 50 to 70 |

- **The heads must still have one length, for a tail too.** Its recurrent state starts from the new head's own and would not care; but the attention rows of the body before the tail are the OLD
  ones, in 16 of 64 layers, and they keep their positions. Brief to top is 12 tokens longer, so a new head of its own length would stand on the body's first 12 positions. If a tail is ever
  served, the padding comes back with it, or a way to move the rows.
- **Read for each arm:** KL from `replay` over 512 forced tokens and the first choices changed (beside `noise:256`), the closing tag's probability, the first token's distribution
  against `replay` and `old`, samples with their openings, reasoning lengths and whether they were cut, recall of an early detail, and what the change cost.
- **Cases:** five stored sessions of the rig's arm (never in the repository): three verdicts behind play tests, 10 to 100, bodies of 24,475, 61,217 and 78,785 tokens; two diagnoses'
  last turns, 100 to 10, 25,298 and 58,598.
- **Its limit:** every stored history was WRITTEN at the top level. The drops are real cases; in a raise the old, brief level is only in the head and not in the earlier answers, so a splice is flattered there.
  Brief histories come with the first missions served by request.

## 10. How far back the recurrent layers reach: a price from the model file (2026-12-31)

The operator: "Thinking about the hybrid arcitectures, is it possible to estimate the gate decay from the info provided in the gguf headers? If so, we can probably calculate the
expected reach back. We might be able to go shorter, but this might work to price the max."

**Yes as a prior, and not from the header alone:** the keys give the geometry, and two small unquantized tensors in each recurrent block give the decay. `recurrent_reach.py prior MODEL.gguf`
reads them and loads no model.

### The recurrence, as llama.cpp computes it (tree `plain-b13358` @ `4f72ceabe`)

- Each token: `S <- exp(g) S`, then `S <- S + beta k (v - S'k)'` with `k` of length one (`ggml/src/ggml-cpu/ops.cpp:11509-11534`).
- **Qwen** (arch qwen35; qwen3next and Flash-Next's qwen4exp the same): `g = ssm_a * softplus(alpha.x + ssm_dt.bias)`, one gate a head (`src/models/qwen35.cpp:424-428`). `ssm_a` is stored as
  `-exp(A_log)` (`conversion/qwen.py:477-478`). `x` is the block's input behind its RMS norm (`qwen35.cpp:179`).
- **Kimi K3.1** is Kimi Delta Attention: the same recurrence with another gate, `g = -5 * sigmoid(-ssm_a * (F_b F_a x + ssm_dt.bias))`, and one for each of the 128 key dimensions of each of 96 heads
  (`src/models/kimi-k31.cpp:443-462`; the -5 is the header's `kda.gate_lower_bound`; `conversion/kimi_k3.py:288-295`).
- Checked by number too: on a tiny random qwen35, the first block's gate worked by hand from the file equals what the graph computed (`test_recurrent_reach.py`).

With the input's term at zero a gate has a time constant of `-1/g` tokens, and under 1 % of what it held is left after 4.6 of them.

### Qwen 3.8 27B (UD-IQ4_XS): 2,304 gates in 48 blocks, read at 1,200 tokens a second

Time constants, tokens: median 37, 90 % 1,457, 99 % 3,713, longest 26,159 (blocks 1, 0 and 33 have one over 10,000). "Drawn" is the same with the input's term given the size it has for an input in no
particular direction, averaging nothing (median 21, 90 % 552, 99 % 1,480, longest 10,894).

| tail of N | read in | state older than the tail, mean | gates that still hold 1 % of it | the same two, drawn |
|---|---|---|---|---|
| 512 | 0.4 s | 17.1 % | 38.4 % | 8.5 % / 30.0 % |
| 2,048 | 1.7 s | 5.5 % | 23.7 % | 1.3 % / 12.6 % |
| 8,192 | 6.8 s | 0.5 % | 7.0 % | 0.06 % / 0.5 % |
| 16,384 | 13.7 s | 0.1 % | 1.1 % | 0.02 % / 0.1 % |
| **6,713** (drawn 2,544) | 5.6 s (2.1) | 0.8 % | 10 % | |
| **17,104** (drawn 6,818) | **14.3 s** (5.7) | 0.09 % | 1 % | |
| 120,466 (drawn 50,169) | 100 s (42) | 0 | none | |

**So the maximum worth trying is about 17,000 tokens, 14 s**, against 21 s for the whole history at the median session and 70 at one in ten. All gates is no target: it is longer than nine sessions in ten.
The canary's arms (512 to 16,384) span the curve.

### Kimi K3.1 Pro (mix-d): 847,872 gates in 69 of 93 blocks, read at 30 tokens a second

Time constants: median 43, 90 % 1,178, 99 % 20,351; some never forget (block 0 above all). The input's term is small here and "drawn" changes little.

| tail of N | read in | state older than the tail, mean | gates that still hold 1 % of it |
|---|---|---|---|
| 128 | 4 s | 27.9 % | 57.3 % |
| 512 | 17 s | 14.1 % | 34.8 % |
| 2,048 | 68 s | 6.0 % | 18.0 % |
| 8,192 | 273 s | 2.1 % | 7.6 % |
| 5,426 | 181 s | 2.9 % | 10 % |
| 93,778 | 52 min | 0.3 % | 1 % |

Half the gates are as quick as Qwen's; the slow tenth is far slower, and a tail never reaches the last of it by decay. That agrees in direction with the Kimi screen, where a tail of 2,048 took the level and still stood farther
from a reread than the splice did; the splice keeps those slow gates' content.

**Flash-Next** (qwen4exp) carries the same tensors and the same formula (`src/models/qwen4exp.cpp:1410-1414`). Its file is on the Mac, so it was not read here. **Inkling 2 Mini** has no decay gate: a short convolution.

### What the prior leaves out, and which way each errs

| left out | its size | the true reach is |
|---|---|---|
| the input's own term in the gate | The file bounds it at 93 (median gate, \|alpha x norm\| times the root of the width) against a bias of -3.2, which bounds nothing. An input in no particular direction gives 1.3, the "drawn" figures. Its real mean needs activations. | on the delta rule shorter, if it averages nothing (softplus is convex); either way, if it does not |
| the erasure along each token's own key (`beta`) | not in the file | shorter |
| the blocks below | In the tail a block's input comes from blocks whose state is still wrong, so a quick gate is fed wrong values until the slow ones below it settle. Block 0 and 1 hold two of the three slowest. | longer |
| the attention layers' rows from before the tail, 16 of 64 layers (Kimi 24 of 93) | They stay the old head's for good, whatever N. | not priced by any gate |
| what a lost share costs | A slow gate may hold what matters most, or nothing. | unknown: recall and the judged answers say |

### The measurements that replace it

1. **The state itself:** `splice_parts.py reach` builds each state and sets its recurrent matrices beside the exact reread's, a distance for each block and head. Reading only, no generation. In the first recurrent block the input is the
   same in both, so there it is the gates and the erasure alone. For the five stored cases, N of 0 to 32,768: about 20 minutes (25 with the arms of section 11).
2. **The decay really applied:** `gate_reader.cpp` reads the gates and `beta` off the graph along a whole stored session, in one pass, and `recurrent_reach.py gates` multiplies them up over the last N tokens and sets them beside the prior.
   The five sessions, each to the end of its history, are 258,000 tokens: 4 minutes at the config's read speed, and slower by what the callback costs, which is not measured.

Neither needs a change in the llama.cpp tree: the state comes through the PARTIAL sequence state, the gate is a named tensor. Both passed on tiny models on the CPU; neither has run on the 27B. The gate reader takes a model that
fits the cards, so not Kimi as it is streamed.

## 11. A sketch of the history before the tail (2026-12-31)

The operator, of section 10: "With that result for Kimi it is not looking great for the method to work with the model, so I suggest a restricted tail given its speed and perhaps random or
attention based sampling of the full history if plausable. Qwen is looking pretty decent though."

**In short.** It can be done in the trees as they are, and it is in the instrument. Counted by the gates alone, chunks from the past always do worse than a tail of the same cost. They can only win if old tokens say something the recent ones
do not, or if they are chosen well. `reach` can show that in minutes, before any reply is sampled.

### Can chunks be read again at their own positions? (tree `plain-b13358` @ `4f72ceabe`)

| step | what the code does | so |
|---|---|---|
| let a chunk's old cells go from the middle | The recurrent cache refuses a removal only at or before its own position, and is asked first (`src/llama-memory-recurrent.cpp:202`, `llama-memory-hybrid.cpp`, `seq_rm`). The attention cache takes any range. | put the head's state just before the first chunk FIRST, then remove |
| read on past a gap | The batch check compares with the smaller of the two caches' ends, which is the recurrent one's. **Qwen** (M-RoPE, four positions a token): it asks only that positions grow (`src/llama-batch.cpp:469`). **Kimi** (one position a token): they must follow, or the decode is refused (`:508`). | Qwen: several chunks even in one decode. Kimi: rewrite the state's position for each chunk, as the instrument already does for a tail |
| what a chunk sees | Its own cells again at their positions; later ones are masked (`src/llama-kv-cache.cpp:1843`). | the new head, the old rows before it, and earlier chunks read again. Never the future |
| what the recurrent state does over a gap | **Nothing, and it says nothing** (the warning at `llama-memory-recurrent.cpp:721` is for one-position models). | the state is carried as it is |

**What is wrong in principle.**
- **The gap's decay is never applied.** What stood in a slow gate before the gap, the head's own imprint above all, weighs too much. This is true of a plain tail too: it starts from the head's state at full strength. In a full read of 42,500 tokens Kimi's slow gates would keep
  0.1 % of it (time constants of 1,000 to 10,000) or 27 % (above). **It can be put right without a tree change:** the state is taken out, each gate's part scaled by what the prior says it would have left, and put back. That is `-decayed`. It costs a round trip a gap (150 MiB on Qwen,
  443 on Kimi) and allows one chunk a read. It applies the prior's decay, not the real one, and no erasure.
- **The rows of what was not read stay the old head's**, as under a tail. The chunks' rows are fresh.
- **A chunk begins in mid-sentence.** The attention layers still see the real text before it. The recurrent layers see a jump, and their short convolution holds three tokens of the wrong text. Small for chunks of 256.

### What a sketch can give, by the gates

Of the state a full read leaves, the share the tokens read would have written, mean over the gates; slow: a time constant over 1,000 tokens.

| Qwen, 60,000 tokens | reads | quick | slow (15 %) |
|---|---|---|---|
| tail:2048 | 1.7 s | 99.4 % | **66 %** |
| sample:4x256+1024 | 1.7 s | 97.3 % | 44 % |
| tail:8192 | 6.8 s | 100 % | **97 %** |
| sample:16x256+4096 | 6.8 s | 100 % | 87 % |
| sample:28x256+1024 | 6.8 s | 97.7 % | 52 % |

**A tail wins at any price, and must:** each gate weighs a token by its age, so for every gate the most recent N tokens are the N that weigh most. The count leaves out one thing, which is the whole case for a sketch: the delta rule erases. A token whose key was
written lately replaces what stood there, so recent tokens that repeat each other (a play test repeats its menu every turn) are worth less than they weigh, and an old one with a key of its own is worth more.

### The arms

`sample:KxM+N`: K chunks of M tokens drawn evenly with the seed, in order, then the last N. `sample-decayed:`, `tail-decayed:N`: the same with each gap's decay. `overlap:KxM+N`: below. In `reach`, in the sampled run, and (by chance only) in
`recurrent_reach.py prior|gates --arms`. `reach` prints the quick gates and the slow ones apart. **The test: at one cost, is `sample` or `overlap` nearer the reread than `tail` in the SLOW column?** If not, no reply need be sampled.
On a tiny model of this architecture, chunks that make up the whole body give the reread's state to the bit, and the state carried by hand over each gap reads as the jump does.

### Choosing by attention

| whose | cost | verdict |
|---|---|---|
| **the question's own words** (`overlap`): the chunks that share most with the turn, a token counting by how few chunks hold it | none: no pass, no model | **built.** Good where a turn names what it asks about; blind to meaning |
| one speaker's turns (the program's output, or the model's) | none | not built: the frames tell them apart, but nothing says which to keep |
| the full-attention layers' weights, as the OLD seat reads the turn | One more read of the turn (200 to 6,100 tokens, up to 5 s), not of the history. The fused attention never writes its weights down; the plain path names them (`kq_soft_max`, `src/llama-graph.cpp:3366`), which is a setting of the whole context and, at 80,000 cells and blocks of 512, 4 GB a layer. | no tree change, but a second context and a callback our binding does not pass on. Described, not built |
| **on Kimi, its own indexer**: it already picks the cells each token attends to (`indexer_top_k`, `src/models/kimi-k31.cpp`) | the same read of the turn; a small tensor of cell numbers | the natural way there, if chunks are worth reading at all. Needs the callback |

### Kimi

At 30 tokens a second. That is the speed of full blocks of 2,048; a micro-batch of 512 read at a third of it, and reads of 50 to 250 tokens at 7.4. So a short tail saves less than its length says.

| tail | read in | of gates 1,000 to 10,000 (9 %) | of gates over 10,000 (1.9 %) |
|---|---|---|---|
| 128 | 17 s at 7.4 | 6 % | 0.7 % |
| 512 | 17 s, more like 50 | 22 % | 3 % |
| **2,048** | **68 s, one block** | 58 % | 11 % |
| 4,096 | 137 s | 78 % | 21 % |
| 8,192 | 273 s | 92 % | 37 % |

(shares of a 42,500-token history's state)

- **The tail to try is 2,048, with `tail-decayed:2048` beside it**, which costs no more reading. 512 only if under a minute is needed.
- **A sample hardly touches the slow gates.** For a gate that never forgets, S tokens of a history of L wrote S/L of it: 2,048 of 42,500 is 5 %. One chunk of 2,048 before the tail (68 s more) takes the two columns from 58 and 11 % to 60 and 16 %; the same 68 s on a longer tail gives 78 and 21 %.
  To write half of the slowest gates a sketch must read half of the history, eleven minutes. So on Kimi a sketch is worth it only if the canary shows that few tokens stand for many.
- **The slow gates may not be the whole story of its screen.** At 42,502 tokens the tails of 128, 512 and 2,048 stood at 0.28, 0.29 and 0.25 from the reread, though their share of the slower column went from 6 to 58 %. What these three share is the head's imprint at full strength, the slowest 2 %,
  and the stale rows. `tail-decayed` tests the first.
- **The Kimi instrument can take the arms later.** This branch's file descends from kimi-tail-copy's. What Kimi needs is in it: a gate a key dimension, the prior's other formula, and the state carried by hand (`--one-by-one`, which it finds out for itself). Two cautions: chunks should be whole blocks of 2,048, and it was never
  run on Kimi's memory, not even a tiny one (this branch's binding does not know that bundle's capabilities).
