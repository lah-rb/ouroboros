# The head-swap stand-down: what it guards, and whether it needs to (2026-12-04)

**Update, later on 2026-12-04:** the operator approved (e) + (b), and the stand-down is removed. §1–§6 are the
analysis as it stood before the change (line references are to the code of that morning); §7 records the change and
the probe rerun.

**Later still, 2026-12-04:** the pinned heads are now built as short-window grafts from the default head where that is
sound (`model.reasoning_head_graft`, default on; window 16), and as full prefills otherwise; the boot line names the
method and the reason. The swap rules below are unchanged. See [graft_probe/RESULTS.md](graft_probe/RESULTS.md) and
`dev/caching/CORPUS.md` §4.8.

The operator (2026-12-04, on QUESTIONS.md A6): "I need a little clarification for the issue with head swapping on
these families. I have not seen any evidence that it actually needs to be gated. so I would like a full explaination
and possibly tests before offering direction."

## 1. The two halves of a family's dial

A family's thinking dial can have two halves:

- **The head:** the system block at the start of the prompt. Some families put a reasoning line there: gemma's
  `<|think|>` token, hy3's `reasoning_effort:no_think|low|high`, step's `Reasoning: low|medium|high`, qwen3.8's
  effort sentence, DeepSeek's "Reasoning Effort: …" paragraph, tekken's `reasoning_effort none|high`.
- **The gate:** the generation prompt at the end of each turn. Gate families open or close thinking here. gemma
  closes with a pre-closed empty channel; qwen, step and hy3 close with a pre-closed `<think></think>` block or by
  omitting the opener; DeepSeek closes with `</think>`.

Where the head swap is on, a stateless completion renders both halves from the same effort, so they always agree.
Only a resident SESSION can make them disagree, because its head is computed once and kept in the KV cache across
turns. (Correction, dev/effort_line/HYBRID_CHECK.md: where the swap is OFF, which includes every hybrid config today,
the head stays at the config's `default_effort` for completions too, and only the per-turn gate follows the request.)

## 2. What the head swap does, and what the stand-down blocks

Head swap (`model.reasoning_head_swap`, resident caches only) pins one head per distinct line at warmup. Then:

- **Turn 0** of a session installs the head of the requested point (a whole-sequence replace,
  [llama_cpp_backend.py:2870](../../llmvp/inference/backends/llama_cpp_backend.py#L2870)).
- **Later turns** splice only the head span, and only when the two heads have the same token length; otherwise the
  splice is refused and the turn runs on the current head
  ([:2965](../../llmvp/inference/backends/llama_cpp_backend.py#L2965)).
- **The gate** is rendered fresh every turn from that turn's effort.

The stand-down ([:474-488](../../llmvp/inference/backends/llama_cpp_backend.py#L474)) makes install and splice
return False on "gate families", defined since 12-04 as families whose points disagree on `think`. Sessions then
keep the default head, and only the gate moves per turn. Stateless completions are not affected.

**Live effect today: gemma-4-31b only.** It is the one resident config with the swap on and a gated family. Of the
other gated families: step37 has no resident cache; the qwen3.8 configs run the restricted hybrid profile on this box
(`hybrid_batched`, which forces the swap off) and a fixed thinking policy on both machines; DeepSeek runs a windowed
cache (the same restricted flag); hy3 has no swap configured. (Correction, HYBRID_CHECK.md: being a hybrid does not
mean having no resident cache. qwen3-next and Inkling run it on the Mac. No hybrid config sets `reasoning_head_swap`
today, on either machine.)

## 3. Why it was added: 2026-08-21

The gemma-4-31b gate arm produced **0 thought channels in 117 calls**; the 08-02 arm had thought 36 times (commit
6a87acae). Two things had to be true at once:

1. **gemma's switch is in its head.** The 07-22 padding probe (gemma-4-31B on the Mac,
   [gemma_pad_probe.py](../gemma_pad_probe.py)) found that a head without `<|think|>` under an open gate behaves
   like no activation at all: an empty thought channel, about 39 output tokens, against about 131 with real
   reasoning when `<|think|>` is present.
2. **Nothing put the thinking head back.** plan_interaction asks for low at turn 0 of every session, so turn 0
   installed the off head. The commit records "zero splice logs, zero refusal warnings — separate defect, still
   open".

**The open defect, found today:** the session manager splices only when a turn carries an effort
([session_manager.py:759](../../llmvp/core/session_manager.py#L759): `elif effort is not None`). A turn with no
effort keeps whatever head is installed, but its gate is rendered at `default_effort`
([:870-879](../../llmvp/core/session_manager.py#L870)). After a turn-0 off head, every turn without an effort ran
with an open gate on a head that cannot think. That is why no splice was ever logged, and it is still in the code:
the A3 ruling (an absent effort means `default_effort`) holds at the gate but not at the head.

## 4. Where the rule misses

The hazard needs two conditions: **a head that carries the switch**, and **that head left installed under an open
gate**. The rule keys on neither: it keys on the gate ("the points disagree on `think`").

- **Too broad:** families whose head carries only depth are blocked even though any of their heads can think when
  the gate opens. They lose per-turn depth for nothing.
- **Too narrow:** the sticky head is not specific to gate families. muse (ungated) "rode its LOW bake through every
  tier arm", which the 08-21 commit names as the same class. tekken (ungated, swap live on mistral-medium-3.5)
  carries its whole switch in the head: a session that starts at 100 installs `high`, and every later turn without
  an effort keeps thinking at high although the config rests at 10 (`none`).

| family | where on/off lives | what the head carries | head tokens per point | splice legal | swap live today | evidence |
|---|---|---|---|---|---|---|
| gemma | head (`<|think|>`) and gate | **the switch** | 15 / 15 (padded) | yes | gemma-4-31b, stood down | 07-22 (31B); 08-21 arm; **§5 today (12B)** |
| hunyuan3 | head (`no_think`) and gate | **the switch** | not measured (Mac only) | unknown | no swap | its config: a no_think head with an open opener closed at once (19 chars of thought, against 7.1k with the head at low) |
| tekken | head only (no gate) | **the switch** (ungated) | 12 / 12 | yes | mistral-medium-3.5 | its golden test; no gate exists |
| qwen38 | gate, and partly the head | **a partial switch**, and depth | 18 / 44 / 56 | **no** | no (hybrid) | **§5 today (27B)** |
| chatml (step37) | gate (the `<think>` opener) | depth (`Reasoning:` line; the off point reuses "low") | 5 each | yes | no (not resident) | step37 probe: low 961 / medium 1,143 / high 2,131 chars |
| deepseek4 / deepseek41 | gate (`</think>`) | depth | differ | no | no (windowed) | V4.1's S7 extraction: thinks with no effort line in the head |
| muse, harmony | none (always think) | depth | muse 26 each | yes | yes, ungated | — |

## 5. Tests run today

### Raw head × gate matrix

[head_switch_probe.py](head_switch_probe.py): LLMVP's renderer builds each pairing of a head at one effort with a
gate at another, run raw through llama.cpp. Four arithmetic word problems, two or three seeds, the model card's
sampling. Rows: [head_switch_probe/](head_switch_probe/).

**gemma-4-12b** (12 runs per arm; thought = text in the thought channel):

| head | gate | thought | mean thought chars |
|---|---|---|---|
| `<|think|>` | open | 9 / 12 | 943 |
| `<|think|>` | closed | 0 / 12 | 0 |
| **off (padded)** | **open** | **0 / 12** | 0 |
| off (padded) | closed | 0 / 12 | 0 |

- With the off head and an open gate, gemma opens the thought channel and closes it empty (`<|channel>thought
  <channel|>80`), every time. This reproduces the 07-22 finding on another size: **gemma's head is its switch.**
- With the thinking head and a closed gate, it stays quiet every time. **The gate alone is enough to close a turn**,
  so nothing is lost by keeping the thinking head on off turns.
- The 12B skips thinking on 3 of 12 easy prompts even when activated. Its thinking is elastic.

**Qwen3.8-27B** (8 runs per arm):

| head | gate | thought | mean thought chars |
|---|---|---|---|
| xhigh sentence | open | 8 / 8 | 379 |
| low sentence | open | 8 / 8 | 376 |
| **no sentence (the 0 point, the template's off form)** | **open** | **4 / 8** | 242 |
| xhigh sentence | closed | 0 / 8 | 0 |
| no sentence | closed | 0 / 8 | 0 |

- **The qwen3.8 head is a partial switch, not depth only** (my prediction was depth only). Without the sentence, the
  model closes `</think>` at once on half the open-gate turns.
- On these easy prompts, the low and xhigh sentences give the same thought length.
- The closed gate holds under either head.

### Sessions with the stand-down on and off

[head_swap_session_probe.py](head_swap_session_probe.py): gemma-4-12b as a resident batched config with the swap on
and `default_effort: 100`, driven in process through the real session manager. The stand-down is flipped per arm.

Two repeats, each turn a different word problem. "—" = the turn carried no effort.

| arm | stand-down | efforts by turn | thought by turn (rep 0 / rep 1) | head swaps |
|---|---|---|---|---|
| P (production) | on | 0, —, 100 | no, **yes**, yes / no, **yes**, yes | none |
| A | off | 0, 100 | no, **yes** / no, **yes** | install, splice |
| B | off | 0, — | no, **no** / no, **no** | install only |
| C | off | 100, 0, — | yes, no, **no** / yes, no, **no** | install, splice |
| D | off | 100, —, 100 | yes, yes, yes / yes, yes, yes | install only |

- **B and C reproduce the 08-21 failure on demand.** The turn without an effort renders an open gate at
  `default_effort: 100`, but it runs on the off head the previous effort left. gemma opens an empty channel.
- **A shows the splice itself works on gemma** (the padded heads are both 15 tokens). A turn that asks for 100
  explicitly gets `<|think|>` back and thinks.
- **P shows what the stand-down buys:** the session never leaves `<|think|>`; the gate closes the 0 turn and opens
  the others.
- **The quiet answers were often wrong.** The sheep problem's answer is 27; the turns that could not think answered
  18 and 36.

### Does a thinking head under a closed gate move the reasoning into the answer? (the operator's follow-up)

Option (b) keeps the current thinking head on an off turn and closes the gate. On Qwen3.8 that is an untrained
pairing: the template's off form drops the effort sentence. The operator: "I want to make sure it does not try to
reason in the chat block if xhigh is left in the space with the gate."

Qwen3.8-27B, gate closed (`<think>\n\n</think>\n\n` prefilled). Eight problems with known answers, including two that
invite working in the open (a 12-step staircase count and a clock angle), 3 seeds, 24 runs per arm. Reasoning markers
are phrases such as "wait", "let me double-check", "actually,", counted in the visible answer.

| head | answer chars, mean / median | reasoning markers | correct | re-opened `<think>` |
|---|---|---|---|---|
| none (the trained off form) | 1,920 / 1,541 | 23 | 21 / 24 | 0 |
| low sentence | 1,638 / 1,122 | 19 | 23 / 24 | 0 |
| xhigh sentence | 2,039 / 1,491 | 21 | 20 / 24 | 0 |
| *reference: xhigh, gate open* | *132 after 1,355 chars of thought* | *0* | *20 / 24* | *24 / 24* |

- **No: the xhigh sentence does not push reasoning into the answer beyond what the trained off form already does.**
  - Its mean answer is 6 % longer, and its median 3 % shorter.
  - Its marker count is level (21 against 23).
  - It never re-opens the think block.
- **Every closed arm reasons in the answer on hard problems, whatever the head.** The staircase takes 6–7k chars of
  visible working in all three: the model has nowhere else to work. That is the off state's own behaviour, not the
  head's.
- **The low sentence gives the shortest answers.** It is the most likely head on an off turn under (b) in a session
  that thinks lightly.
- The open-gate reference spent its 4,096-token cap thinking on the staircase on all three seeds, so it gave no
  answer there.
- On the train problem ("answer with the number"), the no-sentence and xhigh arms gave a bare wrong number on every
  seed. The low arm wrote a short working and got 2 of 3.

**What the tests settle:**
1. Under today's code, gemma does need protecting: with the stand-down off, sessions lose thinking exactly as the
   08-21 arm did.
2. What causes it is the sticky head (a turn without an effort keeps the last head), not the swap itself.
3. A closed gate silences a turn even on a thinking head (gemma 0 / 12; qwen3.8 0 / 8; hy3's config records zero
   thought). So the off head never needs to be installed on a family that has a gate.

## 6. Options

The options in QUESTIONS.md A6 still stand: (a) keep it, (b) never install a non-thinking point's head, (c) a family
flag, (d) splice only between points that agree on `think`. Today's findings add one:

- **(e) The head follows the turn.** A turn without an effort splices to the `default_effort` point's head, the same
  point its gate is rendered at. Head and gate then always agree, as in a stateless completion. This fixes the sticky
  head for every family: gemma, hy3, muse, tekken.

**Recommended: (e) and (b) together, then remove the stand-down.**

- **(e)** A turn without an effort uses `default_effort` for the head as it already does for the gate.
- **(b)** On a family with a gate, a turn whose point does not think keeps the current head, and the gate closes it.
  The off head is never installed, so a later turn's open gate always finds a head that can think.

What each family gets:

| family | under (e) + (b) |
|---|---|
| gemma | never leaves `<|think|>` when resting at 100: today's behaviour, without a special case |
| hy3 | swaps between low and high, never to no_think (its splice lengths are unmeasured; a refused splice leaves a thinking head) |
| chatml (step37), deepseek4/41, qwen38 | per-turn depth wherever their caches allow a swap and the head lengths match (step37: 5 tokens each). qwen3.8 and DeepSeek: none on today's configs (correction, HYBRID_CHECK.md); as hybrids they
could at most fork a head at turn 0, never splice |
| tekken | has no gate, so it keeps installing `none` for 0 (its lengths match); (e) stops a 100 head from sticking |
| muse | stops a low head from sticking |

One edge remains: a family whose resting point does not think and whose splice to a thinking head is refused. hy3
would be one if it rested at 0, and its config already rests at 50 for that reason. The splice refusal should then
log a warning that names the lost thinking.

**Tests that would come with the change:**
- unit tests for (e) and (b) beside the existing head-swap tests in `llmvp/tests/test_pool_scaling.py`;
- a session-manager test that a turn without an effort splices to the default head;
- the session probe above rerun with the stand-down removed: arms B and C must think.

## 7. After the change (2026-12-04, (e) + (b), stand-down removed)

The operator approved (e) + (b) and the removal of the stand-down on 2026-12-04.

### What changed

- **(e) The head follows the turn.**
  [session_manager.py:763](../../llmvp/core/session_manager.py#L763): the head-swap branch now runs on every resident
  turn, not only `elif effort is not None`.
  - Turn 0 installs only when the turn carries an effort. Without one, acquire's fork already holds the default head.
  - Later turns splice with the turn's effort. None resolves to `default_effort`, so the head goes back to the
    default point's head, the same point the gate renders at. It is a no-op when that head is already installed.
- **(b) A gated family never installs a non-thinking head in a session.**
  `_session_keeps_head` in [llama_cpp_backend.py](../../llmvp/inference/backends/llama_cpp_backend.py) applies to
  install and splice. A point with `think` false on a gated family keeps the current head and logs "reasoning head
  kept"; the gate closes the turn.
  - tekken is not gated (its "none" thinks), so its "none" head still installs.
  - chatml's 0 point reuses the "low" line. A 0 turn still installs nothing.
- **The stand-down is gone.** `_reasoning_gate_family` became `_reasoning_gated`. Install and splice no longer return
  False on gate families.
  - Stateless pool completions on gate families now install the requested point's head, off heads included, as
    batched completions already did. Head and gate then agree as in the template; (b) is a session rule only.
  - A gate family with the swap off still logs at debug, not "ignored": the gate applies its `think` (the 08-22
    lesson). A native-range value (deepseek41) has no pin and is debug for the same reason.
- **The edge case warns.** If a turn's point thinks but the head stays on a non-thinking point's head, the log gets a
  WARNING "THINKING LOST this turn …" that names the cause, and the turn runs on. The causes are a refused splice
  (unequal lengths) or a missing pin. Only a config whose `default_effort` rests on a non-thinking point can reach it.
  "Non-thinking head" means a line that only non-thinking points render (`_reasoning_quiet_lines`: gemma's padded
  off line, hy3's no_think, qwen38's empty sentence, not chatml's "low").
- **Found while wiring (e):** a batched seat's head tracker (`_reasoning_current`) was not reset when the seat was
  re-prepared for a new session ([batched_engine.py](../../llmvp/inference/batched_engine.py), `prepare_seat`).
  The pool path resets it in `_resident_restore_static`. A stale tracker made a splice to the last session's line
  look "already installed", so the turn ran on the default head. It is reset now.

Tests (`llmvp/tests/test_pool_scaling.py`):
- (b) for gemma, chatml and hunyuan3 (pool and batched);
- hy3 swapping between its thinking heads;
- gemma resting at 0;
- tekken still installing "none";
- a gated completion installing the off head;
- the WARNING edge, pool and batched, and its absence between thinking heads;
- three session-manager tests that drive `SessionManager.session_turn` against the real backend's install and splice:
  a turn without an effort splices back to the default head, and turn 0 without one calls nothing.

### The session probe, rerun

Same config, seeds and tasks as §5 (gemma-4-12b, batched resident, swap on, `default_effort: 100`, two repeats).
There is no switch to flip any more, so every arm runs the production code. The arms keep their effort sequences.
Rows: [head_switch_probe/gemma12b_sessions_after.jsonl](head_switch_probe/gemma12b_sessions_after.jsonl); the
before rows are unchanged in `gemma12b_sessions.jsonl`. "—" = the turn carried no effort; numbers are thought chars.

| arm | efforts by turn | before (rep 0 / rep 1) | after (rep 0 / rep 1) | head swaps after |
|---|---|---|---|---|
| P | 0, —, 100 | no, yes 729, yes 1,457 / no, yes 1,635, yes 1,089 | no, yes 729, yes 1,457 / no, yes 1,635, yes 1,089 | none |
| A | 0, 100 | no, yes 232 / no, yes 1,321 | no, yes 729 / no, yes 1,635 | none |
| B | 0, — | no, **no** / no, **no** | no, **yes 729** / no, **yes 1,635** | none |
| C | 100, 0, — | yes 450, no, **no** / yes 2,612, no, **no** | yes 450, no, **yes 1,460** / yes 2,612, no, **yes 6,524** | turn-0 install only |
| D | 100, —, 100 | yes, yes, yes / yes, yes, yes | identical to before | turn-0 install only |

- **B's and C's effort-less turns think now.** In the before run they opened an empty channel on the off head.
- **P is quiet at 0 and thinks after**, unchanged.
- **Every turn of every arm ran on `<|think|>`.** The probe records the seat's head after each turn. The eight 0 turns
  logged "reasoning head kept"; no THINKING LOST warning fired.
- **A turn without an effort and an explicit 100 now serve the same thing.** With the same seed and the same KV, A's
  and B's turn 1 are byte-identical to P's turn 1 (729 and 1,635 thought chars). P and D are identical to their
  before rows.
- The one swap in C and D is turn 0's install at 100. It re-forks the default head, as before, and changes nothing in
  the content.

Outside this change's files, still describing the stand-down: `llmvp/configs/reference.yaml` (≈ line 193),
`llmvp/formats/chatml.yaml` (≈ line 142) and `questions/formats.md` #18.
