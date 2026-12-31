# Kimi K3.1 Pro's thinking level: what was measured (2026-12-29)

Kimi K3.1 Pro states its thinking level in a system message at the very top of the head: `thinking_effort=low`, `high` or `max`, and no message at all with thinking off. This record is the day's measurements of what serves a level on the rig, and of why a level cannot be changed inside a session.

**What holds.**

1. **A level is served by the head a request starts on.** With one head for every level, low, high and max think alike. Under its own level's head a stateless request at low reasons less than half as long as at max.
2. **A session keeps the level it started on.** The model's memory takes no ranged copy, so no other head can go under a session's body. Where the tree's tail copy was tried, the new head was read and the reasoning still followed the old level.
3. **The recurrent state holds the old level.** Of the three things a spliced session carries over from its old head (attention rows, indexer keys, recurrent state), the recurrent state alone accounts for the miss.
4. **Nothing cheaper than a replay gives a fresh state.** A blank state and the head's own state are farther from the replay than the stale state; a state warmed on another turn helps in one case and hurts in the other; a re-read of the body's tail buys about the share of the body it reads.
5. **Level heads are pinned, two of them.** A pinned head costs one sequence of recurrent state (443 MiB). Low and max fit beside the served part at the full window; three do not.

Every reading below is greedy (temperature 0). The lab's own sampling (temperature 1.0, top-p 0.95) is not yet read: that confirmation is owed.

The terms: a *head* is the cached start of every prompt (the level message, then the persona). A *stateless* request holds nothing but its head and its own prompt. A *splice* puts another head under a session's body and leaves the body as the old head wrote it. A *replay* reads the session's whole history again under the new head, which is exact. Kimi has 93 layers: 69 recurrent (KDA) and 24 of gated sparse attention, whose indexer keeps one key a token (Kimi does not pool its indexer keys; `qwen4exp` and `glm5-next` pool them in fours).

## 1. The dial

One short question, stateless, reasoning tokens by effort (the served part at a 32,768 window, lean 0.5):

| | effort 0 | 10 (low) | 75 (high) | 100 (max) |
|---|---|---|---|---|
| one head for every level (the config until that day) | 0 | 122 | 123 | 125 |
| each level's own head (`reasoning_head_swap`) | 0 | 56 | 129 | 134 |

- With thinking off and a harder question, Kimi reasons in its answer (700 tokens to the cap on a counting question), as Inkling does.
- High and max read alike. The served config pins low and max and serves high under the max head (section 6).

## 2. Heads of one length: the filler

A splice wants both heads to have as many tokens. Kimi's are 68 tokens of level message at low and high, 67 at max and none with thinking off. `model.reasoning_head_padding` fills the difference with a reserved control token (`formats/head_padding.py`). What the filler does, against the template's own bytes (exact, four prompts, `dev/effort_line/head_padding_arms.py`):

| arm | KL | the floor | first choice the same, % |
|---|---|---|---|
| max head + 1 filler | 0.0024 | 0.0023 | 98.8 |
| off head + 68 fillers | 0.0046 | 0.0011 | 99.4 |
| max head with an empty thinking element, for a turn that does not think | 0.0543 | 0.0011 | 100 |
| max head with the answer opened (how a non-thinking turn is written today) | 0.0107 | 0.0011 | 100 |
| a thinking turn after a non-thinking one, as decoded against as the template writes it | 0.0058 | 0.0034 | 97.0 |

- The operator accepted the 68 fillers (2026-12-29: "The 68 filler option looks quite acceptable for the benefit it delivers"). The whole divergence is the answer's first token.
- **On Kimi the padding has no use as served:** a session keeps its head (section 3), and a stateless request and a session's first turn take a head of any length (section 7). It stays off.
- Changing the level alone moves the distributions far more than any filler: that is its purpose, and reasoning length is the measure that it worked.

## 3. A level changed inside a session

**It aborted the server at first.** Kimi's memory class (`llama_memory_hybrid_idx`: `kimi-k31`, `glm5-next`, `qwen4exp`) copies whole sequences only; the stale-body splice's ranged copy hit `GGML_ASSERT ... "partial seq_cp is not supported"`. Since `081ad19a` a session on such a cache keeps the head it started on (`HeadKept.NO_SPLICE`, health `reasoningHeadKeptNoSplice`).

**With a tail copy in the tree, the splice is sound and the level does not take.** Tree branch `kimi-tail-copy` (`llama_memory_hybrid_idx::seq_cp_tail`) and LLMVP branch `kimi-tail-copy`, both unmerged, card-checked: 12 splices, no fault, the gates pass. Reasoning tokens at a session's second turn (lean 0.5):

| question | max stays | low stays | low to max, spliced | max to low, spliced |
|---|---|---|---|---|
| rice | 127 | 55 | 52 | 94 |
| jars | 189 | 57 | 65 | 175 |

- The old level holds, 4 of 4.
- **The new head is read all the same.** Asked which value `thinking_effort` has, a session spliced from low to max names "max" and reasons for 18 tokens (low unspliced: 17; max unspliced: 51). It says max and thinks like low.
- **Read cold, the same prompts move toward the head's level:** low to max 52 to 103 and 65 to 94; max to low 94 to 79 and 175 to 82. So a replay would take most of a raise and part of a drop, and the history pulls too: a low head reasons 22 tokens after a low history and 79 after a max one.
- Moonshot's own guidance agrees with keeping a session's level: keep earlier reasoning in the history, pass the level with each request, and "Decide reasoning_effort before the conversation starts".

A correction to an earlier report of that day: one spliced turn was read as 600 tokens of scrambled text. It was coherent deliberation that ran to the cap; the record had been decoded from the candidates' pieces instead of the chosen tokens (`rows['token']` is the text). No splice gave garbage.

## 4. Which carried-over part holds the old level

The instrument is `dev/effort_line/splice_parts.py` on the LLMVP branch `kimi-tail-copy` (`plan | run | show`): it builds a session's second turn under each mix of fresh and stale parts and reads the same 128 forced tokens of the replay's continuation under each. Exact routing, greedy; mean KL against the replay, in nats.

| state of the turn | rice, low to max | rice, max to low | jars, low to max | jars, max to low |
|---|---|---|---|---|
| splice: rows, keys and recurrent state stale | 0.0684 | 0.0679 | 0.0505 | 0.0643 |
| splice with a fresh recurrent state | 0.0092 | 0.0042 | 0.0065 | 0.0039 |
| replay with the stale recurrent state | 0.0430 | 0.0655 | 0.0298 | 0.0593 |
| attention rows alone stale | 0.0100 | 0.0043 | 0.0073 | 0.0040 |
| indexer keys alone stale | 0.0016 | 0.0018 | 0.0012 | 0.0027 |

- **The recurrent state is the cause.** A fresh state takes 87 to 94 % of the splice's distance away; a stale state alone brings back 59 to 96 % of it. Stale attention rows cost what is left; stale indexer keys cost nothing that shows.
- The same state built two ways agrees to 0.001 to 0.002: that is the floor of the table.
- **Open: the cell layout moves a prompt row.** On CUDA the same rows copied into other cells move a prompt row's distribution by KL 0.03 to 0.15, and the continuation by only 0.001 to 0.002. The reading on file is that the tile attention kernel sums in half precision within a tile (`ggml-cuda/fattn-tile.cuh`); it has not been measured on its own.

## 5. States cheaper than a replay

A fresh recurrent state costs a replay: the whole history read again. The operator asked whether a state that costs nothing, or little, does as well (2026-12-29: "a blank state or a state frozen after a little generation"). Each state below is the splice with its recurrent state exchanged, on the two rice cases; mean KL against the replay over its own continuation, and in brackets the share of the splice's distance that is left. Exact routing, greedy; 90 minutes on the cards.

| recurrent state under the spliced head | low to max (body 93 tokens) | max to low (body 234 tokens) |
|---|---|---|
| stale: the splice | 0.0619 (100 %) | 0.0554 (100 %) |
| fresh: what a replay gives | 0.0088 (14 %) | 0.0031 (6 %) |
| blank: what a sequence has before its first token | 0.1520 (246 %) | 0.1350 (244 %) |
| the new head's own, as its pin holds it | 0.0965 (156 %) | 0.0596 (108 %) |
| frozen after the head, a neutral turn and 16 written tokens | 0.0813 (131 %) | 0.0496 (90 %) |
| the same after 64 written tokens | 0.0944 (152 %) | 0.0234 (42 %) |
| the head's state, then the body's last 32 tokens read again | 0.0596 (96 %) | 0.0561 (101 %) |
| the same with the last 128 tokens | the whole body | 0.0295 (53 %) |
| the whole body read again, cold: the method's floor | 0.0016 (3 %) | 0.0014 (3 %) |

- **No cheap state reproduces the fresh one.** A blank state is two and a half times farther from the replay than the stale state it would replace, and the head's own state is no better than the stale one: the recurrent state carries the session, not only the level, and Kimi's attention takes no position input, so what order the history had reaches the model through those layers alone.
- **A state warmed on another turn helps in one case and hurts in the other** (42 % left after 64 tokens going down, 152 % going up): not something to serve.
- **A partial re-read buys about its own share.** The last 128 of the body's 234 tokens take 47 % of the distance away, the last 32 nothing. There is no short tail that stands in for the history: the exact change of level is the replay, at prompt speed.
- Every state still answered the question right. What moves is the reasoning: a blank state reasons for 198 and 208 tokens where the replay takes 74 and 92.
- The splice's own distance reads 0.062 and 0.055 here and 0.068 in section 4: another continuation and another cell layout.

## 6. Pinned heads and what fits

Reading a level's head with every request costs about 65 s (1,910 tokens); a pinned head costs 443 MiB of recurrent state and is forked. The operator chose pins (2026-12-29: "Pinning the heads makes the most sense"), then low and max ("Try the low and max pins").

| shape (block 2,048, the 36.4 GB part) | after the boot, MiB a card | what happened |
|---|---|---|
| three pins, split 50:50, window 114,688 | 23,873 and 24,088 | the first request ran out of memory on card 1 as its CUDA graphs were made (488 MiB free) |
| two pins, 51:49, 114,688 | | the context could not be made (card 0) |
| three pins, 50:50, window 98,304 | 23,803 and 23,610 | runs: 23,857 and 23,664 after two requests |
| **two pins, 50:50, 114,688: served** | 23,641 and 23,866 | runs: 23,695 and 23,920 after five installs and a session of three turns |

- `onboarding.card_fit` passed the first shape: its 600 MiB for what has no price is too little on the card that holds the output.
- That leaves about 880 MiB on card 0, which also carries the desktop (a probe that evening booted at 24,004 there, 520 MiB free), and 660 on card 1.
- A pin is made for every effort line that differs from the default's. `default_effort` does not reduce them; `model.effort_points` does.

## 7. A stateless request took its pinned head only at the default head's length

The first check of the served shape read efforts 10, 50, 75 and 100 alike (111, 123, 118 and 116 reasoning tokens): every stateless request had run on the default head. The pinned head was taken only where it had as many tokens as the seat's own head, a condition that belongs to the splice, and Kimi's head with thinking off has no level message (1,842 tokens against 1,910). Nothing was logged above debug. The morning's dial had worked because its config padded the heads.

Fixed with the failing tests first (`llmvp/tests/test_effort_head_swap.py`): a stateless request takes a pinned head of any length, and a request whose level cannot be served under its head is warned by level and reason. The session's first turn had always taken its head whole.

The check's own pass rule had let the first run through (low under max by five tokens, one install where five were due); it now wants the five installs and low under three quarters of the others.

**The served shape on the fixed code** (low and max pinned, 50:50, window 114,688, lean 0.5, no padding; the same question, stateless):

| effort | 0 | 10 | 50 | 75 | 100 |
|---|---|---|---|---|---|
| reasoning tokens, before the fix | 0 | 111 | 123 | 118 | 116 |
| reasoning tokens, after | 0 | 61 | 113 | 101 | 97 |
| the head it ran on, after | default, 1,842 | low, 1,910 | max, 1,909 | max | max |

Five installs (four stateless, one at a session's first turn), the session's later turn at another level kept its head, the turn at 0 closed its gate on the head it had, and the default head was back for the request after each install. No warning, no fault.

## 8. What the first tier arm asked for, and what it got

The structural arm of 2026-12-29 (`tier_20261229-234551`, the split at lean 0.5, temperatures 0.0 to 0.7) asked for five levels in eleven turns:

| effort | head | turns | reasoning tokens |
|---|---|---|---|
| 100 | max | the design, its critique | 39,217 and 1,706 |
| 75 | max | the build | 23,496 |
| 50 | max | the goals, three short planning turns | 32,986; 6,160, 1,928 and 431 |
| 10 | low | three short turns | 90, 131 and 451 |
| 0 | thinking off | one summary | 632 |

**Thinking off is not silence.** At effort 0 the prompt ends with the response element already open. In the arm's one such turn (a summary over an 8,131-token prompt) the model's first word was "I'll" at a probability of 0.35, ahead of the answer's real first word at 0.13, and it planned for 632 tokens inside the response. Then it wrote the close of a think element nobody had opened and opened the response again, and the answer followed. LLMVP files what precedes a think close as reasoning, so the answer was extracted clean; the cost was 632 of the turn's 1,360 tokens, about five minutes at this speed. The short question of sections 1 and 7 never showed this at effort 0. One turn is one sample.

**The end of thinking is a cliff.** In every close read from the arm's token records (the queries, the design, its critique, the goals, the build) the close of the think element sits near 1e-10 through the reasoning, never inside the sampled nucleus, and then near 1.0 in a single step. The model also announces the answer and goes on reasoning: 6,132 more tokens in the design turn, 3,340 and 622 in the goals turn, 3,178 in the build turn.

## 9. A level changed under a long history: the screen (2026-12-31)

Section 5 left one cheap state standing on short histories: the body's last N tokens read again behind the new head (`tail:N`). The question for serving is what it does under 5,000 to 40,000 tokens of history. The full judged test was priced at about 31 hours of cards, so the operator approved a screen first, and a reduced one when the screen as planned priced at 69: four long cases, one sampled write a state of a two-sentence turn, one recall question a state, and the forced reading over 256 tokens.

**The cases** are Kimi's own turns of the first tier arm, assembled into session histories on the CPU (the arm's turns were single requests): a raise at 4,961 tokens of history (three turns written at low), a drop at 9,343 (one turn written at max), a raise at 21,168 (three turns written at max, read under the low head as the old state), a drop at 42,502 (the goals turn). Heads of one length, 1,910 tokens. The recall question asks for a detail from the first thousand tokens of each history.

**How it ran.** `dev/effort_line/splice_parts.py` (branch `kimi-tail-copy`), bundle `kimi-tail-copy`, the served part, routing lean 0.5, ON THE SPLIT with the Mac's member rebuilt from the bundle's commit (the operator: "It might also help to run the screen under a split since it has never shown effect beyond noise"). 4 hours 4 minutes for the four cases, written at 2.2 to 2.3 tok/s, histories read at 19 to 30. The four identity checks read "same bits" on every case, so neither the lean nor the split disturbed them; the member answered 1.2 million requests with none late.

**Distance from the replay** (mean KL in nats over the replay's own greedy continuation, teacher-forced; LOWER IS BETTER; the replay is the new head with the whole history read again):

| case | old level | splice | tail:128 | tail:512 | tail:2048 | tail:2048 as a share of the splice |
|---|---|---|---|---|---|---|
| raise, 5k | 0.097 | 0.070 | 0.240 | 0.139 | 0.119 | 170 % |
| drop, 9k | 0.053 | 0.033 | 0.113 | 0.079 | 0.045 | 136 % |
| raise, 21k | 0.046 | 0.036 | 0.229 | 0.191 | 0.137 | 381 % |
| drop, 42k | 0.067 | 0.058 | 0.279 | 0.285 | 0.246 | 427 % |

- **A tail read again stands farther from the replay than the stale splice does, in every case, and the gap grows with the history.** At 42,000 tokens every tail length is about a quarter of a nat away, four to five times the splice. Two exact reads of one prompt were 0.03 to 0.07 apart on the cards in section 4, so the splice here is near what two reads are apart, and the tails are not.
- A longer tail is nearer at 5,000 to 21,000 tokens and makes no difference at 42,000.

**Does the level take?** One case of four can say. In the drop at 9k the replay closes its reasoning at token 160 of the forced continuation, and the chance of the close there is 0.11 under the old level, 0.74 under the splice and 0.99 to 1.00 under every tail. The two raises do not separate the levels at all (the old, low level reasoned 236 tokens in the median and the replay 300), and at 21k and 42k the 256 forced tokens end before the replay's reasoning does. By sampled reasoning length the drops read: replay 275, old 408, splice 235, tails 150 to 201, two samples each.

**Recall.** Every state gave the early detail in every case, 4 of 4, the splice and the shortest tail included.

**What the screen says.** A tail read again takes the new level where that can be read and loses nothing an early-detail question can find, but its next-token distribution is farther from a replay's than the splice's is, and more so the longer the history. What that distance costs in an answer is not something one sample a state can say; that is the judged run. If it is flown, the screen's own lessons for it: one candidate is enough (tail:2048 against the replay), the forced length has to be 512 or more for the level to read under long histories, the level needs raises whose histories were written at the low level, lanes do not pay (two lanes wrote half as fast together as one), and the split does (2.2 to 2.3 tok/s against 1.5).
