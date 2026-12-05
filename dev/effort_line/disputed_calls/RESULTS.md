# The four disputed calls, judged blind (2026-12-04)

The operator (2026-12-04): "For the 4 disputed calls, I recommend using muse glimmer on synthetic turns at each level
and have the results judged blind."

The four calls are those the two recommendation files rated differently (STEP_RECOMMENDATIONS.md, "Applied
2026-12-04").

## Method

- **Model:** muse-glimmer-30b on the box (`muse-glimmer-30b-cuda`, LLMVP on :8008, completions with the head swap).
- **Inputs:** 5 synthetic scenarios per call ([scenarios.py](scenarios.py)), each run at efforts 10, 50, 75 and 100,
  with 2 samples: 160 runs.
- **Code path:** each run goes through the call's REAL action code ([run.py](run.py)). Only the model call is live,
  through the production client with the effort replaced; file writes and mission state are mocked.
- **Objective checks:**
  - frame edit: spliced, compiles, and contains the change;
  - localize: the right symbol or module scope;
  - data patch: the file has the requested values and nothing lost;
  - goals: none (the judges only).
- **Blind panel** ([judge.py](judge.py)): for each scenario and sample, the four outputs are shown as A–D in an order
  shuffled separately for each judge. There are 3 judges per group (Claude Sonnet 5.5 through `claude -p`, no tools,
  no project context), 120 judgements, and all 120 parsed. The judges never see an effort, a token count or a time.
- **Caveat: muse has no off point.** Its 10 is "low" and still thinks (about 200 reasoning tokens on a frame edit).
  So this compares depths of thinking, not off against on. On binary families (gemma, qwen), 10 means no thinking.

## Results

| call | effort | judge score (mean of 30) | judged best | objective check | tokens | secs |
|---|---|---|---|---|---|---|
| rewrite_frame_turn | 10 | 8.80 | 6 / 30 | 10 / 10 | 499 | 13.2 |
| | 50 | **9.40** | 14 / 30 | 10 / 10 | 641 | 16.7 |
| | 75 *(applied)* | 9.10 | 5 / 30 | 10 / 10 | 758 | 19.6 |
| | 100 | 8.83 | 5 / 30 | 10 / 10 | 924 | 24.6 |
| localize_fix_target | 10 | 5.70 | 3 / 30 | 7 / 10 | 656 | 21.9 |
| | 50 *(applied)* | **7.77** | 12 / 30 | **9 / 10** | 1,439 | 48.1 |
| | 75 | 6.90 | 6 / 30 | 8 / 10 | 1,337 | 44.1 |
| | 100 | 6.33 | 9 / 30 | 8 / 10 | 2,020 | 66.0 |
| translate_data_ops_turn | 10 | 9.30 | 13 / 30 | 10 / 10 | 499 | 15.9 |
| | 50 *(applied)* | 9.30 | 10 / 30 | 10 / 10 | 576 | 19.4 |
| | 75 | 9.30 | 5 / 30 | 10 / 10 | 711 | 22.9 |
| | 100 | 9.30 | 2 / 30 | 10 / 10 | 873 | 27.7 |
| derive_project_goals | 10 | 7.33 | 7 / 30 | — | 784 | 22.7 |
| | 50 *(applied)* | 7.40 | 10 / 30 | — | 986 | 27.0 |
| | 75 | 7.37 | 6 / 30 | — | 1,350 | 36.2 |
| | 100 | 7.53 | 7 / 30 | — | 1,849 | 48.9 |

"Judged best" counts each judge's single pick, so ties go to one candidate.

**Paired differences** (per scenario and sample, the mean of the 3 judges; ± one standard error over the 10 pairs):

| call | applied − alternative | other pairs |
|---|---|---|
| localize_fix_target | 50 − 10 = **+2.07 ± 0.95** | |
| rewrite_frame_turn | 75 − 10 = +0.30 ± 0.24 | 50 − 10 = +0.60 ± 0.41; 50 − 75 = +0.30 ± 0.20 |
| translate_data_ops_turn | 50 − 10 = +0.00 ± 0.00 (identical scores) | |
| derive_project_goals | 50 − 75 = +0.03 ± 0.30 | |

## Reading

- **localize_fix_target: 50 holds** (the applied value). It beats 10 by 2.1 points, 2.2 standard errors, and is right
  on 9 of 10 against 7.
  - More effort did not help: 75 and 100 were right on 8 of 10 and scored lower.
  - The hard cases: `loc_wrong_sum` (the bug is in total_weight, but the test fails through add) was found once in
    eight runs, at 50. `loc_filter_bug` (the fault is in a helper) was missed once at 10.
- **rewrite_frame_turn: the depth makes no difference to correctness.**
  - Every level spliced, compiled and made the change on all 10 runs.
  - On 8 of 10 scenario-samples, the judges gave every level the same scores.
  - The whole spread comes from one scenario (two missing imports and a logger): at 50 the model put the stdlib
    imports in the conventional place on both seeds, while 10 and 100 did not. That is a style point, 1.5 standard
    errors.
  - The applied 75 buys nothing over 50 and costs 18 % more tokens.
- **translate_data_ops_turn: identical at every level.** All 40 runs patched correctly and scored the same, so 10 is
  the cheapest at equal quality: 13 % fewer tokens and 18 % less time than 50.
- **derive_project_goals: flat.** It scored 7.33–7.53 at every level, and 50 against 75 is +0.03 ± 0.30. 50 costs
  27 % fewer tokens than 75.

## What this suggests (the operator's call)

| call | applied | the data's choice |
|---|---|---|
| localize_fix_target | 50 | **keep 50** |
| derive_project_goals | 50 | **keep 50** |
| translate_data_ops_turn | 50 | **10** (code_core's alternative): equal quality, cheaper |
| rewrite_frame_turn | 75 | **50** (a middle ground): 75 adds nothing; 10 is equal on correctness and lost only one style point |
