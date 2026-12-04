# The effort line: reasoning requested as an integer, 0–100 (2026-12-04)

## Why

The operator (2026-12-04):

> "No matter what a model uses it can always be fit to a number line (V4.1: 0-100, gemma: 0||100, Qwen 3.8:
> 0||10||50||75||100, gpt-oss: 10||50||100). Instead of having Ouroboros trying to guess what a random model thinks
> 'low' means it submits the integer it wants, say 0. If gemma is running it has a 0 config and matches. If gpt-oss is
> running LLMVP can calc the distance to the nearest thinking level and select 10. What the numbers change is of course
> dependent on the model's format."

Today Ouroboros requests named levels: high 26 sites in flows, medium 12, low 11, xhigh 5 (none, max or numbers never).
LLMVP ranks them on a ladder (none < low < medium < high < xhigh), and each format family maps the names to its own
dial. What is wrong with that, found 2026-12-04:

- **"low" means two different things.** On eight gate families (mimo2, deepseek4, deepseek41, gemma, qwen, glm4,
  laguna, hunyuan3) low turns thinking OFF. On step-3.7 (chatml), harmony, muse-glimmer and qwen38 it means shallow
  thinking. The same flow step behaves differently by model, and nothing can ask for "no thinking" explicitly.
- **Names cannot say what models now offer.** DeepSeek-V4.1 takes an integer effort, 1–100. Inkling has a similar
  numeric control. Most families have only on/off.
- **An unmapped name can render as literal text.** The thinking gate compares levels by RANK, but the head text looks
  the level up by NAME (`renderer.render_system_segments`, `reasoning.levels`). xhigh on a family whose map stops at
  high opens the gate correctly. But where the head is rendered per request (vision, the head-swap pins), "xhigh"
  itself would land in the system block. `llama_cpp_backend._clamp_reasoning_level` folds down for heads only.
- **DeepSeek's depth is inert in serving.** The cached static head is built at `config.model.thinking_mode`. For
  deepseek41 that is unset, which resolves to low, so the head has no effort line. Gate families do not swap heads
  per turn: only the `<think>` / `</think>` prefill changes. medium, high and xhigh all serve "thinking, effort
  unstated", off the template. The Mac's deepseek4 config has the same gap.

## The model

**One integer, `effort`, 0–100.** 0 means no thinking wherever the model can switch thinking off. 100 means the
model's most. The caller says how much it wants; it never says a model's own vocabulary.

**Each format declares where its native settings sit on the line.** A setting has two parts, which the renderer
already knows how to emit:

- `think`: whether the generation prompt opens thinking (the gate) — `true` / `false`;
- `line`: the text the family puts in its reasoning slot — `system_block.reasoning_prefix` / `post_system` /
  `reasoning_default`, harmony's inline `Reasoning:` value, muse's strength line. Empty string = nothing.

**Resolution** (one function, used by EVERY render site: the static head, per-request heads, the gate, vision,
head-swap pins, session strip decisions, and telemetry):

1. A request carries `effort` (int, 0–100). With none: `config.model.default_effort`; if that is unset, 0.
2. The config's policy still applies: `thinking: "on"` serves the family's highest point, `thinking: "off"` its
   lowest, `thinking: "per_request"` the request's effort. `thinking_available: false` suppresses everything, as today.
3. If the family declares a **range** and the effort falls inside it, the effort is native: the line is the range's
   template with `{effort}` filled in, and `think` is the range's.
4. Otherwise the **nearest point** by |effort − at|. Ties go to the HIGHER point (the caller asked for at least that
   much). The reviewer lists this tie rule as a question for the operator.
5. A config may override the family's points (`model.effort_points`, the same shape). This is "what numbers should
   this config map to the model's settings": a model whose card places its settings differently from its family
   default.

**Every place that used to pick a level picks a resolved point instead.** Head-swap pins key on the resolved point's
`line` text, as they key on rendered text today. Gate families keep their per-turn gate: `think` of the request's
point. The static head is built at `default_effort`'s point.

## Shapes

### Format YAML (`llmvp/formats/<family>.yaml`)

Replaces `reasoning.levels` and `thinking.gate_levels`:

```yaml
effort:
  points:                      # the model's native settings; at least one
    - at: 0
      think: false
      line: ""
    - at: 100
      think: true
      line: "<|think|>"
  range:                       # optional: every integer in [lo, hi] is native (DeepSeek-V4.1, Inkling)
    lo: 1
    hi: 100
    think: true
    line: "Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
```

**Defaults for the reference families.** These are the engine agent's to build and the operator's to confirm:

| family | native settings on the line |
|---|---|
| deepseek41 | `0` chat mode (think false, line `""`); range 1–100, think true, the template's effort line |
| gemma | `0` off (its two-space padding, think false); `100` on (`<|think|>`, think true) |
| harmony (gpt-oss) | `10` low; `50` medium; `100` high (all think true; harmony cannot switch thinking off) |

Every other family is converted in wave 2 from its current map. The default placement:

| old name | placement |
|---|---|
| none / off form | 0 |
| low (when it thinks) | 10 |
| medium | 50 |
| high | 75, or 100 when it is the family's top |
| xhigh | 100 |

The binary families (mimo2, qwen, glm4, laguna, nemotron) become `0` off / `100` on. Where a family card says
otherwise, the conversion follows the card and lists it as a question.

### LLMVP API

- GraphQL `CompletionRequest`, `SessionTurnRequest`, the vision request and the streaming path gain
  `effort: Optional[int]` (0–100, validated).
- The old `reasoning: Optional[str]` stays as a DEPRECATED alias for clients that have not moved: a digit string
  parses as an effort; the old names map through ONE fixed table, `LEGACY_NAMES = {none: 0, low: 10, medium: 50,
  high: 75, xhigh: 100, max: 100}`, defined once in LLMVP. If both are given, `effort` wins.
- Responses and telemetry report the requested effort and the resolved point (its `at`, or the native value inside a
  range).

### LLMVP config (`llmvp/configs/**.yaml`)

- `model.thinking_mode` (a level name, the default head) becomes `model.default_effort` (int).
- `model.effort_points` (optional) overrides the family's points.
- The policy keys `thinking` and `thinking_available` keep their meaning.

### Ouroboros (agent side)

- CUE step configs: `config: reasoning: "high"` becomes `config: effort: 75` (the schema's type becomes
  `int & >=0 & <=100`).
- The mechanical default migration is the same table as `LEGACY_NAMES`: low 10, medium 50, high 75, xhigh 100.
  - Exception: a step whose old `low` was chosen to mean "do not think" on gate families (mechanical steps, condense)
    gets 0.
  - Every such per-step judgment is LISTED, not silently made.
- `agent/effects/inference.py` (and every other caller) sends `effort`. The dormant `agent/reasoning_router.py`
  outputs an integer.

## Rules for every agent

- **Own only your partition** (below). If you need a change outside it, write it in your questions file and do not
  make it.
- **Never commit, push, or touch git history.** Never touch the Mac's checkout, or the box's ~/Repos/ouroboros-fleet.
- **No GPU processes, no LLMVP servers, no model loads.** A measurement is running on the cards. Unit tests only.
- **Tests:**
  - root: `cd ~/Repos/ouroboros && .venv/bin/python -m pytest tests/ -q -x -p no:cacheprovider`
  - llmvp: `cd ~/Repos/ouroboros/llmvp && .venv/bin/python -m pytest tests/ -q -x -p no:cacheprovider`
  - black: `cd llmvp && .venv/bin/python3 -m black <dirs>`; the root uses its own .venv's black.
- **Golden tests stay byte-for-byte.** Every family's existing golden render against its official template must pass
  unchanged, at the efforts that correspond to the old levels.
- **Keep comments' history.** The yaml and code comments record why each dial is as it is: carry them over and update
  them; do not delete the reasoning.
- **Questions file:** append yours to `dev/effort_line/questions/<your partition>.md`. Use one entry per item, kinds
  `STEP` ("what should this step request?"), `MAP` ("what numbers should this config/family map to?") and `CALL`
  ("I made this call — is it good?"). Each entry gives what, where (file:line), your proposal, and why.

## Partitions

- **engine (wave 1):**
  - LLMVP API (`llmvp/api/`), resolution and rendering (`llmvp/formats/renderer.py`, `schema.py`, `registry.py`).
  - Backend head logic and gate (`llmvp/inference/`), sessions (`llmvp/core/session_manager.py` and the rest of
    `llmvp/core/`), the config schema (`llmvp/core/config.py`), `llmvp/preprocessing/`.
  - The three reference families (deepseek41, gemma, harmony), plus the llmvp tests for all of these.
- **agent (wave 1, parallel):** `flows/**` (CUE schema and every step), `agent/**`, root `tests/`, the docs that
  teach levels (CLAUDE.md files, docs/, flow authoring guides).
- **formats (wave 2):** every other `llmvp/formats/*.yaml`, every `llmvp/configs/**.yaml` (`thinking_mode` →
  `default_effort`, `effort_points` where a card says so), `llmvp/configs/reference.yaml`'s documentation, and their
  golden tests.
- **review (wave 3):** read-only audit plus fixes it finds. It also consolidates `questions/*.md` into
  `dev/effort_line/QUESTIONS.md` for the operator.
