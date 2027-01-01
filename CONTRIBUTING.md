# Ouroboros — Contributing Guide

*Patterns and recipes for adding new capabilities to Ouroboros. For architectural
overview, see `IMPLEMENTATION.md`. For operational guidance, see `AGENT.md`.
For test philosophy and structure rules, see `TESTING.md`.*

---

## Adding a New Task Flow

1. **Create the CUE file** in the flow's set directory — `flows/code_core/<flow_name>.cue` for the code pipeline, `flows/shared/<flow_name>.cue` only if the flow is set-agnostic (usable by any mission type).
2. Define the flow using `#FlowDefinition &` schema (see `flows/shared/flow.cue` and
   `IMPLEMENTATION.md` §2.1.2).
3. Every flow must have:
   - `flow`, `version`, `description`, `input`, `entry` fields.
   - At least one terminal step with `terminal: true` and `status`.
   - A tail-call back to `mission_control` on terminal steps.
   - Optional per-step `config`: `temperature` (`t*` specifier) and `effort`
     (an integer 0–100 — how much reasoning the step asks for; cue-authored
     effort is honored like temperature on both session and completion paths;
     see `agent/reasoning_router.py` for the resolution ladder). State the
     step's INTENT on the line, never a model's own vocabulary:
     - `0` — no thinking, wherever the model can switch it off: menu picks,
       enumerations, observation, condense/compression.
     - `10` — the shallowest thinking the model offers.
     - `50` — moderate deliberation: planning, charters, reflection.
     - `75` — deep deliberation: code generation, verdicts, critiques.
     - `100` — the model's most: singular, highest-consequence turns
       (design, the design-gate critique, whole-file rewrite, the boss consult).

     What each number CHANGES is the serving model's format's business: LLMVP
     fits the request to the format's nearest native setting (ties go to the
     higher one) — a binary model is off below 50 and on from 50 up, gpt-oss
     serves low/medium/high at 10/50/100, DeepSeek-V4.1 takes 1–100 natively.
     Leaving `effort` unset is NOT neutral: the serving config's
     `default_effort` applies, and it differs per config (0 where the config
     sets none; gemma-4-31b rests at 100, step-3.7 and hy3 at 50).
     On a TURN step the effort goes in `turn.config` — a step-level one there
     compiles and is never read. The named levels (`reasoning: "high"`) are
     retired (2026-12-04) and fail `cue-compile`; the record behind each step's
     value is `dev/REASONING_DEPTH_POLICY_2026-08-16.md` and
     `dev/effort_line/DESIGN.md`.
   - On a streamed mixture-of-experts model a step may also state its routing `lean`
     (`agent/lean.py`, `#Lean` in `flows/shared/flow.cue`; 2026-12-25), beside its `effort`
     and under the same rules: `0` is the model's own routing, a higher number is faster and
     further from it, `"resident"` never loads an expert. Unset, the serving config's applies.
     LLMVP refuses one above the config's `model.moe_stream_lean_max`; a model that is not
     streamed routes exactly whatever is asked. No shipped flow states one.
4. Create prompt templates in `prompts/<flow_name>/<step>.yaml` for inference steps.
5. Rebuild: `uv run ouroboros.py cue-compile` (validates CUE and exports `flows/compiled.json`).
6. Ensure `design_and_plan`'s planning prompt knows about the new flow (it selects flows by name).
7. Add tests in `tests/` covering the flow's key paths.

**Template:** Copy an existing task flow that's similar in structure. `diagnose_issue.cue`
is a good starting point for investigation flows. `file_ops.cue` shows the full
create/modify lifecycle pattern.

---

## Adding a New Action

1. **Create the action function** in the appropriate `agent/actions/<category>_actions.py`
   file, or create a new category file.
2. Signature must be: `async def action_name(step_input: StepInput) -> StepOutput`.
3. All side effects go through `step_input.effects` — never direct file I/O, subprocess,
   or network calls.
4. **Register** in `agent/actions/registry.py` → `build_action_registry()`.
5. If it reads or writes the mission, run `uv run ouroboros.py mission-table --write` and look at
   the difference it makes in `flows/shared/mission_units.cue`; the compile refuses one that is not
   declared. A second function that writes a field, and any count, needs a ruling in
   `flows/shared/mission_fields.cue`: who may change it, and what takes it back. The same goes for a
   change to an action, a formatter or a projection.
6. Add tests in `tests/` using `MockEffects`.

**Naming convention:** Action names in the registry are snake_case and should match the
function name minus the `action_` prefix. E.g., `action_read_files` → registered as
`read_files`.

---

## Adding a New Shared Sub-flow

1. **Create the CUE file** in the flow's set directory — `flows/code_core/<flow_name>.cue` for the code pipeline, `flows/shared/<flow_name>.cue` only if the flow is set-agnostic (usable by any mission type).
2. Shared sub-flows are invoked via `action: flow` from parent steps.
3. They should be focused and reusable — one clear responsibility.
4. Document inputs/outputs clearly since multiple parent flows will depend on the contract.
5. Rebuild: `uv run ouroboros.py cue-compile`.

---

## Adding a New Resolver Type

1. **Create** `agent/resolvers/<type_name>.py` with a `resolve()` function.
2. **Register** in `agent/resolvers/__init__.py` dispatcher.
3. **Update** `agent/loader.py` validation to accept the new resolver type.
4. Add tests in `tests/`.

The resolver receives the step output, context accumulator, resolver definition, and
effects interface. It returns the name of the next step (transition target).

---

## Adding a New Effect

1. **Extend** `agent/effects/protocol.py` with the new method signature.
2. **Implement** in `agent/effects/local.py` (production behavior).
3. **Implement** in `agent/effects/mock.py` (test behavior — canned responses + recording).
4. Check the benchmark adapters (`adapters/`) — some wrap or subclass the
   effects for container/bridged execution and may need the new method.
5. Add tests verifying both real and mock behavior.

---

## Modifying Prompts

**ALWAYS consult `PROMPTING_CONVENTIONS.md` before modifying any prompt.**

Key rules:
- Follow the three-section pattern: Role + Context → Task + Materials → Output Format.
- Output format section must appear last with ✅ CORRECT and ❌ WRONG examples.
- Use `t*` temperature specifiers (multipliers on the step's base temperature):
  `t*0.1`–`t*0.2` for near-deterministic extraction/conclusions, `t*0.5` for
  focused edits, `t*1` for balanced generation.
- Test prompt changes with live inference (`--mission_config ops_demo` — mission
  configs live in `missions/`), not just unit tests.
- A whole prompt lives in `prompts/<set>/<name>.yaml`, never as a Python string:
  a flat file (`id:` + `content:`) is read verbatim with
  `agent.loader.load_prompt_text("<set>/<name>")`.

---

## Step Templates

Reusable step configurations live in `flows/shared/templates.cue`. To use a
template in a flow step:

```cue
steps: {
    my_step: #StepDefinition & _templates.template_name & {
        // Any fields here override the template defaults
        description: "Custom description"
    }
}
```

The loader merges template fields with step-level overrides at load time. Step-level
values always win. See `agent/loader.py` for merge logic.

---

## Development Cycle

**See `AGENT.md` for the full development cycle.** In summary: code → format with
`black` → lint with `ruff check` (auto-fix with `--fix`) → test where tests exist →
`cue-compile` on CUE changes (it lints, and writes nothing on an error) →
`ouroboros.py smoke` → `ouroboros.py lint-flows` (after a change to an action) →
live verification via `mission create --mission_config <config>` (configs in `missions/`).

Live verification is the only real test for feature work touching flows, actions, or
prompts — the smoke runs every flow on made-up answers, which catches a broken route
or contract but not a wrong decision.

---

## Output Preservation Policy

**Never truncate, cap, or slice content that will be parsed downstream.**

This applies to any data flowing into `json.loads`, `json_repair.loads`, structured extraction, or any parser. Truncated JSON is unparseable JSON, and the silent fallbacks that follow (default-to-true verification, empty plan arrays, skipped goals) cause cascading failures across the mission lifecycle.

**Never ask the model for bare text responses that will be parsed programmatically.**

All machine-parsed model output must use fenced JSON (```` ```json ```` blocks) or the `{"choice": "..."}` menu format. Use `parse_llm_json()` from `agent/llm_json.py` for all extraction. Bare text prompts ("respond with the file path, e.g.: engine.py") fail at ~50% rates on sparse MoE models due to EOS token leakage, JSON wrapping, and chat template bleed. If you need a string value from the model, wrap it in a JSON field: `{"file": "engine.py"}` not `engine.py`.

Specific anti-patterns to avoid:
- `response[:N]` before JSON parsing
- `max_tokens` set too low on inference calls that produce structured output
- `content[:500]` on error output that feeds into diagnosis or rework directives
- `text[:200]` on verification evidence that determines pass/fail

If you encounter existing truncation in a code path that parses the result, **report it as a bug**. Display-only truncation (trace logs, observation strings, UI summaries) is fine — the test is whether anything downstream will try to parse the truncated content as structured data.

---

## Repository Layout Conventions

- `agent/`, `llmvp/`, `flows/`, `prompts/`, `mcp_servers/`, `schemas/` — the framework.
- `adapters/` — external benchmark/harness adapters (`adapters.tb`, `adapters.tau`,
  `adapters.swe`, `adapters.gaia`). New benchmark = new subpackage here that wraps the
  harness; the mission loop stays benchmark-agnostic.
- `missions/` — mission config YAMLs. `mission create --mission_config <bare-name>`
  resolves here automatically.
- `dev/` — curated operator tools + shipped-artifact provenance ONLY (indexed in
  `dev/README.md`). One-shot experiment scripts get deleted once their conclusions are
  banked (memories / `dev/archive/docs/`); do not let it re-rot.
- `dev/archive/docs/` — finalized design docs, each stamped with closing status.
- Settings: a new `OUROBOROS_*` / `OURO_*` setting is an entry in `agent/knobs.py`
  (type, default, scope run|machine, one-line doc) read with `knob(NAME)`, never
  `os.environ` (tests/test_knobs.py scans for it); which model serves a non-lane role
  is `agent/roles.py`; a fact about a model belongs in its LLMVP config (AGENT.md,
  "Where a setting lives").

---

## Naming Conventions

| Entity | Convention | Example |
|--------|-----------|---------|
| Flow names | snake_case | `rewrite`, `research_context` |
| Step names | snake_case | `gather_context`, `plan_change` |
| Action names | snake_case | `read_files`, `load_mission_state` |
| Context keys | snake_case | `target_file`, `mission`, `flow_directive` |
| Python modules | snake_case | `terminal_actions.py`, `mission_config.py` |
| Test files | `test_<module>.py` | `test_flow_loader.py` |
| Pydantic models | PascalCase | `FlowDefinition`, `StepInput`, `MissionState` |

---

## Package Management

**This project uses `uv` exclusively.** Never call `python`, `pip`, or `pip install`
directly. See `AGENT.md` for the full `uv` command reference.

**Never run bare `uv sync`.** It prunes out-of-band packages (terminal_bench, torch,
transformers, mlx, the editable tau-bench install). Use `uv pip install <pkg>` or
`uv sync --inexact`.

## The History Store (`.agent/history/`)

Every mission records itself by default: one parquet row per inference turn
(full prompt, response, thinking, every id and metric the server returns),
one per trace event, one per workspace tree change, and the workspace itself
as git trees in a bare dulwich store (`repo.git`). `ouroboros.py history ls|
show|diff|rollback|replay|compact|gc|import-traces` read and operate on it;
`ouroboros.py trace` renders the finite-time summary from it. See
`agent/history/` (schema.py is the column contract).

**It is sensitive.** Prompts quote file contents, tool output and environment
values verbatim. Treat `.agent/history/` like a credentials file: never commit
it, never copy it into a shared logging directory unredacted, and prefer
`--history metrics` (or `OURO_HISTORY=metrics`) on shared machines — the
numbers stay, the text goes. `OURO_HISTORY_REDACT=1` scrubs secret-shaped
strings on the way in; `--history off` keeps only the in-memory ledger.

The JSONL trace (`.agent/traces/`) is retired. A finished run that still has
one is loaded with `ouroboros.py history import-traces --working-dir <ws>`.

## Designing Swarm-Type Workflows

Hard-won guidance from the swarm-class economics study (2026-07-24; full
data: ~/ouroboros_artifacts/swarmclass/SWARMCLASS_ANALYSIS.md). Two system
reboots taught the first rule; measured throughput taught the rest.

**1. Work the KV geometry BEFORE writing any serving config.** From the
GGUF header (`gguf` package, header-only read):
`bytes/token/layer = 2 (K+V) x kv_heads x key_length x 2 (f16)` — kv_heads
may be a per-layer array (iSWA patterns). `swa_full: true` inflates every
SWA layer to full context. Print the @target-ctx totals into the config as
a comment. Anchors: gpt-oss ~2KB/tok/layer (KV-lean by design); gemma-4
~32KB/tok/layer on its 50 SWA layers (262k swa_full ~= 480GB — precomputable
death on 128GB). Boot any NEW serving shape under a memguard probe
(wired-memory sampler + kill ceiling), never bare.

**2. Substrate decision tree (measured 2026-07-24; pool mode removed
2026-12-11, so every model runs the batched engine and the choice is its
cache strategy):**
- *Plain transformer, KV-lean* (gpt-oss): `cache_strategy: batched` — real
  aggregate scaling (60→93 tok/s at 1→4 streams, 32-slot admission).
- *Hybrids* (GDN/recurrent — the qwen3.5/3.6/3.8 lines, qwen3-next):
  `cache_strategy: hybrid_batched`, the restricted profile
  (`dev/caching/HYBRID.md` §4).
- *KV-fat transformers* (gemma-4): `cache_strategy: batched` only at the
  swa_full-legal context ceiling — and check the fan-out fits the pool budget
  (a 30-worker fan-out starved a 48k pool into a terminal wedge). Full native
  context needs the windowed caches: `cache_strategy: windowed_batched`
  (`swa_full: false`; whole-seq ops only).
- One seat (`max_concurrent_requests: 1`) is a single-stream server; unset is
  128 seats.

**3. Match the workload to the substrate.** Swarm code-assembly pays twice:
seams at merge (every blind-panel decisive defect) and a serial repair tail
that dominates wall-clock on slow decoders. Swarm-shaped work should be
seam-free and parallel end-to-end — evidence-ledger merges (research,
scraping, verification panels), not structural assembly. On this hardware
the class penalty for swarm code work off gpt-oss measured 4-15x.

**4. Formerly sharp edges** (both FIXED 2026-07-24, same day they were
found): the batched engine leaked seats when a client cancelled
mid-generation (30 phantom seats wedged the engine terminally) — fixed by
shielded asyncgen close + cancel-proof acquire/release + a 60s seat reaper
(llmvp/tests/test_batched_seat_release.py pins all four paths). The
pool-fit admission gate under-waved against small pools (hardcoded 131k
gpt-oss geometry) — the gate now sizes against the server's reported
`kvPoolTokens` health field, with the flow param as loud fallback.
