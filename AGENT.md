# Ouroboros — Guide for AI Developers and Agents

> **CRITICAL: Read this file completely before making any changes to the codebase.**
> This file MUST remain in context at all times. Do not compact or purge it.

Ouroboros is a flow-driven autonomous coding agent backed by LLMVP local inference.
It is a **pure GraphQL client** of LLMVP — a separate project with its own repository.
All inference requests go through LLMVP's GraphQL API over HTTP.

---

## Critical Rules

- **Pure GraphQL client** — Ouroboros NEVER imports Python modules from LLMVP. All inference goes through HTTP to `localhost:8008/graphql`. If you feel tempted to `from llmvp import ...`, stop — that is always wrong.
- **uv for everything** — NEVER call `python`, `pip`, or `pip install` directly. Always prefix with `uv run` or use `uv add`.
- **Effects interface for all side effects** — Actions never directly touch filesystem, network, or subprocess. Always go through the `effects` parameter on `StepInput`.
- **Pydantic v2 strict validation** — All data models use Pydantic v2. No raw dicts for structured data crossing boundaries.
- **Async callables** — All actions have signature `async (StepInput) -> StepOutput`. No exceptions.
- **CUE for flow logic, Python for behavior** — Flow structure (steps, transitions, context) lives in CUE. Action implementation lives in Python. Never mix.
- **Use `black` for formatting** — Run `uv run black .` before every test run.
- **Use `ruff` for linting** — Run `uv run ruff check .` alongside `black`. Auto-fix the mechanical categories with `uv run ruff check --fix`. The rules `F401` (unused imports), `F821` (undefined names), `F841` (unused locals), `E402` (import order), and `E741` (ambiguous names) catch real wiring bugs, not just style issues — do not disable them locally to silence a warning, fix the underlying issue.
- **Never truncate or cap LLM output** — Do NOT apply character limits, line caps, `[:N]` slicing, or `max_tokens` ceilings to content that will be parsed downstream (JSON responses, verification results, plan arrays, goal lists). Truncated JSON is unparseable JSON. If you encounter existing truncation in a parsing path, report it as a bug. Display-only contexts (trace logs, observation strings, UI summaries) may use truncation for readability, but anything that feeds into `json.loads`, `json_repair`, or structured extraction must receive the complete response. A menu turn's reply limit is the one exception (owner, 2026-12-14): it sits well above the longest reply recorded for the turn, because reasoning length varies, and a reply cut at it is never parsed (`agent/runtime.py` `_execute_turn_inference`). Every menu has one, because a menu reply is a pick with at most a short argument: a file's text is never a menu argument but the reply of a following `code` turn, which has no limit (`flows/shared/turn.cue` `#MenuResponse`). A contract-swarm burst's `worker_max_tokens` is the other exception (owner, 2026-12-20: "If more agents running a smaller context is desired, that should be set and specified."): unset unless a flow sets it, it caps each worker of the symbol and content bursts, and a worker reply cut at it is never parsed but fails as a ramble (`agent/actions/contract_swarm_actions.py`). Unset, workers take LLMVP's default, the model's window.
- **Never ask for bare text responses** — All machine-parsed model output must use fenced JSON (```` ```json ```` blocks) or the `{"choice": "..."}` menu format. Never prompt the model to respond with a bare string, file path, or unstructured text that will be parsed programmatically. Small/sparse models fail at bare text compliance ~50% of the time. Use `parse_llm_json()` from `agent/llm_json.py` for all extraction. See `PROMPTING_CONVENTIONS.md` §3 for the fenced JSON protocol.

---

## Project Character

Ouroboros is **unpublished**. There are no downstream users, no compatibility guarantees, and no migration windows to honor. This has direct implications for how changes should be made:

- **Prefer clean-break, big-bang transitions over gradual migrations.** When a concept is being replaced, delete the old version in the same change that introduces the new one. Do not leave "kept for backward compatibility" shims, dual-path code, or feature flags guarding deprecated behavior — if the old path is dead, remove it fully. Comments marking code as "legacy" or "for migration" are an anti-pattern here; they become lies the moment the migration completes and noise that obscures what the code actually does.
- **Expect cleanup as part of every feature change.** A feature change is not complete until its footprint is clean: unused imports are removed, superseded code paths are deleted, stale documentation is updated, orphan prompts/flows/actions are pruned, and lint categories pass cleanly. Lint, smoke, and the CLI smoke are the verification fence — if any of them regress, the change isn't done. The flow linter (`ouroboros.py lint-flows`) is calibrated to surface this kind of drift; treat new warnings as defects to resolve, not noise to tolerate.
- **Favor consolidation over proliferation.** When two pieces of code do similar things, collapse them rather than adding a third. When a concept has grown three call sites, extract it. When a helper is only used once and the caller is clear, inline it. The goal is a codebase that stays small enough for a single reader to hold in their head.

These norms apply to AI-directed changes as much as to human ones. If a change appears to be "too large" because it spans feature code, flow definitions, prompts, and docs — that is usually the right size, not a red flag.

---

## Quick Reference — What to Touch

| If the task involves... | Start here | Also check |
|------------------------|------------|------------|
| Flow logic (step order, transitions, routing) | `flows/<set>/*.cue` (`shared/` + one dir per flow set, e.g. `code_core/`) | Rebuild with `uv run ouroboros.py cue-compile` |
| Mission types / flow sets (entry flow, phase order) | `flows/<set>/set.cue` (declaration), `agent/flow_sets.py` (evaluation) | IMPLEMENTATION.md §3.2 "Flow Sets" |
| New action behavior | `agent/actions/` | Register in `agent/actions/registry.py` |
| Prompt wording for local model | `prompts/<flow>/<step>.yaml` | `PROMPTING_CONVENTIONS.md` for standards |
| Step templates (reusable step configs) | `flows/shared/templates.cue` | `agent/loader.py` (merge logic) |
| Data models or schemas | `agent/models.py` or `agent/persistence/models.py` | |
| How flows are loaded/validated | `agent/loader.py` | |
| Prompt rendering | `agent/loader.py` (`PromptRenderer`), `agent/turn_renderer.py` (turns) | |
| `$ref` resolution (structural fields) | `agent/loader.py` | `flows/shared/flow.cue` (`#Ref` schema) |
| Pre-compute formatters / result formatters | `agent/formatters.py`, `agent/renderers.py` | `flows/shared/flow.cue` (`#PreComputeStep`) |
| LLMVP inference integration | `agent/effects/inference.py` | |
| Mission state / persistence | `agent/persistence/` | |
| Resolver logic (rule resolver) | `agent/resolvers/` | |
| The agent loop / tail calls | `agent/loop.py`, `agent/tail_call.py` | |
| Mission CLI commands | `ouroboros.py` | |
| What a mission leaves and its removal (`mission clean`) | `agent/cleanup/` | `agent/cleanup/holders.py` (the registry) |
| Mission YAML config | `agent/mission_config.py` | `ouroboros.py` |
| Chat server (middle-manager chat) | `agent/chat_server.py` + `chat.html` | `flows/chat/`, `missions/chat_demo.yaml` |
| Runtime tracing / trace events | `agent/trace.py`, `agent/trace_cli.py` | |
| Architecture / design decisions | `IMPLEMENTATION.md` | |
| Prompt quality / conventions | `PROMPTING_CONVENTIONS.md` | |
| Static analysis of flow contracts | `agent/flow_lint.py` | `uv run ouroboros.py lint-flows` |
| What a step reads and writes of the mission; who may change a field | `flows/shared/mission_units.cue` (written from the source), `flows/shared/mission_fields.cue` | `agent/mission_contract.py`, `agent/mission_rulings.py`, `uv run ouroboros.py mission-table` |
| Smoke testing | `agent/flow_smoke.py` | `uv run ouroboros.py smoke` |
| CLI import-rot gate (every command's help + every handler's imports) | `agent/cli_smoke.py` | `uv run ouroboros.py cli-smoke` |
| Test philosophy / structure rules | `TESTING.md` | |
| Deferred-work delegation brief | `OPEN_TASKS.md` | |

---

## CLI Reference (`ouroboros.py`)

The CLI is the single entry point for all operations. Always invoke via `uv run ouroboros.py <command>`.

### Agent Execution

```bash
# Start the agent on an existing mission
uv run ouroboros.py start --working-dir /path [--max-cycles 50] [-v]
                         [--history full|metrics|off]

# All-in-one: load YAML config, run pre_create hooks, create mission, run post_create hooks
uv run ouroboros.py mission create --mission_config game_challenge
```

| Flag | Description |
|------|-------------|
| `--working-dir` | Project working directory (default: cwd) |
| `--max-cycles` | Safety limit on flow executions (default: 50) |
| `-v` / `--verbose` | Debug-level logging |
| `--history` | History recording: full (default; every prompt, response, thinking and workspace change), metrics, or off |

### Mission Management

```bash
uv run ouroboros.py mission create --mission_config <n>   # from YAML config
uv run ouroboros.py mission create --objective "..." [opts]   # from CLI flags
uv run ouroboros.py mission status  [--working-dir /path]
uv run ouroboros.py mission pause   [--working-dir /path]
uv run ouroboros.py mission resume  [--working-dir /path]
uv run ouroboros.py mission reopen  [--working-dir /path]  # re-activate a completed/aborted mission
uv run ouroboros.py mission abort   [--working-dir /path]
uv run ouroboros.py mission message "text" [--working-dir /path]
uv run ouroboros.py mission history [--working-dir /path]
uv run ouroboros.py mission clean [--working-dir /path] [--archive [DIR] | --delete]   # list, move away or destroy all a mission left
uv run ouroboros.py mission knobs set NAME VALUE [--working-dir /path]   # a run knob, live
uv run ouroboros.py mission fleet set-role ROLE KEY VALUE [--working-dir /path]  # a role, live
uv run ouroboros.py knobs [--working-dir /path] [--json]  # every knob, its value now and its source
```

**`mission create` flags:**

| Flag | Description |
|------|-------------|
| `--mission_config` | YAML config name or path (bare names resolve in cwd, then `missions/`) |
| `--objective` | Mission objective (required unless in YAML config) |
| `--working-dir` | Project working directory |
| `--principles` | Guiding principles (space-separated) |
| `--tasks` | Initial task descriptions (space-separated) |
| `--effects-profile` | `local` or `dry_run` |
| `--llmvp-endpoint` | LLMVP GraphQL endpoint URL |

When `--mission_config` is combined with CLI flags, CLI flags win.

**`mission clean`** is the only command that removes a mission's state. With no flag it lists what the mission
holds (workspace files, `.agent`, the server's token records, runaway captures and interaction-log lines) and what cites it, and touches
nothing. `--archive [DIR]` moves all of it into one dated directory with a manifest (by default under
`<OUROBOROS_RUNS>/mission_archive`); `--delete` destroys it. It refuses
a running mission (never overridable), and a changed, shared or cited one until the flag it names is given. Files in
a directory that was not empty when the mission was made in it are never taken. The receipt is
`<OUROBOROS_RUNS>/mission_clean_receipts.jsonl`. A program that needs a mission's directory free calls
`agent/cleanup/aside.py` (the tier runner does), never `rm -rf`. **A store that keeps new state for a mission registers it in
`agent/cleanup/holders.py`**; `tests/test_mission_clean_registry.py` fails until it does.

### Chat Server (middle manager)

```bash
# Serve the shop-floor chat: the page at /, GraphQL at /graphql (default :8009)
uv run ouroboros.py chat-serve --mission_config chat_demo
```

The browser (`chat.html`, a single file) drives one `chat_control` flow per
turn through the normal engine; see `agent/chat_server.py` for the topology.
The YAML's `objective` is the middle manager's charter, and `port:` sets the
serve port. CLI flags override YAML values:

| Flag | Description |
|------|-------------|
| `--mission_config` | Mission YAML config name or path (charter, working_dir, port, llmvp_endpoint) |
| `--objective` | Middle-manager charter (overrides YAML objective) |
| `--working-dir` | Directory for chat state, one history run per turn (default: YAML value or `~/ouroboros-runs/chat`) |
| `--port` | Port to serve on (default: YAML port or 8009) |
| `--llmvp-endpoint` | LLMVP GraphQL endpoint (default: YAML value or localhost:8008) |

### Development Tools

```bash
# Validate CUE schemas and compile flows to flows/compiled.json
uv run ouroboros.py cue-compile

# Flow contract linter (action contracts, publish/consume, cycles, ...;
# `lint` is an alias)
uv run ouroboros.py lint-flows [--verbose] [--compiled <path>]

# Who reads and writes each field of the mission, and its ruling; --write renews
# flows/shared/mission_units.cue after a change to what an action touches
uv run ouroboros.py mission-table [FIELD ...] [--write]

# CLI smoke: every command's help formats, every handler imports
uv run ouroboros.py cli-smoke

# Smoke test: every flow against made-up answers, until every unit has run (half a minute)
uv run ouroboros.py smoke

# View runtime trace summaries
uv run ouroboros.py trace [--mission <id>] [--format summary|detail]
                         [--output <path>] [--working-dir /path]

# Generate architectural blueprint (Markdown and/or PDF)
uv run ouroboros.py blueprint [--format pdf|md] [--output <dir>]
```

---

## Mission YAML Config (`--mission_config`)

Instead of passing many CLI flags, declare a mission in a YAML file:

```bash
uv run ouroboros.py mission create --mission_config game_challenge   # missions/game_challenge.yaml
uv run ouroboros.py mission create --mission_config ./missions/ops_demo.yaml
uv run ouroboros.py mission create --mission_config ops_demo --working-dir /other  # CLI overrides YAML
```

### YAML Schema

```yaml
objective: "Build a REST API for user management"   # required

working_dir: "."                                     # default: cwd
effects_profile: local                               # local | dry_run
llmvp_endpoint: "http://localhost:8008/graphql"

principles:
  - "Keep functions small and focused"
tasks:
  - "Create user model in models/user.py"

pre_create:                                          # shell commands before mission creation
  - "[ ! -e /tmp/project/.agent ] || uv run ouroboros.py mission clean --working-dir /tmp/project --archive"
  - "mkdir -p /tmp/project"
post_create:                                         # shell commands after mission creation
  - "uv run ouroboros.py start --working-dir /tmp/project"
```

Both `pre_create` and `post_create` run in the invoking cwd (not `working_dir`), fail-fast on non-zero exit, and are printed-but-not-executed when `effects_profile: dry_run`.

A `local` mission's working directory is versioned as git trees under `.agent/history`; `history: off` (or `--history off`, or `OURO_HISTORY=off`) turns that off, and the record of the turns with it. This is what the `git_managed` profile was to be, and it is gone (the operator, 2026-12-31: "I think it died when the git logic was built into local. As long as git can be turned off on local, git_managed just morphed in concept and is now dead. A candidate for deletion.").

A mission made with `effects_profile: dry_run` leaves its working directory as it is, whenever it is started: the run works in a copy of it (under `$TMPDIR`, kept afterwards, its path printed) and asks the real model. It ends at the first command, terminal input or non-GET request, whose result the next step would need, and prints everything it would have done up to and including that act. Each start begins from the stored mission again. A flow set run by the worker pool (`scraper_v3`) is refused.

**Implementation:** `agent/mission_config.py` (`MissionYAMLConfig`, `load_mission_config()`, `run_lifecycle_commands()`).

### Where a setting lives

Facts about a run and its machines live in the mission config, facts about a model in LLMVP's YAML
(`llmvp/configs/`), and facts about a machine in environment variables read in one place:

| Setting | Home | Changed live with |
|---------|------|-------------------|
| A run's budgets, caps and feature switches (`OUROBOROS_*` / `OURO_*` run knobs) | mission YAML `knobs:` → `config.knobs` (`agent/knobs.py` is the registry: type, default, scope, doc) | `mission knobs set/unset` |
| A machine's binaries, URLs, model files, keys (machine knobs) | the environment only (same registry) | — |
| Which drains run on which host, each model's seat and `rates` (the balancer's priors) | `config.fleet` (`agent/scheduler/fleet.py`) | `mission fleet ...` |
| Which model (and host) serves each non-lane role: the cloud judge and reader, the OCR-loop restorer, arbiter and backup reader, the OCR tool's and the figure reader's vision engines | `config.fleet.roles` over `agent/roles.py` `ROLE_DEFAULTS` | `mission fleet set-role` |
| What the corpus accepts, its milestones, its thin bins (`priority`, `aliases`, `priority_techniques`) | the charter file (`charters:`; `agent/actions/charters.py`) | re-activate the file |
| Where potential datasets are staged | `dataset_staging_dir` (relative to `working_dir`; empty = none) | — |

`knob(NAME)` reads the mission's value (run knobs), else the environment, else the default, at call time; the
mission's values also reach the host tools it spawns as environment variables. `ouroboros.py knobs` is the
documentation: every knob with its scope, type, default, value now and source. LLMVP's own variables
(`LLMVP_MODELS_ROOT`, ...) are documented in `llmvp/configs/README.md`.

---

## Package Management

**CRITICAL: This project uses `uv` exclusively.**

```bash
# ❌ WRONG                          # ✅ CORRECT
pip install httpx                    uv add httpx
python -m pytest tests/              uv run pytest tests/ -v
python ouroboros.py start            uv run ouroboros.py start
```

---

## External Services

Ouroboros composes with external services through the MCP (Model Context Protocol) pattern. Each service is a subprocess launched on demand and spoken to via stdio. Services are declared in `agent/effects/local.py`'s `_MCP_SERVERS` registry.

### Registry shape

Each entry is a dict with at least `command` (the subprocess argv) and optionally `env_from_file` (a mapping from environment variable name to the path of a file whose contents become that variable's value):

```python
_MCP_SERVERS: dict[str, dict[str, Any]] = {
    "terminal": {
        "command": [sys.executable, "-m", "mcp_servers.terminal"],
    },
    "exa": {
        "command": ["npx", "-y", "exa-mcp-server",
                    "--tools=web_search_exa,get_code_context_exa"],
        "env_from_file": {"EXA_API_KEY": "~/.exa_key"},
    },
}
```

`env_from_file` values may use `~` for the user home directory. Files are read once at connect time, stripped of surrounding whitespace, and merged into the subprocess environment. If any declared file is missing or empty, `mcp_connect` raises immediately with a clear message naming the missing key — research calls that depend on the service will structurally fall through to the `no_results` branch rather than burning retries against a broken server.

### Current services

| Service | Purpose | Requires |
|---------|---------|----------|
| `terminal` | PTY sessions for interactive program testing | nothing (in-tree `mcp_servers.terminal`) |
| `exa` | Web search + content fetch for the `research` flow | `~/.exa_key` containing an Exa API key, and `npx` on PATH |

To add a new service, drop an entry into `_MCP_SERVERS` and write an action that calls `effects.mcp_connect(name)` + `effects.mcp_call_tool(conn_id, tool, args)`. See `agent/actions/interactive_actions.py` for the established consumption pattern.

---

## Development Cycle

**ALWAYS follow this sequence when making changes:**

1. **Code**

2. **Format** → `uv run black .`
   - Do NOT skip — Black reformatting can change line numbers that affect any test assertions and downstream diffs.

3. **Lint** → `uv run ruff check .`
   - Auto-fix what's safe: `uv run ruff check --fix`.
   - Investigate every remaining warning — F841 in particular surfaces dropped wiring, not stylistic noise.

4. **Test** → `uv run pytest tests/ -v` if tests exist for the touched code (conventions: `TESTING.md`).

5. **Compile flows** → `uv run ouroboros.py cue-compile` (if CUE files changed)
   - `flows/compiled.json` is a build artifact regenerated from `flows/<set>/*.cue` — it is committed (tests read it directly), so rebuild and include it whenever CUE sources change.

6. **Smoke test** → `uv run ouroboros.py smoke` (for flow/action changes)

7. **Flow linter** → `uv run ouroboros.py lint-flows` (for flow/action changes)

8. **Verify live** → `uv run ouroboros.py mission create --mission_config <test_config>`
   - The above command is all-in-one: cleans, creates, and starts the agent.
   - Requires a running LLMVP server.

Smoke (`uv run ouroboros.py smoke`) runs every flow, without a server, on a made-up project (`agent/smoke/`): each controller from missions at every point it can meet one, each other flow by itself, each call answered in every way a real one can go. It fails on an action, formatter or projection that nothing ran, and on a failure no rule takes (the ones that wait for a later stage are in `agent/smoke/known.py`). A unit it does not reach needs a state (`agent/smoke/project.py`, `corpus.py`), a written reply (`replies.py`) or a scene (`scenes.py`). `python -m agent.flow_smoke --missed` lists the steps and ways out it did not take.

Unit tests passing (when they exist) does not guarantee the agent cycle works end-to-end. Live verification is the only real test for feature work touching flows, actions, or prompts.

---

## LLMVP Backend Server

Ouroboros requires a running LLMVP server for live testing. The LLMVP project lives in `llmvp/` within this repo.

### Starting / Stopping

```bash
cd ouroboros/llmvp
uv run llmvp.py --backend     # starts GraphQL API, waits for pool ready
uv run llmvp.py --stop        # stops the backend
```

### Health Check / Test Completion

```bash
curl -X POST http://localhost:8008/graphql \
  -H "Content-Type: application/json" \
  -d '{"query": "query { health { status poolSize availableInstances } }"}'

curl -X POST http://localhost:8008/graphql \
  -H "Content-Type: application/json" \
  -d '{"query": "query { completion(request: { prompt: \"Hello!\", maxTokens: 50, temperature: 0.7 }) { text tokensGenerated finished } }"}'
```

### Static Knowledge (Universal Context)

LLMVP pre-tokenizes a knowledge base file into a binary token buffer (`data/<model>.tokens.bin`) at preprocessing time. At server startup, this buffer is memory-mapped and prepended to every inference call as a static prefix. The model evaluates these tokens once on first use and the pinned KV is reused for all subsequent calls, so the universal context costs no prefill per request. (It is not "free" overall — it holds KV cells for the whole server lifetime and its length gates every window budget; see `dev/caching/CORPUS.md` §6 for the measured framing.)

The static stream is composed per PERSONA (llmvp/preprocessing/builder.py): the persona file (`config.prompt.persona_file`, e.g. `llmvp/knowledge/SOUL.md`; alternate personas via the `personas:` map) plus the `llmvp/knowledge/` documents, tokenized into `config.knowledge.tokens_bin`. The bin auto-rebuilds when missing or stale. To force a rebuild after editing the soul or knowledge files:

```bash
cd ouroboros/llmvp
uv run python preprocessing/cli.py    # re-tokenize knowledge base
uv run llmvp.py --stop && uv run llmvp.py --backend   # restart to reload
```

This architecture means the soul is always present in every inference call with zero marginal latency or token cost. Per-step prompt templates compose the dynamic portion of each call on top of this static prefix.

---

## Architecture Quick Reference

For full architectural design, see `IMPLEMENTATION.md`. Key concepts:

- **Flow engine** — Declarative CUE flow definitions compiled to JSON. Steps have typed I/O, explicit transitions, and context scoping.
- **Context Contract Architecture** — Every flow declares a `context_tier` (mission_objective → project_goal → flow_directive → session_task) and `returns` with `ends` (what it hands back for each status it ends with). The runtime enforces tier boundaries at dispatch time.
- **Context accumulator** — Data flows between steps via `publishes` + `context.required/optional`. Each step only sees what it declared: asking for another key, or returning one, raises. What it lists in `publishes` comes back every time it does its job (`None` is no value, an empty text or list is one); a key that may be absent goes in `may_publish` with what its absence means; a step that could not do its job returns `StepOutput.failed(kind, message)`, which goes where the step's `on_failed: {to, because}` or a rule on `result.failed` sends it, and else ends the flow with the same cause. An action that several flows share asks `step_input.declares("key")` or `step_input.publishes("key")` first. A flow refuses an input it does not declare, and an action that asks for one raises too (`step_input.takes("key")`).
- **Mission table** — Every step shows which fields of the mission it reads and writes (`mission` in `compiled.json`). Each action, formatter and projection declares them once, in `flows/shared/mission_units.cue`, written from its source; the linter refuses a difference. A field several functions write has a ruling in `mission_fields.cue`, and a count says what takes it back (`cleared_by`).
- **Goals** — Project-level objectives derived from architecture. The director reasons at the goal level, not the task level.
- **Resolvers** — Rule-based (restricted `eval()`, no builtins). A choice the model makes is a menu turn (`menu_single` / `menu_compound`), routed by the turn's `transitions` and able to `publish_selection`.
- **Tail calls** — Replace an external agent loop. Child flows tail-call back to `mission_control`, creating a continuous cycle. Structured returns (not prose) flow back as `last_result`.
- **Effects interface** — All side effects (file I/O, subprocess, inference, persistence, terminal sessions, tracing) go through a swappable protocol. `LocalEffects` for production, `MockEffects` for testing.
- **Circuit breakers** — Multiple targeted safety valves (dispatch-repeat detection, rework budgets, quality-gate exhaustion, cycle budget) limit runaway behavior. The per-task frustration counter has been deprecated; see `IMPLEMENTATION.md` §2.6 and §4.6 for the planned unified replacement.
- **`$ref` resolution** — Typed references in structural fields (params, input_map, tail_call) resolved at runtime by `loader.py`. Replaces Jinja2 `{{ }}` in flow definitions.
- **Prompt templates** — Section-based YAML files in `prompts/` referenced by CUE flows via `prompt_template`. Pre-compute formatters handle complex data formatting.

### Flow Organization

Flows are grouped by role in the agent cycle. For the current flow set, run `uv run ouroboros.py cue-compile` and inspect `flows/compiled.json`, or read the CUE source in `flows/shared/` and `flows/code_core/`.

**Orchestrator flows** operate above any single task. They shape the mission — designing architecture, selecting goals, reasoning about what to work on next. `mission_control` is the always-present hub; `design_and_plan` runs at mission start and when architecture drift is detected.

**Flow-directive flows** are the dispatchable units of work. They receive a specific directive (target file + intent) from `mission_control` and execute it, reporting back a structured `DirectiveReport`. Each handles one class of work: source files, project infrastructure, investigation, behavioral testing. They are the layer where inference-heavy reasoning happens and where diagnosis-on-failure originates.

**Sub-flows** are mechanical execution units invoked synchronously via `action: flow`. They have no agency — they do a specific job and return structured data. `create`/`rewrite`/`patch` are the three modes of file modification; `prepare_context` builds the workspace view most flows need; `run_commands` and `run_session` wrap terminal interaction; `quality_gate` performs structural and behavioral validation.

The full inventory is derivable from the `flows/` set directories at any time. Referring to it in this document would invite drift — the CUE source is the source of truth.

---

## Development Conventions

- **temperature** — prefer `t*` specifiers (multipliers on the model default): `t*0.0`–`t*0.2` deterministic/JSON extraction, `t*0.4`–`t*0.6` balanced planning/editing, `t*0.8` exploratory (see PROMPTING_CONVENTIONS §11 for the full table).
- **Pydantic v2** with strict validation for all models.
- **Declarative CUE** for flow definitions — never Python code for flow structure. Compile with `uv run ouroboros.py cue-compile`.
- **Async callables** with signature `(StepInput) -> StepOutput` for all actions.
- **Effects interface** for all side effects — actions never directly touch filesystem/network.
- **`$ref` references** for structural data plumbing in flows; prompts reference `{input.x}` / `{context.x}` (regex substitution in `agent/loader.py`).
- **Restricted `eval()`** for resolver conditions — no builtins, only context namespace.
- **Prompt conventions** — See `PROMPTING_CONVENTIONS.md` for runtime prompt standards.

---ALWAYS CONSULT PROMPTING_CONVENTIONS.md WHEN ADDING OR MODIFYING ANY PROMPT INSTRUCTIONS---

> **CRITICAL: Read this file completely before making any changes to the codebase.**
> This file MUST remain in context at all times. Do not compact or purge it.
