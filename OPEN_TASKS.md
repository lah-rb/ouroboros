# Open Tasks — Delegation Brief

*Deferred work with enough context to pick up any item cold.*

**This is a LIVING doc.** When an item completes and needs no follow-up,
**delete it** — don't leave a "CLOSED" tombstone. When an item completes but
leaves residue, replace it with the residue only. Findings worth keeping past
the task belong in the memory files, `dev/` docs, or a config comment, not here.

*Last audited 2026-07-30 — every section below was checked against the code,
the run logs, and git history; ten closed items were deleted.*

## Standing constraints (read before touching anything)

- Explicit `git add <files>` only — never `-A`; commits end with the
  Co-Authored-By trailer of whoever/whatever authored them.
- NEVER bare `uv sync` (prunes out-of-band packages: terminal_bench,
  torch, mlx, the editable ~/Repos/tau-bench install). `uv pip install`
  or `uv sync --inexact`.
- llmvp tests run under llmvp's OWN venv: `cd llmvp && .venv/bin/python
  -m pytest tests/`. Main suite: `uv run pytest tests/`. (2026-07-30:
  1845 main / 601 llmvp passing — run them, don't trust the number.)
- Verification fence per change: both suites + `ouroboros.py lint-flows`
  (0 errors / 1 standing advisory) + `smoke` (47/47) + `cli-smoke`
  (19/19) + black/ruff clean. `flows/compiled.json` commits force all
  touched .cue sources into the same commit.
- **Config hygiene:** the last-served config may stay resident between runs —
  the work is varied enough that snapping back to a "production" default has
  no value. What matters is that the active config AND the mission parameters
  are verified correct *before* a run starts. Repoint only when the next run
  needs a different model.
- Test-writing rules: `TESTING.md`. Repo layout: `CONTRIBUTING.md`.
- Server restarts are cheap and pre-approved when a soured/wedged server
  is burning hours (SIGSTOP mission processes → SIGTERM server →
  relaunch → SIGCONT; the agent retry loops ride through).
- **A resident SECONDARY is cold after every bounce.** `paddle-ocr-vl` does
  not come up with LLMVP — it loads on demand, and the FIRST request warms
  it *while itself failing* `is a local config but is not hot`. Restarting
  the server with the `LD_LIBRARY_PATH` cuBLAS pin is only half the
  procedure; a secondary needs an explicit `loadModel`, or the first
  requests after every restart silently no-op. Pre-OCR triage now retries
  once on that error, so the gate self-heals — but anything else calling a
  secondary does not, and a no-op window LOOKS healthy: the triage summary
  reported "4 judged, 4 kept" while judging nothing. That cost a wrong
  conclusion about a prompt fix on 2026-08-25.
- **Serving geometry is measured, not guessed.** KV per-token laws, the
  swa_full ceilings, and the preflight guard live in the config headers
  (`llmvp/configs/*.yaml`) and the `kv-geometry-before-swarm` memory. Compute
  before allocating — three reboots were precomputable. Note the wired limit
  (`iogpu.wired_limit_mb`) is NOT one of those ceilings: four passing
  measurements cross it. Physical memory is what kills the box.

---

## 1. SWE-bench: issue-guided retrieval (the big score lever)

Pilot verdict (memory: swe-bench-verified-pilot): 1/12, with 10/12
failures wall-bound on repo-scale localization — the agent burns its
budget finding WHERE to edit. Build issue-guided retrieval: use the
problem statement to rank/prefetch candidate files+symbols (repomap
PageRank + lexical/embedding match against the issue text) and seed the
diagnose/ingest path with them. Evidence: `runs/swe/` per-instance
traces; `dev/swe_taxonomy.py` classifies failures. Success = localization
time collapses on the pilot set; rerun the 12-instance pilot
(`dev/swe_eval.sh`, predictions archive in `dev/archive/swe_reports/`).

Nothing has been built: `adapters/swe/runner.py:76,79` passes
`problem_statement` through as free text, and `ingest_workspace.cue:90-102`
runs the repomap with no query/focus params. The hook exists but is unwired —
`research_actions.py` documents `focus_files`, populated only from
`context.target_file_path`. Newest pilot artifact is 2026-07-09.

*Build + unit tests need no server; evaluation does.*

## 2. TRAP_BRIEF: the A′ sub-case is still unmeasured

`dev/TRAP_BRIEF.md` documents the deterministic-startup-fail blind-diagnose
trap. The ENV sub-case was root-caused and fixed 2026-07-27 (`e61fdc0`, seven
fixes, 33 mutation-verified tests; `dev/POOLSIDE_TRAP_ROOTCAUSE.md`), as was
the self-reverting-write defect found alongside it (`ea09dd8`,
`tests/test_module_fix_symbol_continue_clobber.py`).

**What is left:** TRAP_BRIEF §7's A′ analysis — ground truth present but
IGNORED, static tracing mis-localising to the wrong package — is a *different*
failure from the env one, and nothing addresses it. Localisation was correct on
every cycle in the env case; the remedy was simply inexpressible. Rerun one
canonical trap task (thompson-nfa-regex-engine or bplus-tree greenfield) to
check it. Confirmed never rerun: no `*nfa*`/`*bplus*` run dirs anywhere, no
goal spec in `dev/`.

**The measurement vehicle exists but has never run.** `dev/poolside_v3_followon.sh`
records `F821` and `repeat_warn` in its OUTCOME file (lines 136-141), but its
only log is 336 bytes and ends at "waiting for the quant A/B driver" — there is
no arm-3 work dir and no OUTCOME sidecar carrying those counters.

**Related, and the reason arm 3 matters — lint asks, and that is FINAL.**
`753ccf8` + `9194f7a` made a failed `lint:` check set `structural_block_reason`
= "lint" until `goal.lint_reviewed` (`reporting_actions.py:402`,
`models.py:300`), so an F821 blocks for exactly one fix-or-defer pass and is
then accepted. **This is the settled design, not a half-measure** (operator,
2026-07-30): hard-gating lint creates inescapable trap surface — a goal whose
lint finding the model cannot resolve would loop forever with no route out,
which is precisely the trap class `dev/TRAP_BRIEF.md` exists to document. The
one-pass ask gets the finding in front of the model at write time without
manufacturing a new dead end. `pipeline_actions.py:757` keeping
`"required": tier == "syntax"` is therefore correct and should stay.

What is genuinely owed is only the **measurement**: zero live firings of
`Structural sweep: lint review` across every run to date, including
post-commit ones. The behaviour has never been observed in the wild, so we
know it ships but not what it does. That is what arm 3 would show.

## 3. TB2: the next measurement

Canary complete — **adaptive 2/8 (first-ever winning-avg-corewars pass) vs
flat 1/8**. The oracle fixes shipped and were retested: **chess-best-move and
mteb-retrieve were rerun on gpt-oss and did NOT flip**, which leans capability
ceiling rather than framework adjustment. No retake is owed on those two
unless new work changes the substrate — then they are the canonical pair.

Open decision: **full-89 single-arm adaptive run** against the 18.7% Terminus
baseline (`dev/tb2_harbor_gptoss.sh`). The only large TB2 run on disk is
`runs/tb2-harbor-gptoss/2026-06-18__21-40-35/` (35 tasks), which predates the
adaptive work entirely.

Also still deferred: the **context-budget arm** — reduced `prepare_context`
budgets for fix-mode rewrites, since the 26k-token rewrite prompts were the
KV-collision trigger. Unvalidated and untouched: `prepare_context.cue:41` is
still `context_budget: 8`, `:73 max_chars: 3000`. Luke wants this validated
carefully, not assumed.

## 4. Adaptive thinking — router DEMOTED to experimental (2026-07-25)

**Read `dev/ADAPTIVE_THINKING_STATUS.md` first** — it carries the methodology,
the failure shape, the live results, and the tree-walk plan. The short version:
the learned router is EXPERIMENTAL and effectively inert (0–3% activation); its
shipped artifact has classes `['low','medium']` only, so it cannot escalate to
high at all; the −42% canary is withdrawn. The cue-authored static highs are NOT
demoted. **DECISION (Luke, 2026-07-26): start fresh — capture dynamic content
only, present only the dynamic portion to the router. Phase 0 is dead.**

**First rung, and nothing else starts before it (§8.0.1): one shared
representation function** imported by both the runtime router call and the
capture tooling — the bug class was two paths assumed to produce the same
string and never compared. NOT implemented: `reasoning_router.py:127-132` still
takes the whole `prompt`, both call sites (`runtime.py:992-996`, `:1244-1248`)
hand it the full render, and `turn_renderer.render()` has no dynamic-only
variant. No capture-side assertion, no extractor hash.

Remaining format work:

- **Gate membership dial.** `llmvp/formats/chatml.yaml:35` is still
  `gate_levels: ["medium","high"]`; levels are identity after the blind boss
  panel. Nearly inert in practice while the router activates <1% of the time.
- **Head-swap is INERT on step37** (`step37-flash-196b-a11.yaml`, formerly
  called step35 here — no `step35` exists in the repo any more).
  `reasoning_head_swap: true` at `:35` but `resident_seq_cache: false` at `:57`
  because `memory_can_shift=False`, and the config says so itself. Routed
  medium and high are therefore identical in DEPTH — the gate is the only real
  dial. Flags kept as intent; the depth dial self-activates if upstream makes
  step37 shiftable.

## 5. Seam gate: the fail-open WARNING still lies, and the counter is mis-scoped

`_phase_exit_seam_gate` (`mission_actions.py:2063`) is validated live — 156×
`Seam gate: clean`. It also fired 8× `attempt bound reached (3/3) — failing
OPEN, phase exits with UNRESOLVED seams`. **Those eight were read on
2026-07-30 and the WARNING is mostly wrong.** Three defects; **the third is
fixed**, the first two are open and are the reason this section stays:

**1. The bound check runs BEFORE any analysis, so the claim is never
established.** `mission_actions.py:2100-2110` returns `None` on the attempt
count without reading a file, without `_transfer_shape_violations`, without
`action_run_contract_typecheck`. "Phase exits with UNRESOLVED seams" is
asserted from a stale note, not measured. Verified against the artifacts: of
the 8 firings, **3 had every seam already fixed** (qwen3-next's `_ask` /
`_handle_dialogue_choice` / `world_data` all resolved in the final
`engine.py`; laguna's `_restart` fixed at cycle 33, *before* the first
WARNING). The other 5 are one devstral run re-reporting a single stale note
set at five successive phase exits. Fix: re-run the (deterministic, cheap)
checks before claiming anything, so a fail-open says what is actually broken.

**2. The counter is mission-lifetime, never reset on a clean pass.**
`attempts` sums every `seam_gate`-tagged note over the whole mission. The qwen
log is the proof: `Seam gate: clean` at four separate exits interleaved
between the failures, counter climbing throughout — three *unrelated,
sequentially-arising* seams, each fixed on the first try, and the mission was
then permanently locked out of the gate. Key the counter to the seam identity
(or reset it on a clean pass); the bound is mis-scoped, not too low.

**3. FIXED 2026-07-30 (`fbad927`) — the missing-self-method shape.** Devstral
hit `GameEngine._handle_flee` three times with byte-identical seam text
because the dispatch localized to the **calling** symbol and said "fix
{target} so its cross-module calls match", so a missing-*definition* seam got
its caller re-edited three times and the method was never written. The seam
was also unreachable: it sat in `_handle_command`, a second dispatcher the
model wrote mid-migration to helper style and never wired up. Three changes
landed: `_symbol_reachability()` (in `batch_structural_actions.py`, beside
`_transfer_shape_violations`) makes a seam whose every access site is dead
report-only rather than blocking; a missing definition now dispatches "ADD
these members, do not edit the call sites"; and dead duplicates plus orphaned
module-level methods are surfaced under a `seam_gate_advisory` tag that
cannot consume the attempt budget. Biased toward LIVE throughout — dunders,
decorated symbols, `main`, `test_*` and any name in a string are live,
recursion is not reachability, unknown access sites stay blocking. 20 tests,
5/5 mutations bite.

Still true, and unfixed: the gate is **misnamed for what fires** — all 8
surviving seams were intra-module self-attribute errors from the typecheck
half, while the cross-module transfer-shape half produced zero, yet the
non-missing-definition message still says "cross-module"; and the note stores
`seams[:300]`, truncating mid-token in all 8, while the WARNING tells the
operator the evidence is in those notes.

Also open: a **prefill-rate-scaled context-diet knob** (server advertises the
rate via health). Not implemented anywhere — `decode_tps` exists only as a
reporting field (`agent/trace.py:727`), never as an input to a budget.

## 6. Swarm / research arc residue

- **Live batched leak drill** — cancel a session turn under a swarm config and
  watch `checkedOut`/`engineActiveStreams` return to 0 within a reaper sweep.
  The fix is unit-tested (`tests/test_watchdog_identity.py`) and behaved in the
  wild; this is the deliberate drill. No drill script exists yet.
  (The POOL-mode sibling — CancelledError in `_heal_instance` stranding a
  limit=1 pool's only instance — is CLOSED 2026-08-03, `9da59d0`:
  shield + finally-requeue mirroring `_release_seat`, pinned by
  `llmvp/tests/test_pool_release_hardening.py`.)
- **deep_research calibration** — extract-step INSUFFICIENT rate was high, and
  the single skeptic returned 26/28 unsupported on the first live run. Run the
  verify panel against a factual brief with known-good answers to calibrate the
  three-way verdict before trusting the [UNVERIFIED] flags.
- **Substrate-aware research budget** — scale wave count by measured decode
  rate so the same flow isn't ruinous on a 35 tok/s model.
  `deep_research_actions.py:66-69` is still fixed constants.
- **Richer doctest-failure capture in gate reports** — the diagnosis triage
  fan-out correctly DEFERRED on impoverished doctest output; the fix is
  capturing more of the failure, not loosening the gate.
  `contract_swarm_actions.py:1396-1414` still runs bare `python -m doctest`
  with no report flags and truncates at 800 chars.

## 7. Test-suite work — what's left

**Deliberately deferred rows** (`TESTING.md` says why): `test_data_ops.py` /
`test_schema_registry.py` / `test_frame_editor.py` parametrization — seven
parametrization files in one pass is where quality drops, and the mechanics are
now proven, so these are cheap whenever wanted. (Still zero `parametrize` in all
three.)

**Not done, and the reason matters:**

- `Mutation.swap_model` (`llmvp/api/graphql_api.py:983`) — it mutates the
  `_session_manager` module global with three outcomes and is tested nowhere;
  `test_model_swap.py` covers `core/model_swap.py` beneath it, not the
  resolver. Skipped only because it is net-new test design against the API
  layer, not because it is low value.
- **Runtime error-publication semantics — an OPEN QUESTION, not a gap.**
  `agent/runtime.py:1096-1113`: when an inference returns `result.error`, the
  runtime publishes `result.text` (empty on error) under EVERY key in
  `step_def.publishes`. Downstream steps then run on `""` rather than seeing a
  failure. That may be intended fail-soft or may be a bug; nothing pins it
  either way, and pinning the wrong one as "the contract" is worse than
  leaving it unpinned. **Decide the intent first, then test it.**

**Method note worth keeping** (now in `TESTING.md`): the mutation spot-check
earned its place four times in one day, twice by catching a test the author had
just written and believed. Its `assert count == 1` on the pattern match is
load-bearing — a mutation that silently fails to apply reports "all green" and
reads as confirmation.

## 8. generate_stream_sync request-prep extraction (SOAK-GATED)

The last "giants" item: shared `_prepare_stream_request()` for the
static/dynamic split + stop defaulting + kv_base + tracker.start that
`generate_stream_sync` (`llama_cpp_backend.py:3781`) and `_batched_stream`
(`:4315`) both do. The duplication is intact.

**Soak clock reset again 2026-07-30** — the backend took three more surgeries
this week (batched snapshots `c3b90dd`, the batched flow band `59ba951`, the
legacy-splice deletion `25b8af2`). Do not start until those have soaked under
real load for several days.

## 9. Abandoned requests + terminal planning steps

The **retry half of this item shipped** (`21e3d2e`): transient inference errors
now retry with backoff at the effect layer
(`agent/effects/inference.py:616-628`, markers `"instances are busy"` /
`"connection error"`, backoff 5/15/45s, bounded by `OURO_TRANSIENT_RETRIES`).
Marker coverage is narrow — a literal "connection reset" or a differently
worded no-instance error would not match.

**Still open, and it re-bit on 2026-07-30:**

- `dev/context_pressure_probe.py` has **no cancellation path at all** — it
  abandons the socket on timeout and never sends a request id, so it cannot
  cancel. An abandoned socket leaves the server working, which is what
  manufactured the original "busy". Block E of the caching experiment observed
  the same shape again: a 10-minute client timeout left all 64 abandoned
  generations running to completion. (Server-side cancel exists —
  `batched_engine.py:515` — this is unwired client, not missing capability.
  Note the server now retires abandoned NON-streaming completions on
  disconnect, `7eff4d7`, which covers the API path but not this probe.)
- **Five planning steps are still terminal on an infrastructure error.** The
  shape `{result.tokens_generated > 0 → parse} / {true → failed}` means "the
  model generated nothing" and "we never got an instance" land identically on
  a terminal `failed`: `design_and_plan.cue:158-159` and `:175-176`,
  `replan.cue:127-128` and `:169-170`, `plan_research.cue:63-64`. The effect
  layer mitigates but does not remove this.

## 10. Shared prefix cache — the remaining two workloads

**Reference: `dev/caching/CORPUS.md` + `EXPERIMENT.md`.** The case is measured
and settled: prefill does not parallelize (serialization ≈ 1.0 at every width,
so seats cannot help prefill-bound work), and shared KV costs ~6% of private KV
(`w = 0.06`, measured by intervention). So the whole serving-performance
question reduces to **what fraction of a prompt can be made shared** — and
tokens that are PRIVATE pay full freight in both phases.

The stateless-completion row is now solved (flow band, shipped and
live-accepted 2026-07-30). Two rows remain:

### 10a. The swarm fan-out case — where this is worth the most

A contract-swarm fan-out runs N independent workers that share a large common
context (blueprint, contracts, interface vocabulary) and differ only in their
symbol. Today each worker prefills that shared context independently, so a
20-worker wave pays for it 20 times. Pinning it ONCE and forking to each worker
seat is exactly what `SEQ_STATIC` already does for the global static prefix —
the machinery exists, it is just not reachable per-workload.

**The experiment has NOT been run.** Block E resolved a different question (the
pool-fit over-count, F12 — 64 × 9k unique prompts at ~78% occupancy, single
arm, no comparison wave). What 10a still needs: measure the shared fraction of
a real fan-out's worker prompts, then A/B a pinned-shared-prefix wave against
the current cold-prefill wave **at matched N**, reporting prefill tokens saved,
wall-clock delta, and whether the forked KV stays correct across workers (the
correctness bar, not just the speed one).
`dev/swarm_performance/prefill_grid.py` still has only the cold arm —
`cachedPrefixTokens` appears solely as the proof-of-cold assertion — so it
remains the natural base to extend.

### 10b. Speculative decoding for swarm decode — GATED on one measurement

The lesser lever (prefill is ~82% of wall clock; this trims the other 18%), but
the precondition is satisfied and it has never been tested in the regime that
matters. SD was measured HARMFUL single-stream at ~65 tok/s; that says little
about swarm workers at 2-6 tok/s per stream.

**The precondition IS met.** From the 2026-07-26 decode ladder, the marginal
cost of a token in a batched step falls monotonically and has NOT flattened:

    N       1     2     4     8    16    32    48    64    96   128
    ms/tok 19.8  13.6  10.5   9.3   7.3   6.9   5.7   4.9   4.25  3.62

**The catch: SD and batching harvest the SAME slack.** Break-even acceptance at
N=64 (sub-linear batch-cost fit) — note it gets HARDER as K grows, the opposite
of the single-stream case:

    K=3  batch 64->192 (x2.21 step)  needs ~65% acceptance
    K=4  batch 64->256 (x2.71 step)  needs ~70%
    K=6  batch 64->384 (x3.63 step)  needs ~78%

**Two blockers.** The batched engine has NO speculative path (`grep -i draft
llmvp/inference/batched_engine.py` → 0 matches; `config.py:615` raises on
`decode_mode: batched` + `speculative`), and swarms run batched — so this is a
build, not a config flip. And our draft is n-gram/prompt-lookup, not a draft
model (EAGLE-3 is in llama.cpp C++ but unbound in our fork — see the
llmvp-binding memory); prompt-lookup accepts well only when output COPIES from
input.

**THE GATE — do this before writing any engine code.** Pool mode already has
working speculative. Run it on representative swarm worker prompts and record
accepted-vs-proposed tokens:

    acceptance >= 70%  -> build batched SD; expect ~1.1-1.3x on swarm decode
    acceptance <  65%  -> it can only lose. Close the question for good rather
                          than relitigating it every few months.

Not yet runnable as specified: there is **no accepted-vs-proposed
instrumentation** in `llmvp/`. `dev/spec_bench.py` is the *single-stream*
June benchmark, keyed on `decodeTpsRecent` with file-reproduction prompts — it
is the inadequate result this gate exists to supersede, not the gate. Record
the measured rate either way; a null result is worth keeping, because
"speculative decoding on Mac" keeps coming back.

## 11. Transient-file flush — the brownfield gap

The declaration-drift defect is FIXED (2026-07-29): `transient_files` is now
declared in `project_ops` (`declare_artifacts` → `persist_artifacts`) where the
code already exists and can be READ instead of predicted, backed by
`schemas/runtime_artifacts.json` requiring a `written_by` citation;
`_extract_python_signature` emits module-level path constants so the fact is
visible; reconcile carries the prior value forward on omission; and a tripwire
reports unaccounted program-generated files. Verified end to end on the hy3
artifact.

**RESOLVED 2026-08-06/07 — the universal fix was built, then improved.** It
bit (hy3: save.json undeclared for a full run), and the observation design
shipped as written: pre-session snapshot + post-session diff
(`action_snapshot_workspace` / `flush_transient_files`), so the transient set
is observed on EVERY interact regardless of project_ops — the brownfield gap
is closed. The operator then ruled deletion be DEFERRED (2026-08-07): session
end records to `mission.observed_transient_files`; deletion happens at the
next interact entry, on pause, and at completion, so artifacts stay
inspectable between sessions. Postscript on the declaration path: its
warning-driven repair abandoned after two dispatches because
`architecture.transient_files` is mission metadata no fix flow can write —
observation IS the declaration now.

### 11a. Vacuous verification, same run

**The three `project_ops` defects recorded here were fixed 2026-07-30**
(`91451f7`, alongside the plan_setup split): the phantom `setup_complete`
return is removed, `test_install_command` was added to the schema that
forbade it, and `write_files` now reports `parse_failed` and routes it to
`build_report_failure` instead of treating a fence-parse failure as success.

Still open, from the same run: **7 of 9 failed reports recorded ZERO checks**
(`checks_passed: [] / checks_failed: []`). A failure verdict with no checkable
items is unfalsifiable — the vacuous-verification shape again.

## 12. Tier scores are confounded by cache strategy (S1 handicap)

**Operator ask, 2026-07-30.** `dev/caching/FEATURE_MATRIX.md` establishes that
S2 (pool + resident) is the optimum for any model that supports it, and that the
four S1 models (qwen3.5-122b, qwen3.6-27b, step37, qwen3.6-35b) can layer
**nothing** — no flow cache, no snapshots, no head-swap, no windowing, and
sessions that re-prefill entirely every turn.

So every tier placement for an S1 model was earned while paying **7.8–9.8× the
prefill** of its S2 competitors, and the losses we already attribute to "capacity"
(memory: framework-overhead-timeouts) may be partly strategy. Right now the
ledger pools them as if the substrate were equal.

**The cheap fix costs nothing extra:** every arm already reports the strategy
triple in health (`sessionStrategy` / `sessionCanShift` / `residentRequested`).
Tag each tier result with its strategy and report S1 placements separately
rather than pooled.

**The honest ceiling:** a matched A/B is impossible by construction — an S1
model cannot be put on S2, that is what S1 *means*. So report the handicap
alongside the score; never subtract it and never impute a counterfactual.

## 13. The 1800s context refresh is an undeclared generation ceiling

Found 2026-07-30 while characterizing the laguna ramble. `context_refresh_seconds`
(default 1800) fires on a WALL CLOCK, and under batched with a drain window it
fires while busy — so **any generation longer than ~30 minutes is retired**,
whatever `max_tokens` says. Three separate arms hit it (60,659 / 50,497 /
39,711 tokens, all evicted mid-generation, all shipping zero files).

Nobody set it as a generation limit. It is invisible in the config, it is not
mentioned where `max_tokens_default` is chosen, and the failure it produces is
the expensive one: the work is discarded AND the refresh wipes the flow band
and demotes hot snapshots, so it degrades the following arm too.

Not obviously wrong — a 30-minute single generation is usually pathological —
but it should be a DECLARED policy with its own name rather than a side effect
of a cache-hygiene timer. Options: a real `max_generation_seconds`, or exempting
an in-flight generation from the timed refresh, or leaving it and documenting
it where generation budgets are set.

**2026-08-08 update — the OPPOSITE failure found, and pool mode is now
structurally exempt.** On `decode_mode: pool` the refresh NEVER fired at all:
trigger (a) needs an idle poll pinned sessions never allow, and (b)'s
fire-while-busy drain is batched-only — a 45h hy3 run logged ZERO refreshes,
the deferral counter wasn't exposed, and the un-refreshed rot climbed to
22+ degeneration events and killed the server twice. Fixed (`6141f1d`):
past-due counters piggyback the heal-on-release path, so pool-mode refreshes
fire only BETWEEN sessions — which also resolves this section's ceiling
concern for pool mode by construction (a release-time refresh cannot retire
an in-flight generation). The undeclared-ceiling question now applies ONLY
to batched-drain configs. `refresh_deferred` is exposed in health.

**Caveat on any past reading of `degen`:** the tier degeneration counter read
the wrong log file and could never rise (fixed 2026-07-30, `5fbe939`). Every
tier arm on disk — 15 across all sweeps — recorded `degen=0`, including one
whose long-cycle guard demonstrably fired. Any conclusion resting on a clean
degen reading is unsupported, not confirmed.

**And `degen` is a LOOP detector, not a waste detector.** It measures distinct
n-gram ratio against a threshold tuned for repetition (0.125). The two most
expensive failures measured — 110k+ wasted tokens across two arms — scored
0.62 and 0.67 and never tripped it, because coherent deliberation is not
repetitive. Files-per-minute and the presence of an eviction capture are the
signals that actually discriminated.

## 14. Small items (grab-bag)

- Agent-side identical-retry backoff: the KV-eviction and anti-gut loops
  both retried the same dispatch unchanged for hours. What exists today is
  one-shot escalation on a single goal (`models.py:262,344,904-906`), not a
  dispatch-level "same goal+flow failed N× in a row → backoff/escalate" guard.
  **Sharper as of 2026-08-08:** the uncapped retest produced the same shape
  (phase two: 33 honored retests; quit: 23 via the accommodation loop), and
  the raw counters a backoff would key on now EXIST on the goal
  (`retest_count`, `escalation_count`, `last_escalation_attempts`) — the
  guard is a policy over data already collected.
- Standing lint advisory: `add_symbol.generate_new_symbol` string-match
  condition (arguably a linter over-trigger — either exempt emptiness
  checks in flow_lint or convert the step). Distinct from the flow-contract errors fixed 2026-07-30.
- **Qwen3-Next resident-cache re-verification.** It carries
  `resident_seq_cache: true` on a 2026-07-02 three-turn probe and has no
  `probe_verified_cache:` block; it was not in the Block F sweep, so its
  resident claim has never been checked under the depth-12 / flipped-flags
  regime that reclassified several other models. Windowing follow-ups from the
  `resident-seq-cache-implemented` memory ride along.
- Branch `ingest-workspace-and-tb-comparison` merge decision — now **413
  commits** ahead of `main`, whose tip is `4198104`. The longer this sits the
  less "decision" and the more "migration" it becomes.

## 15. Parked until triggered (do NOT start unprompted)

- **Polish/creativity gate** (rank 60 reserved in PHASE_RANKS): a
  `flows/code_core/polish_gate.cue` modeled on quality_gate.cue (review →
  structured findings → harvest `type="polish"` goals → `polish_verified`
  flag); dimensions = player-facing prose, creative richness, UX affordances,
  thematic consistency. Quality-gate pass would switch to setting
  `quality_verified` with the terminal moving to rank 60; mirror rules in both
  swarm controllers; prompts under `prompts/code_core/polish_gate/`; MUST fail
  on zero checkable items (the vacuous-verification trap); opt-in via
  `top_phase: polish`.
- 615-turn quarantine panel (K=7 highs + splits) under
  `dev/JUDGE_STANDARD.md` + the 250-turn post-featurizer-fix
  regeneration calibration. Trigger: wanting to grow/re-train the
  reasoning router (provenance chain preserved in dev/ for exactly this).
- Context-refresh stub-rate auto-trigger (the timed cap + drain covers
  the operational need; a signal-based trigger is a refinement).
- MTP / speculative decode: NO-GO recorded — the fork exposes the nextn layer
  but hidden-state handoff is absent (0–1% acceptance). Wait for upstream; do
  not re-spike without an upstream change.
## 16. Batch-creation fallback: session-driven batch or swarm serial

**Not a defect — the CURRENT fallback works and the shape is expected**
(operator, 2026-07-31). Logged so the option is not re-derived from scratch
later.

Batch structural delivery is BIMODAL, and that is the normal shape rather
than a problem. In the 2026-07-30 smoke (18 arms):

| batch outcome | arms |
|---|---|
| wrote 100% of declared | devstral 9/9 · gpt-oss 11/11 · gpt-oss-swarm 11/11 · hy3 6/6 · laguna-xs 7/7 · mistral 10/10 · qwen3.6-27b 11/11 · qwen3.6-35b 7/7 · step37 8/8 |
| near-complete | qwen3.5 11/12 |
| wrote 0 or 1 | qwen-next 1/8 · glm 1/7 · laguna-s-apex 0/7 · olmo-instruct 0/7 |

Operator reading: the success rate is BETTER than expected. qwen3.6-27b landed
a batch for the FIRST time. laguna and glm have both batched successfully
before, so they are FLIPPY on consistency rather than incapable. qwen-next and
olmo are par for the course. qwen3.6 MoE "always lands like that"; a different
shape would be the surprising result.

**What serial fallback currently buys**, from the four collapse cases — it is
the difference between a salvaged arm and a lost one:

    qwen-next    batch 1/8 -> 8 files  (fully recovered)
    glm          batch 1/7 -> 3 files  (partial; the 14.3k-token long-cycle
                                        loop happened HERE, in serial)
    olmo-instr   batch 0/7 -> 2 files
    laguna-apex  batch 0/7 -> 0 files  (batch failure WAS the run failure at
                                        the 20m cap; the same config produced
                                        13 files at 2h)

**The two candidate replacements**, neither worth doing now:

1. **Session-driven batch** — retry the batch inside a live session rather than
   dropping to per-file serial, so the model keeps the declared file list in
   context instead of re-deriving each file cold.
2. **Swarm serial** — fan the missing files out to parallel one-shot workers
   instead of walking them serially. The arm most damaged by serial (glm) lost
   its time to ONE file's loop; parallel workers bound that blast radius to a
   single worker.

**Trigger to revisit:** a 2h arm where serial fallback still fails to recover a
collapsed batch. The smoke's evidence is confounded by the 20-minute cap —
laguna-apex looked like a total loss there and produced 13 files at 2h.

---

## 17. The design gate rejects a VALID src/ layout — 5 arms lost

**CONFIRMED DEFECT, not a model failure.**
**Status:** FIX LANDED 2026-07-31 (`5852992`): third exemplar (coherent NESTED)
plus the sys.path discriminator in the critic prompt. REMAINING = the live
retest: re-run the three gemma arms (~2 min each) at epoch v2.0 open to
validate the fix on the exact failing designs. The deterministic
materialise-and-import refutation below stays as OPTIONAL hardening — land it
only if the retest still shows a false incoherence.

### What happens

gemma-4-26b designs this, three times, across two sampling regimes and two
decode strategies, in wording that is near-verbatim identical each time:

    import_scheme: package     init_files: True
    run_command: python main.py    working_directory: project root
    modules: src/models.py src/loader.py src/parser.py src/io_handler.py
             src/engine.py main.py

`design_gate_critique` returns incoherent with:

    "run_command `python main.py` is at the project root, but `main.py`
     attempts to import from `src/engine`, which is not importable as `src`
     unless `src` is treated as a package, but the import scheme is 'package'
     and the modules are nested under `src/`"

Three reconcile attempts reproduce the same layout, the budget exhausts, the
mission dies at 1-2 minutes with ZERO files.

### The claim is false. Verified three ways (2026-07-31)

    scheme=package, init_files=True, `python main.py` from root  -> IMPORTS FINE
    the same layout with NO __init__.py                          -> IMPORTS FINE
      (PEP 420 namespace packages, Python 3.3+; this box runs 3.14.6)

`init_files: True` is declared IN THE ARCHITECTURE THE CRITIC IS READING, so
`src/__init__.py` would exist and `src` is a regular package. The critic's own
objection is answered by a field in its input.

### Why the over-block guard did not catch it

`action_ground_design_gate_verdict` flips an incoherent verdict to coherent when
NO CONCRETE CRITERION SURVIVES grounding. This criterion is concrete: it names
real files and states a specific mechanism. It is simply WRONG. **The guard
filters UNGROUNDED critiques, not INCORRECT ones**, and nothing anywhere in the
pipeline ever attempts the import it is adjudicating.

Same class as the acceptance-check permanent veto (fixed 2026-07-18): a
mis-grounded derived check vetoing correct work.

### Cost so far

    tier_20260730-220500  arm05 gemma-4-26b-a4b          0 files, 2 min
    tier_20260730-220500  arm06 gemma-4-26b-a4b-batched  0 files, 2 min
    tier_20260731-050209  arm05 gemma-4-26b-a4b          0 files, 2 min
    tier_20260731-050209  arm06 gemma-4-26b-a4b-batched  0 files, 1 min

Four arms to this defect. A fifth (gemma-4-31b, smoke arm07) died separately to
the degen-abort, now fixed.

WARNING FOR THE LEDGER: the 2026-07-31 morning read of the smoke recorded
"gemma-26b fails identically under both strategies, so the failure is
model-level with no strategy component." That conclusion is WITHDRAWN. The
identical wording across independent runs was the tell — models do not usually
reproduce prose verbatim; a deterministic gate does.

### The fix

Before accepting a layout-incoherence verdict, make the claim decidable:
materialise the declared module paths in a temp dir with the declared
`init_files`, and attempt the import implied by `run_command`. If it imports,
REFUTE the criterion. Milliseconds, and it converts an LLM opinion into a
deterministic check on the one thing here that is mechanically decidable.

### Timing

Recommended: land AFTER the current sweep, then re-run the three gemma arms —
they cost ~2 minutes each, so it is a ~6-minute retest rather than a restart.
Landing mid-sweep changes which architectures survive for arms 7-18, which is a
larger contamination than the design_initial retry (that only fired where an arm
was already dead).

---

## 18. The seam gate holds the decisive defect in its hand and discards it

**Status:** CLOSED 2026-08-02 (`1de18a7`): live→dead seam transitions BLOCK
(static false-dead never transitions), the gate runs on every fileset change,
and a zero-gate-run park WARNS (§19's half). Remaining validation is simply the
v2 field runs exercising it.
**Found:** 2026-08-01, arm13 (qwen3.5-122b) of `tier_20260731-050209`.
**Reproduce:** `uv run python -P dev/blind_panel/seam_deadcheck.py`

### What happened

Arm13 shipped a well-built world attached to a game that cannot be finished. A
blind judge reached the Boss Chamber in two moves, holding the exact item the
boss is weak to, and got:

    A Dark Lord blocks your path!
    Type 'attack' to engage the enemy.
    > Unknown command: attack

`GameEngine.initiate_combat()` — a complete, working turn-based system with
phase transitions, a weakness bonus and a flee roll — has **zero callers in the
shipped tree**. Three monsters are inert, the two-phase boss is inert, and a
fully-written victory screen, defeat screen and `restart` branch are all
permanently unreachable. Conformance scored 9/10; `no_broken_functions` scored
6/20. The gap between reading this artifact and playing it is one missing
`elif`.

### It was an edit that did it, and the gate watched it happen

`adventure/engine.py-e` (02:30) is the pre-edit copy; the shipped `engine.py`
(03:07) is newer. The diff is 31 lines and bundles two unrelated changes:

    <             self.initiate_combat(next_room.monster)
    <         else:
    <             self.display_current_room()
    ---
    >             monster_obj = self.monsters[next_room.monster]
    >             self.io.display_message(f"A {monster_obj.name} blocks your path!")
    >             self.io.display_message("Type 'attack' to engage the enemy.")

...alongside `for i,` → `for _i,` in three loops. The lint diagnosis on record is
*"Root cause: Two enumerate() loops in adventure/engine.py use..."* — so a
cosmetic lint fix was dispatched, localization selected `symbol GameEngine` (the
whole god-class), and the rewrite silently deleted the only call into combat
while satisfying the lint complaint it was sent to fix.

Immediately after, the log reads:

    Cross-module type check: 8/8 files clean
    Seam gate: clean — 8 file(s) checked (transfer-shape + typecheck),
               no reachable mismatches (0 unreachable seam(s), 0 cruft item(s))

### The gate already computed the answer

`_phase_exit_seam_gate` calls `_symbol_reachability(sources)`, whose `dead` key
is documented as *"defined, never referenced anywhere else."* Run over the
shipped tree it returns **two** symbols:

    adventure/engine.py::GameEngine.initiate_combat     <-- the decisive defect
    adventure/state.py::StateManager.has_save

One of two on this arm. (That ratio is arm13-specific -- see the campaign-wide
check below, which found 47 dead symbols across 12 arms and a real
false-positive mode.) The gate had the finding and threw it away.

**Why it is invisible.** `dead` is consulted only inside the loop over
`problems`, and `problems` is populated exclusively from transfer-shape and
typecheck output — i.e. `has no attribute/method 'X'` mismatches. It is used to
DECIDE WHETHER A REPORTED MISMATCH IS BLOCKING, never to raise one. A method
that exists, is correct, and simply has no callers generates no mismatch, so it
never enters `problems`, `unreachable` stays empty, and the gate reports clean.

The gate detects *"A calls B.x and B has no x."* It cannot detect *"B.x is
perfect and nobody calls it"* — which is the shape that killed this artifact,
and the shape the campaign's own §3.1 numbers say is the field's dominant
failure (28.6% earned across seven models, see
`dev/blind_panel/RESULTS_tier_2026-07-31.md`).

### Campaign-wide check — which decides the fix

**CORRECTION to the paragraph above.** "One of two, no noise" is true of arm13
and does NOT generalise; it was measured on one arm and should not have been
written as a property of the signal. Swept across all 12 staged arms
(`dev/blind_panel/seam_deadcheck.py`):

| | |
|---|---|
| total dead symbols, 12 arms | **47** |
| dead symbols in the core playable loop | 8 |
| arms with a core-loop dead symbol | 6 of 12 |
| arms where the dead set is **CONFOUNDED** | 2 of 12 |

Two findings change the recommendation:

1. **Dead code is normal, not exceptional.** 47 symbols across 12 arms, most of
   them unused accessors and helpers (`WorldState.get_room`,
   `DialogueEngine.reset`, `Player.get_total_defense`). Blocking on the raw dead
   set would stall healthy runs constantly.

2. **The dead set has a false-positive mode, and it is not rare.** arm04 reports
   21 dead symbols including its entire `handle_*` family — yet that arm scored
   53 and played fine. Cause: `engine.py:58` dispatches with
   `getattr(self, handler_name, self.handle_unknown)`, a COMPUTED name no static
   scan can resolve, and the arm ships two complete trees (`engine.py` and
   `src/engine.py`, each with its own `GameEngine`). `_symbol_reachability`'s
   docstring says dynamically dispatched symbols are treated as live, but that
   only holds for literal attribute names. arm07 is confounded too.

### FIXED (2026-08-01) — regression gate + cadence landed together with §19

`_symbol_reachability` now returns the full `defined` universe; the gate keeps
a process-local per-mission memo (previous defined/dead sets, run counter,
fileset hash) and BLOCKS on the live→dead TRANSITION: a symbol reachable at
the previous check whose last caller an edit removed. The directive names the
severed call and offers the deliberate-removal exit (deleting the dead
definition clears it), and baseline retention re-flags an unresolved
regression instead of adopting it as the new normal. The arm04 confound
cannot trip it — static false-dead never transitions. Tests:
`tests/test_seam_gate_regression_and_cadence.py` (the arm13 shape end-to-end,
stable-dead immunity, deliberate-removal clearing, re-flag persistence).

### The original fix sketch (superseded by the above, kept for the record)

1. **Advisory (safe, low value on its own).** Add core-loop dead symbols to the
   existing `cruft` channel, which already writes a `seam_gate_advisory` note.
   Changes no control flow. Must stay non-blocking per §2154-2160. With 47
   symbols across 12 arms this is mostly noise, so treat it as breadcrumbs for a
   human reading the notes, not as a mechanism.

2. **Blocking on a reachability REGRESSION — this is the one to build.**
   Persist the previous phase-exit dead set on the mission; block when a symbol
   that was LIVE becomes DEAD. `initiate_combat` was live at 02:30 and dead at
   03:07.

   **The sweep supplies the argument that intuition could not:** a static false
   positive is STABLE ACROSS PHASE EXITS. arm04's `handle_*` methods look dead at
   every single check, so no live→dead transition ever fires and the confound is
   structurally invisible to a regression test. Only a genuine change in
   reachability trips it. The regression formulation is therefore immune to the
   exact failure mode that makes option 1 unusable as a gate — which is a
   stronger reason to prefer it than "it is higher signal."

   Scope it to the core loop or to symbols above a size floor if the first
   trial is noisy, but the transition test is the mechanism.

### Timing

Land AFTER the sweep completes. Arms 1-14 ran with the current gate; changing
what blocks mid-flight makes later arms non-comparable and contaminates the DoE
table. Same reasoning as §17.

### Loose end (unresolved, low priority)

`adventure/engine.py-e` shipped inside the package and cost the artifact a point
on organization. The `-e` suffix is the BSD `sed -i -e` signature, but there is
no `sed` anywhere in the arm's run log and no `-e` backup writer in our tree, so
its origin is unexplained. Not chased further; noted so the next occurrence is
recognised rather than re-investigated.

---

## 19. The seam gate never ran on two arms — including one that shipped the exact defect it exists to catch

**Status:** CLOSED 2026-08-02 (`1de18a7`, with §18): the gate cadence keys on
fileset change (not the old trigger), and a run that parks with ZERO seam-gate
executions logs a WARNING into the driver record.
**Found:** 2026-08-01, arm14 (qwen3.6-27b) of `tier_20260731-050209`.
**Distinct from §18.** §18 is the gate computing the answer and discarding it.
This is the gate NOT RUNNING AT ALL.

### The defect it would have caught

arm14 scored 54 (tier 1 by score) with conformance 50/53 — and 4 of its 8 rooms,
all four monsters, the boss, both terminal states and half its items are
unreachable, because entering any monster room kills the process:

    File ".../engine.py", line 149, in _cmd_move
        narration += get_combat_narration(self.active_combat)
    File ".../combat.py", line 216, in get_combat_narration
        monster_hp_pct = monster.hp / monster.max_hp ...
    AttributeError: 'Monster' object has no attribute 'max_hp'

`combat.get_combat_narration` reads `monster.hp`, `monster.max_hp`, `player.hp`,
`player.max_hp`, `combat.turn` and calls `combat.is_boss()` — SIX attribute
names that do not exist (the real ones are `monster_health`,
`monster_max_health`, `health`, `max_health`, `turn_count`, and `is_boss` is a
property). The judge repaired only those six names on a scratch copy and the
entire game worked: block/dodge/poison behaviours, armour reduction, the phase-2
shift, the Sunstone weakness doubling damage, and the victory screen.

**This is a REACHABLE cross-module attribute mismatch — the single class the
seam gate's transfer-shape and typecheck analyses exist to detect**, and the
gate's `_missing_attr` parses exactly this shape (`has no attribute/method
'X'`). It is not a dead-symbol case; `_cmd_move` is live and on the happy path.

### The gate never ran

`_phase_exit_seam_gate`'s docstring is explicit, and it is what makes this
provable:

> EVERY outcome logs. The gate originally returned None silently on all three
> pass paths, which made it unobservable in run logs: "no seam-gate lines" could
> not distinguish *ran and passed* from *never ran* [...] Clean and inert log
> INFO; the fail-open bound logs WARNING.

`grep -cE "Seam gate:"` over arm14's 1014-line run log returns **0**. Not clean,
not inert, not fail-open — never invoked. (The lone `Cross-module type check:
7/7 files clean` at line 138 comes from batch structural creation, and predates
`combat.py` being patched at lines 187 and 433.) That earlier design decision to
log every outcome is the only reason this is diagnosable rather than ambiguous —
it paid for itself here.

### Coverage across the sweep is wildly uneven

| arm | work cycles | seam-gate runs |
|---|---|---|
| devstral | 173 | 41 |
| gpt-oss | 117 | 24 |
| qwen3-next | 99 | 22 |
| gpt-oss-swarm | 140 | 19 |
| hy3 | 64 | 10 |
| glm | 36 | 8 |
| laguna-xs | 31 | 8 |
| laguna-s | 40 | 5 |
| qwen3.5 | 37 | 5 |
| mistral-medium | 17 | 2 |
| **gemma-4-31b** | **109** | **0** |
| **qwen3.6-27b** | **19** | **0** |

`gemma-4-31b` is the alarming row: 109 work cycles — a full run's worth of
effort — with no cross-module check ever performed.

### Root cause and the shape of the fix

The gate runs at **serial structural-phase EXIT** only. A run that never exits
the structural phase is never seam-checked, no matter how much work it does or
how many files it writes. And the runs that fail to exit the phase are precisely
the ones shipping half-finished, unintegrated work — so **coverage is
anti-correlated with need**. arm14 wrote 16 files across 128 minutes and 19
cycles and was never checked once.

FIXED (2026-08-01), landed together with §18:

1. **Cadence** — `_seam_gate_cadence` runs from the sweep walk on every
   structural fileset CONTENT CHANGE (sha256 over the readable .py set),
   throttled so an unchanged tree never re-gates; the phase-exit call now
   routes through the same throttle (a clean verdict on identical content is
   not recomputed; an unresolved BLOCK keeps its re-run pressure so the
   attempts bound still works). A run that loops inside the structural phase
   is now gated within one cycle of every real edit.
2. Park-time run: superseded by (1) — every edit is gated when it lands, so a
   parked artifact has already been checked against its final content.
3. **Zero-run WARNING at park** — agent/loop.py logs when a mission parks with
   >=2 structural .py files and zero gate runs, so "never ran" is visible in
   the run log instead of requiring a cross-arm grep.

Tests: tests/test_seam_gate_regression_and_cadence.py (hash throttle gates
once per content change; the <2-file inert verdict stays observable at exit
per the every-outcome-logs rule).

### Timing

After the sweep, with §17 and §18. Changing what blocks — or how often —
mid-flight makes the remaining arms non-comparable.

---

## 20. Every README in the sweep was truncated by OUR extraction, and every model was docked for it

**Status:** CLOSED 2026-08-02 (`a0ec769`): batch prompts mandate 4-backtick
fences for `.md` files, and `_restitch_truncated_md` repairs the legacy shape
on extraction. The v1.2 judging records remain contaminated as documented —
scores stand pre-epoch; no rejudge.
**Found:** 2026-08-01, prompted by the operator's rubric audit.
**Same class as** [[featurizer-bare-lt-marker-corruption]]: the extraction layer
corrupting valid model output, systematically misattributed to models.

### The signature

11 of 12 staged arms ship a README that ends at (or just before) an install
command inside an unterminated code fence:

    arm01  ends 'pip install -e .'    unterminated ```bash
    arm03  ends 'pip install .'       unterminated
    arm04  ends 'pip install -r …'    unterminated
    arm08  ends 'pip install -e.'     unterminated
    arm10  ends 'cd ouroboros-adventure'  unterminated (INDENTED fence)
    arm11  ends 'cd text-adventure-game'  unterminated (INDENTED fence)
    arm12, arm13, arm16  end 'pip install -e .'   unterminated
    arm14, arm15  end 'python main.py'            unterminated

Every model family. Judges in at least five arms docked §3.10 for "truncated
mid-fence, never says how to run the game" — the run instructions were always
in the SECOND fenced block, which never survived.

### Root cause — CommonMark, not the model

Batch structural creation has models emit files as fenced blocks with
`# === FILE: path ===` markers. A triple-backtick fence CANNOT CONTAIN another
triple-backtick fence — per CommonMark, the first interior line matching a bare
close TERMINATES the outer block. So any markdown file whose content includes
its own ``` blocks is amputated at its first interior close, and the remainder
is discarded as non-block text.

Reproduction (byte-identical to the field signature):

    reply = fenced batch of [main.py, README.md-with-two-bash-blocks]
    parse_file_blocks(reply) ->
      FILE 'README.md': 92B | last_line='pip install -e .' | run section GONE

This is not the regex fallback — markdown-it-py is installed and CommonMark
semantics produce the same cut. The models' replies were VALID and complete;
the wrapping convention is what cannot represent them.

### Consequences

1. **§3.10 is contaminated field-wide.** Every documentation score in the
   campaign partially measures this bug. The dimension was already the weakest
   (2-4 across the field, hard-capped often) — some unknown fraction of that is
   ours. Do not draw model conclusions from the docs dimension of this sweep.
2. Possibly related, unconfirmed: the shared broken build-backend string
   (§ cross-arm signal) also lives in the same always-truncated packaging
   region; whether truncation and that string share provenance is NOT
   established.

### FIXED (2026-08-01) — both halves landed

1. **Prompt-side:** `generate_all_instruction.yaml` now teaches a FOUR-backtick
   outer fence for .md files with a worked example, and
   `reconcile_instruction.yaml` + `escalate/work_instruction.yaml` carry the
   one-line rule. (`author_instruction.yaml` has no md surface — untouched.)
2. **Extraction-side:** `_restitch_truncated_md` in `agent/markdown_fence.py` —
   trigger is a .md target with ODD fence parity; repair re-reads the raw reply
   from the file's marker to the next FILE marker (or EOF) and peels the true
   outer close; declines unless the repair EXTENDS the truncated content and
   reaches even parity. AND the fix found a second casualty class while being
   tested: the truncation RE-PAIRS every fence after the md file (a bare close
   swallows the next block's opener), silently DROPPING subsequent files —
   plausibly some of the sweep's "N missing (serial fallback)" batch losses.
   parse_file_blocks now re-parses the reply from each re-stitched file's true
   end and recovers those blocks (dedup-by-path keeps it safe).

Tests: `tests/test_markdown_fence_md_restitch.py` (12) per the spec — roundtrip
complete + even parity under markdown-it AND the regex fallback, the
campaign-signature assertion, the unterminated-outer EOF case, four-backtick
untouched, non-md odd-parity untouched, extend-never-replace. Main suite 1944
green.

RESIDUE: the §3.10 contamination note for the v1.2 sweep stands — scores are
not revised. The three-arm build-backend string remains a separate open signal.

---

## 21. Truncation audit — "scope, don't truncate" violations (2026-08-01)

**Status:** CLOSED 2026-08-02/03 (epoch batch W1, `9b0fed5` + `0a46155`).
Every Tier A site fixed: rewrite got the symbol-menu drill-down
(offer_context_menu → fetch_symbol_body, cap 3 picks) + AST-derived import
deps + signature blocks; the interact tester map renders complete entries via
`render_data_file` (skeleton fallback); command-vocab loads full; the swarm
diagnose-worker symbol-scopes around implicated line numbers; the seam
directive caps per-problem (regressions first). Tier A′ head-cuts adopted
`_cap_diagnostic` (traceback-aware tail-keep) at all five sites. Original
audit preserved below as the map of the class.

Triggered by the laguna Q6_K degeneration study: `prepare_context`
byte-cuts related files at 3,000 chars, which left `UI.prompt` (byte 9,634 of
ui.py) INVISIBLE to a rewrite whose entire deliberation hinged on that
signature — 4 long-cycle orbits, ~150k wasted tokens.

**ADOPTED DESIGN (operator, 2026-08-01):** the Ouroboros standard is SCOPE,
DON'T TRUNCATE. When a model selects (or is handed) a file larger than the
context limit, bring it ONE MENU DEEPER: present the file's symbol table and
let it select FULL symbols from within. Byte-truncation wrecks the workflow;
symbol selection preserves it. The good patterns already in-tree:
`data_trace.extract_data_skeleton` (schema skeleton instead of byte-cut),
repomap (a map is scoped by construction), `analysis_types` stub-fallback,
`format_session_tail` (tail-keep for terminals).

### Tier A — model-facing evidence cut mid-body (the dangerous shape)

| site | what gets cut | measured bite |
|---|---|---|
| `flows/code_core/prepare_context.cue:73` (max_chars 3000) | related files in rewrite/fix context | THE case above. Fix = symbol-menu drill-down. |
| `agent/projections.py:441` (max_chars 4000) | **the play-tester's world map** — `data_file_contents` in interaction_context | REAL artifacts exceed it: arm01 world.yaml 13,727B (tester saw ~29%), Q6_K 7,477B (~54%). The interact-phase tester navigates and grades with a PARTIAL world. Plausibly affects functional-test coverage and goal counters. Fix = data skeleton + drill-down (the data_trace pattern). |
| `agent/projections.py:451` (max_chars 3000) | parser modules read for command-vocabulary hints | verb tables past 3KB never contribute to the vocabulary shown to testers |
| `agent/actions/contract_swarm_actions.py:2238` | diagnose-worker sees `content[:6000]` — the file it is diagnosing, head only | same shape as prepare_context; plus `output[:1200]`, `directive[:1500]` |
| `agent/actions/mission_actions.py:2331` | seam-gate directive evidence `seams[:800]` TOTAL across all problems | multi-problem gates truncate the later problems out of the fix directive |

### Tier A′ — HEAD-cut on stderr/tracebacks (wrong END kept)

`batch_structural_actions.py:768,772,834,847` (`[:500]`), `:951`
(`terminal_output[:1000]`): Python tracebacks put the exception LAST, so a
head-keep can retain the frame list and drop the error line. The tree already
has the right convention in `format_session_tail` (tail-keep) — these sites
contradict it. Fix = tail-keep for anything that can contain a traceback.

### Tier B — correct scoping, keep as the house patterns

data_trace skeletons · repomap budgets (design_and_plan/replan/ingest 4000) ·
analysis_types stubs · session_tail tail-keep · ops terminal_output tail
formatters · all logger/observation `[:60]`-class display cuts.

### Notes-system inventory (the broader look, same session)

Written categories: failure_analysis (14 sites), codebase_observation (3),
lint_warning (2), general (2), architecture_blueprint (2). Read filters cover
failure_analysis / architecture_blueprint / codebase_observation /
approach_rejected.

RESOLVED 2026-08-02 (epoch batch W6): `lint_warning` WIRED — both writers now
tag the target file, so the existing per-file filter surfaces them in the
last-5 window (the channel was write-only). `task_learning` and
`dependency_identified` PRUNED from the enum with a before-validator mapping
retired/unknown categories to "general" so archived mission.json files still
load. CORRECTION to the original audit: `requirement_discovered` is NOT
writer-less — `mission create --task` writes it (ouroboros.py:188); the
channel stays.

## 22. Testing paradigms for functional goals (operator, 2026-08-07)

The acceptance-check machinery was conceived as a REPLAY GUARD — after a
goal's first genuine pass, pin that session's durable end-state so a later
edit that breaks it reopens the goal. On the hy3 run it quietly deviated
into a quasi testing standard: derived checks became the de-facto
definition of the goal (session-fingerprint checks like
`current_room_id=='room4' and inventory==['sword']` vetoed every
legitimate future pass), and each veto bounced through a full
diagnose_issue that investigated nothing.

Patched tactically (2026-08-07): derive rule 8 (invariants, never
fingerprints), and vetoed rounds now dispatch a direct retest instead of a
diagnosis (`DirectiveReport.acceptance_vetoed`). Both keep the replay
guard a replay guard.

THE OPEN QUESTION is the strategic one: what testing paradigm should
functional goals actually carry? Constraints that make this tricky:

- Models typically write TESTS worse than they write code — a
  model-authored test suite becomes its own defect surface (the rigged
  checks catalog in derive rules 3-5 exists because every one of those
  patterns was observed).
- Must stay LANGUAGE-AGNOSTIC: the framework cannot assume pytest or any
  per-language harness; today's floor is `/bin/sh -c` + exit codes.
- The behavioural evaluator (PTY session + LLM judge) is the primary
  verifier; anything added must complement it, not compete (the double-veto
  incident: two signals judging the same question drove a churn loop).
- Deterministic replay of an INTERACTIVE program is inherently fragile —
  world state moves, routes change, output wording shifts. The stable
  substrate is invariants over durable artifacts, which is thin coverage.

Directions worth evaluating (none committed):
- Goal-scoped invariant contracts derived at DESIGN time (when the canon
  is authored) instead of post-pass — checks born from intent, not from a
  session's incidentals.
- Scripted-replay checks that drive the program's stdin with the passing
  session's command sequence and assert on coarse outcomes (exit code,
  final-state keys) — replay as data, not as re-derived assertions.
- Property-style checks over data files (schema/shape validation via the
  data_shapes exemplar machinery, which already exists and is checkable).
- Accepting the thin floor: evaluator-primary with structural-only checks,
  and investing instead in evaluator reliability (the picky-personality
  fix class).

**ANSWERED IN PART (2026-08-09) — the TDD repair loop shipped.** The
direction taken is none of the four above: author the test at the point of
REPAIR, in the diagnosis session, because that is the only moment a
NEGATIVE CONTROL exists (the code is still broken, so a test can be watched
failing for the right reason). `flows/code_core/diagnose_issue.cue` gained
`author_test_gate` → `author_test` after `systemic_scan`, with exactly one
exit to `end_session` — the arm can never delay or block the fix.
`agent/actions/authored_test_actions.py` keeps a candidate only if four
MECHANICAL controls pass: classified red (rc 1 + named failing nodes +
clean collection — an import error is red forever and would immortalize the
goal), a cold-workspace flush before the probe, a double run whose second
is deliberately warm (order-dependent tests drop out), and leftover/speed
gates. On success the authored check is stored FIRST and every derived
replay check is demoted to `required: False` — which is the direct
mechanical cure for the reopen class, since `action_regression_sweep`
filters on `required` in both directions. `authored_tests: "auto"|"on"|"off"`
in MissionConfig is the kill switch.

Constraints honoured / broken, honestly: language-agnosticism is BROKEN in
v1 — red is classifiable only through pytest, so the arm authors Python or
nothing. The evaluator stays primary (a green authored test cannot certify,
only veto — `parse_evaluation` still requires `goal_met==true`). The
model-writes-bad-tests risk is handled by the controls plus a quarantine:
an authored test is never disarmed, but at 3 behavioural contradictions it
is demoted to advisory and raises a `WarningRecord` — bounding that mistake
at 3 rounds against the 51 the derived check cost.

STILL OPEN: deterministic-mode goals are gated out (the acceptance rung
sits only on interact's exploratory arm); certification by a green test;
whether `derive_goal_acceptance` should be retired once authored coverage
is broad; and non-Python artifacts. Live watchlist for the next long run —
authored/eligible rate, the drop histogram (a `broken`-dominated histogram
is the kill criterion), max retest_count against the 5-and-51 baseline, and
finally: read a finished artifact's `tests/` and ask whether a human would
keep them.

## 23. The exemplar diff in quality_gate — evicted; the seam story needs a redesign (operator, 2026-08-08)

**What existed:** `data_shape_check` ran `validate_data_shapes` inside
quality_gate (since `dec2bde`, 2026-06-10): a deterministic path-by-path
diff of each data file against `DataShapeContract.example` — a minimal
literal instance authored ONCE by the design inference. Its structured
issues merged directly into fix tasks with exact signatures (bypassing the
prose layer, which had once paraphrased them into a 52-round noise loop).

**What it attempted:** kill the dict-vs-list loader/data mismatch class at
the source — real bugs in the era it shipped.

**How it went wrong (hy3, 2026-08-07/08):** the exemplar is a frozen
day-one sketch and the diff was symmetric, so two days of legitimate data
evolution (defense_bonus, heals_for, is_weakness, is_light, is_moonstone,
monsters' recoils_on_light/hidden, boss phase keys) produced 15 of the 27
gate goals as pure noise across two harvest rounds. Compounding defects:

- The one-element-per-list exemplar convention cannot express
  heterogeneous typed lists — every item diffed against the WEAPON
  exemplar, so "declared key absent" findings were FALSE for salves and
  shields, even though the structure PROSE said "plus type-specific
  fields".
- The exemplar is architecture METADATA no fix flow can write (the
  transient_files category error again), and finding text reads as an
  indictment of the FILE — so fixes appeased the checker by mutating
  world.json: `attack_bonus: 0` junk on every non-weapon item, a spurious
  `is_weakness` on the lantern (which then spawned its own coverage
  finding — the checker generating work for the checker).
- Zero of the 27 gate goals added product richness (26 verify-only; the
  one with fixes built checker-serving inspection plumbing whose engine
  rewrite reopened ten goals).

**Ruling:** evicted from the gate (not ported to structural — shape
conformance is a SEAM concern and the seam machinery is itself due a
holistic redesign; see also §5/§18/§19's seam-gate defects). The
`validate_data_shapes` action and `_shape_diff` remain in the codebase,
dormant. When the seam story is readdressed, the requirements this history
teaches: exemplars must refresh from reality (observation-is-declaration),
extra keys are advisory (richness ≠ defect), heterogeneous lists need
per-variant semantics, and any contract a checker enforces must be
WRITABLE by some repair path.

## 24. Claims-vs-behaviour seams are invisible to every current verifier (2026-08-09)

**The evidence.** An informal blind flight (hy3[g] vs the frozen Frontier
anchor — run NOT recorded as a judgement per operator ruling; the run was a
framework testbed with 30 live bounces) measured a 46/47 vs 47/47 checklist
gap alongside a 9-of-10-axes play gap. The delta between those two numbers
is a direct measurement of what our verification does not see. The decisive
defects, none of which any phase flagged:

- **The amulet seam.** `world.json` declares the boss weakness as an item
  whose `type` no equipment slot accepts; both NPCs tell the player to get
  it; the real gate is a different item. Functional testing exercised
  `equip` and saw a clean refusal — a PASS. The seam is between what the
  game SAYS and what the code ACCEPTS, and every probe we run tests the
  code alone. The only probe that catches it: *follow the game's own advice
  to win*. Nobody ever plays the game the way its NPCs describe.
- **`flee` = victory.** A reward-shaped bug: the verifier watches flee
  produce a victory screen and marks flee working. Needs a should-this-
  have-succeeded judgement, which no deterministic check carries and the
  evaluator is never prompted to make.
- **The save round-trip** — the one decisive defect the gate DID file,
  correctly and repeatedly, while it was structurally untestable (relaunch
  unreachable until the close-notice arc landed in the run's final hours).

**The lever, in order:** (1) the capability-checklist brief (§22's deferred
companion) should include the artifact's own claims — NPC advice, help
text, README assertions — as items to EXERCISE AS STATED, not merely as
features to touch; (2) the relaunch arc (landed, validated) makes multi-run
items testable at last; (3) `no_repro_policy: "strict"` should follow (1).

Also from the same flight, cheap and mechanical: the artifact shipped a
one-shot self-patch script, 413 lines of abandoned parallel implementation
nothing imports, and invented `ruff.toml`/`pyproject.toml` keys. A
dead-file/dead-config sweep at quality_gate (files no import reaches,
config keys the tool would reject) is deterministic and needs no LLM.

## 25. Scraper corpus repairs — operator decisions owed (2026-10-16)

The approved items are done:
- (a) the OCR-loop stage: 22276c8 and the fixes after it, with the backlog run recorded in `dev/ocr_backup_bench/README.md`;
- (b) the two-review rule: cea107e and ba81ed4. The compressed denials it re-armed are re-reviewed by curate.
- (c) the two re-cut theses: 9510561.

What is left:
- **107 repaired packed papers** (`ocr_loops.repack_owed`). Their packs were built from the damaged text. Repack the affected windows? No lane does it yet.
- **116 translated packed papers**, quarantined. Their translations were made from the damaged source. Repair the source, then re-bank and re-translate the changed chunks? The repair tool refuses these by design.
- **115 other quarantines** for the operator's look. The judge's notes are in each record's `ocr_loops.repairs`. `tools/ocr_loop_fallback.py requeue --reason TEXT` puts documents back on hold after a fix.
- **49 other denials still held.** They resume automatically after the judge cap's UTC reset; check `~/tmp/ocr_loop_resume_*.log`.
- **Two chapter cuts with real recut deltas:**
  - `doi_10.1201_9781003386872` gains 2.6k chars and is packed, so it needs a repack.
  - `doi_10.12681_eadd_49863` gains 27k chars and was translated from the damaged text, so it needs a recut, a re-bank and a repack.

**Also open (not approved, for the full compression review).** These stop muse citing compression as damage:
- The sentence splitter should not break after "et al.", "Fig.", "e.g.".
- Never elide equation blocks, caption divs or hyphen-ended lines.
- The pipe-table conversion should keep colspan/rowspan alignment.

## 26. rock_olmo: open work (updated 2026-10-23)

The §23b learning-rate arms are done (results in `dev/rock_olmo/PROCEDURE.md` §23b). Open now:

- **§23g, abundance through Saha–Boltzmann (in progress).** Decisions are ruled in PROCEDURE §23g. Owed, in order:
  1. ~~The Saha–Boltzmann forward model~~ DONE (86f69972): `libs_saha.py`, 14 / 14 against NIST's Saha-LTE calculator.
  2. ~~The tiered composition resolver~~ DONE: `composition_resolver.py` → `composition_table.json`; 149 of 198 variable-site minerals resolve.
  3. ~~The abundance rows and the probe~~ DONE (d9879ab4, 5049b3ae); arm B tooling 857de77a.
  4. The pre-registration, then arm B (held rate plus one 1-sqrt anneal) from `p23-c7-xml1-r17-s1`. Arm A (p23f's schedule) runs only if B is suspect.
     - **DONE 2026-10-24 22:05** (PROCEDURE §23g result): composition learned coarsely (trained 2.75 at%, novel sets 5.47); Saha step 1 1.000 / 0.803; T-60 above p23f on every pair; val-replay +0.07. The A rule was not triggered. Owed: the same-element-set line-swap test (does the composition come from the lines?).
     - **§23h (varied compositions + masked elements) DONE 2026-10-25:** null. The counterfactual slope is 0.02 / 0.06: intensities are read as a species fingerprint, not a measure. Next levers, recorded in PROCEDURE §23h: species-independent compositions, fixed T / n_e and less noise, more rows, summarised intensities.
     - ~~Cleanup after the evaluations~~ DONE 2026-10-25: smoke dirs and p23g / p23h checkpoints deleted (~410 GB); finals and moments kept.
- **Follow-up (operator, 2026-10-23): compositions drawn from GEOROC's natural distributions.**
  - Draw each abundance row's composition across a solid solution's natural range, as T is drawn, instead of one point per species.
  - Source: `~/corpora/mineral-refs/georoc/Minerals/` (217k clinopyroxene, 272k olivine, 305k feldspar, 78k amphibole analyses, … in oxide wt%).
  - ~95 % are labeled only by group, so this first needs species assignment by classification rules (e.g. the pyroxene quadrilateral).
- **The plain formula table drops oxidation states and vacancy boxes** (`(Fe²⁺,Fe³⁺)` → `(Fe,Fe)`, `(Na,□)` → `(Na,)`). Check whether any record shows these forms.
- **Owed before the final stage-0 / stage-1 run:** PROCEDURE §24 Conclusion, "Owed before the final run".
- **Throughput (PROCEDURE §26b review, 2026-10-26).** The padding-mask fix is in (`packed_dataset.attention_mask_for`: 17.1 → 23.4 M tok/h at the step, exact). Eval cadence ruled 2026-10-26: the trainer's default 100 is the convention, p26b runs at 200 (evals were 32 % of p26's wall clock). Owed for the §24 final chain, smoke then decide FSDP MixedPrecision (bf16 params, fp32 reduce, +15 %, OLMo's own regime, needs `sync_each_batch`) and Liger-Kernel for OLMo 2 (the elementwise share and the fp32 logits' 5 GiB).
- **§26b DONE 2026-10-27 03:15** (PROCEDURE §26b result; `p26b-c7-xml2-r39-s2a`, r39): every lever moved its target and only LIBS alone reached its bar (set A 0.00 → 0.70, above the element-set matcher); the chain still writes one phase; the sorted lookup 0.62 → 0.72 (bar 0.85) on the rel-ranked key; naming from its own sort 0.48 → 0.59; real Raman alone flat; real Raman + LIBS 0.86; T-60 59 / 54 / 60; replay 2.430 (p26 2.427). The pre-registered branch: raise `lookup_varied` to §22j's 64 before any structural change (proposal: L1 at the planned share with it). Moving p26b to the demo is the operator's call.
- **Demo moved to p26b 2026-10-27** (operator; PROCEDURE §26b "Demo"): base / p23 s1 / `p26b-c7-xml2-r39-s2a`; the probe files are the respelled copies, the judge reads the probe file's formula (`demo_scoring.probe_gold`), the story has four stages, Q8_0 GGUF + the CUDA server rebuilt. **Fixed the same day (PROCEDURE §26b "Demo fixes"):** the probe files are built from p23f's record file (`--records`), the LIBS block is the measured form (cue set 1,643 with lines), name → formula gets 64 tokens (T-60 57 / 60), the Polymorphs and Formula → name cards show the model's odds among the twins. **Then (PROCEDURE §26b "Demo: the sample tabs"):** the "Samples (stage 3)" tabs (33 samples: singles, impurities, LIBS-only, mixtures, paper samples; the chain and the forced groups, p26b 7 / 9 / 17 and 10 / 34 / 7), and name → bands without the laser (the resolution header in its place; no loss). The demo now shows §26's targets as they stand. **Live demo in the browser (PROCEDURE §26b "Live demo runs in the browser"):** the candle backend as wasm inside the page (`wasm/build.sh`), the model fetched from `models/` or chosen as a file, eight canned examples run live only; all eight match bf16 in headless Chromium, 2–30 s each single-threaded. Possible next: wasm threads for the prefill; a Q6_K file for small devices. **Then (PROCEDURE §26b "the spectrum → name pairs in the sample syntax"):** bands → name is the xml2 lookup (six bands with intensities; T-60 57 / 60 against 59 in the record form), bands + lines → name and the cue set are the xml2 chain (59 / 60 with the LIBS block, 42 / 60 from the Raman block alone: the chain's name step is H2's gap, its sort is right); name → bands keeps the record form (0 / 60 in the sample syntax, no such row exists); the sample tabs' phase lines carry rel as p26b trained (the second forced group of a mixture is now exact on 9 of 14; sort tab 21 / 26 / 4 from 10 / 34 / 7). The wasm engine uses no WebAssembly 3.0 feature (wasm32 + SIMD128, 4 GiB ceiling, enough for this model; memory64 needs a nightly target and buys nothing here; threads would need COOP / COEP).
- **§26c DONE 2026-10-27 22:58** (PROCEDURE §26c result; `p26c-c7-xml3-r40-s2a`): xml3's mechanics took (a second phase written 9× as often as p26b, one-band minors exact 0.55 from 0.02, the first group copies every band a third less often) but identification collapsed from stage 1 (lookup 0.30, chain single 0.17, real 0.06; LIBS alone held 0.65; replay 2.304, at the guard). A probe_sort tokenization bug in the xml3 forced / select prompts was found and fixed (prompts now end on training token boundaries). **§26d built and pre-registered; the watcher launches it at its next check unless the operator replies** (PROCEDURE §26d; `p26d-c7-xml3-r41`, `~/tmp/stage2_p26d_pipeline.sh`, log `~/tmp/stage2_p26d.log`, watch notes `~/tmp/p26c_watch.md`): the same run with the clean key — lookups 32 exact + 96 light + 16 varied a species, recall on the exact draws; ≈ 7 h. Smoke dirs `p26c-*-smoke` / `p26d-*-smoke` are the operator's to delete. No formula pair is trained (option a).
- **Probe sets run at the broader size from now on** (the noise run, PROCEDURE §27b): one draw of the 100-sample sets is ±5 points; batching flips up to 5 %; `probe_steps --seed N --scale 2` over several seeds, report via `steps_noise.py`.
- **§28 DONE 2026-10-31 16:53 (PROCEDURE §28 result; `bench/xml5/report.md`): `p28-c7-xml5-r45-s2` (5,174 steps held) and three anneal arms `-s2a` (2,599) / `-s2a-e038` (999) / `-s2a-e004` (100), probed at the floor, seeds 1–3 × scale 2, p27b beside.** G4 passed (the fact row: 60/60 name → formula, 55/60 name from formula + elements; p27b 1 and 22); G1, G2, G3, G5 failed; G7 missed by 2–3 points. The count learned the band total (two phases counted 2 at 98 % with 16 + bands, 2 % with 9–12; singles 100 % because they never reach 16) — the 0.42-bit watch item is the result. Identification from few bands fell against p27b (singles exact·k6 97 → 79, real k8 51 → 45, the clean k6 key 100 → 81, the minor given its gold group 97 → 71) while the recall (name → bands) held: the lookups' key length moved to the instrument's whole list. LIBS alone is at the shared-set ceiling (exact 0.38 against a 0.33 mean 1/multiplicity; class credit 1.00 for every model). The anneal's length buys identification (singles 69 → 77 → 79, real k8 35 → 42 → 45 over 100 / 999 / 2,599 steps) and costs wikitext/LAMBADA; counts and the fact row are equal across arms. **Rulings owed:** (1) the count — decorrelate band total from phase count (k-mixing both ways) or drop it for a per-phase key; (2) lookups drawn at k 4–12 alongside the floor lists (the single-variable test of the key length); (3) the next chain's anneal length (one epoch vs the 999 arm); (4) retire the shared-set exact bar for LIBS alone (class credit is the ceiling's measure). The candle demo stays on p26b; the sorting demo (`steps_demo/steps-demo.html`, local only) features p28-s2a since 10-31 18:35 with p27b and p26f beside (operator: "run the full epoch anneal through the sorting demo"): on the demo's 48 samples 18 / 23 / 19 first named, p28's count 1 on every 8-band mixture, singles from 6 bands 75 % against 98 % on the readout's sets, long-key cases level; new observation, the read of a 50 / 50 LIBS union 0.78 against 0.97. **Rulings taken 10-31 evening (PROCEDURE §28 "Rulings taken"):** (1) neither count fix — the next run trains more mixture repetition with more pairs (the supply is not saturated: 52 % of the 7,911 Handbook pairs used, the median pair in one sample an epoch, no real multi-phase sample in training); (2) the operator's reading — the model no longer commits from a short list, "split attention" — inspected and borne out (p28 k6 47 / 60 at P 0.67, k12 60 / 60 at 0.998; late-layer heads on ~2 bands of 6 against p27b's 4); the k 4–12 lookups test is still the operator's to call; (3) anneal standard 1,000 steps, finals one epoch; (4) the LIBS-alone exact bar RETIRED (10-31: "clean to remove"): class credit is the measure; `steps_report` and the steps demo's tile switched. **The mixture-repetition run is §28b (below).** **Liger smoke DONE 10-31 21:31** (PROCEDURE §28 "The Liger smoke, result"; `bench/liger_smoke/`): `--liger --micro-batch 4` = 3.31 s/step against 5.08 (−35 %), peak 14.96 GiB against 20.94, step-0 evals equal to 3 decimals, 100-step curves within the run-to-run floor except a +0.006–0.009 offset on the fim set in every Liger arm; checkpointing off OOMs. **Recommended as §28b's one infrastructure change — the operator's ruling owed.** The arm dirs `~/models/rock-olmo/_smoke-liger-{a,a2,b,c,d,e,e2}` are the operator's to delete. Deleting p28's budget-arm checkpoints and the smoke dirs is the operator's call (591 GB free).
- **The next format: rulings owed** (PROCEDURE §27b, 2026-10-30, the probes' unanswerable cases): (1) the 4-own-band floor per phase (operator) needs more bands per mixture, since probes cap a mixture at 8 and the corpus at 4–12; is a 90 / 10 minor's 4th band realistic? (2) a per-species floor for samples without per-band owners (proposed: ≥ 4 bands within 6 cm-1 of the species' 12 strongest reference bands; 141 of 269 paper samples then have no target); (3) real spectra: restore their share (3.7–4.4 % of xml4 sample rows against 10–11 % in xml2); the probe spectra stay in stage-1 prose by design (holdout denied; they are the stage-1 → stage-2 transfer test); (4) the element ↔ species row (operator's design: `<sample><elements>▢</elements><species>X</species></sample>`) and what a LIBS-only answer is when 48 % of species share their element set; (5) formula back in (already owed). Each starts in the grammar; the floor can be written into it (a group of ≥ 4 bands).
- **The training XML is tracked in RELAX NG (2026-10-30; `dev/rock_olmo/schema/`, `schema_check.py`, `tests/test_schema.py`; PROCEDURE §27b).** Next run (operator: p27b is "especially experimental"; formula goes back into the format and training formally): the format change starts in `xml4.rng` or a new version, and the emitter passes `tests/test_schema.py` before a corpus is built. **Owed data fixes** found by the audit: Kazanskyite's record `laser_nm="532 nm"` (968 rows); the granular arm's `g:name>formula` rows do not escape a formula's `<` (240 rows not well-formed). **Owed:** the demo's prompts checked against the grammar of the model each one asks. **The step demo** (`dev/rock_olmo/steps_demo/`, PROCEDURE §27b): xml4's sort, one call at a time, p27b beside p26f; for the next presentation; rebuild with `precompute.py` + `build_page.py` after a new xml4 model.
- **§27b DONE 2026-10-30 14:55: the final chain's endpoint is `p27b-c7-xml4-r44-s2a`** (PROCEDURE §27b result). Against p26f: LIBS alone 0.67 (0.00), Raman + LIBS 0.80 (0.51), full MMLU 38.15 (34.66, z +6.7), fill and recall better; the single count 0.61 (0.84) worse (exact set −15 ± 1.6 over four seeds); real k8 0.45 (0.57) was the readout's draw (the noise run: +0.8 ± 0.9 paired); mixtures still do not decompose; impurities left out 0.14. F2 passes; F1, F3, F4, F5, F6 and F7 fail. Stage 2 costs the general model in both lineages alike (wikitext 13.9 → 19.3, LAMBADA 55.5 → 44.3; p26f the same); copy_suffix falls at every stage after stage 0, stage 2 most. **Owed to the operator:** (1) the count: no phase signal in the format (F1, a key per phase?); (2) the stage-2 forgetting: replay 12 % / 10 % does not hold LAMBADA / wikitext; (3) F7's pre-registered follow-up, a shorter anneal from the budget end; (4) whether the demo moves from p26b to p27b-s2a (LIBS works now; real k8 is lower). Nothing is running. The paused r43 branch (≈ 220 GB) and the p26-series run dirs are the remaining cleanup candidates (the operator's call).
- **§27 the final chain, LAUNCHED 2026-10-29** (PROCEDURE §27; operator: "rerun starting from stage 0 using the notes from p24 and p25 … kept hot until the end … start the mission"): `p27-c7-xml4-r43-s0/s1/s2/s2a`, p24c's hot checkpoint-1500 ridden out under the §24 trigger (now code: `stage0_checkin.py`, `stage0_trigger.py`, the 976-item copy_suffix set `v6/stage0/docs/fim_recovery_items_1k.json`), §23's stage-1 pile at 2.13757e-5 held with the optimizer carried, stage 2 on the stepwise format with the §27 fixes (one band count + impurity padding, the element read step, Handbook mixtures, replay 12 %), the one 1-sqrt anneal; stage 1 at ONE epoch (operator 10-29: the second epoch did not improve much on the larger corpus); ≈ 33 h; pipeline `~/tmp/final_chain_p27.sh`, log `~/tmp/final_chain_p27.log`, check-ins `bench/p27_checkins/`. Smoke dirs `p27-*-smoke` and `_smoke27-*` are the operator's to delete.
- **§26d DONE 2026-10-28 07:05** (PROCEDURE §26d result; `p26d-c7-xml3-r41-s2a`): the clean key taught the names (xml3 lookup 0.98, recall 0.90, real k8 0.25) but the chain uses them only partly (a clean single named 0.58; the name-given group copies, precision 0.69; the sort unchanged). **§26e shelved** by the operator (2026-10-28: "stuck on trivial format and process differences"; never launched, v7/stage2wb/wl unused). **§26f DONE 2026-10-28 23:56** (PROCEDURE §26f result: identification the best yet — singles 1.00, real k8 0.57 above the matcher's 0.44, mixture first phase 0.92 / 0.72 / 0.44 — but the count learned the band count (mixtures 0.44), LIBS alone 0.00 without the element step, the fill still copies (impurities left out 0.19), replay 2.353 past the guard; proposals for the operator in the result; nothing running) (PROCEDURE §26f; `p26f-c7-xml4-r42`, `~/tmp/stage2_p26f_pipeline.sh`, log `~/tmp/stage2_p26f.log`, ≈ 245 M tokens, ≈ 14 h; readouts `bench/xml4/report_steps_p26f.md`): the operator's stepwise design, xml4 — count (`<sample num="">`), fill one phase at a time from `<raman raw="true">`, code subtracts, the remainder drops out, one lookup per group; mixtures from the Handbook's associations in the budget arm, uniform in the anneal (addendum), 16 / 10 mixtures a species; ≈ 199 M trained tokens, ≈ 11 h; code owed: the association graph, corpus_xml4, probe_steps (the driver), tests, the pipeline. **Owed to the operator:** the structural question written up at the end of §26e (a strongest-first key line before each name, or the group dropped from the phase line). Smoke dirs `p26c/d/e-*-smoke` and `v7/_superseded/stage2w*_first` are the operator's to delete.
- **The 76 ROD cross-name duplicate spectra:** a ruling is owed before the next pile (§23f follow-up).
- **§29 REGISTERED, awaiting rulings (PROCEDURE §29 draft, 2026-10-31; operator: "register as a test against stage 0")**: stage 0 from raw `olmo-s2i3-17000` + moments on the UNSEEN TAIL of OLMo's own ingredient-3 order (positions ≥ 8,704,000 of the seed-42 permutation; 14.37 B tokens = 28.7 % of the run, plus 1.47 B never reached) in place of the pes2o / wiki / dclm pool documents; the order is rebuilt from the unsharded checkpoint's config and the public `olmo-data.org` files (identifying user agent). G0 PASSED (paired, both halves). **TABLED by the operator 10-31 until the p28 lineage is satisfied**; leanings on file: both arms (D1), whole documents (D2), stage-2 replay to 30 % as its own later run (D3), through the packer (D4). ≈ 8 h when it resumes. Do not start without "go".
- **§28b DONE 2026-11-01 07:38 (PROCEDURE §28b result; `bench/xml5/report_28b.md`; the watch `~/tmp/p28b_watch.md`): `p28b-c7-xml5-r46-s2` (6,083 steps held, 199.3 M tokens, **26.0 M tok/h end to end at 14.96 GiB on the Liger standard**, p28 18.15 at 20.94) and `-s2a` (the standard 1,000-step anneal), 10.2 h wall.** H1 fail (every phase named 7 / 6 % at 75/25 / 50/50, the first fill 3 % — p28-s2a1k 6 / 5 / 4: 1.6× the mixture tokens and 3,937 common-pair draws at four shares × three band counts did not move the sort), H2 fail (both-common pairs 7 vs 6 on the other classes; +3.0 ± 4.5 over p28-s2a1k on that class — the direction, at the noise floor), H3 pass on identification (singles 82, real k8 46, clean key 84, the minor given its group 74 against p28-s2a1k's 77 / 42 / 79 / 67: +4 to +7, the mixtures did not crowd it) with the fact row's name fill 50 against the bar 55 (formula 59, elements 60), H4 fail (two phases at 9–12 bands 2 %; the count's threshold moved into 13–15 bands, 32 vs 22 %), H5 pass. General: GENERAL 58.34, wikitext 20.68, LAMBADA 44.4, copy exact 0.182 — all at p28-s2a1k's ± 1 — **except full MMLU 33.98 vs 38.26 (budget endpoint 31.01 vs 37.24): ≈ 2.4 of the 4.3 points is an answer-letter prior (p28b picks "B" on 59 % of items; prior-corrected 36.4 vs 38.3); the Liger smoke's 100-step arms clear the kernels at that horizon (plain a / a2 34.74 / 34.55, Liger e 34.80, identical letter piles), so the remaining ≈ 2 corrected points are the corpus or a slow drift the short read cannot see.** Decision rule as written (H1 + H4 fail): raise the mixtures' share from 40 % and run the k 4–12 lookups test alongside — the operator's to take against §27's per-phase key, since the count read the exposure and the fill did not. Owed: that ruling; whether the MMLU gap gets its own single-variable run (p28's corpus on Liger, ≈ 7.6 h); the Q8 step (below); disk — CLEARED 2026-11-01 on the operator's ruling (1,444 GB: the eleven smoke dirs whole, the rotating checkpoint pairs under 19 finished runs with final + fp32 + moments intact, and the abandoned p27 r43 branch — p27-s0's intermediate checkpoints and all of p27-s1; `/mnt/rockolmo` 207 GB → 1.6 TB free; the banked p24c-1500 and p23's keep-checkpoint untouched). The steps demo stays on p28-s2a (local). Registry r46 results set; next is r47.
- **The headroom smoke DONE 2026-11-01 09:53 (PROCEDURE §28b "The headroom smoke"; `bench/headroom_smoke/readout.md`; operator: "make sure that our sequence length and batch sizes are optimal with the extra space available on the cards").** Sequence length (4,096 positions and blocks) and the micro-batch (4 = no accumulation on the 8-block step) are settled, not knobs. The eval round is compute (≈ 0.1 s a block): `train_full --eval-batch N` (new, `block_losses`, eval math exact) buys 9 % at 2 / 12 % at 4 of the round, 2–3 % of wall. A doubled global batch: +3 % tok/h at +4 GiB, learns less in-domain at the same tokens (§24 in miniature). **Adopted 2026-11-01 11:20 (operator: "That was worth optimizing the --eval-batch flag, make the standard 2"): `train_full --eval-batch` defaults to 2. `_smoke-headroom-{f2,f4,g}` deleted the same minute (operator: "Go ahead with the clean up"; /mnt/rockolmo 1.6 TB free).** The steps demo rebuilt with p28b-s2a featured the same morning (local).
- **The ladder DONE 2026-11-01 11:36 (PROCEDURE §28b "The ladder"; `bench/xml4/report_ladder.md`; operator: "I noticed in the demo that the model almost never chooses 2. Can you run a set where the correct count is given to the model? I want to try to separate the performance of the steps").** `probe_steps --ladder`: the driver with nothing / the count / the count and the fills given, the four demo models on the demo's own ≤ 8-band mixture, sortmix and paper sets. On the demo's 4 + 4 mixtures "every phase named" (p28b · p27b): 0.6 · 1.3 → the count given 7.6 · 2.5 → the fills given 43.7 · 92.4 %. **The count is worth ≤ 8 points; the fill is the wall in both lineages; the xml5 lineage also lost the 4-band lookup (first phase from its own 4-band group 77 against 94 %).** Feeds the ruling owed since §28b: the fill needs its own treatment (format or §30 RL), the k 4–12 lookups test is the few-band lookup; the mixtures' share alone did not move the fill. The demo could show the count-given and fills-given chains beside the model's (not built; the operator's call).
- **The composition probe DONE 2026-11-01 12:23 (PROCEDURE §28b "The composition probe"; `bench/xml5/report_composition.md`; operator: "how well it fills the elements tag in the phase wrapper given the species").** Every record (trained 1,666 / val 19 / untouched 100), the xml5 fact row asked five ways, p28b-s2a / p28-s2a / p27b. Given the species AND the formula: elements 0.998 (0.95 on species in no record corpus — a read of the formula; p27b 0.20). Given the species alone in that position (untrained shape): elements 0.04 (unrelated sets), but the FORMULA 0.88 (0.70–0.84 on val / untouched; p27b 0.00), and the elements through the model's own formula 0.90 (0.999 when its formula is right). **The binding is species → formula → elements; no direct species → elements leg.** The read step (LIBS lines → elements) is on file: 1.00 singles, 0.78 on a 50/50 union (p27b 0.97). Owed if wanted: a name-consistency check in the driver via the formula, or a fourth fact-row variant (formula absent) in the next format — the operator's call.
- **§28e THE FLOOR CORRECTED 2026-11-04 (PROCEDURE §28e "The floor corrected"; operator: "the Floor = 4 should only apply to the primary member ... relaxed for the minor member(s)"; "If the other member disappears it is no longer a trainable set and should simply be skipped"; the minor's floor ruled 2 own bands).** `apply_floor(minor_floor, skip)`: the primary 4, every other member 2, a draw under it skipped and redrawn (§28 had demoted the minor and kept a one-phase hard negative: 13,149 of acb's 15,408 slot-2 stops); legacy builds byte-identical. Profiles `budget28e` / `anneal28e` (xml7 unchanged): LEVERS_28E + `stop_single_share` 0.57 (a 300-species sizing said 0.47; the full build came in at 2.44 : 1, set aside in `v7/_superseded/`) → **`v7/stage2adb` / `stage2adl` BUILT 14:34**, every row valid, packaged: 533,546 rows / 101.5 M tokens / 5,253 steps an epoch, slot 2 names : stops 2.00 : 1 (anneal 265,698 / 52.4 M / 2,476 steps, 1.93 : 1); two-phase ×1.5, three-phase ×14, +7.8 % tokens. `~/tmp/p28e_chain.sh` written (r49), launches on the go only. Probe sets `--floor --minor-floor 2` (+17 % two-phase, minors with 2–3 own bands). BASELINES DONE 15:34 (`bench/xml7/*_mf2_*`, `baselines_mf2.json`): two-phase every phase named, model alone / checks — p28d 0.3 / 23.3, p28c 3.3 / 20.8, p28b 21.6 / 25.8; the new 2–3-band minors are a wall for all (≤ 1.6 / ≤ 4.4); p28d's slot 2 given the gold first stops 66.2 ± 1.9 %. **r49 PRE-REGISTERED (PROCEDURE §28e DRAFT): H1 the stop prior (slot-2 stop ≤ 40, second named ≥ 15), H2 model-alone every phase ≥ 10 / count ≥ 25, H3 with the checks ≥ 26 pooled / ≥ 31 on 4+ minors, H4 few-band minors ≥ 5, H5 identification held, H6 discrimination (predicted not to move). LAUNCHED 2026-11-04 16:04 (operator: "Go ahead and launch."; pid 2411853; `~/tmp/p28e_chain.sh`, log `~/tmp/p28e_chain.log`, watch `~/tmp/p28e_watch.md`; TRAINING DONE 11-05 00:25 (8.4 h, no fault): p28e-s2a GENERAL 58.79 / full MMLU 36.01 (37.56 corrected, a D prior 49 %) / wikitext 19.64 / LAMBADA 44.7 / copy 0.167 / 5.112 — at p28d-s2a except MMLU −1.3 and copy; the budget endpoint 58.42 / 35.44 / 18.5. **RESULT 11-05 01:33 (PROCEDURE §28e Result): the 2:1 balance set the stop prior and nothing else — slot 2 given the gold first stops 20 % (p28d 66) but the second name is a species not in the block 43 % (p28d 7.5), the right one 4.0 % (2.3); model-alone every phase named 0.6 (0.3); WITH THE CHECKS WORSE 15.2 (23.3; §28d sets 18.3 vs 28.0) because a wrong second name's 2–3 claimed bands starve the remainder; identification crowded by the mixtures (singles 49.3 vs 52.9, first right 56.0 vs 66.1, every single / real set −4 to −6); H6: the stop on impurity twins 7.6 vs 7.0 on true pairs = no discrimination, as the block-geometry probe predicted; general held (GENERAL 58.79; full MMLU −1.3, a D prior). H1 half, H2–H6 FAIL. The gate on the model's own names (DONE 02:12): every phase named 15.2 → 15.4 (p28d 23.3 → 23.5), the exact set 9.2 → 12.6, wrong names kept 60.9 → 47.6 — a clean-up, not a recovery: with the wrong name dropped the remainder still cannot name the minor; the loss is identification, not starvation (reading 3 corrected in PROCEDURE). Nothing running. **Owed to the operator:** the balance back toward acb's; the gate as a driver change; the untried route for discrimination (an elements + bands → species row, or references in the context), the block-geometry probe as its pre-test. Next run r50.** the remainder gate's ruling for 2–3-band minors; then the go.
- **§28e RULINGS + the block-geometry probe DONE 2026-11-04 12:50 (PROCEDURE §28e; `probe_block_geometry.py`, `bench/xml7/report_block_geometry.md`; operator: "minor iteration, no xml8", "2:1 seems like a sane balance", b2e request withdrawn — already trained).** The band vector (the slot prompt's last token, the 1,666 clean k6 blocks) holds the bands (85 % readable within a bin) and nothing else linearly: elements at the bare block's level (F1 50 = 50), name retrieval 0.5 % @1, geometry = band overlap (+0.32). The element vector is name-like and rising along the lineage (own name @1 8.2 %, name-cosine ρ 0.31 for p28d; root 0.1 / 0.005) but holds no bands (top-8 19 vs no-model 17). The stop: the slot-2 vector separates a second phase from impurity bands at 55.7 % (chance 50) and p28d stops on 65.5 % of two-phase blocks and 66.3 % of their impurity twins — a band-count prior. **The 2:1 slot-2 balance cannot come from more mixtures alone** (the floor cuts 52 % of two-phase draws to one, each a stop row; names:stops tops out near 1.05:1): lever (a) thin the hard negatives (35–41 % emit) or (b) redraw demoted pairs at floor scale 0.5 / a stronger minor until the minor keeps 4 bands (+≈17k two-phase samples, ≈ +15–20 % tokens). Recommended (b). **Awaiting the operator's choice; then the budget28e / anneal28e profile, the corpora, r49.**
- **§28d ELEMENTS + BANDS DONE 2026-11-04 11:15 (PROCEDURE §28d "lines → elements, elements + bands → species"; `probe_xml7 --elements-at`; operator: "The chain I am most interested in is: lines -> elements / elements + bands -> species").** The read 100 % on single-phase twins; the read as an `<elements>` line in every slot prompt changes nothing (singles +3.9 / −3.3 %, two-phase +3.5 / −12.2 %, the base +6.5 / −4.4 %; wrong names share the given set 2.5 % with the line vs 2.6 % without); after the Raman block the model answers as b2e (format break). Methodology (operator): e2b is an association row, not a chain step — the LIBS route measured e2b's retrieval, flagged in PROCEDURE. Next if wanted: a corpus row that trains elements + bands → species (the triad at the slot), r49, the operator's call.
- **§28d LIBS TEST DONE 2026-11-04 10:34 (PROCEDURE §28d "LIBS added to the Raman-only misses"; `probe_xml7 --libs-twins / --libs-at / --mode libsroute / --recovery`; operator: "see if adding libs recovers any").** The readout's twins never showed p28d the lines (xml7's slot rows are Raman only; corrected in §28d). The lines in the slot prompt: net loss (singles +5.6 / −11.5 %, two-phase +5.7 / −44.7 %; after the Raman block the format breaks, 98 % of hits lost). **The route through the trained shapes (read → e2b → slot 1 on the written bands, gated by recall claims + species → elements) recovers 37.6 % of the sampled singles' misses and 63.3 % of the 1,666 base's clean-single misses at 1–2 % wrong** (e2b writes the species' own reference list, a better key than the observed bands); real spectra limited by the four-band claim (23.9 %; three bands post hoc 37.4 % at 5.6 % wrong). Owed, the operator's call: the route in the chain driver (single-phase and the first phase; the union read split for the minor), and the gate on real spectra.
- **§28d READOUT DONE 2026-11-04 00:19 (PROCEDURE §28d "The chain driver and the full readout"; `probe_xml7.py`, `bench/xml7/`, the demo `dev/rock_olmo/xml7_demo/xml7-chain.html`, local).** The driver (read, slots until the stop, recall + claim within 3 + grid//2, a four-band leftover overrules the stop, slot 1 on the leftover kept only if its recall claims ≥ 4) on p28d and, through their own shapes, on p28c / p28b. Q8 = bf16 (verdicts agree 97.5–100 % per shape). H1 pass on the fact pairs (0.98–0.999) and the read (unions 0.976, p28c 0.76: the demoted-phase fix), FAIL on the clean key (0.67 vs 0.84), element → lines (0.49; positions 0.98) and b2e (0.23 singles); H2 FAIL (two phases at 9–12 bands 0.0 %: the stop is a stop-after-one prior, 61 % early at slot 2); H3 FAIL (slot 2 repeats the given major 22.6 %, p28c 51); H4 null on every "+" ask; H5 FAIL (both named with the checks 28.0 ± 1.5 vs p28b 30.7 / p28c 24.0; model alone 0.4); first right the lineage's best (61.2); untouched species → elements 12 % though → formula 72 and formula → elements 92 (no latent composition). General: GENERAL 58.87, full MMLU prior-corrected 38.58 (the best stage-2 read on file). Rule: H4 null → train the "+" shapes (the triads). **Owed to the operator:** the triad arm, and the no-training lever first if wanted — top-k slot-1 candidates on the leftover ranked by the gate (1.1 % false accepts; 27.6 % of two-phase samples end in a refused remainder). Next run r49.
- **§28d TRAINING DONE 2026-11-03 22:17 (PROCEDURE §28d "Training done"; the watch `~/tmp/p28d_watch.md`).** p28d-s2a GENERAL 58.87 (the best p28 anneal), full MMLU 37.31, wikitext 19.60, copy 0.182 / 4.842; the budget endpoint the lineage's best on GENERAL / wikitext / copy. Q8 of both endpoints done. Species geometry (`probe_species_geometry.py`): names track element sets at rho 0.23 (xml4/5 0.09-0.10, xml6 0.16); the stop emitted where due on held-out species, early on 85 % of their two-phase blocks. NEXT: the chain driver built off these results, with the Q8-vs-bf16 equivalence.
- **§28d LAUNCHED 2026-11-03 14:25 (pid 477839, `~/tmp/p28d_chain.sh`; operator: "start the training, quant all of the models to Q8 then run the chain driver"; the driver built off these results).** Smokes passed, the held arm's gate 14:31; ALL DONE ≈ 23:00. The Q8 step `quantize_q8.py` built (final → final-q8_0.gguf + sidecar, token check vs the source tokenizer; llama.cpp needs parse_special for the stop and the FIM sentinels): p27b-s2a, p28-s2a, p28b-s2a, p28c-s2a done; p28d's after training; then the chain driver and the Q8-vs-bf16 equivalence.
- **§28d xml7 BUILT 2026-11-03, awaiting go (PROCEDURE §28d; operator: "train the basics without + and see if any of the plus skills transfer", "worth the training to test").** `schema/xml7.rng`, `corpus_xml7.py` (read, element → lines, the slot with `<|extra_id_0|>` as the stop after the last phase, recall, bands → elements, elements → bands, species → formula / elements, formula → elements; no num, label, triad or worked examples), `tests/test_corpus_xml7.py`, `schema_check` (x7:, the stop read as `<stop/>`), `models.json` declares xml7. Tie ruling: "don't break the tie" — a rendered tie or a block without rel (half the samples; xml6 trained an invisible order there) leaves the slot order open. Defect fixed: xml5 / xml6 read rows omitted a floor-demoted phase's elements though its lines were in the block (10.8 % of p28's, 20.6 % of p28c's read rows). Corpora `v7/stage2acb` (497,274 rows, 94.0 M xml tokens, 38,978 blocks = 4,872 steps) and `stage2acl` (243,932 rows, 48.0 M, 2,266 steps), every row valid, packaged. OWED before the result: the xml7 chain driver / readout (the recall-driven driver) and its baselines on p28b-s2a and p28c-s2a; the p28d chain script (from p28c's, no val-xml_plain). Next run r48.
- **Formula → elements, the untrained direction DONE 2026-11-03 (PROCEDURE §28c; `probe_formula_elements.py`, `bench/xml6/report_formula_elements.md`).** p28c writes a real formula's element set 84 % (76 % untouched species) in a shape it never trained (p27b 28 / 15), but substituted formulas (every symbol swapped, a string no record has) only 10 %: a mineral-chemistry prior (drops rare symbols, adds O and H), not symbol parsing. The xml5 three-field row trained this direction (p28b 98 / 93 / 15); removing it cost ≈ 14 points here.
- **Two minerals + LIBS over the same sets DONE 2026-11-03 (PROCEDURE §28c; `bench/xml6/slots_p28c-s2a_libs_s{1,2,3}.jsonl`; the audit page's chain tab now mirrors "Two minerals" and "Two minerals + LIBS" on the same 16 samples, twins linked, under a paired table).** On the same samples LIBS lifts slot 2 by +15 to +23 points and every phase named by +6 to +9 (to 8–10 %), but pulls slot 1 off the major at 90 / 10 (−11) and 75 / 25 (−6): the union's elements weigh the minor fully whatever its share, as the corpus builds it. Polish for the next revision: share-weighted LIBS lines in mixtures.
- **Erratum 2026-11-03: the formula asks were cut at 32 tokens (PROCEDURE §28c erratum; the operator's catch on Mosandrite-(Ce), 36 tokens).** Rerun at 96 on all four models: p28c species → formula 98.4 trained / 81.0 untouched (was 97.2 / 79.0), p28b and p28 +1 to +2; only wrong → right flips; element sets unaffected. Caps audited against the longest gold answers; `probe_composition` records `at_cap`; `probe_slots` recall cap 160 → 256 (no verdict changed). The audit page rebuilt.
- **The xml6 audit DONE 2026-11-03 (PROCEDURE §28c "The xml6 audit"; `dev/rock_olmo/xml6_demo/xml6-audit.html`, local; operator: "a demo that represents all the behaviors that were actively trained this session").** Findings tab + one tab per row kind + the chain. New finding: **slot 2 answers the block, not the question** — on Raman-only two-phase blocks it writes slot 1's own answer ~51 % of the time whether slot 1 was right or wrong, though its prompt holds the gold major (with LIBS and a right slot 1, 13 %). Polish items: the 0 label never written (2.6 %), the minor's bands to the major (52 %), union reads drop elements (98 % of misses), species → elements memorised (15 % untouched), clean key 64 vs 84. Next: the recall-driven driver (queued), which this finding supports.
- **§28c DONE 2026-11-02 15:16 (PROCEDURE §28c result; `bench/xml6/report_28c_{floor,unfloored}.md`; the watch `~/tmp/p28c_watch.md`): `p28c-c7-xml6-r47-s2` (13,623 steps, 446.4 M tokens, 23.99 M tok/h at 14.96 GiB, 18.6 h) and `-s2a` (the standard anneal), the chain 21.6 h.** H1 FAIL (slot 1 on a mixed block 61 / 31 %, slot 2 8 / 22 %), H2 FAIL (the labels 68.6 vs the all-1 baseline 60.1; at the floor on the demo's 4+4), H3 FAIL (every phase named 1–2 %, under p28b's 6–7; the FIRST name +18 to +24 over p28b, = p27b), H4 pass, H5 FAIL (singles k6 −19, real k8 −12, clean key 64 vs 84), H6 PASS (species → elements 0.977). General −2.4 (the 2.24× held stage: wikitext 27.3 vs 20.7, LAMBADA 38 vs 44, copy 0.150 vs 0.182; MMLU equal after the letter prior). **Reading: neither hop trained latently — the model recalls (91 %) and names long keys (99.8 %) but does not do name → membership or mixed block → name in a forward pass. Next, no training needed: the recall-driven driver (slot 1 → recall → intersect → subtract → slot 2 → recall → intersect), measurable on p28c and p28b now; the LIBS read narrowing the slot's candidates; the untried training route is references in the context.** Registry r47 set, next r48. **Ruled 11-02 15:50: the recall-driven driver is wanted ("Not a bad test, and I would like to see the result") — build `probe_slots`' recall-driven driver (slot 1 → recall → intersect → subtract → slot 2 on the remainder → recall → intersect) and run it on p28c-s2a and p28b-s2a after the 11-02 shutdown; further tests to be discussed then.** Owed to the operator: the smoke dirs `_smoke28c-*` + `.try1` (≈ 50 GB) and the three set-aside corpora to delete.
- **§28c xml6 REVISED 2026-11-01 17:10 (operator's design: the sample declares its phases, then labels its bands; PROCEDURE §28c "xml6 revised"): `schema/xml6.rng`, `corpus_xml6.py` (count / slot / label / recall / read / fact rows; ids canonical on the strongest band; masked labels, a revealed arm; `bands_single` / `bands_mix` budgets), the full budget corpus built at all / all (`v7/stage2abb`, 1.32 M rows, 276.8 M xml tokens, every row valid; the fact-only corpora set aside as `stage2abb.factonly` / `abl.factonly`). RULED 17:40: (2, all) and 36 mixtures a species (21 the anneal). **Corpora final (17:00): `stage2abb` 1.16 M rows / 260.4 M xml tokens / 108,990 blocks = 13,623 steps an epoch (≈ 17 h held stage), `stage2abl` 643k rows / 57,060 blocks; every row valid. `probe_slots.py` (the xml6 driver and step readouts, the ladder) and `~/tmp/p28c_chain.sh` (r47, `--eval-batch 2`, probe_slots floored seeds 1–3 + unfloored a / b + the composition probe) are ready. **r47 LAUNCHED 2026-11-01 17:20 (pid 680328; ~/tmp/p28c_chain.sh; ALL DONE ≈ 11-02 14:00; hourly watcher)** — PROCEDURE §28c pre-registration H1–H6. Reclaimable on the operator's word: `stage2abb.allbands24`, `stage2abb.factonly`, `stage2abl.factonly`.**
- **§28c REGISTERED 2026-11-01 13:15 — xml6, the fact row as species → elements and species → formula (PROCEDURE §28c; operator: "Adjust the corpus to only train species -> elements and species -> formula"; the Kleinite + Mackinawite reading: the LIBS read cannot veto a one-phase claim while the model has no direct species → elements leg).** Format `schema/xml6.rng` + `corpus_xml6.py` (xml5 reused; `x6:` kinds; the three-field row and formula → name dropped). Corpora `v7/stage2abb` / `stage2abl` built, audited (every row valid) and packaged 13:11–13:15 as §28b's (111.76 / 58.13 M tokens; the fact rows 24 / 12 a species, 1.35 % of the tokens against 1.82 %). **Run r47 (`p28c-c7-xml6-r47-s2` / `-s2a`, the §24 recipe on the Liger standard with `--eval-batch 2`) awaits the operator's go**; H1 name_elements ≥ 0.90 (`probe_composition --format xml6`), H2 the count on LIBS mixtures whose minor adds an element ≥ p28b + 5, H3 identification held, H4 the fill unchanged. The ICC comparison (Wang, Ren, Wilson 2025) is in §28c: at their metric with k given our sort reads 0.72 per band against their fine-tuned 1B's 0.83–0.96; transfers: the attention-spectral diagnostic, a structure-in-context (retrieval-first) sort, synthetic grouping episodes.
- **The whitespace A/B DONE 2026-11-01 14:17 (PROCEDURE §28c "The whitespace A/B"; `bench/xml4/report_whitespace.md`; operator: the terse format vs "beautified with whitespace and nesting").** The first fill on gold inputs, p28b-s2a / p27b, three prompt forms of the same document. Whitespace the model never trained on changes the claimed set on half the items, toward claiming MORE of the block (one-phase samples +4 to +12 points exact, two-phase +3 for one-element-a-line); two-space nesting breaks the output into a per-line `<raman>` loop on 63 % / 37 % of two-phase prompts. Whitespace is a training variable: ask a terse-trained model tersely; an xml6 option is a whitespace augmentation (each row rendered in a random style) so the rendering stops carrying a signal. Not a lever for the split.
- **The attention-spectral diagnostic DONE 2026-11-01 15:45 (PROCEDURE §28c "The attention-spectral diagnostic"; `bench/xml4/report_attention_spectral.md`, `_heads.md`; operator: "Proceed with the diagnostic").** ICC's Table 6 method on the raw block: the band-level attention spectral-clustered at k = 2 scores 0.68 on 1,451 two-phase samples (random labels 0.67, band adjacency 0.69, majority 0.76) and 0.73–0.75 on the demo's 4 + 4 set (adjacency 0.727) at every layer of p28b-s2a, p27b AND p27b-s1 (the stage-1 end, no sort rows ever): the phases are not in the attention, stage 2 did not put them there, and the band-level attention is positional. The best single head of 256 reads 0.73 on the full set (chance ceiling ≈ 0.69): a weak signal in a few layer 2–9 heads, far from ICC's 0.85 / the ≥ 0.80 bar. **For the xml6 revision: the per-band label form removes the copy path but has no latent grouping to release; expect the majority floor (0.65–0.72) unless training builds the grouping — synthetic grouping episodes, or the references in the context (the retrieval-first sort, the LIBS read narrowing the candidates), the operator's call.** The format ruling: the label form revises xml6 in place (no xml7; no model claims xml6 yet); terse rendering stays.
- **Fill by recall DONE 2026-11-01 16:05 (PROCEDURE §28c "Two questions after the diagnostic"; `bench/xml4/fill_by_recall.py`).** The first fill composed in code from two trained skills (name → recall row → the list intersected with the block): with the gold major's name p28b picks the phase's bands exactly 0.76 (0.79 on the demo's 4 + 4 set) at precision 0.97, against the fill row's 0.04–0.07; with the model's own whole-block name (right 46 % / 12 % at 4 + 4) 0.34. **The membership knowledge exists as name → bands; the fill never has a name, and the two-hop composition is untrained. For the xml6 revision: the per-band label row should carry the species name; the exposure question moves to naming from a contaminated block (12 % at 4 + 4), where a code-side hypothesis search over the lookup's top-k names (recall each, best coverage wins) needs no training and is the next experiment.** Exposure on file: 22,217 mixtures an epoch, the median pair seen once, 27 appearances a species, ≈ 1.2 M membership decisions in 23.7 M fill tokens; the same-format slope is flat (1.6× → +1 point).
- **STANDARD AFTER §28b — the Q8 step (operator, 2026-10-31 22:40: "we might as well make a quant step standard to save eval time. Q8 is the most likely end target anyway"; this run stays full fidelity).** Owed before the next chain: (1) a `quantize` step after each endpoint (bf16 `final` → GGUF Q8_0, the demo's conversion); (2) the post-hoc readouts on the Q8 artefact — the step probes, the fact probe and the demo precompute through a Q8 backend for `probe_steps.Model` (the candle server or llama.cpp), the general bench and full MMLU through lm_eval's GGUF path or the dequantized weights, whichever is faster than today's fp32 HF path; (3) a one-time equivalence on one model, Q8 against bf16 on the floored probes (the demo's precedent: 180 / 180 verdicts on the T-60); (4) what cannot move: the in-training evals every 100 steps run on the live fp32 model (2.4 h of §28b's budget arm) — the lever there is cadence or the val sets' size, the operator's call. Registered in PROCEDURE §28b.
- **§30 REGISTERED as a potential lineage, not designed (operator 10-31: "RL might be an interesting approach down the line … register it as a potential p30 lineage"; PROCEDURE §30)**: RL on the sort with the corpus's own grades as the reward (fill precision / recall band by band, lookup exact or element class, remainder against impurities), GRPO-shaped with a KL to the SFT model. Needs, in order: a non-trivial SFT sort (§28b first), a rollout harness (none exists), guards (general heads, PSM, the reward's own shortcuts audited). After the p28 lineage is satisfied, with its own pre-registration.
- **§30 DESIGNED 2026-11-05 04:15 (PROCEDURE §30 "The CPT build before RL: xml8 — design"; operator: "p30 needs to focus on applying an RL rewards system focused on phase discrimination after CPT has completed" … "Overall, this looks like a solid transition").** p30 = a CPT stage in **xml8** (r50) then RL on the slot-2 decision. Rulings: drop `b2e` / `recall` / `e2b` / `lines`; ONE "+" row `elslot` = elements + bands (+ earlier names) → species / STOP, the plain `slot` for samples without LIBS; the prediction line LAST in every row that fills from another line (slot = raman then phases; elslot = elements, raman, phases; the suffix a constant); coverage: every Handbook associate pair (8,176; 83.5 % today) and every same-element pair (1,353; 47 %), the common ring on with triples every 3rd, draw shape A (the plan on top of today's random draws) + 2 off-graph partners a species; the walk per pair clean | 0.75 | 0.50 | 0.25 (clean = the primary alone under the pair's conditions) × 2 renderings (floor scale 1.0, then 0.5 / 2.0); LIBS 50 % → elslot : slot 1 : 1, the decoupled lookup rule (a lookup with LIBS takes the elslot form; its read stays on `lookup_libs_share`); stops: every observed single / clean draw with LIBS asks the stop in elslot, the plain slot at 0.1; the anneal arm = the budget recipe at ≈ 0.4× with identical proportions and FRESH pairs from the common × common space outside the graph (12.5 k) — the USGS associate pairs stay at the hot rate; `--plan` census before the build and in the manifest (pairs realized per share / rendering, zero-draw pairs retried at the next floor scale, the element-silent share, the form split, stops, reads, skips); Gianellaite's formula fixed in `formula_norm` (strip `<i>` before sub/sup) → facts 1,666 / 1,666. Estimate (budget arm): slot + elslot ≈ 88.5 M (≈ 44 M each), read ≈ 42 M, fact 1.6 → ≈ 132 M xml (adb 101.5), ≈ 213 M packaged, ≈ 6,500 steps, ≈ 7.9 h + the anneal. **Next: the build order in PROCEDURE §30** — formula_norm → `schema/xml8.rng` → `corpus_xml8.py` (+ `--plan`, profiles budget30 / anneal30) → tests → `v7/stage2aeb` / `ael` → probes on xml8's bytes → baselines → pre-registration → r50 on the go.
- **§30 BUILT 2026-11-05 12:43 — the xml8 builder, the corpora and the probes; PRE-REGISTERED, awaiting the go (PROCEDURE §30 "The builder written", "Corpora built", "Pre-registration DRAFT").** `corpus_xml8.py` on `corpus_xml5.build / main` through three new hooks (plan_fn / avoid_fn / records_fn; earlier builds byte-identical) + `--plan`; `schema/xml8.rng`, `schema_check` on `x8:`, ten real-row examples; `formula_norm.strip_style_tags` (Gianellaite). **`v7/stage2aeb`**: 633,707 rows = 139.2 M xml (elslot 50.2 / slot 44.7 / read 42.8 / fact 1.6 M), 57,803 blocks = **7,225 steps an epoch** (236.8 M tokens); every associate (7,592) and same-element (1,327) pair realized, zero-draw 0, 5 % of mixture draws given up after the scale retries, every clean draw (2,214 retried exact), the form split 1 : 1 everywhere, elslot's multi-phase rows 23.3 % element-silent, the ring 1,779 common pairs + 950 triples; every row valid. **`stage2ael`**: 242,276 rows = 52.5 M xml at aeb's proportions, 19,847 blocks = 2,480 steps, the 1,000-step anneal = `--epochs 0.40329`; 3,568 fresh common × common pairs (2 zero-draw), the random draws avoiding the USGS associate pairs. Probes: `probe_xml7 --format xml8` (Fmt8: the read as the elements line, the remainder with the unexplained elements, the recall ask xml7's — untrained, measured), `probe_block_geometry --format xml8 --elements gold|none`; registry version xml8, next r50; `~/tmp/p30_chain.sh` (p30-c7-xml8-r50-s2 / -s2a, ≈ 10 h) and `~/tmp/p30_probe_after.sh` ready. Pre-registration: H1 the + row (second named given the gold first ≥ 30 %), **H2 discrimination (twins − pairs ≥ 20 points with the gold line; vector ≥ 70 %)**, H3a model alone every phase ≥ 15 %, H3b checks ≥ 26, H4 identification ≥ p28d − 2, H5 the dropped rows measured (recall ≥ 0.80 or the driver's recall moves to xml1's form), H6 read ≥ 0.95, H7 facts ≥ 0.95, general p28d ± 1. **Launch only on the operator's go.**
- **§30 LAUNCHED 2026-11-05 12:53:47 (operator: "Go."; r50 = `p30-c7-xml8-r50-s2` / `-s2a`; pid 3966337; `~/tmp/p30_chain.sh`, log `~/tmp/p30_chain.log`, watch `~/tmp/p30_watch.md`; the readouts `~/tmp/p30_probe_after.sh` launch at ALL DONE from `~/tmp/p30_after_wait.sh`).** The held arm 7,225 steps of aeb at 2.138e-05 (≈ 8.8 h), then the 1,000-step anneal (`--epochs 0.40329` of ael); ALL DONE ≈ 23:40, the readouts to ≈ 01:00. **For the RL stage (operator's note at the go): the budget endpoint between the budget and the anneal is kept whole** — `p30-c7-xml8-r50-s2/checkpoint-7225` (optimizer included), `final_fp32`, `final_moments.safetensors` — never a cleanup candidate; RL planned through LoRA, hot-and-full possible from `final_fp32` + the moments. Next: the watcher's check-ins; the §30 result against the pre-registration when the readouts land.
- **§30b THE REPLAY ALTERNATE, pre-registered and ARMED 2026-11-05 22:25 (PROCEDURE §30b; operator 22:10: "an alternate that has an additional 30% replay continued from stage 1 … start that alternate version training [at ~1am] … see if the general loss is effecting the in domain learning, or if replay effects it more").** The occasion: r50's budget endpoint under the lineage's budget arms on every general read (GENERAL 57.42, full MMLU 34.1, wikitext 20.27, LAMBADA 42.4, copy 0.133) after 37 % more held tokens than r49. One variable: the held arm's package at replay 30 % (`v7/stage2aeb_r30` = aeb's rows repackaged 49/16/5/30: 9,246 steps, 303 M tokens, replay 84.9 M vs 26.9 M; nothing in-domain cut; the anneal `ael` and the recipe identical). Names `p30b-c7-xml8-r51-s2` / `-s2a`; `~/tmp/p30b_start.sh` (pid 467282) launches `~/tmp/p30b_chain.sh` when r50's readouts report ALL DONE (≈ 01:00; ≈ 13 h with the anneal and readouts; `p30b_probe_after.sh` puts r50's rows beside). B1 general at the budget endpoint ≥ +1 / wikitext ≤ −0.5 vs p30-s2 = replay holds the heads; B3 the in-domain H1–H4 on p30b-s2a vs p30-s2a within ± 2 / higher / lower = the three readings; decision rule in PROCEDURE. The operator may still correct the reading (42 % or the anneal too) before the start.
- **§30 RESULT 2026-11-06 00:43–01:05 (PROCEDURE §30 "Result"; `bench/xml8/report_{shapes,chain}_p30_mf2.md`, `report_chain_p30_28dsets.md`, `report_block_geometry_p30_{gold,none}.md`).** r50 = `p30-c7-xml8-r50-s2` / `-s2a`, 7,225 + 1,000 steps, 27.1 M tok/h, no fault. H1 PASS: slot 2 given the gold first names the second phase on LIBS pairs 33 / 45 / 45 % (xml7 models 2–4), the stops ≥ 99. **H2 HALF: the slot-2 vector separates a second phase from its impurity twin 94.5 % with the elements line (p28d 55.7; the no-line control 56.5) — but the model's own stop fires on 11.9 % of twins vs 0.6 of pairs (+11.3, bar 20): the state knows, the sampled decision does not use it — the RL stage's prior.** H3a PASS: the model alone names every phase on two-phase LIBS samples 25 / 32 / 29 % (p28d 0.0–0.5; pooled 15.5 vs 0.3), count right 92.8 (8.8). H3b UNREADABLE: recall (species → bands) 0.0 % as an untrained shape (H5) → the driver's checks are inert; **owed: `Fmt8.recall` in xml1's record form + the chain rerun (≈ 45 min on one card).** H4 PASS, every set up (singles k6 74.7 vs 66.9, real k8 46.0 vs 38.7, clean key 74.7 vs 66.1, first right 70.4 vs 66.1, a LIBS single with the line 87 vs 38). H6 / H7 PASS (read 98 %; facts 97.8 / 96.6 / 96.7; Gianellaite right both ways). GENERAL row FAIL narrowly: 57.65 / 36.92 / 21.69 / 42.2 / copy 0.18 vs p28d-s2a ± 1 — GENERAL −0.2, wikitext +1.1, LAMBADA −1.4 under/over; the held length's cost (budget endpoint 57.42 / 34.1 / 20.27 / 42.4) → §30b's question. Decision rule: the RL stage designed on the slot-2 decision (twins + the held-out 269 as test populations), H3b deferred to the recall rerun, no single-draw repair owed. Registry results set. **r51 (§30b) launched by hand 00:50:40** (pid 666035; the starter's free-cards test counted the desktop's GPU clients — fixed by hand, lesson in ops notes); ALL DONE ≈ 14:00, readouts ≈ 15:30.
- **§30b RESULT 2026-11-06 17:05 (PROCEDURE §30b "Result"; `bench/xml8/report_{shapes,chain}_p30b_mf2.md`, `report_chain_p30b_28dsets.md`, `report_block_geometry_p30b_{gold,none}.md`).** r51 = `p30b-c7-xml8-r51-s2` / `-s2a` (the held arm at replay 30 %, 9,246 steps, 27.3 M tok/h, no fault; the budget endpoint kept whole as r50's twin for RL). **B1 partial / B2 pass on the reads the pool covers:** budget endpoints 58.08 / 32.82 / 19.88 / 44.2 / copy 0.224 vs 57.42 / 34.1 / 20.27 / 42.4 / 0.133; annealed 58.77 / 35.91 / 21.03 / 44.7 / 0.202 vs 57.65 / 36.92 / 21.69 / 42.2 / 0.18 — GENERAL +1.1 and LAMBADA +2.5 now pass §30's general bar, wikitext −0.66 (fails by 0.43), full MMLU −1.0 (the science-biased pool; fails by 0.4). **B3 within ± 2 with a 2–3-point lean below on the + row's reads** (second named 30.8 / 42.7 / 42.0 vs 33.2 / 44.7 / 44.7; chain alone 22.6 / 29.9 / 28.7 vs 24.6 / 31.6 / 29.4; count right 89.9 vs 92.8), level on identification, the read, the facts, the §28d sets and the twins (vector 92.4 vs 94.5; the stop on twins − pairs +15.5 vs +11.3). **B4 pass** (replay val rise +0.094 over 9,246 steps vs +0.135 over 7,225). Verdict: the general loss was not limiting in-domain learning; replay affects it only at the margin; replay 30 % adopted for held arms of this length, MMLU's point = the pool's composition (widening it = the operator's call vs the 09-07 ruling). **RL base recommended: p30b's endpoints** (`-s2` hot and full, or `-s2a` under LoRA). Probe hardening: `probe_block_geometry.Ridge` (float64, clipped, gesvd fallback; non-finite rows counted) after p30b's 1e30-scale rows on the untrained e2b prompt. Owed: the driver's recall in xml1's form + the chain rerun (H3b); the RL pre-registration. Next r52.
- **§30b RULING 2026-11-06 18:00 (operator: "The results are good, and I think they should be written as the standard for production, but for extra time savings can be skipped"; PROCEDURE §24 "The final recipe", §30b "Result").** Replay at 30 % of the held stage-2 arm's package (mix 49 / 16 / 5 / 30; the in-domain rows unchanged; the anneal at 10 %) is the production standard and the default for held arms; a test arm may skip it for the time (+28 % of the held arm's steps; ≈ 2.5 h on a 237 M-token arm) when its pre-registration says so, and then reads its general row against the 10 % arms, not p30b. Chains from r52 on package the held arm at 30 % unless the pre-registration skips it.
- **§30c THE RL BASE DEMO 2026-11-06 19:20 (operator: "Can you write a demo comparing trained performance activities to equivalents in the previous p lineages?"; PROCEDURE §30c; `probe_lineage.py`, `bench/lineage/matrix_<model>_s1.jsonl`, `rl_base_demo/rl-base.html` — local, never published).** The lineage matrix: seven endpoints (p30b-s2a / -s2, p30-s2a, p28e, p28d, p28b, p27b) on the mf2 seed-1 sets, each activity in the model's own trained form (read; first species; the second given the first — xml7 / xml8 only; the second from the remainder — every lineage; the declaration = the stop or the count; the facts); the chains on file + p30b-s2 and p27b-s2a run at seed 1. **Findings: the + row is new and is the RL target (second given the first on LIBS pairs 36.8 vs xml7's 2–4; right 23 % of the names it writes); the remainder ask shows the ceiling (p30b 70 %) and the identification debt (p27b 94 %, p28b 69); the declaration is a prior tilted to two (two phases declared 96–100 %, one on singles only 74 %; xml7 / xml5 99–100 on singles); the chain alone on LIBS pairs 27 vs p28b 24, on Raman-only pairs 7 vs p28b 23; the hot endpoint p30b-s2 under -s2a on every activity (+ row 25.6 vs 36.8, facts −8 to −10) → LoRA from -s2a starts higher; p30 and p30b level.** Next: the RL pre-registration with §30c's table as its baselines (the reward on the slot-2 decision; the twins + the held-out 269); H3b's recall rerun still owed.
- **§30d H3b RERUN LAUNCHED 2026-11-06 21:43 (PROCEDURE §30d; `~/tmp/h3b_recall.sh`, log `~/tmp/h3b_recall.log`; `probe_xml7 --recall-form s1prose|canon`, `probe_passk.py`).** The premise corrected: this lineage's stage 1 (`v7/stage1`) holds no xml1 record row — its reference facts are prose statement frames — so the chain's recall runs in the statement frame stage 1 trained (the prompt cut from the trained document's bytes; 1,949 species) and, beside it, the reference list in code (`canon`, the checks' ceiling); p30-s2a and p30b-s2a side by side, mf2 seeds 1–3 (H3b's bar unchanged: every phase with the checks pooled ≥ 26 %), then canon, then the §28d sets; pass@8 of the slot-2 decision at temperature 1 on the + row and the twins (the RL stage's first measurement: greedy vs the expected reward vs the reachable ceiling). Operator rulings for the RL stage: base p30b-s2a under LoRA (hot -s2 only for a full-weight arm annealed after), GRPO with the exact reward as discussed, trl / vllm may be added if cleaner. **RESULT 22:38 (PROCEDURE §30d Result): H3b FAILS at its bar with the recall working — every phase with the checks pooled 17.5 / 16.2 (p30 / p30b; bar 26, p28d 23.3; alone 15.4 / 14.8), bands right 71 % (= p28d's 73), partition 3 % (p28d 27): the xml8 models name their own second phase and the remainder is rarely asked → the code-side checks are not the route, the chain is the model's own decision = the RL target. pass@8 at temperature 1 (5,468 prompts a model): LIBS pairs greedy 36.9 / mean sample 24.9 / pass@8 50.9; twins' stop 16.4 / 13.5 / 34.7; Raman-only pairs 11.3 / 6.0 / 16.8 — diffuse but with signal in every pool; the reachable ceiling is +14 on pairs and +18 on the twins' stop. **CANON ARM 01:08: with the reference list in code the checks carry the chain PAST the bar — pooled 31.1 / 30.1 (p30 / p30b), LIBS pairs 42.2 / 39.6 (alone 28), Raman-only 24.5 / 24.2 (alone 7), partition 22 %: the s1prose loss was the model-side recall (bands right 71 vs 80), not the claim rule; a lookup-checked chain is the stronger deployment today, the operator's call whether the production driver carries the reference table (§28c's lesson).** §28d sets (01:46) the same: s1prose pooled 17.5 / 16.5 (alone 15.4 / 15.1), p28d's driver 27.9. H3b run complete (21:43–01:46). Next: §30e the RL pre-registration and r52's launch (`train_grpo.py`, in-house GRPO: trl not in the venv, vllm's torch pin a risk).
- **§30e RESULT 2026-11-07 04:14 (PROCEDURE §30e "Result"; `bench/xml8/report_passk_p30e.md`, `report_shapes_p30e_mf2.md`, `report_chain_p30e_mf2.md`, `bench/lineage/matrix_p30e-s3_s1.jsonl`, `bench/gpu/p30e-c7-xml8-r52-s3`).** r52 = `p30e-c7-xml8-r52-s3` (GRPO, LoRA r32 over p30b-s2a, 600 steps, 3 h 59 min + readouts 1 h 25 min, no fault). The sampled training reward rose 0.65 → 0.72 (pair2 0.37 → 0.45) and held from step 100; the held-out greedy pairs 51.8 → 49.6. **R3 PASS** (one phase declared on singles 96 / 100 / 98.5 vs 72 / 99.5 / 89.3; the stop after the first gold name on single-phase sets 94–100 vs 55–82; the chain's exact set on single-phase samples pooled 57.2 vs 47.3 alone, the papers 42.2 vs 38.1) — the §30c "prior tilted to two" is gone. **R4 PASS** at the edge (first species 66.7 vs 66.4; the Raman single reads −1.7 to −2.0; facts −0.2 / −0.8). **R6 PASS** (58.91 / 35.91 / 21.24 / 45.0 / 0.199 vs 58.77 / 35.91 / 21.03 / 44.7 / 0.202). **R1 FAIL** (+ row 35.8 vs 36.9, bar 50; mean sample 27.0 vs 24.9, pass@8 50.2 vs 50.9: sharpening on the mode, no new mode). **R2 FAIL** (the twins' stop 23.0 vs 16.4, bar 40; the pairs' stop 1.4; the held-out twins' stop oscillated 11–32 all run). **R5 FAIL** (chain alone LIBS pairs 26.1 vs 27.3, Raman-only 7.9 vs 7.0). The stop moved as a prior again (r49's lesson in RL's form): early stops on two-phase samples 9.1 % vs 2.8, count right 83.3 vs 89.9, the greedy stop on Raman-only pairs 13.5 vs 2.5 — single_stop at 0.4 rewards the stop on the one shape where it is always right and the population has no row where the stop is right while a second phase looks present (the twins' shape). **Decision rule → branch 3 (and R2's branch, the same remedy): r53 PROPOSED, awaiting the go** — `train_grpo.py --twin-seeds 2,3` (built, smoked, tested: the probe-like shares 0.10 / 0.25 / 0.50 as xpair rows + the impurity twins as xstop no-second negatives; seed 1 stays the test), weights pair2 0.25 / single_stop 0.25 / pair_stop 0.05 / triple 0.05 / xpair 0.2 / xstop 0.2, lr / beta / 600 steps unchanged (≈ 2.8 h alone); R2 the primary bar, R3 must hold, R1 read not weighed. If R2 fails with the xstop reward rising → RL on the sampled decision is closed at 1B; the lookup-checked chain (§30d canon) is the deployment and the lever is CPT with the twins' shape (xml8 has no stop-on-impurity elslot row). r52's endpoint kept (Q8 on file), not promoted over p30b-s2a for the chain. Registry result set; MODELS.md rendered.
- **§30f LAUNCHED 2026-11-07 09:50 (operator: "Can you plug this adaptor on to p30?"; PROCEDURE §30f; `graft_adapter.py`, `tests/test_graft_adapter.py`; `~/tmp/p30f_graft.sh`, log `~/tmp/p30f_graft.log`).** r52's adapter (the GRPO LoRA r32 trained over p30b-s2a) merged in bf16 onto p30-s2a = `p30f-c7-xml8-r52-s3` (registered under r52: no training, parent p30-s2a); the delta's norm 2.20 against the bases 75.7 apart (3 %), the untargeted tensors untouched (`~/models/rock-olmo/p30f-c7-xml8-r52-s3/graft.json`); the §30e readouts (pass@8, shapes + chain mf2 seeds 1–3, the lineage matrix, the GPU bench + copy_nll + full MMLU) with p30-s2a and p30e-s3 beside. Reads: G1 the singles' fix transfers (one phase declared on singles ≥ 90 pooled; base 78.4); G2–G6 within 2 of p30-s2a (level, as on p30b) → the adapter is portable across the arms; identification or general breaking → base-bound. Next: the §30f result; r53 still awaits the go.
- **§30f RESULT 2026-11-07 11:16 (PROCEDURE §30f "Result"; `bench/xml8/report_{passk,shapes,chain}_p30f*.md`, `bench/lineage/matrix_p30f-s3_s1.jsonl`, `bench/gpu/p30f-c7-xml8-r52-s3`; `graft_adapter.py`, `rl_flips.py`).** r52's adapter on p30-s2a = `p30f-c7-xml8-r52-s3`: the adapter is portable for the FORM and not for the CONTENT. G1 PASS (one phase declared on singles 94.5 / 100 / 94.9 against p30-s2a's 76.8 / 100 / 78.4 — three quarters of the fix p30e got on p30b; the chain's exact set on single-phase samples 49.3 → 56.6); G2 PASS level (+ row LIBS 37.3 vs 38.3); G3 under the band (the twins' stop +3.6 vs +6.6 on p30b); G4 FAIL at the edge (three Raman single reads −2.9 to −3.3; the matrix and the facts within 1); G5 PASS (chain level); G6 PASS (57.96 / 36.67 / 21.92 / 42.6 / 0.166 against 57.65 / 36.92 / 21.69 / 42.2 / 0.166). THE FLIP ANALYSIS (operator: "the RL stage interacted with recall"): r52's stream replays exactly (seed 1) — 19,200 prompts reached 9,851 of 28,900 trained pairs (34 %, 1.6 visits); the flips on the 1,362 absent probe pairs are symmetric (74 fixed / 91 broken on the + row LIBS; two thirds of either side already in the model's own 8 samples at ~14 % = a reshuffle of near ties); the GAIN sits on the pairs RL sampled (Raman + row 32.7 → 46.7, the twins' stop 41 → 57 with 11 / 0; the never-sampled trained pairs and the absent pairs flat) and does not ride the graft (Raman sampled pairs on p30 51.4 → 50.5); the base's pass@8 on its association pairs is 60–84 (13–48 on random pairs) = the ceiling RL sharpens toward; 70 % of the real samples' pairs (536 / 768) are corpus association pairs. r53 RE-SPEC PROPOSED (operator 11:52: "not to introduce new info during the RL stage, but allow the model to learn from the pairs already trained in the base"): the corpus's own pairs only (no xpair), the twins' shape built from corpus pairs, pairs sampled without replacement (one epoch ≈ 2,200 steps ≈ 10 h alone), the held-out tenth and the absent probe pairs as controls, bars on the sampled pairs toward pass@8 — awaiting the operator's word on which r53 to write; nothing launched. Next: the operator's call on r53's design; the §30e/§30f jsonl rows stay untracked.
- **§30g LAUNCHED 2026-11-07 11:45 (operator: "This worked pretty well as expected in training its target form. Go ahead an clean up rockolmo then kick off the second itteration of RL training as proposed"; PROCEDURE §30g; `~/tmp/p30g_rl.sh`, log `~/tmp/p30g_rl.log`, training `~/tmp/train_p30g_rl.log`).** r53 = `p30g-c7-xml8-r53-s3`: GRPO over the base's OWN pairs — the corpus's slot rows plus xstop twins built FROM the corpus pairs (`train_grpo.corpus_twin_rows`: 29,632 pairs → 59,264 rows, the held-out pairs' 6,638 to the eval), pair2 and xstop drawn without replacement (`EpochStream`; one epoch = 2,646 steps at 32), weights pair2 0.35 / xstop 0.35 / single_stop 0.2 / pair_stop 0.05 / triple 0.05, LoRA r32 over p30b-s2a, 8 × T=1, KL 0.04, lr 2e-5, cuda:1 (~14 h with the evals every 100 steps on ten slices incl. `train_pair2` / `train_xstop`); readouts auto after TRAINING DONE (Q8, pass@8, shapes + chain mf2 1–3, matrix, bench, `rl_flips` → `report_rl_flips_p30g.md`); ALL DONE ~04:00 11-08. Bars: S1 the + row on the base's own pairs Raman ≥ 40 / LIBS ≥ 68 (base 29.1 / 57.6; ceiling pass@8 47 / 74); S2 the twins' stop on own pairs ≥ 55 with the pairs' stop ≤ 5 (base 38.2); S3 held-out pairs' twins reported (generalisation within the corpus); S4 absent pairs within 2; R3 ≥ 90; R4 within 2; R6 as §30e. THE DRIVE: 1,095 GB removed by the 11-01 rule (12 smoke dirs, 10 runs' rotating checkpoints; the budget endpoints' last-step checkpoints 7225 / 9246 kept), 304 GB → 1.4 TB free. Next: the §30g result in the morning; r54 is the next number.
- **§30g RESULT 2026-11-08 02:54 (PROCEDURE §30g "Result"; `bench/xml8/report_{passk,shapes,chain,rl_flips}_p30g*.md`, `bench/lineage/matrix_p30g-s3_s1.jsonl`, `bench/gpu/p30g-c7-xml8-r53-s3`).** r53 = `p30g-c7-xml8-r53-s3` FAILS S1, S2 and S4, R4 at the edge; R3 and R6 PASS; NOT promoted. S1 the + row on the base's own pairs Raman 29.1 → 6.6, LIBS 57.6 → 38.4 (bars 40 / 68: a loss of 22 / 19); S2 the twins' stop 38.2 → 100 but the pairs' stop 5.9 → 46.1 (guard ≤ 5); S4 the absent pairs' Raman 9.3 → 0.3, the absent twins' stop 14.4 → 100 (the prior's +5 expected); R4 the elements fact −2.5, real k8·rel −4.3; R6 58.78 / 35.96 / 21.30 / 44.6 / 0.200; D the Raman two-phase chain 7.0 → 0.8 with 98.7 % of Raman two-phase rows stopped after one name, the LIBS chain level by cancellation (own pairs 56.1 → 36.9, absent 23.6 → 25.6), the real mixtures unchanged (3.8). THE MECHANISM: two shortcuts, not the band judgment — in the LIBS form the twin's elements line is the major's own set and the pair's the union, so the policy learned "no unexplained element → stop" (right on random pairs, +3.6; fatal on same-element pairs, 95–100 % stop, which are 39 % of the base's own probe pairs and 0.9 % of random ones; 88 % of the LIBS twins posed no band discrimination); in the Raman form, no elements line and a weak base second name (11 %) → a blanket stop at 98.6 %. The stops were learned by step 100 and the greedy slices, mixing the forms, hid the collapse (the held pairs −3 by cancellation). Not promoted; the lookup-checked chain (§30d canon) over p30b-s2a stays the deployment, p30e-s3 the record of the singles' prior; r53's endpoint kept (Q8 on file, the demo column). A third iteration PROPOSED, not registered (PROCEDURE §30g Result): LIBS twins from same-element pairs only or none (the code-side remainder rule covers the rest), no Raman twins until the Raman second name has mass (up-weight the Raman pair rows first, a + row Raman guard), unanimous groups out of the batch, repeat visits; `train_grpo` to log `by_cat` by form. Awaiting the operator's word; next is r54.
- **THE DRIVE 2026-11-08 (operator: "Go ahead and clean up the disc"; `cleanup_2026-11-08.py` in the session scratchpad, the 11-07 guard).** The 11-01 rule is exhausted on rockolmo: its remainder was 1.7 GB — the r52 OOM dir `_oom_p30e-c7-xml8-r52-s3_2245`, p23b r22's `_failed_start_20261021_2242` replay files, and the RL runs' 20 rotating `adapter-<step>` saves (p30e every 100, p30g every 200; each run's endpoint `adapter` kept as the graft's input, `final` + Q8 beside) — plus the 10-26 throughput smoke `~/tmp/tp_smoke_20261026_174548` (24.9 GB on /home; PROCEDURE §28 had it "the operator's to delete"). rockolmo 1.4 TB free, /home 261 GB; `registry.py check` ok (86). What rockolmo holds (775 GB under rock-olmo): finals 662 GB (52 `final_fp32` 288 GB, 18 `final_moments` 199 GB), the four kept checkpoints (88 GB), p24k's four weight snapshots (22 GB); moe_stream 886 GB (kept by ruling); corpora 440 GB; base models ~150 GB. **Beyond the rule — the operator's call, proposed, not acted on:** the moments of the 13 superseded held stage-2 arms (p23g/h, p26–p26f, p27b-s2, p28–p28e: 144 GB; keep p24c-s0, p27-s0, p27b-s1, p30-s2, p30b-s2); the pre-p26 lineages whole archived to oa-mirrors (TAKEN, below); on /home `~/.cache/uv` 41 GB (`uv cache prune`), `~/tmp/analysis/candle_demo` 5.6 GB, the HF `zero123plus` cache 5.2 GB. A stray tree a 11-05 one-off wrote into `dev/rock_olmo/` (a species→formula JSON saved under a path that was itself a formula) moved to `~/tmp/stray_2026-11-08/`. **ARCHIVED 11-08 08:33–11:01 (operator: "Archive the pre p26 lineages. We will hold off on the other suggestions for now."):** 29 dirs, 313.8 GB — the 24 p23/p24/p25 run dirs on rockolmo (p23-s1 with keep-7700, p24c-s0 with the banked checkpoint-1500 that p27b-s1 was annealed from, p24k's four weight snapshots, p23b-pool-order), p24d/e/g/h-s0 from `/home/lah-rb/rock-olmo-runs/`, and the p17 LoRA — moved to `oa-mirrors/rock_olmo_archive/models/` behind symlinks at the original paths (the p19–p22 pattern) by `~/tmp/archive_pre26_2026-11-08.py`: per dir rsync -a, a SHA-256 manifest from the SOURCE (`rock_olmo_archive/manifests/<name>.sha256`), every destination file fsync'd, dropped from the page cache and re-read from the platter against it (file set, dir set, byte totals compared), the original parked and a symlink put in its place; the 29 parked originals removed by `archive_pre26_delete_parked_2026-11-08.py` only after `registry.py check` (86 ok) and the alias symlinks resolved through the archive. SMR 38 → 32 MB/s effective, 148 min. `rock_olmo_archive/README.md` holds the layout and the restore steps; the drive must be mounted for those 29 registry paths, and a launch that inits from an archived endpoint reads it from the HDD. After: rockolmo 1.7 TB free, /home 291 GB, oa-mirrors 364 GB. The moments / `~/.cache/uv` / candle / HF items HELD by the operator.
- **§30h STAGE-3 BENCH 2026-11-08 11:47–12:08 (PROCEDURE §30h; `bench/grpo_speed/report_grpo_speed.md`; operator: "Per step this is by far the slowest stage and has not been looked at for optimization … we should run configuration benches to try to fully utilize the hardware setup" → "worth running in a smoke test").** r53's step ran every ~220-token prompt once PER SAMPLE in all three passes (the sampling prefill, the reference, the policy fwd+bwd) for ~4-token completions: 98 % of the FLOPs recomputed identical prompt activations eight times. `train_grpo.py --shared-prefill` (one prefill a prompt, the KV cache repeated for the group, an own decode loop = generate's sampling at top_k 0 / top_p 1) and `--grouped-logprobs` (the prompt once a group for ref and policy, the completions as one chunk against the cache); `rollout` / `update` factored, t_ref / t_pol and `by_form` (the §30g owed read) in train.jsonl. Exact: tiny-model tests to 1e-4 / rtol 1e-3 (`tests/test_train_grpo_fast.py`, +4), on the real bf16 model the LoRA gradient cosine 0.9998 / norm ratio 1.0000, lp mean |Δ| 0.35 %, greedy agreement 252 / 256. `bench_grpo.py` (r53's population and stream, 20 steps a variant, one process a variant after an OOM poisoned the context): A as run 17.42 s/step → C 13.70 → D 7.67 → **E 3.83 (4.5×; the epoch 12.8 → 2.8 h; peak 15.6 GiB)**; the defaults (B, micro 32) OOM alone on a 3090 (r52's step-1 OOM was theirs); micro above 8 groups OOMs or buys nothing; batch 32 saturates the card (prompts/h flat 32 → 128: 30.1k / 27.2k / 30.0k), so batch is a dynamics choice. **PROPOSED as stage 3's standard: `--shared-prefill --grouped-logprobs --micro 64 --gen-chunk 32` (flags off until ruled).** The two-card data-parallel split (~2×, both cards) is the next multiplier, not built. Awaiting the operator's word on the standard and on r54.
- **§30h RULED + §30i LAUNCHED 2026-11-08 12:41 (operator: "That looks well worth accepting as the default going forward. Let's go ahead and run the next set of tweeks that you proposed after the run finished up last night"; PROCEDURE §30h Ruling, §30i; `~/tmp/p30i_rl.sh`, log `~/tmp/p30i_rl.log`, training `~/tmp/train_p30i_rl.log`).** The §30h paths are train_grpo's DEFAULTS (shared prefill, grouped logprobs, micro 64, gen-chunk 32; `--no-shared-prefill` / `--no-grouped-logprobs` for a reader). r54 = `p30i-c7-xml8-r54-s3`: GRPO over the base's own pairs with §30g's four changes — LIBS-form twins from same-element pairs only (`--twin-pairs same-element --twin-forms gold`: 2,327 twins, 30,372 extra-element pairs skipped), no Raman-form twins and the Raman pair2 rows visited twice an epoch (`--raman-reps 2`; 41,317 pair2 entries over 23,302 pairs), unanimous groups out of the update with the batch topped up to 32 informative groups (`--drop-unanimous --topup 3`; ~85 prompts a step), two pair2 epochs (`--epochs 2`, a queue clock, ~2,000 steps); weights pair2 0.5 / xstop 0.15 / single_stop 0.2 / pair_stop 0.05 / triple 0.1; LoRA r32 over p30b-s2a, 8 × T=1, KL 0.04, lr 2e-5, cuda:1; ~6.5–7.5 s a step → ~4 h with the evals (13 slices of 384 every 100 steps incl. the form splits `pair2_raman` / `pair2_libs`), the readouts ~1.4 h → ALL DONE ≈ 18:00. Bars (PROCEDURE §30i): S1 Raman ≥ 40 / LIBS ≥ 68 with the Raman GUARD ≥ 29.1; S2 the covered twins' stop ≥ 55 with the pairs' stop ≤ 5 (`rl_coverage.py`, new); S2b the extra-element twins reported; S4 within 2; R3 ≥ 90; R4 within 2; R6 as before; D the Raman-only chain ≥ 5. `rl_flips.replay` walks train.jsonl's prompts a step (`step_counts`). `tests/test_train_grpo_r54.py` (5), `tests/test_rl_coverage.py` (2). The smoke `_smoke30i-rl` (3 steps: 82–91 prompts a step, 6.4–7.5 s, 7.2 GiB) deleted after its readout went into §30i. 55-min one-shot watcher chain. Next is r55.
- **§30i RESULT 2026-11-08 19:09 (PROCEDURE §30i "Result"; `bench/xml8/report_{passk,shapes,chain,rl_flips,coverage}_p30i*.md`; training 12:41–17:39, 1,720 steps = the pair2 clock at 2.0, 4 h 58 min; the readouts to 19:09).** r54 = `p30i-c7-xml8-r54-s3`: **S1 Raman PASS** (the + row on the base's own pairs 29.5 → 45.2, bar 40; the guard held; the absent Raman +1.3; the Raman chain alone on its own pairs 28 → 42, the Raman-only chain 7.0 → 9.4 = the no-collapse guard held) — the Raman lever (no Raman negative, the pair rows twice an epoch, 5.8 visits a pair) is the keeper; **S1 LIBS FAIL** (57.5 → 43.2, bar 68, below the base): the same-element pairs collapsed to the stop (right 39.0 → 1.7, greedy stop 42 → 98 %) — the covered-pair twins taught the stop as a CLASS rule (the pair class, not the bands), r53's shortcut in its other form; the extra-element twins' stop 14.5 → 99.7 untrained (the twin shape generalises) with the extra pairs' stop creeping to 10–15 %. **S2 FAIL on the guard** (covered twins 100, covered pairs' stop 98); S4 pairs PASS (+2.4 / +1.3), twins FAIL; **R3 FAIL** (87.2 < 90: with unanimous groups dropped the singles left the update once they agreed); **R4 FAIL at the edge** (the elements fact 89.6 → 84.4, the real k8 singles −4.2); R6 PASS (58.36 / 36.28 / 21.3 / 43.9 / 0.196). D: LIBS chain level 27.7, early stops 9.0 → 18.6 %, the real mixtures every phase 45.9 → 40.9. The trace: 96 prompts a step at the top-up cap in 1,680 of 1,720 steps for 22 kept groups on average (never 32), signal 0.39 → 0.23, 9.2 s a step. **NOT promoted**; the lookup-checked chain (§30d canon) over p30b-s2a stays the deployment; r54's endpoint kept (Q8, the demo column). **The twins are CLOSED** (the decision rule's last variant = none; the code-side remainder rule carries the stop). **r55 PROPOSED, not registered:** the same design minus the twins (no xstop; weights pair2 0.6 / single_stop 0.25 / pair_stop 0.05 / triple 0.1; raman-reps 2; drop-unanimous, topup 2–3; 2 epochs); bars S1 Raman ≥ 45 / LIBS ≥ 68 with no fall below 57.5, the pairs' stop ≤ 5, R3 ≥ 90, R4 within 2, R6, the Raman chain ≥ 7. Awaiting the operator's word; next is r55. The 8 adapters of r54 reclaimable under the 11-01 rule (the operator's call).
- **§30j LAUNCHED 2026-11-08 22:07 (operator: "Go ahead with the proposed r55 to round out the p30 series. Check in tomorrow and I think I have a direction to test for p31"; PROCEDURE §30j; `~/tmp/p30j_rl.sh`, log `~/tmp/p30j_rl.log`, training `~/tmp/train_p30j_rl.log`).** r55 = `p30j-c7-xml8-r55-s3`, the p30 series' last: r54's design minus the twins — no xstop (the twins CLOSED by §30i), weights pair2 0.6 / single_stop 0.25 (up for R3) / pair_stop 0.05 / triple 0.1, `--stream epoch --epochs 2 --raman-reps 2 --drop-unanimous --topup 3`, LoRA r32 over p30b-s2a, 8 × T=1, KL 0.04, lr 2e-5, the §30h standard, cuda:1; the eval slices less xstop, the probe twins kept as the stop prior's read. Expected ~720 steps an epoch at ~58 pair2 draws a step, ~1,450 steps in ~3.7 h with the evals, the readouts ~1.5 h → ALL DONE ≈ 03:20 11-09. The 2-step smoke `_smoke30j-rl` (82–87 prompts a step for 32 kept groups, 6–8 s) deleted. Bars (PROCEDURE §30j): S1 Raman ≥ 45 (hold r54's gain) / LIBS ≥ 68 with no fall below 57.5; S1b the pairs' greedy stop ≤ 5 in every class; S4 within 2, the probe twins' stop within +5 (no twin trained); R3 ≥ 90; R4 within 2; R6 as before; D the Raman-only chain ≥ 7. Decision rule: both pass → p30j is the chain's slot-2 model and the series closes with the RL recipe on the record; LIBS between 57.5 and 68 with Raman ≥ 45 → the sharpening is bounded by pass@8, the series closes with p30j as the best RL endpoint and the lever beyond is CPT (p31, the operator's direction). 55-min one-shot watcher chain overnight; the operator checks in tomorrow. Next is r56.
- **§30j RESULT 2026-11-09 08:23 (PROCEDURE §30j "Result"; `bench/xml8/report_{passk,shapes,chain,rl_flips,coverage}_p30j*.md`; training 22:07–02:24, 1,441 steps = the pair2 clock at 2.0, 4 h 17 min; the readouts to 03:47, the seed-1 chain rerun 08:08–08:23 after one HTTP 500 in 41k calls killed it — `probe_xml7.Server.one` now retries and stands in an empty completion, `tests/test_probe_server_retry.py`).** r55 = `p30j-c7-xml8-r55-s3`, the p30 series' last: **S1 PASS both forms** (the + row on the base's own pairs Raman 30.1 → 46.6, LIBS 58.2 → 69.2; bars 45 / 68); S1b the pairs' greedy stop FELL in every class (covered 42.4 → 30.5 — the ≤ 5 was mis-set, the base reads 42 there; extra 5.7 → 2.3; absent 1.9 → 0.4); **S4 PASS** (the absent pairs +5.4 / +2.2 — the first RL gain on pairs never seen; the probe twins' stop 14.4 → 6.8 with no twin trained); **R3 FAIL** (87.7 < 90; the unanimous singles leave the update, r54's cause); **R4 FAIL at the edge** (the elements fact 89.6 → 85.0, the real k8 singles −3.7, varied −2.5 — every RL endpoint of the series pays this); R6 PASS (58.52 / 35.98 / 21.32 / 44.2 / 0.193); D: the chain alone LIBS pairs 27.3 → 33.3, Raman-only 7.0 → 9.7 (guard ≥ 7 held), the real mixtures 3.8 → 7.7, early stops 9.0 → 12.8 (shapes 2.7 → 2.2); by class the LIBS chain on sampled pairs 57.6 → 66.5 with fewer-names 22 → 16, absent 23.6 → 29.4. Pass@8 itself rose on every pair (LIBS 50.9 → 54.9, Raman 16.8 → 21.4): mass created, not a reshuffle. The trace: 96 prompts a step at the cap in 1,339 of 1,441 steps for 24 kept groups; the held LIBS pairs' step-100 dip (−4) recovered — the dip is the pairs' own dynamics, not the twins'. **By the pre-registered rule NOT auto-promoted (R3, R4); by the deployment read the best model-side endpoint of the series — whether p30j becomes the chain's slot-2 model over p30b-s2a is the operator's call (the chain does not exercise the facts asks); the lookup-checked chain (§30d canon) is the deployment either way. THE P30 SERIES CLOSES**: the RL recipe on the record = pair rows only, the Raman rows twice an epoch, ~5 visits a pair, unanimous groups out, no stop negative; its limit = −4 to −5 on the elements fact and −3 to −4 on the real k8 singles in every RL endpoint, R3 at 87–88 whenever unanimous singles leave the update (a keep-them flag for p31's trainer). Next: p31, the operator's direction (CPT). r54's 8 and r55's 7 adapters reclaimable under the 11-01 rule (the operator's call). Next is r56.
- **§31 OPENED 2026-11-09: the first-phase predictor — the design-of-experiments read of the p26–p30 runs (operator: "This is a good spot to keep the p30 section … a strong first phase predictor that can eliminate the bands well on its own … perform a design of experiments analysis against the run data we have testing the simple form training factors (lines -> elements style) against first phase prediction success"; PROCEDURE §31; `doe_first_phase.py` → `bench/doe_first_phase/report_first_phase_doe.md`, `tests/test_doe_first_phase.py` (3)).** The p30 section CLOSED (p30j the best RL endpoint; the canon chain over p30b-s2a the deployment; p30j's promotion the operator's call). The response = the first species named on the mf2 seed-1 sets (the chain's first step, 6,884 samples; the matrix's `first` ask as the cross-check), the factors = the lineages' training-form levels, the method = paired contrasts (one lineage a format: no balanced design). FINDINGS: (1) the elements line AT THE SPECIES ASK is the LIBS factor, ~50 points on LIBS-bearing samples (raw lines in the lookups 0 → elements 67 on LIBS alone; xml7's one-field rows 80 → 38 on a LIBS single; xml8's elslot 34 → 90) — the READ row alone pays nothing; (2) the training rows' KEY DISTRIBUTION is the identification factor: the instrument floor (xml5+) cost 10–25 points on short keys that nothing since recovered (exact k6 singles 99 → 75–92, varied 65 → 42–54, real k8 55 → 34–48, real k4 47 → 16–29) — the identification rows must carry short keys (k 4–12) beside the floored lists; (3) token share: the per-band label rows (xml6) −13 on the identification index, the 2:1 multi-species inflation −5 (−11 on the pairs' first); (4) what raised it: more sort exposures a species (+17 k6, p28 → p28b), the anneal (+4 held → anneal; +8 → +10 over 100 → 2,599 steps at the general heads' cost); replay 12 → 30 null; RL +3 on the pairs' first, −2 on singles; (5) the wall: real k8 55–57 and varied 65 at best, the few-band minor named by no lineage. On the proposed `<assign id="1">▢</assign>` mask: xml6's per-band label (the nearest relative) sat at the majority floor and did not train latently; the mask removes the dilution but keeps the positional code (bit k ↔ band k) — a content-addressed variant (the assigned bands' positions written out) is as cheap and anchored to the band tokens; the two could be p31's one A/B. The base-recipe read: elements above the bands at every species ask, short keys beside the floored lists, the identification rows' share dominant (one assignment line a sample), more exposures, the standard anneal, replay 30 %, RL after if at all. Awaiting the operator's p31 design; next is r56.
- **§31 THE FORM RULED 2026-11-09 (operator: "I think it needs an attribute like content=\"bands\" … Take this version and drop 1 … we have tried something similar to 3 in the past … review the results that should be specified in PROCEDURE"; PROCEDURE §31 "The form, ruled" + "The record on writing a phase's bands out").** Two rows a step, the prediction line last: the name row = xml8's elslot / slot unchanged; the assign row, the name given, `<assign id="k" content="bands">▢</assign>` last, filled with one 0/1 a band in block order (`content` names the instrument's items; a LIBS assignment = `content="lines"`); code removes the 1-bands and re-renders the remainder for the next name row. Form 1 (the blank inside the block) DROPPED; form 3 (the bands written out) HELD. The record (form 3's relatives): xml2's implicit sort claimed every band at the first phase (proper subset 0.08–0.12; §26a–b); xml4/xml5's FILL wrote the first phase of a mixture 1–4 % exact against 79–82 on singles (the copy prior; §26f, §28); xml6's per-band labels 68.6 % vs 60.1 % all-ones, partition 2.3 %, the hop never trained latently (§28c); since xml7 no row marks bands — the chain's code-side bookkeeping through recalled lists reads bands right 20–24 % / partition < 1 % on two-phase blocks (canon 80 / 22 % pooled) while the remainder ask would name the second at 61–70 %. The knowledge name → bands exists (recall 81–93; fill-by-recall 0.76–0.79 given the name); the skill of marking a phase's bands out of a mixed block never rose above the copy prior. For the assign row: the name given (ruled), one line (no dilution), the bar = beat the all-ones floor (class-1 share 0.57–0.72) toward ≥ 0.85 a band; form 3 only as fill-by-recall in an A/B against the mask. Awaiting the operator's p31 design (the corpus, the bars); next is r56.
- **§31a p31 BUILT 2026-11-09 11:17–11:27, pre-registered, LAUNCHED 11:35 (operator 11:35: "This looks good, go ahead and launch."; the chain's smokes first, the registration after them; ALL DONE ≈ 05:00 11-10; the 55-min watcher chain) (operator: "let's take the p30-s2a's base recipe (no 30% recall boost for time savings, and no RL component on top for now) and just add the assignment component"; PROCEDURE §31a; `corpus_xml9.py`, `schema/xml9.rng`, `schema_check.py` (xml9, the digits counted against the bands), `probe_xml7.py --mode assign` + `--mode chain --assign model`, `tests/test_corpus_xml9.py` (5), `tests/test_probe_assign.py` (4); `~/tmp/p31_chain.sh` → `~/tmp/p31_readouts.sh`).** xml9 = xml8's rows unchanged + the assign row (one a phase of every observed sample, phase k over the remainder after phases 1..k−1, the names given, the 0/1 mask last; shared band → first owner; impurities 0; clean singles at 0.25). a9b (budget31) 834,925 rows = 180.2 M xml tokens (aeb 139.2): assign 201,274 rows = 41.0 M (22.8 %; mask 10.3 digits, zeros 34 %, all-ones rows 22.8 %); packaged (62/20/6/12) 74,736 blocks = 9,342 steps an epoch (aeb 7,225: +29 %); a9l (anneal31) 314,705 rows = 67.1 M, 25,349 blocks = 3,168 steps → the 1,000-step anneal `--epochs 0.31577`; every row valid. The recipe = p30-s2a's (r50), one variable: held one epoch of a9b at 2.13757e-5 from p27b-s1 + moments, replay 12 %, Liger / mb4 / eb2, then the standard anneal; no RL. Names `p31-c7-xml9-r56-s2` / `-s2a` (xml9 declared). Bars vs p30-s2a: A1 the assign row on gold prefixes per-band ≥ 0.85 at slot 1 (all-ones floor 0.57–0.72), ≥ 0.90 at slot 2 / singles, mask exact ≥ 0.30, parsed ≥ 0.99; A2 the chain with the model's assignment every phase LIBS ≥ 35 / Raman ≥ 10 / pooled ≥ 20 (27.3 / 7.0 / 14.8), partition ≥ 20 % (0.6), early stops ≤ 12; A3 the recall-check chain within 2; I1 the first species within 2 pooled (65.7), no set −3; I2 the stop / facts within 2; G GENERAL ≥ 57.0 / MMLU ≥ 36.0 / wikitext ≤ 22.3 / LAMBADA ≥ 41.0 / copy ≥ 0.15. ≈ 9,342 steps ≈ 11.7 h held + 1.3 h anneal + ~3 h readouts ≈ 16 h. Decision rule in §31a. r56 RUNNING since 11:35; next is r57.
- **§31a RESULT 2026-11-10 03:05 (PROCEDURE §31a "Result"; `bench/xml9/report_{assign_p31,chain_p31_assign,chain_p31_assign_fresh,chain_p31_pooled}.md`, `bench/xml8/report_{chain_p31_mf2,shapes_p31_mf2}.md`; held arm 11:40–23:06, anneal to 00:37, readouts to 02:26, a fresh-name chain variant 02:43–03:04; no fault).** r56 = `p31-c7-xml9-r56-s2a`: **A1 FAIL above the floor** — the assign row at slot 1 on two-phase blocks 81.0 % per band against 66.9 % all-ones (+14; xml6's labels +8.5), precision / recall 85.5 / 84.7, the whole mask exact 16.4 % (33 / 17 / 4.5 % at the minor's share 0.10 / 0.25 / 0.50; xml6's partition 2.3 %); slot 2 94.3 PASS; singles with impurities 84.7 (floor 80.2; bar 90) FAIL; parsed 100 %; p30-s2a's control 0.1 % — the first form of the hop to train latently, not yet an assignment. **A2 FAIL** — the ruled chain asks phase 2's name on the remainder with phase 1 declared, a row xml9 never trained (name rows only on the full block): early stops 67.9 %, every phase LIBS / Raman / pooled 6.6 / 3.2 / 4.7; asked as slot 1 on the remainder (fresh, `--assign-names fresh`, kept at ≥ 4 assigned bands) 19.5 / 6.7 / 11.9 with early stops 41.3 against the base's s1prose 28.5 / 7.4 / 15.4; the model's partition puts more bands right than the code-side recall check (44.0 vs 24.4 on two-phase, 52.8 vs 26.9 on singles; the whole partition on 42 % of singles vs 8 %) and less than the canon lists (62.2). **A3 FAIL** (s1prose −4.6 / −2.0). **I1 FAIL** — the first species −8.4 pooled (65.7 → 57.3; the sort mixtures −14.5, pairs −9, singles −6; 1,001 broken / 421 fixed; the clean key 74.7 → 63.3): the assign rows' token share was 22.8 % of the xml tokens, not §31's "~16 tokens" (every assign row carries the whole sample as its prompt) — §31's finding 3 replicated; not the steps (p30b, held 28 % longer, 66.4) and not fewer identification rows (a9b = aeb's within 0.1 %). I2 PASS (the stop on singles +4.0). **G FAIL** — GENERAL 57.31 PASS, copy 0.163 PASS, LAMBADA 40.2 / wikitext 23.47 (the 29 % longer held arm), full MMLU 33.15: fell IN the anneal from 36.07, and the annealed model answers "B" on 74.0 % of questions (held "D" 54.7 %, p30-s2a spread) — a letter-prior swing, not measured knowledge loss. **Not the base as built.** PROPOSED for the next build (the operator's word): the assign rows' share down by more than half (slot-1 rows of multi-phase samples only, the impurity singles small), the ruled chain's step 2 trained (the name row on the remainder with the earlier names declared), the identification rows' short keys (§31 finding 2); p31b (form 3 as fill-by-recall) on that plan as the A/B; cross-training after a base that holds I1. `_smoke31-s2` / `-s2a` reclaimable; the rotating checkpoints 9300 / 900 under the 11-01 rule. Next is r57, no launch without the go.
- **§31a DEMO 2026-11-10 (operator: "a demo script in the spirit of the others that shows examples of p31's trained behaviors and runs it through a full chain set"; `p31_demo/`, `p31-assign.html`, local only).** Findings (the bars, the token census, the general bench with the MMLU letters, the operator's §31 example written out), the assign row (by slot and share; per card the mask over the block coloured by the gold owners), names & the stop (the first species by set p30 vs p31), the read, the facts, and the chain — 49 of the RL base demo's 51 cards through three chains (assign fresh / declared / the recall check) step by step, live on p31-s2a's Q8 (38 s). `tests/test_p31_demo.py` (3). Rebuild: `./.venv/bin/python p31_demo/precompute.py --device 1 && python3 p31_demo/build_page.py`.
- **§31a ERRATUM 2026-11-10 09:40 (the operator on the demo's Hematite + Quartz card; PROCEDURE §31a "Erratum").** The assign chains held a later phase to the floor's PRIMARY four bands; the mf2 sets' minor floor is two, so 21.5 % of two-phase samples stopped with the first name and assignment right and one to three bands left (91 % of them answered a name when the stop was asked). `probe_xml7.ASSIGN_MIN` = the sets' `--minor-floor`; the six assign chains reran 09:02–09:37 (the first outputs kept as `*.min4.jsonl`). **Corrected A2, fresh: every phase LIBS / Raman / pooled 29.9 / 10.7 / 17.8** (the first read 19.5 / 6.7 / 11.9; p30-s2a's recall check 28.5 / 7.4 / 15.4; the canon lists 26.5 / 6.7 / 14.2), **early stops 5.7** (41.3), partition 4.7 %: still FAIL on LIBS, pooled and the partition, PASS on Raman and early stops — the best chain on file on every phase named, from a first name 8.5 points worse. The wall is the first name; the proposal's order sharpens (assign rows kept at a lower share, short keys; the remainder name row only for the declared form). The demo rebuilt on the corrected chains; its confirm step now says what the stop answered (the missed phase / a repeat / another species) and a floor stop is its own step.
- **§31a THE ASSIGN ROW BY PAIR CLASS 2026-11-10 (operator: "split between association pairs seen in training and random pair not seen in training"; PROCEDURE §31a last paragraph; `train_pairs.py`, `assign_by_pair.py`, `bench/xml9/report_assign_by_pair_p31.md`).** The trained pairs read back from the a9b / a9l shards (33,238 pairs; every probe association pair trained, 97 % of the random draws never shown together). Slot 1: association seen +21.4 lift / 31.2 % exact, random unseen +13.3 / 14.7 (88 % of A1's records) — the mask generalises to unseen pairs; with the rarer phase's exposure held level the gap closes, and the OLS gives trained +1.5, association +2.8, together +4.3 (+0.4 .. +8.1), the phase-1 species' exposure +3.7 per doubling, element overlap −11.3. The mask tracks the first phase's familiarity, not pair memory. No action owed; feeds the next build's choice (the operator's).
- **§31b p31b BUILT 2026-11-10, pre-registered, LAUNCHED 12:56 (operator: "Go ahead and launch p31b and we will address p31c after reviewing the results tomorrow morning."; gate OK 13:02:58; ALL DONE ≈ 05:00 11-11; chain log `~/tmp/p31b_chain.log`) (operator: "carry out p31b as planned to isolate the bit versus band copy question"; PROCEDURE §31b; `corpus_xml10.py`, `schema/xml10.rng`, `probe_xml7.py --assign-form bands`; `~/tmp/p31b_chain.sh` → `~/tmp/p31b_readouts.sh`).** r57 = `p31b-c7-xml10-r57-s2` / `-s2a`: p31's plan and recipe, the assign row's blank written as the bands (`<band>1 8 6</band>…`, block order) instead of the mask. a10b / a10l verified row for row against a9b / a9l (only the assign completions differ; written = marked); every row valid; a10b 9,876 steps an epoch (+5.7 %), the anneal `--epochs 0.29937`; the assign rows 10.6 % of the trained tokens (p31 3.5 %). Bars: B1 bands win at ≥ +3 per band or ≥ +5 exact at slot 1 (p31 81.0 / 16.4); I1 within 2 of p31's 57.3; ~16 h. §31a corrected the same day: its I1 reading used total tokens — by trained tokens the identification rows kept p30-s2a's weight (168 vs 173), so p31's −8.4 is interference from the assign objective. p31c (the operator: "adapting p27b's base") — the design is the operator's call, options in the 11-10 reply.
- **§31b RESULT 2026-11-11 04:59 (PROCEDURE §31b "Result"; `bench/xml9/report_{assign_p31b,chain_p31b_assign_fresh,chain_p31b_assign,assign_by_pair_p31b}.md`, `bench/xml8/report_{chain,shapes}_p31b_mf2.md`; held 13:00–01:06, anneal 01:25–02:37, no fault).** BANDS WIN B1: slot 1 per band 82.6 / exact 22.6 vs the mask's 80.9 / 16.3 (up in every case; the gain is found bands, own missed 14.8 → 11.2 %); I1 the first species 62.1 vs 57.3 (the mixtures recovered ~¾ of p31's loss; p30-s2a 65.7); the fresh assign chain 34.8 / 12.4 / 20.7 every phase LIBS / Raman / pooled (p31 29.9 / 10.7 / 17.8), partition 7.5 %, early stops 3.1 — A2's LIBS 0.2 short, the partition far short; G inside the bars, but full MMLU position-debiased 33.41 vs p31-s2a 38.19 (a real ~5-point loss). The written form is the assign form from here. **OPEN for the operator's review: p31c** (options A adapt p27b-s2 hot / B p27b's recipe + the assign row / C the no-training hybrid p27b-s2a names + p31b-s2a assigns); the chain's walls are the second name on the remainder (43.7 % asked and wrong) and the first name (33.6 % wrong) — corrected 11-11 09:00 (§31b Erratum: the demo's classifier read the end-of-chain leftover before the names kept; the first assignment leaves under two bands on only 1.5 %). Reclaimable: `_smoke31b-s2` / `-s2a`, rotating checkpoints. Next is r58; nothing launched.
- **§31c OPTION C DONE 2026-11-11 10:11 (operator: "lets start with C ... one where p27b sees the correct count in context and one where it sees nothing"; PROCEDURE §31c; `probe_hybrid.py`, `bench/xml9/report_hybrid_p31c.md`).** p27b-s2a names (xml4 lookup), p31b-s2a reads and assigns, the gold count stops every arm, 3 seeds: every phase named on two-phase samples 27.8 (no count) / 25.7 (count) / 20.6 (p31b naming itself); Raman pairs 29.2 vs 12.3; partition 12.6 vs 7.5; the second name after an exact first assignment 82.0 vs 45.7 (gold remainder 88.0 vs 55.6). The count: p27b changes 12–28 % of its names with it, mostly wrong for wrong, net −2.1 — read but not used (the lookup never trained it). The wall is now the first assignment: exact on 23 % of chains, takes 34.6 % of the other phase's bands, misses 11.9 % of its own; exact → the second name 82 %, both errors → 20 %. PROPOSED levers (the operator's call): a reference-band check on the claims (no training), the remainder at renormalised rel, assign rows weighted to close-chemistry contrasts. Nothing launched; next is r58.
- **§31c FOLLOW-UPS 2026-11-11 (PROCEDURE §31c, the paragraphs after the option-C result; `probe_hybrid.py` `--first-namer` / `--assign-first` / `--assign-form`).** The split chain (p30j names the first, p27b the rest, p31b assigns) 32.9 % every phase on two-phase samples, singles 57.4 (p27b naming both 27.8 / 69.7). Assign-first (no name) halves both lineages (p31b 20.6 → 10.8, p31 17.7 → 8.6): the name is the key; without it the groups sit at the intensity baseline. B1 reexamined: bands' edge over bits is recall only (own missed 11.2 vs 14.8 %), precision equal, bits calibrated; per band +1.8 (CI +1.3 .. +2.2); with the same names the chain is 27.8 (bands) vs 25.8 (bits) — a narrower call than "bands win", with the debiased-MMLU cost (33.4 vs 38.2) against the bands. **OPEN for the operator:** which form p31c carries, and the assignment lever (species → bands recall cross-training, a reference-band check in code, the namer chosen by the block). Nothing launched; next is r58.
- **§31d THE STAGED-EXPOSURE RUN PRICED 2026-11-11, PROPOSED not registered (operator: "the best lead we have found so far, even if it is expensive … price out the bands training run staging known minerals on 5k … 500"; PROCEDURE §31d).** §31c's lead: the whole mask is flat under ~500 training appearances of the phase-1 mineral and steep above (13 / 15 % → 44.5 / 66.0 % bits / bands at 2,000+; five minerals there, too few to call the top's shape). The dose run on p31b's recipe: flat-zone minerals staged to ten levels (500 … 5,000 held-corpus appearances) by added mixture samples at 1,400 xml tokens each; B (staged paired with staged) at 20 minerals a level = 256 k samples, 824 M tokens, 26.5 k steps, ~33 h held + 4.5 h (the prose pools cap the mix: xml 67 %); A (partners from the pool) 49 h; 10 a level 23 h but cannot resolve the top; slot-1-only rows ~22 h. Awaiting the operator's design call and go; r58.
- **§31d BUILT 2026-11-11 23:17–23:28, pre-registered, LAUNCHED 2026-11-12 00:22 (the baseline read landed 00:22; quarter 1 gate OK 00:29; quarters end ≈ 06:15 / 12:00 / 17:50 / 23:35, ALL DONE ≈ 04:45 11-13; chain log `~/tmp/p31d_chain.log`; operator: "I will leave it to you to launch and start a 55min watcher") (operator: "Go ahead with the resume and 25% rehearsal and saving the the quarter-point checkpoints. Keep replay low for now"; PROCEDURE §31d "built and pre-registered"; `corpus_staged.py`, `dose_probe.py`, `package_xml.py --exclude-used`, `probe_xml7.py --pairs-file`; `~/tmp/p31d_chain.sh` → `~/tmp/p31d_readouts.sh`).** r58 = `p31d-c7-xml10-r58-s2[-e025/-e050/-e075]` / `-s2a`: from p31b-s2's held endpoint, four quarters of `v7/stage2a10d_q1..4` (200 minerals, 20 to each of 500 … 5,000 appearances, 255,671 staged × staged mixtures; a 25 % rehearsal of a10b's samples without a staged mineral; prose p31b did not show, mix 72 / 14.5 / 1.4 / 12; 18,840 steps ≈ 23 h), each quarter's endpoint kept, then p31b's own anneal (p31b-s2a the control). The dose probe: 1,200 pairs (each staged mineral × six unstaged partners never trained with it) + 200 controls. Rules D1 (between minerals, annealed), D2 (within minerals, the quarter ends), D3 errors, C1 controls, N1 the first name, G recorded. `dose_report.py` written and tested (15c33950).
- **§31d RESULT 2026-11-13 04:47 (PROCEDURE §31d "Result"; `bench/xml10/report_dose_p31d.md`, `bench/xml9/report_{assign_p31d,chain_p31d_assign_fresh}.md`; the stage 11-12 00:27–23:44, 18,840 steps, the anneal to 01:15, the readouts to 04:47, no fault).** EXPOSURE IS THE LEVER: the staged minerals' whole mask at slot 1 went from ~20 % (p31b-s2a) to 59.7 % at the 500 level (≈300 added mixtures) and 80–88 % from 3,000 up; own bands missed 11 → 0.5–4 %, the other phase's claimed 31–43 → 3–11 %; the first name right on 97–100 % of mixtures a staged mineral leads (57–79). The registered rule reads UNDETERMINED at the top (top-half slope +2.3 a doubling, −12 .. +16); the within-mineral read (+18.6 a doubling; steep to ~1,200 appearances, level near 80 % past ~2,600) says flattening. Controls held and rose slightly (24.3 vs 20.3); standard reads: a staged mineral as phase 1 97.1 / 75.1 (81.0 / 19.3), the fresh chain 43.3 / 20.5 / 28.8 (34.8 / 12.4 / 20.7). **The cost:** GENERAL 56.5 → 50.9, wikitext 24.0 → 38.9, LAMBADA 38.3 → 29.1, debiased MMLU 33.4 → 30.4, the facts −4 / −7 — an experiment, not a candidate. **OPEN for the operator:** the next build (the exposure for every mineral — ~250 k staged × staged samples for +300 each — with the general loss designed out: replay 30 %, or the exposure built into the corpus from the start; the plateau's remainder = the chemistry contrast). Reclaimable: `_smoke31d-s2` / `-s2a`, rotating checkpoints; the quarter endpoints' moments (12 GB each) kept until the operator's word. Next is r59; nothing launched.
- **§31d DEMO + ERRATUM 2026-11-13 (operator: "Before progressing, can you write this into a demo similar to the others?"; `dev/rock_olmo/p31d_demo/`, `p31d-dose.html` local, built from the files on record with no model run; PROCEDURE §31d "Erratum" and "The demo").** Six tabs: findings, the dose between minerals, quarter by quarter, a card for each of the 200 staged minerals (800 probe mixtures with the seven checkpoints' written bands over the block), the name and the chain, the controls and the cost. Building it found three statements of the Result that the files do not support, corrected in the Erratum: (1) C1 is OUTSIDE the registered 3-point band, upward, on all three whole-mask reads (+4.0 / +4.5 / +4.4), so by the rule D1 is read against the controls — the gains are +35 … +64 net; (2) the anneal's xml validation loss is read on a different set (a10l's rows) from the stage's (a10b's): nothing "returned" — p31d-s2a ends 0.032 above p31b-s2a on the same rows, and the stage's quarter means on a10b's rows are 1.119 / 1.111 / 1.109 / 1.146 against p31b's 1.074; (3) the mean over the levels rises every quarter, 4 of the 40 level steps dip (at most −2.1). The dose reading is unchanged. `dose_report.py` split into `tables()` + `report()` (the report byte-identical). Still the operator's: the r59 build, the assign form, the smoke dirs / rotating checkpoints / quarter moments. Owed: the p31 demo's failure table rebuild.
- **§31d THE SPREAD INSIDE A LEVEL 2026-11-13 (operator: "make a plot that accounts for distribution and outliers in the mean below the current dot chart"; the demo's dose tab; PROCEDURE §31d "The spread inside a level").** A box-and-whisker chart under the dot chart (quartiles, median, Tukey's whiskers, the minerals beyond, the mean as a diamond) with its table. At the endpoint the mean is under the median at 9 of 10 levels (a ceiling and a low tail): from 3,000 appearances the medians run 81 – 92 against means of 80 – 88, so "level near 80 %" is the mean's place and part of the flattening is the ceiling; two minerals beyond the whiskers (Spiroffite, Amicite). At the control the reverse (floor, six high outliers). The registered reads (means) are unchanged.
- **§31e THE NEXT RUNS PRICED 2026-11-13, PROPOSED not registered (operator: flat 500 for all or a subset; the dose from scratch with the minerals re-dealt; "price a few versions … the value they hold and the order you would run them"; PROCEDURE §31e; `dose_sets.py`, `bench/xml10/report_dose_sets_p31d.md`).** From the files on record: the 3,500 spike is NOT distinguishable from the draw of twenty minerals (top half: permutation p 0.41 on the rate, 0.62 on the paired gain; 3,500 vs its neighbours +6.0 ± 3.4; its set effect +2.6, −3.0 .. +7.6); the one firm set effect is the 2,500 set (−8.0). Prices: (0) a staged × staged probe on today's weights (1,198 untrained pairs, 166 with both at 500) ≈ 1 h, no training; (1a) flat 500 for 400 / 800 minerals as a continuation 10 / 15.5 h; (1b) all 1,613 as a continuation 25.6 h (31 h at replay 30 %); (1c) all from scratch 36.4 h (43.3 h with replay to the pool); (2a) the dose re-dealt as a continuation 27.8 h; (2b) from scratch 38 – 45 h a run, 76 – 89 h for the crossover; (3) all at 500 from scratch with a dose spur (two sets at 1,500, two at 3,500) 41.6 / 47.9 h. ORDER PROPOSED: 0 → 1a (400) → 3 with replay to the pool; 2a only if the top of the range becomes a decision. THE OPERATOR'S CALL; nothing launched; next r59.
- **§31e APPROVED AND RUNNING 2026-11-13 (operator: "I like 1 and 2 for cost to value, so consider them approved"; PROCEDURE §31e "The probe and the flat subset run").** (0) THE PROBE launched 10:12:51 on both cards, no training: 1,198 untrained + 200 trained pairs of two of r58's staged minerals, assign + fresh chain on p31d-s2a and p31b-s2a (`~/tmp/p31e_probe.sh`, log `~/tmp/p31e_probe.log`, ends ≈ 11:20). (1a) r59 = `p31e-c7-xml10-r59-s2` / `-s2a` BUILT and PRE-REGISTERED, queued behind the probe (`~/tmp/p31e_chain.sh`, log `~/tmp/p31e_chain.log`): 400 minerals (r58's 200 + 200 new) each raised to 500 appearances, no probe pair trained, r58's recipe and mix, 4,523 steps ≈ 5.6 h held + p31b's anneal + readouts ≈ 10 h, ALL DONE ≈ 22:00; reads F1 – F5, C1, N1, G in `flat_report.py`. ALSO (no model run): `chain_lag.py` — the chain lags on the second name asked on 2 – 4 bands (the first assignment leaves a clean remainder 80 %, never under the floor; second name 44.5 % clean, 65.2 % when the follower is staged); and the operator's fewer-levels-more-minerals dose (500 / 1,250 / 2,500 / 3,500 / 5,000) priced: the better long option, ≈ 56 h as the dose arm of the from-scratch flat build.
- **§31e THE PROBE'S RESULT 2026-11-13 11:31 (PROCEDURE §31e "The probe's result"; `bench/xml10/report_flat_p31e.md`, `report_chain_lag_staged.md`).** On r58's weights, pairs of two staged minerals the stage never trained: (P1) the phase-1 mask does not move with the partner's exposure — a 500-level mineral 63.3 / 60.0 / 61.3 / 62.0 against partners at 500 / 1,000 / 1,500–2,500 / 3,000–5,000, 59.7 with an unstaged one; both at 500 vs unstaged partner +3.6 (−1.0 .. +8.3); (P2) NO bias toward the more exposed mineral (own missed 3.3 → 4.0, the partner's claimed 9.4 → 9.7 across the partner's level); (P3) THE CHAIN LIFTS when both are staged: every phase 53.6 % with both at 500 (42.0 one staged, 18.0 neither), ~70 % both at 1,000+, ~76 % both at 1,500+ — for the chain exposure keeps paying past 500; (P4) no pair memory. The flat build is de-risked; its flat LEVEL is now the choice (500: 36–43 h; 1,000: 59 h held). r59 started its smokes 11:31 and runs as approved, now the confirmation (F1 without higher-dose company, F5 on 200 new minerals).
- **§31e r61 = p31g-c7-xml10-r61-s2[-e025 / -e050 / -e075] / -s2a, THE LONG RUN — BUILT, PRE-REGISTERED, LAUNCHED 2026-11-14 18:09 (smokes OK 18:13; quarter 1 gate OK 18:15: rate 2.138e-05, p27b's moments loaded, Liger on; chain pid 1584477) (operator: "Build, register, launch" + the read and stop off, the dose arm, the two riders demoted, more element fact rows, "Bring replay up to the 30% used in the other stages"; PROCEDURE §31e "The long run"; `taper_levels.py`, `corpus_long.py`, `long_report.py`; chain `~/tmp/p31g_chain.sh`, log `~/tmp/p31g_chain.log`, readouts `~/tmp/p31g_readouts.sh`).** From p27b's hot stage-1 end, held 2.13757e-5 through four quarters of v7/stage2a10g (44,396 steps, 1,367 M tokens, xml 57.2 / paper 10.9 / other 1.9 / replay 29.9 %; about 54.7 h held, about 61 h in all, ALL DONE ≈ 2026-11-17 07:30), then p31b's 1,000-step anneal. The corpus: a10b's rows + 615,691 mixtures raising every mineral to its level in pairings (tier 1 3,500: 21 minerals + the 30 of the dose arm; tier 2 2,500: 69; tier 3 1,500: 140; then halving every 100 positions to a floor of 500), the read and stop rows off the added mixtures, r60's remainder rows, the species → elements fact rows once more a quarter; 8,187 probe pairs held back (none trained). Replay 30 % needed the stream extended by 65.6 M tokens (the pool was 369.1 M, not the 270 M priced). QUARTER GUARD: the chain HOLDS if GENERAL < 51.0 or wikitext > 34 at a quarter's end — AMENDED by the operator 21:30 before any quarter read ("resume the run if the tread has been a predictable long slow loss … only stopped if something drastic needs correction", a demo Tuesday 11-17 morning): `~/tmp/p31g_supervisor.sh` reads a hold with `long_guard.py` and resumes (`~/tmp/p31g_resume.sh`) unless the quarter was unsound (nan / inf, grad norm > 20, a replay-eval jump > 0.10 nats in one round), off trend (GENERAL drop > max(3, 1.5 × the mean a quarter so far) or wikitext rise > max(6, 1.5 × the mean)) or collapsed (GENERAL < 47 or wikitext > 45); failures are never relaunched by it. REGISTERED: L1 THE BUILD PAYS if the standard chain's every phase rises 8+ points over r60 in each form (64.1 / 34.0); D1 THE DOSE HOLDS if the lifted arm's whole first mask is 15+ points over its controls; E1 THE FACT ROWS PAY at 88 % recall on both probes (r60 79.9 / 78.4); G1 GENERAL ≥ 53.0 and wikitext ≤ 30.0; G2 singles; G3 the dropped rows (read, stop after two names within 1); G4 facts. OWED AFTER: the registered reads' write-up; cleanup by the 11-01 rule only on the operator's word; then the LoRA adaptor stage (the operator's direction, not designed).
- **§31e THE LONG RUN'S FLOOR AND TAPER, PRICED FROM THE SOURCES' OWN BINS 2026-11-14 — PROPOSED, nothing built, the operator's call (operator: "the mineral appearence min (500 or 1000) and the shape of the taper from 3.5k … Do these sources have any natural clusters or bins"; PROCEDURE §31e; scripts `~/tmp/scratchpad_89c0814e_2026-11-01/taper_{sources,price}.py`).** USGS production HAS tiers by order of magnitude (natural breaks fit 0.91 – 0.95): bulk ≥ 150 Mt / major 4 – 85 Mt / industrial 0.24 – 1.6 Mt / minor → C1 14, C2 53, C3 49, C4 46 minerals (three unit quirks corrected by hand: quartz, ilmenite + rutile, nitratine). The Handbook association mass has NONE in its body (a smooth heavy tail; quartz 368 and calcite 321 alone, pyrite 163) → doubling bins: ≥ 64 15 minerals, 32 – 63 40, 16 – 31 134; group mentions must be split among members (chlorapatite 105 → 45). A mineral takes the higher tier: tier 1 23 minerals, tier 2 68, tier 3 140, 1,435 at the floor. With the read and stop off, replay 12 % · to the pool: floor 500 + 3,500 / 2,500 / 1,500 = 501 k mixtures, 39.0 · 45.1 h (xml 70 · 61 %); floor 1,000 = 860 k, 54.6 · 58.8 h (75 · 70 %); every row 50.4 · 55.1 and 74.1 · 76.0 h; + 4.5 h. THE FLOOR IS THE COST: 67 – 87 % of the staged mixtures; the whole taper is 6 – 7 h, the step 500 → 1,000 is 14 – 16 h. Open: the floor, the taper's levels, the declared second name on the added pairings, a randomized dose arm (1.7 h), a hand pass over the 91 top names.
- **§31e THE FIRST NAME AGAINST THE NUMBER OF MINERALS MIXED — RESULT 2026-11-14 15:24 (operator: "Does the first name hold with a mix of 3,4 or 5 bands/elements sets mixed?"; PROCEDURE §31e + "Result"; `phase_scaling.py`, `tests/test_phase_scaling.py`, `bench/xml10/report_phase_scaling_p31f.md`).** Inference only, p31f-s2a Q8, 400 tuples of five minerals, a tuple's n-phase sample its first n, 18,400 samples, only the first name asked. **S1 THE FIRST NAME FALLS at 3 / 4 / 5 phases in both forms**: the leader twice each other mineral, 16 bands, the leader named first 73.2 → 53.0 → 39.0 → 25.0 Raman only and 81.5 → 59.0 → 43.8 → 31.5 with LIBS at 2 → 5 phases — about 16 points a mineral added, the same slope for staged leaders (about 30 points higher throughout) and unstaged. The failure is a mineral NOT in the sample (22 → 71 % Raman only), never the stop. With the leader held at 0.6 of the sample the Raman-only first name does not fall (64.2 → 71.8): the leader's share of the block holds it, not the count. With LIBS the same scheme falls 12 – 16 points and ends UNDER Raman only (62.0 vs 71.8 at five): the elements line of 10 – 14 elements is a cost of its own (the read exact 97 / 92 / 81 % at 3 / 4 / 5; with an exact read the same fall). Eight bands a phase (24 – 40) is level or worse. Equal shares: 9.8 / 17.0 % at five. The corpus trains 1 / 2 / 3 phases (208,532 / 76,167 / 7,988 rows), never 4 or 5: the untrained edge, measured. If 3+ minerals are in scope: the three-phase rows' mass and a first ask whose elements line is not the whole read — the operator's call, nothing built.
- **§31e THE PARTIAL FIRST ASSIGNMENT AND THE HEADLINE'S DELTA — RESULT 2026-11-14 14:05 (operator: "Can you test the likelyhood of the models ability to work with the partially correct masks as the likely delta in the headline?"; PROCEDURE §31e + "Result"; `mask_tolerance.py`, `tests/test_mask_tolerance.py`, `bench/xml9/report_mask_tolerance_p31f.md`).** Inference only, p31f-s2a Q8, the standard sets, every leader-first chain's second step asked again on three blocks (as assigned · whole mask · no mask), with LIBS / Raman only. Partial-mask chains (45.3 / 44.6 % of chains): the follower named and kept 68.5 · 88.6 · 22.3 / 24.6 · 71.7 · 0.0. **M1** the partial mask keeps 69.8 % of a whole mask's worth over none with LIBS = THE PARTIAL MASK WORKS; 34.3 % Raman only = KEEPS UNDER HALF. **M2** THE PARTIAL MASK MAKES MOST OF THE DELTA in both forms: of the delta's 38.6 / 13.6 points the partial chains bring 31.0 / 11.0, the masks' own doing 20.9 / 11.0 (10.1 / 0.0 would be named with no mask at all). **M3** THE ESTIMATE HOLDS: every first assignment whole takes the headline 64.1 → 74.6 (+10.5; the estimate +10.3) and 34.0 → 56.3 (+22.3; +20.8). Given a whole mask every class is named at the clean class's rate (87.8 – 90.7 with LIBS): the partial classes lose the mask's errors and nothing else. With no mask the Raman form names the leader again on 99.4 %. So the first assignment's worth to the naming chain is a measured ceiling by form (+10.5 with LIBS, +22.3 without), and the elements line is what lets the chain live with an imperfect mask.
- **§31e THE STEPS MULTIPLIED AGAINST THE CHAIN AS RUN 2026-11-14 (operator: "Taking the probabilities of success for each process of the chain, how closly does this approaximate the actual percent success when the chain is fully run?"; PROCEDURE §31e; `chain_product.py`, `tests/test_chain_product.py`, `bench/xml9/report_chain_product.md`; on file, no model run).** r60, the standard sets, with LIBS · Raman only: the leader first 76.1 · 77.0 × its assignment whole 38.2 · 38.9 × the second name right 88.0 · 68.2 × the second assignment whole 96.0 · 93.9 = **24.5 · 19.2**; the partition right 26.1 · 20.0 (the product's match: +0.1 … +3.6 over it across the 24 rows on file, mean +1.5); the readouts multiplied as independent 20.1 · 16.4 (the steps are positively correlated); **every phase named 64.1 · 34.0** — 2.6 × and 1.8 × the product, because naming survives an imperfect first assignment: with LIBS a clean remainder is named 88 %, one short or with leader's bands left in 81 %, one wrong both ways 62 % (Raman 68 / 41 / 18); of the 64.1 points 25.6 come by the exact path, 31.1 from a first assignment that was not whole, 7.1 from the other order. CORRECTION to the r60 result's "the wall is the first assignment": true for the partition and the Raman form; on the LIBS naming chain the first name (16.4 points lost) and the first assignment (16.0 lost, about 10 recoverable) are level.
- **§31e THE ELEMENTS LINE OF THE SECOND ASK — RESULT 2026-11-14 12:52 (operator: "Are the elements dropping between id requests able to come from the model?"; PROCEDURE §31e "The elements line of the second ask" + "Result"; `el_drop.py`, `tests/test_el_drop.py`, `bench/xml10/report_el_drop_p31f.md`).** YES, and it already does: in every chain on record the read is the model's, the first name's elements are the model's recall (the species → elements fact row), code subtracts; only the corpus's remainder rows show the references' line. The arms on p31f-s2a (5,711 clean LIBS remainders, the same block under four lines): the chain's line 85.4, the references' 88.5, the whole read undropped 67.3, no line 62.7. **E2 THE DROP PAYS** (+18.1, +15.2 … +21.3: of the line's +22.8 the subtraction is 18.1; the whole read is worth 4.6 and on the dose probe less than no line). **E1 A LOOKUP WOULD ADD TWO POINTS OR MORE** (+3.1, +2.4 … +3.8), nearly all of it in the 15 % of remainders where the model's recall left a leader's element in the line: there 74.2 against 91.3 with the right line (+17.1) and 67.3 with none. The line matters on short blocks (two bands left: 28.0 none / 48.0 whole read / 74.8 chain's / 78.8 references'; seven or more: no gain). On file: the read exact 99.4 – 99.9, the first name's elements recalled exactly 78 – 80 (87.6 on the standard sets; first written 80.5, a wrong comparison corrected the same day). At the chain's scale the drop carries 7 – 9 points of the LIBS chains' second names and a perfect line would add 1.2 – 1.5. LEVER: the species → elements fact row's mass in the next corpus (0.6 % of rows today), or the reference table's elements for the first name in deployment; not measured: the second assign row takes the same line.
- **r61 THE LEAN PAIRING WITHDRAWN AS PROPOSED 2026-11-14 (operator: "I don't see a path where they can be dropped permanently"; PROCEDURE §31e "The dropped rows, row by row").** On file, staged vs unstaged minerals in r59 / r60: the READ (98.6–99.3 %) and the STOP after two names (98.8–100 %) do not move with exposure → safe to leave off the ADDED pairings (A: 963 of 1,464 tokens); the FOLLOWER'S ASSIGNMENT does (98.4–99.0 % whole staged vs 87.7–88.2 unstaged) → keep; the DECLARED SECOND NAME does (49–52 vs 22–32) but only the declared / lookup-checked chains ask it → the operator's call (B: 728 tokens). From scratch at a floor of 1,000: every row 66.7–69.4 h at 74–77 % xml; A 49.7–54.5 h at 67–74 %; B 41.8–47.5 h at 63–71 %. Also: the stop after ONE phase is 4–6 points lower for staged minerals → singles need their share beside the pairings. r61 = the build with A (B on the operator's word), or a short run taking only the phase-2 assignment off. The operator's call.
- **r61 PROPOSED 2026-11-14, not built (operator: "break down what r61 looks like"; PROCEDURE §31e).** The LEAN PAIRING as a single variable on r60's setup: each staged mixture cut to its slot-1 name + phase-1 assign rows (503 of its 1,464 tokens; the slot-2 name, phase-2 assign, stop and read rows dropped), everything else as r60: ~2,430 steps, 3.0 h held, ~7 h in all. Reads against r60 within 3: the leader's mask, first name, the chains; and the dropped rows' skills (phase-2 assignment, stop, read, second name on a clean remainder). It decides the from-scratch build's size and mix: a floor of 1,000 pairings 66.7–69.4 h at 74–77 % xml with every row vs 34.2–40.8 h at 57–68 % lean (a floor of 500: 39–45 h vs 25–31 h). The operator's call.
- **DRIVE CLEANUP 2026-11-14 (operator: "Go ahead and clean up the drive"; the 11-01 rule with the 11-07 guard, `~/tmp/scratchpad_89c0814e_2026-11-01/cleanup_2026-11-14.py`).** Removed from rockolmo: the ten smoke dirs of p31 / p31b / p31d / p31e / p31f and the rotating checkpoint pairs of their thirteen run dirs — 36 paths, 1,156 GB, each run's `final` + `final_fp32` (+ `final_moments` for the held stages) verified first; rockolmo 285 GB → 1.5 TB free (61 % used). KEPT: every final*, every moments file (the r58 quarter endpoints' included), the Q8 files, p30-s2 `checkpoint-7225` and p30b-s2 `checkpoint-9246` (the RL bases'). `registry.py check` ok (101). The oa-mirrors drive is remounted and smartd disabled (the operator, 11-14). The rule is exhausted again; still HELD by the operator: the superseded held-stage moments, the /home caches.
- **§31e RESULT r60 2026-11-14 09:06 — p31f-c7-xml10-r60-s2 / -s2a DONE, no fault (PROCEDURE §31e "Result — r60"; `bench/xml10/report_rem_p31f.md`, `report_chain_lag_p31f.md`, `bench/xml9/report_{assign_p31f,chain_p31f_assign_fresh}.md`).** THE ROW PAYS: the second name on a clean remainder, a staged mineral leading an unstaged one, 38.9 → 78.0 (2 / 3 / 4 bands 64 / 73 / 77; Raman alone 68.6, LIBS 87.4) — as high for an unstaged follower as a staged one; chains: staged leads unstaged 33.0 → 62.9, both staged 55.8 → 64.7, neither 16.3 → 35.2; THE STANDARD mf2 CHAIN 26.3 → 43.9 pooled (LIBS 64.1, Raman 34.0; p31b 20.7) = the best on file. Guards: first name where a staged leads WITHIN 3; matrix first OUTSIDE 2 UPWARD (73.4 vs 63.8); singles' exact set OUTSIDE 3 UPWARD (63.1 vs 53.2); stop WITHIN 2; mask WITHIN 3; no MMLU flag; GENERAL 54.28 (r59 54.73). The xml validation loss ran above r59's with no read bearing a cost (the validation rows are of untrained minerals — unverified reading). PROPOSED: the row in every later corpus (~12 M tokens); re-price the exposure floor (both at 500 + the row ≈ 64–65 % chains); open = the row's dose, a first-step analog. Reclaimable on the operator's word: `_smoke31f-*`, rotating checkpoints. Next r61; nothing launches without the go.
- **§31e r60 = p31f-c7-xml10-r60-s2 / -s2a BUILT, PRE-REGISTERED, LAUNCHED 2026-11-13 night (operator: "Go ahead."; PROCEDURE §31e "The remainder name row").** THE FREE READ (`remainder_ceiling.py`, `bench/xml10/report_remainder_ceiling.md`): the remainder IS identifiable — the references determine the name on 77.5 % of Raman-alone remainders and 98.0 % with the elements (a lookup by the strongest bands 96.4 / 99.7 %; only the 2-band Raman remainder is short: 10 species fit), against the model's 31 / 58 %: the wall is the untrained row. r60 = r59's corpus + 64 remainder name rows for every one of the 1,666 minerals (`corpus_remainder.py`, `v7/stage2a10f_q1`: 106,624 rows, the chain's second-step prompt byte for byte, no probe pair drawn), r59's mix and settings, 5,057 steps ≈ 6.2 h + anneal + readouts ≈ 11 h; chain `~/tmp/p31f_chain.sh`, log `~/tmp/p31f_chain.log`. Registered (`rem_report.py`): R1 THE ROW PAYS if the second name on a clean remainder, a staged mineral leading an unstaged one, rises ≥ 10 over r59's 38.9; guards G1 first name, G2 over-naming / stop, G3 mask.
- **§31e THE NEXT ROUND, PROPOSED 2026-11-13 night (operator: "discuss where the evidence is pointing to get the next round started"; PROCEDURE §31e).** NEW FACT: no name row in a10b or the flat corpus shows a block under 4 bands (87 % show 8+) and no name is asked on a remainder block — yet the chain's second name is asked on ≤ 4 bands in 71 % of clean remainders (right 27–39 % for an unstaged follower). The chain's wall is an untrained row. PROPOSED r60 = r59's setup + the remainder name row for every mineral (single variable, ~10 h), after a free read of the identifiability ceiling; then the rows-per-pairing arm and the holding mix (facts at base share, replay); then the from-scratch build in kept quarters. The operator's call.
- **§31e RESULT 2026-11-13 21:35 — r59 = p31e-c7-xml10-r59-s2 / -s2a DONE, no fault (PROCEDURE §31e "Result"; `bench/xml10/report_flat_p31e.md`, `report_chain_lag_p31e.md`, `bench/xml9/report_{assign_p31e,chain_p31e_assign_fresh}.md`).** Flat 500 for 400 minerals: F1 whole masks 51.3 % on r58's minerals (control 19.8, paired +31.5) = REPRODUCED by the rule at the interval's edge, but r58's twenty 500-level minerals read −10.0 (−16.1 .. −3.3) against r58 → r58's curve over-reads a flat build; the 200 new minerals 55.8 / 56.8; F2 a staged partner +2.0 (no effect) / +3.4 (helps); F3 THE FLAT BUILD LIFTS THE CHAIN: every phase 55.8 % both staged vs 33.0 one staged (53.1 on the staged probe); C1 WITHIN 3 (+1.4); G no flag (GENERAL 54.73 vs 56.49, wikitext 28.3 vs 24.0, MMLU debiased 35.31 vs 33.41). TWO COSTS FOUND: the first name where an UNSTAGED mineral leads fell 4–8 points and its wrong names are staged minerals' 46 % of the time (control 17 %) — an exposure prior in the NAME; the facts fell 4.6 · 6.3 in a quarter-length stage (the fact rows were 0.6 % of the rows). Experiment, not a candidate. FOR THE BUILD: plan with the lower flat numbers (the operator's floor of 1,000 is strengthened), carry the fact rows at their base share and the general text, measure the naming prior if graded. Reclaimable on the operator's word: `_smoke31e-*`, rotating checkpoints. Next r60; nothing launches without the go.
- **§31e THE OPERATOR'S TENTATIVE TARGET PRICED 2026-11-13, PROPOSED (operator: "a min of 1000 pairings for minerals trained, and a gradient between 3.5k and 1k dependant on association pair mass and USGS commodity abundance"; PROCEDURE §31e).** Both inputs exist (the Handbook association graph: 1,319 minerals with associates, heavy-tailed; `common_species.py`: 163 commodity minerals). From scratch: every mineral at 1,000 pairings = 747 k samples, 66–69 h held; with the gradient on the top 100–300 minerals or by commodity weight 0.81–0.93 M samples, 70–80 h held (by association RANK it would be 1.6 M samples, ~120 h). THE BINDING CONSTRAINT IS THE MIX: 75–79 % xml with every prose and replay document used once (r58 lost GENERAL 5.6 at 72 %). Levers untested: replay from the OLMo unseen tail, fewer rows a staged sample, kept quarters with the general bench at each. Proposed shape: four kept quarters from scratch (quarter 2 = the 500-floor build), a randomized dose arm (30 at 500, 30 at 3,500), partner variety kept. Waits on r59 tonight; the operator's call; next r60.
