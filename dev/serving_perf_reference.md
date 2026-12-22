# LLMVP Serving-Substrate Performance Reference

**Measured 2026-07-20/21** · M1 Ultra 128 GB (`iogpu.wired_limit_mb=116000`) ·
gpt-oss-120b F16 · batched single-context engine (`decode_mode: "batched"`,
`kv_unified`, `swa_full`) · harness `dev/` keeper-adjacent
(`bench_matrix.py`, scratchpad session 1ba33a63; raw jsonl in that session's
`bench_out/`). Purpose: **experiment-design reference** — size worker budgets,
concurrency, and prompt loads so experiments never starve workers or wedge the
engine. Cross-checked against real-workload traces from the 2026-07-20
frozen-design ablation arms.

## 1. Decode throughput vs concurrency (256-tok gens, small prompts)

| streams N | aggregate tok/s | per-stream tok/s (med) | config |
|---|---|---|---|
| 1 | 55–56 | 56 | both |
| 2 | 65–67 | 38–40 | both |
| 3 | 76–79 | 27.5 | gameab (W=3) |
| 4 | 83 | 22.5 | swarm (W=6) |
| 6 | 89 | 17.3 | swarm (W=6) |

- Config-independent (same engine); per-stream divides.
  **Rule: per-stream decode ≈ 56/N + batching bonus.**

> **CORRECTION 2026-07-26 — "saturates toward ~90 tok/s" was WRONG.** That
> word was an extrapolation from N≤6, the only widths measured above. It does
> not saturate there; it keeps climbing, roughly TRIPLING by N=128. Measured
> end to end with `dev/swarm_performance/` (256-tok gens, small prompts, 2
> repeats, zero errors at every rung):
>
> | N | aggregate tok/s | per-stream | p50 latency |
> |---|---|---|---|
> | 1 | 50.3 | 50.4 | 5.1s |
> | 2 | 72.6 | 36.9 | 7.0s |
> | 4 | 94.4 | 23.9 | 10.8s |
> | 8 | 105.8 | 13.4 | 19.3s |
> | 16 | 136.1 | 8.6 | 30.0s |
> | 32 | 144.7 | 4.6 | 56.6s |
> | 48 | 173.0 | 3.6 | 71.0s |
> | **64** | **202.5** | **3.19** | 80.9s |
> | 96 | 232.4 | 2.5 | 105.5s |
> | 128 | **271.7** | 2.2 | 120.2s |
>
> **Batching gain 5.41x over single-stream, still rising at 128** — that is
> where the ladder stopped, not where the engine did. 128 is also the highest
> width tested for ALLOCATION; seats proved essentially free (128 x ~84 tokens
> is 2.7% of a 393k pool), so seat count is not the constraint. See the
> "practical ceiling" note below.
>
> This vindicates the `~200 at N=64` line in the swarm config headers, which
> had been uncited and which I incorrectly argued was a `per_instance_tps x N`
> artifact. There is NO artifact: `sum_of_rates` tracks true aggregate within
> 1-2% at every rung. That inflation mechanism is real only when N EXCEEDS
> available seats (queued requests get credited a decodeMs that never counted
> their wait) — it was never what produced the original figure.

### KV pool ceiling — measured, and the limit is 113 GB not 116 (2026-07-26)

**`sysctl iogpu.wired_limit_mb` = 113.** Several configs and docs assumed 116;
nobody had checked. Everything below is measured steady wired via
`dev/archive/memguard_boot_probe.sh`, with nothing else running:

| n_ctx | predicted | measured | under 113 | verdict |
|---|---|---|---|---|
| 393216 | 94.4 | **91.1** | 21.9 GB | the old production value — conservative by ~33% |
| **524288** | 104.0 | **100.6** | 12.4 GB | **production default** |
| 589824 | 108.7 | **105.2** | 7.8 GB | READY; batch-only (`gpt-oss-120b-a5-pool589824`) |
| 655360 | 113.7 | **109.9** | 3.1 GB | boots, leaves **0.8 GB free** — not viable |
| 720896 | ~118 | — | — | above the limit |

Marginal cost measured at **71.7 KB/token against 72.0 predicted** — the KV
model is exact. The −3.4 GB gap between predicted and measured is a fixed
offset at every rung, not drift, so the arithmetic predicts new rungs reliably
(655360 was called at 109.9 before the probe and measured 109.9).

**Boot-time wired is the steady cost for gpt-oss** (it wires KV essentially at
load), which makes this cheap to test — seconds per rung, no long fill needed.
That is NOT true of every model: mistral-medium pre-allocates and measures
*above* prediction, and gemma wires lazily and measured half of theory. Check
the direction per family before trusting a single rung.

**Why 524288 and not 655360.** Wired is not the only budget. At 655360 the box
reads 109.9 wired + 6.4 active + 8.6 inactive + 1.4 compressor = **127.1 of
128 GB, 0.8 GB free, with only the server running** — no room for the agent
process, Python, an editor, or a Docker VM. 589824 leaves 7.8 GB and is fine
for a dedicated batch run; 524288 leaves 12.4 GB and is the safe default.

**The old "BREACH" verdict on 524k was an artifact of the probe, not the box.**
The swarmclass ladder ran `memguard_boot_probe.sh` with its default 100 GB
ceiling; 524k measured 100.6 and was killed for missing by 0.6 GB against a
guard sitting 12 GB below the real limit. A conservative tripwire silently
became a capacity decision.

### Practical ceiling: cells, not seats (2026-07-26)

Seats are nearly free, so the binding constraint is the shared KV pool:

```
N_practical ≈ (n_ctx × 0.8) / (mean tokens per stream)
```

| workload | tokens/stream | N at 80% of 393k |
|---|---|---|
| tiny probe (this table) | ~84 | ~3,700 (hits LLAMA_MAX_SEQ 256 first) |
| swarm worker (5k read + 4k gen) | ~9,000 | **~35** |
| big rewrite (15k prompt + 8k gen) | ~23,000 | **~13** |

Three ceilings, in the order they bind: **pool cells** (the real one for
production work), **latency** (32→128 buys 1.88x aggregate for 2.1x p50), and
`LLAMA_MAX_SEQ = 256` (only reachable with trivially small streams).

Sizing rule: seats generous (64+), the swarm pool-fit gate does the actual
limiting from estimated context, and the latency budget picks the width.
- Real-workload anchor: flow calls decode at 51–58 tok/s single-stream;
  the 2026-07-20 swarm fan-outs achieved only **59–63 tok/s effective
  aggregate** (staggered short tasks + prefill interleave waste most of the
  batching gain).
- **n=symbols validation (2026-07-21, arm_swarm2, W=32/131k):** 21 symbols,
  pool-fit gate waved to 14 concurrent (est read 125k > 80% of pool) —
  **21/21 landed in 402 s, 1 retry, 28,485 tok (~71 tok/s effective)**.
  Self-annealing measured: early per-stream ~5–7 tok/s under full
  contention → late/big workers 10–26 tok/s as small symbols EOS'd and
  released (GameEngine ran the tail at 25.8 tok/s and generated 5,237 tok —
  28% over the removed 4,096 cap). Graph: dev/plot_swarm_perf.py on
  arm_swarm2/.agent/swarm_perf.jsonl.

## 2. Prefill throughput vs prompt size (single stream, actual tokens)

| prompt (actual tok) | prefill time | tok/s |
|---|---|---|
| ~14.6k (real trace) | 16.2 s | ~794 |
| ~48k | 81 s | ~590 |
| ~95k (gameab) | 244 s | ~390 |

- Smooth quadratic-ish degradation, no cliff — ~halves per doubling.
- **Concurrent prefill contention is real:** 6 × ~6k prompts arriving together
  prefill in 4–24.5 s each (roughly serialized; ~1k tok/s aggregate).
  Fan-outs with many mid-size prompts are prefill-dominated.

## 3. Context capacity — hard caps and the WEDGE ZONE

| edge | behavior |
|---|---|
| combined request tokens > `n_ctx` | **fail-fast** `ValueError: Combined prompt length (…) exceeds the model's context window` — clean, immediate |
| request fits `n_ctx` but **exceeds FREE pool cells** | **NO admission check — the request blocks indefinitely**, wedging the single shared context: every later request queues → seat-wait timeout after `backend_timeout` (180 s) → `All inference instances are busy (active=1, limit=W)`; clients time out; heals only on proactive context refresh (up to 30 min cadence) or config swap (force-evicts streams) |

Measured instance: a ~95k-token prompt on the swarm config (98,304 pool,
carrying ~residue from earlier phases) hung > 15 min and poisoned three
subsequent 6-stream bursts (all 18 requests died: 12 client timeouts @900 s,
6 busy-bounces @180 s). The *identical* prompt on gameab (131,072 pool, clean)
completed in 244 s. **This wedge is the production failure edge** — same
signature as the 2026-07-16 bossgame KV-exhaustion event (1,002 stream
evictions).

- `n_ctx` is the **shared** cell pool across all seats (`kv_unified`):
  budget the SUM of concurrent (prompt + generation) + resident overhead
  (pinned heads / static prefixes / session residue).
- Token estimation trap: char/4 underestimates number-dense text by ~1.49×
  (measured); code ~1.2–1.3×. Size prompts by *actual* tokens.
- `backend_timeout` (180 s) bounds **seat-queue wait**, not generation — long
  generations are never killed by it; queued requests behind a wedge are.

## 3b. Pool-beyond-trained-context: PROVEN (2026-07-21, ctx probe)

**The trained 131k window binds each SEQUENCE, not the pool.** On a 224k
shared pool (`gpt-oss-120b-a5-ctxprobe.yaml`, W=8; KV pre-allocated → wired
FLAT at ~80.3G regardless of load): needle retrieval + cross-position
arithmetic **17/17 perfect** across 1×50k / 4×25k / 2×50k / 6×25k /
**4×50k = 200k live cells (153% of the trained window)** — zero errors, no
wedge, no RoPE degradation. Pool sizing is a CONFIG-time capacity plan
(memory is paid at allocation), not a per-request risk.

Economics at depth (dev/ctx_decode_probe.py, rerunnable):
- Concurrent big prefills SERIALIZE (~1.2–1.4k tok/s on a clean context —
  faster than §2's residue-laden numbers): 4×50k total prefill ≈ 155 s ≈
  90% of the burst wall (169.5 s).
- Decode during the mixed phase is prefill-starved (1–3.5 tok/s while
  sibling prefills run); solo decode at 50k depth = **31 tok/s** (the depth
  penalty vs 56 shallow, now measured).
- Design rule for divide-and-conquer reads (diagnose swarm): keep the
  fan-out's generations SHORT (findings, ~150 tok — wall stays
  prefill-bound), and run long-form synthesis (merge/conclude) at SHALLOW
  context afterwards where decode is ~55 tok/s.
- **Session-resident interrogation at 200k (the production-cache mirror,
  both probes 2026-07-21):** turn-N prefill = 0.0s across 430+ turns (pay
  each slice once); clean concurrent decode at 4×50k occupancy =
  **12.5–12.8 tok/s/stream** (→26–28 as the fleet drains — pure depth×N
  composition, NO extra pool tax); sustained one-at-a-time interrogation
  runs **37→34 tok/s** with **1.1s median round-trips**. Recall from
  resident KV: **215/215 scored probes over a 12-min, 430-round
  coordinator-interrogates-3-workers session** (an early 2/4 wiggle
  blemish did not reproduce — one-off render artifact). Coordinator
  pattern (integrate→ask→answer) rehearsed live: sessions survived 70–215
  turns each, wired flat 80.4G. Deep tracers can be CONVERSATIONAL.

## 4. Worker-shape feasibility (the swarm fan-out workload)

| quantity | value |
|---|---|
| per-stream decode at N=6 | ~17 tok/s |
| time to emit 4,096 tok at N=6 | ~4 min |
| time to emit ~6.5k tok (big class + medium CoT) at N=6 | ~6.5 min |
| 6 × (6k prompt + 8k gen) peak pool draw | ~84k of 98,304 — tight but feasible |

`max_tokens` includes harmony CoT (`thinking_mode: medium` burns ~0.5–1.5k
before content — the model does not budget; it truncates).

## 5. Design rules for experiments

1. **Never set a generation budget below the largest expected artifact +
   2k CoT headroom.** The 2026-07-20 swarm/integrated runs starved workers at
   `worker_max_tokens=4096` while the largest symbol (GameEngine class) was
   ~4.9k tok of code alone → deterministic failure both runs; 2nd-largest
   (~2.8k) coin-flipped. 22/24 symbols ≤ 700 tok passed. Fan-out granularity
   of "one top-level symbol" makes a class the budget-critical unit.
2. **Budget the shared pool as a sum**, with actual-token sizing and resident
   overhead margin; keep peak concurrent draw ≤ ~80% of `n_ctx`.
3. **Do not admit any single request whose prompt approaches free-pool size**
   — it wedges, it doesn't fail. Until the engine gains an admission check,
   cap experiment prompts well below (n_ctx − expected residue).
4. **Schedule big generations at low concurrency.** N=6 divides decode to
   17 tok/s; a 6-min worker attempt is fine alone but multiplies across
   retries. Sort symbols by size; run the biggest first/least-concurrent.
5. **Prefill dominates mid-size fan-outs** — 21 × ~4k prompts costs more wall
   in prefill than decode. Shared-prefix prompt design (cache hits) matters
   more than worker count.
6. After any capacity-edge event, **bounce or swap the config** — stuck
   streams survive until a refresh; a swap force-evicts and heals in ~11 s
   (~42 s with drain).

## 6. What this exonerates / convicts in the 2026-07-20 swarm experiments

- **Convicted:** `worker_max_tokens=4096` (starved the two biggest symbols —
  rule 1); the integrated arm's reconcile-before-serial-fallback ordering
  (stub-masked the starved file, then the repair loop churned 86 diagnose
  calls on it); a contract-authored suicidal doctest (`>>> raise
  NotImplementedError`) that zeroed the doctest gate (0/7).
- **Exonerated:** the serving substrate at the actually-used loads (6×~1k
  gens, ~48k peak pool: all clean); `backend_timeout` (never fired in the
  arms); model capability (serial fallback wrote the 538-LOC engine fine).
- **Meaning:** the swarm-vs-integrated-vs-control quality/cost comparison was
  contaminated by starvation. Re-run with budgets per rule 1 before drawing
  paradigm conclusions.
- **Re-run verdict (2026-07-21, arm_swarm2, uncapped + widened config):**
  starvation eliminated — 21/21 symbols, 7/7 files, typecheck clean, no
  serial fallback. The artifact still does not boot: residual defects are
  pure cross-file SEMANTIC seam drift (loader reads `data/*.yaml`, files
  written top-level; `GameState.__init__` requires `flags`/`player` keys
  `load_world` never produces). The substrate and worker budgets are now
  exonerated end-to-end; what remains is the coordination-paradigm problem.
- **Data-boundary stack verdict (2026-07-21, arm_swarm3):** with the locus
  rule injected + contract/write-time gates live, the path seam is GONE
  (contracts parsed clean ×3, zero `data/` references in the artifact) and
  21/21 symbols landed again (3-for-3 since the uncap; gate waved 15-wide).
  The crash moved one level finer: transfer VALUE shape (engine iterates
  `world_data["rooms"]` as list; loader built a mapping). Seam progression
  across runs — file-not-found → missing top-level keys → value shape —
  each layer of upfront design removes a coarser seam class. NOTE: the
  frozen seed predates the design-prompt transfer-shape requirement, so
  that change is untested until a FRESH design_and_plan run.
- **FAIR ABLATION (2026-07-21, frozab2 — fresh design under the new prompt,
  control vs swarm from the same seed, blind Opus judge PINNED):** the
  design authored transfer contracts unprompted (load_world→GameEngine,
  parse_command→handle_input) and the swarm artifact BOOTED AND PLAYED for
  the first time — every contracted seam held. Verdict: **control 18/25 >
  swarm 9/25**, control 3.5× cheaper (13.1k vs 45.5k OUT), 4.8× faster
  (3m56s vs 18m44s). Swarm's residual defects are seams the design did NOT
  contract: CombatEngine.run returns {outcome,message} but the engine reads
  monster_defeated/damage_taken (an unauthored transfer dict), item type
  vocabulary 'potion' vs 'healing', raise-vs-catch error conventions.
  KEY FINDING: the boundary stack lifted the BATCH baseline too (old
  control 13 → new 18, zero crashes, working save/load) — upfront design
  hardening is paradigm-neutral; the fan-out's coordination penalty is
  paradigm-specific and reappears at whatever level the contracts don't
  reach (the specification-gap "irreducible penalty," now replicated
  in-house across 4 hardening generations). Single-context-scale verdict:
  batch wins every axis. Fan-out's remaining case = artifacts too large
  for one completion (untested regime).
- **Transfer-shape gate SHIPPED (2026-07-21):** deterministic
  producer→consumer dict-key agreement (`_transfer_shape_violations`) in the
  shared `run_batch_file_checks` — retroactively flags BOTH fair-ablation
  swarm defects with exact naming AND 4 latent seams in arm_swarm2's parser
  handoff, zero false positives across 7 historical artifacts. Cross-module
  typecheck (method/arity) generalized to the batch gate tail too — the
  seam class is paradigm-neutral (old-control's Player(**dict) crash).
