# HYBRID MEMORY — what recurrent models can cache, and how they run concurrently

**Assembled 2026-10-11** from the work of 2026-10-04 to 10-11 (OPEN_TASKS §25,
since closed and deleted; this chapter is its durable record). It is a companion
to three documents:
- `CORPUS.md`: mechanisms M1–M20 and the measurement ledger.
- `FEATURE_MATRIX.md`: strategies S1–S3. This chapter adds **S4**.
- `EXPERIMENT.md`: the pre-registered run whose GDN readings §2 revisits.

The corpus rules apply. Every number is tagged **[M]** measured, **[C]**
claim/design intent, or **[S]** superseded, and `CORPUS.md` §6 sets the
vocabulary.

Commits:
- `1d6da9b`, `52e57eb`: the op probe.
- `5b09db0`: the restricted profile.
- `cb76518`, `87c28f0`: bench configs and throughput.
- `eec286e`: production default.
- `1e82f56`: the thinking-level study.

Raw rows are in `dev/hybrid_probe_results/`.

---

## 1. The hybrids in the fleet

Here a *hybrid* is a model whose llama.cpp memory is `llama_memory_hybrid`. A
few layers keep an attention KV cache, and the rest keep a recurrent state: one
fixed-size cell per sequence. `llama_model_is_hybrid` decides this at load
(`llama_cpp_backend.py:_check_is_hybrid`). Two families run here:

| family | models | attention RoPE | `memory_can_shift()` | strategy (2026-10-11) |
|---|---|---|---|---|
| **GDN** (Gated DeltaNet) | qwen3.5-9b-3060 (box), qwen3.5-122b-a10, qwen3.6-27b, qwen3.6-35b-a3, qwen3.8-27b (staged) | IMROPE | **False** | box **S4** in production; the others S1, S4-eligible but unprobed [C] |
| **DeltaNet** | qwen3-next-80b-a3 / qwen3-next-coder-80b-a3 (Mac) | plain | True | Mac **S4** in production; the S2 resident pool config remains |

Per-sequence state at 619 tokens [M] (probe, `get_state_seq_size_ext`):

| model | recurrent part | full state |
|---|---|---|
| GDN 0.8B | 20 MB | 28 MB |
| GDN 9B | 53 MB | 73 MB |
| DeltaNet 80B | 79 MB | 94 MB |

The recurrent part is flat in context length. So every seq id reserved on a
hybrid costs a whole state, which is why S4 allocates no bands (§4).

---

## 2. What we believed before, and why it was wrong [S]

**The record, in order:**
- **2026-07-02 matrix** (`dev/archive/docs/CACHE_STATE.md:280-297`).
  - qwen3-next was measured resident-capable: append-only residency and
    whole-seq `seq_cp` forks were clean, and the needle was verified.
  - qwen3.6-27b was recorded as **"pure recurrent"**, and the gate forced it to
    full replay.
  - The doctrine read: "every non-pure-recurrent architecture supports the
    FULL resident stack".
- **2026-07-12.** The batched engine, validated on gpt-oss, refused every
  hybrid at load: "requires a plain-transformer model — hybrid/recurrent
  architectures cannot host N working sequences". Nothing had run its loop on a
  hybrid.
- **2026-07-30, cells RC2/RC3** (`EXPERIMENT.md` Block F, `FEATURE_MATRIX.md`
  §5.6).
  - qwen3.5-122b kept can_shift False even with swa_full and kv_unified forced
    on. This was read as "the recurrent component blocks seq ops regardless of
    SWA flags".
  - qwen3-next measured can_shift True and flat, so the claim was narrowed to
    "a GDN result, not a hybrid result".
- **2026-10-04.** A batched qwen3-next config was refused at load on the Mac and
  rolled back to a pool (`qwen3-next-80b-a3-pool.yaml` header).

**What the gate actually measured.** `memory_can_shift()` answers a K-SHIFT
question: can positions be moved with `seq_add`. It does not answer whether
sequence ops are safe. In `~/Repos/llama.cpp/src/`:
- `llama-memory-hybrid.cpp` `get_can_shift` returns the attention cache's
  answer alone ("Shifting is trivially supported for recurrent").
- `llama-memory-recurrent.cpp` `get_can_shift` is `true`.
- `llama-kv-cache.cpp` `get_can_shift` is false when `n_pos_per_embd() > 1`
  (MROPE/IMROPE, per `llama-hparams.cpp`) and for STEP35's per-layer RoPE dims.

So can_shift=False on the GDN qwens says that their attention positions are
multi-axis (IMROPE). It says nothing about forks, clears or streams. qwen3-next
passes because its attention uses plain RoPE. Passing the gate does not make
tail surgery safe on its recurrent half either (§3, §8).

**Two labels were wrong:**
1. **"pure recurrent" (qwen3.6).** qwen3.6 is a GDN hybrid like 3.5 and 3.8,
   and its config headers say so. No pure-recurrent model has run in this
   fleet.
2. **"GDN blocks the sequence ops".** §3 measured the opposite.

**What the July readings got right, and still stands.** Resident (S2) is
correctly refused on the GDN qwens. Its purge, strip and window are tail and
middle surgery, which recurrent state refuses or silently corrupts (§3). The
error was extending that refusal to concurrency.

---

## 3. The sequence-op semantics (op probe, 2026-10-11) [M]

Harness: `dev/hybrid_seq_ops_probe.py [removed 2026-12-13, last in 758bf24f]` on the llama-cpp-python fork 0.4.2, one
context, 8 sequences. The box and the Mac were borrowed for the GPU runs (lanes
to 0, LLMVP stopped with SIGTERM, both restored afterwards).

**Method rules (the reusable part):**
- **Never trust a return value.** A fresh single-sequence reference is
  teacher-forced through the op, and the logits are compared.
- **Measure the backend's own noise envelope first:**
  - **N0:** the same tokens under another prefill chunking.
  - **N1:** decoding beside an untouched neighbour sequence.

  The tolerance comes from that envelope, and it never widens past a baseline
  that breaks argmax.
- **Teacher-force the baselines too.** Two free-running greedy runs stop being
  comparable at their first near tie. On the 9B that read as a 34-logit "bug"
  until N0 was teacher-forced.
- **Run any single-step spike past the envelope out to 64 steps** before
  calling it damage.

| op | GDN 0.8B CPU | GDN 0.8B CUDA | GDN 9B CUDA (box prod.) | GDN 0.8B Metal | DeltaNet qwen3-next 80B Metal |
|---|---|---|---|---|---|
| noise envelope (N0 / N1) | 0.85 / 0.31 | 0.82 / 0.31 | 1.09 / 0.36 | 0.009 / 0.001 | 2.02 / 0.0005 |
| K streams in one batch per step | exact | noise | noise | noise | noise* |
| decode beside a chunked prefill | noise | noise | noise* | noise | noise |
| whole-seq fork into 3 seats, head untouched | noise | noise | noise | noise | noise |
| whole-seq clear + new prompt | noise | noise | noise | noise | noise |
| PARTIAL_ONLY rollback on seq 3 | EXACT | EXACT | EXACT | EXACT | EXACT |
| full seq state moved seq 1 → seq 5 | noise | noise | noise | noise | noise |
| tail rm `seq_rm(s, p, -1)` | refused | refused | refused | refused | refused |
| partial pin `seq_cp(a, b, 0, plen)` | WRONG 5.66 | WRONG 5.92 | WRONG 14.3 | WRONG 5.91 | WRONG 3.66 |
| front rm `seq_rm(s, 0, p)` | accepted | accepted | accepted | accepted | accepted |
| `seq_add` | ABORT | ABORT | ABORT | ABORT | returns (can_shift) |

(Max |Δlogit| against the reference; "noise" = inside the envelope with argmax
held.)

\* One stream showed a single-step spike over 1.5× the envelope. Run out to 64
steps it stayed flat (medians 0.2–0.4, no argmax flip, no growth): numeric
noise, not state damage.

**Reading.** Both families behave the same on CPU, CUDA and Metal:
- **Safe:**
  - N streams per step;
  - decode beside a chunked prefill;
  - whole-seq fork and clear;
  - whole-state moves between seq ids;
  - per-seq PARTIAL_ONLY rollback, which is exact.
- **Refused, safely: tail rm.** It returns False and leaves the cache untouched,
  because the hybrid tries the recurrent half first
  (`llama-memory-hybrid.cpp` `seq_rm`).
- **Accepted but silently wrong:**
  - partial pin: no state exists at `plen` to copy;
  - front rm.

  Every backend accepts both.
- **`seq_add`:** aborts the process on GDN. The shift is queued, and applying
  it hits llama.cpp's "does not support K-shift" abort (`llama-kv-cache.cpp`),
  because IMROPE can't shift. It returns normally on qwen3-next. It is semantically wrong on any recurrent
  state, which cannot forget the middle.

---

## 4. S4 — the restricted batched profile (`hybrid_batched`)

**Built in `5b09db0`.** `cache_strategy: hybrid_batched` expands to:
- `kv_unified: true`
- `resident_seq_cache: false` (so sessions full-replay)
- `model.hybrid_batched: true`

(Until 2026-12-11 it also set `decode_mode: batched` and `session_full_replay: true`; both keys were left with one
value when pool mode went and are refused by name.)

(`core/config.py:CACHE_STRATEGIES`.)

Validation at load:
- the flag requires kv_unified (batched is the only decode mode since
  2026-12-11, when pool mode was removed);
- it takes a DFlash drafter (since 2026-11-29; see the engine table);
- a hybrid without the flag still refuses batched;
- the flag on a non-hybrid is refused (`llama_cpp_backend.py`, initialize).

**The engine** (`inference/batched_engine.py`, `profile=CacheProfile(restricted=True, ...)`) [M]:

| engine op | full profile (S3) | hybrid profile (S4) |
|---|---|---|
| seat prepare (persona head fork) | whole-seq cp | same |
| seat release / clear | whole-seq rm | same |
| `purge_to` (degenerate turn) | tail rm | re-fork the head when the cut is the head boundary, else scrub the seat (the session replays) |
| KV-pressure rollback | tail rm | tail rm VERIFIED against `pos_max`. A refused or mismatched cut fails that stream alone and scrubs its seat |
| windowing | middle rm + `seq_add` | refused |
| head splice (reasoning swap) | front rm + cp | llama.cpp's refused. With `model.reasoning_head_swap` (2026-12-15): the STALE-BODY splice, `cp(head -> scratch, whole)` + `cp(seat -> scratch, head_len, end)` verified, then moved onto the seat (a seat with no body takes the head whole); one scratch sequence (`SeqMap.splice_scratch`); an approximation (dev/effort_line/HYBRID_CHECK.md §3; `inference/batched_engine.py`, HEAD SWAP ON THE RESTRICTED PROFILE) |
| flow pin | partial cp | refused |
| speculative drafts | tail rm on reject | recurrent state (since 2026-11-29): drafted only inside the rollback ring (`n_rs_seq`), every cut checked. Windowed caches without recurrent state (since 2026-12-09): no ring, every cut checked against the window the cache still holds |
| turn put-back (2026-12-14: a session turn on a model whose family drops earlier reasoning) | tail cut back to the turn's boundary (`SeqSlot.rollback_to`), no spare | the seat's whole sequence (recurrent state) or the window the boundary attends to (a windowed cache: a whole copy pinned every window cell the seat held, see `BatchedEngine._spare_from`) copied onto its spare sequence at the boundary, inside the turn (the prefill chunk stops there); the restore copies it back, after a tail cut to the boundary on a windowed cache; verified against `pos_max` (and, on a windowed cache, the window the next position attends to); a restore that does not verify scrubs the seat. One spare per seat, only on the primary and only for a drop family; refused beside a DFlash drafter until measured together |

Health reports `memory_profile`, `hybrid_refusals` and `hybrid_scrubs`, and for the turn put-back
`checkpoint_spares`, `checkpoint_captures`, `checkpoint_restores`, `checkpoint_restore_failures` and
`checkpoint_drops` (captures = restores + restore failures + drops + the ones armed). The boot line
"turn checkpoints: N spare sequence(s)" states what the spares cost: one recurrent state each, measured
on the default head's sequence (Qwen3.5-9B: 52,690,944 B by the header's arithmetic, the 53 MB
measured above), or one window of cells each.

**The backend** forces resident and can_shift off. It allocates no snapshot
or flow band, since each reserved seq would be a whole state, and a reasoning
band (one recurrent state per pinned level, and one for the splice scratch;
the boot line "reasoning band (restricted profile)" states the cost) only with
`model.reasoning_head_swap` (2026-12-15), which the config refuses where the
level does not live in the head (the GDN qwens) and the load refuses without
recurrent state or on a windowed attention cache (where the splice was never
measured). On a cache that keeps a stream per sequence (DeepSeek-V4.1's, since
2026-12-18) the key allocates no band and no scratch: a stateless request at
another thinking level reads that level's head with its own tokens, and a
session takes a new level's head under its body on the seat's spare, the body
coming above it by that cache's tail copy (the same two steps as the splice
here, the same stale body; a body shorter than the raw window replays
instead: `dev/moe_stream/ds41_port/README.md`, "A session changes level").

**Sessions.** The declared strategy is full replay, but a seat whose cells still
match the history APPENDS the next turn without re-prefill (`session_kv_matches`
reads the seat). Only a lost or scrubbed seat replays, by re-forking its head
(`restore_session_static` → `prepare_seat`). Replay on a batched seat had never
run before, because batched had implied resident. The first attempt used
`soft_reset`, which only rewinds the cursor, and produced a seq conflict. That
was fixed in the same commit.

**S4's column for the `FEATURE_MATRIX.md` §2 matrix:**

| feature | S4 hybrid batched |
|---|---|
| Memoryful session | ⚠️ flat while the seat holds; full replay after a scrub |
| Snapshot capture / fork | ❌ no band allocated (otherwise unexercised) |
| Stateless flow cache | ❌ refused (a flow pin is a partial cp) |
| Session flow-fork | ❌ (removed with pool mode, 2026-12-11) |
| Reasoning head-swap | ⚠️ with `model.reasoning_head_swap` (2026-12-15), for a head-dial hybrid (inkling): a turn-0 or stateless install is a whole fork (exact), a mid-session change the stale-body splice (approximate), a replay after a refresh or a failed check rebuilds on the installed head (exact). Not needed by gate families (refused at load there) |
| Earlier reasoning (the strip) | ✅ follows the family's template (2026-12-14): a family whose template drops it (`formats/<family>.yaml` `thinking.history: drop`) has each session turn put back to the template's form of its answer after the turn, thinking-off turns included, from the seat's spare (engine table); a keep family's turns stay as the model wrote them. `llmvp.py --session-history-gate` measures it per model (`llmvp/onboarding/session_history_gate.py`). Until 2026-12-14 prior turns' thinking stayed in the seat: the pool-mode strip and its turn rollback went on 2026-12-11 |
| Degenerate-turn purge | ✅ refork or scrub |
| Deep-session windowing | ❌ refused |
| Persona heads | ✅ (a whole-seq fork) |
| Speculative decoding | n-gram: removed (refused by name); DFlash with a rollback ring, see the engine table |
| Sampling overrides | ✅ as S3 (since 2026-12-11) |

**Verification.**
- `dev/hybrid_batched_e2e.py`, 0.8B on CPU [M] (its pool arm cannot run since
  pool mode was removed, 2026-12-11):
  - pool(1) == batched(1), token for token;
  - 3 concurrent identical streams are identical to each other (they differ
    from W=1 at a near tie, which is batch-composition noise);
  - two concurrent 3-turn sessions stay coherent;
  - 0 refusals, scrubs or seq conflicts.
- Unit tests: `llmvp/tests/test_hybrid_batched.py`. Its fake recurrent cache
  FAILS the test on any forbidden op.

---

## 5. Throughput (translate bench, 2026-10-11) [M]

The bench is the 34-chunk translate bench (`dev/bench_translate_models.py`, the
production translate path; report `dev/hybrid_probe_results/
translate_bench_report_20261011.txt`). Each host was borrowed and restarted on
its batched config:
- **box:** `qwen3.5-9b-3060-batched`, 4 seats, 65,536 shared;
- **Mac:** `qwen3-next-80b-a3-batched`, 8 seats, 262,144.

| host / model | single | pool (best) | batched x2 | batched x4 | batched x8 |
|---|---|---|---|---|---|
| box qwen3.5-9b (CUDA 3060) | 44.1 /h, 91% | 48.3 /h x2, 91% | 63.8 /h, 91% | **84.9 /h**, 85% | — |
| Mac qwen3-next 80B (Metal) | 60.3 /h, 82% | 80.9 /h x2, 88% (x4: 75.4) | 81.7 /h, 94% | 94.6 /h, 97% | **99.8 /h**, 94% |

(Chunks per hour, gate pass rate.)

**Single-stream parity.** Batched with one seat ran the same 12 chunks in 0.91×
(box) and 0.94× (Mac) of the old single-stream wall, with per-token time within
5%.

**Gate pass on the box at x4.** It lost two more chunks than single (85% vs
91%). That is inside the sampling noise of one 34-chunk pass at temperature 0.7.
The two chunks that failed only there (t007 echo, t009 table) passed on the
batched server's single stream, on seats the x4 and x2 runs had reused. So it
was not seat or fork state.

**Reading.** One context with N seats beat N contexts on both backends:
- the box nearly doubled, because its contexts had been VRAM-bound;
- the Mac gained 23% over its best pool;
- the pool's regression past x2 (Metal serialising separate contexts)
  disappeared.

**Not isolated:** the equal-split ubatch rule llama.cpp applies to recurrent
memory, i.e. the prefill tax beside decode streams. The bench measured net
throughput only.

---

## 6. Thinking levels on hybrids (2026-10-11) [M]

Harness: `dev/hybrid_think_swap_bench.py`, CPU, Qwen3.5-0.8B. Rows are in
`dev/hybrid_probe_results/think_swap_0p8b_cpu.jsonl`. Every earlier hybrid probe
and bench had run one level throughout; this was the first measured level swap.

### Gate families (qwen): the level lives in each turn's prefill

Qwen's level is the turn's assistant prefill: `<think>\n` (high) or the
pre-closed block (low). It swaps per turn with **no head work at all**.

The real backend ran two sessions alternating high and low over 4 turns, with
`thinking: per_request`. The base 9B config's `thinking: off` routes every
request to low, so nothing would swap.

| path | high turns | low turns | vs pool |
|---|---|---|---|
| pool | 95–299 thinking tokens | none | — |
| S4, sessions serial | identical | identical | **token for token**, every turn's count and KV size |
| S4, sessions concurrent | as expected | none; one turn ran to the 512 limit | diverged at a near tie |

The concurrent divergence was batch non-invariance, the probe's N1 class. Two
streams sharing a decode step change the floating-point summation order, and
that flipped a near tie between ending the turn and continuing: the same text,
then 512 tokens to `length`. Production samples at T > 0. **To compare state,
run serially.**

Prior turns' thinking stays in the session context on both paths. There is no
strip, and the KV grows by each turn's reasoning (2,095 → 2,484 tokens over 4
turns on the high-first session). (2026-10-11. Since 2026-12-14 a qwen 3.5
session puts each turn back to its template's form: §4's strip row.)

### Head-dial families: the level lives in the system block

These are families with a `Reasoning:` line, such as harmony and step-3.7. None
is a hybrid in this fleet. The study used heads padded to 416 tokens, with
tolerance 1.0 taken from N0/N1.

| method | result | cost |
|---|---|---|
| turn 0: fork a per-level head sequence | correct. Max \|Δlogit\| 0.97 / 1.02 against a monolithic prefill, argmax held everywhere; N0's head-then-suffix chunking alone reaches 0.69–0.85 | 0.07–0.11 ms, vs 874–910 ms to prefill the head |
| mid-session SPLICE (front rm of the head + whole cp of the other) | **silently wrong**, growing with history: 4.8 / 7.6 / 8.3 at 49 / 392 / 1,176 history tokens | 0.1 ms |
| mid-session REPLAY (clear, fork the other head, re-prefill the history) | correct: 0.94 / 0.58 / 0.67 | 117 / 828 / 2,734 ms, about 2.3 ms per history token on CPU |

After a splice, `pos_max` is the head's end: the conversation's recurrent state
is gone. llama.cpp only warns ("non-consecutive token position").

**Never splice a recurrent seat.** Per-level head sequences are the right design
for a head-dial hybrid. A mid-session switch then costs a replay, which S4's
replay sessions already know how to pay.

---

## 7. Production adoption (2026-10-11)

The operator approved it after §5 (`eec286e`):
- **Fleet catalog** (`agent/scheduler/fleet.py` CATALOG):
  - `qwen3.5-9b-3060-batched`: 4 streams, translate;
  - `qwen3-next-80b-a3-batched`: 8 streams, curate + translate.
  
  The single-stream entries stay for legacy derivations. The live mission's
  catalog was replaced by a fleet event, with remote limits box 4 and Mac 8.
- **Balancer priors** (`agent/scheduler/balancer.py` PRIORS), in characters
  per busy lane-hour:
  - translate: 34,000 (box batched) and 38,000 (Mac batched);
  - curate on the Mac batched: 0.5, the old unmeasured guess [C].

  §5's raw chars/h are pure translation, about 5.7× what the drain books per
  busy lane-hour. So the priors were scaled from the single-stream priors by
  the bench's per-lane ratios: 0.48 for the box at x4, 0.39 for the Mac at x4.
- **Transition tool** (`tools/transition_3060.py`): the box's translate profile
  and the Mac's review role swap to the batched configs.
- **First balancer decision after the restart: hold.**
  - The box stayed on OCR: swapping it to batched translate projected a 50.3 h
    makespan against 47.4 h.
  - The Mac stayed on muse: 61.3 h if swapped.

---

## 7b. The Mac's shared pool: 262k → 1M (2026-10-15) [M]

The batched config's `n_ctx` is the pool all seats share. At 262,144 it held ONE 120–180k-token curate
review at a time; a second was refused "Request cannot fit the KV pool". So four curate lanes on the Mac
queued behind each other, and the balancer's 4-lane plan for it was a fiction (its limit was set to 1).

Probe first: `api/main.py --probe-context qwen3-next-80b-a3-batched --probe-no-write` re-verified the
per-stream ceiling at 262,144, the trained range. Memory does not set it: the 262k rung decoded at 57.7 GB
peak wired, KV 24 KiB/token. A pool is a separate question: the probe's pool branch hunts the memory
ceiling (~2.7M cells, near 0.9 of physical), so the pool was validated directly at the size wanted.

`dev/mac_pool_streams_test.py`: real cut theses from the review queue, trimmed by the Mac's own tokenizer,
stateless completions (256 tokens out), on a 1,048,576-cell pool with `model_max_context: 262144`:

| run | prompt tokens | wall | prefill rate |
|---|---|---|---|
| one alone | 142,029 | 826 s | 172 tok/s |
| four at once | 469,932 | 1,411 s | **333 tok/s aggregate (1.94×)** |

- All four were admitted together, with no refusal and no error. The pool bottomed at 400,887 free cells.
- Preflight: 25.8 GB KV + 46.1 GB weights = 71.8 GB, against a 119.6 GB budget and the 116 GB wired limit.
- Four big reviews took 23.5 min together against ~45 min in turn.
- Results: `results/mac_pool_streams_20261015_105904.json`.

Adopted the same day: `qwen3-next-80b-a3-batched` runs a 1,048,576-cell pool, keeping its name so the fleet
catalog and lanes match, and the balancer's Mac curate limit went back to 4. This needs 96c924a (admission
sizes the pool from the allocation), which the Mac got in the 2026-10-15 sync.

## 8. Open

1. **S2 resident on qwen3-next has two unchecked recurrent ops.** This affects
   the `-coder` / `-80b-a3` resident pool configs.
   - The degenerate-turn purge checks the tail-rm refusal and closes the session
     (`core/session_manager.py` `_purge_resident`).
   - `strip_reasoning_replay` gates only on `memory_can_shift()`, which is True
     here, and does not check the refused rm.
   - `_window_resident_seq` does a middle rm + `seq_add` with no check.

   Neither fires on today's configs: qwen3-next is not a thinking family, its
   window is 262,144, and production runs S4. Gate both on `_is_hybrid` before
   S2 serves a thinking hybrid or a session past its window.
2. **The equal-split prefill tax** is unisolated (§5).
3. **The curate rate on `qwen3-next-80b-a3-batched`** is a 0.5 guess [C]. The
   balancer replaces it with a measurement once the Mac curates on it.
4. **S4 on the other GDN models** (122B, the two 3.6s, the staged 3.8-27B) is
   unprobed [C]. Run `dev/hybrid_seq_ops_probe.py [removed 2026-12-13, last in 758bf24f]` on the target before
   flipping one; it takes minutes.
5. **Exact mid-history purges.** A per-seat PARTIAL_ONLY checkpoint is exact
   (§3) and could make a mid-history `purge_to` exact instead of a scrub plus
   replay. It is not built. Production `hybrid_scrubs` will say whether scrubs
   are frequent enough to pay for it.
   - **2026-12-14:** the turn checkpoint is built for one position, the turn's
     boundary on a drop family (a whole-sequence copy onto a spare sequence, not
     PARTIAL_ONLY to host: design s-rollback Q1), and `purge_to` at that position
     restores it instead of scrubbing. Its exactness is the session-history gate's
     state arm. Other positions still scrub.
   - **2026-12-14, the gate on this box's cards**
     (`~/tmp/llmvp_onboarding/session_history_gate/*_20261214_224[23]*.json`):
     a capture and restore without generating left the next 64 greedy logits
     bit-identical (G2a) on qwen3.5-9b (hybrid), gemma-4-12b (windowed) and
     muse-glimmer (full profile). After three put-back turns, the session's next
     64 teacher-forced logits were bit-identical to a cold seat fed the same
     tokens in the same chunks on qwen3.5-9b and gemma-4-12b; so was the kept
     session of the keep control qwen3.8-27b (on each, two cold seats agree bit for
     bit).
   - **Muse (full profile: tensor split over both cards, DFlash, grafted heads),
     2026-12-14** (`~/tmp/test_audit/apply_work/t-gates/gpu/`: `muse_cut.py`,
     `full.json`, `states/`): the full profile's tail cut is EXACT. Three
     conversations, each with turn 1 cut back after 77-187 decoded tokens and later
     turns written over those positions; 471-500 teacher-forced positions each.
     With drafting off, the session after its put-backs is bit-identical to a cold
     seat that never decoded the cut tokens and to one that decoded them and cut
     them, and so is a session with no put-back at all. Read on the cache: the
     seat's positions (0-1956) and every layer's K and V bytes, in the base cache
     (13 layers) and the window cache (39), equal the never-decoded seat's; the
     serialized states differ only in their sequence ids.
     What the gate's first muse runs measured instead: the drafter, whose verify
     step decodes several rows in one batch (top-20 max |dlogit| 4.1-8.6, max KL
     0.013-0.049, argmax held, with or without a put-back), and at efforts
     100/0/100 the grafted heads (the session installs and splices a head per
     effort; a replica on the persona head reads top-20 4.9-6.6, max KL 0.18-0.24,
     one clear argmax flip). The state arm holds drafting off and repeats the
     session's head operations since; with them the 100/0/100 sessions are
     bit-identical too. For scale, the shape noise the server already mixes on this
     model, against the same history in one stream (argmax held at every clear
     margin): the session's turn chunks top-20 5.9-10.0, max KL 0.016-0.19;
     256-token chunks 5.5-8.5, KL 0.029-0.21; decoded beside another stream
     7.1-9.4, KL 0.022-0.077.
   - **gpt-oss-120b (harmony, the Mac: Metal, one seat, `swa_full`, grafted
     heads, no drafter), 2026-12-15** (`~/tmp/test_audit/apply_work/t-gates/mac/`:
     `oss_cut.py`, `full.json`): the tail cut is EXACT here too. Three conversations at
     each of the efforts 100/0/100, 100/100/100, 50/50/50 and 10/10/10, every
     turn but one cut back after 14-262 decoded tokens (the one already in the
     template's form dropped its checkpoint), 128 teacher-forced positions: the
     session after its put-backs is bit-identical to a cold seat that never decoded
     the cut tokens and to one that decoded them and cut them (each repeating the
     session's head install and splices), and so is a session with no put-back;
     every pair of cold seats agrees bit for bit. Read on the cache: the seat's
     serialized state (positions 0-2010, both halves of the iSWA cache, 78.5-78.9
     MB) is byte-identical to the never-decoded seat's and to the decode-and-cut
     seat's. What the gate's first run there failed on was its own reference: the
     one-stream prefill ran on the persona head (default_effort 10, harmony's
     "low") while the session's probe ran on "high" or "medium": top-20 max
     |dlogit| 14-25, max KL 4.2-14, the argmax moved at 11-26 of 108-119 clear
     positions. Under the probe's head the same stream reads 1.2-5.3, max KL
     0.009-0.11, argmax held; the history in 256-token chunks 0.3-5.4, KL up to
     0.07. The reference grafts the probe's head since (`one_stream_ops`).
6. **Head-dial hybrids:** per-level head sequences, never a splice (§6). There
   is nothing to build until such a family arrives.
   - **2026-12-04: two have arrived.**
     - **Qwen3.8:** its head is a partial switch; no sentence under an open gate thought on 4 of 8.
     - **Inkling 2 Mini:** a hybrid by llama.cpp's classification (a short convolution); its numeric effort line
       ends the head. Exact per-value heads from a pinned prefix cost 71 ms at a 2k head and 0.31 s at 16k, plus
       about 3.7 MiB of recurrent state per pinned value (`dev/effort_line/head_cost_probe/RESULTS.md`).
   - **The splice is now refused on hybrids in code** (`_splice_reasoning_head`, both paths, test
     `test_a_hybrid_never_splices_but_still_installs_at_turn_0`). Until then the single-context path never checked:
     a resident hybrid with `reasoning_head_swap` would have spliced. The head-follows-the-turn change of the same
     day made splices per turn.
   - The review behind it is `dev/effort_line/HYBRID_CHECK.md`. No hybrid config sets `reasoning_head_swap` today,
     on either machine.
