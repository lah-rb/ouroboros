# Our own llama.cpp bindings for LLMVP (2026-12-01)

The operator (2026-12-01): "I think we should build out python bindings that can accommodate swapping out the
llama.cpp bin. This would allow us to control the pace of releases, try forks like the ik quant fork and this
streaming work would have a proper home." Decisions the same day: a C shim + ctypes; it lives in this repo; drop
n-gram speculation, the OpenAI-server chat handlers and the legacy pool-mode generate paths; order upstream
neutrality, then streaming, then ik_llama.cpp (an optional follow-up).

## Why a library swap alone does not work

The JamePeng fork LLMVP pins (`llama-cpp-python` 0.4.2 @ 528cf248) is stock upstream llama.cpp (b11372-1) plus
34k lines of Python: ctypes struct definitions of llama.h, and Python layers (`Llama`, `_internals`, sampling,
speculative engines, multimodal, chat formats). It has no C code of its own. ctypes struct layouts must match the
`llama.h` of whatever library is loaded:

- the streaming tree (`~/build/moe_stream/llama.cpp`) adds five `moe_stream_*` fields to `llama_model_params` and
  a tensor split mode, which the fork's definitions would silently misread;
- ik_llama.cpp's current `llama.h` keeps the older `llama_kv_cache_seq_*` names (no `llama_memory_*`), has no
  `llama_sampler_*` API and no flagged per-sequence state calls, and keeps mtmd under `examples/`.

## The design

1. **A C shim, `ouro_llama`** (`llmvp/ouro_llama/shim/`), with our own stable ABI, compiled against each tree:
   opaque handles; parameters as typed key/value settings (unknown keys are errors, so a misspelt option can never
   be swallowed the way `Llama(**kwargs)` swallowed two in the past); exactly the operations LLMVP uses; a
   capability bitmask (`ouro_caps`) found at compile time, so LLMVP gates features on what the loaded tree has
   rather than on version strings. One adapter source for upstream-family trees (ggml-org, the fork's pinned
   commit, the streaming tree), a second one later for ik_llama.cpp.
2. **A Python package, `ouro_llama`** (`llmvp/ouro_llama/`): ctypes over the shim only (one build serves Python 3.11
   here and 3.13 on the 3060 box), thin wrappers (Model, Context, Batch, Sampler, Mtmd), and ports of the fork pieces
   LLMVP uses. Port, don't wrap.
3. **Backends as bundles**: one directory per build (`~/llmvp_backends/<name>/`): the shim, that tree's
   `libllama` / `libggml*` / `libmtmd`, and `manifest.json` (tree, commit, patches, flags, CUDA arch, caps). An LLMVP
   config names its bundle. One backend per LLMVP process (two `libggml` copies in one process would collide), so
   MiMo runs as its own LLMVP process. The box builds the CUDA sm_86 bundles for both CUDA machines; the Mac builds
   its own Metal bundles. `dev/llama_bindings/build_bundle.py` builds a tree and its shim into a bundle.
4. **LLMVP migration** through the seam it has: `llmvp/inference/llama_compat.py` grows into the backend interface;
   the `Llama()` construction and the `._ctx` call sites move onto it; the fork stays selectable
   (`llama_backend: fork`) until the gates pass; test doubles in `llmvp/tests/conftest.py` follow.
5. **Gates, in order**:
   - a. neutrality: a bundle built from the fork's exact vendored commit with the fork's flags gives bit-identical
     logits and greedy text for every config family (`dev/llama_bindings/neutrality.py`);
   - b. the caching feature matrix (`dev/caching/FEATURE_MATRIX.md`), hybrid batched mode, vision (both paths; grep
     `private vision failed`), DFlash stats, swap and refresh;
   - c. a canary soak on each machine before the fleet switches.
6. **The streaming bundle and the Ouroboros test**: a bundle from the streaming tree (reproducible from the patch
   scripts in `dev/moe_stream/`); a MiMo config (tensor split, stream params, the env knobs); MiMo onboarded as a new
   format family; replay caching at first (its 60 SWA layers make `swa_full` too costly at 16 slots; measured
   separately); Ouroboros timeouts for ~100 s turns and its GPU lanes paused while MiMo holds both cards.

## What LLMVP used from the fork (2026-12-01; the contract `inventory.py` wrote to `CONTRACT.md`, both retired 2026-12-11)

About 30 llama C functions and 26 mtmd functions called directly; through the fork's internals 150 uses of
`._ctx` (memory rm / cp / add / pos_max / clear / can_shift, decode, logits, per-sequence state), `LlamaBatch`,
`LlamaTokenDataArray`; through its higher layers `Llama(...)` with ~25 options, tokenize / detokenize, `load_state`,
the sampling contexts, the callback sampler behind think-hold, `HybridCheckpointCache`, the speculative options
(DFlash; its hooks come from upstream's `src/llama-ext.h`), `llama_chat_format` for the vision handlers. 14 scripts
in `dev/` and `tests/` import the fork too.

## Milestones

| | milestone | done when |
|---|---|---|
| M1 | first vertical slice: shim (model, context, params, tokenize, batch, decode, logits, memory, state, metadata, logging, caps), Python package, bundle builder, a bundle from the fork's vendored commit | logits bit-identical to the fork on real models, memory ops agree |
| M2 | sampling (chain + callback sampler), mtmd, DFlash hooks, hybrid checkpoints in the shim and package | each against the fork on its own probe |
| M3 | LLMVP backend interface over `llama_compat.py`; call sites moved; `llama_backend: fork \| ouro` | LLMVP's tests pass on both |
| M4 | gates b and c on the box, the 3060 box, the Mac | the fleet runs on bundles |
| M5 | the streaming bundle, MiMo onboarded, an Ouroboros lane on it | a real Ouroboros task completes on MiMo |
| M6 | (optional) the ik_llama.cpp adapter | its probe passes on the capabilities it has |

Dropped (operator, 2026-12-01): n-gram speculation (`LlamaNGramMapDecoding`; off, net-negative), the OpenAI-server
chat handlers, the legacy pool-mode generate paths.

## Status

**M1 done (2026-12-01).** The pieces:

- the shim, `llmvp/ouro_llama/shim/` (`ouro_llama.h` the ABI, `ouro_llama.cpp` the upstream-family adapter,
  `CMakeLists.txt` finding functions / enum values / `llama-ext.h` in the tree's headers; struct fields by C++20
  `requires`, so a field a tree lacks is an "unsupported" option, not a build error);
- the package, `llmvp/ouro_llama/` (`_lib.py` loads one bundle per process and declares the signatures; `core.py`
  Model / Context / Batch with the fork's decode, tokenize, batch and checkpoint-invalidation semantics), under
  LLMVP's black gate; its tests in `llmvp/tests/test_ouro_llama.py` (the bundle checks in a subprocess);
- `build_bundle.py`; the first bundle `~/llmvp_backends/fork-b11372` (the fork's vendored commit cb7934c52 in a
  worktree at `~/build/ouro_trees/fork-b11372`, the fork's flags, gcc-13 + nvcc 12.4, sm_86; caps: memory, sampler,
  state-ext, llama-ext, tensor split, swa_full, kv_unified, n_rs_seq, load_mode).

**Gate (a) PASSED** (`neutrality.py`, run `~/tmp/llama_bindings/neutrality_20261201_m1/`). The fork's Python over the
bundle's libraries against ouro_llama over the same bundle, options copied field by field from the fork's own
params structs, on four families: Qwen2.5-7B (dense), Gemma-4-12B (iSWA, no swa_full), Qwen3.5-9B (hybrid
recurrent), muse-glimmer-30B (production: tensor split over both cards, swa_full + kv_unified, n_ctx 32,768). Every
logits row (8 prefill rows, 48 greedy steps, a two-sequence batch after `seq_cp`, a re-decode after `seq_rm`, a
decode after a per-sequence state save / wipe / restore), the tokens, the text, the state blob's hash and every
`pos_max` were byte-identical. The hybrid refuses a partial `seq_rm` on both sides, as it should.

The drift arm (the fork on its own installed 0.4.2 wheel: gcc 13.3 + nvcc 12.0, built 2026-10-10) was ALSO
byte-identical to the bundle (gcc 13.4 + nvcc 12.4) on all four, so the toolchain upgrade since the wheel changes
no numbers on these models. One harness note: the fork-on-bundle worker also maps the installed `libggml-cuda`
(the fork's `ggml_backend_load_all_from_path` opens it, finds no backend entry point, and it stays mapped
unregistered); the libllama check guards that the bundle's libraries did the work.

**M1b (2026-12-01, the operator's middle milestone): the latest upstream through the bindings.** Results in
RESULTS.md. Two changes to the shim came out of it:

- an `ouro_batch` is now the shim's own container; `ouro_decode` fills the context's `llama_batch_ext` and calls
  `llama_process` on trees that have them (upstream deprecated `llama_batch` / `llama_decode` for them; the pinned
  tree has both), else hands llama.cpp a `llama_batch` view (cap `batch_ext` says which). `ouro_batch_raw` is
  gone (unreleased, so the ABI stays 1). The pinned bundle rebuilt this way still passes gate (a) on all four;
  the `llama_batch` view path is compiled only for trees without `llama_process` and is untested until one is built;
- upstream's MoE expert cache options (`moe_cache_size`, `moe_cache_cpu_share`) are context options.

`neutrality.py` now reads a frozen prompt (`neutrality_prompt.txt`, PLAN.md as M1 ran it) and has `--against`
(another bundle through ouro alone, with an earlier run's options, options the tree lacks dropped and recorded).

**M2 done (2026-12-01).** Sampling (the fork's sampling context ported step for step, with the callback sampler),
linked contexts for drafters, libmtmd, and the turn-checkpoint state calls, each byte-identical to the fork on its
own probe (`m2_probe.py`), and each running unchanged on upstream. Results, the XTC memory bug the fork has, and
what was deliberately carried or left out: RESULTS.md.

**M3 done (2026-12-01).** `model.llama_backend: fork | ouro`; the seam in `inference/llama_compat.py`; the
compat Llama in `ouro_llama/compat.py`; DFlash and batched vision on ouro. LLMVP's own backend gives identical
output on both bindings (production muse and the hybrid batched config), the real server serves on ouro, and LLMVP
runs on the latest upstream through it. Pool configs and the dedicated vision path stay on the fork. RESULTS.md.

**Next: M4**: gates b and c (the caching feature matrix, hybrid batched, vision, DFlash stats, swap and refresh;
a canary soak) on the box, the 3060 box (the box's sm_86 bundle serves it: the shim is ctypes, so one build serves
its Python 3.13) and the Mac (a Metal bundle built there). M3b (the dedicated vision path on ouro) and M3c (32 of 36 pool
configs migrated to batched; gemma-4-12b-3060, deepseek-v4-flash and step37 stay on pool with the reason in the
file) are done: RESULTS.md. Open for the operator: the gemma-3060 path (a windowed batched profile, or a much
smaller n_ctx), paddle's A/B (handler vs private vision), and the non-causal image cap (llama.cpp's image_max_tokens
= n_ubatch, or a larger n_ubatch).

**The default (2026-12-09; operator: "get everyone using ouro_llama as the default").** `model.llama_backend`
defaults to `auto`: ouro wherever ouro serves the config, the fork for pool mode and the handler vision path. A
config that names no bundle takes the machine's default (`~/llmvp_backends/default`, a symlink). A DFlash2 selector
drafter runs on ouro. The Mac has a Metal bundle at the fork 0.4.8's commit (`fork-b12625`); gates (a) and (b)
passed there on seven families and four serving configs. RESULTS.md, "ouro_llama becomes the default binding".
Left: the Mac pulls the change (its checkout is the operator's); the fork stays a dependency for pool configs,
the gates and the tests that import it.

**The fork is retired (2026-12-11; owner: "fork drop as recommended").** Pool decode mode went first (the fork-drop
plan's stage 3), then the fork binding itself (stage 4): LLMVP imports `llama_cpp` nowhere (a source scan and the
suite's runtime guard both fail on it), `model.llama_backend` takes `auto | ouro` (`fork` is refused at load with one
dated line, as are `vision_path: handler`, `vision_handler` and `ctx_checkpoints`), and the dedicated vision path is
the renderer-driven private path only. The gates no longer need a second binding: gate (a') is `llmvp.py
--ppl-gate` and `--stream-gate` (ouro against the tree's own tools) plus `neutrality.py` (ouro alone: determinism
and memory-op self-consistency; `--against` another bundle); gate (b') is `llmvp.py --parity --bundle NEW
--against-bundle TRUSTED` (byte-identical on one tree, functional across trees); gate (c) is unchanged.
`m2_probe.py`, `inventory.py` and `CONTRACT.md` are retired (their records are this file and RESULTS.md).
RESULTS.md, "The fork leaves LLMVP". Stage 5 (the same day) dropped `llama-cpp-python` from `llmvp/pyproject.toml`,
the lock and the box's venv; the Mac's and the 3060's venvs still hold it, unused, until each is updated.

