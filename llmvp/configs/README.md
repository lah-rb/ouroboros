# configs/

```
configs/
  <family>/                  one folder per WEIGHT SET (or post-trained flavours of one model)
    <family>.yaml            the family's base -- the config carrying the model's basic facts
    <family>-<variant>.yaml  servable variants, each `extends:` the base (or a nearer variant)
  <model>.yaml               a single-config model may still sit at the top level
  boss/              remote-provider entries (claude_cli, openai_compat)
  experiments/       variants that exist to answer a question
  archive/           retired; NEVER resolved and never listed
```

`boss/`, `experiments/` and `archive/` are KINDS and may hold family folders of
their own (`experiments/<family>/...`).

**Names.** File names stay the full names they always had, and a file stem must
be unique within a kind, so a folder is pure organisation. A config answers to:
- its stem, wherever its folder is: `qwen3-next-80b-a3-batched`;
- a path inside its kind, `.yaml` optional: `qwen3-next-80b-a3/qwen3-next-80b-a3-batched`;
- its family's name when it is the base, by convention: `qwen3-next-80b-a3`
  is `qwen3-next-80b-a3/qwen3-next-80b-a3.yaml`.

The same forms work in `active_config.txt`, `swapModel`, `extends:` and every
script. The served name is always the file stem, whichever form chose it.

A bare name resolves against root → `boss/` → `experiments/`, in that order.
Root shadows a variant that copied its name; a name present in **both**
`boss/` and `experiments/`, or two files with one stem in a kind, is a hard
error rather than a silent pick.

`archive/` is deliberately outside resolution. Retiring a config means it stops
answering to its name — otherwise "archived" is just another namespace.

## What lists vs what resolves

`swapModel` and the registry list **root + boss/** only. Experiments still
resolve by name (pointer file, scripts, an explicit swap) but stay out of the
menu; `OURO_LIST_EXPERIMENTS=1` opts them in for a session.

Boss entries are addressed per-request via the completion `model` field and
compose on top of whichever model is resident — they are never swap targets.

## extends:

An experiment carries only its **diff**:

```yaml
extends: laguna-s-2.1-apex

model:
  name: Laguna-S-2.1-APEX-think
  thinking: true
generation:
  logit_bias: {25: -100.0}
```

Boot logs what resolved, and you should read it rather than trust the file:

```
🧬 Config laguna-s-2.1-apex-think extends laguna-s-2.1-apex
   — overrides: model.name, model.thinking, generation.logit_bias
```

**Rules, and the reason for each:**

- **Chains, short ones** (2026-10-15). A config may extend one that extends
  another, up to `MAX_EXTENDS_DEPTH` (4) hops; a cycle is an error. `extends:`
  looks in the config's own folder first, so a family is self-contained. One
  level used to be the rule, so that "what is this config" never needed a
  graph walk; that question now has tools:

  ```
  api/main.py --explain-config NAME      # the chain, then every key and the file that set it
  api/main.py --export-config NAME       # the compiled config as YAML (no comments, no extends)
  api/main.py --export-config NAME --full   # validated, every default filled in
  ```

  Neither loads the active config, so they work when that is the broken one.

- **Key presence is the override signal, not value.** A key you write wins even
  when its value is `null`; a key you omit is inherited. So `null` means
  *reset to this field's default*.

  This matters because the schema encodes meaning in `None` and the meaning is
  **not uniform** — `temperature_floor: null` is disabled,
  `repetition_guard_enabled: null` is ENABLED, the rope/yarn fields mean "don't
  pass this to llama.cpp at all", `kv_preflight_gb: null` is the machine's own
  ceiling. A value-based merge could never take a field back to its default,
  and which behaviour you got instead would differ per field.

- **Sections merge; values replace.** `model:`, `generation:` and the other
  Pydantic sub-models merge key by key. Everything else replaces wholesale —
  including lists and dict-valued *fields* like `generation.logit_bias` and
  `personas`.

  Not a nicety: `laguna-s-2.1-apex` bans token 19 (`</think>`) via `logit_bias`
  because thinking is off there. A thinking variant that inherited that mapping
  key-by-key would silently ban the token it depends on.

- **`results:` and `notes:` are documentation**, stripped before validation.
  `Config` is `extra="forbid"` and stays that way; these are listed explicitly
  in `DOC_ONLY_KEYS`. Record what an experiment answered *with* the experiment —
  a config that has served its purpose should say so.

## Per-machine settings

The configs are SHARED between machines (this repo runs on a CUDA box and an
Apple Silicon box), but weights paths, device layouts and context ceilings
are properties of a HOST. Two mechanisms keep one tracked file honest on
both, and none of them edits a shared yaml; what differs beyond them is a
variant (below):

- **`active_config.txt`** (gitignored) — which config the server boots. Per
  machine by construction: it holds one line, a config's name, and where it is
  missing whatever would serve the machine's model refuses and says so
  (2026-12-29; no model is shipped, so none is assumed). Tracking it once cost
  three rebases in an afternoon.

- **`LLMVP_MODELS_ROOT`** — the models directory on THIS host. A `model.path`
  or `model.mmproj_path` that does not exist as written is re-rooted onto
  `$LLMVP_MODELS_ROOT/<basename>`; a path that resolves is never touched, so a
  correct config is never second-guessed. Applies on boot **and** on
  `loadModel`/`swapModel` (both go through the same loader since
  2026-09-06 — before that a hot-load read the raw yaml and died at the other
  machine's absolute path). The redirect is by BASENAME: keep the file names
  the yaml states, or symlink to them. Set it in the server's environment:

  ```
  cd llmvp && LLMVP_MODELS_ROOT=<models dir on this host> \
      [LD_LIBRARY_PATH=/home/lah-rb/cuda-libs   # CUDA hosts: the pinned cuBLAS] \
      setsid nohup .venv/bin/python api/main.py > ~/tmp/llmvp_launch_$(date +%Y%m%d-%H%M%S).log 2>&1 &
  ```

**Device layout and context are a variant, not an env var.** A model whose
base yaml describes one box's GPUs gets `<model>-<host>.yaml` with `extends:`
and ONLY the device keys (`main_gpu`, `split_mode`, `tensor_split`,
`vision_projector_device`, `vision_pool_size`) — see `paddle-ocr-vl-mac.yaml` —
and, when that machine runs another, its own `n_ctx`, measured there
(`--probe-context`). The `LLMVP_N_CTX` override that set n_ctx per host went
on 2026-12-20 (operator: "a work around before it became to define a new
config per machine").
Two rules: restate `model.name` to the variant's own stem (the vision path
reports `visionModel = model.name`, and a strict client refuses a mismatch for
any SECONDARY — the active primary is exempt, because a request addressed to
it cannot be answered by the wrong model and its inherited `model.name` may
legitimately differ from its stem, as `muse-glimmer-30b-cuda` does), and have
the client name the variant — a mission's `llmvp_domains["ocr"]`
carries `{"endpoint": ..., "model": "paddle-ocr-vl-mac"}` because a registry
name is host-local.

## Adding a config

A new **model** gets a folder named for its weight set, its base self-contained
in `<family>/<family>.yaml`. Compute its KV geometry from the
GGUF headers *before* choosing `n_ctx` — and note the preflight works in decimal
**GB**, not GiB; sizing a config in GiB is how a load gets refused for being ~7%
over a budget that looked right.

A new **experiment** goes in `experiments/` with `extends:` and the smallest
diff that expresses the question. Like any config, it states the reason for a
value that departs from a rule, beside the value: the folder is not an allowance
by itself (the operator, 2026-12-20). An experiment that has answered its question
moves to `archive/` with a dated `ARCHIVED` note at the top of the file.
