# vision_cost: what vision costs in memory, measured, every byte accounted

`measure_vision_cost.py` measures, on the machine it runs on, what the first vision request of one LLMVP config
allocates, and splits that into the parts llama.cpp and mtmd log. Since 2026-12-21 that is the batched path, the
only vision path (the private one went that day; the records of 2026-12-20 also hold its runs and llama.cpp's sizing
of its context, which the tool no longer makes). It was written for the operator's
question of 2026-12-20: "I would like to see measurements made today that declare the cost then I will want to full
account for that cost before proceeding. Most of these seem too expensive for the size of the adapters."

The measurements of 2026-12-20 on the rig, the 3060 and the Mac, with the accounting, are in `RESULTS_20261220.md`;
`summarize_records.py` prints any record's accounting.

It changes no config and no LLMVP code. It only points `llmvp/active_config.txt` at the config for the length of the
run. When it ends, the pointer is restored, or removed if there was none.

## What one run does

1. **Prices the config the governor's way.** It runs `core/resident_models.py` in a short-lived process before the
   boot. The functions are called, not reimplemented:
   - `vision_cost`;
   - `first_vision_by_device` per path: what the governor holds today, and the formula alone with the recorded
     figure set aside;
   - `need_by_device`.

   The process has to load the bundle to enumerate the cards, so it exits before the server starts.
2. **Boots the server the normal way.** It writes the pointer and runs `llmvp.py --backend`, then records the
   server's pid. Only that pid is ever signalled: SIGTERM, then SIGKILL after 60 s.
3. **Keeps every seat decoding text.** Each client thread asks for a long essay and sends again the moment one
   ends, on all but one seat, so the vision stream takes the last seat and every seat is decoding. The run then waits until the server's own memory is steady
   (five readings 2 s apart within 4 MiB, after at least 20 s) and records it.
4. **Sends vision requests at the largest image the model reads.** The default is a 4096 x 4096 PNG of printed text
   (stdlib-rendered, about 330 KB, far under `vision_max_image_bytes`). That is larger than every projector's pixel
   cap, so mtmd shrinks it to the projector's own maximum. The record keeps the encoded size (`image_inputs`) and the
   image tokens (`image_batches`).
   - The batched path, with no model named.
   - One request more than the projector copies the requests round-robin over (`vision_encoders`). So the last
     request should add nothing.
   - Memory is read 3 s after each response.
   - A request that does not answer within `--vision-timeout` (600 s) ends the run. The server is read as it
     stands (health, the cards' utilisation and power, its busiest threads) and stopped.
   - A request served by another handler is noted in the record. (Until 2026-12-21 that was a batched request
     that fell back to the private path; since then a failed request is an error, which ends the run.)
5. **Harvests every buffer the server log names**, for the boot and for each request's slice of the log:
   - model buffers;
   - the KV buffers of every llama context;
   - recurrent state;
   - compute and output buffers;
   - the tensor split's all-reduce staging;
   - the projector (clip) load size and the encoder's compute buffer reserved at warmup.
6. **Measures one projector copy alone,** in a process of its own, after the server has stopped. The text model is
   loaded vocab-only (no weights). A projector copy is made through LLMVP's own `MtmdEncoder`, with the config's
   device and token budget, and the test image is encoded twice. This gives what the server log cannot:
   - how far the encoder's compute buffer grows past its warmup reservation at the real image (ggml logs that
     reallocation only in debug builds);
   - the CUDA context's fixed cost.
7. **Writes one JSON record** to `<out-dir>/<stem>.json` and appends it to `<out-dir>/records.jsonl`. The server's
   log slice goes beside it as `<stem>.server.log`.

## Memory sources

| | Per-device delta taken on | Also recorded |
|---|---|---|
| CUDA (the rig, the 3060 box) | the server process's own use per card, `nvidia-smi --query-compute-apps` | each card's `memory.used` / `memory.total` (a desktop on card 0 moves by itself) |
| Metal (the Mac) | the process's `phys_footprint`, from `footprint -f bytes <pid>` (falls back to plain `footprint <pid>`) | `ps -o rss=`; wired pages from `vm_stat`; the GPU driver's "In use system memory" and "Alloc system memory" from `ioreg -r -d 1 -w 0 -c IOAccelerator`; LLMVP's health `memProcessRssMb` / `memSystemWiredMb` |

None of the Metal readers needs sudo. **The Metal path was written on the CUDA rig and has not been run on a Mac.**
Each reader keeps its raw output in the record (`raw.footprint`, `raw.vm_stat`), so a wrong parse can be redone from
the record. On unified memory every buffer is the same memory, so host buffers (CPU compute, output buffers,
`MTL0_Mapped` weights) count toward device `"0"` in the accounting.

## Running it

Run it from the `llmvp/` directory with the interpreter LLMVP runs on. Nothing else may use the GPU. On CUDA, the
tool refuses to boot when a card already uses more than 1,024 MiB, or when another process holds more than 512 MiB
(`--max-idle-mib`, `--max-app-mib`).

**The rig (2x 3090) and the 3060 box:**

```bash
cd ~/Repos/ouroboros/llmvp
export OURO_CUDA_LIBS=$HOME/cuda-libs/nvidia/cublas/lib:$HOME/cuda-libs/nvidia/cuda_runtime/lib
export LD_LIBRARY_PATH=$OURO_CUDA_LIBS
systemd-run --user --scope -q .venv/bin/python -u ../dev/vision_cost/measure_vision_cost.py paddle-ocr-vl-3060 \
    --vision-prompt "OCR:"
```

On the 3060 box, the configs with a projector and that machine's paths are:
- `gemma-4-12b-3060-vl`
- `qwen3.5-9b-3060-vl`
- `paddle-ocr-vl-3060` (with `--vision-prompt "OCR:"`)
- `ovis-ocr2-3060`

**The Mac** (zsh; give the checkout's code precedence over an editable install):

```bash
cd ~/Repos/ouroboros/llmvp
PYTHONPATH=$PWD .venv/bin/python -u ../dev/vision_cost/measure_vision_cost.py muse-glimmer-30b-mac
```

On the Mac, the configs with a projector and that machine's paths are:
- `muse-glimmer-30b-mac`
- `qwen3.8-27b` (thinking off: ask effort 0; the records of 2026-12-20 and 21 name `qwen3.8-27b-nothink`, archived
  2026-12-31)
- `qwen3.8-27b-batched`
- `qwen3.8-27b-vision`
- `paddle-ocr-vl-mac` (with `--vision-prompt "OCR:"`)

Run one config at a time. Each run takes a few minutes past the boot.

**Useful options:**
- `--out-dir DIR`: where the records go (default `dev/vision_cost/results_<host>_<date>/`).
- `--vision-prompt`: PaddleOCR answers "OCR:". A request that writes no tokens is noted in the record, because its
  generation step was not exercised.
- `--image-side`: the side of the square test image, 4096 by default. Raise it only for a projector whose pixel cap
  is above 16.7 megapixels.
- `--text-streams N`: cap the text load. `0` measures vision on an idle server. On the rig, a tensor-split config
  (`muse-glimmer-30b-cuda`, `qwen3.8-27b-cuda-translate`) stalled when a PRIVATE vision request ran while text
  decoded (2026-12-20); whether a batched request does on `qwen3.8-27b-cuda-translate` is not yet measured.
- `--paths batched`: measure only the named paths, in the config's order (batched is the only one since
  2026-12-21).
- `--vision-timeout S`: how long a vision request may take before the server is read as stalled (600 s).
- `--no-encoder`: skip the projector-alone measurement. (`--no-dry` and `--held-window` went with the private path's
  sizing, 2026-12-21.)
- `--python`: the interpreter that boots LLMVP, if it is not the one running the tool.

## Reading a record

- `governor`: the price as the governor computes it, all in bytes.
  - `vision_cost_bytes`: the projector copies (plus `per_tok x vision_n_ctx x vision_pool_size` in records made
    before 2026-12-21).
  - `governor_first_request_bytes`: per path, what the governor holds today. That is the recorded
    `vision_first_request_bytes` where there is one, else the formula.
  - `formula_first_request_bytes`: the formula with the recorded figure set aside. On the first path served it
    includes `UNMEASURED_ENCODER_BYTES` (1.5 GiB) per encoder.
  - `held_change` (records before 2026-12-21): the same at the held change's window.
- `adapter.file_mib`: the size of the `mmproj` file.
- `boot.components`: what the boot allocated, by device and kind (MiB).
- `paths.<path>.requests[i]`: each vision request, with:
  - `delta_vs_previous`: the measured delta from the previous reading. Keys are card indices; on CUDA,
    `card_used:<i>` is the card total.
  - `components`: what the request's log slice allocated, by device and kind.
  - `during`: peak memory and live engine streams while it ran.
- `paths.<path>.first`: the path's first request. It gives `measured_delta_mib` against `logged_mib` per device, and
  `unexplained_mib` (measured minus logged).
- `encoder_alone.deltas`: one projector copy alone, stage by stage:
  - the CUDA context;
  - the projector load (weights plus the warmup reservation);
  - the first encode at the test image (the growth past warmup);
  - a second encode, which should add nothing.
- `context_sizing` (records before 2026-12-21): llama.cpp's no-alloc sizing of one private context.
  - `<n_ctx>.contexts[0].kv_lines` and `.compute`: the KV total and the compute buffers.
  - `real_private_context`: what the server logged when it built one.

## Known limits

- **Tensor split.** llama.cpp logs a tensor-split ("Meta") buffer once, at its largest per-device part. The parser
  charges that size to every device of the split. With an even `tensor_split` this is each card's share.
- **Unlogged growth.** Release builds never log how far the encoder's compute buffer grows at encode time, nor the
  CUDA backend's scratch pool. Both land in `unexplained_mib`. `encoder_alone` measures the first directly.
- **One answer budget.** Vision answers are 64 tokens. Answer length does not move memory: a context's KV and
  compute buffer are reserved when it is built.
- **A stalled or crashed server.** Its record keeps the memory read at the stall, the log slice up to it and the
  evidence. Its `paths.<path>.first` deltas are only meaningful when the server was still alive at that reading.

## Results

`results_rig_20261220/vision_cost_rig_20261220.json` holds the rig's records of 2026-12-20, one entry per run. Each
entry has a label, how the run was made, and the record unchanged.
