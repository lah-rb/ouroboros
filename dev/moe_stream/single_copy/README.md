# One copy of a streamed model: the experts in the pack, the rest in a trunk (2026-12-22)

The operator, for Kimi K3.1 Pro (a 1,509 GB GGUF): "Lets build out the single copy option on the compressing script as I think the price is right for this particular task."

- **Tool:** `llmvp.py --single-copy pack | convert | check` (`llmvp/onboarding/single_copy.py`; its docstring is the manual). `convert --free` deletes a model's shards: on the operator's word, per model.
- **Tree:** branch `single-copy` of `~/build/moe_stream_ds41/llama.cpp`, one commit on `66c7a780f`, recorded here as `single_copy_66c7a780f.patch`. A trunk needs a bundle built from it.
- **What the loader reads from a GGUF when a pack is set**, before this patch: each file's header, the dense tensors, and the F32 scale of a type that has one. No expert's bytes, except with `LLAMA_MOE_STREAM_PACKED_VERIFY`. But any fault in a pack (one file missing, no reader pool, no CUDA kernel) sent every layer back to the GGUF with one warning line. That is still so for a model with two copies; for a trunk the load is refused.
- **Why a trunk GGUF and not the shards with holes punched in them:** a hole reads as zeros to every program, and a plain copy fills it. A trunk has no such bytes: an unpatched llama.cpp refuses it (`459 tensors expected but 387 found` on the test model).
- **The packs are as before** (format 3), but for a layer whose index passes 64 KiB: then the head grows to the next 4 KiB. That is from 598 experts on (three weights a layer); such a pack needs the patched loader.
- **The I/O workers decode** where the expert cache is not split over two cards (a CPU or Metal build, one card). It is slow, about 0.5 GB/s with four workers on the rig's CPU, and exists so that such a build can read a trunk at all.
- **The cards' decode is not changed, and has not been run with this patch:** the work was done with the cards in use. Gate the bundle with `--stream-gate --packed` first.
- **A split over two machines does not work on a trunk yet.** The member reads its experts from its own GGUF (`llama-moe-member.cpp`) and both sides fingerprint every tensor's first 64 KiB in it (`placement.py`, `model_fingerprint`, `split-member.cpp`).
