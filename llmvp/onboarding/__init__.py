"""Onboarding tools for a model, run as llmvp.py flags (2026-12-03).

    llmvp.py --gguf-geometry ...   gguf_geometry.py  GGUF headers: KV geometry, bytes/token, slots, the template
    llmvp.py --pack-experts  ...   expert_pack.py  pack a streamed model's MXFP4 experts losslessly (moe_pack.cpp)
    llmvp.py --single-copy   ...   single_copy.py  the same, and the pack is the only copy: the rest is a trunk GGUF
    llmvp.py --build-bundle  ...   ../ouro_llama/build_bundle.py  a llama.cpp tree + the ouro_llama shim -> a bundle
    llmvp.py --stream-gate   ...   stream_gate.py  the streaming tree's own tool vs ouro_llama: the text identical
    llmvp.py --attention-gate ...  attention_gate.py  a CUDA bundle's flash attention at a config's head shapes, window
                                   and micro-batch, against the exact sum (attention_probe.cpp; reference.yaml C2)
    llmvp.py --parity        ...   parity.py       the scenario set through LLMVP's backend, per binding
    llmvp.py --slot-sweep    ...   slot_sweep.py   expert slots against context, VRAM and speed; for experts in tiers also the
                                   micro-batch and the store in memory, exact and leaned in one load, priced a card
                                   first (card_fit.py: `python -m onboarding.card_fit CONFIG`, no weight read)
    llmvp.py --draft-scheme  ...   draft_scheme.py how many tokens each stream drafts, by streams writing
    llmvp.py --session-history-gate ...  session_history_gate.py  a family's earlier-reasoning verdict against
                                   the model's template, and a session's history, state and cost under it
                                   (configs/reference.yaml step 3c; its docstring says how to run it, what each
                                   arm proves and what to record in the config header)

Each flag hands the rest of the command line to the module's own parser (`--help` lists it). The order they run
in for a streamed MoE model is configs/reference.yaml's steps S1-S7. The modules were dev scripts until
2026-12-03 (dev/moe_stream/moe_pack.py and slot_sweep.py, dev/llama_bindings/m3_parity.py and m5_probe.py)
or 2026-12-10 (dev/gguf_geometry.py, dev/llama_bindings/build_bundle.py, llmvp/dev/draft_scheme.py);
records written before then cite those paths. assets/ holds the inputs the tools read (parity's image, the
slot sweep's frozen document), so no tool reads the repo's dev/.
"""
