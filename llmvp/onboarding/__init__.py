"""Onboarding tools for a model, run as llmvp.py flags (2026-12-03).

    llmvp.py --pack-experts  ...   expert_pack.py  pack a streamed model's MXFP4 experts losslessly (moe_pack.cpp)
    llmvp.py --stream-gate   ...   stream_gate.py  the streaming tree's own tool vs ouro_llama: the text identical
    llmvp.py --parity        ...   parity.py       the scenario set through LLMVP's backend, per binding
    llmvp.py --slot-sweep    ...   slot_sweep.py   expert slots against context, VRAM and speed

Each flag hands the rest of the command line to the module's own parser (`--help` lists it). The order they run
in for a streamed MoE model is configs/reference.yaml's steps S2-S7. The modules were dev scripts until
2026-12-03 (dev/moe_stream/moe_pack.py and slot_sweep.py, dev/llama_bindings/m3_parity.py and m5_probe.py);
records written before then cite those paths.
"""
