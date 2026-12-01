#!/usr/bin/env python3
"""How often the routing kernel polls the mailbox, as a setting. 2026-12-01, step 44 (diagnosis).

patch_gpu_route.py's kernel waits for the host's answer by reading the mailbox in pinned host memory every 256 ns
(a nanosleep between reads), each read a transaction over the card's PCIe link, which the expert uploads use too.
With the routing on the cards an exact token took 298 ms against 292 ms with CUDA graphs off alone (step 44's
window). GGML_MOE_ROUTE_POLL_NS=<ns> sets the sleep between reads (default 256, as before), to see whether the
polling is the cost. Apply after patch_gpu_waves.py. Idempotent.

    python dev/moe_stream/patch_route_poll.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "ROUTE_POLL_NS"
CU = "ggml/src/ggml-cuda/ggml-cuda.cu"

EDITS = {
    CU: [
        ("""        ggml_moe_route_mailbox * mb, const int il, const int ne0, const int ne1, const int writer, const int card,
        const int kind, const unsigned long long ud) {""", """        ggml_moe_route_mailbox * mb, const int il, const int ne0, const int ne1, const int writer, const int card,
        const int kind, const unsigned long long ud, const unsigned int poll_ns) {"""),
        ("""#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(256);
#endif""", """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(poll_ns); // GGML_MOE_ROUTE_POLL_NS (step 44): each read of the mailbox crosses the PCIe link
#endif"""),
        ("""    const int kind = ggml_get_op_params_i32(dst, 0) == GGML_MOE_ROUTE_MAGIC_WAVE ? 1 : 0;""",
         """    const int kind = ggml_get_op_params_i32(dst, 0) == GGML_MOE_ROUTE_MAGIC_WAVE ? 1 : 0;
    static const unsigned int poll_ns = [] { // GGML_MOE_ROUTE_POLL_NS (step 44): the sleep between the kernel's reads of the mailbox
        const char * s = getenv("GGML_MOE_ROUTE_POLL_NS");
        return s != nullptr && atoi(s) > 0 ? (unsigned int) atoi(s) : 256u;
    }();"""),
        ("""            kind, ud);""", """            kind, ud, poll_ns);"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "GGML_MOE_ROUTE_MAGIC_WAVE" not in texts[CU]:
        sys.exit("apply patch_gpu_waves.py first")
    for f, edits in EDITS.items():
        for old, new in edits:
            if texts[f].count(old) != 1:
                sys.exit(f"anchor not found exactly once in {f} ({texts[f].count(old)} times): {old[:80]!r}")
            texts[f] = texts[f].replace(old, new)
    for f, t in texts.items():
        (root / f).write_text(t)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
