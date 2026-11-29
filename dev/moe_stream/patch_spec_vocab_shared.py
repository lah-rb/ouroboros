#!/usr/bin/env python3
"""Let an independent draft model share only the common part of the target's vocabulary. 2026-11-28, step 15 in README.md.

`--spec-type draft-simple` takes any small model as the drafter, provided the two vocabularies are the same: equal
token text for every id and sizes within 128 of each other. MiMo-V2.6-Pro uses the Qwen 2 / 3 tokenizer and adds its
own special tokens on top: it agrees with Qwen3-0.6B on every id below 151,669, differs on six ids (its audio and
video markers where Qwen3 has padding) and has 640 more. The check refuses the pair.

With LLAMA_SPEC_VOCAB_SHARED_N=<n> only the ids below n are compared and the size limit is not applied. That is
safe for the output: a drafted token is accepted only when it IS the target's own next token, so a drafter that
proposes an id from the part that differs is simply rejected. The prompt must not contain target-only tokens the
drafter has no embedding for (ids at or above the drafter's vocabulary size); a text chat does not.
Unset: the check is as it was. Idempotent.

    python dev/moe_stream/patch_spec_vocab_shared.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

C = "common/speculative.cpp"
MARK = "LLAMA_SPEC_VOCAB_SHARED_N"
EDITS = [
    ("""        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
""",
     """        // LLAMA_SPEC_VOCAB_SHARED_N=<n>: the vocabularies are the same below id n and may differ above it (a target that
        // extends the draft's tokenizer with special tokens of its own). Only the shared part is compared
        int n_shared = 0;
        if (const char * s = std::getenv("LLAMA_SPEC_VOCAB_SHARED_N")) {
            n_shared = std::atoi(s);
        }
        const int n_cmp = n_shared > 0 ? std::min(n_shared, std::min(n_vocab_tgt, n_vocab_dft)) : std::min(n_vocab_tgt, n_vocab_dft);

        if (n_shared <= 0 && vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
"""),
    ("""        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
""",
     """        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < n_cmp; ++i) {
"""),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    text = (root / C).read_text()
    if MARK in text:
        print(f"already patched: {root}")
        return
    for old, new in EDITS:
        if text.count(old) != 1:
            sys.exit(f"anchor not found exactly once in {C}:\n{old}")
        text = text.replace(old, new)
    (root / C).write_text(text)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
