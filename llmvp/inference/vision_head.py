"""Pin a static head that holds images (knowledge.images).

The head's token list (preprocessing/head_images.py) carries one IMAGE_SLOT
per <!-- vision --> tag. Here the head is evaluated onto seq 0 of the
primary llama, as a text head is, except that each slot becomes the image:
mtmd tokenizes the projector's marker against it (the wrapper tokens the
model expects around an image, and the image chunk), the projector encodes
the chunk, and mtmd_helper_decode_image_chunk writes it into the KV at the
current position. That helper is the official path for every kind of image
(causal, non-causal, M-RoPE) and returns the position authority: under
M-RoPE an image of N cells moves the position by fewer than N.

What comes back is the head as it now sits in the KV, position-dense: the
wrapper tokens, then MEDIA_SENTINEL once per position the image took (the
batched-vision convention for slot.input_ids), with the cells beyond the
positions booked as cell debt. The batched engine forks it like any head.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

log = logging.getLogger(__name__)


class HeadImageError(RuntimeError):
    """A head image could not be evaluated; the head is not pinned."""


def eval_head_with_images(
    llama: Any,
    tokens: Sequence[int],
    images: Sequence[Path],
    encoder: Any,
    sentinel: int,
) -> Tuple[List[int], int, List[Dict[str, Any]]]:
    """Evaluate ``tokens`` onto seq 0 of ``llama`` (rewound to 0 by the
    caller), each IMAGE_SLOT replaced by the next of ``images``. ``encoder``
    is an MtmdEncoder for the model. Returns (the head as pinned, its cell
    debt, one dict per image for the log)."""
    from inference.vision_batched import MediaChunk
    from preprocessing.head_images import IMAGE_SLOT

    tokens = list(tokens)
    slots = tokens.count(IMAGE_SLOT)
    if slots != len(images):
        raise HeadImageError(
            f"the head has {slots} image slot(s) and its persona names "
            f"{len(images)} image(s); rebuild the static tokens"
        )
    if tokens and tokens[-1] == IMAGE_SLOT:
        raise HeadImageError("the head ends on an image; text must follow it")
    if int(llama.n_tokens) != 0:
        raise HeadImageError("the head must be evaluated from position 0")

    encoder.ensure(llama._model)
    n_embd_inp = int(llama._model.int("n_embd_inp"))
    n_batch = int(llama.n_batch)
    n_ubatch = int(llama._ctx.int("n_ubatch"))

    out: List[int] = []
    run: List[int] = []
    debt = 0
    info: List[Dict[str, Any]] = []
    pending = iter(images)

    def flush() -> None:
        if run:
            llama.eval(run)
            out.extend(run)
            run.clear()

    for tok in tokens:
        if tok != IMAGE_SLOT:
            run.append(tok)
            continue
        flush()
        path = Path(next(pending))
        started = time.perf_counter()
        segments = encoder.tokenize_chunks(
            encoder.marker, [path.read_bytes()], add_special=False
        )
        try:
            if sum(isinstance(s, MediaChunk) for s in segments) != 1:
                raise HeadImageError(f"{path.name}: not read as one image")
            for seg in segments:
                if not isinstance(seg, MediaChunk):
                    if seg:  # the wrapper tokens around the image
                        llama.eval(list(seg))
                        out.extend(seg)
                    continue
                non_causal = encoder.non_causal(seg)
                if non_causal and seg.n_tokens > min(n_ubatch, n_batch):
                    # llama.cpp aborts the process on this, it does not refuse.
                    raise HeadImageError(
                        f"{path.name}: {seg.n_tokens} image tokens need "
                        "non-causal attention in one micro-batch, and "
                        f"n_ubatch is {n_ubatch} (n_batch {n_batch}): raise "
                        "them or lower knowledge.image_max_tokens"
                    )
                embd = encoder.encode(seg, n_embd_inp)
                before = int(llama.n_tokens)
                new_past = encoder.decode_image_atomic(
                    llama._ctx, seg, embd, before, 0, n_batch
                )
                delta = new_past - before
                if delta <= 0 or delta > seg.n_tokens:
                    raise HeadImageError(
                        f"{path.name}: {seg.n_tokens} cells moved the position "
                        f"by {delta}"
                    )
                # The helper wrote these rows past the drafter's decode hook:
                # keep seq 0 covered (speculative_dflash.DFlashDrafter.bridge).
                drafter = getattr(llama._ctx, "_dflash", None)
                if drafter is not None:
                    drafter.bridge(0, before, new_past)
                llama.input_ids[before:new_past] = sentinel
                llama.n_tokens = new_past
                out.extend([sentinel] * delta)
                debt += seg.n_tokens - delta
                info.append(
                    {
                        "image": path.name,
                        "at": before,
                        "cells": seg.n_tokens,
                        "positions": delta,
                        "non_causal": non_causal,
                        "seconds": round(time.perf_counter() - started, 2),
                    }
                )
        finally:
            for seg in segments:
                if isinstance(seg, MediaChunk):
                    seg.free()
    flush()
    return out, debt, info
