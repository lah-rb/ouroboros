"""train_full's 2026-10-31 smoke switches (PROCEDURE §28, "Training on the Ampere cards"): the micro-batch arithmetic
keeps --accum the global blocks per step, and the Liger / checkpointing flags parse and default off."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import train_full as T  # noqa: E402

REQ = ["--corpus", "c", "--init", "i", "--out", "o"]


def test_grad_accum_steps_keeps_accum_global():
    assert T.grad_accum_steps(8, 2, 1) == 4  # the chain: 8 blocks over 2 ranks
    assert T.grad_accum_steps(8, 2, 2) == 2  # micro-batch 2: half the forwards, the same 8 blocks a step
    assert T.grad_accum_steps(16, 1, 4) == 4
    with pytest.raises(SystemExit):
        T.grad_accum_steps(8, 2, 3)
    with pytest.raises(SystemExit):
        T.grad_accum_steps(7, 2, 1)


def test_smoke_flags_parse_and_default_off():
    ap = T.build_parser()
    a = ap.parse_args(REQ)
    assert (a.liger, a.no_grad_checkpoint, a.micro_batch) == (False, False, 1)
    a = ap.parse_args(REQ + ["--liger", "--no-grad-checkpoint", "--micro-batch", "2"])
    assert (a.liger, a.no_grad_checkpoint, a.micro_batch) == (True, True, 2)
