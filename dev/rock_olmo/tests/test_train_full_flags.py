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
    assert T.grad_accum_steps(8, 2, 4) == 1  # the standard since §28b: one forward a step on each rank
    assert T.grad_accum_steps(16, 2, 8) == 1  # micro-batch 8 needs the global batch doubled (the headroom smoke's arm g)
    with pytest.raises(SystemExit):
        T.grad_accum_steps(8, 2, 8)  # micro-batch 8 cannot fit the standard 8-block step
    with pytest.raises(SystemExit):
        T.grad_accum_steps(8, 2, 3)
    with pytest.raises(SystemExit):
        T.grad_accum_steps(7, 2, 1)


def test_smoke_flags_parse_and_default_off():
    ap = T.build_parser()
    a = ap.parse_args(REQ)
    assert (a.liger, a.no_grad_checkpoint, a.micro_batch, a.eval_batch) == (False, False, 1, 2)  # eval batch 2 standard 11-01
    a = ap.parse_args(REQ + ["--liger", "--no-grad-checkpoint", "--micro-batch", "2", "--eval-batch", "4"])
    assert (a.liger, a.no_grad_checkpoint, a.micro_batch, a.eval_batch) == (True, True, 2, 4)


def test_block_losses_match_the_per_block_forward_with_labels():
    """--eval-batch N (the headroom smoke, 2026-11-01): a batched eval forward returns each block's own token-mean
    loss, the number the forward with labels gives for that block alone, so the eval's mean of per-block losses
    does not move with the batch."""
    import torch
    from transformers import Olmo2Config, Olmo2ForCausalLM

    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      max_position_embeddings=16)  # fmt: skip
    model = Olmo2ForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (3, 16))
    mask = torch.ones(3, 16, dtype=torch.long)
    mask[1, 10:] = 0  # a block with a padded tail
    labels = torch.where(mask == 1, ids, torch.full_like(ids, -100))
    labels[2, :5] = -100  # a block whose prompt is masked out of the loss
    b = {"input_ids": ids, "attention_mask": mask, "labels": labels}
    with torch.no_grad():
        got = T.block_losses(model, b, torch.device("cpu"))
        want = [float(model(input_ids=ids[i:i + 1], attention_mask=mask[i:i + 1], labels=labels[i:i + 1]).loss)
                for i in range(3)]
    assert len(got) == 3 and got == pytest.approx(want, abs=1e-5)
    assert got[1] != pytest.approx(got[0], abs=1e-3)  # the blocks differ, so the test can tell them apart
