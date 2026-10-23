"""fim_checkin.val_at: the eval line belongs to the step its token count says, at any accum (§24h runs accum 32)."""

from __future__ import annotations

import fim_checkin as F


def test_val_at_reads_the_step_by_tokens_at_any_accum(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        "{'eval_plain_loss': '2.2', 'epoch': '0.1', 'num_input_tokens_seen': 16384000}\n"  # 500 x 32,768 = 125 x 131,072
        "{'eval_fim_loss': '2.3', 'epoch': '0.1', 'num_input_tokens_seen': 16384000}\n"
        "{'loss': '2.1', 'num_input_tokens_seen': 16384000}\n"
    )
    assert F.val_at(str(log), 500) == {"plain": 2.2, "fim": 2.3}
    assert F.val_at(str(log), 125, tokens_per_step=131072) == {"plain": 2.2, "fim": 2.3}
    assert F.val_at(str(log), 125) == {}
