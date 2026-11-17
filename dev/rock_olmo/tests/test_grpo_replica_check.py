"""grpo_replica_check (§31g): the verdicts on the two-card rollout's equivalence and the report's line."""

from __future__ import annotations

import grpo_replica_check as G

R = {"device": "cuda:1", "copy": "cuda:0", "adapter": "a", "adapter_abs_max": 0.02, "n": 96, "group": 8, "tok_min": 60, "tok_max": 900, "max_weight_diff": 0.0,
     "greedy_same": 96, "sampled_same": 96, "sampled_same_seqs": 768, "max_logprob_diff": 0.01, "mean_logprob_diff": 0.001, "split_same": 96, "t_one": 10.0, "t_two": 5.5}  # fmt: skip


def test_the_verdicts():
    assert all(G.verdicts(R).values())
    assert G.verdicts({**R, "max_weight_diff": 1e-6})["E1"] is False  # the weights must be equal, not close
    assert G.verdicts({**R, "greedy_same": 95})["E2"] is False and G.verdicts({**R, "split_same": 95})["E5"] is False
    assert G.verdicts({**R, "max_logprob_diff": 0.2})["E4"] is False and G.verdicts({**R, "sampled_same": 90})["E3"] is False


def test_the_report():
    text = G.report(R)
    assert "**EQUIVALENT** (E1, E2, E4, E5); the sampled draws are the same as well (E3)." in text and "(1.82×)" in text
    other = G.report({**R, "sampled_same": 90, "sampled_same_seqs": 700})
    assert "**EQUIVALENT**" in other and "another draw" in other and "| E3 |" in other and "FAIL" in other
    assert "**NOT EQUIVALENT**" in G.report({**R, "greedy_same": 3})
