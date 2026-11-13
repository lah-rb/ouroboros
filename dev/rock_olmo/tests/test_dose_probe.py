"""dose_probe (§31d): every staged mineral gets its unstaged partners, the controls are unstaged pairs, and no pair is
one the corpora trained or one already drawn."""

from __future__ import annotations

import dose_probe as D


def test_the_design_pairs_staged_with_unstaged_and_avoids_trained_pairs():
    staged = {f"s{i}": 500 * (1 + i % 3) for i in range(6)}
    unstaged = [f"u{i}" for i in range(30)]
    trained = {frozenset(("s0", f"u{i}")) for i in range(26)}  # s0 has only four untrained partners left
    pairs = D.design(staged, unstaged, trained, 6, 10, 1)
    dose = [p for p in pairs if p[2] == "dose"]
    ctrl = [p for p in pairs if p[2] == "control"]
    assert all(a in staged and b in unstaged for a, b, _ in dose) and all(a in unstaged and b in unstaged for a, b, _ in ctrl)
    assert sum(a == "s0" for a, _, _ in dose) == 4 and all(sum(a == m for a, _, _ in dose) == 6 for m in staged if m != "s0")
    assert len(ctrl) == 10 and not any(frozenset(p[:2]) in trained for p in pairs)
    assert len({frozenset(p[:2]) for p in pairs}) == len(pairs)
    assert pairs == D.design(staged, unstaged, trained, 6, 10, 1)


def test_the_pairs_of_two_staged_minerals_split_by_whether_the_stage_trained_them():
    import dose_probe as D

    staged = {"a": 500, "b": 500, "c": 1000, "d": 5000}
    trained = {frozenset(("a", "d")): 3, frozenset(("c", "d")): 9, frozenset(("b", "d")): 1}
    pairs = D.both_staged(staged, trained, n_trained=2, seed=1)
    un = [p[:2] for p in pairs if p[2] == "untrained"]
    assert un == [["a", "b"], ["a", "c"], ["b", "c"]]  # every untrained pair, the lower level first
    tr = [p[:2] for p in pairs if p[2] == "trained"]
    assert len(tr) == 2 and all(frozenset(p) in trained for p in tr) and D.both_staged(staged, trained, 2, 1) == pairs

