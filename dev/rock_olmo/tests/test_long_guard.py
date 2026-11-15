"""long_guard (§31e, r61): the amended quarter guard -- resume on a slow loss on trend, hold on anything drastic."""

from __future__ import annotations

import long_guard as G

SOUND = {"bad": 0, "grad_max": 3.0, "jump": 0.02, "evals": 110}


def test_a_steady_slow_loss_resumes():
    general = [(0, 62.4), (1, 58.4), (2, 54.6), (3, 50.6)]  # about 4 a quarter: the guard trips at quarter 3
    wikitext = [(0, 13.9), (1, 19.0), (2, 23.5), (3, 28.3)]
    v = G.verdict(general, wikitext, 3, SOUND)
    assert v["verdict"] == "RESUME" and v["on_trend"] and not v["collapse"] and abs(v["drop"] - 4.0) < 1e-9 and abs(v["drop_bound"] - 5.85) < 1e-9


def test_an_acceleration_holds():
    general = [(0, 62.4), (1, 58.4), (2, 55.4), (3, 49.4)]  # 4, 3, then 6: past 1.5 x 3.5
    wikitext = [(0, 13.9), (1, 19.0), (2, 23.5), (3, 27.0)]
    v = G.verdict(general, wikitext, 3, SOUND)
    assert v["verdict"] == "HOLD" and not v["on_trend"] and "GENERAL fell 6.00" in v["why"][0]
    w = G.verdict([(0, 62.4), (1, 58.4), (2, 55.4), (3, 52.4)], [(0, 13.9), (1, 19.0), (2, 23.5), (3, 35.0)], 3, SOUND)
    assert w["verdict"] == "HOLD" and "wikitext rose 11.50" in w["why"][0]  # past max(6, 1.5 x 4.8)


def test_a_first_quarter_trip_is_drastic():
    v = G.verdict([(0, 62.4), (1, 50.8)], [(0, 13.9), (1, 20.0)], 1, SOUND)
    assert v["verdict"] == "HOLD" and abs(v["drop_bound"] - 3.0) < 1e-9


def test_a_collapse_or_an_unsound_quarter_holds():
    general = [(0, 62.4), (1, 54.0), (2, 46.5)]
    wikitext = [(0, 13.9), (1, 20.0), (2, 26.0)]
    assert G.verdict(general, wikitext, 2, SOUND)["collapse"] and G.verdict(general, wikitext, 2, SOUND)["verdict"] == "HOLD"
    ok_g, ok_w = [(0, 62.4), (1, 56.0), (2, 50.5)], [(0, 13.9), (1, 20.0), (2, 25.0)]
    assert G.verdict(ok_g, ok_w, 2, SOUND)["verdict"] == "RESUME"
    for bad in ({**SOUND, "bad": 1}, {**SOUND, "grad_max": 25.0}, {**SOUND, "jump": 0.15}):
        v = G.verdict(ok_g, ok_w, 2, bad)
        assert v["verdict"] == "HOLD" and not v["sound"]


def test_a_missing_bench_is_decided_on_the_training():
    assert G.verdict([(0, 62.4), (1, 57.0)], [(0, 13.9), (1, 20.0)], 2, SOUND)["verdict"] == "RESUME"
    assert G.verdict([(0, 62.4), (1, 57.0)], [(0, 13.9), (1, 20.0)], 2, {**SOUND, "jump": 0.2})["verdict"] == "HOLD"


def test_a_missing_earlier_read_spreads_the_step():
    general = [(0, 62.4), (2, 54.4), (3, 50.4)]  # quarter 1's bench missing: 4 a quarter, then 4
    wikitext = [(0, 13.9), (2, 24.0), (3, 29.0)]
    v = G.verdict(general, wikitext, 3, SOUND)
    assert v["verdict"] == "RESUME" and abs(v["drop"] - 4.0) < 1e-9 and abs(v["drop_bound"] - 6.0) < 1e-9


def test_the_training_stats():
    lines = ["{'loss': '1.5', 'grad_norm': '1.3', 'learning_rate': '2e-05'}\n", "{'eval_replay_loss': '2.20', 'epoch': 0}\n", "{'loss': '1.4', 'grad_norm': '7.5'}\n",
             "{'eval_replay_loss': '2.23', 'epoch': 0.1}\n", "{'eval_replay_loss': '2.22', 'epoch': 0.2}\n", "{'loss': 'nan', 'grad_norm': 'nan'}\n", "noise\n"]  # fmt: skip
    s = G.train_stats(lines)
    assert s["bad"] == 1 and s["grad_max"] == 7.5 and abs(s["jump"] - 0.03) < 1e-9 and s["evals"] == 3
