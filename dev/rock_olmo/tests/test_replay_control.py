"""replay_control.py: the stage-1 replay guard -- a forecast tripwire answered by a live replay share
(operator, 2026-10-12)."""

from __future__ import annotations

import collections
import json
import types

import pytest

import replay_control as RC

#: eval_replay_loss every 100 steps, from the trainer states (v4: base 2.1181, LR halved at step 600;
#: v3: base 2.1767, LR cut at step 2000). The steps at 2200 / 2200 are the epoch-boundary jumps.
V4 = [(0, 2.1181), (100, 2.1307), (200, 2.1507), (300, 2.1654), (400, 2.1757), (500, 2.1810),
      (600, 2.1862), (700, 2.1766), (800, 2.1748), (900, 2.1727), (1000, 2.1733), (1500, 2.1762),
      (2000, 2.1781), (2100, 2.1787), (2200, 2.1905), (3000, 2.2006), (4282, 2.2117)]  # fmt: skip
V3 = [(0, 2.1767), (100, 2.1723), (200, 2.1859), (300, 2.1957), (400, 2.2034), (500, 2.2049),
      (600, 2.2078), (700, 2.2099), (800, 2.2120), (900, 2.2146), (1000, 2.2159), (1500, 2.2243),
      (2000, 2.2337), (2100, 2.2208), (2200, 2.2375), (3000, 2.2407), (4224, 2.2518)]  # fmt: skip


def _sched(tmp_path, base=0.15):
    return RC.ReplaySchedule(str(tmp_path / RC.SCHEDULE_FILE), base)


# ── the schedule ───────────────────────────────────────────────────────


def test_the_schedule_governs_only_the_future_and_survives_a_reload(tmp_path):
    s = _sched(tmp_path)
    s.set_from(100, 0.25)
    s.set_from(300, 0.35)
    s.set_from(200, 0.30)  # a decision drops what it supersedes
    assert s.points == [(0, 0.15), (100, 0.25), (200, 0.30)]
    assert [s.share_at(x) for x in (0, 99, 100, 250)] == [0.15, 0.15, 0.25, 0.30]
    s.save()
    t = _sched(
        tmp_path, base=0.9
    )  # another process (a dataloader worker) reads the file
    assert t.points == s.points and t.current() == 0.30


# ── the interleave ─────────────────────────────────────────────────────


def _mixed(tmp_path, n_dom=40, n_pool=500, accum=8, epochs=2, base=0.25):
    s = _sched(tmp_path, base)
    ceiling = RC.step_ceiling(n_dom, epochs, accum, 0.5)
    m = RC.MixedDataset(list(range(n_dom)), [f"r{i}" for i in range(n_pool)], accum=accum, epochs=epochs,
                        seed=7, schedule=s, positions=ceiling * accum)  # fmt: skip
    return m, s


def test_every_domain_block_is_seen_once_per_epoch_whatever_the_share_does(tmp_path):
    m, s = _mixed(tmp_path)
    s.set_from(3, 0.5)  # the guard raises the share mid-epoch
    seen, replay = collections.Counter(), []
    p = 0
    while m.domain_consumed(p // m.accum) < m.domain_total() or p % m.accum:
        src, i = m.source_of(p)
        (replay.append(i) if src == "replay" else seen.update([i]))
        p += 1
    assert (
        set(seen.values()) == {2} and len(seen) == 40
    )  # each block exactly once per domain epoch
    assert len(replay) == len(
        set(replay)
    )  # fresh replay: no pool block twice while the pool lasts
    steps = p // m.accum
    tail = (
        m.domain_consumed(steps) - m.domain_total()
    )  # the finishing step's overshoot reads replay
    assert 0 <= tail < m.accum and len(replay) == m.replay_consumed(steps) + tail
    assert sum(seen.values()) == m.domain_total()


def test_each_position_is_a_pure_function_of_the_schedule(tmp_path):
    m, s = _mixed(tmp_path)
    s.set_from(4, 0.4)
    s.save()
    a = [m.source_of(p) for p in range(200)]
    m2 = RC.MixedDataset(list(range(40)), [f"r{i}" for i in range(500)], accum=8, epochs=2, seed=7,
                         schedule=RC.ReplaySchedule(s.path, 0.0), positions=10_000)  # fmt: skip
    assert [
        m2.source_of(p) for p in range(200)
    ] == a  # a worker, a rank, a resume: the same blocks


def test_replay_slots_are_spread_through_the_step(tmp_path):
    m, _ = _mixed(tmp_path, accum=16, base=0.25)  # 4 of 16
    kinds = [m.source_of(p)[0] for p in range(16)]
    assert kinds.count("replay") == 4
    assert all(kinds[i] != "replay" or kinds[i + 1] != "replay" for i in range(15))
    assert RC.replay_slots(16, 0.99) == 15  # a step always trains some domain


def test_the_step_budget_follows_the_share(tmp_path):
    m, s = _mixed(
        tmp_path, n_dom=400, accum=8, epochs=2, base=0.25
    )  # 2 replay + 6 domain a step
    assert m.steps_left(0) == RC.step_ceiling(400, 2, 8, 0.25) == 134
    assert (
        m.boundaries_left(0) == 1 and m.boundaries_left(70) == 0
    )  # 70 steps x 6 > 400 domain blocks
    s.set_from(10, 0.5)  # 4 + 4: the rest of the run takes longer
    assert m.steps_left(10) > 134 - 10
    assert RC.step_ceiling(400, 2, 8, 0.5) == 200


def test_enrich_order_tracks_the_target_and_keeps_each_class_in_walk_order():
    rng = __import__("numpy").random.RandomState(3)
    remaining = rng.permutation(1000)
    frac = (rng.rand(1000) < 0.25).astype(float)  # a quarter of the blocks are the class
    out = RC.enrich_order(remaining, frac, target=0.33)
    assert sorted(out.tolist()) == sorted(remaining.tolist())
    pos = {b: i for i, b in enumerate(remaining.tolist())}
    f = dict(zip(remaining.tolist(), frac.tolist()))
    heavy = [b for b in out.tolist() if f[b] >= 0.5]
    assert [pos[b] for b in heavy] == sorted(pos[b] for b in heavy)  # each queue in its own walk order
    assert abs(sum(f[b] for b in out[:600]) / 600 - 0.33) < 0.01  # the target holds while the class lasts


def test_a_pool_order_governs_only_the_walk_from_its_cursor(tmp_path):
    m, s = _mixed(tmp_path, n_dom=400, n_pool=500, accum=8, epochs=2, base=0.5)
    plain = [m.source_of(p) for p in range(8 * 30)]
    cursor = RC.replay_before_step(s, 8, 20)
    perm = RC.pool_permutation(7, 500)
    order = perm[cursor:][::-1].copy()  # any re-ordering of the unread blocks
    m2, _ = _mixed(tmp_path, n_dom=400, n_pool=500, accum=8, epochs=2, base=0.5)
    m2.pool_order = (cursor, order)
    moved = [m2.source_of(p) for p in range(8 * 30)]
    assert moved[: 8 * 20] == plain[: 8 * 20]  # steps before the switch read exactly what they read
    after = [i for src, i in moved[8 * 20 :] if src == "replay"]
    assert after == order[: len(after)].tolist()
    before = {i for src, i in moved[: 8 * 20] if src == "replay"}
    assert not before & set(after)  # nothing already read is read again
    assert [x for x in moved[8 * 20 :] if x[0] == "domain"] == [
        x for x in plain[8 * 20 :] if x[0] == "domain"
    ]  # the domain walk is untouched


def test_an_override_built_for_another_pool_is_refused(tmp_path):
    np = __import__("numpy")
    np.save(tmp_path / RC.POOL_ORDER_FILE, np.arange(10))
    (tmp_path / RC.POOL_ORDER_META).write_text(json.dumps({"from_cursor": 90, "n_pool": 100}))
    assert RC.load_pool_order(str(tmp_path), 100)[0] == 90
    with pytest.raises(SystemExit):
        RC.load_pool_order(str(tmp_path), 120)
    assert RC.load_pool_order(str(tmp_path / "nowhere"), 100) is None


# ── the decision ───────────────────────────────────────────────────────


def _replay(history, cfg, steps_total, epoch_step=2141):
    """Feed a recorded trajectory to decide() as the guard would see it (no feedback: the replay share
    never moved in those runs). The first non-none decision."""
    st = RC.GuardState(base=history[0][1], share=0.15)
    for step, loss in history:
        st.evals.append([step, loss])
        d = RC.decide(
            st, cfg, step, max(0, steps_total - step), 1 if step < epoch_step else 0
        )
        if d["action"] != "none":
            return step, d
    return None, None


def test_on_the_v4_and_v3_trajectories_the_tripwire_fires_long_before_the_level():
    cfg = RC.GuardConfig(grace_steps=214)
    s4, d4 = _replay(V4, cfg, 4282)
    assert d4["action"] == "raise_share" and s4 == 300  # v4 crossed +3 % at step 600
    assert d4["forecast"]["end"] > d4["forecast"]["threshold"] > d4["forecast"]["level"]
    s3, d3 = _replay(V3, cfg, 4224, epoch_step=2111)
    assert (
        d3["action"] == "raise_share" and s3 <= 400
    )  # v3 never crossed before its epoch-boundary step


def test_a_flat_trajectory_never_trips():
    flat = [(s, 2.118 + 0.00001 * (s / 100)) for s in range(0, 4300, 100)]
    assert _replay(flat, RC.GuardConfig(grace_steps=214), 4282) == (None, None)


def test_a_slow_creep_on_a_long_run_is_projected_over_the_horizon_not_the_whole_remainder():
    """p23 (2026-10-18): the 5-eval slope projected over ~10k steps made a creep within its own noise
    look like a breach. The horizon caps the projection; the unbounded one is still logged."""
    cfg = RC.GuardConfig(horizon_steps=2000)
    st = RC.GuardState(base=2.0, share=0.5)
    st.evals = [[s, 2.02 + 3e-6 * (s - 1000)] for s in range(1000, 1500, 100)]
    d = RC.decide(st, cfg, 1400, 10_000, 1, 5_000)  # the boundary is 5,000 steps out
    f = d["forecast"]
    assert f["horizon"] == 2000 and d["action"] == "none"
    assert f["end_full"] > f["threshold"] > f["end"]  # tripped only when projected over all 10k steps
    near = RC.decide(st, cfg, 1400, 10_000, 1, 500)["forecast"]  # a boundary inside the horizon counts
    assert near["end"] == pytest.approx(f["end"] + cfg.epoch_jump_nats)
    end = RC.decide(st, cfg, 1400, 300, 0, None)["forecast"]  # never projected past the run's end
    assert end["horizon"] == 300


def test_steps_to_the_next_boundary_follow_the_share(tmp_path):
    m, s = _mixed(tmp_path, n_dom=400, accum=8, epochs=2, base=0.25)  # 6 domain blocks a step
    assert m.steps_to_boundary(0) == 67  # ceil(400 / 6)
    assert m.steps_to_boundary(70) is None  # past the only boundary
    s.set_from(10, 0.5)  # 4 domain blocks a step from step 10
    assert m.steps_to_boundary(10) == 85  # (400 - 60) / 4


def test_the_ladder_raises_replay_then_cuts_the_lr_then_stops_only_if_asked():
    cfg = RC.GuardConfig(
        dwell=1, share_step=0.2, max_share=0.5, max_lr_cuts=1, hard_stop=True
    )
    st = RC.GuardState(base=2.0, share=0.15)
    seq = []
    for i, loss in enumerate([2.00, 2.02, 2.04, 2.06, 2.08, 2.10, 2.12]):
        st.evals.append([i * 100, loss])
        d = RC.decide(st, cfg, i * 100, 3000, 1)
        if d["action"] != "none":
            st.last_action_eval = len(st.evals) - 1
            if d["action"] == "raise_share":
                st.share = d["share"]
            if d["action"] == "cut_lr":
                st.lr_cuts += 1
        seq.append(d["action"])
    acted = [a for a in seq if a != "none"]
    assert acted[:4] == ["raise_share", "raise_share", "cut_lr", "stop"]
    assert st.share == 0.5  # 0.15 -> 0.35 -> 0.5 (capped)


def test_the_dwell_waits_to_measure_an_action():
    cfg = RC.GuardConfig(dwell=3)
    st = RC.GuardState(base=2.0, share=0.15, last_action_eval=1)
    st.evals = [[0, 2.0], [100, 2.05], [200, 2.06], [300, 2.07]]
    assert RC.decide(st, cfg, 300, 3000, 1)["why"].startswith("dwell")
    st.evals.append([400, 2.08])
    assert RC.decide(st, cfg, 400, 3000, 1)["action"] == "raise_share"


# ── the callback ───────────────────────────────────────────────────────


def _trainer_state(step, max_steps=1000):
    return types.SimpleNamespace(
        global_step=step, epoch=step / 500, max_steps=max_steps
    )


def test_the_guard_raises_the_share_on_disk_and_cuts_the_lr_on_the_optimizer(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    m, s = _mixed(tmp_path, n_dom=4000, accum=8, base=0.15)
    s.save()
    cfg = RC.GuardConfig(dwell=1, share_step=0.2, max_share=0.35, max_lr_cuts=1)
    g = RC.make_guard(str(tmp_path), cfg, m)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=4e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    control = types.SimpleNamespace(should_training_stop=False)
    for i, loss in enumerate([2.00, 2.03, 2.06, 2.09, 2.12]):
        g.on_evaluate(None, _trainer_state(i * 100), control, metrics={"eval_replay_loss": loss},
                      optimizer=opt, lr_scheduler=sched)  # fmt: skip
        g.on_evaluate(
            None, _trainer_state(i * 100), control, metrics={"eval_papers_loss": 1.0}
        )  # other sets: ignored
    on_disk = RC.ReplaySchedule(s.path, 0.0)
    assert on_disk.current() == 0.35 and on_disk.points[1][0] == 100 + RC.LAG
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-5) and sched.base_lrs == [
        pytest.approx(2e-5)
    ]
    rows = [json.loads(x) for x in open(tmp_path / RC.CONTROL_LOG)]
    # 0.15 -> 0.35 reaches the ceiling in one step, so the next trip cuts the LR; then the levers are spent
    assert [r["action"] for r in rows] == [
        "none",
        "raise_share",
        "cut_lr",
        "none",
        "none",
    ]
    # a resumed run keeps its spent levers
    g2 = RC.make_guard(str(tmp_path), cfg, m)
    assert g2.state.lr_cuts == 1 and g2.state.base == 2.0


def test_observe_mode_logs_and_changes_nothing(tmp_path):
    pytest.importorskip("transformers")
    m, s = _mixed(tmp_path, n_dom=4000, accum=8, base=0.15)
    s.save()
    g = RC.make_guard(str(tmp_path), RC.GuardConfig(dwell=1, mode="observe"), m)
    control = types.SimpleNamespace(should_training_stop=False)
    for i, loss in enumerate([2.0, 2.05, 2.10, 2.15]):
        g.on_evaluate(
            None, _trainer_state(i * 100), control, metrics={"eval_replay_loss": loss}
        )
    rows = [json.loads(x) for x in open(tmp_path / RC.CONTROL_LOG)]
    assert (
        any(r["action"] == "raise_share" for r in rows)
        and RC.ReplaySchedule(s.path, 0).current() == 0.15
    )


def test_the_run_stops_when_the_domain_epochs_are_done(tmp_path):
    pytest.importorskip("transformers")
    m, _ = _mixed(tmp_path, n_dom=40, accum=8, epochs=2, base=0.25)
    stop = RC.make_domain_stop(m)
    c = types.SimpleNamespace(
        should_training_stop=False, should_evaluate=False, should_save=False
    )
    stop.on_step_end(None, _trainer_state(10), c)
    assert not c.should_training_stop
    stop.on_step_end(None, _trainer_state(RC.step_ceiling(40, 2, 8, 0.25)), c)
    assert c.should_training_stop and c.should_save


# ── the packager ───────────────────────────────────────────────────────


def test_package_stage1_packs_replay_into_its_own_pool(tmp_path, monkeypatch):
    import package as P

    docs = [
        {
            "doc_id": f"paper:{i}",
            "source": "paper_markdown",
            "text": f"Raman band {i}.\n\nMore.",
            "max_repeats": 1,
            "val": False,
        }
        for i in range(30)
    ]
    docs += [
        {
            "doc_id": f"replay/wiki/{i}",
            "source": "replay/wiki",
            "text": f"General text {i}.",
            "max_repeats": 1,
            "val": False,
        }
        for i in range(20)
    ]
    docs += [
        {
            "doc_id": "replay/wiki/v",
            "source": "replay/wiki",
            "text": "Held out.",
            "max_repeats": 1,
            "val": True,
        }
    ]
    (tmp_path / "docs").mkdir()
    with open(tmp_path / "docs" / "a.jsonl", "w") as fh:
        fh.write(
            "\n".join(
                json.dumps(d) for d in docs if not d["source"].startswith("replay")
            )
            + "\n"
        )
    with open(tmp_path / "replay.jsonl", "w") as fh:
        fh.write(
            "\n".join(json.dumps(d) for d in docs if d["source"].startswith("replay"))
            + "\n"
        )
    monkeypatch.setattr(P, "load_tokenizer", lambda: None)
    monkeypatch.setattr(
        P,
        "tokenize_docs",
        lambda tok, ds, **kw: [[[7] * 20 for _ in P.paragraphs(d["text"])] for d in ds],
    )
    monkeypatch.setattr(P, "_git_commit", lambda: "test")
    args = types.SimpleNamespace(docs=str(tmp_path / "docs"), replay=str(tmp_path / "replay.jsonl"), replay_tokens=0,
                                 mix="", out=str(tmp_path / "out"), seq=64, seed=1, limit=0, replay_pool=True)  # fmt: skip
    P.stage1(args)
    man = json.load(open(tmp_path / "out" / "manifest.json"))
    assert man["replay_pool"]["docs"] == 20 and man["replay_pool"]["sources"] == {
        "replay/wiki": 20
    }
    train_ids = {
        sp[0]
        for f in (tmp_path / "out").glob("train-*.idx.json")
        for blk in json.load(open(f))
        for sp in blk
    }
    pool_ids = {
        sp[0]
        for f in (tmp_path / "out").glob("pool-replay-*.idx.json")
        for blk in json.load(open(f))
        for sp in blk
    }
    assert train_ids and not any(i.startswith("replay/") for i in train_ids)
    assert pool_ids == {f"replay/wiki/{i}" for i in range(20)}
    assert (
        tmp_path / "out" / "val-replay-000.bin"
    ).exists()  # the forgetting instrument is unchanged


def test_fim_rows_from_the_replay_file_join_the_pool(tmp_path, monkeypatch):
    """fim_transform --record-mode relabels a rearranged replay row fim/<subset>;
    it is still replay, so it is drawn at the guarded share, not packed into the
    domain blocks that every epoch repeats."""
    import package as P

    (tmp_path / "docs").mkdir()
    with open(tmp_path / "docs" / "a.jsonl", "w") as fh:
        for i in range(10):
            fh.write(json.dumps({"doc_id": f"paper:{i}", "source": "paper_markdown",
                                 "text": f"Raman band {i}.", "max_repeats": 1, "val": False}) + "\n")  # fmt: skip
    with open(tmp_path / "replay.jsonl", "w") as fh:
        for i in range(6):
            src = "fim/wiki" if i % 2 else "replay/wiki"
            fh.write(json.dumps({"doc_id": f"replay/wiki/{i}", "source": src,
                                 "text": f"<|fim_prefix|>General {i}.", "max_repeats": 1, "val": False}) + "\n")  # fmt: skip
    monkeypatch.setattr(P, "load_tokenizer", lambda: None)
    monkeypatch.setattr(
        P,
        "tokenize_docs",
        lambda tok, ds, **kw: [[[7] * 20 for _ in P.paragraphs(d["text"])] for d in ds],
    )
    monkeypatch.setattr(P, "_git_commit", lambda: "test")
    args = types.SimpleNamespace(docs=str(tmp_path / "docs"), replay=str(tmp_path / "replay.jsonl"), replay_tokens=0,
                                 mix="", out=str(tmp_path / "out"), seq=64, seed=1, limit=0, replay_pool=True)  # fmt: skip
    P.stage1(args)
    man = json.load(open(tmp_path / "out" / "manifest.json"))
    assert man["replay_pool"]["sources"] == {"replay/wiki": 3, "fim/wiki": 3}
    train_ids = {
        sp[0]
        for f in (tmp_path / "out").glob("train-*.idx.json")
        for blk in json.load(open(f))
        for sp in blk
    }
    assert train_ids == {f"paper:{i}" for i in range(10)}


def test_a_preset_schedule_ramps_the_pool_share_from_step_zero(tmp_path):
    """§24d: the pool is the FIM stream and a fresh run presets its share by step (train_full --replay-schedule)."""
    pts = RC.parse_schedule("0:0.125,10:0.5,20:0.875")
    assert pts == [(0, 0.125), (10, 0.5), (20, 0.875)]
    for bad in ("5:0.5", "0:0.1,10:0.2,10:0.3", "0:1.5", "0:0.2,5:-0.1"):
        with pytest.raises(ValueError):
            RC.parse_schedule(bad)
    s = _sched(tmp_path, base=pts[0][1])
    s.points = pts
    m = RC.MixedDataset(list(range(400)), [f"r{i}" for i in range(500)], accum=8, epochs=1, seed=7, schedule=s,
                        positions=30 * 8)  # fmt: skip
    per_step = [sum(m.source_of(st * 8 + j)[0] == "replay" for j in range(8)) for st in range(30)]
    assert per_step[:10] == [1] * 10 and per_step[10:20] == [4] * 10 and per_step[20:] == [7] * 10
    assert m.replay_consumed(30) == 10 + 40 + 70


def test_the_pool_bin_packs_its_fim_rows_first_fit(tmp_path, monkeypatch):
    """§24d's pool is the whole FIM stream: its atomic rows go through first_fit_bins (sequential atomic
    packing padded ~15 %), whole in one block each; plain replay rows keep the paragraph rule."""
    import package as P

    (tmp_path / "docs").mkdir()
    with open(tmp_path / "docs" / "plain.jsonl", "w") as fh:
        for i in range(8):
            fh.write(json.dumps({"doc_id": f"plain:{i}", "source": "plain/wiki", "text": f"Plain {i}.",
                                 "max_repeats": 1, "val": False}) + "\n")  # fmt: skip
    with open(tmp_path / "fim.jsonl", "w") as fh:
        for i in range(12):
            fh.write(json.dumps({"doc_id": f"wiki-{i}", "source": "fim/wiki", "text": f"<|fim_prefix|>A {i}.",
                                 "max_repeats": 1, "val": False}) + "\n")  # fmt: skip
    monkeypatch.setattr(P, "load_tokenizer", lambda: None)
    # FIM rows 40 or 22 tokens (+EOS): sequential packing strands the 23s; first fit pairs 41 + 23 = 64
    monkeypatch.setattr(P, "tokenize_docs", lambda tok, ds, **kw: [[[7] * (40 if d["doc_id"].endswith(("0", "2", "4", "6", "8")) else 22)] for d in ds])  # fmt: skip
    monkeypatch.setattr(P, "_git_commit", lambda: "test")
    calls = []
    real = P.first_fit_bins
    monkeypatch.setattr(P, "first_fit_bins", lambda lengths, seq, **kw: calls.append(list(lengths)) or real(lengths, seq, **kw))  # fmt: skip
    args = types.SimpleNamespace(docs=str(tmp_path / "docs"), replay=str(tmp_path / "fim.jsonl"), replay_tokens=0,
                                 mix="", out=str(tmp_path / "out"), seq=64, seed=1, limit=0, replay_pool=True)  # fmt: skip
    P.stage1(args)
    assert sorted(calls[-1]) == sorted([41] * 6 + [23] * 6)  # the pool's atomic rows, first fit
    pool = [blk for f in sorted((tmp_path / "out").glob("pool-replay-*.idx.json")) for blk in json.load(open(f))]
    seen = collections.Counter(sp[0] for blk in pool for sp in blk)
    assert set(seen) == {f"wiki-{i}" for i in range(12)} and set(seen.values()) == {1}  # each whole, once
    assert len(pool) <= 9  # sequential packing of the worst order takes 12
