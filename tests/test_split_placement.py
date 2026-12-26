"""The split's placement tool: the file both machines read, and the hash they compare.

`dev/moe_stream/split/placement.py` (rig + Mac split, rung 1, 2026-12-22) ranks a streamed
MoE model's experts from routing logs and writes the placement file a member machine
loads its experts from. Both machines compare the file's hash and the model's
fingerprint at boot (PLAN.md section 6), and a C++ member will recompute the hash from
its canonical text, so these are load-bearing: the same inputs must give the same bytes,
the canonical text must not drift, and the member's budget must never be exceeded.

The tool is loaded by path because dev/ is not a package; a missing tool should fail
here, loudly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "dev" / "moe_stream" / "split" / "placement.py"

ARCH = "toy"
N_EXPERT = 8
N_USED = 2
D, M = 8, 4  # embedding and expert width: one expert is 3 x D x M F32 = 384 bytes
BLOCKS = (1, 2)
EXPERT_BYTES = 3 * D * M * 4


def _tool():
    spec = importlib.util.spec_from_file_location("split_placement", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules["split_placement"] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


P = _tool()


# ── builders: a tiny GGUF set and a routing log ─────────────────────────────────────


def _gguf_string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _tensors(perturb: str | None = None, width: int = D) -> list:
    """(name, dims in ggml order, float32 data) for a two-layer toy MoE; ``width``: what an expert takes and gives."""
    out = []
    for b in BLOCKS:
        for name, dims in (
            (f"blk.{b}.ffn_gate_exps.weight", (width, M, N_EXPERT)),
            (f"blk.{b}.ffn_up_exps.weight", (width, M, N_EXPERT)),
            (f"blk.{b}.ffn_down_exps.weight", (M, width, N_EXPERT)),
            (f"blk.{b}.ffn_gate_inp.weight", (D, N_EXPERT)),
            (f"blk.{b}.exp_probs_b.bias", (N_EXPERT,)),
        ):
            n = int(np.prod(dims))
            data = (np.arange(n, dtype=np.float32) * 0.01 + b).astype(np.float32)
            if name == perturb:
                data[0] += 1.0
            out.append((name, dims, data))
    return out


def write_gguf(path: Path, tensors: list, *, with_kv: bool = True) -> None:
    kv = []
    if with_kv:
        kv = [
            ("general.architecture", 8, _gguf_string(ARCH)),
            (f"{ARCH}.expert_count", 4, struct.pack("<I", N_EXPERT)),
            (f"{ARCH}.expert_used_count", 4, struct.pack("<I", N_USED)),
            (f"{ARCH}.embedding_length", 4, struct.pack("<I", D)),
            (f"{ARCH}.expert_gating_func", 4, struct.pack("<I", 2)),
        ]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, t, v in kv:
        head += _gguf_string(k) + struct.pack("<I", t) + v
    data = b""
    for name, dims, arr in tensors:
        head += _gguf_string(name) + struct.pack("<I", len(dims))
        head += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", 0, len(data))
        data += arr.tobytes() + bytes(-len(arr.tobytes()) % 32)
    head += bytes(-len(head) % 32)
    path.write_bytes(head + data)


def write_log(path: Path, rows: list, *, n_expert: int = N_EXPERT, n_embd: int = D):
    """rows: (layer, [expert ids]) one-token records, in the order the run made them."""
    out = b""
    for layer, ids in rows:
        n_ids = len(ids)
        out += struct.pack("<6i", 0x524F5554, layer, n_ids, n_expert, n_embd, 1)
        out += np.asarray(ids, np.int32).tobytes() + bytes(n_ids) + bytes(2 * n_expert)
        out += np.full(n_embd, 0.5, np.float32).tobytes()
    path.write_bytes(out)


def skewed_rows(n_tokens: int = 60, seed: int = 3) -> list:
    """A routing with a few popular experts a layer, so a ranking has something to find."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, N_EXPERT + 1)
    rows = []
    for _ in range(n_tokens):
        for b in BLOCKS:
            perm = np.roll(np.arange(N_EXPERT), b)
            ids = rng.choice(N_EXPERT, N_USED, replace=False, p=p / p.sum())
            rows.append((b, perm[ids].tolist()))
    return rows


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    write_gguf(d / "toy.gguf", _tensors())
    return d


@pytest.fixture
def log_path(tmp_path):
    p = tmp_path / "routing.bin"
    write_log(p, skewed_rows())
    return p


def _build(model_dir, log_path, budget, allocation="even", policy="misses"):
    model = P.read_model(model_dir)
    log = P.read_log(log_path)
    fp = P.fingerprint(model)
    return P.build(
        model,
        fp,
        [log],
        budget_bytes=budget,
        slots=2,
        policy=policy,
        allocation=allocation,
    )


# ── the hash ────────────────────────────────────────────────────────────────────────


def test_the_canonical_text_is_the_documented_one():
    """A C++ member recomputes the hash from this text; it must not drift."""
    fp = "sha256:" + "ab" * 32
    members = [{"2": [5, 1], "1": [3, 0, 7]}]
    text = P.canonical_text(fp, "activations", 98304, members)
    assert text == (
        "moe-split-placement/1\n"
        f"fingerprint {fp}\n"
        "mode activations\n"
        "budget_bytes 98304\n"
        "member 0\n"
        "layer 1 0 3 7\n"
        "layer 2 1 5\n"
    )
    digest = hashlib.sha256(text.encode("ascii")).hexdigest()
    assert P.placement_hash(fp, "activations", 98304, members) == f"sha256:{digest}"


def test_the_hash_is_stable_and_catches_a_changed_expert(model_dir, log_path):
    placement = _build(model_dir, log_path, 6 * EXPERT_BYTES)
    assert P.verify(placement, P.read_model(model_dir)) == []
    # re-serialised differently (other key order, no indent): the same placement
    again = json.loads(json.dumps(placement, sort_keys=False))
    assert P.verify(again) == []
    layers = again["members"][0]["layers"]
    block = next(b for b, v in layers.items() if v)
    swap = next(e for e in range(N_EXPERT) if e not in layers[block])
    layers[block] = sorted(layers[block][1:] + [swap])
    assert any("hash" in e for e in P.verify(again))


# ── deterministic output ────────────────────────────────────────────────────────────


def test_the_same_inputs_write_the_same_bytes(model_dir, log_path, tmp_path):
    outs = []
    for i in range(2):
        out = tmp_path / f"p{i}.json"
        argv = [
            "--model",
            str(model_dir),
            "--log",
            str(log_path),
            "--budget-bytes",
            str(5 * EXPERT_BYTES),
            "--slots",
            "2",
            "--out",
            str(out),
        ]
        assert P.main(argv) == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    assert (
        P.main(["--verify", str(tmp_path / "p0.json"), "--model", str(model_dir)]) == 0
    )


def test_a_placement_is_carried_over_to_another_model_of_the_shape(
    model_dir, log_path, tmp_path
):
    """The same model with another always-on part: the same experts and follow table under its own fingerprint, a file
    named by it, and a provenance that says whose routing was ranked."""
    old = _build(model_dir, log_path, 6 * EXPERT_BYTES)
    path = tmp_path / "old.json"
    path.write_text(P.dumps(old))
    other = tmp_path / "other"
    other.mkdir()
    write_gguf(other / "toy.gguf", _tensors(perturb="blk.2.ffn_gate_inp.weight"))
    argv = ["--restamp", str(path), "--model", str(other), "--name", "toy-b"]
    assert P.main([*argv, "--out", str(tmp_path)]) == 0
    fp = P.fingerprint(P.read_model(other))
    new = json.loads((tmp_path / f"toy-b.{fp[7:19]}.0g.json").read_text())
    assert new["model"]["fingerprint"] == fp != old["model"]["fingerprint"]
    assert new["hash"] != old["hash"] and P.verify(new, P.read_model(other)) == []
    kept = json.loads(P.dumps(old))
    assert (new["members"], new["follow"]) == (kept["members"], kept["follow"])
    assert new["provenance"]["ranked_on"]["hash"] == old["hash"]
    kept["members"][0]["layers"]["1"] = [0]
    with pytest.raises(ValueError, match="its content is not what its hash"):
        P.restamped(kept, P.read_model(other), fp, "edited.json")


def test_a_placement_from_a_calibration_passs_counts(model_dir, tmp_path):
    """llama-imatrix's use counts in place of a routing log: the most used experts within the budget, and the counts as
    the follow table. A file that is not whole tokens of different experts is refused.
    """
    counts = {1: [9, 1, 8, 1, 1, 0, 0, 0], 2: [0, 0, 1, 1, 1, 7, 10, 0]}
    path, out = tmp_path / "m.experts.tsv", tmp_path / "p.json"
    path.write_text("".join(f"{b}\t" + "\t".join(map(str, c)) + "\n" for b, c in counts.items()))  # fmt: skip
    argv = ["--model", str(model_dir), "--budget-bytes", str(4 * EXPERT_BYTES)]
    argv += ["--allocation", "uneven", "--out", str(out)]
    assert P.main([*argv, "--counts", str(path)]) == 0
    placement = json.loads(out.read_text())
    assert placement["members"][0]["layers"] == {"1": [0, 2], "2": [5, 6]}
    assert placement["follow"]["misses"]["2"][6] == 1.0  # ten uses in ten tokens
    assert P.verify(placement, P.read_model(model_dir)) == []
    path.write_text("1\t20\t0\t0\t0\t0\t0\t0\t0\n")
    with pytest.raises(ValueError, match="not 2 different experts a token"):
        P.main([*argv, "--counts", str(path)])


def test_the_fingerprint_names_the_weights_not_the_files(tmp_path):
    whole = tmp_path / "whole"
    whole.mkdir()
    write_gguf(whole / "toy.gguf", _tensors())
    split = tmp_path / "split"
    split.mkdir()
    tensors = _tensors()
    write_gguf(split / "toy-00001-of-00002.gguf", tensors[:4])
    write_gguf(split / "toy-00002-of-00002.gguf", tensors[4:], with_kv=False)
    changed = tmp_path / "changed"
    changed.mkdir()
    write_gguf(changed / "toy.gguf", _tensors(perturb="blk.2.ffn_up_exps.weight"))
    fp = P.fingerprint(P.read_model(whole))
    assert fp == P.fingerprint(P.read_model(split / "toy-00002-of-00002.gguf"))
    assert fp != P.fingerprint(P.read_model(changed))


# ── the budget ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "budget",
    [
        pytest.param(0, id="nothing"),
        pytest.param(EXPERT_BYTES - 1, id="less-than-one-expert"),
        pytest.param(EXPERT_BYTES, id="one-expert"),
        pytest.param(5 * EXPERT_BYTES + 100, id="an-odd-count-and-change"),
        pytest.param(len(BLOCKS) * N_EXPERT * EXPERT_BYTES, id="every-expert-exactly"),
        pytest.param(10**12, id="more-than-the-model"),
    ],
)
@pytest.mark.parametrize("allocation", ["even", "uneven"])
def test_the_budget_is_respected_and_filled(model_dir, log_path, budget, allocation):
    placement = _build(model_dir, log_path, budget, allocation)
    layers = placement["members"][0]["layers"]
    used = sum(len(v) for v in layers.values()) * EXPERT_BYTES
    assert placement["budget"]["bytes_used"] == used <= budget
    every = len(BLOCKS) * N_EXPERT
    assert used + EXPERT_BYTES > budget or placement["budget"]["experts"] == every
    if allocation == "even":
        counts = [len(v) for v in layers.values()]
        assert max(counts) - min(counts) <= 1
    assert P.verify(placement) == []


def test_the_member_holds_the_most_missed_experts(model_dir, log_path):
    """Ranking by card misses: with room for one expert a layer, each layer's pick is
    the expert the replay's slots missed most (the plan's corrected rule)."""
    log = P.read_log(log_path)
    misses = P.simulate(log, 2, tally=(0, log.n_tokens)).misses
    placement = _build(model_dir, log_path, len(BLOCKS) * EXPERT_BYTES)
    for i, b in enumerate(log.layers):
        top = int(np.lexsort((np.arange(N_EXPERT), -misses[i]))[0])
        assert placement["members"][0]["layers"][str(b)] == [top]


# ── the replay ──────────────────────────────────────────────────────────────────────


def test_the_replay_evicts_by_the_loaders_rule_and_never_loads_the_members(tmp_path):
    """Two slots, one expert a token: 0 0 1 2 1. The loader's rule evicts expert 1
    (used once) for 2, not the least recent 0 (used twice), so 1 is loaded again.
    With expert 2 on the member, nothing is evicted and 2 is never loaded."""
    p = tmp_path / "tiny.bin"
    write_log(p, [(1, [e]) for e in (0, 0, 1, 2, 1)], n_expert=4, n_embd=4)
    log = P.read_log(p)
    assert P.simulate(log, 2).loads.tolist() == [1, 0, 1, 1, 1]
    split = P.simulate(log, 2, remote={1: [2]})
    assert split.loads.tolist() == [1, 0, 1, 0, 0]
    assert split.remote.tolist() == [0, 0, 0, 1, 0]


def test_a_log_that_does_not_match_the_model_is_refused(model_dir, tmp_path):
    p = tmp_path / "other.bin"
    write_log(p, [(b, [0, 1]) for _ in range(3) for b in BLOCKS], n_expert=16)
    with pytest.raises(ValueError, match="not the model's"):
        _build(model_dir, p, EXPERT_BYTES)
    torn = tmp_path / "torn.bin"
    torn.write_bytes((tmp_path / "other.bin").read_bytes()[:-3])
    with pytest.raises(ValueError, match="whole records"):
        P.read_log(torn)


def test_the_width_is_the_experts_and_not_the_models(tmp_path):
    """Kimi K3.1 projects the hidden state (7,168) down to 3,584 before its experts and up again after them. What crosses
    to the member, and what the loader logs, is what an expert takes; the file's n_embd is that (2026-12-26).
    """
    narrow = D // 2
    d = tmp_path / "latent"
    d.mkdir()
    write_gguf(d / "toy.gguf", _tensors(width=narrow))
    log = tmp_path / "narrow.bin"
    write_log(log, skewed_rows(), n_embd=narrow)
    doc = _build(d, log, 4 * EXPERT_BYTES)
    assert doc["model"]["n_embd"] == narrow
    assert P.verify(doc, P.read_model(d)) == []
    wide = tmp_path / "wide.bin"
    write_log(wide, skewed_rows())  # the model's own width: another graph's log
    with pytest.raises(ValueError, match="not the model's"):
        _build(d, wide, EXPERT_BYTES)


def test_experts_of_two_widths_are_refused(tmp_path):
    """One request carries one width: a layer that takes another cannot be the member's."""
    first, second = _tensors(), _tensors(width=D // 2)
    write_gguf(tmp_path / "toy.gguf", first[:5] + second[5:])
    with pytest.raises(ValueError, match="one width"):
        P.read_model(tmp_path / "toy.gguf").expert_width


def test_the_readers_file_is_the_generated_tokens_or_the_whole_text(tmp_path):
    """routing_reader.cpp's file: two layers, three tokens of which the first is the prompt."""
    p = tmp_path / "text.routing"
    ids = np.arange(3 * 2 * N_USED, dtype=np.int16) % N_EXPERT
    head = [P.READER_MAGIC, 3, len(BLOCKS), N_USED, N_EXPERT, 1, *BLOCKS]
    p.write_bytes(np.array(head, np.int32).tobytes() + ids.tobytes())
    log = P.read_log(p)
    assert (log.n_tokens, log.layers, log.n_expert) == (2, list(BLOCKS), N_EXPERT)
    assert log.ids.tolist() == ids.reshape(-1, N_USED)[2:].tolist()
    assert (
        P.read_routing(p, whole=True).ids.tolist() == ids.reshape(-1, N_USED).tolist()
    )


def test_a_member_whose_set_moves_is_replayed_from_the_record_it_moves_at(tmp_path):
    """One slot; experts 0 1 0 1. The member takes expert 1 before the last record."""
    p = tmp_path / "tiny.bin"
    write_log(p, [(1, [e]) for e in (0, 1, 0, 1)], n_expert=4, n_embd=4)
    log = P.read_log(p)

    def move(record, layer, state):
        assert layer == 0
        if record == 3:
            assert state.loads[:3].tolist() == [1, 1, 1] and state.slot_of[0] == {0: 0}
            state.held[0].add(1)

    rep = P.simulate(log, 1, move=move, keep_loaded=True)
    assert rep.loads.tolist() == [1, 1, 1, 0]
    assert rep.remote.tolist() == [0, 0, 0, 1]
    assert rep.loaded.ravel().tolist() == [True, True, True, False]
