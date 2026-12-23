"""The member server's test inputs (dev/moe_stream/split): the wire vectors the C++ codec is held to, and the mock
client's reading of a request trace and of the reference its machine's own llama.cpp made of it.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

SPLIT = Path(__file__).resolve().parents[1] / "dev" / "moe_stream" / "split"


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(SPLIT))

    def load(name):
        sys.modules.pop(name, None)
        return importlib.import_module(name)

    return load


def test_the_committed_vectors_are_what_the_wire_module_writes(tool):
    assert (SPLIT / "wire_vectors.txt").read_text() == tool("wire_vectors").text()


def test_every_refused_vector_names_its_code(tool):
    refused = tool("wire_vectors").refused()
    codes = {name: code for name, _raw, code in refused}
    assert codes["bad-magic"] == "BAD_FRAME"
    assert codes["eval-k-over"] == "BAD_REQUEST"
    assert set(codes.values()) == {"BAD_FRAME", "BAD_REQUEST"}


N_EMBD, K, LAYERS = 4, 2, (1, 2)


def _trace(tool, tmp_path, skip=()):
    """A trace of 5 tokens x 2 layers, less the (token, layer) in ``skip``; x is the record's index."""
    mm = tool("mock_model")
    trace = tool("trace")
    keys = [(t, b) for t in range(5) for b in LAYERS if (t, b) not in skip]
    rec = np.zeros(len(keys), trace.record_dtype(K, N_EMBD))
    for i, (t, b) in enumerate(keys):
        rec[i]["seq"], rec[i]["layer"], rec[i]["token"], rec[i]["n_tok"] = i, b, t, 1
        rec[i]["ids"] = [3, -1]
        rec[i]["weights"] = [0.5, 0]
        rec[i]["x"] = i
    digest = "sha256:" + "ab" * 32
    path = tmp_path / "trace.bin"
    path.write_bytes(trace.header(N_EMBD, K, len(rec), digest, digest) + rec.tobytes())
    placement = mm.Placement(
        path="",
        hash=bytes.fromhex("ab" * 32),
        fingerprint=bytes.fromhex("ab" * 32),
        n_embd=N_EMBD,
        n_expert=8,
        k=K,
        member_index=0,
        held={b: np.array([3]) for b in LAYERS},
    )
    return mm, mm.TraceFile(path, placement), keys


def test_one_row_requests_are_the_records_in_order(tool, tmp_path):
    _mm, source, keys = _trace(tool, tmp_path)
    got = list(source.requests(3))
    assert [(t, b) for t, b, _req, _index in got] == [k for k in keys if k[0] < 3]
    ids, _weights, x = got[1][2]
    assert ids.shape == (1, K) and x.tolist() == [[1.0] * N_EMBD]


def test_a_batch_is_one_layer_of_consecutive_tokens(tool, tmp_path):
    _mm, source, keys = _trace(tool, tmp_path, skip={(0, 2)})
    got = [(t, b, index) for t, b, _req, index in source.requests(5, rows=2)]
    # layer 2 is absent for token 0, so its first batch is; token 4 has no partner
    assert [(t, b) for t, b, _index in got] == [(0, 1), (2, 1), (2, 2)]
    assert [keys[i] for i in got[1][2]] == [(2, 1), (3, 1)]


def test_a_reference_is_read_beside_its_flags(tool, tmp_path):
    mm, _source, _keys = _trace(tool, tmp_path)
    y = np.arange(3 * N_EMBD, dtype="<f4").reshape(3, N_EMBD)
    head = b"SPLTREF1" + np.array([1, N_EMBD, 3, 0], "<u4").tobytes()
    raw = head + bytes(64 - len(head)) + y.tobytes() + bytes([1, 0, 2])
    path = tmp_path / "ref.bin"
    path.write_bytes(raw)
    ref = mm.ReferenceFile(path, N_EMBD, 3)
    assert np.array_equal(ref.y, y) and ref.flags.tolist() == [1, 0, 2]
    with pytest.raises(ValueError, match="not a reference for this trace"):
        mm.ReferenceFile(path, N_EMBD, 4)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="cut short"):
        mm.ReferenceFile(path, N_EMBD, 3)
