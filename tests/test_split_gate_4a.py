"""The split's card gate, step 4a (dev/moe_stream/split/rung4.py), without a model: what its runs are given, and that it stops
when the member's sum joins wrongly, when an all-reduce is added, and when all its runs are of the same wrong model.
"""

import contextlib
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SPLIT = Path(__file__).resolve().parents[1] / "dev" / "moe_stream" / "split"
N, EMBD, VOCAB = 6, 8, 32
SERVED = {
    "LLAMA_MOE_STREAM_SKIP_WAVES": "1",
    "LLAMA_MOE_STREAM_WAVE_SUMK": "1",
    "LLAMA_MOE_STREAM_PACKED": "/another/model's/pack",
}


@pytest.fixture
def rung4(monkeypatch):
    monkeypatch.syspath_prepend(str(SPLIT))
    for name in ("rung3", "rung3_real", "rung4"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("rung4")


@pytest.fixture
def window(rung4, tmp_path):
    """4a with the driver and the member replaced: ``joined`` is how often the member's sum enters, ``extra`` the all-reduces a split
    run adds, ``waves`` what reading the prompt in waves adds to the logits."""

    def make(joined=1.0, extra=0, waves=0.0):
        w = rung4.Window.__new__(rung4.Window)
        w.a = types.SimpleNamespace(model=None, placement=None, gate_placement=tmp_path / "p.json", threads=1)  # fmt: skip
        w.runs, w.env, w.results, w.failed, w.seen = tmp_path, dict(SERVED), {}, [], {}
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((N, VOCAB), dtype=np.float32)
        local = rng.standard_normal((N - 1, EMBD), dtype=np.float32)
        sent = rng.standard_normal((N - 1, EMBD), dtype=np.float32)
        other_model = 5 * rng.standard_normal((N, VOCAB), dtype=np.float32)

        def mock(name, *extra_args):
            if "--log-replies" in extra_args:
                sent.tofile(extra_args[extra_args.index("--log-replies") + 1])
            return types.SimpleNamespace(stop=lambda: None)

        def cuda(name, *args, env=None, split=False, mock=False, **_):
            w.seen[name] = (args, env, w.a.model)
            at = logits if "--read-one" in args else logits + waves * other_model
            at.astype(np.float32).tofile(tmp_path / f"{name}.logits")
            (tmp_path / f"{name}.ids").write_text("1\n" * N)
            sums = joined if split and ".zero." not in name else 0.0
            (local + np.float32(sums) * sent).tofile(tmp_path / f"{name}.dump")
            calls = 10 + (extra if split else 0)
            return {"end": "complete", "allreduces": calls, "allreduce_bytes": 100, "split": {"pairs": 3}}  # fmt: skip

        w.mock, w.cuda = mock, cuda
        return w

    return make


def test_4a_passes_and_every_run_reads_its_prompt_as_the_served_model_does(
    rung4, window
):
    w = window()
    w.step_4a()
    assert w.failed == []
    assert set(w.seen) == {f"4a.{n}.0" for n in ("local", "floor", "one", "split", "again", "zero")}  # fmt: skip
    for args, env, model in w.seen.values():
        assert model == rung4.GATE_MODEL
        assert {k: v for k, v in env.items() if k.startswith("LLAMA_")} == {
            "LLAMA_MOE_STREAM_SKIP_WAVES": "1",
            "LLAMA_MOE_STREAM_WAVE_SUMK": "1",
        }
    assert [n for n, (args, *_) in w.seen.items() if "--read-one" in args] == ["4a.one.0"]  # fmt: skip


@pytest.mark.parametrize(
    "fault, says",
    [
        ({"joined": 2.0}, "THE JOIN"),
        ({"joined": 0.5}, "THE JOIN"),
        ({"joined": 0.0}, "THE JOIN"),
        ({"extra": 1}, "no new all-reduce"),
        ({"waves": 1.0}, "the prompt's waves read the model"),
    ],
)
def test_4a_stops_on_a_fault(rung4, window, fault, says):
    with pytest.raises(rung4.Stop, match=says):
        window(**fault).step_4a()


def test_the_inputs_4a_reads_are_the_ones_gate_inputs_makes(rung4, monkeypatch):
    made = (SPLIT / "gate_inputs.sh").read_text()
    seen = {}

    class Stopped(Exception):
        pass

    def look(a):
        seen.update(vars(a))
        raise Stopped

    monkeypatch.setattr(rung4, "Window", look)
    monkeypatch.setattr(rung4, "Lock", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(sys, "argv", ["rung4.py", "rehearse"])
    with pytest.raises(Stopped):
        rung4.main()
    for path in (seen["experts"], seen["gate_placement"]):
        assert f"=$A/inputs/{path.name}" in made
    assert rung4.GATE_MODEL.name in made


def test_the_mock_knows_the_gate_models_experts(rung4):
    assert importlib.import_module("mock_experts").ACTIVATION["qwen3moe"] == "silu"
