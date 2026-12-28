"""onboarding/card_fit.py: what a layer-split config takes on each card, before anything is loaded (2026-12-28), and the sweep's points for a
model whose experts are in tiers (onboarding/slot_sweep.py).

Nothing priced a streamed model's cards: the KV preflight says "cards NOT checked". Pinned: where the loader puts each layer, what lies with
it, how a context's own reservation is read, and that a point that cannot fit is refused by name with nothing started.
"""

from __future__ import annotations

import importlib
import logging
from types import SimpleNamespace

import pytest
from conftest import TIERED_BYTES as EXPERT
from conftest import make_config
from conftest import tiered_model as stated
from conftest import write_tiered_gguf as write_moe

import core.config as C
from onboarding import card_fit as F

SW = importlib.import_module("onboarding.slot_sweep")

#: what the context of Kimi K3.1 Pro said of itself (2026-12-28, 114,688 cells, micro-batches of 2,048, two sequences)
SAID = """
llama_kv_cache: size = 3024.00 MiB (114688 cells,  24 layers,  2/1 seqs), K (f16): 3024.00 MiB, V (f16):    0.00 MiB
llama_memory_recurrent: size =  886.22 MiB (     2 cells,  93 layers,  2 seqs  0 rs_seq), R (f32):   58.22 MiB, S (f32):  828.00 MiB, P (f32):    0.00 MiB
llama_kv_cache: size =  672.00 MiB (114688 cells,  24 layers,  2/1 seqs), K (f16):  672.00 MiB, V (f16):    0.00 MiB
sched_reserve:        CPU compute buffer size =  3232.05 MiB
"""


@pytest.mark.parametrize(
    "ngl, shares, want",
    [
        (4, [1, 1], [0, 0, 1, 1]),  # three layers and the output
        (-1, [1, 1], [0, 0, 1, 1]),
        (99, [1, 1], [0, 0, 1, 1]),
        (4, [1, 3], [0, 1, 1, 1]),
        (2, [1, 1], [None, None, 0, 1]),
        (0, [1, 1], [None] * 4),
    ],
)
def test_layers_lie_where_the_loader_puts_them(ngl, shares, want):
    assert F.placed(3, ngl, shares) == want


def test_kimis_66_of_94():
    got = F.placed(93, 66, [49.0, 51.0])
    assert got[:28] == [None] * 28 and [got.count(0), got.count(1)] == [33, 33]


def test_a_reservation_is_read_from_what_the_context_says():
    r = F.read_reservation(SAID)
    assert (r.kv, r.state, r.compute) == (3696.0, 886.22, 3232.05)
    with pytest.raises(F.NoPrice, match="compute buffer"):
        F.read_reservation("llama_kv_cache: size = 1.00 MiB (")


@pytest.fixture
def toy(tmp_path):
    return write_moe(tmp_path / "toy.gguf")


def _model(toy, **more):
    given = {"split_mode": "layer", "tensor_split": [1.0, 1.0], "n_gpu_layers": -1, **more}  # fmt: skip
    return make_config(model_extra=stated(toy, **given))


def test_a_card_holds_its_layers_their_slots_their_context_and_a_pool(toy, monkeypatch):
    c = _model(toy)
    price = F.price(c, F.Reservation(kv=30.0, state=0.0, compute=100.0))
    # card 0: layers 0 and 1; card 1: layer 2 and the output. Each layer of the toy has a F32 tensor of 128 x 256; the experts are streamed
    dense, slot = 128 * 256 * 4 / 2**20, EXPERT / 2**20
    assert price.parts[0]["weights"] == pytest.approx(2 * dense)
    assert price.parts[1]["weights"] == pytest.approx(dense)
    assert [p["slots"] for p in price.parts] == [pytest.approx(2 * slot)] * 2
    assert [p["context"] for p in price.parts] == [
        20.0,
        10.0,
    ]  # no list of heads: every layer alike
    assert [p["prompt pool"] for p in price.parts] == [pytest.approx(3 * slot)] * 2
    assert [p["compute"] for p in price.parts] == [100.0] * 2
    assert price.over() == []


def test_what_cannot_fit_is_said_by_card(toy, monkeypatch):
    price = F.price(_model(toy), F.Reservation(kv=0.0, state=0.0, compute=23_800.0))
    (line,) = price.over()  # card 0 carries the desktop
    assert line.startswith("card 0") and "23,723" in line and "compute 23,800" in line
    assert "card 1" in price.tight()[0]  # it fits only if nothing else is needed


def test_a_tensor_split_has_no_price(toy):
    with pytest.raises(F.NoPrice, match="layer split"):
        F.price(_model(toy, split_mode="tensor"), F.Reservation(0, 0, 0))


# ── the sweep's points ───────────────────────────────────────────────────────


def _args(*argv):
    return SW.build_parser().parse_args(["--config", "kimi-k3.1-pro", *argv])


def _raw():
    path = C.resolve_config_path("kimi-k3.1-pro")
    return C._resolve_raw_config(path, logging.getLogger("t"))[0]


def test_a_points_settings_go_into_the_config():
    a = _args("--slots", "3", "--ctx", "32768", "--ubatch", "4096", "--host-gib", "60", "--leans", "0,0.5")  # fmt: skip
    m = C.Config(**C.keep_nothing(SW.point(_raw(), a))).model
    assert (m.moe_stream_slots, m.n_ctx, m.n_batch, m.n_ubatch, m.moe_stream_host_gib) == (3, 32768, 4096, 4096, 60)  # fmt: skip
    # one load serves both leans: it boots exact, and a request states the other
    assert m.moe_stream_lean is None and m.moe_stream_lean_max == 0.5


def test_a_point_keeps_what_it_does_not_name():
    raw, m = _raw(), _raw()["model"]
    got = SW.point(raw, _args("--slots", "0", "--ctx", "114688"))["model"]
    for key in ("n_ubatch", "n_batch", "moe_stream_host_gib", "n_gpu_layers"):
        assert got[key] == m[key]


def test_the_configs_own_lean_is_what_is_paired_with_exact():
    raw = _raw()
    raw["model"]["moe_stream_lean"] = 1.0
    a = _args("--slots", "2", "--ctx", "8192", "--leans", "config")
    SW.point(raw, a)
    assert a.leans == [0.0, 1.0]
    with pytest.raises(SystemExit, match="states no lean"):
        SW.point(_raw(), _args("--slots", "2", "--ctx", "8192", "--leans", "config"))


def test_a_store_is_not_given_to_a_model_without_one():
    a = SW.build_parser().parse_args(["--slots", "12", "--ctx", "8192", "--host-gib", "9"])  # fmt: skip
    raw = C._resolve_raw_config(C.resolve_config_path("mimo-v2.6-pro"), logging.getLogger("t"))[0]  # fmt: skip
    with pytest.raises(SystemExit, match="--host-gib.*mimo-v2.6-pro states no store"):
        SW.point(raw, a)


def test_a_point_that_cannot_fit_starts_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(SW.sys, "argv", ["sweep", "--config", "kimi-k3.1-pro", "--slots", "4", "--ctx", "114688",
                                         "--ubatch", "4096", "--out", str(tmp_path)])  # fmt: skip
    monkeypatch.setattr(SW, "run_worker", lambda *a: pytest.fail("a load"))

    class Over:
        def table(self):
            return "the table"

        def over(self):
            return ["card 0 wants 30,000 MiB of 23,723"]

    monkeypatch.setattr(F, "of", lambda config: Over())
    with pytest.raises(SystemExit, match="slots 4.*4,096.*114,688.*cannot fit.*card 0 wants 30,000"):  # fmt: skip
        SW.main()


def test_the_document_is_cut_to_the_prompt_asked_for():
    count = lambda text: len(text.split())  # noqa: E731
    text = SW.cut("a b c d e f g h", 5, count)
    assert count(text) == 5
    assert count(SW.cut("a b", 5, count)) == 5  # repeated where it is short


def test_a_prompt_of_one_micro_batch_has_a_speed():
    """The engine ends its prefill span before the last prompt batch is decoded, so the sweep reads the first token's."""
    r = SimpleNamespace(fresh_prefill_tokens=4096, generated_tokens=257, prefill_ms=1.0, decode_ms=127_999.0, first_token_ms=64_000.0)  # fmt: skip
    got = SW.speeds(r)
    assert got["read_tok_s"] == 64.0 and got["prefill_s"] == 64.0
    # the first token comes with the prompt: 256 are written in the 64 s after it
    assert got["gen_tok_s"] == 4.0 and got["decode_s"] == 64.0


def test_a_completion_without_a_first_token_has_no_speed():
    r = SimpleNamespace(fresh_prefill_tokens=9, generated_tokens=0, prefill_ms=1.0, decode_ms=5.0, first_token_ms=0.0)  # fmt: skip
    got = SW.speeds(r)
    assert got["read_tok_s"] is None and got["gen_tok_s"] is None
