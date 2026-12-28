"""The tiers of a streamed model's experts (inference/moe_tiers.py; 2026-12-26): card slots, a store in this machine's memory, short-lived
prompt slots. A config states intent (GiB of memory, slots a layer), Python turns it into what the loader takes and refuses what cannot be.

The GGUF is written here: two expert layers, one of them wider, so that an expert's bytes are counted and not assumed.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

import core.config as C
from core.catalog_rules import Rule, check_catalog
from inference import gguf_sizes, llama_compat, moe_tiers
from inference.backends import llama_cpp_backend as B
from inference.load_options import model_options, tier_environment
from inference.moe_tiers import TierPlan, TiersRefused

from tests.conftest import TWO_3090S, machine_with, make_config

GIB = 1024**3
N_EXPERT, N_USED = 32, 4
F32, MXFP4 = 0, 39
#: an expert: 3 tensors of 64 x 32 elements, MXFP4 at 17 bytes per 32
EXPERT = 3 * 64 * 32 // 32 * 17
SWITCHES = tuple(f"LLAMA_MOE_STREAM_{x}" for x in ("HOST_SLOTS", "CARD_SLOTS", "PROMPT_SLOTS", "PROMPT_SUM", "PROMPT_CARDS"))  # fmt: skip
SWEPT = {"LLAMA_MOE_STREAM_PROMPT_SUM": "arriving", "LLAMA_MOE_STREAM_PROMPT_CARDS": "1"}  # fmt: skip


def _s(x: str) -> bytes:
    return struct.pack("<Q", len(x)) + x.encode()


def write_moe(path: Path, *, layers=(1, 2), shape=(64, 32), n_expert=N_EXPERT, kind=MXFP4, biases=False, used=N_USED) -> Path:  # fmt: skip
    """A header alone: nothing here reads a weight. Layer 0 is dense."""
    kv = [("general.architecture", 8, _s("toymoe"))] + [
        (f"toymoe.{k}", 4, struct.pack("<I", v))
        for k, v in (("block_count", 3), ("expert_count", n_expert), ("expert_used_count", used), ("embedding_length", 128))
    ]  # fmt: skip
    a, b = shape
    rows = [("blk.0.ffn_up.weight", F32, (128, 256))]
    for il in layers:
        rows += [(f"blk.{il}.ffn_{w}_exps.weight", kind, (*d, n_expert)) for w, d in (("gate", (a, b)), ("up", (a, b)), ("down", (b, a)))]  # fmt: skip
        rows += [(f"blk.{il}.ffn_down_exps.bias", F32, (a, n_expert))] if biases else []
        rows += [(f"blk.{il}.ffn_up_shexp.weight", F32, (128, 256))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(kv))
    for k, t, v in kv:
        head += _s(k) + struct.pack("<I", t) + v
    for name, t, dims in rows:
        head += _s(name) + struct.pack(f"<I{len(dims)}Q", len(dims), *dims) + struct.pack("<IQ", t, 0)  # fmt: skip
    path.write_bytes(head + b"\0" * 64)
    return path


@pytest.fixture
def gguf(tmp_path):
    return write_moe(tmp_path / "toy.gguf")


def slots_gib(n: float) -> float:
    """The GiB that hold ``n`` experts in each of the two layers."""
    return n * 2 * EXPERT / GIB


def stated(gguf, host=10, card=2, prompt=3, **more) -> dict:
    return {
        "path": str(gguf), "moe_stream": True, "moe_stream_slots": card, "moe_stream_host_gib": slots_gib(host + 0.5),
        "moe_stream_prompt_slots": prompt, "ouro_env": {"LLAMA_MOE_STREAM_SKIP_WAVES": "1"}, **more,
    }  # fmt: skip


# ── the header: what an expert weighs ────────────────────────────────────────


def test_an_experts_bytes_are_read_from_the_header(gguf):
    got = gguf_sizes.expert_geometry(str(gguf))
    assert (got.n_expert, got.n_used) == (N_EXPERT, N_USED)
    assert got.layer_bytes == {1: EXPERT, 2: EXPERT}


def test_every_part_of_a_split_model_is_counted(tmp_path):
    write_moe(tmp_path / "m-00001-of-00002.gguf", layers=(1,))
    write_moe(tmp_path / "m-00002-of-00002.gguf", layers=(2,), shape=(128, 32))
    got = gguf_sizes.expert_geometry(str(tmp_path / "m-00001-of-00002.gguf"))
    assert got.layer_bytes == {1: EXPERT, 2: 2 * EXPERT}


# ── the config's statement becomes counts a layer ────────────────────────────


def test_gib_become_whole_slots_a_layer(gguf):
    plan = moe_tiers.plan(make_config(model_extra=stated(gguf)).model)
    assert plan == TierPlan(card=2, host=10, prompt=3, n_expert=N_EXPERT, n_used=N_USED, host_bytes=10 * 2 * EXPERT, prompt_bytes=3 * EXPERT)  # fmt: skip


def test_a_config_without_tiers_has_no_plan_and_no_header_is_read():
    m = make_config(model_extra={"moe_stream": True, "moe_stream_slots": 12}).model
    assert moe_tiers.plan(m) is None
    assert tier_environment(None) == {}


def test_prompt_slots_alone_are_a_plan_without_a_store(gguf):
    m = make_config(model_extra={"path": str(gguf), "moe_stream": True, "moe_stream_slots": 6, "moe_stream_prompt_slots": 3}).model  # fmt: skip
    plan = moe_tiers.plan(m)
    assert (plan.card, plan.host, plan.prompt, plan.host_bytes) == (6, 0, 3, 0)
    assert tier_environment(plan) == {"LLAMA_MOE_STREAM_PROMPT_SLOTS": "3", **SWEPT}
    assert model_options(m)["moe_stream_slots"] == 6


def test_the_loader_is_told_counts_a_layer(gguf):
    m = make_config(model_extra=stated(gguf, card=0)).model
    assert tier_environment(moe_tiers.plan(m)) == dict(
        zip(SWITCHES, ("10", "0", "3", "arriving", "1"))
    )
    # said once: the card slots of a model with a store go by their own switch
    assert "moe_stream_slots" not in model_options(m)
    m = make_config(model_extra=stated(gguf, card=2)).model
    assert "moe_stream_slots" not in model_options(m)


# ── what the schema refuses ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "change, why",
    [
        ({"moe_stream": False}, "moe_stream_host_gib needs model.moe_stream"),
        ({"moe_stream": False, "moe_stream_host_gib": None}, "moe_stream_prompt_slots needs model.moe_stream"),
        ({"moe_stream_host_gib": 0}, "moe_stream_host_gib must be above 0"),
        ({"moe_stream_slots": None}, "moe_stream_host_gib needs model.moe_stream_slots"),
        ({"moe_stream_prompt_slots": None}, "moe_stream_host_gib needs model.moe_stream_prompt_slots"),
        ({"moe_stream_prompt_slots": 0}, "moe_stream_prompt_slots must be >= 1"),
        ({"moe_stream_slots": -1}, "moe_stream_slots must be >= 0"),
        ({"moe_stream_slots": 0, "moe_stream_host_gib": None}, "moe_stream_slots must be >= 1"),
        ({"ouro_env": {}}, "LLAMA_MOE_STREAM_SKIP_WAVES"),
        ({"ouro_env": {"LLAMA_MOE_STREAM_SKIP_WAVES": "0"}}, "LLAMA_MOE_STREAM_SKIP_WAVES"),
    ],
)  # fmt: skip
def test_a_config_whose_tiers_do_not_hold_together_does_not_load(gguf, change, why):
    make_config(model_extra=stated(gguf))
    with pytest.raises(ValueError, match=why):
        make_config(model_extra={**stated(gguf), **change})


@pytest.mark.parametrize("switch", SWITCHES)
def test_a_tier_is_stated_by_its_field_and_not_in_ouro_env(gguf, switch):
    with pytest.raises(ValueError, match=f"{switch}.*model.moe_stream_"):
        make_config(model_extra={"moe_stream": True, "ouro_env": {switch: "4"}})


# ── what the model's header refuses ──────────────────────────────────────────


@pytest.mark.parametrize(
    "host, why",
    [(3, "3 slots a layer.*4 experts a token"), (33, "33 slots a layer.*32 experts")],
)
def test_a_store_that_cannot_serve_a_token_or_holds_every_expert_is_refused(
    gguf, host, why
):
    with pytest.raises(TiersRefused, match=why):
        moe_tiers.plan(make_config(model_extra=stated(gguf, host=host)).model)


def test_more_card_or_prompt_slots_than_experts_are_refused(gguf):
    for extra in ({"card": 33}, {"prompt": 33}):
        with pytest.raises(TiersRefused, match="33 .*32 experts"):
            moe_tiers.plan(make_config(model_extra=stated(gguf, **extra)).model)


def test_the_prompts_pool_is_a_cards_and_takes_the_widest_layers_expert(tmp_path):
    """One pool serves all of a card's layers in turn (WAVES, 2026-12-26): its slots are not multiplied by the layers, and
    where the cards' memory is the machine's they count there."""
    write_moe(tmp_path / "m-00001-of-00002.gguf", layers=(1,))
    path = write_moe(tmp_path / "m-00002-of-00002.gguf", layers=(2,), shape=(128, 32))
    first = tmp_path / "m-00001-of-00002.gguf"
    m = make_config(model_extra=stated(first, prompt=7)).model
    assert moe_tiers.plan(m).prompt_bytes == 7 * 2 * EXPERT
    be, size = B.LlamaCppBackend(make_config(model_extra=stated(first, prompt=7))), path.stat().st_size  # fmt: skip
    store = moe_tiers.plan(m).host_bytes
    assert be._stream_host_bytes(m, str(first), 2, 5, size, on_host=False) == (0, store)
    _, with_pool = be._stream_host_bytes(m, str(first), 2, 5, size, on_host=True)
    be.config.model.moe_stream_prompt_slots = 1
    _, with_one = be._stream_host_bytes(be.config.model, str(first), 2, 5, size, on_host=True)  # fmt: skip
    assert with_pool - with_one == 6 * 2 * EXPERT


def test_a_header_that_cannot_be_read_refuses_the_tiers_and_not_silently(tmp_path):
    m = make_config(model_extra=stated(tmp_path / "gone.gguf")).model
    with pytest.raises(TiersRefused, match="gone.gguf"):
        moe_tiers.plan(m)
    dense = write_moe(tmp_path / "dense.gguf", layers=())
    with pytest.raises(TiersRefused, match="no routed expert"):
        moe_tiers.plan(make_config(model_extra=stated(dense)).model)


# ── the machine's memory ─────────────────────────────────────────────────────


@pytest.mark.parametrize("cards", [TWO_3090S, ()], ids=["on-the-cards", "cards-unread"])
def test_the_store_and_the_ram_cache_are_counted_together(monkeypatch, gguf, cards):
    """123.4 GiB of memory less the 13 % the preflight keeps for everything else is 107.4 GiB: 96 of experts and a cache of
    8 fit, a cache of 12 does not. The header's bytes are stood in for: the file has none.
    """
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)
    big = {il: 96 * GIB // 1000 for il in range(100)}
    monkeypatch.setattr(gguf_sizes, "expert_geometry", lambda p: gguf_sizes.ExpertGeometry(N_EXPERT, N_USED, big))  # fmt: skip
    machine_with(monkeypatch, physical_gb=123.4 * GIB / 1e9, cards=cards)

    def boot(cache: str):
        env = {"LLAMA_MOE_STREAM_SKIP_WAVES": "1", "LLAMA_MOE_STREAM_RAM_CACHE_GB": cache}  # fmt: skip
        extra = stated(gguf, ouro_env=env) | {"moe_stream_host_gib": 96.0, "n_gpu_layers": -1, "kv_bytes_per_token_measured": 1}  # fmt: skip
        B.LlamaCppBackend(make_config(model_extra=extra))._kv_preflight()

    monkeypatch.setattr(gguf_sizes, "header", lambda p: {**gguf_sizes._facts({"general.architecture": "toymoe", "toymoe.block_count": 3, "toymoe.attention.head_count": 1, "toymoe.embedding_length": 8}.get)})  # fmt: skip
    boot("8")
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        boot("12")


def test_an_unreadable_model_refuses_before_the_preflight_gives_up_on_it(tmp_path):
    """The preflight lets a load through that it cannot size; a store whose slots cannot be counted is not one."""
    be = B.LlamaCppBackend(make_config(model_extra=stated(tmp_path / "gone.gguf")))
    with pytest.raises(TiersRefused):
        be._kv_preflight()


# ── the bundle: one that would not see the switches ──────────────────────────


def backend(monkeypatch, gguf, tmp_path, *, library: bytes, counters: dict, **extra):
    """A backend whose bundle's libllama holds ``library`` and whose loader then reports ``counters``."""
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "libllama.so.0").write_bytes(library)
    monkeypatch.setattr(B, "bundle_lib_dir", lambda: str(tmp_path / "lib"))
    monkeypatch.setattr(llama_compat.ouro_module().loaded(), "caps", {"moe_stream_lean"})  # fmt: skip
    for k in (*SWITCHES, "LLAMA_MOE_STREAM_SKIP_WAVES"):
        monkeypatch.setenv(k, "before")
    seen: dict = {}

    def load(*a, **k):
        seen.update({s: os.environ.get(s) for s in SWITCHES})
        return SimpleNamespace(_model=SimpleNamespace(moe_stream_counters=lambda: counters), close=lambda: seen.update(closed=True))  # fmt: skip

    monkeypatch.setattr(llama_compat, "llama_class", lambda: load)
    return B.LlamaCppBackend(make_config(model_extra=stated(gguf, **extra))), seen


KNOWS = b"\0".join(s.encode() for s in SWITCHES)
LOADED = {"card_slots": 2, "host_slots": 10, "prompt_slots": 3, "prompt_cards": 1, "prompt_sum_ordered": 0}  # fmt: skip


def test_the_switches_are_in_place_at_the_load(monkeypatch, gguf, tmp_path):
    be, seen = backend(monkeypatch, gguf, tmp_path, library=KNOWS, counters=LOADED)
    be._create_primary_instance()
    assert seen == dict(zip(SWITCHES, ("10", "2", "3", "arriving", "1")))


def test_a_bundle_that_does_not_know_a_switch_is_refused_before_the_load(
    monkeypatch, gguf, tmp_path
):
    from ouro_llama import UnsupportedOption

    be, seen = backend(monkeypatch, gguf, tmp_path, library=KNOWS.replace(b"PROMPT_SLOTS", b"POMPT__SLOTS"), counters=LOADED)  # fmt: skip
    with pytest.raises(UnsupportedOption, match="LLAMA_MOE_STREAM_PROMPT_SLOTS"):
        be._create_primary_instance()
    assert seen == {}


@pytest.mark.parametrize(
    "caps, library, why",
    [(set(), "there", "cannot say what it loaded"), ({"moe_stream_lean"}, "gone", "does not know LLAMA_MOE_STREAM_HOST_SLOTS")],
)  # fmt: skip
def test_a_bundle_that_cannot_be_checked_is_refused_too(
    monkeypatch, gguf, tmp_path, caps, library, why
):
    """One whose loader reports nothing, and one whose library cannot be read: neither is taken on trust."""
    from ouro_llama import UnsupportedOption

    be, seen = backend(monkeypatch, gguf, tmp_path, library=KNOWS, counters=LOADED)
    monkeypatch.setattr(llama_compat.ouro_module().loaded(), "caps", caps)
    if library == "gone":
        monkeypatch.setattr(B, "bundle_lib_dir", lambda: None)
    with pytest.raises(UnsupportedOption, match=why):
        be._create_primary_instance()
    assert seen == {}


@pytest.mark.parametrize("reports", [{**LOADED, "host_slots": 9}, {}], ids=["fewer", "says-nothing"])  # fmt: skip
def test_a_loader_that_made_other_tiers_is_refused_after_the_load(
    monkeypatch, gguf, tmp_path, reports
):
    be, seen = backend(monkeypatch, gguf, tmp_path, library=KNOWS, counters=reports)
    with pytest.raises(TiersRefused, match="host_slots"):
        be._create_primary_instance()
    assert seen["closed"]


def test_a_streamed_model_without_tiers_is_not_asked(monkeypatch, gguf, tmp_path):
    none = {"moe_stream_host_gib": None, "moe_stream_prompt_slots": None}
    be, seen = backend(monkeypatch, gguf, tmp_path, library=b"", counters={}, **none)
    be._create_primary_instance()
    assert set(seen.values()) == {"before"}


# ── health ───────────────────────────────────────────────────────────────────


def test_health_says_the_tiers(gguf):
    from api.graphql_api import _tiers_health

    be = B.LlamaCppBackend(make_config(model_extra=stated(gguf)))
    got = _tiers_health(be.get_health_status())
    assert (got.card_slots, got.host_slots, got.prompt_slots) == (2, 10, 3)
    assert (got.experts, got.experts_used) == (N_EXPERT, N_USED)
    assert got.host_gib == pytest.approx(slots_gib(10))
    plain = B.LlamaCppBackend(make_config())
    assert _tiers_health(plain.get_health_status()) is None


# ── the catalog: large micro-batches belong to prompt slots ──────────────────


@pytest.mark.parametrize(
    "batch, ubatch, prompt, fine",
    [(4096, 4096, 4, True), (4096, 512, 4, False), (256, 256, 4, False), (4096, 4096, None, False)],
)  # fmt: skip
def test_a_streamed_config_reads_prompts_in_512_or_through_prompt_slots(
    tmp_path, batch, ubatch, prompt, fine
):
    import yaml

    raw = C._merge_chain(C.config_chain(C.CONFIGS_DIR / "mimo-v2.6-pro" / "mimo-v2.6-pro.yaml"))  # fmt: skip
    raw["model"] |= {"n_batch": batch, "n_ubatch": ubatch, "moe_stream_prompt_slots": prompt}  # fmt: skip
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(raw))
    found = [f for f in check_catalog(tmp_path) if f.rule is Rule.R4]
    assert [f.item for f in found] == ([] if fine else ["n_batch"])


# ── a loader's switch between two decodes, for a measurement ─────────────────


def test_an_option_reaches_the_loader_and_one_it_does_not_take_is_an_error():
    from ouro_llama import _lib, core

    calls = []
    model = core.Model.__new__(core.Model)
    model.h = 7
    model.lib = SimpleNamespace(ouro_moe_stream_option=lambda h, n, v: calls.append((h, n, v)) or n == b"card_reset")  # fmt: skip
    model.moe_stream_option("card_reset", 1)
    with pytest.raises(ValueError, match="'no_such' = 2"):
        model.moe_stream_option("no_such", 2)
    model.h = None
    assert calls == [(7, b"card_reset", 1), (7, b"no_such", 2)]
    assert set(_lib.CAP_SIGNATURES["moe_stream_option"]) == {"ouro_moe_stream_option"}
    assert _lib.CAPS["moe_stream_option"] == 1 << 19


# ── how a prompt is swept: its sum and its cards ─────────────────────────────


@pytest.mark.parametrize(
    "change, why",
    [
        ({"moe_stream_prompt_slots": None, "moe_stream_host_gib": None, "moe_stream_prompt_sum": "ordered"}, "moe_stream_prompt_sum needs model.moe_stream_prompt_slots"),
        ({"moe_stream_prompt_slots": None, "moe_stream_host_gib": None, "moe_stream_prompt_cards": 1}, "moe_stream_prompt_cards needs model.moe_stream_prompt_slots"),
        ({"moe_stream_prompt_cards": 2, "split_mode": "tensor"}, "needs model.split_mode: layer, not tensor"),
        ({"moe_stream_prompt_cards": 3}, "moe_stream_prompt_cards"),
        ({"moe_stream_prompt_sum": "sorted"}, "moe_stream_prompt_sum"),
        ({"moe_stream_prompt_cards": 2, "ouro_env": {"LLAMA_MOE_STREAM_SKIP_WAVES": "1", "GGML_CUDA_P2P": "1"}}, "GGML_CUDA_P2P, which LLMVP sets"),
    ],
)  # fmt: skip
def test_a_sweep_that_cannot_be_is_refused_by_the_schema(gguf, change, why):
    with pytest.raises(ValueError, match=why):
        make_config(model_extra={**stated(gguf), **change})


def test_the_loader_is_told_how_to_sweep(gguf):
    m = make_config(model_extra=stated(gguf, moe_stream_prompt_sum="ordered", moe_stream_prompt_cards=2, n_gpu_layers=-1)).model  # fmt: skip
    env = tier_environment(moe_tiers.plan(m))
    assert (env["LLAMA_MOE_STREAM_PROMPT_SUM"], env["LLAMA_MOE_STREAM_PROMPT_CARDS"]) == ("ordered", "2")  # fmt: skip
    assert moe_tiers.plan(m).health()["prompt_sum"] == "ordered"
    # a card has one pool, whichever cards a sweep uses
    assert moe_tiers.plan(m).prompt_bytes == 3 * EXPERT


def test_a_sum_as_experts_arrive_is_refused_where_it_cannot_be(monkeypatch, tmp_path):
    many = write_moe(tmp_path / "many.gguf", used=17)
    extra = {"path": str(many), "moe_stream": True, "moe_stream_slots": 20, "moe_stream_prompt_slots": 2}  # fmt: skip
    with pytest.raises(
        TiersRefused, match="holds 16 experts a token.*uses 17.*ordered"
    ):
        moe_tiers.plan(make_config(model_extra=extra).model)
    ordered = make_config(model_extra=extra | {"moe_stream_prompt_sum": "ordered"}).model  # fmt: skip
    assert moe_tiers.plan(ordered).prompt_ordered
    from core import resident_models

    monkeypatch.setattr(resident_models, "is_unified_memory", lambda: True)
    few = extra | {"path": str(write_moe(tmp_path / "few.gguf", used=16))}
    with pytest.raises(TiersRefused, match="no Metal version.*ordered"):
        moe_tiers.plan(make_config(model_extra=few).model)
    assert moe_tiers.plan(ordered).prompt_ordered


def test_cuda_is_told_of_two_cards_before_the_bundle_is_loaded(monkeypatch, gguf, installed_config):  # fmt: skip
    """CUDA reads GGML_CUDA_P2P once, as the bundle brings it up: set with the loader's own variables it did nothing, and
    the loader, which only looks whether it is set, said nothing."""
    monkeypatch.setenv("GGML_CUDA_P2P", "before")  # recorded, so teardown restores
    monkeypatch.delenv("GGML_CUDA_P2P")
    for cards, want in ((None, None), (2, "1")):
        monkeypatch.setattr(llama_compat, "_bundle_fixed", False)
        monkeypatch.setattr(llama_compat, "_bundle", None)
        C.set_config(make_config(model_extra=stated(gguf, moe_stream_prompt_cards=cards, n_gpu_layers=-1)))  # fmt: skip
        llama_compat._fix_bundle()
        assert os.environ.get("GGML_CUDA_P2P") == want


def test_two_cards_on_a_bundle_loaded_without_it_are_refused(monkeypatch, gguf, tmp_path):  # fmt: skip
    be, seen = backend(monkeypatch, gguf, tmp_path, library=KNOWS, counters={**LOADED, "prompt_cards": 2}, moe_stream_prompt_cards=2, n_gpu_layers=-1)  # fmt: skip
    monkeypatch.setattr(be, "_refuse_a_shape_that_cannot_load", lambda: None)
    monkeypatch.setattr(llama_compat.ouro_module().loaded(), "cuda_p2p", False, raising=False)  # fmt: skip
    with pytest.raises(TiersRefused, match="GGML_CUDA_P2P in place when the bundle is loaded"):  # fmt: skip
        be._create_primary_instance()
    assert seen == {}
    monkeypatch.setattr(llama_compat.ouro_module().loaded(), "cuda_p2p", True, raising=False)  # fmt: skip
    be._create_primary_instance()
    assert seen["LLAMA_MOE_STREAM_PROMPT_CARDS"] == "2"


# ── the shapes the loader refuses, or an older one computes wrongly ──────────

CUDA = ("CUDA0", "CUDA1")
SPLIT = {"moe_stream_split": "activations"}


def shape(path, **more):
    """A model section as the check reads it, unvalidated: a split needs a dozen fields that are not its concern."""
    given = {"name": "m", "path": str(path), "moe_stream": True, "moe_stream_slots": 6, "n_gpu_layers": -1, "n_ubatch": 512, "split_mode": "layer", "ouro_env": {}}  # fmt: skip
    return C.ModelConfig.model_construct(**{**given, **more})


SKIPS = {"ouro_env": {"LLAMA_MOE_STREAM_SKIP_WAVES": "1"}}
STORE = {"moe_stream_host_gib": 1.0, "moe_stream_prompt_slots": 2, **SKIPS}


@pytest.mark.parametrize(
    "header, model, cards, why",
    [
        # experts CUDA's kernels cannot skip a pair of (2ee874efe): host slots ask only where card slots stand beside them
        ({"kind": F32}, SKIPS, CUDA, "F32.*quantized"),
        ({"kind": F32}, {**SPLIT, "moe_stream_slots": 6}, CUDA, "F32.*quantized"),
        ({"kind": F32}, STORE, CUDA, "F32.*quantized"),
        ({"kind": F32}, {**STORE, "moe_stream_slots": 0}, CUDA, None),
        ({"kind": F32}, {}, CUDA, None),
        ({"kind": F32}, SKIPS, ("MTL0",), None),
        ({"kind": F32}, SKIPS, (), None),
        ({}, SKIPS, CUDA, None),
        # experts with biases under a tensor split (9d2718717, 53ffb45ba)
        ({"biases": True}, {**STORE, "split_mode": "tensor"}, CUDA, "biases.*moe_stream_host_gib"),
        ({"biases": True}, STORE, CUDA, None),
        ({"biases": True}, {"split_mode": "tensor"}, CUDA, "biases.*waves over 6 slots"),
        ({"biases": True}, {"split_mode": "tensor", "moe_stream_prompt_slots": 2}, CUDA, None),
        ({"biases": True}, {"split_mode": "tensor", "n_ubatch": 1}, CUDA, None),
        ({"biases": True}, {"split_mode": "tensor", "moe_stream_slots": N_EXPERT}, CUDA, None),
        ({}, {"split_mode": "tensor"}, CUDA, None),
        # a split whose member would never be asked (9c41d986c)
        ({}, {**SPLIT, "moe_stream_slots": 3}, CUDA, "4 experts a token uses.*is 3"),
        ({}, {**SPLIT, "moe_stream_slots": 4}, CUDA, None),
        ({}, {**SPLIT, **STORE, "moe_stream_slots": 2}, CUDA, None),
        # a sweep over two cards on a machine with one (make_pools)
        ({}, {"moe_stream_prompt_slots": 2, "moe_stream_prompt_cards": 2}, CUDA[:1], "two cards.*shows 1"),
        ({}, {"moe_stream_prompt_slots": 2, "moe_stream_prompt_cards": 2}, CUDA, None),
    ],
)  # fmt: skip
def test_python_says_first_what_the_loader_refuses(tmp_path, header, model, cards, why):
    m = shape(write_moe(tmp_path / "m.gguf", **header), **model)
    if why is None:
        moe_tiers.refuse_a_shape_that_cannot_load(m, cards)
        return
    with pytest.raises(TiersRefused, match=why):
        moe_tiers.refuse_a_shape_that_cannot_load(m, cards)


def _swept(gguf, ngl, cards=2):
    return make_config(model_extra=stated(gguf, moe_stream_prompt_cards=cards, n_gpu_layers=ngl)).model  # fmt: skip


@pytest.mark.parametrize("ngl, off", [(2, "1"), (1, "1 to 2"), (0, "1 to 2")])
def test_a_sweep_over_two_cards_wants_every_expert_layer_on_them(gguf, ngl, off):
    """The toy has 3 layers and the output, expert layers 1 and 2. The loader counts what holds expert layers as cards
    (src/llama-moe-sweep.cpp, make_pools), so a layer on the CPU makes the CPU one, and it is given half of a card's sweeps
    without a word (2026-12-28; the operator: refuse it by name)."""
    with pytest.raises(TiersRefused, match=f"moe_stream_prompt_cards.*n_gpu_layers {ngl} .*expert layers? {off} .*CPU as a card"):  # fmt: skip
        moe_tiers.plan(_swept(gguf, ngl))


@pytest.mark.parametrize("ngl", [-1, 4, 99, 3])
def test_a_dense_layer_on_the_cpu_is_no_sweeps_concern(gguf, ngl):
    assert moe_tiers.plan(_swept(gguf, ngl)).prompt_cards == 2


def test_one_card_a_sweep_may_leave_layers_on_the_cpu(gguf):
    assert moe_tiers.plan(_swept(gguf, 1, cards=1)).prompt_cards == 1


def test_the_config_check_says_it_where_the_model_is(gguf, tmp_path):
    import yaml

    root = tmp_path / "configs"
    root.mkdir()
    base = yaml.safe_load((C.CONFIGS_DIR / "kimi-k3.1-pro/kimi-k3.1-pro.yaml").read_text())  # fmt: skip
    base["model"] |= {"path": str(gguf), "n_gpu_layers": 2, "moe_stream_prompt_cards": 2}
    (root / "c.yaml").write_text(yaml.safe_dump(base))
    (found,) = check_catalog(root)
    assert (found.rule, found.item) == (Rule.R4, "prompt_cards")
    assert "CPU as a card" in found.message and "model.n_gpu_layers" in found.keys
    base["model"]["path"] = "/not/on/this/machine.gguf"  # its load says it
    (root / "c.yaml").write_text(yaml.safe_dump(base))
    assert check_catalog(root) == []


def test_an_unreadable_header_is_the_loaders_to_refuse(tmp_path):
    moe_tiers.refuse_a_shape_that_cannot_load(shape(tmp_path / "gone.gguf", **SKIPS), CUDA)  # fmt: skip


# ── the rows of logits a context is made for ─────────────────────────────────

#: a streamed model read in large micro-batches: where the logits of a whole micro-batch cost a card slots
STREAMED_4096 = {
    "n_batch": 4096,
    "n_ubatch": 4096,
    "moe_stream": True,
    "moe_stream_slots": 4,
}


@pytest.mark.parametrize(
    "seats, spec, want",
    [(8, {}, 24), (40, {}, 56), (8, {"speculative_n_max": 5}, 24), (8, {"speculative_type": "dflash", "speculative_n_max": 5}, 48)],
)  # fmt: skip
def test_a_context_is_made_for_the_logits_its_seats_ask_for(monkeypatch, seats, spec, want):  # fmt: skip
    """At 0 llama.cpp reserves the logits of a whole micro-batch on the card with the output layer; a decode that asks for more
    than was stated aborts the process, and one never asks for less than a row a sequence.
    """
    be = B.LlamaCppBackend(make_config(model_extra=STREAMED_4096))
    for k, v in spec.items():
        monkeypatch.setattr(be.config.model, k, v)
    monkeypatch.setattr(be, "_pool_size", seats)
    monkeypatch.setattr(be, "_batched_seq_map", lambda: SimpleNamespace(n_seq_max=seats + 16))  # fmt: skip
    assert be._load_options()[1]["n_outputs_max"] == want


def test_a_model_that_is_not_streamed_keeps_llama_cpps_own_logit_rows(monkeypatch):
    """Stated for every model at first (2026-12-26), it took 2 GiB of card from one that never asked: Inkling 2 Mini's
    config boots on the rig BECAUSE its parallel compute buffers do not fit (llama.cpp then retries without pipeline
    parallelism, "the intended path" in that config's own words). With fewer logit rows they fit, the retry never came,
    its drafter found no room and the server aborted on the card (the parity gate, the same evening). A model with
    no streamed experts has no slots to win the memory for, and its config's memory table was measured as it loads.
    """
    be = B.LlamaCppBackend(make_config(model_extra={"n_batch": 4096, "n_ubatch": 4096}))
    monkeypatch.setattr(be.config.model, "speculative_type", "dflash")
    monkeypatch.setattr(be.config.model, "speculative_n_max", 2)
    monkeypatch.setattr(be, "_pool_size", 12)
    monkeypatch.setattr(be, "_batched_seq_map", lambda: SimpleNamespace(n_seq_max=28))
    assert be._load_options()[1]["n_outputs_max"] == 0


@pytest.mark.parametrize("off", [{"prompt_cards": 2}, {"prompt_sum_ordered": 1}], ids=["cards", "sum"])  # fmt: skip
def test_a_loader_that_sweeps_otherwise_is_refused_after_the_load(monkeypatch, gguf, tmp_path, off):  # fmt: skip
    be, _ = backend(monkeypatch, gguf, tmp_path, library=KNOWS, counters={**LOADED, **off})  # fmt: skip
    with pytest.raises(TiersRefused, match=next(iter(off))):
        be._create_primary_instance()


def test_the_shape_is_asked_before_the_load(monkeypatch, tmp_path):
    """gpt-oss's kind on this machine's cards, as the backend reads them."""
    from core import resident_models

    path = write_moe(tmp_path / "biased.gguf", biases=True)
    extra = {"path": str(path), "moe_stream": True, "moe_stream_slots": 6, "split_mode": "tensor"}  # fmt: skip
    monkeypatch.setattr(resident_models, "gpu_devices", lambda: [{"name": "CUDA0"}, {"name": "CUDA1"}])  # fmt: skip
    monkeypatch.setattr(llama_compat, "llama_class", lambda: pytest.fail("a load"))
    with pytest.raises(TiersRefused, match="biases"):
        B.LlamaCppBackend(make_config(model_extra=extra))._create_primary_instance()
