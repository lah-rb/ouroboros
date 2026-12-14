"""Phase 2b residency: the registry, the memory governor, and strict routing.

Model-free by construction — every backend here is a stub, so the suite runs
without weights and without Metal. What is under test is the ADMISSION
ARITHMETIC and the failure semantics, which is where this feature can hurt:
a governor that guesses low hard-reboots a 128GB machine, and a router that
falls back silently answers with the wrong model in the right format.
"""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conftest import schema_config  # noqa: E402
from core import context_probe  # noqa: E402
from core import resident_models as rm  # noqa: E402
from inference import gguf_sizes  # noqa: E402
from inference.backends import factory  # noqa: E402

# ── fixtures ──────────────────────────────────────────────────────────


def _cfg(name: str, *, n_ctx: int = 8192, path: str = "/nonexistent.gguf"):
    """A Config double built from the schema (conftest.schema_config), good
    enough for the governor and the registry."""
    model = types.SimpleNamespace(
        name=name,
        path=path,
        n_ctx=n_ctx,
        mmproj_path=None,
        probe_verified_weights_bytes=None,
        main_gpu=0,
        split_mode="none",
        vision_projector_gpu=True,
        vision_projector_device=None,
    )
    generation = types.SimpleNamespace(max_tokens_default=512, temperature_default=0.7)
    knowledge = types.SimpleNamespace(images=False)
    return schema_config(model=model, generation=generation, knowledge=knowledge)


def _one_device(monkeypatch, total_gb: float, headroom_gb: float = 8.0):
    """Describe a SINGLE-GPU host — the Metal shape.

    Every M1 is this case, and it is the one that must keep behaving exactly
    as the pre-per-device governor did: one pool, one headroom, one budget.
    """
    monkeypatch.setattr(
        rm,
        "gpu_devices",
        lambda: [
            {
                "index": 0,
                "name": "Metal",
                "free_bytes": int(total_gb * 1024**3),
                "total_bytes": int(total_gb * 1024**3),
            }
        ],
    )
    monkeypatch.setattr(rm, "wired_limit_bytes", lambda: int(total_gb * 1024**3))
    monkeypatch.setattr(rm, "headroom_bytes", lambda d=0: int(headroom_gb * 1024**3))


def _two_devices(monkeypatch, gb_a: float, gb_b: float, headroom_gb: float = 1.0):
    """Describe a DISCRETE two-card host — the 3090/3060 shape."""
    monkeypatch.setattr(rm, "is_unified_memory", lambda: False)
    monkeypatch.setattr(
        rm,
        "gpu_devices",
        lambda: [
            {
                "index": 0,
                "name": "CUDA0",
                "free_bytes": int(gb_a * 1024**3),
                "total_bytes": int(gb_a * 1024**3),
            },
            {
                "index": 1,
                "name": "CUDA1",
                "free_bytes": int(gb_b * 1024**3),
                "total_bytes": int(gb_b * 1024**3),
            },
        ],
    )
    monkeypatch.setattr(rm, "headroom_bytes", lambda d=0: int(headroom_gb * 1024**3))


class FakeBackend:
    def __init__(self, config, *, fail_shutdown=False, fail_init=False):
        self.config = config
        self.vision_paths_served: set = set()  # LlamaCppBackend's: none yet
        self.fail_shutdown = fail_shutdown
        self.fail_init = fail_init
        self.shutdown_calls = 0

    async def initialize(self):
        if self.fail_init:
            raise RuntimeError("init exploded")

    async def shutdown(self):
        self.shutdown_calls += 1
        if self.fail_shutdown:
            raise RuntimeError("teardown exploded")


@pytest.fixture(autouse=True)
def clean_registry():
    rm._reset_for_tests()
    yield
    rm._reset_for_tests()


# ── the governor ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "answer, limit",
    [
        ("65536\n", 65536 * 1024**2),  # the Mac's iogpu.wired_limit_mb
        ("0\n", rm.DEFAULT_WIRED_LIMIT_BYTES),  # unset: the documented default
        ("garbage", rm.DEFAULT_WIRED_LIMIT_BYTES),
        (OSError("no sysctl"), rm.DEFAULT_WIRED_LIMIT_BYTES),  # Linux
    ],
    ids=["mac", "zero", "garbage", "no-sysctl"],
)
def test_the_wired_limit_is_sysctls_megabytes_or_the_default(
    monkeypatch, answer, limit
):
    def run(cmd, **kw):
        assert cmd == ["sysctl", "-n", "iogpu.wired_limit_mb"]
        if isinstance(answer, Exception):
            raise answer
        return types.SimpleNamespace(stdout=answer)

    monkeypatch.setattr(rm.subprocess, "run", run)
    assert rm.wired_limit_bytes() == limit


def test_estimate_counts_weights_mmproj_and_kv(monkeypatch):
    cfg = _cfg("m", n_ctx=1000)
    cfg.model.mmproj_path = "/proj.gguf"

    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 1_000)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 7)
    monkeypatch.setattr(rm.os.path, "getsize", lambda p: 500)

    # weights 1000 + mmproj 500 + text kv 7*1000 + vision kv 7*8192*1
    # (vision_n_ctx and vision_pool_size fall back to their defaults here)
    assert rm.estimate_footprint_bytes(cfg) == 1_000 + 500 + 7_000 + 7 * 8192


def test_estimate_prices_kv_by_the_configs_measured_figure(monkeypatch):
    """kv_bytes_per_token_measured is the schema's measured figure. The governor
    read a key no config has, so it always priced the full-size header formula:
    gemma-4-12b-3060 (sliding-window, measured 26,624 B/token) came out at 42.5 GB
    on a 12 GB card and a 2.3 GB secondary was refused beside it (2026-10-16)."""
    cfg = _cfg("m", n_ctx=1000)
    cfg.model.kv_bytes_per_token_measured = 3
    seen = []
    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 1_000)

    def per_tok(path, measured):
        seen.append(measured)
        return measured or 999  # the header formula would be the big number

    monkeypatch.setattr(context_probe, "kv_bytes_per_token", per_tok)
    assert rm.estimate_footprint_bytes(cfg) == 1_000 + 3 * 1000
    assert seen == [3], "the measured figure reaches the KV sizing"


def test_estimate_prices_the_vision_pool(monkeypatch):
    """The pool is real KV and is often LARGER than the weights: paddle at
    vision_n_ctx 32768 x 4 is 2.25 GB against 1.36 GB of weights+projector.
    Charging only the text n_ctx would let the governor admit a model whose
    actual footprint it never saw."""
    cfg = _cfg("m", n_ctx=100)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.vision_n_ctx = 1000
    cfg.model.vision_pool_size = 4

    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 0)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 10)
    monkeypatch.setattr(rm.os.path, "getsize", lambda p: 0)

    # text kv 10*100 + vision kv 10*1000*4
    assert rm.estimate_footprint_bytes(cfg) == 1_000 + 40_000


def test_no_mmproj_means_no_vision_kv_charged(monkeypatch):
    """A text-only model must not be charged for a pool it cannot build."""
    cfg = _cfg("m", n_ctx=100)
    cfg.model.vision_pool_size = 8  # ignored: no projector, so no vision

    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 0)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 10)
    assert rm.estimate_footprint_bytes(cfg) == 1_000


def test_estimate_prefers_measured_weights_over_file_size(monkeypatch):
    """probe_verified_weights_bytes is MEASURED; file size is an upper bound."""
    cfg = _cfg("m", n_ctx=10)
    cfg.model.probe_verified_weights_bytes = 42

    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 999_999)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 1)
    assert rm.estimate_footprint_bytes(cfg) == 42 + 10


def test_unreadable_kv_geometry_raises_rather_than_assuming_zero(monkeypatch):
    """An unknown KV cost must never be admitted as free — that is the
    arithmetic that produced three hard reboots."""
    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 1)

    def boom(p, m):
        raise OSError("no header")

    monkeypatch.setattr(context_probe, "kv_bytes_per_token", boom)
    with pytest.raises(ValueError, match="KV geometry"):
        rm.estimate_footprint_bytes(_cfg("m"))


def test_admission_refuses_when_over_budget(monkeypatch):
    # limit 20 - headroom 8 = 12 GB budget; a 15 GB model does not fit.
    _one_device(monkeypatch, 20)
    monkeypatch.setattr(rm, "footprint_by_device", lambda c: {0: 15 * 1024**3})

    monkeypatch.setattr(factory, "get_backend", lambda: None)
    ok, why, facts = rm.admission_check(_cfg("big"))
    assert ok is False
    assert "budget" in why
    assert facts["requestedBytes"] == 15 * 1024**3
    assert facts["perDevice"]["0"]["budgetBytes"] == 12 * 1024**3


def test_admission_admits_what_fits(monkeypatch):
    """The governor must not be trivially satisfied by refusing everything."""
    _one_device(monkeypatch, 20)
    monkeypatch.setattr(rm, "footprint_by_device", lambda c: {0: 10 * 1024**3})
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    ok, why, _ = rm.admission_check(_cfg("fits"))
    assert ok is True
    assert why == ""


def test_admission_counts_the_primary(monkeypatch):
    """The primary is the biggest resident model; ignoring it would admit a
    second model into memory that is already spoken for."""
    _one_device(monkeypatch, 40)
    monkeypatch.setattr(rm, "footprint_by_device", lambda c: {0: 20 * 1024**3})

    primary = FakeBackend(_cfg("primary"))
    monkeypatch.setattr(factory, "get_backend", lambda: primary)
    # budget = 40 - 8 = 32; primary 20 + want 20 = 40 > 32 -> refuse
    ok, why, _ = rm.admission_check(_cfg("second"))
    assert ok is False
    assert "already hot" in why


def test_admission_refuses_when_primary_cannot_be_sized(monkeypatch):
    """An unsizable primary means an unknown budget — refuse, don't guess."""
    _one_device(monkeypatch, 100)

    def sizer(cfg):
        if cfg.model.name == "primary":
            raise ValueError("no header")
        return {0: 1}

    monkeypatch.setattr(rm, "footprint_by_device", sizer)
    primary = FakeBackend(_cfg("primary"))
    monkeypatch.setattr(factory, "get_backend", lambda: primary)
    ok, why, _ = rm.admission_check(_cfg("second"))
    assert ok is False
    assert "unknown budget" in why


# ── registry lifecycle ────────────────────────────────────────────────


def _install_load_stubs(
    monkeypatch, *, active="primary", fail_shutdown=False, fail_init=False
):
    """resident_models.load() over FakeBackends: the config loader, the
    backend factory and the registry's names replaced by attribute."""
    import core.config

    monkeypatch.setattr(rm, "estimate_footprint_bytes", lambda c: 1024)
    monkeypatch.setattr(rm, "footprint_by_device", lambda c: {0: 1024})
    _one_device(monkeypatch, 100)
    from core import model_registry

    monkeypatch.setattr(model_registry, "active_name", lambda: active)
    monkeypatch.setattr(
        model_registry,
        "list_models",
        lambda: [types.SimpleNamespace(name="secondary")],
    )
    made = {}

    def create_backend(cfg):
        made[cfg.model.name] = FakeBackend(
            cfg, fail_shutdown=fail_shutdown, fail_init=fail_init
        )
        return made[cfg.model.name]

    monkeypatch.setattr(factory, "create_backend", create_backend)
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    monkeypatch.setattr(core.config, "load_named_config", lambda n, **kw: _cfg(n))
    return made


def test_load_refuses_the_active_primary(monkeypatch):
    _install_load_stubs(monkeypatch, active="secondary")
    with pytest.raises(ValueError, match="already served"):
        asyncio.run(rm.load("secondary"))


def test_load_then_get_then_unload(monkeypatch):
    made = _install_load_stubs(monkeypatch)

    backend = asyncio.run(rm.load("secondary"))
    assert rm.is_resident("secondary")
    assert rm.get_resident("secondary") is backend
    assert [e["name"] for e in rm.list_resident()] == ["secondary"]

    asyncio.run(rm.unload("secondary"))
    assert not rm.is_resident("secondary")
    assert made["secondary"].shutdown_calls == 1


def test_double_load_is_idempotent(monkeypatch):
    _install_load_stubs(monkeypatch)
    a = asyncio.run(rm.load("secondary"))
    b = asyncio.run(rm.load("secondary"))
    assert a is b
    assert len(rm.list_resident()) == 1


def test_failed_unload_burns_the_name(monkeypatch):
    """The reboot-class guard: a teardown that raised may have orphaned wired
    memory, so re-loading must be refused rather than stacking a copy."""
    _install_load_stubs(monkeypatch, fail_shutdown=True)
    asyncio.run(rm.load("secondary"))
    with pytest.raises(RuntimeError, match="teardown exploded"):
        asyncio.run(rm.unload("secondary"))
    assert not rm.is_resident("secondary")  # popped even though teardown failed
    with pytest.raises(RuntimeError, match="stack a second copy"):
        asyncio.run(rm.load("secondary"))


@pytest.mark.parametrize("teardown_fails", [False, True], ids=["torn-down", "burned"])
def test_a_secondary_whose_init_fails_is_torn_down(monkeypatch, teardown_fails):
    """A half-built secondary is torn down at once, so a retry does not stack a
    second copy. If the teardown fails too, its memory may be orphaned and the
    name is burned for the process (the Mac hard-reboot class)."""
    made = _install_load_stubs(
        monkeypatch, fail_init=True, fail_shutdown=teardown_fails
    )
    with pytest.raises(RuntimeError, match="init exploded"):
        asyncio.run(rm.load("secondary"))
    assert made["secondary"].shutdown_calls == 1
    assert not rm.is_resident("secondary")
    # a retry is refused only when the teardown failed; otherwise it loads again
    retry = "stack a second copy" if teardown_fails else "init exploded"
    with pytest.raises(RuntimeError, match=retry):
        asyncio.run(rm.load("secondary"))


def test_shutdown_all_frees_the_rest_past_a_failed_unload(monkeypatch):
    """Called on the server's way down: one teardown that fails must not leave
    the others resident."""
    _install_load_stubs(monkeypatch)
    for name, fails in (("a", True), ("b", False)):
        rm._registry.entries[name] = rm.ResidentEntry(
            name=name,
            backend=FakeBackend(_cfg(name), fail_shutdown=fails),
            config=_cfg(name),
            footprint_bytes=1,
            footprint_by_device={0: 1},
            loaded_at=0.0,
        )
    backends = [e.backend for e in rm._registry.entries.values()]
    asyncio.run(rm.shutdown_all())
    assert [b.shutdown_calls for b in backends] == [1, 1]
    assert rm.list_resident() == [] and "a" in rm._registry.burned


def test_unload_unknown_raises_keyerror():
    with pytest.raises(KeyError):
        asyncio.run(rm.unload("nope"))


def test_get_resident_counts_requests(monkeypatch):
    _install_load_stubs(monkeypatch)
    asyncio.run(rm.load("secondary"))
    rm.get_resident("secondary")
    rm.get_resident("secondary")
    assert rm.list_resident()[0]["requests"] == 2


def test_resident_bytes_sums_entries(monkeypatch):
    _install_load_stubs(monkeypatch)
    assert rm.resident_bytes() == 0
    asyncio.run(rm.load("secondary"))
    assert rm.resident_bytes() == 1024


# ── per-device admission ──────────────────────────────────────────────


def test_metal_headroom_stays_at_eight_gb():
    """THE ONE CONSTANT A TIDY-UP MUST NOT HARMONISE.

    Unified and discrete are different physics, not two tunings of one
    number. On a Mac the reserve protects the OS and every other process
    sharing the pool, and over-admitting there is a hard reboot rather than a
    refusal — that is what three reboots on 2026-07-24 bought. On a discrete
    card nothing else is in the pool and 8 GB of a 12 GB 3060 would sterilise
    it. If someone later collapses these into one value, this fails.
    """
    assert rm.HEADROOM_BYTES == 8 * 1024**3
    assert rm.DISCRETE_HEADROOM_BYTES < rm.HEADROOM_BYTES


def test_headroom_follows_the_memory_model(monkeypatch):
    monkeypatch.setattr(rm, "is_unified_memory", lambda: True)
    assert rm.headroom_bytes(0) == 8 * 1024**3
    monkeypatch.setattr(rm, "is_unified_memory", lambda: False)
    assert rm.headroom_bytes(0) == rm.DISCRETE_HEADROOM_BYTES


def test_single_device_arithmetic_is_the_old_single_pool_math(monkeypatch):
    """Metal is the n=1 case and must be a NO-OP of this refactor.

    One device, one headroom, one budget: `used + want > capacity - headroom`,
    which is exactly what the pre-per-device governor computed. Asserted on
    the boundary from both sides so an off-by-one in the partitioning cannot
    hide.
    """
    _one_device(monkeypatch, 20)  # budget = 20 - 8 = 12 GB
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    gb = 1024**3
    monkeypatch.setattr(rm, "footprint_by_device", lambda c: {0: 12 * gb})
    assert rm.admission_check(_cfg("exact"))[0] is True
    monkeypatch.setattr(rm, "footprint_by_device", lambda c: {0: 12 * gb + 1})
    assert rm.admission_check(_cfg("one-over"))[0] is False


def test_a_full_card_does_not_veto_a_load_on_the_other_one(monkeypatch):
    """The defect that motivated this: one ceiling for two pools.

    muse fills the 3090; paddle wants the 3060. Summed into a single budget
    the second load is refused (or, with the M1's 116 GB ceiling, wrongly
    admitted). Per device it is simply a different pool.
    """
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    gb = 1024**3
    primary = FakeBackend(_cfg("muse"))
    monkeypatch.setattr(factory, "get_backend", lambda: primary)

    def sizer(cfg):
        return {0: 21 * gb} if cfg.model.name == "muse" else {1: 3 * gb}

    monkeypatch.setattr(rm, "footprint_by_device", sizer)
    ok, why, facts = rm.admission_check(_cfg("paddle"))
    assert ok is True, why
    assert facts["perDevice"]["1"]["usedBytes"] == 0


def test_a_refusal_names_the_device_that_is_full(monkeypatch):
    """'Unload something' is unactionable when the operator has two cards."""
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    gb = 1024**3
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    monkeypatch.setattr(rm, "footprint_by_device", lambda c: {1: 20 * gb})
    ok, why, _ = rm.admission_check(_cfg("fat"))
    assert ok is False
    assert "CUDA1" in why
    assert "main_gpu" in why


def test_the_projector_is_charged_to_device_zero(monkeypatch):
    """With no vision_projector_device, mtmd puts the projector on its default
    device, the first GPU, however the weights are pinned. Charging it to
    main_gpu under-counts device 0 by exactly the amount that then fails to
    allocate there. Live: paddle on CUDA1 was admitted against a budget that
    never saw its 840.90 MiB projector, which OOMed CUDA0 beside muse."""
    cfg = _cfg("paddle", n_ctx=100)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.main_gpu = 1
    cfg.model.vision_n_ctx = 1000
    cfg.model.vision_pool_size = 2
    cfg.model.vision_encoders = 2

    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 500)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 10)
    monkeypatch.setattr(rm.os.path, "getsize", lambda p: 840)

    by_dev = rm.footprint_by_device(cfg)
    # weights 500 + text KV 10*100 + vision KV 10*1000*2 on the PINNED card…
    assert by_dev[1] == 500 + 1_000 + 20_000
    # …and the projector copies alone on device 0.
    assert by_dev[0] == 2 * 840
    assert rm.estimate_footprint_bytes(cfg) == 500 + 1_000 + 20_000 + 2 * 840


def test_a_cpu_projector_is_priced_but_not_charged_to_a_card(monkeypatch):
    """vision_projector_gpu: false is the escape hatch when device 0 is full.
    The bytes still have to appear in the total, or the operator cannot
    reconcile footprintGb against what the machine shows."""
    cfg = _cfg("paddle", n_ctx=100)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.main_gpu = 1
    cfg.model.vision_projector_gpu = False
    cfg.model.vision_n_ctx = 100
    cfg.model.vision_pool_size = 1

    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 0)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 1)
    monkeypatch.setattr(rm.os.path, "getsize", lambda p: 840)

    by_dev = rm.footprint_by_device(cfg)
    assert 0 not in by_dev, "a CPU projector must not be charged to a card"
    assert by_dev[rm._CPU_DEVICE] == 840
    assert rm.estimate_footprint_bytes(cfg) == 840 + 100 + 100


def test_a_split_model_is_refused_rather_than_mischarged(monkeypatch):
    """A layer split spreads one model over every card, so 'which device pays'
    has no answer. Charging it to main_gpu would under-count every other
    device silently."""
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    cfg = _cfg("spread")
    cfg.model.split_mode = "layer"
    ok, why, _ = rm.admission_check(cfg)
    assert ok is False
    assert "split_mode" in why


def _without_split_mode(name: str):
    """A real config with its split_mode line removed: what loads is the
    schema's default."""
    import logging

    from core import config as C

    raw, _base, _ovr = C._resolve_raw_config(
        C.CONFIGS_DIR / name, logging.getLogger("test"), apply_n_ctx=False
    )
    raw["model"].pop("split_mode")
    return C._build_config(raw)


def test_an_unset_split_mode_is_priced_as_what_it_loads_as(monkeypatch):
    """ovis-ocr2 without its `split_mode: "none"` line LOADS as llama.cpp's
    layer split over both cards; the governor priced it as pinned to main_gpu
    (`split_mode or "none"`) and admitted it on CUDA1 alone. One default, in
    the schema, read by the loader and the governor."""
    from inference.load_options import model_options

    cfg = _without_split_mode("ovis-ocr2/ovis-ocr2.yaml")
    assert model_options(cfg.model)["split_mode"] == "layer"
    _two_devices(monkeypatch, gb_a=24, gb_b=24)
    assert rm.split_shares(cfg) == {0: 0.5, 1: 0.5}
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    ok, why, _ = rm.admission_check(cfg)
    assert ok is False and "split_mode" in why and "pinned to one device" in why


def test_on_one_gpu_every_split_mode_is_that_gpu(monkeypatch):
    """The Mac, the 3060: a config that leaves split_mode at its default is
    priced on its one device, as before, and admitted like a pinned one."""
    cfg = _without_split_mode("ovis-ocr2/ovis-ocr2.yaml")
    _one_device(monkeypatch, total_gb=24, headroom_gb=1)
    assert rm.split_shares(cfg) is None
    cfg.model.split_mode = "tensor"
    assert rm.split_shares(cfg) is None


def _stub_geometry(monkeypatch, weights: int, per_tok: int, mmproj: int = 0):
    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: weights)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: per_tok)
    monkeypatch.setattr(rm.os.path, "getsize", lambda p: mmproj)


def _split_primary(split_mode="tensor", tensor_split=(1, 1)):
    cfg = _cfg("muse", n_ctx=100)
    cfg.model.split_mode = split_mode
    cfg.model.tensor_split = list(tensor_split) if tensor_split else None
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.vision_projector_device = "CUDA1"
    cfg.model.vision_n_ctx = 40
    cfg.model.vision_pool_size = 1
    return cfg


@pytest.mark.parametrize("split_mode", ["layer", "tensor"])
def test_a_split_primary_is_charged_across_its_cards(monkeypatch, split_mode):
    """Two 3090s, a model split [1, 1]: weights, text KV and the private
    vision context's KV land half on each card; the projector goes where it
    is named. Charging it all to main_gpu put ~34 GB of muse on CUDA0 and
    ~1 GB on CUDA1 (2026-09-29). Muse runs tensor split; its private vision
    context is built and priced as a layer split's is (until 2026-12-13 the
    backend refused it under tensor split, and it was not priced)."""
    _two_devices(monkeypatch, gb_a=24, gb_b=24)
    _stub_geometry(monkeypatch, weights=1000, per_tok=10, mmproj=840)
    split = _split_primary(split_mode)
    by_dev = rm.footprint_by_device(split)
    # weights 1000 + text KV 10*100 + vision KV 10*40, halved…
    assert by_dev[0] == 500 + 500 + 200
    # …and the projector on CUDA1 on top of its half.
    assert by_dev[1] == 500 + 500 + 200 + 840
    assert sum(by_dev.values()) == rm.estimate_footprint_bytes(split)


def test_an_uneven_split_follows_tensor_split(monkeypatch):
    """The 3090 + 3060 rung, [40, 12]: 40/52 of every term on CUDA0. The parts
    add back up to the whole (the remainder goes to the last card)."""
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    _stub_geometry(monkeypatch, weights=5200, per_tok=0)
    cfg = _split_primary("layer", (40, 12))
    cfg.model.mmproj_path = None
    by_dev = rm.footprint_by_device(cfg)
    assert by_dev == {0: 4000, 1: 1200}


def test_a_split_without_tensor_split_follows_card_capacity(monkeypatch):
    """No tensor_split: llama.cpp splits by free memory at load; capacity is
    the stand-in, so a 24 + 12 GB pair carries two thirds on the big card."""
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    _stub_geometry(monkeypatch, weights=3000, per_tok=0)
    cfg = _split_primary("tensor", None)
    cfg.model.mmproj_path = None
    assert rm.footprint_by_device(cfg) == {0: 2000, 1: 1000}


def test_admission_charges_a_split_primary_to_both_cards(monkeypatch):
    """Paddle beside a tensor-split muse: it fits on the card with room and is
    refused on the card without, instead of the reverse."""
    gb = 1024**3
    _two_devices(monkeypatch, gb_a=24, gb_b=24)
    primary = _split_primary()
    monkeypatch.setattr(
        factory,
        "get_backend",
        lambda: FakeBackend(primary),
    )
    real = rm.footprint_by_device

    def sizer(c):
        if c is primary:  # ~17 GB a card, CUDA1 fuller (projector + vision)
            return {0: 17 * gb, 1: 20 * gb}
        return real(c)

    monkeypatch.setattr(rm, "footprint_by_device", sizer)
    _stub_geometry(monkeypatch, weights=int(3.5 * gb), per_tok=0)
    paddle = _cfg("paddle", n_ctx=0)
    paddle.model.main_gpu = 0
    ok, why, facts = rm.admission_check(paddle)
    assert ok, why
    paddle.model.main_gpu = 1
    ok, why, _ = rm.admission_check(paddle)
    assert ok is False and "CUDA1" in why


def test_a_named_projector_device_is_charged_where_it_lands(monkeypatch):
    """vision_projector_device: "CUDA1" puts the projector there (the shim's
    mtmd "device" option), so the governor must charge CUDA1 — charging the
    default device 0 would refuse loads that fit and admit ones that don't."""
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    cfg = _cfg("paddle", n_ctx=100)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.main_gpu = 1
    cfg.model.vision_projector_device = "CUDA1"
    cfg.model.vision_n_ctx = 100
    cfg.model.vision_pool_size = 1

    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p: 500)
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 1)
    monkeypatch.setattr(rm.os.path, "getsize", lambda p: 840)

    by_dev = rm.footprint_by_device(cfg)
    assert 0 not in by_dev, "everything belongs on the pinned card"
    assert by_dev[1] == 500 + 100 + 100 + 840


def test_an_unknown_projector_device_name_is_refused(monkeypatch):
    """A name none of this host's GPUs has is a misconfiguration: the backend
    refuses the model at load, and the governor refuses to price it rather
    than charge a device the projector will not be on. The error names the
    GPUs there are."""
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    cfg = _cfg("paddle", n_ctx=0)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.vision_projector_device = "ROCm7"  # not on this host
    with pytest.raises(
        ValueError, match=r"'ROCm7' is not a GPU on this host \(CUDA0, CUDA1\)"
    ):
        rm.projector_device(cfg)
    _stub_geometry(monkeypatch, weights=500, per_tok=1, mmproj=840)
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    ok, why, _ = rm.admission_check(cfg)
    assert ok is False and "'ROCm7' is not a GPU on this host" in why


def test_a_projector_device_name_matches_case_insensitively(monkeypatch):
    """ggml resolves device names case-insensitively, so "cuda1" puts the
    projector on CUDA1 and the charge must follow it there."""
    _two_devices(monkeypatch, gb_a=24, gb_b=12)
    cfg = _cfg("paddle", n_ctx=0)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.vision_projector_device = "cuda1"
    assert rm.projector_device(cfg) == 1


def test_a_projector_device_name_with_no_gpu_enumerated_is_charged_to_device_zero(
    monkeypatch,
):
    """No GPU could be enumerated (ggml unreachable): the name cannot be
    checked here, so it is charged to device 0 with a warning; the backend's
    check at load still refuses a name the host lacks."""
    monkeypatch.setattr(rm, "gpu_devices", lambda: [])
    cfg = _cfg("paddle", n_ctx=0)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.vision_projector_device = "CUDA1"
    assert rm.projector_device(cfg) == 0
    cfg.model.vision_projector_gpu = False
    assert rm.projector_device(cfg) == rm._CPU_DEVICE


def test_split_mode_accepts_tensor_and_refuses_row():
    """ROW was dropped from llama.cpp's CUDA backend (no split buffers); TENSOR
    replaces it. The config names the mode, as ouro_llama does
    (inference/load_options.py)."""
    import pytest
    from pydantic import ValidationError

    from core.config import ModelConfig
    from inference.load_options import model_options

    assert ModelConfig._validate_split_mode("Tensor") == "tensor"
    assert ModelConfig._validate_split_mode(" layer ") == "layer"
    assert ModelConfig._validate_split_mode(None) is None
    with pytest.raises(ValueError, match="no longer supported"):
        ModelConfig._validate_split_mode("row")
    with pytest.raises(ValueError, match="must be one of"):
        ModelConfig._validate_split_mode("pipeline")
    assert issubclass(
        ValidationError, ValueError
    )  # pydantic surfaces the message at load

    def placement(**model):
        mo = model_options({"n_gpu_layers": -1, **model})
        return {k: mo[k] for k in ("split_mode", "main_gpu", "tensor_split") if k in mo}

    assert placement(split_mode="tensor", tensor_split=[1, 1]) == {
        "split_mode": "tensor",
        "main_gpu": 0,
        "tensor_split": [1.0, 1.0],
    }
    assert placement(split_mode="layer") == {"split_mode": "layer", "main_gpu": 0}
    assert placement(main_gpu=1, split_mode="none") == {
        "main_gpu": 1,
        "split_mode": "none",
    }
    # nothing asked for: llama.cpp's own placement (layer split, device 0)
    assert placement() == {"split_mode": "layer", "main_gpu": 0}


# ── the measured check: free memory and first vision requests (2026-12-12) ──
#
# Measured on the 2x3090 box (~/tmp/editing_pass/gpu/layer/order*.log): muse
# (12 seats, a drafter, a projector) left CUDA0 3,370 MiB free at boot, where
# the price saw 4.7 GB ("dev0 2.3GB/4.7GB free"). Order A: muse served a vision
# request first (CUDA0 620 MiB free after it), then loadModel(ovis-ocr2) passed
# admission and died in the loader with a CUDA OOM. Order B: ovis loaded first,
# then both models' first vision requests failed out of memory. Muse's
# projector then sat on CUDA0; these tests keep that layout as a test of the
# arithmetic, not of today's box.

MiB = 1024**2


def _the_box(monkeypatch, cuda0_free_mib: int, *, muse_served: bool):
    """The box as admission sees it: device memory from a fake ggml table, the
    two models priced as the governor priced them live. Returns ovis' config."""
    gb = 1024**3
    total = 24123 * MiB
    monkeypatch.setattr(rm, "is_unified_memory", lambda: False)
    monkeypatch.setattr(
        rm,
        "gpu_devices",
        lambda: [
            {"index": 0, "name": "CUDA0", "free_bytes": cuda0_free_mib * MiB,
             "total_bytes": total},
            {"index": 1, "name": "CUDA1", "free_bytes": 4262 * MiB,
             "total_bytes": total},
        ],
    )  # fmt: skip
    monkeypatch.setattr(rm, "headroom_bytes", lambda d=0: 1 * gb)
    muse = _cfg("muse-glimmer-30b-cuda")
    muse.model.mmproj_path = "/muse-mmproj.gguf"
    muse.model.vision_first_request_bytes = {"private": {0: 2750 * MiB}}
    ovis = _cfg("ovis-ocr2")
    ovis.model.mmproj_path = "/ovis-mmproj.gguf"
    ovis.model.main_gpu = 0
    ovis.model.vision_projector_device = "CUDA0"
    priced = {  # (load, vision by path)
        "muse-glimmer-30b-cuda": (
            {0: 17 * gb, 1: 17 * gb},
            {"private": {0: int(0.86 * gb), 1: int(1.5 * gb)}},
        ),
        "ovis-ocr2": ({0: int(0.85 * gb)}, {"private": {0: int(1.45 * gb)}}),
    }
    monkeypatch.setattr(rm, "_priced_by_device", lambda c: priced[c.model.name])
    primary = FakeBackend(muse)
    primary.vision_paths_served = {"private"} if muse_served else set()
    monkeypatch.setattr(factory, "get_backend", lambda: primary)
    return ovis


def test_order_a_a_load_into_memory_vision_already_took_is_refused(monkeypatch):
    """Muse served its first vision request; CUDA0 has 620 MiB free. The price
    still sees 4.7 GB there, so only the measured check can refuse, and it
    names the device and the numbers instead of the loader's OOM."""
    ovis = _the_box(monkeypatch, cuda0_free_mib=620, muse_served=True)
    ok, why, facts = rm.admission_check(ovis)
    assert ok is False
    assert "ovis-ocr2 needs 3.8 GB on CUDA0" in why
    assert "0.6 GB free now" in why and "1.0 GB of headroom" in why
    assert "held for" not in why  # muse's vision buffers exist: nothing owed
    dev0 = facts["perDevice"]["0"]
    assert dev0["usedBytes"] + dev0["requestedBytes"] <= dev0["budgetBytes"]
    assert (dev0["freeBytes"], dev0["owedBytes"]) == (620 * MiB, 0)


def test_order_b_a_load_into_memory_a_first_vision_request_needs_is_refused(
    monkeypatch,
):
    """Muse has served no vision request; CUDA0 has 3,370 MiB free, 2,750 MiB
    of which muse's first vision request will take (its measured figure)."""
    ovis = _the_box(monkeypatch, cuda0_free_mib=3370, muse_served=False)
    ok, why, facts = rm.admission_check(ovis)
    assert ok is False
    assert "3.3 GB free now, 2.7 GB of which is held for the first vision" in why
    assert "muse-glimmer-30b-cuda 2.7 GB" in why
    assert facts["perDevice"]["0"]["owedBytes"] == 2750 * MiB


def test_the_measured_check_admits_what_fits(monkeypatch):
    """Muse served; CUDA0 has room for ovis, its first vision request and the
    headroom: admitted."""
    ovis = _the_box(monkeypatch, cuda0_free_mib=8000, muse_served=True)
    ok, why, facts = rm.admission_check(ovis)
    assert ok, why
    # ovis declares no measured figure: its priced vision plus the encoder
    gb = 1024**3
    want = int(0.85 * gb) + int(1.45 * gb)
    assert facts["perDevice"]["0"]["needBytes"] == want + rm.UNMEASURED_ENCODER_BYTES


def test_a_measured_figure_replaces_the_priced_vision(monkeypatch):
    ovis = _the_box(monkeypatch, cuda0_free_mib=8000, muse_served=True)
    ovis.model.vision_first_request_bytes = {"private": {0: 900 * MiB}}
    gb = 1024**3
    assert rm.first_vision_by_device(ovis) == {0: 900 * MiB}
    assert rm.need_by_device(ovis) == {0: int(0.85 * gb) + 900 * MiB}


def test_an_unmeasured_first_vision_request_is_priced_plus_the_encoder(monkeypatch):
    """No measured figure: the projector and vision contexts as priced, and
    the encoder's buffer on the projector's device; a CPU projector's encoder
    runs in host RAM and charges no card."""
    _two_devices(monkeypatch, gb_a=24, gb_b=24)
    _stub_geometry(monkeypatch, weights=1000, per_tok=10, mmproj=840)
    muse = _split_primary("layer")
    first = rm.first_vision_by_device(muse)
    assert first == {0: 200, 1: 200 + 840 + rm.UNMEASURED_ENCODER_BYTES}
    muse.model.vision_projector_gpu = False
    assert rm.first_vision_by_device(muse) == {0: 200, 1: 200, -1: 840}
    muse.model.mmproj_path = None
    assert rm.first_vision_by_device(muse) == {}


def test_a_hot_secondary_that_has_served_no_vision_request_is_owed_too(
    monkeypatch,
):
    """Every loaded model, not only the primary: a secondary's first vision
    request is as lazy as the primary's."""
    ovis = _the_box(monkeypatch, cuda0_free_mib=8000, muse_served=True)
    gb = 1024**3
    paddle = _cfg("paddle")
    paddle.model.mmproj_path = "/paddle-mmproj.gguf"
    paddle.model.vision_first_request_bytes = {"private": {0: 4 * gb}}
    rm._registry.entries["paddle"] = rm.ResidentEntry(
        name="paddle",
        backend=FakeBackend(paddle),
        config=paddle,
        footprint_bytes=0,
        footprint_by_device={},
    )
    ok, why, _ = rm.admission_check(ovis)
    assert ok is False and "paddle 4.0 GB" in why
    rm._registry.entries["paddle"].backend.vision_paths_served = {"private"}
    ok, why, _ = rm.admission_check(ovis)
    assert ok, why


# ── every vision copy that is built is priced ───────────────────────────
#
# _build_vision_pool builds vision_pool_size private contexts (KV only); the
# model's one encoder pool (vision_encoders projector copies) serves them and
# batched vision alike. Priced once, by vision_cost, for the governor and the
# backend's preflight.


def _paddle(monkeypatch, *, pool=2, batched=False, encoders=1, split="none"):
    _one_device(monkeypatch, total_gb=24, headroom_gb=1)
    _stub_geometry(monkeypatch, weights=1000, per_tok=10, mmproj=840)
    cfg = _cfg("paddle", n_ctx=100)
    cfg.model.mmproj_path = "/proj.gguf"
    cfg.model.split_mode = split
    cfg.model.vision_n_ctx = 40
    cfg.model.vision_pool_size = pool
    cfg.model.vision_batched = batched
    cfg.model.vision_encoders = encoders
    return cfg


def test_the_private_contexts_share_the_pools_projector_copies(monkeypatch):
    """Two private contexts and one projector copy: the contexts cost KV, the
    pool its copies (each private context loaded one of its own before)."""
    cfg = _paddle(monkeypatch, pool=2, encoders=1)
    assert rm.vision_copies(cfg) == rm.VisionCopies(at_load=0, lazy=1, contexts=2)
    # weights 1000 + text KV 10*100, one projector 840, two contexts' KV 10*40
    assert rm.footprint_by_device(cfg) == {0: 1000 + 1000 + 840 + 2 * 400}
    assert rm.vision_cost(cfg, 10).total == 840 + 2 * 400
    cfg.model.vision_encoders = 2
    assert rm.vision_cost(cfg, 10).total == 2 * (840 + 400)


def test_batched_vision_and_the_private_contexts_share_one_pool(monkeypatch):
    """paddle-ocr-batched: 2 copies serve its batched requests and the private
    contexts of the fallback (2 more were built for those before), each an
    encoder with a compute buffer of its own."""
    cfg = _paddle(monkeypatch, pool=2, batched=True, encoders=2)
    assert rm.vision_copies(cfg).lazy == 2
    assert rm.first_vision_by_device(cfg) == {
        0: 2 * 840 + 2 * 400 + 2 * rm.UNMEASURED_ENCODER_BYTES
    }
    assert rm.need_by_device(cfg) == {
        0: 1000 + 1000 + 2 * 840 + 2 * 400 + 2 * rm.UNMEASURED_ENCODER_BYTES
    }


def test_an_unstated_path_is_priced_by_the_formula_split_by_path(monkeypatch):
    """Each path's first request builds its own part: the first path a model
    serves (a request tries it first) the encoder pool, each copy priced with
    its encoder's allowance; the private path its vision contexts. A path the
    config states is its measured figure; the formula prices the others, and
    over both paths it is the model's whole vision price, as before the
    paths were split."""
    cfg = _paddle(monkeypatch, pool=2, batched=True, encoders=2)
    pool = 2 * 840 + 2 * rm.UNMEASURED_ENCODER_BYTES
    assert rm.first_vision_by_device(cfg, ["batched"]) == {0: pool}
    assert rm.first_vision_by_device(cfg, ["private"]) == {0: 2 * 400}
    assert rm.first_vision_by_device(cfg, []) == {}
    cfg.model.vision_first_request_bytes = {"private": {0: 5000}}
    assert rm.first_vision_by_device(cfg) == {0: pool + 5000}
    cfg.model.vision_batched = False  # one path: it builds the pool
    cfg.model.vision_first_request_bytes = None
    assert rm.first_vision_by_device(cfg, ["private"]) == {0: pool + 2 * 400}


def test_each_vision_path_is_owed_until_it_has_served(monkeypatch):
    """Muse serves vision on the batched engine and on a private context when
    every seat is busy; each allocates on its own first use (2026-12-13:
    batched +22 / +2,750 MiB, private +1,146 / +1,144 MiB). Until 2026-12-14
    one flag stood for both, so after muse's first batched request the
    governor held nothing for the private fallback's first, 1.1 GiB a card it
    would still take."""
    _two_devices(monkeypatch, gb_a=24, gb_b=24)
    muse = _split_primary("tensor")
    muse.model.vision_batched = True
    batched, private = {0: 22 * MiB, 1: 2750 * MiB}, {0: 1146 * MiB, 1: 1144 * MiB}
    muse.model.vision_first_request_bytes = {"batched": batched, "private": private}
    primary = FakeBackend(muse)
    owed = [rm._owed_first_vision(primary)[0]]
    primary.vision_paths_served.add("batched")
    owed.append(rm._owed_first_vision(primary)[0])
    primary.vision_paths_served.add("private")
    owed.append(rm._owed_first_vision(primary)[0])
    assert owed == [rm._merge_devices(batched, private), private, {}]
    # either order: the private fallback served first leaves the batched path
    primary.vision_paths_served = {"private"}
    assert rm._owed_first_vision(primary)[0] == batched


@pytest.mark.parametrize(
    "model, refused",
    [
        ({"vision_batched": True}, None),
        ({}, "batched"),  # batched vision off
        ({"mmproj_path": None}, "no projector"),
    ],
    ids=["both-paths", "batched-unserved", "no-projector"],
)
def test_a_first_request_figure_names_only_paths_the_model_serves(model, refused):
    """A figure for a path the model cannot serve would be held free for a
    request that never comes: refused at load, naming it."""
    from pydantic import ValidationError

    from core.config import ModelConfig

    fields = dict(
        name="m", family="chatml", path="/m.gguf", n_ctx=8, n_gpu_layers=0, seed=0
    )
    fields.update({"verbose": False, "mmproj_path": "/p.gguf", **model})
    figure = {"batched": {0: 1}, "private": {0: 2}}
    if refused is None:
        built = ModelConfig(**fields, vision_first_request_bytes=figure)
        assert built.vision_paths == ("batched", "private")
        return
    with pytest.raises(ValidationError) as err:
        ModelConfig(**fields, vision_first_request_bytes=figure)
    assert refused in str(err.value)


@pytest.mark.parametrize(
    "figure, named",
    [
        ({0: 2883584000}, "batched: {0:"),
        ({"0": {0: 1}}, "'0'"),
        ({"cpu": {0: 1}}, "'cpu'"),
        ({"private": {0: -1}}, "private"),
        ({}, "batched: {0:"),
    ],
    ids=[
        "the-one-map-before-2026-12-14",
        "a-gpu-index",
        "no-path",
        "negative",
        "empty",
    ],
)
def test_a_first_request_figure_not_keyed_by_path_is_refused(figure, named):
    """The one {GPU: bytes} map a model stated before 2026-12-14 has no
    reader: it is refused at load with the shape that replaces it."""
    from pydantic import ValidationError

    from core.config import ModelConfig

    with pytest.raises(ValidationError) as err:
        ModelConfig(
            name="m",
            family="chatml",
            path="/m.gguf",
            n_ctx=8,
            n_gpu_layers=0,
            seed=0,
            verbose=False,
            mmproj_path="/p.gguf",
            vision_batched=True,
            vision_first_request_bytes=figure,
        )
    assert named in str(err.value)


@pytest.mark.parametrize(
    "batched",
    [
        pytest.param(False, id="qwen3.8-27b-cuda-translate"),
        pytest.param(True, id="muse-glimmer-30b-cuda"),
    ],
)
def test_every_split_mode_prices_the_same_vision_copies(monkeypatch, batched):
    """Every split mode builds the private vision contexts, so every split
    mode prices them, and the projector copies their requests lease. Until
    2026-12-13 the backend refused a second llama context under tensor split
    and the governor counted none there: the tensor-split translate config
    (no batched vision) was priced at no vision memory at all, and muse at
    its batched encoder alone."""
    priced = {}
    for split in ("none", "layer", "tensor"):
        cfg = _paddle(monkeypatch, pool=1, batched=batched, encoders=1, split=split)
        priced[split] = (rm.vision_copies(cfg), rm.vision_cost(cfg, 10).total)
    # one projector copy (840) + one private context of 40 cells at 10 B a cell
    expected = (rm.VisionCopies(at_load=0, lazy=1, contexts=1), 840 + 400)
    assert priced == {"none": expected, "layer": expected, "tensor": expected}


def test_the_head_image_encoder_is_priced_at_load(monkeypatch):
    """knowledge.images keeps one encoder for the head's images from boot."""
    cfg = _paddle(monkeypatch, pool=1)
    cfg.knowledge.images = True
    assert rm.vision_copies(cfg) == rm.VisionCopies(at_load=1, lazy=1, contexts=1)
    load, vision = rm._priced_by_device(cfg)
    assert load == {0: 1000 + 1000 + 840} and vision == {"private": {0: 840 + 400}}
    assert rm.need_by_device(cfg) == {
        0: 1000 + 1000 + 2 * 840 + 400 + 2 * rm.UNMEASURED_ENCODER_BYTES
    }
