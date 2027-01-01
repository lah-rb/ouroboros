"""The swarm/model context split (2026-07-24 context-ladder finding).

n_ctx = the SWARM max context (KV cell allocation; the shared pool in
batched mode, bounded only by wired memory). model_max_context = the MODEL
max context (trained per-stream range). Pins: the stream_context_limit
property returns min(pool, trained) and degrades to n_ctx; seats and
health carry the per-stream ceiling while kv_pool_tokens keeps reporting
the pool.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config import ModelConfig  # noqa: E402
from inference import gguf_sizes  # noqa: E402
from inference.backends.llama_cpp_backend import LlamaCppBackend  # noqa: E402
from conftest import TWO_3090S, machine_with, schema_config  # noqa: E402


def _model_cfg(n_ctx, model_max_context=None):
    return ModelConfig(
        name="m",
        family="harmony",
        path="/tmp/m.gguf",
        n_ctx=n_ctx,
        model_max_context=model_max_context,
        n_gpu_layers=0,
        seed=1,
        verbose=False,
    )


def test_stream_limit_defaults_to_pool():
    assert _model_cfg(131072).stream_context_limit == 131072


def test_stream_limit_is_min_of_pool_and_trained():
    # The 393k-pool case: allocation 3x the trained range.
    assert _model_cfg(393216, 131072).stream_context_limit == 131072
    # A pool smaller than the trained range keeps the pool bound.
    assert _model_cfg(49152, 131072).stream_context_limit == 49152


def _backend(model_ns) -> LlamaCppBackend:
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=2,
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=model_ns,
    )
    return LlamaCppBackend(schema_config(config))


def test_backend_stream_limit_reads_the_property():
    be = _backend(_model_cfg(393216, 131072))
    assert be._stream_ctx_limit() == 131072
    # a double built from the schema (schema_config) has the property too
    be2 = _backend(SimpleNamespace(family="harmony", n_ctx=8192))
    assert be2._stream_ctx_limit() == 8192


def test_health_reports_both_context_limits():
    be = _backend(_model_cfg(393216, 131072))
    info = be.get_health_status()
    # the swarm max context (pool) is the engine's: none before it exists
    assert "kv_pool_tokens" not in info
    assert info["model_max_context"] == 131072  # the model max context
    be._engine = SimpleNamespace(
        health=lambda: {"kv_pool_tokens": 393216},
        h_head_reads=0,
        _flow_pins={},
        **dict.fromkeys(
            (
                "h_flow_builds",
                "h_flow_hits",
                "h_flow_evicts",
                "h_decode_failures",
                "h_unhealed_decode_failures",
                "h_latch_heals",
            ),
            0,
        ),
    )
    assert be.get_health_status()["kv_pool_tokens"] == 393216


# GGUF header tables the preflight reads (gguf.GGUFReader stubbed).
GEMMA4 = {  # gemma-4 @262144: ~451GB of KV, reboot #3's arithmetic
    "general.architecture": "gemma4",
    "gemma4.block_count": 60,
    "gemma4.attention.head_count_kv": ([16] * 5 + [4]) * 10,
    "gemma4.attention.key_length": 512,
    "gemma4.attention.value_length": 512,
}
TINY_SPLIT = {  # one tiny layer; the weights are what counts, in three shards
    "general.architecture": "tiny",
    "tiny.block_count": 1,
    "tiny.attention.head_count_kv": [1],
    "tiny.attention.key_length": 1,
    "tiny.attention.value_length": 1,
    "split.count": 3,
}
TWO_LAYERS = {
    "general.architecture": "a",
    "a.block_count": 2,
    "a.attention.head_count_kv": [1, 1],
    "a.attention.key_length": 4,
    "a.attention.value_length": 4,
}


def _stub_gguf(monkeypatch, vals: dict) -> None:
    """gguf.GGUFReader answering ``vals`` for any file; and the host's memory
    fixed at the box's 137.4 GB, so a preflight passes or refuses the same on
    every machine (the physical ceiling is physical_gb x 0.87)."""
    import gguf

    from inference.backends import llama_cpp_backend

    class _Field:
        def __init__(self, v):
            self._v = v

        def contents(self):
            return self._v

    class _Reader:
        def __init__(self, path):
            pass

        def get_field(self, key):
            return _Field(vals[key]) if key in vals else None

    monkeypatch.setattr(gguf, "GGUFReader", _Reader)
    monkeypatch.setattr(llama_cpp_backend, "_physical_memory_gb", lambda: 137.4)


# ── KV preflight (reboot #3's guard) ──────────────────────────────────


def test_kv_bytes_from_header_matches_measured_anchors():
    # gpt-oss-120b: 36L x 8kvh x (64+64)d = 72KB/tok → 28.3GB @393216
    gpt_oss = gguf_sizes.kv_bytes_from_header(393216, [8] * 36, 64, 64)
    assert abs(gpt_oss / 1e9 - 29.0) < 1.0  # 73728 B/tok x 393216
    # gemma-4: 60L, kvh [16,16,16,16,16,4]x10, 512+512d = 1.68MB/tok
    kvh = ([16] * 5 + [4]) * 10
    gemma = gguf_sizes.kv_bytes_from_header(262144, kvh, 512, 512)
    assert abs(gemma / 1e9 - 451.0) < 2.0  # reboot #3's arithmetic
    assert gguf_sizes.kv_bytes_from_header(32768, kvh, 512, 512) / 1e9 < 60


def test_kv_preflight_refuses_oversize_and_passes_safe(tmp_path, monkeypatch):
    gguf_path = tmp_path / "m.gguf"
    gguf_path.write_bytes(b"x" * 1024)  # weights size ~0GB for the test

    def _fake_header_read(self):
        # emulate the gemma-4 header via the pure helper inputs
        kvh = ([16] * 5 + [4]) * 10
        return kvh, 512, 512

    be = _backend(_model_cfg(262144, 262144))
    be.config.model.swa_full = True
    be.config.model.path = gguf_path

    # monkeypatch the gguf read by substituting the whole preflight's
    # header extraction: patch GGUFReader at the import site with a stub.

    _stub_gguf(monkeypatch, GEMMA4)
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()

    # safe geometry passes silently
    be.config.model.n_ctx = 32768
    be._kv_preflight()

    # NON-swa_full CONFIGS ARE NO LONGER EXEMPT (changed 2026-07-29).
    #
    # This assertion used to read `be._kv_preflight()` — that a non-swa_full
    # config at 262144 was waved through — on the premise that "windowed
    # allocations are small by construction". That is true of a real
    # sliding-window model and false of one with no sliding window at all, and
    # it left 7 of 19 configs allocating full KV with no preflight.
    #
    # What it costs: on 2026-07-29 a computed 143.7GB against 137.4GB physical
    # hard-rebooted the machine 2m51s into the load, and llama.cpp emitted NO
    # error code — the process died allocating, so the always-on decode-code
    # guard never had a call to return from. Pre-allocation arithmetic is the
    # only thing that defends that band.
    #
    # Non-swa_full is still not held to the config's tight budget (that would
    # re-introduce false refusals on genuinely windowed models) — only to the
    # physical ceiling, which is what this ~451GB geometry blows through.
    be.config.model.n_ctx = 262144
    be.config.model.swa_full = False
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()

    # ...and it is the PHYSICAL ceiling doing the refusing, not a config budget:
    # a generous declaration cannot buy back an impossible allocation.
    be.config.model.kv_preflight_gb = 9999
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()


def test_weights_bytes_total_sums_every_shard(tmp_path):
    """A split GGUF must be measured whole.

    INCIDENT (2026-07-25): the preflight used os.path.getsize(path), which
    sees only the shard it was handed. Step-3.7-Flash ships as
    ...-00001-of-00003.gguf at 43+44+11GB, so the guard measured 46.5GB of a
    real 105GB and computed 52.5GB total — it cleared the 100GB default by
    ACCIDENT rather than by fitting. Under-counting weights by 55GB in the
    one calculation whose job is refusing a machine-rebooting allocation is
    the exact failure the guard exists to prevent.
    """
    for i, size in ((1, 3000), (2, 4000), (3, 1000)):
        (tmp_path / f"model-{i:05d}-of-00003.gguf").write_bytes(b"x" * size)
    first = str(tmp_path / "model-00001-of-00003.gguf")

    # header split.count and the filename fallback must agree
    assert gguf_sizes.weights_bytes_total(first, 3) == 8000
    assert gguf_sizes.weights_bytes_total(first, None) == 8000
    # and neither may collapse to the single-shard answer
    assert gguf_sizes.weights_bytes_total(first, 3) != 3000

    # a non-split model is unaffected
    solo = tmp_path / "solo.gguf"
    solo.write_bytes(b"x" * 777)
    assert gguf_sizes.weights_bytes_total(str(solo)) == 777


def test_weights_bytes_total_falls_back_when_shards_are_missing(tmp_path):
    """A declared shard count that does not match the files on disk must not
    silently under-count: glob what IS there rather than trusting the name."""
    (tmp_path / "m-00001-of-00005.gguf").write_bytes(b"x" * 100)
    (tmp_path / "m-00002-of-00005.gguf").write_bytes(b"x" * 250)
    first = str(tmp_path / "m-00001-of-00005.gguf")
    # split.count says 5, only 2 exist -> count the 2 present, not just the 1
    assert gguf_sizes.weights_bytes_total(first, 5) == 350


def test_kv_preflight_budget_precedence(tmp_path, monkeypatch):
    """Drives the REAL preflight: env override beats the config's declared
    budget, which beats the 100GB default. A model that legitimately needs
    more declares it in config so no launch-time env ritual can be forgotten.

    Geometry here is gemma-4 @262144 = ~451GB KV, far above every budget, so
    the only thing deciding refusal-vs-pass is the budget resolution itself.
    """
    gguf_path = tmp_path / "m.gguf"
    gguf_path.write_bytes(b"x" * 1024)

    _stub_gguf(monkeypatch, GEMMA4)
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)

    be = _backend(_model_cfg(262144, 262144))
    be.config.model.swa_full = True
    be.config.model.path = gguf_path

    # 1. default 100GB -> ~451GB refused
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()

    # 2. A CONFIG BUDGET CANNOT RAISE PAST PHYSICAL MEMORY (changed 2026-07-29).
    #    This previously asserted that `kv_preflight_gb = 500` ADMITS the ~451GB
    #    allocation. It does not any more: budgets are clamped to
    #    physical * _PHYSICAL_SAFETY_FRACTION. A number in a YAML file cannot
    #    make 451GB fit in 137GB, and the guard exists precisely because that
    #    allocation reboots the machine with no error code first.
    be.config.model.kv_preflight_gb = 500
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()

    # 3. Neither can the env override — same clamp, same reason. The override
    #    survives for what it is actually good for (LOWERING a budget, or
    #    waving through a marginal case below physical), not for authorising
    #    the impossible. The 2026-07-29 crash needed OURO_KV_PREFLIGHT_GB=9999
    #    to produce, and this is the line that would have refused it.
    monkeypatch.setenv("OURO_KV_PREFLIGHT_GB", "9999")
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()

    # 4. Lowering still works, which is the override's real job.
    be.config.model.n_ctx = 32768  # ~56GB, comfortably under physical
    be.config.model.kv_preflight_gb = None
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)
    be._kv_preflight()  # passes on its own merits
    monkeypatch.setenv("OURO_KV_PREFLIGHT_GB", "10")
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()


def test_probe_verified_ceiling_outranks_the_arithmetic(tmp_path, monkeypatch):
    """A measurement beats an estimate, and staleness invalidates it.

    The preflight sums KV + the weights FILE size, and file size over-counts an
    MoE under mmap: step-3.7's real ceiling of 138240 accounts to 146.3GB
    against 137.4GB physical, i.e. the arithmetic forbids a configuration that
    was observed to load and decode. `--probe-context` establishes such a
    ceiling by running it; this is the field that lets the guard accept it.

    Bound to the weights it was measured against, because the obvious failure
    is a requant silently inheriting a number that no longer describes it.
    """
    gguf_path = tmp_path / "m.gguf"
    gguf_path.write_bytes(b"x" * 1024)

    _stub_gguf(monkeypatch, GEMMA4)
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)

    be = _backend(_model_cfg(262144, 262144))
    be.config.model.swa_full = True
    be.config.model.path = gguf_path

    # Baseline: ~451GB, refused on arithmetic.
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()

    # A probe verified this exact n_ctx against these exact weights: accepted.
    be.config.model.probe_verified_n_ctx = 262144
    be.config.model.probe_verified_weights_bytes = 1024
    be._kv_preflight()

    # Below the verified ceiling is also fine — it is an upper bound.
    be.config.model.n_ctx = 131072
    be._kv_preflight()

    # ABOVE it is not covered by the measurement, so arithmetic resumes.
    be.config.model.n_ctx = 262144
    be.config.model.probe_verified_n_ctx = 131072
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()

    # STALE: the weights changed since verification, so the number no longer
    # describes this model and the guard must not trust it.
    be.config.model.probe_verified_n_ctx = 262144
    be.config.model.probe_verified_weights_bytes = 90_000_000_000
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()


def test_a_probe_ceiling_bound_to_no_weights_verifies_nothing(
    tmp_path, monkeypatch, caplog
):
    """probe_verified_weights_bytes null binds the ceiling to no file, so it
    verifies nothing and the arithmetic decides. Until 2026-12-20 a null was
    read as "nothing to compare" and the ceiling skipped the preflight
    outright: qwen3.8-27b's Q6_K ceiling stood over its Q8_0 on the Mac and
    the rig's IQ4_XS (qwen3.8-27b-cuda-translate), and a load the arithmetic
    prices at ~451 GB here was accepted unchecked."""
    import logging

    gguf_path = tmp_path / "m.gguf"
    gguf_path.write_bytes(b"x" * 1024)
    _stub_gguf(monkeypatch, GEMMA4)
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)

    be = _backend(_model_cfg(262144, 262144))
    be.config.model.swa_full = True
    be.config.model.path = gguf_path
    be.config.model.probe_verified_n_ctx = 262144
    be.config.model.probe_verified_weights_bytes = None
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
            be._kv_preflight()
    assert "records no weights" in caplog.text

    # the same ceiling bound to these weights still outranks the arithmetic
    be.config.model.probe_verified_weights_bytes = 1024
    be._kv_preflight()


def test_kv_preflight_refusal_names_its_basis(tmp_path, monkeypatch):
    """A refusal must say whether it is arguing from MEASURED bytes/token or
    from the header formula.

    The formula has over-predicted ~2x on interleaved-SWA and MLA
    architectures: it computed 130.4GB for gemma-4-31b whose real peak was
    ~81GB and refused a working config, costing an unattended arm (2026-07-27);
    it computed 106 KiB/token for glm-4.7-flash which measured 52.9. An
    operator reading a refusal needs to know which of those they are looking at,
    because the remedy differs — shrink n_ctx, or go measure the model.
    """
    gguf_path = tmp_path / "m.gguf"
    gguf_path.write_bytes(b"x" * 1024)

    _stub_gguf(monkeypatch, GEMMA4)
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)

    be = _backend(_model_cfg(262144, 262144))
    be.config.model.swa_full = True
    be.config.model.path = gguf_path

    with pytest.raises(RuntimeError, match="header FORMULA") as exc:
        be._kv_preflight()
    # ...and it points at the remedy rather than at the override.
    assert "kv_bytes_per_token_measured" in str(exc.value)

    # A config that HAS measured its geometry gets told so, and is not nagged
    # about measuring something it already measured.
    be.config.model.kv_bytes_per_token_measured = 2_000_000
    with pytest.raises(RuntimeError, match="MEASURED bytes/token") as exc2:
        be._kv_preflight()
    assert "kv_bytes_per_token_measured" not in str(exc2.value)


def test_kv_preflight_counts_every_shard_not_just_the_first(tmp_path, monkeypatch):
    """The preflight must SUM the shards, not merely be able to.

    A helper test alone does not pin this: reverting the call site to
    os.path.getsize leaves the helper green and unused, which is how the bug
    survived in the first place. This drives _kv_preflight over a real
    3-shard layout sized so the two answers straddle the budget —
    40GB (shard 1) passes, 105GB (all shards) refuses — so only correct
    wiring can produce the refusal.

    Shards are sparse files: real reported sizes, no disk consumed.
    """
    sizes = {1: 40, 2: 40, 3: 25}  # GB -> 105GB total, 40GB if only shard 1
    for i, gb in sizes.items():
        with open(tmp_path / f"w-{i:05d}-of-00003.gguf", "wb") as f:
            f.truncate(gb * 10**9)
    first = tmp_path / "w-00001-of-00003.gguf"

    _stub_gguf(monkeypatch, TINY_SPLIT)
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)

    be = _backend(_model_cfg(1024, 1024))
    be.config.model.swa_full = True
    be.config.model.path = first
    be.config.model.kv_preflight_gb = 100  # between 40 and 105

    with pytest.raises(RuntimeError, match="KV preflight REFUSED") as exc:
        be._kv_preflight()
    # and the refusal must REPORT the summed figure, not the first shard's
    assert "105.0GB weights" in str(exc.value).replace(" GB", "GB")


class TestStaticPrefixDoubleIncludeGuard:
    """The 2026-07-30 flow-pilot lesson: the contract is prompt = dynamic tail
    ONLY (the server prepends static_prefix — warm_flows.py is the reference
    client). A client that also leads its prompt with the head got the head
    TWICE: the flow cache skipped the pinned copy and prefilled the duplicate,
    so a HIT cost 2.3s MORE than cold while reporting cacheHit=true. The guard
    strips the duplicate loudly — on the uncached path too, where a doubled
    head is equally wrong."""

    HEAD = "## ROLE\nYou are the clerk.\n"
    TAIL = "## TASK\ndo the thing"

    @pytest.mark.parametrize("lead", [True, False], ids=["duplicated", "tail-only"])
    def test_the_head_reaches_the_prompt_build_once(self, monkeypatch, lead):
        import asyncio

        import core.inference as ci

        class _Built(Exception):
            pass

        seen = []

        async def prepare(text, *args, **kwargs):
            seen.append(text)
            raise _Built  # the prompt is assembled: nothing further to see

        monkeypatch.setattr(ci, "_prepare_text", prepare)
        prompt = (self.HEAD if lead else "") + self.TAIL
        with pytest.raises(_Built):
            asyncio.run(ci.run_completion(prompt=prompt, static_prefix=self.HEAD))
        assert seen == [self.HEAD + self.TAIL]


def test_the_preflight_prices_vision_with_the_governors_function(
    tmp_path, monkeypatch, caplog
):
    """The KV preflight and the memory governor price the vision path with one
    function (core/resident_models.vision_cost): the model's projector copies
    (vision_encoders). An image's cells are the text KV the preflight already
    counts. (Until 2026-12-21 every private vision context's KV was priced
    too.)"""
    import logging

    from core import resident_models

    gguf_path = tmp_path / "m.gguf"
    gguf_path.write_bytes(b"x" * 1024)
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"p" * 1000)

    _stub_gguf(monkeypatch, TWO_LAYERS)
    model = _model_cfg(1000)
    model.path = gguf_path
    model.mmproj_path = mmproj
    model.vision_encoders = 2
    be = _backend(model)
    be.config.knowledge = SimpleNamespace(images=False)
    seen = []
    real = resident_models.vision_cost
    monkeypatch.setattr(
        resident_models,
        "vision_cost",
        lambda config: seen.append(config) or real(config),
    )
    with caplog.at_level(logging.INFO):
        be._kv_preflight()
    assert seen == [be.config]
    # two projector copies of 1000 bytes, and nothing else
    assert "Vision adds 0.00GB" in caplog.text
    assert "(2 projector copies)" in caplog.text
    assert real(be.config).total == 2 * 1000


# ── an expert-streamed model's host memory (MiMo, M5 2026-12-01) ──────

GB = 1024**3


@pytest.mark.parametrize(
    "on_host, want",
    [
        (False, (0, 30 * GB)),  # the box: the loader's RAM cache only
        (True, (7 * GB, 30 * GB + 100 * GB)),  # unified, CPU layers, unread cards
    ],
    ids=["layers-on-the-cards", "whole-load-on-the-host"],
)
def test_a_streamed_model_is_priced_by_what_sits_in_host_memory(
    monkeypatch, on_host, want
):
    """The routed experts stream from disk, so the host holds the loader's RAM
    cache; the resident weights and the KV join it only where the whole load
    is held to host memory (_preflight_placement). Counting the file refused
    MiMo-V2.6-Pro (554 GB) at 557 GB; the opposite slip admits a config past
    physical memory, the hard-reboot case the preflight exists for."""
    monkeypatch.setattr(
        gguf_sizes, "streamed_expert_bytes", lambda path, split: 454 * GB
    )
    model = SimpleNamespace(ouro_env={"LLAMA_MOE_STREAM_RAM_CACHE_GB": "30"})
    be = _backend(_model_cfg(4096))
    got = be._stream_host_bytes(model, "/m.gguf", 1, 7 * GB, 554 * GB, on_host)
    assert got == want


# ── a load is checked against the memory its bytes live in (2026-12-15) ──
#
# The owner's ruling: "My instinct says we are not running off of gpu for these
# models, so host ram probably should not factor in." The 3060 box is a VM with
# 10.4 GB of host RAM and a 12 GB card: gemma-4-12b-3060 at its true 47,104
# B/token computes 9.3 GB, which the host rule (0.87 x 10.4 = 9.0 GB) refused,
# though the card held it at 9,797 MiB with 2.4 GB to spare.

# What a card machine's bundle enumerates (resident_models.gpu_devices):
# (name, total GiB, free GiB).
GIB = 1024**3
THE_3060 = [("CUDA0", 11.75, 11.5)]
GEMMA_3060_WEIGHTS = 6_975_879_296  # gemma-4-12b-it-qat-q4_0.gguf


def _card_backend(tmp_path, monkeypatch, *, weights, n_ctx, per_tok, **model):
    """A backend whose model is ``weights`` bytes on disk (a sparse file), a
    TWO_LAYERS header, ``per_tok`` measured KV bytes a token, every layer
    offloaded (n_gpu_layers -1) on one card (split_mode none) unless
    ``model`` says otherwise."""
    path = tmp_path / "m.gguf"
    with open(path, "wb") as f:
        f.truncate(weights)
    _stub_gguf(monkeypatch, TWO_LAYERS)
    monkeypatch.delenv("OURO_KV_PREFLIGHT_GB", raising=False)
    cfg = _model_cfg(n_ctx)
    cfg.path = path
    cfg.n_gpu_layers = -1
    cfg.split_mode = "none"
    cfg.kv_bytes_per_token_measured = per_tok
    for key, value in model.items():
        setattr(cfg, key, value)
    be = _backend(cfg)
    be.config.knowledge = SimpleNamespace(images=False)
    return be


def _gemma_3060(tmp_path, monkeypatch):
    return _card_backend(
        tmp_path,
        monkeypatch,
        weights=GEMMA_3060_WEIGHTS,
        n_ctx=49152,
        per_tok=47104,
    )


def test_a_load_that_fits_its_card_is_not_held_to_host_ram(tmp_path, monkeypatch):
    """gemma-4-12b-3060 at its true figure: 6.98 GB of weights + 2.32 GB of KV
    = 9.29 GB, over the VM's host budget (0.87 x 10.4 = 9.05 GB) and inside
    the card (12 GB, 1 GiB of headroom). Its layers are on the card, so the
    card decides and the load is admitted."""
    be = _gemma_3060(tmp_path, monkeypatch)
    machine_with(monkeypatch, physical_gb=10.4, cards=THE_3060)
    be._kv_preflight()


@pytest.mark.parametrize("load", ["gemma-3060", "streamed"])
def test_unified_memory_holds_the_whole_load_to_host_ram(tmp_path, monkeypatch, load):
    """The Mac's rule does not change: on unified memory the GPU allocates
    from host RAM, so the whole load is refused against host RAM, and the
    cards are not read at all (an allocation past physical memory rebooted
    the M1 four times, 2026-07-24 and 07-29). The gemma load that fits the
    3060's card; a streamed model whose 20 GiB RAM cache fits a 137.4 GB host
    but whose resident weights (the whole 200 GB file here: the stub header
    has no tensor table) do not."""
    if load == "gemma-3060":
        be = _gemma_3060(tmp_path, monkeypatch)
        physical_gb = 10.4
    else:
        be = _card_backend(
            tmp_path,
            monkeypatch,
            weights=200 * 10**9,
            n_ctx=4096,
            per_tok=1024,
            moe_stream=True,
            ouro_env={"LLAMA_MOE_STREAM_RAM_CACHE_GB": "20"},
        )
        physical_gb = 137.4
    reads = machine_with(
        monkeypatch, physical_gb=physical_gb, cards=TWO_3090S, unified=True
    )
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()
    assert reads == []


def test_a_load_that_does_not_fit_its_card_is_refused_naming_it(tmp_path, monkeypatch):
    """12 GB of weights on a 12 GB card: host RAM (137.4 GB) has room, the
    card does not, and the refusal names the card."""
    be = _card_backend(
        tmp_path, monkeypatch, weights=12 * 10**9, n_ctx=4096, per_tok=1024
    )
    machine_with(monkeypatch, physical_gb=137.4, cards=THE_3060)
    with pytest.raises(RuntimeError, match="KV preflight REFUSED") as exc:
        be._kv_preflight()
    assert "CUDA0" in str(exc.value)


def test_a_card_another_process_holds_is_checked_by_its_free_memory(
    tmp_path, monkeypatch
):
    """The governor's measured check, the same for the primary as for a
    secondary (resident_models.cards_check): 10 GB priced fits a 23.5 GiB
    card's budget, but another process holds all but 5 GiB of it."""
    be = _card_backend(
        tmp_path, monkeypatch, weights=10 * 10**9, n_ctx=4096, per_tok=1024
    )
    machine_with(monkeypatch, physical_gb=137.4, cards=[("CUDA0", 23.5, 5.0)])
    with pytest.raises(RuntimeError, match="KV preflight REFUSED") as exc:
        be._kv_preflight()
    assert "CUDA0" in str(exc.value)
    machine_with(monkeypatch, physical_gb=137.4, cards=[("CUDA0", 23.5, 23.0)])
    be._kv_preflight()


def test_a_measured_first_vision_request_replaces_its_price_on_the_card(
    tmp_path, monkeypatch
):
    """paddle-ocr-vl-3060's shape: four projector copies (0.9 GB each), no
    measured first-request figure, so the governor prices each encoder with
    UNMEASURED_ENCODER_BYTES (1.5 GiB, muse's). On a card with 8 GiB free that
    price refuses, and the refusal names the figure that replaces it; the
    measured figure (4 GiB here) is admitted."""
    be = _card_backend(
        tmp_path,
        monkeypatch,
        weights=5 * 10**8,
        n_ctx=4096,
        per_tok=1024,
        vision_encoders=4,
    )
    mmproj = tmp_path / "mmproj.gguf"
    with open(mmproj, "wb") as f:
        f.truncate(9 * 10**8)
    be.config.model.mmproj_path = mmproj
    machine_with(monkeypatch, physical_gb=10.4, cards=[("CUDA0", 11.75, 8.0)])
    with pytest.raises(RuntimeError, match="KV preflight REFUSED") as exc:
        be._kv_preflight()
    assert "vision_first_request_bytes" in str(exc.value)
    be.config.model.vision_first_request_bytes = {"batched": {0: 4 * GIB}}
    be._kv_preflight()


@pytest.mark.parametrize(
    "tensor_split, refused",
    [([1, 1], None), ([3, 1], "CUDA0"), ([1, 3], "CUDA1")],
    ids=["even", "three-quarters-on-card-0", "three-quarters-on-card-1"],
)
def test_a_split_load_is_checked_card_by_card(
    tmp_path, monkeypatch, tensor_split, refused
):
    """40 GB of weights over two 23.5 GiB cards: an even split fits both, and
    three quarters on one card does not fit that card, though the two cards
    together hold it."""
    be = _card_backend(
        tmp_path,
        monkeypatch,
        weights=40 * 10**9,
        n_ctx=4096,
        per_tok=1024,
        split_mode="tensor",
        tensor_split=tensor_split,
    )
    machine_with(monkeypatch, physical_gb=137.4, cards=TWO_3090S)
    if refused is None:
        be._kv_preflight()
        return
    with pytest.raises(RuntimeError, match="KV preflight REFUSED") as exc:
        be._kv_preflight()
    assert refused in str(exc.value)


@pytest.mark.parametrize(
    "case",
    ["cpu-layers", "streaming-ram-cache", "projector-on-the-cpu"],
)
def test_host_side_bytes_still_meet_the_host_rule(tmp_path, monkeypatch, case):
    """Bytes that stay in host RAM are held to it while the cards have room:
    a model with layers on the CPU (every byte, since how llama.cpp splits it
    is priced nowhere), an expert loader's RAM cache, a projector kept on the
    CPU. Each row is refused on a 10.4 GB host beside two empty 3090s, and
    admitted with the same bytes on a 137.4 GB host."""
    cards = TWO_3090S
    if case == "cpu-layers":
        # 8 GB + 4 GB of KV: the cards could hold it; layer 2 stays on the CPU
        model = dict(weights=8 * 10**9, per_tok=1_000_000, n_gpu_layers=1)
    elif case == "streaming-ram-cache":
        # 200 GB file, experts streamed; the loader caches 20 GiB of them
        model = dict(
            weights=200 * 10**9,
            per_tok=1024,
            moe_stream=True,
            ouro_env={"LLAMA_MOE_STREAM_RAM_CACHE_GB": "20"},
        )
    else:
        model = dict(
            weights=10**9,
            per_tok=1024,
            vision_projector_gpu=False,
        )
    weights = model.pop("weights")
    per_tok = model.pop("per_tok")
    be = _card_backend(
        tmp_path, monkeypatch, weights=weights, n_ctx=4096, per_tok=per_tok, **model
    )
    if case == "projector-on-the-cpu":
        mmproj = tmp_path / "mmproj.gguf"
        with open(mmproj, "wb") as f:
            f.truncate(10 * 10**9)
        be.config.model.mmproj_path = mmproj
    machine_with(monkeypatch, physical_gb=10.4, cards=cards)
    with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
        be._kv_preflight()
    machine_with(monkeypatch, physical_gb=137.4, cards=cards)
    be._kv_preflight()


@pytest.mark.parametrize(
    "cards",
    [[], [("CUDA0", 0, 0)]],
    ids=["none-enumerated", "a-card-reports-no-memory"],
)
def test_cards_that_cannot_be_read_hold_the_load_to_host_ram(
    tmp_path, monkeypatch, caplog, cards
):
    """A machine that is not unified, whose cards cannot be read (the bundle
    enumerates none; CUDA's memory query failed, which ggml reports as 0/0):
    where a byte lands is unknown, so the whole load is held to host RAM, said
    with a warning. Not waved through, and the refusal says why."""
    import logging

    be = _gemma_3060(tmp_path, monkeypatch)
    machine_with(monkeypatch, physical_gb=10.4, cards=cards)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="KV preflight REFUSED"):
            be._kv_preflight()
    assert [r for r in caplog.records if r.levelno == logging.WARNING]
    machine_with(monkeypatch, physical_gb=137.4, cards=cards)
    be._kv_preflight()


@pytest.mark.parametrize(
    "unified, ngl, cards, on_cards",
    [
        (True, -1, TWO_3090S, False),
        (False, -1, TWO_3090S, True),
        (False, 3, TWO_3090S, True),  # past block_count 2: the output layer too
        (False, 2, TWO_3090S, False),  # the output layer stays on the CPU
        (False, 0, TWO_3090S, False),
        (False, -1, [], False),
    ],
    ids=[
        "unified",
        "all-layers",
        "ngl-past-the-layers",
        "ngl-equals-the-layers",
        "ngl-0",
        "no-cards",
    ],
)
def test_where_a_loads_layers_live(
    tmp_path, monkeypatch, unified, ngl, cards, on_cards
):
    """_preflight_placement by typed facts: unified memory, n_gpu_layers
    against the header's block_count (TWO_LAYERS: 2), and the cards read."""
    be = _card_backend(
        tmp_path, monkeypatch, weights=1024, n_ctx=4096, per_tok=1024, n_gpu_layers=ngl
    )
    machine_with(monkeypatch, physical_gb=137.4, cards=cards, unified=unified)
    placement = be._preflight_placement(gguf_sizes.header(str(be.config.model.path)))
    assert bool(placement.cards) is on_cards


# ── the row gather at the boot (2026-12-31) ───────────────────────────
#
# llama.cpp's kv_rows reserves on Metal one layer's K and V for the whole pool for every sequence. Nothing at boot priced
# it until this: gpt-oss-120b-a5-swarm-524k passed the check and asked for 160 GiB. Catalog rule R8 holds the configs in
# the repository; this holds the one on the machine, from the file's own header.

HY3 = {  # 81 layers x 8 KV heads x (128 + 128) x 2 B: 4,096 bytes a cell a layer
    "general.architecture": "hy",
    "hy.block_count": 81,
    "hy.attention.head_count_kv": 8,
    "hy.attention.key_length": 128,
    "hy.attention.value_length": 128,
}


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """(config changes) -> a backend on the Mac (137.4 GB, unified) for a 108.3 GB model of 81 layers at 32,768 cells and
    128 seats, its preflight ready to run."""
    from inference.backends import llama_cpp_backend as lcb
    from inference.llama_compat import KV_ROWS_DISABLE

    _stub_gguf(monkeypatch, HY3)
    machine_with(monkeypatch, physical_gb=137.4, unified=True)
    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda p, *a: 108_278_458_240)  # fmt: skip
    monkeypatch.setattr(lcb, "bundle_lib_dir", lambda: None)
    for name in ("OURO_KV_PREFLIGHT_GB", KV_ROWS_DISABLE):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "m.gguf").write_bytes(b"x")

    def build(seats=128, **model):
        be = _backend(_model_cfg(32_768, 262_144))
        be.config.model.path = tmp_path / "m.gguf"
        be.config.model.swa_full = True
        for key, value in model.items():
            setattr(be.config.model, key, value)
        be.config.resources.max_concurrent_requests = seats
        return LlamaCppBackend(be.config)

    return build


@pytest.mark.parametrize("verified", [None, 36_864])
def test_a_boot_the_row_gather_would_overrun_is_refused(mac, verified):
    """119.1 GB pass today's check; the gather of 131 sequences is 17.6 more. A context a probe verified is refused too:
    the probe ran before the gather existed, or at another seat count."""
    model = {
        "probe_verified_n_ctx": verified,
        "probe_verified_weights_bytes": verified and 108_278_458_240,
    }
    mac(kv_rows=False, **model)._kv_preflight()
    be = mac(**model)
    sequences = be._batched_seq_map().n_seq_max
    assert sequences > 128
    with pytest.raises(RuntimeError) as refused:
        be._kv_preflight()
    said = str(refused.value)
    gather = 4096 * 32_768 * sequences / 1e9
    for part in (
        "KV preflight REFUSED",
        f"{sequences} sequences",
        "32,768 cells",
        "4,096 bytes",
        f"{gather:.1f}GB",
        "10.9GB KV",
        "108.3GB weights",
        f"{gather + 119.15:.1f}GB > 119.5GB",
        "model.kv_rows: false",
        "resources.max_concurrent_requests (128 now)",
    ):
        assert part in said, (part, said)


def test_fewer_sequences_boot_with_the_gather_on(mac):
    be = mac(seats=128, n_ctx=8192)
    be._kv_preflight()  # 4.4 GB of gather beside 111.0
    mac(seats=1, n_ctx=24_576)._kv_preflight()


def test_the_gather_is_priced_only_where_it_is_reserved(mac, monkeypatch):
    """Off in the environment, on a bundle older than kv_rows, without flash attention, or on cards: nothing is added."""
    from inference.backends import llama_cpp_backend as lcb
    from inference.llama_compat import KV_ROWS_DISABLE

    with pytest.raises(RuntimeError, match="row gather"):
        mac()._kv_preflight()
    mac(flash_attn_type="off")._kv_preflight()
    with monkeypatch.context() as m:
        m.setenv(KV_ROWS_DISABLE, "1")
        mac()._kv_preflight()
        with pytest.raises(RuntimeError, match="row gather"):
            mac(kv_rows=True)._kv_preflight()  # clears the switch before the context
    with monkeypatch.context() as m:
        m.setattr(lcb, "kv_rows_known", lambda lib: False)
        mac()._kv_preflight()
    machine_with(monkeypatch, physical_gb=137.4, unified=False)
    mac(n_gpu_layers=0)._kv_preflight()


def test_a_load_over_by_itself_keeps_its_own_refusal(mac):
    """Where the KV alone does not fit, turning the gather off would not help: the refusal says to shrink n_ctx."""
    with pytest.raises(RuntimeError, match="Shrink n_ctx"):
        mac(n_ctx=65_536)._kv_preflight()


def test_the_largest_layer_reads_each_layers_own_heads_and_lengths():
    facts = {"block_count": 3, "head_count": 32, "head_count_kv": [16, 0, 4], "key_length": 512, "value_length": 512}  # fmt: skip
    assert gguf_sizes.largest_layer_bytes(facts) == 16 * 1024 * 2
    swa = {"key_length_swa": 256, "value_length_swa": 256, "sliding_window_pattern": [True, False, False]}  # fmt: skip
    assert gguf_sizes.largest_layer_bytes({**facts, **swa}) == 16 * 512 * 2
    plain = {"block_count": 36, "head_count": 64, "head_count_kv": 8, "embedding_length": 4096}  # fmt: skip
    assert gguf_sizes.largest_layer_bytes(plain) == 2048
    assert gguf_sizes.largest_layer_bytes({}) == 0
