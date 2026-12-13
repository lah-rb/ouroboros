"""The llama.cpp binding seam (ouro_llama, the one binding; dev/llama_bindings/PLAN.md, M3, 2026-12-01).

Config rules (the llama-cpp-python fork was removed on 2026-12-11 and is refused by name), the one-bundle-per-process
latch, the batched grammar fix, and the compat Llama's translation of the keyword arguments LLMVP passes. The bundle-loading check runs in a subprocess (one binding per process) and needs a
built bundle plus a small GGUF; it skips without them.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import contextlib

from conftest import make_config
from core.config import get_config, set_config
from inference import llama_compat

LLMVP = Path(__file__).resolve().parents[1]
SMALL_GGUF = (
    Path.home() / "models" / "unsloth" / "Qwen3.5-0.8B-GGUF" / "Qwen3.5-0.8B-Q8_0.gguf"
)
BUNDLE = os.environ.get("OURO_LLAMA_TEST_BUNDLE", "fork-b11372")


@pytest.fixture(autouse=True)
def _fresh_latch():
    # (the suite's test binding pins the latch to ouro; the latch tests are marked real_binding_seam)
    llama_compat._reset_for_tests()
    yield
    llama_compat._reset_for_tests()


@contextlib.contextmanager
def installed_config(cfg):
    """Install cfg as the process config for the block; restore the previous one after."""
    prev = getattr(get_config, "_config", None)
    set_config(cfg)
    try:
        yield cfg
    finally:
        if prev is not None:
            set_config(prev)
        else:
            get_config._config = None


def _batched(**model_extra):
    """A cache_strategy batched config (conftest.make_config) with ``model_extra``."""
    return make_config(model_extra=model_extra)


def test_ngram_speculation_is_refused_by_name():
    # pool-only, and gone with pool mode (2026-12-11); ouro never had it
    with pytest.raises(ValueError, match="model.speculative went with pool mode"):
        _batched(speculative=True)


#: The one-line refusals (core/config.py REMOVED_VALUES / REMOVED_FORK_KEYS).
BINDING_REFUSED = (
    "model.llama_backend went with the llama-cpp-python fork on 2026-12-11; "
    "there is no ouro_llama equivalent: remove the line"
)
HANDLER_REFUSED = "vision_path 'handler' was removed (2026-12-11); use auto or private"


@pytest.mark.parametrize("value", ["fork", "auto", "ouro", "ik"])
def test_the_binding_choice_is_refused_by_name(value):
    """The llama-cpp-python fork was removed on 2026-12-11 (owner: "fork drop
    as recommended"), which left the binding choice one value: the key is
    refused at load with one dated line, whatever it states."""
    with pytest.raises(ValueError) as err:
        _batched(llama_backend=value)
    assert BINDING_REFUSED in str(err.value)


def test_what_went_with_the_fork_is_refused_by_name():
    """The handler vision path, the handler choice and the fork's hybrid
    checkpoints went with it: each refused with its own line."""
    with pytest.raises(ValueError) as err:
        _batched(vision_path="handler")
    assert HANDLER_REFUSED in str(err.value)
    for key in ("vision_handler", "ctx_checkpoints"):
        with pytest.raises(ValueError) as err:
            _batched(**{key: None})
        assert f"model.{key} went with the llama-cpp-python fork on 2026-12-11" in str(
            err.value
        )


@pytest.mark.real_binding_seam  # the latch itself, not the suite's test binding
def test_the_bundle_is_fixed_at_first_use():
    """The first use fixes the process's bundle from the config installed then;
    a later config naming another bundle does not move it (two libggml copies
    cannot share a process: ouro_llama.load refuses the second)."""
    with installed_config(_batched(ouro_bundle="x")):
        llama_compat._fix_bundle()
        assert llama_compat._bundle == "x"
    with installed_config(_batched(ouro_bundle="y")):
        llama_compat._fix_bundle()
        assert llama_compat._bundle == "x"


@pytest.mark.real_binding_seam  # the module as production imports it
def test_nothing_in_the_seam_reaches_for_the_fork():
    import inspect

    src = inspect.getsource(llama_compat)
    assert "import llama_cpp" not in src and "from llama_cpp" not in src
    assert not hasattr(llama_compat, "FORK") and not hasattr(llama_compat, "is_ouro")


def test_a_config_that_names_no_bundle_takes_the_machines_default(
    tmp_path, monkeypatch
):
    """model.ouro_bundle, else $OURO_LLAMA_BUNDLE, else <backends>/default: one
    pointer per machine swaps the llama.cpp its configs run on."""
    from ouro_llama import _lib

    monkeypatch.setenv("OURO_LLAMA_BACKENDS", str(tmp_path))
    monkeypatch.delenv("OURO_LLAMA_BUNDLE", raising=False)
    with pytest.raises(_lib.OuroError, match="no default"):
        _lib.resolve_bundle(None)
    for name in ("fork-b1", "fork-b2"):
        (tmp_path / name / "lib").mkdir(parents=True)
        (tmp_path / name / "manifest.json").write_text("{}")
    (tmp_path / "default").symlink_to("fork-b1")
    assert _lib.resolve_bundle(None) == (tmp_path / "fork-b1").resolve()
    monkeypatch.setenv(
        "OURO_LLAMA_BUNDLE", "fork-b2"
    )  # the environment outranks the pointer
    assert _lib.resolve_bundle(None) == (tmp_path / "fork-b2").resolve()
    assert (
        _lib.resolve_bundle("fork-b1") == (tmp_path / "fork-b1").resolve()
    )  # a named bundle outranks both


def test_batched_grammar_accepts_the_gbnf_string():
    # StreamRequest.grammar is the GBNF text; the builder used to read `grammar._grammar` from it and raise.
    # ouro's sampling classes, from the suite's test binding (until 2026-12-11 a fork config here: the fork's).
    from inference.batched_engine import build_sampling_params

    p = build_sampling_params({}, seed=1, fallback_seed=0, grammar='root ::= "a"')
    assert p.grammar == 'root ::= "a"'

    class G:
        _grammar = 'root ::= "b"'

    assert (
        build_sampling_params({}, seed=1, fallback_seed=0, grammar=G()).grammar
        == 'root ::= "b"'
    )
    assert (
        build_sampling_params({}, seed=1, fallback_seed=0, grammar=None).grammar == ""
    )


def test_load_options_fill_the_bindings_defaults():
    """The config's settings in ouro's names, and what an unset one loads
    with: the values the binding has always built (inference/load_options.py)."""
    import multiprocessing

    from inference.load_options import context_options, model_options

    m = {
        "n_ctx": 32768,
        "n_gpu_layers": -1,
        "split_mode": "tensor",
        "tensor_split": [1, 1],
        "flash_attn_type": "auto",
        "swa_full": True,
        "kv_unified": True,
        "n_batch": 2048,
    }
    mo = model_options(m)
    co = context_options(m, n_seq_max=20, n_threads=8)
    assert (
        mo["n_gpu_layers"] == -1
        and mo["split_mode"] == "tensor"
        and mo["tensor_split"] == [1.0, 1.0]
    )
    assert (
        mo["load_mode"] == "auto"
        and mo["lazy_mode"] == "auto"
        and mo["use_extra_bufts"] is True
    )
    assert co["n_batch"] == 2048 and co["n_ubatch"] == 512 and co["n_seq_max"] == 20
    assert co["n_threads"] == 8 and co["n_threads_batch"] == multiprocessing.cpu_count()
    assert (
        co["flash_attn"] == "auto"
        and co["swa_full"] is True
        and co["kv_unified"] is True
    )
    # the binding's own YaRN defaults and per-seq outputs, not llama.cpp's
    assert (
        co["yarn_ext_factor"],
        co["yarn_attn_factor"],
        co["yarn_beta_fast"],
        co["yarn_beta_slow"],
    ) == (-1.0, 1.0, 32.0, 1.0)
    assert co["n_outputs_max_per_seq"] == 1
    # n_batch never exceeds n_ctx; op_offload left to llama.cpp; a mapping
    # passes swa_full / kv_unified only when it states them; no split
    # configured loads as "layer"
    bare = {"n_ctx": 1024, "n_batch": 4096, "n_gpu_layers": -1}
    assert context_options(bare)["n_batch"] == 1024
    assert "op_offload" not in co
    assert not {"swa_full", "kv_unified"} & set(context_options(bare))
    assert model_options(bare)["split_mode"] == "layer"
    assert model_options(bare)["main_gpu"] == 0
    assert context_options(dict(bare, flash_attn_type="on"))["flash_attn"] == "on"


def test_compat_rejects_unknown_arguments():
    from ouro_llama.compat import OuroLlama

    with pytest.raises(TypeError, match="unexpected keyword"):
        OuroLlama("/nonexistent.gguf", {}, n_ctxx=4096)


def _bundle_ok() -> bool:
    try:
        from ouro_llama._lib import resolve_bundle

        resolve_bundle(BUNDLE)
        return SMALL_GGUF.is_file()
    except Exception:
        return False


VOCAB = textwrap.dedent("""
    import ouro_llama as ol
    from inference.load_options import model_options
    ol.load(BUNDLE)
    t = ol.Model(PATH, model_options({"n_gpu_layers": -1}, vocab_only=True))
    ids = t.tokenize(b"Hello, world", add_special=True, parse_special=False)
    assert ids and t.detokenize(ids[1:] if t.flag("add_bos") else ids) == b"Hello, world", ids
    assert t.n_vocab > 1000 and isinstance(t.metadata(), dict) and t.metadata()
    print("VOCAB OK")
    """)


@pytest.mark.skipif(
    not _bundle_ok(), reason="needs a built ouro bundle and the small Qwen3.5 GGUF"
)
def test_the_vocab_only_tokenizer_in_a_fresh_process():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            f"PATH = {str(SMALL_GGUF)!r}\nBUNDLE = {BUNDLE!r}\n" + VOCAB,
        ],
        cwd=str(LLMVP),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0 and "VOCAB OK" in r.stdout, (
        r.stdout[-2000:] + r.stderr[-4000:]
    )


def test_a_non_causal_image_past_n_ubatch_is_refused_not_aborted():
    # llama.cpp GGML_ASSERTs (process abort) on a non-causal image larger than
    # n_ubatch; the dedicated and batched paths refuse it as an intake error
    from inference.vision_batched import MediaChunk, MtmdEncoder
    from inference.vision_images import ImageIntakeError

    class Ctx:
        def int(self, key):
            return {"n_ubatch": 512}[key]

    big = MediaChunk(ptr=None, n_tokens=962, needs_atomic=True, non_causal=True)
    with pytest.raises(ImageIntakeError, match="962 tokens"):
        MtmdEncoder._check_fits_ubatch(Ctx(), big)
    big._freed = True
    for ok in (
        MediaChunk(ptr=None, n_tokens=400, needs_atomic=True, non_causal=True),
        MediaChunk(ptr=None, n_tokens=2835, needs_atomic=True, non_causal=False),
    ):
        MtmdEncoder._check_fits_ubatch(
            Ctx(), ok
        )  # fits, or causal (M-RoPE): no refusal
        ok._freed = True


def test_n_ubatch_and_image_budget_are_validated_per_config():
    assert _batched(n_ubatch=2048).model.n_ubatch == 2048
    assert _batched(vision_image_max_tokens=512).model.vision_image_max_tokens == 512
    with pytest.raises(ValueError, match="n_ubatch"):
        _batched(n_ubatch=4096, n_batch=2048)
    with pytest.raises(ValueError, match="vision_image_max_tokens"):
        _batched(vision_image_max_tokens=0)


def test_windowed_batched_is_the_restricted_profile_on_windowed_caches():
    from core.config import Config
    from tests.test_batched_engine import _cfg

    c = Config.model_validate(
        {**_cfg(stack=False), "cache_strategy": "windowed_batched"}
    )
    assert c.restricted_profile and c.model.swa_full is False


@pytest.mark.parametrize("strategy", ["batched", "hybrid_batched", "windowed_batched"])
def test_every_served_context_is_unified(strategy):
    """kv_unified is no setting: a config's model section always loads one
    cell pool the sequences share, whatever the strategy, beside the swa_full
    it states."""
    from core.config import Config
    from inference.load_options import context_options
    from tests.test_batched_engine import _cfg

    for swa_full in (True, False) if strategy != "batched" else (True,):
        raw = {**_cfg({"swa_full": swa_full}, stack=False), "cache_strategy": strategy}
        co = context_options(Config.model_validate(raw).model)
        assert co["kv_unified"] is True and co["swa_full"] is swa_full


def test_the_restricted_rewind_cuts_inside_the_window_the_cache_still_holds():
    # llama.cpp purges every position of a seq below a cell it gives away, so all
    # of [seq_pos_min, seq_pos_max] is present; the position written next attends
    # to one window, so a cut to pos is exact when seq_pos_min <= pos - window + 1
    # (dev/llama_bindings/window_draft_cut_probe.py, 2026-12-09)
    from types import SimpleNamespace

    from inference.batched_engine import BatchedEngine, CacheProfile

    class Ctx:
        def __init__(self, pos_min, pos_max):
            self.pos_min_v, self.pos_max_v, self.cuts = pos_min, pos_max, []

        def memory_seq_rm(self, seq, p0, p1):
            self.cuts.append((seq, p0, p1))
            self.pos_max_v = min(self.pos_max_v, p0 - 1)
            return True

        def memory_seq_pos_max(self, seq):
            return self.pos_max_v

        def memory_seq_pos_min(self, seq):
            return self.pos_min_v

    def rewind(ctx, pos, window=1024):
        e = SimpleNamespace(
            _llama=SimpleNamespace(_ctx=ctx),
            profile=CacheProfile(restricted=True, swa_window=window),
            _seats=[],
        )
        e._seat_rm = BatchedEngine._seat_rm.__get__(e)
        return BatchedEngine._rewind_seq(e, 0, pos)

    # a draft's rejected rows at the end of a long seq: 3,998 attends to 2975..3997
    assert rewind(Ctx(pos_min=2975, pos_max=4000), 3998) is True
    edge = Ctx(pos_min=2976, pos_max=4000)  # 2975 was given away
    assert rewind(edge, 3998) is False and edge.cuts == []
    assert rewind(edge, 3999) is True and edge.cuts == [(0, 3999, -1)]
    # a deeper rewind reaches below what the cache holds
    assert rewind(Ctx(pos_min=2900, pos_max=4000), 3500) is False
    # a seq whose cells all remain cuts anywhere, and an empty cut always lands
    assert rewind(Ctx(pos_min=0, pos_max=4000), 400) is True
    # no window (a recurrent hybrid): llama.cpp's own answer decides
    assert rewind(Ctx(pos_min=3990, pos_max=4000), 3500, window=0) is True
    assert rewind(Ctx(pos_min=2976, pos_max=4000), 4001) is True


def test_the_window_reserve_covers_pinned_heads_out_of_window_cells():
    # llama.cpp budgets one window per seq id (n_swa x n_seq_max + n_ubatch); a
    # pinned head holds its whole length, shared with its seats, never reclaimed
    from inference.batched_engine import plan_seq_map, swa_reserve_for

    assert swa_reserve_for([2547], 1024) == 2  # gemma-4-12b's head: 1,523 dead cells
    assert swa_reserve_for([900, 0], 1024) == 0  # within one window: nothing dead
    assert swa_reserve_for([2048, 1500], 1024) == 2  # 1,024 + 476 dead
    assert swa_reserve_for([5000], 0) == 0  # no window
    base = plan_seq_map(1, ["default"], [])
    m = plan_seq_map(1, ["default"], [], swa_reserve=2)
    assert m.n_seq_max == base.n_seq_max + 2 and m.swa_reserve == 2
    assert m.persona_seqs == base.persona_seqs  # the reserve sits above every band
    with pytest.raises(ValueError):
        plan_seq_map(1, [], [], swa_reserve=-1)


def test_no_window_reserve_for_per_sequence_window_streams(monkeypatch):
    """dsv4 (DeepSeek-V4 / V4.1) keeps a window stream PER SEQUENCE even under
    kv_unified (llama-kv-cache-dsv4.cpp, unified_raw = false): reserve ids hold
    nothing there and each costs a full stream (~5.5 GB a card at 64k for
    DeepSeek-V4.1's ~38 ids, 2026-12-04). Other windowed archs keep theirs."""
    from types import SimpleNamespace

    from inference.backends.llama_cpp_backend import LlamaCppBackend

    def backend(arch, n_swa=128):
        b = LlamaCppBackend.__new__(LlamaCppBackend)
        b.config = SimpleNamespace(model=SimpleNamespace(swa_full=False, path="x"))
        monkeypatch.setattr(b, "_header_arch", lambda: arch, raising=False)
        monkeypatch.setattr(b, "_header_n_swa", lambda: n_swa, raising=False)
        return b

    for arch in ("deepseek41", "deepseek4"):
        b = backend(arch)
        assert b._per_seq_window_streams() is True
        assert b._swa_reserve_ids([]) == 0 and b._swa_reserve_cells == 0
    assert backend("gemma3")._per_seq_window_streams() is False
    assert backend("mimo2")._per_seq_window_streams() is False


def test_moe_streaming_reaches_the_model_options():
    from inference.load_options import model_options

    c = _batched(ouro_bundle="moe-stream", moe_stream=True,
                 moe_stream_slots=16, moe_stream_io_threads=8, moe_stream_direct=True,
                 ouro_env={"LLAMA_MOE_STREAM_PREFETCH": "2"})  # fmt: skip
    assert (
        c.model.moe_stream_slots == 16
        and c.model.ouro_env["LLAMA_MOE_STREAM_PREFETCH"] == "2"
    )
    mo = model_options(c.model)
    assert (mo["moe_stream"], mo["moe_stream_slots"], mo["moe_stream_io_threads"], mo["moe_stream_direct"]) == (
        True, 16, 8, True)  # fmt: skip
    assert "moe_stream" not in model_options(_batched().model)
