"""The llama.cpp binding seam (model.llama_backend: auto | ouro; dev/llama_bindings/PLAN.md, M3, 2026-12-01).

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
    return make_config(
        model_extra={
            "resident_seq_cache": True,
            "swa_full": True,
            "kv_unified": True,
            **model_extra,
        },
    )


def test_ngram_speculation_is_refused_by_name():
    # pool-only, and gone with pool mode (2026-12-11); ouro never had it
    with pytest.raises(ValueError, match="model.speculative went with pool mode"):
        _batched(llama_backend="ouro", speculative=True)


def test_unknown_binding_is_an_error():
    with pytest.raises(ValueError, match="'auto' or 'ouro'"):
        _batched(llama_backend="ik")


#: The one-line refusals (core/config.py REMOVED_VALUES / REMOVED_FORK_KEYS).
FORK_REFUSED = "llama_backend 'fork' was removed (2026-12-11); use auto or ouro"
HANDLER_REFUSED = "vision_path 'handler' was removed (2026-12-11); use auto or private"


def test_the_fork_is_refused_by_name():
    """The llama-cpp-python fork was removed on 2026-12-11 (owner: "fork drop
    as recommended"): a config naming it fails at load with one dated line."""
    with pytest.raises(ValueError) as err:
        _batched(llama_backend="fork")
    assert FORK_REFUSED in str(err.value)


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
    with installed_config(_batched(llama_backend="ouro", ouro_bundle="x")):
        assert llama_compat.backend_kind() == "ouro"
        assert llama_compat._bundle == "x"
    with installed_config(_batched(ouro_bundle="y")):
        assert llama_compat.backend_kind() == "ouro"
        assert llama_compat._bundle == "x"


@pytest.mark.real_binding_seam  # the latch itself, not the suite's test binding
def test_the_binding_is_ouro_by_default_and_the_boot_log_says_so():
    """Operator, 2026-12-09: "get everyone using ouro_llama as the default"; the
    only binding since 2026-12-11. auto resolves to ouro, and the note for the
    boot log says whether the config stated it."""
    c = _batched()
    assert c.model.llama_backend == "ouro" and c._binding_note == "by default"
    with installed_config(c):
        assert llama_compat.backend_kind() == "ouro"
        assert llama_compat.binding_note() == "by default"
    assert _batched(llama_backend="ouro")._binding_note == "stated in the config"
    assert _batched(llama_backend="auto").model.llama_backend == "ouro"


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


def test_compat_options_follow_the_forks_defaults():
    import multiprocessing

    from ouro_llama.compat import _fork_kwargs_to_options

    mo, co = _fork_kwargs_to_options(
        {
            "n_ctx": 32768,
            "n_gpu_layers": -1,
            "split_mode": 3,
            "tensor_split": [1.0, 1.0],
            "flash_attn_type": -1,
            "swa_full": True,
            "kv_unified": True,
            "n_seq_max": 20,
            "n_threads": 8,
            "n_batch": 2048,
        }
    )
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
    # the fork's own YaRN defaults and per-seq outputs, not llama.cpp's
    assert (
        co["yarn_ext_factor"],
        co["yarn_attn_factor"],
        co["yarn_beta_fast"],
        co["yarn_beta_slow"],
    ) == (-1.0, 1.0, 32.0, 1.0)
    assert co["n_outputs_max_per_seq"] == 1
    # n_batch never exceeds n_ctx; op_offload left to llama.cpp when not given
    assert (
        _fork_kwargs_to_options({"n_ctx": 1024, "n_batch": 4096})[1]["n_batch"] == 1024
    )
    assert "op_offload" not in co


def test_compat_rejects_unknown_and_dropped_arguments():
    from ouro_llama.compat import OuroLlama

    with pytest.raises(TypeError, match="unsupported keyword"):
        OuroLlama("/nonexistent.gguf", n_ctxx=4096)


def _bundle_ok() -> bool:
    try:
        from ouro_llama._lib import resolve_bundle

        resolve_bundle(BUNDLE)
        return SMALL_GGUF.is_file()
    except Exception:
        return False


VOCAB = textwrap.dedent("""
    from ouro_llama.compat import OuroLlama
    t = OuroLlama(PATH, bundle=BUNDLE, n_ctx=4096, n_gpu_layers=-1, vocab_only=True, verbose=False)
    ids = t.tokenize(b"Hello, world", add_bos=True, special=False)
    assert ids and t.detokenize(ids[1:] if t._model.flag("add_bos") else ids) == b"Hello, world", ids
    assert t._model.n_vocab() == t.n_vocab() > 1000 and isinstance(t.metadata, dict) and t.metadata
    assert t._ctx is None  # vocab-only: no context
    print("VOCAB OK")
    """)


@pytest.mark.skipif(
    not _bundle_ok(), reason="needs a built ouro bundle and the small Qwen3.5 GGUF"
)
def test_compat_vocab_only_tokenizer_in_a_fresh_process():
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
        def n_ubatch(self):
            return 512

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
    from core.config import CACHE_STRATEGIES

    s = CACHE_STRATEGIES["windowed_batched"]
    assert s["model"]["hybrid_batched"] is True and "swa_full" not in s["model"]
    assert s["resources"]["decode_mode"] == "batched"


def test_the_restricted_rewind_refuses_a_cut_into_a_window_that_moved():
    # llama.cpp reuses a windowed cell once it leaves its seq's window, in cache
    # order (holes possible), and accepts a cut there silently; the engine cuts
    # only where nothing the next position attends to ever left the window
    from types import SimpleNamespace

    from inference.batched_engine import BatchedEngine

    class Ctx:
        def __init__(self, pos_max):
            self.pos_max_v, self.cuts = pos_max, []

        def memory_seq_rm(self, seq, p0, p1):
            self.cuts.append((seq, p0, p1))
            self.pos_max_v = min(self.pos_max_v, p0 - 1)
            return True

        def memory_seq_pos_max(self, seq):
            return self.pos_max_v

    def engine(ctx, window):
        e = SimpleNamespace(
            _llama=SimpleNamespace(_ctx=ctx),
            _hybrid=True,
            _swa_window=window,
            _seats=[],
        )
        e._seat_rm = BatchedEngine._seat_rm.__get__(e)
        return e

    long = Ctx(pos_max=4000)  # outgrew its 1,024 window: cells below 2977 may be gone
    assert BatchedEngine._rewind_seq(engine(long, 1024), 0, 3500) is False
    assert BatchedEngine._rewind_seq(engine(long, 1024), 0, 4000) is False  # even one
    assert long.cuts == []
    # the pressure rollback after a failed placement: nothing past the end to cut
    assert BatchedEngine._rewind_seq(engine(long, 1024), 0, 4001) is True
    short = Ctx(pos_max=900)  # never outgrew the window: every cell still held
    assert BatchedEngine._rewind_seq(engine(short, 1024), 0, 400) is True
    edge = Ctx(pos_max=1023)  # 1,024 tokens: position 0 has left the window
    assert BatchedEngine._rewind_seq(engine(edge, 1024), 0, 400) is False
    hybrid = Ctx(pos_max=4000)  # no window: llama.cpp's own answer decides
    assert BatchedEngine._rewind_seq(engine(hybrid, 0), 0, 3500) is True


def test_the_restricted_rewind_cuts_inside_the_window_the_cache_still_holds():
    # llama.cpp purges every position of a seq below a cell it gives away, so all
    # of [seq_pos_min, seq_pos_max] is present; the position written next attends
    # to one window, so a cut to pos is exact when seq_pos_min <= pos - window + 1
    # (dev/llama_bindings/window_draft_cut_probe.py, 2026-12-09)
    from types import SimpleNamespace

    from inference.batched_engine import BatchedEngine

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
            _hybrid=True,
            _swa_window=window,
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
    from ouro_llama.compat import _fork_kwargs_to_options

    c = _batched(llama_backend="ouro", ouro_bundle="moe-stream", moe_stream=True,
                 moe_stream_slots=16, moe_stream_io_threads=8, moe_stream_direct=True,
                 ouro_env={"LLAMA_MOE_STREAM_PREFETCH": "2"})  # fmt: skip
    assert (
        c.model.moe_stream_slots == 16
        and c.model.ouro_env["LLAMA_MOE_STREAM_PREFETCH"] == "2"
    )
    mo, _co = _fork_kwargs_to_options(
        {"n_ctx": 8192, "moe_stream": True, "moe_stream_slots": 16,
         "moe_stream_io_threads": 8, "moe_stream_direct": True}  # fmt: skip
    )
    assert (mo["moe_stream"], mo["moe_stream_slots"], mo["moe_stream_io_threads"], mo["moe_stream_direct"]) == (
        True, 16, 8, True)  # fmt: skip
    assert "moe_stream" not in _fork_kwargs_to_options({"n_ctx": 8192})[0]
