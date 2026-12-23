"""ouro_llama, LLMVP's own llama.cpp bindings (dev/llama_bindings/PLAN.md, 2026-12-01).

The bundle-loading checks run in a subprocess: one bundle per process (and the suite's own process runs the test
binding, tests/conftest.py). They need a built bundle (default fork-b11372, or $OURO_LLAMA_TEST_BUNDLE) and
skip without one; they load no model, so no GPU memory is used beyond the backend's own init.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ouro_llama._lib import OuroError, resolve_bundle

LLMVP = Path(__file__).resolve().parents[1]
BUNDLE = os.environ.get("OURO_LLAMA_TEST_BUNDLE", "fork-b11372")


def _bundle_path() -> Path | None:
    try:
        return resolve_bundle(BUNDLE)
    except OuroError:
        return None


def test_resolve_bundle_requires_a_name_or_a_machine_default(tmp_path, monkeypatch):
    # a backends root of its own: this machine's may hold a `default` pointer (2026-12-09)
    monkeypatch.setenv("OURO_LLAMA_BACKENDS", str(tmp_path))
    monkeypatch.delenv("OURO_LLAMA_BUNDLE", raising=False)
    with pytest.raises(OuroError, match="no ouro_llama bundle named"):
        resolve_bundle(None)


def test_resolve_bundle_rejects_a_directory_that_is_not_a_bundle(tmp_path):
    with pytest.raises(OuroError, match="is not a bundle"):
        resolve_bundle(tmp_path)


def test_resolve_bundle_looks_names_up_under_the_backends_root(tmp_path, monkeypatch):
    b = tmp_path / "mine"
    (b / "lib").mkdir(parents=True)
    (b / "manifest.json").write_text("{}")
    monkeypatch.setenv("OURO_LLAMA_BACKENDS", str(tmp_path))
    assert resolve_bundle("mine") == b.resolve()


def test_the_bundle_lists_the_gpus_main_gpu_indexes():
    """libggml's device table holds the CPU too; main_gpu counts GPUs only, in
    table order. No library: a fake handle answering the six
    GGML_DEVICE_SIGNATURES calls. Each GPU carries its product name (a tier
    record names its machine by it, 2026-12-15); a device ggml gives none for
    reads "", and the table keeps it."""
    from types import SimpleNamespace

    from ouro_llama._lib import GGML_DEV_TYPE_GPU, Bundle

    table = [
        ("CPU", 0, 0, 0, b"AMD Ryzen"),
        ("CUDA0", GGML_DEV_TYPE_GPU, 5, 24, b"NVIDIA GeForce RTX 3090"),
        ("CUDA1", 1, 7, 12, None),
    ]

    def memory(dev, free, total):
        free._obj.value, total._obj.value = table[dev][2], table[dev][3]

    fake = SimpleNamespace(
        ggml_backend_dev_count=lambda: len(table),
        ggml_backend_dev_get=lambda i: i,
        ggml_backend_dev_name=lambda dev: table[dev][0].encode(),
        ggml_backend_dev_description=lambda dev: table[dev][4],
        ggml_backend_dev_type=lambda dev: table[dev][1],
        ggml_backend_dev_memory=memory,
    )
    b = Bundle.__new__(Bundle)
    b.path, b._ggml, b._ggml_declared = Path("/b"), fake, False
    assert b.gpu_devices() == [
        {
            "index": 0,
            "name": "CUDA0",
            "description": "NVIDIA GeForce RTX 3090",
            "free_bytes": 5,
            "total_bytes": 24,
        },
        {
            "index": 1,
            "name": "CUDA1",
            "description": "",
            "free_bytes": 7,
            "total_bytes": 12,
        },
    ]
    b._ggml = None
    with pytest.raises(OuroError, match="no libllama"):
        b.gpu_devices()


CONTRACT = textwrap.dedent("""
    import numpy as np
    import ouro_llama as ol
    from ouro_llama import _lib
    b = ol.load(BUNDLE)
    assert b.lib.ouro_abi_version() == _lib.ABI_VERSION
    assert b.has("memory_api"), b.caps()
    mk, ck = b.option_keys(0), b.option_keys(1)
    assert mk["n_gpu_layers"] and mk["tensor_split"] and ck["n_ctx"] and ck["flash_attn"], (mk, ck)
    assert ("moe_stream_slots" in mk) and (mk["moe_stream_slots"] == b.has("moe_stream"))

    def raises(exc, fn):
        try:
            fn()
        except exc:
            return
        raise AssertionError(f"{fn} did not raise {exc.__name__}")

    from ouro_llama.core import _Params, MODEL, CONTEXT
    raises(ol.UnknownOption, lambda: _Params(CONTEXT, {"n_ctxx": 4096}))      # a misspelling is an error
    raises(ValueError, lambda: _Params(CONTEXT, {"flash_attn": "sometimes"}))  # an unknown enum name
    shim = tuple(int(x) for x in b.build_info["shim"].split("."))
    assert shim >= (0, 3, 0), f"shim {b.build_info['shim']}: rebuild the bundle (llmvp.py --build-bundle)"
    for name in ("auto", "on", "off"):  # flash_attn by ouro's three names only (shim 0.3.0)
        _Params(CONTEXT, {"flash_attn": name}).close()
    for other in ("enabled", "disabled", True, 1):  # llama.cpp's printed names, a bool, an int
        raises(ValueError, lambda: _Params(CONTEXT, {"flash_attn": other}))
    raises(ValueError, lambda: _Params(CONTEXT, {"n_ctx": "4096"}))            # the wrong type
    raises(ValueError, lambda: _Params(CONTEXT, {"type_k": "q9_9"}))
    _Params(CONTEXT, {"n_ctx": 4096, "flash_attn": "on", "type_k": "q8_0", "swa_full": True}).close()
    _Params(MODEL, {"n_gpu_layers": -1, "split_mode": "layer", "tensor_split": [1.0, 1.0], "use_mmap": False}).close()
    if not b.has("moe_stream"):
        raises(ol.UnsupportedOption, lambda: _Params(MODEL, {"moe_stream_slots": 16}))
    if b.has("mtmd"):  # the projector's device (shim 0.2.0): resolved by name, never a silent default
        from ouro_llama.mtmd import MTMD
        tk = b.option_keys(MTMD)
        assert "device" in tk and tk["device"] == b.has("mtmd_device"), tk
        if b.has("mtmd_device"):
            raises(ValueError, lambda: _Params(MTMD, {"device": "NOPE9"}))  # a device this host lacks
            raises(ValueError, lambda: _Params(MTMD, {"device": "CPU"}))    # host RAM is use_gpu false
            raises(ValueError, lambda: _Params(MTMD, {"device": 1}))        # the wrong type
            raises(ValueError, lambda: ol.Mtmd.check_options({"use_gpu": True, "device": "nope9"}))
            _Params(MTMD, {"device": ""}).close()                            # mtmd's default, the first GPU
            ol.Mtmd.check_options({"use_gpu": True, "device": ""})

    bt = ol.Batch(4, 0, 2)
    assert bt.n_tokens() == 0 and bt.capacity() == 4 and bt.space_left() == 4
    assert bt.add_token(11, 0, [0], False) == 0
    assert bt.add_sequence([12, 13], [1, 2], [0, 1], [False, True]) == 1
    assert bt.n_tokens() == 3 and bt.pos(2) == 2 and bt.token(1) == 12
    raises(IndexError, lambda: bt.add_sequence([1, 2], [3, 4], [0], [False, False]))
    raises(ValueError, lambda: bt.add_token(1, 3, [2], False))          # seq id past n_seq_max
    raises(ValueError, lambda: bt.add_token(1, 3, [], False))
    raises(ValueError, lambda: bt.add_sequence([1], [3, 4], [0], [False]))
    bt.reset()
    assert bt.n_tokens() == 0
    bt.close()

    eb = ol.Batch(2, 8, 1)
    assert eb.add_embeddings(np.ones((2, 8), np.float32), [0, 1], [0], [False, True]) == 0
    raises(ValueError, lambda: eb.add_embeddings(np.ones(7, np.float32), [2], [0]))
    eb.close()
    # sampling, CPU only: a chain over a candidate buffer, a callback sampler, and the XTC pointer reset
    from ouro_llama.sampling import TokenDataArrayBuffer
    lib = b.lib
    logits = np.arange(16, dtype=np.float32)  # token 15 scores highest
    buf = TokenDataArrayBuffer(n_vocab=16)

    def pick(chain):
        buf.copy_logits(logits)
        lib.ouro_sampler_apply(chain.sampler, ctypes.byref(buf.candidates))
        return int(buf.candidates.data[buf.candidates.selected].id)

    import ctypes
    ch = ol.Sampler()
    ch.add_logit_bias(16, [ol.LogitBias(15, float("-inf"))])
    ch.add_greedy()
    assert pick(ch) == 14
    ch.close()
    seen = []

    def ban13(cur):
        seen.append(int(cur.size))
        for i in range(int(cur.size)):
            if cur.data[i].id == 13:
                cur.data[i].logit = -1e30

    cs = ol.CustomSampler(apply_func=ban13, name="ban13")
    ch = ol.Sampler()
    ch.add_logit_bias(16, [ol.LogitBias(15, float("-inf")), ol.LogitBias(14, float("-inf"))])
    ch.add_custom(cs)
    ch.add_greedy()
    assert pick(ch) == 12 and seen == [16]
    ch.close()
    # XTC with p = 1 and threshold 0 moves the data pointer past all but min_keep tokens; the next copy resets it
    base = ctypes.addressof(buf.candidates.data.contents)
    ch = ol.Sampler()
    ch.add_xtc(1.0, 0.0, 1, 5)
    ch.add_greedy()
    t = pick(ch)
    assert ctypes.addressof(buf.candidates.data.contents) != base and 0 <= t < 16
    buf.copy_logits(logits)
    assert ctypes.addressof(buf.candidates.data.contents) == base and buf.candidates.size == 16
    ch.close()
    assert b.has("sampler_api") and b.has("ctx_other")
    print("CONTRACT OK")
    """)


@pytest.mark.skipif(
    _bundle_path() is None,
    reason=f"no ouro_llama bundle {BUNDLE!r} built on this machine",
)
def test_bundle_contract_in_a_fresh_process():
    # no GPU needed: the backend registers no devices (set outright, as the
    # other subprocess checks do: a caller's own card list must not reach it)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(
        [sys.executable, "-c", f"BUNDLE = {str(_bundle_path())!r}\n" + CONTRACT],
        cwd=str(LLMVP),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and "CONTRACT OK" in r.stdout, (
        r.stdout[-2000:] + r.stderr[-4000:]
    )


# ── the header and its Python restatement agree (no bundle needed) ─────────

HEADER = LLMVP / "ouro_llama" / "shim" / "ouro_llama.h"


def _header_defines() -> dict:
    import re

    out = {}
    for name, value in re.findall(
        r"^#define OURO_(\w+)\s+(.+?)\s*(?://.*)?$", HEADER.read_text(), re.M
    ):
        shift = re.fullmatch(r"\(1ull << (\d+)\)", value)
        if shift:
            out[name] = 1 << int(shift.group(1))
        elif re.fullmatch(r"-?\d+", value):
            out[name] = int(value)
    return out


def test_the_python_constants_match_the_header():
    """ctypes restates the header by hand; only the ABI number is checked at
    load, so a renumbered capability bit, error code or chunk type would
    otherwise be read silently wrong."""
    import ouro_llama
    from ouro_llama import _lib, core, mtmd

    h = _header_defines()
    assert h["ABI_VERSION"] == _lib.ABI_VERSION
    for key, bit in _lib.CAPS.items():
        assert h[f"CAP_{key.upper()}"] == bit, key
    assert {k for k in h if k.startswith("CAP_")} == {
        f"CAP_{k.upper()}" for k in _lib.CAPS
    }
    for name in ("OK", "ERR_UNKNOWN_KEY", "ERR_UNSUPPORTED", "ERR_BAD_VALUE",
                 "ERR_FULL", "ERR_ARG"):  # fmt: skip
        assert h[name] == getattr(_lib, name), name
    assert (h["PARAMS_MODEL"], h["PARAMS_CONTEXT"]) == (core.MODEL, core.CONTEXT)
    assert h["PARAMS_MTMD"] == mtmd.MTMD
    assert (h["CHUNK_TEXT"], h["CHUNK_IMAGE"], h["CHUNK_AUDIO"]) == (
        mtmd.CHUNK_TEXT,
        mtmd.CHUNK_IMAGE,
        mtmd.CHUNK_AUDIO,
    )
    assert h["STATE_SEQ_PARTIAL"] == ouro_llama.STATE_SEQ_PARTIAL
    assert h["STATE_SEQ_ON_DEVICE"] == ouro_llama.STATE_SEQ_ON_DEVICE


def test_every_header_function_is_bound():
    """The header exports what Python binds and nothing else: a function no
    Python calls leaves the shim."""
    import re

    from ouro_llama._lib import CAP_SIGNATURES, SIGNATURES

    declared = set(
        re.findall(r"^OURO_API\b[^;(]*?\b(ouro_\w+)\s*\(", HEADER.read_text(), re.M)
    )
    assert declared, "no OURO_API declarations read from the header"
    bound = set(SIGNATURES) | {n for sigs in CAP_SIGNATURES.values() for n in sigs}
    assert declared == bound, (sorted(bound - declared), sorted(declared - bound))


def test_a_function_exported_with_a_capability_is_bound_only_with_it():
    """A function only some trees can provide sits behind the preprocessor in
    the header and behind its capability in Python: a bundle built without it
    has no such symbol, and declaring it at load would refuse that bundle."""
    from types import SimpleNamespace

    from ouro_llama._lib import CAP_SIGNATURES, CAPS, SIGNATURES
    from ouro_llama.core import Context

    header = HEADER.read_text()
    assert CAP_SIGNATURES
    for cap, signatures in CAP_SIGNATURES.items():
        assert cap in CAPS and signatures, cap
        for name in signatures:
            assert name not in SIGNATURES, name
            before = header[: header.index(f" {name}(")]
            assert before.rfind("#if ") > before.rfind("#endif"), name
            assert f"OURO_CAP_{cap.upper()}" in before[before.rfind("#if ") :], name

    asked = []
    lib = SimpleNamespace(
        ouro_memory_seq_cp_tail_ok=lambda h, a, b, p0: asked.append((a, b, p0)) or 1
    )
    ctx = Context.__new__(Context)
    ctx.h, ctx.lib = object(), lib
    ctx.b = SimpleNamespace(has=lambda cap: False)
    assert ctx.memory_seq_cp_tail_ok(0, 2, 1897) is False and asked == []
    ctx.b = SimpleNamespace(has=lambda cap: cap == "seq_cp_tail")
    assert ctx.memory_seq_cp_tail_ok(0, 2, 1897) is True and asked == [(0, 2, 1897)]


class _SplitLib:
    """The shim's functions a model load calls, on a bundle with or without the split."""

    def __init__(self, handle=None, load_error=b"", report=b"{}", lost=False):
        self.handle, self.load_error = handle, load_error
        self.report, self.lost = report, lost
        self.set = []
        self.started = []

    def __getattr__(self, name):
        if name.startswith("ouro_params_set_"):
            return lambda h, key, v: self.set.append((key.decode(), v)) or 0
        return {
            "ouro_params_new": lambda kind: 1,
            "ouro_params_free": lambda h: None,
            "ouro_model_free": lambda h: None,
            "ouro_model_load": lambda path, p: self.handle,
            "ouro_model_int": self._n_vocab,
            "ouro_split_load_error": lambda: self.load_error,
            "ouro_split_lost": lambda h: self.lost,
            "ouro_split_report": lambda h: self.report,
            "ouro_split_follow_start": lambda h, seq: self.started.append((h, seq)),
        }[name]

    @staticmethod
    def _n_vocab(h, key, ok):
        ok._obj.value = True
        return 8


def _on_lib(monkeypatch, lib, caps=("moe_split",)):
    from types import SimpleNamespace

    from ouro_llama import core

    bundle = SimpleNamespace(
        lib=lib, has=lambda cap: cap in caps, last_error=lambda: "failed to load model"
    )
    monkeypatch.setattr(core, "loaded", lambda: bundle)
    return core


def test_a_split_that_refused_the_load_says_why(monkeypatch):
    """The shim's own error only says the load failed; the split's names the check. A bundle without the split has no
    such function, and a load the split did not refuse keeps the shim's error."""
    from ouro_llama import OuroError, SplitLoadRefused

    why = "split member 192.0.2.20:9900 refused: MEMBER_ABSENT: the member did not dial"
    core = _on_lib(monkeypatch, _SplitLib(load_error=why.encode()))
    with pytest.raises(SplitLoadRefused) as err:
        core.Model("/m.gguf")
    assert str(err.value) == why
    for lib, caps in (
        (_SplitLib(load_error=b""), ("moe_split",)),
        (_SplitLib(load_error=why.encode()), ()),
    ):
        core = _on_lib(monkeypatch, lib, caps)
        with pytest.raises(OuroError, match="^failed to load model$") as err:
            core.Model("/m.gguf")
        assert not isinstance(err.value, SplitLoadRefused)


def test_a_model_reports_its_split(monkeypatch):
    lib = _SplitLib(handle=7, report=b'{"state": "lost"}', lost=True)
    model = _on_lib(monkeypatch, lib).Model(
        "/m.gguf",
        {"moe_stream_split": "activations", "moe_stream_split_deadline_ms": 500},
    )
    assert model.split_lost() is True
    assert model.split_report() == {"state": "lost"}
    assert lib.set == [
        ("moe_stream_split", b"activations"),
        ("moe_stream_split_deadline_ms", 500),
    ]


def test_a_sequence_starts_the_members_set_again(monkeypatch):
    lib = _SplitLib(handle=7)
    model = _on_lib(monkeypatch, lib, ("moe_split", "moe_split_follow")).Model(
        "/m.gguf", {"moe_stream_split_follow": 1}
    )
    assert model.split_follow_start(3) is None
    assert lib.started == [(7, 3)]
    # through ouro_params_set_int, as the contract states the option
    assert lib.set == [("moe_stream_split_follow", 1)]
    assert type(lib.set[0][1]) is int


def test_a_lost_member_is_a_decode_error_of_its_own_code():
    from types import SimpleNamespace

    from ouro_llama.core import DECODE_MEMBER_LOST, Context, DecodeError

    ctx = Context.__new__(Context)
    ctx.h, ctx.lib = object(), SimpleNamespace(ouro_decode=lambda c, b: -4)
    with pytest.raises(DecodeError, match="split member") as err:
        ctx.decode(SimpleNamespace(h=object()))
    assert err.value.rc == DECODE_MEMBER_LOST == -4
    ctx.h = None


def test_a_second_bundle_in_one_process_is_refused(tmp_path, monkeypatch):
    """Two libggml copies in one process would collide: once a bundle is
    loaded, naming another is an error, naming the same one (or none) is the
    loaded one. In process, with the loaded bundle stood in (nothing is
    dlopened)."""
    from types import SimpleNamespace

    from ouro_llama import _lib

    for name in ("b1", "b2"):
        (tmp_path / name / "lib").mkdir(parents=True)
        (tmp_path / name / "manifest.json").write_text("{}")
    monkeypatch.setenv("OURO_LLAMA_BACKENDS", str(tmp_path))
    first = SimpleNamespace(path=(tmp_path / "b1").resolve())
    monkeypatch.setattr(_lib, "_loaded", first)
    assert _lib.load("b1") is first and _lib.load() is first
    with pytest.raises(OuroError, match="one bundle per process"):
        _lib.load("b2")
