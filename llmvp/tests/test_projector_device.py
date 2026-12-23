"""model.vision_projector_device reaches mtmd (2026-12-12).

LLMVP used to hand the name to mtmd as the environment variable
MTMD_BACKEND_DEVICE, which libmtmd stopped reading in August 2026, so every
projector landed on the first GPU whatever the config said. The name now goes
to the shim's mtmd "device" option (cap mtmd_device), and a model whose
configured device the bundle cannot honour is refused at load. Model-free: the
bundle, the GPU table and the Mtmd class are doubles; the real shim's handling
of the option is in test_ouro_llama.py's bundle contract.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import schema_config
from core import resident_models
from inference import llama_compat
from inference.backends import llama_cpp_backend as lcb
from inference.backends.llama_cpp_backend import LlamaCppBackend
from inference.vision_batched import (
    MtmdEncoder,
    VisionInstallError,
    projector_device_option,
)

BOX = [{"index": 0, "name": "CUDA0"}, {"index": 1, "name": "CUDA1"}]


class _Bundle:
    def __init__(self, *caps: str, gpus=BOX) -> None:
        self.caps = set(caps)
        self.gpus = list(gpus)
        self.path = Path("/backends/fork-b11372")

    def has(self, cap: str) -> bool:
        return cap in self.caps

    def gpu_devices(self) -> list:
        return list(self.gpus)


NEW = ("mtmd", "mtmd_device")  # a shim with the device option (0.2.0)
OLD = ("mtmd",)  # a shim that predates it


def _host(monkeypatch, caps, gpus=BOX) -> None:
    """The loaded bundle (its caps and the GPUs it enumerates), for every
    caller: the load check, the encoder and the memory governor ask it."""
    bundle = _Bundle(*caps, gpus=gpus)
    monkeypatch.setattr(
        llama_compat, "ouro_module", lambda: SimpleNamespace(loaded=lambda: bundle)
    )


class _Mtmd:
    """ouro's Mtmd as LLMVP calls it: check_options raises ValueError on a
    device name this host lacks, as the shim does (case-insensitively)."""

    checked: list = []
    built: list = []

    @staticmethod
    def check_options(options):
        _Mtmd.checked.append(dict(options or {}))
        dev = (options or {}).get("device")
        if dev and dev.lower() not in {g["name"].lower() for g in BOX}:
            raise ValueError(f"option 'device': bad value (type s {dev})")

    def __init__(self, path, model, options) -> None:
        _Mtmd.built.append(dict(options))
        self.marker = "<__media__>"


@pytest.fixture
def mtmd(monkeypatch):
    _Mtmd.checked, _Mtmd.built = [], []
    monkeypatch.setattr(llama_compat, "mtmd_class", lambda: _Mtmd)
    return _Mtmd


# ── projector_device_option ──────────────────────────────────────────────


def test_no_device_or_a_cpu_projector_asks_nothing_of_the_bundle(monkeypatch):
    def _no_bundle():
        raise AssertionError("the bundle was consulted")

    monkeypatch.setattr(llama_compat, "ouro_module", _no_bundle)
    assert projector_device_option(None, True) == {}
    assert projector_device_option("", True) == {}
    assert projector_device_option("CUDA1", False) == {}


def test_a_bundle_with_the_option_gets_the_name(monkeypatch):
    _host(monkeypatch, NEW)
    assert projector_device_option("CUDA1", True) == {"device": "CUDA1"}
    assert projector_device_option("CUDA0", True) == {"device": "CUDA0"}


def test_an_old_bundle_asked_for_the_first_gpu_needs_no_option(monkeypatch):
    _host(monkeypatch, OLD)
    assert projector_device_option("CUDA0", True) == {}
    assert projector_device_option("cuda0", True) == {}


def test_an_old_bundle_asked_for_another_gpu_is_refused(monkeypatch):
    _host(monkeypatch, OLD)
    with pytest.raises(VisionInstallError) as err:
        projector_device_option("CUDA1", True)
    msg = str(err.value)
    assert "'CUDA1'" in msg and "fork-b11372" in msg
    assert "would land on CUDA0" in msg and "rebuild the bundle" in msg


def test_an_old_bundle_with_no_gpu_enumerated_is_refused(monkeypatch):
    _host(monkeypatch, OLD, gpus=[])
    with pytest.raises(VisionInstallError, match="the first GPU; rebuild the bundle"):
        projector_device_option("CUDA0", True)


def test_the_encoder_hands_the_device_to_mtmd_not_the_environment(monkeypatch, mtmd):
    """The bug: the name went to MTMD_BACKEND_DEVICE, which libmtmd no longer
    reads, and the options mtmd saw had no device."""
    _host(monkeypatch, NEW)
    monkeypatch.delenv("MTMD_BACKEND_DEVICE", raising=False)
    MtmdEncoder("mmproj.gguf", projector_device="CUDA1").ensure(object())
    assert mtmd.built[0]["device"] == "CUDA1" and mtmd.built[0]["use_gpu"] is True
    assert "MTMD_BACKEND_DEVICE" not in os.environ
    MtmdEncoder("mmproj.gguf", projector_device="CUDA1", use_gpu=False).ensure(object())
    assert "device" not in mtmd.built[1] and mtmd.built[1]["use_gpu"] is False


def test_the_encoder_on_an_old_bundle_refuses_rather_than_lands_elsewhere(
    monkeypatch, mtmd
):
    _host(monkeypatch, OLD)
    with pytest.raises(VisionInstallError, match="rebuild the bundle"):
        MtmdEncoder("mmproj.gguf", projector_device="CUDA1").ensure(object())
    assert mtmd.built == []


# ── the check at load ────────────────────────────────────────────────────


def _backend(device, *, mmproj="/m/mmproj.gguf", on_gpu=True) -> LlamaCppBackend:
    be = LlamaCppBackend.__new__(LlamaCppBackend)  # no __init__: no model load
    be.config = schema_config(
        model=SimpleNamespace(
            name="muse-glimmer-30b-cuda",
            mmproj_path=mmproj,
            vision_projector_gpu=on_gpu,
            vision_projector_device=device,
        )
    )
    return be


def test_load_refuses_a_non_default_device_on_an_old_bundle(monkeypatch, mtmd):
    _host(monkeypatch, OLD)
    with pytest.raises(RuntimeError) as err:
        _backend("CUDA1")._check_projector_device()
    msg = str(err.value)
    assert msg.startswith("muse-glimmer-30b-cuda: vision_projector_device 'CUDA1'")
    assert "rebuild the bundle" in msg


def test_load_accepts_the_first_gpu_on_an_old_bundle(monkeypatch, mtmd):
    _host(monkeypatch, OLD)
    _backend("CUDA0")._check_projector_device()
    assert mtmd.checked == [{}]


def test_load_passes_the_device_through_on_a_new_bundle(monkeypatch, mtmd):
    _host(monkeypatch, NEW)
    _backend("CUDA1")._check_projector_device()
    assert mtmd.checked == [{"device": "CUDA1"}]


def test_load_refuses_a_name_that_is_not_a_gpu_here(monkeypatch, mtmd):
    _host(monkeypatch, NEW)
    with pytest.raises(RuntimeError) as err:
        _backend("CUDA7")._check_projector_device()
    msg = str(err.value)
    assert "'CUDA7' is not a GPU on this host (CUDA0, CUDA1)" in msg
    assert "bad value" in msg  # the shim's own word rides along


def test_load_checks_nothing_without_a_named_gpu_projector(monkeypatch, mtmd):
    def _no_bundle():
        raise AssertionError("the bundle was consulted")

    monkeypatch.setattr(llama_compat, "ouro_module", _no_bundle)
    _backend(None)._check_projector_device()
    _backend("CUDA1", on_gpu=False)._check_projector_device()
    _backend("CUDA1", mmproj=None)._check_projector_device()
    assert mtmd.checked == []


def test_initialize_checks_the_projector_device_once_the_model_is_loaded(
    monkeypatch,
):
    class Refused(Exception):
        pass

    def _refuse():
        raise Refused

    be = _backend("CUDA1")
    be._primary_instance = None
    order = []
    be._kv_preflight = lambda: None
    be._create_primary_instance = lambda: order.append("load") or object()
    be._check_projector_device = lambda: order.append("check") or _refuse()
    monkeypatch.setattr(lcb, "_install_ggml_log_forwarding", lambda: None)
    with pytest.raises(Refused):
        asyncio.run(be.initialize())
    assert order == ["load", "check"]


# ── one binding for device enumeration ───────────────────────────────────


def test_the_governor_asks_the_bundle_for_its_gpus(monkeypatch):
    """The memory governor, the load check and the encoder enumerate GPUs
    through one binding, the loaded bundle's (ouro_llama Bundle.gpu_devices),
    not a second ctypes table of their own."""
    _host(monkeypatch, NEW, gpus=BOX)
    assert resident_models.gpu_devices() == BOX


def test_a_bundle_that_cannot_enumerate_reads_as_no_gpu_table(monkeypatch):
    def _broken():
        raise OSError("no bundle here")

    monkeypatch.setattr(llama_compat, "ouro_module", _broken)
    assert resident_models.gpu_devices() == []
