"""The context probe measures a model that serves vision WITH ITS ADAPTER ATTACHED.

The operator, 2026-12-20: "setting n_ctx measured with the vision adaptor
attached would be sufficient"; 2026-12-21: an adapter is priced once at the
largest image it parses, and its image's tokens live in the model's KV. On the
batched path (the only vision path since 2026-12-21) an image's cells come out
of n_ctx and the adapter adds a fixed amount: its projector copies and their
encoders' buffers at the largest image. A probe that only sent text never built
them, and its ceiling described a load without them. Every rung of such a model
now sends one vision request first (a built-in image larger than any
projector's cap), passes only if that answers, and the arithmetic that opens
and gates the ladder counts the adapter's bytes.

Ported 2026-12-21 from the held branch of 2026-12-20, whose rung built private
vision contexts at each rung's window (abandoned with the private path).

No GPU and no server: the rung's server process and its GraphQL answers are
stand-ins, the rest is the probe's own code.
"""

from __future__ import annotations

import base64
import json
import os
import re
import struct
import sys
import zlib
from types import SimpleNamespace

import pytest
import yaml

import core.context_probe as cp
import core.wired_mem_recorder as recorder

# ── the image and the request ─────────────────────────────────────────


def _chunks(png: bytes) -> list:
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG signature"
    out, at = [], 8
    while at < len(png):
        (length,) = struct.unpack(">I", png[at : at + 4])
        tag, data = png[at + 4 : at + 8], png[at + 8 : at + 8 + length]
        (crc,) = struct.unpack(">I", png[at + 8 + length : at + 12 + length])
        assert crc == zlib.crc32(tag + data) & 0xFFFFFFFF, f"bad CRC on {tag!r}"
        out.append((tag, data))
        at += 12 + length
    return out


@pytest.mark.parametrize("side", [128, cp.PROBE_IMAGE_SIDE])
def test_the_probe_image_is_a_well_formed_rgb_png(side):
    """An image decoder (mtmd's) must read it: signature, CRCs, an 8-bit RGB
    header, and pixel rows that decompress to exactly the header's size, each
    led by its filter byte. Not a blank: a uniform image is a degenerate input
    for a projector."""
    chunks = _chunks(cp.probe_image_png(side))
    assert [tag for tag, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    w, h, depth, colour, *_ = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (w, h, depth, colour) == (side, side, 8, 2)
    rows = zlib.decompress(chunks[1][1])
    stride = 1 + side * 3
    assert len(rows) == side * stride
    assert len(set(rows)) > 2, "a blank image"
    # the held branch's pixel formula, at three pixels: red follows x, green y,
    # blue a 16-pixel checkerboard
    for x, y in ((0, 0), (side - 1, 17), (17, side - 1)):
        at = y * stride + 1 + 3 * x
        assert rows[y * stride] == 0, "filter type 0"
        want = (x * 255 // (side - 1), y * 255 // (side - 1))
        assert tuple(rows[at : at + 2]) == want
        assert rows[at + 2] == (255 if (x // 16 + y // 16) % 2 else 0)


def test_the_probe_image_is_larger_than_any_projectors_cap():
    """The largest image a projector reads decides its encoder's buffer
    (muse: +1,910 MiB at 4,096 tokens, +92 at 1,024), so the rung sends an
    image every projector shrinks to its own maximum: 4096 px a side, the
    size the vision-cost measurement sends, 16.7 megapixels (the largest cap
    read so far, qwen3.8's and ovis', is 2,048 x 2,048)."""
    assert cp.PROBE_IMAGE_SIDE >= 4096
    assert cp.probe_image_png() is cp.probe_image_png(), "built once"


def test_the_vision_request_names_the_model_and_carries_the_image():
    """Named as the server names the config under test, so another model
    could not answer it; the active model's own name is the primary's, served
    on its batched engine (core/inference.run_vision_completion)."""
    query = cp.vision_request("qwen3.8-27b-cuda-translate")
    assert query.startswith("mutation { visionCompletion(request: {")
    assert 'model: "qwen3.8-27b-cuda-translate"' in query
    assert f"maxTokens: {cp.PROBE_VISION_MAX_TOKENS}" in query
    (uri,) = re.findall(r'url: ("[^"]*")', query)
    prefix = "data:image/png;base64,"
    assert json.loads(uri).startswith(prefix)
    assert base64.b64decode(json.loads(uri)[len(prefix) :]) == cp.probe_image_png()


# ── one rung ──────────────────────────────────────────────────────────


class _Server:
    """The rung's server process: up for the whole rung."""

    pid = 4242

    def poll(self):
        return None


def _answers(vision_reply: dict):
    """A stand-in for the probe's GraphQL client (cp.q): health ok, text
    completions answered, the vision request answered with ``vision_reply``.
    Returns the function and the list of the queries it was sent."""
    sent: list = []

    def q(query: str, timeout: int = 10) -> dict:
        sent.append(query)
        if "health { status }" in query:
            return {"data": {"health": {"status": "ok"}}}
        if "decodeFailures" in query:
            return {"data": {"health": {"decodeFailures": 0, "unservable": False}}}
        if "visionCompletion" in query:
            return vision_reply
        return {
            "data": {
                "completion": {"text": "def merge(a, b): ...", "generatedTokens": 40}
            }
        }

    return q, sent


@pytest.fixture
def probe(monkeypatch, tmp_path):
    """A Probe whose rungs boot nothing: LLMVP is a tmp dir (the probe writes
    its active_config.txt for real), the server is a stand-in, and no process
    is signalled."""
    monkeypatch.setattr(cp, "LLMVP", tmp_path)
    monkeypatch.setattr(recorder, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(cp, "stop_started", lambda server, log: None)
    monkeypatch.setattr(cp, "port_in_use", lambda cfg: None)
    monkeypatch.setattr(cp.subprocess, "Popen", lambda *a, **k: _Server())
    monkeypatch.setattr(cp.time, "sleep", lambda s: None)
    p = object.__new__(cp.Probe)
    p.args = SimpleNamespace(boot_timeout=60, gens=2, resolution=2048, no_write=True)
    p.base = tmp_path / "run"
    p.base.mkdir()
    p.results = []
    p.server = None
    p.log = lambda msg: None
    return p


def _config(tmp_path):
    path = tmp_path / "configs" / "vis-model.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text("model:\n  name: vis-model\n  n_ctx: 8192\n")
    return path


_ANSWERED = {
    "data": {"visionCompletion": {"text": "A gradient.", "generatedTokens": 6}}
}


def test_a_rung_of_a_projector_model_sends_its_vision_request_first(
    probe, monkeypatch, tmp_path
):
    q, sent = _answers(_ANSWERED)
    monkeypatch.setattr(cp, "q", q)
    cfg_path = _config(tmp_path)
    started: list = []

    def popen(args, **_k):
        started.append(args)
        return _Server()

    monkeypatch.setattr(cp.subprocess, "Popen", popen)
    # a name the server resolves to the file stem (model_registry.active_name)
    rung = probe.rung("vis-model.yaml", cfg_path, 4096, vision=True)
    assert (rung.verdict, rung.vision_ok, rung.gens_ok) == ("pass", True, 2)
    work = [s for s in sent if "health" not in s]
    assert "visionCompletion" in work[0], "the vision request goes first"
    assert 'model: "vis-model"' in work[0], "named as the server names it: the stem"
    assert sum("visionCompletion" in s for s in work) == 1
    assert "n_ctx: 4096" in cfg_path.read_text(), "the rung's n_ctx was written"
    # the rung's server measures: an attention nobody has proven is said, not refused (2026-12-25)
    assert started == [
        [sys.executable, "api/main.py", "--probe-rung", str(os.getpid())]
    ]


def test_a_rung_says_what_its_server_says_of_the_attention(
    probe, monkeypatch, tmp_path
):
    from inference.attention_record import NOTICE

    said: list = []
    probe.log = said.append

    def popen(args, stdout=None, **_k):
        stdout.write(f"WARNING ⚠️ {NOTICE}: c: unproven\n")
        return _Server()

    monkeypatch.setattr(cp.subprocess, "Popen", popen)
    monkeypatch.setattr(cp, "q", _answers(_ANSWERED)[0])
    rung = probe.rung("vis-model.yaml", _config(tmp_path), 4096, vision=True)
    assert rung.verdict == "pass"
    assert sum(NOTICE in line for line in said) == 1


@pytest.mark.parametrize(
    "reply",
    [
        {"errors": [{"message": "failed to create the vision context"}]},
        {"data": {"visionCompletion": {"text": "", "generatedTokens": 0}}},
    ],
    ids=["an-error", "no-output"],
)
def test_a_rung_whose_vision_request_fails_fails(probe, monkeypatch, tmp_path, reply):
    """The text completions answered; the vision request at this n_ctx did
    not. The rung is not a pass: the ceiling is measured with the adapter
    attached."""
    q, _ = _answers(reply)
    monkeypatch.setattr(cp, "q", q)
    rung = probe.rung("vis-model", _config(tmp_path), 4096, vision=True)
    assert (rung.verdict, rung.vision_ok) == ("vision_failed", False)
    assert rung.gens_ok == 2


def test_a_rung_of_a_text_model_sends_no_vision_request(probe, monkeypatch, tmp_path):
    q, sent = _answers(_ANSWERED)
    monkeypatch.setattr(cp, "q", q)
    rung = probe.rung("vis-model", _config(tmp_path), 4096, vision=False)
    assert (rung.verdict, rung.vision_ok) == ("pass", None)
    assert not any("visionCompletion" in s for s in sent)


# ── the ladder ────────────────────────────────────────────────────────

GB = 10**9


def _projector_config(tmp_path) -> "object":
    """A model of 10 GB with a 1 GB projector, 1 MB of KV a token (measured),
    a 65,536-token window and (so) batched vision with one encoder copy and a
    measured first-request figure of 2 GB: at n_ctx n the load is 10 GB +
    n/1000 GB of KV, and its vision path 2 GB more whatever n is."""
    weights = tmp_path / "m.gguf"
    mmproj = tmp_path / "mmproj.gguf"
    for path, size in ((weights, 10 * GB), (mmproj, 1 * GB)):
        with open(path, "wb") as fh:
            fh.truncate(size)  # sparse: the size without the bytes
    raw = {
        "cache_strategy": "batched",
        "app": {"host": "127.0.0.1", "port": 8008, "log_level": "info"},
        "model": {
            "name": "vis-model",
            "family": "chatml",
            "path": str(weights),
            "mmproj_path": str(mmproj),
            "n_ctx": 8192,
            "model_max_context": 65536,
            "kv_bytes_per_token_measured": 1_000_000,
            "n_gpu_layers": -1,
            "seed": -1,
            "verbose": False,
            "swa_full": True,
            "vision_first_request_bytes": {"batched": {0: 2 * GB}},
        },
        "prompt": {},
        "generation": {"token_record": False, "max_tokens_default": 8192},
        "knowledge": {"tokens_bin": "./data/t.tokens.bin", "token_limit": 1024},
        "resources": {"cpu_threads": 1, "max_concurrent_requests": 1},
        "logging": {"enabled": False},
    }
    path = tmp_path / "vis-model.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_the_ladder_counts_the_vision_path_and_measures_with_it(
    probe, monkeypatch, tmp_path
):
    """Under a 60 GB opening budget (61.86 GB ceiling x 0.97) the text alone
    fits 49,152 tokens (10 + n/1000 GB); with the vision path's 2 GB, 47,104.
    The ladder opens there, every rung sends the vision request, and no rung
    boots past what the arithmetic with the vision path allows (the machine
    here passes up to 49,152)."""
    import core.config

    path = _projector_config(tmp_path)
    monkeypatch.setattr(
        core.config, "resolve_config_path", lambda name, root=None: path
    )
    probe.ceiling_gb = 61.86
    probe.save = lambda: None
    booted = []

    def rung(cfg, cfg_path, n, *, vision):
        booted.append((n, vision))
        ok = n <= 49152
        return cp.Rung(n, "pass" if ok else "decode_code", vision_ok=ok)

    probe.rung = rung
    res = probe.model("vis-model")
    assert res.calc_start == 47104
    assert all(vision for _, vision in booted), "a rung went without the adapter"
    assert max(n for n, _ in booted) == 49152, booted
    assert res.ceiling == 49152
    refused = [r.n_ctx for r in res.rungs if r.verdict == "arith_refused"]
    assert refused and min(refused) > 49152, "the gate counts the vision path"


def test_a_model_without_a_projector_is_probed_as_text(probe, monkeypatch, tmp_path):
    """No projector: no vision request is served (the projector is the one
    switch since 2026-12-21), so none is sent and nothing is counted."""
    import core.config

    path = _projector_config(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["model"]["mmproj_path"] = None
    raw["model"]["vision_first_request_bytes"] = None
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(
        core.config, "resolve_config_path", lambda name, root=None: path
    )
    probe.ceiling_gb = 61.86
    probe.save = lambda: None
    booted = []

    def rung(cfg, cfg_path, n, *, vision):
        booted.append(vision)
        return cp.Rung(n, "pass" if n <= 49152 else "decode_code")

    probe.rung = rung
    res = probe.model("vis-model")
    assert res.calc_start == 49152
    assert booted and not any(booted)


def test_vision_bytes_is_the_governors_first_request_figure(tmp_path):
    """One price, the governor's (core/resident_models.py): the measured first
    request where the config states one, else the projector copies plus the
    encoder allowance each; the head-image projector made at load on top. It
    does not move with n_ctx: an image's cells are the rung's KV."""
    from core import resident_models as rm
    from core.config import _build_config

    raw = yaml.safe_load(_projector_config(tmp_path).read_text())
    typed = _build_config(raw)
    assert cp.vision_bytes(typed) == 2 * GB  # the measured figure
    model = {**raw["model"], "vision_first_request_bytes": None}
    priced = _build_config({**raw, "model": {**model, "vision_encoders": 2}})
    assert cp.vision_bytes(priced) == 2 * (1 * GB + rm.UNMEASURED_ENCODER_BYTES)
    text_only = _build_config({**raw, "model": {**model, "mmproj_path": None}})
    assert cp.vision_bytes(text_only) == 0
