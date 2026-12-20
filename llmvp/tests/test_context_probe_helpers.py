"""The context probe's pure helpers that carry incidents (core/context_probe.py).

The probe's rungs boot real models (gate territory); these are the parts that
decide what it measures and what it writes into the operator's configs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

import core.context_probe as cp

# ── live_kv_mib: KV held, not KV ever allocated ──────────────────────

_ALLOC = (
    "llama_context: constructing llama_context (n_seq_max={n})\n"
    "llama_kv_cache: CUDA0 KV buffer size =  6480.00 MiB\n"
    "llama_kv_cache: CUDA1 KV buffer size = 17820.00 MiB\n"
)
_FREE = "ggml_metal_free: deallocating\n"


@pytest.mark.parametrize(
    "log",
    [
        # the seq-band context built, freed and rebuilt single-seq: step-3.7
        # was recorded at twice its real KV for a day by summing both
        _ALLOC.format(n=14) + "🧩 un-fragmenting\n" + _FREE + _ALLOC.format(n=1),
        # read after shutdown: the log ends with a free and nothing after it
        _ALLOC.format(n=1) + _FREE,
        _ALLOC.format(n=1),
    ],
    ids=["rebuilt", "after-shutdown", "one-context"],
)
def test_live_kv_is_the_last_context_that_allocated(log):
    assert cp.live_kv_mib(log) == 24300.0


def test_no_kv_line_is_zero():
    assert cp.live_kv_mib("llama_context: nothing allocated\n") == 0.0


# ── set_n_ctx: a line edit that keeps the comments ───────────────────

CONFIG = """\
# why this model runs here
model:
  name: m
  n_ctx: 32768   # the trained range
  path: /m.gguf
"""


def test_set_n_ctx_rewrites_the_line_and_keeps_the_comments(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(CONFIG)
    cp.set_n_ctx(path, 65536)
    assert path.read_text() == CONFIG.replace("32768", "65536")


def test_a_rung_equal_to_the_configured_n_ctx_is_not_an_error(tmp_path):
    """The first version took "no change" for "no match" and killed the probe
    on its first rung: gpt-oss's control rung IS its configured n_ctx."""
    path = tmp_path / "m.yaml"
    path.write_text(CONFIG)
    cp.set_n_ctx(path, 32768)
    assert path.read_text() == CONFIG


def test_a_variant_that_inherits_n_ctx_gets_the_rungs_line_under_model(tmp_path):
    """Inkling 2 Mini's batched variant (2026-12-20) inherits n_ctx and was
    refused ("no 'n_ctx:' line"), so it could not be measured. The rung's
    value goes in as the model section's first key; the rest is untouched."""
    path = tmp_path / "m.yaml"
    path.write_text("extends: base\n\nmodel:\n  name: m\n\nresources:\n  seats: 8\n")
    cp.set_n_ctx(path, 4096)
    assert path.read_text() == (
        "extends: base\n\nmodel:\n  n_ctx: 4096\n  name: m\n\nresources:\n  seats: 8\n"
    )
    cp.set_n_ctx(path, 8192)  # the next rung rewrites the line it added
    assert "  n_ctx: 8192\n  name: m\n" in path.read_text()


def test_a_variant_with_no_model_section_gets_one(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text("extends: base\nresources:\n  seats: 8\n")
    cp.set_n_ctx(path, 4096)
    assert yaml.safe_load(path.read_text()) == {
        "extends": "base",
        "resources": {"seats": 8},
        "model": {"n_ctx": 4096},
    }


# ── Probe.write_back: the measurement into the config measured ───────


def _written_back(monkeypatch, tmp_path, text: str) -> dict:
    import core.config

    path = tmp_path / "m.yaml"
    path.write_text(text)
    monkeypatch.setattr(core.config, "resolve_config_path", lambda name: path)
    probe = object.__new__(cp.Probe)
    probe.args = SimpleNamespace(no_write=False)
    probe.log = lambda msg: None
    probe.write_back(
        cp.ModelResult(
            config="m",
            trained_ctx=131072,
            original_n_ctx=32768,
            ceiling=98304,
            weights_bytes=24_000_000_000,
        )
    )
    written = path.read_text()
    assert "# why this model runs here" in written and "# the trained range" in written
    return yaml.safe_load(written)


def test_write_back_adds_the_keys_inside_the_model_block(monkeypatch, tmp_path):
    """A key written outside `model:` would leave a config that no longer
    loads; the insertion is anchored to n_ctx, at its indentation."""
    model = _written_back(monkeypatch, tmp_path, CONFIG)["model"]
    assert model["probe_verified_n_ctx"] == 98304
    assert model["probe_verified_weights_bytes"] == 24_000_000_000
    assert model["n_ctx"] == 32768


def test_write_back_replaces_an_earlier_measurement(monkeypatch, tmp_path):
    earlier = CONFIG + "  probe_verified_n_ctx: 65536\n"
    earlier += "  probe_verified_weights_bytes: 1\n"
    model = _written_back(monkeypatch, tmp_path, earlier)["model"]
    assert model["probe_verified_n_ctx"] == 98304
    assert model["probe_verified_weights_bytes"] == 24_000_000_000


# ── guard_facts: did the guard see a fatal decode, and did it act ────

_FATAL = "llama_decode failed (code -3): out of memory\n"
_ACTED = "🛑 UNSERVABLE: 2 fatal decodes survived a context rebuild.\n"


@pytest.mark.parametrize(
    "flags,log,facts",
    [
        ({"decodeFailures": 2, "unservable": True}, "", (True, True)),
        # health answers: its typed counters, never the log
        ({"decodeFailures": 0, "unservable": False}, _FATAL + _ACTED, (False, False)),
        ({"decodeFailures": None, "unservable": None}, "", (False, False)),
        # no answer (never came up, or gone): the log is the only witness
        ({}, _FATAL + _ACTED, (True, True)),
        ({}, "llama_decode failed (code -1)\n", (True, False)),
        ({}, "decode returned code -4\ndecode returned code -30\n", (False, False)),
        ({}, "", (False, False)),
    ],
    ids=[
        "health-saw-and-acted",
        "health-over-the-log",
        "health-null-counters",
        "log-saw-and-acted",
        "log-saw-only",
        "log-other-codes",
        "log-silent",
    ],
)
def test_guard_facts_reads_health_and_only_then_the_log(flags, log, facts):
    assert cp.guard_facts(flags, log) == facts
