"""The onboarding tools as llmvp.py flags (2026-12-03).

slot_sweep, the streaming gate (was m5_probe), the parity scenarios (was
m3_parity) and the expert packer (was moe_pack) moved from dev/ into
llmvp/onboarding/ behind --slot-sweep, --stream-gate, --parity and
--pack-experts. On 2026-12-10 the GGUF header reader (dev/gguf_geometry.py),
the bundle builder (dev/llama_bindings/build_bundle.py, now in ouro_llama/)
and the drafting-scheme finder (llmvp/dev/draft_scheme.py) followed, behind
--gguf-geometry, --build-bundle and --draft-scheme. Pinned here: every flag
reaches its module with the rest of the command line, an onboarding flag never
falls through to a server start, and no tool reads the repo's dev/.
"""

import importlib
import struct
import subprocess
import sys
from pathlib import Path

import pytest

LLMVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LLMVP))

import llmvp  # noqa: E402


@pytest.mark.parametrize("flag, module", sorted(llmvp.ONBOARDING_FLAGS.items()))
def test_every_flag_names_an_importable_tool(flag, module):
    mod = importlib.import_module(module)
    assert callable(mod.main)


def test_the_tool_gets_every_other_argument(monkeypatch):
    seen = {}
    mod = importlib.import_module("onboarding.slot_sweep")

    def fake_main():
        seen["argv"] = list(sys.argv)

    monkeypatch.setattr(mod, "main", fake_main)
    monkeypatch.setattr(
        sys, "argv", ["llmvp.py", "--slots", "12", "--slot-sweep", "--ctx", "1024"]
    )
    assert llmvp.main() == 0
    assert seen["argv"] == [
        "llmvp.py --slot-sweep",
        "--slots",
        "12",
        "--ctx",
        "1024",
    ]


def test_two_tools_at_once_are_refused_without_a_server(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--parity", "--slot-sweep"])
    monkeypatch.setattr(
        "api.main.main", lambda: pytest.fail("a server start"), raising=False
    )
    assert llmvp.main() == 2
    assert "one onboarding tool at a time" in capsys.readouterr().out


@pytest.mark.parametrize("flag", sorted(llmvp.ONBOARDING_FLAGS))
def test_help_runs_through_the_launcher(flag):
    r = subprocess.run(
        [sys.executable, str(LLMVP / "llmvp.py"), flag, "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(LLMVP),
    )
    assert r.returncode == 0, r.stderr[-400:]
    assert f"llmvp.py {flag}" in r.stdout


def test_help_lists_every_tool_flag(monkeypatch, capsys):
    """`llmvp.py --help` prints the server's options (api/main.py's parser),
    then the tool flags, from ONBOARDING_FLAGS itself."""

    def fake_api_help():
        print("usage: main.py [-h]")
        raise SystemExit(0)

    monkeypatch.setattr("api.main.main", fake_api_help)
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--help"])
    with pytest.raises(SystemExit):
        llmvp.main()
    out = capsys.readouterr().out
    assert out.index("usage: main.py") < out.index("tools (")
    for flag, module in llmvp.ONBOARDING_FLAGS.items():
        assert flag in out and module in out


# ── the tools moved in on 2026-12-10 ──────────────────────────────────────


def _tiny_gguf(path: Path) -> Path:
    """A header-only GGUF: llama, 2 layers, 4 heads (2 KV), 64 wide, 4096 ctx."""

    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def u32(k: str, v: int) -> bytes:
        return s(k) + struct.pack("<II", 4, v)

    kvs = [
        s("general.architecture") + struct.pack("<I", 8) + s("llama"),
        u32("llama.block_count", 2),
        u32("llama.attention.head_count", 4),
        u32("llama.attention.head_count_kv", 2),
        u32("llama.embedding_length", 64),
        u32("llama.context_length", 4096),
    ]
    tensor = s("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 64, 64, 0, 0)
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs) + tensor
    )
    return path


def test_gguf_geometry_reads_a_header_through_the_launcher(
    monkeypatch, capsys, tmp_path
):
    gguf = _tiny_gguf(tmp_path / "tiny.gguf")
    monkeypatch.setattr(
        sys, "argv", ["llmvp.py", "--gguf-geometry", str(gguf), "--template"]
    )
    assert llmvp.main() == 0
    out = capsys.readouterr().out
    assert "arch=llama  layers=2" in out
    assert "trained ctx=4096" in out
    assert "=== CHAT TEMPLATE ===" in out


def _mla_gguf(path: Path) -> Path:
    """A header-only GGUF with per-layer KV heads (8, 8, 2, 2) and K != V
    (key_length 128, value_length 64), as interleaved SWA and MLA models have."""

    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def u32(k: str, v: int) -> bytes:
        return s(k) + struct.pack("<II", 4, v)

    heads = [8, 8, 2, 2]
    kvs = [
        s("general.architecture") + struct.pack("<I", 8) + s("llama"),
        u32("llama.block_count", 4),
        u32("llama.attention.head_count", 8),
        s("llama.attention.head_count_kv")
        + struct.pack("<IIQ", 9, 4, len(heads))
        + b"".join(struct.pack("<I", h) for h in heads),
        u32("llama.attention.key_length", 128),
        u32("llama.attention.value_length", 64),
        u32("llama.embedding_length", 1024),
        u32("llama.context_length", 4096),
    ]
    tensor = s("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 64, 64, 0, 0)
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs) + tensor
    )
    return path


def test_gguf_geometry_sizes_one_model_as_the_preflight_does(
    monkeypatch, capsys, tmp_path
):
    """The weights are this model's file alone (not the other models in its
    directory), and KV/token is the preflight's per-layer sum with K != V."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    gguf = _mla_gguf(tmp_path / "mla.gguf")
    (tmp_path / "other-model.gguf").write_bytes(b"\0" * 3_000_000)
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--gguf-geometry", str(gguf)])
    assert llmvp.main() == 0
    out = capsys.readouterr().out
    per_tok = LlamaCppBackend.kv_bytes_from_header(1, [8, 8, 2, 2], 128, 64)
    assert per_tok == 7680
    assert "KV/token: 7,680 B" in out
    assert "1 shard(s)" in out
    assert "weights: 0.0 GB decimal" in out


def test_context_probe_reads_headers_with_the_moved_reader(tmp_path):
    """core/context_probe imported dev/gguf_geometry.py through a sys.path
    insert until 2026-12-10; now onboarding.gguf_geometry, a normal import."""
    from core import context_probe as cp

    gguf = str(_tiny_gguf(tmp_path / "tiny.gguf"))
    # 2 (K, V) x 2 layers x 2 KV heads x head_dim 16 (64 / 4) x 2 bytes
    assert cp.kv_bytes_per_token(gguf, None) == 256
    assert cp.trained_context(gguf, 1) == 4096


def test_the_wired_recorder_context_probe_launches_exists():
    from core import context_probe as cp

    assert cp.WIRED_RECORDER.is_file()
    assert cp.WIRED_RECORDER.parent == LLMVP / "core"


def test_build_bundle_finds_the_shim_from_its_new_home():
    mod = importlib.import_module("ouro_llama.build_bundle")
    assert (mod.SHIM_SRC / "CMakeLists.txt").is_file()
    assert mod.SHIM_SRC == LLMVP / "ouro_llama" / "shim"


def test_the_tools_read_their_inputs_from_assets():
    """parity's image is a copy of the dev record's; the slot sweep's document
    is FROZEN (the 16,000 characters it read from MIMO_1T_STREAMING.md)."""
    parity = importlib.import_module("onboarding.parity")
    sweep = importlib.import_module("onboarding.slot_sweep")
    assets = LLMVP / "onboarding" / "assets"
    assert parity.IMAGE == assets / "ptal_probe.png" and parity.IMAGE.is_file()
    assert parity.IMAGE.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(sweep.DOC) == 16000
    assert sweep.DOC.startswith("#")


# ── the effort line (2026-12-04, dev/effort_line/DESIGN.md) ───────────────


@pytest.mark.parametrize(
    "flags, effort",
    [
        (["--effort", "75"], "75"),
        (["--effort", "0"], "0"),  # 0 is a request, not an absence
        (["--reasoning", "high"], "75"),  # the deprecated spelling, by LEGACY_NAMES
        (["--effort", "30", "--reasoning", "high"], "30"),  # --effort wins
    ],
)
def test_slot_sweep_hands_the_worker_an_effort(monkeypatch, tmp_path, flags, effort):
    """The measured turn's reasoning is an EFFORT; a legacy name is read once,
    in the launcher, through formats.effort's one table."""
    mod = importlib.import_module("onboarding.slot_sweep")
    seen = {}

    def fake_run(cmd, **_kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["slot_sweep", "--slots", "12", "--ctx", "1024", "--out", str(tmp_path)]
        + flags,
    )
    mod.main()
    cmd = seen["cmd"]
    assert "--reasoning" not in cmd
    assert cmd[cmd.index("--effort") + 1] == effort
    assert any(f"_e{effort}" in str(p) for p in tmp_path.iterdir())


def test_slot_sweep_refuses_an_effort_off_the_line(monkeypatch, tmp_path):
    mod = importlib.import_module("onboarding.slot_sweep")
    monkeypatch.setattr(
        mod.subprocess, "run", lambda *a, **k: pytest.fail("a worker was started")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["slot_sweep", "--slots", "1", "--ctx", "1", "--out", str(tmp_path)]
        + ["--reasoning", "ultra"],
    )
    with pytest.raises(ValueError):
        mod.main()


def test_no_onboarding_tool_passes_a_level_name():
    """The engine's `reasoning=` keyword is the deprecated alias (engine.md
    entry 13); the onboarding tools were its last callers inside LLMVP."""
    import re

    for path in sorted((LLMVP / "onboarding").glob("*.py")):
        src = path.read_text()
        assert not re.search(r"\breasoning=", src), path.name
