"""onboarding/single_copy.py: a model's experts in their pack only, the rest in a trunk GGUF (2026-12-22).

What is pinned: at no moment, whatever the run is cut off at, is a source shard gone whose expert bytes are not in a
pack verified on the disk and whose other bytes are not in a verified trunk part; every interruption resumes to the
same result; and every reader is refused what is no longer in the GGUF. The model is a few KB of random MXFP4 bytes in
three shards, with layers that span shards; the encoder is the real one, compiled once.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

LLMVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LLMVP))

from inference import gguf_sizes  # noqa: E402
from onboarding import expert_pack, single_copy  # noqa: E402
from onboarding.gguf_geometry import read_kv  # noqa: E402
from onboarding.single_copy import Refused, ShardState  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None, reason="the encoder needs g++"
)

F32, MXFP4 = 0, 39
N_EXPERT = 8


def _s(x: str) -> bytes:
    return struct.pack("<Q", len(x)) + x.encode()


def _gguf(
    path: Path,
    kvs: list[bytes],
    tensors: list[tuple],
    align: int = 32,
    pad: bytes = b"\0",
) -> None:
    """tensors: (name, ggml type, ne, bytes); ``pad`` fills what lies between two of them."""
    infos, data = b"", b""
    if align != 32:
        kvs = [*kvs, _s("general.alignment") + struct.pack("<II", 4, align)]
    for name, kind, ne, body in tensors:
        infos += _s(name) + struct.pack(f"<I{len(ne)}Q", len(ne), *ne)
        infos += struct.pack("<IQ", kind, len(data))
        data += body + pad * (-len(body) % align)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    head += b"".join(kvs) + infos
    path.write_bytes(head + b"\0" * (-len(head) % align) + data)


def _exps(
    rng: random.Random, layer: int, which: str, kind: int = MXFP4, n_ff: int = 256
) -> tuple:
    # n_ff x 32 weights an expert, the feed-forward width where each weight has it: down's rows, gate's and up's columns
    ne = (n_ff, 32, N_EXPERT) if which == "down" else (32, n_ff, N_EXPERT)
    body = b"".join(
        bytes([rng.choice((120, 121, 122))]) + rng.randbytes(16)
        for _ in range(n_ff * N_EXPERT)
    )
    return f"blk.{layer}.ffn_{which}_exps.weight", kind, ne, body


def _dense(rng: random.Random, name: str, n: int) -> tuple:
    return name, F32, (n,), rng.randbytes(4 * n)


def make_model(
    root: Path, kind: int = MXFP4, n_ff: int = 256, dense_last: bool = False, **layout
) -> Path:
    """Three shards; layer 1 spans shards 1 and 2, layer 3 shards 2 and 3. ``dense_last``: every expert before every
    always-on tensor, as Kimi K3.1 Pro has it, so that two shards hold no always-on tensor at all.
    """
    rng = random.Random(5)
    root.mkdir(parents=True)
    e = lambda layer, which: _exps(rng, layer, which, kind, n_ff)  # noqa: E731
    shards = [
        [
            _dense(rng, "token_embd.weight", 50),
            *(e(0, w) for w in ("down", "gate", "up")),
            _dense(rng, "blk.0.attn_norm.weight", 7),
            e(1, "down"),
        ],
        [
            e(1, "gate"),
            e(1, "up"),
            _dense(rng, "blk.1.ffn_gate_inp.weight", 9),
            *(e(2, w) for w in ("down", "gate", "up")),
            e(3, "down"),
            e(3, "gate"),
        ],
        [e(3, "up"), _dense(rng, "output.weight", 33)],
    ]
    if dense_last:
        dense = [t for s in shards for t in s if "_exps." not in t[0]]
        shards = [[t for t in s if "_exps." in t[0]] for s in shards]
        shards[-1] += dense
    for i, tensors in enumerate(shards):
        kvs = [_s("split.no") + struct.pack("<IH", 2, i)]
        kvs += [_s("split.count") + struct.pack("<IH", 2, 3)]
        if i == 0:
            kvs += [_s("general.architecture") + struct.pack("<I", 8) + _s("toy")]
        _gguf(root / f"toy-{i + 1:05d}-of-00003.gguf", kvs, tensors, **layout)
    return root / "toy-00001-of-00003.gguf"


@pytest.fixture(scope="session")
def encoder(tmp_path_factory) -> Path:
    exe = tmp_path_factory.mktemp("moe_pack") / "moe_pack"
    src = LLMVP / "onboarding" / "moe_pack.cpp"
    subprocess.run(["g++", "-O1", "-std=c++17", "-o", exe, src, "-lpthread"], check=True)  # fmt: skip
    return exe


@pytest.fixture
def box(tmp_path, monkeypatch, encoder):
    monkeypatch.setattr(expert_pack, "build_encoder", lambda: encoder)
    first = make_model(tmp_path / "src")
    return SimpleNamespace(
        root=tmp_path,
        first=first,
        src=first.parent,
        pack=tmp_path / "pack",
        trunk=tmp_path / "trunk",
        spool=tmp_path / "spool",
        exe=encoder,
        before=_digests(first.parent),
    )


def _digests(d: Path) -> dict:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.iterdir())
        if p.is_file()
    }


def _call(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["single_copy", *map(str, argv)])
    single_copy.main()


def _pack_args(box, *more) -> list:
    return ["pack", "--model", box.first, "--unpublished", "a toy", "--threads", 2,
            "--pack", box.pack, "--trunk", box.trunk, "--spool", box.spool, *more]  # fmt: skip


def _convert_args(box, *more) -> list:
    return ["convert", "--model", box.first, "--unpublished", "a toy", "--threads", 2,
            "--pack", box.pack, "--trunk", box.trunk, *more]  # fmt: skip


def _shard(path: Path) -> single_copy.Shard:
    return single_copy.parse_header(path.name, path.stat().st_size, path.read_bytes())


def _original(box) -> Path:
    """The source as it was, for a convert deletes box.src."""
    return box.root / "original" if (box.root / "original").exists() else box.src


def _assert_replaced(box, names) -> None:
    """Each named shard, against the ORIGINAL model: its layers' packs decode to it, its trunk part holds the rest."""
    original = _original(box)
    shards = [_shard(p) for p in sorted(original.iterdir())]
    plan = single_copy.Plan(shards)
    for name in names:
        shard = plan.shards[name]
        for layer in shard.layers:
            expert_pack.verify_layer(box.exe, box.pack, layer, plan.entries(layer, original), 2, 3)  # fmt: skip
        part = box.trunk / name
        kv, table = _read(part)
        kept = [t for t in shard.tensors if t.layer is None]
        assert [t[0] for t in table] == [t.name for t in kept]
        for t, (_, at) in zip(kept, table):
            want = (original / name).read_bytes()[t.offset : t.offset + t.extent]
            assert part.read_bytes()[at : at + t.extent] == want
        gone = [t for t in shard.tensors if t.layer is not None]
        assert kv.get("moe_pack.elided.name", []) == [t.name for t in gone]
        assert kv.get("moe_pack.elided.offset", []) == [t.offset for t in gone]
        assert kv.get("moe_pack.elided.pack_head", []) == [
            single_copy.pack_head(box.pack / f"blk.{t.layer}.pack") for t in gone
        ]


def _read(part: Path) -> tuple[dict, list]:
    kv = read_kv(str(part))
    elided = kv.pop("moe_pack.elided.name", None)
    header = part.read_bytes().replace(b"moe_pack.elided.name", b"moe_pack.elided.NAME")
    shard = single_copy.parse_header(part.name, len(header), header)
    if elided is not None:
        kv["moe_pack.elided.name"] = elided
    return kv, [(t.name, t.offset) for t in shard.tensors]


def _states(box) -> dict:
    m = box.pack / "manifest.json"
    sc = json.loads(m.read_text()).get("single_copy") if m.exists() else None
    return {n: s["state"] for n, s in sc["shards"].items()} if sc else {}


# ── the pipeline ─────────────────────────────────────────────────────


def test_the_pipeline_leaves_a_verified_pack_a_trunk_and_nothing_else(box, monkeypatch):
    _call(monkeypatch, *_pack_args(box))
    _assert_replaced(box, box.before)
    assert _digests(box.src) == box.before  # a source is copied, never changed
    assert list(box.spool.iterdir()) == []
    m = json.loads((box.pack / "manifest.json").read_text())
    sc = m["single_copy"]
    assert sc["only_copy"] is True and sc["complete"] is True
    assert sc["source"] == {"kind": "unpublished", "note": "a toy"}
    assert {n: s["sha256"] for n, s in sc["shards"].items()} == box.before
    assert sorted(m["layers"]) == ["0", "1", "2", "3"]
    for record in m["layers"].values():
        path = box.pack / f"blk.{record['layer']}.pack"
        assert (
            record["verified"]["sha256"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )


def test_a_spanning_layer_holds_its_first_shard_until_the_second_is_here(
    box, monkeypatch
):
    seen = []
    release = single_copy.Run.release

    def watch(self, name):
        seen.append((name[4:9], sorted(p.name[4:9] for p in box.spool.iterdir())))
        release(self, name)

    monkeypatch.setattr(single_copy.Run, "release", watch)
    _call(monkeypatch, *_pack_args(box))
    assert seen == [
        ("00001", ["00001", "00002"]),
        ("00002", ["00002", "00003"]),
        ("00003", ["00003"]),
    ]


class Cut(BaseException):
    """The power goes."""


def _cut_at(monkeypatch, n: int | None, after: bool) -> list:
    """Every step that changes a name on the disk (replace, rename, unlink) is counted, and the n-th cuts the run off
    just before or just after it happens."""
    log: list = []

    def wrap(real):
        def step(*a, **k):
            log.append(a)
            if len(log) - 1 == n and not after:
                raise Cut
            out = real(*a, **k)
            if len(log) - 1 == n:
                raise Cut
            return out

        return step

    monkeypatch.setattr(os, "replace", wrap(os.replace))
    monkeypatch.setattr(Path, "rename", wrap(Path.rename))
    monkeypatch.setattr(Path, "unlink", wrap(Path.unlink))
    return log


def _every_cut(box, monkeypatch, args, hold: Path, fresh) -> int:
    """Run ``args`` cut off at every step, before and after it; after each cut every shard that is gone is replaced,
    and the same command finishes. Returns the number of steps."""
    with monkeypatch.context() as m:
        log = _cut_at(m, None, False)
        _call(m, *args)
        steps = len(log)
    for n in range(steps):
        for after in (False, True):
            fresh()
            with monkeypatch.context() as m:
                _cut_at(m, n, after)
                with pytest.raises(Cut):
                    _call(m, *args)
            states = _states(box)
            gone = [
                s
                for s, state in states.items()
                if state != ShardState.WANTED and not (hold / s).exists()
            ]
            _assert_replaced(box, gone)
            if gone:
                m_ = json.loads((box.pack / "manifest.json").read_text())
                assert m_["single_copy"]["only_copy"] is True
            _call(monkeypatch, *args)
            _assert_replaced(box, box.before)
            assert not [p for p in hold.iterdir() if p.suffix == ".gguf"]
    return steps


def test_the_pipeline_cut_off_at_any_step_loses_nothing_and_resumes(box, monkeypatch):
    def fresh():
        for d in (box.pack, box.trunk, box.spool):
            shutil.rmtree(d, ignore_errors=True)

    assert _every_cut(box, monkeypatch, _pack_args(box), box.spool, fresh) > 20


def test_a_pack_that_differs_on_the_disk_keeps_its_shard(box, monkeypatch):
    """The encoder checks the pieces in memory; what counts is the file. One flipped byte of layer 0's, after it was
    written: refused, and the shard is still there."""
    real = expert_pack.pack_layer

    def damaged(exe, out, layer, *rest):
        r = real(exe, out, layer, *rest)
        path = out / f"blk.{layer}.pack"
        b = bytearray(path.read_bytes())
        b[65536 + 200] ^= 0x10  # in the first piece's code bits
        path.write_bytes(b)
        return r

    monkeypatch.setattr(expert_pack, "pack_layer", damaged)
    with pytest.raises(SystemExit, match="layer 0: moe_pack --verify refused"):
        _call(monkeypatch, *_pack_args(box))
    # layer 0 lies whole in the first shard, so it is packed the moment that one is here
    assert [p.name for p in box.spool.iterdir()] == [box.first.name]
    assert _states(box)[box.first.name] == ShardState.HELD
    assert not list(box.trunk.iterdir())


@pytest.mark.parametrize("which", ["pack", "trunk"])
def test_a_file_replaced_after_its_check_keeps_the_shard(box, monkeypatch, which):
    """Verified, recorded, then another file is put in its place before the shard goes: it does not go."""
    release = single_copy.Run.release

    def swap(self, name):
        path = (
            box.pack / "blk.0.pack" if which == "pack" else box.trunk / box.first.name
        )
        path.write_bytes(path.read_bytes())
        os.utime(path, ns=(1, 1))
        release(self, name)

    monkeypatch.setattr(single_copy.Run, "release", swap)
    with pytest.raises(Refused, match="not the file that was verified"):
        _call(monkeypatch, *_pack_args(box))
    assert (box.spool / box.first.name).exists()


def test_a_resumed_run_does_not_trust_a_shard_that_changed(box, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(single_copy.Run, "do_trunk", lambda self, name: (_ for _ in ()).throw(Cut()))  # fmt: skip
        with pytest.raises(Cut):
            _call(m, *_pack_args(box))
    held = box.spool / box.first.name
    held.write_bytes(held.read_bytes()[:-1] + b"x")
    with pytest.raises(Refused, match="gone or changed since it was hashed"):
        _call(monkeypatch, *_pack_args(box))


def test_another_model_or_source_does_not_continue_a_run(box, monkeypatch):
    _call(monkeypatch, *_pack_args(box))
    args = _pack_args(box)
    args[args.index("a toy")] = "another"
    with pytest.raises(Refused, match="begun with source"):
        _call(monkeypatch, *args)


# ── what is refused before anything is written ───────────────────────


def test_a_plan_writes_nothing_and_counts_the_shards_that_wait(
    box, monkeypatch, capsys
):
    _call(monkeypatch, *_pack_args(box, "--plan"))
    assert sorted(p.name for p in box.root.iterdir()) == ["src"]
    assert "peak" in capsys.readouterr().out
    plan = single_copy.Plan([_shard(p) for p in sorted(box.src.iterdir())])
    size = [s.size for s in plan.shards.values()]
    wanted = dict.fromkeys(plan.shards, ShardState.WANTED)
    steps = list(plan.steps(wanted, set(), 1.0, False))
    assert [s[1] for s in steps] == [size[0], size[0] + size[1], size[1] + size[2]]
    raw = [plan.raw(n) for n in plan.layers]
    assert [s[2] for s in steps] == [raw[0], sum(raw[:3]), sum(raw)]
    assert steps[-1][3] == sum(s.trunk_bytes for s in plan.shards.values())


def test_a_drive_without_room_is_refused_before_the_first_shard(box, monkeypatch):
    real = os.statvfs
    monkeypatch.setattr(os, "statvfs", lambda p: SimpleNamespace(f_bavail=1, f_frsize=real(p).f_frsize))  # fmt: skip
    with pytest.raises(Refused, match="GB more are needed"):
        _call(monkeypatch, *_pack_args(box))
    assert not list(box.spool.iterdir())


def test_experts_the_packer_cannot_take_are_refused_by_name(box, monkeypatch):
    shutil.rmtree(box.src)
    make_model(box.src, kind=8)
    with pytest.raises(Refused, match=r"not MXFP4 \(blk\.0\.ffn_down_exps\.weight"):
        _call(monkeypatch, *_pack_args(box))


@pytest.mark.parametrize("args", [_pack_args, _convert_args])
def test_experts_two_cards_would_not_halve_are_refused(box, monkeypatch, args):
    """gpt-oss-20b, 2026-12-23: 2,880 feed-forward rows are 1,408 and 1,472 on the cards, which cut on whole 128s, and
    a pack holds 1,440 and 1,440. The pack was made, verified and the shards deleted, and no card could decode it.
    """
    shutil.rmtree(box.src)
    make_model(box.src, n_ff=320)
    before = _digests(box.src)
    more = []
    if args is _convert_args:  # a pack that --pack-experts made before it refused this
        more = ["--free"]
        box.pack.mkdir()
        for n in range(4):
            (box.pack / f"blk.{n}.pack").write_bytes(b"MOEPACK3")
        m = {"model": str(box.src), "format": 3, "layers": {str(n): {} for n in range(4)}}  # fmt: skip
        expert_pack.write_manifest(box.pack / "manifest.json", m)
    with pytest.raises(SystemExit, match=r"blk\.0\.ffn_down_exps\.weight.* 320 "):
        _call(monkeypatch, *args(box, *more))
    assert _digests(box.src) == before
    assert not list(box.root.glob("trunk/*"))


def test_the_spool_is_never_the_models_own_directory(box, monkeypatch):
    args = _pack_args(box)
    args[args.index(box.spool)] = box.src
    with pytest.raises(Refused, match="need a directory each"):
        _call(monkeypatch, *args)
    assert _digests(box.src) == box.before


def test_a_set_with_a_part_missing_is_not_a_model(box, monkeypatch):
    (box.src / "toy-00002-of-00003.gguf").unlink()
    with pytest.raises(Refused, match="not the shards of one whole GGUF"):
        _call(monkeypatch, *_pack_args(box))


def test_the_source_must_be_named(box, monkeypatch):
    args = [a for a in _pack_args(box) if a not in ("--unpublished", "a toy")]
    with pytest.raises(Refused, match="--repo, --revision, --files"):
        _call(monkeypatch, *args)


# ── the download ─────────────────────────────────────────────────────

REV = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def hub(box):
    """A hub on this machine that serves the toy's shards over ranges and drops every connection after 1,500 bytes."""
    state = SimpleNamespace(ranges=[], sha={}, drop=1500)

    class Hub(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == f"/api/models/o/m/tree/{REV}/Q":
                rows = [
                    {"type": "file", "path": f"Q/{p.name}", "size": p.stat().st_size,
                     "lfs": {"oid": state.sha.get(p.name, box.before[p.name])}}
                    for p in sorted(box.src.iterdir())
                ]  # fmt: skip
                body = json.dumps(rows).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            prefix = f"/o/m/resolve/{REV}/Q/"
            assert self.path.startswith(prefix), self.path
            body = (box.src / self.path[len(prefix) :]).read_bytes()
            first, last = self.headers["Range"].removeprefix("bytes=").split("-")
            first = int(first)
            end = min(len(body), int(last) + 1) if last else len(body)
            state.ranges.append((self.path[len(prefix) :], first))
            self.send_response(206)
            self.send_header("Content-Length", str(end - first))
            self.end_headers()
            self.wfile.write(
                body[first:end] if last else body[first : first + state.drop]
            )

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def _hub_args(box, hub, *more) -> list:
    return ["pack", "--repo", "o/m", "--revision", REV, "--files", "Q/*.gguf", "--hub-url", hub.url,
            "--pack", box.pack, "--trunk", box.trunk, "--spool", box.spool, "--threads", 2, *more]  # fmt: skip


def test_a_download_goes_on_from_the_byte_it_stopped_at(box, hub, monkeypatch):
    _call(monkeypatch, *_hub_args(box, hub))
    _assert_replaced(box, box.before)
    starts = [at for name, at in hub.ranges if name == box.first.name]
    assert starts[:4] == [0, 0, 1500, 3000]  # the header, then the shard
    sc = json.loads((box.pack / "manifest.json").read_text())["single_copy"]
    assert sc["source"] == {"kind": "hub", "repo": "o/m", "revision": REV, "files": "Q/*.gguf"}  # fmt: skip
    assert {n: s["sha256"] for n, s in sc["shards"].items()} == box.before


def test_a_download_that_is_not_what_was_published_is_refused(box, hub, monkeypatch):
    hub.sha[box.first.name] = "0" * 64
    with pytest.raises(Refused, match="published as 0000"):
        _call(monkeypatch, *_hub_args(box, hub))
    assert not list(box.spool.iterdir())


def test_a_branch_is_not_a_revision(box, hub, monkeypatch):
    args = _hub_args(box, hub)
    args[args.index(REV)] = "main"
    with pytest.raises(Refused, match="not a commit"):
        _call(monkeypatch, *args)


# ── converting a model on disk ───────────────────────────────────────


@pytest.fixture
def two_copies(box, monkeypatch):
    """The toy with its complete pack, as --pack-experts leaves them; box.root/original is a third copy to test by."""
    shutil.copytree(box.src, box.root / "original")
    box.pack.mkdir()
    plan = single_copy.Plan([_shard(p) for p in sorted(box.src.iterdir())])
    layers = {
        str(n): expert_pack.pack_layer(box.exe, box.pack, n, plan.entries(n, box.src), 24, 2, 3)
        for n in plan.layers
    }  # fmt: skip
    m = {"model": str(box.src), "format": 3, "layers": layers}
    expert_pack.write_manifest(box.pack / "manifest.json", m)
    return box


def test_a_convert_without_free_only_says_what_it_would_do(
    two_copies, monkeypatch, capsys
):
    box, pack = two_copies, _digests(two_copies.pack)
    _call(monkeypatch, *_convert_args(box))
    out = capsys.readouterr().out
    assert str(box.first) in out and "nothing was verified, written or deleted" in out
    assert _digests(box.src) == box.before and _digests(box.pack) == pack
    assert not box.trunk.exists()


def test_a_convert_deletes_the_shards_once_all_is_verified(two_copies, monkeypatch):
    box = two_copies
    _call(monkeypatch, *_convert_args(box, "--free"))
    assert list(box.src.iterdir()) == []
    _assert_replaced(box, box.before)
    _call(monkeypatch, "check", "--pack", box.pack)


def test_a_convert_refuses_when_one_layer_does_not_verify(two_copies, monkeypatch):
    """The LAST layer, damaged: no shard goes, not even those whose own layers are good."""
    box = two_copies
    path = box.pack / "blk.3.pack"
    b = bytearray(path.read_bytes())
    b[-4096 + 20] ^= 1
    path.write_bytes(b)
    with pytest.raises(SystemExit, match="layer 3: moe_pack --verify refused"):
        _call(monkeypatch, *_convert_args(box, "--free"))
    assert _digests(box.src) == box.before


def test_a_convert_needs_every_layer(two_copies, monkeypatch):
    (two_copies.pack / "blk.2.pack").unlink()
    with pytest.raises(Refused, match=r"no pack for layers \[2\]"):
        _call(monkeypatch, *_convert_args(two_copies, "--free"))
    assert _digests(two_copies.src) == two_copies.before


def test_a_convert_refuses_links(two_copies, monkeypatch):
    os.link(two_copies.first, two_copies.root / "elsewhere")
    with pytest.raises(Refused, match="a link; deleting it would free nothing"):
        _call(monkeypatch, *_convert_args(two_copies, "--free"))


def test_a_convert_checks_the_repository_it_names(two_copies, hub, monkeypatch):
    """Rebuilding by download is only possible if the repository has these very bytes."""
    box = two_copies
    hub.sha[box.first.name] = "0" * 64
    args = ["convert", "--model", box.first, "--repo", "o/m", "--revision", REV, "--files", "Q/*.gguf",
            "--hub-url", hub.url, "--pack", box.pack, "--trunk", box.trunk, "--threads", 2, "--free"]  # fmt: skip
    with pytest.raises(Refused, match="published as 0000"):
        _call(monkeypatch, *args)
    assert _digests(box.src) == box.before


def test_a_convert_cut_off_at_any_step_loses_nothing_and_resumes(
    two_copies, monkeypatch
):
    box = two_copies
    shutil.copytree(box.pack, box.root / "packed")

    def fresh():
        for d in (box.pack, box.trunk, box.src):
            shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(box.root / "packed", box.pack)
        shutil.copytree(box.root / "original", box.src)

    args = _convert_args(box, "--free")
    released = single_copy.Run.release

    def only_when_all_are_replaced(self, name):
        _assert_replaced(box, box.before)
        released(self, name)

    monkeypatch.setattr(single_copy.Run, "release", only_when_all_are_replaced)
    assert _every_cut(box, monkeypatch, args, box.src, fresh) > 15


# ── and back: unpack ─────────────────────────────────────────────────


@pytest.fixture
def packed(box, monkeypatch):
    """The toy in single copy; box.src stays as the original to compare with."""
    _call(monkeypatch, *_pack_args(box))
    box.out = box.root / "out"
    return box


def _unpack_args(box, *more) -> list:
    return ["unpack", "--pack", box.pack, "--trunk", box.trunk, "--out", box.out, "--threads", 2, *more]  # fmt: skip


def _ggufs(d: Path) -> dict:
    return {n: h for n, h in _digests(d).items() if n.endswith(".gguf")}


def _copy_block(box) -> dict:
    return json.loads((box.pack / "manifest.json").read_text())["single_copy"]


def _assert_nothing_lost(box) -> None:
    """Every shard is whole in the out directory, or its trunk part and every pack it needs are the verified ones."""
    whole = {n for n, h in _ggufs(box.out).items() if box.before[n] == h}
    plan = single_copy.Plan([_shard(p) for p in sorted(box.src.iterdir())])
    _assert_replaced(box, [n for n in plan.shards if n not in whole])


def test_unpack_writes_the_original_shards_and_deletes_nothing(packed, monkeypatch):
    box, pack, trunk = packed, _digests(packed.pack), _digests(packed.trunk)
    _call(monkeypatch, *_unpack_args(box))
    assert _digests(box.out) == box.before
    after = _digests(box.pack)
    assert {n for n in pack if pack[n] != after[n]} == {"manifest.json"}
    assert _digests(box.trunk) == trunk
    assert _copy_block(box)["only_copy"] is False  # the pack's claim is given up
    _call(monkeypatch, "check", "--pack", box.pack)
    # with the GGUF gone again the claim would be wrong, and check says so
    (box.out / box.first.name).unlink()
    with pytest.raises(Refused, match=box.first.name):
        _call(monkeypatch, "check", "--pack", box.pack)


@pytest.mark.parametrize("two_steps", [False, True])
def test_unpack_free_leaves_an_ordinary_gguf_that_packs_again(
    packed, monkeypatch, two_steps
):
    box = packed
    if two_steps:  # first the copy, later the word to delete the pack
        _call(monkeypatch, *_unpack_args(box))
    _call(monkeypatch, *_unpack_args(box, "--free"))
    assert _ggufs(box.out) == box.before
    assert [p.name for p in box.pack.iterdir()] == ["single_copy.lock"]
    assert not list(box.trunk.iterdir())
    record = json.loads((box.out / single_copy.UNPACKED).read_text())
    assert record["source"] == {"kind": "unpublished", "note": "a toy"}
    assert {n: s["sha256"] for n, s in record["shards"].items()} == box.before
    _call(monkeypatch, *_unpack_args(box, "--free"))  # done already, and says so
    args = _pack_args(box)
    args[2] = box.out / box.first.name
    _call(monkeypatch, *args)
    _assert_replaced(box, box.before)


def test_unpack_free_deletes_a_file_after_every_shard_that_needs_it(
    packed, monkeypatch
):
    """Layer 1 lies in shards 1 and 2, layer 3 in 2 and 3; shard 2 holds experts of three layers."""
    box, seen = packed, []
    unlink = Path.unlink

    def watch(self, **k):
        if self.suffix in (".pack", ".gguf"):
            seen.append((self.name, sorted(n[4:9] for n in _ggufs(box.out))))
        unlink(self, **k)

    monkeypatch.setattr(Path, "unlink", watch)
    _call(monkeypatch, *_unpack_args(box, "--free"))
    one, two, three = ["00001"], ["00001", "00002"], ["00001", "00002", "00003"]
    name = "toy-{}-of-00003.gguf".format
    assert sorted(seen) == [
        ("blk.0.pack", one),
        ("blk.1.pack", two),
        ("blk.2.pack", two),
        ("blk.3.pack", three),
        (name("00001"), one),
        (name("00002"), two),
        (name("00003"), three),
    ]


@pytest.mark.parametrize("more", [(), ("--free",)])
def test_an_unpack_cut_off_at_any_step_loses_nothing_and_resumes(
    packed, monkeypatch, more
):
    box, saved = packed, packed.root / "saved"
    for d in ("pack", "trunk"):
        shutil.copytree(box.root / d, saved / d)
    args = _unpack_args(box, *more)
    with monkeypatch.context() as m:
        log = _cut_at(m, None, False)
        _call(m, *args)
    assert len(log) >= (20 if more else 8)
    for n in range(len(log)):
        for after in (False, True):
            for d in (box.pack, box.trunk, box.out):
                shutil.rmtree(d, ignore_errors=True)
            for d in ("pack", "trunk"):
                shutil.copytree(saved / d, box.root / d)
            with monkeypatch.context() as m:
                _cut_at(m, n, after)
                with pytest.raises(Cut):
                    _call(m, *args)
            _assert_nothing_lost(box)
            _call(monkeypatch, *args)
            assert _ggufs(box.out) == box.before
            assert not list(box.out.glob("*.part"))
            left = {p.name for d in (box.pack, box.trunk) for p in d.iterdir()}
            assert (left == {"single_copy.lock"}) == bool(more)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="Linux only")
def test_the_encoder_ends_with_the_run_that_started_it(tmp_path, encoder):
    """kill -9 on the run left moe_pack writing into the very file the next run wrote and stamped."""
    os.mkfifo(tmp_path / "part")
    cmd = [str(encoder), "--unpack", "x.pack", "0", "1", "34", "1", "1", "3", str(tmp_path / "part"), "0", "1", "34"]  # fmt: skip
    run = subprocess.Popen(
        [sys.executable, "-c", f"import subprocess; p = subprocess.Popen({cmd!r}); print(p.pid, flush=True); p.wait()"],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    pid = int(run.stdout.readline())

    def alive() -> bool:
        try:
            return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"  # fmt: skip
        except OSError:
            return False

    time.sleep(0.3)
    assert alive()
    run.kill()
    run.wait()
    until = time.monotonic() + 5
    while alive() and time.monotonic() < until:
        time.sleep(0.02)
    left = alive()
    if left:
        os.kill(pid, 9)
    assert not left


def _flip(path: Path, at: int) -> None:
    b = bytearray(path.read_bytes())
    b[at] ^= 0x10
    path.write_bytes(b)


@pytest.mark.parametrize("what", ["pack", "trunk", "header"])
def test_an_unpack_refuses_a_shard_that_is_not_the_recorded_one(
    packed, monkeypatch, what
):
    """A damaged part of the third shard's: the others are rebuilt, that one is refused by name and keeps its files."""
    box, third = packed, "toy-00003-of-00003.gguf"
    path = {
        "pack": box.pack / "blk.3.pack",
        "trunk": box.trunk / third,
        "header": box.pack / "source_headers" / f"{third}.header",
    }[what]
    if what == "pack":  # the up weight's first piece: the other two lie in shard 2
        at = struct.unpack_from("<Q", path.read_bytes(), 8192 + 4 * 16)[0] + 200
    else:
        at = path.stat().st_size - 40 if what == "trunk" else 35
    _flip(path, at)
    with pytest.raises(SystemExit, match=third):
        _call(monkeypatch, *_unpack_args(box, "--free"))
    # a header is small and read first: with one damaged nothing starts
    done = set() if what == "header" else set(box.before) - {third}
    assert set(_ggufs(box.out) if box.out.exists() else ()) == done
    assert (box.pack / "blk.3.pack").exists() and (box.trunk / third).exists()
    _flip(path, at)  # mended: the same command goes on
    _call(monkeypatch, *_unpack_args(box, "--free"))
    assert _ggufs(box.out) == box.before


def test_an_unpack_that_lacks_a_file_is_refused_before_it_writes(packed, monkeypatch):
    (packed.pack / "blk.3.pack").unlink()
    with pytest.raises(Refused, match=r"blk\.3\.pack"):
        _call(monkeypatch, *_unpack_args(packed, "--free"))
    assert not list(packed.out.glob("*")) and (packed.pack / "blk.0.pack").exists()


def test_an_unpack_does_not_write_over_a_file_it_did_not_make(packed, monkeypatch):
    box = packed
    box.out.mkdir()
    (box.out / box.first.name).write_bytes(b"mine")
    with pytest.raises(Refused, match="not written over"):
        _call(monkeypatch, *_unpack_args(box, "--free"))
    assert (box.out / box.first.name).read_bytes() == b"mine"
    assert (box.pack / "blk.0.pack").exists()


def test_a_rebuilt_shard_that_changed_keeps_the_pack(packed, monkeypatch):
    """Verified, recorded, then changed before its pack goes: nothing goes."""
    box, drop = packed, single_copy.Unpack.drop
    pack = _digests(box.pack)

    def swap(self):
        path = box.out / box.first.name
        if path.exists():
            os.utime(path, ns=(1, 1))
        drop(self)

    monkeypatch.setattr(single_copy.Unpack, "drop", swap)
    with pytest.raises(Refused, match="gone or changed since it was verified"):
        _call(monkeypatch, *_unpack_args(box, "--free"))
    assert set(_digests(box.pack)) == set(pack)
    assert (box.trunk / box.first.name).exists()


def test_a_half_unpacked_copy_is_taken_up_by_the_same_unpack_only(packed, monkeypatch):
    box, rebuild = packed, single_copy.Unpack.rebuild

    def once(self, name):
        if name != box.first.name:
            raise Cut
        rebuild(self, name)

    with monkeypatch.context() as m:
        m.setattr(single_copy.Unpack, "rebuild", once)
        with pytest.raises(Cut):
            _call(m, *_unpack_args(box, "--free"))
    assert not (box.pack / "blk.0.pack").exists()
    assert _copy_block(box)["only_copy"] is True
    with pytest.raises(Refused, match="unpacked into"):
        _call(monkeypatch, *_pack_args(box))
    with pytest.raises(Refused, match="unpacked into"):
        _call(monkeypatch, "check", "--pack", box.pack)
    args = _unpack_args(box, "--free")
    args[args.index(box.out)] = box.root / "elsewhere"
    with pytest.raises(Refused, match="unpacked into"):
        _call(monkeypatch, *args)
    _call(monkeypatch, *_unpack_args(box, "--free"))
    assert _ggufs(box.out) == box.before


def test_an_unpack_that_freed_nothing_can_start_again_elsewhere(packed, monkeypatch):
    box = packed
    _call(monkeypatch, *_unpack_args(box))
    shutil.rmtree(box.out)
    box.out = box.root / "elsewhere"
    with monkeypatch.context() as m:
        m.setattr(single_copy.Unpack, "rebuild", lambda self, name: (_ for _ in ()).throw(Cut()))  # fmt: skip
        with pytest.raises(Cut):
            _call(m, *_unpack_args(box))
    assert _copy_block(box)["only_copy"] is True  # the first GGUF is gone
    _call(monkeypatch, *_unpack_args(box))
    assert _ggufs(box.out) == box.before


def test_a_copy_that_was_not_finished_leaves_the_single_copy_as_it_was(
    packed, monkeypatch
):
    """Cut off without --free: the pack is whole, says it is the only copy, and check takes it."""
    box = packed
    with monkeypatch.context() as m:
        m.setattr(single_copy.Unpack, "rebuild", lambda self, name: (_ for _ in ()).throw(Cut()))  # fmt: skip
        with pytest.raises(Cut):
            _call(m, *_unpack_args(box))
    assert _copy_block(box)["only_copy"] is True
    _call(monkeypatch, "check", "--pack", box.pack)


@pytest.mark.parametrize("two_steps", [False, True])
def test_an_unpack_free_refuses_links(packed, monkeypatch, two_steps):
    os.link(packed.pack / "blk.0.pack", packed.root / "elsewhere")
    if two_steps:
        _call(monkeypatch, *_unpack_args(packed))
    with pytest.raises(Refused, match="a link; deleting it would free nothing"):
        _call(monkeypatch, *_unpack_args(packed, "--free"))
    assert (packed.pack / "blk.0.pack").exists()


def test_an_unpack_waits_for_no_other_run(packed, monkeypatch):
    with single_copy.alone(packed.pack):
        with pytest.raises(Refused, match="another --single-copy run is on it"):
            _call(monkeypatch, *_unpack_args(packed, "--free"))


def test_an_unfinished_single_copy_is_not_unpacked(box, monkeypatch):
    box.out = box.root / "out"
    with monkeypatch.context() as m:
        m.setattr(single_copy.Run, "do_trunk", lambda self, name: (_ for _ in ()).throw(Cut()))  # fmt: skip
        with pytest.raises(Cut):
            _call(m, *_pack_args(box))
    with pytest.raises(Refused, match="not a finished single copy"):
        _call(monkeypatch, *_unpack_args(box, "--free"))


def test_two_copies_become_one_again_with_convert(packed, monkeypatch):
    box = packed
    _call(monkeypatch, *_unpack_args(box))
    args = _convert_args(box, "--free")
    args[2] = box.out / box.first.name
    verified, verify = [], expert_pack.verify_layer
    monkeypatch.setattr(expert_pack, "verify_layer", lambda *a: verified.append(a[2]) or verify(*a))  # fmt: skip
    _call(monkeypatch, *args)
    assert sorted(verified) == [0, 1, 2, 3]  # again, before the GGUF goes
    assert not _ggufs(box.out)
    assert _copy_block(box)["only_copy"] is True
    _assert_replaced(box, box.before)


def test_an_unpack_names_the_trunk_it_would_delete(packed, monkeypatch):
    """A copied pack directory still records the first one's trunk: --free must not reach it."""
    shutil.copytree(packed.trunk, packed.root / "trunk2")
    args = _unpack_args(packed, "--free")
    args[args.index(packed.trunk)] = packed.root / "trunk2"
    with pytest.raises(Refused, match="its trunk is .*, not .*trunk2"):
        _call(monkeypatch, *args)


def test_an_unpack_plan_counts_the_disk_and_writes_nothing(packed, monkeypatch, capsys):
    box = packed
    before = _digests(box.pack), _digests(box.trunk)
    for more in ((), ("--free",)):
        _call(monkeypatch, *_unpack_args(box, "--plan", *more))
        assert "peak" in capsys.readouterr().out
    assert before == (_digests(box.pack), _digests(box.trunk))
    assert not box.out.exists()
    size = [(box.src / n).stat().st_size for n in sorted(box.before)]
    part = [(box.trunk / n).stat().st_size for n in sorted(box.before)]
    blk = [(box.pack / f"blk.{n}.pack").stat().st_size for n in range(4)]
    for free in (False, True):
        run = single_copy.Unpack(box.pack, box.trunk, box.out, free, 2)
        run.load()
        run.read_headers()
        one, two, three = run.steps()
        assert one[1:] == (size[0], 0, 0)
        assert two[1] == sum(size[:2]) and three[1] == sum(size)
        assert two[2:] == ((-blk[0], -part[0]) if free else (0, 0))
        assert three[2:] == ((-sum(blk[:3]), -sum(part[:2])) if free else (0, 0))


def test_an_unpack_without_room_is_refused_before_it_writes(packed, monkeypatch):
    real = os.statvfs
    monkeypatch.setattr(os, "statvfs", lambda p: SimpleNamespace(f_bavail=1, f_frsize=real(p).f_frsize))  # fmt: skip
    with pytest.raises(Refused, match="GB more are needed"):
        _call(monkeypatch, *_unpack_args(packed, "--free"))
    assert not list(packed.out.iterdir())


# ── a shard goes only when unpack would write it again ───────────────


def test_padding_that_is_zero_comes_back(box, monkeypatch):
    """With an alignment of 8,192 bytes, 6,144 no tensor claims follow every expert tensor."""
    shutil.rmtree(box.src)
    make_model(box.src, align=8192)
    box.before, box.out = _digests(box.src), box.root / "out"
    _call(monkeypatch, *_pack_args(box))
    _call(monkeypatch, *_unpack_args(box, "--free"))
    assert _ggufs(box.out) == box.before


@pytest.mark.parametrize("convert", [False, True])
def test_a_shard_unpack_could_not_write_again_is_kept(box, monkeypatch, convert):
    """The same padding filled with x: no file but the shard has those bytes."""
    shutil.rmtree(box.src)
    make_model(box.src, align=8192, pad=b"x")
    before = _digests(box.src)
    args = _pack_args(box)
    if convert:
        args = _convert_args(box, "--free")
        box.pack.mkdir()
        plan = single_copy.Plan([_shard(p) for p in sorted(box.src.iterdir())])
        layers = {str(n): expert_pack.pack_layer(box.exe, box.pack, n, plan.entries(n, box.src), 24, 2, 3) for n in plan.layers}  # fmt: skip
        m = {"model": str(box.src), "format": 3, "layers": layers}
        expert_pack.write_manifest(box.pack / "manifest.json", m)
    with pytest.raises(Refused, match="could not be rebuilt"):
        _call(monkeypatch, *args)
    assert _digests(box.src) == before
    assert (box.src if convert else box.spool).joinpath(box.first.name).exists()
    assert ShardState.TRUNKED not in _states(box).values()


def test_a_shard_is_kept_when_its_saved_header_is_damaged(box, monkeypatch):
    release = single_copy.Run.release

    def damage(self, name):
        path = box.pack / "source_headers" / f"{name}.header"
        path.write_bytes(path.read_bytes() + b"x")
        release(self, name)

    monkeypatch.setattr(single_copy.Run, "release", damage)
    with pytest.raises(Refused, match="not the file that was verified"):
        _call(monkeypatch, *_pack_args(box))
    assert (box.spool / box.first.name).exists()


def test_a_header_is_whole_only_with_its_padding(box):
    """A first read that ended in the padding before the data was kept as the whole header."""
    b, size = box.first.read_bytes(), box.first.stat().st_size
    start = single_copy.parse_header("x", size, b).data_start
    assert b[start - 1] == 0  # there is padding here
    with pytest.raises(single_copy._Short):
        single_copy.parse_header("x", size, b[: start - 1])


# ── a trunk in other types beside the same pack ──────────────────────

DEV = LLMVP.parent / "dev" / "moe_stream"


def _tool(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: llama-quantize's place taken: every tensor to F16, its bytes the first half of what they were
QUANTIZE = """#!{python}
import struct, sys
from pathlib import Path
sys.path[:0] = [{llmvp!r}, {requant!r}]
import make_trunk as M
source, dest = Path(sys.argv[-4]), Path(sys.argv[-3])
h = M.header(source)
if M.ELIDED_NAMES.encode() in h.kv:
    sys.exit("a trunk")
M.write(dest, h.kv_count, h.kv, [(t.info[:-4] + struct.pack("<I", 1), t.ne[0] * 2, source, t.offset) for t in h.tensors])
"""


@pytest.fixture
def kimi(box, monkeypatch):
    """A single copy in Kimi's order, whose whole GGUF is gone but for the test's own ``original``."""
    shutil.rmtree(box.src)
    make_model(box.src, dense_last=True)
    box.before, box.out = _digests(box.src), box.root / "out"
    _call(monkeypatch, *_pack_args(box))
    box.src = box.src.rename(box.root / "original")
    box.work, box.bin = box.root / "work", box.root / "bin"
    box.bin.mkdir()
    tool = box.bin / "llama-quantize"
    tool.write_text(
        QUANTIZE.format(
            python=sys.executable, llmvp=str(LLMVP), requant=str(DEV / "requant")
        )
    )
    tool.chmod(0o755)
    (box.root / "types").write_text(".*=f16\n")
    box.variant = box.work / "f16"
    return box


def _make_trunk(box, monkeypatch, *more) -> None:
    mod = _tool(DEV / "requant" / "make_trunk.py")
    args = ["--pack", box.pack, "--work", box.work, "--name", "f16", "--types", box.root / "types",
            "--base", "F16", "--bin", box.bin, *more]  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["make_trunk.py", *map(str, args)])
    mod.main()


def _variants(box) -> dict:
    return json.loads((box.pack / "manifest.json").read_text()).get("variants", {})


def test_shards_without_an_always_on_tensor_come_back(kimi, monkeypatch):
    """Kimi's first 30 shards of 33: their trunk parts hold metadata only."""
    _call(monkeypatch, *_unpack_args(kimi, "--free"))
    assert _ggufs(kimi.out) == kimi.before


def test_a_variant_trunk_is_made_from_a_single_copy(kimi, monkeypatch):
    """No whole GGUF is on the machine: the always-on tensors come from the copy's own trunk."""
    box, trunk = kimi, _digests(kimi.trunk)
    _make_trunk(box, monkeypatch)
    assert _digests(box.trunk) == trunk
    for name in box.before:
        old, new = _read(box.trunk / name), _read(box.variant / name)
        assert old[0] == new[0]  # the metadata, and the pack's heads in it
        assert [t[0] for t in old[1]] == [t[0] for t in new[1]]
    shard, body = "toy-00003-of-00003.gguf", {}
    for d in (box.trunk, box.variant):
        at = dict(_read(d / shard)[1])["output.weight"]
        body[d] = (d / shard).read_bytes()[at : at + 66]
    assert body[box.trunk] == body[box.variant]  # what the tool here writes
    # the pack's manifest knows it, by its files' sha256
    files = _variants(box)[str(box.variant)]["files"]
    assert {n: f["sha256"] for n, f in files.items()} == _digests(box.variant)


def test_a_variant_needs_a_source_or_a_single_copy(kimi, monkeypatch):
    m = json.loads((kimi.pack / "manifest.json").read_text())
    del m["single_copy"]
    expert_pack.write_manifest(kimi.pack / "manifest.json", m)
    with pytest.raises(Refused, match="--source"):
        _make_trunk(kimi, monkeypatch)
    assert not kimi.variant.exists()


def test_a_variant_made_from_a_whole_gguf_is_recorded_too(kimi, monkeypatch):
    _make_trunk(kimi, monkeypatch, "--source", kimi.src)
    assert list(_variants(kimi)) == [str(kimi.variant)]


def test_a_damaged_trunk_is_not_requantised(kimi, monkeypatch):
    path = kimi.trunk / "toy-00003-of-00003.gguf"
    os.utime(path, ns=(1, 1))
    with pytest.raises(Refused, match="not the file that was verified"):
        _make_trunk(kimi, monkeypatch)


def test_unpack_free_keeps_a_pack_that_a_variant_needs(kimi, monkeypatch, capsys):
    box = kimi
    _make_trunk(box, monkeypatch)
    pack = _digests(box.pack)
    with pytest.raises(Refused, match=str(box.variant)):
        _call(monkeypatch, *_unpack_args(box, "--free"))
    assert _digests(box.pack) == pack and not box.out.exists()
    _call(monkeypatch, *_unpack_args(box, "--free", "--plan"))  # a plan may be read
    assert str(box.variant) in capsys.readouterr().out
    _call(monkeypatch, *_unpack_args(box))  # deletes nothing: nothing to refuse
    capsys.readouterr()
    _call(monkeypatch, *_unpack_args(box, "--free", "--and-variants"))
    assert f"{box.variant}: will hold no model" in capsys.readouterr().out
    assert _ggufs(box.out) == box.before
    record = json.loads((box.out / single_copy.UNPACKED).read_text())
    assert record["variants_without_a_pack"] == [str(box.variant)]
    assert _ggufs(box.variant)  # its own files are not touched


def test_a_variant_made_earlier_is_recorded_and_a_deleted_one_forgotten(
    kimi, monkeypatch
):
    box = kimi
    _make_trunk(box, monkeypatch)
    there = ["--pack", box.pack, "--variant", box.variant]
    with pytest.raises(Refused, match="still there"):
        _call(monkeypatch, "forget", *there)
    moved = box.variant.rename(box.root / "moved")
    # not at its place: perhaps deleted, perhaps on a drive that is not mounted. It is asked about, not assumed
    with pytest.raises(Refused, match="forget"):
        _call(monkeypatch, *_unpack_args(box, "--free"))
    _call(monkeypatch, "forget", *there)
    assert _variants(box) == {}
    with pytest.raises(Refused, match="no such variant"):
        _call(monkeypatch, "forget", *there)
    _call(monkeypatch, "record", "--pack", box.pack, "--variant", moved)
    assert list(_variants(box)) == [str(moved)]
    with pytest.raises(Refused, match="moved"):
        _call(monkeypatch, *_unpack_args(box, "--free"))


def test_only_a_trunk_of_this_pack_is_recorded(kimi, monkeypatch):
    box = kimi
    _make_trunk(box, monkeypatch)
    before = _variants(box)
    other, part = box.root / "other", "toy-00001-of-00003.gguf"
    shutil.copytree(box.variant, other)
    b = (other / part).read_bytes()
    head = struct.pack("<Q", single_copy.pack_head(box.pack / "blk.0.pack"))
    assert head in b
    (other / part).write_bytes(b.replace(head, b"another!"))
    args = ["record", "--pack", box.pack, "--variant"]
    with pytest.raises(Refused, match=r"blk\.0\.ffn_\w+_exps\.weight.*another pack"):
        _call(monkeypatch, *args, other)
    (other / part).unlink()  # a trunk that lacks a part cannot be loaded
    with pytest.raises(Refused, match="does not name"):
        _call(monkeypatch, *args, other)
    with pytest.raises(Refused, match="own trunk, not a variant"):
        _call(monkeypatch, *args, box.trunk)
    with pytest.raises(Refused, match="no trunk"):
        _call(monkeypatch, *args, box.root)
    assert _variants(box) == before


def test_check_reads_the_variants_too(kimi, monkeypatch):
    _make_trunk(kimi, monkeypatch)
    _call(monkeypatch, "check", "--pack", kimi.pack)
    path = kimi.variant / "toy-00003-of-00003.gguf"
    _flip(path, path.stat().st_size - 40)
    with pytest.raises(Refused, match=str(path)):
        _call(monkeypatch, "check", "--pack", kimi.pack)


def _split_variant(box, monkeypatch, trunk: Path) -> Path:
    whole = box.root / "whole"
    args = ["--pack", box.pack, "--trunk", trunk, "--out", whole, "--threads", 2]
    monkeypatch.setattr(sys, "argv", ["variant.py", *map(str, args)])
    _tool(DEV / "split" / "variant.py").main()
    return whole


def test_a_whole_gguf_of_the_variant_is_written_from_the_pack(kimi, monkeypatch):
    """What a split's member reads: the experts decoded at the source's places, the rest the variant trunk's."""
    box, last = kimi, "toy-00003-of-00003.gguf"
    _make_trunk(box, monkeypatch)
    pack = _digests(box.pack)
    whole = _split_variant(box, monkeypatch, box.variant)
    assert _digests(box.pack) == pack
    made = _ggufs(whole)
    assert {n for n in made if made[n] == box.before[n]} == set(box.before) - {last}
    assert (whole / "SHA256SUMS").read_text().splitlines() == [
        f"{h}  {n}" for n, h in sorted(made.items())
    ]
    plan = single_copy.Plan([_shard(p) for p in sorted(whole.glob("*.gguf"))])
    for n in plan.layers:  # the original's pack serves it
        expert_pack.verify_layer(box.exe, box.pack, n, plan.entries(n, whole), 2, 3)
    new, trunk = (dict(_read(d / last)[1]) for d in (whole, box.variant))
    for name, at in trunk.items():
        assert (whole / last).read_bytes()[new[name] :][:14] == (box.variant / last).read_bytes()[at:][:14]  # fmt: skip


@pytest.mark.parametrize("layer, weight, part", [(0, 0, 1), (3, 2, 3)])
def test_a_whole_variant_from_a_damaged_pack_takes_no_name(
    kimi, monkeypatch, layer, weight, part
):
    """Part 1 is the source's, and its sha256 tells. Part 3 has no sha256 to be held to: its pack file has."""
    _make_trunk(kimi, monkeypatch)
    path, name = kimi.pack / f"blk.{layer}.pack", f"toy-0000{part}-of-00003.gguf"
    at = struct.unpack_from("<Q", path.read_bytes(), 8192 + 2 * weight * 16)[0]
    _flip(path, at + 200)
    with pytest.raises(Refused, match=name):
        _split_variant(kimi, monkeypatch, kimi.variant)
    assert name not in _ggufs(kimi.root / "whole")


# ── the encoder's binary ─────────────────────────────────────────────


def test_two_sources_get_two_encoders(tmp_path, monkeypatch):
    """Two worktrees with different moe_pack.cpp shared one path, and a run could pick up the other's binary."""
    monkeypatch.setattr(expert_pack, "BUILD", tmp_path / "build")
    said = {}
    for one in ("a", "b"):
        here = tmp_path / one
        here.mkdir()
        (here / "moe_pack.cpp").write_text(f'#include <cstdio>\nint main() {{ puts("{one}"); }}\n')  # fmt: skip
        monkeypatch.setattr(expert_pack, "HERE", here)
        said[one] = expert_pack.build_encoder()
    for one, exe in said.items():
        assert subprocess.run([exe], capture_output=True, text=True).stdout == f"{one}\n"  # fmt: skip
    assert sorted(p.name for p in (tmp_path / "build").iterdir()) == sorted(p.name for p in said.values())  # fmt: skip
    # the same source again: the binary that is there, not a new one
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("compiled again"))  # fmt: skip
    assert expert_pack.build_encoder() == said["b"]


# ── the readers ──────────────────────────────────────────────────────


def test_check_names_a_damaged_file(box, monkeypatch):
    _call(monkeypatch, *_pack_args(box))
    _call(monkeypatch, "check", "--pack", box.pack)
    path = box.pack / "blk.2.pack"
    b = bytearray(path.read_bytes())
    b[-1] ^= 1  # padding: no decoder would notice
    path.write_bytes(b)
    header = box.pack / "source_headers" / f"{box.first.name}.header"
    header.write_bytes(header.read_bytes()[:-1] + b"x")
    with pytest.raises(Refused, match=r"blk\.2\.pack.*00001-of-00003\.gguf\.header"):
        _call(monkeypatch, "check", "--pack", box.pack)


def test_the_packer_does_not_pack_over_an_only_copy(box, monkeypatch):
    _call(monkeypatch, *_pack_args(box))
    pack = _digests(box.pack)
    monkeypatch.setattr(expert_pack, "tensors", lambda model: {0: []})
    monkeypatch.setattr(
        sys, "argv", ["expert_pack", "--model", str(box.src), "--out", str(box.pack)]
    )
    with pytest.raises(SystemExit, match="only copy of its experts"):
        expert_pack.main()
    assert _digests(box.pack) == pack


def test_a_trunk_is_not_a_source(box, monkeypatch):
    _call(monkeypatch, *_pack_args(box))
    args = _pack_args(box)
    args[2] = box.trunk / box.first.name
    args[args.index(box.trunk)] = box.root / "trunk2"
    args[args.index(box.pack)] = box.root / "pack2"
    with pytest.raises(Refused, match="already a trunk"):
        _call(monkeypatch, *args)


@pytest.mark.parametrize(
    "stream, env, lacks",
    [
        (True, {}, "model.ouro_env.LLAMA_MOE_STREAM_PACKED"),
        (False, {"LLAMA_MOE_STREAM_PACKED": "/p"}, "model.moe_stream: true"),
        (True, {"LLAMA_MOE_STREAM_PACKED": "/p"}, None),
    ],
)
def test_a_config_that_serves_a_trunk_without_its_pack_is_refused(
    box, monkeypatch, stream, env, lacks
):
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    _call(monkeypatch, *_pack_args(box))
    # any part of the set is found out, whichever holds the experts
    trunk = box.trunk / box.first.name
    assert gguf_sizes.trunk_part(str(trunk)) == str(trunk)
    assert gguf_sizes.trunk_part(str(box.first)) is None
    model = SimpleNamespace(name="toy", path=trunk, moe_stream=stream, ouro_env=env)
    backend = SimpleNamespace(config=SimpleNamespace(model=model))
    refuse = LlamaCppBackend._refuse_a_trunk_without_its_pack
    if lacks is None:
        return refuse(backend)
    with pytest.raises(ValueError, match="is a trunk") as said:
        refuse(backend)
    assert str(said.value).endswith(f"the config lacks {lacks}")
    model.path = box.first
    refuse(backend)  # the same config on an ordinary GGUF


def test_a_layer_of_896_experts_fits_its_head(tmp_path, encoder):
    """Kimi K3.1 Pro's count: the index alone takes 86,016 bytes, and the head was a fixed 65,536, so the encoder
    packed the whole layer and then refused to write it."""
    rng = random.Random(1)
    src = tmp_path / "w.bin"
    src.write_bytes(b"".join(b"x" + rng.randbytes(16) for _ in range(8 * 896 * 3)))
    ts = [
        (f"blk.4.ffn_{w}_exps.weight", str(src), i * 896 * 136, 136, 896, i > 0, 34)
        for i, w in enumerate(("down", "gate", "up"))
    ]
    ts = [(*t[:5], int(t[5]), t[6]) for t in ts]
    expert_pack.pack_layer(encoder, tmp_path, 4, ts, 24, 2, 3)
    assert expert_pack.verify_layer(encoder, tmp_path, 4, ts, 2, 3)["head"] == 94208
    index = struct.unpack_from("<Q", (tmp_path / "blk.4.pack").read_bytes(), 8192)
    assert index == (94208,)
