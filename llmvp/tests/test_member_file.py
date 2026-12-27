"""onboarding/member_file.py and the identity behind it (2026-12-26): a split's member runs from a file of its own experts,
its primary from a trunk and a pack.

What is pinned: the model's fingerprint is one value whether this machine holds the whole GGUF, a single copy or the
member file; the file holds exactly the experts the placement says, as the whole GGUF has them, whichever source it
was written from; and another model, another placement or a damaged pack is refused by name before a file takes its name. The
tree's own reading of the file is held to this writer by its tools/split-member/test-moe-member-file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import shutil
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LLMVP = Path(__file__).resolve().parents[1]
DEV = LLMVP.parent / "dev" / "moe_stream"

from conftest import N_EXPERT, make_toy_moe, split_raw  # noqa: E402

from core import config as C  # noqa: E402
from inference import gguf_sizes, split_link, split_placement  # noqa: E402
from inference.split_wire import Check  # noqa: E402
from onboarding import expert_pack, single_copy  # noqa: E402
from onboarding.gguf_geometry import read_kv, read_table  # noqa: E402
from onboarding.single_copy import Refused  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None, reason="the decoder needs g++"
)
SLAB = 4352  # one expert's bytes in a tensor: 256 columns of 32 weights in MXFP4
KEYS = {"embedding_length": 32, "expert_count": N_EXPERT, "expert_used_count": 2}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tool():
    yield _load("member_file_placement_tool", DEV / "split" / "placement.py")
    sys.modules.pop("member_file_placement_tool", None)


def _call(monkeypatch, module, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["tool", *map(str, argv)])
    module.main()


@pytest.fixture
def toy(tmp_path, monkeypatch, encoder, tool):
    """A model as a whole GGUF (``first``) and as a single copy (``trunk``, ``pack``), and a placement with a file of 5 experts a layer."""
    monkeypatch.setattr(expert_pack, "build_encoder", lambda: encoder)
    first = make_toy_moe(tmp_path / "whole", keys=KEYS)
    box = SimpleNamespace(root=tmp_path, first=first, tool=tool, pack=tmp_path / "pack", trunk=tmp_path / "trunk")  # fmt: skip
    _call(monkeypatch, single_copy, "pack", "--model", first, "--unpublished", "a toy", "--threads", 2,
          "--pack", box.pack, "--trunk", box.trunk, "--spool", tmp_path / "spool")  # fmt: skip
    box.trunk_first = box.trunk / first.name
    model = tool.read_model(first)
    box.fp = tool.fingerprint(model)
    held = {0: [1, 6], 1: [0, 7], 2: [2, 3], 3: [4, 5]}
    follow = {b: [float((e * 5 + b) % 8) for e in range(N_EXPERT)] for b in held}
    cost = model.expert_bytes()
    box.doc = tool.document(model, box.fp, held, cost, 8 * 3 * SLAB, {}, follow)
    box.with_file = tool.with_file(box.doc, 20 * 3 * SLAB)
    box.placement = tmp_path / "placement.json"
    box.placement.write_text(tool.dumps(box.with_file))
    return box


def _write(box, monkeypatch, *source, placement=None) -> Path:
    from onboarding import member_file

    out = box.root / f"member{len(list(box.root.glob('member*')))}"
    _call(monkeypatch, member_file, "--placement", placement or box.placement, "--out", out, "--threads", 2, *source)  # fmt: skip
    (path,) = out.iterdir()  # and nothing half written beside it
    return path


def _from_pack(box) -> tuple:
    return "--pack", box.pack, "--trunk", box.trunk


# ── one identity ─────────────────────────────────────────────────────


def test_a_single_copy_has_the_whole_models_fingerprint(toy):
    whole = split_placement.model_fingerprint(toy.first)
    assert whole == toy.fp
    assert split_placement.model_fingerprint(toy.trunk_first, toy.pack) == whole
    trunk = toy.tool.read_model(toy.trunk_first)
    assert toy.tool.fingerprint(trunk, toy.pack) == whole
    # and what a placement is made with reads the same off a trunk
    assert trunk.expert_bytes() == toy.tool.read_model(toy.first).expert_bytes()
    assert trunk.expert_width == 32


def test_a_trunk_without_its_pack_has_no_fingerprint(toy):
    with pytest.raises(ValueError, match="is a trunk"):
        split_placement.model_fingerprint(toy.trunk_first)
    with pytest.raises(ValueError, match="is a trunk"):
        toy.tool.fingerprint(toy.tool.read_model(toy.trunk_first))


@pytest.mark.parametrize("what", ["missing", "another layer's", "a changed head"])
def test_a_pack_that_is_not_the_trunks_has_no_fingerprint(toy, what):
    path = toy.pack / "blk.2.pack"
    if what == "missing":
        path.unlink()
    elif what == "another layer's":
        shutil.copy(toy.pack / "blk.1.pack", path)
    else:
        b = bytearray(path.read_bytes())
        b[8192] ^= 1
        path.write_bytes(b)
    with pytest.raises(ValueError, match=r"blk\.2\.pack.*(missing|not the pack)"):
        split_placement.model_fingerprint(toy.trunk_first, toy.pack)


def test_a_trunks_experts_are_counted_as_the_whole_models(toy):
    assert gguf_sizes.expert_geometry(str(toy.trunk_first)) == gguf_sizes.expert_geometry(str(toy.first))  # fmt: skip


def test_an_experts_width_is_its_weights_not_its_biases(toy):
    model = toy.tool.read_model(toy.first)
    t = model.tensors["blk.0.ffn_down_exps.weight"]
    bias = dataclasses.replace(t, name="blk.0.ffn_down_exps.bias", dims=(256, N_EXPERT))
    model.tensors[bias.name] = bias
    assert model.expert_width == 32


# ── what the file holds is the placement's to say ────────────────────


def test_a_file_holds_the_set_and_then_the_next_ranked(toy):
    (f,) = toy.with_file["files"]
    assert f["experts"] == 20 and f["bytes"] == 20 * 3 * SLAB
    for b, held in toy.doc["members"][0]["layers"].items():
        misses = toy.doc["follow"]["misses"][b]
        more = [e for e in f["layers"][b] if e not in held]
        assert set(held) <= set(f["layers"][b])
        left = [e for e in range(N_EXPERT) if e not in f["layers"][b]]
        assert min(misses[e] for e in more) >= max(misses[e] for e in left)
    # another file is another placement; the set and everything else stays
    assert toy.with_file["hash"] != toy.doc["hash"]
    assert toy.with_file["members"] == toy.doc["members"]
    assert toy.tool.verify(toy.with_file) == [] == toy.tool.verify(toy.doc)
    with pytest.raises(ValueError, match="does not hold the member's own set"):
        toy.tool.with_file(toy.doc, 7 * 3 * SLAB)


def test_experts_never_missed_are_dealt_out_evenly(toy):
    doc = {**toy.doc, "follow": {"misses": {b: [0.0] * N_EXPERT for b in "0123"}}}
    (f,) = toy.tool.with_file(doc, 16 * 3 * SLAB)["files"]
    assert [len(v) for v in f["layers"].values()] == [4, 4, 4, 4]


def test_the_boots_reading_is_the_tools(toy):
    p = split_placement.read_placement(toy.placement)
    assert (p.hash, p.member_experts, p.file_experts) == (toy.with_file["hash"], (8,), (20,))  # fmt: skip
    bare = toy.root / "bare.json"
    bare.write_text(toy.tool.dumps(toy.doc))
    assert split_placement.read_placement(bare).file_experts is None


def test_a_file_section_that_was_edited_is_refused(toy):
    doc = json.loads(toy.placement.read_text())
    doc["files"][0]["layers"]["0"].pop()
    toy.placement.write_text(json.dumps(doc))
    with pytest.raises(split_placement.PlacementHashWrong):
        split_placement.read_placement(toy.placement)
    assert toy.tool.verify(doc)


def test_a_file_without_the_members_own_expert_is_refused(toy):
    doc = json.loads(toy.placement.read_text())
    layers = doc["files"][0]["layers"]
    layers["1"] = [e for e in layers["1"] if e != 7]
    parts = (doc["mode"], doc["budget"]["bytes"], [doc["members"][0]["layers"]])
    doc["hash"] = toy.tool.placement_hash(toy.fp, *parts, [layers])
    toy.placement.write_text(json.dumps(doc))
    with pytest.raises(split_placement.PlacementUnreadable, match="layer 1, expert 7"):
        split_placement.read_placement(toy.placement)
    assert any("expert 7 is not in its file" in e for e in toy.tool.verify(doc))


# ── the file ─────────────────────────────────────────────────────────


def test_the_file_is_the_same_from_a_whole_gguf_and_from_a_single_copy(
    toy, monkeypatch
):
    whole = _write(toy, monkeypatch, "--model", toy.first)
    single = _write(toy, monkeypatch, *_from_pack(toy))
    assert whole.name == single.name and whole.name.endswith(".member.gguf")
    assert whole.read_bytes() == single.read_bytes()

    kv, table = read_table(str(whole))
    body = whole.read_bytes()
    want = {}
    for part in gguf_sizes.split_parts(str(toy.first)):
        for name, _, dims, at in read_table(part)[1]:
            want[name] = (dims, Path(part).read_bytes()[at:])
    experts, at = {}, 0
    for b, n in zip(kv["moe_member.layers"], kv["moe_member.counts"]):
        experts[b] = kv["moe_member.experts"][at : at + n]
        at += n
    held = {int(b): v for b, v in toy.doc["members"][0]["layers"].items()}
    files = {int(b): v for b, v in toy.with_file["files"][0]["layers"].items()}
    assert {b: sorted(v) for b, v in experts.items()} == files
    assert all(experts[b][: len(held[b])] == held[b] for b in held)  # its set first
    hashes = bytes(kv["moe_member.sha256"])
    i = 0
    assert len(table) == 12
    for name, _, dims, start in table:
        whole_dims, bytes_of = want[name]
        ids = experts[int(name.split(".")[1])]
        assert start % 16384 == 0 and dims == [*whole_dims[:-1], len(ids)]
        for k, e in enumerate(ids):
            slab = body[start + k * SLAB : start + (k + 1) * SLAB]
            assert slab == bytes_of[e * SLAB : (e + 1) * SLAB]
            assert hashlib.sha256(slab).digest() == hashes[32 * i : 32 * i + 32]
            i += 1
    assert len(hashes) == 32 * i


def test_the_file_names_its_model_its_placement_and_its_own_header(toy, monkeypatch):
    path = _write(toy, monkeypatch, *_from_pack(toy))
    kv, body = read_kv(str(path)), path.read_bytes()
    text = kv["moe_member.model"].encode()
    assert "sha256:" + hashlib.sha256(text).hexdigest() == toy.fp
    assert kv["moe_member.placement"] == toy.with_file["hash"]
    # the model's own keys, none of the shard's or the trunk's
    source = read_kv(str(toy.first))
    ours = {k: v for k, v in kv.items() if not k.startswith(("moe_member.", "general.alignment"))}  # fmt: skip
    assert ours == {k: v for k, v in source.items() if not k.startswith("split.")}
    magic, header, size = struct.unpack("<8sQQ", body[-56:-32])
    assert (magic, size) == (b"OMEMBER1", len(body))
    assert hashlib.sha256(body[:header]).digest() == body[-32:]


def test_a_placement_that_names_no_file_is_refused(toy, monkeypatch):
    toy.placement.write_text(toy.tool.dumps(toy.doc))
    with pytest.raises(Refused, match="does not say what the member's file holds"):
        _write(toy, monkeypatch, *_from_pack(toy))


def test_a_placement_of_another_model_is_refused(toy, monkeypatch):
    other = make_toy_moe(toy.root / "other", keys=KEYS)
    b = bytearray(other.read_bytes())
    b[read_table(str(other))[1][0][3]] ^= 1  # one bit of an always-on tensor
    other.write_bytes(b)
    with pytest.raises(Refused, match=f"made for model {toy.fp}"):
        _write(toy, monkeypatch, "--model", other)


def test_a_damaged_pack_gives_no_file(toy, monkeypatch):
    path = toy.pack / "blk.3.pack"
    b = bytearray(path.read_bytes())
    b[-5000] ^= 1  # in an expert's codes: nothing in the pack itself says so
    path.write_bytes(b)
    with pytest.raises(Refused, match=r"blk\.3\.pack: damaged"):
        _write(toy, monkeypatch, *_from_pack(toy))
    assert not list(toy.root.glob("member*/*"))


@pytest.mark.parametrize("source", ["whole", "single"])
def test_what_the_drive_changed_takes_no_name(toy, monkeypatch, source):
    from onboarding import member_file

    real = single_copy._uncached

    def damaging(path):
        if path.name.endswith(".part") and not hasattr(damaging, "done"):
            damaging.done = True
            with open(path, "r+b") as f:
                f.seek(-20000, 2)
                b = f.read(1)
                f.seek(-20000, 2)
                f.write(bytes([b[0] ^ 1]))
        real(path)

    monkeypatch.setattr(member_file.single_copy, "_uncached", damaging)
    args = _from_pack(toy) if source == "single" else ("--model", toy.first)
    with pytest.raises(SystemExit, match="reads back different|does not decode"):
        _write(toy, monkeypatch, *args)
    assert not list(toy.root.glob("member*/*.member.gguf"))


def test_a_plan_writes_nothing_and_says_the_size(toy, monkeypatch, capsys):
    from onboarding import member_file

    out = toy.root / "planned"
    _call(monkeypatch, member_file, "--placement", toy.placement, "--out", out, "--plan", *_from_pack(toy))  # fmt: skip
    said = capsys.readouterr().out
    assert "20 experts of 4 layers, 8 of them the member's set" in said
    assert not out.exists()


@pytest.mark.parametrize("args", [(), ("--pack", "p"), ("--trunk", "t"), ("--model", "m", "--pack", "p", "--trunk", "t")])  # fmt: skip
def test_the_source_is_named_once(toy, monkeypatch, args):
    from onboarding import member_file

    with pytest.raises(Refused, match="name the source"):
        _call(monkeypatch, member_file, "--placement", toy.placement, "--out", toy.root, *args)  # fmt: skip


def test_a_trunk_is_no_whole_model(toy, monkeypatch):
    with pytest.raises(Refused, match="is a trunk"):
        _write(toy, monkeypatch, "--model", toy.trunk_first)


# ── the primary's boot ───────────────────────────────────────────────


def _hello(box, monkeypatch, ouro_test_binding, placement=None, **model):
    """What this machine would say to its member, on the single copy unless ``model`` says otherwise."""
    model = {
        "path": str(box.trunk_first),
        "ouro_env": {"LLAMA_MOE_STREAM_PACKED": str(box.pack)},
        "moe_stream_split_placement": str(placement or box.placement),
        **model,
    }
    config = C.Config(**split_raw(**model))
    return split_link._hello(config, config.model.split, ouro_test_binding.bundle)


def test_a_primary_on_a_single_copy_says_what_one_on_the_whole_gguf_says(
    toy, monkeypatch, ouro_test_binding
):
    single = _hello(toy, monkeypatch, ouro_test_binding)
    whole = _hello(toy, monkeypatch, ouro_test_binding, path=str(toy.first), ouro_env={})  # fmt: skip
    assert single == whole
    assert single[0].model_fingerprint.hex() == toy.fp.removeprefix("sha256:")


def test_a_primary_whose_pack_is_not_its_trunks_is_refused(
    toy, monkeypatch, ouro_test_binding
):
    shutil.copy(toy.pack / "blk.1.pack", toy.pack / "blk.2.pack")
    with pytest.raises(split_link.SplitBootRefused, match="cannot fingerprint .*not the pack this trunk"):  # fmt: skip
        _hello(toy, monkeypatch, ouro_test_binding)


def test_a_variant_trunk_is_another_model(toy, monkeypatch, ouro_test_binding):
    b = bytearray(toy.trunk_first.read_bytes())
    b[read_table(str(toy.trunk_first))[1][0][3]] ^= 1  # an always-on tensor
    toy.trunk_first.write_bytes(b)
    with pytest.raises(split_link.SplitBootRefused) as err:
        _hello(toy, monkeypatch, ouro_test_binding)
    assert err.value.check is Check.MODEL_FINGERPRINT


def test_a_member_file_needs_a_placement_that_says_what_it_holds(
    toy, monkeypatch, ouro_test_binding
):
    bare = toy.root / "bare.json"
    bare.write_text(toy.tool.dumps(toy.doc))
    models = ["/m/toy.member.gguf"]
    with pytest.raises(split_link.SplitBootRefused, match="does not say what it holds"):
        _hello(toy, monkeypatch, ouro_test_binding, bare, moe_stream_split_member_models=models)  # fmt: skip
    _hello(toy, monkeypatch, ouro_test_binding, moe_stream_split_member_models=models)


def test_a_file_of_the_set_alone_does_not_follow(toy, monkeypatch, ouro_test_binding):
    alone = toy.root / "alone.json"
    alone.write_text(toy.tool.dumps(toy.tool.with_file(toy.doc, 8 * 3 * SLAB)))
    with pytest.raises(split_link.SplitBootRefused, match="the set could never move"):
        _hello(toy, monkeypatch, ouro_test_binding, alone)
    _hello(toy, monkeypatch, ouro_test_binding, alone, moe_stream_split_follow=False)
