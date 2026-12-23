"""A split model's boot: every member present and matching, or a refusal by name before the model loads
(inference/split_link.py, inference/split_placement.py; 2026-12-22).

The member here is the wire module's own member side on a loopback socket in this process, dialling as the operator
ruled it does ("The secondary side dials seems like a good fit"): it dials, serves one connection and dials again. The
ports are the kernel's choice. The model is a GGUF of a few small tensors, and the placement file is made with the
placement tool's own hash and fingerprint (dev/moe_stream/split/placement.py), so a reading here that drifts from the
tool's fails.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import core.config as C
from conftest import SPLIT
from conftest import split_raw as _raw
from core.config import Config
from inference import split_link, split_placement
from inference import split_wire as sw
from inference.split_wire import Check

HERE = "127.0.0.1"
#: loopback too, and no address a connection to HERE comes from
ELSEWHERE = "127.0.0.2"
N_EMBD, K = 32, 2
DEADLINE_MS = 300
#: a follow table's row for the boot fixture's model: 8 experts a layer (_gguf), the member holding some of layer 0's
ROW = [0.5, 0, 0.125, 1.0, 0.0, 0.25, 2, 0.000001]
TOOL = Path(__file__).resolve().parents[2] / "dev" / "moe_stream" / "split"


@pytest.fixture(scope="module")
def tool():
    """The placement tool, loaded by path (dev/ is no package)."""
    spec = importlib.util.spec_from_file_location(
        "split_placement_tool", TOOL / "placement.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(spec.name, None)


def _gguf(path: Path, seed: int = 0) -> Path:
    from gguf import GGUFWriter

    rng = np.random.default_rng(seed)
    w = GGUFWriter(str(path), "olmoe")
    w.add_embedding_length(N_EMBD)
    w.add_expert_count(8)
    w.add_expert_used_count(K)
    # over 64 KiB, so the fingerprint's sample is a part of it; and a second type
    w.add_tensor("token_embd.weight", rng.random((1024, N_EMBD), dtype=np.float32))
    w.add_tensor("blk.0.ffn_up_exps.weight", rng.random((8, 16, N_EMBD), np.float32))
    w.add_tensor("blk.0.a.weight", rng.random((4, N_EMBD), np.float32).astype("f2"))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind((HERE, 0))
        return s.getsockname()[1]


@dataclasses.dataclass
class Boot:
    config: Config
    bundle: object
    identity: sw.MemberIdentity
    placement: Path
    tool: object

    @property
    def listen(self) -> str:
        return self.config.model.split.listen

    def run(self) -> split_link.MemberAnswer:
        return split_link.preflight(self.config, self.bundle)

    def refused(self) -> split_link.SplitBootRefused:
        with pytest.raises(split_link.SplitBootRefused) as err:
            self.run()
        assert str(err.value).startswith("t: split boot refused: ")
        return err.value


@pytest.fixture
def boot(tmp_path, tool, ouro_test_binding):
    """A split config of a small model whose member (``identity``) matches."""
    gguf = _gguf(tmp_path / "model.gguf")
    layers = {"0": [1, 4, 6]}
    fp = tool.fingerprint(tool.read_model(gguf))
    digest = tool.placement_hash(fp, "activations", 4096, [layers])
    placement = tmp_path / "placement.json"
    doc = {
        "format": tool.FORMAT,
        "hash": digest,
        "mode": "activations",
        "budget": {"bytes": 4096},
        "model": {"fingerprint": fp, "n_embd": N_EMBD, "n_expert_used": K},
        "members": [{"member": 0, "layers": layers}],
        "follow": {"misses": {"0": ROW}},
    }
    placement.write_text(json.dumps(doc))
    config = Config(
        **_raw(
            path=str(gguf),
            moe_stream_split_members=[HERE],
            moe_stream_split_placement=str(placement),
            moe_stream_split_deadline_ms=DEADLINE_MS,
            **{C.SPLIT_LISTEN: f"{HERE}:{_free_port()}"},
        )
    )
    bundle = ouro_test_binding.bundle
    bundle.caps = {"moe_split", "moe_split_follow"}
    identity = sw.MemberIdentity(
        tree_commit=bytes.fromhex(bundle.commit),
        model_fingerprint=bytes.fromhex(fp.split(":")[1]),
        placement_hash=bytes.fromhex(digest.split(":")[1]),
        member_index=0,
        n_embd=N_EMBD,
        k_max=K,
        max_rows=1,
        experts_resident=3,
        bytes_wired=1 << 30,
        build_id="test member",
        device="cpu",
    )
    return Boot(config, bundle, identity, placement, tool)


class DiallingMember:
    """A member machine: dials until refused no longer, answers one
    connection, dials again. ``answers`` records each handshake's outcome."""

    def __init__(self, listen: str, identity: sw.MemberIdentity, *, closes=True):
        self.listen = sw.parse_endpoint(listen)
        self.identity = identity
        self.closes = closes  # False: it ignores BYE
        self.answers: list = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=5)
        assert not self.thread.is_alive()

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                sock = socket.create_connection(self.listen, timeout=1)
            except OSError:
                self.stop.wait(0.01)
                continue
            conn = sw.Conn(sock, peer="the primary", spin=False)
            try:
                self._serve(conn)
            except sw.SplitError:
                pass  # the primary went
            finally:
                conn.close()

    def _serve(self, conn: sw.Conn) -> None:
        soon = time.perf_counter_ns() + 2_000_000_000
        answer = sw.member_handshake(conn, self.identity, deadline_ns=soon)
        self.answers.append(answer)
        if isinstance(answer, sw.Refuse):
            return
        while True:
            frame = conn.recv(deadline_ns=soon, max_body=0)
            if frame.type is sw.MsgType.BYE:
                if not self.closes:
                    self.stop.wait(2)
                return
            conn.send(sw.MsgType.PONG, frame.seq, (), deadline_ns=soon)


# ── what passes ──────────────────────────────────────────────────────────────


def test_a_matching_member_answers_and_says_what_it_holds(boot):
    with DiallingMember(boot.listen, boot.identity) as member:
        answer = boot.run()
    hello = member.answers[0]
    assert (hello.n_embd, hello.k_max, hello.max_rows) == (N_EMBD, K, 1)
    assert hello.deadline_ms == DEADLINE_MS
    assert answer.line().startswith(
        "split member 127.0.0.1 READY: 3 experts resident, 1.0 GiB, build "
        "'test member', device 'cpu' (dialled in after "
    )


def test_the_member_dials_the_loader_after_the_preflight(boot):
    """THE HANDOVER: BYE ends the preflight's session, its listener is gone, and the member, dialling again, is taken
    by the next listener on the same address and port, as the loader's is."""
    with DiallingMember(boot.listen, boot.identity) as member:
        boot.run()
        sock = sw.accept_from(boot.listen, HERE, wait_ms=2000)
        session = sw.attach_on(
            sock, HERE, dataclasses.replace(member.answers[0]), expected_resident=3
        )
        assert session.ping() > 0
        assert session.close()
    assert [type(a) for a in member.answers[:2]] == [sw.Hello, sw.Hello]


def test_this_modules_reading_is_the_placement_tools(boot):
    placement = split_placement.read_placement(boot.placement)
    model = boot.config.model.path
    fp = boot.tool.fingerprint(boot.tool.read_model(model))
    assert split_placement.model_fingerprint(model) == fp
    assert placement == split_placement.Placement(
        hash=boot.tool.placement_hash(fp, "activations", 4096, [{"0": [1, 4, 6]}]),
        model_fingerprint=fp,
        mode="activations",
        n_embd=N_EMBD,
        n_expert_used=K,
        member_experts=(3,),
    )


# ── the member refuses, or is not there ──────────────────────────────────────


@pytest.mark.parametrize(
    "check, change",
    [
        (Check.PROTOCOL_VERSION, {"version": 3}),
        (Check.TREE_COMMIT, {"tree_commit": b"\x01" * 20}),
        (Check.MODEL_FINGERPRINT, {"model_fingerprint": b"\x01" * 32}),
        (Check.PLACEMENT_HASH, {"placement_hash": b"\x01" * 32}),
        (Check.MEMBER_INDEX, {"member_index": 1}),
        (Check.GEOMETRY, {"n_embd": 64}),
        # READY, but not with the placement's experts
        (Check.NOT_READY, {"experts_resident": 2}),
    ],
)
def test_a_member_that_does_not_match_is_refused_by_the_check(boot, check, change):
    identity = dataclasses.replace(boot.identity, **change)
    with DiallingMember(boot.listen, identity):
        exc = boot.refused()
    assert exc.check is check
    assert f"split member 127.0.0.1 refused: {check.name}" in str(exc)


@pytest.fixture
def short_wait(monkeypatch):
    monkeypatch.setattr(split_link, "READY_WAIT_S", 0.5)
    monkeypatch.setattr(split_link, "READY_ASK_S", 0.02)


def test_a_member_that_turns_ready_boots(boot, short_wait, monkeypatch, caplog):
    """It loads, or reads the placement back after a session that moved it: present, so it is waited for."""
    monkeypatch.setattr(split_link, "READY_WAIT_S", 10.0)
    loading = dataclasses.replace(boot.identity, not_ready="loading its experts")
    with caplog.at_level("INFO", logger="llm-mvp"):
        with DiallingMember(boot.listen, loading) as member:
            threading.Timer(
                0.3, lambda: setattr(member, "identity", boot.identity)
            ).start()
            answer = boot.run()
    assert answer.ready.experts_resident == 3
    assert [type(a) for a in member.answers].count(sw.Refuse) > 1, "asked again"
    said = [r.getMessage() for r in caplog.records if "ready" in r.getMessage()]
    assert len(said) == 2, "one line when the wait starts, one when it ends"
    assert said[0].endswith("is not ready: loading its experts. Waiting up to 10 s")
    assert "is ready after 0." in said[1] and "loading its experts" in said[1]


def test_a_member_that_stays_not_ready_is_refused_with_the_time_waited(
    boot, short_wait
):
    loading = dataclasses.replace(boot.identity, not_ready="loading its experts")
    started = time.perf_counter()
    with DiallingMember(boot.listen, loading):
        exc = boot.refused()
    assert 0.3 < time.perf_counter() - started < 3
    assert exc.check is Check.NOT_READY
    assert re.search(
        r"refused: NOT_READY: loading its experts \(waited \d+ s for it\)$", str(exc)
    )


def test_a_member_that_goes_while_it_is_waited_for_is_absent(boot, monkeypatch):
    monkeypatch.setattr(split_link, "READY_ASK_S", 0.02)
    loading = dataclasses.replace(boot.identity, not_ready="loading its experts")
    member = DiallingMember(boot.listen, loading)
    threading.Timer(0.2, member.stop.set).start()
    started = time.perf_counter()
    with member:
        exc = boot.refused()
    assert exc.check is Check.MEMBER_ABSENT
    assert time.perf_counter() - started < 5, "not the whole wait"


def test_ready_with_other_experts_is_not_waited_for(boot):
    """Nothing about it will change: READY_WAIT_S is the shipped one here."""
    started = time.perf_counter()
    with DiallingMember(
        boot.listen, dataclasses.replace(boot.identity, experts_resident=2)
    ):
        assert boot.refused().check is Check.NOT_READY
    assert time.perf_counter() - started < 5


def test_a_member_that_does_not_dial_is_absent_after_the_deadline(boot):
    """And no later: an absent member is not waited for."""
    started = time.perf_counter()
    exc = boot.refused()
    assert DEADLINE_MS / 1000 <= time.perf_counter() - started < DEADLINE_MS / 1000 + 2
    assert exc.check is Check.MEMBER_ABSENT
    assert str(exc) == (
        "t: split boot refused: split member 127.0.0.1 refused: MEMBER_ABSENT: the "
        f"member did not dial {boot.listen} within {DEADLINE_MS} ms"
    )


def _with(boot, **model) -> Boot:
    return dataclasses.replace(
        boot,
        config=boot.config.model_copy(
            update={"model": boot.config.model.model_copy(update=model)}
        ),
    )


def test_a_connection_from_another_address_is_not_the_member(boot):
    boot = _with(boot, moe_stream_split_members=[ELSEWHERE])
    with DiallingMember(boot.listen, boot.identity) as stranger:
        exc = boot.refused()
    assert exc.check is Check.MEMBER_ABSENT
    assert "(closed a connection from 127.0.0.1: not the member's address)" in str(exc)
    assert stranger.answers == [], "no HELLO reaches a stranger"


def test_a_member_that_ignores_bye_refuses_the_boot(boot):
    """It would hold the connection the loader needs it to open."""
    with DiallingMember(boot.listen, boot.identity, closes=False):
        exc = boot.refused()
    assert exc.check is None
    assert f"did not close the preflight's connection within {DEADLINE_MS} ms" in str(
        exc
    )


def test_a_member_that_breaks_the_protocol_is_refused(boot):
    host, port = sw.parse_endpoint(boot.listen)

    def garble():
        while True:
            try:
                sock = socket.create_connection((host, port), timeout=1)
                break
            except OSError:
                time.sleep(0.01)
        with sock:
            sock.recv(4096)
            sock.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")

    thread = threading.Thread(target=garble, daemon=True)
    thread.start()
    exc = boot.refused()
    thread.join(timeout=5)
    assert "split member 127.0.0.1: split protocol violation" in str(exc)
    assert "bad magic" in str(exc)


# ── this machine is wrong: refused before anything listens ───────────────────


@pytest.fixture
def nobody_listens(monkeypatch):
    monkeypatch.setattr(
        sw, "accept_from", lambda *a, **k: pytest.fail("listened for a member")
    )


@pytest.mark.parametrize(
    "commit, dirty, says",
    [
        ("", False, "does not know its streaming tree's commit"),
        ("ab" * 20, True, f"was built from uncommitted changes on {'ab' * 20}"),
    ],
)
def test_a_bundle_no_commit_names_is_refused(boot, nobody_listens, commit, dirty, says):
    boot.bundle.commit, boot.bundle.dirty = commit, dirty
    exc = boot.refused()
    assert exc.check is Check.TREE_COMMIT
    assert f"TREE_COMMIT: this machine's bundle {says}" in str(exc)


def _edit(boot, change) -> None:
    doc = json.loads(boot.placement.read_text())
    change(doc)
    boot.placement.write_text(json.dumps(doc))


def test_an_edited_placement_is_refused(boot, nobody_listens):
    _edit(boot, lambda d: d["members"][0]["layers"]["0"].append(7))
    exc = boot.refused()
    assert exc.check is Check.PLACEMENT_HASH
    assert "and its content is sha256:" in str(exc)


def test_a_placement_for_another_model_is_refused(boot, nobody_listens, tmp_path):
    boot = _with(boot, path=_gguf(tmp_path / "other.gguf", seed=1))
    exc = boot.refused()
    assert exc.check is Check.MODEL_FINGERPRINT
    assert "and this machine's model" in str(exc)


@pytest.mark.parametrize(
    "members, mode, says, check",
    [
        (1, "weights", "MODE: the split placement", Check.MODE),
        (2, "activations", "names 2 member(s)", None),
    ],
)
def test_a_placement_for_another_split_is_refused(
    boot, nobody_listens, members, mode, says, check
):
    def change(doc):
        layers = doc["members"][0]["layers"]
        doc["members"] = [{"member": i, "layers": layers} for i in range(members)]
        doc["mode"] = mode
        doc["hash"] = boot.tool.placement_hash(
            doc["model"]["fingerprint"], mode, 4096, [layers] * members
        )

    _edit(boot, change)
    exc = boot.refused()
    assert says in str(exc) and exc.check is check


@pytest.mark.parametrize("text", [None, "{", "[]", '{"format": "another/1"}'])
def test_a_file_that_is_no_placement_is_refused(boot, nobody_listens, text):
    boot.placement.unlink()
    if text is not None:
        boot.placement.write_text(text)
    assert f"split placement {boot.placement}" in str(boot.refused())


# ── the member's set follows the session: the placement's follow table ───────


def _following(boot, follow, **model) -> Boot:
    """``boot`` with ``follow`` as its placement's table (None: no table); a split follows unless told not to."""
    if follow is None:
        _edit(boot, lambda d: d.pop("follow"))
    else:
        _edit(boot, lambda d: d.update(follow=follow))
    return _with(boot, **model)


def test_a_set_that_follows_boots_on_a_placement_with_its_table(boot):
    """The table is outside the placement's hash: the member, which does not read it, still matches."""
    # a layer the member holds nothing of may have a list too
    boot = _following(boot, {"misses": {"0": ROW, "3": ROW}})
    with DiallingMember(boot.listen, boot.identity) as member:
        boot.run()
    assert isinstance(member.answers[0], sw.Hello)


@pytest.mark.parametrize(
    "follow, says",
    [
        (None, "it has no follow table"),
        ([], "has no misses, a list a layer"),
        ({}, "has no misses, a list a layer"),
        ({"misses": [ROW]}, "has no misses, a list a layer"),
        ({"misses": {}}, "has no list for layer(s) 0, of which a member holds"),
        ({"misses": {"1": ROW}}, "has no list for layer(s) 0, of which a member holds"),
        ({"misses": {"0": ROW[:7]}}, "has 7 numbers for layer 0: the model has 8"),
        # every list is held to the count, not the member's layers only
        ({"misses": {"0": ROW, "1": ROW + [0]}}, "has 9 numbers for layer 1"),
        ({"misses": {"0": 8}}, "has no list for layer 0"),
        ({"misses": {"0": ROW, "blk.1": ROW}}, "names 'blk.1', which is not a layer"),
        ({"misses": {"0": ROW, "00": ROW}}, "names '00', which is not a layer"),
        ({"misses": {"0": ROW[:7] + [-1]}}, "has -1 for layer 0, expert 7"),
        ({"misses": {"0": [float("nan")] + ROW[1:]}}, "has nan for layer 0, expert 0"),
        ({"misses": {"0": [float("inf")] + ROW[1:]}}, "has inf for layer 0, expert 0"),
        ({"misses": {"0": ["1"] + ROW[1:]}}, "has '1' for layer 0, expert 0"),
        ({"misses": {"0": [True] + ROW[1:]}}, "has True for layer 0, expert 0"),
    ],
)
def test_a_follow_table_that_does_not_fit_is_refused(
    boot, nobody_listens, follow, says
):
    boot = _following(boot, follow)
    exc = boot.refused()
    assert exc.check is None
    assert f"{C.SPLIT_FOLLOWS}, and the placement {boot.placement}: " in str(exc)
    assert says in str(exc)
    assert str(exc).endswith(C.SPLIT_FIXED_REMEDY)


def test_the_follow_table_is_held_to_the_models_own_expert_count(boot, nobody_listens):
    """The count the placement states is outside its hash as the table is: a file wrong in both is still refused."""
    _edit(boot, lambda d: d["model"].update(n_expert=7))
    boot = _following(boot, {"misses": {"0": ROW[:7]}})
    assert "has 7 numbers for layer 0: the model has 8 experts" in str(boot.refused())


def test_a_model_without_an_expert_count_has_no_set_to_follow(
    boot, nobody_listens, monkeypatch
):
    boot = _following(boot, {"misses": {"0": ROW}})
    monkeypatch.setattr(
        split_link.gguf_sizes, "header", lambda path: {"expert_count": None}
    )
    assert "states no expert count" in str(boot.refused())


@pytest.mark.parametrize("follow", ["no table", {"misses": {"0": [1]}}])
def test_a_fixed_set_does_not_read_the_follow_table(boot, follow):
    _edit(boot, lambda d: d.update(follow=follow))
    boot = _with(boot, moe_stream_split_follow=False)
    before = boot.placement.read_bytes()
    with DiallingMember(boot.listen, boot.identity):
        boot.run()
    assert boot.placement.read_bytes() == before


def test_a_model_that_is_not_there_is_refused(boot, nobody_listens, tmp_path):
    boot = _with(boot, path=tmp_path / "gone.gguf")
    assert "cannot fingerprint" in str(boot.refused())


def test_a_listen_address_that_is_not_this_machines_is_refused(boot, nobody_listens):
    """The loader binds the address the routes give; a config naming another would have the member dial nobody."""
    boot = _with(boot, **{C.SPLIT_LISTEN: "192.0.2.10:9900"})
    assert (
        "cannot listen on 192.0.2.10:9900 for the split member 127.0.0.1: this machine "
        "reaches it from 127.0.0.1, so the listen address must be 127.0.0.1"
    ) in str(boot.refused())


def test_a_taken_port_is_refused(boot):
    """The split is served already, say: --split-check beside its server."""
    with socket.socket() as other:
        other.bind(sw.parse_endpoint(boot.listen))
        other.listen(1)
        exc = boot.refused()
    assert f"cannot listen on {boot.listen} for the split member 127.0.0.1: " in str(
        exc
    )
    assert "in use" in str(exc)


# ── the backend ──────────────────────────────────────────────────────────────


def _create(boot, monkeypatch) -> list:
    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    loads: list = []
    monkeypatch.setattr(
        llama_compat, "llama_class", lambda: lambda path, *a, **k: loads.append(path)
    )
    backend = LlamaCppBackend(boot.config)
    try:
        backend._create_primary_instance()
    except split_link.SplitBootRefused as exc:
        return [exc, *loads]
    return loads


def test_the_backend_loads_after_the_members_answered(boot, monkeypatch):
    with DiallingMember(boot.listen, boot.identity) as member:
        assert _create(boot, monkeypatch) == [str(boot.config.model.path)]
    assert isinstance(member.answers[0], sw.Hello)


def test_the_backend_loads_nothing_without_its_member(boot, monkeypatch):
    (refusal,) = _create(boot, monkeypatch)
    assert refusal.check is Check.MEMBER_ABSENT


# ── llmvp.py --split-check ───────────────────────────────────────────────────


@pytest.fixture
def split_check(boot, monkeypatch):
    import llmvp

    configs = {"a-split": boot.config}
    monkeypatch.setattr(C, "load_named_config", lambda name: configs[name])

    def run(name="a-split") -> int:
        monkeypatch.setattr(
            sys, "argv", ["llmvp.py", "--split-check", "--config", name]
        )
        return llmvp.main()

    run.configs = configs
    return run


def test_split_check_prints_the_members_answer(boot, split_check, capsys):
    with DiallingMember(boot.listen, boot.identity):
        assert split_check() == 0
    out = capsys.readouterr().out
    assert "split member 127.0.0.1 READY: 3 experts resident" in out
    assert "split check passed: activations" in out


def test_split_check_prints_the_refusal(split_check, capsys):
    assert split_check() == 1
    assert "refused: MEMBER_ABSENT: the member did not dial" in capsys.readouterr().out


def test_split_check_says_at_once_that_a_member_is_not_ready(boot, split_check, capsys):
    loading = dataclasses.replace(boot.identity, not_ready="loading its experts")
    started = time.perf_counter()
    with DiallingMember(boot.listen, loading) as member:
        assert split_check() == 1
    assert time.perf_counter() - started < 5
    assert len(member.answers) == 1
    assert "refused: NOT_READY: loading its experts" in capsys.readouterr().out


def test_split_check_names_a_bundle_without_the_split(boot, split_check, capsys):
    boot.bundle.caps = set()
    assert split_check() == 1
    assert "needs a bundle with the split" in capsys.readouterr().out


def test_split_check_names_a_bundle_that_cannot_move_the_set(boot, split_check, capsys):
    boot.bundle.caps = {"moe_split"}
    assert split_check() == 1
    assert "(capability moe_split_follow" in capsys.readouterr().out
    fixed = _with(boot, moe_stream_split_follow=False).config
    split_check.configs["fixed"] = fixed
    with DiallingMember(boot.listen, boot.identity):
        assert split_check("fixed") == 0


def test_split_check_of_a_config_without_a_split(split_check, capsys):
    raw = _raw(drop=tuple(SPLIT))
    split_check.configs["plain"] = Config(**raw)
    assert split_check("plain") == 2
    assert "plain is no split config" in capsys.readouterr().out
