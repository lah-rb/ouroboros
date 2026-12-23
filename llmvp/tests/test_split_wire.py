"""The split protocol's framing, codec, handshake and failure surface
(inference/split_wire.py; the specification is dev/moe_stream/split/PROTOCOL.md).

Both ends run the module's own code over an in-process socketpair, with the
member's side scripted per test; nothing reaches a network. The deadlines are
the protocol's minimum (100 ms), so a timeout costs a tenth of a second.

The operator's rulings these pin (PLAN.md, sections 6 and 14): a handshake
refuses naming the failed check; a slow reply is only slow; a lost member is a
typed failure inside the deadline, and the session then parks (no fallback, no
re-attach) until something attaches again.
"""

from __future__ import annotations

import dataclasses
import socket
import struct
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from inference import split_wire as sw

N_EMBD = 8
K = 4
COMMIT = bytes(range(20))
FINGERPRINT = b"\x11" * 32
PLACEMENT = b"\x22" * 32
NS = 1_000_000


def make_hello(**over) -> sw.Hello:
    base = sw.Hello(
        tree_commit=COMMIT,
        model_fingerprint=FINGERPRINT,
        placement_hash=PLACEMENT,
        n_embd=N_EMBD,
        k_max=K,
        max_rows=2,
        deadline_ms=sw.MIN_DEADLINE_MS,
        keepalive_ms=50,
        client_id="test client",
    )
    return dataclasses.replace(base, **over)


def make_identity(**over) -> sw.MemberIdentity:
    base = sw.MemberIdentity(
        tree_commit=COMMIT,
        model_fingerprint=FINGERPRINT,
        placement_hash=PLACEMENT,
        member_index=0,
        n_embd=N_EMBD,
        k_max=K,
        max_rows=4,
        experts_resident=7,
        bytes_wired=1 << 20,
        build_id="test member",
        device="cpu",
    )
    return dataclasses.replace(base, **over)


def soon(ms: float = 2000) -> int:
    return time.perf_counter_ns() + int(ms * NS)


def request(rows: int = 1):
    ids = np.full((rows, K), -1, dtype=np.int32)
    ids[:, 0] = 3
    ids[:, 2] = 5
    weights = np.full((rows, K), 0.25, dtype=np.float32)
    x = np.arange(rows * N_EMBD, dtype=np.float32).reshape(rows, N_EMBD)
    return ids, weights, x


class FakeMember:
    """The member's side of a socketpair: the module's member_handshake, then
    ``after_ready(conn)`` for whatever the test scripts next."""

    def __init__(
        self,
        sock: socket.socket,
        me: sw.MemberIdentity,
        after_ready: Callable[[sw.Conn], None] | None = None,
        busy: str = "",
    ) -> None:
        self.conn = sw.Conn(sock, peer="test client", spin=False)
        self.me = me
        self.after_ready = after_ready
        self.busy = busy
        self.answer: sw.Hello | sw.Refuse | None = None
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.answer = sw.member_handshake(
                self.conn, self.me, deadline_ns=soon(), busy=self.busy
            )
            if isinstance(self.answer, sw.Hello) and self.after_ready:
                self.after_ready(self.conn)
        except sw.SplitError as exc:
            self.error = exc
        finally:
            self.conn.close()

    def join(self) -> None:
        self.thread.join(timeout=5)
        assert not self.thread.is_alive(), "the fake member did not finish"


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    a.close()
    b.close()


def attach(sock: socket.socket, hello: sw.Hello | None = None, resident: int = 7):
    return sw.attach_on(
        sock, "fake member", hello or make_hello(), expected_resident=resident
    )


# ---------------------------------------------------------------- framing


def test_header_layout_is_the_documented_one():
    """The 16-byte header is the cross-language contract (PROTOCOL.md,
    "Framing"): magic, type, flags, reserved, seq, body length, little-endian."""
    frame = sw.frame_bytes(sw.MsgType.EVAL, 0x01020304, [b"abc"])
    assert frame[:4] == b"OSPL"
    assert frame[4] == 0x10 and frame[5] == 0 and frame[6:8] == b"\0\0"
    assert struct.unpack_from("<II", frame, 8) == (0x01020304, 3)
    assert frame[16:] == b"abc"
    assert sw.HEADER_SIZE == 16


@pytest.mark.parametrize(
    "raw, needle",
    [
        pytest.param(
            b"XSPL" + bytes([0x11, 0, 0, 0]) + struct.pack("<II", 1, 0),
            "magic",
            id="magic",
        ),
        pytest.param(
            b"OSPL" + bytes([0x11, 1, 0, 0]) + struct.pack("<II", 1, 0),
            "flags",
            id="flags",
        ),
        pytest.param(
            b"OSPL" + bytes([0x11, 0, 1, 0]) + struct.pack("<II", 1, 0),
            "reserved",
            id="reserved",
        ),
        pytest.param(
            b"OSPL" + bytes([0x7F, 0, 0, 0]) + struct.pack("<II", 1, 0),
            "unknown frame type",
            id="type",
        ),
        pytest.param(
            b"OSPL" + bytes([0x11, 0, 0, 0]) + struct.pack("<II", 1, 65),
            "over the 64",
            id="length",
        ),
    ],
)
def test_a_bad_header_is_a_protocol_violation(pair, raw, needle):
    a, b = pair
    a.sendall(raw)
    conn = sw.Conn(b, peer="peer", spin=False)
    with pytest.raises(sw.ProtocolViolation, match=needle):
        conn.recv(deadline_ns=soon(), max_body=64)


@pytest.mark.parametrize(
    "cut", [7, 16 + 3], ids=["inside the header", "inside the body"]
)
def test_a_frame_cut_short_by_a_close_is_a_closed_link(pair, cut):
    a, b = pair
    a.sendall(sw.frame_bytes(sw.MsgType.PONG, 1, [b"0123456789"])[:cut])
    a.close()
    conn = sw.Conn(b, peer="peer", spin=False)
    with pytest.raises(sw.LinkDown) as info:
        conn.recv(deadline_ns=soon(), max_body=64)
    assert info.value.kind is sw.LostKind.CLOSED
    assert "of" in info.value.detail  # says how much of the frame came


def test_nothing_by_the_deadline_is_a_timeout(pair):
    _a, b = pair
    conn = sw.Conn(b, peer="peer", spin=True)
    start = time.perf_counter_ns()
    with pytest.raises(sw.LinkDown) as info:
        conn.recv(deadline_ns=start + 50 * NS, max_body=64)
    assert info.value.kind is sw.LostKind.TIMEOUT
    assert (time.perf_counter_ns() - start) / NS >= 50


# ---------------------------------------------------------------- codec


@pytest.mark.parametrize(
    "encode, decode, value",
    [
        pytest.param(sw.encode_hello, sw.decode_hello, make_hello(), id="HELLO"),
        pytest.param(
            sw.encode_ready, sw.decode_ready, make_identity().ready(), id="READY"
        ),
        pytest.param(
            sw.encode_refuse,
            sw.decode_refuse,
            sw.Refuse(sw.Check.PLACEMENT_HASH, "aa", "bb", "the placement differs"),
            id="REFUSE",
        ),
        pytest.param(
            lambda v: sw.encode_error(*v),
            sw.decode_error,
            (sw.ErrorCode.NOT_PLACED, "layer 3 expert 9"),
            id="ERROR",
        ),
        pytest.param(
            sw.encode_stats, sw.decode_stats, {"requests": 3, "x": [1, 2]}, id="STATS"
        ),
    ],
)
def test_messages_round_trip(encode, decode, value):
    assert decode(memoryview(encode(value))) == value


@pytest.mark.parametrize("decode", [sw.decode_hello, sw.decode_ready, sw.decode_refuse])
def test_a_handshake_body_with_trailing_bytes_is_refused(decode):
    good = {
        sw.decode_hello: sw.encode_hello(make_hello()),
        sw.decode_ready: sw.encode_ready(make_identity().ready()),
        sw.decode_refuse: sw.encode_refuse(sw.Refuse(sw.Check.BUSY, "", "", "")),
    }[decode]
    with pytest.raises(sw.ProtocolViolation):
        decode(memoryview(good + b"\0"))


@pytest.mark.parametrize("rows", [1, 2])
def test_eval_and_result_bodies_round_trip(rows):
    ids, weights, x = request(rows)
    body = b"".join(
        bytes(p) for p in sw.eval_parts(17, K, rows, ids, weights, x, n_embd=N_EMBD)
    )
    assert len(body) == sw.eval_body_size(rows, K, N_EMBD)
    req = sw.decode_eval(memoryview(body), n_embd=N_EMBD, k_max=K, max_rows=rows)
    assert (req.layer, req.k, req.n_rows) == (17, K, rows)
    assert np.array_equal(np.frombuffer(req.ids, np.int32).reshape(rows, K), ids)
    assert np.array_equal(
        np.frombuffer(req.weights, np.float32).reshape(rows, K), weights
    )
    assert np.array_equal(np.frombuffer(req.x, np.float32).reshape(rows, N_EMBD), x)
    y = x * 3
    rbody = b"".join(bytes(p) for p in sw.result_parts(17, rows, 42, y, n_embd=N_EMBD))
    res = sw.decode_result(memoryview(rbody), n_embd=N_EMBD)
    assert (res.layer, res.n_rows, res.compute_us) == (17, rows, 42)
    assert np.array_equal(np.frombuffer(res.y, np.float32).reshape(rows, N_EMBD), y)


@pytest.mark.parametrize(
    "k, rows, trim, needle",
    [
        pytest.param(K + 1, 1, 0, "k 5 outside", id="k over k_max"),
        pytest.param(0, 1, 0, "k 0 outside", id="k zero"),
        pytest.param(K, 0, 0, "n_rows 0 outside", id="no rows"),
        pytest.param(K, 3, 0, "n_rows 3 outside", id="rows over max_rows"),
        pytest.param(K, 1, 4, "need", id="body short of its fields"),
    ],
)
def test_an_eval_out_of_bounds_is_a_bad_request(k, rows, trim, needle):
    n = max(rows, 1)
    body = (
        struct.pack("<HHI", 0, k, rows)
        + bytes(8 * n * max(k, 1))
        + bytes(4 * n * N_EMBD)
    )
    body = body[: len(body) - trim]
    with pytest.raises(sw.ProtocolViolation, match=needle) as info:
        sw.decode_eval(memoryview(body), n_embd=N_EMBD, k_max=K, max_rows=2)
    assert info.value.code is sw.ErrorCode.BAD_REQUEST


# ---------------------------------------------------------------- handshake


SWAPS = [sw.Swap(69, 383, 0), sw.Swap(1, 7, 300)]


@pytest.mark.parametrize("swaps", [[], SWAPS], ids=["only-the-question", "two"])
def test_a_swap_round_trips(swaps):
    body = memoryview(sw.encode_swap(swaps, 500))
    assert sw.decode_swap(body, deadline_ms=1000) == (swaps, 500)
    answer = sw.Swapped(pending=2, read_us=1 << 40)
    assert sw.decode_swapped(memoryview(sw.encode_swapped(answer))) == answer


@pytest.mark.parametrize(
    "body, needle",
    [
        pytest.param(sw.encode_swap(SWAPS, 0)[:4], "shorter", id="cut-header"),
        pytest.param(sw.encode_swap(SWAPS, 0)[:-8], "2 experts in", id="cut-list"),
        pytest.param(sw.encode_swap(SWAPS, 501), "half the deadline", id="long-wait"),
        pytest.param(
            sw.encode_swap(SWAPS, 0)[:-1] + b"\x01", "reserved", id="reserved"
        ),
        pytest.param(
            struct.pack("<II", sw.SWAPS_MAX + 1, 0) + bytes(8 * (sw.SWAPS_MAX + 1)),
            "experts in",
            id="too-many",
        ),
    ],
)
def test_a_swap_out_of_bounds_is_a_bad_request(body, needle):
    with pytest.raises(sw.ProtocolViolation, match=needle) as info:
        sw.decode_swap(memoryview(body), deadline_ms=1000)
    assert info.value.code is sw.ErrorCode.BAD_REQUEST


def test_more_swaps_than_a_frame_carries_are_refused_before_they_are_sent():
    with pytest.raises(ValueError, match="over the 4096"):
        sw.encode_swap([sw.Swap(1, 0, 1)] * (sw.SWAPS_MAX + 1), 0)


def test_a_matching_member_answers_ready(pair):
    a, b = pair
    member = FakeMember(b, make_identity())
    session = attach(a)
    assert session.ready == make_identity().ready()
    assert session.close() is True  # BYE, then the member closed
    member.join()
    assert isinstance(member.answer, sw.Hello)
    assert member.answer.client_id == "test client"


@pytest.mark.parametrize(
    "member_over, hello_over, check",
    [
        pytest.param({"version": 3}, {}, sw.Check.PROTOCOL_VERSION, id="version"),
        pytest.param({}, {"act_dtype": 2}, sw.Check.MODE, id="mode"),
        pytest.param(
            {"tree_commit": b"\x01" * 20}, {}, sw.Check.TREE_COMMIT, id="commit"
        ),
        pytest.param(
            {"model_fingerprint": b"\x99" * 32},
            {},
            sw.Check.MODEL_FINGERPRINT,
            id="model",
        ),
        pytest.param(
            {"placement_hash": b"\x98" * 32},
            {},
            sw.Check.PLACEMENT_HASH,
            id="placement",
        ),
        pytest.param({"member_index": 1}, {}, sw.Check.MEMBER_INDEX, id="member index"),
        pytest.param({}, {"max_rows": 5}, sw.Check.GEOMETRY, id="geometry"),
        pytest.param(
            {"not_ready": "loading 3/7"}, {}, sw.Check.NOT_READY, id="not ready"
        ),
    ],
)
def test_the_handshake_refuses_naming_the_check(pair, member_over, hello_over, check):
    a, b = pair
    me = make_identity(**member_over)
    member = FakeMember(b, me)
    with pytest.raises(sw.SplitRefused) as info:
        attach(a, make_hello(**hello_over))
    member.join()
    assert info.value.check is check
    assert check.name in str(info.value)
    assert isinstance(member.answer, sw.Refuse) and member.answer.check is check
    if check is sw.Check.PLACEMENT_HASH:
        assert (info.value.expected, info.value.got) == (
            me.placement_hash.hex(),
            PLACEMENT.hex(),
        )


def test_a_busy_member_refuses_busy(pair):
    a, b = pair
    member = FakeMember(b, make_identity(), busy="serving 10.0.0.1:5")
    with pytest.raises(sw.SplitRefused) as info:
        attach(a)
    member.join()
    assert info.value.check is sw.Check.BUSY


def test_the_first_failed_check_in_order_is_the_refusal():
    me = make_identity(tree_commit=b"\x01" * 20, placement_hash=b"\x98" * 32)
    refusal = sw.check_hello(make_hello(), me, busy="someone")
    assert refusal is not None and refusal.check is sw.Check.TREE_COMMIT
    assert sw.check_hello(make_hello(), make_identity()) is None


def test_another_version_is_refused_from_its_first_field_alone(pair):
    """A later version may change HELLO after its first two bytes; the member
    still refuses it by name, in the REFUSE layout every version keeps."""
    a, b = pair
    member = FakeMember(b, make_identity())
    a.sendall(sw.frame_bytes(sw.MsgType.HELLO, 1, [struct.pack("<H", 9) + b"later"]))
    conn = sw.Conn(a, peer="member", spin=False)
    frame = conn.recv(deadline_ns=soon(), max_body=sw.HANDSHAKE_MAX_BODY)
    member.join()
    assert frame.type is sw.MsgType.REFUSE and frame.seq == 1
    refusal = sw.decode_refuse(frame.body)
    assert (refusal.check, refusal.expected, refusal.got) == (
        sw.Check.PROTOCOL_VERSION,
        str(sw.PROTOCOL_VERSION),
        "9",
    )


def test_a_member_whose_ready_miscounts_its_experts_is_not_ready(pair):
    a, b = pair
    member = FakeMember(b, make_identity(experts_resident=6))
    with pytest.raises(sw.SplitRefused) as info:
        attach(a, resident=7)
    member.join()
    assert info.value.check is sw.Check.NOT_READY


@pytest.mark.parametrize("behaviour", ["close", "silent"])
def test_no_answer_to_hello_is_member_absent_inside_the_deadline(pair, behaviour):
    a, b = pair
    if behaviour == "close":
        b.close()
    start = time.perf_counter()
    with pytest.raises(sw.SplitRefused) as info:
        attach(a)
    elapsed_ms = (time.perf_counter() - start) * 1e3
    assert info.value.check is sw.Check.MEMBER_ABSENT
    assert elapsed_ms < sw.MIN_DEADLINE_MS + 100
    if behaviour == "silent":
        assert elapsed_ms >= sw.MIN_DEADLINE_MS


def test_a_request_before_hello_is_a_bad_sequence(pair):
    a, b = pair
    member = FakeMember(b, make_identity())
    a.sendall(sw.frame_bytes(sw.MsgType.PING, 1))
    conn = sw.Conn(a, peer="member", spin=False)
    frame = conn.recv(deadline_ns=soon(), max_body=sw.HANDSHAKE_MAX_BODY)
    member.join()
    assert frame.type is sw.MsgType.ERROR
    assert sw.decode_error(frame.body)[0] is sw.ErrorCode.BAD_SEQUENCE
    assert isinstance(member.error, sw.ProtocolViolation)


# ---------------------------------------------------------------- a session


def recv_eval(conn: sw.Conn) -> tuple[sw.Frame, sw.EvalRequest]:
    frame = conn.recv(deadline_ns=soon(), max_body=sw.eval_body_size(4, K, N_EMBD))
    assert frame.type is sw.MsgType.EVAL
    return frame, sw.decode_eval(frame.body, n_embd=N_EMBD, k_max=K, max_rows=4)


def reply(*delays_s: float, layer_shift: int = 0, seq_shift: int = 0):
    """Answer one EVAL per delay (one prompt answer when none is given)."""

    def run(conn: sw.Conn) -> None:
        for delay_s in delays_s or (0.0,):
            frame, req = recv_eval(conn)
            y = np.frombuffer(req.x, np.float32) * 2
            time.sleep(delay_s)
            conn.send(
                sw.MsgType.RESULT,
                frame.seq + seq_shift,
                sw.result_parts(
                    req.layer + layer_shift, req.n_rows, 9, y, n_embd=N_EMBD
                ),
                deadline_ns=soon(),
            )
        wait_for_close(conn)

    return run


def wait_for_close(conn: sw.Conn) -> None:
    try:
        conn.recv(deadline_ns=soon(), max_body=sw.HANDSHAKE_MAX_BODY)
    except sw.SplitError:
        pass


def test_a_reply_inside_the_deadline_is_returned_however_late(pair):
    """Slow is only slow: replies at 35 % and 70 % of the deadline are both
    results, the session stays usable, and only the one past half the deadline
    is counted as near it."""
    a, b = pair
    member = FakeMember(b, make_identity(), after_ready=reply(0.035, 0.07))
    session = attach(a)
    ids, weights, x = request()
    for layer in (4, 5):
        res = session.eval(layer, ids, weights, x, k=K, n_rows=1)
        assert (res.layer, res.n_rows, res.compute_us) == (layer, 1, 9)
        assert np.array_equal(np.frombuffer(res.y, np.float32), x.ravel() * 2)
    assert res.t_remote_ns >= 70 * NS
    assert session.failure is None and session.near_deadline == 1
    assert session.close() is True
    member.join()


def _close(conn: sw.Conn) -> None:
    recv_eval(conn)


def _silent(conn: sw.Conn) -> None:
    recv_eval(conn)
    wait_for_close(conn)


def _truncate(conn: sw.Conn) -> None:
    frame, req = recv_eval(conn)
    whole = sw.frame_bytes(
        sw.MsgType.RESULT,
        frame.seq,
        sw.result_parts(req.layer, 1, 0, np.zeros(N_EMBD, np.float32), n_embd=N_EMBD),
    )
    conn.sock.setblocking(True)
    conn.sock.sendall(whole[: len(whole) // 2])


def _stopping(conn: sw.Conn) -> None:
    recv_eval(conn)
    sw.send_error(conn, 0, sw.ErrorCode.STOPPING, "member stopping (SIGTERM)")


def _internal(conn: sw.Conn) -> None:
    frame, _req = recv_eval(conn)
    sw.send_error(conn, frame.seq, sw.ErrorCode.INTERNAL, "compute failed")
    wait_for_close(conn)


@pytest.mark.parametrize(
    "script, failure, kind_or_code",
    [
        pytest.param(_close, sw.MemberLost, sw.LostKind.CLOSED, id="closed"),
        pytest.param(_silent, sw.MemberLost, sw.LostKind.TIMEOUT, id="silent"),
        pytest.param(_truncate, sw.MemberLost, sw.LostKind.CLOSED, id="truncated"),
        pytest.param(_stopping, sw.MemberLost, sw.LostKind.STOPPED, id="stopping"),
        pytest.param(
            _internal, sw.ProtocolViolation, sw.ErrorCode.INTERNAL, id="error"
        ),
        pytest.param(
            reply(seq_shift=1), sw.ProtocolViolation, sw.ErrorCode.BAD_FRAME, id="seq"
        ),
        pytest.param(
            reply(layer_shift=1),
            sw.ProtocolViolation,
            sw.ErrorCode.BAD_FRAME,
            id="layer",
        ),
    ],
)
def test_a_failed_exchange_is_typed_inside_the_deadline_and_parks(
    pair, script, failure, kind_or_code
):
    a, b = pair
    member = FakeMember(b, make_identity(), after_ready=script)
    session = attach(a)
    ids, weights, x = request()
    start = time.perf_counter()
    with pytest.raises(failure) as info:
        session.eval(2, ids, weights, x, k=K, n_rows=1)
    elapsed_ms = (time.perf_counter() - start) * 1e3
    assert elapsed_ms < sw.MIN_DEADLINE_MS + 100
    if failure is sw.MemberLost:
        assert info.value.kind is kind_or_code
        assert info.value.during.startswith("EVAL") and "layer 2" in info.value.during
        if kind_or_code is sw.LostKind.TIMEOUT:
            assert info.value.elapsed_ms >= sw.MIN_DEADLINE_MS
    else:
        assert info.value.code is kind_or_code
        assert info.value.from_member is (kind_or_code is sw.ErrorCode.INTERNAL)
    # Parked: the same failure again at once, nothing sent, no re-attach.
    t = time.perf_counter()
    with pytest.raises(failure) as again:
        session.eval(2, ids, weights, x, k=K, n_rows=1)
    assert again.value is info.value
    assert (time.perf_counter() - t) * 1e3 < 5
    with pytest.raises(failure):
        session.tick()
    assert session.close() is False
    member.join()


def test_the_keepalive_finds_a_member_lost_while_idle(pair):
    a, b = pair
    member = FakeMember(b, make_identity(), after_ready=lambda conn: None)
    session = attach(a, make_hello(keepalive_ms=100))
    member.join()  # the member is gone; the client is idle
    assert session.tick() is False  # inside the keepalive interval: nothing sent
    time.sleep(0.11)
    with pytest.raises(sw.MemberLost) as info:
        session.tick()
    assert info.value.kind is sw.LostKind.CLOSED
    assert info.value.during.startswith("PING")


def test_a_live_member_answers_the_keepalive(pair):
    a, b = pair

    def pong(conn: sw.Conn) -> None:
        frame = conn.recv(deadline_ns=soon(), max_body=0)
        assert frame.type is sw.MsgType.PING
        conn.send(sw.MsgType.PONG, frame.seq, (), deadline_ns=soon())
        wait_for_close(conn)

    member = FakeMember(b, make_identity(), after_ready=pong)
    session = attach(a, make_hello(keepalive_ms=10))
    time.sleep(0.02)
    assert session.tick() is True
    assert session.pings == 1 and session.failure is None
    assert session.close() is True
    member.join()


def test_a_member_stopping_while_idle_is_stopped_not_a_violation(pair):
    """Its ERROR STOPPING comes in place of a PONG, whose own body is empty."""
    a, b = pair

    def stopping(conn: sw.Conn) -> None:
        conn.recv(deadline_ns=soon(), max_body=0)
        sw.send_error(conn, 0, sw.ErrorCode.STOPPING, "member stopping")

    member = FakeMember(b, make_identity(), after_ready=stopping)
    session = attach(a, make_hello(keepalive_ms=10))
    time.sleep(0.02)
    with pytest.raises(sw.MemberLost) as info:
        session.tick()
    assert info.value.kind is sw.LostKind.STOPPED
    assert info.value.during.startswith("PING")
    member.join()
