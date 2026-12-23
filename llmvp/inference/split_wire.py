"""The wire protocol of a split streamed model (shape B: a member machine holds
some experts and evaluates them for the rig, one exchange a layer).

dev/moe_stream/split/PROTOCOL.md is the specification; this module is its Python
implementation: the codec, framed I/O with deadlines, the client's handshake and
session, and the member's handshake. It imports only the standard library, so the
CPU mock (dev/moe_stream/split/) loads this file on its own, on the rig and on a
member machine. The boot preflight and ``--split-check`` (inference/split_link.py)
use it from here; the streaming tree's client and the Metal member implement the
same document in C++.

The failures it raises:

  SplitRefused       a handshake refused, naming the failed check (Check); at boot
  MemberLost         a member that stopped answering in a run: no reply inside the
                     deadline, a connection closed or reset, or a member stopping
  ProtocolViolation  frames that break this protocol, or an ERROR from the member

A MemberSession that raised MemberLost or ProtocolViolation is parked: every later
call raises that same failure at once, and nothing here falls back or re-attaches.
A caller that wants the member back calls attach() again; the member holds no
session state, so a re-attach needs nothing new on the wire.
"""

from __future__ import annotations

import ipaddress
import json
import select
import socket
import struct
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import NamedTuple, NoReturn

if sys.byteorder != "little":  # pragma: no cover - the rig and the Mac are both LE
    raise ImportError(
        "the split protocol sends its arrays in the host's byte order, which it "
        "states as little-endian; this host is big-endian"
    )

MAGIC = b"OSPL"
PROTOCOL_VERSION = 2
#: magic, type, flags, reserved, seq, body length (PROTOCOL.md, "Framing").
HEADER = struct.Struct("<4sBBHII")
HEADER_SIZE = HEADER.size
#: A HELLO, READY, REFUSE or ERROR body is at most this long, in every version.
HANDSHAKE_MAX_BODY = 4096
#: A text field (a reason, a build id) is at most this many UTF-8 bytes.
MAX_TEXT = 1024
#: The liveness bound: a later reply, or a broken connection, is a lost member.
DEFAULT_DEADLINE_MS = 2000
MIN_DEADLINE_MS = 100
#: An idle client pings this often; the PONG is due within the deadline.
DEFAULT_KEEPALIVE_MS = 1000

_HELLO = struct.Struct("<HBBIHHIII20s32s32s")
_READY = struct.Struct("<HHIIIQ")
_U16 = struct.Struct("<H")
_EVAL = struct.Struct("<HHI")
_RESULT = struct.Struct("<HHII")
_SWAP = struct.Struct("<II")
_SWAP_ENTRY = struct.Struct("<HHHH")
_SWAPPED = struct.Struct("<IIQ")
# the most experts one SWAP exchanges
SWAPS_MAX = 4096
_NS_PER_MS = 1_000_000


class MsgType(IntEnum):
    HELLO = 0x01
    READY = 0x02
    REFUSE = 0x03
    EVAL = 0x10
    RESULT = 0x11
    SWAP = 0x12
    SWAPPED = 0x13
    PING = 0x20
    PONG = 0x21
    STATS = 0x30
    STATS_REPLY = 0x31
    ERROR = 0x3E
    BYE = 0x3F


class Mode(IntEnum):
    ACTIVATIONS = 1


class ActDtype(IntEnum):
    F32 = 1


class Check(IntEnum):
    """A handshake's refusals, in the order the member runs them. MEMBER_ABSENT
    is the client's own (no connection, or no answer to HELLO); it never travels
    in a REFUSE."""

    MEMBER_ABSENT = 1
    PROTOCOL_VERSION = 2
    MODE = 3
    TREE_COMMIT = 4
    MODEL_FINGERPRINT = 5
    PLACEMENT_HASH = 6
    MEMBER_INDEX = 7
    GEOMETRY = 8
    NOT_READY = 9
    BUSY = 10


class ErrorCode(IntEnum):
    """What an ERROR frame names. Every ERROR ends the connection."""

    BAD_FRAME = 1
    BAD_SEQUENCE = 2
    BAD_REQUEST = 3
    NOT_PLACED = 4
    INTERNAL = 5
    STOPPING = 6


class LostKind(Enum):
    TIMEOUT = "timeout"
    CLOSED = "closed"
    STOPPED = "stopped"


# ---------------------------------------------------------------- failures


class SplitError(RuntimeError):
    """Base of the split protocol's failures."""


class SplitRefused(SplitError):
    """A handshake refused: ``check`` names which. ``expected`` is the member's
    value and ``got`` this side's, as text, when the check compares values."""

    def __init__(
        self,
        member: str,
        check: Check,
        *,
        expected: str = "",
        got: str = "",
        reason: str = "",
    ) -> None:
        self.member = member
        self.check = check
        self.expected = expected
        self.got = got
        self.reason = reason
        text = f"split member {member} refused: {check.name}"
        if expected or got:
            text += f" (member: {expected or '-'}; this side: {got or '-'})"
        if reason:
            text += f": {reason}"
        super().__init__(text)


class MemberLost(SplitError):
    """A member stopped answering in a run. ``during`` names the exchange and
    ``elapsed_ms`` how long after its first byte was sent the loss was known."""

    def __init__(
        self,
        member: str,
        kind: LostKind,
        detail: str,
        *,
        during: str,
        elapsed_ms: float,
    ) -> None:
        self.member = member
        self.kind = kind
        self.detail = detail
        self.during = during
        self.elapsed_ms = elapsed_ms
        super().__init__(
            f"split member {member} lost ({kind.value}) during {during}, "
            f"{elapsed_ms:.1f} ms after it was sent: {detail}"
        )


class ProtocolViolation(SplitError):
    """Frames that break the protocol. ``from_member`` marks an ERROR frame the
    member sent; ``code`` is its code, or the one this side would send."""

    def __init__(
        self,
        detail: str,
        *,
        code: ErrorCode = ErrorCode.BAD_FRAME,
        from_member: bool = False,
    ) -> None:
        self.detail = detail
        self.code = code
        self.from_member = from_member
        who = "the member reported " if from_member else ""
        super().__init__(f"split protocol violation ({who}{code.name}): {detail}")


class CannotListen(SplitError):
    """This machine cannot listen for its member: the address is not its own,
    the port is taken, or no route leads to the member."""


class LinkDown(SplitError):
    """The transport under a Conn failed: the deadline passed (TIMEOUT) or the
    connection closed or reset (CLOSED). A client session turns it into
    MemberLost; a member closes the connection."""

    def __init__(self, kind: LostKind, detail: str) -> None:
        self.kind = kind
        self.detail = detail
        super().__init__(f"{kind.value}: {detail}")


# ---------------------------------------------------------------- messages


@dataclass(frozen=True)
class Hello:
    """What the client states about itself. The hashes are raw bytes: the tree
    commit's 20-byte SHA-1, the model fingerprint's and the placement hash's
    32-byte SHA-256."""

    tree_commit: bytes
    model_fingerprint: bytes
    placement_hash: bytes
    n_embd: int
    k_max: int
    max_rows: int
    member_index: int = 0
    deadline_ms: int = DEFAULT_DEADLINE_MS
    keepalive_ms: int = DEFAULT_KEEPALIVE_MS
    mode: int = Mode.ACTIVATIONS
    act_dtype: int = ActDtype.F32
    client_id: str = ""
    version: int = PROTOCOL_VERSION


@dataclass(frozen=True)
class Ready:
    version: int
    n_embd: int
    experts_resident: int
    max_rows: int
    bytes_wired: int
    build_id: str
    device: str


@dataclass(frozen=True)
class Refuse:
    check: Check
    expected: str
    got: str
    reason: str


@dataclass(frozen=True)
class EvalRequest:
    """An EVAL's fields as views into the receive buffer: ``ids`` (format "i",
    row-major n_rows x k, -1 = not asked), ``weights`` (format "f", the same
    shape) and ``x`` (format "f", n_rows x n_embd). Valid until the next recv
    on the same Conn."""

    layer: int
    k: int
    n_rows: int
    ids: memoryview
    weights: memoryview
    x: memoryview


@dataclass(frozen=True)
class ResultView:
    """A RESULT's fields; ``y`` (format "f", n_rows x n_embd) is a view into
    the receive buffer, valid until the next exchange on the same session."""

    layer: int
    n_rows: int
    compute_us: int
    y: memoryview


@dataclass(frozen=True)
class Result:
    layer: int
    n_rows: int
    compute_us: int
    y: memoryview
    t_remote_ns: int


class Swap(NamedTuple):
    """One expert of a layer, given up for another the member reads in its place."""

    layer: int
    out: int
    into: int


@dataclass(frozen=True)
class Swapped:
    """``pending``: experts named and not read yet. ``read_us``: the member's reading
    on this connection."""

    pending: int
    read_us: int


class Frame(NamedTuple):
    type: MsgType
    seq: int
    body: memoryview


def _pack_text(text: str) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) > MAX_TEXT:
        raw = raw[:MAX_TEXT].decode("utf-8", errors="ignore").encode("utf-8")
    return _U16.pack(len(raw)) + raw


def _unpack_text(body: memoryview, off: int, name: str) -> tuple[str, int]:
    if off + _U16.size > len(body):
        raise ProtocolViolation(f"{name}: text length cut short")
    (n,) = _U16.unpack_from(body, off)
    off += _U16.size
    if n > MAX_TEXT or off + n > len(body):
        raise ProtocolViolation(f"{name}: text of {n} bytes overruns the body")
    try:
        return bytes(body[off : off + n]).decode("utf-8"), off + n
    except UnicodeDecodeError as exc:
        raise ProtocolViolation(f"{name}: text is not UTF-8") from exc


def _no_trailing(body: memoryview, off: int, name: str) -> None:
    if off != len(body):
        raise ProtocolViolation(f"{name}: {len(body) - off} bytes after the last field")


def encode_hello(h: Hello) -> bytes:
    for name, raw, size in (
        ("tree_commit", h.tree_commit, 20),
        ("model_fingerprint", h.model_fingerprint, 32),
        ("placement_hash", h.placement_hash, 32),
    ):
        if len(raw) != size:
            raise ValueError(f"HELLO {name} must be {size} raw bytes, got {len(raw)}")
    return _HELLO.pack(
        h.version,
        h.mode,
        h.act_dtype,
        h.n_embd,
        h.member_index,
        h.k_max,
        h.max_rows,
        h.deadline_ms,
        h.keepalive_ms,
        h.tree_commit,
        h.model_fingerprint,
        h.placement_hash,
    ) + _pack_text(h.client_id)


def hello_version(body: memoryview) -> int:
    """The version a HELLO states: its first two bytes in every version."""
    if len(body) < _U16.size:
        raise ProtocolViolation("HELLO shorter than its version field")
    return _U16.unpack_from(body, 0)[0]


def decode_hello(body: memoryview) -> Hello:
    """A HELLO of this module's version (check hello_version first)."""
    if len(body) < _HELLO.size:
        raise ProtocolViolation(f"HELLO of {len(body)} bytes, under {_HELLO.size}")
    (
        version,
        mode,
        act_dtype,
        n_embd,
        member_index,
        k_max,
        max_rows,
        deadline_ms,
        keepalive_ms,
        commit,
        fingerprint,
        placement,
    ) = _HELLO.unpack_from(body, 0)
    client_id, off = _unpack_text(body, _HELLO.size, "HELLO client_id")
    _no_trailing(body, off, "HELLO")
    if deadline_ms < MIN_DEADLINE_MS or keepalive_ms < 1:
        raise ProtocolViolation(
            f"HELLO deadline {deadline_ms} ms (at least {MIN_DEADLINE_MS}) or "
            f"keepalive {keepalive_ms} ms (at least 1) out of range",
            code=ErrorCode.BAD_REQUEST,
        )
    if n_embd < 1 or k_max < 1 or max_rows < 1:
        raise ProtocolViolation(
            f"HELLO geometry n_embd {n_embd}, k_max {k_max}, max_rows {max_rows}: "
            "each must be at least 1",
            code=ErrorCode.BAD_REQUEST,
        )
    return Hello(
        tree_commit=commit,
        model_fingerprint=fingerprint,
        placement_hash=placement,
        n_embd=n_embd,
        k_max=k_max,
        max_rows=max_rows,
        member_index=member_index,
        deadline_ms=deadline_ms,
        keepalive_ms=keepalive_ms,
        mode=mode,
        act_dtype=act_dtype,
        client_id=client_id,
        version=version,
    )


def encode_ready(r: Ready) -> bytes:
    return (
        _READY.pack(
            r.version, 0, r.n_embd, r.experts_resident, r.max_rows, r.bytes_wired
        )
        + _pack_text(r.build_id)
        + _pack_text(r.device)
    )


def decode_ready(body: memoryview) -> Ready:
    if len(body) < _READY.size:
        raise ProtocolViolation(f"READY of {len(body)} bytes, under {_READY.size}")
    version, _reserved, n_embd, resident, max_rows, wired = _READY.unpack_from(body)
    build_id, off = _unpack_text(body, _READY.size, "READY build_id")
    device, off = _unpack_text(body, off, "READY device")
    _no_trailing(body, off, "READY")
    return Ready(version, n_embd, resident, max_rows, wired, build_id, device)


def encode_refuse(r: Refuse) -> bytes:
    return (
        _U16.pack(r.check)
        + _pack_text(r.expected)
        + _pack_text(r.got)
        + _pack_text(r.reason)
    )


def decode_refuse(body: memoryview) -> Refuse:
    if len(body) < _U16.size:
        raise ProtocolViolation("REFUSE shorter than its check field")
    (raw,) = _U16.unpack_from(body, 0)
    try:
        check = Check(raw)
    except ValueError as exc:
        raise ProtocolViolation(f"REFUSE names unknown check {raw}") from exc
    expected, off = _unpack_text(body, _U16.size, "REFUSE expected")
    got, off = _unpack_text(body, off, "REFUSE got")
    reason, off = _unpack_text(body, off, "REFUSE reason")
    _no_trailing(body, off, "REFUSE")
    return Refuse(check, expected, got, reason)


def encode_error(code: ErrorCode, message: str) -> bytes:
    return _U16.pack(code) + _pack_text(message)


def decode_error(body: memoryview) -> tuple[ErrorCode, str]:
    if len(body) < _U16.size:
        raise ProtocolViolation("ERROR shorter than its code field")
    (raw,) = _U16.unpack_from(body, 0)
    try:
        code = ErrorCode(raw)
    except ValueError as exc:
        raise ProtocolViolation(f"ERROR names unknown code {raw}") from exc
    message, off = _unpack_text(body, _U16.size, "ERROR message")
    _no_trailing(body, off, "ERROR")
    return code, message


def _bytes_of(obj: object, nbytes: int, name: str) -> memoryview:
    view = memoryview(obj)  # type: ignore[arg-type]
    if not view.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    view = view.cast("B")
    if view.nbytes != nbytes:
        raise ValueError(f"{name} is {view.nbytes} bytes, the request needs {nbytes}")
    return view


def eval_body_size(n_rows: int, k: int, n_embd: int) -> int:
    return _EVAL.size + 8 * n_rows * k + 4 * n_rows * n_embd


def result_body_size(n_rows: int, n_embd: int) -> int:
    return _RESULT.size + 4 * n_rows * n_embd


def eval_parts(
    layer: int,
    k: int,
    n_rows: int,
    ids: object,
    weights: object,
    x: object,
    *,
    n_embd: int,
) -> list[memoryview]:
    """An EVAL body as buffers for one scatter send: ``ids`` int32 and
    ``weights`` float32 (n_rows x k), ``x`` float32 (n_rows x n_embd), each
    C-contiguous in the host's (little-endian) order."""
    if (
        not 1 <= k <= 0xFFFF
        or not 1 <= n_rows <= 0xFFFFFFFF
        or not 0 <= layer <= 0xFFFF
    ):
        raise ValueError(f"EVAL layer {layer}, k {k}, n_rows {n_rows} out of range")
    return [
        memoryview(_EVAL.pack(layer, k, n_rows)),
        _bytes_of(ids, 4 * n_rows * k, "ids"),
        _bytes_of(weights, 4 * n_rows * k, "weights"),
        _bytes_of(x, 4 * n_rows * n_embd, "x"),
    ]


def decode_eval(
    body: memoryview, *, n_embd: int, k_max: int, max_rows: int
) -> EvalRequest:
    if len(body) < _EVAL.size:
        raise ProtocolViolation(
            "EVAL shorter than its header", code=ErrorCode.BAD_REQUEST
        )
    layer, k, n_rows = _EVAL.unpack_from(body)
    if not 1 <= k <= k_max:
        raise ProtocolViolation(
            f"EVAL k {k} outside 1..{k_max}", code=ErrorCode.BAD_REQUEST
        )
    if not 1 <= n_rows <= max_rows:
        raise ProtocolViolation(
            f"EVAL n_rows {n_rows} outside 1..{max_rows}", code=ErrorCode.BAD_REQUEST
        )
    want = eval_body_size(n_rows, k, n_embd)
    if len(body) != want:
        raise ProtocolViolation(
            f"EVAL body of {len(body)} bytes; layer {layer}, k {k}, n_rows {n_rows} "
            f"at n_embd {n_embd} need {want}",
            code=ErrorCode.BAD_REQUEST,
        )
    a = _EVAL.size
    b = a + 4 * n_rows * k
    c = b + 4 * n_rows * k
    return EvalRequest(
        layer=layer,
        k=k,
        n_rows=n_rows,
        ids=body[a:b].cast("i"),
        weights=body[b:c].cast("f"),
        x=body[c:].cast("f"),
    )


def result_parts(
    layer: int, n_rows: int, compute_us: int, y: object, *, n_embd: int
) -> list[memoryview]:
    return [
        memoryview(_RESULT.pack(layer, 0, n_rows, min(compute_us, 0xFFFFFFFF))),
        _bytes_of(y, 4 * n_rows * n_embd, "y"),
    ]


def decode_result(body: memoryview, *, n_embd: int) -> ResultView:
    if len(body) < _RESULT.size:
        raise ProtocolViolation("RESULT shorter than its header")
    layer, _reserved, n_rows, compute_us = _RESULT.unpack_from(body)
    want = result_body_size(n_rows, n_embd)
    if len(body) != want:
        raise ProtocolViolation(
            f"RESULT body of {len(body)} bytes; n_rows {n_rows} at n_embd {n_embd} "
            f"need {want}"
        )
    return ResultView(layer, n_rows, compute_us, body[_RESULT.size :].cast("f"))


def encode_swap(swaps: Sequence[Swap], wait_ms: int) -> bytes:
    if len(swaps) > SWAPS_MAX:
        raise ValueError(f"{len(swaps)} swaps, over the {SWAPS_MAX} a SWAP carries")
    return _SWAP.pack(len(swaps), wait_ms) + b"".join(
        _SWAP_ENTRY.pack(s.layer, s.out, s.into, 0) for s in swaps
    )


def decode_swap(body: memoryview, *, deadline_ms: int) -> tuple[list[Swap], int]:
    """The swaps, and how long the member may wait for their reads before it answers."""

    def bad(what: str) -> NoReturn:
        raise ProtocolViolation(what, code=ErrorCode.BAD_REQUEST)

    if len(body) < _SWAP.size:
        bad("SWAP shorter than its header")
    n, wait_ms = _SWAP.unpack_from(body)
    if n > SWAPS_MAX or len(body) != _SWAP.size + n * _SWAP_ENTRY.size:
        bad(f"SWAP of {n} experts in {len(body)} bytes")
    if wait_ms > deadline_ms // 2:
        bad(f"SWAP would wait {wait_ms} ms, over half the deadline")
    out = []
    for layer, gone, into, reserved in _SWAP_ENTRY.iter_unpack(body[_SWAP.size :]):
        if reserved:
            bad("SWAP reserved bytes are not 0")
        out.append(Swap(layer, gone, into))
    return out, wait_ms


def encode_swapped(s: Swapped) -> bytes:
    return _SWAPPED.pack(s.pending, 0, s.read_us)


def decode_swapped(body: memoryview) -> Swapped:
    if len(body) != _SWAPPED.size:
        raise ProtocolViolation(f"a SWAPPED of {len(body)} bytes")
    pending, _reserved, read_us = _SWAPPED.unpack(body)
    return Swapped(pending, read_us)


def encode_stats(stats: dict) -> bytes:
    return json.dumps(stats, sort_keys=True).encode("utf-8")


def decode_stats(body: memoryview) -> dict:
    try:
        out = json.loads(bytes(body).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolViolation("STATS_REPLY is not a JSON object") from exc
    if not isinstance(out, dict):
        raise ProtocolViolation("STATS_REPLY is not a JSON object")
    return out


def frame_bytes(ftype: MsgType, seq: int, parts: Sequence[object] = ()) -> bytes:
    """A whole frame as one bytes object (tests and the mock's fault injection;
    Conn.send sends the parts without joining them)."""
    body = b"".join(bytes(memoryview(p)) for p in parts)  # type: ignore[arg-type]
    return HEADER.pack(MAGIC, ftype, 0, 0, seq & 0xFFFFFFFF, len(body)) + body


# ---------------------------------------------------------------- framed I/O


class Conn:
    """One framed connection with deadlines. Deadlines are absolute
    ``time.perf_counter_ns()`` values. ``spin`` busy-polls the receive (the
    client's hot path); otherwise it waits in select(). A frame's body is a view
    into a buffer the next recv reuses."""

    def __init__(self, sock: socket.socket, *, peer: str, spin: bool) -> None:
        self.sock = sock
        self.peer = peer
        self.spin = spin
        self.bytes_in = 0
        self.bytes_out = 0
        sock.setblocking(False)
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._head = bytearray(HEADER_SIZE)
        self._body = bytearray(HANDSHAKE_MAX_BODY)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def _wait(self, deadline_ns: int, *, write: bool, what: str) -> None:
        remaining = deadline_ns - time.perf_counter_ns()
        if remaining <= 0:
            raise LinkDown(LostKind.TIMEOUT, f"no progress {what} by the deadline")
        if self.spin and not write:
            return
        rlist, wlist = ([], [self.sock]) if write else ([self.sock], [])
        select.select(rlist, wlist, [], remaining / 1e9)

    def send(
        self,
        ftype: MsgType,
        seq: int,
        parts: Sequence[object] = (),
        *,
        deadline_ns: int,
    ) -> int:
        views = [memoryview(p).cast("B") for p in parts]  # type: ignore[arg-type]
        body_len = sum(v.nbytes for v in views)
        bufs = [memoryview(HEADER.pack(MAGIC, ftype, 0, 0, seq & 0xFFFFFFFF, body_len))]
        bufs += [v for v in views if v.nbytes]
        total = HEADER_SIZE + body_len
        sent = 0
        while bufs:
            try:
                n = self.sock.sendmsg(bufs)
            except BlockingIOError:
                self._wait(
                    deadline_ns, write=True, what=f"sending ({sent} of {total} bytes)"
                )
                continue
            except OSError as exc:
                raise LinkDown(
                    LostKind.CLOSED, f"send failed after {sent} of {total} bytes: {exc}"
                ) from exc
            sent += n
            while n:
                if n >= bufs[0].nbytes:
                    n -= bufs[0].nbytes
                    bufs.pop(0)
                else:
                    bufs[0] = bufs[0][n:]
                    n = 0
        self.bytes_out += total
        return total

    def _read(self, view: memoryview, n: int, deadline_ns: int, what: str) -> None:
        got = 0
        while got < n:
            try:
                r = self.sock.recv_into(view[got:n])
            except BlockingIOError:
                self._wait(
                    deadline_ns, write=False, what=f"{what} ({got} of {n} bytes)"
                )
                continue
            except OSError as exc:
                raise LinkDown(
                    LostKind.CLOSED,
                    f"connection failed {what} ({got} of {n} bytes): {exc}",
                ) from exc
            if r == 0:
                raise LinkDown(
                    LostKind.CLOSED, f"connection closed {what} ({got} of {n} bytes)"
                )
            got += r

    def recv(self, *, deadline_ns: int, max_body: int) -> Frame:
        head = memoryview(self._head)
        self._read(head, HEADER_SIZE, deadline_ns, "reading a frame header")
        magic, raw_type, flags, reserved, seq, body_len = HEADER.unpack(self._head)
        if magic != MAGIC:
            raise ProtocolViolation(f"bad magic {bytes(magic)!r} from {self.peer}")
        if flags or reserved:
            raise ProtocolViolation(
                f"header flags {flags} / reserved {reserved} from {self.peer}: both are 0"
            )
        try:
            ftype = MsgType(raw_type)
        except ValueError as exc:
            raise ProtocolViolation(
                f"unknown frame type {raw_type:#04x} from {self.peer}"
            ) from exc
        # An ERROR may come in place of any reply, a PONG's empty one included.
        bound = HANDSHAKE_MAX_BODY if ftype is MsgType.ERROR else max_body
        if body_len > bound:
            raise ProtocolViolation(
                f"{ftype.name} body of {body_len} bytes from {self.peer}, over the "
                f"{bound} this exchange allows"
            )
        if body_len > len(self._body):
            self._body = bytearray(body_len)
        body = memoryview(self._body)[:body_len]
        if body_len:
            self._read(body, body_len, deadline_ns, f"reading a {ftype.name} body")
        self.bytes_in += HEADER_SIZE + body_len
        return Frame(ftype, seq, body)


def parse_endpoint(endpoint: str) -> tuple[str, int]:
    host, sep, port = endpoint.rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"a split member endpoint is host:port, got {endpoint!r}")
    return host.strip("[]"), int(port)


# ---------------------------------------------------------------- the client


def _ms_since(start_ns: int) -> float:
    return (time.perf_counter_ns() - start_ns) / _NS_PER_MS


class MemberSession:
    """The client's side of one attached member: one connection, one request
    in flight. After a MemberLost or ProtocolViolation it is parked."""

    def __init__(
        self, conn: Conn, member: str, hello: Hello, ready: Ready, *, seq: int
    ) -> None:
        self.conn = conn
        self.member = member
        self.hello = hello
        self.ready = ready
        self.failure: SplitError | None = None
        self.closed = False
        self.requests = 0
        self.rows = 0
        self.pings = 0
        self.near_deadline = 0
        self._seq = seq
        self._deadline_ns = hello.deadline_ms * _NS_PER_MS
        self._keepalive_ns = hello.keepalive_ms * _NS_PER_MS
        self._result_max = result_body_size(hello.max_rows, hello.n_embd)
        self._last_ns = time.perf_counter_ns()

    def _usable(self) -> None:
        if self.failure is not None:
            raise self.failure
        if self.closed:
            raise SplitError(f"the session with split member {self.member} is closed")

    def _fail(self, exc: SplitError) -> NoReturn:
        self.failure = exc
        self.conn.close()
        raise exc

    def _exchange(
        self,
        ftype: MsgType,
        parts: Sequence[object],
        reply: MsgType,
        max_body: int,
        during: Callable[[int], str],
    ) -> tuple[memoryview, int, int]:
        self._usable()
        seq = self._seq
        self._seq = self._seq % 0xFFFFFFFF + 1  # 1 .. 2**32-1; 0 is unsolicited
        what = during(seq)
        start = time.perf_counter_ns()
        deadline = start + self._deadline_ns
        try:
            self.conn.send(ftype, seq, parts, deadline_ns=deadline)
            frame = self.conn.recv(deadline_ns=deadline, max_body=max_body)
        except LinkDown as exc:
            self._fail(
                MemberLost(
                    self.member,
                    exc.kind,
                    exc.detail,
                    during=what,
                    elapsed_ms=_ms_since(start),
                )
            )
        except ProtocolViolation as exc:
            self._fail(ProtocolViolation(f"during {what}: {exc.detail}", code=exc.code))
        end = time.perf_counter_ns()
        # An ERROR answers this request (its seq) or none (seq 0: a member
        # stopping between requests).
        if frame.type is MsgType.ERROR and frame.seq in (seq, 0):
            try:
                code, message = decode_error(frame.body)
            except ProtocolViolation as exc:
                self._fail(ProtocolViolation(f"during {what}: {exc.detail}"))
            if code is ErrorCode.STOPPING:
                self._fail(
                    MemberLost(
                        self.member,
                        LostKind.STOPPED,
                        message,
                        during=what,
                        elapsed_ms=(end - start) / _NS_PER_MS,
                    )
                )
            self._fail(
                ProtocolViolation(
                    f"during {what}: {message}", code=code, from_member=True
                )
            )
        if frame.seq != seq or frame.type is not reply:
            self._fail(
                ProtocolViolation(
                    f"during {what}: expected {reply.name} seq {seq}, got "
                    f"{frame.type.name} seq {frame.seq}"
                )
            )
        self._last_ns = end
        if 2 * (end - start) > self._deadline_ns:
            self.near_deadline += 1
        return frame.body, start, end

    def eval(
        self,
        layer: int,
        ids: object,
        weights: object,
        x: object,
        *,
        k: int,
        n_rows: int,
    ) -> Result:
        """One layer's exchange: the member's weighted sum over the asked pairs,
        per row. A reply inside the deadline is returned however late."""
        parts = eval_parts(layer, k, n_rows, ids, weights, x, n_embd=self.hello.n_embd)
        body, start, end = self._exchange(
            MsgType.EVAL,
            parts,
            MsgType.RESULT,
            self._result_max,
            lambda seq: f"EVAL seq {seq} layer {layer}",
        )
        try:
            res = decode_result(body, n_embd=self.hello.n_embd)
            if res.layer != layer or res.n_rows != n_rows:
                raise ProtocolViolation(
                    f"RESULT for layer {res.layer} x {res.n_rows} rows answers an "
                    f"EVAL for layer {layer} x {n_rows}"
                )
        except ProtocolViolation as exc:
            self._fail(ProtocolViolation(f"during EVAL layer {layer}: {exc.detail}"))
        self.requests += 1
        self.rows += n_rows
        return Result(layer, n_rows, res.compute_us, res.y, end - start)

    def swap(self, swaps: Sequence[Swap], *, wait_ms: int = 0) -> Swapped:
        """Name experts the member gives up and the ones it reads in their places. The
        first may not be asked for from now on, the second only once an answer has said
        that nothing is pending. No swaps: only the question."""
        body, _start, _end = self._exchange(
            MsgType.SWAP,
            (encode_swap(swaps, wait_ms),),
            MsgType.SWAPPED,
            _SWAPPED.size,
            lambda seq: f"SWAP seq {seq} of {len(swaps)} experts",
        )
        try:
            return decode_swapped(body)
        except ProtocolViolation as exc:
            self._fail(exc)

    def ping(self) -> int:
        """A keepalive exchange; returns its round trip in ns."""
        _body, start, end = self._exchange(
            MsgType.PING, (), MsgType.PONG, 0, lambda seq: f"PING seq {seq}"
        )
        self.pings += 1
        return end - start

    def tick(self) -> bool:
        """Ping if the session has been idle for the keepalive interval, so a
        member lost while idle is found before the next request needs it."""
        self._usable()
        if time.perf_counter_ns() - self._last_ns < self._keepalive_ns:
            return False
        self.ping()
        return True

    def stats(self) -> dict:
        body, _start, _end = self._exchange(
            MsgType.STATS,
            (),
            MsgType.STATS_REPLY,
            1 << 20,
            lambda seq: f"STATS seq {seq}",
        )
        try:
            return decode_stats(body)
        except ProtocolViolation as exc:
            self._fail(exc)

    def close(self) -> bool:
        """BYE, then wait for the member to close: True when it did inside the
        deadline. A parked or closed session just drops its socket."""
        if self.failure is not None or self.closed:
            self.conn.close()
            return False
        self.closed = True
        seq = self._seq
        deadline = time.perf_counter_ns() + self._deadline_ns
        acknowledged = False
        try:
            self.conn.send(MsgType.BYE, seq, (), deadline_ns=deadline)
            self.conn.recv(deadline_ns=deadline, max_body=0)
        except LinkDown as exc:
            acknowledged = exc.kind is LostKind.CLOSED
        except ProtocolViolation:
            acknowledged = False
        finally:
            self.conn.close()
        return acknowledged


def attach_on(
    sock: socket.socket,
    member: str,
    hello: Hello,
    *,
    expected_resident: int,
    spin: bool = True,
    started_ns: int | None = None,
) -> MemberSession:
    """The handshake on a connected socket: HELLO, then READY or REFUSE, all
    inside the deadline from ``started_ns`` (default now). Raises SplitRefused
    naming the check, or ProtocolViolation; returns the attached session."""
    conn = Conn(sock, peer=member, spin=spin)
    start = time.perf_counter_ns() if started_ns is None else started_ns
    deadline = start + hello.deadline_ms * _NS_PER_MS
    seq = 1
    try:
        conn.send(MsgType.HELLO, seq, [encode_hello(hello)], deadline_ns=deadline)
        frame = conn.recv(deadline_ns=deadline, max_body=HANDSHAKE_MAX_BODY)
        if frame.seq != seq:
            raise ProtocolViolation(f"handshake reply seq {frame.seq}, HELLO was {seq}")
        if frame.type is MsgType.REFUSE:
            r = decode_refuse(frame.body)
            raise SplitRefused(
                member, r.check, expected=r.expected, got=r.got, reason=r.reason
            )
        if frame.type is MsgType.ERROR:
            code, message = decode_error(frame.body)
            raise ProtocolViolation(
                f"answering HELLO: {message}", code=code, from_member=True
            )
        if frame.type is not MsgType.READY:
            raise ProtocolViolation(f"HELLO answered with {frame.type.name}")
        ready = decode_ready(frame.body)
        if (
            ready.version != hello.version
            or ready.n_embd != hello.n_embd
            or ready.max_rows < hello.max_rows
        ):
            raise ProtocolViolation(
                f"READY (version {ready.version}, n_embd {ready.n_embd}, max_rows "
                f"{ready.max_rows}) contradicts the HELLO it answers (version "
                f"{hello.version}, n_embd {hello.n_embd}, max_rows {hello.max_rows})"
            )
        if ready.experts_resident != expected_resident:
            raise SplitRefused(
                member,
                Check.NOT_READY,
                expected=str(ready.experts_resident),
                got=str(expected_resident),
                reason="READY counts other experts resident than the placement "
                "gives this member",
            )
    except LinkDown as exc:
        conn.close()
        raise SplitRefused(
            member,
            Check.MEMBER_ABSENT,
            reason=f"no answer to HELLO ({exc.kind.value}): {exc.detail}",
        ) from exc
    except SplitError:
        conn.close()
        raise
    return MemberSession(conn, member, hello, ready, seq=seq + 1)


def _numeric(host: str, port: int) -> tuple[int, tuple]:
    """(address family, sockaddr) of a numeric address; an address names the
    link, so a name is never looked up."""
    family, _type, _proto, _canon, sockaddr = socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST
    )[0]
    return family, sockaddr


def _bare(host: str) -> str:
    """An address without its IPv6 scope, in its canonical spelling."""
    return str(ipaddress.ip_address(host.partition("%")[0]))


def address_towards(member: str) -> str:
    """This machine's own address on the way to ``member``, as the routing table
    has it (a UDP connect sends nothing). The streaming tree listens on it."""
    try:
        family, sockaddr = _numeric(member, 9)
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.connect(sockaddr)
            return _bare(probe.getsockname()[0])
    except OSError as exc:
        raise CannotListen(f"no route to the split member {member}: {exc}") from exc


def accept_from(listen: str, member: str, *, wait_ms: int) -> socket.socket:
    """Listen on ``listen`` (host:port, this machine's own address) until
    ``member`` dials from its address, at most ``wait_ms``: SplitRefused
    MEMBER_ABSENT past it. A connection from any other address is closed and
    the wait goes on. The listener is closed on the way out, whatever came."""
    host, port = parse_endpoint(listen)
    deadline = time.perf_counter() + wait_ms / 1000
    others: set[str] = set()
    try:
        family, sockaddr = _numeric(host, port)
        listener = socket.socket(family, socket.SOCK_STREAM)
    except OSError as exc:
        raise CannotListen(f"cannot listen on {listen}: {exc}") from exc
    with listener:
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(sockaddr)
            listener.listen(4)
        except OSError as exc:
            raise CannotListen(
                f"cannot listen on {listen} for the split member {member}: "
                f"{exc.strerror}"
            ) from exc
        while (remaining := deadline - time.perf_counter()) > 0:
            listener.settimeout(remaining)
            try:
                sock, peer = listener.accept()
            except TimeoutError:
                break
            if _bare(peer[0]) == _bare(member):
                return sock
            others.add(_bare(peer[0]))
            sock.close()
    reason = f"the member did not dial {listen} within {wait_ms} ms"
    if others:
        reason += (
            f" (closed a connection from {', '.join(sorted(others))}: not the "
            "member's address)"
        )
    raise SplitRefused(member, Check.MEMBER_ABSENT, reason=reason)


def attach(
    endpoint: str,
    hello: Hello,
    *,
    expected_resident: int,
    spin: bool = True,
    source_addr: str | None = None,
) -> MemberSession:
    """Connect to ``endpoint`` (host:port) and run the handshake, all inside
    the HELLO's deadline. No connection is MEMBER_ABSENT."""
    host, port = parse_endpoint(endpoint)
    start = time.perf_counter_ns()
    try:
        sock = socket.create_connection(
            (host, port),
            timeout=hello.deadline_ms / 1000,
            source_address=(source_addr, 0) if source_addr else None,
        )
    except OSError as exc:
        raise SplitRefused(
            endpoint,
            Check.MEMBER_ABSENT,
            reason=f"no connection within {hello.deadline_ms} ms: {exc}",
        ) from exc
    return attach_on(
        sock,
        endpoint,
        hello,
        expected_resident=expected_resident,
        spin=spin,
        started_ns=start,
    )


# ---------------------------------------------------------------- the member


@dataclass(frozen=True)
class MemberIdentity:
    """What a member checks a HELLO against, and what its READY states."""

    tree_commit: bytes
    model_fingerprint: bytes
    placement_hash: bytes
    member_index: int
    n_embd: int
    k_max: int
    max_rows: int
    experts_resident: int
    bytes_wired: int
    build_id: str
    device: str
    not_ready: str = ""
    version: int = PROTOCOL_VERSION

    def ready(self) -> Ready:
        return Ready(
            self.version,
            self.n_embd,
            self.experts_resident,
            self.max_rows,
            self.bytes_wired,
            self.build_id,
            self.device,
        )


def _version_refusal(version: int, me: MemberIdentity) -> Refuse:
    return Refuse(
        Check.PROTOCOL_VERSION,
        str(me.version),
        str(version),
        f"the member speaks protocol version {me.version}",
    )


def check_hello(hello: Hello, me: MemberIdentity, *, busy: str = "") -> Refuse | None:
    """The member's checks in PROTOCOL.md's order; the first that fails is the
    refusal. ``busy`` names the client the member is serving, if any."""
    if hello.version != me.version:
        return _version_refusal(hello.version, me)
    if hello.mode != Mode.ACTIVATIONS or hello.act_dtype != ActDtype.F32:
        return Refuse(
            Check.MODE,
            "mode 1 (activations), act_dtype 1 (f32)",
            f"mode {hello.mode}, act_dtype {hello.act_dtype}",
            "this member serves activations in f32 only",
        )
    for check, mine, theirs, what in (
        (Check.TREE_COMMIT, me.tree_commit, hello.tree_commit, "streaming-tree commit"),
        (
            Check.MODEL_FINGERPRINT,
            me.model_fingerprint,
            hello.model_fingerprint,
            "model fingerprint",
        ),
        (
            Check.PLACEMENT_HASH,
            me.placement_hash,
            hello.placement_hash,
            "placement hash",
        ),
    ):
        if mine != theirs:
            return Refuse(check, mine.hex(), theirs.hex(), f"the {what} differs")
    if hello.member_index != me.member_index:
        return Refuse(
            Check.MEMBER_INDEX,
            str(me.member_index),
            str(hello.member_index),
            "this member holds another entry of the placement",
        )
    if (
        hello.n_embd != me.n_embd
        or hello.k_max != me.k_max
        or hello.max_rows > me.max_rows
    ):
        return Refuse(
            Check.GEOMETRY,
            f"n_embd {me.n_embd}, k_max {me.k_max}, max_rows <= {me.max_rows}",
            f"n_embd {hello.n_embd}, k_max {hello.k_max}, max_rows {hello.max_rows}",
            "the request geometry does not fit this member",
        )
    if me.not_ready:
        return Refuse(Check.NOT_READY, "", "", me.not_ready)
    if busy:
        return Refuse(Check.BUSY, "", "", busy)
    return None


def send_error(conn: Conn, seq: int, code: ErrorCode, message: str) -> None:
    """Best effort: the connection is about to close either way."""
    try:
        conn.send(
            MsgType.ERROR,
            seq,
            [encode_error(code, message)],
            deadline_ns=time.perf_counter_ns() + MIN_DEADLINE_MS * _NS_PER_MS,
        )
    except SplitError:
        pass


def member_handshake(
    conn: Conn, me: MemberIdentity, *, deadline_ns: int, busy: str = ""
) -> Hello | Refuse:
    """Read the HELLO and answer READY (returns the Hello) or REFUSE (returns
    the Refuse); the caller closes after a refusal. A HELLO of another version
    is refused from its first field alone, whatever follows it. Raises
    LinkDown, or ProtocolViolation after sending the matching ERROR."""
    frame = conn.recv(deadline_ns=deadline_ns, max_body=HANDSHAKE_MAX_BODY)
    try:
        if frame.type is not MsgType.HELLO:
            raise ProtocolViolation(
                f"the first frame must be HELLO, got {frame.type.name}",
                code=ErrorCode.BAD_SEQUENCE,
            )
        version = hello_version(frame.body)
        if version != me.version:
            answer: Hello | Refuse = _version_refusal(version, me)
        else:
            hello = decode_hello(frame.body)
            answer = check_hello(hello, me, busy=busy) or hello
    except ProtocolViolation as exc:
        send_error(conn, frame.seq, exc.code, exc.detail)
        raise
    reply_deadline = time.perf_counter_ns() + DEFAULT_DEADLINE_MS * _NS_PER_MS
    if isinstance(answer, Refuse):
        conn.send(
            MsgType.REFUSE,
            frame.seq,
            [encode_refuse(answer)],
            deadline_ns=reply_deadline,
        )
    else:
        conn.send(
            MsgType.READY,
            frame.seq,
            [encode_ready(me.ready())],
            deadline_ns=reply_deadline,
        )
    return answer
