#!/usr/bin/env python3
"""The CPU mock member of rung 2a: it speaks PROTOCOL.md, holds a placement's
experts as float matrices (mock_model.py) and computes their weighted sums with
numpy. One client at a time; a second gets REFUSE BUSY.

  mock_member.py --host ADDR --port P --placement placement.json [model options]
                 [--compute numpy|none] [faults] [--detach --pidfile F --log F]

It binds only to the address it is given, never to every interface. With
--dial HOST:PORT it opens the connection to the rig instead (from --host), serves
that one connection and exits: on the Mac an inbound connection to an unlisted
binary waits on a firewall prompt (rung 0), and who opens the TCP connection does
not change the protocol, in which the client always speaks first; --redial dials
again after each connection ends. --experts gives it a gate model's real experts
(rung 3) in place of the synthetic ones. With
--detach it forks before numpy loads, the parent printing the child's pid as JSON
once the child listens; the pidfile holds that pid, and the member removes it on
SIGTERM. --max-life ends it regardless.

Faults (for rung 2a; N counts EVALs on a connection, from 1):
  --fault wrong-version|wrong-commit|wrong-fingerprint|wrong-placement|not-ready|mute
  --drop-at N          close the connection on EVAL N without replying
  --stall-at N         sleep --stall-ms before replying to EVAL N (repeatable)
  --stall-every K      the same for every K-th EVAL
  --truncate-at N      send half of RESULT N, then close
  --hang-at N          send half of RESULT N, then nothing, the connection open
                       (a cable pulled in the middle of a reply)
  --corrupt-at N       send RESULT N with a bad magic
  --error-at N         answer EVAL N with ERROR INTERNAL, then close
  --swap LAYER:A:B     evaluate expert B where A is asked: a wrong answer, no error
SIGSTOP stands in for a pulled cable: the socket stays open and nothing answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import select
import signal
import socket
import threading
import time
from pathlib import Path

from load_wire import split_wire

sw = split_wire()

IP_BOUND_IF = 25  # macOS <netinet/in.h>
FAULTS = (
    "wrong-version",
    "wrong-commit",
    "wrong-fingerprint",
    "wrong-placement",
    "not-ready",
    "mute",
)
NS = 1_000_000


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def daemonize(args: argparse.Namespace) -> int:
    """Fork into a new session; the parent waits on a pipe for "ok <pid>" (or
    an error) from the child, prints it as JSON and exits. Returns the pipe's
    write end in the child."""
    r, w = os.pipe()
    pid = os.fork()
    if pid > 0:
        os.close(w)
        chunks = []
        while True:
            b = os.read(r, 4096)
            if not b:
                break
            chunks.append(b)
        msg = b"".join(chunks).decode(errors="replace").strip()
        if msg.startswith("ok "):
            print(json.dumps({"member_pid": int(msg[3:]), "log": args.log}), flush=True)
            os._exit(0)
        print(json.dumps({"error": msg or "exited before listening", "log": args.log}))
        os._exit(1)
    os.close(r)
    os.setsid()
    devnull = os.open(os.devnull, os.O_RDONLY)
    logfd = os.open(args.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(devnull, 0)
    os.dup2(logfd, 1)
    os.dup2(logfd, 2)
    return w


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    s = sorted(values)

    def at(p: float) -> float:  # nearest rank
        return s[min(len(s), max(1, math.ceil(p / 100 * len(s)))) - 1]

    return {
        "n": len(s),
        "p50": at(50),
        "p99": at(99),
        "p99_9": at(99.9),
        "max": s[-1],
    }


class Member:
    def __init__(self, args: argparse.Namespace) -> None:
        import numpy as np

        import mock_model as mm

        self.np = np
        self.args = args
        self.stop = threading.Event()
        placement = mm.load_placement(Path(args.placement))
        if "wrong-placement" in args.fault:
            placement = mm.perturb(placement)
        self.held = placement.held
        self.n_embd = placement.n_embd
        self.k = placement.k
        self.model = None
        wired = 0
        if args.compute == "numpy" and args.experts:
            self.model = mm.RealExperts(Path(args.experts), placement)
            for spec in args.swap:
                layer, a, b = (int(v) for v in spec.split(":"))
                self.model.swap[(layer, a)] = b
            wired = self.model.nbytes
        elif args.compute == "numpy":
            self.model = mm.SyntheticModel(
                seed=args.model_seed, n_embd=self.n_embd, n_ff=args.n_ff, pool=args.pool
            )
            for layer, ids in self.held.items():
                for e in ids:
                    self.model.bias(layer, int(e))
            wired = self.model.nbytes
        commit = bytearray(bytes.fromhex(args.tree_commit))
        if "wrong-commit" in args.fault:
            commit[-1] ^= 0x01
        fingerprint = placement.fingerprint
        if "wrong-fingerprint" in args.fault:
            fingerprint = hashlib.sha256(fingerprint + b"another model").digest()
        version = sw.PROTOCOL_VERSION + (1 if "wrong-version" in args.fault else 0)
        self.identity = sw.MemberIdentity(
            tree_commit=bytes(commit),
            model_fingerprint=fingerprint,
            placement_hash=placement.hash,
            member_index=placement.member_index,
            n_embd=self.n_embd,
            k_max=self.k,
            max_rows=args.max_rows,
            experts_resident=placement.experts,
            bytes_wired=wired,
            build_id=(
                f"mock_member wire v{sw.PROTOCOL_VERSION} python "
                f"{platform.python_version()} numpy {np.__version__}"
            ),
            device=f"cpu {platform.system()} {platform.machine()} ({args.compute})",
            not_ready=(
                "mock: budget check failed (fault injected)"
                if "not-ready" in args.fault
                else ""
            ),
            version=version,
        )
        self.lock = threading.Lock()
        self.active: threading.Thread | None = None
        self.active_peer = ""
        self.live: sw.Conn | None = None
        self.counters = {
            "connections": 0,
            "ready": 0,
            "refusals": {},
            "requests": 0,
            "rows": 0,
            "pairs": 0,
            "bytes_in": 0,
            "bytes_out": 0,
            "errors": {},
            "idle_drops": 0,
            "faults_applied": [],
        }
        self.compute_us: list[int] = []
        self.started = time.time()

    # ------------------------------------------------------------ helpers

    def stats(self) -> dict:
        with self.lock:
            out = json.loads(json.dumps(self.counters))
            out["compute_us"] = percentiles(list(self.compute_us))
            if self.live is not None:  # the attached connection's bytes so far
                out["bytes_in"] += self.live.bytes_in
                out["bytes_out"] += self.live.bytes_out
        out["pid"] = os.getpid()
        out["uptime_s"] = round(time.time() - self.started, 3)
        return out

    def count(self, key: str, sub: str | None = None, n: int = 1) -> None:
        with self.lock:
            if sub is None:
                self.counters[key] += n
            else:
                self.counters[key][sub] = self.counters[key].get(sub, 0) + n

    def fault(self, what: str) -> None:
        log(f"FAULT {what}")
        with self.lock:
            self.counters["faults_applied"].append(what)

    def _stalls(self, n: int) -> bool:
        a = self.args
        return n in a.stall_at or bool(a.stall_every and n % a.stall_every == 0)

    # ------------------------------------------------------------ a client

    def refuse_busy(self, sock: socket.socket, peer: str) -> None:
        conn = sw.Conn(sock, peer=peer, spin=False)
        try:
            answer = sw.member_handshake(
                conn,
                self.identity,
                deadline_ns=time.perf_counter_ns() + sw.DEFAULT_DEADLINE_MS * NS,
                busy=f"serving {self.active_peer}",
            )
            if isinstance(answer, sw.Refuse):
                self.count("refusals", answer.check.name)
                log(f"REFUSE {peer} {answer.check.name}: {answer.reason}")
        except sw.SplitError as exc:
            log(f"handshake with {peer} failed: {exc}")
        finally:
            conn.close()

    def serve_client(self, sock: socket.socket, peer: str) -> None:
        conn = sw.Conn(sock, peer=peer, spin=False)
        with self.lock:
            self.live = conn
        try:
            self._serve(conn, peer)
        finally:
            with self.lock:
                self.live = None
                self.counters["bytes_in"] += conn.bytes_in
                self.counters["bytes_out"] += conn.bytes_out
            conn.close()

    def _serve(self, conn: sw.Conn, peer: str) -> None:
        if "mute" in self.args.fault:
            self.fault(f"mute: holding {peer} without answering")
            while not self.stop.wait(0.2):
                pass
            return
        try:
            answer = sw.member_handshake(
                conn,
                self.identity,
                deadline_ns=time.perf_counter_ns() + sw.DEFAULT_DEADLINE_MS * NS,
            )
        except sw.SplitError as exc:
            log(f"handshake with {peer} failed: {exc}")
            return
        if isinstance(answer, sw.Refuse):
            self.count("refusals", answer.check.name)
            log(
                f"REFUSE {peer} {answer.check.name} (member {answer.expected or '-'}; "
                f"client {answer.got or '-'}): {answer.reason}"
            )
            return
        hello = answer
        self.count("ready")
        log(
            f"READY {peer} client={hello.client_id!r} deadline={hello.deadline_ms}ms "
            f"keepalive={hello.keepalive_ms}ms max_rows={hello.max_rows}"
        )
        idle_ns = (hello.deadline_ms + 2 * hello.keepalive_ms) * NS
        max_body = sw.eval_body_size(self.identity.max_rows, self.k, self.n_embd)
        n_eval = 0
        while True:
            idle_deadline = time.perf_counter_ns() + idle_ns
            while True:
                if self.stop.is_set():
                    sw.send_error(
                        conn, 0, sw.ErrorCode.STOPPING, "member stopping (SIGTERM)"
                    )
                    log(f"STOPPING: told {peer}")
                    return
                remaining = idle_deadline - time.perf_counter_ns()
                if remaining <= 0:
                    self.count("idle_drops")
                    log(f"CLOSE {peer}: silent for {idle_ns // NS} ms")
                    return
                ready, _, _ = select.select(
                    [conn.sock], [], [], min(0.2, remaining / 1e9)
                )
                if ready:
                    break
            frame = None
            try:
                # The first bytes are here; the rest is due within the deadline.
                frame = conn.recv(deadline_ns=self._send_by(hello), max_body=max_body)
                if frame.type is sw.MsgType.EVAL:
                    n_eval += 1
                    if not self._eval(conn, frame, n_eval, hello):
                        return
                elif frame.type is sw.MsgType.PING:
                    self._expect_empty(frame)
                    conn.send(
                        sw.MsgType.PONG, frame.seq, (), deadline_ns=self._send_by(hello)
                    )
                elif frame.type is sw.MsgType.STATS:
                    self._expect_empty(frame)
                    conn.send(
                        sw.MsgType.STATS_REPLY,
                        frame.seq,
                        [sw.encode_stats(self.stats())],
                        deadline_ns=self._send_by(hello),
                    )
                elif frame.type is sw.MsgType.BYE:
                    log(f"CLOSE {peer}: BYE after {n_eval} EVALs")
                    return
                else:
                    raise sw.ProtocolViolation(
                        f"{frame.type.name} is not a request after READY",
                        code=sw.ErrorCode.BAD_SEQUENCE,
                    )
            except sw.LinkDown as exc:
                log(f"CLOSE {peer}: {exc}")
                return
            except sw.ProtocolViolation as exc:
                self.count("errors", exc.code.name)
                sw.send_error(conn, frame.seq if frame else 0, exc.code, exc.detail)
                log(f"ERROR {peer} {exc.code.name}: {exc.detail}")
                return

    def _send_by(self, hello: sw.Hello) -> int:
        return time.perf_counter_ns() + hello.deadline_ms * NS

    @staticmethod
    def _expect_empty(frame: sw.Frame) -> None:
        if len(frame.body):
            raise sw.ProtocolViolation(f"{frame.type.name} carries a body")

    def _eval(self, conn: sw.Conn, frame: sw.Frame, n: int, hello: sw.Hello) -> bool:
        """Answer one EVAL; False when the connection is to end."""
        np = self.np
        a = self.args
        t0 = time.perf_counter_ns()
        if n == a.drop_at:
            self.fault(f"drop at EVAL {n}")
            return False
        req = sw.decode_eval(
            frame.body,
            n_embd=self.n_embd,
            k_max=self.k,
            max_rows=self.identity.max_rows,
        )
        ids = np.frombuffer(req.ids, dtype=np.int32).reshape(req.n_rows, req.k)
        if (ids < -1).any():
            raise sw.ProtocolViolation("an id below -1", code=sw.ErrorCode.BAD_REQUEST)
        srt = np.sort(ids, axis=1)
        if ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any():
            raise sw.ProtocolViolation(
                "an id asked twice in one row", code=sw.ErrorCode.BAD_REQUEST
            )
        asked = ids[ids >= 0]
        held = self.held.get(req.layer, np.empty(0, dtype=np.int32))
        missing = asked[~np.isin(asked, held)]
        if missing.size:
            raise sw.ProtocolViolation(
                f"layer {req.layer} expert {int(missing[0])} is not placed here",
                code=sw.ErrorCode.NOT_PLACED,
            )
        if a.compute == "numpy":
            weights = np.frombuffer(req.weights, dtype=np.float32).reshape(
                req.n_rows, req.k
            )
            x = np.frombuffer(req.x, dtype=np.float32).reshape(req.n_rows, self.n_embd)
            y = self.model.weighted_sum(req.layer, ids, weights, x)
        else:
            y = np.zeros((req.n_rows, self.n_embd), dtype=np.float32)
        if a.log_replies and req.layer == a.log_layer:
            with open(a.log_replies, "ab") as f:
                f.write(y.tobytes())
        if n == a.error_at:
            self.fault(f"ERROR INTERNAL at EVAL {n}")
            sw.send_error(
                conn, frame.seq, sw.ErrorCode.INTERNAL, "mock: injected fault"
            )
            return False
        if self._stalls(n):
            self.fault(f"stall {a.stall_ms} ms at EVAL {n}")
            time.sleep(a.stall_ms / 1000)
        compute_us = (time.perf_counter_ns() - t0) // 1000
        with self.lock:
            self.counters["requests"] += 1
            self.counters["rows"] += req.n_rows
            self.counters["pairs"] += int(asked.size)
            self.compute_us.append(int(compute_us))
        parts = sw.result_parts(
            req.layer, req.n_rows, compute_us, y, n_embd=self.n_embd
        )
        if n in (a.truncate_at, a.hang_at, a.corrupt_at):
            whole = bytearray(sw.frame_bytes(sw.MsgType.RESULT, frame.seq, parts))
            conn.sock.setblocking(True)
            if n == a.truncate_at:
                self.fault(
                    f"truncate RESULT {n}: {len(whole) // 2} of {len(whole)} bytes"
                )
                conn.sock.sendall(whole[: len(whole) // 2])
                return False
            if n == a.hang_at:
                self.fault(f"hang after {len(whole) // 2} of {len(whole)} bytes")
                conn.sock.sendall(whole[: len(whole) // 2])
                while not self.stop.wait(0.2):
                    pass
                return False
            self.fault(f"corrupt magic of RESULT {n}")
            whole[:4] = b"XXXX"
            conn.sock.sendall(whole)
            conn.sock.setblocking(False)
            return True
        conn.send(sw.MsgType.RESULT, frame.seq, parts, deadline_ns=self._send_by(hello))
        return True

    # ------------------------------------------------------------ dial mode

    def dial_loop(self) -> None:
        life = time.time() + self.args.max_life
        while self.dial_and_serve() and self.args.redial and not self.stop.is_set():
            if time.time() >= life:
                log("max life reached")
                return

    def dial_and_serve(self) -> bool:
        """Dial until a connection opens, serve it to its end; False when none opened."""
        host, port = sw.parse_endpoint(self.args.dial)
        end = time.time() + self.args.dial_wait_s
        dials = 0
        while not self.stop.is_set():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if self.args.bound_if:
                sock.setsockopt(
                    socket.IPPROTO_IP,
                    IP_BOUND_IF,
                    socket.if_nametoindex(self.args.bound_if),
                )
            sock.bind((self.args.host, 0))
            sock.settimeout(2.0)
            dials += 1
            try:
                sock.connect((host, port))
                break
            except OSError as exc:
                sock.close()
                if time.time() >= end:
                    log(f"DIAL {self.args.dial} failed {dials} times; last: {exc!r}")
                    return False
                time.sleep(0.1)
        else:
            return False
        sock.settimeout(None)
        self.count("connections")
        log(f"DIALED {self.args.dial} from {sock.getsockname()} after {dials} dial(s)")
        self.active_peer = self.args.dial
        self.serve_client(sock, self.args.dial)
        log(f"STATS {json.dumps(self.stats(), sort_keys=True)}")
        return True

    # ------------------------------------------------------------ accept loop

    def serve(self, ls: socket.socket) -> None:
        ls.settimeout(0.2)
        end = time.time() + self.args.max_life
        while not self.stop.is_set() and time.time() < end:
            try:
                sock, addr = ls.accept()
            except TimeoutError:
                continue
            peer = f"{addr[0]}:{addr[1]}"
            self.count("connections")
            log(f"ACCEPT {peer}")
            if self.args.bound_if:
                sock.setsockopt(
                    socket.IPPROTO_IP,
                    IP_BOUND_IF,
                    socket.if_nametoindex(self.args.bound_if),
                )
            if self.active is not None and self.active.is_alive():
                threading.Thread(
                    target=self.refuse_busy, args=(sock, peer), daemon=True
                ).start()
                continue
            self.active_peer = peer
            self.active = threading.Thread(
                target=self.serve_client, args=(sock, peer), daemon=True
            )
            self.active.start()
        if time.time() >= end:
            log("max life reached")
        self.stop.set()
        if self.active is not None:
            self.active.join(timeout=2.0)
        log(f"STATS {json.dumps(self.stats(), sort_keys=True)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=0, help="listen here (not with --dial)")
    ap.add_argument("--dial", default="", help="host:port of the rig: dial it instead")
    ap.add_argument("--dial-wait-s", type=float, default=60.0)
    ap.add_argument(
        "--redial", action="store_true", help="dial again after each connection ends"
    )
    ap.add_argument(
        "--bound-if", default="", help="macOS: scope the sockets to this interface"
    )
    ap.add_argument("--placement", required=True)
    ap.add_argument("--model-seed", type=int, default=1)
    ap.add_argument("--n-ff", type=int, default=128)
    ap.add_argument("--pool", type=int, default=32)
    ap.add_argument(
        "--experts", default="", help="a gate model's real experts (mock_experts.py)"
    )
    ap.add_argument("--max-rows", type=int, default=512)
    ap.add_argument("--tree-commit", default="66c7a780f" + "0" * 31)
    ap.add_argument("--compute", choices=("numpy", "none"), default="numpy")
    ap.add_argument("--fault", action="append", default=[], choices=FAULTS)
    ap.add_argument("--drop-at", type=int, default=0)
    ap.add_argument("--stall-at", type=int, action="append", default=[])
    ap.add_argument("--stall-every", type=int, default=0)
    ap.add_argument("--stall-ms", type=float, default=0.0)
    ap.add_argument("--truncate-at", type=int, default=0)
    ap.add_argument("--hang-at", type=int, default=0)
    ap.add_argument("--corrupt-at", type=int, default=0)
    ap.add_argument("--error-at", type=int, default=0)
    ap.add_argument(
        "--swap",
        action="append",
        default=[],
        metavar="LAYER:A:B",
        help="with --experts: evaluate expert B where A is asked (both held)",
    )
    ap.add_argument(
        "--log-replies", default="", help="append every reply's y for --log-layer here"
    )
    ap.add_argument("--log-layer", type=int, default=0)
    ap.add_argument("--max-life", type=float, default=3600.0)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--pidfile", default="")
    ap.add_argument("--log", default="")
    args = ap.parse_args(argv)
    if args.host in ("", "0.0.0.0", "::", "*"):
        ap.error("bind to the member's own address, never to every interface")
    if bool(args.dial) == bool(args.port):
        ap.error("either --port (listen) or --dial (connect to the rig)")
    if args.detach and not (args.pidfile and args.log):
        ap.error("--detach needs --pidfile and --log")
    return args


def main() -> None:
    args = parse_args()
    report = daemonize(args) if args.detach else None
    try:
        for var in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ.setdefault(var, "1")
        member = Member(args)
        ls = None
        if not args.dial:
            ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if args.bound_if:
                ls.setsockopt(
                    socket.IPPROTO_IP, IP_BOUND_IF, socket.if_nametoindex(args.bound_if)
                )
            ls.bind((args.host, args.port))
            ls.listen(8)
    except BaseException as exc:
        if report is not None:
            os.write(report, f"err {exc!r}".encode())
            os.close(report)
        raise

    def on_term(signum: int, _frame: object) -> None:
        log(f"signal {signum}: stopping")
        member.stop.set()

    signal.signal(signal.SIGTERM, on_term)
    if args.pidfile:
        tmp = args.pidfile + ".tmp"
        Path(tmp).write_text(f"{os.getpid()}\n")
        os.replace(tmp, args.pidfile)
    ident = member.identity
    where = f"LISTEN {args.host}:{args.port}"
    if args.dial:
        where = f"DIAL {args.dial} from {args.host}"
    log(
        f"{where} bound_if={args.bound_if or '-'} pid={os.getpid()} "
        f"version={ident.version} resident={ident.experts_resident} "
        f"wired={ident.bytes_wired} faults={args.fault} build={ident.build_id!r}"
    )
    if report is not None:
        os.write(report, f"ok {os.getpid()}".encode())
        os.close(report)
    try:
        if ls is None:
            member.dial_loop()
        else:
            member.serve(ls)
    finally:
        if ls is not None:
            ls.close()
        if args.pidfile and Path(args.pidfile).exists():
            Path(args.pidfile).unlink()


if __name__ == "__main__":
    main()
