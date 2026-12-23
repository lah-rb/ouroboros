#!/usr/bin/env python3
"""The CPU mock client of rung 2a: it attaches to a member, replays requests
layer by layer (one EVAL a layer that asks the member anything, strictly in
order) and checks every RESULT against its own evaluation.

  mock_client.py --member HOST:PORT --placement placement.json --trace trace.bin
                 [--tokens N] [--handshake-only] --out record.json
  mock_client.py ... --rows R --remote-mean M      (R > 1: synthetic rows)
  mock_client.py ... --rows R --trace trace.bin    (R > 1: a layer of R tokens a request)
  mock_client.py ... --trace trace.bin --reference ref.bin

One row a request replays rung 1c's trace (P1's trace.bin: the real asks, weights
and layer inputs of a 1,112-token MiMo routing log). Several rows (a micro-batch
of streams, a prompt wave) are synthetic, drawn from the placement's experts, or
with --trace the same layer of R consecutive tokens.

With --reference the member is a real one (the streaming tree's split-member): its
replies are compared, bit for bit, with what its machine's own llama.cpp made of
the same records (split-reference), not with the mock's experts. --samples keeps
every exchange's times.

With --listen HOST:PORT it accepts the member's connection instead of opening
one (the member dials the rig; see mock_member.py --dial); no dial within
--accept-wait-s is MEMBER_ABSENT.

It never falls back: when the member is lost the run stops at that layer, the
session is parked, and one more EVAL is tried only to record that it is refused
at once. Exit codes: 0 ok, 2 refused, 3 lost, 4 protocol violation, 5 a result
differed from the local evaluation.

Progress lines on stdout ("progress token=T exchanges=E", "idle start") let a
runner time its faults.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import time
from pathlib import Path

from load_wire import split_wire

sw = split_wire()

EXIT = {"ok": 0, "refused": 2, "lost": 3, "violation": 4, "check_failed": 5}


def summary(values: list[float]) -> dict:
    """Nearest-rank percentiles."""
    if not values:
        return {"n": 0}
    s = sorted(values)

    def at(p: float) -> float:
        return s[min(len(s), max(1, math.ceil(p / 100 * len(s)))) - 1]

    return {
        "n": len(s),
        "min": s[0],
        "p50": at(50),
        "p90": at(90),
        "p99": at(99),
        "p99_9": at(99.9),
        "max": s[-1],
        "mean": sum(s) / len(s),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--member", default="", help="host:port to connect to")
    ap.add_argument("--listen", default="", help="host:port: accept the member's dial")
    ap.add_argument("--accept-wait-s", type=float, default=30.0)
    ap.add_argument("--source-addr", default="")
    ap.add_argument("--placement", required=True)
    ap.add_argument("--model-seed", type=int, default=1)
    ap.add_argument("--n-ff", type=int, default=128)
    ap.add_argument("--pool", type=int, default=32)
    ap.add_argument("--tree-commit", default="66c7a780f" + "0" * 31)
    ap.add_argument("--tokens", type=int, default=1112)
    ap.add_argument("--trace", default="", help="rung 1c's trace.bin (one row)")
    ap.add_argument("--reference", default="", help="split-reference's file")
    ap.add_argument(
        "--reference-rel",
        type=float,
        default=0.0,
        help="accept a reply this far off (of the row's largest value); 0: bit for bit",
    )
    ap.add_argument("--samples", default="", help="write every exchange's times (.npz)")
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--remote-mean", type=float, default=4.55)
    ap.add_argument("--trace-seed", type=int, default=7)
    ap.add_argument("--deadline-ms", type=int, default=sw.DEFAULT_DEADLINE_MS)
    ap.add_argument("--keepalive-ms", type=int, default=sw.DEFAULT_KEEPALIVE_MS)
    ap.add_argument("--gap-us", type=float, default=0.0)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--handshake-only", action="store_true")
    ap.add_argument("--hold-s", type=float, default=0.0, help="with --handshake-only")
    ap.add_argument("--idle-after", type=int, default=-1)
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--progress-every", type=int, default=50)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if bool(args.member) == bool(args.listen):
        ap.error("either --member (connect) or --listen (accept the member's dial)")
    if args.rows == 1 and not args.trace:
        ap.error("one row a request replays the trace: give --trace")
    if args.reference and not args.trace:
        ap.error("--reference is of a trace: give --trace")
    return args


class Run:
    def __init__(self, args: argparse.Namespace) -> None:
        for var in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ.setdefault(var, "1")
        import numpy as np

        import mock_model as mm

        self.np = np
        self.args = args
        self.placement = p = mm.load_placement(Path(args.placement))
        self.model = None
        if not (args.no_check or args.handshake_only or args.reference):
            self.model = mm.SyntheticModel(
                seed=args.model_seed, n_embd=p.n_embd, n_ff=args.n_ff, pool=args.pool
            )
        self.reference = None
        if args.trace:
            self.source = mm.TraceFile(Path(args.trace), p)
            if args.reference:
                self.reference = mm.ReferenceFile(
                    Path(args.reference), p.n_embd, len(self.source.records)
                )
        else:
            self.source = mm.SyntheticRequests(
                seed=args.trace_seed,
                placement=p,
                rows=args.rows,
                remote_mean=args.remote_mean,
            )
        self.hello = sw.Hello(
            tree_commit=bytes.fromhex(args.tree_commit),
            model_fingerprint=p.fingerprint,
            placement_hash=p.hash,
            n_embd=p.n_embd,
            k_max=p.k,
            max_rows=args.rows,
            member_index=p.member_index,
            deadline_ms=args.deadline_ms,
            keepalive_ms=args.keepalive_ms,
            client_id=f"mock_client pid {os.getpid()} on {platform.node()}",
        )
        self.expected_resident = p.experts
        self.record: dict = {
            "label": args.label,
            "member": args.member,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "args": vars(args),
            "client": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
            "handshake": None,
            "run": None,
            "lost": None,
            "violation": None,
            "member_stats": None,
            "bye_acknowledged": None,
            "outcome": None,
        }
        self.t_remote_us: list[float] = []
        self.compute_us: list[float] = []
        self.overhead_us: list[float] = []
        self.asked: list[int] = []
        self.layer: list[int] = []
        self.ping_us: list[float] = []
        self.check = {
            "compared": 0,
            "bit_identical": 0,
            "max_abs": 0.0,
            "max_rel": 0.0,
            "failures": 0,
            "first_failures": [],
        }
        self.counts = {
            "tokens_done": 0,
            "exchanges": 0,
            "layers_without_exchange": 0,
            "rows": 0,
            "pairs": 0,
            "bytes_up": 0,
            "bytes_down": 0,
        }
        self.at: dict = {}

    # ---------------------------------------------------------- phases

    def attach(self) -> sw.MemberSession | None:
        self.t_handshake = time.perf_counter()
        try:
            if self.args.listen:
                session = self.accept_member()
            else:
                session = sw.attach(
                    self.args.member,
                    self.hello,
                    expected_resident=self.expected_resident,
                    source_addr=self.args.source_addr or None,
                )
        except sw.SplitRefused as exc:
            self.record["handshake"] = {
                "ok": False,
                "elapsed_ms": (time.perf_counter() - self.t_handshake) * 1e3,
                "check": exc.check.name,
                "expected": exc.expected,
                "got": exc.got,
                "reason": exc.reason,
                "message": str(exc),
            }
            self.record["outcome"] = "refused"
            return None
        except sw.ProtocolViolation as exc:
            self.record["handshake"] = {"ok": False, "violation": str(exc)}
            self.record["outcome"] = "violation"
            return None
        r = session.ready
        self.record["handshake"] = {
            "ok": True,
            "elapsed_ms": (time.perf_counter() - self.t_handshake) * 1e3,
            "ready": {
                "version": r.version,
                "n_embd": r.n_embd,
                "experts_resident": r.experts_resident,
                "max_rows": r.max_rows,
                "bytes_wired": r.bytes_wired,
                "build_id": r.build_id,
                "device": r.device,
            },
        }
        return session

    def accept_member(self) -> sw.MemberSession:
        """Wait for the member's dial, then run the handshake on it; the
        deadline starts at the accept."""
        host, port = sw.parse_endpoint(self.args.listen)
        ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ls.bind((host, port))
        ls.listen(1)
        ls.settimeout(self.args.accept_wait_s)
        print(f"listening {self.args.listen}", flush=True)
        try:
            sock, addr = ls.accept()
        except TimeoutError as exc:
            raise sw.SplitRefused(
                self.args.listen,
                sw.Check.MEMBER_ABSENT,
                reason=f"no member dialled in within {self.args.accept_wait_s:g} s",
            ) from exc
        finally:
            ls.close()
        self.record["accept_wait_ms"] = (time.perf_counter() - self.t_handshake) * 1e3
        self.t_handshake = time.perf_counter()  # the handshake's deadline starts here
        member = f"{addr[0]}:{addr[1]}"
        self.record["member"] = member
        return sw.attach_on(
            sock, member, self.hello, expected_resident=self.expected_resident
        )

    def verify(self, layer: int, ids, weights, x, index, y_bytes) -> None:
        np = self.np
        y = np.frombuffer(y_bytes, dtype=np.float32).reshape(self.args.rows, -1)
        c = self.check
        if self.reference is not None:
            if not self.reference.flags[index].all():
                c["not_in_reference"] = c.get("not_in_reference", 0) + 1
                return
            self.compare_reference(layer, ids, index, y)
            return
        ref = self.model.weighted_sum(layer, ids, weights, x)
        c["compared"] += 1
        if np.array_equal(y, ref):
            c["bit_identical"] += 1
            return
        diff = float(np.max(np.abs(y - ref)))
        scale = float(np.max(np.abs(ref))) or 1.0
        c["max_abs"] = max(c["max_abs"], diff)
        c["max_rel"] = max(c["max_rel"], diff / scale)
        if not np.allclose(y, ref, rtol=1e-4, atol=1e-5 * scale):
            c["failures"] += 1
            if len(c["first_failures"]) < 5:
                c["first_failures"].append(
                    {"layer": layer, "max_abs": diff, "max_ref": scale}
                )

    def compare_reference(self, layer: int, ids, index, y) -> None:
        np = self.np
        c = self.check
        ref = np.array(self.reference.y[index])
        ref[~(ids >= 0).any(axis=1)] = 0.0  # the run has -0.0 where nothing is asked
        c["compared"] += 1
        if y.tobytes() == ref.tobytes():
            c["bit_identical"] += 1
            return
        diff = np.max(np.abs(y - ref), axis=1)
        rel = float(np.max(diff / np.maximum(np.max(np.abs(ref), axis=1), 1e-30)))
        c["max_abs"] = max(c["max_abs"], float(np.max(diff)))
        c["max_rel"] = max(c["max_rel"], rel)
        # not (<=): a NaN fails
        if not (self.args.reference_rel > 0 and rel <= self.args.reference_rel):
            c["failures"] += 1
            if len(c["first_failures"]) < 5:
                c["first_failures"].append(
                    {"layer": layer, "first_record": int(index[0]), "rel": rel}
                )

    def idle(self, session: sw.MemberSession) -> None:
        print("idle start", flush=True)
        self.at["idle_start_wall"] = time.time()
        end = time.perf_counter() + self.args.idle_s
        while time.perf_counter() < end:
            time.sleep(0.02)
            t = time.perf_counter_ns()
            if session.tick():
                self.ping_us.append((time.perf_counter_ns() - t) / 1e3)
        print("idle end", flush=True)

    def token_done(self, session: sw.MemberSession) -> None:
        a = self.args
        self.counts["tokens_done"] += 1
        done = self.counts["tokens_done"]
        if a.progress_every and done % a.progress_every == 0:
            print(
                f"progress token={done} exchanges={self.counts['exchanges']}",
                flush=True,
            )
        if done - 1 == a.idle_after:
            self.idle(session)

    def replay(self, session: sw.MemberSession) -> None:
        np = self.np
        a = self.args
        p = self.placement
        bytes_per = sw.eval_body_size(a.rows, p.k, p.n_embd) + sw.HEADER_SIZE
        down_per = sw.result_body_size(a.rows, p.n_embd) + sw.HEADER_SIZE
        current = None
        if a.trace:
            requests = self.source.requests(a.tokens, a.rows)
        else:
            requests = self.source.requests(a.tokens)
        checks = self.model is not None or self.reference is not None
        for token, layer, req, index in requests:
            if token != current:
                if current is not None:
                    self.token_done(session)
                current = token
            if req is None:
                self.counts["layers_without_exchange"] += 1
                continue
            ids, weights, x = req
            self.at = {"token": token, "layer": layer}
            res = session.eval(layer, ids, weights, x, k=p.k, n_rows=a.rows)
            self.counts["exchanges"] += 1
            self.counts["rows"] += a.rows
            asked = int(np.count_nonzero(ids >= 0))
            self.counts["pairs"] += asked
            self.asked.append(asked)
            self.layer.append(layer)
            self.counts["bytes_up"] += bytes_per
            self.counts["bytes_down"] += down_per
            t_us = res.t_remote_ns / 1e3
            self.t_remote_us.append(t_us)
            self.compute_us.append(float(res.compute_us))
            self.overhead_us.append(t_us - res.compute_us)
            if checks:
                self.verify(layer, ids, weights, x, index, res.y)
            if a.gap_us:
                # busy, as the rig's decode is: a sleeping core would answer slower
                end = time.perf_counter_ns() + int(a.gap_us * 1e3)
                while time.perf_counter_ns() < end:
                    pass
        if current is not None:
            self.token_done(session)

    def run(self) -> int:
        session = self.attach()
        if session is None:
            return self.finish()
        if self.args.handshake_only:
            if self.args.hold_s:
                print("idle start", flush=True)
                end = time.perf_counter() + self.args.hold_s
                while time.perf_counter() < end:
                    time.sleep(0.02)
                    session.tick()
            self.record["bye_acknowledged"] = session.close()
            self.record["outcome"] = "ok"
            return self.finish()
        t0 = time.perf_counter()
        try:
            self.replay(session)
        except (sw.MemberLost, sw.ProtocolViolation) as exc:
            detected = time.time()
            key = "lost" if isinstance(exc, sw.MemberLost) else "violation"
            entry = {
                "type": type(exc).__name__,
                "message": str(exc),
                "detected_wall": detected,
                "at": dict(self.at),
            }
            if isinstance(exc, sw.MemberLost):
                entry.update(
                    kind=exc.kind.value,
                    detail=exc.detail,
                    during=exc.during,
                    elapsed_ms=exc.elapsed_ms,
                )
            else:
                entry.update(
                    code=exc.code.name, from_member=exc.from_member, detail=exc.detail
                )
            entry["after_loss_probe"] = self.probe(session, exc)
            self.record[key] = entry
            self.record["outcome"] = key
        self.record["run"] = self.run_record(time.perf_counter() - t0, session)
        if self.record["outcome"] is None:
            try:
                self.record["member_stats"] = session.stats()
            except sw.SplitError as exc:
                self.record["member_stats"] = {"error": str(exc)}
            self.record["bye_acknowledged"] = session.close()
            failed = self.check["failures"] > 0
            self.record["outcome"] = "check_failed" if failed else "ok"
        return self.finish()

    def probe(self, session: sw.MemberSession, failure: Exception) -> dict:
        """The parked session must refuse at once with the same failure; it
        never reconnects and never evaluates locally in the member's place."""
        np = self.np
        a = self.args
        p = self.placement
        layer = p.layers[0]
        ids = np.full((a.rows, p.k), -1, dtype=np.int32)
        ids[:, 0] = p.held[layer][0]
        weights = np.ones((a.rows, p.k), dtype=np.float32)
        x = np.zeros((a.rows, p.n_embd), dtype=np.float32)
        t = time.perf_counter_ns()
        try:
            session.eval(layer, ids, weights, x, k=p.k, n_rows=a.rows)
        except sw.SplitError as exc:
            return {
                "refused": True,
                "same_failure": exc is failure,
                "elapsed_us": (time.perf_counter_ns() - t) / 1e3,
            }
        return {"refused": False}

    def by_pairs(self) -> dict:
        """One-row exchanges by how many experts they asked."""
        np = self.np
        asked = np.array(self.asked)
        out = {}
        for n in np.unique(asked).tolist() if self.args.rows == 1 else []:
            sel = np.flatnonzero(asked == n)
            out[str(n)] = {
                "t_remote_us": summary([self.t_remote_us[i] for i in sel]),
                "member_compute_us": summary([self.compute_us[i] for i in sel]),
            }
        return out

    def run_record(self, wall_s: float, session: sw.MemberSession) -> dict:
        if self.args.samples:
            self.np.savez_compressed(
                self.args.samples,
                t_remote_us=self.np.array(self.t_remote_us, "f4"),
                compute_us=self.np.array(self.compute_us, "f4"),
                asked=self.np.array(self.asked, "i4"),
                layer=self.np.array(self.layer, "i4"),
            )
        return {
            **self.counts,
            "by_pairs": self.by_pairs(),
            "wall_s": wall_s,
            "session": {
                "requests": session.requests,
                "rows": session.rows,
                "pings": session.pings,
                "near_deadline": session.near_deadline,
                "conn_bytes_out": session.conn.bytes_out,
                "conn_bytes_in": session.conn.bytes_in,
            },
            "t_remote_us": summary(self.t_remote_us),
            "member_compute_us": summary(self.compute_us),
            "overhead_us": summary(self.overhead_us),
            "ping_us": summary(self.ping_us),
            "check": None if self.args.no_check else self.check,
        }

    def finish(self) -> int:
        self.record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        out = Path(self.args.out)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(self.record, indent=1, sort_keys=True) + "\n")
        tmp.replace(out)
        outcome = self.record["outcome"]
        print(f"outcome {outcome}", flush=True)
        return EXIT[outcome]


def main() -> None:
    raise SystemExit(Run(parse_args()).run())


if __name__ == "__main__":
    main()
