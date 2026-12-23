#!/usr/bin/env python3
"""Rung 2a, the protocol mock CPU to CPU (PLAN.md, "Rung 2"): every scenario
below against a member on this machine (loopback) or on the Mac over the wired
LAN, one record a scenario plus a summary, and the protocol's own cost in
process.

  rung2a.py loopback --records DIR [--only a,b]
  rung2a.py lan --records DIR --mac-sh PATH [--only a,b]
  rung2a.py codec --records DIR

Loopback: the member listens on 127.0.0.1 and the client connects. LAN: the
client listens on the rig's wired address and the member dials it from the Mac's
en0 (IP_BOUND_IF), its SSH session held open until its pid exits; rung 0 found
that the Mac's firewall holds inbound connections to an unlisted Python behind
an on-screen prompt, and that Local Network privacy cuts off a detached process
whose SSH session ended. Members are started detached with a pid file and
signalled by that pid, after checking the pid's command line.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from load_wire import split_wire

sw = split_wire()

HERE = Path(__file__).resolve().parent
PY = sys.executable
WIRE = Path(sw.__file__)
DEADLINE_MS = sw.DEFAULT_DEADLINE_MS
SLACK_MS = 100  # Python's scheduling on top of the deadline
MODEL = {"model_seed": 1, "n_ff": 128, "pool": 32}
RUNG1 = Path("/home/lah-rb/tmp/rig_mac_split_20261222/rung1")
PLACEMENT = RUNG1 / "mimo-v2.6-pro.split-96g.json"
TRACE = RUNG1 / "trace" / "mimo-v2.6-pro.split-96g.trace.bin"
LOOP_PORT = 47620
# The LAN leg's two addresses are this network's own, so they are not written here: the leg reads them from
# the environment and refuses to start without them (main()).
RIG_LAN = os.environ.get("SPLIT_RIG_LAN", "")
MAC_LAN = os.environ.get("SPLIT_MAC_LAN", "")
LAN_PORT = 47622
MAC_IDLE_PORT = 47623  # nothing listens there: the connect-side absent check
MAC_DIR = "~/tmp/rig_mac_split_20261222/p2"


@dataclass
class Scn:
    name: str
    member: list[str] | None  # None: no member at all
    client: list[str]
    expect: tuple
    action: tuple | None = (
        None  # ("token", N, SIG) | ("idle", delay_s, SIG) | ("holder",)
    )
    legs: tuple = ("loopback", "lan")
    timeout_s: float = 300.0
    note: str = ""
    lan_client: list[str] = field(default_factory=list)


HS = ["--handshake-only"]
SCENARIOS = [
    Scn("handshake-ok", [], HS, ("ok",), note="READY, then BYE acknowledged"),
    Scn(
        "refuse-version",
        ["--fault", "wrong-version"],
        HS,
        ("refused", "PROTOCOL_VERSION"),
    ),
    Scn(
        "refuse-placement",
        ["--fault", "wrong-placement"],
        HS,
        ("refused", "PLACEMENT_HASH"),
    ),
    Scn(
        "refuse-fingerprint",
        ["--fault", "wrong-fingerprint"],
        HS,
        ("refused", "MODEL_FINGERPRINT"),
    ),
    Scn("refuse-commit", ["--fault", "wrong-commit"], HS, ("refused", "TREE_COMMIT")),
    Scn("refuse-not-ready", ["--fault", "not-ready"], HS, ("refused", "NOT_READY")),
    Scn(
        "refuse-absent",
        None,
        HS,
        ("refused", "MEMBER_ABSENT"),
        lan_client=["--accept-wait-s", "2"],
        note="loopback: nothing listens; LAN: nobody dials in",
    ),
    Scn(
        "refuse-absent-connect",
        None,
        HS,
        ("refused", "MEMBER_ABSENT"),
        legs=("lan",),
        note="the rig connects to a Mac port where nothing listens",
    ),
    Scn("refuse-mute", ["--fault", "mute"], HS, ("refused", "MEMBER_ABSENT")),
    Scn(
        "refuse-busy",
        [],
        HS,
        ("refused", "BUSY"),
        action=("holder",),
        legs=("loopback",),
        note="a second client while one holds the member",
    ),
    Scn("trace", [], ["--tokens", "1112"], ("ok",), timeout_s=1200),
    Scn(
        "overhead-null",
        ["--compute", "none"],
        ["--tokens", "1112", "--no-check"],
        ("ok",),
        timeout_s=600,
        note="the member answers zeros: the protocol's cost without compute",
    ),
    Scn("batch12", [], ["--rows", "12", "--tokens", "100"], ("ok",), timeout_s=600),
    Scn("wave512", [], ["--rows", "512", "--tokens", "2"], ("ok",), timeout_s=600),
    Scn(
        "slow-1500",
        ["--stall-every", "1000", "--stall-ms", "1500"],
        ["--tokens", "100"],
        ("ok", "slow", 6),
        note="every 1,000th reply 1.5 s late: slow, not lost",
    ),
    Scn(
        "slow-1900",
        ["--stall-at", "300", "--stall-ms", "1900"],
        ["--tokens", "10"],
        ("ok", "slow", 1),
        note="one reply 1.9 s late, 0.1 s inside the deadline",
    ),
    Scn(
        "kill",
        [],
        ["--tokens", "300"],
        ("lost", "closed"),
        action=("token", 100, "KILL"),
    ),
    Scn(
        "cable-stop",
        [],
        ["--tokens", "300"],
        ("lost", "timeout"),
        action=("token", 100, "STOP"),
        note="SIGSTOP stands in for a pulled cable: nothing closes, nothing answers",
    ),
    Scn(
        "idle-kill",
        [],
        ["--tokens", "40", "--idle-after", "19", "--idle-s", "6"],
        ("lost", "closed", "PING"),
        action=("idle", 2.5, "KILL"),
        note="killed while the client idles: the keepalive finds it",
    ),
    Scn(
        "idle-stop",
        [],
        ["--tokens", "40", "--idle-after", "19", "--idle-s", "6"],
        ("lost", "timeout", "PING"),
        action=("idle", 2.5, "STOP"),
    ),
    Scn(
        "member-stop",
        [],
        ["--tokens", "300"],
        ("lost", "stopped"),
        action=("token", 100, "TERM"),
        note="SIGTERM: the member says STOPPING before it goes",
    ),
    Scn("drop", ["--drop-at", "500"], ["--tokens", "300"], ("lost", "closed")),
    Scn("truncate", ["--truncate-at", "500"], ["--tokens", "300"], ("lost", "closed")),
    Scn(
        "stall-past-deadline",
        ["--stall-at", "500", "--stall-ms", "3000"],
        ["--tokens", "300"],
        ("lost", "timeout"),
    ),
    Scn(
        "corrupt",
        ["--corrupt-at", "500"],
        ["--tokens", "300"],
        ("violation", "BAD_FRAME"),
    ),
    Scn(
        "member-error",
        ["--error-at", "500"],
        ["--tokens", "300"],
        ("violation", "INTERNAL"),
    ),
]


def model_args() -> list[str]:
    return [
        "--model-seed",
        str(MODEL["model_seed"]),
        "--n-ff",
        str(MODEL["n_ff"]),
        "--pool",
        str(MODEL["pool"]),
    ]


GEOMETRY: dict = {}
TRACE_IN_USE = TRACE


def sha256_of(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def inputs(placement: Path) -> dict:
    """What this leg ran on: rung 1's placement and trace, by content."""
    content = json.loads(placement.read_text())
    sidecar = Path(str(TRACE_IN_USE) + ".json")
    return {
        "placement": str(placement),
        "placement_sha256": sha256_of(placement),
        "placement_hash": content["hash"],
        "model": {k: content["model"][k] for k in ("name", "fingerprint", "n_embd")},
        "trace": str(TRACE_IN_USE),
        "trace_sidecar": json.loads(sidecar.read_text()) if sidecar.exists() else None,
        "mock_model": MODEL,
    }


# ---------------------------------------------------------------- members


class LocalMember:
    def __init__(self, records: Path, placement: Path) -> None:
        self.records = records
        self.placement = placement
        self.pidfile = records / "member.pid"
        self.pid = 0
        self.logpath: Path | None = None

    def start(self, label: str, extra: list[str]) -> None:
        self.logpath = self.records / f"{label}.member.log"
        self.logpath.unlink(missing_ok=True)
        cmd = [
            PY,
            str(HERE / "mock_member.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(LOOP_PORT),
            "--placement",
            str(self.placement),
            *model_args(),
            *extra,
            "--detach",
            "--pidfile",
            str(self.pidfile),
            "--log",
            str(self.logpath),
            "--max-life",
            "1800",
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        info = json.loads(out.stdout.strip().splitlines()[-1])
        if "member_pid" not in info:
            raise RuntimeError(f"member did not start: {info}")
        self.pid = info["member_pid"]

    def _ours(self) -> bool:
        try:
            cmdline = Path(f"/proc/{self.pid}/cmdline").read_bytes()
        except OSError:
            return False
        return b"mock_member.py" in cmdline

    def signal(self, name: str) -> dict:
        t0 = time.time()
        if not self.pid or not self._ours():
            return {"sent": False, "sent_wall": t0, "done_wall": time.time()}
        os.kill(self.pid, getattr(signal, f"SIG{name}"))
        return {"sent": True, "signal": name, "sent_wall": t0, "done_wall": time.time()}

    def stop(self) -> None:
        if self.pid and self._ours():
            os.kill(self.pid, signal.SIGCONT)
            os.kill(self.pid, signal.SIGTERM)
            for _ in range(30):
                time.sleep(0.1)
                if not self._ours():
                    break
            else:
                os.kill(self.pid, signal.SIGKILL)
        self.pidfile.unlink(missing_ok=True)
        self.pid = 0

    def log_text(self) -> str:
        return (
            self.logpath.read_text() if self.logpath and self.logpath.exists() else ""
        )


class MacMember:
    """The member on the Mac, dialling the rig. Every command goes through
    mac.sh as a bash script on stdin."""

    def __init__(self, mac_sh: str, records: Path, placement: Path) -> None:
        self.mac_sh = mac_sh
        self.records = records
        self.placement = placement
        self.pid = 0
        self.label = ""
        self.hold: subprocess.Popen | None = None
        self.hold_lines: list[str] = []

    def run(self, script: str, timeout: float = 60.0) -> str:
        out = subprocess.run(
            [self.mac_sh, "bash -s"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return out.stdout

    def push(self) -> str:
        files = {
            "split_wire.py": WIRE,
            "load_wire.py": HERE / "load_wire.py",
            "mock_model.py": HERE / "mock_model.py",
            "mock_member.py": HERE / "mock_member.py",
            "placement.json": self.placement,
        }
        parts = [f"set -e\nmkdir -p {MAC_DIR}/run\ncd {MAC_DIR}\n"]
        for name, path in files.items():
            b64 = base64.b64encode(path.read_bytes()).decode()
            parts.append(
                f"base64 -d > {name}.tmp <<'B64'\n{b64}\nB64\nmv {name}.tmp {name}\n"
            )
        parts.append("shasum -a 256 " + " ".join(files) + "\n")
        return self.run("".join(parts))

    def start(self, label: str, extra: list[str]) -> None:
        self.label = label
        args = " ".join(
            [
                "--host",
                MAC_LAN,
                "--dial",
                f"{RIG_LAN}:{LAN_PORT}",
                "--bound-if",
                "en0",
                "--dial-wait-s",
                "30",
                "--placement",
                "placement.json",
                *model_args(),
                *extra,
            ]
        )
        script = f"""set -u
cd {MAC_DIR} || exit 1
rm -f run/member.pid
venv/bin/python mock_member.py {args} --detach --pidfile run/member.pid \\
    --log run/{label}.member.log --max-life 900 || exit 1
pid=$(cat run/member.pid 2>/dev/null)
echo "HOLD pid=$pid"
while [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; do sleep 0.5; done
echo "HOLD done"
"""
        self.hold = subprocess.Popen(
            [self.mac_sh, "bash -s"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.hold.stdin.write(script)
        self.hold.stdin.close()
        self.hold_lines = []
        deadline = time.time() + 60
        while time.time() < deadline:
            line = self.hold.stdout.readline()
            if not line:
                break
            self.hold_lines.append(line.rstrip())
            if line.startswith("{"):
                info = json.loads(line)
                if "member_pid" not in info:
                    raise RuntimeError(f"Mac member did not start: {info}")
                self.pid = info["member_pid"]
                threading.Thread(target=self._drain, daemon=True).start()
                return
        raise RuntimeError(f"Mac member did not start: {self.hold_lines}")

    def _drain(self) -> None:
        for line in self.hold.stdout:
            self.hold_lines.append(line.rstrip())

    def signal(self, name: str) -> dict:
        t0 = time.time()
        out = self.run(f"""pid={self.pid}
cmd=$(ps -p $pid -o command= 2>/dev/null)
case "$cmd" in *mock_member.py*) kill -{name} $pid && echo "SENT {name} $pid";;
  *) echo "NOPROC $pid";; esac
""")
        return {
            "sent": "SENT" in out,
            "signal": name,
            "sent_wall": t0,
            "done_wall": time.time(),
            "reply": out.strip(),
        }

    def stop(self) -> None:
        if self.pid:
            self.run(f"""pid={self.pid}
ours() {{ case "$(ps -p $pid -o command= 2>/dev/null)" in *mock_member.py*) return 0;; esac; return 1; }}
if ours; then kill -CONT $pid; kill -TERM $pid; fi
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do ours || break; sleep 0.2; done
if ours; then kill -KILL $pid; echo KILLED; fi
rm -f {MAC_DIR}/run/member.pid
""")
        if self.hold is not None:
            try:
                self.hold.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.hold.terminate()
                self.hold.wait(timeout=5)
        self.hold = None
        self.pid = 0

    def log_text(self) -> str:
        if not self.label:
            return ""
        return self.run(f"cat {MAC_DIR}/run/{self.label}.member.log 2>/dev/null")


# ---------------------------------------------------------------- one scenario


def client_cmd(leg: str, scn: Scn, placement: Path, out: Path) -> list[str]:
    cmd = [PY, "-u", str(HERE / "mock_client.py"), "--placement", str(placement)]
    cmd += model_args() + ["--label", scn.name, "--out", str(out)]
    if "--rows" not in scn.client:
        cmd += ["--trace", str(TRACE_IN_USE)]
    if leg == "loopback":
        cmd += ["--member", f"127.0.0.1:{LOOP_PORT}"]
    elif scn.name == "refuse-absent-connect":
        cmd += ["--member", f"{MAC_LAN}:{MAC_IDLE_PORT}"]
    else:
        cmd += ["--listen", f"{RIG_LAN}:{LAN_PORT}"] + scn.lan_client
    return cmd + scn.client


def run_scenario(leg: str, scn: Scn, member, placement: Path, records: Path) -> dict:
    out = records / f"{scn.name}.client.json"
    out.unlink(missing_ok=True)
    rec: dict = {
        "scenario": scn.name,
        "leg": leg,
        "note": scn.note,
        "expect": scn.expect,
    }
    holder = None
    lines: list[str] = []
    action: dict | None = None
    t_start = time.time()
    try:
        if leg == "loopback" and scn.member is not None:
            member.start(scn.name, scn.member)
        if scn.action and scn.action[0] == "holder":
            hold_out = records / f"{scn.name}.holder.json"
            hcmd = client_cmd(leg, scn, placement, hold_out) + ["--hold-s", "4"]
            holder = subprocess.Popen(hcmd, stdout=subprocess.PIPE, text=True)
            for line in holder.stdout:
                if line.startswith("idle start"):
                    break
        proc = subprocess.Popen(
            client_cmd(leg, scn, placement, out),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if leg == "lan":
            if scn.name == "refuse-absent-connect" or scn.member is None:
                pass
            else:
                for line in proc.stdout:
                    lines.append(line.rstrip())
                    if line.startswith("listening"):
                        break
                member.start(scn.name, scn.member)
        killed = threading.Event()

        def overdue() -> None:
            killed.set()
            proc.kill()

        timer = threading.Timer(scn.timeout_s, overdue)
        timer.start()
        idle_at = None
        for line in proc.stdout:
            lines.append(line.rstrip())
            if action is None and scn.action and scn.action[0] == "token":
                if line.startswith("progress"):
                    token = int(line.split()[1].split("=")[1])
                    if token >= scn.action[1]:
                        action = member.signal(scn.action[2])
            if action is None and scn.action and scn.action[0] == "idle":
                if line.startswith("idle start"):
                    idle_at = time.time()
                    delay = scn.action[1]
                    action_box: dict = {}

                    def fire(box=action_box) -> None:
                        box.update(member.signal(scn.action[2]))

                    t = threading.Timer(delay, fire)
                    t.start()
                    t.join()
                    action = action_box
        proc.wait()
        timer.cancel()
        t_exit = time.time()
        hung = killed.is_set()
        rec.update(
            client_exit=proc.returncode,
            client_exit_wall=t_exit,
            hung=hung,
            client_stdout_tail=lines[-8:],
            action=action,
            idle_start_wall=idle_at,
            wall_s=t_exit - t_start,
        )
        if holder is not None:
            holder.wait(timeout=30)
            rec["holder"] = json.loads(
                (records / f"{scn.name}.holder.json").read_text()
            ).get("outcome")
    finally:
        member.stop()
    rec["client"] = json.loads(out.read_text()) if out.exists() else None
    rec["member_log"] = member.log_text() if scn.member is not None else ""
    rec["verdict"] = verdict(scn, rec)
    return rec


def verdict(scn: Scn, rec: dict) -> dict:
    notes: list[str] = []
    c = rec.get("client")
    if rec.get("hung") or c is None:
        return {"pass": False, "notes": ["the client hung or wrote no record"]}
    kind = scn.expect[0]
    outcome = c["outcome"]
    ok = outcome == {"ok": "ok", "refused": "refused", "lost": "lost"}.get(kind, kind)
    if not ok:
        notes.append(f"outcome {outcome}, expected {kind}")
    run = c.get("run") or {}
    if kind == "ok":
        chk = run.get("check")
        if chk is not None and (chk["failures"] or not chk["compared"]):
            ok = False
            notes.append(f"check: {chk['failures']} failures of {chk['compared']}")
        if len(scn.expect) > 2 and scn.expect[1] == "slow":
            near = run.get("session", {}).get("near_deadline", 0)
            if near < scn.expect[2]:
                ok = False
                notes.append(
                    f"{near} replies past half the deadline, expected >= {scn.expect[2]}"
                )
            notes.append(
                f"slowest reply {run['t_remote_us']['max'] / 1e3:.1f} ms; not lost"
            )
    elif kind == "refused":
        hs = c.get("handshake") or {}
        if hs.get("check") != scn.expect[1]:
            ok = False
            notes.append(f"refused by {hs.get('check')}, expected {scn.expect[1]}")
        bound = DEADLINE_MS + SLACK_MS
        if "--accept-wait-s" in scn.lan_client and rec["leg"] == "lan":
            bound = 2000 + SLACK_MS
        if hs.get("elapsed_ms", 1e9) > bound:
            ok = False
            notes.append(f"refusal took {hs.get('elapsed_ms'):.0f} ms > {bound}")
        notes.append(f"{hs.get('check')} in {hs.get('elapsed_ms', 0):.1f} ms")
    elif kind == "lost":
        lost = c.get("lost") or {}
        if lost.get("kind") != scn.expect[1]:
            ok = False
            notes.append(f"lost kind {lost.get('kind')}, expected {scn.expect[1]}")
        if len(scn.expect) > 2 and not lost.get("during", "").startswith(scn.expect[2]):
            ok = False
            notes.append(
                f"found during {lost.get('during')}, expected a {scn.expect[2]}"
            )
        if lost.get("elapsed_ms", 1e9) > DEADLINE_MS + SLACK_MS:
            ok = False
            notes.append(f"found {lost.get('elapsed_ms'):.0f} ms after the send")
        probe = lost.get("after_loss_probe") or {}
        if not (probe.get("refused") and probe.get("same_failure")):
            ok = False
            notes.append(f"after the loss the session was not parked: {probe}")
        if run.get("tokens_done", 0) >= int(
            scn.client[scn.client.index("--tokens") + 1]
        ):
            ok = False
            notes.append("the run went on to the end after the loss")
        notes.append(
            f"{lost.get('kind')} during {lost.get('during')}, "
            f"{lost.get('elapsed_ms', 0):.1f} ms after its send; parked probe "
            f"{probe.get('elapsed_us', 0):.1f} us"
        )
        act = rec.get("action")
        if act and act.get("sent"):
            notes.append(
                f"exit {rec['client_exit_wall'] - act['done_wall']:+.3f} s after the "
                f"{act['signal']} returned ({act['done_wall'] - act['sent_wall']:.3f} s to send)"
            )
    elif kind == "violation":
        v = c.get("violation") or {}
        if v.get("code") != scn.expect[1]:
            ok = False
            notes.append(f"violation {v.get('code')}, expected {scn.expect[1]}")
        probe = v.get("after_loss_probe") or {}
        if not (probe.get("refused") and probe.get("same_failure")):
            ok = False
            notes.append(f"after the violation the session was not parked: {probe}")
        notes.append(f"{v.get('code')}: {v.get('detail')}")
    return {"pass": ok, "notes": notes}


def summary_md(leg: str, rows: list[dict]) -> str:
    out = [f"# Rung 2a, {leg} leg\n", "| scenario | pass | notes |", "|---|---|---|"]
    for r in rows:
        v = r["verdict"]
        out.append(
            f"| {r['scenario']} | {'yes' if v['pass'] else 'NO'} | {'; '.join(v['notes'])} |"
        )
    out.append("")
    for r in rows:
        run = ((r.get("client") or {}).get("run")) or {}
        if run.get("exchanges"):
            t = run["t_remote_us"]
            m = run["member_compute_us"]
            o = run["overhead_us"]
            out.append(
                f"- {r['scenario']}: {run['exchanges']} exchanges, {run['rows']} rows, "
                f"{run['pairs']} pairs; t_remote p50/p99/p99.9/max "
                f"{t['p50']:.0f}/{t['p99']:.0f}/{t['p99_9']:.0f}/{t['max']:.0f} us; "
                f"member compute p50/p99 {m['p50']:.0f}/{m['p99']:.0f} us; "
                f"t_remote - compute p50/p99 {o['p50']:.0f}/{o['p99']:.0f} us"
            )
    return "\n".join(out) + "\n"


def run_leg(args: argparse.Namespace) -> int:
    records = Path(args.records) / args.leg
    records.mkdir(parents=True, exist_ok=True)
    global TRACE_IN_USE
    TRACE_IN_USE = Path(args.trace)
    placement = Path(args.placement)
    (records / "inputs.json").write_text(json.dumps(inputs(placement), indent=1) + "\n")
    if args.leg == "loopback":
        member = LocalMember(records, placement)
    else:
        member = MacMember(args.mac_sh, records, placement)
        (records / "mac_push.txt").write_text(member.push())
    only = set(args.only.split(",")) if args.only else None
    rows = []
    for scn in SCENARIOS:
        if args.leg not in scn.legs or (only and scn.name not in only):
            continue
        print(f"== {scn.name}", flush=True)
        rec = run_scenario(args.leg, scn, member, placement, records)
        (records / f"{scn.name}.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(
            f"   {'PASS' if rec['verdict']['pass'] else 'FAIL'}: {rec['verdict']['notes']}"
        )
        rows.append(rec)
    name = "summary" if not only else "summary_" + "_".join(sorted(only))
    (records / f"{name}.md").write_text(summary_md(args.leg, rows))
    (records / f"{name}.json").write_text(
        json.dumps(
            [{"scenario": r["scenario"], **r["verdict"]} for r in rows], indent=1
        )
        + "\n"
    )
    return 0 if all(r["verdict"]["pass"] for r in rows) else 1


# ---------------------------------------------------------------- codec cost


def codec(args: argparse.Namespace) -> int:
    """The protocol's cost per exchange without a network: (a) the codec alone
    (encode and decode of EVAL and RESULT, numpy views of the fields) and
    (b) a full session over an in-process socketpair against a member thread
    that answers zeros."""
    import socket

    import numpy as np

    n_embd, k = GEOMETRY["n_embd"], GEOMETRY["k"]
    out: dict = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "n_embd": n_embd,
        "k": k,
    }
    for rows in (1, 12, 512):
        ids = np.full((rows, k), -1, np.int32)
        ids[:, :3] = [1, 2, 3]
        w = np.ones((rows, k), np.float32)
        x = np.ones((rows, n_embd), np.float32)
        ebuf = memoryview(bytearray(sw.eval_body_size(rows, k, n_embd)))
        rbuf = memoryview(bytearray(sw.result_body_size(rows, n_embd)))
        reps = max(200, 40000 // rows)
        timings = {}
        t = time.perf_counter_ns()
        for _ in range(reps):
            parts = sw.eval_parts(0, k, rows, ids, w, x, n_embd=n_embd)
        timings["eval_encode"] = (time.perf_counter_ns() - t) / reps / 1e3
        off = 0
        for p in parts:
            ebuf[off : off + p.nbytes] = p
            off += p.nbytes
        t = time.perf_counter_ns()
        for _ in range(reps):
            req = sw.decode_eval(ebuf, n_embd=n_embd, k_max=k, max_rows=rows)
            np.frombuffer(req.ids, np.int32).reshape(rows, k)
            np.frombuffer(req.weights, np.float32).reshape(rows, k)
            np.frombuffer(req.x, np.float32).reshape(rows, n_embd)
        timings["eval_decode"] = (time.perf_counter_ns() - t) / reps / 1e3
        t = time.perf_counter_ns()
        for _ in range(reps):
            rparts = sw.result_parts(0, rows, 1, x, n_embd=n_embd)
        timings["result_encode"] = (time.perf_counter_ns() - t) / reps / 1e3
        off = 0
        for p in rparts:
            rbuf[off : off + p.nbytes] = p
            off += p.nbytes
        t = time.perf_counter_ns()
        for _ in range(reps):
            res = sw.decode_result(rbuf, n_embd=n_embd)
            np.frombuffer(res.y, np.float32).reshape(rows, n_embd)
        timings["result_decode"] = (time.perf_counter_ns() - t) / reps / 1e3
        timings["codec_total"] = sum(timings.values())
        timings["socketpair"] = socketpair_session(rows, ids, w, x, socket)
        out[f"rows_{rows}"] = timings
        print(
            rows,
            {
                kk: (round(v, 2) if isinstance(v, float) else v)
                for kk, v in timings.items()
            },
        )
    path = Path(args.records) / "codec.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    return 0


def socketpair_session(rows: int, ids, w, x, socket) -> dict:
    import numpy as np

    n_embd, k = GEOMETRY["n_embd"], GEOMETRY["k"]
    a, b = socket.socketpair()
    for s in (a, b):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 22)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
    ident = sw.MemberIdentity(
        tree_commit=b"\0" * 20,
        model_fingerprint=b"\1" * 32,
        placement_hash=b"\2" * 32,
        member_index=0,
        n_embd=n_embd,
        k_max=k,
        max_rows=rows,
        experts_resident=3,
        bytes_wired=0,
        build_id="bench",
        device="cpu",
    )
    hello = sw.Hello(
        tree_commit=b"\0" * 20,
        model_fingerprint=b"\1" * 32,
        placement_hash=b"\2" * 32,
        n_embd=n_embd,
        k_max=k,
        max_rows=rows,
    )
    y = np.zeros((rows, n_embd), np.float32)

    def member() -> None:
        conn = sw.Conn(b, peer="bench client", spin=False)
        sw.member_handshake(conn, ident, deadline_ns=time.perf_counter_ns() + 2 * 10**9)
        while True:
            try:
                frame = conn.recv(
                    deadline_ns=time.perf_counter_ns() + 10 * 10**9,
                    max_body=sw.eval_body_size(rows, k, n_embd),
                )
            except sw.LinkDown:
                return
            if frame.type is sw.MsgType.BYE:
                conn.close()
                return
            req = sw.decode_eval(frame.body, n_embd=n_embd, k_max=k, max_rows=rows)
            conn.send(
                sw.MsgType.RESULT,
                frame.seq,
                sw.result_parts(req.layer, rows, 0, y, n_embd=n_embd),
                deadline_ns=time.perf_counter_ns() + 2 * 10**9,
            )

    th = threading.Thread(target=member, daemon=True)
    th.start()
    session = sw.attach_on(a, "bench member", hello, expected_resident=3)
    reps = max(200, 20000 // rows)
    samples = []
    for i in range(reps):
        res = session.eval(i % 69, ids, w, x, k=k, n_rows=rows)
        samples.append(res.t_remote_ns / 1e3)
    session.close()
    th.join(timeout=5)
    samples.sort()
    return {
        "n": reps,
        "p50_us": samples[len(samples) // 2],
        "p99_us": samples[int(len(samples) * 0.99)],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("leg", choices=("loopback", "lan", "codec"))
    ap.add_argument("--records", required=True)
    ap.add_argument("--mac-sh", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--placement", default=str(PLACEMENT))
    ap.add_argument("--trace", default=str(TRACE))
    args = ap.parse_args()
    if args.leg == "lan" and not (RIG_LAN and MAC_LAN):
        sys.exit(
            "the lan leg needs SPLIT_RIG_LAN and SPLIT_MAC_LAN (the rig's and the Mac's wired addresses)"
        )
    model = json.loads(Path(args.placement).read_text())["model"]
    GEOMETRY.update(n_embd=model["n_embd"], k=model["n_expert_used"])
    if args.leg == "codec":
        return codec(args)
    if args.leg == "lan" and not args.mac_sh:
        ap.error("the LAN leg needs --mac-sh")
    return run_leg(args)


if __name__ == "__main__":
    raise SystemExit(main())
