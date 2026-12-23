#!/usr/bin/env python3
"""Rung A1 of the rig + Mac split plan (2026-12-22): shape A at the I/O level.

The question (the operator's): does a network link to the Mac, used as a fourth "drive" beside
the rig's three-NVMe stripe, add to or take from what the rig can read a second? Every path
from the Mac into the rig is a chipset device, behind the same DMI link as two of the three
stripe members (plan section 3.5). CPU and disk only: no GPU, no model, no model files on the
Mac (the sender serves synthetic bytes from memory).

    rung_a1.py run --link lan                    every arm over the wired LAN (enp7s0 <-> en0)
    rung_a1.py run --link tb --mac-addr A        the same over Thunderbolt (see rung_a1_tb.sh)
    rung_a1.py run --link lan --plan interference   drives alone / beside the link, alternated
    rung_a1.py report DIR                        the tables again from a run's records
    rung_a1.py mac-stop                          stop the Mac's sender by its recorded pid

Pieces, beside this file: a1_read.c (the rig's reader: the stripe read the loader's way, the
link's chunks, or both, coupled as a fourth member or uncoupled), a1_sender.c (the Mac's byte
sender), a1_proto.h (their protocol). This driver
  - builds a1_read on the rig and a1_sender on the Mac (through mac.sh, $A1_MAC_SH);
  - starts the sender from an SSH session it holds open while the sender runs (macOS Local
    Network privacy cuts a detached process off the LAN once that session ends; rung 0), held to
    the link's interface (IP_BOUND_IF) and dialing out to the reader's listener (the Mac's
    application firewall prompts on its screen for an inbound connection; rung 0);
  - before each arm waits until the link and the drives are quiet (rung 0 shares the LAN);
  - runs each arm (2 s warm-up, 20 s window) in its own systemd scope with MemoryMax=8G;
  - reads both ends' interface counters around each arm, so the record shows which interface
    carried the bytes;
  - stops the sender by its pid and writes summary.json and summary.md.

The arms, at 128 KiB chunks (the loader's generation reads) and at 1 MiB (its prompt waves):
  stripe          the three-member stripe alone, 12 loads in flight, 32 readers
  net_cN          the link alone on N connections (1, 4, 8): the member's own rate B
  stripe+net      the stripe and the link at once, uncoupled: is the sum the parts?
  fourway         every load takes a quarter of its chunks from the link: an equal fourth member
  weighted        every load takes B / (S + B) of its chunks from the link: the best a fourth
                  member can add (S, B from this run's stripe and best link arms)
  chip2           the two chipset drives' own filesystems alone, as a two-member RAID0 of them
                  (512 KiB units), 64 readers (step 40's DMI test)
  chip2+net       the two chipset drives and the link at once: the DMI ceiling, probed directly
  stripe_end      the stripe again, last: the window's drift
A 5 s stripe read primes the drives first (kept in the records, not in the tables).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = Path.home() / "tmp/rig_mac_split_20261222/rungA1"
BIN = RECORDS / "bin"
MAC_DIR = "$HOME/tmp/rig_mac_split_20261222/p4"
MAC_SH = os.environ.get(
    "A1_MAC_SH", "/tmp/claude-1000/s/965339193835/scratchpad/mac.sh"
)
PORT = 47640  # the reader's listener on the rig (rung 0 uses 47613)
RUNG0_PORT = 47613
PACK_DIR = "/mnt/stream/mimo-v2.6-pro-rl-pack3"
RECORD_KIB = 17724  # a plain file's record: the pack's mean record, ~18.15 MB
# The two chipset drives' own filesystems, two files each, in turn (drive A, B, A, B): the second
# 4 TB (serial 233105801399, /mnt/rockolmo) and the 2 TB boot drive (24072A800397, /home). The
# reader lays each record over them in 512 KiB units (--interleave-kib), a RAID0 of the two
# chipset drives read the loader's way; a record wholly in one file kept the readers on one drive
# at a time (7.8 GB/s on 12-22 against step 40's 13.4). Read-only, O_DIRECT.
CHIP_FILES = [
    "/mnt/rockolmo/models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00002-of-00007.gguf",
    "/home/lah-rb/flux2-hi3dgen/comfyui/models/unet/flux2-dev-Q6_K.gguf",
    "/mnt/rockolmo/models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00003-of-00007.gguf",
    "/home/lah-rb/flux2-hi3dgen/comfyui/models/text_encoders/"
    "mistral_3_small_flux2_fp8.safetensors",
]
CHIP_INTERLEAVE_KIB = 512  # the stripe's own md chunk
# Raptor Lake + Z790: the CPU's root ports are 00:01.x and 00:06.0; 00:1a-00:1d are the
# chipset's, behind DMI 4.0 x8 (plan section 3.5).
CPU_ROOT_DEVICES = {0x01, 0x06}
LINKS = {
    # mac_addr is this network's own and is not written here: --mac-addr gives it (refused when missing).
    "lan": {"rig_if": "enp7s0", "mac_if": "en0", "mac_addr": None},
    "tb": {"rig_if": "thunderbolt0", "mac_if": "bridge0", "mac_addr": None},
}
MAC_IFS = ["en0", "en1", "bridge0"]
WARMUP = (
    2.0  # the arms' warm-up and window (--warmup / --seconds change them for a smoke)
)
SECONDS = 20.0
ctx_window = {"warmup": WARMUP, "seconds": SECONDS}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


# ------------------------------------------------------------------ the rig's side


def read_text(path: str) -> str:
    with open(path) as f:
        return f.read()


def pci_root(sys_path: str) -> tuple[str, str]:
    real = os.path.realpath(sys_path)
    m = re.search(
        r"/pci[0-9a-f]{4}:[0-9a-f]{2}/([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])",
        real,
    )
    if not m:
        return "?", "?"
    dev = int(m.group(1).split(":")[2].split(".")[0], 16)
    return m.group(1), "cpu" if dev in CPU_ROOT_DEVICES else "chipset"


def topology() -> dict:
    disks = {}
    for name in sorted(os.listdir("/sys/block")):
        if re.fullmatch(r"nvme\d+n\d+", name):
            root, side = pci_root("/sys/block/" + name)
            serial = read_text(f"/sys/block/{name}/device/serial").strip()
            disks[name] = {"serial": serial, "root_port": root, "side": side}
    nets = {}
    for name in sorted(os.listdir("/sys/class/net")):
        root, side = pci_root("/sys/class/net/" + name)
        speed = None
        try:
            speed = int(read_text(f"/sys/class/net/{name}/speed"))
        except (OSError, ValueError):
            pass
        nets[name] = {"root_port": root, "side": side, "speed_mbps": speed}
    md = read_text("/proc/mdstat")
    return {"disks": disks, "nets": nets, "mdstat": md}


def rig_ifs() -> dict:
    out = {}
    for name in os.listdir("/sys/class/net"):
        base = f"/sys/class/net/{name}/statistics/"
        out[name] = {k: int(read_text(base + k)) for k in ("rx_bytes", "tx_bytes")}
    return out


def rig_disk_sectors() -> dict:
    out = {}
    for line in read_text("/proc/diskstats").splitlines():
        f = line.split()
        if re.fullmatch(r"nvme\d+n\d+", f[2]):
            out[f[2]] = int(f[5])
    return out


def cpu_jiffies() -> list[int]:
    return [int(x) for x in read_text("/proc/stat").splitlines()[0].split()[1:9]]


def if_ipv4(ifname: str) -> str | None:
    p = subprocess.run(
        ["ip", "-4", "-o", "addr", "show", "dev", ifname],
        capture_output=True,
        text=True,
    )
    m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", p.stdout)
    return m.group(1) if m else None


def established_to(mac_addr: str) -> list[str]:
    """Established TCP connections on the rig that talk to the Mac or use rung 0's port."""
    p = subprocess.run(
        ["ss", "-Htn", "state", "established"], capture_output=True, text=True
    )
    hits = []
    for line in p.stdout.splitlines():
        f = line.split()
        if len(f) < 4:
            continue
        local, peer = f[-2], f[-1]
        if peer.endswith(":22"):
            continue  # SSH (mac.sh, rung 0's held session)
        if local.endswith(f":{RUNG0_PORT}") or peer.startswith(mac_addr + ":"):
            hits.append(line.strip())
    return hits


def quiet_check(link: dict, max_wait_s: float = 1800.0) -> dict:
    """Wait until the link and the drives are quiet: nothing else (rung 0) may share the arm."""
    t_start = time.time()
    while True:
        a_if, a_d, a_c, t0 = rig_ifs(), rig_disk_sectors(), cpu_jiffies(), time.time()
        time.sleep(2.0)
        b_if, b_d, b_c = rig_ifs(), rig_disk_sectors(), cpu_jiffies()
        dt = time.time() - t0
        dc = [b - a for a, b in zip(a_c, b_c)]
        hz = os.sysconf("SC_CLK_TCK")
        ifn = link["rig_if"]
        net = (
            b_if[ifn]["rx_bytes"]
            - a_if[ifn]["rx_bytes"]
            + b_if[ifn]["tx_bytes"]
            - a_if[ifn]["tx_bytes"]
        ) / dt
        disk = sum(b_d[k] - a_d.get(k, b_d[k]) for k in b_d) * 512 / dt
        conns = established_to(link["mac_addr"])
        rec = {
            "link_Bps": net,
            "disk_read_Bps": disk,
            "busy_cores": (dc[0] + dc[1] + dc[2] + dc[5] + dc[6] + dc[7]) / hz / dt,
            "conns": conns,
            "waited_s": time.time() - t_start,
        }
        if net < 2e6 and disk < 200e6 and not conns:
            return rec
        if time.time() - t_start > max_wait_s:
            raise SystemExit(
                f"the link or the drives stayed busy for {max_wait_s:.0f} s: {rec}"
            )
        log(
            f"  busy (link {net / 1e6:.1f} MB/s, drives {disk / 1e6:.0f} MB/s, "
            f"{len(conns)} connections): waiting 20 s"
        )
        time.sleep(20.0)


def build_reader() -> Path:
    BIN.mkdir(parents=True, exist_ok=True)
    out = BIN / "a1_read"
    cmd = [
        "gcc",
        "-O2",
        "-Wall",
        "-Wextra",
        "-pthread",
        "-o",
        str(out),
        str(HERE / "a1_read.c"),
        "-lm",
    ]
    subprocess.run(cmd, check=True)
    return out


# ------------------------------------------------------------------ the Mac's side


def mac(script: str, timeout: float = 60.0) -> str:
    if not os.path.exists(MAC_SH):
        raise SystemExit(
            f"no mac.sh at {MAC_SH}: set A1_MAC_SH to the Mac's access script"
        )
    p = subprocess.run(
        [MAC_SH, "bash -s"],
        input=script,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if p.returncode != 0:
        raise RuntimeError(
            f"mac script failed ({p.returncode}): {p.stderr.strip()[-2000:]}"
        )
    return p.stdout


def mac_deploy() -> str:
    """Copy the sender's source to the Mac and build it there."""
    parts = [f'set -u\nD="{MAC_DIR}"\nmkdir -p "$D/src"']
    for name in ("a1_proto.h", "a1_sender.c"):
        text = (HERE / name).read_text()
        if "\nA1EOF\n" in text:
            raise SystemExit(f"{name} contains the heredoc marker")
        parts.append(f"cat > \"$D/src/{name}\" <<'A1EOF'\n{text}A1EOF")
    parts.append(
        'cc -O2 -Wall -o "$D/a1_sender" "$D/src/a1_sender.c" -lpthread 2>&1 && echo BUILD_OK\n'
        'shasum -a 256 "$D/src/a1_sender.c" "$D/src/a1_proto.h"'
    )
    out = mac("\n".join(parts) + "\n", timeout=120)
    if "BUILD_OK" not in out:
        raise SystemExit("the sender did not build on the Mac:\n" + out)
    return out


def mac_counters() -> dict:
    script = "\n".join(
        f"netstat -ibn -I {i} 2>/dev/null | "
        f'awk \'$3 ~ /^<Link#/ {{print "IF", "{i}", $5, $7, $8, $10}}\''
        for i in MAC_IFS
    )
    out = {"t": time.time(), "ifs": {}}
    for line in mac(script + "\n").splitlines():
        f = line.split()
        if len(f) == 6 and f[0] == "IF":
            out["ifs"][f[1]] = {
                "rx_packets": int(f[2]),
                "rx_bytes": int(f[3]),
                "tx_packets": int(f[4]),
                "tx_bytes": int(f[5]),
            }
    return out


class MacSender:
    """The sender, started from an SSH session held open until it exits; stopped by its pid."""

    def __init__(
        self, rig_addr: str, mac_addr: str, mac_if: str, max_life: float
    ) -> None:
        self.rig_addr, self.mac_addr, self.mac_if = rig_addr, mac_addr, mac_if
        self.max_life = max_life
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None
        self.lines: list[str] = []

    def start(self) -> int:
        args = [
            "./a1_sender",
            "--dial",
            f"{self.rig_addr}:{PORT}",
            "--source",
            self.mac_addr,
            "--bound-if",
            self.mac_if,
            "--buffer-mib",
            "256",
            "--max-life",
            str(int(self.max_life)),
            "--detach",
            "--pidfile",
            "sender.pid",
            "--log",
            "sender.log",
        ]
        script = f"""set -u
cd "{MAC_DIR}" || exit 1
if [ -f sender.pid ] && kill -0 "$(cat sender.pid)" 2>/dev/null; then
  echo "REFUSED a sender is already running as pid $(cat sender.pid)"; exit 1
fi
{shlex.join(args)} || exit 1
pid=$(cat sender.pid)
echo "HOLDING $pid"
while kill -0 "$pid" 2>/dev/null; do sleep 2; done
echo "ENDED $pid"
"""
        self.proc = subprocess.Popen(
            [MAC_SH, "bash -s"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.proc.stdin.write(script)
        self.proc.stdin.close()
        deadline = time.time() + 60
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                break
            self.lines.append(line.rstrip())
            if line.startswith("HOLDING "):
                self.pid = int(line.split()[1])
                return self.pid
            if line.startswith("REFUSED"):
                break
        raise SystemExit("the sender did not start:\n" + "\n".join(self.lines))

    def stop(self) -> str:
        if self.pid is None:
            return "not started"
        out = mac(f"""cd "{MAC_DIR}" || exit 1
pid={self.pid}
kill -TERM "$pid" 2>/dev/null
i=0
while kill -0 "$pid" 2>/dev/null && [ $i -lt 40 ]; do sleep 0.25; i=$((i+1)); done
if kill -0 "$pid" 2>/dev/null; then echo "STILL_RUNNING $pid"; else echo "STOPPED $pid"; fi
tail -3 sender.log
""")
        if self.proc is not None:
            try:
                self.proc.wait(timeout=30)
                self.lines += self.proc.stdout.read().splitlines()
            except subprocess.TimeoutExpired:
                self.lines.append("(the held session did not end within 30 s)")
        return out


def mac_stop_recorded() -> str:
    """Stop a sender left running, by the pid in its pid file."""
    return mac(f"""cd "{MAC_DIR}" || exit 1
[ -f sender.pid ] || {{ echo "no pid file: nothing running"; exit 0; }}
pid=$(cat sender.pid)
kill -TERM "$pid" 2>/dev/null
i=0
while kill -0 "$pid" 2>/dev/null && [ $i -lt 40 ]; do sleep 0.25; i=$((i+1)); done
if kill -0 "$pid" 2>/dev/null; then echo "STILL_RUNNING $pid"; else echo "STOPPED $pid"; fi
""")


# ------------------------------------------------------------------ arms


def plan_arms(chunks: list[int], conns_list: list[int]) -> list[dict]:
    arms = []
    for c in chunks:
        arms.append(
            {"name": f"stripe_{c}k", "source": "stripe", "chunk": c, "loads": 12}
        )
        for n in conns_list:
            arms.append(
                {
                    "name": f"net_{c}k_c{n}",
                    "source": "stripe",
                    "chunk": c,
                    "loads": 12,
                    "share": 1.0,
                    "conns": n,
                }
            )
        arms.append(
            {
                "name": f"stripe+net_{c}k",
                "source": "stripe",
                "chunk": c,
                "loads": 12,
                "net_loads": 12,
                "conns": "best",
            }
        )
        arms.append(
            {
                "name": f"fourway_{c}k",
                "source": "stripe",
                "chunk": c,
                "loads": 12,
                "share": 0.25,
                "conns": "best",
            }
        )
        arms.append(
            {
                "name": f"weighted_{c}k",
                "source": "stripe",
                "chunk": c,
                "loads": 12,
                "share": "weighted",
                "conns": "best",
            }
        )
        arms.append(
            {
                "name": f"chip2_{c}k",
                "source": "chip2",
                "chunk": c,
                "loads": 24,
                "readers": 64,
            }
        )
        arms.append(
            {
                "name": f"chip2+net_{c}k",
                "source": "chip2",
                "chunk": c,
                "loads": 24,
                "readers": 64,
                "net_loads": 12,
                "conns": "best",
            }
        )
    arms.append(
        {
            "name": f"stripe_{chunks[0]}k_end",
            "source": "stripe",
            "chunk": chunks[0],
            "loads": 12,
        }
    )
    return arms


def plan_interference(chunks: list[int], repeats: int, conns: int) -> list[dict]:
    """Does the link take from the drives? Each drive set alone and beside the link
    (uncoupled), alternated, the order flipped every other repeat, so the noise band is known.
    """
    arms = []
    for r in range(1, repeats + 1):
        for c in chunks:
            for src, loads, readers in (("stripe", 12, 32), ("chip2", 24, 64)):
                base = {"source": src, "chunk": c, "loads": loads, "readers": readers}
                alone = {**base, "name": f"{src}_{c}k_r{r}"}
                beside = {
                    **base,
                    "name": f"{src}+net_{c}k_r{r}",
                    "net_loads": 12,
                    "conns": conns,
                }
                arms += [alone, beside] if r % 2 else [beside, alone]
    return arms


def resolve(arm: dict, done: dict[str, dict]) -> dict:
    """Fill 'best' connections and the weighted share from this run's earlier arms."""
    arm = dict(arm)
    c = arm["chunk"]
    nets = [s for s in done.values() if s["arm"]["name"].startswith(f"net_{c}k_c")]
    if arm.get("conns") == "best":
        if not nets:
            raise SystemExit(f"{arm['name']}: no link-alone arm at {c} KiB ran first")
        arm["conns"] = max(nets, key=lambda s: s["net_GBps"])["arm"]["conns"]
    if arm.get("share") == "weighted":
        base = done.get(f"stripe_{c}k")
        if base is None or not nets:
            raise SystemExit(
                f"{arm['name']}: needs stripe_{c}k and a link-alone arm first"
            )
        b = max(s["net_GBps"] for s in nets)
        arm["share"] = b / (base["file_GBps"] + b)
    return arm


def reader_cmd(
    arm: dict, out: Path, listen: str, bind_dev: str, reader: Path
) -> list[str]:
    stamp = time.strftime("%H%M%S")
    unit = "a1-" + re.sub(r"[^A-Za-z0-9_.-]", "-", arm["name"]) + "-" + stamp
    cmd = [
        "systemd-run",
        "--user",
        "--scope",
        "-q",
        "-p",
        "MemoryMax=8G",
        f"--unit={unit}",
        str(reader),
    ]
    if arm["source"] == "stripe":
        cmd += ["--pack-dir", PACK_DIR]
    else:
        cmd += [
            "--files",
            ":".join(CHIP_FILES),
            "--record-kib",
            str(RECORD_KIB),
            "--interleave-kib",
            str(CHIP_INTERLEAVE_KIB),
        ]
    cmd += [
        "--chunk-kib",
        str(arm["chunk"]),
        "--readers",
        str(arm.get("readers", 32)),
        "--loads",
        str(arm["loads"]),
        "--share",
        f"{arm.get('share', 0.0):.6f}",
        "--net-loads",
        str(arm.get("net_loads", 0)),
        "--warmup",
        str(ctx_window["warmup"]),
        "--seconds",
        str(arm.get("seconds", ctx_window["seconds"])),
        "--label",
        arm["name"],
        "--out",
        str(out),
    ]
    if arm.get("share", 0.0) > 0 or arm.get("net_loads", 0) > 0:
        cmd += [
            "--listen",
            listen,
            "--bind-dev",
            bind_dev,
            "--conns",
            str(arm["conns"]),
            "--depth",
            "8",
        ]
    return cmd


def run_arm(arm: dict, ctx: dict) -> dict:
    out = ctx["dir"] / "arms" / (arm["name"] + ".json")
    quiet = quiet_check(ctx["link"])
    uses_link = arm.get("share", 0.0) > 0 or arm.get("net_loads", 0) > 0
    mac0 = mac_counters() if uses_link else None
    rig0 = rig_ifs()
    cmd = reader_cmd(arm, out, ctx["listen"], ctx["link"]["rig_if"], ctx["reader"])
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    wall = time.time() - t0
    rig1 = rig_ifs()
    mac1 = mac_counters() if uses_link else None
    # a failed arm still writes its JSON (with its error) unless it failed before the window
    reader = json.loads(out.read_text()) if out.exists() else None
    rec = {
        "arm": arm,
        "cmd": cmd,
        "rc": p.returncode,
        "stdout": p.stdout,
        "stderr": p.stderr,
        "wall_s": wall,
        "quiet": quiet,
        "rig_ifs": [rig0, rig1],
        "mac_ifs": [mac0, mac1],
        "reader": reader,
    }
    out.write_text(json.dumps(rec, indent=1))
    if p.returncode != 0 or reader is None:
        why = (reader or {}).get("error") or p.stderr.strip()[-1500:]
        raise ArmFailed(f"{arm['name']} failed ({p.returncode}): {why}", out)
    return rec


class ArmFailed(Exception):
    def __init__(self, msg: str, record: Path) -> None:
        super().__init__(msg)
        self.record = record


def run_arm_retrying(arm: dict, ctx: dict) -> dict:
    """One retry after a fresh quiet check: on 12-22 a Thunderbolt link event on the Mac reset
    the sender's flows mid-arm. The failed attempt's record is kept beside the arm's."""
    try:
        return run_arm(arm, ctx)
    except ArmFailed as e:
        kept = e.record.with_name(e.record.stem + ".failed1.json")
        if e.record.exists():
            e.record.rename(kept)
        log(f"  {e}; the record is kept as {kept.name}; retrying once")
    try:
        return run_arm(arm, ctx)
    except ArmFailed as e:
        raise SystemExit(str(e)) from None


# ------------------------------------------------------------------ summaries


def parse_disks(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 14:
            out[f[2]] = {"sectors_read": int(f[5]), "io_ticks_ms": int(f[12])}
    return out


def parse_nets(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) == 5:
            out[f[0]] = {"rx_bytes": int(f[1]), "tx_bytes": int(f[2])}
    return out


def summarize(rec: dict, topo: dict, link: dict) -> dict:
    r = rec["reader"]
    w = r["window"]
    secs = w["seconds"]
    s0, s1 = r["snap0"], r["snap1"]
    d0, d1 = parse_disks(s0["diskstats"]), parse_disks(s1["diskstats"])
    disks = {}
    for name, info in topo["disks"].items():
        if name in d0 and name in d1:
            disks[name] = {
                "side": info["side"],
                "serial": info["serial"],
                "GBps": (d1[name]["sectors_read"] - d0[name]["sectors_read"])
                * 512
                / secs
                / 1e9,
                "busy": (d1[name]["io_ticks_ms"] - d0[name]["io_ticks_ms"])
                / 1e3
                / secs,
            }
    n0, n1 = parse_nets(s0["netstats"]), parse_nets(s1["netstats"])
    link_rx = (
        (n1[link["rig_if"]]["rx_bytes"] - n0[link["rig_if"]]["rx_bytes"]) / secs / 1e9
    )
    chip = sum(d["GBps"] for d in disks.values() if d["side"] == "chipset")
    cpu_drive = sum(d["GBps"] for d in disks.values() if d["side"] == "cpu")
    link_side = topo["nets"].get(link["rig_if"], {}).get("side")
    c0, c1 = s0["proc_stat_cpu"], s1["proc_stat_cpu"]
    d = [b - a for a, b in zip(c0, c1)]
    hz = r["clk_tck"]
    proc = (s1["ru_user_s"] + s1["ru_sys_s"] - s0["ru_user_s"] - s0["ru_sys_s"]) / secs
    th = {
        k: (s1["thread_cpu_s"][k] - s0["thread_cpu_s"][k]) / secs
        for k in s0["thread_cpu_s"]
    }
    mac_cores = None
    if (
        r.get("sender_stats0")
        and r.get("sender_stats1")
        and r["sender_stats_seconds"] > 0
    ):
        a, b = r["sender_stats0"], r["sender_stats1"]
        mac_cpu = b["cpu_user_s"] + b["cpu_sys_s"] - a["cpu_user_s"] - a["cpu_sys_s"]
        mac_cores = mac_cpu / r["sender_stats_seconds"]
    lat = r["latency"]

    def ms(key: str, p: str) -> float | None:
        return None if lat.get(key) is None else lat[key][p + "_us"] / 1e3

    rig0, rig1 = rec["rig_ifs"]
    rig_run = {
        i: rig1[i]["rx_bytes"] - rig0[i]["rx_bytes"]
        for i in (link["rig_if"], "wlo1")
        if i in rig0 and i in rig1
    }
    mac_run = None
    m0, m1 = rec["mac_ifs"]
    if m0 and m1:
        mac_run = {
            i: m1["ifs"][i]["tx_bytes"] - m0["ifs"][i]["tx_bytes"]
            for i in m1["ifs"]
            if i in m0["ifs"]
        }
    sender_run = None
    if r.get("sender_stats0") and r.get("sender_stats1"):
        sender_run = r["sender_stats1"]["bytes"] - r["sender_stats0"]["bytes"]
    return {
        "arm": rec["arm"],
        "seconds": secs,
        "file_GBps": w["bytes_file"] / secs / 1e9,
        "net_GBps": w["bytes_net"] / secs / 1e9,
        "total_GBps": (w["bytes_file"] + w["bytes_net"]) / secs / 1e9,
        "loads_a_per_s": w["loads_a"] / secs,
        "loads_b_per_s": w["loads_b"] / secs,
        "payload_mismatch": w["payload_mismatch"],
        "disks": disks,
        "chipset_drives_GBps": chip,
        "cpu_drive_GBps": cpu_drive,
        "link_rx_GBps": link_rx,
        "link_side": link_side,
        "dmi_in_GBps": chip + (link_rx if link_side == "chipset" else 0.0),
        "rig_process_cores": proc,
        "rig_thread_cores": th,
        "rig_busy_cores": (d[0] + d[1] + d[2] + d[5] + d[6] + d[7]) / hz / secs,
        "rig_softirq_cores": d[6] / hz / secs,
        "rig_iowait_cores": d[4] / hz / secs,
        "mac_sender_cores": mac_cores,
        "lat_ms": {
            k: {p: ms(k, p) for p in ("p50", "p90", "p99", "p99_9", "max")}
            for k in lat
            if lat[k] is not None
        },
        "bytes_net_run": w["bytes_net_run"],
        "sender_bytes_run": sender_run,
        "rig_rx_run": rig_run,
        "mac_tx_run": mac_run,
        "conns": r["conns"],
        "quiet": rec["quiet"],
    }


def fmt(x: float | None, nd: int = 3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def lat_pair(s: dict, key: str) -> str:
    v = s["lat_ms"].get(key)
    if not v:
        return "–"
    return f"{v['p50']:.2f} / {v['p99']:.2f} / {v['p99_9']:.2f}"


def report(summaries: list[dict], link: dict) -> str:
    stripe = {
        s["arm"]["chunk"]: s["file_GBps"]
        for s in summaries
        if s["arm"]["name"] == f"stripe_{s['arm']['chunk']}k"
    }
    lines = [
        "### Rates (GB/s = 1e9 B/s, over each arm's 20 s window)",
        "",
        "| arm | chunk | conns | link share | stripe / files | link | total | stripe vs alone "
        "| chipset drives | CPU-lane drive | link rx | DMI in |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        a = s["arm"]
        share = a.get("share", 0.0)
        share_s = "uncoupled" if a.get("net_loads") else f"{share:.4f}"
        vs = ""
        if a["source"] == "stripe" and s["file_GBps"] > 0 and a["chunk"] in stripe:
            vs = f"{(s['file_GBps'] / stripe[a['chunk']] - 1) * 100:+.1f} %"
        lines.append(
            f"| {a['name']} | {a['chunk']} KiB | {a.get('conns', '–')} | {share_s} "
            f"| {fmt(s['file_GBps'])} | {fmt(s['net_GBps'])} | {fmt(s['total_GBps'])} | {vs} "
            f"| {fmt(s['chipset_drives_GBps'])} | {fmt(s['cpu_drive_GBps'])} "
            f"| {fmt(s['link_rx_GBps'])} | {fmt(s['dmi_in_GBps'])} |"
        )
    lines += [
        "",
        "### CPU and latency (p50 / p99 / p99.9 in ms)",
        "",
        "| arm | rig process cores | readers | link threads | rig busy cores "
        "(before the arm) | softirq "
        "| Mac sender cores | stripe chunk read | link chunk reply | load (pool A) "
        "| load (pool B) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        th = s["rig_thread_cores"]
        lines.append(
            f"| {s['arm']['name']} | {fmt(s['rig_process_cores'], 2)} "
            f"| {fmt(th['readers'], 2)} | {fmt(th['conns'], 2)} | {fmt(s['rig_busy_cores'], 2)} "
            f"({fmt(s['quiet'].get('busy_cores'), 2)}) "
            f"| {fmt(s['rig_softirq_cores'], 2)} | {fmt(s['mac_sender_cores'], 2)} "
            f"| {lat_pair(s, 'file_chunk_read')} | {lat_pair(s, 'net_chunk_reply')} "
            f"| {lat_pair(s, 'load_a')} | {lat_pair(s, 'load_b')} |"
        )
    lines += interference_table(summaries)
    rig_if = link["rig_if"]
    lines += [
        "",
        "### Which interface carried the bytes (whole run, warm-up and drain included; GB)",
        "",
        f"| arm | reader's link bytes | sender's bytes | rig {rig_if} rx | rig wlo1 rx "
        "| Mac en0 tx | Mac en1 tx | Mac bridge0 tx | payload mismatches |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        if not s["bytes_net_run"]:
            continue
        m = s["mac_tx_run"] or {}
        g = s["rig_rx_run"]

        def gb(x: int | None) -> str:
            return "–" if x is None else f"{x / 1e9:.3f}"

        lines.append(
            f"| {s['arm']['name']} | {gb(s['bytes_net_run'])} | {gb(s['sender_bytes_run'])} "
            f"| {gb(g.get(rig_if))} | {gb(g.get('wlo1'))} | {gb(m.get('en0'))} "
            f"| {gb(m.get('en1'))} | {gb(m.get('bridge0'))} | {s['payload_mismatch']} |"
        )
    return "\n".join(lines) + "\n"


def mean_sd(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    return m, (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def interference_table(summaries: list[dict]) -> list[str]:
    """The drives alone against the drives beside the uncoupled link, every arm of each kind."""
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for s in summaries:
        a = s["arm"]
        if a.get("net_loads"):
            kind = "beside"
        elif a.get("share", 0.0) == 0.0:
            kind = "alone"
        else:
            continue  # coupled (fourway, weighted) or the link alone
        groups.setdefault((a["source"], a["chunk"]), {}).setdefault(kind, []).append(s)
    lines = [
        "",
        "### Does the link take from the drives? (uncoupled; GB/s, mean ± sd over n arms)",
        "",
        "| drives | chunk | n alone | drives alone | n beside | drives beside the link "
        "| change | link | total beside | DMI in beside |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (src, chunk), g in sorted(groups.items()):
        if not g.get("alone") or not g.get("beside"):
            continue
        a_m, a_sd = mean_sd([s["file_GBps"] for s in g["alone"]])
        b_m, b_sd = mean_sd([s["file_GBps"] for s in g["beside"]])
        link_m, _ = mean_sd([s["net_GBps"] for s in g["beside"]])
        dmi_m, _ = mean_sd([s["dmi_in_GBps"] for s in g["beside"]])
        lines.append(
            f"| {src} | {chunk} KiB | {len(g['alone'])} | {a_m:.3f} ± {a_sd:.3f} "
            f"| {len(g['beside'])} | {b_m:.3f} ± {b_sd:.3f} "
            f"| {b_m - a_m:+.3f} ({(b_m / a_m - 1) * 100:+.1f} %) | {link_m:.3f} "
            f"| {b_m + link_m:.3f} | {dmi_m:.3f} |"
        )
    return lines


def write_summary(run_dir: Path, summaries: list[dict], link: dict) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summaries, indent=1))
    (run_dir / "summary.md").write_text(report(summaries, link))


# ------------------------------------------------------------------ commands


def cmd_run(args: argparse.Namespace) -> None:
    ctx_window["warmup"], ctx_window["seconds"] = args.warmup, args.seconds
    link = dict(LINKS[args.link])
    if args.rig_if:
        link["rig_if"] = args.rig_if
    if args.mac_if:
        link["mac_if"] = args.mac_if
    if args.mac_addr:
        link["mac_addr"] = args.mac_addr
    if not link["mac_addr"]:
        raise SystemExit("--mac-addr is required for this link")
    rig_addr = if_ipv4(link["rig_if"])
    if rig_addr is None:
        raise SystemExit(f"{link['rig_if']} has no IPv4 address: the link is not up")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.records) / f"{args.link}_{stamp}"
    (run_dir / "arms").mkdir(parents=True)
    topo = topology()
    meta = {
        "link": link,
        "rig_addr": rig_addr,
        "port": PORT,
        "started": stamp,
        "topology": topo,
        "argv": sys.argv,
        "warmup_s": args.warmup,
        "seconds": args.seconds,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"records: {run_dir}")
    reader = build_reader()
    log("building the sender on the Mac")
    meta["mac_build"] = mac_deploy()
    chunks = [int(x) for x in args.chunks.split(",")]
    conns_list = [int(x) for x in args.conns.split(",")]
    if args.plan == "interference":
        arms = plan_interference(chunks, args.repeats, args.pair_conns)
    else:
        arms = plan_arms(chunks, conns_list)
    if args.arms:
        keep = args.arms.split(",")
        arms = [a for a in arms if any(a["name"].startswith(k) for k in keep)]
    sender = MacSender(
        rig_addr, link["mac_addr"], link["mac_if"], max_life=args.max_life
    )
    log(
        f"starting the sender: dial {rig_addr}:{PORT} from {link['mac_addr']} on {link['mac_if']}"
    )
    meta["sender_pid"] = sender.start()
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    ctx = {
        "dir": run_dir,
        "link": link,
        "listen": f"{rig_addr}:{PORT}",
        "reader": reader,
    }
    done: dict[str, dict] = {}
    summaries: list[dict] = []
    try:
        # the drives' first seconds after idle read slowly (a 3 s smoke read 3.95 GB/s against
        # 14.7 right after): one stripe read first, kept in the records, out of the tables
        prime = {"name": "prime_stripe", "source": "stripe", "chunk": 128, "loads": 12}
        log("priming the stripe (5 s, not reported)")
        run_arm_retrying({**prime, "seconds": 5.0}, ctx)
        for arm in arms:
            arm = resolve(arm, done)
            log(
                f"arm {arm['name']}: {json.dumps({k: v for k, v in arm.items() if k != 'name'})}"
            )
            rec = run_arm_retrying(arm, ctx)
            s = summarize(rec, topo, link)
            done[arm["name"]] = s
            summaries.append(s)
            write_summary(run_dir, summaries, link)
            log(
                f"  stripe/files {s['file_GBps']:.3f}  link {s['net_GBps']:.3f}  "
                f"total {s['total_GBps']:.3f} GB/s  chipset drives {s['chipset_drives_GBps']:.3f}  "
                f"rig cores {s['rig_process_cores']:.2f}"
            )
    finally:
        log("stopping the sender")
        meta["sender_stop"] = sender.stop()
        meta["sender_session"] = sender.lines
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
        log(meta["sender_stop"].strip().replace("\n", " | "))
    print(report(summaries, link))


def cmd_report(args: argparse.Namespace) -> None:
    run_dir = Path(args.dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    summaries = []
    for path in sorted(
        glob.glob(os.path.join(glob.escape(str(run_dir)), "arms", "*.json")),
        key=os.path.getmtime,
    ):
        rec = json.loads(Path(path).read_text())
        if (
            rec.get("reader")
            and rec.get("rc") == 0
            and not rec["arm"]["name"].startswith("prime")
        ):
            summaries.append(summarize(rec, meta["topology"], meta["link"]))
    write_summary(run_dir, summaries, meta["link"])
    print(report(summaries, meta["link"]))


def cmd_mac_stop(args: argparse.Namespace) -> None:
    print(mac_stop_recorded())


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--link", choices=sorted(LINKS), required=True)
    r.add_argument("--mac-addr", help="the Mac's address on the link (required for tb)")
    r.add_argument("--rig-if", help="the rig's interface on the link")
    r.add_argument("--mac-if", help="the Mac's interface on the link")
    r.add_argument("--records", default=str(RECORDS))
    r.add_argument("--chunks", default="128,1024", help="KiB, comma-separated")
    r.add_argument("--conns", default="1,4,8", help="the link-alone arms' connections")
    r.add_argument("--plan", choices=["full", "interference"], default="full")
    r.add_argument("--repeats", type=int, default=3, help="interference plan")
    r.add_argument("--pair-conns", type=int, default=4, help="interference plan")
    r.add_argument(
        "--arms", help="only arms whose names start with these (comma-separated)"
    )
    r.add_argument(
        "--max-life", type=float, default=3600.0, help="the sender's, seconds"
    )
    r.add_argument("--warmup", type=float, default=WARMUP)
    r.add_argument(
        "--seconds", type=float, default=SECONDS, help="each arm's window (<= 58)"
    )
    rp = sub.add_parser("report")
    rp.add_argument("dir")
    sub.add_parser("mac-stop")
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "mac-stop": cmd_mac_stop}[args.cmd](args)


if __name__ == "__main__":
    main()
