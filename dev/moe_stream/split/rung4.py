#!/usr/bin/env python3
"""Rung 4's windows on the rig's cards (PLAN.md section 10; what is expected is in PREDICTION_RUNG4.md).

    rung4.py --mac-sh SH prep                     no card: files, the Mac's member at its full budget, --split-check
    rung4.py --mac-sh SH window --tag NAME [--steps 4c,lean-code2] [--budget-scale 1]
    rung4.py rehearse --rpc-server ... --olmoe ... no card: 4a's, 4c's and a lean step's whole paths on the CPU
    rung4.py plan [--steps ...]                   the steps and their GPU minutes; runs nothing

Run with llmvp's venv, from the checkout whose config is served. Everything is read from the config
(mimo-v2.6-pro-split): the addresses, the placement, the bundle, the model. --tag names the window: its runs go to
--out/NAME and its record to --out/NAME.json. Without --steps a window is the next one, NEXT.

    step              GPU minutes (expected / budget)   what
    4a                  1 / 10   Qwen3-30B-A3B under tensor split, the CPU mock as member: the join, the all-reduces
    4b                  4 / 15   MiMo on the split bundle, the switch off: the stream gate against its own tree's tool
    4c                 19 / 32   MiMo split, exact routing, the real member: ARMS_4C
    4g                  3 / 10   LLMVP boots mimo-v2.6-pro-split on port 8018, one completion, health's block, stop
    lean-code2         91 / 125  what a lean costs with the member in reach, one text a step: LEAN_ARMS
    lean-prose2        91 / 125
    lean-reasoning2    70 / 95

A lean step already recorded for this placement is not run again, and one that was stopped goes on after its last finished
arm; the pooled table is printed after each. rung4_night.sh runs window 2 and the lean steps one after another.

WHAT IT CHECKS BEFORE A CARD IS TOUCHED, and again before every step: no other window of this script (its lock file), both
cards under FREE_MIB, nothing answering on port 8008. It never stops a server: the caller pauses the arm and stops
LLMVP first, and restores both after. It writes under --out only, reads the arm's files never, and stops only
processes it started, by their pids. A step over its budget is stopped and the window ends.

THE MAC'S MEMBER runs under the Mac user's launchd (member_agent.py), so no SSH session has to live as long as it does; it is
started before the first card is touched and held to the end. It refuses to start (and this script then stops, saying why) when a model server answers on the Mac's port 8008 or the 96 GiB do not fit. Nothing here
stops that server.

A step that fails ends the window: what follows would measure a build already known to be wrong. 4a's divergence line and
4c's speeds are readings, not pass lines (PREDICTION_RUNG4.md says why).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

import rung3 as r3
import rung3_real as r3r

HERE = Path(__file__).resolve().parent
LLMVP = HERE.parents[2] / "llmvp"
if str(LLMVP) not in sys.path:
    sys.path.insert(0, str(LLMVP))

CONFIG = "mimo-v2.6-pro-split"
BASE = "mimo-v2.6-pro"


def own_bin(bundle: str) -> Path:
    """Where a bundle's own tree keeps its tools: the tree its manifest names, build/bin."""
    from ouro_llama._lib import resolve_bundle

    return Path(json.loads((resolve_bundle(bundle) / "manifest.json").read_text())["tree"]) / "build" / "bin"


#: 4a's model, small enough to run beside a mock on this machine, in the served model's shape: MXFP4 experts without biases, 8 a token
GATE_MODEL = Path(os.environ.get("SINGLE_COPY_TESTS", "/mnt/rockolmo2/single_copy_test")) / "qwen3/src/qwen3-30b-a3b-MXFP4-00001-of-00006.gguf"  # fmt: skip
#: how a prompt's waves are built. 4a takes these two from the served config: without the first, 12 slots are too few for its waves
WAVES = ("LLAMA_MOE_STREAM_SKIP_WAVES", "LLAMA_MOE_STREAM_WAVE_SUMK")
#: 4a: mean KLD between a prompt read in waves and one token a pass. Rounding: 0.0009 on the cards (2026-12-26), 0.0005
#: on two CPU devices. gpt-oss-20b's biased experts, on a tree that did not refuse them yet: 1.21
SAME_MODEL_KLD = 0.1
#: a card is free under this much in use (the desktop holds about 1 GB of card 0: stripe_window.py's figure)
FREE_MIB = 2000
#: MemFree, not MemAvailable: every run pins 96 GiB at once, and reclaiming them from the page cache meanwhile got a window killed (2026-12-23)
FREE_GIB = 104
PORT = 8018  # 4g's server; never 8008
MOCK_PORT = 47660
#: 4c: (arm, text, tokens, with the member, what differs from the served settings: 12 slots, 114,688, 512-token batches)
NO_GUESSES = {
    "LLAMA_MOE_STREAM_PREFETCH": "0"
}  # and with it the upload-ahead, which takes its guesses
ARMS_4C = (
    ("alone.unseen", "unseen", 256, False, {}),
    ("split.unseen", "unseen", 256, True, {}),
    ("split.unseen.again", "unseen", 256, True, {}),
    ("split.code", "code", 256, True, {}),
    ("alone.reference", "reference", 256, False, {}),
    ("split.reference", "reference", 256, True, {}),
    ("top8.unseen", "unseen", 256, True, {"env": {"LLAMA_MOE_STREAM_UPLOAD_AHEAD_TOP": "8"}}),
    ("noguess.unseen", "unseen", 256, True, {"env": NO_GUESSES}),
    ("noguess.reference", "reference", 256, True, {"env": NO_GUESSES}),
    ("bench.reference", "reference", 256, True, {"slots": 17, "ctx": 8192, "ub": 1}),
)
#: arm -> (tok/s predicted, its band of about 80 %), PREDICTION_RUNG4.md
EXPECTED = {
    "alone.unseen": (2.9, 2.6, 3.3),
    "split.unseen": (4.45, 4.0, 4.9),
    "split.unseen.again": (4.45, 4.0, 4.9),
    "split.code": (4.55, 4.1, 5.0),
    "alone.reference": (2.95, 2.7, 3.2),
    "split.reference": (4.7, 4.2, 5.2),
    "top8.unseen": (4.5, 4.0, 5.0),
    "noguess.unseen": (4.0, 3.5, 4.4),
    "noguess.reference": (4.2, 3.7, 4.7),
    "bench.reference": (5.0, 4.4, 5.6),
}
#: the lean stage: (arm, lean, None on this machine alone, else the split's further environment)
NOT_FAVOURED, FAVOURED = {"LLAMA_MOE_STREAM_SPLIT_LEAN": "0"}, {"LLAMA_MOE_STREAM_SPLIT_LEAN": "1"}  # fmt: skip
LEAN_ARMS = (
    ("alone exact", 0.0, None),
    ("split exact", 0.0, NOT_FAVOURED),
    ("alone lean 0.5", 0.5, None),
    ("not favoured lean 0.5", 0.5, NOT_FAVOURED),
    ("favoured lean 0.5", 0.5, FAVOURED),
    ("alone lean 1", 1.0, None),
    ("not favoured lean 1", 1.0, NOT_FAVOURED),
    ("favoured lean 1", 1.0, FAVOURED),
)
#: a lean step's text (results/lean_quality_texts_20261129): its chunks of 512 tokens, half of each scored
LEAN_TEXTS = {"lean-code2": ("code2", 8), "lean-prose2": ("prose2", 8), "lean-reasoning2": ("reasoning2", 6)}  # fmt: skip
#: 17 slots with one token a pass: the lean record's settings. 17 fit only so (PREDICTION_RUNG4.md, "The slots")
LEAN_SLOTS = 17
STEPS = {
    "4a": (1, 10), "4b": (4, 15), "4c": (19, 32), "4g": (3, 10),
    "lean-code2": (91, 125), "lean-prose2": (91, 125), "lean-reasoning2": (70, 95),
}  # fmt: skip
NEXT = "4c,lean-code2"
#: 4c's texts, in MiMo's template. reference: rung 1's routing log (measure_mimo.py's prompt); code: the first window's
#: 256-token text; unseen: no routing log of it exists
REFERENCE = (
    "You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, "
    "282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band "
    "belongs to which vibrational mode, and say how you would distinguish it from aragonite."
)
CODE = (
    "Write a Python function that parses a CSV file of mineral analyses, groups the rows by locality, and returns the "
    "mean and standard deviation of every oxide. Explain each step, then show how you would test it."
)
UNSEEN = (
    "Explain how a river delta forms, why some deltas are shaped like a bird's foot and others like a fan, and what happens "
    "to a delta when a dam is built upstream. Give two real examples."
)
TEXTS = {"reference": REFERENCE, "code": CODE, "unseen": UNSEEN}
TEMPLATE = "<|im_start|>user\n{}<|im_end|><|im_start|>assistant\n"


class Stop(RuntimeError):
    """The window ends here; the message says why."""


def used_mib() -> list:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return [int(v) for v in out.split()]


def answers(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def mem_free_gib() -> float:
    line = next(ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith("MemFree:"))  # fmt: skip
    return int(line.split()[1]) / 1048576


class Window(r3r.RealRung):
    """rung3.py's runner and comparisons, on the CUDA build and MiMo's config."""

    def __init__(self, a: argparse.Namespace) -> None:
        from core.config import load_named_config

        self.config = load_named_config(CONFIG)
        self.base = load_named_config(BASE)
        m = self.config.model
        split = m.split
        a.model, a.placement = Path(m.path), split.placement
        a.member_addr, a.rig_addr = (
            str(split.members[0].address),
            str(split.listen_address),
        )
        a.port, a.slots, a.threads = split.listen_port, m.moe_stream_slots, 16
        a.bin = a.out / "bin"
        a.mac_model = str(split.members[0].model)
        a.python, a.float_model, a.routing_log = sys.executable, None, None
        from ouro_llama._lib import resolve_bundle

        self.bundle = resolve_bundle(m.ouro_bundle)
        a.commit = json.loads((self.bundle / "manifest.json").read_text())["commit"]
        super().__init__(a)
        self.runs = a.out / a.tag
        self.runs.mkdir(parents=True, exist_ok=True)
        self.env = dict(m.ouro_env)
        self.held_member = None
        self.cards = not a.what == "rehearse"

    # ---------------------------------------------------------------- guards

    def guard(self) -> None:
        if not self.cards:
            return
        used = used_mib()
        if any(v > FREE_MIB for v in used):
            raise Stop(
                f"the cards are in use ({used} MiB): pause the arm and stop LLMVP first"
            )
        if answers(8008):
            raise Stop(
                "a server answers on port 8008: this script stops no server; stop it first"
            )
        if mem_free_gib() < FREE_GIB:
            raise Stop(
                f"{mem_free_gib():.0f} GiB of memory are free (MemFree) and {FREE_GIB} are wanted: drop the page cache first (drop_cache.py)"
            )

    def must(self, leg: str, name: str, ok: bool, detail) -> None:
        self.check(leg, name, ok, detail)
        if not ok:
            raise Stop(f"{leg}: {name}")

    def cuda(self, name: str, *args, env=None, split=False, mock=False, **kw) -> dict:
        """One run of the driver on the cards (or, rehearsing, on two CPU devices)."""
        where = ("--cards",)
        if not self.cards:  # 4a on two CPU devices, the rest on the CPU itself
            where = (*self.rehearsal, "--tensor-split") if self.rehearsal else ()
        keep = self.a.member_addr, self.port
        if mock:
            self.a.member_addr, self.port = "127.0.0.1", MOCK_PORT
        if self.cards:
            from onboarding._gate import worker_env

            env = {
                **(env or {}),
                "CUDA_VISIBLE_DEVICES": "0,1",
                "LD_LIBRARY_PATH": worker_env()["LD_LIBRARY_PATH"],
            }
        try:
            return self.driver(
                name, *where, *args, env=env, split=split,
                build="cuda" if self.cards else "cpu", **kw,
            )  # fmt: skip
        finally:
            self.a.member_addr, self.port = keep

    def tps(self, row: dict) -> float:
        return round((row["positions"] - 1) / (row["gen_ms"] / 1000), 3)

    # ---------------------------------------------------------------- prep: no card

    def prep(self) -> None:
        from inference.split_placement import model_fingerprint, read_placement

        placement = read_placement(self.a.placement)
        mine = model_fingerprint(self.a.model)
        self.must(
            "prep", "the placement is this model's", mine == placement.model_fingerprint,
            {"model": str(self.a.model), "hash": placement.hash},
        )  # fmt: skip
        pack = Path(self.env["LLAMA_MOE_STREAM_PACKED"])
        tokens = LLMVP / "data" / f"{BASE}.tokens.bin"
        needed = [
            self.a.bin / "driver-cuda", self.a.bin / "driver-cpu", self.a.experts, self.a.gate_placement,
            GATE_MODEL, pack, tokens, own_bin(self.config.model.ouro_bundle) / "llama-completion",
        ]  # fmt: skip
        missing = [str(p) for p in needed if not p.exists()]
        self.must("prep", "every file is there", not missing, missing or len(needed))
        self.start_member()
        check = self.split_check()
        self.must(
            "prep", "--split-check against the real member", check.returncode == 0,
            check.stdout.strip().splitlines()[-3:],
        )  # fmt: skip

    def split_check(self) -> subprocess.CompletedProcess:
        done = subprocess.run(
            [sys.executable, "llmvp.py", "--split-check", "--config", CONFIG],
            cwd=LLMVP, capture_output=True, text=True, timeout=120, check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )  # fmt: skip
        (self.runs / "split_check.txt").write_text(done.stdout + done.stderr)
        return done

    def start_member(self) -> None:
        """MiMo's 96 GiB on the Mac. Its first seconds (still loading) must answer NOT_READY."""
        if self.held_member is not None:
            if self.held_member.alive():
                return
            print("the member is gone: it is started again", flush=True)
            self.held_member.stop()
        m = self.held_member = AgentMember(self.a, self.port)
        while "DIAL" not in m.said():
            if not m.alive():
                raise Stop(f"the Mac's member did not start: {m.said()[-600:]}")
            time.sleep(0.5)
        early = self.split_check()
        if "LOADED" not in m.said():
            self.check(
                "prep", "a member still loading answers NOT_READY",
                early.returncode == 1 and "NOT_READY" in early.stdout,
                early.stdout.strip().splitlines()[-1:],
            )  # fmt: skip
        end = time.time() + r3r.MEMBER_WAIT_S
        while "LOADED" not in m.said():
            if not m.alive() or time.time() > end:
                raise Stop(f"the Mac's member did not load: {m.said()[-600:]}")
            time.sleep(1)
        loaded = [ln for ln in m.said().splitlines() if "LOADED" in ln][0]
        self.check(
            "prep", "the member holds its experts", True, loaded.split("LOADED ")[1]
        )

    # ---------------------------------------------------------------- 4a

    def waves(self) -> dict:
        return {k: self.env[k] for k in WAVES}

    def step_4a(self) -> None:
        """The member's sum joins once under a tensor split, and adds no all-reduce.

        Until 2026-12-26 the model was gpt-oss-20b, whose experts have biases. Under a tensor split a prompt's waves computed a wrong
        model for such experts, so every run here started from the same wrong prompt and they agreed with each other; the tree refuses
        that shape now. Qwen3-30B has no such biases, so its one-token passes also take the join a served model's take (a biased
        model's local weights are zeroed for the member's experts first). And the run without a split is held to the same model with its
        prompt read one token a pass, which has no waves: runs that are wrong alike no longer pass.
        """
        waves = self.waves()
        keep = self.a.model, self.a.placement, self.a.threads
        self.a.model, self.a.placement, self.a.threads = GATE_MODEL, self.a.gate_placement, 8  # fmt: skip
        replies = self.runs / "4a.replies.bin"
        replies.unlink(missing_ok=True)
        try:
            common = ("--text", str(self.text("4a.code", CODE)), "--dump", "l_out-0")
            local = self.cuda("4a.local.0", *common, "--predict", "96", env=waves)
            if local["end"] != "complete":
                raise Stop(f"4a: the run without a split: {local}")
            forced = (*common, "--forced", str(self.runs / "4a.local.0.ids"))
            self.cuda("4a.floor.0", *forced, env={**waves, "GGML_CUDA_AR_BF16_THRESHOLD": "0"})  # fmt: skip
            one = self.cuda("4a.one.0", *forced, "--read-one", env=waves)
            if one["end"] != "complete":
                raise Stop(f"4a: the prompt read one token a pass: {one}")
            far = r3.brief(self.agreement("4a.one", "4a.local"))
            self.must("4a", "the prompt's waves read the model they stand for", far["kld_mean"] < SAME_MODEL_KLD, far)  # fmt: skip
            rows = {}
            for name, extra in (
                ("split", ("--log-replies", str(replies))),
                ("again", ()),
                ("zero", ("--compute", "none")),
            ):
                m = self.mock(f"4a.{name}", *extra)
                try:
                    rows[name] = self.cuda(
                        f"4a.{name}.0", *forced, env=waves, split=True, mock=True
                    )
                finally:
                    m.stop()
            self.must(
                "4a", "the runs complete", all(r["end"] == "complete" for r in rows.values()),
                {k: r["end"] for k, r in rows.items()} | {"experts served remotely": rows["split"]["split"]["pairs"]},
            )  # fmt: skip
            self.join_is_the_sum(replies)
            ar = {
                k: (r["allreduces"], r["allreduce_bytes"])
                for k, r in (("without", local), ("with", rows["split"]))
            }
            self.must(
                "4a", "no new all-reduce", ar["with"] == ar["without"] and ar["with"][0] > 0,
                {k: {"calls": v[0], "bytes": v[1]} for k, v in ar.items()},
            )  # fmt: skip
            same = self.logits("4a.split.0").tobytes() == self.logits("4a.again.0").tobytes()  # fmt: skip
            self.must("4a", "two runs identical", same, {"bit-identical": same})
            mr = r3.margin_rule()
            got = {k: self.agreement("4a.local", f"4a.{k}") for k in ("floor", "split")}
            v = mr.against_control(got["split"], got["floor"], eps=mr.NEAR_TIE_EPS)
            self.reading(
                "4a", "divergence, against this machine with its sums sent as F32",
                {"breach": v["breach"], "split": r3.brief(got["split"]), "F32 sums": r3.brief(got["floor"])},
            )  # fmt: skip
        finally:
            self.a.model, self.a.placement, self.a.threads = keep

    def mock(self, name: str, *extra: str):
        """The CPU mock on this machine, with the gate model's own experts."""
        keep = self.a.member_addr, self.a.rig_addr, self.port
        self.a.member_addr = self.a.rig_addr = "127.0.0.1"
        self.port = MOCK_PORT
        try:
            return r3.Rung.member(self, name, *extra)
        finally:
            self.a.member_addr, self.a.rig_addr, self.port = keep

    def join_is_the_sum(self, replies: Path) -> None:
        """Layer 0's input depends on the tokens alone, so with a member that answers zeros its output lacks the member's sum and
        nothing else: the difference must be what the mock sent, once."""
        n = len(self.ids("4a.split.0")) - 1
        a, b = (
            np.fromfile(self.runs / f"4a.{k}.0.dump", dtype=np.float32).reshape(n, -1)
            for k in ("split", "zero")
        )
        sent = np.fromfile(replies, dtype=np.float32).reshape(-1, a.shape[1])
        delta = a - b
        asked = np.flatnonzero(np.abs(delta).max(axis=1) > 0)
        whole = np.linalg.norm(a, axis=1)[asked]
        ok = len(asked) == len(sent) and len(sent) > 0
        off = twice = np.array([np.inf])
        if ok:
            off = np.linalg.norm(delta[asked] - sent, axis=1) / whole
            twice = np.linalg.norm(delta[asked] - 2 * sent, axis=1) / whole
        self.must(
            "4a", "THE JOIN: the member's sum is in layer 0's output once", ok and off.max() < 1e-5 and twice.min() > 1e-4,
            {"positions that asked": len(asked), "sums sent": len(sent), "off by, of the layer's output (max)": float(off.max()),
             "counted twice it would be off by (min)": float(twice.min())},
        )  # fmt: skip

    def text(self, name: str, text: str) -> Path:
        path = self.runs / f"{name}.txt"
        path.write_text(text)
        return path

    # ---------------------------------------------------------------- 4b

    def step_4b(self) -> None:
        """The split bundle with the switch off writes what its OWN tree's tool writes.

        Until 2026-12-26 the reference was the older streaming tree (moe-stream-ds41: its llama-completion, and ouro_llama on its
        bundle), three texts that had to be one. That held while the two trees differed only by the split. Since the split tree sums
        flash attention's key tiles in float (the attention fix), it and the older tree part where two tokens are near: on the gate's
        prompt after 29 generated tokens ("a powerful technique for identifying" here, "a powerful tool for identifying" there), each
        tree agreeing with its own tool. The older bundle is retired with that change, so the bundle's own tree is the reference."""
        from onboarding._gate import worker_env

        bundle = self.config.model.ouro_bundle
        path = self.runs / "4b.split.json"
        done = subprocess.run(
            [sys.executable, "llmvp.py", "--stream-gate", "--model", str(self.a.model), "--n", "64", "--out", str(path),
             "--which", "both", "--bundle", bundle, "--bin-dir", str(own_bin(bundle))],
            cwd=LLMVP, capture_output=True, text=True, env=worker_env(), timeout=self.left(), check=False,
        )  # fmt: skip
        (self.runs / "4b.split.log").write_text(done.stdout + done.stderr)
        texts = {
            "its own tree's tool": self.gate_text("split", "ref"),
            "ouro_llama on the split bundle": self.gate_text("split", "ouro"),
        }
        same = len(set(texts.values())) == 1 and bool(texts["its own tree's tool"])
        self.must(
            "4b", "the switch off: IDENTICAL", same and done.returncode == 0,
            {"gate": done.stdout.strip().splitlines()[-2:], "texts": texts if not same else "one text, two ways"},
        )  # fmt: skip

    def gate_text(self, run: str, side: str) -> str | None:
        """One side's text: from the gate's record, or (``--which ouro``, which only prints) from its output."""
        path = self.runs / f"4b.{run}.json"
        if path.exists():
            got = json.loads(path.read_text()).get(side)
        else:
            got = None
            for line in (self.runs / f"4b.{run}.log").read_text().splitlines():
                at = line.find('{"text"')
                if at >= 0:
                    got = json.loads(line[at:])
        return got["text"].strip() if got else None

    # ---------------------------------------------------------------- 4c

    def step_4c(self) -> None:
        self.start_member()
        m = self.config.model
        self.arms_4c(ARMS_4C, m.n_ctx, m.moe_stream_io_threads, self.env, mock=False)

    def arms_4c(self, arms, n_ctx: int, io: int, env: dict, mock: bool) -> None:
        """Every arm a fresh process. All must complete, a split one with no timeout; speeds are readings. An arm that
        fails does not keep the others from running: the step stops after the last."""
        lost = []
        args = ("--io-threads", str(io), "--direct", "--special")
        keep = self.a.slots
        for name, text, tokens, split, over in arms:
            path = self.text(f"4c.text.{text}", TEMPLATE.format(TEXTS[text]))
            ctx = str(over.get("ctx", n_ctx))
            if split and not mock:
                self.start_member()
            self.a.slots = over.get("slots", keep)
            try:
                row = self.cuda(
                    f"4c.{name}.0", *args, "--ctx", ctx, "--ub", str(over.get("ub", 512)), "--text", str(path),
                    "--predict", str(tokens), env={**env, **over.get("env", {})}, split=split, mock=mock and split,
                )  # fmt: skip
            finally:
                self.a.slots = keep
            ok = self.whole(row) if split else row["end"] == "complete"
            self.check("4c", name, ok, self.speed(name, row, over.get("ub") == 1))
            if not ok:
                lost.append(name)
            self.save()
        if lost:
            raise Stop(f"4c: {', '.join(lost)}")
        one, two = (self.logits(f"4c.{n}.0") for n in ("split.unseen", "split.unseen.again"))  # fmt: skip
        same = one.tobytes() == two.tobytes()
        self.must("4c", "two runs identical", same, {"bit-identical": same})

    @staticmethod
    def whole(row: dict) -> bool:
        s = row.get("split") or {}
        return (
            row["end"] == "complete" and s.get("requests", 0) > 0 and s["timeouts"] == 0
        )

    def speed(self, arm: str, row: dict, one_token_batches: bool) -> dict:
        """tok/s beside what was registered, where a token's time went, and the counters. A reading."""
        if row["end"] != "complete":
            return row
        got = self.tps(row)
        predicted, low, high = EXPECTED.get(arm, (None, None, None))
        lines = self.stat_lines(f"4c.{arm}.0")
        passes = row["positions"] - 1
        # the loader's sums run over every one-token pass: with 1-token batches the prompt's too
        summed = passes + (row["prompt"] if one_token_batches else 0)
        stall = [float(ln.split("= ")[1].split(" ms")[0]) for ln in lines if ln.startswith("load stall")]  # fmt: skip
        out = {
            "tok/s": got, "predicted": predicted, "band": [low, high],
            "in the band": None if low is None else low <= got <= high, "tokens": row["positions"],
            "ms a token": round(row["gen_ms"] / passes, 1),
            "of it, this machine's loads": round(stall[0] / summed, 1) if stall else None,
            "guessing": [ln.split(" = ", 1)[1] for ln in lines if ln.startswith(("read-ahead", "upload-ahead"))],
        }  # fmt: skip
        s = row.get("split") or {}
        if s.get("requests"):
            visits = s["requests"] + s["layers_without"]
            # decode_wait_ms is a mean over the requests, not over the layer visits
            out["of it, waiting for the member after them"] = round(s["decode_wait_ms"] * s["requests"] / summed, 1)  # fmt: skip
            out |= {
                "experts a layer visit": round(s["pairs"] / visits, 3),
                "visits asking none": round(s["layers_without"] / visits, 4),
                **{k: s[k] for k in ("t_remote_ms", "t_member_ms", "t_wire_ms", "decode_send_ms", "decode_wait_ms")},
            }  # fmt: skip
        return out

    # ---------------------------------------------------------------- 4g-lite

    @contextlib.contextmanager
    def served(self, config: str, env: dict, log_name: str):
        """LLMVP on ``config`` (a configs/ name, or a file) on this script's own port; yields the seconds the boot took."""
        if answers(PORT):
            raise Stop(f"port {PORT} is taken")
        serve = (
            "import sys; sys.path.insert(0, '.')\n"
            "from pathlib import Path\n"
            "from core import config as C\n"
            f"cfg = C.load_config(Path({config!r}) if {config!r}.endswith('.yaml') else C.resolve_config_path({config!r}))\n"
            "from api.main import run_server\n"
            f"run_server('127.0.0.1', {PORT}, cfg.app.log_level)\n"
        )
        path = self.runs / log_name
        with path.open("w") as log:
            self.server = subprocess.Popen(
                [sys.executable, "-c", serve], cwd=LLMVP, stdout=log, stderr=log, env=env, start_new_session=True
            )  # fmt: skip
            try:
                t0 = time.time()
                while not answers(PORT):
                    late = time.time() - t0 > min(self.left(), 360)
                    if late or self.server.poll() is not None:
                        raise Stop(f"LLMVP did not come up on {config}: {path}")
                    time.sleep(1)
                yield round(time.time() - t0, 1)
            finally:
                self.server.send_signal(signal.SIGTERM)
                try:
                    self.server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    self.server.kill()
                    self.server.wait()

    def step_4g(self) -> None:
        from onboarding._gate import worker_env

        self.start_member()
        with self.served(CONFIG, worker_env(), "4g.server.log") as boot_s:
            done = self.graphql(
                "mutation($r: CompletionRequest!) { createCompletion(request: $r) { text tokensGenerated } }",
                {"r": {"prompt": "Name three carbonate minerals and one property of each.", "maxTokens": 96, "temperature": 0.0, "effort": 0}},
            )  # fmt: skip
            health = self.graphql(
                "{ health { status split { mode listen placementHash members { address state failure requests timeouts experts"
                " roundTripP50Ms roundTripP99Ms build device } } } }"
            )  # fmt: skip
        answer = (done.get("data") or {}).get("createCompletion") or {}
        split = ((health.get("data") or {}).get("health") or {}).get("split") or {}
        member = (split.get("members") or [{}])[0]
        handshakes = self.held_member.said().count("client='llmvp preflight")
        self.must(
            "4g", "LLMVP serves the split",
            bool((answer.get("text") or "").strip()) and member.get("state") == "ready"
            and member["requests"] > 0 and member["timeouts"] == 0 and handshakes >= 1,
            {"boot_s": boot_s, "answer": answer or done, "health": split or health, "preflights the member saw": handshakes,
             "server exit": self.server.returncode},
        )  # fmt: skip

    def graphql(self, query: str, variables: dict | None = None) -> dict:
        body = json.dumps({"query": query, "variables": variables or {}}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/graphql", data=body, headers={"content-type": "application/json"}
        )  # fmt: skip
        with urllib.request.urlopen(req, timeout=max(30, self.left())) as r:
            return json.loads(r.read())

    # ---------------------------------------------------------------- the window

    def left(self) -> float:
        return max(1.0, self.deadline - time.time())

    def window(self, steps: list) -> None:
        self.guard()
        self.prep()
        for step in steps:
            self.guard()
            expected, budget = STEPS[step]
            t0 = time.time()
            self.deadline = t0 + budget * 60 * self.a.budget_scale
            print(f"== {step}: {expected} GPU minutes expected, {budget} at most", flush=True)  # fmt: skip
            try:
                if step in LEAN_TEXTS:
                    self.step_lean(step)
                else:
                    getattr(self, f"step_{step}")()
            finally:
                spent = (time.time() - t0) / 60
                self.results.setdefault("minutes", {})[step] = round(spent, 2)
                self.save()
            print(f"== {step} took {spent:.1f} minutes", flush=True)
            self.settle()

    def settle(self) -> None:
        """Wait for the last run's memory to leave the cards, and give back what it left of the models' files in the page cache:
        4a's too, or the next step's guard finds 100 GiB free of the 104 it wants."""
        read = [*self.a.model.parent.glob("*.gguf"), *GATE_MODEL.parent.glob("*.gguf"), self.a.experts]  # fmt: skip
        for part in read if self.cards else ():
            fd = os.open(part, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        end = time.time() + 60
        while self.cards and any(v > FREE_MIB for v in used_mib()):
            if time.time() > end:
                raise Stop(f"the cards did not come free: {used_mib()} MiB")
            time.sleep(1)
        while self.cards and mem_free_gib() < FREE_GIB and time.time() < end:
            time.sleep(1)

    def driver(self, *args, **kw) -> dict:
        """rung3.py's, ended when the step's budget is."""
        return super().driver(*args, timeout=self.left(), **kw)

    def save(self) -> None:
        path = self.out / f"{self.a.tag}.json"
        path.write_text(json.dumps(self.results, indent=1, default=float) + "\n")

    def rehearse(self) -> None:
        """4a on two CPU servers of the CPU build; 4c and a lean step on OLMoE with the mock; all through the same code."""
        servers = []
        ends = []
        for port in (MOCK_PORT + 1, MOCK_PORT + 2):
            ends.append(f"127.0.0.1:{port}")
            servers.append(
                subprocess.Popen(
                    [str(self.a.rpc_server), "-H", "127.0.0.1", "-p", str(port), "-d", "CPU", "-t", "4"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                )
            )  # fmt: skip
        self.rehearsal = ("--rpc", ",".join(ends))
        self.deadline = time.time() + 1500
        time.sleep(2)
        try:
            self.step_4a()
            self.rehearse_mimo()
        finally:
            for s in servers:
                s.terminate()
                s.wait(timeout=10)
            self.save()

    # ---------------------------------------------------------------- the lean, with the member in reach

    def step_lean(self, step: str) -> None:
        """Perplexity and speed at lean 0.5 and 1 (the routing's and the read-ahead's, as the lean configs serve): this
        machine alone, the member's experts not favoured, and favoured; each against this machine's exact logits of
        the same text, taken in the same step. lean_quality.py's run and reading: every arm at the same slots.
        """
        self.start_member()
        text, chunks = LEAN_TEXTS[step]
        env = {k: v for k, v in self.env.items() if k.startswith(("LLAMA_", "GGML_"))}
        split = {
            "LLAMA_ARG_MOE_STREAM_SPLIT": "activations",
            "LLAMA_ARG_MOE_STREAM_SPLIT_MEMBERS": f"{self.a.member_addr}:{self.port}",
            "LLAMA_ARG_MOE_STREAM_SPLIT_PLACEMENT": str(self.a.placement),
        }
        tree = json.loads((self.bundle / "manifest.json").read_text())["tree"]
        self.lean_text(
            HERE.parent / "results/lean_quality_texts_20261129" / f"text_{text}.txt",
            text, chunks, env, split, Path(tree) / "build/bin", self.a.model, LEAN_SLOTS, "tensor",
        )  # fmt: skip
        self.lean_report()

    def lean_dir(self) -> Path:
        """By placement: arms of two placements are not pooled."""
        tag = json.loads(self.a.placement.read_text())["hash"].split(":")[1][:12]
        return self.out / "lean" / tag

    def lean_text(
        self, path, name, chunks, env, split, bin_dir, model, slots, sm
    ) -> None:
        sys.path.insert(0, str(HERE.parent))
        import lean_quality as lq

        lq.CFG.update(model=model, slots=slots, bin=bin_dir, split=sm)
        out = self.lean_dir() / name
        out.mkdir(parents=True, exist_ok=True)
        base = out / "exact_logits.bin"
        done = out / "summary.json"
        if done.exists():
            print(f"lean: {name} is recorded already", flush=True)
            return
        partial = out / "partial.json"  # the arms a stopped step finished; the next run goes on from there
        rows = json.loads(partial.read_text()) if partial.exists() and base.exists() else []  # fmt: skip
        for arm, lean, extra in LEAN_ARMS:
            if any(row["arm"] == arm for row in rows):
                print(f"lean: {name}: {arm} is recorded already", flush=True)
                continue
            if extra and self.cards:
                self.start_member()
            env_arm = {**env, **(split if extra else {}), **(extra or {})}
            row = lq.run(
                lean, path, base, chunks, out, compare=arm != "alone exact", extra_env=env_arm,
                lookahead=lean, tag=f"_{arm.replace(' ', '_')}", timeout=self.left(),
            )  # fmt: skip
            row["arm"] = arm
            row["tok/s"] = eval_speed(row["prompt_eval"])
            logs = sorted(out.glob("*.log"), key=lambda p: p.stat().st_mtime)
            row["split"] = split_line(logs[-1].read_text(errors="replace"))
            print(f"lean: {name}: {arm}: {row['tok/s']} tok/s, PPL ratio {row['ppl_ratio']}, KLD {row['mean_kld']}, {row['split'] or ''}", flush=True)  # fmt: skip
            measured = row["ppl"] if arm == "alone exact" else row["ppl_ratio"]
            asked = re.match(r"[1-9]", row["split"] or "")  # requests above 0
            if row["exit"] != 0 or not measured or bool(extra) != bool(asked):
                raise Stop(f"lean: {name}: {arm} failed: {logs[-1]}")
            rows.append(row)
            partial.write_text(json.dumps(rows, indent=1))
        base.unlink()  # a GB a text; the comparisons are made
        partial.rename(done)

    def lean_report(self) -> None:
        """Pooled over the texts recorded so far by inverse variance, as lean_knee.py pools."""
        import lean_knee as lk

        root = self.lean_dir()
        texts = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("*/summary.json"))}  # fmt: skip
        names = list(texts)
        table = []
        for i, (arm, _lean, _extra) in enumerate(LEAN_ARMS):
            got = [
                (100 * (v[0] - 1), 100 * v[1])
                for n in names
                if (v := lk.num(texts[n][i]["ppl_ratio"])) is not None
            ]
            w = sum(1 / e**2 for _, e in got if e > 0)
            table.append({
                "arm": arm,
                "perplexity change %": round(sum(x / e**2 for x, e in got if e > 0) / w, 2) if w else None,
                "error": round(w**-0.5, 2) if w else None,
                "by text": [round(x, 2) for x, _ in got],
                "tok/s": [texts[n][i]["tok/s"] for n in names],
                "KLD": [texts[n][i]["mean_kld"] for n in names],
            })  # fmt: skip
            self.reading("lean", arm, table[-1])
        (root / "pooled.json").write_text(json.dumps(table, indent=1))

    def close(self) -> None:
        if self.held_member is not None:
            self.held_member.stop()

    def rehearse_mimo(self) -> None:
        """4c's and the lean steps' own code on OLMoE, the mock as member."""
        inputs = self.a.olmoe
        self.a.placement = inputs / "olmoe.split-1000m.json"
        self.a.experts = inputs / "olmoe.experts.npz"
        self.a.model = self.a.olmoe_model
        self.a.slots, self.rehearsal = 24, None
        shutil.rmtree(self.lean_dir(), ignore_errors=True)
        m = self.mock("rehearsal", "--redial")
        try:
            env = {k: v for k, v in self.env.items() if k.startswith("LLAMA_") and "PACKED" not in k}  # fmt: skip
            env["LLAMA_MOE_STREAM_RAM_CACHE_GB"] = "2"
            arms = [(n, t, 24, s, {**o, "ctx": 1024} | ({"slots": 25} if "slots" in o else {})) for n, t, _, s, o in ARMS_4C]  # fmt: skip
            self.arms_4c(arms, 1024, 4, env, mock=True)
            self.lean_text(
                HERE.parent / "results/lean_quality_texts_20261129/text_code.txt",
                "rehearsal", 2, {}, {
                    "LLAMA_ARG_MOE_STREAM_SPLIT": "activations",
                    "LLAMA_ARG_MOE_STREAM_SPLIT_MEMBERS": f"127.0.0.1:{MOCK_PORT}",
                    "LLAMA_ARG_MOE_STREAM_SPLIT_PLACEMENT": str(self.a.placement),
                    "CUDA_VISIBLE_DEVICES": "",
                },
                self.a.rpc_server.parent, self.a.model, 24, "layer",
            )  # fmt: skip
        finally:
            m.stop()
        self.lean_report()
        shutil.rmtree(self.lean_dir())


def eval_speed(line: str | None) -> float | None:
    """tok/s from llama.cpp's "prompt eval time" line: every token of these runs is one pass."""
    got = re.search(r"([\d.]+) tokens per second", line or "")
    return float(got.group(1)) if got else None


def split_line(log: str) -> str | None:
    got = re.search(r"moe stream: split = (.*)", log)
    return got.group(1) if got else None


class AgentMember:
    """split-member under the Mac's launchd, with MiMo's placement. It refuses to start beside the Mac's model server."""

    def __init__(self, a: argparse.Namespace, port: int) -> None:
        self.sh, self.dir = str(a.mac_sh), a.mac_dir
        self.log = a.out / a.tag / "member.log"
        placement = a.placement.read_text()
        agent = (HERE / "member_agent.py").read_text()
        self.run(f"mkdir -p {self.dir}/agent && rm -f {self.dir}/agent/member.log")
        self.run(f"cat > {self.dir}/agent/placement.json <<'EOF'\n{placement}\nEOF")
        self.run(f"cat > {self.dir}/agent/member_agent.py <<'EOF'\n{agent}\nEOF")
        # launchd starts it without a shell: every path is written out
        said = self.run(
            f"cd {self.dir}/agent && /usr/bin/python3 member_agent.py start --run-dir $PWD -- {a.mac_bin}"
            f" --model {a.mac_model} --placement $PWD/placement.json --rig {a.rig_addr}:{port} --address {a.member_addr}"
            f" --lock {a.mac_lock} --pidfile $PWD/member.pid"
        )  # fmt: skip
        if "started" not in said:
            raise Stop(f"launchd did not start the Mac's member: {said}")

    def run(self, script: str) -> str:
        done = subprocess.run(
            [self.sh, "bash -s"], input=script + "\n", text=True, capture_output=True, timeout=90, check=False
        )  # fmt: skip
        return done.stdout + done.stderr

    def said(self) -> str:
        text = self.run(f"cat {self.dir}/agent/member.log 2>/dev/null")
        self.log.write_text(text)
        return text

    def alive(self) -> bool:
        return "state = running" in self.run(
            f"/usr/bin/python3 {self.dir}/agent/member_agent.py status"
        )

    def stop(self) -> None:
        self.said()
        print(self.run(f"/usr/bin/python3 {self.dir}/agent/member_agent.py stop").strip())  # fmt: skip


class Lock:
    """One window at a time: a file holding this pid. One left by a process that is gone is taken over."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> "Lock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            pid = self.path.read_text().strip()
            if pid.isdigit() and Path(f"/proc/{pid}").exists():
                raise Stop(f"{self.path} is held by pid {pid}")
            self.path.unlink()
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *_exc) -> None:
        self.path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    out = Path.home() / "tmp/rig_mac_split_20261222/rung4"
    ap.add_argument("what", choices=("plan", "prep", "window", "rehearse"))
    ap.add_argument("--out", type=Path, default=out)
    ap.add_argument("--mac-sh", type=Path, help="the ssh wrapper to the Mac")
    ap.add_argument("--mac-dir", default="~/tmp/rig_mac_split_20261222/p6r")
    ap.add_argument("--mac-bin", default="~/build/ouro_trees/split/build-split/bin/split-member")  # fmt: skip
    ap.add_argument("--mac-lock", default="~/tmp/GPU_LOCK")
    ap.add_argument("--steps", default=NEXT)
    ap.add_argument("--tag", default="", help="this window's name (its folder and record under --out)")  # fmt: skip
    ap.add_argument("--budget-scale", type=float, default=1.0)
    ap.add_argument("--olmoe", type=Path, help="rung 3's inputs folder: OLMoE's placement and experts (rehearse)")  # fmt: skip
    ap.add_argument("--olmoe-model", type=Path, help="OLMoE's GGUF (rehearse)")
    ap.add_argument("--rpc-server", type=Path, help="the CPU build's ggml-rpc-server (rehearse)")  # fmt: skip
    a = ap.parse_args()
    a.experts = a.out / "inputs" / "qwen3.experts.npz"
    a.gate_placement = a.out / "inputs" / "qwen3.split-600m.json"
    a.prompt = []
    steps = a.steps.split(",")
    if a.what == "plan":
        for step in steps:
            print(f"{step}: {STEPS[step][0]} GPU minutes expected, {STEPS[step][1]} at most")  # fmt: skip
        print(f"in all {sum(STEPS[s][0] for s in steps)} expected, {sum(STEPS[s][1] for s in steps)} at most")  # fmt: skip
        return 0
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        ap.error(f"no step {unknown}: {list(STEPS)}")
    if a.what in ("prep", "window") and a.mac_sh is None:
        ap.error("--mac-sh is needed to reach the member")
    if a.what == "window" and not a.tag:
        ap.error("--tag names the window")
    a.tag = a.tag or a.what
    if a.what == "window" and (a.out / f"{a.tag}.json").exists():
        ap.error(
            f"{a.out / a.tag}.json exists: a window is not written over, give another --tag"
        )
    # a window that is told to stop still stops its member and gives up its lock
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by a signal"))
    try:
        with Lock(a.out / "window.lock"):
            w = Window(a)
            try:
                if a.what == "window":
                    w.window(steps)
                else:
                    getattr(w, a.what)()
            finally:
                w.close()
                w.save()
    except Stop as exc:
        print(f"STOPPED: {exc}", flush=True)
        return 1
    print("FAILED: " + "; ".join(w.failed) if w.failed else "all passed")
    return 1 if w.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
