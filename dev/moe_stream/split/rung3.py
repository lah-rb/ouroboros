#!/usr/bin/env python3
"""Rung 3 of the rig + Mac split (PLAN.md section 10): the streaming tree's rig side, end to end on a gate model, on
the CPU, with the Python mock member holding the model's real experts (mock_experts.py).

    rung3.py --out DIR --bin DIR --model GGUF --placement P --experts E.npz --commit SHA [--legs inert,refuse,...]
             [--member-addr A] [--python PY]

``--bin`` holds rung3_driver built twice: driver-build (the patched tree) and driver-build-base (the unpatched one).
``--commit`` is the patched build's tree commit, which the member must state. The legs:

  inert    the split off: every logit of the patched build equals the unpatched build's, in both loader environments
  refuse   a boot without a matching member is refused by name, before the weights load
  correct  the split on, forced to the single-machine run's tokens, held to a control (margin_rule.against_control)
  arith    the split with the rig in the member's own arithmetic (float), where a single wrong expert shows
  tensor   (a model the tree tensor-splits: gpt-oss) the join under the two-card backend, on two CPU RPC devices
  lost     a member killed, frozen, stopped or misbehaving, in a decode and while idle: LLAMA_DECODE_MEMBER_LOST, the
           process up, the context at the last completed token, and the next decode refused at once
  same     two split runs, bit for bit, in both environments; and the split under a lean
  link     (with --mac-sh) the pass lines again with the member on the other machine, and an exchange's cost there
  cost     what an exchange costs this side (a member that answers zeros)

THE CONTROL. The member multiplies float weights by float activations; the rig's kernels quantise the activations
first. The control is the single machine doing all of its expert work in the member's arithmetic: the same model with
its experts stored as F32 (``float_model``), streamed locally, no split code. It is the far end of the mix the split
makes, as the pure-Mac run is for MiMo (PLAN.md section 9). The injected fault (one expert answered with another's
weights) must fail the same rule.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import placement as pl

HERE = Path(__file__).resolve().parent
MEMBER_LOST = -4
#: the streaming switches the served MiMo config runs, as far as a CPU build has them
PRODUCTION = {
    "LLAMA_MOE_STREAM_READ_CHUNK_KB": "128",
    "LLAMA_MOE_STREAM_OVERLAP": "1",
    "LLAMA_MOE_STREAM_RAM_CACHE_GB": "2",
    "LLAMA_MOE_STREAM_PREFETCH": "2",
    "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1",
    "LLAMA_MOE_STREAM_HINT_ONECOPY": "1",
    "LLAMA_MOE_STREAM_HINT_TOPK": "1",
    "LLAMA_MOE_STREAM_SKIP_WAVES": "1",
    "LLAMA_MOE_STREAM_WAVE_SUMK": "1",
    "LLAMA_MOE_STREAM_SPIN_US": "2000",
}
ENVS = {"plain": {}, "production": PRODUCTION}


def margin_rule():
    path = HERE.parents[2] / "llmvp" / "onboarding" / "margin_rule.py"
    spec = importlib.util.spec_from_file_location("margin_rule", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def float_model(src: Path, dst: Path) -> None:
    """``src`` (one part) with every routed-expert weight dequantised to F32, everything else byte for byte."""
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize

    model = pl.read_model(src)
    with src.open("rb") as f:
        head = f.read(24)
        _magic, _version, n_tensors, n_kv = struct.unpack("<IIQQ", head)
        align = 32
        for _ in range(n_kv):
            (n,) = struct.unpack("<Q", f.read(8))
            key = f.read(n).decode()
            (t,) = struct.unpack("<I", f.read(4))
            value = pl._read_value(f, t)
            if key == "general.alignment":
                align = int(value)
        kv_end = f.tell()
        f.seek(0)
        prefix = f.read(kv_end)
        infos, offset = [], 0
        for name, t in model.tensors.items():
            expert = "_exps.weight" in name
            size = int(np.prod(t.dims)) * 4 if expert else t.n_bytes
            infos.append((name, t, expert, 0 if expert else t.ggml_type, offset, size))
            offset += (size + align - 1) // align * align
        table = b""
        for name, t, _expert, ttype, off, _size in infos:
            raw = name.encode()
            table += struct.pack("<Q", len(raw)) + raw + struct.pack("<I", len(t.dims))
            table += struct.pack(f"<{len(t.dims)}Q", *t.dims)
            table += struct.pack("<IQ", ttype, off)
        with dst.open("wb") as g:
            g.write(prefix + table)
            start = (g.tell() + align - 1) // align * align
            for _name, t, expert, _type, off, size in infos:
                g.seek(start + off)
                f.seek(t.offset)
                if not expert:
                    g.write(f.read(size))
                    continue
                per = t.n_bytes // t.dims[2]
                for _ in range(t.dims[2]):
                    raw = np.frombuffer(f.read(per), dtype=np.uint8)
                    rows = raw.reshape(t.dims[1], -1)
                    x = dequantize(rows, GGMLQuantizationType(t.ggml_type))
                    g.write(x.astype(np.float32).tobytes())


class Rung:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.out: Path = a.out
        self.runs = self.out / "runs"
        self.runs.mkdir(parents=True, exist_ok=True)
        self.commit = a.commit
        self.results: dict = {}
        self.failed: list[str] = []
        self.port = a.port

    # ---------------------------------------------------------------- the parts

    def check(self, leg: str, name: str, ok: bool, detail) -> None:
        self.results.setdefault(leg, []).append(
            {"check": name, "pass": bool(ok), "detail": detail}
        )
        if not ok:
            self.failed.append(f"{leg}: {name}")
        print(f"[{'ok' if ok else 'FAIL'}] {leg}: {name}: {detail}", flush=True)

    def member(self, name: str, *extra: str, commit: str = "", experts: bool = True):
        if self.a.mac_sh:
            return RemoteMember(self, name, extra, commit or self.commit, experts)
        log = self.runs / f"{name}.member.log"
        pidfile = self.runs / f"{name}.member.pid"
        log.unlink(missing_ok=True)
        cmd = [
            self.a.python, str(HERE / "mock_member.py"), "--host", self.a.member_addr,
            "--dial", f"{self.a.rig_addr}:{self.port}", "--placement", str(self.a.placement),
            "--tree-commit", commit or self.commit, "--max-life", "1200",
            "--detach", "--pidfile", str(pidfile), "--log", str(log), *extra,
        ]  # fmt: skip
        if experts:
            cmd += ["--experts", str(self.a.experts)]
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        said = json.loads(done.stdout.strip().splitlines()[-1])
        if "member_pid" not in said:
            raise RuntimeError(f"member did not start: {said}")
        return Member(int(said["member_pid"]), pidfile, log)

    def driver(self, name: str, *args: str, build: str = "build", env: dict | None = None, split: bool = False, model: Path | None = None, on_token=None,) -> dict:  # fmt: skip
        cmd = [
            "systemd-run", "--user", "--scope", "-q",
            str(self.a.bin / f"driver-{build}"), "--model", str(model or self.a.model),
            "--out", str(self.runs / name),
            "--slots", str(self.a.slots), "--threads", str(self.a.threads), *args,
        ]  # fmt: skip
        if "--text" not in args:
            cmd += ["--text", str(self.a.prompt[0])]
        if split:
            cmd += ["--member", f"{self.a.member_addr}:{self.port}"]
            if "--split" not in args:
                cmd += ["--split", str(self.a.placement)]
        full = {
            k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_STREAM")
        }
        full.update(env or {}, CUDA_VISIBLE_DEVICES="")
        last = ""
        with (self.runs / f"{name}.err").open("w") as err:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=err, text=True, env=full
            )
            for line in proc.stdout:
                if line.startswith("token "):
                    if on_token:
                        on_token(int(line.split()[1]))
                elif line.strip():
                    last = line
            code = proc.wait(timeout=600)
        try:
            row = json.loads(last)
        except json.JSONDecodeError:
            row = {"end": f"died: {last!r}"}
        row["exit"] = code
        (self.runs / f"{name}.json").write_text(json.dumps(row, indent=1))
        return row

    def logits(self, name: str) -> np.ndarray:
        ids = self.ids(name)
        raw = np.fromfile(self.runs / f"{name}.logits", dtype=np.float32)
        return raw.reshape(len(ids), -1)

    def ids(self, name: str) -> list:
        return [int(v) for v in (self.runs / f"{name}.ids").read_text().split()]

    def stat_lines(self, name: str) -> list:
        text = (self.runs / f"{name}.err").read_text(errors="replace")
        return [
            ln.split("moe stream: ", 1)[1]
            for ln in text.splitlines()
            if "moe stream: " in ln
        ]

    # ---------------------------------------------------------------- comparisons

    def turn(self, name: str, ref: list | None = None) -> dict:
        rows = []
        for i, lg in enumerate(self.logits(name)):
            top = np.argsort(-lg, kind="stable")[:20]
            rows.append({
                "top_ids": top, "top_vals": lg[top], "argmax": int(lg.argmax()),
                "margin": float(lg[top[0]] - lg[top[1]]),
                "at_ref": lg[ref[i]["top_ids"]] if ref else None,
            })  # fmt: skip
        return {"tokens": self.ids(name), "rows": rows}

    def turns(self, name: str) -> list:
        """The runs ``name``.0, .1 ...: one a prompt."""
        n = len(list(self.runs.glob(f"{name}.[0-9].ids")))
        return [f"{name}.{i}" for i in range(n)]

    def agreement(self, reference: str, forced: str) -> dict:
        mr = margin_rule()
        pairs = list(zip(self.turns(reference), self.turns(forced)))
        refs = [self.turn(r) for r, _ in pairs]
        got = mr.forced_agreement(
            refs,
            [self.turn(f, ref["rows"]) for (_, f), ref in zip(pairs, refs)],
            eps=mr.NEAR_TIE_EPS,
        )
        kl = np.concatenate([self.kld(r, f) for r, f in pairs])
        got["kld_mean"] = float(kl.mean())
        got["kld_p99"] = float(np.quantile(kl, 0.99))
        return got

    def kld(self, reference: str, forced: str) -> np.ndarray:
        p = self.logits(reference).astype(np.float64)
        q = self.logits(forced).astype(np.float64)
        p -= np.logaddexp.reduce(p, axis=1, keepdims=True)
        q -= np.logaddexp.reduce(q, axis=1, keepdims=True)
        return (np.exp(p) * (p - q)).sum(axis=1)

    def partings(self, reference: str, free: str) -> list:
        mr = margin_rule()
        return [
            mr.free_parting([self.turn(r)], [self.turn(f)])
            for r, f in zip(self.turns(reference), self.turns(free))
        ]

    # ---------------------------------------------------------------- the legs

    def leg_inert(self) -> None:
        for env_name, env in ENVS.items():
            for read in ("batched", "one"):
                args = ["--predict", "96"] + (["--read-one"] if read == "one" else [])
                names = []
                for build in ("build-base", "build"):
                    name = f"inert.{env_name}.{read}.{build}"
                    self.driver(name, *args, build=build, env=env)
                    names.append(name)
                a, b = (self.logits(n) for n in names)
                same = a.shape == b.shape and a.tobytes() == b.tobytes()
                stats = [
                    [s for s in self.stat_lines(n) if s.startswith("remap calls")]
                    for n in names
                ]
                self.check(
                    "inert", f"{env_name} environment, prompt read {read}",
                    same and stats[0] == stats[1] and len(a) == 96,
                    {"positions": len(a), "logits": "bit-identical" if same else "DIFFER",
                     "loads": "same" if stats[0] == stats[1] else stats},
                )  # fmt: skip

    def refusal(self, name: str, want: str, *args, member=None, rig_args=()) -> None:
        m = self.member(f"refuse.{name}", *member[0], **member[1]) if member else None
        try:
            row = self.driver(f"refuse.{name}", "--predict", "4", *rig_args, split=True)
        finally:
            if m:
                m.stop()
        err = (self.runs / f"refuse.{name}.err").read_text(errors="replace")
        early = "expert cache size" not in err
        self.check(
            "refuse", name,
            row["end"] == "load refused" and want in row.get("why", "") and early,
            {"why": row.get("why", row["end"]), "load_ms": row.get("load_ms"),
             "before the weights": early},
        )  # fmt: skip

    def leg_refuse(self) -> None:
        self.refusal("member absent", "MEMBER_ABSENT")
        for fault, want in (
            ("wrong-placement", "PLACEMENT_HASH"),
            ("wrong-fingerprint", "MODEL_FINGERPRINT"),
            ("wrong-version", "PROTOCOL_VERSION"),
            ("wrong-commit", "TREE_COMMIT"),
            ("not-ready", "NOT_READY"),
            ("mute", "MEMBER_ABSENT"),
        ):
            self.refusal(
                fault, want, member=(("--fault", fault, "--compute", "none"), {})
            )
        # this machine's own file: one expert moved without a new hash, and a file made for another model
        content = json.loads(self.a.placement.read_text())
        edited = json.loads(json.dumps(content))
        layers = edited["members"][0]["layers"]
        first = sorted(layers, key=int)[0]
        spare = next(
            e for e in range(content["model"]["n_expert"]) if e not in layers[first]
        )
        layers[first] = sorted(layers[first][1:] + [spare])
        other = json.loads(json.dumps(content))
        other["model"]["fingerprint"] = "sha256:" + "0" * 64
        other["hash"] = pl.placement_hash(
            other["model"]["fingerprint"], other["mode"], other["budget"]["bytes"],
            [m["layers"] for m in other["members"]],
        )  # fmt: skip
        for name, doc, want in (
            ("own placement edited", edited, "PLACEMENT_HASH"),
            ("own placement of another model", other, "MODEL_FINGERPRINT"),
        ):
            path = self.runs / f"{name.replace(' ', '_')}.json"
            path.write_text(pl.dumps(doc))
            self.refusal(name, want, rig_args=("--split", str(path)))
        if self.a.member_addr == "127.0.0.1":
            # a connection from an address the config does not name
            keep, self.a.member_addr = self.a.member_addr, "127.0.0.2"
            m = self.member("refuse.stranger", "--compute", "none", experts=False)
            self.a.member_addr = keep
            row = self.driver("refuse.stranger", "--predict", "4", split=True)
            m.stop()
            self.check(
                "refuse", "a connection from another address",
                row["end"] == "load refused" and "127.0.0.2 was closed" in row["why"],
                {"why": row.get("why", row["end"]), "load_ms": row.get("load_ms")},
            )  # fmt: skip

    def split_run(self, name: str, *args, env=None, member=(), on_token=None) -> dict:
        m = self.member(name, *member)
        try:
            return self.driver(
                name, *args, env=env, split=True,
                on_token=(lambda t: on_token(t, m)) if on_token else None,
            )  # fmt: skip
        finally:
            m.stop()

    def leg_correct(self) -> None:
        """Every prompt a turn: the statistics are over all their positions."""
        self.make_float_model()
        mr = margin_rule()
        held = json.loads(self.a.placement.read_text())["members"][0]["layers"]
        # the fault: in every layer one expert answered with another's weights
        fault = [
            v
            for b, ids in held.items()
            if len(ids) > 1
            for v in ("--swap", f"{b}:{ids[0]}:{ids[1]}")
        ]
        for env_name, env in ENVS.items():
            tag = f"correct.{env_name}"
            served = 0
            for i, prompt in enumerate(self.a.prompt):
                at = ("--text", str(prompt))
                n = str(self.a.predict)
                self.driver(f"{tag}.local.{i}", *at, "--predict", n, env=env)
                forced = (
                    *at,
                    "--forced",
                    str(self.runs / f"{tag}.local.{i}.ids"),
                )
                self.driver(
                    f"{tag}.control.{i}", *forced, env=env, model=self.a.float_model
                )
                self.driver(f"{tag}.reorder.{i}", *forced, "--ub", "64", env=env)
                row = self.split_run(f"{tag}.split.{i}", *forced, env=env)
                served += row["split"]["pairs"]
                self.split_run(f"{tag}.fault.{i}", *forced, env=env, member=fault)
                self.split_run(f"{tag}.free.{i}", *at, "--predict", n, env=env)
            got = {
                k: self.agreement(f"{tag}.local", f"{tag}.{k}")
                for k in ("control", "reorder", "split", "fault")
            }
            verdict = {
                k: mr.against_control(got[k], got["control"], eps=mr.NEAR_TIE_EPS)
                for k in ("reorder", "split", "fault")
            }
            parts = self.partings(f"{tag}.local", f"{tag}.free")
            short = {k: brief(v) for k, v in got.items()}
            (self.runs / f"{tag}.agreement.json").write_text(
                json.dumps(
                    {"agreement": short, "verdict": verdict, "free parting": parts},
                    indent=1,
                    default=float,
                )
            )
            self.check(
                "correct",
                f"{env_name}: KLD at or under the reordering level (0.007), no clear flip",
                got["split"]["kld_mean"] <= 0.007
                and not got["split"]["flips"]
                and served > 0,
                {"split": short["split"], "experts served remotely": served},
            )
            self.check(
                "correct",
                f"{env_name}: the split held to the control",
                verdict["split"]["breach"] is None,
                {
                    "breach": verdict["split"]["breach"],
                    "spread": verdict["split"]["spread"],
                    "free runs part at": parts,
                    "reorder (-ub 64) under the same rule": verdict["reorder"][
                        "breach"
                    ],
                },
            )
            self.check(
                "correct",
                f"{env_name}: the injected fault is caught",
                verdict["fault"]["breach"] is not None,
                {"breach": verdict["fault"]["breach"], "fault": short["fault"]},
            )

    def leg_arith(self) -> None:
        """The same arithmetic on both sides: the rig runs the F32 model too, so nothing but the order of a sum may
        differ, and a wrong expert, weight or join has nowhere to hide. One expert swapped in ONE layer must show.
        """
        self.make_float_model()
        fp = pl.fingerprint(pl.read_model(self.a.float_model))
        doc = json.loads(self.a.placement.read_text())
        doc["model"]["fingerprint"] = fp
        layers = [m["layers"] for m in doc["members"]]
        doc["hash"] = pl.placement_hash(fp, doc["mode"], doc["budget"]["bytes"], layers)
        placement = self.runs / "arith.placement.json"
        placement.write_text(pl.dumps(doc))
        experts = self.runs / "arith.experts.npz"
        with np.load(self.a.experts) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {k: z[k] for k in z.files if k != "meta"}
        np.savez(
            experts, meta=np.array(json.dumps({**meta, "fingerprint": fp})), **arrays
        )
        keep = self.a.placement, self.a.experts, self.a.model
        self.a.placement, self.a.experts = placement, experts
        self.a.model = self.a.float_model
        try:
            at = ("--text", str(self.a.prompt[0]))
            tag = "arith"
            dump = ("--dump", "ffn_moe_out-0")
            self.driver(f"{tag}.local.0", *at, "--predict", "128", *dump)
            forced = (*at, *dump, "--forced", str(self.runs / f"{tag}.local.0.ids"))
            self.split_run(f"{tag}.split.0", *forced)
            asked = self.most_asked({"0": layers[0]["0"]})
            self.split_run(f"{tag}.fault.0", *forced, member=("--swap", asked))
            got = {
                k: self.agreement(f"{tag}.local", f"{tag}.{k}")
                for k in ("split", "fault")
            }
            off = {
                k: self.dump_error(f"{tag}.local.0", f"{tag}.{k}.0")
                for k in ("split", "fault")
            }
        finally:
            self.a.placement, self.a.experts, self.a.model = keep
            experts.unlink()
        self.check(
            "arith",
            "layer 0's MoE output, the member's sum joined, equals the local one within float tolerance (1e-5)",
            off["split"].max() < 1e-5 and off["fault"].max() > 1e-2,
            {
                "positions": len(off["split"]),
                "relative error, median / max": [
                    float(np.median(off["split"])),
                    float(off["split"].max()),
                ],
                f"with expert {asked} swapped, max": float(off["fault"].max()),
                "logits": brief(got["split"]),
                "logits, swapped": brief(got["fault"]),
            },
        )

    def dump_error(self, reference: str, other: str) -> np.ndarray:
        """Per position, |other - reference| / |reference| of the dumped tensor. Layer 0's input depends on the
        tokens alone, so it is bit-identical in both runs and only the layer's own arithmetic can differ.
        """
        n = len(self.ids(reference)) - 1
        a, b = (
            np.fromfile(self.runs / f"{name}.dump", dtype=np.float32).reshape(n, -1)
            for name in (reference, other)
        )
        return np.linalg.norm(b - a, axis=1) / np.linalg.norm(a, axis=1)

    def most_asked(self, layers: dict) -> str:
        """LAYER:A:B, A the member's most-used expert in the routing log of the placement, B another it holds."""
        log = pl.read_log(self.a.routing_log)
        best = (0, "")
        for b, ids in layers.items():
            rows = log.ids[log.layer == int(b)]
            for e in ids:
                n = int((rows == e).sum())
                other = next((o for o in ids if o != e), None)
                if n > best[0] and other is not None:
                    best = (n, f"{b}:{e}:{other}")
        return best[1]

    def make_float_model(self) -> None:
        if not self.a.float_model.exists():
            tmp = self.a.float_model.with_suffix(".tmp")
            float_model(self.a.model, tmp)
            tmp.rename(self.a.float_model)

    def leg_tensor(self) -> None:
        """The join under tensor split, without a card: the two-card backend (ggml-backend-meta) over two RPC devices
        that are CPU servers of this build. The down GEMM is then a partial sum on each device, as on two cards.
        """
        env = {**ENVS["plain"], "GGML_RPC_NO_COMM": "1"}
        servers, ends = [], []
        for i in (1, 2):
            port = self.port + i
            ends.append(f"127.0.0.1:{port}")
            log = (self.runs / f"tensor.rpc{i}.log").open("w")
            servers.append(
                subprocess.Popen(
                    [str(self.a.rpc_server), "-H", "127.0.0.1", "-p", str(port), "-d", "CPU", "-t", "4"],
                    stdout=log, stderr=log, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                )
            )  # fmt: skip
        time.sleep(2)
        try:
            cards = ("--rpc", ",".join(ends), "--tensor-split")
            dump = ("--dump", "l_out-0")
            self.driver("tensor.one-local.0", "--predict", "96", *dump)
            forced = (
                *dump,
                "--forced",
                str(self.runs / "tensor.one-local.0.ids"),
            )
            self.split_run("tensor.one-split.0", *forced)
            self.driver("tensor.two-local.0", *forced, *cards, env=env)
            row = self.split_run("tensor.two-split.0", *forced, *cards, env=env)
            self.split_run("tensor.two-again.0", *forced, *cards, env=env)
            lost = self.split_run(
                "tensor.two-lost.0", *forced, *cards, env=env, member=("--drop-at", "300")
            )  # fmt: skip
        finally:
            for s in servers:
                s.terminate()
                s.wait(timeout=10)
        err = {
            "two devices against one, no member": self.dump_error("tensor.one-local.0", "tensor.two-local.0"),
            "two devices against one, with the member": self.dump_error("tensor.one-split.0", "tensor.two-split.0"),
            "the member against none, one device": self.dump_error("tensor.one-local.0", "tensor.one-split.0"),
            "the member against none, two devices": self.dump_error("tensor.two-local.0", "tensor.two-split.0"),
        }  # fmt: skip
        got = {
            "two-split against two-local": brief(self.agreement("tensor.two-local", "tensor.two-split")),
            "two-local against one-local": brief(self.agreement("tensor.one-local", "tensor.two-local")),
        }  # fmt: skip
        same = self.logits("tensor.two-split.0").tobytes() == self.logits(
            "tensor.two-again.0"
        ).tobytes()  # fmt: skip
        self.check(
            "tensor",
            "layer 0's output with the member is the same on two devices as on one (1e-5)",
            err["two devices against one, with the member"].max() < 1e-5
            and row["split"]["pairs"] > 0
            and row["rc"] == 0,
            {
                "layer 0 relative error, max": {
                    k: float(v.max()) for k, v in err.items()
                },
                "logits": got,
                "experts served remotely": row["split"]["pairs"],
            },
        )
        self.check("tensor", "two runs identical", same, {"bit-identical": same})
        self.lost_check("under tensor split", "closed", lost, leg="tensor")

    def leg_link(self) -> None:
        """Across the link: the member on the other machine's CPU (--mac-sh), a short pass over every pass line."""
        for fault, want in (
            ("wrong-placement", "PLACEMENT_HASH"),
            ("wrong-fingerprint", "MODEL_FINGERPRINT"),
        ):
            self.refusal(
                fault, want, member=(("--fault", fault, "--compute", "none"), {})
            )
        dump = ("--dump", "ffn_moe_out-0")
        self.driver("link.local.0", "--predict", "128", *dump)
        forced = (*dump, "--forced", str(self.runs / "link.local.0.ids"))
        rows = [self.split_run(f"link.split{i}.0", *forced) for i in (1, 2)]
        off = self.dump_error("link.local.0", "link.split1.0")
        got = self.agreement("link.local", "link.split1")
        same = self.logits("link.split1.0").tobytes() == self.logits(
            "link.split2.0"
        ).tobytes()  # fmt: skip
        self.check(
            "link", "KLD at or under the reordering level (0.007), no clear flip",
            got["kld_mean"] <= 0.007 and not got["flips"] and rows[0]["split"]["pairs"] > 0,
            {**brief(got), "layer 0 relative error, max": float(off.max()),
             "experts served remotely": rows[0]["split"]["pairs"]},
        )  # fmt: skip
        self.check("link", "two runs identical", same, {"bit-identical": same})
        for name, sig, kind, rig in (
            ("killed", "KILL", "closed", ()),
            ("frozen", "STOP", "timeout", ("--deadline-ms", "1000")),
        ):
            row = self.split_run(
                f"link.{name}", "--predict", "400", *rig,
                on_token=lambda t, m, sig=sig: m.signal(sig) if t == 20 else None,
            )  # fmt: skip
            self.lost_check(name, kind, row, leg="link")
        for name, env in ENVS.items():
            row = self.split_run(
                f"link.cost.{name}", "--predict", "256", env=env, member=("--compute", "none")
            )  # fmt: skip
            s = row["split"]
            keys = ("requests", "t_remote_ms", "t_member_ms", "t_wire_ms", "decode_send_ms", "decode_wait_ms")  # fmt: skip
            self.check(
                "link",
                f"cost, {name}",
                row["end"] == "complete",
                {k: s[k] for k in keys},
            )

    def leg_lost(self) -> None:
        at = 20

        def send(sig):
            return lambda t, m: m.signal(sig) if t == at else None

        cases = {
            "killed": ("closed", (), send(signal.SIGKILL), ()),
            "frozen": ("timeout", (), send(signal.SIGSTOP), ("--deadline-ms", "1000")),
            "stopped": ("stopped", (), send(signal.SIGTERM), ()),
            "dropped": ("closed", ("--drop-at", "200"), None, ()),
            "cut short": ("closed", ("--truncate-at", "200"), None, ()),
            "bad magic": ("violation", ("--corrupt-at", "200"), None, ()),
            "internal error": ("violation", ("--error-at", "200"), None, ()),
            "silent mid-reply": ("timeout", ("--hang-at", "200"), None, ("--deadline-ms", "1000")),
            "silent mid-reply, shortest deadline": ("timeout", ("--hang-at", "200"), None, ("--deadline-ms", "100")),
            "late": ("timeout", ("--stall-at", "200", "--stall-ms", "1500"), None, ("--deadline-ms", "1000")),
        }  # fmt: skip
        for name, (kind, faults, act, rig) in cases.items():
            tag = f"lost.{name.replace(' ', '_').replace(',', '')}"
            row = self.split_run(
                tag, "--predict", "64", *rig, member=faults, on_token=act
            )
            self.lost_check(name, kind, row)
        for name, sig, kind in (
            ("killed while idle", signal.SIGKILL, "closed"),
            ("frozen while idle", signal.SIGSTOP, "timeout"),
            ("stopped while idle", signal.SIGTERM, "stopped"),
        ):
            pause = (
                "--pause-at",
                str(at),
                "--pause-ms",
                "6000",
                "--deadline-ms",
                "1000",
            )
            tag = f"lost.{name.replace(' ', '_')}"
            row = self.split_run(tag, "--predict", "64", *pause, on_token=send(sig))
            self.lost_check(name, kind, row, idle=True)
        tag = "lost.slow"
        row = self.split_run(
            tag, "--predict", "24", member=("--stall-at", "200", "--stall-ms", "1500")
        )
        self.check(
            "lost", "a reply 1.5 s late is slow, not lost",
            row["end"] == "complete" and row["split"]["near_deadline"] == 1,
            {"end": row["end"], "t_remote max ms": row["split"]["t_remote_ms"]["max"]},
        )  # fmt: skip

    def lost_check(
        self, name: str, kind: str, row: dict, idle: bool = False, leg: str = "lost"
    ) -> None:
        f = (row.get("split") or {}).get("failure", {})
        held = row.get("pos_max", -2) + 1
        whole = row.get("prompt", 0) + row.get("positions", 0) - 1
        deadline = (row.get("split") or {}).get("deadline_ms", 0)
        ok = (
            row["end"] == "decode failed" and row["exit"] == 0
            and row["rc"] == MEMBER_LOST and row["again_rc"] == MEMBER_LOST
            and row["again_ms"] < 5 and f.get("kind") == kind and held == whole
            and f.get("elapsed_ms", 1e9) < deadline + 50
            and (not idle or 0 <= row["idle_found_ms"] <= deadline + 1000 + 100)
        )  # fmt: skip
        self.check(
            leg, name, ok,
            {"rc": row.get("rc"), "process exit": row["exit"], "failure": f.get("text"),
             "failed decode ms": row.get("failed_decode_ms"), "next decode": [row.get("again_rc"), row.get("again_ms")],
             "tokens in the context": f"{held} of {whole} completed", "found while idle ms": row.get("idle_found_ms")},
        )  # fmt: skip

    def leg_same(self) -> None:
        lean = {"LLAMA_MOE_STREAM_ROUTE_LEAN": "1"}
        for name, env in (
            *ENVS.items(),
            ("lean 1, the member's experts not favoured", {**PRODUCTION, **lean}),
            ("lean 1, the member's experts favoured",
             {**PRODUCTION, **lean, "LLAMA_MOE_STREAM_SPLIT_LEAN": "1"}),
        ):  # fmt: skip
            tag = "same." + name.replace(" ", "_").replace(",", "").replace("'", "")
            rows = [
                self.split_run(f"{tag}.{i}", "--predict", "128", env=env)
                for i in (1, 2)
            ]
            a, b = (self.logits(f"{tag}.{i}") for i in (1, 2))
            per = [r["split"]["pairs"] / (127 * 16) for r in rows]
            exact = a.shape == b.shape and a.tobytes() == b.tobytes()
            # a lean depends on what is in a slot, and an upload-ahead's landing depends on time
            self.check(
                "same", name, exact and len(a) == 128,
                {"logits": "bit-identical" if exact else "DIFFER", "positions": len(a),
                 "experts served remotely a layer": [round(v, 3) for v in per],
                 "loads": [[s for s in self.stat_lines(f"{tag}.{i}") if s.startswith("remap calls")] for i in (1, 2)]},
            )  # fmt: skip

    def leg_cost(self) -> None:
        for name, env in ENVS.items():
            tag = f"cost.{name}"
            row = self.split_run(
                tag, "--predict", "256", env=env, member=("--compute", "none")
            )
            s = row["split"]
            keys = ("requests", "t_remote_ms", "t_member_ms", "t_wire_ms", "decode_send_ms", "decode_wait_ms")  # fmt: skip
            self.check("cost", name, row["end"] == "complete", {k: s[k] for k in keys})


def brief(got: dict) -> dict:
    return {
        "positions": got["positions"],
        "identical rows": got["identical_rows"],
        "kld_mean": float(f"{got['kld_mean']:.3g}"),
        "kld_p99": float(f"{got['kld_p99']:.3g}"),
        "dlogit": {**got["topk_abs_quantiles"], "max": round(got["topk_max_abs"], 4)},
        "clear flips": got["flips"],
        "near-tie flips": len(got["near_tie_flips"]),
    }


class Member:
    def __init__(self, pid: int, pidfile: Path, log: Path) -> None:
        self.pid, self.pidfile, self.log = pid, pidfile, log

    def signal(self, sig: int) -> None:
        try:
            os.kill(self.pid, sig)
        except ProcessLookupError:
            pass

    def stop(self) -> None:
        """By its pid, and only if that is still this member."""
        cmdline = Path(f"/proc/{self.pid}/cmdline")
        try:
            if str(self.pidfile).encode() not in cmdline.read_bytes():
                return
        except OSError:
            return
        self.signal(signal.SIGCONT)
        self.signal(signal.SIGTERM)
        end = time.time() + 5
        while cmdline.exists() and time.time() < end:
            time.sleep(0.02)
        if cmdline.exists():
            self.signal(signal.SIGKILL)
        self.pidfile.unlink(missing_ok=True)


class RemoteMember:
    """A member on the other machine, dialling in from it. Its SSH session is held open until its pid exits (a
    process whose session has ended loses the link there: PROTOCOL.md section 10), and it is signalled by that pid.
    """

    def __init__(self, rung: Rung, name: str, extra, commit: str, experts: bool):
        a = rung.a
        self.sh = str(a.mac_sh)
        tag = "".join(c if c.isalnum() else "_" for c in name)
        self.pidfile = f"run/{tag}.pid"
        args = [
            "--host", a.member_addr, "--dial", f"{a.rig_addr}:{rung.port}", "--bound-if", a.bound_if,
            "--placement", a.placement.name, "--tree-commit", commit, "--max-life", "600",
            "--detach", "--pidfile", self.pidfile, "--log", f"run/{tag}.log", *extra,
        ]  # fmt: skip
        if experts:
            args += ["--experts", a.experts.name]
        self.dir = a.mac_dir
        script = f"""cd {self.dir} && mkdir -p run && {a.mac_python} mock_member.py {' '.join(args)} || exit 1
p=$(cat {self.pidfile}); while kill -0 $p 2>/dev/null; do sleep 0.1; done
"""
        self.session = subprocess.Popen(
            [self.sh, "bash -s"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )  # fmt: skip
        self.session.stdin.write(script)
        self.session.stdin.close()
        said = json.loads(self.session.stdout.readline() or "{}")
        if "member_pid" not in said:
            raise RuntimeError(f"member did not start: {said}")
        self.pid = int(said["member_pid"])

    def _run(self, script: str) -> None:
        subprocess.run([self.sh, "bash -s"], input=script, text=True, check=False)

    def signal(self, sig: str) -> None:
        self._run(f"kill -{sig} {self.pid}\n")

    def stop(self) -> None:
        if self.session.poll() is None:
            try:
                self.session.wait(timeout=3)  # its connection has ended: it exits
            except subprocess.TimeoutExpired:
                self._run(f"kill -CONT {self.pid}; kill -TERM {self.pid}\n")
                self.session.wait(timeout=20)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--float-model", type=Path, help="the control's GGUF; made if absent")  # fmt: skip
    ap.add_argument("--placement", type=Path, required=True)
    ap.add_argument("--experts", type=Path, required=True)
    ap.add_argument("--prompt", type=Path, required=True, action="append")
    ap.add_argument("--routing-log", type=Path, help="the log the placement was ranked on (arith)")  # fmt: skip
    ap.add_argument("--commit", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--rpc-server", type=Path, help="ggml-rpc-server, for the tensor leg")  # fmt: skip
    ap.add_argument("--member-addr", default="127.0.0.1")
    ap.add_argument("--mac-sh", type=Path, help="run the member on the other machine through this ssh wrapper")  # fmt: skip
    ap.add_argument("--mac-dir", default="", help="the mock, the wire module, the placement and the experts are there")  # fmt: skip
    ap.add_argument("--mac-python", default="python3")
    ap.add_argument("--bound-if", default="", help="the member's interface on the link")
    ap.add_argument("--rig-addr", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47640)
    ap.add_argument("--slots", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--predict", type=int, default=256)
    ap.add_argument("--legs", default="inert,refuse,correct,arith,lost,same,cost")
    return ap


def run(rung: Rung) -> int:
    for leg in rung.a.legs.split(","):
        getattr(rung, f"leg_{leg}")()
        path = rung.out / f"{leg}.json"
        path.write_text(json.dumps(rung.results[leg], indent=1, default=float) + "\n")
    print("FAILED: " + "; ".join(rung.failed) if rung.failed else "all passed")
    return 1 if rung.failed else 0


if __name__ == "__main__":
    raise SystemExit(run(Rung(parser().parse_args())))
