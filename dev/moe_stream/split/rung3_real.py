#!/usr/bin/env python3
"""Rung 3 with the REAL member: the rig side on this machine's CPU, the streaming tree's split-member on the Mac's GPU,
over the link. The checks are rung3.py's; what differs is the member and three things only a real one can show: that
it outlives a rig, that its experts equal the mock's on one input, and what an exchange costs with its arithmetic.

    rung3_real.py <rung3.py's options> --mac-sh SH --mac-dir DIR --mac-bin split-member --mac-model GGUF
                  --member-addr A --rig-addr B [--legs inert,refuse,correct,layer0,lost,same,boot,restart,cost]

``--mac-dir`` on the Mac holds placement.py, fault_models.py and the placement files. The member runs in an SSH session
this process holds open, under the Mac's GPU lock, and is signalled by the pid in its pid file.

THE FAULT. The member has no switch for a wrong answer, so it is given a copy of the model with two experts exchanged
(fault_models.py), which its fingerprint cannot see.

LAYER 0 (leg layer0). Layer 0's input depends on the tokens alone, so it is bit-identical in every run. The real member and
the mock both multiply the same weights by float activations, and the rest of the layer is this machine's in both, so
the layer's output must agree to float noise. Against the run without a split it cannot: the rig's CPU kernels
round the activations to 8 bits.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import rung3 as r3

MEMBER_WAIT_S = 90
LLMVP = Path(__file__).resolve().parents[3] / "llmvp"


class RealMember:
    """split-member on the Mac. It dials for as long as it lives, so one serves any number of runs."""

    def __init__(self, rung: "RealRung", name: str, *extra: str, **over: str) -> None:
        a = rung.a
        self.sh = str(a.mac_sh)
        tag = "".join(c if c.isalnum() else "_" for c in name)
        self.pidfile = f"{a.mac_dir}/run/{tag}.pid"
        self.log = rung.runs / f"{name}.member.log"
        args = [
            "--model", over.get("model", a.mac_model),
            "--placement", over.get("placement", a.placement.name),
            "--rig", f"{a.rig_addr}:{rung.port}", "--address", a.member_addr,
            "--lock", a.mac_lock, "--pidfile", self.pidfile, *extra,
        ]  # fmt: skip
        script = (
            f"cd {a.mac_dir} && mkdir -p run && exec {a.mac_bin} {' '.join(args)}\n"
        )
        self.log.unlink(missing_ok=True)
        with self.log.open("w") as log:
            self.session = subprocess.Popen(
                [self.sh, "bash -s"], stdin=subprocess.PIPE, stdout=log,
                stderr=subprocess.STDOUT, text=True, start_new_session=True,
            )  # fmt: skip
        self.session.stdin.write(script)
        self.session.stdin.close()
        end = time.time() + MEMBER_WAIT_S
        until = over.get("until", "LOADED")
        while until not in self.said():
            if self.session.poll() is not None or time.time() > end:
                raise RuntimeError(f"{name}: the member did not start: {self.said()}")
            time.sleep(0.05)

    def said(self) -> str:
        return self.log.read_text(errors="replace")

    def signal(self, sig: str) -> None:
        subprocess.run(
            [self.sh, "bash -s"], text=True, check=False,
            input=f"kill -{sig} $(cat {self.pidfile})\n",
        )  # fmt: skip

    def stop(self) -> None:
        if self.session.poll() is None:
            self.signal("CONT")
            self.signal("TERM")
            self.session.wait(timeout=60)


class RealRung(r3.Rung):
    def member(self, name: str, *extra: str, **over: str) -> RealMember:
        return RealMember(self, name, *extra, **over)

    def __init__(self, a) -> None:
        super().__init__(a)
        self.held = json.loads(a.placement.read_text())["members"][0]["layers"]

    def mac(self, script: str) -> str:
        done = subprocess.run(
            [str(self.a.mac_sh), "bash -s"], text=True, capture_output=True, check=False,
            input=f"cd {self.a.mac_dir} || exit 1\n{script}\n",
        )  # fmt: skip
        if done.returncode:
            raise RuntimeError(f"on the Mac: {done.stdout}{done.stderr}")
        return done.stdout.strip()

    def fault_model(self, name: str, *args: str) -> str:
        """Made on the Mac, beside its placement files; its fingerprint is the last line."""
        out = f"{name}.gguf"
        py = f"{self.a.mac_python} fault_models.py --model {self.a.mac_model}"
        return self.mac(f"{py} --out {out} {' '.join(args)}").splitlines()[-1]

    def pairs(self, layers) -> list:
        """--swap LAYER:A:B for each layer: the member's two most-asked experts but expert 0."""
        log = r3.pl.read_log(self.a.routing_log)
        out = []
        for b in layers:
            rows = log.ids[log.layer == int(b)]
            asked = sorted(
                (e for e in self.held[b] if e > 0), key=lambda e: -int((rows == e).sum())
            )  # fmt: skip
            if len(asked) > 1:
                out += ["--swap", f"{b}:{asked[0]}:{asked[1]}"]
        return out

    # ---------------------------------------------------------------- the legs

    def leg_refuse(self) -> None:
        self.refusal("member absent", "MEMBER_ABSENT")
        doc = json.loads(self.a.placement.read_text())
        # another model: its own fingerprint, and a placement of its own that fits it
        fp = self.fault_model("other", "--flip", "output_norm.weight")
        layers = [m["layers"] for m in doc["members"]]
        other = {**doc, "model": {**doc["model"], "fingerprint": fp}}
        other["hash"] = r3.pl.placement_hash(
            fp, doc["mode"], doc["budget"]["bytes"], layers
        )
        # another placement of this model: one expert fewer in one layer
        first = min(layers[0], key=int)
        fewer = [{**layers[0], first: layers[0][first][1:]}]
        moved = json.loads(json.dumps(doc))
        moved["members"][0]["layers"] = fewer[0]
        moved["members"][0]["experts"] -= 1
        moved["hash"] = r3.pl.placement_hash(
            doc["model"]["fingerprint"], doc["mode"], doc["budget"]["bytes"], fewer
        )
        for name, content in (("other.json", other), ("moved.json", moved)):
            self.mac(f"cat > {name} <<'JSON'\n{r3.pl.dumps(content)}JSON")
        bad = ("0" if self.commit[0] != "0" else "1") + self.commit[1:]
        cases = (
            ("wrong tree commit", "TREE_COMMIT", ("--tree-commit", bad), {}),
            ("wrong fingerprint", "MODEL_FINGERPRINT", (), {"model": "other.gguf", "placement": "other.json"}),
            ("wrong placement", "PLACEMENT_HASH", (), {"placement": "moved.json"}),
            # refused for memory, but told to stay and say so
            ("member not ready", "NOT_READY", ("--stay", "--margin-mib", "200000"), {"until": "REFUSED"}),
        )  # fmt: skip
        for name, want, extra, over in cases:
            self.refusal(name, want, member=(extra, over))

    def real(self, name: str, *args, env=None, member=(), on_token=None, **over):
        m = self.member(name, *member, **over)
        try:
            return self.driver(
                name, *args, env=env, split=True,
                on_token=(lambda t: on_token(t, m)) if on_token else None,
            )  # fmt: skip
        finally:
            m.stop()

    split_run = real  # what the legs shared with rung3.py call

    def leg_correct(self) -> None:
        self.make_float_model()
        mr = r3.margin_rule()
        self.fault_model("swapped", *self.pairs(self.held))
        n = str(self.a.predict)
        for env_name, env in r3.ENVS.items():
            tag = f"correct.{env_name}"
            prompts = list(enumerate(self.a.prompt))
            for i, prompt in prompts:
                at = ("--text", str(prompt))
                self.driver(f"{tag}.local.{i}", *at, "--predict", n, env=env)
            forced = {
                i: ("--text", str(p), "--forced", str(self.runs / f"{tag}.local.{i}.ids"))
                for i, p in prompts
            }  # fmt: skip
            for i, _ in prompts:
                self.driver(
                    f"{tag}.control.{i}", *forced[i], env=env, model=self.a.float_model
                )
            served = 0
            m = self.member(f"{tag}.split")
            for i, p in prompts:
                row = self.driver(f"{tag}.split.{i}", *forced[i], env=env, split=True)
                served += row["split"]["pairs"]
                at = ("--text", str(p), "--predict", n)
                self.driver(f"{tag}.free.{i}", *at, env=env, split=True)
            m.stop()
            m = self.member(f"{tag}.fault", model="swapped.gguf")
            for i, _ in prompts:
                self.driver(f"{tag}.fault.{i}", *forced[i], env=env, split=True)
            m.stop()
            got = {
                k: self.agreement(f"{tag}.local", f"{tag}.{k}")
                for k in ("control", "split", "fault")
            }
            verdict = {
                k: mr.against_control(got[k], got["control"], eps=mr.NEAR_TIE_EPS)
                for k in ("split", "fault")
            }
            parts = self.partings(f"{tag}.local", f"{tag}.free")
            short = {k: r3.brief(v) for k, v in got.items()}
            (self.runs / f"{tag}.agreement.json").write_text(
                json.dumps({"agreement": short, "verdict": verdict, "free parting": parts}, indent=1, default=float)
            )  # fmt: skip
            self.check(
                "correct", f"{env_name}: the split held to the control",
                verdict["split"]["breach"] is None and served > 0,
                {"breach": verdict["split"]["breach"], "split": short["split"], "control": short["control"],
                 "free runs part at": parts, "experts served remotely": served},
            )  # fmt: skip
            self.check(
                "correct", f"{env_name}: the injected fault is caught",
                verdict["fault"]["breach"] is not None,
                {"breach": verdict["fault"]["breach"], "fault": short["fault"]},
            )  # fmt: skip

    def leg_layer0(self) -> None:
        self.fault_model("swapped0", *self.pairs(["0"]))
        dump = ("--dump", "ffn_moe_out-0")
        self.driver("layer0.local.0", "--predict", "128", *dump)
        forced = (*dump, "--forced", str(self.runs / "layer0.local.0.ids"))
        keep = self.a.member_addr, self.a.rig_addr
        self.a.member_addr = self.a.rig_addr = "127.0.0.1"  # the mock runs here
        mock = r3.Rung.member(self, "layer0.mock.0")
        try:
            self.driver("layer0.mock.0", *forced, split=True)
        finally:
            mock.stop()
            self.a.member_addr, self.a.rig_addr = keep
        self.real("layer0.real.0", *forced)
        self.real("layer0.swapped.0", *forced, model="swapped0.gguf")
        off = {
            k: self.dump_error(f"layer0.{a}.0", f"layer0.{b}.0")
            for k, a, b in (
                ("the real member against the mock", "mock", "real"),
                ("two experts exchanged, against the mock", "mock", "swapped"),
                ("the real member against no split (its arithmetic)", "local", "real"),
            )
        }
        clean, swapped, _ = off.values()
        self.check(
            "layer0", "clean at float noise (1e-5), an exchanged expert large (1e-2)",
            clean.max() < 1e-5 and swapped.max() > 1e-2,
            {k: {"median": float(np.median(v)), "max": float(v.max()), "positions": len(v)} for k, v in off.items()},
        )  # fmt: skip

    def leg_lost(self) -> None:
        for name, sig, kind in (
            ("killed", "KILL", "closed"),
            ("frozen", "STOP", "timeout"),
            ("stopped", "TERM", "stopped"),
        ):
            row = self.real(
                f"lost.{name}", "--predict", "600",
                on_token=lambda t, m, sig=sig: m.signal(sig) if t == 20 else None,
            )  # fmt: skip
            self.lost_check(name, kind, row)
        row = self.real(
            "lost.frozen_idle", "--predict", "64", "--pause-at", "20", "--pause-ms", "9000",
            on_token=lambda t, m: m.signal("STOP") if t == 20 else None,
        )  # fmt: skip
        self.lost_check("frozen while idle", "timeout", row, idle=True)

    def leg_same(self) -> None:
        for name, env in r3.ENVS.items():
            m = self.member(f"same.{name}")
            for i in (1, 2):
                self.driver(f"same.{name}.{i}", "--predict", "128", env=env, split=True)
            m.stop()
            self.identical("same", name, f"same.{name}.1", f"same.{name}.2", 128)

    def identical(self, leg: str, name: str, a: str, b: str, n: int) -> None:
        x, y = self.logits(a), self.logits(b)
        same = x.shape == y.shape and x.tobytes() == y.tobytes() and len(x) == n
        self.check(
            leg, name, same,
            {"logits": "bit-identical" if same else "DIFFER", "positions": len(y)},
        )  # fmt: skip

    def leg_boot(self) -> None:
        """LLMVP's own boot, short of the server: its preflight (inference/split_link.py) and then its loader through
        ouro_llama, one after the other on one address and port, against one member that has to dial twice. The
        bundle is the served one, its cards hidden."""
        m = self.member("boot")
        code = f"""
import json, sys
sys.path.insert(0, {str(LLMVP)!r})
from core.config import load_named_config, set_config
from inference import split_link
from inference.load_options import model_options
from ouro_llama.core import Batch, Context, Model
cfg = load_named_config("mimo-v2.6-pro-split")
fields = dict(name="olmoe-split", path={str(self.a.model)!r}, n_gpu_layers=0, split_mode="none", tensor_split=None,
              moe_stream_slots={self.a.slots}, moe_stream_split_listen="{self.a.rig_addr}:{self.port}",
              moe_stream_split_members=["{self.a.member_addr}"], moe_stream_split_placement={str(self.a.placement)!r})
cfg = cfg.model_copy(update=dict(model=cfg.model.model_copy(update=fields)))
set_config(cfg)
bundle = split_link.bundle_with_the_split(cfg.model)
answer = split_link.preflight(cfg, bundle)
model = Model({str(self.a.model)!r}, model_options(cfg.model))
ctx = Context(model, dict(n_ctx=512, n_batch=64, n_ubatch=64, n_seq_max=1))
batch = Batch(64, 0, 1)
tok = model.tokenize(b"The mineral calcite is", add_special=True, parse_special=False)
out, pos = [], 0
while len(out) < 16:
    batch.reset()
    for i, t in enumerate(tok):
        batch.add_token(t, pos + i, [0], i == len(tok) - 1)
    pos += len(tok)
    assert ctx.decode(batch) == 0
    tok = [int(ctx.logits_ith(-1).argmax())]
    out += tok
watch = split_link.SplitWatch(model, cfg.model.split)
print("BOOT " + json.dumps(dict(preflight=answer.line(), text=model.detokenize(out).decode(), health=watch.health())))
"""
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=LLMVP, capture_output=True, text=True, timeout=120, check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )  # fmt: skip
        time.sleep(0.5)
        said = m.said()
        m.stop()
        (self.runs / "boot.log").write_text(done.stdout + done.stderr)
        got = [ln[5:] for ln in done.stdout.splitlines() if ln.startswith("BOOT ")]
        row = json.loads(got[0]) if got else {}
        member = (row.get("health", {}).get("members") or [{}])[0]
        clients = ["preflight" if "llmvp preflight" in ln else "loader" for ln in said.splitlines() if " READY " in ln]  # fmt: skip
        self.check(
            "boot", "LLMVP's preflight, then its loader, on one member",
            clients == ["preflight", "loader"] and said.count("BYE after 0 EVALs") == 1
            and member.get("state") == "ready" and member.get("requests", 0) > 0,
            row or done.stderr[-600:],
        )  # fmt: skip

    def leg_restart(self) -> None:
        """One member through a rig that finishes, one that is killed in mid run, and a third."""
        m = self.member("restart")
        args = ("--predict", "64")
        self.driver("restart.1", *args, split=True)
        killed = []

        def kill(token: int) -> None:
            if token == 20 and not killed:
                line = [
                    ln for ln in m.said().splitlines() if "llama-moe-split pid" in ln
                ][-1]
                pid = int(
                    line.split("llama-moe-split pid ")[1].split("'")[0].split()[0]
                )
                if b"driver-" in Path(f"/proc/{pid}/cmdline").read_bytes():
                    os.kill(pid, signal.SIGKILL)
                    killed.append(pid)

        self.driver("restart.killed", "--predict", "600", split=True, on_token=kill)
        time.sleep(1)
        self.driver("restart.3", *args, split=True)
        alive = m.session.poll() is None
        ready = m.said().count("READY")
        m.stop()
        self.identical("restart", "a run after a killed rig equals the one before it", "restart.1", "restart.3", 64)  # fmt: skip
        self.check(
            "restart", "one member served all three, its experts still in memory",
            alive and len(killed) == 1 and m.said().count("LOADED") == 1,
            {"loads": m.said().count("LOADED"), "handshakes answered READY": ready, "rig killed": len(killed)},
        )  # fmt: skip

    def leg_cost(self) -> None:
        for name, env in r3.ENVS.items():
            m = self.member(f"cost.{name}")
            row = self.driver(f"cost.{name}", "--predict", "512", env=env, split=True)
            m.stop()
            s = row["split"]
            keys = ("requests", "pairs", "t_remote_ms", "t_member_ms", "t_wire_ms", "decode_send_ms", "decode_wait_ms")  # fmt: skip
            self.check("cost", name, row["end"] == "complete", {k: s[k] for k in keys})


def main() -> int:
    ap = r3.parser()
    ap.set_defaults(legs="inert,refuse,correct,layer0,lost,same,boot,restart,cost")
    ap.add_argument("--mac-sh", type=Path, required=True, help="the ssh wrapper")
    ap.add_argument("--mac-dir", required=True, help="the member's working folder")
    ap.add_argument("--mac-python", default="python3", help="one with numpy")
    ap.add_argument("--mac-bin", required=True, help="split-member, on the Mac")
    ap.add_argument("--mac-model", required=True, help="the member's copy of --model")
    ap.add_argument("--mac-lock", default="~/tmp/GPU_LOCK")
    return r3.run(RealRung(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
