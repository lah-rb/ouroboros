#!/usr/bin/env python3
"""The card steps of S12 (reference.yaml): the importance matrix, and the candidates' scores. Both cards; stop LLMVP first.

    bench.py --config C --dir DIR [--trunks WORK] STEP [STEP ...]

    step             what it runs                                                            MiMo-V2.6-Pro, minutes (2026-12-23)
    imatrix          llama-imatrix over DIR/calibration.txt: DIR/matrix.gguf and matrix.gguf.experts.tsv    17 for 98,816 tokens
    answers          score.py answers: the original's own short answers, DIR/answers.json    8
    ref              the original, exact: every scored position's log-probabilities kept     7
    control          the original again, micro-batch 512 and four slots more                 12
    score:NAME       WORK/NAME, a trunk of make_trunk.py                                     6

C is the model's exact config: its model (a single copy's trunk is one), bundle, split mode, layers on the cards, slots and ouro_env (the pack among them). The matrix is made with a micro-batch of 4,096, eight chunks of 512 tokens at once: every
expert is then read once a micro-batch, and the cards are the limit (98 tok/s; 23 at 512). A step recorded in DIR is passed over; DIR/scores/*.npz is what table.py reads. Before every load: both cards empty, port
8008 silent, and the RAM cache's size with 8 GiB more truly free (S10; the model's own page cache is dropped first).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLMVP = HERE.parents[2] / "llmvp"
sys.path[:0] = [str(LLMVP), str(HERE.parent / "split")]

import rung4 as R  # noqa: E402
from core.config import load_named_config  # noqa: E402
from onboarding._gate import split_flags, split_options, worker_env  # noqa: E402

MATRIX_BATCH = 4096


class Bench:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a, self.dir = a, a.dir
        self.model = load_named_config(a.config).model
        self.env = {**worker_env(), **self.model.ouro_env}
        self.want = float(self.model.ouro_env.get("LLAMA_MOE_STREAM_RAM_CACHE_GB", 0)) + 8  # fmt: skip
        m = self.model
        self.layers = 99 if m.n_gpu_layers < 0 else m.n_gpu_layers
        self.split = {"split": m.split_mode, "tensor_split": m.tensor_split}
        self.child: subprocess.Popen | None = None
        self.scores = a.dir / "scores"
        self.scores.mkdir(exist_ok=True)

    def stop(self, *_) -> None:
        if self.child and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            self.child.wait(60)
        sys.exit("stopped")

    def room(self) -> None:
        """What a load needs, waited for up to three minutes (the last one's memory)."""
        roots = {Path(self.model.path).parent, *(self.a.trunks.glob("*") if self.a.trunks else ())}  # fmt: skip
        for p in (p for r in roots if r.is_dir() for p in r.glob("*.gguf")):
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        end = time.time() + 180
        while True:
            cards, free = R.used_mib(), R.mem_free_gib()
            if all(v <= R.FREE_MIB for v in cards) and free >= self.want:
                break
            if time.time() > end:
                sys.exit(f"STOPPED before a load: the cards hold {cards} MiB ({R.FREE_MIB} at most), {free:.0f} GiB of memory are free ({self.want:.0f} wanted)")  # fmt: skip
            time.sleep(5)
        if R.answers(8008):
            sys.exit("STOPPED: a server answers on port 8008")

    def run(self, cmd: list, log: Path, env: dict, minutes: float) -> str:
        self.room()
        with log.open("w") as f:
            self.child = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", *map(str, cmd)], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)  # fmt: skip
            try:
                code = self.child.wait(minutes * 60)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait()
                sys.exit(f"FAILED: over {minutes} minutes: {log}")
        if code != 0:
            sys.exit(f"FAILED: exit {code}: {log}")
        return log.read_text(errors="replace")

    def imatrix(self) -> None:
        out = self.dir / "matrix.gguf"
        if out.exists():
            print("imatrix: recorded already")
            return
        manifest = Path.home() / "llmvp_backends" / self.model.ouro_bundle / "manifest.json"  # fmt: skip
        tool = Path(json.loads(manifest.read_text())["tree"]) / "build/bin/llama-imatrix"  # fmt: skip
        env = {**self.env, "LD_LIBRARY_PATH": f"{tool.parent}:{self.env['LD_LIBRARY_PATH']}"}  # fmt: skip
        part = self.dir / "matrix.part.gguf"
        said = self.run(
            [tool, "-m", self.model.path, "-f", self.dir / "calibration.txt", "-o", part, "--parse-special", "-ngl", self.layers, *split_flags(**self.split),
             "-fa", "on", "-c", 512, "-b", MATRIX_BATCH, "-ub", MATRIX_BATCH, "--moe-stream-cache", f"{self.model.moe_stream_slots}s",
             "--moe-stream-io-threads", self.model.moe_stream_io_threads, "--moe-stream-direct", "-lv", 4],
            self.dir / "imatrix.log", env, 90,
        )  # fmt: skip
        os.replace(f"{part}.experts.tsv", f"{out}.experts.tsv")
        os.replace(part, out)
        chunks = re.search(r"computing over (\d+) chunks", said)
        final = re.findall(r"Final estimate[^\n]*", said) or [""]
        print(f"imatrix: {int(chunks[1]) * 512 if chunks else '?'} tokens; {final[-1]}")

    def score(self, what: str, out: Path, model, slots: int, *args) -> None:
        if out.exists():
            print(f"{out.stem}: recorded already")
            return
        placement = json.dumps({"n_gpu_layers": self.layers, **split_options(**self.split)})  # fmt: skip
        cmd = [sys.executable, "-u", HERE / "score.py", what, "--model", model, "--placement", placement, "--bundle", self.model.ouro_bundle, "--slots", slots, "--out", out, *args]  # fmt: skip
        said = self.run(cmd, self.dir / f"{out.stem}.log", self.env, 30)
        print(f"{out.stem}: {said.strip().splitlines()[-1][:300]}", flush=True)

    def read(self, name: str, model, *args, slots: int = 0) -> None:
        texts = ("--texts", self.dir / "score.json", "--answers", self.dir / "answers.json", "--ref", self.dir / "ref")  # fmt: skip
        self.score("read", self.scores / f"{name}.npz", model, slots or self.model.moe_stream_slots, *texts, *args)  # fmt: skip

    def step(self, step: str) -> None:
        own = self.model.path
        if step == "imatrix":
            self.imatrix()
        elif step == "answers":
            self.score("answers", self.dir / "answers.json", own, self.model.moe_stream_slots)  # fmt: skip
        elif step == "ref":
            self.read("ref", own, "--save-ref")
        elif step == "control":
            self.read("control", own, "--ub", 512, slots=self.model.moe_stream_slots + 4)  # fmt: skip
        elif step.startswith("score:") and self.a.trunks:
            name = step.removeprefix("score:")
            parts = sorted((self.a.trunks / name).glob("*.gguf"))
            if not parts:
                sys.exit(f"{self.a.trunks / name}: no trunk there")
            self.read(name, parts[0])
        else:
            sys.exit(f"no step {step!r} (score:NAME needs --trunks)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--trunks", type=Path, help="make_trunk.py's --work")
    ap.add_argument("steps", nargs="+")
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    b = Bench(a)
    signal.signal(signal.SIGTERM, b.stop)
    signal.signal(signal.SIGINT, b.stop)
    for step in a.steps:
        t0 = time.time()
        b.step(step)
        print(f"== {step}: {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
