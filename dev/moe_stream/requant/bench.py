#!/usr/bin/env python3
"""The card steps of S12 (reference.yaml): the importance matrix, and the candidates' scores. Both cards; stop LLMVP first.

    bench.py --config C --dir DIR [--trunks WORK] [--batch N] [--save-every N] [--most N] [--written] [--cpu] STEP [STEP ...]

    step             what it runs                                                            MiMo-V2.6-Pro, minutes (2026-12-23)
    imatrix          llama-imatrix over DIR/calibration.txt: DIR/matrix.gguf and matrix.gguf.experts.tsv    17 for 98,816 tokens
    answers          score.py answers: the original's own short answers, DIR/answers.json    8
    ref              the original, exact: every scored position's log-probabilities kept     7
    control          the original again, micro-batch 512 and four slots more                 12
    score:NAME       WORK/NAME, a trunk of make_trunk.py                                     6
    lean:L           the config's own part at a routing lean of L logits (with --written)

C is the model's exact config, and every step runs as it loads (onboarding/_gate.py config_run): its model (a single copy's trunk is one), bundle, split, layers on the cards, slots or tiers, and the loader's switches (the pack among them).
The matrix is made with a micro-batch of 4,096, eight chunks of 512 tokens at once: every expert is then read once a micro-batch, and the cards are the limit (98 tok/s; 23 at 512).
EXPERTS IN TIERS (a store in memory, a prompt pool; 2026-12-28): the micro-batch is the config's own, which fits its cards, or --batch's, and the matrix takes ONE chunk of that length a pass. Several chunks would be several
streams of cells, beside which the tree's host slots do not come up (it aborts as the context is made: src/llama-context.cpp graph_build_member, one token against a cache of many streams).
--save-every N keeps a copy of the matrix every N chunks (DIR/matrix.part.gguf.at_K, the first after N - 1 chunks): a long pass can then be read while it runs, and `matrix.py trend`, `halves` and `regret` say
from them whether more text would still move it. Kimi K3.1 Pro's pass took 3 h 41 min on the Q8 part (28 of its 94 layers on the CPU), with N = 2.
WHAT A ROUTING LEAN COSTS (reference.yaml S6) is read with --written: `--written ref control lean:0.5 lean:1 lean:2` on the config that is served, exact. Every sequence is then read as a turn is served, its first
half (an answer's prompt) in micro-batches and the rest a token a pass, since a lean favours what the tokens before left at hand; the control is the plain read in micro-batches. A token a pass is the model's own
generation speed: Kimi K3.1 Pro's 8 chunks and 12 answers are 4,600 passes, 80 minutes exact.
A STEP'S TIME LIMIT is made from its size (Bench.minutes says how), twice or more what it should take. A step recorded in DIR is passed over; DIR/scores/*.npz is what table.py reads. Before every load: both cards empty, port
8008 silent, and the RAM cache's and the store's size with 8 GiB more truly free (S10; the model's own page cache is dropped first). --cpu is a rehearsal on a small model: the cards are hidden, and neither they nor the port are looked at.
"""

from __future__ import annotations

import argparse
import json
import math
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
from formats.registry import get_renderer  # noqa: E402
from inference import gguf_sizes  # noqa: E402
from inference.load_options import lean_environment  # noqa: E402
from onboarding._gate import config_run, tool_flags, worker_env  # noqa: E402

MATRIX_BATCH = 4096
CHUNK = 512  # score.py's too
SCORE_BATCH = 2048
#: What a limit reckons with, each below what was measured, so that a pass at its proper speed ends well inside it: experts to
#: a card over ONE link (12.6 GB/s; two give 20.6), and the bytes a CPU works through (its experts at 62 to 72 GB/s).
LINK, CPU = 10e9, 60e9
#: ... and without a card, where the CPU also unpacks every expert (measured 0.15 GB/s on 16 E-cores, 2026-12-28)
UNPACK = 0.1e9
LOAD_MINUTES, MARGIN = 20, 1.5
ASKED = 12  # score.py's questions


class Bench:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a, self.dir = a, a.dir
        self.config = load_named_config(a.config)
        self.model = m = self.config.model
        placed = config_run(self.config, n_ctx=CHUNK)
        self.tiers = placed.tiers
        self.placement = placed.model
        self.env = {**worker_env(), **placed.env}
        if a.cpu:
            self.env["CUDA_VISIBLE_DEVICES"] = ""
        store = self.tiers.host_bytes / 2**30 if self.tiers else 0
        self.want = float(m.ouro_env.get("LLAMA_MOE_STREAM_RAM_CACHE_GB", 0)) + 8 + store  # fmt: skip
        self.batch = a.batch or (m.n_ubatch if self.tiers else None)
        if self.batch is not None and self.batch % CHUNK:
            sys.exit(f"--batch {self.batch}: a whole number of {CHUNK}-token chunks")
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
            cards, free = [] if self.a.cpu else R.used_mib(), R.mem_free_gib()
            if all(v <= R.FREE_MIB for v in cards) and free >= self.want:
                break
            if time.time() > end:
                sys.exit(f"STOPPED before a load: the cards hold {cards} MiB ({R.FREE_MIB} at most), {free:.0f} GiB of memory are free ({self.want:.0f} wanted)")  # fmt: skip
            time.sleep(5)
        if not self.a.cpu and R.answers(8008):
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

    def minutes(self, tokens: int, batch: int, passes: int = 0) -> int:
        """How long a step that reads ``tokens`` may take, in micro-batches of ``batch`` (``passes`` of them, where they are
        not all full). A pass brings every expert once over a link, whatever its size; for each token the CPU works through
        the layers the cards do not hold, the experts it uses there and the layer's own weights. 1 is a token a pass: its own
        experts are brought, and in tiers the CPU evaluates them all. Half as much again, and the load.
        """
        path = str(self.model.path)
        g, head = gguf_sizes.expert_geometry(path), gguf_sizes.header(path)
        blocks, parts = int(head["block_count"]), head["split_count"]
        always_on = gguf_sizes.weights_bytes_total(path, parts) - gguf_sizes.streamed_expert_bytes(path, parts)  # fmt: skip
        ngl = 0 if self.a.cpu else self.model.n_gpu_layers
        off = (
            0 if ngl < 0 else max(0, blocks + 1 - ngl)
        )  # the first layers; the output counts as one
        a_slot = sum(g.layer_bytes.values())  # one expert in every layer
        every, used = g.n_expert * a_slot, g.n_used * a_slot
        experts_off = g.n_used * sum(b for il, b in g.layer_bytes.items() if il < off)
        if batch == 1:
            passes, brought = tokens, used
            experts_off = used if self.tiers else experts_off
        else:
            passes, brought = passes or math.ceil(tokens / batch), every
        seconds = passes * brought / (UNPACK if self.a.cpu else LINK)
        seconds += tokens * (experts_off + always_on * off / (blocks + 1)) / CPU
        return math.ceil(LOAD_MINUTES + MARGIN * seconds / 60)

    def imatrix(self) -> None:
        size = self.dir / "calibration.json"
        if not size.exists():
            sys.exit(
                f"{size} is missing: texts.py writes it beside the calibration text"
            )
        tokens = int(json.loads(size.read_text())["tokens"])
        out = self.dir / "matrix.gguf"
        if out.exists():
            print("imatrix: recorded already")
            return
        manifest = Path.home() / "llmvp_backends" / self.model.ouro_bundle / "manifest.json"  # fmt: skip
        tool = Path(json.loads(manifest.read_text())["tree"]) / "build/bin/llama-imatrix"  # fmt: skip
        env = {**self.env, "LD_LIBRARY_PATH": f"{tool.parent}:{self.env['LD_LIBRARY_PATH']}"}  # fmt: skip
        part = self.dir / "matrix.part.gguf"
        batch = self.batch or MATRIX_BATCH
        run = config_run(self.config, n_ctx=batch if self.tiers else CHUNK, n_ubatch=batch)  # fmt: skip
        copies = ["--save-frequency", self.a.save_every] if self.a.save_every else []
        said = self.run(
            [tool, "-m", self.model.path, "-f", self.dir / "calibration.txt", "-o", part, "--parse-special", *tool_flags(run), "-lv", 4, *copies],
            self.dir / "imatrix.log", env, self.minutes(tokens, batch),
        )  # fmt: skip
        os.replace(f"{part}.experts.tsv", f"{out}.experts.tsv")
        os.replace(part, out)
        chunks = re.search(r"computing over (\d+) chunks", said)
        final = re.findall(r"Final estimate[^\n]*", said) or [""]
        print(
            f"imatrix: {int(chunks[1]) * run.context['n_ctx'] if chunks else '?'} tokens; {final[-1]}"
        )

    def score(self, what: str, out: Path, model, slots: int, minutes: int, *args, lean: float | None = None) -> None:  # fmt: skip
        if out.exists():
            print(f"{out.stem}: recorded already")
            return
        placement = json.dumps({k: v for k, v in self.placement.items() if k != "moe_stream_slots"})  # fmt: skip
        cmd = [sys.executable, "-u", HERE / "score.py", what, "--model", model, "--placement", placement, "--bundle", self.model.ouro_bundle, "--slots", slots, "--out", out, *args]  # fmt: skip
        env = {**self.env, **(lean_environment(lean) if lean else {})}
        said = self.run(cmd, self.dir / f"{out.stem}.log", env, minutes)
        print(f"{out.stem}: {said.strip().splitlines()[-1][:300]}", flush=True)

    def answers(self) -> None:
        """The original's own answers, asked in its family's format, thinking on. What ends its reasoning and its turn is
        looked for as one token; a close of several begins with one."""
        r = get_renderer(self.model.family).for_config(self.model)
        texts = r.always_recorded()
        ends = [re.match(r"<\|\w+\|>|.*", texts[k])[0] for k in ("end_of_thinking", "end_of_turn")]  # fmt: skip
        template = r.render_user("{}") + r.render_generation_prompt(100)
        most = self.a.most
        self.score("answers", self.dir / "answers.json", self.model.path, self.slots, self.minutes(ASKED * most, 1),
                   "--most", most, "--template", template, "--ends", *ends)  # fmt: skip

    @property
    def slots(self) -> int:
        """Card slots as score.py is told them: 0 where the tiers' switches say them."""
        return 0 if self.tiers else self.model.moe_stream_slots

    def read(self, name: str, model, *args, control: bool = False, lean: float | None = None) -> None:  # fmt: skip
        batch, slots = self.batch or SCORE_BATCH, self.slots
        written = self.a.written and not control
        if (
            control
        ):  # the harmless change: another micro-batch, and other card slots where a prompt meets them; of a written
            # reference, the plain read
            batch = CHUNK if batch > CHUNK else CHUNK // 2
            slots += 0 if self.tiers else 4
        texts = [len(x["ids"]) for x in json.loads((self.dir / "score.json").read_text())]  # fmt: skip
        answers = json.loads((self.dir / "answers.json").read_text())["turns"]
        turns = [len(t["prompt"]) + len(t["ids"]) for t in answers]
        if written:
            # score.py passes(): a sequence's prompt in micro-batches, then a token a pass to its last scored position
            prompts = [CHUNK // 2 + 1] * len(texts) + [
                len(t["prompt"]) for t in answers
            ]
            alone = sum(n - CHUNK // 2 - 2 for n in texts) + sum(len(t["ids"]) - 1 for t in answers)  # fmt: skip
            swept = sum(math.ceil(n / batch) for n in prompts)
            minutes = self.minutes(sum(prompts), batch, swept) + self.minutes(alone, 1) - LOAD_MINUTES  # fmt: skip
            args = ("--written", *args)
        else:
            passes = math.ceil(sum(texts) / batch) + sum(math.ceil(n / batch) for n in turns)  # fmt: skip
            minutes = self.minutes(sum(texts) + sum(turns), batch, passes)
        files = ("--texts", self.dir / "score.json", "--answers", self.dir / "answers.json", "--ref", self.dir / "ref")  # fmt: skip
        self.score("read", self.scores / f"{name}.npz", model, slots, minutes, "--ub", batch, *files, *args, lean=lean)  # fmt: skip

    def lean(self, said: str) -> None:
        """The config's own part at a routing lean, read as the reference was: as a turn is written."""
        if not self.a.written:
            sys.exit(f"lean:{said} is read as a turn is written, as its reference must be: --written")  # fmt: skip
        try:
            lean = float(said)
        except ValueError:
            lean = 0.0
        if not 0 < lean < math.inf:
            sys.exit(f"lean:{said}: a lean in logits above 0 (a number the model may be served at, not `resident`)")  # fmt: skip
        self.read(f"lean_{lean:g}", self.model.path, lean=lean)

    def step(self, step: str) -> None:
        own = self.model.path
        if step == "imatrix":
            self.imatrix()
        elif step == "answers":
            self.answers()
        elif step == "ref":
            self.read("ref", own, "--save-ref")
        elif step == "control":
            self.read("control", own, control=True)
        elif step.startswith("lean:"):
            self.lean(step.removeprefix("lean:"))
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
    ap.add_argument("--batch", type=int, help="the micro-batch of every step, in place of the config's or 4,096 and 2,048")  # fmt: skip
    ap.add_argument("--save-every", type=int, help="chunks between the copies of the matrix a pass keeps (imatrix), for matrix.py trend")  # fmt: skip
    ap.add_argument("--most", type=int, default=600, help="tokens an answer (answers)")
    ap.add_argument("--written", action="store_true", help="read every sequence as a served turn: a prompt, then a token a pass (lean:L)")  # fmt: skip
    ap.add_argument("--cpu", action="store_true", help="a rehearsal without a card")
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
