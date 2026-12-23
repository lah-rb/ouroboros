#!/usr/bin/env python3
"""What a better predictor of the routing is worth if it feeds ONLY the rig's own guessing (read-ahead, upload-ahead), the member's set
staying as it is. On the cards with the real member; no predictor is built: a recorded run is one of its own repeat.

    guess_cards.py --mac-sh SH prep                      no card: the build, the Mac's member, its READY
    guess_cards.py --mac-sh SH window --tag NAME [--steps ...]   28 GPU minutes expected, 45 at most
    guess_cards.py rehearse                              no card: every arm on OLMoE, two CPU processes
    guess_cards.py report --tag NAME                     the tables again from the files

The rig runs guess_driver on tree branch guess-source (llama_moe_guess_source), nothing of the served bundle; the Mac runs split-member of the
same commit. A step is one loaded model: the prompt is read once, then every arm forces the same tokens from the state after it. The arm
"record" comes first: today's guessing on cold caches, not compared, its routing is what the predictors are made of.

    step           set, routing             text     tokens   minutes
    fixed          fixed, exact             turn 10 arms, unseen 7 arms, 192      13
    lean-follow    follows, lean 0.5        turn     8 arms, 320                   6.5
    follow         follows, exact           turn     6 arms, 256                   6.5
    lean-fixed     fixed, lean 0.5          turn     5 arms, 192                   3

THE ARMS (uploads a layer / of a row's first / reads a layer / uploads in flight; the rules are at guess_source in llama-moe-stream.h):
    today, today.again   as served: 1 / 4 / 2, the lookahead one layer ahead
    off                  no guessing
    d1                   perfect, one layer ahead       1 / 8 / 2 / 1
    d3, d5               perfect, up to 3 / 5 ahead     3 / 8 / 4 / 2
    d3+first             d3, and the first 10 layers of a token known when it begins (6 uploads, 8 reads at once)
    head3                d3 with the head's errors (below), the first layers too, uploads from a row's first 4
    today+table          the lookahead with d3's quotas and, for the first 10 layers, what this token used the last time it came (a table; nothing for a new token)

THE HEAD'S ERRORS. Recall by target layer: the probe study's best head three ahead (sources 4, 16, 32, 48, 60), 81 % in the first ten layers.
Drawing the wrong ones evenly would be too harsh twice over. A ranked guess is right far more often at the top: the free lookahead one layer ahead has the same
recall (0.76) and is right 96, 92, 87, 81, 75, 67, 58, 49 % by rank, not 76 % at each; that profile is used, shifted to the recall wanted. And its wrong
ones are experts the layer likes (mean percentile by use 0.70; even draws 0.50), often in a slot, in RAM or on the member already, so they cost less: two in three
are drawn by use, one evenly. Errors are drawn anew each token and layer; a real head's go together more.

REGISTERED 2026-12-23, before it ran: tok/s against the mean of today and today.again, %
                    fixed            lean-follow     follow          lean-fixed
    off             -8 (-13 to -4)   -4 (-8 to 0)
    d1              +4 (+1 to +7)
    d3              +7 (+3 to +12)   +4 (+1 to +8)   +6 (+2 to +11)
    d5              +7 (+3 to +12)
    d3+first        +9 (+4 to +14)   +6 (+2 to +11)  +8 (+3 to +13)  +7 (+2 to +12)
    head3            0 (-4 to +5)    +1 (-3 to +5)    0 (-4 to +5)   +1 (-3 to +5)
    today+table     +1 (-2 to +4)    +1 (-2 to +4)
    today twice: within 1 % (exact), 2 % (lean). Under the lean the recording names 90 % of a repeat's experts (82 to 96).
The replay had +6 % for a perfect predictor one ahead, +7 to 8 % at 3 to 20, 0 % at 80 % right with errors at every rank alike.
DECIDES (the coordinator): perfect arms under about +5 %: stop. +10 % or more and head3 keeps most of it: build.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import follow_cards as F
import rung4 as R
from load_wire import split_wire

sw = split_wire()
HERE = Path(__file__).resolve().parent
TREE = Path("/mnt/rockolmo2/build/ouro_trees/moe-stream-split-guess")
CARDS = Path.home() / "tmp/rig_mac_split_20261222/split_follow/cards"
IDS = {
    ("turn", False): CARDS / "follow2/follow.fixed.turn.0.ids",
    ("turn", True): CARDS / "lean1/lean.fixed.turn.0.ids",
    ("unseen", False): CARDS / "follow2/follow.fixed.unseen.0.ids",
}
#: MemFree, not MemAvailable: 96 GiB are pinned at once, and reclaiming them from the page cache meanwhile got a window killed (2026-12-23)
FREE_GIB = 104
FIRST = 10
DEEP = {"uploads": 3, "top": 8, "reads": 4, "in_flight": 2}
AT_ONCE = {"first": FIRST, "first_uploads": 6, "first_reads": 8}
ARMS = {
    "record": {},
    "today": {},
    "off": {"off": 1},
    "d1": {"guesses": "perfect", "lead": 1, "uploads": 1, "top": 8, "reads": 2, "in_flight": 1},
    "d3": {"guesses": "perfect", "lead": 3, **DEEP},
    "d5": {"guesses": "perfect", "lead": 5, **DEEP},
    "d3+first": {"guesses": "perfect", "lead": 3, **DEEP, **AT_ONCE},
    "head3": {"guesses": "head", "lead": 3, **DEEP, "top": 4, **AT_ONCE},
    "today+table": {"guesses": "table", "lookahead": 1, "lead": 0, **DEEP, "top": 4, **AT_ONCE},
    "today.again": {},
}  # fmt: skip
ALL = tuple(ARMS)
PLAN = {
    "fixed": (False, False, [("turn", ALL, 192), ("unseen", ("record", "today", "off", "d3", "d3+first", "head3", "today.again"), 192)]),
    "lean-follow": (True, True, [("turn", ("record", "today", "off", "d3", "d3+first", "head3", "today+table", "today.again"), 320)]),
    "follow": (True, False, [("turn", ("record", "today", "d3", "d3+first", "head3", "today.again"), 256)]),
    "lean-fixed": (False, True, [("turn", ("record", "today", "d3+first", "head3", "today.again"), 192)]),
}  # fmt: skip
MINUTES = {"fixed": (13, 20), "lean-follow": (6.5, 11), "follow": (6.5, 11), "lean-fixed": (3, 6)}  # fmt: skip

# -------------------------------------------------------------------- the predictors, from a recording [passes][layers][k]

HEAD_AT = (7, 19, 35, 51, 63)  # target layers: the study's source layers and three
HEAD_RECALL = (0.912, 0.680, 0.635, 0.714, 0.726)
FIRST_RECALL = 0.81
RANKS = np.array([0.96, 0.92, 0.87, 0.81, 0.75, 0.67, 0.58, 0.49])
BY_USE = 2 / 3


def right_by_rank(recall: float) -> np.ndarray:
    """RANKS, moved together in log-odds until their mean is ``recall``."""
    z = np.log(RANKS / (1 - RANKS))
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-z - mid))).mean() < recall else (lo, mid)  # fmt: skip
    return 1 / (1 + np.exp(-z - lo))


def head(routed: np.ndarray, n_expert: int, seed: int = 0, recall=None) -> np.ndarray:
    """The recording as a head of that recall would have named it: the right ones in the router's order, wrong ones between them."""
    rng = np.random.default_rng(seed)
    out = np.full_like(routed, -1)
    layers = [il for il in range(routed.shape[1]) if (routed[:, il] >= 0).any()]
    for il in layers:
        r = recall
        if r is None:
            r = FIRST_RECALL if il < layers[0] + FIRST else float(np.interp(il, HEAD_AT, HEAD_RECALL))  # fmt: skip
        right = rng.random((len(routed), routed.shape[2])) < right_by_rank(r)
        use = np.bincount(routed[:, il].ravel(), minlength=n_expert).astype(float)
        draw = BY_USE * use / use.sum() + (1 - BY_USE) / n_expert
        for p in range(len(routed)):
            true, ok = routed[p, il], right[p]
            wrong = draw.copy()
            wrong[true] = 0
            out[p, il, ok] = true[: ok.sum()]
            out[p, il, ~ok] = rng.choice(n_expert, (~ok).sum(), replace=False, p=wrong / wrong.sum())  # fmt: skip
    return out


def table(routed: np.ndarray, ids: list) -> np.ndarray:
    """What each token used the last time it came, -1 for its first time."""
    out, last = np.full_like(routed, -1), {}
    for p in range(len(routed)):
        if ids[p] in last:
            out[p] = routed[last[ids[p]]]
        last[ids[p]] = p
    return out


def named(guess: np.ndarray, routed: np.ndarray) -> float:
    """Of the experts used, the share the guesses name."""
    real = routed >= 0
    return float(((routed[..., None] == guess[..., None, :]).any(-1) & real).sum() / real.sum())  # fmt: skip


def read_table(path: Path) -> np.ndarray:
    shape = np.fromfile(path, np.int32, 3)
    return np.fromfile(path, np.int16, offset=12).reshape(shape)


def write_table(path: Path, t: np.ndarray) -> None:
    with path.open("wb") as f:
        np.array(t.shape, np.int32).tofile(f)
        t.astype(np.int16).tofile(f)


def mem_free_gib() -> float:
    line = next(ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith("MemFree:"))  # fmt: skip
    return int(line.split()[1]) / 1048576


# -------------------------------------------------------------------- the runs


class Loaded:
    """guess_driver, loaded once: ``run`` sends it a line and reads its answer. Killed when the step's time is over."""

    def __init__(self, cmd: list, env: dict, err: Path, left: float) -> None:
        self.err = err.open("w")
        self.proc = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", *cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env)  # fmt: skip
        self.killer = threading.Timer(left, self.proc.kill)
        self.killer.start()
        self.end = self.answer()["end"]

    def answer(self) -> dict:
        for line in self.proc.stdout:
            if line.startswith("{"):
                return json.loads(line)
        return {"end": f"died: {self.err.name}"}

    def run(self, words: dict) -> dict:
        self.proc.stdin.write(" ".join(f"{k}={v}" for k, v in words.items()) + "\n")
        self.proc.stdin.flush()
        return self.answer()

    def close(self) -> None:
        self.killer.cancel()
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.err.close()


class Guess(F.Cards):
    n_expert = 384

    def __init__(self, a) -> None:
        super().__init__(a)
        a.commit = subprocess.run(["git", "-C", str(TREE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
        self.forced: dict = {}

    def guard(self) -> None:
        super().guard()
        free = mem_free_gib()
        if self.cards and free < FREE_GIB:
            raise R.Stop(f"{free:.0f} GiB of memory are free (MemFree) and {FREE_GIB} are wanted: drop the page cache first (evict_cache.py)")  # fmt: skip

    def settle(self) -> None:
        """The last run's 96 GiB and what it left of the model's files in the page cache are given back before the next guard."""
        super().settle()
        for part in self.a.model.parent.glob("*.gguf") if self.cards else ():
            fd = os.open(part, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        end = time.time() + 60
        while self.cards and mem_free_gib() < FREE_GIB and time.time() < end:
            time.sleep(1)

    def prep(self) -> None:
        for p in (self.a.bin / "guess-cuda", *IDS.values()):
            self.must("prep", p.name, p.exists(), str(p))
        self.start_member()

    def split_check(self) -> subprocess.CompletedProcess:
        """The member's word for this tree's commit: the served config's --split-check would ask with the served bundle's."""
        doc = json.loads(self.a.placement.read_text())
        m = doc["model"]
        hello = sw.Hello(
            tree_commit=bytes.fromhex(self.a.commit), model_fingerprint=bytes.fromhex(m["fingerprint"].split(":")[1]),
            placement_hash=bytes.fromhex(doc["hash"].split(":")[1]), n_embd=m["n_embd"], k_max=m["n_expert_used"], max_rows=1, client_id="guess_cards",
        )  # fmt: skip
        member = str(self.a.member_addr)
        try:
            sock = sw.accept_from(
                f"{self.a.rig_addr}:{self.port}", member, wait_ms=20000
            )
            sw.attach_on(sock, member, hello, expected_resident=doc["budget"]["experts"]).close()  # fmt: skip
            return subprocess.CompletedProcess([], 0, "READY\n", "")
        except sw.SplitRefused as exc:
            return subprocess.CompletedProcess([], 1, f"{exc.check.name}: {exc}\n", "")

    def load(self, step: str, follow: bool, lean: bool) -> Loaded:
        from onboarding._gate import worker_env

        m = self.config.model
        cmd = [
            str(self.a.bin / "guess-cuda"), "--cards", "--model", str(self.a.model), "--slots", str(m.moe_stream_slots), "--ctx", str(m.n_ctx),
            "--io-threads", str(m.moe_stream_io_threads), "--threads", "16", "--placement", str(self.a.placement), "--member", f"{self.a.member_addr}:{self.port}",
        ] + (["--follow"] if follow else [])  # fmt: skip
        env = {
            k: v for k, v in os.environ.items() if not k.startswith("LLAMA_MOE_STREAM")
        }
        env |= {**self.env, **(F.LEAN if lean else {}), "CUDA_VISIBLE_DEVICES": "0,1", "LD_LIBRARY_PATH": worker_env()["LD_LIBRARY_PATH"]}  # fmt: skip
        return Loaded(cmd, env, self.runs / f"{step}.err", self.left())

    def step(self, step: str, plan=None, ids_of=None) -> None:
        follow, lean, texts = plan or PLAN[step]
        ids_of = ids_of or (lambda text: IDS[text, lean])
        self.start_member()
        loaded = self.load(step, follow, lean)
        try:
            self.must(step, "it loads", loaded.end == "ready", loaded.end)
            for text, arms, tokens in texts:
                self.forced[text] = np.array(ids_of(text).read_text().split(), np.int64)
                prompt = self.text(f"text.{text}", R.TEMPLATE.format(R.TEXTS[text]))
                for arm in arms:
                    self.arm(loaded, step, text, arm, tokens, prompt, ids_of(text))
                    self.save()
                self.compare(step, text, arms, exact=not lean)
        finally:
            loaded.close()

    def arm(self, loaded: Loaded, step: str, text: str, arm: str, tokens: int, prompt: Path, ids: Path) -> None:  # fmt: skip
        name = f"{step}.{text}.{arm}"
        out = self.runs / name
        words = dict(ARMS[arm])
        if "guesses" in words:
            routed = read_table(self.runs / f"{step}.{text}.record.routed")
            forced = [int(v) for v in ids.read_text().split()][:tokens]
            make = {"perfect": lambda: routed, "head": lambda: head(routed, self.n_expert), "table": lambda: table(routed, forced)}  # fmt: skip
            write_table(Path(f"{out}.guesses"), make[words["guesses"]]())
            words["guesses"] = f"{out}.guesses"
        row = loaded.run(
            {"out": out, "text": prompt, "ids": ids, "tokens": tokens, **words}
        )
        Path(f"{out}.json").write_text(json.dumps(row, indent=1))
        s = row.get("split") or {}
        self.must(step, f"{text} {arm}", row["end"] == "complete" and s.get("timeouts") == 0, row["end"])  # fmt: skip

    def compare(self, step: str, text: str, arms, exact: bool) -> None:
        got = {arm: self.read(f"{step}.{text}.{arm}") for arm in arms}
        base = (got["today"]["ms"] + got["today.again"]["ms"]) / 2
        first = (
            128 if PLAN.get(step, (False,))[0] and len(base) > 192 else 0
        )  # a set that follows has barely moved before
        print(f"\n{step}, {text}, {len(base)} tokens; gain over the mean of today's two runs, ± two errors of the paired difference (blocks of 16 tokens)")  # fmt: skip
        print("| arm | tok/s | gain | " + (f"gain from token {first} on | " if first else "") + "loads waited for a layer | ahead: sent, used | reads ahead: used | loads from the drive | stall, ms a token | names of this run's experts |")  # fmt: skip
        print("|---|---|---|" + ("---|" if first else "") + "---|---|---|---|---|---|")
        rows = {}
        for arm, g in got.items():
            c, n = g["count"], len(g["ms"])
            gain, err = paired(g["ms"], base)
            late = paired(g["ms"][first:], base[first:])
            path = self.runs / f"{step}.{text}.{arm}.guesses"
            says = read_table(path) if path.exists() else got["record"]["routed"]
            if "table" in arm:
                says, real = says[:, :], np.where(np.arange(g["routed"].shape[1])[None, :, None] < self.first_layer(g["routed"]) + FIRST, g["routed"], -1)  # fmt: skip
            else:
                real = g["routed"]
            rows[arm] = {
                "tok/s": 1000 * n / g["ms"].sum(), "gain": gain, "error": err, "late gain": late[0], "late error": late[1], "named": named(says, real),
                "misses a visit": (c["misses"] - c["ahead_used"]) / c["visits"], "ahead": c["ahead"] / c["visits"], "ahead used": c["ahead_used"] / c["visits"],
                "reads used": c["reads_used"] / c["visits"], "drive": (c["ram_loads"] - c["ram_hits"]) / c["visits"], "stall": c["stall_us"] / 1000 / n,
                "same logits as today": float((g["hash"] == got["today"]["hash"]).mean()),
            }  # fmt: skip
            r = rows[arm]
            print(f"| {arm} | {r['tok/s']:.2f} | {gain:+.1f} ± {err:.1f} % | " + (f"{late[0]:+.1f} ± {late[1]:.1f} % | " if first else "") + f"{r['misses a visit']:.2f} | {r['ahead']:.2f}, {r['ahead used']:.2f} | {r['reads used']:.2f} | {r['drive']:.2f} | {r['stall']:.1f} | {100 * r['named']:.0f} % |")  # fmt: skip
        self.results.setdefault("tables", {})[f"{step} {text}"] = rows
        same = {arm: r["same logits as today"] for arm, r in rows.items()}
        if exact:
            self.check(step, f"{text}: every arm computes the same", min(same.values()) == 1.0, same)  # fmt: skip
            if self.cards:
                said = got["today"]["said"][:-1] == self.forced[text][1 : len(base)]
                self.check(step, f"{text}: and what the recorded run did", said.mean() > 0.97, f"{100 * said.mean():.1f} % of its tokens are this one's first choice")  # fmt: skip

    @staticmethod
    def first_layer(routed: np.ndarray) -> int:
        return int(np.flatnonzero((routed >= 0).any((0, 2)))[0])

    def read(self, name: str) -> dict:
        steps = [ln.split() for ln in (self.runs / f"{name}.steps").read_text().splitlines()]  # fmt: skip
        row = json.loads((self.runs / f"{name}.json").read_text())
        return {
            "ms": np.array([float(s[0]) for s in steps]), "hash": np.array([s[1] for s in steps]), "said": np.array([int(s[2]) for s in steps]),
            "routed": read_table(self.runs / f"{name}.routed"), "count": {k: v - row["before"][k] for k, v in row["after"].items()},
        }  # fmt: skip

    def report(self) -> None:
        record = self.out / f"{self.a.tag}.json"
        self.results = json.loads(
            record.read_text()
        )  # kept: only its tables are made again
        for step, (_, lean, texts) in PLAN.items():
            for text, arms, _ in texts:
                if (self.runs / f"{step}.{text}.{arms[-1]}.steps").exists():
                    self.forced[text] = np.array(
                        IDS[text, lean].read_text().split(), np.int64
                    )
                    self.compare(step, text, arms, exact=not lean)

    def __getattr__(self, name: str):
        if name.startswith("step_") and name[5:] in PLAN:
            return lambda: self.step(name[5:])
        raise AttributeError(name)

    # ---------------------------------------------------------------- the rehearsal

    def rehearse(self) -> None:
        """Every arm on OLMoE: guess_driver and split-member on the CPU, fixed exact, then following and leaned."""
        import placement as P

        olmoe = (
            Path.home()
            / "models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"
        )
        self.n_expert, port = 64, R.MOCK_PORT + 3
        placement, bins = (
            Path.home() / "tmp/rig_mac_split_20261222/merged/olmoe/placement.json",
            TREE / "build-cpu/bin",
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LD_LIBRARY_PATH": str(bins)}
        self.start_member = lambda: time.sleep(3)
        stream = {
            "LLAMA_MOE_STREAM_READ_CHUNK_KB": "128", "LLAMA_MOE_STREAM_READ_THREADS": "8", "LLAMA_MOE_STREAM_OVERLAP": "1", "LLAMA_MOE_STREAM_RAM_CACHE_GB": "0.5",
            "LLAMA_MOE_STREAM_PREFETCH": "2", "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1", "LLAMA_MOE_STREAM_HINT_ONECOPY": "1", "LLAMA_MOE_STREAM_HINT_TOPK": "1",
        }  # fmt: skip

        def load(step, follow, lean):
            cmd = [str(self.a.bin / "guess-cpu"), "--model", str(olmoe), "--slots", "24", "--ctx", "2048", "--threads", "8", "--placement", str(placement), "--member", f"127.0.0.1:{port}"]  # fmt: skip
            return Loaded(cmd + (["--follow"] if follow else []), {**env, **stream, **(F.LEAN if lean else {})}, self.runs / f"{step}.err", 900)  # fmt: skip

        self.load = load
        ids = self.runs / "forced.ids"
        ids.write_text(" ".join(str(int(v)) for v in np.random.default_rng(1).integers(1000, 1100, 64)))  # fmt: skip
        assert P.read_model(olmoe).n_expert == self.n_expert
        with (self.runs / "member.log").open("w") as log:
            member = subprocess.Popen(
                [str(bins / "split-member"), "--model", str(olmoe), "--placement", str(placement), "--rig", f"127.0.0.1:{port}", "--address", "127.0.0.1",
                 "--refuse-if-port", "0", "--margin-mib", "0", "--device", "CPU"],
                env=env, stdout=log, stderr=subprocess.STDOUT,
            )  # fmt: skip
            try:
                for step in ("fixed", "lean-follow"):
                    follow, lean, _ = PLAN[step]
                    self.step(step, (follow, lean, [("turn", ALL, 64)]), lambda _: ids)
            finally:
                member.terminate()
                member.wait(30)


def paired(ms: np.ndarray, base: np.ndarray, block: int = 16) -> tuple:
    """(gain in speed over base, %, two standard errors of it from blocks of tokens)."""
    n = len(ms) // block * block
    a, b = ms[:n].reshape(-1, block).mean(1), base[:n].reshape(-1, block).mean(1)
    gain = base.sum() / ms.sum() - 1
    err = (b - (1 + gain) * a).std(ddof=1) / len(a) ** 0.5 / a.mean()
    return 100 * gain, 200 * err


def main() -> int:
    R.Window = Guess
    R.TEXTS["turn"] = F.TURN
    R.STEPS.clear()
    R.STEPS.update(MINUTES)
    R.NEXT = ",".join(PLAN)
    if "report" in sys.argv:
        sys.argv[sys.argv.index("report")] = "rehearse"
        Guess.rehearse = Guess.report
    for k, v in (
        ("--out", str(Path.home() / "tmp/rig_mac_split_20261222/guess")),
        ("--mac-dir", "~/tmp/rig_mac_split_20261222/p6g"),
        ("--mac-bin", "~/build/ouro_trees/split-guess/build-split/bin/split-member"),
    ):
        if k not in sys.argv:
            sys.argv += [k, v]
    return R.main()


if __name__ == "__main__":
    raise SystemExit(main())
