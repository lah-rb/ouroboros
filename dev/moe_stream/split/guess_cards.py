#!/usr/bin/env python3
"""What a better predictor of the routing is worth if it feeds ONLY the rig's own guessing (read-ahead, upload-ahead), the member's set
staying as it is. On the cards with the real member; no predictor is built: a recorded run is one of its own repeat.

    guess_cards.py --mac-sh SH prep                      no card: the build, the files, the Mac's member, its READY
    guess_cards.py --mac-sh SH window --tag NAME [--steps ...]   31 GPU minutes expected, 49 at most
    guess_cards.py rehearse                              no card: every arm on OLMoE, two CPU processes
    guess_cards.py report --tag NAME                     the tables again from the files

The rig runs guess_driver on tree branch guess-source (llama_moe_guess_source), nothing of the served bundle; the Mac runs split-member of the
same commit. A step is one loaded model: the prompt is read once, then every arm forces the same tokens from the state after it. The arm
"record" comes first: today's guessing on cold caches, not compared, its routing is what the predictors are made of.

THE FIRST WINDOW (guess1, 2026-12-23; RESULTS.md) asked whether there is room: perfect three ahead +17.5 and +15.5 % exact, +9.7 % as served; the head's top 8
at the wide limits -5 %. THE SECOND asks how good a guess must be before acting on it pays.

    step         set, routing        text, tokens   arms   minutes
    sweep        fixed, exact        turn, 192       21    16
    served       follows, lean 0.5   turn, 256        8     6
    following    follows, exact      turn, 256        6     6
    fixed-lean   fixed, lean 0.5     turn, 192        5     3

THE ARMS (uploads a layer / of a row's first / reads a layer / uploads in flight; the rules are at guess_source in llama-moe-stream.h):
    today, .mid, .again  as served: 1 / 4 / 2, the lookahead one layer ahead
    today.new            the same guesses and limits by the guess source's code: what that code itself costs or gains
    d2, d3               perfect, up to 2 / 3 ahead, the wide limits (3 / 8 / 4 / 2)
    head1                the head one ahead in the lookahead's place, 1 / 4 / 2 / 1
    k1, k2, k3           the lookahead for the next layer, as today, and for the second and third the head's 1, 2, 3 first names; today's limits
    k1w, k2w, k3w        the same, the wide limits
    sure80               the same, wide, but the names the head gives a chance of 0.8 or more in place of a fixed number
    free2, free3         no head: the lookahead run two ahead, its first two names, or three ahead, its first one, as the Mac computed them for this text; wide
    head3                the head's whole top 8 at the wide limits, uploads from the first 4, no lookahead (guess1's, without the first layers)
    head3.right          head3 with its wrong names taken out: the same recall, never wrong
    head3.wrong-up       wrong names only among the uploads; head3.wrong-read: only among the reads

THE HEAD'S ERRORS come from the probe study's precision.json (rung1f; held out, by source layer and depth), which must be there. What counts is not how often a name is
right but how often one is right that the card does NOT hold: a name already in a slot is passed over by the uploads and the reads, right or wrong, and all it does is keep its
slot. The most confident names are often held ones. So a replay of the layer's 12 slots says which experts are held at each visit, and the names are drawn to have the
study's four figures: how often the n-th name is right, how many of the eight names are not held, how many of those are right, and how many of the layer's experts the slots
lack. A wrong name that is not held is drawn by the layer's use (two in three) or evenly. guess1's degraded arm knew nothing of slots. Errors are drawn anew
each token and layer; a real head's go together more.

REGISTERED 2026-12-23 17:45, before it ran (the study's figures not yet known): tok/s against the mean of today's runs, %
                       sweep             served           following         fixed-lean
    today.new           0 (-3 to +2)
    d2                 +15 (+11 to +18)  +8 (+5 to +11)
    d3                 +17 (+15 to +20)                   +16 (+12 to +19)  +12 (+8 to +17)
    head1              +3 (0 to +6)      +2 (-1 to +5)    +3 (0 to +6)      +2 (-1 to +6)
    k1 / k2 / k3       +1 / +2 / +1 (-3 to +5 each)
    k1w / k2w / k3w    +3 / +3 / +1 (-3 to +7 each)  k2w +2 (-2 to +5)
    sure80             +4 (0 to +8)      +2 (-1 to +6)    +3 (-1 to +7)
    free2 / free3      +2 / 0 (-3 to +5) free2 +1 (-2 to +4)
    head3              -4 (-8 to 0)
    head3.right        +8 (+4 to +12)
    head3.wrong-up / wrong-read   +2 / +2 (-3 to +6 each)
So: nothing made of the head reaches +10 % exact; the best is the one that acts only when sure, and most of what it gains needs the wide limits.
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
TODAY = {"uploads": 1, "top": 4, "reads": 2, "in_flight": 1}
WIDE = {"uploads": 3, "top": 8, "reads": 4, "in_flight": 2}
WIDE4 = {**WIDE, "top": 4}
PERFECT = ("perfect", {})


def beside(limits: dict, who: str = "head", lead: int = 3, **how) -> dict:
    """The graph's lookahead for the next layer, and for the later ones up to ``lead`` a predictor's names."""
    return {"make": (who, how), "lookahead": 1, "lead": lead, **limits, "top": 4}


def whole(*wrong: str) -> dict:
    """The head's top 8, three ahead and nearer; wrong names only where ``wrong`` says."""
    return {"make": ("head", {"depth": 3, "wrong": wrong}), "lead": 3, **WIDE4, "reads_from": 8}  # fmt: skip


#: arm -> the driver's words; "make" is this script's: which predictor writes the guesses
ARMS = {
    "record": {},
    "today": {},
    "today.new": {"lookahead": 1, "lead": 0, **TODAY},
    "d2": {"make": PERFECT, "lead": 2, **WIDE},
    "d3": {"make": PERFECT, "lead": 3, **WIDE},
    "head1": {"make": ("head", {"depth": 1}), "lead": 1, **TODAY},
    "k1": beside(TODAY, depth=3, keep=1),
    "k2": beside(TODAY, depth=3, keep=2),
    "k3": beside(TODAY, depth=3, keep=3),
    "k1w": beside(WIDE, depth=3, keep=1),
    "k2w": beside(WIDE, depth=3, keep=2),
    "today.mid": {},
    "k3w": beside(WIDE, depth=3, keep=3),
    "sure80": beside(WIDE, depth=3, sure=0.8),
    "free2": beside(WIDE, "free", 2, depth=2, keep=2),
    "free3": beside(WIDE, "free", 3, depth=3, keep=1),
    "head3": whole("up", "read"),
    "head3.right": whole(),
    "head3.wrong-up": whole("up"),
    "head3.wrong-read": whole("read"),
    "today.again": {},
}  # fmt: skip
BASELINES = [arm for arm, words in ARMS.items() if not words and arm != "record"]
ALL = tuple(ARMS)
PLAN = {
    "sweep": (False, False, [("turn", ALL, 192)]),
    "served": (True, True, [("turn", ("record", "today", "d2", "head1", "k2w", "sure80", "free2", "today.again"), 256)]),
    "following": (True, False, [("turn", ("record", "today", "d3", "head1", "sure80", "today.again"), 256)]),
    "fixed-lean": (False, True, [("turn", ("record", "today", "d3", "head1", "today.again"), 192)]),
}  # fmt: skip
MINUTES = {"sweep": (16, 24), "served": (6, 10), "following": (6, 10), "fixed-lean": (3, 5)}  # fmt: skip

# -------------------------------------------------------------------- the predictors, from a recording [passes][layers][k]

SOURCES = (
    4,
    16,
    32,
    48,
    60,
)  # the study's; a guess d ahead from layer s is of layer s + d
STUDY = Path.home() / "tmp/rig_mac_split_20261222/rung1f/precision.json"
#: free_guesses.sh's: routing_reader's lookahead on the prompt and the forced tokens
FREE = Path.home() / "tmp/rig_mac_split_20261222/rung1i"
BY_USE = 2 / 3
SLOTS = 12


def study(depth: int) -> dict:
    """The head's figures ``depth`` ahead, [source layers] each: ``rank`` [8] how often the n-th name is right; of the top eight a layer visit,
    ``fresh`` those not in a slot and ``fresh_right`` the right ones of them; ``lacking``, the layer's experts not in a slot; and at a
    least chance: ``sure`` {chance: (names not in a slot, right ones of them)}."""
    rows = [r for r in json.loads(STUDY.read_text()) if r[1] == str(depth) and r[2] == "head"]  # fmt: skip
    rank = {int(r[0]): r[3] for r in rows if len(r) == 4 and len(r[3]) == 8}
    new = {int(r[0]): r[3] for r in rows if len(r) == 4 and len(r[3]) == 11}
    sure: dict = {}
    for r in rows:
        if len(r) == 5:
            sure.setdefault(float(r[3]), {})[int(r[0])] = np.nan_to_num([r[4][3], r[4][3] * r[4][2] / 100])  # fmt: skip
    col = lambda i: np.array([new[s][i] for s in SOURCES])  # noqa: E731
    return {
        "rank": np.array([rank[s] for s in SOURCES]) / 100, "fresh": col(8), "fresh_right": col(9), "lacking": col(10),
        "sure": {c: np.array([v[s] for s in SOURCES]) for c, v in sure.items()},
    }  # fmt: skip


def in_slots(chosen: np.ndarray, n_expert: int) -> np.ndarray:
    """[passes, n_expert]: what a layer's slots hold before each visit, by the study's rule: no member, empty at the start."""
    out = np.zeros((len(chosen), n_expert), bool)
    hot, last, held = np.zeros(n_expert, np.int64), np.zeros(n_expert, np.int64), []
    for t, row in enumerate(chosen.tolist()):
        out[t, held] = True
        hot[row] += 1
        if (t + 1) % 64 == 0:
            hot >>= 1
        for e in row:
            if e not in held:
                if len(held) >= SLOTS:
                    held.remove(min((c for c in held if c not in row), key=lambda c: (hot[c], last[c])))  # fmt: skip
                held.append(e)
            last[e] = t + 1
    return out


def head(
    routed: np.ndarray,
    n_expert: int,
    depth: int,
    keep: int = 8,
    sure: float = 0.0,
    wrong=None,
    seed: int = 0,
) -> np.ndarray:
    """The recording as the head ``depth`` ahead would have named it: its first ``keep`` names, or those of a chance of at least ``sure``. With
    ``wrong`` a row for the uploads and one for the reads side by side, wrong names only where it says (up, read). The draws are the
    same whatever ``keep``, ``sure`` and ``wrong``: such arms differ in nothing else."""
    s = study(depth)
    at = [b + depth for b in SOURCES]
    to = lambda v, il: float(np.interp(il, at, v))  # noqa: E731
    n = routed.shape[2]
    right_all = s["rank"].sum(1)
    named_fresh = (
        s["fresh_right"] / s["lacking"]
    )  # the chance that an expert the slots lack is named, that one they hold is,
    named_held = (right_all - s["fresh_right"]) / (n - s["lacking"])
    wrong_fresh = (s["fresh"] - s["fresh_right"]) / (n - right_all)  # and that a wrong name is not held  # fmt: skip
    if sure:
        names, right = s["sure"][sure].T
        keep_right = np.minimum(1, right / s["fresh_right"])
        keep_wrong = np.minimum(1, (names - right) / (s["fresh"] - s["fresh_right"]))
    rng = np.random.default_rng(seed)
    full = np.full_like(routed, -1)
    is_right, stays = np.zeros(routed.shape, bool), np.ones(routed.shape, bool)
    for il in range(routed.shape[1]):
        if not (routed[:, il] >= 0).any():
            continue
        held = in_slots(routed[:, il], n_expert)
        odds = np.array([to(s["rank"][:, i], il) for i in range(n)]).clip(0.01, 0.99)
        odds = 0.75 * np.log(
            odds / (1 - odds)
        )  # 0.75: places drawn one after another are too sharp by rank else
        use = np.bincount(routed[:, il].ravel(), minlength=n_expert).astype(float)
        draw = BY_USE * use / use.sum() + (1 - BY_USE) / n_expert
        for p in range(len(routed)):
            true, h = routed[p, il], held[p]
            name = true[rng.random(n) < np.where(h[true], to(named_held, il), to(named_fresh, il))]  # fmt: skip
            places = np.sort(np.argsort(-(odds + rng.gumbel(size=n)))[: len(name)])
            ok = np.zeros(n, bool)
            ok[places] = True
            fresh = np.zeros(n, bool)
            fresh[~ok] = rng.random(n - len(name)) < to(wrong_fresh, il)
            row = np.empty(n, routed.dtype)
            row[ok] = name
            for kind, pool in ((fresh, ~h), (~ok & ~fresh, h)):
                p_of = np.where(pool, draw, 0)
                p_of[true] = 0
                few = min(
                    int(kind.sum()), int((p_of > 0).sum())
                )  # an early visit's slots may hold too few
                row[kind] = -1
                row[np.flatnonzero(kind)[:few]] = rng.choice(n_expert, few, replace=False, p=p_of / p_of.sum()) if few else -1  # fmt: skip
            full[p, il], is_right[p, il] = row, ok
            u = rng.random(n)
            if sure:
                chance = np.where(ok, to(keep_right, il), to(keep_wrong, il))
                stays[p, il] = (u < chance) | ((row >= 0) & h[row])
    if wrong is None:
        full[~stays] = -1
        full[..., keep:] = -1
        return full
    only_right = np.where(is_right, full, -1)
    return np.concatenate([full if part in wrong else only_right for part in ("up", "read")], 2)  # fmt: skip


def free(routed: np.ndarray, lean: bool, depth: int, keep: int) -> np.ndarray:
    """The lookahead's own first ``keep`` names ``depth`` ahead, as the Mac's reader computed them on this very text (without the lean's bonus)."""
    stem = FREE / ("turn_lean" if lean else "turn_exact")
    shape = np.fromfile(stem.with_suffix(".routing"), np.int32, 6)
    blocks = np.fromfile(stem.with_suffix(".routing"), np.int32, shape[2], offset=24)
    g = np.fromfile(stem.with_suffix(".guesses"), np.int16).reshape(shape[1], shape[2], 3, -1)  # fmt: skip
    g = g[shape[5] :][: len(routed)]  # from the first forced token on
    if len(g) != len(routed):
        raise R.Stop(f"{stem}.guesses is shorter than the run")
    out = np.full((*routed.shape[:2], keep), -1, np.int16)
    for i, b in enumerate(blocks):
        if b + depth < routed.shape[1]:
            out[:, b + depth] = g[:, i, depth - 1, :keep]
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
        files = [FREE / f"turn_{r}.{e}" for r in ("exact", "lean") for e in ("guesses", "routing")]  # fmt: skip
        for p in (self.a.bin / "guess-cuda", *IDS.values(), STUDY, *files):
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
        if "make" in words:
            who, how = words.pop("make")
            routed = read_table(self.runs / f"{step}.{text}.record.routed")
            make = {"perfect": lambda: routed, "head": lambda: head(routed, self.n_expert, **how), "free": lambda: free(routed, PLAN[step][1], **how)}  # fmt: skip
            words["guesses"] = f"{out}.guesses"
            write_table(Path(words["guesses"]), make[who]())
        row = loaded.run(
            {"out": out, "text": prompt, "ids": ids, "tokens": tokens, **words}
        )
        Path(f"{out}.json").write_text(json.dumps(row, indent=1))
        s = row.get("split") or {}
        self.must(step, f"{text} {arm}", row["end"] == "complete" and s.get("timeouts") == 0, row["end"])  # fmt: skip

    def compare(self, step: str, text: str, arms, exact: bool) -> None:
        got = {arm: self.read(f"{step}.{text}.{arm}") for arm in arms}
        todays = [got[arm]["ms"] for arm in arms if arm in BASELINES]
        base = np.mean(todays, 0)
        apart = 100 * (max(t.sum() for t in todays) / min(t.sum() for t in todays) - 1)  # fmt: skip
        first = (
            128 if PLAN.get(step, (False,))[0] and len(base) > 192 else 0
        )  # a set that follows has barely moved before
        print(f"\n{step}, {text}, {len(base)} tokens; gain over the mean of today's {len(todays)} runs, ± two errors of the paired difference (blocks of 16 tokens). Today's own runs are {apart:.1f} % apart, which the ± does not hold")  # fmt: skip
        print("| arm | tok/s | gain | " + (f"gain from token {first} on | " if first else "") + "loads waited for a layer | ahead: sent, used | reads ahead: done, used | loads from the drive | stall, ms a token | the table names of this run's experts |")  # fmt: skip
        print("|---|---|---|" + ("---|" if first else "") + "---|---|---|---|---|---|")
        rows = {}
        for arm, g in got.items():
            c, n = g["count"], len(g["ms"])
            gain, err = paired(g["ms"], base)
            late = paired(g["ms"][first:], base[first:])
            path = self.runs / f"{step}.{text}.{arm}.guesses"
            says = read_table(path) if path.exists() else got["record"]["routed"]
            if ARMS[arm].get("reads_from"):
                says = says[..., : ARMS[arm]["reads_from"]]
            rows[arm] = {
                "tok/s": 1000 * n / g["ms"].sum(), "gain": gain, "error": err, "late gain": late[0], "late error": late[1], "named": named(says, g["routed"]),
                "misses a visit": (c["misses"] - c["ahead_used"]) / c["visits"], "ahead": c["ahead"] / c["visits"], "ahead used": c["ahead_used"] / c["visits"],
                "reads": c["reads"] / c["visits"], "reads used": c["reads_used"] / c["visits"], "drive": (c["ram_loads"] - c["ram_hits"]) / c["visits"], "stall": c["stall_us"] / 1000 / n,
                "same logits as today": float((g["hash"] == got["today"]["hash"]).mean()),
            }  # fmt: skip
            r = rows[arm]
            print(f"| {arm} | {r['tok/s']:.2f} | {gain:+.1f} ± {err:.1f} % | " + (f"{late[0]:+.1f} ± {late[1]:.1f} % | " if first else "") + f"{r['misses a visit']:.2f} | {r['ahead']:.2f}, {r['ahead used']:.2f} | {r['reads']:.2f}, {r['reads used']:.2f} | {r['drive']:.2f} | {r['stall']:.1f} | {100 * r['named']:.0f} % |")  # fmt: skip
        self.results.setdefault("tables", {})[f"{step} {text}"] = rows
        same = {arm: r["same logits as today"] for arm, r in rows.items()}
        if exact:
            self.check(step, f"{text}: every arm computes the same", min(same.values()) == 1.0, same)  # fmt: skip
            if self.cards:
                said = got["today"]["said"][:-1] == self.forced[text][1 : len(base)]
                self.check(step, f"{text}: and what the recorded run did", said.mean() > 0.97, f"{100 * said.mean():.1f} % of its tokens are this one's first choice")  # fmt: skip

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
                for step in ("sweep", "served"):
                    follow, lean, _ = PLAN[step]
                    self.step(
                        step,
                        (
                            follow,
                            lean,
                            [
                                (
                                    "turn",
                                    tuple(a for a in ALL if not a.startswith("free")),
                                    64,
                                )
                            ],
                        ),
                        lambda _: ids,
                    )
            finally:
                member.terminate()
                member.wait(30)


for _name in PLAN:
    if hasattr(F.Cards, f"step_{_name}"):
        raise RuntimeError(f"a step called {_name!r} would hide the inherited one, or run it (guess1's third step, 2026-12-23)")  # fmt: skip
    setattr(Guess, f"step_{_name}", lambda self, _name=_name: self.step(_name))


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
