#!/usr/bin/env python3
"""The split-follow rung on a gate model: a real split-member on this machine's CPU, a rig beside it, loopback (FOLLOW.md's rules).

    follow_rung.py --tree BUILT_TREE --model OLMOE.gguf --log ROUTING.bin --text F.txt --out DIR

Every token is forced, so that runs can be compared position by position. A swapped expert that is not the one the rig asks for, or is
half read, shows in the first leg: the same tokens on this machine alone.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import placement as P
from load_wire import split_wire

sw = split_wire()
HERE = Path(__file__).resolve().parent
PORT = 47711


class Failed(RuntimeError):
    pass


class Rung:
    def __init__(self, a) -> None:
        self.a, self.out, self.results = a, a.out, []
        self.out.mkdir(parents=True, exist_ok=True)
        self.bin = a.tree / "build-cpu/bin"
        self.driver = self.out / "follow_driver"
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LD_LIBRARY_PATH": str(self.bin)}  # fmt: skip
        self.member = None

    def check(self, name: str, ok: bool, detail) -> None:
        self.results.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[{'ok' if ok else 'FAILED'}] {name}: {detail}", flush=True)

    def reading(self, name: str, detail) -> None:
        self.results.append({"name": name, "ok": True, "detail": detail})
        print(f"[reading] {name}: {detail}", flush=True)

    def prepare(self) -> None:
        subprocess.run(
            ["g++-13", "-O2", "-std=c++17", f"-I{self.a.tree}/include", f"-I{self.a.tree}/ggml/include", f"-I{self.a.tree}/src",
             str(HERE / "follow_driver.cpp"), f"-L{self.bin}", "-lllama", "-lggml", "-lggml-base", "-o", str(self.driver)],
            check=True,
        )  # fmt: skip
        self.placement = self.out / "placement.json"
        # ranked on the log's first tokens only, so that the text has something to teach
        subprocess.run(
            [sys.executable, str(HERE / "placement.py"), "--model", str(self.a.model), "--log", str(self.a.log), "--budget-mib", "700",
             "--slots", str(self.a.slots), "--rank-tokens", "0:16", "--out", str(self.placement)],
            check=True,
        )  # fmt: skip
        said = subprocess.run(
            [str(self.bin / "llama-tokenize"), "--model", str(self.a.model), "--file", str(self.a.text), "--ids", "--log-disable"],
            env=self.env, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        self.ids = json.loads(said[said.index("[") :])

    def start_member(self, placement: Path | None = None, *extra: str) -> None:
        log = (self.out / "member.log").open("w")
        self.member = subprocess.Popen(
            [str(self.bin / "split-member"), "--model", str(self.a.model), "--placement", str(placement or self.placement), "--rig", f"127.0.0.1:{PORT}",
             "--address", "127.0.0.1", "--refuse-if-port", "0", "--margin-mib", "0", "--device", "CPU", *extra],
            env=self.env, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        self.wait_said("LOADED")

    def wait_said(self, what: str, count: int = 1) -> None:
        for _ in range(600):
            if (self.out / "member.log").read_text().count(what) >= count:
                return
            time.sleep(0.1)
        raise Failed(f"the member never said {what}")

    def stop_member(self) -> None:
        if self.member is not None:
            self.member.terminate()
            self.member.wait(30)
            self.member = None

    def run(self, name: str, turns: list, split: bool = True, follow: bool = True, during=None, placement=None) -> dict:  # fmt: skip
        """turns: (sequence, how, micro-batch, ids)."""
        f = self.out / f"{name}.turns"
        f.write_text("".join(f"{s} {how} {ub} {' '.join(map(str, ids))}\n" for s, how, ub, ids in turns))  # fmt: skip
        args = [str(self.driver), "--model", str(self.a.model), "--turns", str(f), "--out", str(self.out / name),
                "--slots", str(self.a.slots), "--threads", "8", "--ctx", "8192"]  # fmt: skip
        if split:
            self.wait_ready()
            args += ["--split", str(placement or self.placement), "--member", f"127.0.0.1:{PORT}"]
            args += ["--follow"] if follow else []
        p = subprocess.Popen(args, env=self.env, stdout=subprocess.PIPE, stderr=(self.out / f"{name}.err").open("w"), text=True)  # fmt: skip
        if during:
            during(p)
        said = p.communicate(timeout=900)[0]
        if p.returncode == 3:
            return {"refused": (self.out / f"{name}.err").read_text().strip().splitlines()[-1]}  # fmt: skip
        if p.returncode != 0:
            raise Failed(f"{name}: exit {p.returncode}")
        row = json.loads(said)
        n = row["n_vocab"]
        row["logits"] = np.fromfile(self.out / f"{name}.logits", np.float32).reshape(-1, n)
        (self.out / f"{name}.logits").unlink()
        return row

    def wait_ready(self) -> None:
        """As a user who starts a server again after a refusal."""
        for _ in range(150):
            try:
                self.attach(self.placement).close()
                return
            except sw.SplitRefused as exc:
                if exc.check is not sw.Check.NOT_READY:
                    raise
                time.sleep(0.2)
        raise Failed("the member never said READY")

    def attach(self, placement: Path):
        doc = json.loads(placement.read_text())
        commit = subprocess.run(["git", "-C", str(self.a.tree), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout  # fmt: skip
        m = doc["model"]
        hello = sw.Hello(
            tree_commit=bytes.fromhex(commit.strip()),
            model_fingerprint=bytes.fromhex(m["fingerprint"].split(":")[1]),
            placement_hash=bytes.fromhex(doc["hash"].split(":")[1]),
            n_embd=m["n_embd"], k_max=m["n_expert_used"], max_rows=1, client_id="follow_rung",
        )  # fmt: skip
        sock = sw.accept_from(f"127.0.0.1:{PORT}", "127.0.0.1", wait_ms=5000)
        return sw.attach_on(sock, "127.0.0.1", hello, expected_resident=doc["budget"]["experts"])  # fmt: skip

    def leg_member(self) -> None:
        """A member that swapped experts in answers, bit for bit, what a member placed with them answers; and while it reads,
        what it answers about the others does not change."""
        doc = json.loads(self.placement.read_text())
        n_expert, n_embd = doc["model"]["n_expert"], doc["model"]["n_embd"]
        first = {int(b): ids for b, ids in doc["members"][0]["layers"].items()}
        second = {b: [e for e in range(n_expert) if e not in ids][: len(ids)] for b, ids in first.items()}  # fmt: skip
        fp, cost = doc["model"]["fingerprint"], doc["model"]["expert_bytes"]
        other = self.out / "other.json"
        model = P.read_model(self.a.model)
        other.write_text(P.dumps(P.document(model, fp, second, {int(b): c for b, c in cost.items()}, doc["budget"]["bytes"], {}, {})))  # fmt: skip
        rng = np.random.default_rng(3)
        asks = {(b, e): rng.standard_normal(n_embd, np.float32) for sets in (first, second) for b, ids in sets.items() for e in ids}  # fmt: skip

        def answer(s, b, e):
            return bytes(s.eval(b, np.array([e], np.int32), np.ones(1, np.float32), asks[(b, e)], k=1, n_rows=1).y)  # fmt: skip

        self.start_member(other)
        s = self.attach(other)
        want = {(b, e): answer(s, b, e) for b, ids in second.items() for e in ids}
        s.close()
        self.stop_member()

        self.start_member()
        s = self.attach(self.placement)
        want |= {(b, e): answer(s, b, e) for b, ids in first.items() for e in ids}
        blocks = sorted(first)
        keep, move = blocks[: len(blocks) // 2], blocks[len(blocks) // 2 :]
        swaps = [sw.Swap(b, o, i) for b in move for o, i in zip(first[b], second[b])]
        left = s.swap(swaps).pending
        during, wrong = 0, 0
        while left:
            for b in keep:
                for e in first[b]:
                    during += 1
                    wrong += answer(s, b, e) != want[(b, e)]
            left = s.swap([]).pending
        self.check("while it reads, its other answers do not change", during > 0 and wrong == 0, {"asked": during, "wrong": wrong})  # fmt: skip
        s.swap([sw.Swap(b, o, i) for b in keep for o, i in zip(first[b], second[b])])
        while s.swap([], wait_ms=500).pending:
            pass
        wrong = [(b, e) for b, ids in second.items() for e in ids if answer(s, b, e) != want[(b, e)]]  # fmt: skip
        self.check("swapped experts answer as placed ones do", not wrong, f"{sum(map(len, second.values()))} asked, {len(wrong)} differ")  # fmt: skip
        try:
            answer(s, blocks[0], first[blocks[0]][0])
            said = "answered"
        except sw.ProtocolViolation as exc:
            said = exc.code.name
        self.check("an expert that was given up is refused", said == "NOT_PLACED", said)
        self.wait_said("PLACEMENT put back")
        s = self.attach(self.placement)
        wrong = [(b, e) for b, ids in first.items() for e in ids if answer(s, b, e) != want[(b, e)]]  # fmt: skip
        self.check("the next connection finds the placement", not wrong, f"{len(wrong)} differ")  # fmt: skip
        for what, bad in (("not held", sw.Swap(blocks[0], second[blocks[0]][0], first[blocks[0]][0])), ("a layer it has not", sw.Swap(999, 0, 1))):  # fmt: skip
            try:
                s.swap([bad])
                said = "accepted"
            except sw.ProtocolViolation as exc:
                said = exc.code.name
            self.check(f"a swap of what is {what} is refused", said in ("NOT_PLACED", "BAD_REQUEST"), said)  # fmt: skip
            s = self.attach(self.placement)
        s.close()
        self.stop_member()

    def leg_back(self) -> None:
        """A drive so slow that the placement takes seconds to read back, as MiMo's does: a rig that comes meanwhile must be told so,
        not find nobody (the first card window, 2026-12-23: MEMBER_ABSENT)."""
        doc = json.loads(self.placement.read_text())
        held = {int(b): ids for b, ids in doc["members"][0]["layers"].items()}
        b = min(held)
        gone = held[b]
        new = [e for e in range(doc["model"]["n_expert"]) if e not in gone][: len(gone)]
        self.start_member(None, "--swap-delay-ms", "700")
        s = self.attach(self.placement)
        x = np.ones(doc["model"]["n_embd"], np.float32)

        def ask(s):
            return [bytes(s.eval(b, np.array([e], np.int32), np.ones(1, np.float32), x, k=1, n_rows=1).y) for e in gone]  # fmt: skip

        first = ask(s)
        s.swap([sw.Swap(b, o, i) for o, i in zip(gone, new)])  # and leave while it still reads them
        t0 = time.perf_counter()
        closed = s.close()
        self.check("a BYE is answered at once", closed and time.perf_counter() - t0 < 0.5, round(time.perf_counter() - t0, 3))  # fmt: skip
        said, t0 = [], time.perf_counter()
        while time.perf_counter() - t0 < 30:
            try:
                s = self.attach(self.placement)
                said.append("READY")
                break
            except sw.CannotListen:
                raise
            except sw.SplitRefused as exc:
                said.append(exc.check.name)
                time.sleep(0.2)
        waited = time.perf_counter() - t0
        self.check("until the placement is back it says NOT_READY, then READY", set(said[:-1]) == {"NOT_READY"} and said[-1] == "READY" and waited > 5, {"answers": len(said), "kinds": sorted(set(said)), "seconds": round(waited, 1)})  # fmt: skip
        self.check("and the placement's experts answer as before", ask(s) == first, len(gone))  # fmt: skip
        s.swap([sw.Swap(b, o, i) for o, i in zip(gone, new)])
        s.close()
        t0 = time.perf_counter()
        self.stop_member()
        self.check("a member told to stop does not finish the reads first", time.perf_counter() - t0 < 3, round(time.perf_counter() - t0, 1))  # fmt: skip

    def legs(self) -> None:
        ids = self.ids[:320]
        assert len(ids) == 320, "the text is too short"
        prompt, body = ids[:64], ids[64:]
        text = [(0, "new", 64, prompt), (0, "on", 1, body)]

        def far(x, y):
            return float(np.abs(x - y).max() / np.abs(y).max())

        alone = self.run("alone", text, split=False)
        static = self.run("static", text, follow=False)
        follow = self.run("follow", text)
        f = follow["split"]["follow"]
        self.check("the set moves", f["swaps"] > 50 and f["commits"] > 5 and f["starts"] == 1 and f["rewinds"] == 0, f)  # fmt: skip
        self.reading("experts served there: following, not", (follow["split"]["pairs"], static["split"]["pairs"]))  # fmt: skip
        d_static, d_follow = far(static["logits"], alone["logits"]), far(follow["logits"], alone["logits"])  # fmt: skip
        self.check("the logits are this machine's own, as closely as without swaps", d_follow < max(4 * d_static, 1e-4), {"follow": d_follow, "static": d_static})  # fmt: skip

        again = self.run("again", text)
        self.check("a new process repeats bit for bit, on a member that served before", (again["logits"] == follow["logits"]).all(), again["split"]["follow"]["moved_now"])  # fmt: skip
        self.wait_said("PLACEMENT put back", 2)

        twice = self.run("twice", text + text)
        n = len(ids)
        self.check("a session from position 0 repeats the first", (twice["logits"][n:] == follow["logits"]).all(), twice["split"]["follow"])  # fmt: skip

        other = self.ids[320:520]
        a, b = body[:100], body[100:]
        mixed = self.run("mixed", [(0, "new", 64, prompt), (0, "on", 1, a), (1, "new", 64, other[:64]), (1, "on", 1, other[64:]), (0, "on", 1, b)])  # fmt: skip
        mine = np.concatenate([mixed["logits"][: 64 + 100], mixed["logits"][64 + 100 + 200 :]])  # fmt: skip
        self.check("another sequence in between changes nothing", (mine == follow["logits"]).all(), mixed["split"]["follow"])  # fmt: skip
        self.check("both turns moved the slots", mixed["split"]["follow"]["switches"] >= 2, mixed["split"]["follow"]["switches"])  # fmt: skip

        # a persona head in sequence 2, two sessions forked from it one after the other onto the same seat
        fork = [(2, "new", 64, prompt), (1, "fork:2", 1, body), (1, "fork:2", 1, body)]
        forked = self.run("forked", fork)
        m = len(body)
        self.check("two sessions on one seat are the same", (forked["logits"][64 : 64 + m] == forked["logits"][64 + m :]).all(), forked["split"]["follow"])  # fmt: skip

        back = self.run("back", [*text, (0, "back:200", 1, ids[200:])])
        d = far(back["logits"][n:], alone["logits"][200:])
        self.check("after a rewind the routing is exact, and it is counted", d < max(4 * d_static, 1e-4) and back["split"]["follow"]["rewinds"] == 1, d)  # fmt: skip

        doc = json.loads(self.placement.read_text())
        del doc["follow"]
        bare = self.out / "bare.json"
        bare.write_text(json.dumps(doc))
        said = self.run("bare", text, placement=bare)
        self.check("a placement without the table is refused", "follow table" in said.get("refused", ""), said)  # fmt: skip

        doc["follow"] = {"misses": {b: [0.0] * 3 for b in doc["model"]["expert_bytes"]}}
        bare.write_text(json.dumps(doc))
        said = self.run("short", text, placement=bare)
        self.check("a table of another length is refused", "its follow table has no" in said.get("refused", ""), said)  # fmt: skip

        def kill(p):
            while (self.out / "lost.logits").exists() is False or (self.out / "lost.logits").stat().st_size < 90 * 4 * alone["n_vocab"]:  # fmt: skip
                time.sleep(0.01)
            self.member.kill()

        lost = self.run("lost", text, during=kill)
        self.member.wait(10)
        self.member = None
        self.check("a member lost in a run is named", lost["rc"] == -4 and lost["split"]["state"] == "lost", lost["split"].get("failure"))  # fmt: skip

    def close(self) -> int:
        self.stop_member()
        (self.out / "results.json").write_text(json.dumps(self.results, indent=1, default=str) + "\n")  # fmt: skip
        bad = [r["name"] for r in self.results if not r["ok"]]
        print("FAILED: " + "; ".join(bad) if bad else "all passed")
        return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("--tree", "--model", "--log", "--text", "--out"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--slots", type=int, default=24)
    rung = Rung(ap.parse_args())
    try:
        rung.prepare()
        rung.leg_back()
        rung.leg_member()
        rung.start_member()
        rung.legs()
    except Exception as exc:
        rung.check("the rung runs to its end", False, repr(exc))
        raise
    finally:
        rc = rung.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
