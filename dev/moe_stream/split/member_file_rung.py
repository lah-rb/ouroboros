#!/usr/bin/env python3
"""A split whose ends do not hold the whole GGUF, against the same split whose ends do (reference.yaml M3), over the loopback.

    member_file_rung.py --tree BUILT_TREE --model PART1.gguf --out DIR [--trunk DIR --pack DIR] [--slots 24] [--budget-mib 700]
                        [--file-mib 1400] [--tokens 200] [--vocab 2000] [--cards] [--build build-cpu]

A real split-member on this machine's CPU, first on the whole GGUF, then on a member file; a primary on the whole GGUF, then (with
--trunk and --pack) on the single copy. Every token is forced and every logit is kept, so "the same" is the same bits, with the set
fixed and following. Then what must be refused, by name: a file for another model, for another placement, cut short, damaged; an expert
outside the file; another commit; a pack that is not the trunk's.

The placement is ranked on made-up counts, nearly even, so that the text moves the set: this measures nothing but sameness.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import placement as P
from follow_rung import PORT, Failed, Rung, sw

HERE = Path(__file__).resolve().parent
LLMVP = HERE.parents[2] / "llmvp"


class FileRung(Rung):
    def __init__(self, a) -> None:
        super().__init__(a)
        self.bin = a.tree / a.build / "bin"
        libs = [str(self.bin), os.environ.get("LD_LIBRARY_PATH", "")]
        self.env["LD_LIBRARY_PATH"] = ":".join(filter(None, libs))
        self.member_env = dict(self.env)
        if a.cards:
            del self.env["CUDA_VISIBLE_DEVICES"]

    def tool(self, *argv, ok: bool = True) -> str:
        env = {**os.environ, "PYTHONPATH": str(LLMVP), "PYTHONDONTWRITEBYTECODE": "1"}
        p = subprocess.run([sys.executable, *map(str, argv)], env=env, capture_output=True, text=True)  # fmt: skip
        if ok and p.returncode != 0:
            raise Failed(f"{argv}: {p.stderr[-800:]}")
        return p.stdout

    def member_file(self, placement: Path, out: str, *source) -> Path:
        d = self.out / out
        shutil.rmtree(d, ignore_errors=True)
        said = self.tool(LLMVP / "llmvp.py", "--member-file", "--placement", placement, "--out", d, "--threads", 8, *source)  # fmt: skip
        self.reading(f"member file ({out})", said.strip().splitlines()[-1])
        (path,) = d.iterdir()
        return path

    def prepare(self) -> None:
        subprocess.run(
            ["g++-13", "-O2", "-std=c++17", f"-I{self.a.tree}/include", f"-I{self.a.tree}/ggml/include", f"-I{self.a.tree}/src",
             str(HERE / "follow_driver.cpp"), f"-L{self.bin}", "-lllama", "-lggml", "-lggml-base", "-o", str(self.driver)],
            check=True, env=self.env,
        )  # fmt: skip
        model = P.read_model(self.a.model)
        used, n = model.n_expert_used, model.n_expert
        rng = np.random.default_rng(11)
        rows = []
        for b in model.expert_tensors():
            tokens = 1000
            row = np.full(n, tokens * used // n)
            row[: tokens * used - row.sum()] += 1
            i, j = rng.permutation(n)[: n // 2 * 2].reshape(2, -1)
            by = np.minimum(rng.integers(0, 4, len(i)), row[j])
            row[i] += by
            row[j] -= by
            rows.append("\t".join(map(str, [b, *row])))
        counts = self.out / "counts.tsv"
        counts.write_text("\n".join(rows) + "\n")
        self.placement, self.bare = self.out / "placement.json", self.out / "bare.json"
        made = ["--model", self.a.model, "--counts", counts, "--budget-mib", self.a.budget_mib, "--allocation", "even"]  # fmt: skip
        self.tool(HERE / "placement.py", *made, "--out", self.bare)
        self.tool(HERE / "placement.py", *made, "--file-mib", self.a.file_mib, "--out", self.placement)  # fmt: skip
        self.doc = json.loads(self.placement.read_text())
        if self.a.trunk:
            again = self.out / "from_trunk.json"
            first = sorted(self.a.trunk.glob("*.gguf"))[0]
            self.tool(HERE / "placement.py", "--model", first, "--pack", self.a.pack, *made[2:], "--file-mib", self.a.file_mib, "--out", again)  # fmt: skip
            same = json.loads(again.read_text())
            self.check("the placement made on the single copy is the whole GGUF's", same == self.doc, same["model"]["fingerprint"])  # fmt: skip
        few = np.random.default_rng(5).integers(1, self.a.vocab, 60)
        ids = np.random.default_rng(6).choice(few, self.a.tokens + 32).tolist()
        self.text = [(0, "new", 32, ids[:32]), (0, "on", 1, ids[32:])]

    def on(self, model: Path, what, pack: Path | None = None):
        """``what()`` with this primary."""
        before, self.a.model = self.a.model, model
        if pack:
            self.env.update(LLAMA_MOE_STREAM_PACKED=str(pack), LLAMA_MOE_STREAM_READ_CHUNK_KB="512", LLAMA_MOE_STREAM_DIRECT_CHUNKED="1")  # fmt: skip
        try:
            return what()
        finally:
            self.a.model = before
            for k in ("PACKED", "READ_CHUNK_KB", "DIRECT_CHUNKED"):
                self.env.pop(f"LLAMA_MOE_STREAM_{k}", None)

    def run(self, name, *args, **kw):
        row = super().run(name, *args, **kw)
        self.wait_ready()  # its set is back before the next one starts
        return row

    def start_member_on(self, model: Path, *extra: str) -> None:
        env, self.env = self.env, self.member_env
        try:
            self.on(model, lambda: self.start_member(None, *extra))
        finally:
            self.env = env

    def refused_start(
        self, model: Path, placement: Path, *extra: str
    ) -> tuple[int, str]:
        p = subprocess.run(
            [str(self.bin / "split-member"), "--model", str(model), "--placement", str(placement), "--rig", f"127.0.0.1:{PORT}", "--address", "127.0.0.1",
             "--refuse-if-port", "0", "--margin-mib", "0", "--device", "CPU", *extra],
            env=self.member_env, capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        said = [x for x in p.stdout.splitlines() if "FAILED" in x or "CHECK" in x]
        return p.returncode, said[-1][20:] if said else p.stdout[-300:]

    def legs(self) -> None:
        a = self.a
        whole, texts = a.model, {}

        def two(name):
            for how in ("fixed", "follow"):
                texts[name, how] = self.run(f"{name}_{how}", self.text, follow=how == "follow")  # fmt: skip

        def same(name, what):
            for how in ("fixed", "follow"):
                x, y = texts[name, how], texts["whole", how]
                far = int((x["logits"] != y["logits"]).any(1).sum())
                self.check(f"{what}, {how}: the same bits", far == 0 and x["rc"] == 0, f"{len(y['logits'])} rows, {far} differ; {x['split']['pairs']} experts served there")  # fmt: skip

        self.start_member_on(whole)
        two("whole")
        f = texts["whole", "follow"]["split"]["follow"]
        self.check("the set moves", f["swaps"] > 0, f"{f['swaps']} swaps")
        other = (texts["whole", "fixed"]["logits"] != texts["whole", "follow"]["logits"]).any()  # fmt: skip
        self.reading("the two sets round otherwise, so the member's part shows in the logits", bool(other))  # fmt: skip
        self.stop_member()

        file = self.member_file(self.placement, "from_gguf", "--model", whole)
        self.start_member_on(file)
        two("file")
        same("file", "member on a member file")
        if a.trunk:
            packed = self.member_file(self.placement, "from_pack", "--pack", a.pack, "--trunk", a.trunk)  # fmt: skip
            self.check("the file written from the pack is the GGUF's, byte for byte", subprocess.run(["cmp", file, packed]).returncode == 0, packed.name)  # fmt: skip
            first = sorted(a.trunk.glob("*.gguf"))[0]
            self.on(first, lambda: two("single"), a.pack)
            same("single", "primary on the single copy, member on a member file")
            self.primary_refusals(first)
        self.swap_outside()
        self.stop_member()
        self.refusals(file)

    def primary_refusals(self, first: Path) -> None:
        said = self.on(first, lambda: Rung.run(self, "nopack", self.text))
        self.check("a primary on a trunk without its pack is refused", "LLAMA_MOE_STREAM_PACKED is not set" in said.get("refused", ""), said)  # fmt: skip
        other = self.out / "other_pack"
        shutil.rmtree(other, ignore_errors=True)
        other.mkdir()
        packs = sorted(self.a.pack.glob("blk.*.pack"))
        for p in packs:
            (other / p.name).symlink_to(p.resolve())
        (other / packs[0].name).unlink()
        (other / packs[0].name).symlink_to(packs[1].resolve())
        said = self.on(first, lambda: Rung.run(self, "otherpack", self.text), other)
        self.check("... and with another pack", f"{packs[0].name}: is not the pack this trunk was made with" in said.get("refused", ""), said)  # fmt: skip
        shutil.rmtree(other)

    def swap_outside(self) -> None:
        """A primary that asks for what the file has not got; and one that is told a file that lacks the member's own."""
        (held,), (has,) = ([m["layers"] for m in self.doc[k]] for k in ("members", "files"))  # fmt: skip
        b = next(b for b in has if held[b])
        outside = next(e for e in range(self.doc["model"]["n_expert"]) if e not in has[b])  # fmt: skip
        s = self.attach(self.placement)
        try:
            s.swap([sw.Swap(int(b), held[b][0], outside)])
            said = "accepted"
        except sw.ProtocolViolation as exc:
            said = str(exc)
        self.check("the member refuses a swap for an expert outside its file", f"layer {b} expert {outside} is not in this member's file" in said, said)  # fmt: skip
        doc = json.loads(self.placement.read_text())
        doc["files"][0]["layers"][b].remove(held[b][0])
        parts = (doc["mode"], doc["budget"]["bytes"], [held], P.file_layers(doc))
        doc["hash"] = P.placement_hash(doc["model"]["fingerprint"], *parts)
        lacks = self.out / "lacks.json"
        lacks.write_text(P.dumps(doc))
        said = Rung.run(self, "lacks", self.text, placement=lacks)
        self.check("the primary refuses a file without the member's own expert", f"layer {b}, expert {held[b][0]} is the member's and not in its file" in said.get("refused", ""), said)  # fmt: skip

    def refusals(self, file: Path) -> None:
        def refused(what: str, says: str, *args, rc: int = 1) -> None:
            code, said = self.refused_start(*args)
            self.check(f"refused: {what}", code == rc and says in said, said)

        code, said = self.refused_start(file, self.placement, "--check")
        self.check("--check of a whole file passes", code == 0 and "passed" in said, said)  # fmt: skip
        refused("a placement that does not say what the file holds", "does not say what the member's file holds", file, self.bare)  # fmt: skip
        doc = json.loads(self.bare.read_text())
        smaller = self.out / "smaller.json"
        held = doc["members"][0]["bytes"] + 4 * max(doc["model"]["expert_bytes"].values())  # fmt: skip
        smaller.write_text(P.dumps(P.with_file(doc, held)))
        refused("another placement", "was made for placement", file, smaller)
        other = json.loads(self.placement.read_text())
        other["model"]["fingerprint"] = "sha256:" + "0" * 64
        other["hash"] = P.placement_hash(other["model"]["fingerprint"], other["mode"], other["budget"]["bytes"], [m["layers"] for m in other["members"]], P.file_layers(other))  # fmt: skip
        model = self.out / "other_model.json"
        model.write_text(P.dumps(other))
        refused("another model", "the placement was made for model sha256:0000", file, model)  # fmt: skip

        bad = self.out / "bad.member.gguf"
        shutil.copy(file, bad)
        os.truncate(bad, file.stat().st_size - 4096)
        refused("a file cut short", "truncated", bad, self.placement)
        shutil.copy(file, bad)
        with bad.open("r+b") as f:
            f.seek(
                -4096 * 5, 2
            )  # the last tensor's last expert: one of the next-ranked, or padding's neighbour
            at = f.tell()
            b = f.read(1)
            f.seek(at)
            f.write(bytes([b[0] ^ 16]))
        refused("--check of a file with one bit changed", "is not what it was written with", bad, self.placement, "--check")  # fmt: skip
        bad.unlink()

        self.start_member_on(file, "--tree-commit", "ab" * 20)
        said = Rung.run(self, "commit", self.text) if self.never_ready() else {}
        self.check("a member of another commit is refused", "TREE_COMMIT" in said.get("refused", ""), said)  # fmt: skip
        self.stop_member()

    def never_ready(self) -> bool:
        self.wait_ready = lambda: None  # its handshake would refuse this client too
        return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("--tree", "--model", "--out"):
        ap.add_argument(k, type=Path, required=True)
    for k in ("--trunk", "--pack"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--build", default="build-cpu")
    ap.add_argument("--slots", type=int, default=24)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--budget-mib", type=float, default=700)
    ap.add_argument("--file-mib", type=float, default=1400)
    ap.add_argument("--cards", action="store_true", help="the primary on both cards, a tensor split")  # fmt: skip
    rung = FileRung(ap.parse_args())
    try:
        rung.prepare()
        rung.legs()
    except Exception as exc:
        rung.check("the rung runs to its end", False, repr(exc))
        raise
    finally:
        rc = rung.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
