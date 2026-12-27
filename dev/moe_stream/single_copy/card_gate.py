"""The card gate of the single-copy pack (card_gate.sh runs it and checks the machine first). See card_gate.sh."""

import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1])
L = Path(__file__).resolve().parents[3] / "llmvp"
OLD = Path(
    os.environ.get("SINGLE_COPY_TESTS", "/mnt/rockolmo2/single_copy_test")
)  # gpt-oss-20b: a feed-forward width of 2,880, which two cards do not halve
T = (
    OLD / "qwen3"
)  # Qwen3-30B-A3B, experts requantised to MXFP4: a width of 768, 384 a card
BUNDLE = os.environ.get("BUNDLE", "moe-stream-split")
TREE = (
    Path(
        json.loads(
            (Path.home() / "llmvp_backends" / BUNDLE / "manifest.json").read_text()
        )["tree"]
    )
    / "build/bin"
)
PART, OLD_PART = (
    "qwen3-30b-a3b-MXFP4-00001-of-00006.gguf",
    "gpt-oss-20b-MXFP4-00001-of-00009.gguf",
)
TRUNK, TWO, PACK = T / "trunk" / PART, T / "src" / PART, T / "pack"
N, SLOTS = 64, 16
# gpt-oss-20b's experts have biases, for which the tree refuses a prompt's waves under a tensor split (they computed another model:
# until 2026-12-26 case 6 passed on its text). 4 experts a token: a micro-batch of 4 tokens never touches more than the 16 slots
# hold, so there are no waves. (A slot for every expert is no way out: nothing is streamed then, and no pack is opened)
OLD_UB = 4
os.chdir(L)
sys.path.insert(0, str(L))
from onboarding import stream_gate as sg  # noqa: E402
from onboarding._gate import PYTHON, worker_env  # noqa: E402

failed = []


def verdict(ok: bool, what: str, detail: str = "") -> None:
    print(
        f"{'PASS' if ok else 'FAIL'}  {what}{': ' + detail if detail else ''}",
        flush=True,
    )
    if not ok:
        failed.append(what)


def direct(
    label: str, model: Path, pack: Path = PACK, ub: int = 512, **env
) -> tuple[int, str, str]:
    """The gate's own llama-completion line and environment, its whole log kept. A None in env unsets a variable."""
    a = sg.resolve(
        sg.build_parser().parse_args(
            [
                "--model",
                str(model),
                "--packed",
                str(pack),
                "--bundle",
                BUNDLE,
                "--bin-dir",
                str(TREE),
                "--n",
                str(N),
                "--slots",
                str(SLOTS),
                "--ub",
                str(ub),
            ]
        )
    )
    # MiMo's 96 GiB loader RAM cache is not this 12 GB model's: 8 GiB here (the gate itself, leg 4, takes the config's)
    full = {
        **worker_env(),
        **a.env,
        "LLAMA_MOE_STREAM_RAM_CACHE_GB": "8",
        **{k: v for k, v in env.items() if v is not None},
    }
    full["LD_LIBRARY_PATH"] = f"{TREE}:{full['LD_LIBRARY_PATH']}"
    for k in [k for k, v in env.items() if v is None]:
        full.pop(k, None)
    t = time.monotonic()
    r = subprocess.run(
        [*sg.tool_cmd(a), "-lv", "4"], env=full, capture_output=True, timeout=600
    )
    text, err = r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")
    (OUT / f"{label}.txt").write_text(text)
    (OUT / f"{label}.err").write_text(err)
    print(
        f"      {label}: exit {r.returncode}, {time.monotonic() - t:.0f} s, {len(text)} characters",
        flush=True,
    )
    return r.returncode, text.strip(), err


def gate(label: str, model: Path) -> dict:
    """llmvp.py --stream-gate --packed: the tree's llama-completion against ouro_llama on the bundle."""
    rec = OUT / f"{label}.json"
    t = time.monotonic()
    r = subprocess.run(
        [
            PYTHON,
            "llmvp.py",
            "--stream-gate",
            "--model",
            str(model),
            "--packed",
            str(PACK),
            "--bundle",
            BUNDLE,
            "--bin-dir",
            str(TREE),
            "--n",
            str(N),
            "--slots",
            str(SLOTS),
            "--out",
            str(rec),
        ],
        env=worker_env(),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=900,
    )
    (OUT / f"{label}.log").write_text(r.stdout + r.stderr)
    print(
        f"      {label}: exit {r.returncode}, {time.monotonic() - t:.0f} s", flush=True
    )
    return (
        json.loads(rec.read_text())
        if rec.exists()
        else {"error": (r.stderr or r.stdout)[-400:]}
    )


def loads(err: str) -> tuple[int, int]:
    m = re.search(
        r"packed = (\d+) loads, [\d.]+ of the raw bytes sent to the cards, (\d+) slots verified",
        err,
    )
    return (int(m[1]), int(m[2])) if m else (0, 0)


def same(what: str, got: str, want: str) -> None:
    k = next(
        (i for i, (x, y) in enumerate(zip(got, want)) if x != y),
        min(len(got), len(want)),
    )
    verdict(
        bool(want) and got == want,
        what,
        f"{len(want)} characters identical"
        if got == want
        else f"they part at character {k}: {got[k : k + 40]!r} / {want[k : k + 40]!r}",
    )


# 0. before anything loads: does this pack's cut fit two cards at 1:1? Its header has each weight's axis and column size
packs, bad = sorted(PACK.glob("blk.*.pack")), set()
for p in packs:
    h = p.open("rb").read(4096)
    n_w, nb = struct.unpack_from("<I", h, 16)[0], struct.unpack_from("<Q", h, 40)[0]
    for w in range(n_w):
        _, axis, col = struct.unpack_from("<QII", h, 56 + 16 * w)
        width = col // 17 * 32 if axis == 0 else nb // col
        if width % 256:
            bad.add(width)
manifest = json.loads((PACK / "manifest.json").read_text())
verdict(
    not bad
    and len(packs) == len(manifest["layers"])
    and manifest["single_copy"]["complete"],
    "0 the pack is whole and two cards halve its experts",
    f"{len(packs)} layers"
    + (f", widths {sorted(bad)} are not multiples of 256" if bad else ""),
)
if failed:
    print("CARD GATE FAIL: nothing was loaded")
    sys.exit(1)
# 1. the reference: the ordinary GGUF, no pack anywhere
rc, plain, _ = direct("two_copy_gguf", TWO, LLAMA_MOE_STREAM_PACKED=None)
verdict(rc == 0 and len(plain) > 50, "1 the two-copy GGUF generates")
# 2. the cards decode the only copy, bit for bit: the same pack files beside the GGUF they came from
rc, text, err = direct(
    "two_copy_pack_verified", TWO, LLAMA_MOE_STREAM_PACKED_VERIFY="1"
)
n, ok = loads(err)
verdict(
    rc == 0
    and "decoded on the cards; every decoded slot" in err
    and n > 0
    and ok == n
    and "differs from the model's file" not in err,
    "2 every slot the cards decoded equals the GGUF's bytes",
    f"{ok} of {n} loads",
)
same("2 its text is the two-copy GGUF's", text, plain)
# 3. the trunk and its pack on the cards
rc, text, err = direct("trunk_pack", TRUNK)
n, _ = loads(err)
verdict(
    rc == 0
    and "is a trunk" in err
    and re.search(r"packed \(format 3\).*decoded on the cards", err) is not None
    and n > 0,
    "3 the trunk's experts come from the pack, decoded on the cards",
    f"{n} loads",
)
same("3 its text is the two-copy GGUF's", text, plain)
# 4. the gate itself: ouro_llama on the bundle against the tree's tool, on the trunk
g = gate("stream_gate_trunk", TRUNK)
verdict(
    g.get("identical") is True,
    "4 --stream-gate --packed on the trunk",
    "IDENTICAL" if g.get("identical") else str(g.get("error") or g.get("ouro"))[-300:],
)
same(
    "4 ouro_llama's text on the trunk is the two-copy GGUF's",
    (g.get("ouro") or {}).get("text", "").strip(),
    plain,
)
# 5. on the cards too a trunk without its pack is refused, by name
rc, text, err = direct("trunk_no_pack", TRUNK, LLAMA_MOE_STREAM_PACKED=None)
verdict(
    rc != 0 and not text and "this GGUF is a trunk" in err and "cannot be used" in err,
    "5 a trunk without its pack is refused by name",
    f"exit {rc}",
)
# 6. a pack whose halves are not the cards' is refused when it is opened (2026-12-23: it aborted at the first load)
rc, text, err = direct(
    "wrong_cut_trunk", OLD / "trunk" / OLD_PART, OLD / "pack", OLD_UB
)
verdict(
    rc == 1
    and not text
    and "this GGUF is a trunk" in err
    and "the cards do not split" in err,
    "6 a trunk whose pack the cards do not halve is refused by name",
    f"exit {rc}",
)
whole = OLD / "src_gate" / OLD_PART
rc, old_plain, _ = direct(
    "wrong_cut_no_pack", whole, ub=OLD_UB, LLAMA_MOE_STREAM_PACKED=None
)
verdict(rc == 0 and len(old_plain) > 50, "6 that model's GGUF generates without a pack")
rc, text, err = direct("wrong_cut_two_copies", whole, OLD / "pack", OLD_UB)
verdict(
    rc == 0
    and len(text) > 50
    and "the cards do not split" in err
    and "reading the GGUF instead" in err
    and loads(err) == (0, 0),
    "6 with two copies the GGUF is read instead, and the log says so",
    f"exit {rc}",
)
same("6 its text is the one without a pack", text, old_plain)

print(("CARD GATE FAIL: " + "; ".join(failed)) if failed else "CARD GATE PASS")
sys.exit(1 if failed else 0)
