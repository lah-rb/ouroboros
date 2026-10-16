"""Score GLM-OCR whole-page reads of pages paddle looped on."""

import json
import os
import re
import sys

sys.path.insert(0, "/home/lah-rb/Repos/ouroboros/tools/pdf_extract")
import ocr_loop_lib as L  # noqa: E402
SUB = sys.argv[1] if len(sys.argv) > 1 else "glm"

B = os.path.dirname(os.path.abspath(__file__))  # pages/ (PNG renders) are regenerated, not committed
MARK = re.compile(r"\*\[degenerate OCR run collapsed:[^\]]*\]\*")
TAG = re.compile(r"<[^>]+>|\$+|\\[a-z]+|[#*|_`]")


def words(t: str) -> list[str]:
    return re.findall(r"[^\W_]{2,}|\d+(?:[.,]\d+)?", TAG.sub(" ", t).lower())


def clean(raw: str) -> str:
    # llama-mtmd-cli prints the answer on stdout; drop any trailing stats lines
    return raw.strip()


rows = []
for m in json.load(open(os.path.join(B, "pages.json"))):
    n = m["png"][:-4]
    p = os.path.join(B, SUB, n + ".txt")
    if not os.path.exists(p):
        continue
    glm = clean(open(p, encoding="utf-8", errors="replace").read())
    pad = m["paddle_page"]
    pad_clean = MARK.sub(" ", pad)
    pw, gw = words(pad_clean), set(words(glm))
    cover = sum(1 for w in pw if w in gw) / max(1, len(pw))
    loops = L.find_loops(glm)
    near = L.find_near_loops(glm)
    # what GLM wrote where paddle's marker sits: anchor on the words around it
    mk = MARK.search(pad)
    before = words(pad[: mk.start()])[-6:]
    after = words(pad[mk.end():])[:6]
    gl = words(glm)
    seg = ""
    if before:
        for i in range(len(gl) - len(before)):
            if gl[i : i + len(before)] == before:
                j = i + len(before)
                end = j + 60
                if after:
                    for k in range(j, min(len(gl) - len(after), j + 2000)):
                        if gl[k : k + 2] == after[:2]:
                            end = k
                            break
                seg = " ".join(gl[j:end])
                break
    rows.append({"page": n, "glm_chars": len(glm), "paddle_chars": len(pad_clean), "coverage": round(cover, 2),
                 "loops": len(loops) if loops else 0, "near_loops": len(near) if near else 0,
                 "marker": m["marker"][30:110], "at_marker": seg[:300]})  # fmt: skip
json.dump(rows, open(os.path.join(B, f"score_{SUB}.json"), "w"), ensure_ascii=False, indent=1)
for r in rows:
    print(f"{r['page'][:52]:52} glm {r['glm_chars']:6} pad {r['paddle_chars']:6} cover {r['coverage']:.2f} loops {r['loops']} near {r['near_loops']}")
    print(f"      paddle looped: {r['marker'][:70]}")
    print(f"      GLM there:     {r['at_marker'][:160] or '(anchor not found)'}")
