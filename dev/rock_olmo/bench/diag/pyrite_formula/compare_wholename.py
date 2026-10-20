"""Greedy (the demo's stored answers) vs whole-name decoding, per model / set / pair; % = (HIT + NEAR/2) / n."""
import collections
import json
import os

D = os.path.expanduser("~/Repos/ouroboros/dev/rock_olmo/candle_demo")
NAME_PAIRS = ("bands>name", "bands+lines>name", "formula>name")


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


greedy = {}  # (model, probe) -> status
for path, setname in ((f"{D}/responses.jsonl", None), (f"{D}/responses.validation.jsonl", "validation"),
                      (os.path.expanduser("~/tmp/responses_v3l_check.jsonl"), None),
                      (os.path.expanduser("~/tmp/responses_v3l_check.validation.jsonl"), "validation")):
    for r in load(path)[1:]:
        if r.get("type") == "response":
            greedy[(r["model"], r["probe"])] = r["status"]
wn = {}
for path in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "wholename_results.jsonl"),):
    for r in load(path):
        wn[(r["model"], r["probe"])] = r
pair_of = lambda pid: pid.split(":")[-1]
pct = lambda st: 100 * sum({"HIT": 1, "NEAR": 0.5}.get(s, 0) for s in st) / max(1, len(st))
rows = collections.defaultdict(lambda: {"g": [], "w": []})
flips = collections.defaultdict(list)
for (m, pid), r in wn.items():
    key = (m, r["set"], pair_of(pid))
    rows[key]["w"].append(r["status"])
    if (m, pid) in greedy:
        g = greedy[(m, pid)]
        rows[key]["g"].append(g)
        if g != r["status"]:
            flips[key].append((pid.split(":")[-2] if pid.startswith("cues:") else pid.split(":")[0], g, r["status"], r["answer"]))
order = {"canned": 0, "validation": 1, "cues": 2}
models = ["base", "p23s1", "v3l", "p23s2"]
print(f"{'model':7s} {'set':10s} {'pair':17s} {'n':>5s} | {'greedy HIT/NEAR':>15s} {'%':>6s} | {'whole-name HIT/NEAR':>19s} {'%':>6s}")
for key in sorted(rows, key=lambda k: (models.index(k[0]) if k[0] in models else 9, order[k[1]], k[2])):
    m, s, p = key
    g, w = rows[key]["g"], rows[key]["w"]
    gs = f"{g.count('HIT')}/{g.count('NEAR')}" if g else "—"
    print(f"{m:7s} {s:10s} {p:17s} {len(w):5d} | {gs:>15s} {pct(g) if g else float('nan'):6.1f} | "
          f"{w.count('HIT'):>12d}/{w.count('NEAR'):<6d} {pct(w):6.1f}")
print()
for key in sorted(flips):
    if key[1] in ("canned", "validation"):
        print(key, flips[key])
# the cue comparison (rescued / hurt) under whole-name, featured model
for m in ("p23s2", "v3l"):
    by = collections.defaultdict(dict)
    for (mm, pid), r in wn.items():
        if mm == m and r["set"] == "cues":
            _, sp, pair = pid.split(":", 2)
            by[sp][pair] = r["status"] == "HIT"
    c = collections.Counter()
    for v in by.values():
        if len(v) == 2:
            b, l = v["bands>name"], v["bands+lines>name"]
            c["n"] += 1; c["bands"] += b; c["lines"] += l; c["rescued"] += l and not b; c["hurt"] += b and not l; c["both_miss"] += not (b or l)
    if c["n"]:
        print(f"cue set, whole-name, {m}: {dict(c)}")
