"""Replay val loss by position in the document: is the general-text drift a doc-START effect? (CPU)"""
import json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
from transformers import AutoModelForCausalLM
sys.path.insert(0, os.path.expanduser("~/Repos/ouroboros/dev/rock_olmo"))
from packed_dataset import shards_for, PAD_ID
torch.set_num_threads(16)
C = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage1")
SETS = sys.argv[2:] or ["replay"]
BUCKETS = [(0, 128), (128, 512), (512, 2048), (2048, 10**9)]
src_of = lambda d: d.split("/")[1] if d.startswith("replay/") else d.split("-")[0]
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32, attn_implementation="sdpa").eval()
for name in SETS:
    sh = shards_for(C, f"val-{name}-", 4096)[0]
    idx = json.load(open(os.path.join(C, f"val-{name}-000.idx.json")))
    seen = {}; t0 = time.time(); tot = {}; cnt = {}
    for b in range(len(sh)):
        ids = np.asarray(sh.ids[b], dtype=np.int64); m = np.asarray(sh.mask[b]) if sh.mask is not None else (ids != PAD_ID)
        pos = np.full(4096, -1); src = np.full(4096, "", dtype=object)
        for d, s, e in idx[b]:
            base = seen.get(d, 0); pos[s:e] = base + np.arange(e - s); seen[d] = base + (e - s); src[s:e] = src_of(d)
        with torch.no_grad():
            lp = torch.log_softmax(model(torch.tensor(ids)[None]).logits[0, :-1].float(), -1)
        nll = -lp.gather(1, torch.tensor(ids[1:])[:, None])[:, 0].numpy()
        ok = (m[1:] > 0) & (ids[1:] != PAD_ID) & (pos[1:] >= 0)
        for sname in set(src[1:][ok]):
            for i, (lo, hi) in enumerate(BUCKETS):
                sel = ok & (src[1:] == sname) & (pos[1:] >= lo) & (pos[1:] < hi)
                tot[(sname, i)] = tot.get((sname, i), 0.0) + float(nll[sel].sum()); cnt[(sname, i)] = cnt.get((sname, i), 0) + int(sel.sum())
    print(json.dumps({"model": sys.argv[1], "set": name, "buckets": [f"{lo}-{hi}" for lo, hi in BUCKETS],
                      "by_source": {sn: {"nll": [round(tot[(sn, i)] / max(1, cnt[(sn, i)]), 4) for i in range(len(BUCKETS))],
                                         "tokens": [cnt[(sn, i)] for i in range(len(BUCKETS))]} for sn in sorted({k[0] for k in tot})},
                      "secs": round(time.time() - t0)}), flush=True)
