"""(dev/vision_occupancy.py — usage: python dev/vision_occupancy.py LOG[,LOG...] "YYYY-MM-DD HH:MM:SS" "YYYY-MM-DD HH:MM:SS")

Where batched vision time goes, from the LLMVP server log.
Per stream: submit ('🔧 batched stream <sid> ... max_gen=G [seq, kind]'),
admit ('🧵 stream <sid> admitted'), complete ('Generation complete: request=X'
where X is the sid, or the request name logged just before the submit).
Table-triage requests (max_gen 16384) also log '👁  vision reasoning' when
they enter the stream semaphore; paired FIFO with the next 16384 submit, the
gap is seat wait + encoder wait + encode + embedding install."""
import collections, re, sys
from datetime import datetime
from statistics import median, quantiles
TS = lambda s: datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").timestamp() + int(s[20:23]) / 1000
STARTED = re.compile(r"Generation started: request=([\w()-]+)")
SUB = re.compile(r"🔧 batched stream (\w+):.*max_gen=(\d+) \[seq \d+, (\w+)\]")
ADM = re.compile(r"🧵 stream (\w+) admitted")
GC = re.compile(r"Generation complete: request=([\w()-]+), prompt=(\d+) tok, generated=(\d+)")
IMG = re.compile(r"image_tokens->nx = (\d+)")
paths, lo, hi = sys.argv[1].split(","), TS(sys.argv[2] + ",000"), TS(sys.argv[3] + ",000")
streams, by_name, last_name, eye_q, eye_gaps, img_tok = {}, {}, None, [], [], []
last_t = None
for p in paths:
    for line in open(p, errors="replace"):
        if line[:4].isdigit() and line[19:20] == ",":
            last_t = TS(line)
        else:
            m = IMG.search(line)
            if m and last_t and lo <= last_t <= hi: img_tok.append(int(m.group(1)))
            continue
        t = last_t
        if "👁  vision reasoning" in line:
            eye_q.append(t); continue
        m = STARTED.search(line)
        if m: last_name = m.group(1); continue
        m = SUB.search(line)
        if m:
            sid, gmax, kind = m.group(1), int(m.group(2)), m.group(3)
            streams[sid] = {"kind": kind, "gmax": gmax, "sub": t}
            if last_name and last_name != "(unnamed)": by_name[last_name] = sid
            last_name = None
            if kind == "vision" and gmax == 16384:
                # requests cancelled inside the semaphore (mission restarts)
                # never submit: drop entries older than the seat-wait cap
                while eye_q and t - eye_q[0] > 900:
                    eye_q.pop(0)
                if eye_q:
                    eye_gaps.append((t, t - eye_q.pop(0)))
            continue
        m = ADM.search(line)
        if m and m.group(1) in streams: streams[m.group(1)]["adm"] = t; continue
        m = GC.search(line)
        if m:
            sid = m.group(1) if m.group(1) in streams else by_name.get(m.group(1))
            if sid in streams: streams[sid]["done"] = t; streams[sid]["gen"] = int(m.group(3))
ev = []
for s in streams.values():
    if "done" not in s or s["done"] < lo or s["sub"] > hi: continue
    k = "v" if s["kind"] == "vision" else "t"
    adm = s.get("adm", s["sub"])
    ev += [(s["sub"], k + "q", 1), (adm, k + "q", -1), (adm, k + "d", 1), (s["done"], k + "d", -1)]
ev.sort()
cur = collections.Counter(); prev = None; acc = collections.Counter(); seat_hist = collections.Counter(); vd_hist = collections.Counter()
for t, key, dlt in ev:
    if prev is not None and t > prev:
        t0, t1 = max(prev, lo), min(t, hi)
        if t1 > t0:
            dt = t1 - t0
            acc["T"] += dt
            for k2 in ("vq", "vd", "tq", "td"): acc[k2] += cur[k2] * dt
            seat_hist[min(cur["vd"] + cur["td"], 9)] += dt
            vd_hist[cur["vd"]] += dt
    cur[key] += dlt; prev = t
T = acc["T"]
print(f"window {sys.argv[2]} .. {sys.argv[3]}: {T/3600:.1f} h, {sum(1 for s in streams.values() if s['kind']=='vision' and 'done' in s and lo<=s['done']<=hi)} vision streams")
print(f"  time-weighted: vision decoding {acc['vd']/T:.2f}, vision queued at the engine {acc['vq']/T:.2f}, text decoding {acc['td']/T:.2f}, text queued {acc['tq']/T:.2f}")
print("  vision streams decoding (share of time): " + ", ".join(f"{k}:{100*v/T:.0f}%" for k, v in sorted(vd_hist.items())))
print("  engine streams decoding, vision+text (share of time): " + ", ".join(f"{k}:{100*v/T:.0f}%" for k, v in sorted(seat_hist.items())))
vq = [s["adm"] - s["sub"] for s in streams.values() if s["kind"] == "vision" and "adm" in s and lo <= s["sub"] <= hi]
if vq:
    q = quantiles(vq, n=20)
    print(f"  vision engine-admission wait: median {median(vq):.2f}s p95 {q[18]:.1f}s max {max(vq):.0f}s")
g = [x for t, x in eye_gaps if lo <= t <= hi and x < 900]
if g:
    q = quantiles(g, n=20)
    print(f"  table-triage semaphore->decode (seat+encoder wait+encode+install), {len(g)} reqs: median {median(g):.1f}s p75 {q[14]:.1f}s p95 {q[18]:.1f}s")
dec = [s["done"] - s.get("adm", s["sub"]) for s in streams.values() if s["kind"] == "vision" and s.get("gmax") == 16384 and "done" in s and lo <= s["done"] <= hi]
if dec: print(f"  table-triage decode time: median {median(dec):.0f}s ({len(dec)} reqs)")
dfig = [s["done"] - s.get("adm", s["sub"]) for s in streams.values() if s["kind"] == "vision" and s.get("gmax") == 800 and "done" in s and lo <= s["done"] <= hi]
if dfig: print(f"  figure-read decode time: median {median(dfig):.1f}s ({len(dfig)} reqs)")
if img_tok:
    c = collections.Counter(min(x // 500 * 500, 3000) for x in img_tok)
    print("  image tokens per request (500-buckets): " + ", ".join(f"{k}+:{v}" for k, v in sorted(c.items())))
