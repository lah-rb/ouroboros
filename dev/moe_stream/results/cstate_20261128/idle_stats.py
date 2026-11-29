#!/usr/bin/env python3
"""Sum the kernel's per-CPU idle-state counters: entries and time in each state. Read before and after a run."""
import glob, json, sys, time
def snap():
    out = {}
    for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpuidle/state*"):
        name = open(d + "/name").read().strip()
        u, t = int(open(d + "/usage").read()), int(open(d + "/time").read())
        a = out.setdefault(name, [0, 0]); a[0] += u; a[1] += t
    return {"t": time.time(), "states": out}
if sys.argv[1] == "snap":
    json.dump(snap(), open(sys.argv[2], "w"))
else:
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    dt = b["t"] - a["t"]
    print(f"over {dt:.0f} s, all 32 CPUs:")
    for name in sorted(b["states"]):
        du, dtm = b["states"][name][0] - a["states"][name][0], b["states"][name][1] - a["states"][name][1]
        print(f"  {name:8} entries {du:>10}  ({du/dt:>9.0f} /s)  time in state {dtm/1e6:8.1f} cpu-s ({100*dtm/1e6/dt/32:5.1f} % of all CPU time)")
