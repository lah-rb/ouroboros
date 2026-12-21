#!/usr/bin/env python3
"""T3 (routing on AFTER) and T2's paddle-beside-muse pairing, against one server booted the normal way from the AFTER
worktree (its own llmvp/active_config.txt, written here and removed after; the main checkout's pointer is never
touched). Only the server's own pid is ever signalled. Each phase is recorded in t3.json as it ends.

  P1 pairing   8 muse text streams decoding; loadModel(paddle-ocr-vl) while they decode; then paddle reads real crops
               (named, 6 clients) while muse keeps decoding. A watchdog reads muse's engine steps every 5 s: a stall of
               90 s with streams live is a FREEZE, and the server's pid is stopped.
  P2 routing   one image request NAMING the primary, one naming nothing, one naming paddle: handler and visionModel.
  P3 streams   text stopped; 10 muse image requests (named) and 8 paddle crops (named) at once; health's capacity sampled
               every 0.1 s (it should show only the primary's vision record: cap 8, its requests only); the server
               log's phase lines show paddle's semaphore wait (cap 6).
  P4 busy      12 sessions pin all 12 muse seats; one muse image request -> BUSY after backend_timeout (180 s); one
               session ended; the retry is served. Meanwhile ovis-ocr2 is loaded, serves a named page batched, and is
               UNLOADED while a second page is in flight: that request must fail loudly, the server stay healthy.
"""

import base64
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

WT = Path("/mnt/rockolmo2/ouroboros-wt/integrate-20261221c")
LLMVP = WT / "llmvp"
sys.path.insert(0, str(WT / "dev" / "vision_cost"))
import measure_vision_cost as mvc  # noqa: E402

OUT = Path("/mnt/rockolmo2/vision_step45/rig/t3")
WL = Path.home() / "tmp/vision_seats_3060/workloads"
PRIMARY = "muse-glimmer-30b-cuda"
PY = "/home/lah-rb/Repos/ouroboros/llmvp/.venv/bin/python"
REC: dict = {"started": time.strftime("%F %T"), "primary": PRIMARY, "phases": {}}
srv = mvc.Server("127.0.0.1", 8008)

VQ = ("mutation($r: VisionCompletionRequest!){ visionCompletion(request:$r){ text generatedTokens promptTokens "
      "imageCount visionModel handler decodeMs } }")  # fmt: skip
CAPQ = ("{ health { status capacity { model seatsTotal seatsFree activeStreams engineSteps visionStreamsCap "
        "visionRequests visionSemWaiting visionSeatWaiting visionEncoderWaiting visionInstalling visionDecoding } } }")  # fmt: skip


def save() -> None:
    (OUT / "t3.json").write_text(json.dumps(REC, indent=1, default=str))


def uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def rows(name: str) -> list:
    return [
        json.loads(x)
        for x in (WL / f"{name}.jsonl").read_text().splitlines()
        if x.strip()
    ]


def vision(
    prompt: str, image: Path, max_tokens: int, model=None, timeout: float = 900
) -> dict:
    req = {"prompt": prompt, "images": [{"url": uri(image)}], "maxTokens": max_tokens, "temperature": 0.0,
           "effort": 0}  # fmt: skip
    if model is not None:
        req["model"] = model
    t0 = time.time()
    try:
        r = srv.gql(VQ, {"r": req}, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return {
            "transport_error": repr(exc)[:300],
            "t0": t0,
            "seconds": round(time.time() - t0, 2),
        }
    v = (r.get("data") or {}).get("visionCompletion")
    out = {
        "t0": round(t0, 2),
        "seconds": round(time.time() - t0, 2),
        "model_asked": model,
    }
    if v:
        text = v.pop("text") or ""
        out.update(v, text_head=text[:100], text_chars=len(text))
    else:
        out["errors"] = [
            {"message": str(e.get("message"))[:400], "extensions": e.get("extensions")}
            for e in r.get("errors") or []
        ]
    return out


def gql(q: str, v=None, timeout: float = 600) -> dict:
    try:
        return srv.gql(q, v or {}, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return {"transport_error": repr(exc)[:300]}


def capacity() -> dict:
    r = gql(CAPQ, timeout=15)
    h = (r.get("data") or {}).get("health") or {}
    return {"status": h.get("status"), **(h.get("capacity") or {})}


class Watchdog:
    """Muse's engine steps every 5 s; steps frozen for ``stall_s`` with streams live is a freeze."""

    def __init__(self, pid: int, stall_s: float = 90):
        self.pid, self.stall_s = pid, stall_s
        self.samples: list = []
        self.freeze = None
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        last_steps, since = None, time.time()
        while not self._stop.is_set():
            c = capacity()
            snap = mvc.cuda_snapshot(self.pid)
            row = {"t": round(time.time(), 1), "steps": c.get("engineSteps"), "active": c.get("activeStreams"),
                   "seats_free": c.get("seatsFree"), "own_mib": snap["process_mib"],
                   "card_used": {d: v["used_mib"] for d, v in snap["cards"].items()}}  # fmt: skip
            self.samples.append(row)
            steps = c.get("engineSteps")
            if steps is not None and steps != last_steps:
                last_steps, since = steps, time.time()
            elif (
                c.get("activeStreams") or 0
            ) > 0 and time.time() - since > self.stall_s:
                self.freeze = {"at": time.strftime("%T"), "steps": steps, "row": row}
                print("FREEZE: muse's engine steps stalled", self.freeze, flush=True)
                return
            self._stop.wait(5)

    def start(self) -> "Watchdog":
        self.t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.t.join(timeout=30)


def pool(fn, args_list, n: int) -> list:
    out: list = [None] * len(args_list)
    lock = threading.Lock()
    nxt = {"i": 0}

    def worker() -> None:
        while True:
            with lock:
                i = nxt["i"]
                nxt["i"] += 1
            if i >= len(args_list):
                return
            out[i] = fn(*args_list[i])

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if mvc.port_busy("127.0.0.1", 8008):
        print("port 8008 busy")
        return 2
    pointer = LLMVP / "active_config.txt"
    old = pointer.read_text() if pointer.exists() else None
    log_path = LLMVP / "logs" / "llmvp_server.log"
    (LLMVP / "logs").mkdir(exist_ok=True)
    log_start = log_path.stat().st_size if log_path.exists() else 0
    pid = None
    wd = None
    page = WL / "img" / "doi_10.1016_j.microc.2019.03.077__p4.png"
    crops = rows("crops")
    ovis = rows("ovis_pages")
    try:
        REC["card_before"] = mvc.cuda_snapshot(None)
        pointer.write_text(PRIMARY + "\n")
        t0 = time.time()
        boot = subprocess.run([PY, "-u", "llmvp.py", "--backend"], cwd=str(LLMVP), env=mvc.llmvp_env(LLMVP),
                              capture_output=True, text=True, timeout=1500, check=False)  # fmt: skip
        m = re.search(r"Server started in background \(PID: (\d+)\)", boot.stdout)
        if not m:
            REC["outcome"] = "boot failed"
            REC["boot_tail"] = (boot.stdout[-2000:], boot.stderr[-2000:])
            return 1
        pid = int(m.group(1))
        REC["pid"] = pid
        while not srv.answers():
            if not mvc.pid_alive(pid) or time.time() - t0 > 1200:
                REC["outcome"] = "boot failed: no answer"
                return 1
            time.sleep(2)
        REC["boot_s"] = round(time.time() - t0, 1)
        REC["after_boot"] = mvc.cuda_snapshot(pid)
        REC["capacity_boot"] = capacity()
        print("up", REC["boot_s"], REC["after_boot"]["process_mib"], flush=True)
        save()
        wd = Watchdog(pid).start()

        # ── P1: pairing ──────────────────────────────────────────────────────────────
        p1: dict = {}
        text = mvc.TextLoad(srv, 1536)
        text.grow_to(8)
        t_wait = time.time()
        while (capacity().get("activeStreams") or 0) < 8 and time.time() - t_wait < 120:
            time.sleep(1)
        time.sleep(5)
        p1["capacity_before_load"] = capacity()
        p1["cards_before_load"] = mvc.cuda_snapshot(pid)
        # the two-copy paddle first (paddle-ocr-vl-e2-measure, uncommitted): the governor's verdict on it
        r2 = gql(
            'mutation { loadModel(name: "paddle-ocr-vl-e2-measure") { ok name state footprintGb residentCount detail } }'
        )
        p1["load_paddle_two_copies"] = r2
        print("P1 two-copy load", r2, flush=True)
        if ((r2.get("data") or {}).get("loadModel") or {}).get("ok"):
            p1["unload_two_copies"] = gql(
                'mutation { unloadModel(name: "paddle-ocr-vl-e2-measure") { ok state detail } }'
            )
        t_load = time.time()
        r = gql(
            'mutation { loadModel(name: "paddle-ocr-vl") { ok name state footprintGb residentCount detail } }'
        )
        p1["load_paddle"] = {"result": r, "seconds": round(time.time() - t_load, 1)}
        p1["capacity_after_load"] = capacity()
        p1["cards_after_load"] = mvc.cuda_snapshot(pid)
        print("P1 load", p1["load_paddle"], flush=True)
        save()
        loaded = bool(((r.get("data") or {}).get("loadModel") or {}).get("ok"))
        if loaded:
            sub = [c for c in crops if c["page"] in {x["page"] for x in crops[:60]}]
            t1 = time.time()
            res = pool(lambda c: vision(c["prompt"], WL / c["image"], c["max_tokens"], "paddle-ocr-vl"),
                       [(c,) for c in sub], 6)  # fmt: skip
            p1["paddle_crops"] = {
                "requests": len(sub), "wall_s": round(time.time() - t1, 1),
                "handlers": sorted({x.get("handler") or "ERR" for x in res}),
                "models": sorted({x.get("visionModel") or "ERR" for x in res}),
                "errors": [x for x in res if x.get("errors") or x.get("transport_error")][:5],
                "generated": sum(int(x.get("generatedTokens") or 0) for x in res),
            }  # fmt: skip
            print(
                "P1 crops",
                {k: v for k, v in p1["paddle_crops"].items() if k != "errors"},
                flush=True,
            )
        p1["text_done_during"] = {"completions": len(text.done), "tokens": sum(text.done),
                                  "errors": text.errors[:5]}  # fmt: skip
        p1["capacity_end"] = capacity()
        p1["freeze"] = wd.freeze
        REC["phases"]["P1_pairing"] = p1
        save()
        if wd.freeze:
            REC["outcome"] = "FREEZE in P1"
            return 3

        # ── P2: routing (text still decoding on 8 seats) ─────────────────────────────
        p2 = {
            "named_primary": vision(
                "Transcribe the table on this page.", page, 160, PRIMARY
            ),
            "unnamed": vision("Transcribe the table on this page.", page, 160, None),
            "named_paddle": (
                vision("OCR:", page, 512, "paddle-ocr-vl") if loaded else None
            ),
        }
        p2["capacity"] = capacity()
        REC["phases"]["P2_routing"] = p2
        print(
            "P2",
            json.dumps(
                {k: (v or {}).get("handler") for k, v in p2.items() if k != "capacity"}
            ),
            flush=True,
        )
        save()
        text.stop(600)
        p1["text_after_stop"] = {
            "completions": len(text.done),
            "tokens": sum(text.done),
        }

        # ── P3: two models' image streams at once ────────────────────────────────────
        p3: dict = {"capacity_before": capacity()}
        samples: list = []
        stop_s = threading.Event()

        def sampler() -> None:
            while not stop_s.is_set():
                samples.append({"t": round(time.time(), 2), **capacity()})
                time.sleep(0.1)

        st = threading.Thread(target=sampler, daemon=True)
        st.start()
        jobs = [("Transcribe the table on this page.", page, 256, PRIMARY)] * 10
        pcrops = crops[:8]
        jobs += (
            [
                (c["prompt"], WL / c["image"], c["max_tokens"], "paddle-ocr-vl")
                for c in pcrops
            ]
            if loaded
            else []
        )
        res = pool(vision, jobs, len(jobs))
        stop_s.set()
        st.join(timeout=10)
        muse_live = [s.get("visionSemWaiting", 0) for s in samples]
        p3["results"] = [{k: x.get(k) for k in ("model_asked", "visionModel", "handler", "seconds", "t0",
                                                 "generatedTokens", "errors")} for x in res]  # fmt: skip
        p3["capacity_after"] = capacity()
        p3["primary_record"] = {
            "cap": max((s.get("visionStreamsCap") or 0) for s in samples) if samples else None,
            "max_running": max(((s.get("visionInstalling") or 0) + (s.get("visionDecoding") or 0)
                                + (s.get("visionEncoderWaiting") or 0) + (s.get("visionSeatWaiting") or 0))
                               for s in samples) if samples else None,
            "max_sem_waiting": max(muse_live) if muse_live else None,
            "requests_delta": (p3["capacity_after"].get("visionRequests") or 0)
            - (p3["capacity_before"].get("visionRequests") or 0),
            "samples": len(samples),
        }  # fmt: skip
        p3["samples"] = samples[::5]
        REC["phases"]["P3_streams"] = p3
        print("P3", p3["primary_record"], flush=True)
        save()

        # ── P4: BUSY with every seat pinned; ovis loaded, served, unloaded mid-request ─────
        p4: dict = {}
        if loaded:
            # ovis beside muse AND paddle: the governor's verdict, then paddle unloaded so ovis sits beside muse
            r3 = gql(
                'mutation { loadModel(name: "ovis-ocr2") { ok name state footprintGb residentCount detail } }'
            )
            p4["load_ovis_beside_paddle"] = r3
            print("P4 ovis beside paddle", r3, flush=True)
            if ((r3.get("data") or {}).get("loadModel") or {}).get("ok"):
                p4["unload_ovis_first"] = gql(
                    'mutation { unloadModel(name: "ovis-ocr2") { ok state detail } }'
                )
            p4["unload_paddle"] = gql(
                'mutation { unloadModel(name: "paddle-ocr-vl") { ok state residentCount detail } }'
            )
            p4["cards_after_paddle_unload"] = mvc.cuda_snapshot(pid)
            print("P4 paddle unload", p4["unload_paddle"], flush=True)
        sessions = []
        for _ in range(12):
            r = gql(
                "mutation { startSession(config: {ttlSeconds: 900}) { sessionId } }",
                timeout=60,
            )
            sid = ((r.get("data") or {}).get("startSession") or {}).get("sessionId")
            sessions.append(sid)
        p4["sessions"] = sum(1 for s in sessions if s)
        p4["capacity_pinned"] = capacity()
        print(
            "P4 sessions",
            p4["sessions"],
            p4["capacity_pinned"].get("seatsFree"),
            flush=True,
        )
        busy_box: dict = {}

        def busy_req() -> None:
            busy_box["first"] = vision(
                "Transcribe the table on this page.", page, 160, PRIMARY, timeout=900
            )

        bt = threading.Thread(target=busy_req, daemon=True)
        bt.start()
        # ovis meanwhile (its own engine, its own seat)
        t_ov = time.time()
        r = gql(
            'mutation { loadModel(name: "ovis-ocr2") { ok name state footprintGb residentCount detail } }'
        )
        p4["load_ovis"] = {"result": r, "seconds": round(time.time() - t_ov, 1)}
        print("P4 ovis load", r, flush=True)
        ov_ok = bool(((r.get("data") or {}).get("loadModel") or {}).get("ok"))
        if ov_ok:
            o1 = ovis[0]
            p4["ovis_named"] = vision(o1["prompt"], WL / o1["image"], 2048, "ovis-ocr2")
            print("P4 ovis named", {k: p4["ovis_named"].get(k) for k in ("handler", "visionModel", "seconds")},
                  flush=True)  # fmt: skip
            o2 = ovis[1]
            box: dict = {}

            def inflight() -> None:
                box["r"] = vision(o2["prompt"], WL / o2["image"], 16000, "ovis-ocr2")

            it = threading.Thread(target=inflight, daemon=True)
            it.start()
            time.sleep(2.5)
            t_un = time.time()
            ur = gql(
                'mutation { unloadModel(name: "ovis-ocr2") { ok name state residentCount detail } }'
            )
            p4["unload_ovis"] = {"result": ur, "seconds": round(time.time() - t_un, 1),
                                 "request_live_at_unload": it.is_alive()}  # fmt: skip
            it.join(timeout=600)
            p4["ovis_inflight"] = box.get("r")
            p4["health_after_unload"] = capacity()
            p4["ovis_after_unload"] = vision(
                o1["prompt"], WL / o1["image"], 64, "ovis-ocr2"
            )
            print("P4 unload", p4["unload_ovis"], {k: (box.get("r") or {}).get(k) for k in
                  ("handler", "errors", "transport_error", "seconds", "generatedTokens")}, flush=True)  # fmt: skip
        save()
        bt.join(timeout=900)
        p4["busy_first"] = busy_box.get("first")
        print("P4 busy first", {k: (busy_box.get("first") or {}).get(k) for k in ("errors", "seconds", "handler")},
              flush=True)  # fmt: skip
        if sessions[0]:
            gql(
                "mutation($s: String!){ endSession(sessionId: $s) }", {"s": sessions[0]}
            )
        p4["retry"] = vision(
            "Transcribe the table on this page.", page, 160, PRIMARY, timeout=900
        )
        print("P4 retry", {k: p4["retry"].get(k) for k in ("handler", "visionModel", "seconds", "errors")},
              flush=True)  # fmt: skip
        for s in sessions[1:]:
            if s:
                gql("mutation($s: String!){ endSession(sessionId: $s) }", {"s": s})
        p4["capacity_end"] = capacity()
        p4["text_after_all"] = gql(
            'query { completion(request: {prompt: "Name one mineral that contains iron.", maxTokens: 40, '
            "temperature: 0}) { tokensGenerated finished } }"
        )
        REC["phases"]["P4_busy_unload"] = p4
        REC["watchdog_freeze"] = wd.freeze
        REC["outcome"] = "ok"
        return 0
    finally:
        if wd is not None:
            wd.stop()
            REC["watchdog"] = wd.samples[::3]
            REC["watchdog_freeze"] = wd.freeze
        if pid is not None:
            REC["cards_end"] = mvc.cuda_snapshot(pid)
            REC["stop"] = mvc.stop_pid(pid)
        if old is None:
            pointer.unlink(missing_ok=True)
        else:
            pointer.write_text(old)
        if log_path.exists():
            with open(log_path, "rb") as fh:
                fh.seek(log_start)
                (OUT / "t3.server.log").write_text(fh.read().decode("utf-8", "replace"))
        REC["ended"] = time.strftime("%F %T")
        save()
        print("ended", REC.get("outcome"), REC.get("stop"), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
