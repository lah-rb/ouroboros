#!/usr/bin/env python3
"""The routing and BUSY checks of vision step 5 through a real server (vision-v3-remote, 2026-12-21).

Boots ``--config`` the normal way from THIS tree (its llmvp/active_config.txt, `llmvp.py --backend`; the
pointer put back after, only the server's own pid signalled), then, as a client over GraphQL:

  unnamed      a vision request naming no model
  named        the same request NAMING the config (the OCR clients always name theirs): it must be served by
               the batched engine (handler "batched-engine"), and, alone on an idle engine as the unnamed one
               was, give the same text
  not_loaded   a request naming a model this server does not hold: refused (MODEL_NOT_LOADED)
  busy         every seat taken by a session (startSession pins a seat each, no generation), then a named
               vision request: after the backend's wait (app.backend_timeout) it must fail with BUSY; then one
               session ends and the same request is retried: it must be served batched
  gate_queue   as many concurrent vision requests as the seats plus one, nothing else on the server: the
               request past vision_batched_max_streams waits at the model's stream gate (no timeout there), so
               every one is served and none is BUSY

    cd llmvp && PYTHONPATH=$PWD python routing_busy.py --config paddle-ocr-vl-3060 --image P --question "OCR:" \
        --out routing.json
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import hashlib
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

LLMVP = Path.cwd()
_spec = importlib.util.spec_from_file_location(
    "mvc", LLMVP.parent / "dev" / "vision_cost" / "measure_vision_cost.py"
)
mvc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvc)

VISION_Q = (
    "mutation($r: VisionCompletionRequest!){ visionCompletion(request:$r){ text generatedTokens promptTokens "
    "imageCount visionModel handler decodeMs } }"
)
HEALTH_Q = "{ health { status poolSize availableInstances inFlight engineActiveStreams checkedOut } }"


def sha(t):
    return None if t is None else hashlib.sha256(t.encode()).hexdigest()[:12]


def vreq(srv, uri, question, max_tokens, model=None, timeout=900) -> dict:
    req = {
        "prompt": question,
        "images": [{"url": uri}],
        "maxTokens": max_tokens,
        "temperature": 0.0,
        "effort": 0,
    }
    if model:
        req["model"] = model
    t0 = time.time()
    try:
        r = srv.gql(VISION_Q, {"r": req}, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 -- recorded
        return {"exception": repr(exc)[:300], "seconds": round(time.time() - t0, 2)}
    v = (r.get("data") or {}).get("visionCompletion")
    out = {"seconds": round(time.time() - t0, 2), "t0": round(t0, 2)}
    if v:
        text = v.pop("text", None)
        out.update(v)
        out["text_sha"], out["text_chars"], out["text_head"] = (
            sha(text),
            len(text or ""),
            (text or "")[:120],
        )
        out["_text"] = text
    else:
        out["errors"] = [
            {
                "message": str(e.get("message", ""))[:300],
                "extensions": e.get("extensions"),
            }
            for e in r.get("errors") or []
        ]
    return out


def health(srv) -> dict:
    try:
        r = srv.gql(HEALTH_Q, timeout=15)
        return (r.get("data") or {}).get("health") or {"errors": r.get("errors")}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:200]}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--not-loaded", default="ovis-ocr2-3060")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--boot-timeout", type=float, default=900)
    ap.add_argument(
        "--session-ttl",
        type=int,
        default=900,
        help="the holding sessions' TTL: longer than the config's backend_timeout, or they expire as the wait ends "
        "(paddle-ocr-vl's backend_timeout is 300 s, the session default TTL too: the first run, 2026-12-21, was served "
        "at 301.5 s when all six expired together)",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rec: dict = {
        "config": a.config,
        "image": a.image,
        "question": a.question,
        "max_tokens": a.max_tokens,
        "started": _dt.datetime.now().isoformat(timespec="seconds"),
    }

    def write():
        out.write_text(json.dumps(rec, indent=1, default=str))

    if mvc.port_busy("127.0.0.1", a.port):
        rec["outcome"] = f"refused: something listens on port {a.port}"
        write()
        return 2
    uri = (
        "data:image/png;base64," + base64.b64encode(Path(a.image).read_bytes()).decode()
    )
    pointer = LLMVP / "active_config.txt"
    old_pointer = pointer.read_text() if pointer.exists() else None
    log_path = LLMVP / "logs" / "llmvp_server.log"
    (LLMVP / "logs").mkdir(exist_ok=True)
    log_start = log_path.stat().st_size if log_path.exists() else 0
    srv = mvc.Server("127.0.0.1", a.port)
    pid = None
    proc = None
    sessions: list = []
    try:
        pointer.write_text(a.config + "\n")
        t_boot = time.time()
        # api/main.py itself, as `llmvp.py --backend` starts it, but without the launcher's shared
        # /tmp/llmvp.pid: this script keeps the one pid it starts and signals only that
        own_log = open(out.with_suffix(".stdout.log"), "w")
        proc = subprocess.Popen(
            [sys.executable, "-u", "api/main.py"],
            cwd=str(LLMVP),
            env=mvc.llmvp_env(LLMVP),
            stdout=own_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        pid = proc.pid
        rec["server_pid"] = pid
        while not srv.answers():
            if not mvc.pid_alive(pid) or time.time() - t_boot > a.boot_timeout:
                rec["outcome"] = "boot failed: the server exited or did not answer"
                return 1
            time.sleep(2)
        rec["boot_s"] = round(time.time() - t_boot, 1)
        rec["health_idle"] = h0 = health(srv)
        print("up", rec["boot_s"], h0, flush=True)
        seats = int(h0.get("poolSize") or 0)

        # ── routing ──
        un = vreq(srv, uri, a.question, a.max_tokens)
        nm = vreq(srv, uri, a.question, a.max_tokens, model=a.config)
        rec["unnamed"] = {k: v for k, v in un.items() if k != "_text"}
        rec["named"] = {k: v for k, v in nm.items() if k != "_text"}
        rec["named_served_batched"] = (
            nm.get("handler") == "batched-engine" and nm.get("visionModel") == a.config
        )
        rec["named_equals_unnamed"] = nm.get("_text") is not None and nm.get(
            "_text"
        ) == un.get("_text")
        rec["not_loaded"] = vreq(srv, uri, a.question, 16, model=a.not_loaded)
        print(
            "routing",
            rec["named_served_batched"],
            rec["named_equals_unnamed"],
            rec["not_loaded"].get("errors"),
            flush=True,
        )
        write()

        # ── BUSY: every seat held by a session ──
        for _ in range(seats):
            r = srv.gql(
                "mutation($t: Int!){ startSession(config: {ttlSeconds: $t}) { sessionId ttlSeconds } }",
                {"t": a.session_ttl},
                timeout=60,
            )
            s = ((r.get("data") or {}).get("startSession") or {}).get("sessionId")
            if not s:
                rec["busy_setup_error"] = r.get("errors")
                break
            sessions.append(s)
        rec["sessions_started"] = len(sessions)
        rec["session_ttl"] = a.session_ttl
        rec["health_all_seats_held"] = health(srv)
        print("held", rec["health_all_seats_held"], flush=True)
        busy = vreq(srv, uri, a.question, a.max_tokens, model=a.config)
        rec["busy_request"] = {k: v for k, v in busy.items() if k != "_text"}
        codes = [
            ((e.get("extensions") or {}).get("code")) for e in busy.get("errors") or []
        ]
        rec["busy_code"] = codes
        print("busy", rec["busy_request"], flush=True)
        write()
        ended = srv.gql(
            "mutation($s: String!){ endSession(sessionId: $s) }",
            {"s": sessions.pop()},
            timeout=60,
        )
        rec["one_session_ended"] = (ended.get("data") or {}).get("endSession")
        rec["health_one_seat_free"] = health(srv)
        retry = vreq(srv, uri, a.question, a.max_tokens, model=a.config)
        rec["retry"] = {k: v for k, v in retry.items() if k != "_text"}
        rec["retry_served_batched"] = retry.get("handler") == "batched-engine"
        rec["retry_equals_named"] = retry.get("_text") is not None and retry.get(
            "_text"
        ) == nm.get("_text")
        print("retry", rec["retry"], flush=True)
        for s in list(sessions):
            srv.gql(
                "mutation($s: String!){ endSession(sessionId: $s) }",
                {"s": s},
                timeout=60,
            )
            sessions.remove(s)
        rec["health_after_busy"] = health(srv)
        write()

        # ── the stream gate: seats + 1 vision requests at once ──
        n = seats + 1
        res: list = [None] * n

        def worker(i):
            res[i] = vreq(srv, uri, a.question, a.max_tokens, model=a.config)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rec["gate_queue"] = {
            "requests": n,
            "wall_s": round(time.time() - t0, 2),
            "served_batched": sum(
                1 for r in res if r and r.get("handler") == "batched-engine"
            ),
            "errors": [r.get("errors") for r in res if r and r.get("errors")],
            "seconds": sorted(r.get("seconds") for r in res if r),
            "identical_to_named": sum(
                1 for r in res if r and r.get("_text") == nm.get("_text")
            ),
        }
        print("gate_queue", rec["gate_queue"], flush=True)
        rec["health_end"] = health(srv)
        rec["outcome"] = "ok"
        return 0
    finally:
        for s in sessions:
            try:
                srv.gql(
                    "mutation($s: String!){ endSession(sessionId: $s) }",
                    {"s": s},
                    timeout=30,
                )
            except Exception:  # noqa: BLE001
                pass
        if pid is not None:
            # our own child: SIGTERM, reap it (a child not waited for stays a zombie that os.kill(pid, 0) still
            # finds: the first run's "STILL RUNNING" after a clean shutdown), SIGKILL only if it will not end
            proc.terminate()
            try:
                proc.wait(timeout=120)
                rec["stop"] = f"stopped (SIGTERM), exit {proc.returncode}"
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)
                rec["stop"] = f"killed (SIGKILL), exit {proc.returncode}"
        if old_pointer is None:
            pointer.unlink(missing_ok=True)
        else:
            pointer.write_text(old_pointer)
        if log_path.exists():
            with open(log_path, "rb") as fh:
                fh.seek(log_start)
                seg = fh.read().decode("utf-8", "replace")
            out.with_suffix(".server.log").write_text(seg)
        rec["ended"] = _dt.datetime.now().isoformat(timespec="seconds")
        write()


if __name__ == "__main__":
    raise SystemExit(main())
