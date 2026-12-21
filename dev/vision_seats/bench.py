#!/usr/bin/env python3
"""Vision throughput against seat count, on real document pages (step 4 of the vision plan, 2026-12-21).

WHY. The operator, 2026-12-21, on moving every vision config to the batched path: "If the seats fit and make sense
from a speed perspective you can keep the expansion as proposed." A seat count rises only when it fits the governor
AND measurably pays in throughput. This measures the second half: N concurrent image requests on real pages, wall
time and pages per minute, at a config's candidate seat counts, against one seat and against the private path the
config serves today.

WORKLOADS (production-shaped, from the corpus; `prepare` builds them on a machine that holds the corpus):
  crops        PaddleOCR's region reads: the 287 PP-DocLayoutV3 crops of 24 corpus pages that
               dev/llama_bindings/paddle_ab.py recorded from the production pipeline (284 "OCR:", 2 "Table
               Recognition:", 1 "Formula Recognition:"), 4,096 answer tokens each (extract_batch's budget). A
               page is done when its crops are: pages/min counts the 24 pages.
  paddle_pages the 16 born-digital pages of the same set read whole with extract_batch's _PAGE_PROMPT (the "auto"
               route's page mode), 3,584 answer tokens.
  ovis_pages   the 24 pages (160 dpi, as the OCR-loop stage renders them) with OvisOCR2's official prompt, 16,000
               answer tokens (agent/actions/ocr_loop_actions.py read_page).
  triage       page ONE of the same 24 papers at 160 dpi (OUROBOROS_PREOCR_DPI) with the page-one triage prompt
               (prompts/scraper/triage_vl) over the corpus charter, 300 answer tokens (OUROBOROS_TRIAGE_VL_MAX_TOKENS).
Every request is greedy (temperature 0) at effort 0, as its client sends it, and names NO model, so it reaches the
batched path when the config serves it (core/inference.py: a named model skips it until the routing fix).

ONE RUN = one config booted the normal way (llmvp/active_config.txt + `llmvp.py --backend`, the pointer restored
after; only the server's own pid is signalled), a warm-up of N concurrent requests (the first request on a path
builds its encoder copies and contexts; production runs warm), then the workload with N client workers that each
send the next request the moment one answers. Per request: the handler that served it (a batched request that fell
back to the private path is counted), tokens, seconds. Per run: wall, requests/min, pages/min, generated tokens/s,
the server's peak own GPU memory and the card's peak use.

    # on a machine with the corpus (the rig):
    python dev/vision_seats/bench.py prepare --ab ~/tmp/llama_bindings/paddle_ab --charter <file> --out DIR
    # on the test machine, from llmvp/:
    PYTHONPATH=$PWD .venv/bin/python ../dev/vision_seats/bench.py run --config <cfg> --workload DIR/crops.jsonl \\
        --concurrency 4 --label b4 --out-dir RESULTS
    python dev/vision_seats/bench.py report RESULTS
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import hashlib
import json
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "dev" / "vision_cost"))

import measure_vision_cost as mvc  # noqa: E402  (its server, memory and stop helpers)

OVIS_PROMPT = REPO / "dev" / "ocr_backup_bench" / "ovis_prompt.txt"


# ── prepare ────────────────────────────────────────────────────────────────────────────────────────────────────────


def prepare(a: argparse.Namespace) -> int:
    """Copy the recorded crops and pages into ``--out`` and write one JSONL per workload (paths relative to it)."""
    import shutil

    import pymupdf  # a root dependency

    sys.path.insert(0, str(REPO))
    from agent.loader import load_prompt_text
    from tools.pdf_extract import extract_batch as eb

    ab = Path(a.ab).expanduser()
    out = Path(a.out).expanduser()
    (out / "img").mkdir(parents=True, exist_ok=True)
    man = json.loads((ab / "manifest.json").read_text())
    charter = Path(a.charter).expanduser().read_text()

    def keep(src: str) -> str:
        dst = out / "img" / Path(src).name
        if not dst.exists():
            shutil.copyfile(src, dst)
        return f"img/{dst.name}"

    rows: dict = {"crops": [], "paddle_pages": [], "ovis_pages": [], "triage": []}
    for r in man["requests"]:
        kind = "crops" if r["mode"] == "region" else "paddle_pages"
        rows[kind].append(
            {"id": r["id"], "page": r["page"], "prompt": r["query"], "max_tokens": int(r["max_tokens"]),
             "image": keep(r["png"])}  # fmt: skip
        )
    ovis_prompt = OVIS_PROMPT.read_text().strip()
    triage_prompt = load_prompt_text("scraper/triage_vl").format(charter=charter)
    for p in man["pages"]:
        rows["ovis_pages"].append(
            {"id": p["id"], "page": p["id"], "prompt": ovis_prompt, "max_tokens": 16000, "image": keep(p["png"])}
        )  # fmt: skip
        first = out / "img" / f"{Path(p['pdf']).stem}__p1.png"
        if not first.exists():
            doc = pymupdf.open(p["pdf"])
            doc[0].get_pixmap(dpi=a.triage_dpi).save(str(first))
            doc.close()
        rows["triage"].append(
            {"id": f"{Path(p['pdf']).stem}__p1", "page": f"{Path(p['pdf']).stem}__p1", "prompt": triage_prompt,
             "max_tokens": a.triage_max_tokens, "image": f"img/{first.name}"}  # fmt: skip
        )
    for name, rr in rows.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rr))
        print(f"{name}: {len(rr)} requests over {len({r['page'] for r in rr})} pages")
    (out / "SOURCE.json").write_text(
        json.dumps(
            {"ab_manifest": str(ab / "manifest.json"), "seed": man.get("seed"), "triage_dpi": a.triage_dpi,
             "page_prompt_is_extract_batch": rows["paddle_pages"][0]["prompt"] == eb._PAGE_PROMPT,
             "made": _dt.datetime.now().isoformat(timespec="seconds")}, indent=1)  # fmt: skip
    )
    return 0


# ── run ────────────────────────────────────────────────────────────────────────────────────────────────────────────


def load_workload(path: Path, limit: int) -> list:
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    if limit:
        pages = []
        for r in rows:
            if r["page"] not in pages:
                pages.append(r["page"])
        keep = set(pages[:limit])
        rows = [r for r in rows if r["page"] in keep]
    for r in rows:
        png = (path.parent / r["image"]).read_bytes()
        r["uri"] = "data:image/png;base64," + base64.b64encode(png).decode()
    return rows


class CardSampler:
    """The server's own GPU memory and the card's use, every ``period`` seconds."""

    def __init__(self, pid: int, period: float = 1.0):
        self.pid, self.period = pid, period
        self.peak_own: dict = {}
        self.peak_card: dict = {}
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = mvc.cuda_snapshot(self.pid)
            for d, mib in s["process_mib"].items():
                self.peak_own[d] = max(self.peak_own.get(d, 0), mib)
            for d, c in s["cards"].items():
                self.peak_card[d] = max(self.peak_card.get(d, 0), c["used_mib"])
            self._stop.wait(self.period)

    def start(self) -> "CardSampler":
        self._t.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=30)
        return {"peak_own_mib": self.peak_own, "peak_card_used_mib": self.peak_card}


VISION_Q = (
    "mutation($r: VisionCompletionRequest!){ visionCompletion(request:$r){ text generatedTokens promptTokens "
    "imageCount visionModel handler decodeMs effortPoint } }"
)


def send(srv: mvc.Server, row: dict, effort: int, timeout: float) -> dict:
    req = {"prompt": row["prompt"], "images": [{"url": row["uri"]}], "maxTokens": row["max_tokens"],
           "temperature": 0.0, "effort": effort}  # fmt: skip
    t0 = time.time()
    try:
        r = srv.gql(VISION_Q, {"r": req}, timeout=timeout)
        v = (r.get("data") or {}).get("visionCompletion")
        out = (
            dict(v)
            if v
            else {
                "errors": [
                    str(e.get("message", ""))[:300] for e in r.get("errors") or []
                ]
            }
        )
    except Exception as exc:  # noqa: BLE001 -- recorded
        out = {"errors": [repr(exc)[:300]]}
    out["t0"], out["t1"] = round(t0, 3), round(time.time(), 3)
    out["seconds"] = round(out["t1"] - t0, 3)
    text = out.pop("text", None)
    if text is not None:
        out["text_sha"] = hashlib.sha256(text.encode()).hexdigest()[:16]
        out["text_head"] = text[:120]
        out["text_chars"] = len(text)
    out["id"] = row["id"]
    return out


def run_pass(
    srv: mvc.Server, rows: list, n: int, effort: int, timeout: float
) -> tuple[list, float]:
    """``n`` workers over ``rows``; each sends the next request the moment one answers. Returns (results, wall)."""
    lock = threading.Lock()
    nxt = {"i": 0}
    results: list = []

    def worker() -> None:
        while True:
            with lock:
                i = nxt["i"]
                nxt["i"] += 1
            if i >= len(rows):
                return
            res = send(srv, rows[i], effort, timeout)
            with lock:
                results.append(res)

    t0 = time.time()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, time.time() - t0


def summarize(rows: list, results: list, wall: float) -> dict:
    ok = [r for r in results if not r.get("errors")]
    handlers: dict = {}
    for r in ok:
        handlers[r.get("handler") or "?"] = handlers.get(r.get("handler") or "?", 0) + 1
    pages = {r["page"] for r in rows}
    gen = sum(int(r.get("generatedTokens") or 0) for r in ok)
    secs = [r["seconds"] for r in ok]
    return {
        "requests": len(rows),
        "answered": len(ok),
        "errors": len(results) - len(ok),
        "error_samples": [r["errors"] for r in results if r.get("errors")][:5],
        "handlers": handlers,
        "pages": len(pages),
        "wall_s": round(wall, 2),
        "requests_per_min": round(len(ok) / wall * 60, 2),
        # every request ends (a refused one too: the model's own loop, cut by the degeneration guard, is what
        # production gets for that page), so the pages are done at the wall
        "pages_per_min": round(len(pages) / wall * 60, 3),
        "generated_tokens": gen,
        "generated_tok_per_s": round(gen / wall, 1),
        "request_s_median": round(statistics.median(secs), 2) if secs else None,
        "request_s_max": round(max(secs), 2) if secs else None,
    }


def run(a: argparse.Namespace) -> int:
    llmvp = Path(a.llmvp_dir).resolve()
    python = a.python or sys.executable
    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workloads = [Path(w).expanduser().resolve() for w in a.workload]
    loaded = {w.stem: load_workload(w, a.limit_pages) for w in workloads}
    rec: dict = {
        "schema": "vision_seats/1",
        "label": a.label,
        "config": a.config,
        "concurrency": a.concurrency,
        "effort": a.effort,
        "host": socket.gethostname().split(".")[0],
        "started": _dt.datetime.now().isoformat(timespec="seconds"),
        "repo_head": mvc._run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).strip(),
        "workloads": {
            k: {"file": str(w), "requests": len(loaded[w.stem])}
            for k, w in zip(loaded, workloads)
        },
        "runs": {},
    }
    path = out_dir / f"{a.label}.json"

    def write() -> None:
        path.write_text(json.dumps(rec, indent=1))

    if mvc.port_busy("127.0.0.1", a.port):
        rec["outcome"] = f"refused: something listens on port {a.port}"
        write()
        print(rec["outcome"])
        return 2
    busy = mvc.gpu_busy_reason(a.max_idle_mib, a.max_app_mib)
    if busy:
        rec["outcome"] = f"refused: {busy}"
        write()
        print(rec["outcome"])
        return 2

    pointer = llmvp / "active_config.txt"
    old_pointer = pointer.read_text() if pointer.exists() else None
    log_path = llmvp / "logs" / "llmvp_server.log"
    (llmvp / "logs").mkdir(exist_ok=True)
    log_start = log_path.stat().st_size if log_path.exists() else 0
    srv = mvc.Server("127.0.0.1", a.port)
    pid: Optional[int] = None
    try:
        rec["card_before"] = mvc.cuda_snapshot(None)
        pointer.write_text(a.config + "\n")
        t_boot = time.time()
        boot = subprocess.run([python, "-u", "llmvp.py", "--backend"], cwd=str(llmvp), env=mvc.llmvp_env(llmvp),
                              capture_output=True, text=True, timeout=a.boot_timeout + 60, check=False)  # fmt: skip
        m = re.search(r"Server started in background \(PID: (\d+)\)", boot.stdout)
        if not m:
            rec["outcome"] = "boot failed: no server pid"
            rec["boot_tail"] = (boot.stdout[-2000:], boot.stderr[-2000:])
            print(rec["outcome"], boot.stdout[-800:], boot.stderr[-800:])
            return 1
        pid = int(m.group(1))
        while not srv.answers():
            if not mvc.pid_alive(pid) or time.time() - t_boot > a.boot_timeout:
                rec["outcome"] = "boot failed: the server exited or did not answer"
                with open(log_path, "rb") as fh:
                    fh.seek(log_start)
                    rec["log_tail"] = fh.read().decode("utf-8", "replace")[-4000:]
                print(rec["outcome"], rec["log_tail"][-1500:])
                return 1
            time.sleep(2)
        rec["boot_s"] = round(time.time() - t_boot, 1)
        rec["health"] = srv.health()
        rec["own_idle"] = mvc.cuda_snapshot(pid)
        print(
            f"[{a.label}] {a.config} up in {rec['boot_s']} s; health {rec['health']}; own {rec['own_idle']['process_mib']}"
        )
        for name, rows in loaded.items():
            warm = rows[: a.concurrency]
            wres, wwall = run_pass(srv, warm, a.concurrency, a.effort, a.timeout)
            sampler = CardSampler(pid).start()
            res, wall = run_pass(srv, rows, a.concurrency, a.effort, a.timeout)
            mem = sampler.stop()
            s = summarize(rows, res, wall)
            s.update(mem)
            s["warmup"] = {"requests": len(warm), "wall_s": round(wwall, 2),
                           "handlers": sorted({r.get("handler") or "?" for r in wres}),
                           "errors": [r["errors"] for r in wres if r.get("errors")][:3]}  # fmt: skip
            rec["runs"][name] = {
                "summary": s,
                "requests": sorted(res, key=lambda r: r["t0"]),
            }
            write()
            print(f"[{a.label}] {name}: {json.dumps(s)}")
        rec["health_end"] = srv.health()
        rec["outcome"] = "ok"
        return 0
    finally:
        if pid is not None:
            rec["stop"] = mvc.stop_pid(pid)
        if old_pointer is None:
            pointer.unlink(missing_ok=True)
        else:
            pointer.write_text(old_pointer)
        if log_path.exists():
            with open(log_path, "rb") as fh:
                fh.seek(log_start)
                seg = fh.read().decode("utf-8", "replace")
            (out_dir / f"{a.label}.server.log").write_text(seg)
        rec["ended"] = _dt.datetime.now().isoformat(timespec="seconds")
        write()


# ── report ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def report(a: argparse.Namespace) -> int:
    rows = []
    for f in sorted(Path(a.results).glob("*.json")):
        rec = json.loads(f.read_text())
        if rec.get("schema") != "vision_seats/1":
            continue
        for name, r in (rec.get("runs") or {}).items():
            s = r["summary"]
            rows.append((name, rec["label"], rec["config"], rec["concurrency"], s))
    print("| workload | label | config | clients | served by | wall s | pages/min | generated tokens | gen tok/s | "
          "median / longest request s | peak own MiB (per card) | errors |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, label, cfg, n, s in sorted(rows, key=lambda x: (x[0], x[1])):
        # pages/min from the wall (records written before 2026-12-21 21:00 left it empty when a request was refused)
        ppm = round(s["pages"] / s["wall_s"] * 60, 2)
        served = ", ".join(f"{k} {v}" for k, v in s["handlers"].items())
        errs = (
            f"{s['errors']} {s['error_samples'][0][0][:40]!r}" if s["errors"] else "0"
        )
        print(f"| {name} | {label} | {cfg} | {n} | {served} | {s['wall_s']} | {ppm} | {s['generated_tokens']} | "
              f"{s['generated_tok_per_s']} | {s['request_s_median']} / {s['request_s_max']} | "
              f"{' / '.join(str(v) for _, v in sorted(s['peak_own_mib'].items()))} | {errs} |")  # fmt: skip
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument(
        "--ab",
        required=True,
        help="paddle_ab.py's record directory (manifest.json + img/)",
    )
    p.add_argument(
        "--charter",
        required=True,
        help="a file holding the corpus charter (the mission's objective)",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--triage-dpi", type=int, default=160)
    p.add_argument("--triage-max-tokens", type=int, default=300)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument(
        "--workload",
        action="append",
        required=True,
        help="a workload JSONL (repeatable)",
    )
    r.add_argument("--concurrency", type=int, required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument(
        "--limit-pages",
        type=int,
        default=0,
        help="only the first N pages of each workload",
    )
    r.add_argument("--effort", type=int, default=0)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--port", type=int, default=8008)
    r.add_argument("--boot-timeout", type=float, default=900)
    r.add_argument("--llmvp-dir", default=str(REPO / "llmvp"))
    r.add_argument("--python", default=None)
    r.add_argument("--max-idle-mib", type=int, default=1024)
    r.add_argument("--max-app-mib", type=int, default=512)
    q = sub.add_parser("report")
    q.add_argument("results")
    a = ap.parse_args()
    return {"prepare": prepare, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
