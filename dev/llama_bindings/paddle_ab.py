#!/usr/bin/env python3
"""Paddle's vision path A/B on real crops: the fork's chat-handler path against LLMVP's private (renderer) path,
and the private path on ouro_llama. The operator approved it 2026-12-01; paddle-ocr-vl.yaml kept
`vision_path: handler` "until the A/B on real crops", and ouro has no handler path. 2026-12-01.

Requests are what production sends (tools/pdf_extract/extract_batch.py), recorded once and replayed on every arm:

  region   PP-DocLayoutV3 crops with paddlex's per-block query ("OCR:", "Table Recognition:", ...): the PNG bytes
           _GraphQLVisionRecognizer would send. From born-digital pages (truth: the text layer) and scans (none).
  page     the whole page with _PAGE_PROMPT (the "auto" route sends born-digital Latin pages this way)

Steps (record and replay need the tool venv, which has paddlex; read needs LLMVP's):

  record   tools/pdf_extract/.venv/bin/python dev/llama_bindings/paddle_ab.py record --out DIR
  read     llmvp/.venv/bin/python dev/llama_bindings/paddle_ab.py read --out DIR --arm fork_handler
           (arms: fork_handler, fork_private, ouro_private; one process each, LLMVP's backend in process, greedy)
  replay   tools/pdf_extract/.venv/bin/python dev/llama_bindings/paddle_ab.py replay --out DIR
           (the region pipeline again with each arm's crop texts in the recognizer's seat: the page markdown
           production would write, scored with extract_batch._verify_page against the truth; plus per-request
           identity across arms and ocr_loop_lib loop flags)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LLMVP = REPO / "llmvp"
TOOL = REPO / "tools" / "pdf_extract"
PDFS = Path.home() / "corpora" / "ouroboros-spectra" / "pdfs"
# the CUDA runtime libraries LLMVP loads (cuBLAS 12.9 here); a colon list where they are split (the 3060 box:
# ~/cuda-libs/nvidia/cublas/lib:~/cuda-libs/nvidia/cuda_runtime/lib)
CUDA_LIBS = os.environ.get("OURO_CUDA_LIBS") or str(Path.home() / "cuda-libs")
ARMS = {
    "fork_handler": {"binding": "fork", "vision_path": "handler"},
    "fork_private": {"binding": "fork", "vision_path": "auto"},
    "ouro_private": {"binding": "ouro", "vision_path": "auto"},
    # the model's own template exactly (an experiment, patched in this worker only): image first, the image
    # wrappers left to mtmd (it emits <|IMAGE_START|> / <|IMAGE_END|> around every paddle image itself; the
    # handler's template and the private schema both write them as text too, so both arms above double them),
    # no space before the query
    "template_private": {"binding": "ouro", "vision_path": "auto", "template": True},
}
REGION_MAX_TOKENS = 4096  # paddlex's default max_new_tokens for the VL recognizer


def _tool():
    sys.path.insert(0, str(TOOL))
    import extract_batch as eb  # noqa: E402
    import ocr_loop_lib as loops  # noqa: E402

    return eb, loops


def _sha(png: bytes, query: str) -> str:
    return hashlib.sha256(png + b"\0" + query.encode()).hexdigest()[:20]


class _Seat:
    """The VL recognizer's seat in the paddlex pipeline (predict / close / batch_sampler, as
    _GraphQLVisionRecognizer duck-types it). Recording: store every crop exactly as production would encode it and
    answer empty. Replay: answer each crop with an arm's text."""

    def __init__(self, eb, sink: list | None = None, texts: dict | None = None):
        import types

        self.eb, self.sink, self.texts = eb, sink, texts
        self.batch_sampler = types.SimpleNamespace(batch_size=8192)
        self.missing = 0

    def predict(self, items, **kw):
        try:
            from paddlex.inference.models.doc_vlm.result import DocVLMResult
        except Exception:  # noqa: BLE001
            DocVLMResult = dict  # noqa: N806
        for it in list(items):
            query = str(it.get("query") or "OCR:")
            png = base64.b64decode(self.eb._encode_png_data_uri(it["image"]).split(",", 1)[1])
            key = _sha(png, query)
            if self.texts is None:
                self.sink.append((key, query, png))
                text = ""
            else:
                text = self.texts.get(key)
                if text is None:
                    self.missing += 1
                    text = ""
            out = dict(it)
            out["result"] = text
            yield DocVLMResult(out)

    def close(self) -> None:
        return None


def _pipe(eb):
    pipe = eb._build_pipe("llmvp", "paddle-ocr-vl", 0, 1, "http://127.0.0.1:9")
    return pipe, pipe.paddlex_pipeline._pipeline


def _region(pipe, inner, seat, png_path: str, eb) -> tuple[str, list]:
    inner.vl_rec_model = seat
    labels = eb._pipe_ignore_labels(pipe)
    parts, ignored = [], []
    for res in pipe.predict(png_path, temperature=0.0, top_p=0.95):
        ignored += eb._ignored_regions(res, labels, 160)
        md = getattr(res, "markdown", None)
        if isinstance(md, dict):
            parts.append(md.get("markdown_texts") or "")
        elif md:
            parts.append(str(md))
    return "\n".join(p for p in parts if p), ignored


def record(a) -> None:
    import fitz

    eb, _ = _tool()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    pdfs = sorted(PDFS.glob("*.pdf"))
    rng.shuffle(pdfs)
    pages, want = [], {"born": a.born, "scan": a.scan}
    for pdf in pdfs:
        if all(sum(1 for p in pages if p["kind"] == k) >= n for k, n in want.items()):
            break
        try:
            doc = fitz.open(pdf)
        except Exception:  # noqa: BLE001
            continue
        if doc.is_encrypted or doc.page_count < 2 or doc.page_count > 400:
            continue
        idx = list(range(doc.page_count))
        rng.shuffle(idx)
        texts = {i: eb._prose_text(doc[i]) for i in idx[:6]}
        born = [i for i, t in texts.items() if len(t.strip()) >= 1500 and eb._route_page(t) == "page"]
        scan = all(len(t.strip()) < 50 for t in texts.values()) and len(texts) >= 3
        kind = "born" if born else ("scan" if scan else None)
        if kind is None or sum(1 for p in pages if p["kind"] == kind) >= want[kind]:
            continue
        i = born[0] if kind == "born" else idx[0]
        pid = f"{pdf.stem[:60]}__p{i + 1}"
        pix = doc[i].get_pixmap(dpi=160)
        png_path = out / "img" / f"{pid}.png"
        pix.save(str(png_path))
        pages.append({"id": pid, "pdf": str(pdf), "page": i, "kind": kind, "png": str(png_path),
                      "truth_raw": texts[i] if kind == "born" else ""})
        print(kind, pid, flush=True)
    pipe, inner = _pipe(eb)
    requests = []
    for p in pages:
        sink: list = []
        md, ignored = _region(pipe, inner, _Seat(eb, sink=sink), p["png"], eb)
        if p["kind"] == "born":
            doc = fitz.open(p["pdf"])
            p["truth"] = eb._prose_text(doc[p["page"]], exclude=ignored) if ignored else p["truth_raw"]
        p["n_crops"] = len(sink)
        for j, (key, query, png) in enumerate(sink):
            f = out / "img" / f"{key}.png"
            f.write_bytes(png)
            requests.append({"id": f"{p['id']}#r{j}", "page": p["id"], "mode": "region", "key": key,
                             "query": query, "max_tokens": REGION_MAX_TOKENS, "png": str(f)})
        if p["kind"] == "born":  # the page route: what extract_paper sends for this page under "auto"
            doc = fitz.open(p["pdf"])
            png = doc[p["page"]].get_pixmap(dpi=160).tobytes("png")
            f = out / "img" / f"{p['id']}.page.png"
            f.write_bytes(png)
            requests.append({"id": f"{p['id']}#page", "page": p["id"], "mode": "page", "key": _sha(png, "page"),
                             "query": eb._PAGE_PROMPT, "max_tokens": eb._PAGE_MODE_MAX_TOKENS, "png": str(f)})
        print(p["id"], p["kind"], p["n_crops"], "crops", flush=True)
    (out / "manifest.json").write_text(json.dumps({"seed": a.seed, "pages": pages, "requests": requests}, indent=1))
    q = {}
    for r in requests:
        q[r["query"][:24]] = q.get(r["query"][:24], 0) + 1
    print(json.dumps({"pages": len(pages), "requests": len(requests), "queries": q}))


def read_worker(a) -> None:
    os.chdir(LLMVP)
    sys.path.insert(0, str(LLMVP))
    import asyncio
    import logging

    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    arm = ARMS[a.arm]
    raw, _b, _o = _resolve_raw_config(Path(resolve_config_path(a.config)).resolve(), logging.getLogger("ab"),
                                      apply_n_ctx=True)
    raw["model"]["seed"] = 12345
    raw["model"]["llama_backend"] = arm["binding"]
    raw["model"]["vision_path"] = arm["vision_path"]
    if arm["binding"] == "ouro":
        raw["model"]["ouro_bundle"] = a.bundle
    raw["logging"] = {"enabled": False}
    config = Config(**raw)
    set_config(config)
    from core.inference import _get_backend, run_vision_completion

    if arm.get("template"):
        import core.inference as ci
        import inference.vision_batched as vb

        ci._vision_media_wrappers = lambda family: ("", "")
        _render = vb.render_vision_prompt

        def render(family, system_text, user_text, marker, n_images, reasoning=None):
            if n_images == 1 and marker in user_text:  # the template's order: images first, then the text
                user_text = marker + user_text.replace(marker, "").strip()
            return _render(family, system_text, user_text, marker, n_images, reasoning=reasoning)

        vb.render_vision_prompt = render

    man = json.loads((Path(a.out) / "manifest.json").read_text())
    reqs = man["requests"][: a.limit or None]
    rows = {}

    async def run() -> None:
        backend = await _get_backend()
        t_all = time.monotonic()
        for n, r in enumerate(reqs):
            uri = "data:image/png;base64," + base64.b64encode(Path(r["png"]).read_bytes()).decode("ascii")
            msgs = [{"role": "user", "content": [{"type": "text", "text": r["query"]},
                                                 {"type": "image_url", "image_url": {"url": uri}}]}]
            t = time.monotonic()
            try:
                o = await run_vision_completion(messages=msgs, max_tokens=r["max_tokens"], temperature=0.0)
                rows[r["id"]] = {"text": o.text, "gen": o.generated_tokens, "prompt": o.prompt_tokens,
                                 "handler": o.handler, "s": round(time.monotonic() - t, 2)}
            except Exception as exc:  # noqa: BLE001 — recorded per request
                rows[r["id"]] = {"error": f"{type(exc).__name__}: {exc}"[:400], "s": round(time.monotonic() - t, 2)}
            if n % 25 == 0:
                print(n, len(reqs), round(time.monotonic() - t_all), flush=True)
        await backend.shutdown()

    asyncio.run(run())
    rec = {"arm": a.arm, **arm, "config": a.config, "rows": rows,
           "llama_cpp_imported": "llama_cpp" in sys.modules}
    (Path(a.out) / f"arm_{a.arm}.json").write_text(json.dumps(rec, indent=1))
    print("done", a.arm, flush=True)
    os._exit(0)


def read(a) -> None:
    sys.path.insert(0, str(LLMVP))
    from ouro_llama._lib import resolve_bundle

    bundle = resolve_bundle(a.bundle)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = (f"{bundle / 'lib'}:{CUDA_LIBS}" if ARMS[a.arm]["binding"] == "fork"
                              else str(CUDA_LIBS))
    cmd = [str(LLMVP / ".venv" / "bin" / "python"), "-u", __file__, "read-worker", "--out", a.out, "--arm", a.arm,
           "--bundle", str(bundle), "--config", a.config, "--limit", str(a.limit)]
    with open(Path(a.out) / f"arm_{a.arm}.log", "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
    if r.returncode != 0:
        raise SystemExit(f"{a.arm} failed ({r.returncode}); see {Path(a.out) / f'arm_{a.arm}.log'}")
    print("read", a.arm)


def replay(a) -> None:
    eb, loops = _tool()
    out = Path(a.out)
    man = json.loads((out / "manifest.json").read_text())
    arms = {p.stem[4:]: json.loads(p.read_text())["rows"] for p in sorted(out.glob("arm_*.json"))}
    names = list(arms)
    pipe, inner = _pipe(eb)
    by_page: dict = {}
    for r in man["requests"]:
        by_page.setdefault(r["page"], []).append(r)
    res: dict = {"arms": names, "requests": {}, "pages": {}}
    for r in man["requests"]:
        texts = [arms[n].get(r["id"], {}).get("text") for n in names]
        res["requests"][r["id"]] = {
            "mode": r["mode"], "query": r["query"][:24],
            "identical": len(set(map(str, texts))) == 1,
            "loops": {n: bool(loops.find_loops(t or "")) for n, t in zip(names, texts)},
            "errors": {n: arms[n].get(r["id"], {}).get("error") for n in names if arms[n].get(r["id"], {}).get("error")},
            "gen": {n: arms[n].get(r["id"], {}).get("gen") for n in names},
        }
    for p in man["pages"]:
        row = {"kind": p["kind"]}
        for n in names:
            texts = {r["key"]: (arms[n].get(r["id"], {}).get("text") or "") for r in by_page.get(p["id"], [])
                     if r["mode"] == "region"}
            seat = _Seat(eb, texts=texts)
            md, _ = _region(pipe, inner, seat, p["png"], eb)
            cell = {"region_chars": len(md), "missing_crops": seat.missing}
            if p["kind"] == "born" and len(p["truth"].strip()) >= 200:
                cell["region"] = eb._verify_page(md, p["truth"])
                pg = arms[n].get(f"{p['id']}#page", {}).get("text") or ""
                cell["page"] = eb._verify_page(pg, p["truth_raw"])
            row[n] = cell
        res["pages"][p["id"]] = row
    summary = {"arms": names, "requests": len(res["requests"])}
    for mode in ("region", "page"):
        rr = [v for v in res["requests"].values() if v["mode"] == mode]
        summary[f"{mode}_requests"] = len(rr)
        summary[f"{mode}_identical"] = sum(v["identical"] for v in rr)
        summary[f"{mode}_loops"] = {n: sum(v["loops"][n] for v in rr) for n in names}
        summary[f"{mode}_errors"] = {n: sum(1 for v in rr if n in v["errors"]) for n in names}
    for mode in ("region", "page"):
        agg = {}
        for n in names:
            nh = nt = sh = st = 0
            for row in res["pages"].values():
                c = row.get(n, {}).get(mode)
                if c:
                    nh, nt, sh, st = nh + c[0], nt + c[1], sh + c[2], st + c[3]
            agg[n] = {"numeric": round(nh / max(1, nt), 4), "span": round(sh / max(1, st), 4), "nums": nt,
                      "spans": st}
        summary[f"{mode}_truth"] = agg
    # pairwise identity per mode
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            for mode in ("region", "page"):
                ids = [r["id"] for r in man["requests"] if r["mode"] == mode]
                same = sum(1 for rid in ids if arms[x].get(rid, {}).get("text") == arms[y].get(rid, {}).get("text"))
                summary[f"{mode}_same_{x}_vs_{y}"] = f"{same}/{len(ids)}"
    res["summary"] = summary
    (out / "replay.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["record", "read", "read-worker", "replay"])
    ap.add_argument("--out", default=str(Path.home() / "tmp" / "llama_bindings" / "paddle_ab"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--born", type=int, default=16, help="born-digital pages")
    ap.add_argument("--scan", type=int, default=8, help="scanned pages")
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--bundle", default="fork-b11372")
    ap.add_argument("--config", default="paddle-ocr-vl")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"record": record, "read": read, "read-worker": read_worker, "replay": replay}[a.step](a)


if __name__ == "__main__":
    main()
