#!/usr/bin/env python3
"""PaddleOCR-VL table reads of scanned table pages, on the CPU only.

WHY (operator, 2026-10-06). NBS Monograph 145's tesseract build left 23 Part I
pages with fewer than 60 % of their lines validated (low_yield_pages.tsv). The
project's PaddleOCR-VL reads such tables far better, but both GPUs here and the
3060 box are serving the live mission; the model is small (0.5 GB Q8 + 0.9 GB
projector), so a one-off CPU run finishes the job without touching them.

HOW. The model is loaded directly through llama-cpp-python with the GPUs
hidden (CUDA_VISIBLE_DEVICES="" is set before the import, n_gpu_layers=0, the
projector on the host) -- not through a second LLMVP server, which would share
muse's active_config pointer and pidfile. Each page is rendered at 300 dpi,
split into its side-by-side panels at the ink gutter, and each panel into two
vertically OVERLAPPING halves (a row cut at the seam is read whole by the other
half). The "Table Recognition:" query returns one row per <nl> with <fcel>
cells -- intensity+character, wavelength, spectrum, levels -- where "OCR:"
reads the columns one after another and loses the row pairing (2026-10-06,
Mo page 178: the table read's levels satisfy 1e8/lambda, the OCR read's do
not). Raw output is kept per piece; parsing and validation stay in
nbs_mono145.py.

    python paddle_cpu_ocr.py --pdf .../nbsmonograph145p1.pdf --pages 30,31,52 \
        --out ~/corpora/mineral-refs/nbs_mono145/ocr/p1_paddle [--panels 2]

Resumable: a piece whose output file exists is skipped.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPUs (before llama_cpp)

import argparse
import base64
import io
import json
import subprocess
import sys
import tempfile
import time

MODEL = os.path.expanduser("~/models/PaddleOCR-VL-1.6.Q8_0.gguf")
MMPROJ = os.path.expanduser("~/models/PaddleOCR-VL-1.6-GGUF-mmproj.gguf")
LLMVP = os.path.expanduser("~/Repos/ouroboros/llmvp")
QUERY = "Table Recognition:"
OVERLAP = 0.10  # each half reaches this far past the middle


def render(pdf: str, page: int, dpi: int = 300):
    from PIL import Image

    with tempfile.TemporaryDirectory() as d:
        stem = os.path.join(d, "p")
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-png", "-f", str(page), "-l", str(page),
             "-singlefile", pdf, stem],
            check=True,
        )  # fmt: skip
        return Image.open(stem + ".png").convert("L").copy()


def gutters(im, panels: int) -> list[int]:
    """x positions splitting `panels` side-by-side panels.

    The monograph prints a VERTICAL RULE between its panels and the cut goes
    ON it: inside each expected gutter band, the column (widened +-2 px, as
    the scanned rule is slightly skewed) with the MOST dark pixels, when that
    count is >= 1.5x the band's 90th percentile (measured 1.66-11x on all 23
    low-yield pages). Longest-unbroken-run detection failed -- the scanned
    rule is broken into segments (Be page 30: 266 of ~900 dark px in one
    run) -- and least-ink steered AROUND the rule into the next panel's
    intensity column ("4800" -> "800"); least-ink remains only the fallback
    for a page without a rule."""
    import numpy as np

    a = np.asarray(im, dtype=np.uint8)
    dark = a < 128
    wide = dark.copy()
    for s in range(1, 3):
        wide[:, s:] |= dark[:, :-s]
        wide[:, :-s] |= dark[:, s:]
    h, w = a.shape
    cuts = []
    for k in range(1, panels):
        lo, hi = int(w * (k / panels - 0.08)), int(w * (k / panels + 0.08))
        cnt = wide[:, lo:hi].sum(axis=0)
        if cnt.max() >= 1.5 * max(1.0, float(np.percentile(cnt, 90))):
            cuts.append(lo + int(cnt.argmax()))
            continue
        ink = (255.0 - a[:, lo:hi].astype(np.float32)).sum(axis=0)
        sm = np.convolve(ink, np.ones(15) / 15.0, mode="same")
        cuts.append(lo + int(sm.argmin()))
    return cuts


def pieces(im, panels: int):
    w, h = im.size
    xs = [0] + gutters(im, panels) + [w]
    mid = h // 2
    pad = int(h * OVERLAP)
    for pi in range(panels):
        x0, x1 = xs[pi], xs[pi + 1]
        yield pi, 0, im.crop((x0, 0, x1, mid + pad))
        yield pi, 1, im.crop((x0, mid - pad, x1, h))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--pages", required=True, help="comma list or a TSV with a pdf_page column")
    ap.add_argument("--out", required=True)
    ap.add_argument("--panels", type=int, default=2)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=6000)
    a = ap.parse_args()

    if os.path.exists(a.pages):
        import csv

        pages = [int(r["pdf_page"]) for r in csv.DictReader(open(a.pages), delimiter="\t")]
    else:
        pages = [int(p) for p in a.pages.split(",") if p.strip()]
    os.makedirs(a.out, exist_ok=True)

    sys.path.insert(0, LLMVP)
    from inference.vision_handlers import load_handler_class
    from llama_cpp import Llama

    handler = load_handler_class("paddleocr")(
        mmproj_path=MMPROJ, verbose=False, use_gpu=False,
        image_min_tokens=256, image_max_tokens=4096,
    )  # fmt: skip
    llm = Llama(
        model_path=MODEL, chat_handler=handler, n_ctx=16384, n_gpu_layers=0,
        n_threads=a.threads, n_batch=1024, verbose=False,
    )  # fmt: skip
    log = open(os.path.join(a.out, "run_log.jsonl"), "a")
    for page in pages:
        todo = [
            (pi, hi) for pi in range(a.panels) for hi in (0, 1)
            if not os.path.exists(os.path.join(a.out, f"{page:04d}_p{pi}_h{hi}.txt"))
        ]  # fmt: skip
        if not todo:
            continue
        im = render(a.pdf, page)
        for pi, hi, crop in pieces(im, a.panels):
            path = os.path.join(a.out, f"{page:04d}_p{pi}_h{hi}.txt")
            if os.path.exists(path):
                continue
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            t0 = time.time()
            r = llm.create_chat_completion(
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": QUERY}]}],
                max_tokens=a.max_tokens, temperature=0.0,
            )  # fmt: skip
            out = r["choices"][0]["message"]["content"] or ""
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(out)
            os.replace(tmp, path)
            rec = {"page": page, "panel": pi, "half": hi, "box": list(crop.size),
                   "seconds": round(time.time() - t0, 1),
                   "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                   "rows": out.count("<nl>")}  # fmt: skip
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
