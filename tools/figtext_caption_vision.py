#!/usr/bin/env python3
"""Vision caption pass: muse reads captions off the figure crops.

Escalation over tools/figtext_caption_repair.py (run THAT first): after
the mechanical pass, ~1,030 caption-less records remain that genuinely
depict spectra/plots — their captions were unpairable from the markdown
(anchorless crops, caption-count mismatch), but many crops embed the
caption in the image itself. muse vision transcribes it.

STRICT BY DESIGN — a wrong caption is worse than an empty one:
  - junk crops (figtext self-reports: first-page shots, logos, maps,
    tables-as-images) are skipped, not asked;
  - only replies matching the Figure/Fig./Abb/Рис/图 caption pattern are
    accepted (a crop with a caption virtually always shows the prefix);
  - refusal phrasings and NO_CAPTION are refusals, never captions.
Accepted captions stamp caption_repaired="vision-transcription" — the
serializer can weigh transcriptions below markdown-paired captions.

Idempotent; additive; safe to re-run. Requires the LLMVP server.

    .venv/bin/python tools/figtext_caption_vision.py [--dry-run]
        [--limit N] [--root ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

# LLMVP's GraphQL, not the optional OpenAI shim: this tool runs on the fleet
# host, so the crop is sent as a PATH (it resolves under a vision_image_root).
LLMVP_URL = os.environ.get("OUROBOROS_LLMVP_URL", "http://127.0.0.1:8008").rstrip("/")
_VISION_MUTATION = """
mutation VisionCompletion($request: VisionCompletionRequest!) {
    visionCompletion(request: $request) {
        text
        generatedTokens
        promptTokens
        imageCount
        visionModel
        decodeMs
    }
}
"""
CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Figura|Abbildung|Abb\.?|Рис(?:унок)?\.?|图|図)\s*\.?\s*\d+",
    re.IGNORECASE,
)
JUNK_RE = re.compile(
    r"i cannot see a figure|first page of the paper|\blogo\b|graphical abstract"
    r"|photograph of the (?:authors|laboratory)|\bmap\b|rows and columns",
    re.IGNORECASE,
)
REFUSAL_RE = re.compile(
    r"no_caption|no caption|not visible|cannot (?:see|find|read)|unable to",
    re.IGNORECASE,
)
PROMPT = (
    "This image is a figure cropped from a scientific paper. If a figure "
    "caption (text beginning like 'Figure 3.' or 'Fig. 2') is visible INSIDE "
    "this image, transcribe it verbatim and completely. Reply with ONLY the "
    "caption text, nothing else. If no caption text is visible in the image, "
    "reply with exactly: NO_CAPTION"
)


#: The caption transcription's EFFORT (0-100, the effort line), declared by the
#: caller (D1, operator 2026-12-04): 0 = no thinking, muse's content channel
#: forced -- the shape this pass had when it sent nothing (an absent effort is
#: now the serving config's default_effort; muse rests at 10, which thinks).
CAPTION_EFFORT = 0
#: An LLMVP from before the effort line refuses the field at validation
#: (agent/effects/inference.py _UNKNOWN_EFFORT); it is asked again WITHOUT the
#: field, never with a `reasoning` name (any name opens thinking there).
_NO_EFFORT_FIELD = re.compile(r"Field 'effort' is not defined by type '\w+'")
_effort_unsupported = False


def _post(request: dict) -> dict:
    payload = json.dumps(
        {"query": _VISION_MUTATION, "variables": {"request": request}}
    ).encode()
    req = urllib.request.Request(
        f"{LLMVP_URL}/graphql",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def ask(img_path: str) -> str:
    global _effort_unsupported
    request = {
        "prompt": PROMPT,
        "images": [{"path": os.path.abspath(img_path)}],
        "maxTokens": 700,
        "temperature": 0.1,
    }
    if not _effort_unsupported:
        request["effort"] = CAPTION_EFFORT
    d = _post(request)
    if d.get("errors") and "effort" in request:
        if _NO_EFFORT_FIELD.search(json.dumps(d["errors"])):
            _effort_unsupported = True
            request.pop("effort")
            d = _post(request)  # refused at validation: nothing ran
    if d.get("errors"):
        raise RuntimeError(str(d["errors"][0].get("message") or d["errors"][0]))
    text = ((d.get("data") or {}).get("visionCompletion") or {}).get("text") or ""
    text = re.sub(r"<\|[^|]{1,30}\|>", "", text)
    # SINGLE-TURN SEAL GUARD: the vision endpoint can continue past the
    # answer into a fabricated "USER:" turn (known defect) — the real
    # reply is everything before it.
    text = re.split(r"\n\s*(?:USER|ASSISTANT)\s*:", text)[0]
    return text.strip()


_ECHO_PREFIX = "This image is a figure cropped from a scientific paper"

# Unanchored: the caption may sit anywhere inside a prose wrapper.
CAPTION_ANY_RE = re.compile(
    r"(?:Figure|Fig\.?|Figura|Abbildung|Abb\.?|Рис(?:унок)?\.?|图|図)\s*\.?\s*\d+",
    re.IGNORECASE,
)


def extract_caption(reply: str) -> str:
    """The transcribed caption from a vision reply, or ''.

    Live sample findings (2026-08-22): muse often ANSWERS but wraps —
    'The image shows a figure with caption at bottom right: "FIGURE 1
    Thin section..."' — so the caption pattern is searched anywhere in
    the reply, not just at the start. Prompt echoes (the seal defect)
    and NO_CAPTION/refusal phrasings refuse. Deliberation without a
    >=15-char caption body ("Figure 7" alone) refuses.
    """
    if not reply or reply.startswith(_ECHO_PREFIX):
        return ""
    head = reply.splitlines()[0] if reply.splitlines() else ""
    if REFUSAL_RE.search(head) or REFUSAL_RE.search(reply[:80]):
        return ""
    m = CAPTION_ANY_RE.search(reply)
    if not m:
        return ""
    cap = reply[m.start() :]
    # The caption sits inside the model's quotation: the FIRST closing
    # quote ends it, whatever prose follows (live replies append
    # deliberation like 'The instruction says...' whose question marks
    # tripped the guard below). Captions containing literal double
    # quotes are rare enough to spend. A paragraph break also ends an
    # unquoted caption.
    cap = re.split(r'["\u201c\u201d\u00bb]', cap)[0]
    cap = cap.split("\n\n")[0]
    cap = re.sub(r"\s+", " ", cap).strip(" \"'\u201c\u201d")
    if not (15 <= len(cap) <= 1500):
        return ""
    # Deliberation, not transcription: a real caption never asks questions,
    # and a quote closing within the first few words means the model quoted
    # a bare label ('Figure 7" at top left...'), not a caption body.
    if "?" in cap or '"' in cap[:15] or "\u201d" in cap[:15]:
        return ""
    return cap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/corpora/ouroboros-spectra"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    root = args.root
    ftdir = os.path.join(root, "databank", "figtext")
    asked = accepted = refused = junk = missing = 0
    for f in sorted(os.listdir(ftdir)):
        if not f.endswith(".json"):
            continue
        path = os.path.join(ftdir, f)
        art = json.load(open(path, encoding="utf-8"))
        figs = art.get("figs") or []
        changed = False
        for fig in figs:
            if len(fig.get("caption") or "") >= 5:
                continue
            if fig.get("vision_caption_attempted"):
                continue
            if JUNK_RE.search(fig.get("figtext") or ""):
                junk += 1
                continue
            img = os.path.join(
                root,
                "databank",
                "figures",
                art.get("paper_key", ""),
                fig.get("fig", ""),
            )
            if not os.path.isfile(img):
                missing += 1
                continue
            if args.limit and asked >= args.limit:
                break
            asked += 1
            if args.dry_run:
                continue
            try:
                reply = ask(img)
            except Exception as e:
                print(f"  ask failed ({fig.get('fig')}): {e}", flush=True)
                time.sleep(5)
                continue
            fig["vision_caption_attempted"] = True
            changed = True
            cap = extract_caption(reply)
            if cap:
                fig["caption"] = cap
                fig["caption_repaired"] = "vision-transcription"
                accepted += 1
            else:
                refused += 1
                if args.verbose:
                    print(f"  REFUSED [{fig.get('fig')}]: {reply[:140]!r}", flush=True)
            time.sleep(0.5)
        if changed and not args.dry_run:
            json.dump(
                art, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1
            )
        if args.limit and asked >= args.limit:
            break
    print(
        f"{'DRY-RUN ' if args.dry_run else ''}asked={asked} accepted={accepted} "
        f"refused={refused} junk-skipped={junk} image-missing={missing}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
