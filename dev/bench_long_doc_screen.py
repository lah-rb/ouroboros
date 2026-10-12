"""Pre-OCR screen for LONG documents: page one vs a contents-aware packet, scored against Sonnet.

WHY (operator, 2026-10-11). The OCR queue's tail is theses, reports and books of 150-466 pages (the selector
takes short papers first), and none had a content verdict. A Sonnet screen of 52 of them (title, first six
pages, contents page, body samples) took 5,353 of 12,089 pages out: 15 off-topic, 8 whole issues or
proceedings stored under one article (COLLECTIONS), 1 more found after OCR. The production pre-OCR screen
reads PAGE ONE only (preocr_triage.triage_page_vl, a topic question on the image), which cannot see a
thesis's chapters or a proceedings volume's contents. Step 1 of the oversize proposal: does a contents-aware
packet screen better, and on which model?

Items: every long document Sonnet has judged (~/tmp/screen_bench/items.json, built by items.py there):
the 2026-10-11 pre-OCR screen, the 2026-10-11 oversize review, the 2026-10-07 characterization.
Labels: keep (keep / unsure / cut / primary_corpus / dataset / binder), out (off_topic / deny /
inappropriate), collection (wrong_document). Arms (input x model):

    page1_qwen    page one IMAGE, production prompt, qwen3.5-9b-3060-vl (the production screen)
    page1_muse    page one IMAGE, production prompt, local muse
    packet_qwen   contents-aware TEXT packet, long-document prompt, qwen3.5-9b-3060-vl
    packet_muse   contents-aware TEXT packet, long-document prompt, local muse

A screen is useful only if it keeps nearly every `keep` (a wrong "no" costs a paper); what it catches among
`out` and `collection` is the saving, in pages. FIT unclear keeps.

    .venv/bin/python dev/bench_long_doc_screen.py packets
    .venv/bin/python dev/bench_long_doc_screen.py run ARM [--concurrency 2]   (qwen arms: swap the box first)
    .venv/bin/python dev/bench_long_doc_screen.py report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time

ROOT_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_REPO)
sys.path.insert(
    1, os.path.join(ROOT_REPO, "llmvp")
)  # the claude_cli provider (sonnet arm)

from agent.effects.child import ChildEffects  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402

ROOT = os.path.expanduser("~/corpora/ouroboros-spectra")
OUT = os.path.expanduser(os.environ.get("BENCH_OUT", "~/tmp/screen_bench"))
_BOX = "http://192.168.1.76:8008/graphql"
_MAC = "http://192.168.1.209:8008/graphql"
QWEN = "qwen3.5-9b-3060-vl"
MUSE = "muse-glimmer-30b-cuda"
ARMS = {
    "page1_qwen": ("page1", "screen_qwen", QWEN),
    "page1_muse": (
        "page1",
        "",
        "",
    ),  # unnamed: the batched engine's vision path (tensor muse refuses a named one)
    "packet_qwen": ("packet", "screen_qwen", QWEN),
    "packet_muse": ("packet", "", MUSE),
}
# Mac arms (operator, 2026-10-12: "borrow the mac and try qwen 3.8 27B, qwen 3.8 next flash, and qwen 3
# next"). The qwen3.8s run THINKING OFF (operator: "otherwise the value will probably be drowned in thinking
# budget") through their -nothink configs; a thinking-on 27B run took 31-115 s a document and was stopped
# (~/tmp/screen_bench/packet_q38_27b_think_partial.jsonl). qwen3-next is the instruct model, batched.
MAC_MODELS = {
    "packet_q38_27b": "qwen3.8-27b-nothink",
    "packet_q38_flash": "qwen3.8-flash-next-177b-a6-apex-nothink",
    "packet_qnext": "qwen3-next-80b-a3-batched",
}
ARMS.update({arm: ("packet", f"screen_{arm}", m) for arm, m in MAC_MODELS.items()})
# THE ESCALATED SCREEN (operator, 2026-10-12: "calling sonnet the same way we call it during escalation in
# code core"): agent/actions/long_doc_screen.py's prompt (the charters' topic rules, KIND + RECORD) on the
# boss-sonnet config's model, through the same claude_cli provider LLMVP routes boss-sonnet to (in-process
# here: the LLMVP serving the mission predates the provider's path fix).
ARMS["packet_sonnet"] = ("sonnet", "", "boss-sonnet")
ROUTES = {
    "screen_qwen": {"endpoint": _BOX, "model": QWEN},
    **{
        f"screen_{arm}": {"endpoint": _MAC, "model": m} for arm, m in MAC_MODELS.items()
    },
}

_TOC = re.compile(
    r"(table of contents|contents|índice|indice|sumario|содержание|оглавление|目次|目\s*次|"
    r"table des matières|sommaire|inhaltsverzeichnis|indice generale|spis treści)",
    re.I,
)

PACKET_PROMPT = """You are doing a quick TOPIC screen of a LONG document before it is processed for a research corpus. This is what the corpus collects, in its curator's words:

<charter>
{charter}
</charter>

The document is {pages} pages long: a thesis, a report, a book, or a collection of many works. Below are the text of its opening pages, its table of contents when one was found, and three short samples from its body. The text may be in any language.

This is NOT the acceptance decision: a curator reads whatever passes and judges its data then, chapter by chapter. So ignore the charter's requirements about measured spectra, tables and evidence -- these few pages cannot show them. Judge only whether the document's TOPIC, or the topic of a substantial part of it (one or more chapters), is reasonably close to what the corpus collects: its techniques, its kinds of material, or the foundations it names. A document on such a subject is on topic whether it is experimental, computational, theoretical, a review, a method or a software work, and whether or not these pages show data. Use the table of contents to see what the chapters are about.

FIT yes: the document or a substantial part of it is plausibly on topic.
FIT no: clearly about something else -- another field, or a subject none of the charter's techniques, materials or foundations touch -- in every part.
FIT unclear: you cannot tell from this text.

Also say what KIND of document it is. A COLLECTION is a whole journal issue, conference proceedings, an abstract book or an anthology of many works by different authors; a SINGLE work is one paper, thesis, report or book. The corpus record names this work: "{title}". If the document is a collection, say whether that named work appears in it.

Answer in exactly five lines:
FIT: yes | no | unclear
KIND: single | collection | unclear
NAMED_WORK_INSIDE: yes | no | not a collection
LANGUAGE: one English word, e.g. english, spanish, greek, chinese
REASON: one sentence

<document>
{packet}
</document>"""

#: v1 (2026-10-11 00:12Z) lacked the production prompt's two parity sentences (ignore the data requirements;
#: computational / theoretical / software work is on topic) and lost keeps on exactly that ("containing no
#: measured spectra"); v2 adds them verbatim. Rows record the version.
PROMPT_VERSION = "v2"

_FIELD = re.compile(
    r"^\s*(FIT|KIND|NAMED_WORK_INSIDE|LANGUAGE|REASON)\s*:\s*(.+?)\s*$", re.I | re.M
)


def parse_packet(text: str) -> dict:
    out = {}
    for k, v in _FIELD.findall(text or ""):
        out.setdefault(
            k.lower(),
            (
                v.strip().strip("*").strip().lower()
                if k.upper() != "REASON"
                else v.strip()
            ),
        )
    fit = out.get("fit", "")
    out["fit"] = next(
        (x for x in ("yes", "no", "unclear") if fit.startswith(x)), "unparsed"
    )
    kind = out.get("kind", "")
    out["kind"] = next(
        (x for x in ("single", "collection", "unclear") if kind.startswith(x)),
        "unparsed",
    )
    return out


def packet_for(pdf: str) -> str:
    """Opening pages (6 x 1,800 chars), the contents page (first 20 pages), body samples at 25/50/75 %:
    what the 2026-10-11 Sonnet screen read (~/tmp/ocr_screen/build.py), from the PDF text layer.
    """
    import pymupdf

    with pymupdf.open(pdf) as doc:
        n = doc.page_count

        def txt(i: int, cap: int) -> str:
            try:
                return re.sub(r"[ \t]+", " ", doc[i].get_text()).strip()[:cap]
            except Exception:  # noqa: BLE001
                return ""

        opening = "\n--- page break ---\n".join(
            t for t in (txt(i, 1800) for i in range(min(6, n))) if t
        )
        toc_page, toc = None, ""
        for i in range(min(20, n)):
            t = txt(i, 3000)
            if _TOC.search(t[:400]):
                toc_page, toc = i + 1, t
                break
        samples = [(int(n * f) + 1, txt(int(n * f), 700)) for f in (0.25, 0.5, 0.75)]
    parts = [f"=== OPENING PAGES ===\n{opening[:7000]}"]
    if toc:
        parts.append(f"=== TABLE OF CONTENTS (page {toc_page}) ===\n{toc}")
    for p, s in samples:
        if s:
            parts.append(f"=== SAMPLE FROM PAGE {p} ===\n{s}")
    return "\n\n".join(parts)


def packets() -> None:
    items = json.load(open(os.path.join(OUT, "items.json")))
    for it in items:
        it["packet"] = packet_for(it["pdf"])
    json.dump(
        items,
        open(os.path.join(OUT, "items_packets.json"), "w"),
        ensure_ascii=False,
        indent=0,
    )
    sizes = sorted(len(i["packet"]) for i in items)
    print(f"{len(items)} packets; chars median {sizes[len(sizes) // 2]}, max {sizes[-1]}; "
          f"with a contents page {sum(1 for i in items if '=== TABLE OF CONTENTS' in i['packet'])}")  # fmt: skip


async def run(arm: str, concurrency: int) -> None:
    from agent.actions import preocr_triage as pt

    kind, domain, model = ARMS[arm]
    items = json.load(open(os.path.join(OUT, "items_packets.json")))
    cfg = json.load(open(f"{ROOT}/.agent/mission.json"))["config"]
    domains = dict(cfg.get("llmvp_domains") or {}, **ROUTES)
    parent = LocalEffects(ROOT, llmvp_domains=domains)
    fx = ChildEffects(parent, branch="bench:long_screen", inference_domain=domain)
    charter = str(cfg.get("objective") or "") or str(
        getattr(await parent.load_mission(), "objective", "") or ""
    )
    out_path = os.path.join(OUT, f"{arm}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["key"] for line in open(out_path) if line.strip()}
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()

    if kind == "sonnet":
        import yaml

        from agent.actions import long_doc_screen as lds
        from agent.actions.charters import parse_charter_text
        from inference.providers.claude_cli import ClaudeCliProvider  # noqa: E402

        boss = yaml.safe_load(
            open(os.path.join(ROOT_REPO, "llmvp/configs/boss/boss-sonnet.yaml"))
        )
        provider = ClaudeCliProvider(boss["model"], claude_bin=boss.get("claude_bin", "claude"),
                                     timeout_s=float(boss.get("timeout_s", 240)))  # fmt: skip
        charters = lds.charter_text(
            parse_charter_text(open(f"{ROOT}/.agent/charters.yaml").read())
        )

    async def one(item):
        async with sem:
            t0 = time.time()
            if kind == "sonnet":
                prompt = lds.build_prompt(
                    charters, item["packet"], item["pages"], item.get("title") or ""
                )
                err, text, usage = None, "", (0, 0)
                for attempt in range(3):
                    try:
                        r = await provider.complete(prompt)
                        text, usage, err = (
                            r.text,
                            (r.input_tokens, r.output_tokens),
                            None,
                        )
                        break
                    except (
                        Exception
                    ) as e:  # noqa: BLE001 -- a transport fault is retried, a limit is not
                        err = str(e)[:300]
                        if "limit" in err.lower():
                            break
                        await asyncio.sleep(10)
                v = lds.parse_screen(text)
                row = {"fit": v["fit"], "confidence": v["confidence"], "action": lds.action_of(v),
                       "kind": v["kind"], "record": v["record"], "named_inside": v["record"],
                       "language": v["language"], "reason": v["reason"], "error": err, "text": text[:600],
                       "tokens": usage}  # fmt: skip
            elif kind == "page1":
                for attempt in range(
                    12
                ):  # pool-full refusals are transient: wait, never score them
                    v = await pt.triage_page_vl(
                        fx, item["key"], item["pdf"], model=model, charter=charter
                    )
                    why = str(v.get("reason") or "")
                    if not (
                        v.get("verdict") == "unknown"
                        and ("cannot fit the KV pool" in why or "busy" in why.lower())
                    ):
                        break
                    await asyncio.sleep(20 + 10 * attempt)
                row = {"fit": v.get("fit") or "unparsed", "kind": "", "named_inside": "",
                       "language": v.get("language", ""), "reason": v.get("reason", ""),
                       "error": v["reason"] if v.get("verdict") in ("unknown", "corrupt") else None,
                       "text": v.get("text", "")}  # fmt: skip
            else:
                r = None
                for attempt in range(
                    12
                ):  # the live mission's streams can fill the pool: wait, never score it
                    r = await fx.run_inference(
                    PACKET_PROMPT.format(charter=charter, pages=item["pages"],
                                         title=item.get("title") or "(untitled)", packet=item["packet"]),
                    {"max_tokens": int(os.environ.get("BENCH_MAX_TOKENS", "400")), "temperature": 0.0},
                    )  # fmt: skip
                    if not (
                        r.error
                        and (
                            "cannot fit the KV pool" in str(r.error)
                            or "busy" in str(r.error).lower()
                        )
                    ):
                        break
                    await asyncio.sleep(20 + 10 * attempt)
                p = parse_packet(r.text or "")
                row = {"fit": p["fit"], "kind": p["kind"], "named_inside": p.get("named_work_inside", ""),
                       "language": p.get("language", ""), "reason": p.get("reason", ""), "error": r.error,
                       "text": (r.text or "")[:600]}  # fmt: skip
            row = {"key": item["key"], "label": item["label"], "tier": item.get("tier", ""),
                   "source": item["source"], "pages": item["pages"],
                   "prompt": PROMPT_VERSION if kind == "packet" else "production",
                   **row, "seconds": round(time.time() - t0, 1)}  # fmt: skip
            async with lock:
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    todo = [i for i in items if i["key"] not in done]
    if os.environ.get("BENCH_LIMIT"):
        todo = todo[: int(os.environ["BENCH_LIMIT"])]
    print(f"{arm}: {len(todo)} to judge ({len(done)} done)", flush=True)
    await asyncio.gather(*(one(i) for i in todo))


def report() -> None:
    """Per arm file (every *.jsonl in OUT; v1 files kept beside v2):
    REMOVED = FIT no (doubt never removes: yes / unclear / unparsed / errors keep). The COLLECTION flag
    (KIND collection) is not a removal: it routes a document to special handling (cut to the named work, or
    the whole volume when it is on topic), so it is scored on its own."""
    import glob

    items = {i["key"]: i for i in json.load(open(os.path.join(OUT, "items.json")))}
    firm = [
        k for k, i in items.items() if i["label"] == "keep" and i.get("tier") == "firm"
    ]
    border = [
        k for k, i in items.items() if i["label"] == "keep" and i.get("tier") != "firm"
    ]
    outs = [k for k, i in items.items() if i["label"] == "out"]
    colls = [k for k, i in items.items() if i["label"] == "collection"]
    print(f"{len(items)} items: firm keep {len(firm)}, borderline keep {len(border)}, out {len(outs)}, "
          f"collection {len(colls)}")  # fmt: skip
    for path in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
        arm = os.path.basename(path)[:-6]
        rows = {r["key"]: r for r in (json.loads(x) for x in open(path) if x.strip())}
        if not rows:
            continue
        # an arm that reports its ACTION (the escalated screen: only a high-confidence "no" removes)
        # is scored on it; the others on FIT no
        removed = {
            k
            for k, r in rows.items()
            if not r.get("error")
            and (
                r.get("action") == "off_topic"
                if "action" in r
                else r.get("fit") == "no"
            )
        }
        flagged = {
            k
            for k, r in rows.items()
            if not r.get("error") and r.get("kind") == "collection"
            # with a RECORD answer, a collection whose record IS the volume is an ordinary document
            and r.get("record", "item") in ("item", "absent")
        }
        errs = sum(
            1 for r in rows.values() if r.get("error") or r.get("fit") == "unparsed"
        )

        def n(keys, sel):
            got = [k for k in keys if k in rows]
            return sum(1 for k in got if k in sel), len(got)

        fk, ft = n(firm, set(rows) - removed)
        bk, bt = n(border, set(rows) - removed)
        oc, ot = n(outs, removed)
        cr, ct = n(colls, removed | flagged)
        cf, _ = n(colls, flagged)
        false_flag, _ = n(firm + border + outs, flagged)
        lost = [k for k in firm + border if k in removed]
        saved = sum(items[k]["pages"] for k in outs + colls if k in removed)
        secs = sorted(r["seconds"] for r in rows.values())
        print(
            f"\n{arm}: {len(rows)} judged, {errs} errors/unparsed, median {secs[len(secs) // 2]} s"
        )
        print(f"  firm keeps kept       {fk}/{ft} ({100 * fk / max(1, ft):.0f}%)")
        print(f"  borderline kept       {bk}/{bt} ({100 * bk / max(1, bt):.0f}%)")
        print(f"  outs removed          {oc}/{ot} ({100 * oc / max(1, ot):.0f}%)")
        print(
            f"  collections handled   {cr}/{ct} (flagged {cf}, removed the rest); false collection flags {false_flag}"
        )
        print(f"  pages removed         {saved:,} (outs + collections) | keep pages removed "
              f"{sum(items[k]['pages'] for k in lost):,}")  # fmt: skip
        for k in lost:
            r = rows[k]
            print(
                f"    LOST [{items[k].get('tier')}] {k[:58]} ({items[k]['pages']} pp): {str(r.get('reason', ''))[:110]}"
            )
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("packets")
    r = sub.add_parser("run")
    r.add_argument("arm", choices=tuple(ARMS))
    r.add_argument("--concurrency", type=int, default=2)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "packets":
        packets()
    elif a.cmd == "run":
        asyncio.run(run(a.arm, a.concurrency))
    else:
        report()


if __name__ == "__main__":
    main()
