#!/usr/bin/env python3
"""The demo's "How it was trained" tab: corpus stats, the stage 0-3 recipe and real examples of what the model was
fed (root venv: it reads the scraper databank through corpus_stage1). Stage 2 is p23f's single-record pass (§23f),
stage 3 the sample pass p26b trained on top of it (§26b); the registry counts both as stage 2 (-s2, -s2a).

  cd dev/rock_olmo && ../../.venv/bin/python candle_demo/build_training_story.py   # -> candle_demo/training_story.json

EXAMPLES ARE ONLY FROM SOURCES WE MAY SHOW: CC-BY papers (with title, DOI and licence), dolmino replay (ODC-BY), and
text this project generated (reference frames, pack prose, XML records). The restricted sources (webmineral, HOM,
mindat) appear as stats only.
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

R = os.path.expanduser("~/corpora/rock-olmo-training")
CORPUS = os.path.expanduser("~/corpora/ouroboros-spectra")
SPECIES = "Calcite"  # stage-2 examples: one familiar mineral, every row kind
PRE, SUF, MID = "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"


def jsonl(path: str):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def clip(s: str, n: int) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


def fim_display(text: str, n: tuple[int, int, int] = (260, 200, 160)) -> str:
    """A rearranged document, shortened part by part so every sentinel stays visible."""
    if text.startswith(PRE):  # PSM: prefix, suffix, middle
        p, rest = text[len(PRE):].split(SUF, 1)
        s, m = rest.split(MID, 1)
        return f"{PRE}{clip(p, n[0])}{SUF}{clip(s, n[1])}{MID}{clip(m, n[2])}"
    s, rest = text[len(SUF):].split(PRE, 1)  # SPM: suffix, prefix, middle
    p, m = rest.split(MID, 1)
    return f"{SUF}{clip(s, n[1])}{PRE}{clip(p, n[0])}{MID}{clip(m, n[2])}"


# ── stats ────────────────────────────────────────────────────────────
def scraper_stats() -> dict:
    from corpus_stage1 import merged_databank

    db = merged_databank(CORPUS)
    main = [r for r in db.values() if r.get("record_kind") != "supplement" and not r.get("duplicate_of")]
    acc = [r for r in main if r.get("review_status") == "accepted"]
    lic = collections.Counter()
    for r in acc:
        x = (r.get("license") or "unknown").lower()
        lic["CC-BY" if x.startswith("cc-by") or x.startswith("cc by") else "public domain" if x == "public-domain" else
            "unknown" if x == "unknown" else "other open access" if x == "other-oa" else "other"] += 1
    return {
        "catalogued": len(main),
        "extracted": sum(1 for r in main if r.get("md_path")),
        "accepted": len(acc),
        "denied": sum(1 for r in main if r.get("review_status") == "denied"),
        "packed": sum(1 for r in acc if r.get("pack_status") == "packed"),
        "translated": sum(1 for r in acc if r.get("translated")),
        "tables_triaged": sum(1 for r in acc if r.get("table_triage_status") == "done"),
        "figures": sum(int(r.get("figure_count") or 0) for r in acc),
        "supplements": sum(1 for r in db.values() if r.get("record_kind") == "supplement"),
        "licences": dict(lic.most_common()),
    }


def corpus_stats() -> dict:
    s1 = json.load(open(f"{R}/v7/stage1/manifest.json"))
    docs = json.load(open(f"{R}/v7/stage1/docs_manifest.json"))
    s0 = json.load(open(f"{R}/v6/stage0/packed_L/manifest.json"))
    xml = json.load(open(f"{R}/v7/stage2f/docs_manifest.json"))  # p23f's records (§23f), the stage-2 pass the page shows
    s2b = json.load(open(f"{R}/v7/stage2fb/manifest.json"))
    s2l = json.load(open(f"{R}/v7/stage2fl/manifest.json"))
    x2 = json.load(open(f"{R}/v7/stage2tb/docs_manifest.json"))  # §26b's samples (xml2)
    s3b = json.load(open(f"{R}/v7/stage2tb/manifest.json"))
    s3l = json.load(open(f"{R}/v7/stage2tl/manifest.json"))
    label = {"paper_markdown": "Papers (OCR'd, figures and tables inlined)", "reference": "Reference facts, as prose frames",
             "webmineral": "Webmineral sheets", "supplement_markdown": "Paper supplements", "hom": "Handbook of Mineralogy",
             "pack_prose": "Packed paper facts, as prose", "binder_markdown": "The binder (foundations)",
             "mindat_prose": "Mindat descriptions"}
    pool = s1["replay_pool"]["sources"]
    return {
        "stage0": {"tokens": s0["train"]["tokens"], "sources": {k: round(v["share"], 3) for k, v in s0["sources"].items()}},
        "stage1": {
            "tokens_per_epoch": s1["train"]["tokens"],
            "sources": [{"source": k, "label": label.get(k, k), "docs": v["docs"], "tokens": v["unique_tokens"],
                         "share": round(v["share"], 4)} for k, v in sorted(s1["sources"].items(), key=lambda kv: -kv[1]["unique_tokens"])],
            "figures_inlined": docs["papers"]["figtext"]["inlined"],
            "tables_corrected_docs": docs["papers"]["tables_corrected_docs"],
            "facts": docs["facts"]["total"],
            "replay_pool_tokens": s1["replay_pool"]["tokens"],
            "replay_pool_docs": s1["replay_pool"]["docs"],
            "replay_fim_docs": sum(v for k, v in pool.items() if k.startswith("fim/")),
        },
        "stage2": {
            "species_trained": xml["species_trained"], "species_held_out": xml["species_untouched"],
            "budget_arm": {"tokens": s2b["train"]["tokens"], "share": s2b["share_by_role"]},
            "anneal": {"tokens": s2l["train"]["tokens"], "share": s2l["share_by_role"]},
        },
        "stage3": {  # the xml2 build keeps 15 % of stage 2's record rows, so the 100 untouched species stay untouched
            "species_trained": x2["species_trained"], "species_held_out": xml["species_untouched"],
            "real_multiphase_samples_held_out": x2["pack"]["multi_phase_held_out"],
            "real_spectra": x2["real_pool"]["spectra_used"], "paper_samples": x2["pack"]["single_phase_samples_used"],
            "budget_arm": {"tokens": s3b["train"]["tokens"], "share": s3b["share_by_role"]},
            "anneal": {"tokens": s3l["train"]["tokens"], "share": s3l["share_by_role"]},
        },
    }


# ── examples ─────────────────────────────────────────────────────────
def ex_stage0() -> dict:
    for r in jsonl(f"{R}/v6/stage0/docs/pes2o.jsonl"):
        t = r["text"]
        if t.startswith(PRE) and 1200 < len(t) < 6000 and re.search(r"spectr|mineral|crystal", t[:300], re.I) and not r.get("val"):
            return {"title": "A science paper, rearranged for fill-in-the-middle (PSM)", "source": "dolmino pes2o (ODC-BY)",
                    "text": fim_display(t), "note": "The model learns to read a prefix and a suffix and write the missing middle."}
    raise SystemExit("no stage-0 example")


SHOWABLE = ("cc-by", "cc-by-4.0", "public-domain")  # attribution-only licences: excerpts may be shown


def ex_papers() -> list[dict]:
    """A prose paragraph and an inlined figure reading, each from a CC-BY (or public-domain) paper."""
    prose = fig = None
    for r in jsonl(f"{R}/v7/stage1/docs/papers.jsonl"):
        if r.get("val") or str(r.get("license", "")).lower() not in SHOWABLE:
            continue
        t = r["text"]
        title = next((ln[2:].strip() for ln in t.splitlines() if ln.startswith("# ")), r["doc_id"])
        src = f"{r['doc_id'].removeprefix('paper:')} ({r['license']})"
        if prose is None:
            for para in t.split("\n\n"):
                if (not para.lstrip().startswith((">", "|", "<", "#")) and "Raman" in para and 300 < len(para) < 1600
                        and re.search(r"\b\d{3,4}(?:\.\d)?\s*cm", para)):
                    prose = {"title": f"A paper paragraph: \u201c{clip(title, 100)}\u201d", "source": src, "text": clip(para, 700),
                             "note": "4,193 papers, each read once per epoch; 839 of them translated to English first."}
                    break
        if fig is None:
            m = re.search(r"> \[FIGURE [^\]]*VLM reading\]:[^\n]{200,}", t)
            if m and "Raman" in m.group(0):
                fig = {"title": f"A figure, read by the vision model and inlined: \u201c{clip(title, 80)}\u201d", "source": src,
                       "text": clip(m.group(0), 600),
                       "note": "105,891 figure readings sit where their figures were, so plotted spectra become text."}
        if prose and fig:
            return [prose, fig]
    return [x for x in (prose, fig) if x]


def ex_reference() -> dict:
    frames = [r["text"] for r in jsonl(f"{R}/v7/stage1/docs/reference.jsonl")
              if r["provenance"].get("fact_id", "").endswith(f":{SPECIES}") and not r.get("val")]
    return {"title": f"Reference facts about {SPECIES}, in several phrasings", "source": "generated from mindat / RRUFF facts",
            "text": "\n".join(frames[:8]), "note": "69,272 facts, each written in four distinct frames, so a fact is learned, not a sentence."}


def ex_pack() -> dict:
    lic = {r["doc_id"].removeprefix("paper:"): str(r.get("license", "")).lower() for r in jsonl(f"{R}/v7/stage1/docs/papers.jsonl")}
    for r in jsonl(f"{R}/v7/stage1/docs/packs.jsonl"):
        if lic.get(r["doc_id"].removeprefix("pack:")) not in SHOWABLE:
            continue
        if not r.get("val") and "Raman" in r["text"] and 300 < len(r["text"]) < 3000:
            return {"title": "Facts extracted from a paper, as prose", "source": f"{r['doc_id']} (pack)",
                    "text": clip(r["text"], 600), "note": "The scraper's structured extraction (a 'pack') of each accepted paper, rendered back to text."}
    return {"title": "Pack prose", "source": "", "text": "", "note": ""}


def ex_replay() -> tuple[dict, dict]:
    plain = fim = None
    for r in jsonl(f"{R}/v7/replay_combined.jsonl"):
        if r.get("val"):
            continue
        if plain is None and r["source"] == "replay/wiki" and 600 < len(r["text"]) < 5000 and "&lt;" not in r["text"] and "&amp;" not in r["text"]:
            plain = {"title": "General text, replayed", "source": "dolmino wiki (ODC-BY)", "text": clip(r["text"], 450),
                     "note": "Fresh general text (40-50 % of each step at the end), so the model keeps what it knew."}
        if fim is None and r["source"] == "fim/pes2o" and r["text"].startswith(PRE) and len(r["text"]) < 6000:
            fim = {"title": "General text in fill-in-the-middle form", "source": "dolmino pes2o (ODC-BY)",
                   "text": fim_display(r["text"], (200, 160, 120)), "note": "A third of the replay keeps the stage-0 skill fresh."}
        if plain and fim:
            return plain, fim
    raise SystemExit("no replay example")


def ex_stage2() -> list[dict]:
    """p23f's rows (§23f): the §23d record routes plus the LIBS layer, lines → elements and bands + elements → name."""
    want = [("g:bands>name", "Raman bands → name (positions written digit by digit)", "stage2fb"),
            ("g:bands+lines>name", "Raman bands + LIBS lines → name", "stage2fb"),
            ("g:lines>elements", "LIBS lines → the elements present (new in this pass)", "stage2fb"),
            ("g:bands+elements>name", "Raman bands + the elements → name (the second step of the chained route)", "stage2fb"),
            ("g:formula>name", "Formula → name", "stage2fb"),
            ("g:name>formula", "Name → formula", "stage2fl"),
            ("raman", "Fill the Raman bands of a full record", "stage2fb"),
            ("g:bands>reference", "Denoise: a noisy reading → the reference bands (the anneal's two-step route)", "stage2fl")]
    out = []
    for kind, title, corpus in want:
        for r in jsonl(f"{R}/v7/{corpus}/docs/xml_fim.jsonl"):
            if r["species"] == SPECIES and r["kind"] == kind and not r.get("val") and r["order"] == "psm" and (
                kind not in ("g:bands>name", "g:bands+lines>name") or r.get("instrument") in ("portable", "handheld")):
                note = ", ".join(f"{k} {r[k]}" for k in ("instrument", "grid", "offset", "severity") if k in r and r[k] not in (None, "none"))
                out.append({"title": title, "source": f"{corpus} · {r['ex_id']}", "prompt": r["prompt"], "completion": r["completion"],
                            "note": (note and f"Instrument draw: {note}. ") + "The loss is on the completion only."})
                break
    for r in jsonl(f"{R}/v7/stage2fb/docs/xml_plain.jsonl"):
        if f'species="{SPECIES}"' in r["text"]:
            rec = next(blk for blk in r["text"].split("\n\n") if f'species="{SPECIES}"' in blk)
            out.append({"title": "A whole record, read as plain text", "source": "stage2fb · xml_plain bundle", "text": rec.strip(),
                        "note": "Catalogue bundles, full loss: the schema itself."})
            break
    return out


def ex_stage3() -> list[dict]:
    """p26b's sample rows (§26, §26b): one Calcite sample of each kind the page should show, PSM order where the
    corpus has one. The x2 rows: chain = the observed blocks -> every phase line and the end of the sample;
    group = the next phase's bands and elements; name = that phase's species; lookup = a group alone -> species."""
    want = [(("x2:chain", "single"), "A one-mineral sample: the observed bands and lines → its phase, then the end of the sample",
             "One phase is the base case: the model claims the bands it explains (an impurity band is left out), reads the elements off the lines, names the species, and closes the sample."),
            (("x2:group", "mix2"), "Sort: which of the observed bands (and elements) belong to the next phase",
             "A two-mineral mixture, strongest phase first. Position-sorted bands, intensities where the instrument gives them."),
            (("x2:name", "mix2"), "Name the phase from the bands and elements it was given",
             "The group is shown; the blank is the species."),
            (("x2:chain", "mix2"), "The whole answer for a two-mineral mixture: both phases, strongest first",
             "The model decides where the list ends: writing </sample> after one phase is the single-mineral answer."),
            (("x2:chain", "libs_only"), "LIBS lines alone → the phase (new in this pass)",
             "No Raman block at all: the elements and the species come from the lines."),
            (("x2:chain", "pack"), "A real sample from a paper: its measured Raman peaks → the phase",
             "Peaks the scraper's reviewers verified in the paper (natural, ambient); a single phase here, the multi-phase paper samples are held out as the real test set."),
            (("x2:lookup", "real"), "Lookup: a measured RRUFF spectrum's bands and elements → the species",
             "The single-mineral record as a one-phase sample, on a measured spectrum rather than the canonical bands.")]
    out = []
    for (kind, variant), title, note in want:
        best = None
        for r in jsonl(f"{R}/v7/stage2tb/docs/xml_fim.jsonl"):
            if r["kind"] != kind or r.get("variant") != variant or r.get("val"):
                continue
            if r.get("species") != SPECIES and f"<species>{SPECIES}</species>" not in r["completion"]:
                continue
            if best is None or (r["order"] == "psm" and best["order"] != "psm"):
                best = r
            if best["order"] == "psm":
                break
        if best is not None:
            out.append({"title": title, "source": f"stage2tb · {best['ex_id']}", "prompt": best["prompt"], "completion": best["completion"],
                        "note": note + " The loss is on the completion only."})
    return out


def main() -> int:
    t0 = time.time()
    plain, fim = ex_replay()
    story = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "scraper": scraper_stats(),
        "corpus": corpus_stats(),
        "stages": [
            {"key": "s0", "name": "Stage 0 · fill-in-the-middle primer", "model": "p22a-c6-xml1-r7-s0a",
             "init": "OLMo 2 1B base (OLMo-2-0425-1B)",
             "data": "285 M tokens of general science and encyclopaedic prose, 90 % rearranged around a blank",
             "schedule": "1,500 steps at lr 3e-5 (≈ 49 M tokens, stopped by its pre-registered rule), then a 348-step anneal to 0",
             "why": "Teach the three fill-in-the-middle markers the tokenizer reserves but the base model never used, on text it already speaks.",
             "examples": [ex_stage0()]},
            {"key": "s1", "name": "Stage 1 · the domain pile", "model": "p23-c7-xml1-r17-s1",
             "init": "stage 0", "data": "188.7 M tokens per epoch, every document once per epoch, two epochs; plus 423 M tokens of fresh general replay",
             "schedule": "9,346 steps · 612 M tokens · lr 4e-5, halved to 2e-5 at step 1,100 · replay 30 → 50 → 40 % under a forecast guard · 2 × RTX 3090, 33 h",
             "why": "Read the field: papers, their supplements, reference facts and encyclopaedic sheets, while replay keeps general ability.",
             "examples": [*ex_papers(), ex_reference(), ex_pack(), plain, fim]},
            {"key": "s2", "name": "Stage 2 · records with one blank", "model": "p23f-c7-xml1-r21-s2a",
             "init": "stage 1", "data": "One XML record per mineral (1,685 species), its Raman bands and its full LIBS line set; each training example blanks one field",
             "schedule": "Budget arm: 2,997 steps, 98.2 M tokens, lr 2e-5 → 0. Anneal: 1,072 steps, 35.1 M tokens, lr 1e-5 → 0, clean then graded instrument noise",
             "why": "Turn what stage 1 read into answers: fill the blank from the cue (bands, lines, formula, name), on clean and instrument-like readings; read the elements off the LIBS lines.",
             "examples": ex_stage2()},
            {"key": "s3", "name": "Stage 3 · the sample: several phases, strongest first", "model": "p26b-c7-xml2-r39-s2a",
             "init": "stage 2",
             "data": "Samples instead of records: the observed Raman bands and LIBS lines of one mineral, of a two- or three-mineral mixture, of a measured RRUFF spectrum or of a paper's sample; the answer lists the phases, each as the bands and elements it claims and then its name (1,666 species; the 269 real multi-phase paper samples held out)",
             "schedule": "Budget arm: 3,196 steps, 104.7 M tokens, lr held at 2e-5. Anneal: 1,861 steps, 61.0 M tokens, lr 2e-5 → 0 (1 − √t)",
             "why": "A rock is rarely one mineral. The model learns to sort the observed bands into phases before naming each, to stop after the last one, and to name a phase from LIBS lines alone. The registry counts this as a second stage-2 pass (-s2, -s2a).",
             "examples": ex_stage3()},
        ],
    }
    out = os.path.join(HERE, "training_story.json")
    json.dump(story, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ex = sum(len(s["examples"]) for s in story["stages"])
    print(f"[{time.time() - t0:.0f}s] wrote {out} ({os.path.getsize(out) / 1024:.0f} KiB, {n_ex} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
