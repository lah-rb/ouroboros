#!/usr/bin/env python3
"""The xml7 probe (PROCEDURE §28d; rock venv): every trained shape on gold inputs, the untrained "+" asks, and the chain
driver (the operator, 2026-11-03: "Go ahead and set up the chain driver. As well, make sure p28d is thoroughly tested
against the trained shapes and is given a chain demo to inspect").

Backends: the model's Q8 GGUF through llama-server (the standard since the 2026-10-31 ruling; `quantize_q8.py` writes it;
the server parses the reserved tokens in a prompt and renders them in the output with --special) or the bf16 checkpoint
through transformers (`--backend hf`, the Q8 equivalence). Prompts are corpus_xml7's builders, byte-identical to training
(tests/test_probe_xml7.py), in the PSM order the earlier probes use. The samples are probe_steps.build's (sets, seeds,
scale, the floor), so a readout pairs with p28b's and p28c's on the same samples.

  --mode shapes   each trained shape on gold inputs: the read; slot 1 on the block, slot k given the earlier gold names,
                  the stop after the gold names (an order the tie rule allows counts: corpus_xml7.next_candidates); the
                  clean key; recall; bands -> elements; elements -> bands (scored against any species with the set);
                  species -> formula / elements and formula -> elements by group (trained / val / untouched; the
                  substituted formulas, probe_formula_elements's set); element -> lines (67 elements x 9 temperatures)
  --mode plus     the "+" asks no xml7 row trains: a slot with the element line beside it; elements -> species; lines ->
                  species (LIBS-only); the triad (xml5's three-field row, each blank); xml5's count and first fill
  --mode chain    the driver (the §28d worked example): the read; slots until the stop; each name's recall claims the
                  block's bands within 3 + grid/2 cm-1 (fill_by_recall's 3); species -> elements; the code's check -- 4 or more unclaimed bands
                  (the floor) -- overrules a stop: slot 1 on the unclaimed bands (rel renormalised), the name kept only when
                  its recall claims 4 or more of them, to 3 phases; the stop asked again on the full declaration; each
                  name's formula, cross-checked by formula -> elements; each read element's lines against the block.
                  Scored twice: the model alone (its stop) and with the checks. --format xml6 / xml5 runs the same
                  driver through p28c's / p28b's nearest trained shapes (their count in place of the stop; xml5 names
                  each phase by the lookup on the unclaimed bands) -- H5's baselines.
  --mode libsroute  (2026-11-04) LIBS through the trained shapes, composed in code, on single-phase samples: the read ->
                  elements -> bands (e2b) -> slot 1 on the bands the model wrote; the name kept when its recall claims the
                  block (4 bands, or all of a shorter block) and its species -> elements equals the read

  --recall-form   (2026-11-06, §30's H3b) where the chain's checks get a name's bands: `own` -- the format's trained
                  recall row (xml7's for xml7 / xml8: on an xml8 model an untrained shape, every list empty, the checks
                  inert); `s1prose` -- the form this lineage's stage 1 actually trained, the reference statement frame
                  of the species' canonical Raman fact (v7/stage1's reference docs: "The strongest-region Raman features
                  of Quartz (SiO2) sit at" -> the picked list), the prompt cut from the trained document's own bytes;
                  `canon` -- the reference layer's canonical list in code, no generation (the checks' upper bound).
                  The lineage's stage 1 holds no xml1 record row (the record form belongs to the p23f lineage), so the
                  pre-registration's "xml1 record form" is `s1prose` here. Rows carry `recall_form`.
  --libs-twins    (2026-11-04, the operator: "run a test against the missed raman only values and see if adding libs
                  recovers any") every Raman-only sample given the LIBS lines of its phases' formulas (cx.LIBS_T, as
                  probe_steps builds a mixture's twin); the samples that already show LIBS and the papers' are left out.
  --libs-at       before / after: the slot prompts carry the sample's LIBS block before the phases or after the Raman
                  block (no xml7 row has both blocks; corpus_xml7's slot rows are Raman only). Default: Raman only.
  --elements-at   before / after (2026-11-04, the operator's chain: "lines -> elements, elements + bands -> species"):
                  the chain's read (the model's own element set) as an <elements> line in every slot prompt, before the
                  phases (xml6's layout, the "+" ask) or after the Raman block (xml7's cross rows); no xml7 slot row has it.
  --recovery RAMAN.jsonl... --twins TWIN.jsonl...  the paired table: each Raman-only miss whether its twin is right.

  ./.venv/bin/python probe_xml7.py --model p28d-c7-xml7-r48-s2a --label p28d-s2a --mode shapes --seed 1 --scale 2 --floor \\
      --device 0 --port 8091 --out bench/xml7/shapes_p28d-s2a_s1.jsonl
  ./.venv/bin/python probe_xml7.py --report bench/xml7/shapes_p28d-s2a_s1.jsonl [...]
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import dataclasses
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import corpus_xml8 as x8  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402
import probe_steps as ps  # noqa: E402

STOP = x7.STOP
MARK = x6.MARK
#: generation caps, each above the longest trained answer (acb: read 20, b2e 17, slot 12, recall / e2b 181, formula 49,
#: elements 12, lines 77 tokens)
MAX_NEW = {"absent": 48, "diff": 40, "assign": 64, "read": 40, "lines": 120, "slot": 24, "recall": 256, "b2e": 40, "e2b": 256, "formula": 96, "elements": 40, "species": 24,
           "count": 4, "fill": 220, "lookup": 24}  # fmt: skip
FLOOR = 4
MAX_PHASES = 3
#: --libs-at: where a slot prompt shows the sample's LIBS block (None: Raman only, as every xml7 slot row)
LIBS_AT: str | None = None
#: --elements-at: where a slot prompt shows the chain's read (the model's own element set) as an <elements> line
ELEMENTS_AT: str | None = None
#: --gate-model-names (2026-11-05, r49's readout: p28e names a wrong second species on 43 % of two-phase blocks, three
#: quarters of them claiming under 4 bands): the model's own later names face the remainder's gate -- a name after the
#: first whose recall claims fewer than FLOOR bands is dropped from the checked chain and its bands go back to the leftover
GATE_MODEL_NAMES = False
#: --format xml8 (§30): the slot prompts in corpus_xml8's bytes -- the elements line when the sample has LIBS (the chain's
#: read, or the gold set on gold prefixes), the block, then the phases with the blank last; xml7 otherwise
FORMAT = "xml7"
#: --remainder-elements (xml8's chain): the remainder slot's elements line -- the read's elements the kept names do not
#: explain ("left"), the whole read ("read"), or none (the plain slot form on the leftover bands)
REMAINDER_ELEMENTS: str | None = "left"
SPARE_ELEMENTS: frozenset = frozenset()  # drive_assign, REMAINDER_ELEMENTS "left": elements a name never takes off the line (element_removal.py, §31i E4)
LINE_HOOK = None  # drive_assign, REMAINDER_ELEMENTS "noisy": (the read's elements, those still needed, a key, the line as run) -> the line (element_removal.py, §31j)
#: --recall-form (§30 H3b): own (the format's recall row), s1prose (stage 1's reference frame), canon (the reference list)
RECALL_FORM = "own"
ASSIGN_MIN = FLOOR  # §31a: the assign chain asks (and, fresh, keeps) a later phase on at least this many bands; run() sets it to the sets' --minor-floor (the mf2 sets: 2)
ASSIGN_FORM = "mask"  # §31b: the assign row's completion -- one 0 / 1 a band (xml9, p31) or the bands written out (xml10, p31b); run() sets it from --assign-form
ASSIGN_NAMES = "declared"  # §31a: the assign chain's later name rows -- the earlier names declared over the remainder (the ruled form; xml9 trains no such row), or "fresh": slot 1 on the remainder (the trained single-sample row), the name kept only when its assignment marks FLOOR bands
#: --check absent (xml12, §31n): drive_assign reads every name the slot writes against the WHOLE block with the absent row
#: (the elements form when there is a read, then the bands form). The name stands unless the report objects by CHECK_GATE
#: ("any": anything listed; "two": two bands and more, or any element); then up to CHECK_TRIES further names are sampled at
#: temperature 1 from the same slot prompt and the first the report does not object to takes its place -- none: the name stands
CHECK: str | None = None
CHECK_GATE = "any"
CHECK_TRIES = 7
RECALL_FORMS = ("own", "s1prose", "canon")
STAGE1_DOCS = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage1/docs/reference.jsonl")
S1_PROMPTS: dict[str, str] = {}  # species -> the trained statement frame's prompt (s1prose)
CANON: dict | None = None  # the reference spectra (canon)
_NUM = re.compile(r"\d+(?:\.\d+)?")
_S1_PREFIX = "ref:raman:canonical:"


def s1_frame_choice(species: str) -> list[tuple[int, str]]:
    """The species' trained statement frames in stage 1's rank order (templates.pick_frames, the s1 salt, 4 a fact),
    kept to those that name the species before the blank and open the completion with the band list: [(frame index,
    the literal text after the prompt's last field)]."""
    from templates import pick_frames

    out = []
    for i, fr in pick_frames(f"raman:canonical:{species}", "raman_bands", 4, questions=False, salt="s1"):
        if ("{species}" in fr.prompt or "{sp_f}" in fr.prompt) and fr.completion.startswith(" {bands}"):
            out.append((i, fr.prompt.rsplit("}", 1)[-1]))
    return out


def s1_prompt_from_doc(text: str, tail: str) -> str | None:
    """The trained document cut where its band list begins: through the prompt's literal tail, before " <digit>"."""
    m = re.search(re.escape(tail) + r"(?= \d)", text)
    return text[: m.end()] if m else None


def s1_recall_prompts(path: str = STAGE1_DOCS) -> dict[str, str]:
    """species -> the recall prompt in the bytes stage 1 trained: the first-ranked statement frame of the species'
    canonical Raman fact, read from the stage-1 reference documents."""
    docs: dict[str, dict[int, str]] = collections.defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if _S1_PREFIX not in line:
                continue
            r = json.loads(line)
            did = r["doc_id"]
            if not did.startswith(_S1_PREFIX) or ":f" not in did:
                continue
            sp, frame = did[len(_S1_PREFIX) :].rsplit(":f", 1)
            if frame.isdigit():
                docs[sp][int(frame)] = r["text"]
    out = {}
    for sp, by_frame in docs.items():
        for i, tail in s1_frame_choice(sp):
            p = s1_prompt_from_doc(by_frame[i], tail) if i in by_frame else None
            if p and sp in p:
                out[sp] = p
                break
    return out


def parse_prose_bands(gen: str) -> list[int]:
    """The positions a reference statement lists: the numbers up to "cm-1" (the trained unit), else the first line's."""
    t = clean(gen)
    head = t.split("cm-1", 1)[0] if "cm-1" in t else t.split("\n", 1)[0]
    return [int(round(float(x))) for x in _NUM.findall(head)]


def recall_lookup(table: dict, name: str):
    """A model-written name against a species-keyed table: exact, else case-insensitive."""
    if name in table:
        return table[name]
    low = {k.lower(): v for k, v in table.items()}
    return low.get(name.lower())


def gate_names(names: list[str], groups: dict, floor: int = FLOOR) -> tuple[list[str], set]:
    """(the names kept, the bands freed): the first name always kept, a later one kept when its claim has `floor` bands."""
    kept = [n for k, n in enumerate(names) if k == 0 or len(groups.get(n, [])) >= floor]
    freed = {b for n in names if n not in kept for b in groups.get(n, [])}
    return kept, freed
LINE_TEMPERATURES = (8000, 8500, 9000, 9500, 10000, 10500, 11000, 11500, 12000)
_PEAK = re.compile(r'<peak rel="([\d.]+)">([\d .]+)</peak>')


# ── parsing (pure; tested) ───────────────────────────────────────────
def clean(gen: str) -> str:
    return gen.replace("<|endoftext|>", "").replace("<|pad|>", "")


def parse_slot(gen: str) -> str:
    """A slot's answer: STOP, or the species name."""
    g = clean(gen).lstrip()
    return STOP if g.startswith(STOP) else ps.parse_name(g)


def parse_bands(gen: str) -> list[int]:
    return [int(b.replace(" ", "")) for b in ps._BAND.findall(clean(gen).split("</raman>", 1)[0])]


def parse_lines(gen: str) -> list[tuple[float, str]]:
    return [(float(p.replace(" ", "")), r) for r, p in _PEAK.findall(clean(gen).split("</libs>", 1)[0])]


def tol(grid: int) -> int:
    """The claim tolerance: a recalled reference position against the block's (rounded to the instrument's grid)."""
    return 3 + grid // 2


def claim(recalled: list[int], bands: list[int], taken: set, grid: int) -> list[int]:
    """The block's bands not yet taken that sit within the tolerance of a recalled position."""
    t = tol(grid)
    return sorted(b for b in bands if b not in taken and any(abs(b - r) <= t for r in recalled))


def recall_ok(written: list[int], canon: list[int]) -> bool:
    """probe_slots' recall criterion: the reference's strongest four are written (within 2 cm-1) and three quarters of
    what is written is in the reference."""
    near = lambda b, c: any(abs(b - x) <= 2 for x in c)  # noqa: E731
    return bool(written) and all(near(t, written) for t in canon[:4]) and statistics.fmean(near(b, canon) for b in written) >= 0.75


def hit(pred: str, gold: str) -> bool:
    import probe_chains as pc

    return bool(pred) and pred != STOP and pc.score("name", pred, {"name": gold}) == "HIT"


def slot_right(s: x2.Sample, names_before: list[str], answer: str) -> bool:
    """Whether `answer` is a right next slot after the gold prefix: one of next_candidates' phases (the tie rule), or
    STOP when every phase is named."""
    idx = [next(i for i, (n, _) in enumerate(s.phases) if n == g) for g in names_before]
    cand = x7.next_candidates(s, idx)
    if not cand:
        return answer == STOP
    return any(hit(answer, s.phases[i][0]) for i in cand)


def gold_order(s: x2.Sample) -> list[str]:
    """One order the tie rule allows (the first candidate each time)."""
    idx: list[int] = []
    while len(idx) < len(s.phases):
        idx.append(x7.next_candidates(s, idx)[0])
    return [s.phases[i][0] for i in idx]


# ── prompts (pure; tested) ───────────────────────────────────────────
def fim(text: str) -> str:
    return x4.prompt(x6.split(text))


def sub_sample(s: x2.Sample, keep: list[int]) -> x2.Sample:
    """The sample's bands `keep` as a block of their own, rel renormalised to the strongest of them."""
    kept = [(b, r, o) for b, r, o in s.bands if b in set(keep)]
    top = max((r for _, r, _ in kept), default=1.0) or 1.0
    return x2.Sample([(b, r / top, o) for b, r, o in kept], s.grid, s.show_rel, list(s.phases), None, s.kind, dict(s.meta), s.libs_bare)


def read_prompt(s: x2.Sample) -> str:
    return x4.prompt(x4.read_parts(x4.libs_text(s)))


def slot_prompt(s: x2.Sample, names_before: list[str]) -> str:
    if FORMAT == "xml8":
        return slot_prompt8(s, names_before, slot_elements(s))
    phases, raman = x6.phases_text(list(names_before) + ["?"], len(names_before)), x6.block(s)
    el = x4.elements_line(s.meta["read"]) if ELEMENTS_AT and s.meta.get("read") else ""
    body = [el, phases, raman] if ELEMENTS_AT == "before" else [phases, raman, el]
    libs = x4.libs_text(s) if LIBS_AT and s.libs else ""
    return fim(x7.doc(*([libs, *body] if LIBS_AT == "before" else [*body, libs])))


def slot_elements(s: x2.Sample) -> str | None:
    """xml8: the slot's elements line -- the chain's read when the driver put one on the sample (`meta["read"]`), else
    the gold set when the sample has LIBS (the shapes readout on gold prefixes), else none (the plain slot form)."""
    if "read" in s.meta:
        return s.meta["read"] or None
    return x4.elements_of(s) if s.libs else None


def slot_prompt8(s: x2.Sample, names_before: list[str], elements: str | None) -> str:
    """corpus_xml8's slot bytes: the elements line when there is one (the elslot form), the block, then the phases
    declared so far with the blank last."""
    el = x4.elements_line(elements) if elements else ""
    return fim(x8.doc(el, x6.block(s), x6.phases_text(list(names_before) + ["?"], len(names_before))))


def slot_ctx_prompt(s: x2.Sample, elements: str, names_before: list[str]) -> str:
    """The "+" ask: the slot with the element line beside it (xml6's layout without num) -- no xml7 row has it."""
    return fim(x7.doc(x4.elements_line(elements), x6.phases_text(list(names_before) + ["?"], len(names_before)), x6.block(s) if s.bands else ""))


def assign_prompt9(s: x2.Sample, names: list[str], k: int, remaining: list, elements: str | None) -> str:
    """corpus_xml9's assign bytes (§31): the elements line when there is one, the block of the bands `remaining`
    (phase 1 the whole block, a later phase the remainder), the phases declared up to k (all named), then the assign
    line with the blank last."""
    el = x4.elements_line(elements) if elements else ""
    line = f'<assign id="{k + 1}" content="bands">{MARK}</assign>'
    return fim(x8.doc(el, x6.block(s, bands=remaining), x6.phases_text(list(names[: k + 1])), line))


def diff_prompt(s: x2.Sample, names: list[str], remaining: list, elements: str) -> str:
    """corpus_diff's diff bytes (xml11, §31k): the sample's whole element set, the block of the bands no declared
    phase owns, the phases named so far, then the <left> line with the blank last."""
    return fim(x8.doc(x4.elements_line(elements), x6.block(s, bands=remaining), x6.phases_text(list(names)), f"<left>{MARK}</left>"))


def absent_prompt(s: x2.Sample, name: str, content: str, elements: str | None) -> str:
    """corpus_absent's check bytes (xml12, §31n): the elements line when there is one, the whole block, the candidate
    declared, then the <absent> line with the blank last."""
    import corpus_absent as CA

    return fim(CA.check_doc(s, name, content, elements=elements or ""))


def parse_left(gen: str, line: str) -> str | None:
    """The diff's answer: STOP, or the elements it wrote that the line holds, in the line's order (None: nothing
    usable was written)."""
    g = clean(gen).lstrip()
    if g.startswith(STOP):
        return STOP
    wrote = set(ps.parse_elements(g.split("</left>", 1)[0]).split())
    kept = [e for e in line.split() if e in wrote]
    return " ".join(kept) or None


def parse_mask(gen: str, n: int) -> list[int] | None:
    """The first n digits 0 / 1 of an assign completion, in order; None when fewer were written."""
    digits = [int(c) for c in re.findall(r"[01]", clean(gen).split("</assign>")[0])]
    return digits[:n] if len(digits) >= n else None


def parse_written(gen: str, positions: list[int]) -> tuple[list[int] | None, dict]:
    """xml10's assign completion (the bands written out) -> the mask over the block's `positions` (a written band
    marks the block band at its position), with what else was written: bands not in the block (stray), repeats, the
    order, and whether the line is complete -- it ends on a whole band element or the closing tag (the trained middle
    ends at the EOS, which the server does not return; a line cut at the cap ends inside an element); None when no
    band was written."""
    body = clean(gen)
    head = body.split("</assign>")[0]
    complete = "</assign>" in body or head.rstrip().endswith("</band>")
    written = [int(b.replace(" ", "")) for b in ps._BAND.findall(head)]
    extra = {"n_written": len(written), "stray": sum(w not in set(positions) for w in written), "repeats": len(written) - len(set(written)),
             "in_order": written == sorted(written), "complete": complete}
    if not written:
        return None, extra
    hit_ = set(written)
    return [1 if b in hit_ else 0 for b in positions], extra


def parse_assign(gen: str, positions: list[int]) -> tuple[list[int] | None, dict]:
    """The assign completion in the run's form (ASSIGN_FORM) -> (the mask over `positions` or None, the form's extras)."""
    if ASSIGN_FORM == "bands":
        return parse_written(gen, positions)
    return parse_mask(gen, len(positions)), {}


def score_mask(pred: list[int] | None, gold: list[int]) -> dict:
    """Per-band accuracy, the whole mask exact, the all-ones baseline (the class-1 share), precision / recall of the 1s."""
    n, ones = len(gold), sum(gold)
    out = {"n_bands": n, "gold_ones": ones, "all_ones_acc": ones / n, "parsed": pred is not None}
    if pred is None:
        return {**out, "band_acc": 0.0, "exact": False, "precision": None, "recall": None}
    tp = sum(p == 1 and g == 1 for p, g in zip(pred, gold))
    pp = sum(pred)
    return {**out, "band_acc": sum(p == g for p, g in zip(pred, gold)) / n, "exact": pred == gold,
            "precision": tp / pp if pp else None, "recall": tp / ones if ones else None}  # fmt: skip


def remainder_sample(s: x2.Sample, keep: list[int]) -> x2.Sample:
    """The sample's bands `keep` as the remainder block, rel as the sample shows it (corpus_xml9 renders the remainder
    without renormalising; sub_sample renormalises for the recall-check chain)."""
    kept = [(b, r, o) for b, r, o in s.bands if b in set(keep)]
    return x2.Sample(kept, s.grid, s.show_rel, list(s.phases), s.libs, s.kind, dict(s.meta), s.libs_bare)


def libs_slot_prompt(s: x2.Sample) -> str:
    """The "+" ask lines -> species: the LIBS block beside slot 1, no Raman block."""
    return fim(x7.doc(x4.libs_text(s), x6.phases_text(["?"], 0)))


def recall_prompt(name: str, grid: int) -> str:
    return fim(x7.doc(x6.phases_text([name]), f'<raman resolution_cm1="{grid}">{MARK}</raman>'))


def b2e_prompt(s: x2.Sample) -> str:
    return fim(x7.doc(x6.block(s), f"<elements>{MARK}</elements>"))


def e2b_prompt(elements: str, grid: int) -> str:
    return fim(x7.doc(f'<raman resolution_cm1="{grid}">{MARK}</raman>', x4.elements_line(elements)))


def fact_prompt(given: str, blank: str, value: str) -> str:
    """species -> formula / elements, formula -> elements (corpus_xml7.fact_parts with the given field only)."""
    return x4.prompt((f"<sample>\n<phase><{given}>{cx._esc(value)}</{given}><{blank}>", f"</{blank}></phase>\n</sample>"))


def species_from_elements_prompt(elements: str) -> str:
    """The "+" ask elements -> species: the species the blank before its element set (no row trains this direction)."""
    return x4.prompt(("<sample>\n<phase><species>", f"</species><elements>{elements}</elements></phase>\n</sample>"))


def lines_prompt(element: str, t: int) -> str:
    return x4.prompt((f'<sample>\n<libs temperature_k="{t}">', f"</libs>\n{x4.elements_line(element)}\n</sample>"))


# ── backends ─────────────────────────────────────────────────────────
class Server:
    """llama-server on a GGUF: greedy, the reserved tokens parsed in the prompt and rendered in the output."""

    BIN = os.path.expanduser("~/Repos/llama.cpp/build/bin/llama-server")

    RETRIES = 3  # a request that fails this many times stands in as an empty completion (r55's seed-1 chain died of one HTTP 500 in 41k calls)

    def __init__(self, gguf: str, device: str, port: int, slots: int = 16, ctx: int = 32768, log: str = ""):
        self.url, self.slots, self.failed = f"http://127.0.0.1:{port}", slots, 0
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device)}
        cmd = [self.BIN, "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "-np", str(slots), "-c", str(ctx), "--special", "--no-warmup"]
        self.proc = subprocess.Popen(cmd, env=env, stdout=open(log or os.devnull, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(240):
            try:
                if b"ok" in urllib.request.urlopen(self.url + "/health", timeout=2).read():
                    return
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(f"llama-server on {gguf} did not come up")

    def one(self, prompt: str, max_new: int, seed: int | None = None) -> str:
        """Greedy; with a `seed`, one plain sample at temperature 1 (no top-k, top-p or min-p cut: probe_passk's draw)."""
        req_ = {"prompt": prompt, "n_predict": max_new, "temperature": 0, "cache_prompt": True}
        if seed is not None:
            req_.update(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, typical_p=1.0, seed=int(seed))
        body = json.dumps(req_).encode()
        err: Exception | None = None
        for attempt in range(self.RETRIES):
            req = urllib.request.Request(self.url + "/completion", body, {"Content-Type": "application/json"})
            try:
                return clean(json.load(urllib.request.urlopen(req, timeout=600))["content"])
            except (urllib.error.URLError, json.JSONDecodeError, KeyError, TimeoutError) as e:  # HTTPError is a URLError
                err = e
                time.sleep(2 * (attempt + 1))
        self.failed += 1
        print(f"[server] a request failed {self.RETRIES} times ({err!r}); an empty completion stands in", file=sys.stderr, flush=True)
        return ""

    def generate(self, prompts: list[str], max_new: int) -> list[str]:
        with cf.ThreadPoolExecutor(self.slots) as ex:
            return list(ex.map(lambda p: self.one(p, max_new), prompts))

    def sample(self, prompts: list[str], max_new: int, seed: int) -> list[str]:
        """One sample a prompt at temperature 1, the prompt's place in the list added to the seed."""
        with cf.ThreadPoolExecutor(self.slots) as ex:
            return list(ex.map(lambda jp: self.one(jp[1], max_new, seed + jp[0]), enumerate(prompts)))

    def close(self):
        if self.failed:
            print(f"[server] {self.failed} request(s) failed and stood in as empty completions", file=sys.stderr, flush=True)
        self.proc.terminate()
        self.proc.wait(timeout=60)


class HF:
    """The bf16 checkpoint through transformers (probe_steps.Model; <|extra_id_0|> is not a special token there, so a
    decode keeps it)."""

    def __init__(self, path: str, device: str, batch: int = 32):
        self.m, self.batch = ps.Model(path, device if str(device).startswith("cuda") else f"cuda:{device}"), batch

    def generate(self, prompts: list[str], max_new: int) -> list[str]:
        return [clean(g) for g in self.m.generate(prompts, max_new, batch=self.batch)]

    def close(self):
        pass


def make_gen(backend):
    calls = collections.Counter()

    def gen(prompts: list[str], step: str) -> list[str]:
        calls[step] += len(prompts)
        return backend.generate(prompts, MAX_NEW[step]) if prompts else []

    def sample(prompts: list[str], step: str, seed: int) -> list[str]:
        calls[step + "~"] += len(prompts)
        return backend.sample(prompts, MAX_NEW[step], seed) if prompts else []

    gen.calls = calls
    if hasattr(backend, "sample"):
        gen.sample = sample
    return gen


# ── the records ──────────────────────────────────────────────────────
def load_refs(records: str):
    """(trained records by name, every record by name incl. val / untouched, canon spectra, element-set -> species)."""
    import corpus_xml_variation as cv
    import probe_libs as pl

    trained, untouched, _ = pl.load(records)
    canon, _, _ = cv.load_spectra()
    by = {r.species: r for r in trained}
    every = {**by, **{r.species: r for r in untouched}}
    sets: dict = collections.defaultdict(list)
    for r in trained:
        if r.species in canon:
            sets[cx.record_elements(r)].append(r.species)
    x7.SPECIES_ELEMENTS.update({n: cx.record_elements(r) for n, r in every.items()})
    return by, every, canon, sets


def canon_list(canon, sp: str) -> list[int]:
    return [round(p) for p, _ in sorted(canon[sp], key=lambda x: -x[1])]


# ── format adapters for the chain (xml7; the baselines' nearest trained shapes) ──
class Fmt7:
    name = "xml7"

    def full_slots(self, gen, items, res, note):
        """The model's own phase: slots on the full block until the stop."""
        for k in range(MAX_PHASES + 1):
            live = [i for i in range(len(items)) if res[i]["model_live"]]
            if not live:
                break
            P = [slot_prompt(items[i]["sample"], res[i]["names"]) for i in live]
            for i, p, g in zip(live, P, gen(P, "slot")):
                a = parse_slot(g)
                note(i, step="slot", k=k, prompt=p, output=g, parsed=a)
                if a == STOP or k == MAX_PHASES or any(hit(a, n) for n in res[i]["names"]) or not a:
                    res[i]["model_live"] = False
                    res[i]["model_stop"] = a == STOP
                else:
                    res[i]["names"].append(a)

    def single(self, s):
        return slot_prompt(s, []), "slot"

    def recall(self, name, grid):
        return recall_prompt(name, grid), "recall"

    def elements(self, gen, names):
        P = [fact_prompt("species", "elements", n) for n in names]
        return dict(zip(names, (ps.parse_elements(g) for g in gen(P, "elements")))), P

    def confirm(self, s, names):
        return slot_prompt(s, names), "slot"


class Fmt6(Fmt7):
    """p28c (xml6): the count in place of the stop, its slots with the element line and num, the lookup-draw slot."""

    name = "xml6"

    def full_slots(self, gen, items, res, note):
        import probe_slots as psl

        ctx = [x4.elements_line(res[i]["read"]) if res[i]["read"] else "" for i in range(len(items))]
        P = [psl.count_prompt(it["sample"], ctx[i]) for i, it in enumerate(items)]
        for i, p, g in zip(range(len(items)), P, gen(P, "count")):
            res[i]["count"] = min(ps.parse_count(g), MAX_PHASES)
            note(i, step="count", prompt=p, output=g, parsed=res[i]["count"])
        for k in range(MAX_PHASES):
            live = [i for i in range(len(items)) if res[i]["count"] > k]
            P = [psl.slot_prompt(items[i]["sample"], ctx[i], res[i]["count"], res[i]["names"]) for i in live]
            for i, p, g in zip(live, P, gen(P, "slot")):
                a = ps.parse_name(clean(g))
                note(i, step="slot", k=k, prompt=p, output=g, parsed=a)
                if a and not any(hit(a, n) for n in res[i]["names"]):
                    res[i]["names"].append(a)
        for r in res:
            r["model_stop"] = True

    def single(self, s):
        import probe_slots as psl

        return psl.slot_prompt(s, "", 1, []), "slot"

    def recall(self, name, grid):
        import probe_slots as psl

        return psl.recall_prompt(name, grid), "recall"

    def elements(self, gen, names):
        P = [x4.prompt(x6.fact_parts(n, "", "", "elements")[0]) for n in names]
        return dict(zip(names, (ps.parse_elements(g) for g in gen(P, "elements")))), P

    def confirm(self, s, names):
        return None, None


class Fmt5(Fmt7):
    """p28b (xml5): the count in place of the stop; each phase named by the lookup on the unclaimed bands (xml5 has no
    conditional slot); species -> elements through its own formula (the triad with the model's species -> formula)."""

    name = "xml5"

    def full_slots(self, gen, items, res, note):
        ctx = [x4.elements_line(res[i]["read"]) if res[i]["read"] else "" for i in range(len(items))]
        self.ctx = ctx
        P = [x4.prompt(x4.count_parts(x4.raw_block(it["sample"].grid, [(b, r) for b, r, _ in it["sample"].bands], it["sample"].show_rel), ctx[i]))
             for i, it in enumerate(items)]  # fmt: skip
        for i, p, g in zip(range(len(items)), P, gen(P, "count")):
            res[i]["count"] = min(ps.parse_count(g), MAX_PHASES)
            note(i, step="count", prompt=p, output=g, parsed=res[i]["count"])
        P = [self.lookup(it["sample"], ctx[i]) for i, it in enumerate(items)]
        for i, p, g in zip(range(len(items)), P, gen(P, "lookup")):
            a = ps.parse_name(clean(g))
            note(i, step="slot", k=0, prompt=p, output=g, parsed=a)
            if a:
                res[i]["names"].append(a)
            res[i]["model_stop"] = True
        res_needed = [i for i in range(len(items)) if res[i]["count"] > 1]
        self.extra = {i: res[i]["count"] - 1 for i in res_needed}  # the chain's remainder loop names them (model alone: up to its count)

    @staticmethod
    def lookup(s, ctx):
        return x4.prompt(x4.lookup_parts(x4.group_text([(b, r) for b, r, _ in s.bands], s.show_rel), ctx))

    def single(self, s):
        return self.lookup(s, ""), "lookup"

    def recall(self, name, grid):
        return x4.prompt(x4.recall_parts(name)), "recall"

    def elements(self, gen, names):
        import probe_composition as pco

        P1 = [x4.prompt(pco.parts("name_formula", n, "", "")) for n in names]
        F = [ps.parse_name(clean(g)) for g in gen(P1, "formula")]
        P2 = [x4.prompt(pco.parts("chain_elements", n, f, "")) for n, f in zip(names, F)]
        return dict(zip(names, (ps.parse_elements(g) for g in gen(P2, "elements")))), P2

    def confirm(self, s, names):
        return None, None


class Fmt8(Fmt7):
    """p30 (xml8): the slot prompts in xml8's bytes (FORMAT), the chain's read as the elements line; the remainder's
    line is the read's elements not yet explained by the names kept (REMAINDER_ELEMENTS "left"), the whole read, or
    none; the recall ask is xml7's (no xml8 row trains it: a transfer measured, not assumed)."""

    name = "xml8"

    def single(self, s):
        el = {"left": s.meta.get("read_left"), "read": s.meta.get("read"), None: None}[REMAINDER_ELEMENTS]
        return slot_prompt8(s, [], el or None), "slot"


FORMATS = {"xml7": Fmt7, "xml8": Fmt8, "xml6": Fmt6, "xml5": Fmt5}


# ── the chain ────────────────────────────────────────────────────────
def drive(gen, items: list[dict], fmt=None, trace: list | None = None) -> list[dict]:
    """The chain over a batch, step by step (one batch of prompts a step). Returns per item the read, the model's names
    and stop, the names with the checks, the groups, the leftover, the unexplained elements, the confirmation, the
    formulas and the line checks."""
    fmt = fmt or Fmt7()
    res = [{"read": None, "names": [], "model_live": True, "model_stop": False, "count": None} for _ in items]

    def note(i, **kw):
        if trace is not None:
            trace.append({"i": i, **kw})

    withl = [i for i, it in enumerate(items) if it["sample"].libs]
    P = [read_prompt(items[i]["sample"]) for i in withl]
    for i, p, g in zip(withl, P, gen(P, "read")):
        res[i]["read"] = ps.parse_elements(clean(g))
        note(i, step="read", prompt=p, output=g, parsed=res[i]["read"])
        if ELEMENTS_AT or fmt.name == "xml8":  # the read rides on the sample (and its remainders) into every slot prompt
            items[i]["sample"] = dataclasses.replace(items[i]["sample"], meta={**items[i]["sample"].meta, "read": res[i]["read"]})
    fmt.full_slots(gen, items, res, note)
    for r in res:
        r["model_names"] = list(r["names"])
    groups = [dict() for _ in items]
    taken = [set() for _ in items]
    elements: dict = {}
    recalled: dict = {}

    def recall_and_claim(pairs):  # [(i, name)] -> claims made in order
        need = sorted({(items[i]["sample"].grid, n) for i, n in pairs} - set(recalled))
        asks = []  # [((grid, name), prompt)] the recalls generated; the rest answered from a table or empty
        for g, n in need:
            if RECALL_FORM == "canon":
                got = recall_lookup(CANON or {}, n)  # the canonical spectrum: [(position, rel)] -> positions strongest first
                recalled[(g, n)] = [round(p) for p, _ in sorted(got, key=lambda x: -x[1])] if got else []
                note(-1, step="recall", name=n, grid=g, form="canon", parsed=recalled[(g, n)])
            elif RECALL_FORM == "s1prose":
                p = recall_lookup(S1_PROMPTS, n)
                if p is None:  # a name no trained statement covers: nothing to recall
                    recalled[(g, n)] = []
                    note(-1, step="recall", name=n, grid=g, form="s1prose", prompt=None, parsed=[])
                else:
                    asks.append(((g, n), p))
            else:
                asks.append(((g, n), fmt.recall(n, g)[0]))
        P = [p for _, p in asks]
        for ((g, n), p), out in zip(asks, gen(P, "recall")):
            recalled[(g, n)] = parse_prose_bands(out) if RECALL_FORM == "s1prose" else parse_bands(out)
            note(-1, step="recall", name=n, grid=g, form=RECALL_FORM, prompt=p, output=out, parsed=recalled[(g, n)])
        new_el = sorted({n for _, n in pairs} - set(elements))
        if new_el:
            E, PE = fmt.elements(gen, new_el)
            elements.update(E)
            for n, p in zip(new_el, PE):
                note(-1, step="elements", name=n, prompt=p, parsed=E[n])
        out = {}
        for i, n in pairs:
            s = items[i]["sample"]
            c = claim(recalled[(s.grid, n)], [b for b, _, _ in s.bands], taken[i], s.grid)
            out[(i, n)] = c
        return out

    first = recall_and_claim([(i, n) for i, r in enumerate(res) for n in r["names"]])
    for (i, n), c in first.items():
        groups[i][n] = c
        taken[i] |= set(c)
        note(i, step="claim", name=n, parsed=c)
    # xml5 alone names its later phases (to its count) by the lookup on the unclaimed bands
    model_rounds = getattr(fmt, "extra", {})
    for i in range(len(items)):
        res[i]["checked_names"] = list(res[i]["names"])
        if GATE_MODEL_NAMES:
            kept, freed = gate_names(res[i]["names"], groups[i])
            if len(kept) < len(res[i]["names"]):
                note(i, step="gate", dropped=[n for n in res[i]["names"] if n not in kept], freed=sorted(freed))
                taken[i] -= freed
                for n in res[i]["names"]:
                    if n not in kept:
                        groups[i].pop(n, None)
                res[i]["checked_names"] = kept
    for rnd in range(MAX_PHASES):
        live = []
        for i, it in enumerate(items):
            s = it["sample"]
            left = [b for b, _, _ in s.bands if b not in taken[i]]
            want_model = model_rounds.get(i, 0) > 0
            if len(res[i]["checked_names"]) < MAX_PHASES and len(left) >= FLOOR:
                live.append((i, left, want_model))
            elif want_model:
                model_rounds[i] = 0
        if not live:
            break
        P = []
        for i, left, _ in live:
            sub = sub_sample(items[i]["sample"], left)
            if LIBS_AT:  # the whole sample's lines beside the leftover
                sub.libs = items[i]["sample"].libs
            if res[i]["read"]:  # xml8's remainder: the read's elements the names kept do not explain
                expl = set().union(*(set(elements.get(n, "").split()) for n in res[i]["checked_names"])) if res[i]["checked_names"] else set()
                sub.meta["read_left"] = " ".join(sorted(set(res[i]["read"].split()) - expl))
            p, step = fmt.single(sub)
            P.append(p)
        outs = gen(P, step)
        cand = []
        for (i, left, wm), p, g in zip(live, P, outs):
            a = parse_slot(g)
            note(i, step="remainder", k=rnd, prompt=p, output=g, parsed=a, left=left)
            if a and a != STOP and not any(hit(a, n) for n in res[i]["checked_names"]):
                cand.append((i, a, wm))
        claims = recall_and_claim([(i, a) for i, a, _ in cand])
        for i, a, wm in cand:
            c = claims[(i, a)]
            ok = len(c) >= FLOOR
            note(i, step="accept", name=a, parsed=c, accepted=ok)
            if ok:
                groups[i][a] = c
                taken[i] |= set(c)
                res[i]["checked_names"].append(a)
                if wm and model_rounds.get(i, 0) > 0:
                    res[i]["model_names"].append(a)
                    model_rounds[i] -= 1
    # the stop asked again on the full declaration
    conf = [(i, fmt.confirm(items[i]["sample"], res[i]["checked_names"])) for i in range(len(items))]
    conf = [(i, p) for i, (p, _) in conf if p]
    for (i, p), g in zip(conf, gen([p for _, p in conf], "slot")):
        res[i]["confirm"] = parse_slot(g) == STOP
        note(i, step="confirm", prompt=p, output=g, parsed=parse_slot(g))
    for i, it in enumerate(items):
        s = it["sample"]
        r = res[i]
        r["groups"] = [groups[i].get(n, []) for n in r["checked_names"]]
        r["leftover"] = sorted(b for b, _, _ in s.bands if b not in taken[i])
        expl = set().union(*(set(elements.get(n, "").split()) for n in r["checked_names"])) if r["checked_names"] else set()
        r["name_elements"] = {n: elements.get(n, "") for n in r["checked_names"]}
        r["unexplained"] = sorted(set((r["read"] or "").split()) - expl) if r["read"] else None
        r["recalled"] = {n: recalled.get((s.grid, n), []) for n in r["checked_names"]}
    return res


def drive_assign(gen, items: list[dict], fmt=None, trace: list | None = None) -> list[dict]:
    """§31's chain with the model's own assignment: the read; then, on the current block, the name (xml8's slot row, the
    elements line the read's elements the names so far do not explain) and its assign row (xml9); code removes the
    1-bands and the next name is asked on the remainder -- until the stop, a name repeated, an empty or unparsed
    assignment (the chain cannot proceed), fewer than FLOOR bands left, or MAX_PHASES. The names are the model's and
    the groups its own assignments, so score_chain's bands_right / partition_right read the model's partition."""
    fmt = fmt or Fmt8()
    res = [{"read": None, "names": [], "model_live": True, "model_stop": False, "count": None, "masks": {}, "assign_failed": None} for _ in items]

    def note(i, **kw):
        if trace is not None:
            trace.append({"i": i, **kw})

    withl = [i for i, it in enumerate(items) if it["sample"].libs]
    P = [read_prompt(items[i]["sample"]) for i in withl]
    for i, p, g in zip(withl, P, gen(P, "read")):
        res[i]["read"] = ps.parse_elements(clean(g))
        note(i, step="read", prompt=p, output=g, parsed=res[i]["read"])
    groups = [dict() for _ in items]
    taken = [set() for _ in items]
    elements: dict = {}

    diffed: dict = {}  # REMAINDER_ELEMENTS "diff": the line the model's own diff wrote for the ask in hand, by item

    def left_elements(i, names=None):
        """The elements line beside the block: the read's elements `names` (the names so far) do not explain
        (REMAINDER_ELEMENTS "left", the form the corpus trains up to xml10), the line the model's own diff row wrote
        ("diff", xml11: asked before every later name), the whole read at every step ("read": nothing removed), the
        gold elements of the minerals not yet named ("oracle": what a removal that spared every element still needed,
        and took none for a wrong name, would leave), or no line (None)."""
        r = res[i]
        if not r["read"] or REMAINDER_ELEMENTS is None:
            return None
        if REMAINDER_ELEMENTS in ("diff", "diff_fresh", "diff_beside"):
            return diffed.get(i, r["read"])  # the first ask: the read itself
        if REMAINDER_ELEMENTS == "read":
            return r["read"]
        names = r["names"] if names is None else names
        if REMAINDER_ELEMENTS in ("oracle", "noisy"):  # a ceiling, not a chain: the true elements of the sample's minerals no name so far hits
            need = [e for m, e in items[i]["sample"].phases if not any(hit(a, m) for a in names)]
            need = set(" ".join(need).split())
            if REMAINDER_ELEMENTS == "noisy":  # ... as a predicted diff of some quality would write it: a subset of the read, wrong at LINE_HOOK's rates
                expl = set().union(*(set(elements.get(n, "").split()) for n in names)) if names else set()
                need = LINE_HOOK(set(r["read"].split()), need, "|".join(m for m, _ in items[i]["sample"].phases) + f"|{len(names)}", set(r["read"].split()) - expl)
            return " ".join(sorted(need)) or None
        expl = set().union(*(set(elements.get(n, "").split()) for n in names)) if names else set()
        return " ".join(sorted(set(r["read"].split()) - (expl - SPARE_ELEMENTS))) or None

    def check(pairs: list, k: int) -> dict:
        """{i: whether the absent row objects to the name} for [(i, name)], each read against the item's WHOLE block
        (the read beside it when there is one: the elements form first, then the bands form)."""
        import corpus_absent as CA

        asks = [(i, n, c) for i, n in pairs for c in (("elements", "bands") if res[i]["read"] else ("bands",))]
        PA = [absent_prompt(items[i]["sample"], n, c, res[i]["read"]) for i, n, c in asks]
        got: dict = collections.defaultdict(dict)
        for (i, n, c), p, g in zip(asks, PA, gen(PA, "absent")):
            got[i][c] = CA.parse_answer(g, c)
            note(i, step="check", k=k, name=n, content=c, prompt=p, output=g, parsed=got[i][c])
        out = {}
        for i, n in pairs:
            out[i] = CA.objects(got[i].get("bands"), got[i].get("elements"), CHECK_GATE)
            res[i].setdefault("checks", []).append({"k": k, "name": n, "bands": got[i].get("bands"), "elements": got[i].get("elements"), "objects": out[i]})
        return out

    for k in range(MAX_PHASES + 1):
        live = [i for i in range(len(items)) if res[i]["model_live"]]
        subs = {}
        for i in live:
            s = items[i]["sample"]
            left = [b for b, _, _ in s.bands if b not in taken[i]]
            if k and len(left) < ASSIGN_MIN:
                res[i]["model_live"] = False
                note(i, step="floor", k=k, left=left, floor=ASSIGN_MIN)  # the chain ends on the bands left, not on the model
                continue
            subs[i] = remainder_sample(s, left)
        live = [i for i in live if i in subs]
        if not live:
            break
        if REMAINDER_ELEMENTS in ("diff", "diff_fresh", "diff_beside") and k:  # the diff before every later name: what of the line the block still holds, or nothing
            # "diff": every name so far declared beside the whole read (past the first step a form no row trains: with two
            # phases declared the corpus's diff always answers the stop). "diff_fresh": the cleared, asked-fresh form -- the
            # LAST name alone beside the line that name was asked with, the row's own shape at every step. "diff_beside":
            # asked fresh, and its answer used BESIDE the removal, not in place of it (§31j) -- the line's elements the last
            # name does not hold stay whatever the diff says; of the ones it holds, those the diff writes are put back; the
            # chain ends on the diff's stop only when the removal leaves nothing either.
            fresh = REMAINDER_ELEMENTS != "diff"
            line = lambda i: diffed.get(i, res[i]["read"]) if fresh else res[i]["read"]  # noqa: E731
            ask = [i for i in live if res[i]["read"] and line(i)]
            PD = [diff_prompt(items[i]["sample"], res[i]["names"][-1:] if fresh else res[i]["names"], subs[i].bands, line(i)) for i in ask]
            for i, p, g in zip(ask, PD, gen(PD, "diff")):
                a = parse_left(g, line(i))
                if REMAINDER_ELEMENTS == "diff_beside":
                    took = set(elements.get(res[i]["names"][-1], "").split())
                    stays = {e for e in line(i).split() if e not in took}
                    back = set() if a in (STOP, None) else {e for e in a.split() if e in took}
                    if not (a == STOP and not stays):
                        a = " ".join(e for e in line(i).split() if e in stays | back) or None
                note(i, step="diff", k=k, prompt=p, output=g, parsed=a)
                res[i].setdefault("lines", []).append(a)
                if a == STOP:  # nothing of the read is left in the block: the chain ends on the diff's stop
                    res[i]["model_live"], res[i]["model_stop"], res[i]["diff_stop"] = False, True, True
                diffed[i] = None if a in (STOP, None) else a
            live = [i for i in live if res[i]["model_live"]]
            if not live:
                continue
        P = [slot_prompt8(subs[i], res[i]["names"] if (ASSIGN_NAMES == "declared" or k == 0) else [], left_elements(i)) for i in live]
        named = []
        for i, p, g in zip(live, P, gen(P, "slot")):
            a = parse_slot(g)
            note(i, step="slot", k=k, prompt=p, output=g, parsed=a, left=[b for b, _, _ in subs[i].bands])
            if a == STOP or k == MAX_PHASES or any(hit(a, n) for n in res[i]["names"]) or not a:
                res[i]["model_live"] = False
                res[i]["model_stop"] = a == STOP
            else:
                res[i]["names"].append(a)
                named.append(i)
        if CHECK and named:  # the check beside the slot: the name stands unless the report objects and a sampled name passes
            slot_p = dict(zip(live, P))
            verdict = check([(i, res[i]["names"][-1]) for i in named], k)
            pending = [i for i in named if verdict[i]]
            tried = {i: [res[i]["names"][-1]] for i in pending}
            for t in range(CHECK_TRIES if hasattr(gen, "sample") else 0):
                if not pending:
                    break
                alt = {}
                for i, g in zip(pending, gen.sample([slot_p[i] for i in pending], "slot", 100_003 * (k + 1) + 1009 * t)):
                    a = parse_slot(g)
                    note(i, step="retry", k=k, t=t, output=g, parsed=a)
                    if a and a != STOP and not any(hit(a, n) for n in res[i]["names"][:-1] + tried[i]):
                        alt[i] = a
                        tried[i].append(a)
                if alt:
                    v = check(sorted(alt.items()), k)
                    for i, a in alt.items():
                        if not v[i]:
                            res[i].setdefault("replaced", []).append({"k": k, "from": tried[i][0], "to": a, "try": t + 1})
                            res[i]["names"][-1] = a
                    pending = [i for i in pending if not (i in alt and not v[i])]
            for i in pending:  # nothing passed: the slot's own name stands
                res[i].setdefault("kept_objected", []).append({"k": k, "name": tried[i][0], "tried": tried[i][1:]})
        new_el = sorted({res[i]["names"][-1] for i in named} - set(elements))
        if new_el:
            E, PE = fmt.elements(gen, new_el)
            elements.update(E)
            for n, p in zip(new_el, PE):
                note(-1, step="elements", name=n, prompt=p, parsed=E[n])
        if not named:
            continue
        P2 = []
        for i in named:
            sub, names = subs[i], res[i]["names"]
            P2.append(assign_prompt9(sub, names, len(names) - 1, sub.bands, left_elements(i, names[:-1])))  # the line its name was asked with (the diff's when it wrote one)
        for i, p, g in zip(named, P2, gen(P2, "assign")):
            sub, name = subs[i], res[i]["names"][-1]
            positions = [b for b, _, _ in sorted(sub.bands, key=lambda x: x[0])]
            m, extra = parse_assign(g, positions)
            res[i]["masks"][name] = m
            note(i, step="assign", k=k, name=name, prompt=p, output=g, parsed=m, positions=positions, **extra)
            if ASSIGN_NAMES == "fresh" and k and (m is None or sum(m) < ASSIGN_MIN):  # the remainder's name not borne out by its own assignment
                res[i]["names"].pop()
                res[i]["assign_failed"] = "gated"
                res[i]["model_live"] = False
                continue
            if m is None or not any(m):
                res[i]["assign_failed"] = "unparsed" if m is None else "empty"
                res[i]["model_live"] = False
                continue
            claimed = [b for b, d in zip(positions, m) if d]
            groups[i][name] = claimed
            taken[i] |= set(claimed)
    conf = [(i, fmt.confirm(items[i]["sample"], res[i]["names"])) for i in range(len(items))]
    conf = [(i, p) for i, (p, _) in conf if p]
    for (i, p), g in zip(conf, gen([p for _, p in conf], "slot")):
        res[i]["confirm"] = parse_slot(g) == STOP
        note(i, step="confirm", prompt=p, output=g, parsed=parse_slot(g))
    for i, it in enumerate(items):
        s = it["sample"]
        r = res[i]
        r["model_names"] = list(r["names"])
        r["checked_names"] = list(r["names"])
        r["groups"] = [groups[i].get(n, []) for n in r["names"]]
        r["leftover"] = sorted(b for b, _, _ in s.bands if b not in taken[i])
        expl = set().union(*(set(elements.get(n, "").split()) for n in r["names"])) if r["names"] else set()
        r["name_elements"] = {n: elements.get(n, "") for n in r["names"]}
        r["unexplained"] = sorted(set((r["read"] or "").split()) - expl) if r["read"] else None
        r["recalled"] = {}
    return res


def chain_extras(gen, items, res, trace=None):
    """xml7's last steps: each final name's formula and its formula -> elements (against species -> elements), and each
    read element's lines against the block (the block's temperature stated)."""
    note = (lambda i, **kw: trace.append({"i": i, **kw})) if trace is not None else (lambda i, **kw: None)  # noqa: E731
    names = sorted({n for r in res for n in r["checked_names"]})
    F = dict(zip(names, (ps.parse_name(clean(g)) for g in gen([fact_prompt("species", "formula", n) for n in names], "formula"))))
    FE = dict(zip(names, (ps.parse_elements(clean(g)) for g in gen([fact_prompt("formula", "elements", F[n]) for n in names], "elements"))))
    jobs = sorted({(el, it["sample"].libs[1]) for it, r in zip(items, res) if r["read"] and it["sample"].libs and not it["sample"].libs_bare
                   for el in r["read"].split()})  # fmt: skip
    L = dict(zip(jobs, (parse_lines(g) for g in gen([lines_prompt(el, t) for el, t in jobs], "lines"))))
    lo, hi = x2.sv.LIBS_POS_JITTER
    for i, (it, r) in enumerate(zip(items, res)):
        r["formulas"] = {n: F[n] for n in r["checked_names"]}
        r["formula_elements_agree"] = {n: FE[n] == r["name_elements"].get(n) for n in r["checked_names"]}
        if r["read"] and it["sample"].libs and not it["sample"].libs_bare:
            peaks = [nm for nm, _ in it["sample"].libs[0]]
            t = it["sample"].libs[1]
            r["lines_check"] = {el: (sum(any(abs(nm - p) <= hi + 0.01 for p in peaks) for nm, _ in L[(el, t)]), len(L[(el, t)])) for el in r["read"].split()}
            for el in r["read"].split():
                note(i, step="lines", element=el, temperature=t, parsed=L[(el, t)], found=r["lines_check"][el])
        for n in r["checked_names"]:
            note(i, step="formula", name=n, parsed=F[n], formula_elements=FE[n])
    return res


def score_chain(it: dict, r: dict) -> dict:
    s = it["sample"]
    gold = [n for n, _ in s.phases]

    def sc(names):
        found = [any(hit(p, g) for p in names) for g in gold]
        extra = [p for p in names if not any(hit(p, g) for g in gold)]
        first = bool(names) and slot_right(s, [], names[0])
        return {"first_ok": first, "every": all(found), "exact_set": all(found) and not extra, "n_named": len(names), "n_extra": len(extra)}

    out = {f"model_{k}": v for k, v in sc(r["model_names"]).items()}
    out.update({f"checked_{k}": v for k, v in sc(r["checked_names"]).items()})
    if s.bands and not it.get("no_owners"):
        who = {}
        for n, grp in zip(r["checked_names"], r["groups"]):
            g = next((j for j, gn in enumerate(gold) if hit(n, gn)), None)
            for b in grp:
                who[b] = g
        right = [((who.get(b) in o) if o else (b not in who)) for b, _, o in s.bands]
        out["bands_right"] = statistics.fmean(right)
        out["partition_right"] = all(right)
    out["model_stop_right"] = r["model_stop"] and len(r["model_names"]) == len(gold)
    return out


# ── the runs ─────────────────────────────────────────────────────────
def items_for(args):
    sets = set(args.sets.split(","))
    items = ps.build(sets, args.records, args.realmix, seed=args.seed, scale=args.scale, floor=args.floor, libs_all=args.libs_all,
                     minor_floor=getattr(args, "minor_floor", None), pairs_file=getattr(args, "pairs_file", None))  # fmt: skip
    return items + (base_items(args.records) if "base" in sets else [])


def base_items(records: str) -> list[dict]:
    """(2026-11-04, the operator: "These numbers look a bit different than the 1666 mineral base") every species of the
    draw pool -- trained, not val, with a canonical spectrum: probe_steps.build's train_names -- once, as the clean
    single (its six strongest canonical bands, rel shown); no seed draws it."""
    import corpus_xml_variation as cv

    trained, _, _ = ps.pl.load(records)
    canon, _, _ = cv.load_spectra()
    out = []
    for r in sorted((r for r in trained if not cx.is_val(f"xml:{r.species}") and r.species in canon), key=lambda r: r.species):
        top6 = x2.sv.strongest(canon[r.species], 6)
        s = ps.px._sample(top6, [frozenset({0})] * len(top6), [(r.species, cx.record_elements(r))], rel=True, kind="single")
        out.append({"cond": "base", "sub": "exact·k6·rel", "gold": [r.species], "sample": s})
    return out


def meta(it: dict) -> dict:
    return {k: v for k, v in it.items() if k not in ("sample", "no_owners", "paper_bands", "floor", "canon")}


def twinnable(it: dict) -> bool:
    """A Raman-only sample of the probe sets (not a twin already, not LIBS alone, not a paper's mixture)."""
    s = it["sample"]
    return bool(s.bands) and not s.libs and not it.get("no_owners") and it["cond"] != "realmix"  # the floor drops no_owners


def twinnable_row(r: dict) -> bool:
    """twinnable() read off a chain row: the sets that carry LIBS are these subs, the papers' are realmix."""
    return r["cond"] != "realmix" and r.get("sub") not in ("raman+libs", "both", "libs")


def libs_twins(items: list[dict], by: dict) -> list[dict]:
    """Each twinnable sample again with the LIBS lines of the formulas of the phases it was built from at cx.LIBS_T
    (probe_steps.build's mixture twin: a two-phase draw's both species, the floor notwithstanding), in order."""
    out = []
    for it in items:
        if not twinnable(it):
            continue
        s = it["sample"]
        names = [it["a"], it["b"]] if it.get("a") and 0 < (it.get("share") or 0) < 1 else [n for n, _ in s.phases]
        libs = (list(cr._peaks_at("".join(by[n].formula for n in names), cx.LIBS_T)), cx.LIBS_T)
        out.append({**it, "sample": dataclasses.replace(s, libs=libs), "libs_twin": True})
    return out


def run_shapes(args, gen, refs) -> list[dict]:
    by, every, canon, sets = refs
    items = [it for it in items_for(args) if it["sample"].bands or it["sample"].libs]
    rows = []
    obs = [it for it in items if it["cond"] != "lookup"]
    # the read
    rd = [it for it in obs if it["sample"].libs]
    for it, g in zip(rd, gen([read_prompt(it["sample"]) for it in rd], "read")):
        gold = x4.elements_of(it["sample"])
        rows.append({**meta(it), "step": "read", "gold": gold, "out": ps.parse_elements(clean(g)), "ok": ps.parse_elements(clean(g)) == gold})
    # the slots on gold prefixes, and the stop after the gold names
    jobs = []
    for it in obs:
        s = it["sample"]
        if not s.bands or it.get("no_owners"):
            continue
        order = gold_order(s)
        for k in range(len(order) + 1):
            jobs.append((it, order[:k]))
    for (it, pre), g in zip(jobs, gen([slot_prompt(it["sample"], pre) for it, pre in jobs], "slot")):
        a = parse_slot(g)
        n = len(it["sample"].phases)
        rows.append({**meta(it), "step": "slot", "k": len(pre) + 1, "n": n, "gold_stop": len(pre) == n, "answer": a, "said_stop": a == STOP,
                     "repeat": any(hit(a, p) for p in pre), "ok": slot_right(it["sample"], pre, a)})  # fmt: skip
    # the clean key and recall (the T group)
    lk = [it for it in items if it["cond"] == "lookup"]
    for it, g, rc in zip(lk, gen([slot_prompt(it["sample"], []) for it in lk], "slot"), gen([recall_prompt(it["gold"][0], it["sample"].grid) for it in lk], "recall")):
        rows.append({**meta(it), "step": "clean_key", "answer": parse_slot(g), "ok": hit(parse_slot(g), it["gold"][0])})
        rows.append({**meta(it), "step": "recall", "written": parse_bands(rc), "ok": recall_ok(parse_bands(rc), it["canon"])})
    # bands -> elements on every observed block
    be = [it for it in obs if it["sample"].bands and all(e for _, e in it["sample"].phases)]
    for it, g in zip(be, gen([b2e_prompt(it["sample"]) for it in be], "b2e")):
        gold = x4.elements_of(it["sample"])
        rows.append({**meta(it), "step": "b2e", "gold": gold, "out": ps.parse_elements(clean(g)), "ok": ps.parse_elements(clean(g)) == gold})
    # elements -> bands (the T group's species; right against any species with the set)
    for it, g in zip(lk, gen([e2b_prompt(cx.record_elements(by[it["gold"][0]]), 1) for it in lk], "e2b")):
        sp = it["gold"][0]
        es = cx.record_elements(by[sp])
        w = parse_bands(g)
        rows.append({**meta(it), "step": "e2b", "elements": es, "shared_by": len(sets[es]), "written": w, "own_ok": recall_ok(w, canon_list(canon, sp)),
                     "ok": any(recall_ok(w, canon_list(canon, o)) for o in sets[es])})  # fmt: skip
    rows += run_facts(args, gen, refs)
    rows += run_lines(gen)
    return rows


def run_facts(args, gen, refs) -> list[dict]:
    import probe_formula_elements as pfe
    import probe_fact as pf

    by, every, canon, sets = refs
    jobs = pfe.jobs()
    rows = []
    real = [j for j in jobs if j["group"] != "substituted"]
    for j, g in zip(jobs, gen([fact_prompt("formula", "elements", j["formula"]) for j in jobs], "elements")):
        out = ps.parse_elements(clean(g))
        rows.append({"step": "formula_elements", "group": j["group"], "species": j.get("species"), "gold": j["gold"], "out": out, "ok": out == j["gold"],
                     "wrote_original": out == j.get("original")})  # fmt: skip
    for ask in ("formula", "elements"):
        P = [fact_prompt("species", ask, j["species"]) for j in real]
        for j, g in zip(real, gen(P, ask)):
            rec = every[j["species"]]
            if ask == "formula":
                out = ps.parse_name(clean(g))
                ok = pf.norm_formula(out) == pf.norm_formula(rec.formula)
            else:
                out = ps.parse_elements(clean(g))
                ok = out == cx.record_elements(rec)
            rows.append({"step": f"species_{ask}", "group": j["group"], "species": j["species"], "out": out, "ok": ok})
    return rows


def run_lines(gen) -> list[dict]:
    els = sorted({e for es in x7.SPECIES_ELEMENTS.values() for e in es.split()})
    jobs = []
    for el in els:
        for t in LINE_TEMPERATURES:
            try:
                gold = x7.lines_text(el, t)
            except (KeyError, ValueError, ZeroDivisionError):
                continue
            if gold:
                jobs.append((el, t, gold))
    rows = []
    for (el, t, gold), g in zip(jobs, gen([lines_prompt(el, t) for el, t, _ in jobs], "lines")):
        gl, ol = parse_lines(gold), parse_lines(g)
        pos_ok = sorted(p for p, _ in ol) == sorted(p for p, _ in gl)
        rows.append({"step": "lines", "element": el, "temperature": t, "ok": clean(g).split("</libs>")[0] == gold, "positions_ok": pos_ok,
                     "near": sum(any(abs(p - q) <= 0.05 for q, _ in ol) for p, _ in gl) / len(gl)})  # fmt: skip
    return rows


def run_plus(args, gen, refs) -> list[dict]:
    by, every, canon, sets = refs
    items = items_for(args)
    rows = []
    # the slot with the element line (the LIBS twins / modality both): slot 1 and slot 2 given the gold first, with and without
    tw = [it for it in items if it["sample"].libs and it["sample"].bands and not it.get("no_owners")]
    jobs = []
    for it in tw:
        order = gold_order(it["sample"])
        for k in range(min(2, len(order) + 1)):
            jobs.append((it, order[:k]))
    E = [x4.elements_of(it["sample"]) for it, _ in jobs]
    with_el = gen([slot_ctx_prompt(it["sample"], e, pre) for (it, pre), e in zip(jobs, E)], "slot")
    without = gen([slot_prompt(it["sample"], pre) for it, pre in jobs], "slot")
    for (it, pre), a, b in zip(jobs, with_el, without):
        rows.append({**meta(it), "step": "plus_slot_elements", "k": len(pre) + 1, "ok": slot_right(it["sample"], pre, parse_slot(a)),
                     "ok_without": slot_right(it["sample"], pre, parse_slot(b)), "answer": parse_slot(a)})  # fmt: skip
    # lines -> species (LIBS-only)
    lo = [it for it in items if it["sample"].libs and not it["sample"].bands]
    for it, g in zip(lo, gen([libs_slot_prompt(it["sample"]) for it in lo], "slot")):
        rows.append({**meta(it), "step": "plus_lines_species", "answer": parse_slot(g), "ok": hit(parse_slot(g), it["gold"][0])})
    # elements -> species, and the triad, on the trained species
    rng = random.Random(args.seed or 0)
    sp = rng.sample(sorted(n for n in by if n in canon and not cx.is_val(f"xml:{n}")), min(400, len(by)))
    for n, g in zip(sp, gen([species_from_elements_prompt(cx.record_elements(by[n])) for n in sp], "species")):
        a = ps.parse_name(clean(g))
        es = cx.record_elements(by[n])
        rows.append({"step": "plus_elements_species", "species": n, "answer": a, "ok": hit(a, n), "set_ok": any(hit(a, o) for o in sets[es]), "shared_by": len(sets[es])})
    for blank, step in (("elements", "elements"), ("formula", "formula"), ("species", "species")):
        P = [x4.prompt(x5.fact_parts(n, by[n].formula, cx.record_elements(by[n]), blank)[0]) for n in sp]
        for n, g in zip(sp, gen(P, step)):
            if blank == "elements":
                ok = ps.parse_elements(clean(g)) == cx.record_elements(by[n])
            elif blank == "formula":
                import probe_fact as pf

                ok = pf.norm_formula(ps.parse_name(clean(g))) == pf.norm_formula(by[n].formula)
            else:
                ok = hit(ps.parse_name(clean(g)), n)
            rows.append({"step": f"plus_triad_{blank}", "species": n, "ok": ok, "out": clean(g)[:80]})
    # xml5's count and first fill on the two-phase mixtures
    two = [it for it in items if it["cond"] in ("mixture", "sortmix") and len(it["sample"].phases) == 2 and not it["sample"].libs]
    for it, g in zip(two, gen([x4.prompt(x4.count_parts(x4.raw_block(it["sample"].grid, [(b, r) for b, r, _ in it["sample"].bands], it["sample"].show_rel)))
                               for it in two], "count")):  # fmt: skip
        rows.append({**meta(it), "step": "plus_count", "count": ps.parse_count(clean(g)), "ok": ps.parse_count(clean(g)) == 2})
    fills = []
    for it in two:
        s = it["sample"]
        _, F, _ = x4.steps(s)
        num, remaining, target = F[0]
        fills.append((it, x4.prompt(x4.fill_parts(x4.raw_block(s.grid, remaining, s.show_rel), num)), sorted(b for b, _ in target), remaining))
    for (it, p, gold, remaining), g in zip(fills, gen([p for _, p, _, _ in fills], "fill")):
        got = sorted(b for b, _ in ps.parse_fill(clean(g), remaining))
        rows.append({**meta(it), "step": "plus_fill", "ok": got == gold})
    return rows


def set_recall_form(form: str, refs, stage1_docs: str = STAGE1_DOCS) -> None:
    """The chain's recall source for this run: the format's own row, stage 1's reference frames (loaded from the
    trained documents), or the reference layer's canonical lists."""
    global RECALL_FORM, S1_PROMPTS, CANON
    if form not in RECALL_FORMS:
        raise ValueError(f"recall form {form!r} is not one of {RECALL_FORMS}")
    RECALL_FORM = form
    CANON = refs[2]
    if form == "s1prose":
        S1_PROMPTS = s1_recall_prompts(stage1_docs)
        if len(S1_PROMPTS) < 1000:
            raise SystemExit(f"{stage1_docs}: only {len(S1_PROMPTS)} species have a trained statement frame; expected the canonical pool")
        print(f"[recall s1prose] {len(S1_PROMPTS)} species' trained frames from {stage1_docs}", flush=True)


def run_assign(args, gen, refs) -> list[dict]:
    """§31: the assign row on gold prefixes -- for each sample and each gold phase k (slot order), the remainder after
    the earlier gold phases' bands, the gold names declared up to k, the elements line the gold set when the sample has
    LIBS; the model's mask against the owners, per band and whole, beside the all-ones baseline."""
    items = [it for it in items_for(args) if it["cond"] != "lookup" and it["sample"].bands and not it.get("no_owners")]
    jobs = []
    for it in items:
        s = it["sample"]
        order = gold_order(s)
        idx = [next(i for i, (n, _) in enumerate(s.phases) if n == g) for g in order]
        remaining = sorted(s.bands, key=lambda x: x[0])
        el = x4.elements_of(s) if s.libs else None
        for k, pi in enumerate(idx):
            gold = [1 if pi in o else 0 for _, _, o in remaining]
            if not any(gold):
                continue
            jobs.append((it, k, order[: k + 1], gold, [b for b, _, _ in remaining], assign_prompt9(s, order, k, remaining, el)))
            remaining = [(b, r, o) for b, r, o in remaining if pi not in o]
    rows = []
    for (it, k, names, gold, positions, p), g in zip(jobs, gen([j[-1] for j in jobs], "assign")):
        pred, extra = parse_assign(g, positions)
        rows.append({**meta(it), "step": "assign", "k": k, "names": names, "gold_n": len(it["sample"].phases), "libs": bool(it["sample"].libs),
                     "gold_mask": gold, "pred_mask": pred, "output": clean(g)[:80 if ASSIGN_FORM == "mask" else 400], "assign_form": ASSIGN_FORM,
                     **extra, **score_mask(pred, gold)})  # fmt: skip
    return rows


def run_chain(args, gen, refs, trace=None) -> list[dict]:
    items = [it for it in items_for(args) if it["cond"] != "lookup" and it["sample"].bands]
    if getattr(args, "libs_twins", False):
        items = libs_twins(items, refs[0])
    fmt = FORMATS[args.format]()
    set_recall_form(getattr(args, "recall_form", None) or "own", refs, getattr(args, "stage1_docs", None) or STAGE1_DOCS)
    res = drive_assign(gen, items, fmt, trace) if getattr(args, "assign", "none") == "model" else drive(gen, items, fmt, trace)
    if args.format == "xml7":
        chain_extras(gen, items, res, trace)
    rows = []
    for it, r in zip(items, res):
        keep = {k: v for k, v in r.items() if k not in ("model_live",)}
        rows.append({**meta(it), "step": "chain", "format": args.format, "recall_form": "assign" if getattr(args, "assign", "none") == "model" else RECALL_FORM,
                     "gold_n": len(it["sample"].phases), **keep,
                     **score_chain(it, r)})  # fmt: skip
    return rows


ROUTE_CONDS = ("single", "impsingle", "real", "modality", "base")


def route_slot_prompt(written: str, grid: int) -> str:
    """Slot 1 on the bands the model wrote for an element set (e2b's answer, verbatim, as the block)."""
    return fim(x7.doc(x6.phases_text(["?"], 0), f'<raman resolution_cm1="{grid}">{written}</raman>'))


def run_libsroute(args, gen, refs) -> list[dict]:
    """LIBS through the trained shapes, composed in code, on the single-phase LIBS twins: read -> elements -> e2b ->
    slot 1 on the written bands; the name kept when its recall claims the block (FLOOR bands, or all of a shorter
    block) and its species -> elements equals the read."""
    obs = [it for it in items_for(args) if it["cond"] != "lookup" and it["sample"].bands]
    items = [it for it in libs_twins(obs, refs[0]) if it["cond"] in ROUTE_CONDS]
    S = [it["sample"] for it in items]
    E = [ps.parse_elements(clean(g)) for g in gen([read_prompt(s) for s in S], "read")]
    W = [clean(g).split("</raman>", 1)[0] for g in gen([e2b_prompt(e, s.grid) for e, s in zip(E, S)], "e2b")]
    named = [n if n != STOP else "" for n in (parse_slot(g) for g in gen([route_slot_prompt(w, s.grid) for w, s in zip(W, S)], "slot"))]
    need = sorted({(s.grid, n) for s, n in zip(S, named) if n})
    rec = dict(zip(need, (parse_bands(g) for g in gen([recall_prompt(n, g) for g, n in need], "recall"))))
    names = sorted({n for _, n in need})
    el = dict(zip(names, (ps.parse_elements(clean(g)) for g in gen([fact_prompt("species", "elements", n) for n in names], "elements"))))
    rows = []
    for it, s, e, w, n in zip(items, S, E, W, named):
        bands = [b for b, _, _ in s.bands]
        c = claim(rec.get((s.grid, n), []), bands, set(), s.grid) if n else []
        g_rec, g_el = bool(n) and len(c) >= min(FLOOR, len(bands)), bool(n) and el.get(n) == e
        rows.append({**meta(it), "step": "libsroute", "read": e, "read_ok": e == x4.elements_of(s), "written": parse_bands(w), "name": n,
                     "right": bool(n) and hit(n, it["gold"][0]), "claimed": len(c), "gate_recall": g_rec, "gate_elements": g_el,
                     "accepted": g_rec and g_el})  # fmt: skip
    return rows


def run(args) -> int:
    global LIBS_AT, ELEMENTS_AT, GATE_MODEL_NAMES, FORMAT, REMAINDER_ELEMENTS, ASSIGN_NAMES, ASSIGN_MIN, ASSIGN_FORM, CHECK, CHECK_GATE, CHECK_TRIES
    CHECK, CHECK_GATE, CHECK_TRIES = getattr(args, "check", None) or None, getattr(args, "check_gate", "any") or "any", int(getattr(args, "check_tries", 7))
    LIBS_AT, ELEMENTS_AT = getattr(args, "libs_at", None), getattr(args, "elements_at", None)
    GATE_MODEL_NAMES = bool(getattr(args, "gate_model_names", False))
    ASSIGN_NAMES = getattr(args, "assign_names", "declared") or "declared"
    ASSIGN_FORM = getattr(args, "assign_form", "mask") or "mask"
    MAX_NEW["assign"] = 256 if ASSIGN_FORM == "bands" else 64  # 16 written bands of four digits run ~160 tokens; a mask ~32
    ASSIGN_MIN = getattr(args, "minor_floor", None) or FLOOR  # a later phase holds the sets' own minor floor (the first phase's 4 is the floor's primary rule)
    FORMAT = "xml8" if args.format == "xml8" else "xml7"
    REMAINDER_ELEMENTS = {"none": None}.get(getattr(args, "remainder_elements", "left"), getattr(args, "remainder_elements", "left"))
    refs = load_refs(args.records)
    import registry

    if args.backend == "q8":
        import quantize_q8 as q8

        gguf = q8.gguf_path(registry.resolve(registry.load(), args.model))
        backend = Server(str(gguf), args.device, args.port, log=args.server_log)
    else:
        backend = HF(registry.resolve(registry.load(), args.model), args.device)
    gen = make_gen(backend)
    t0 = time.time()
    try:
        rows = {"shapes": run_shapes, "plus": run_plus, "chain": run_chain, "libsroute": run_libsroute, "assign": run_assign}[args.mode](args, gen, refs)
    finally:
        backend.close()
    for r in rows:
        r.update({"model": args.label, "mode": args.mode, "seed": args.seed, "backend": args.backend, "libs_at": LIBS_AT, "elements_at": ELEMENTS_AT,
                  "minor_floor": getattr(args, "minor_floor", None), "gate_model_names": GATE_MODEL_NAMES, "assign": getattr(args, "assign", "none"), "assign_names": ASSIGN_NAMES, "assign_min": ASSIGN_MIN, "assign_form": ASSIGN_FORM,
                  **({"check": CHECK, "check_gate": CHECK_GATE, "check_tries": CHECK_TRIES} if CHECK else {})})  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=list) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}; calls {dict(gen.calls)}", flush=True)
    return 0


# ── report ───────────────────────────────────────────────────────────
def _m(xs) -> float:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def _pct(xs) -> str:
    xs = list(xs)
    return f"{100 * _m(xs):.1f} (n={len(xs)})" if xs else "–"


def _set(r: dict) -> str:
    share = r.get("share")
    minor = f" · {min(share, 1 - share):.2f}" if share is not None and 0 < share < 1 else ""
    return f"{r.get('cond', '')} · {r.get('sub', '')}{minor}"


def report_assign(rows: list[dict]) -> str:
    """The assign readout by model and set: rows, parsed %, per-band accuracy, the whole mask exact %, the all-ones
    baseline's per-band accuracy, precision / recall of the 1s; the two-phase sets by slot."""
    by: dict = collections.defaultdict(list)
    for r in rows:
        by[(r["model"], _set(r), r["k"] + 1 if r["gold_n"] >= 2 else 0)].append(r)
    L = ["| model | set | slot | n | parsed | band acc | mask exact | all-ones acc | precision | recall |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (m, st, slot), rs in sorted(by.items()):
        L.append(f"| {m} | {st} | {slot or '-'} | {len(rs)} | {_pct(r['parsed'] for r in rs)} | {_pct(r['band_acc'] for r in rs)} | {_pct(r['exact'] for r in rs)} | "
                 f"{_pct(r['all_ones_acc'] for r in rs)} | {_pct(r['precision'] for r in rs)} | {_pct(r['recall'] for r in rs)} |")
    written = [r for r in rows if "n_written" in r]
    if written:  # §31b: what the written form adds -- bands not in the block, repeats, order, the line complete
        L += ["", "The bands written out (xml10): per model, the written bands a row against the gold's, the share of written bands not in the block, rows with a repeat, rows in block order, rows complete (ending on a whole band, not cut at the cap).", "",
              "| model | rows | written a row | gold a row | stray (of written) | rows with a repeat | in order | complete |", "|---|---|---|---|---|---|---|---|"]
        for m in sorted({r["model"] for r in written}):
            rs = [r for r in written if r["model"] == m]
            nw = sum(r["n_written"] for r in rs)
            L.append(f"| {m} | {len(rs)} | {_m([r['n_written'] for r in rs]):.2f} | {_m([r['gold_ones'] for r in rs]):.2f} | {100 * sum(r['stray'] for r in rs) / max(1, nw):.1f} | "
                     f"{_pct(r['repeats'] > 0 for r in rs)} | {_pct(r['in_order'] for r in rs)} | {_pct(r['complete'] for r in rs)} |")
    return "\n".join(L)


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    if rows and rows[0].get("step") == "assign":
        return report_assign(rows)
    L = ["### The xml7 probe (`probe_xml7.py`)", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == m]
        L += [f"#### {m}", ""]
        sh = [r for r in R if r["mode"] == "shapes"]
        if sh:
            L += ["**The trained shapes on gold inputs.**", "", "| shape | set | right, % |", "|---|---|---|"]
            for step, title in (("read", "lines -> elements"), ("b2e", "bands -> elements")):
                by = collections.defaultdict(list)
                for r in sh:
                    if r["step"] == step:
                        by[_set(r)].append(r["ok"])
                for k in sorted(by):
                    L.append(f"| {title} | {k} | {_pct(by[k])} |")
            sl = [r for r in sh if r["step"] == "slot"]
            for lab, sel in (("slot 1 (bands -> species)", lambda r: r["k"] == 1), ("slot 2 given the gold first", lambda r: r["k"] == 2 and not r["gold_stop"]),
                             ("slot 3 given two", lambda r: r["k"] == 3 and not r["gold_stop"]), ("the stop after the gold names", lambda r: r["gold_stop"])):  # fmt: skip
                by = collections.defaultdict(list)
                for r in sl:
                    if sel(r):
                        by[_set(r)].append(r["ok"])
                for k in sorted(by):
                    L.append(f"| {lab} | {k} | {_pct(by[k])} |")
            early = [r for r in sl if not r["gold_stop"] and r["k"] >= 2]
            rep = [r for r in sl if not r["gold_stop"] and r["k"] >= 2]
            L.append(f"| a later slot answered with the stop (early stop) | every set | {_pct(r['said_stop'] for r in early)} |")
            L.append(f"| a later slot repeating an earlier name | every set | {_pct(r['repeat'] for r in rep)} |")
            for step, title in (("clean_key", "the clean key (T group, k6)"), ("recall", "species -> bands (T group)")):
                L.append(f"| {title} | lookup | {_pct(r['ok'] for r in sh if r['step'] == step)} |")
            e2b = [r for r in sh if r["step"] == "e2b"]
            if e2b:
                L.append(f"| elements -> bands, any species with the set | T group | {_pct(r['ok'] for r in e2b)} |")
                L.append(f"| elements -> bands, the species itself | T group | {_pct(r['own_ok'] for r in e2b)} |")
                L.append(f"| elements -> bands, a set of one species | T group | {_pct(r['ok'] for r in e2b if r['shared_by'] == 1)} |")
            for step, title in (("species_formula", "species -> formula"), ("species_elements", "species -> elements"), ("formula_elements", "formula -> elements")):
                for g in ("trained", "val", "untouched", "substituted"):
                    xs = [r["ok"] for r in sh if r["step"] == step and r["group"] == g]
                    if xs:
                        L.append(f"| {title} | {g} | {_pct(xs)} |")
            ln = [r for r in sh if r["step"] == "lines"]
            if ln:
                L.append(f"| element -> lines, the block exact | 67 elements x 9 temperatures | {_pct(r['ok'] for r in ln)} |")
                L.append(f"| element -> lines, the four positions exact | | {_pct(r['positions_ok'] for r in ln)} |")
                L.append(f"| element -> lines, a reference line within 0.05 nm | | {_pct(r['near'] for r in ln)} |")
            L.append("")
        pl_ = [r for r in R if r["mode"] == "plus"]
        if pl_:
            L += ['**The "+" asks (no xml7 row trains them).**', "", "| ask | set | right, % | the trained shape without the +, % |", "|---|---|---|---|"]
            by = collections.defaultdict(list)
            for r in pl_:
                if r["step"] == "plus_slot_elements":
                    by[(r["k"], _set(r))].append(r)
            for (k, s), rs in sorted(by.items()):
                L.append(f"| slot {k} with the element line | {s} | {_pct(r['ok'] for r in rs)} | {_pct(r['ok_without'] for r in rs)} |")
            for step, title in (("plus_lines_species", "lines -> species (LIBS alone)"), ("plus_elements_species", "elements -> species (the species itself)"),
                                ("plus_triad_elements", "triad: species + formula -> elements"), ("plus_triad_formula", "triad: species + elements -> formula"),
                                ("plus_triad_species", "triad: formula + elements -> species"), ("plus_count", "xml5's count, two-phase mixtures"),
                                ("plus_fill", "xml5's first fill, two-phase mixtures")):  # fmt: skip
                xs = [r["ok"] for r in pl_ if r["step"] == step]
                if xs:
                    L.append(f"| {title} | | {_pct(xs)} | |")
            es = [r for r in pl_ if r["step"] == "plus_elements_species"]
            if es:
                L.append(f"| elements -> species (a species with that set) | | {_pct(r['set_ok'] for r in es)} | |")
            L.append("")
        ch = [r for r in R if r["mode"] == "chain"]
        if ch:
            fmt = ch[0].get("format", "xml7")
            L += [f"**The chain ({fmt}): the model alone / with the checks.**", "",
                  "| set | n | first right | every phase named | exact set | count right (model) | bands right | partition right | stop confirmed |",
                  "|---|---|---|---|---|---|---|---|---|"]
            by = collections.defaultdict(list)
            for r in ch:
                by[_set(r)].append(r)
            for k in sorted(by):
                rs = by[k]
                L.append(f"| {k} | {len(rs)} | {100 * _m(r['model_first_ok'] for r in rs):.1f} / {100 * _m(r['checked_first_ok'] for r in rs):.1f} | "
                         f"{100 * _m(r['model_every'] for r in rs):.1f} / {100 * _m(r['checked_every'] for r in rs):.1f} | "
                         f"{100 * _m(r['model_exact_set'] for r in rs):.1f} / {100 * _m(r['checked_exact_set'] for r in rs):.1f} | "
                         f"{100 * _m(r['model_n_named'] == r['gold_n'] for r in rs):.1f} | {100 * _m(r.get('bands_right') for r in rs):.1f} | "
                         f"{100 * _m(r.get('partition_right') for r in rs):.1f} | {100 * _m(r.get('confirm') for r in rs):.1f} |")  # fmt: skip
            two = [r for r in ch if r["gold_n"] == 2]
            if two:
                L.append(f"| **every two-phase sample** | {len(two)} | {100 * _m(r['model_first_ok'] for r in two):.1f} / {100 * _m(r['checked_first_ok'] for r in two):.1f} | "
                         f"{100 * _m(r['model_every'] for r in two):.1f} / {100 * _m(r['checked_every'] for r in two):.1f} | "
                         f"{100 * _m(r['model_exact_set'] for r in two):.1f} / {100 * _m(r['checked_exact_set'] for r in two):.1f} | "
                         f"{100 * _m(r['model_n_named'] == r['gold_n'] for r in two):.1f} | {100 * _m(r.get('bands_right') for r in two):.1f} | "
                         f"{100 * _m(r.get('partition_right') for r in two):.1f} | {100 * _m(r.get('confirm') for r in two):.1f} |")  # fmt: skip
            L.append("")
    return "\n".join(L)


def pair_twins(raman_path: str, twin_path: str) -> list[tuple[dict, dict]]:
    """A seed's Raman-only chain rows paired in order with the same seed's --libs-twins rows (chain or libsroute)."""
    R = [r for r in map(json.loads, open(raman_path)) if r.get("step") == "chain" and twinnable_row(r)]
    T = [r for r in map(json.loads, open(twin_path)) if r.get("step") in ("chain", "libsroute")]
    if T and T[0]["step"] == "libsroute":
        R = [r for r in R if r["cond"] in ROUTE_CONDS]
    same = lambda a, b: all(a.get(k) == b.get(k) for k in ("cond", "sub", "gold", "a", "b", "share"))  # noqa: E731
    if len(R) != len(T) or not all(same(a, b) for a, b in zip(R, T)):
        raise SystemExit(f"{twin_path} does not pair with {raman_path} ({len(T)} against {len(R)} rows)")
    return list(zip(R, T))


def libs_recovery(raman: list[str], twin: list[str]) -> str:
    """The Raman-only misses and whether LIBS recovers them, by set: a chain twin recovers a miss when it is right
    (every phase named with the checks; the first name), loses a hit when it is not; a libsroute row recovers a miss
    when its accepted name is right (and is a false accept on a hit when its accepted name is wrong)."""
    pairs = [p for rp, tp in zip(raman, twin) for p in pair_twins(rp, tp)]
    route = bool(pairs) and pairs[0][1]["step"] == "libsroute"
    by = collections.defaultdict(list)
    for a, b in pairs:
        by[_set(a)].append((a, b))
        by["**single-phase**" if a["gold_n"] == 1 else "**two-phase**"].append((a, b))
    pc = lambda n, d: f"{n} ({100 * n / d:.1f} %)" if d else "–"  # noqa: E731
    if route:
        L = ["| set | Raman-only misses | the route names it right | accepted | recovered (accepted, right) | accepted, wrong | false accepts on hits |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
        for k in sorted(by, key=lambda k: (k.startswith("**"), k)):
            miss = [b for a, b in by[k] if not a["checked_every"]]
            hits = [b for a, b in by[k] if a["checked_every"]]
            L.append(f"| {k} | {len(miss)} | {pc(sum(b['right'] for b in miss), len(miss))} | {pc(sum(b['accepted'] for b in miss), len(miss))} | "
                     f"{pc(sum(b['accepted'] and b['right'] for b in miss), len(miss))} | {pc(sum(b['accepted'] and not b['right'] for b in miss), len(miss))} | "
                     f"{pc(sum(b['accepted'] and not b['right'] for b in hits), len(hits))} |")  # fmt: skip
        return "\n".join(L)
    L = ["| set | Raman-only misses (every phase, checks) | recovered with LIBS | hits lost | first-name misses | recovered | hits lost |",
         "|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in sorted(by, key=lambda k: (k.startswith("**"), k)):
        cells = []
        for m in ("checked_every", "checked_first_ok"):
            miss = [b for a, b in by[k] if not a[m]]
            hits = [b for a, b in by[k] if a[m]]
            cells += [str(len(miss)), pc(sum(bool(b[m]) for b in miss), len(miss)), pc(sum(not b[m] for b in hits), len(hits))]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="a registry name")
    ap.add_argument("--label", default="")
    ap.add_argument("--mode", choices=("shapes", "plus", "chain", "libsroute", "assign"), default="shapes")
    ap.add_argument("--assign", choices=("none", "model"), default="none", help="§31 chain: the model's own assign row partitions the block (model) instead of the recall check")
    ap.add_argument("--assign-form", choices=("mask", "bands"), default="mask", help="§31b: the assign row's completion -- the 0 / 1 mask (xml9, p31) or the bands written out (xml10, p31b)")
    ap.add_argument("--assign-names", choices=("declared", "fresh"), default="declared", help="§31a assign chain: later names asked with the earlier names declared over the remainder (the ruled form), or as slot 1 on the remainder (fresh; kept when its assignment marks FLOOR bands)")
    ap.add_argument("--format", choices=sorted(FORMATS), default="xml7", help="the prompts' format: xml7, xml8 (§30: the elements line and the blank last), xml6 / xml5 (the chain's baselines)")
    ap.add_argument("--remainder-elements", choices=("left", "diff", "diff_fresh", "diff_beside", "read", "none"), default="left",
                    help="xml8's remainder slot: the unexplained elements, the line the model's own diff row writes (xml11; the assign chain; diff_fresh asks it with the last name alone), "
                         "the whole read, or none")
    ap.add_argument("--check", choices=("absent",), default=None, help="xml12 (§31n), the assign chain: every name the slot writes is read against the whole block with the absent row; "
                    "a name it objects to gives way to the first sampled name it does not object to")
    ap.add_argument("--check-gate", choices=("any", "two"), default="any", help="--check: the report objects when it lists anything, or two bands and more (an element always objects)")
    ap.add_argument("--check-tries", type=int, default=7, help="--check: the names sampled at temperature 1 after a name is objected to")
    ap.add_argument("--recall-form", choices=RECALL_FORMS, default="own", help="the chain's recall: the format's own row, stage 1's reference frame (s1prose), or the reference list in code (canon)")
    ap.add_argument("--stage1-docs", default=STAGE1_DOCS, help="s1prose: the stage-1 reference documents the frames are cut from")
    ap.add_argument("--backend", choices=("q8", "hf"), default="q8")
    ap.add_argument("--device", default="0", help="the GPU index (q8) or cuda:N (hf)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--sets", default="single,impsingle,mixture,sortmix,real,realmix,modality,lookup")
    ap.add_argument("--records", default=ps.pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--minor-floor", type=int, default=None, help="§28e's corrected floor on the sets: the primary 4, later phases this many own bands, a mixture under it dropped")
    ap.add_argument("--libs-all", action="store_true", help="every two-phase mixture's raman+libs twin (probe_steps.build)")
    ap.add_argument("--pairs-file", default=None, help="§31d: a designed pair list {\"pairs\": [[a, b, group], ...]} for the mixture / sortmix sets in place of the drawn pairs")
    ap.add_argument("--gate-model-names", action="store_true", help="the chain: the model's own later names face the remainder's 4-claim gate (dropped and their bands freed)")
    ap.add_argument("--libs-twins", action="store_true", help="every Raman-only sample with its phases' LIBS lines (chain / libsroute)")
    ap.add_argument("--libs-at", choices=("before", "after"), default=None, help="the slot prompts show the LIBS block before the phases / after the Raman block")
    ap.add_argument("--elements-at", choices=("before", "after"), default=None, help="the slot prompts show the chain's read as an <elements> line before the phases / after the Raman block")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", nargs="*")
    ap.add_argument("--recovery", nargs="*", help="the Raman-only chain files, seed by seed (with --twins in the same order)")
    ap.add_argument("--twins", nargs="*", help="the --libs-twins files (chain or libsroute) for --recovery")
    a = ap.parse_args()
    if a.report:
        print(report(a.report))
        return 0
    if a.recovery:
        print(libs_recovery(a.recovery, a.twins or []))
        return 0
    a.label = a.label or a.model
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
