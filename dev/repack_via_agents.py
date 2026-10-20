#!/usr/bin/env python3
"""Repack pack_failed papers with an external model driven by sub-agents.

WHY (operator, 2026-09-04): 95 accepted papers sit pack_failed -- 91 from
the whole-document era (26 of them refused by the old doi|arxiv envelope
rule that identity tiers have since replaced) -- and the local seats are
saturated by the curation backlog. An API model (Claude Haiku, driven as
sub-agents) is a boost that costs no local decode. The MODEL is the only
thing that changes: windows, prompts, gates, merge, envelope and registry
fold are production's own functions, so a boosted pack is indistinguishable
from a local one except for its provenance.

THREE PHASES, files between them, because the agent runs outside Python:

  prepare  -> DIR/<key>/window_NN.json + window_NN.prompt.txt, DIR/jobs.json
              (production windows and the production pack prompt, rendered;
              prior_keys is not carried between windows -- each window is
              prompted as a first window)
  gate     <- the agent writes window_NN.answer.json and runs this: parse,
              canonicalise, repair_shapes, _run_pack_gates against THE WINDOW,
              verdict + feedback printed for the agent's one retry
  book     -> passed windows merge (merge_packs), face the whole-document
              gates, and are booked exactly as action_curate_book_result
              books a pack: envelope, required_fields_check, dataset file,
              fold_pack_into_registry (coinage guard included), papers-side
              record. Dry run by default.

    python dev/repack_via_agents.py prepare --out ~/tmp/repack_boost
    python dev/repack_via_agents.py gate --window W.json --answer A.json --attempt 1
    python dev/repack_via_agents.py book --in ~/tmp/repack_boost [--apply]

MISSED-WINDOW MODE (operator, 2026-10-20): the lingering PARTIAL packs -- booked
packs whose missed windows the local repack lane retired after its two repair
rounds -- get one more round from Sonnet sub-agents. The agents read the
window from a file and run the gate themselves, so a window costs one read
and one answer, not a tool-less `claude -p` call per attempt with the whole
prompt resent.

  prepare-missed  -> the windows `_repair_missed_windows` would attempt with
                     the round cap raised by one (--rounds-cap 3), cut from
                     the doc form the booked map matches, prompted as the
                     repair prompts them (the stored pack's keys as prior
                     keys). Long lines are wrapped in the .prompt.txt reading
                     copy only (HTML tables run to 136k characters on one
                     line); the gate and the book use the window's own text.
                     A paper whose booked map matches neither form is listed
                     as stale and left alone.
  gate            <- unchanged.
  book-missed     -> runs the production `_repair_missed_windows` per paper
                     with inference answered from the agents' gated answers
                     (ReplayEffects): the merge, the whole-document gates,
                     repair_rounds, provenance and the registry fold are
                     production's. Dry run by default (writes recorded, not
                     made).

    python dev/repack_via_agents.py prepare-missed --out ~/tmp/repair_windows_agents
    python dev/repack_via_agents.py book-missed --in ~/tmp/repair_windows_agents [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.actions import curation_actions as ca  # noqa: E402
from agent.actions import pack_windows as pw  # noqa: E402
from agent.actions.identifiers import envelope_identity  # noqa: E402
from agent.actions.pack_windows import (  # noqa: E402
    MergeReport,
    merge_packs,
    repair_shapes,
    window_sections,
)
from agent.actions.scholarly_actions import (  # noqa: E402
    DATABANK_PATH,
    _read_jsonl_records,
    append_records,
    read_databank,
)
from agent.effects.local import LocalEffects  # noqa: E402
from agent.effects.protocol import InferenceResult, WriteResult  # noqa: E402
from agent.llm_json import parse_llm_json  # noqa: E402
from bench_staged_pack import _doc_for  # noqa: E402

ROOT = os.path.expanduser("~/corpora/ouroboros-spectra")
BOOST_MODEL = "claude-haiku-4-5 (api boost via sub-agent)"
REPAIR_MODEL = "claude-sonnet-5-5 (sub-agent window repair)"
WINDOWS_PER_JOB = 3
JOB_TOKENS = 40_000  # missed mode: window text per sub-agent job
READ_WIDTH = 1000  # missed mode: reading-copy line width
_TAG_BREAK = re.compile(r"(?<=</tr>)|(?<=</td>)|(?<=</th>)|(?<=>)(?=<)")
_SPACE_BREAK = re.compile(r"(?<= )(?=\S)")


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:12]


async def prepare(a) -> int:
    fx = LocalEffects(a.root)
    bank = await read_databank(fx)
    keys = a.keys or sorted(
        k
        for k, r in bank.items()
        if r.get("review_status") == "accepted"
        and r.get("pack_status") == "pack_failed"
    )
    if a.limit:
        keys = keys[: a.limit]
    registry = await ca._load_registry(fx)
    target, cap = ca._pack_window_sizes()
    block = ca.format_key_registry(registry)
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    manifest = {}
    for key in keys:
        doc = _doc_for(a.root, key)
        if not doc:
            print(f"  skip {key}: no markdown")
            continue
        windows = window_sections(doc, target, cap)
        multi = len(windows) > 1
        d = os.path.join(a.out, key)
        os.makedirs(d, exist_ok=True)
        wpaths = []
        for w in windows:
            preface = (
                ca._PACK_PREFACE.format(
                    n=w.index + 1,
                    total=len(windows),
                    sections=w.section_count,
                    heading=w.first_heading,
                )
                if multi
                else ""
            )
            pack_prompt = await ca._render_prompt(
                "curator/pack_data",
                {"key_registry_block": block, "gate_feedback": ""},
            )
            prompt = preface + w.text + "\n\n---\n\n" + pack_prompt
            wp = os.path.join(d, f"window_{w.index:02d}.json")
            json.dump(
                {
                    "key": key,
                    "index": w.index,
                    "tokens": w.tokens,
                    "sections": w.section_count,
                    "oversize": w.oversize,
                    "first_heading": w.first_heading,
                    "text": w.text,
                },
                open(wp, "w", encoding="utf-8"),
                ensure_ascii=False,
            )
            open(
                os.path.join(d, f"window_{w.index:02d}.prompt.txt"),
                "w",
                encoding="utf-8",
            ).write(prompt)
            wpaths.append(wp)
        manifest[key] = {
            "windows": len(windows),
            "doc_sha": _sha(doc),
            "tokens": [w.tokens for w in windows],
            "language": bank[key].get("language"),
        }
        for i in range(0, len(wpaths), WINDOWS_PER_JOB):
            chunk = wpaths[i : i + WINDOWS_PER_JOB]
            jobs.append(
                {
                    "job": f"{key}#{i // WINDOWS_PER_JOB}",
                    "key": key,
                    "windows": [
                        {
                            "window": p,
                            "prompt": p.replace(".json", ".prompt.txt"),
                            "answer": p.replace(".json", ".answer.json"),
                        }
                        for p in chunk
                    ],
                }
            )
        print(
            f"  {key[:56]:<58} {len(windows):>2} windows  {sum(w.tokens for w in windows):>7,} tok"
        )
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    json.dump(jobs, open(os.path.join(a.out, "jobs.json"), "w"), indent=1)
    print(
        f"\n{len(manifest)} papers, {sum(m['windows'] for m in manifest.values())} windows, {len(jobs)} jobs -> {a.out}"
    )
    return 0


async def gate(a) -> int:
    fx = LocalEffects(a.root)
    registry = await ca._load_registry(fx)
    aliases = await ca.load_key_aliases(fx)
    w = json.load(open(a.window, encoding="utf-8"))
    raw = open(a.answer, encoding="utf-8").read() if os.path.exists(a.answer) else ""
    parsed = parse_llm_json(raw)
    data = parsed if isinstance(parsed, dict) and parsed else None
    repairs: list = []
    if data is not None:
        data = ca.canonicalize_pack_keys(data, aliases)
        data, repairs = repair_shapes(data, registry)
        gates = ca._run_pack_gates(
            data, w["text"], registry, decimal_comma=bool(w.get("decimal_comma"))
        )
    else:
        gates = {"passed": False, "feedback": "output was not a JSON object"}
    g = gates.get("grounding") or {}
    out = {
        "attempt": a.attempt,
        "passed": bool(gates["passed"]),
        "feedback": "" if gates["passed"] else str(gates.get("feedback") or ""),
        "grounding_rate": g.get("grounding_rate"),
        "numeric_leaves": g.get("numeric_leaves"),
        "data": data,
        "repairs": repairs[:25],
        "graded_at": datetime.now(timezone.utc).isoformat(),
    }
    json.dump(
        out,
        open(a.window.replace(".json", ".gate.json"), "w", encoding="utf-8"),
        ensure_ascii=False,
    )
    if gates["passed"]:
        print(
            f"PASSED window {w['index']} (grounding {g.get('grounding_rate')}, {g.get('numeric_leaves')} numeric values)"
        )
    else:
        print(
            f"FAILED window {w['index']} attempt {a.attempt}:\n{out['feedback'][:1500]}"
        )
    return 0


async def book(a) -> int:
    fx = LocalEffects(a.root)
    bank = await read_databank(fx)
    side = await _read_jsonl_records(fx, DATABANK_PATH)
    registry = await ca._load_registry(fx)
    manifest = json.load(open(os.path.join(a.inp, "manifest.json")))
    booked = failed = pending = 0
    rows = []
    for key, m in manifest.items():
        rec = bank.get(key) or {}
        if rec.get("review_status") != "accepted" or rec.get("pack_status") == "packed":
            print(
                f"  skip {key[:50]}: now {rec.get('review_status')}/{rec.get('pack_status')}"
            )
            continue
        d = os.path.join(a.inp, key)
        gfiles = sorted(glob.glob(os.path.join(d, "window_*.gate.json")))
        if len(gfiles) < m["windows"]:
            pending += 1
            print(f"  pending {key[:50]}: {len(gfiles)}/{m['windows']} windows graded")
            continue
        doc = _doc_for(a.root, key)
        if not doc or _sha(doc) != m["doc_sha"]:
            print(f"  skip {key[:50]}: document changed since prepare")
            continue
        outcomes, passed, attempts = [], [], 0
        for gf in gfiles:
            g = json.load(open(gf, encoding="utf-8"))
            wi = json.load(open(gf.replace(".gate.json", ".json"), encoding="utf-8"))
            attempts += int(g.get("attempt") or 1)
            outcomes.append(
                {
                    "window": wi["index"],
                    "tokens": wi["tokens"],
                    "sections": wi["sections"],
                    "oversize": wi["oversize"],
                    "passed": g["passed"],
                    "attempts": g.get("attempt"),
                    "grounding_rate": g.get("grounding_rate"),
                    "numeric_leaves": g.get("numeric_leaves"),
                    "feedback": (
                        "" if g["passed"] else str(g.get("feedback") or "")[:300]
                    ),
                }
            )
            if g["passed"] and g.get("data"):
                passed.append(g["data"])
        multi = m["windows"] > 1
        if not passed:
            failed += 1
            print(f"  FAILED {key[:50]}: no window passed ({m['windows']} windows)")
            continue
        report = MergeReport()
        merged = merge_packs(passed, report) if multi else passed[0]
        # The registry moves while a batch runs (this run: 5,802 -> 6,647
        # keys), so a key that was NEW at gate time may be registered with
        # another shape by book time. Re-run the production shape repair
        # against the registry the pack is actually folded into -- the same
        # step production applies before its gates -- then gate.
        merged, _repairs = repair_shapes(merged, registry)
        # A key whose TYPE the registry fixed differently while the batch ran
        # cannot be re-asked here as production would; dropping that one key
        # (recorded in pack_quality) beats losing the paper's other values.
        # Live: 3 of 95 papers, one key each (elements_identified,
        # microhardness_mpa, contract_number).
        dropped = []
        for mm in ca.registry_check(merged, registry).get("type_mismatches") or []:
            # NOT `key`: that is the paper key for the rest of this loop body.
            # Live 2026-09-04: shadowing it booked three packs under
            # "elements_identified" / "microhardness_mpa" / "contract_number".
            mkey = mm.get("key") if isinstance(mm, dict) else str(mm).split(" ")[0]
            if mkey in merged:
                dropped.append({"key": mkey, "reason": str(mm)[:160]})
                merged.pop(mkey, None)
        final = ca._run_pack_gates(merged, doc, registry)
        if not final["passed"]:
            failed += 1
            print(
                f"  FAILED {key[:50]}: merged pack failed whole-document gates: {final['feedback'][:120]}"
            )
            continue
        quality = {
            "grounding_rate": final["grounding"]["grounding_rate"],
            "numeric_leaves": final["grounding"]["numeric_leaves"],
            "ungrounded": final["grounding"]["ungrounded"],
            "new_keys": len(final["registry"]["new_keys"]),
            "reused_keys": len(final["registry"]["reused_keys"]),
            "near_duplicate_flags": final["near_dups"],
            "parse_attempts": attempts,
            "windows": m["windows"],
            "windows_passed": len(passed),
            "window_conflicts": report.conflicts[:25],
            "shape_repairs": _repairs[:25],
            "dropped_type_conflicts": dropped,
            "window_outcomes": outcomes,
            "pack_boost": BOOST_MODEL,
        }
        figtext_model = await ca._figtext_model(fx, key)
        envelope = {
            "paper_key": key,
            "title": rec.get("title", ""),
            "doi": rec.get("doi", ""),
            "arxiv_id": rec.get("arxiv_id", ""),
            **envelope_identity(rec),
            "license": rec.get("license", "") or "unknown",
            "year": rec.get("year", 0),
            "review": {"status": "accepted", "summary": rec.get("review_summary", "")},
            "data": merged,
            "provenance": {
                "model": BOOST_MODEL,
                "figtext_model": figtext_model,
                "packed_at": datetime.now(timezone.utc).isoformat(),
                "md_path": rec.get("md_path", ""),
            },
        }
        problems = ca.required_fields_check(envelope)
        if problems:
            failed += 1
            print(f"  FAILED {key[:50]}: envelope: {'; '.join(problems)}")
            continue
        print(
            f"  PACKED {key[:50]}: {len(merged)} keys, {quality['numeric_leaves']} values, "
            f"gr {quality['grounding_rate']}, new {quality['new_keys']} reused {quality['reused_keys']}, "
            f"windows {len(passed)}/{m['windows']}"
        )
        booked += 1
        if a.apply:
            dataset_path = f"{ca.DATASET_DIR}/{key}.json"
            await fx.write_file(
                dataset_path, json.dumps(envelope, indent=1, ensure_ascii=False)
            )
            coinage = await ca.fold_pack_into_registry(fx, registry, merged, key)
            row = dict(side.get(key) or rec)
            row["paper_key"] = key
            row["pack_status"] = "packed"
            row["dataset_path"] = dataset_path
            row["pack_quality"] = {**quality, **coinage}
            row["failure_reason"] = ""
            row["curation_method"] = f"claude-haiku-4-5-api+{figtext_model}"
            rows.append(row)
    if a.apply and rows:
        await append_records(fx, rows)
    print(
        f"\npacked {booked}, failed {failed}, pending {pending}"
        + ("" if a.apply else "  (dry run)")
    )
    return 0


def _wrap_for_reading(text: str, width: int = READ_WIDTH) -> str:
    """Long lines broken at a tag boundary (else a space) so a file reader
    shows the whole window; every character kept. A space is the fallback
    only: thin-space digit groups ("12 345") stay on one line where a tag
    boundary is near enough."""
    out = []
    for line in text.split("\n"):
        while len(line) > width:
            cut = 0
            for pat in (_TAG_BREAK, _SPACE_BREAK):
                for m in pat.finditer(line, 1, width):
                    cut = m.start()
                if cut >= width // 2:
                    break
            cut = cut or width
            out.append(line[:cut])
            line = line[cut:]
        out.append(line)
    return "\n".join(out)


async def _missed_cut(fx, key: str, rec: dict):
    """(doc, windows, owed indices) as _repair_missed_windows cuts them: the
    table-corrected form first, then the raw; None when the booked map
    matches neither (a stale map: production queues it for a full repack)."""
    q = rec.get("pack_quality") or {}
    target, cap = ca._pack_window_sizes()
    recorded = {
        int(o["window"]): int(o.get("tokens") or 0)
        for o in (q.get("window_outcomes") or [])
        if isinstance(o, dict) and "window" in o
    }
    owed = {int(o["window"]) for o in ca.missed_windows_owed(rec)}
    for corrected in (True, False):
        doc = await ca._raw_curator_doc(fx, key, corrected=corrected)
        ws = window_sections(doc, target, cap)
        if len(ws) == int(q.get("windows") or 0) and all(
            recorded.get(w.index) == w.tokens for w in ws
        ):
            return doc, ws, owed
    return None


async def prepare_missed(a) -> int:
    from agent.actions.pack_windows import is_bibliography

    os.environ["OUROBOROS_WINDOW_REPAIR_ROUNDS"] = str(a.rounds_cap)
    fx = LocalEffects(a.root)
    bank = await read_databank(fx)
    keys = a.keys or sorted(
        k
        for k, r in bank.items()
        if r.get("review_status") == "accepted"
        and r.get("pack_status") == "packed"
        and "__supp" not in k
        and ca.missed_windows_owed(r)
    )
    if a.limit:
        keys = keys[: a.limit]
    registry = await ca._load_registry(fx)
    block = ca.format_key_registry(registry)
    os.makedirs(a.out, exist_ok=True)
    manifest: dict = {"_rounds_cap": a.rounds_cap, "_stale": []}
    flat = []
    for key in keys:
        rec = bank[key]
        cut = await _missed_cut(fx, key, rec)
        if cut is None:
            manifest["_stale"].append(key)
            print(f"  stale {key[:56]}: the booked window map matches neither doc form")
            continue
        doc, windows, owed = cut
        env = await fx.read_file(str(rec.get("dataset_path") or ""))
        try:
            stored = (json.loads(env.content) if env.exists else {}).get("data")
        except json.JSONDecodeError:
            stored = None
        if not isinstance(stored, dict) or not stored:
            print(f"  skip {key[:56]}: stored pack unreadable")
            continue
        todo = [w for w in windows if w.index in owed and not is_bibliography(w.text)]
        if not todo:
            continue
        ctx = {"key_registry_block": block, "gate_feedback": ""}
        ctx["prior_keys"] = ", ".join(sorted(stored)[:120])
        comma = ca.comma_convention(doc)  # the gate judges each window by it
        pack_prompt = await ca._render_prompt("curator/pack_data", ctx)
        d = os.path.join(a.out, key)
        os.makedirs(d, exist_ok=True)
        for w in todo:
            preface = (
                ca._PACK_PREFACE.format(
                    n=w.index + 1,
                    total=len(windows),
                    sections=w.section_count,
                    heading=w.first_heading,
                )
                if len(windows) > 1
                else ""
            )
            wp = os.path.join(d, f"window_{w.index:02d}.json")
            json.dump(
                {
                    "key": key,
                    "index": w.index,
                    "tokens": w.tokens,
                    "sections": w.section_count,
                    "oversize": w.oversize,
                    "first_heading": w.first_heading,
                    "decimal_comma": comma,
                    "text": w.text,
                },
                open(wp, "w", encoding="utf-8"),
                ensure_ascii=False,
            )
            open(wp.replace(".json", ".prompt.txt"), "w", encoding="utf-8").write(
                preface + _wrap_for_reading(w.text) + "\n\n---\n\n" + pack_prompt
            )
            flat.append({"key": key, "tokens": w.tokens, "window": wp})
        manifest[key] = {
            "windows": [w.index for w in todo],
            "total_windows": len(windows),
            "doc_sha": _sha(doc),
        }
        print(
            f"  {key[:56]:<58} {len(todo):>2}/{len(windows):<2} windows  {sum(w.tokens for w in todo):>7,} tok"
        )
    jobs, cur, cur_tok = [], [], 0
    for f in flat:  # papers in order; a job holds <= JOB_TOKENS of window text
        if cur and (cur_tok + f["tokens"] > JOB_TOKENS or len(cur) >= WINDOWS_PER_JOB):
            jobs.append(cur)
            cur, cur_tok = [], 0
        cur.append(f)
        cur_tok += f["tokens"]
    if cur:
        jobs.append(cur)
    jobs = [
        {
            "job": f"m{i:03d}",
            "tokens": sum(f["tokens"] for f in j),
            "windows": [
                {
                    "key": f["key"],
                    "window": f["window"],
                    "prompt": f["window"].replace(".json", ".prompt.txt"),
                    "answer": f["window"].replace(".json", ".answer.json"),
                }
                for f in j
            ],
        }
        for i, j in enumerate(jobs)
    ]
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    json.dump(jobs, open(os.path.join(a.out, "jobs.json"), "w"), indent=1)
    n = len(manifest) - 2
    print(
        f"\n{n} papers, {len(flat)} windows, {sum(f['tokens'] for f in flat):,} tokens, "
        f"{len(jobs)} jobs; {len(manifest['_stale'])} stale maps left alone -> {a.out}"
    )
    return 0


class ReplayEffects(LocalEffects):
    """LocalEffects whose inference answers from the sub-agents' gated answers
    (window text -> the answer file's text), so _repair_missed_windows runs
    unchanged. Without `apply`, writes are recorded, not made."""

    def __init__(self, root: str, answers: dict[str, str], apply: bool) -> None:
        super().__init__(root)
        # _provenance_model and _lane_seat_tokens read the lane's route: the
        # repair stamps REPAIR_MODEL and attempts every owed window (no seat).
        self._inference_domain = "subagent"
        self._llmvp_domains = {
            "subagent": {"model": REPAIR_MODEL, "seat_tokens": 10_000_000}
        }
        self.answers = answers
        self.apply = apply
        self.writes: list[str] = []

    async def run_inference(  # type: ignore[override]
        self, prompt: str, config_overrides=None, static_prefix=None, flow_key=None
    ) -> InferenceResult:
        for text, answer in self.answers.items():
            i = prompt.find(text)
            if i >= 0 and prompt.startswith("\n\n---\n\n", i + len(text)):
                return InferenceResult(text=answer, tokens_generated=len(answer) // 4)
        return InferenceResult(
            text="", tokens_generated=0, error="no sub-agent answer for this window"
        )

    async def write_file(self, path: str, content: str) -> WriteResult:  # type: ignore[override]
        if self.apply:
            return await super().write_file(path, content)
        self.writes.append(path)
        return WriteResult(success=True, path=path, bytes_written=len(content))

    async def append_file(self, path: str, content: str) -> WriteResult:  # type: ignore[override]
        if self.apply:
            return await super().append_file(path, content)
        self.writes.append(path)
        return WriteResult(success=True, path=path, bytes_written=len(content))


async def book_missed(a) -> int:
    manifest = json.load(open(os.path.join(a.inp, "manifest.json")))
    # --keys with a raised --rounds-cap re-books papers already booked: a window
    # the gate rejected for printing a value it then learned to read (13d075f5)
    # is owed one more round, answered from the agent's existing answer.
    cap = a.rounds_cap or manifest["_rounds_cap"]
    os.environ["OUROBOROS_WINDOW_REPAIR_ROUNDS"] = str(cap)
    log_path = os.path.join(a.inp, "book_results.jsonl")
    done = set()
    if os.path.exists(log_path):
        done = {
            json.loads(line)["paper_key"]
            for line in open(log_path)
            if json.loads(line).get("applied")
        }
    fx = LocalEffects(a.root)
    tally = {"booked": 0, "pending": 0, "skipped": 0, "windows": 0, "repaired": 0}
    for key, m in manifest.items():
        if key.startswith("_") or (a.keys and key not in a.keys):
            continue
        if key in done and not a.keys:
            continue
        d = os.path.join(a.inp, key)
        wfiles = [os.path.join(d, f"window_{i:02d}.json") for i in m["windows"]]
        answers, no_data = {}, {}  # window text -> answer / -> (index, reason)
        graded = True  # every window has a gate verdict or a no-data declaration
        for w in wfiles:
            apath = w.replace(".json", ".answer.json")
            raw = open(apath, encoding="utf-8").read() if os.path.exists(apath) else ""
            wj = json.load(open(w, encoding="utf-8"))
            why = _no_data_reason(raw)
            if why is not None:
                # a list production itself now reads as one keeps its own label
                if not pw.is_bibliography(wj["text"]):
                    no_data[wj["text"]] = (wj["index"], why)
                continue
            answers[wj["text"]] = raw
            graded = graded and os.path.exists(w.replace(".json", ".gate.json"))
        if not graded:
            tally["pending"] += 1
            continue
        rec = (await read_databank(fx)).get(key) or {}
        cut = await _missed_cut(fx, key, rec)
        if cut is None or _sha(cut[0]) != m["doc_sha"]:
            tally["skipped"] += 1
            print(f"  skip {key[:56]}: document or window map changed since prepare")
            continue
        for w in wfiles:
            g = w.replace(".json", ".gate.json")
            if os.path.exists(g) and json.load(open(g)).get("numeric_leaves") == 0:
                print(
                    f"  REVIEW {os.path.relpath(w, a.inp)}: passed with no numeric value"
                )
        eff = ReplayEffects(a.root, answers, a.apply)
        # A window the agent judged to hold NO DATA (references, front matter,
        # value-free figure readings) takes production's nothing-to-pack branch
        # -- the one a reference-list window takes -- instead of a turn; the
        # outcome is then relabelled no_data with the agent's reason.
        orig_bib = pw.is_bibliography
        pw.is_bibliography = lambda t, _o=orig_bib: t in no_data or _o(t)
        try:
            res = await ca._repair_missed_windows(eff, key)
        except ca._CurateTransportFault as e:
            res = {"paper_key": key, "outcome": f"transport fault: {e}"[:200],
                   "windows_attempted": 0, "windows_repaired": 0}  # fmt: skip
        finally:
            pw.is_bibliography = orig_bib
        if no_data and a.apply:
            await _relabel_no_data(fx, key, dict(no_data.values()))
        res["no_data"] = len(no_data)
        tally["booked"] += 1
        tally["no_data"] = tally.get("no_data", 0) + len(no_data)
        tally["windows"] += res.get("windows_attempted", 0)
        tally["repaired"] += res.get("windows_repaired", 0)
        print(f"  {key[:56]:<58} {res['outcome']}")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {**res, "applied": a.apply, "writes": eff.writes,
                     "at": datetime.now(timezone.utc).isoformat()}  # fmt: skip
                )
                + "\n"
            )
    print(
        f"\npapers {tally['booked']} ({tally['pending']} pending, {tally['skipped']} skipped); "
        f"windows repaired {tally['repaired']}/{tally['windows']}, "
        f"{tally.get('no_data', 0)} resolved as no data"
        + ("" if a.apply else "  (dry run)")
    )
    return 0


def _no_data_reason(raw: str) -> str | None:
    """The agent's reason when its answer is the no-data declaration
    {"_no_data": "<reason>"}, else None."""
    parsed = parse_llm_json(raw) if raw.strip() else None
    if isinstance(parsed, dict) and set(parsed) == {"_no_data"}:
        return str(parsed["_no_data"] or "no data")[:200]
    return None


async def _relabel_no_data(fx, key: str, reasons: dict[int, str]) -> None:
    """The nothing-to-pack outcomes the repair booked for the agent's no-data
    windows say so: skipped no_data, the reason, the resolving model. A full
    record, as every databank append must be."""
    rec = (await read_databank(fx)).get(key) or {}
    q = dict(rec.get("pack_quality") or {})
    outs = []
    for o in q.get("window_outcomes") or []:
        if (
            isinstance(o, dict)
            and o.get("window") in reasons
            and o.get("skipped") == "bibliography"
        ):
            o = {
                **o,
                "skipped": "no_data",
                "no_data_reason": reasons[o["window"]],
                "resolved_by": REPAIR_MODEL,
            }
        outs.append(o)
    q["window_outcomes"] = outs
    rec["pack_quality"] = q
    await append_records(fx, [rec])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--keys", nargs="*")
    g = sub.add_parser("gate")
    g.add_argument("--window", required=True)
    g.add_argument("--answer", required=True)
    g.add_argument("--attempt", type=int, default=1)
    b = sub.add_parser("book")
    b.add_argument("--in", dest="inp", required=True)
    b.add_argument("--apply", action="store_true")
    pm = sub.add_parser("prepare-missed")
    pm.add_argument("--out", required=True)
    pm.add_argument("--limit", type=int, default=0)
    pm.add_argument("--keys", nargs="*")
    pm.add_argument("--rounds-cap", type=int, default=3)
    bm = sub.add_parser("book-missed")
    bm.add_argument("--in", dest="inp", required=True)
    bm.add_argument("--apply", action="store_true")
    bm.add_argument("--keys", nargs="*", help="re-book these papers (booked or not)")
    bm.add_argument("--rounds-cap", type=int, default=0)
    a = ap.parse_args()
    cmds = {"prepare": prepare, "gate": gate, "book": book,
            "prepare-missed": prepare_missed, "book-missed": book_missed}  # fmt: skip
    return asyncio.run(cmds[a.cmd](a))


if __name__ == "__main__":
    raise SystemExit(main())
