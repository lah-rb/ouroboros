"""The curator doc and the seat it has to fit.

What document a paper becomes on a curate lane's seat, and whether it fits:

- the doc: `build_curator_doc` (the markdown with its figure readings
  anchored), `raw_curator_doc` (the uncompressed form the pack reads) and
  `build_doc_for` (the first rung of the compression ladder that fits the
  lane's budget, recorded in `DOC_FORMS`);
- the size model: `estimate_doc_tokens` / `effective_chars` (script-aware
  chars per token) and, where the lane's engine will count, its own tokenizer
  (`cached_doc_sizes`, `engine_floor_chars`);
- the budget and the seats: `curate_doc_budget_chars`, the lane / local /
  smallest / largest seat, `largest_seat_budget_chars`, `curate_seat_need`;
- the readings of a failed curate turn: `is_oversize_fault`,
  `is_pool_busy_refusal`, `is_degenerate_fault`;
- the model a lane's seat serves (`provenance_model`).

The in-process state lives here and only here: `CURATE_CLAIMS`,
`DOC_SIZE_CACHE` with `_SIZE_INFLIGHT`, `SCRIPT_DENSE`, `_ENGINE_FLOOR` and
`DOC_FORMS`. curation_actions (selection, review, pack, booking), oversize_cut,
the balancer, translation_actions and pack_windows read them from this module.
"""

from __future__ import annotations

import asyncio
import json
import os
import re

from agent.context_fit import engine_counts
from agent.databank import CHAPTER_CUT_DIR, FIGTEXT_DIR
from agent.effects.protocol import FailureKind
from agent.knobs import knob
from agent.paths import repo_root as _repo_root

# Non-doc cost of ONE curate turn and the smallest doc worth curating, in
# tokens (together they are a curate lane's admission unit).
from agent.scheduler.fleet import CURATE_MIN_DOC_TOKENS, CURATE_TURN_OVERHEAD_TOKENS

# ── Curator document ──────────────────────────────────────────────────


_FIGTEXT_MARK = "> [FIGURE {fig} — VLM reading]: {text}"


def build_curator_doc(md: str, figtext: dict | None) -> str:
    """Paper markdown with figtext inlined as labeled VLM claims.

    Each figure's reading lands directly after the paragraph that
    references it, as an explicitly labeled blockquote — the review
    pass judges the claim in context, and pack grounding matches
    against the combined doc so figure-derived values stay traceable.
    Figures the layout model never anchored are appended at the end.
    Deterministic: the gate rebuilds this identically; the doc is never
    persisted as a second copy of the paper.
    """
    if not figtext or not figtext.get("figs"):
        return md
    key = str(figtext.get("paper_key") or "")
    paragraphs = md.split("\n\n")
    orphans = []
    for entry in figtext["figs"]:
        fig = str(entry.get("fig") or "")
        text = str(entry.get("figtext") or "").strip()
        if not text:
            continue
        block = _FIGTEXT_MARK.format(fig=fig, text=" ".join(text.split()))
        ref = f"figures/{key}/{fig}"
        for i, para in enumerate(paragraphs):
            if ref in para:
                paragraphs[i] = para + "\n\n" + block
                break
        else:
            orphans.append(block)
    doc = "\n\n".join(paragraphs)
    if orphans:
        doc += "\n\n## Unanchored figures (VLM readings)\n\n" + "\n\n".join(orphans)
    return doc


def _active_text_model() -> str:
    """The LLMVP config name serving this run (per-paper provenance —
    the denial second-opinion pass runs a different model over the same
    corpus, so 'which model said this' must live on the record)."""
    try:
        # Sanctioned raw read: repo-level server config OUTSIDE the workspace
        # root — the workspace-scoped effects seam cannot reach it by design.
        path = os.path.join(_repo_root(), "llmvp", "active_config.txt")
        # the pointer may name a folder path (`family/stem`); the model's name is the file stem
        name = open(path).read().strip().removesuffix(".yaml").rsplit("/", 1)[-1]
        return name or "unknown"
    except OSError:
        return "unknown"


def provenance_model(effects) -> str:
    """Which model actually reviewed and packed this paper. A lane routed to
    another engine (ChildEffects.inference_domain -> llmvp_domains[domain])
    ran on THAT domain's model; only a lane on the default server ran on the
    config named in llmvp/active_config.txt. Before this, every pack a remote
    lane produced was stamped with the LOCAL server's config."""
    from agent.effects.route import lane_route

    model = str(lane_route(effects).get("model") or "")
    if model:
        return model
    # FLEET MODE (symmetric lanes P6): the local host's model as the fleet
    # records it -- the one source every lane's routing derives from -- not
    # a file beside the server config.
    fleet = getattr(effects, "_fleet", None) or {}
    local = (
        ((fleet.get("hosts") or {}).get("local") or {})
        if isinstance(fleet, dict)
        else {}
    )
    return str(local.get("model") or "") or _active_text_model()


async def load_figtext(effects, paper_key: str) -> dict | None:
    fc = await effects.read_file(f"{FIGTEXT_DIR}/{paper_key}.json")
    if not getattr(fc, "exists", False):
        return None
    try:
        data = json.loads(fc.content)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


#: The papers this process's curate-side lanes are working on (curate, repack,
#: missed-window repair, ambiguity review, the oversize cut): one set, so no
#: two of them take the same paper.
CURATE_CLAIMS: set[str] = set()
#: paper_key -> (raw_chars, floor_chars). BOTH ARE BUDGET-INDEPENDENT.
#: The old cache stored the size of a doc built FOR ONE BUDGET, which under a
#: per-round budget is wrong in both directions: a doc compressed for a small
#: budget caches small and looks eligible forever, and a doc measured under a
#: large budget never learns it could compress under a small one. Keying the
#: cache by budget instead would rebuild ~500-1,100 compressed docs per round
#: in an executor, on the same box as the GPU.
#: Value = (fingerprint, raw_chars, floor_chars). The fingerprint is the
#: record's DOCUMENT STATE (markdown paths, extraction status, translation,
#: figtext) — a measurement is reused only while the document it measured is
#: the document on disk. An EMPTY measurement is never stored: a record whose
#: markdown was missing when first seen (a zombie re-armed and OCR'd, a row
#: repointed at its file) stayed (0, 0) for a whole run and no lane could ever
#: select it (2026-09-16: three reviewable papers, six lanes, 4,120 idle rounds).
DOC_SIZE_CACHE: dict[str, tuple[tuple, int, int]] = {}
#: (paper_key, fingerprint) -> the measurement in progress, so concurrent lanes
#: share one doc build instead of each repeating it (cached_doc_sizes).
_SIZE_INFLIGHT: dict[tuple, "asyncio.Future"] = {}


def is_degenerate_fault(fault: BaseException) -> bool:
    """The fault is the server's degenerate-generation abort (DEGENERATE)."""
    return getattr(fault, "failure", None) is FailureKind.DEGENERATE


# Seat-budget derivation (tokens), against the live shared cell:
#   static prefix 1,765 + three sibling lanes at their measured p95
#   (3 x ~6.8k) + review answer 4k + pack answer 8k + prompt bodies ~1.5k.
# Everything left is doc room. Chars/token ~3.3 measured on this corpus's
# admitted markdown (18.25M muse tokens over ~60MB text).
# DEGRADED RUNG ONLY. This number bundles "three sibling lanes at their
# measured p95" into a static reserve — a stand-in for free cells from
# before free cells were knowable. It is correct on the degraded rung
# BECAUSE degradation collapses the pool to DEGRADED_WIDTH = 1
# (capacity_model.py): with no signal exactly one unit runs, so sizing
# against the whole configured cell is not oversubscription. On the live
# rungs it would double-charge for siblings that free_cells already counts.
_CURATE_DEGRADED_RESERVE_TOKENS = 36_000
CHARS_PER_TOKEN = 3.3
# SCRIPT-AWARE SIZING. 3.3 chars/token is a LATIN ratio. CJK text runs
# ~1.4 chars/token (back-solved from the 2026-08-26 incident: a 139,705-char
# doc at 49% CJK admitted at 70,868 tokens against a 65,536-token seat), so a
# char-only fit test under-counts a Japanese doc ~2.4x. One such paper — a
# museum-programming survey mis-tagged as LIBS — burned 208 of 419 curate
# rounds in half a day: selected (fits by chars), refused at admission
# (over-seat in tokens), declined as a transient, re-selected. Sizes, ladder
# fits and claim reservations therefore all go through estimate_doc_tokens;
# comparisons stay in char units via effective_chars (tokens x 3.3), so a
# Latin doc sizes exactly as before.
_CURATE_CJK_CHARS_PER_TOKEN = 1.4
_CURATE_CYRILLIC_CHARS_PER_TOKEN = 2.2  # estimate; refine when measured
_CURATE_GREEK_CHARS_PER_TOKEN = 1.4  # measured on a Greek thesis (1.35)
_CJK_CHAR_RE = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")
_CYRILLIC_CHAR_RE = re.compile(r"[\u0400-\u04ff]")
# Greek and Greek Extended. MEASURED 2026-10-08: a Greek thesis
# (doi_10.12681_eadd_49863, 290k Greek of 616k chars) sized like Latin text
# at ~187k tokens, was sent raw to the 262k seat and refused at 315,927 --
# then PARKED. The engine's count implies ~1.35 chars/token for its Greek.
_GREEK_CHAR_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")


def seat_tokens() -> int:
    """The local curate seat when the fleet names none (the knob
    OUROBOROS_CURATE_SEAT_TOKENS). Mirrors the engine's per-stream seat
    (n_ctx_seq). Read ONLY by the oversize park rule; a wrong value cannot
    corrupt anything — too small parks papers a human can un-park (clear the
    status), too large leaves the admission-fault backstop in the drain to
    catch what selection lets through."""
    return knob("OUROBOROS_CURATE_SEAT_TOKENS")


# Park only when the floor is CLEARLY over the seat. A corpus dry-run
# (2026-08-26, 155 pending) found ~100 papers with floors over the seat —
# mostly big Latin theses/monographs already starving silently under the
# char model. For docs within estimator noise of the boundary, a wrong park
# loses a paper while a wrong starve merely keeps the status quo — so the
# unsure band starves (recoverable any time budgets or geometry grow) and
# only the sure band parks. Same authority principle as pre-OCR triage:
# never a terminal verdict on an unsure judgement.
#
# 2026-09-16: the PARK test no longer uses this margin (see select_curate_paper
# — parked == unselectable by every lane, same arithmetic as the budget). It
# now shapes only the remote-first tier boundary (`local_usable_chars`): a doc
# within 10 % of the local seat is treated as remote-only work, which errs
# toward handing it to the seat that surely fits.
OVERSIZE_PARK_MARGIN = 1.1


def is_oversize_fault(fault: BaseException) -> bool:
    """The engine refused the prompt as too large for this seat (OVERSIZE,
    llmvp/core/errors.py): DETERMINISTIC — replaying the same doc refuses the
    same way — so it must never take the decline-and-reselect path built for
    transients (which is otherwise correct: every one-time transport faulter
    from the 2026-08-25 run was later accepted). One German thesis took 1,094
    identical faults on 2026-09-12/13, and a doomed 130k-token prefill retried
    every 20+ min on 2026-10-13, each time a refusal wording no marker list
    held. A pool refusal the pool would hold once pinned seats close is a busy
    pool instead (is_pool_busy_refusal)."""
    return getattr(
        fault, "failure", None
    ) is FailureKind.OVERSIZE and not is_pool_busy_refusal(fault)


#: What the engine sets aside before any prompt, even in an EMPTY pool: every persona's
#: static head and the pool's slack (llmvp batched_engine._pinned_occupancy + _pool_slack).
_POOL_STATIC_RESERVE_TOKENS = 8192


def is_pool_busy_refusal(fault: BaseException) -> bool:
    """The pool refusal for a prompt the pool WOULD hold once the pinned session seats around it close.

    The engine fails a request that cannot fit above its "irreducible" floor rather than queue it
    forever -- but that floor counts other lanes' PINNED SESSION SEATS, which close when their turns end.
    Read as a seat verdict, a 50,286-token prompt refused at 78,719 pinned cells of a 131,072-cell pool
    was marked as needing a 131,073-token seat; on 2026-10-12, 31 undecided papers (one under 4k tokens)
    waited for a 262k model that is rarely loaded. A prompt that fits the pool with its minimum
    generation and the static reserve is a busy pool: the transient path retries it with backoff.
    """
    size = getattr(fault, "oversize", None)
    if size is None or size.scope != "pool" or not size.prompt_tokens or not size.limit:
        return False  # not a measured pool refusal: the seat verdict stands
    floor = size.min_generation or MIN_GEN_TOKENS
    return size.prompt_tokens + floor + _POOL_STATIC_RESERVE_TOKENS <= size.limit


def estimate_doc_tokens(text: str) -> int:
    """Script-aware token estimate for a curator doc."""
    cjk = len(_CJK_CHAR_RE.findall(text))
    cyr = len(_CYRILLIC_CHAR_RE.findall(text))
    greek = len(_GREEK_CHAR_RE.findall(text))
    other = len(text) - cjk - cyr - greek
    return int(
        cjk / _CURATE_CJK_CHARS_PER_TOKEN
        + cyr / _CURATE_CYRILLIC_CHARS_PER_TOKEN
        + greek / _CURATE_GREEK_CHARS_PER_TOKEN
        + other / CHARS_PER_TOKEN
    )


def effective_chars(text: str) -> int:
    """Doc size in the char units a char-denominated budget compares against.

    For Latin text this equals len(text) to within rounding; for CJK-heavy
    text it inflates to the doc's true token cost x 3.3.
    """
    return int(estimate_doc_tokens(text) * CHARS_PER_TOKEN)


async def curate_doc_budget_chars(effects, claim_tokens: int = 0) -> int:
    """Doc budget for THIS lane, THIS round, sized against LIVE free cells.

    Rung 1  operator override (env)
    Rung 2  the dispatcher's reservation-adjusted claim   <- the normal path
    Rung 2b the lane's REMOTE seat (llmvp_domains[domain].seat_tokens)
    Rung 3  a live capacity snapshot  (single-lane callers, no worker pool)
    Rung 4  the legacy static cell    (feed degraded => width 1 => sole consumer)

    0 means "don't run" — never "run something smaller than a paper".

    WHY NOT kvPoolTokens. That field is the STATIC CONFIGURED n_ctx
    (llama_cpp_backend: info["kv_pool_tokens"] = int(n_ctx)), not what is
    free. Every curate lane therefore computed the same budget as though it
    were the only consumer, and four lanes oversubscribed the pool ~4x. That
    is what produced the 31,244-token prompt behind the 2026-08-24/25 wedge.

    n_ctx_seq is load-bearing, not decoration: a SEAT's window can be smaller
    than the pool, and the engine rejects a prompt against the seat
    (_admit: "Prompt (N tokens) exceeds context window"). "Up to the max
    context" is bounded by the seat, not the cell.
    """
    fixed = knob("OUROBOROS_CURATE_DOC_CHARS")
    if fixed is not None:
        return fixed

    cells = int(claim_tokens or 0)  # rung 2

    # Rung 2b: a lane whose inference runs on ANOTHER engine. It holds no
    # local claim (the worker pool does not admit it against the local
    # model), so without this rung it fell to rung 3 and sized its document
    # against the LOCAL server's free cells -- cells the five local lanes had
    # already spent. Measured 2026-09-01: 40 of 46 remote rounds declined
    # "nothing unclaimed fits the seat budget" while the remote engine sat
    # idle. The remote seat is whatever the domain declares (`seat_tokens`,
    # the engine's per-stream window -- for kv_unified pools the health
    # field nCtxSeq reports the POOL and cannot be used); undeclared, it is
    # assumed to be shaped like ours.
    from agent.effects.route import lane_domain, route_seat_tokens

    if cells <= 0 and lane_domain(effects):
        cells = route_seat_tokens(effects) or local_seat_tokens(effects)

    if cells <= 0:  # rung 3
        snap = None
        fn = getattr(effects, "capacity_snapshot", None)
        if fn is not None:
            try:
                snap = await fn()
            except Exception:  # noqa: BLE001 — capacity never breaks a caller
                snap = None
        if snap is not None and getattr(snap, "knows_kv", False):
            # Parked, latched, or head-blocked: adding load cannot help, and
            # a queued oversized prompt is what head-blocks everything else.
            if (
                not getattr(snap, "serving", True)
                or getattr(snap, "engine_fatal", None)
                or int(getattr(snap, "waiting", 0) or 0) > 0
            ):
                return 0
            free = int(getattr(snap, "free_cells", 0) or 0)
            seat = int(getattr(snap, "n_ctx_seq", 0) or 0)
            cells = min(free, seat) if seat else free
    if cells <= 0:  # rung 4
        try:
            pool = await effects.inference_pool_health()
        except Exception:  # noqa: BLE001 — unreachable server just declines
            return 0
        cell = int((pool or {}).get("kvPoolTokens") or 0)
        # Written so this rung reproduces the pre-2026-08-25 number exactly:
        # cell - 36,000 doc tokens, once the overhead below is subtracted.
        cells = cell - _CURATE_DEGRADED_RESERVE_TOKENS + CURATE_TURN_OVERHEAD_TOKENS

    # SEAT CAP. A turn runs on ONE stream, so no rung may offer more than this
    # lane's per-stream seat. The claim (rung 2) is the POOL's free cells, and
    # once the pool opened past the seat (96c924a: 327,680 cells against a
    # 131,072-token seat) the budget overshot it: raw docs of 135-213k tokens
    # were sent, refused, and marked for a 262k seat no running lane offered,
    # while a near-seat doc (127k) was admitted with its answer clamped to
    # 2,076 tokens -- the verdict truncated, the re-ask landed in a full
    # session, and the server windowed it as a last resort (2026-10-14 07:44,
    # the LLMVP abort that followed).
    seat = lane_seat_tokens(effects)
    if seat > 0:
        cells = min(cells, seat)

    doc_tokens = cells - CURATE_TURN_OVERHEAD_TOKENS
    if doc_tokens < CURATE_MIN_DOC_TOKENS:
        return 0
    return int(doc_tokens * CHARS_PER_TOKEN)


#: paper_key -> is its curator doc script-dense (>= 20 % Greek/Cyrillic/CJK)?
SCRIPT_DENSE: dict[str, bool] = {}
#: (paper_key, doc fingerprint, lane domain) -> the floor doc's size in
#: effective chars by THAT lane engine's own token count
_ENGINE_FLOOR: dict[tuple, int] = {}


def _is_script_dense(text: str) -> bool:
    if not text:
        return False
    n = (
        len(_CJK_CHAR_RE.findall(text))
        + len(_CYRILLIC_CHAR_RE.findall(text))
        + len(_GREEK_CHAR_RE.findall(text))
    )
    return n >= 0.2 * len(text)


async def engine_floor_chars(effects, paper_key: str, rec: dict) -> int:
    """The deepest-rung doc's size by the lane engine's OWN tokenizer, in
    effective chars (0 when the engine will not say). Cached per lane domain."""
    from agent.effects.route import lane_domain

    key = (paper_key, doc_fingerprint(rec or {}), lane_domain(effects))
    if key in _ENGINE_FLOOR:
        return _ENGINE_FLOOR[key]
    exact = 0
    if getattr(effects, "token_count", None) is not None:
        try:
            doc = await build_doc_for(effects, paper_key, 1)
        except Exception:  # noqa: BLE001 -- sizing never fails a selection
            doc = ""
        counts = await engine_counts(effects, [doc]) if doc else []
        exact = int(counts[0] * CHARS_PER_TOKEN) if counts else 0
    if exact:
        _ENGINE_FLOOR[key] = exact
    return exact


async def _curate_doc_sizes(effects, paper_key: str) -> tuple[int, int]:
    """(raw_chars, floor_chars) for one paper — independent of any budget.

    `raw` is the uncompressed curator doc; `floor` is the deepest rung of the
    compression ladder. Between them they answer both questions selection
    asks — "can this ever fit?" and "how big will it be at this budget?" —
    without the answer depending on the budget it was measured under.
    """
    raw_doc = await build_doc_for(effects, paper_key, 0)  # raw form
    SCRIPT_DENSE[paper_key] = _is_script_dense(raw_doc)
    raw = effective_chars(raw_doc)
    if raw <= 0:
        return 0, 0
    # An unmeetable budget forces the walk to the deepest rung.
    floor_doc = await build_doc_for(effects, paper_key, 1)
    floor = effective_chars(floor_doc)
    # EXACT where the lane's engine will say (operator, 2026-10-14: tokenizing
    # is a cheap CPU pass, so size against the real tokenizer, not a guess).
    # The 3.3 chars/token model passes table-heavy Latin text at ~1.6, and a
    # doc it under-counts is selected, built, and either refused or admitted
    # beside the seat with its answer clamped. Comparisons stay in char units:
    # tokens x 3.3, so a count and an estimate are interchangeable downstream.
    counts = await engine_counts(effects, [raw_doc, floor_doc])
    if counts:
        raw, floor = (int(c * CHARS_PER_TOKEN) for c in counts)
    return raw, min(raw, floor)


def doc_fingerprint(rec: dict) -> tuple:
    """What the curator doc is built from; a change here means re-measure."""
    return (
        str(rec.get("md_en_path") or ""),
        str(rec.get("md_path") or ""),
        str(rec.get("extraction_status") or ""),
        bool(rec.get("translated")),
        str(rec.get("figtext_status") or ""),
        int(rec.get("figure_count") or 0),
        # a chapter cut rewrites the markdown in place, figure count unchanged or not
        str((rec.get("chapter_cut") or {}).get("at") or ""),
    )


async def cached_doc_sizes(effects, paper_key: str, rec: dict) -> tuple[int, int]:
    """(raw_chars, floor_chars) via DOC_SIZE_CACHE, refreshed on doc change.

    Empty measurements are not cached (see the cache's own note)."""
    from agent.effects.route import lane_domain

    # The lane's DOMAIN is part of what was measured: sizes are counted with
    # that lane's own tokenizer (_curate_doc_sizes), and muse's count is not
    # qwen3-next's (~10-20 % apart on the same text).
    fp = doc_fingerprint(rec or {}) + (lane_domain(effects),)
    hit = DOC_SIZE_CACHE.get(paper_key)
    if hit is not None and hit[0] == fp:
        return hit[1], hit[2]
    # ONE MEASUREMENT PER PAPER, HOWEVER MANY LANES ASK (2026-10-10). After a
    # restart the cache is cold and every curate lane walks the same candidate
    # list at once: six lanes built the same ~170 docs six times over on the
    # one event-loop thread (100 % CPU, no review for 25+ min; a 350k-token
    # thesis was compressed to its floor and parked six times). A lane that
    # finds the paper already being measured awaits that measurement.
    pending = _SIZE_INFLIGHT.get((paper_key, fp))
    if pending is not None:
        return await asyncio.shield(pending)
    fut = asyncio.get_running_loop().create_future()
    _SIZE_INFLIGHT[(paper_key, fp)] = fut
    try:
        raw, floor = await _curate_doc_sizes(effects, paper_key)
    except BaseException as e:
        fut.set_exception(e)
        fut.exception()  # retrieved: a lane that never awaited it must not warn
        raise
    else:
        fut.set_result((raw, floor))
    finally:
        _SIZE_INFLIGHT.pop((paper_key, fp), None)
    if floor > 0:
        DOC_SIZE_CACHE[paper_key] = (fp, raw, floor)
    else:
        DOC_SIZE_CACHE.pop(paper_key, None)
    return raw, floor


def largest_seat_budget_chars(seat_tokens: int) -> int:
    """The doc budget a lane on `seat_tokens` is offered — rung 2b of
    curate_doc_budget_chars, in characters. The oversize park compares the
    deepest-compression floor against THIS, so "parked" and "unselectable by
    every lane" are the same statement."""
    return int((seat_tokens - CURATE_TURN_OVERHEAD_TOKENS) * CHARS_PER_TOKEN)


def fleet_view(effects) -> dict:
    """The fleet's curate seat facts (agent/scheduler/fleet.curate_view), or
    {} for a legacy mission -- every reader below falls back to the legacy
    rule then, byte for byte."""
    view = getattr(effects, "_fleet_view", None)
    return view if isinstance(view, dict) else {}


async def chapter_cut_original(effects, paper_key: str) -> str:
    """The document as it was before its chapter cut (agent/chapter_cut.py keeps it as
    databank/markdown/_chapter_cut/<key>[.en].md); '' when there is none."""
    for name in (f"{paper_key}.en.md", f"{paper_key}.md"):
        try:
            fc = await effects.read_file(f"{CHAPTER_CUT_DIR}/{name}")
        except Exception:  # noqa: BLE001 -- a missing original falls back to the doc
            continue
        if getattr(fc, "exists", False) and fc.content:
            return fc.content
    return ""


async def curate_seat_need(effects, paper_key: str, rec: dict) -> int:
    """The seat (tokens) a paper's REVIEW needs: its deepest compression by the engine's own count plus the
    turn, or the engine's refusal mark (curate_min_seat_tokens) when that is larger; 0 when it cannot be
    sized. The selector's own numbers (cached_doc_sizes, cached per lane domain), so the balancer plans
    against what the lanes will actually do (2026-10-15: it priced eight theses no local lane could seat at
    the local lanes' rate, and judged the one swap that could review them a loss)."""
    mark = int(rec.get("curate_min_seat_tokens") or 0)
    try:
        _, floor = await cached_doc_sizes(effects, paper_key, rec)
    except Exception:  # noqa: BLE001 -- sizing never breaks a caller
        floor = 0
    need = (
        int(floor / CHARS_PER_TOKEN) + CURATE_TURN_OVERHEAD_TOKENS if floor > 0 else 0
    )
    return max(mark, need)


def local_seat_tokens(effects) -> int:
    """This machine's curate seat: the fleet's local model, else the env."""
    return int(fleet_view(effects).get("local_seat") or 0) or seat_tokens()


def smallest_curate_seat(effects) -> int:
    """The smallest seat a RUNNING curate lane offers (fleet), else local."""
    seats = list((fleet_view(effects).get("assigned_curate_seats") or {}).values())
    return min(seats) if seats else local_seat_tokens(effects)


def largest_seat_tokens(effects) -> int:
    """The biggest per-stream seat any curate lane can run on. The oversize
    PARK compares against THIS, so a paper is parked only when no lane at all
    could take it.

    FLEET MODE: the CATALOG's largest curate seat -- a model a host can load,
    not only the one loaded now. A role swap (the Mac from qwen3-next to muse)
    must never park the 131k-262k papers the big seat will take back: parks do
    not undo themselves. LEGACY: the local seat or the largest `seat_tokens`
    any declared domain advertises."""
    view = fleet_view(effects)
    if view:
        return max(int(view.get("catalog_curate_max") or 0), local_seat_tokens(effects))
    seats = [seat_tokens()]
    routes = getattr(effects, "_llmvp_domains", None) or {}
    if isinstance(routes, dict):
        for route in routes.values():
            try:
                seats.append(int((route or {}).get("seat_tokens") or 0))
            except (TypeError, ValueError):
                continue
    return max(seats)


#: The engine's minimum generation reserve (its pool refusal reports its own).
MIN_GEN_TOKENS = 512


def lane_seat_tokens(effects) -> int:
    """The per-stream seat THIS lane runs on: its remote route's, else local."""
    from agent.effects.route import route_seat_tokens

    return route_seat_tokens(effects) or local_seat_tokens(effects)


def larger_seat_for(effects, prompt_tokens: int) -> int:
    """A seat some OTHER lane offers that holds this refused prompt, else 0.

    The estimator under-counts some documents by 2x (table-heavy Latin text
    measured 1.6 chars/token against the 3.3 model), so a local lane can be
    handed a doc the 65k pool refuses while the 262k remote seat would take
    it. Parking such a paper lost it: measured 2026-09-17, three papers
    (52k–126k prompts) sat in curate_oversize for that reason."""
    if prompt_tokens <= 0:
        return 0
    largest = largest_seat_tokens(effects)
    if largest <= lane_seat_tokens(effects):
        return 0
    return largest if prompt_tokens + MIN_GEN_TOKENS <= largest else 0


async def raw_curator_doc(effects, paper_key: str, corrected: bool = True) -> str:
    """The UNCOMPRESSED curator doc: raw markdown (the gated English
    translation when one exists) with figtext anchored -- what the pack
    reads. Kept apart from build_doc_for so building it never overwrites
    the review form recorded in DOC_FORMS.

    `corrected` overlays the table_triage lane's applied corrections
    (2026-10-03); the markdown on disk is never edited. The missed-window
    repair cuts both forms and keeps the one whose windows match the booked
    map (the pack cuts the corrected form; an older map, the raw)."""
    from agent.actions.table_triage_actions import (
        apply_corrections,
        load_sidecar,
        pack_markdown,
    )

    _, md = await pack_markdown(effects, paper_key)
    if corrected and md:
        md = apply_corrections(md, await load_sidecar(effects, paper_key))
    return build_curator_doc(md, await load_figtext(effects, paper_key))


# Which compression rung each paper's doc was built at, for the booking
# stamp (review_doc_form). In-process, like the claims sets: review,
# pack and gate all run in the one mission process, so the form chosen
# at selection is the form every later rebuild of that key sees.
DOC_FORMS: dict[str, str] = {}


#: A doc this many times over the char budget is skipped without asking the engine: no tokenizer averages
#: ~10 chars a token, so nothing that large can fit (and a 3M-char raw thesis is not tokenized for nothing).
_RUNG_ENGINE_CHECK_FACTOR = 3


async def rung_fits(effects, doc: str, budget_chars: int) -> bool:
    """Does this rung fit the lane's budget? The ENGINE'S OWN COUNT decides, in both directions; the char
    estimate only when the engine will not say.

    The char test used to gate every rung before the engine was asked, so the engine could only tighten it.
    Text with more than 3.3 chars a token (French, German) was refused at every rung the engine accepted:
    2026-10-15, three theses at 112k / 113k / 117k engine tokens against a 117k budget were built
    "full-over" at 412-450k effective chars, after selection had passed them on their engine floor -- and,
    aged to the head of the queue, they made every curate lane decline every round all night.
    """
    eff = effective_chars(doc)
    if eff > _RUNG_ENGINE_CHECK_FACTOR * budget_chars:
        return False
    counts = await engine_counts(effects, [doc])
    if counts:
        return int(counts[0]) <= int(budget_chars / CHARS_PER_TOKEN)
    return eff <= budget_chars


async def build_doc_for(
    effects, paper_key: str, budget_chars: int | None = None
) -> str:
    """The curator doc, compressed only as far as the budget requires.

    With no budget the doc is raw (legacy callers). With one, the doc
    walks doc_compression.LADDER — raw first, then the lossless table
    conversion, then two squeeze depths — and takes the FIRST rung that
    fits. Blind-checked at 95% verdict agreement with both misses
    conservative (see doc_compression module docstring); the ladder
    exists precisely because the misses clustered at needless depth.
    Figtext is never compressed — the <img> anchors survive every rung,
    so grounding and figure claims work unchanged.
    """
    from agent.actions.doc_compression import LADDER, compress_rung

    from agent.actions.table_triage_actions import pack_markdown

    # Prefer the gated English translation when the translation drain has
    # produced one (translation preserves numbers and <img> paths verbatim,
    # so figtext anchoring and the grounding gate work unchanged).
    _, md = await pack_markdown(effects, paper_key)
    figtext = await load_figtext(effects, paper_key)
    if budget_chars is None:
        budget_chars = await curate_doc_budget_chars(effects)
    doc = build_curator_doc(md, figtext)
    if budget_chars <= 0:
        DOC_FORMS[paper_key] = "raw"
        return doc
    if await rung_fits(effects, doc, budget_chars):
        DOC_FORMS[paper_key] = "raw"
        return doc
    loop = asyncio.get_running_loop()
    for rung in LADDER[1:]:
        # Executor, not inline: the ladder is regex-heavy CPU work and the
        # first selection scan walks ~500 oversized docs — run inline it
        # blocks every lane on the one loop (and the monitor's stale-decode
        # recovery would read the stall as a server wedge).
        compressed = await loop.run_in_executor(None, compress_rung, md, rung)
        doc = build_curator_doc(compressed, figtext)
        if await rung_fits(effects, doc, budget_chars):
            DOC_FORMS[paper_key] = rung
            return doc
    # Still over: return the deepest form; selection skips it (> budget)
    # exactly as it skipped the raw doc before — genuinely parked.
    DOC_FORMS[paper_key] = "full-over"
    return doc
