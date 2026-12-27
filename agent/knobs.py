"""Every knob the agent and its host tools read: one table, one reader.

A KNOB is a value an operator sets without a code change. Each has a scope:

  run      a property of the run (a lane's budget per round, a daily cap, a
           feature switch). Set it in the mission YAML's `knobs:` block, which
           `mission create` stores in mission.json (config.knobs), or while the
           mission runs with `ouroboros.py mission knobs set NAME VALUE` (a
           `knobs` event the controller applies at its next cycle, the path the
           fleet block's live changes take). The environment variable of the
           same name still sets it for a run that does not.
  machine  a fact about the machine (a binary, a URL, a model file, a key).
           The environment only; a mission cannot set it.

`knob(name)` returns, first match wins: the mission's value (run knobs only),
the environment variable, the default below. It reads at CALL time, so a live
change, a station's environment and a test's monkeypatch.setenv all reach
code imported long before. A value that does not parse as the knob's type
reads as the default, with a warning: a typo must not take a lane down.
A numeric knob with a `floor` reads a smaller value as the floor (0 turns a
lane off; 1 where a lane needs at least one unit). An empty value is unset.

The mission's values reach this process through `bind()` (at start, and on
each live change) and the host tools it spawns through `env_overlay()` (the
effects' subprocess environment), so a tool reads them as environment
variables. `ouroboros.py knobs` prints the table with each knob's value now
and where it came from.

Standard library only: the host tools, each in its own venv, import it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

RUN = "run"
MACHINE = "machine"

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


@dataclass(frozen=True)
class Knob:
    """One knob: its value type, default (None = the reader computes it, as
    `doc` says), scope, one-line doc, and for numbers a floor."""

    type: type
    default: Any
    scope: str
    doc: str
    floor: Optional[float] = None


def _k(typ: type, default: Any, scope: str, doc: str, floor=None) -> Knob:
    return Knob(typ, default, scope, doc, floor)


# fmt: off
KNOBS: dict[str, Knob] = {
    # ── scraper: acquisition, recovery, citation mining ──────────────
    "OUROBOROS_CATALOG_BATCH": _k(
        int, 8, RUN, "Records per catalog dispatch (an acquisition fan-out: tags stream on open seats)."
    ),
    "OUROBOROS_SCRAPER_HTTP_BUDGET": _k(
        int, 0, RUN, "Total HTTP requests for the mission; 0 = unlimited.", floor=0
    ),
    "OUROBOROS_SCRAPER_OVERLAP_PDFS": _k(
        int,
        None,
        RUN,
        "PDFs OCR'd per acquisition dispatch; unset = 1 on the fleet server, 2 on a "
        "spawned one; 0 disables the overlap.",
        floor=0,
    ),
    "OUROBOROS_SCRAPER_TAG_SUBBATCH": _k(
        int, 2, RUN, "Records per tag turn during acquisition; 0 disables.", floor=0
    ),
    "OUROBOROS_SCRAPER_TAG_SEATS": _k(
        int, 3, RUN, "Concurrent tag turns during acquisition; 0 disables.", floor=0
    ),
    "OUROBOROS_SKIP_HOPELESS_UNPAYWALL": _k(
        bool, False, RUN, "Skip the Unpaywall lookup for records OpenAlex found no OA copy of."
    ),
    "OUROBOROS_LLM_NAV": _k(
        bool, False, RUN, "LLM landing-page navigation in acquisition (off: it did not earn its turns)."
    ),
    "OUROBOROS_DOWNLOAD_FALLBACK": _k(
        bool, True, RUN, "Retry a refused PDF download through the fallback fetcher."
    ),
    "OUROBOROS_OA_RECOVER_PAPERS": _k(
        int, 6, RUN, "Records the recovery lane tries per round (first pass).", floor=0
    ),
    "OUROBOROS_OA_NEW_LOCATIONS": _k(
        int, 6, RUN, "Records with new OA leads recovery tries per round.", floor=0
    ),
    "OUROBOROS_OA_RECHECK_STALE": _k(
        int, 2, RUN, "Stale stored links recovery re-checks per round.", floor=0
    ),
    "OUROBOROS_OA_REPASS_PAPERS": _k(
        int, 2, RUN, "Records recovery re-passes per round.", floor=0
    ),
    "OUROBOROS_OA_REPASS_DAYS": _k(
        float, 30.0, RUN, "Days before an unrecovered record is re-passed.", floor=0.0
    ),
    "OUROBOROS_OA_RETRY_AFTER_DAYS": _k(
        float, 1.0, RUN, "Base days before a failed recovery is retried; 0 disables the lane.",
        floor=0.0,
    ),
    "OUROBOROS_BIBLIO_MINE_PAPERS": _k(
        int, 10, RUN, "Papers whose bibliographies the citation lane mines per round.", floor=0
    ),
    "OUROBOROS_BIBLIO_MINE_REVIEWS": _k(
        bool, False, RUN, "Mine the bibliographies of review papers too."
    ),
    "OUROBOROS_BIBLIO_MIN_CITES": _k(
        int, 2, RUN, "Citations from the corpus a cited work needs to be promoted."
    ),
    "OUROBOROS_BIBLIO_REVIEW_MIN_CITES": _k(
        int, 2, RUN, "The same threshold for works cited by reviews."
    ),
    "OUROBOROS_BIBLIO_PER_ROUND": _k(
        int, 40, RUN, "Cited works promoted to candidates per round."
    ),
    "OUROBOROS_BIBLIO_MAX_CANDIDATES": _k(
        int, 2000, RUN, "Cap on candidates citation mining may promote in all."
    ),
    # ── OCR and the documents before it ──────────────────────────────
    "OUROBOROS_OCR_DRAIN_PDFS": _k(
        int, 4, RUN, "Papers the OCR lane claims per round; 0 turns the lane off.", floor=0
    ),
    "OUROBOROS_OCR_DRAIN_PAGES": _k(
        int, 120, RUN, "Pages the OCR lane reads per round; 0 turns the lane off.", floor=0
    ),
    "OUROBOROS_EXTRACT_PAGES": _k(
        int, 25, RUN, "Pages per OCR tool call (a segment of a long document).", floor=1
    ),
    "OUROBOROS_EXTRACT_ITEM_TIMEOUT_S": _k(
        int, 600, RUN, "Seconds one OCR tool call may run."
    ),
    "OUROBOROS_LONG_SCREEN": _k(
        bool, True, RUN, "Screen long documents with the corpus judge before OCR."
    ),
    "OUROBOROS_LONG_SCREEN_PAGES": _k(
        int, 150, RUN, "Pages from which a document counts as long (screened before OCR)."
    ),
    "OUROBOROS_LONG_SCREEN_DAILY_CAP": _k(
        int, 200, RUN, "Long-document screens a day."
    ),
    "OUROBOROS_PDF_SLICE": _k(
        bool, True, RUN, "Slice multi-work PDFs to the paper's own pages before OCR."
    ),
    "OUROBOROS_PDF_SLICE_PAD": _k(
        int, 4, RUN, "Pages kept after a sliced article's last page."
    ),
    "OUROBOROS_PDF_SLICE_DAILY_CAP": _k(int, 100, RUN, "Pre-OCR slices a day."),
    "OUROBOROS_PREOCR_DPI": _k(int, 160, RUN, "DPI of the page-one render the screens read."),
    "OUROBOROS_TRIAGE_VL_MAX_TOKENS": _k(
        int, 300, RUN, "Answer tokens of the page-one vision triage."
    ),
    "OUROBOROS_OCR_LOOP_REPAIR": _k(
        bool, True, RUN, "The OCR-loop repair lane (judge + backup reader)."
    ),
    "OUROBOROS_OCR_LOOP_JUDGE_DAILY_CAP": _k(
        int, 400, RUN, "OCR-loop judge escalations a day."
    ),
    "OUROBOROS_MAX_EXTRACT_PAGES": _k(
        int, 300, RUN, "OCR tool: documents above this many pages go to a human (book)."
    ),
    "OUROBOROS_DHASH_MAX_DIST": _k(
        int, 2, RUN, "OCR tool: 8x8 dHash distance at which two figure crops may be duplicates."
    ),
    "OUROBOROS_DHASH_CONFIRM_DIST": _k(
        int, 8, RUN, "OCR tool: 16x16 dHash distance confirming a duplicate crop."
    ),
    "OUROBOROS_PAGE_MODE_MAX_TOKENS": _k(
        int, 3584, RUN, "OCR tool: answer tokens of a whole-page read."
    ),
    "OUROBOROS_PAGE_MODE_SCRIPT_MAX": _k(
        float, 0.10, RUN, "OCR tool: share of non-page-mode script above which a page reads by region."
    ),
    "OUROBOROS_OCR_TEXT_MODE": _k(
        str, "region", RUN, "OCR tool: text extraction shape (region | page | auto)."
    ),
    # ── curation: figures, tables, review, packing, translation ──────
    "OUROBOROS_FIGTEXT_FIGS": _k(
        int, 6, RUN, "Figures the figtext lane reads per round; 0 turns it off.", floor=0
    ),
    "OUROBOROS_FIGS_AFTER_REVIEW": _k(
        int, 50, RUN, "Figures from which a paper is reviewed on its text first; 0 = figures first.",
        floor=0,
    ),
    "OUROBOROS_TABLE_TRIAGE": _k(bool, True, RUN, "The table-triage lane."),
    "OUROBOROS_TABLE_TRIAGE_TABLES": _k(
        int, 4, RUN, "Tables triaged per round.", floor=1
    ),
    "OUROBOROS_CURATE_PAPERS": _k(
        int, 1, RUN, "Papers a curate lane takes per round; 0 turns it off.", floor=0
    ),
    "OUROBOROS_CURATE_SEAT_TOKENS": _k(
        int, 65_536, RUN, "The local curate seat in tokens when the fleet names none."
    ),
    "OUROBOROS_CURATE_DOC_CHARS": _k(
        int, None, RUN, "Curator document budget in characters; unset = sized from the seat.",
        floor=0,
    ),
    "OUROBOROS_AMBIGUITY_REVIEW": _k(
        str, "local", RUN, "Second look at ambiguous verdicts: local (local lanes) | all | off."
    ),
    "OUROBOROS_PACK_WINDOW_TOKENS": _k(
        int, 18_000, RUN, "Target tokens of one pack window.", floor=1
    ),
    "OUROBOROS_PACK_WINDOW_CAP": _k(
        int, 25_000, RUN, "Largest pack window in tokens (at least the target).", floor=1
    ),
    "OUROBOROS_WINDOW_REPAIR_ROUNDS": _k(
        int, 2, RUN, "Repair rounds for a pack's missed windows.", floor=0
    ),
    "OUROBOROS_OVERSIZE_CUT": _k(
        bool, True, RUN, "Cut documents too large for every curate seat with the cloud reader."
    ),
    "OUROBOROS_OVERSIZE_CUT_DAILY_CAP": _k(int, 40, RUN, "Oversize cuts a day."),
    "OUROBOROS_OVERSIZE_CUT_MAX_TURNS": _k(
        int, 40, RUN, "Agent turns one oversize cut may take."
    ),
    "OUROBOROS_TRANSLATE_CHUNKS": _k(
        int, 8, RUN, "Chunks the translate lane takes per round; 0 turns it off.", floor=0
    ),
    "OUROBOROS_VISION_MIN_PIXELS": _k(
        int, 1_000_000, RUN, "Figure reader: crops below this many pixels are upscaled."
    ),
    "OUROBOROS_VISION_MAX_SIDE": _k(
        int, 3190, RUN, "Figure reader: the long side an upscale stops at."
    ),
    # ── inference client and reasoning ───────────────────────────────
    "OURO_TRANSIENT_RETRIES": _k(
        int, 3, RUN, "Retries of a transient inference failure (capacity, connection)."
    ),
    "OURO_EVAL_STUCK_S": _k(
        float, 300.0, RUN, "Seconds a prompt evaluation may run before the watchdog cancels it."
    ),
    "OURO_REASONING_OFF": _k(
        bool, False, RUN, "Send no reasoning effort anywhere (the baseline arm of an A/B run)."
    ),
    "OURO_ADAPTIVE_REASONING": _k(
        bool, False, RUN, "Raise the effort of the steps OURO_REASONING_HIGH_STEPS names."
    ),
    "OURO_REASONING_HIGH_STEPS": _k(
        str, "", RUN, "Comma-separated step names that think at high effort (adaptive reasoning)."
    ),
    # ── the machine ──────────────────────────────────────────────────
    "OUROBOROS_DISABLE_LANES": _k(
        str, "", MACHINE, "Comma-separated lane names off on this station (\"ocr\" = every OCR lane)."
    ),
    "OUROBOROS_CONTACT_EMAIL": _k(
        str, "", MACHINE,
        "Contact address the scholarly APIs' polite pools see; unset = ~/.ouroboros_contact, "
        "else a placeholder (warned).",
    ),
    "OUROBOROS_CORE_API_KEY": _k(
        str, "", MACHINE, "CORE API key; unset = ~/.coreacuk_key."
    ),
    "OUROBOROS_CLAUDE_BIN": _k(
        str, "", MACHINE, "The Claude CLI; unset = the boss entry's, PATH, ~/.local/bin."
    ),
    "OUROBOROS_LLMVP_URL": _k(
        str, "http://localhost:8008", MACHINE, "Base URL of the LLMVP server the host tools call."
    ),
    "OUROBOROS_LLAMA_SERVER": _k(
        str, "llama-server", MACHINE, "OCR tool: the llama-server binary (llamacpp backend)."
    ),
    "OUROBOROS_PADDLE_GGUF": _k(
        str, None, MACHINE, "OCR tool: PaddleOCR-VL GGUF; unset = tools/pdf_extract/models/."
    ),
    "OUROBOROS_PADDLE_MMPROJ": _k(
        str, None, MACHINE, "OCR tool: PaddleOCR-VL mmproj; unset = tools/pdf_extract/models/."
    ),
    "OUROBOROS_PADDLE_MLX": _k(
        str, None, MACHINE, "OCR tool: PaddleOCR-VL MLX weights; unset = tools/pdf_extract/models/."
    ),
    "OUROBOROS_OCR_LAYOUT_URL": _k(
        str, "", MACHINE, "OCR tool: layout_server.py base URL (another box's GPU)."
    ),
    "OUROBOROS_OCR_LAYOUT_DEVICE": _k(
        str, "", MACHINE, "OCR tool: paddle device for the in-process layout model, e.g. gpu:0."
    ),
    "OUROBOROS_CHROMIUM": _k(
        str, "/usr/lib/chromium/chromium", MACHINE, "browser_fetch: the Chromium binary."
    ),
    "OUROBOROS_SOFFICE": _k(
        str, "flatpak run --filesystem=/tmp org.libreoffice.LibreOffice", MACHINE,
        "supplement_records: the LibreOffice command (office supplements to PDF).",
    ),
    "OUROBOROS_CLOSED_ROOT": _k(
        str, "~/corpora/ouroboros-closed", MACHINE, "closed_shelf: the closed shelf's corpus root."
    ),
    "OUROBOROS_RUNS": _k(
        str, "~/ouroboros-runs", MACHINE, "Where run artefacts live (tier arms, chat state, blind panels); never /tmp."
    ),
    "OUROBOROS_MISSION_ARCHIVE": _k(
        str, None, MACHINE,
        "Where archived missions go (`mission clean --archive` with no directory, a tier arm's old "
        "workspace); unset = mission_archive under OUROBOROS_RUNS.",
    ),
    "OUROBOROS_FLIGHTS": _k(
        str, "~/tier_flights", MACHINE,
        "Where the judging flights' packets and keys/ live; `mission clean` searches the keys.",
    ),
    "OUROBOROS_TIER_STANDARDS": _k(
        str, None, MACHINE,
        "The YAML file naming the standards `tier flight` flies against; unset = "
        "dev/blind_panel/anchors/v2.0/standards.yaml.",
    ),
    "OURO_LLMVP": _k(
        str, None, MACHINE, "The LLMVP GraphQL endpoint the benchmark adapters use; unset = the agent's default."
    ),
    "OURO_FLOW_SET": _k(
        str, "", MACHINE, "Flow set every `mission create` on this machine uses (over YAML and flags)."
    ),
    "OURO_HISTORY": _k(
        str, "", MACHINE, "History recording mode over the CLI and the mission (full | metrics | off)."
    ),
    "OURO_HISTORY_REDACT": _k(
        bool, False, MACHINE, "Redact secrets from the history store's rows."
    ),
}
# fmt: on


class KnobError(ValueError):
    """An unknown knob, a machine knob set by a mission, or a value of the wrong type."""


def parse(name: str, raw: Any) -> Any:
    """`raw` (a string from the environment or the CLI, or a YAML scalar) as
    `name`'s type, floored. Raises KnobError when it does not parse."""
    spec = _spec(name)
    if isinstance(raw, str):
        raw = raw.strip()
    try:
        if spec.type is bool:
            if isinstance(raw, bool):
                return raw
            text = str(raw).lower()
            if text in _TRUE:
                return True
            if text in _FALSE:
                return False
            raise ValueError(f"not a switch (one of {_TRUE + _FALSE})")
        if spec.type is int:
            if isinstance(raw, bool) or (
                isinstance(raw, float) and not raw.is_integer()
            ):
                raise ValueError("not an integer")
            value: Any = int(raw)
        elif spec.type is float:
            if isinstance(raw, bool):
                raise ValueError("not a number")
            value = float(raw)
        else:
            if isinstance(raw, (dict, list)):
                raise ValueError("not a string")
            return str(raw)
    except (TypeError, ValueError) as e:
        raise KnobError(f"{name}={raw!r}: {e}") from None
    if spec.floor is not None and value < spec.floor:
        value = spec.type(spec.floor)
    return value


def _spec(name: str) -> Knob:
    try:
        return KNOBS[name]
    except KeyError:
        raise KnobError(
            f"unknown knob {name!r} (`ouroboros.py knobs` lists them)"
        ) from None


#: The knobs of the mission this process runs (config.knobs), bound at start
#: and on each live change.
_bound: dict[str, Any] = {}


def bind(values: Optional[Mapping[str, Any]]) -> None:
    """Make `values` (a mission's config.knobs) the mission values knob() reads."""
    _bound.clear()
    _bound.update(values or {})


def _mission_values(mission: Any) -> Mapping[str, Any]:
    if mission is None:
        return _bound
    if isinstance(mission, Mapping):
        return mission
    config = getattr(mission, "config", mission)
    return getattr(config, "knobs", None) or {}


def lookup(
    name: str, mission: Any = None, env: Optional[Mapping[str, str]] = None
) -> tuple[Any, str]:
    """(value, source) of `name`: source is "mission", "env" or "default".
    `env` stands in for os.environ (a tool passing a child's environment)."""
    spec = _spec(name)
    if spec.scope == RUN:
        values = _mission_values(mission)
        if name in values:
            try:
                return parse(name, values[name]), "mission"
            except KnobError as e:
                logger.warning("%s -- the mission's value is ignored", e)
    raw = (os.environ if env is None else env).get(name)
    if raw is not None and str(raw).strip():
        try:
            return parse(name, raw), "env"
        except KnobError as e:
            logger.warning("%s -- falling back to %r", e, spec.default)
    return spec.default, "default"


def knob(
    name: str, mission: Any = None, env: Optional[Mapping[str, str]] = None
) -> Any:
    """`name`'s value now: the mission's (run knobs; `mission` = a mission, its
    config or a mapping, default the bound one), else the environment's (`env`
    or os.environ), else the default."""
    return lookup(name, mission, env)[0]


def validate(values: Any) -> list[str]:
    """Every problem with a mission's `knobs` block (empty list = valid)."""
    if not isinstance(values, Mapping):
        return ["knobs is not a mapping"]
    errs = []
    for name, value in values.items():
        try:
            if _spec(name).scope != RUN:
                raise KnobError(f"{name} is a machine knob: set it in the environment")
            parse(name, value)
        except KnobError as e:
            errs.append(str(e))
    return errs


def normalized(values: Mapping[str, Any]) -> dict[str, Any]:
    """A valid `knobs` block with each value as its knob's type."""
    errs = validate(values)
    if errs:
        raise KnobError("; ".join(errs))
    return {name: parse(name, value) for name, value in values.items()}


def env_values(values: Mapping[str, Any]) -> dict[str, str]:
    """A `knobs` block's run knobs as environment variable strings."""
    out = {}
    for name, value in values.items():
        spec = KNOBS.get(name)
        if spec is None or spec.scope != RUN:
            continue
        out[name] = ("1" if value else "0") if isinstance(value, bool) else str(value)
    return out


def env_overlay() -> dict[str, str]:
    """The bound mission values as environment variables, for the host tools
    this process spawns (they read knobs from the environment)."""
    return env_values(_bound)


def table(mission: Any = None) -> list[dict]:
    """One row per knob: name, scope, type, default, value now, source, doc."""
    rows = []
    for name, spec in KNOBS.items():
        value, source = lookup(name, mission)
        rows.append({"name": name, "scope": spec.scope, "type": spec.type.__name__,
                     "default": spec.default, "value": value, "source": source,
                     "doc": spec.doc})  # fmt: skip
    return rows
