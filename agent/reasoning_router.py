"""Per-turn reasoning-effort routing (adaptive_thinking).

┌─ THE EFFORT LINE (2026-12-04, dev/effort_line/DESIGN.md) ──────────────────┐
│ Everything below that says "level" now resolves to an EFFORT: one integer  │
│ 0-100 that the step asks for, which LLMVP fits to the serving format's own │
│ settings (nearest point; ties go higher). Cue-authored steps declare       │
│ ``effort: <int>``; the high-steps list asks 75; the trained router's two   │
│ classes map through LLMVP's fixed table (low 10, medium 50). The level     │
│ names survive only in that table (agent/effort.py) and in the history      │
│ below. 0 means "no thinking where the model can switch it off" — a real    │
│ request, so every check here is ``is not None``, never truth.              │
└────────────────────────────────────────────────────────────────────────────┘

┌─ THE LEARNED ROUTER (rule 3) IS **EXPERIMENTAL** — demoted 2026-07-25 ──────┐
│ Do not enable it for production runs or treat its output as a quality win.  │
│ Rules 1-2 (cue-authored levels, high-steps list) are NOT demoted and stay   │
│ default-on: they RAISE thinking at known-hard steps and their evidence is   │
│ independent (fibonacci 5/6->6/6; judge deliberating 807 tok vs a 24-tok     │
│ rubber stamp).                                                              │
│                                                                            │
│ Three findings behind the demotion (full writeup + the tree-walk plan that  │
│ replaces this: dev/ADAPTIVE_THINKING_STATUS.md):                            │
│                                                                            │
│ 1. The shipped artifact has classes ['low','medium'] ONLY. The pilot DID    │
│    find highs (87/20/13) but JUDGE_STANDARD v1.0's pairwise gate            │
│    quarantined them pending panels that never ran, so training went binary. │
│    THE ROUTER CANNOT ESCALATE TO HIGH — no threshold or gate_levels change  │
│    can fix that, the class does not exist.                                  │
│ 2. It has been effectively INERT since ~2026-07-17. Replaying the fixed     │
│    artifact over 61k historical prompts: 25-70% activation through early    │
│    July, 0-3% after. The 2026-07-25 boss run measured 199 low / 1 medium    │
│    out of 200 live. (Confound: contract_swarm landed 07-17, so workload     │
│    mix moved too; not resolved.)                                            │
│ 3. The -42% decode/turn canary that justified shipping is WITHDRAWN. It was │
│    measured 07-15, right before the flattening, and "always routes low" is  │
│    observationally identical to a fixed low policy — i.e. gpt-oss being     │
│    FASTER at low, not smarter when adaptive. Nothing in the record          │
│    separates those hypotheses.                                              │
│                                                                            │
│ Blast-radius note CORRECTED 2026-08-16 (operator): step-3.7's thinking is   │
│ ALWAYS-ON with a low/med/high depth dial — routed-low means "shallower"     │
│ there too, same as harmony/gemma, not "no reasoning at all" as previously   │
│ claimed here. Explicit low on mechanical steps is therefore safe fleet-wide │
│ and is now house policy (menu picks, enumerations, query planning).         │
│                                                                            │
│ IF YOU ENABLE THIS: log the activation rate. An inert router and a          │
│ decisive one produce identical logs today, which is why 2 above went        │
│ unnoticed for nine days.                                                    │
└────────────────────────────────────────────────────────────────────────────┘

Chooses the gpt-oss reasoning effort (low/medium/high) per inference step, so
mechanical turns stop paying for long CoT. The server applies the level via
the validated reasoning head-swap (``config.model.reasoning_head_swap``):
sessions install at turn 0 and SPLICE mid-session; stateless completions get
the level head installed per request. The trained TF-IDF router (rung 3) is
session-domain only; explicit config and the high-steps list steer both paths.

Resolution order (first hit wins):

1. Explicit ``effort`` in the step's config (cue-authored, e.g. a charter
   step declaring ``effort: 75``; until 2026-12-04 ``reasoning: "high"``).
   A leftover ``reasoning`` name in a Python-built config is read through
   the fixed table with a warning (the CUE schema refuses it outright).
2. Step name listed in ``OURO_REASONING_HIGH_STEPS`` — the structural "high
   sprinkle" for important planning steps (comma-separated); asks 75.
3. Step name listed in ``OURO_ROUTER_STEPS`` (default ``plan_interaction``) —
   the trained low/medium router: word+char TF-IDF union + logistic regression
   over the rendered turn prompt. Champion of the 2026-07 bake-off on
   task-held-out data (macro-F1 .622; route-low precision .976 at 38% coverage
   at the default threshold; see dev/archive/docs/ADAPTIVE_REASONING_DECISION_LAYER.md).
   ``P(medium) >= OURO_ROUTER_THR`` (default 0.4) -> medium (50), else low
   (10).
4. Otherwise None -> no effort is attached and the server's RESTING setting
   applies (config.model.thinking_mode, ``default_effort`` since 2026-12-04 —
   an empirical per-model fit, e.g. low on gpt-oss and muse today). None
   means "nothing requested", not "no-think" (that is effort 0); medium is a
   first-class level (operator clarification 2026-08-16 — the earlier
   never-medium note was a misunderstanding).

Everything is INERT unless ``OURO_ADAPTIVE_REASONING=1``: no artifact load, no
behavior change (the dormant-flag pattern). A missing/broken artifact disables
rule 3 with a one-time warning rather than failing the mission.
"""

import logging
import os
from pathlib import Path
from typing import Any, Optional

from agent.effort import LEGACY_NAMES, coerce_effort

logger = logging.getLogger(__name__)

# Running tally of router decisions for the activation-rate log line. Process
# -local and best-effort — it answers "is this router alive?", not accounting.
_decisions: dict[str, int] = {"low": 0, "medium": 0}

# xhigh added 2026-08-16 — increasingly common in the local space (muse's
# card documents it; its head-swap port maps it). Families without an
# xhigh mapping degrade to no-swap server-side (heads.get -> None).
# 2026-12-04: the levels are retired for the effort line. The rungs below
# that still produce a NAME (the high-steps list, the trained classifier's
# two classes) map it through LLMVP's fixed table — one table, no
# per-model guessing.
HIGH_STEPS_EFFORT = LEGACY_NAMES["high"]  # 75
_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = "models/reasoning_router_v1.joblib"

# path -> artifact dict, or None after a failed load (negative cache: one warning).
_artifact_cache: dict[str, Optional[dict]] = {}


def _enabled() -> bool:
    return os.environ.get("OURO_ADAPTIVE_REASONING", "") == "1"


def _csv_env(name: str, default: str = "") -> set[str]:
    return {s.strip() for s in os.environ.get(name, default).split(",") if s.strip()}


def _threshold() -> float:
    raw = os.environ.get("OURO_ROUTER_THR", "0.4")
    try:
        return float(raw)
    except ValueError:
        logger.warning("OURO_ROUTER_THR=%r is not a float; using 0.4", raw)
        return 0.4


def _load_artifact(path_str: str) -> Optional[dict]:
    if path_str in _artifact_cache:
        return _artifact_cache[path_str]
    path = Path(path_str)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    artifact: Optional[dict] = None
    try:
        import joblib

        loaded = joblib.load(path)
        if not all(k in loaded for k in ("vectorizer", "clf", "medium_idx")):
            raise ValueError(f"artifact missing keys: {sorted(loaded)}")
        artifact = loaded
        logger.info(
            "reasoning_router: loaded %s (%s)",
            path,
            loaded.get("meta", {}).get("built", "no meta"),
        )
    except Exception as exc:  # noqa: BLE001 — router must never sink a mission
        logger.warning(
            "reasoning_router: cannot load %s (%s); router disabled", path, exc
        )
    _artifact_cache[path_str] = artifact
    return artifact


def _explicit_effort(step_name: str, step_config: dict[str, Any]) -> Optional[int]:
    """The step's cue-authored effort, or None when it declares none.

    A legacy ``reasoning`` name (a Python-built config; CUE refuses the key
    since 2026-12-04) is read through the fixed table with a warning rather
    than dropped: silently serving the default instead of a pinned level is
    the failure this router's history keeps recording. An unreadable value is
    ignored LOUDLY — the router must never sink a mission.
    """
    key = "effort" if step_config.get("effort") is not None else "reasoning"
    raw = step_config.get(key)
    if raw is None:
        return None
    try:
        effort = coerce_effort(raw)
    except ValueError as exc:
        logger.warning(
            "reasoning_router: step=%s has an unreadable %s %r (%s) — ignored",
            step_name,
            key,
            raw,
            exc,
        )
        return None
    if key == "reasoning" and effort is not None:
        logger.warning(
            "reasoning_router: step=%s still declares reasoning %r — read as "
            "effort %d; migrate it to `effort`",
            step_name,
            raw,
            effort,
        )
    return effort


def resolve_effort(
    step_name: str,
    step_config: Optional[dict[str, Any]],
    prompt: str,
    session: bool,
) -> Optional[int]:
    """Return the reasoning effort (0-100) for this turn, or None for the
    server default. 0 is a real answer ("no thinking"): test with
    ``is not None``.

    ``session`` must reflect whether the call actually routes through a
    memoryful inference session — the head-swap only exists on that path.
    """
    # Global kill-switch: OURO_REASONING_OFF=1 restores pre-feature behavior
    # exactly (every rung, including cue-authored highs) — the baseline arm of
    # A/B runs, and the operational escape hatch.
    if os.environ.get("OURO_REASONING_OFF", "") == "1":
        return None

    # Explicit cue-authored ``effort`` (formerly ``reasoning``) is static step
    # config — honored like temperature, NOT gated behind the adaptive flag
    # (the flag gates the adaptive machinery below, not flow-author intent).
    # Works on BOTH paths: sessions swap/splice the head; stateless
    # completions carry the field too.
    explicit = _explicit_effort(step_name, step_config or {})
    if explicit is not None:
        logger.info("reasoning_router: step=%s explicit -> %d", step_name, explicit)
        return explicit

    if not _enabled():
        return None

    if step_name in _csv_env("OURO_REASONING_HIGH_STEPS"):
        logger.info(
            "reasoning_router: step=%s high-steps list -> %d",
            step_name,
            HIGH_STEPS_EFFORT,
        )
        return HIGH_STEPS_EFFORT

    # The trained router below is session-domain (plan_interaction turn
    # prompts); stateless steps stop here.
    if not session:
        return None

    if step_name in _csv_env("OURO_ROUTER_STEPS", "plan_interaction"):
        artifact = _load_artifact(
            os.environ.get("OURO_REASONING_ROUTER", DEFAULT_ARTIFACT)
        )
        if artifact is None:
            return None
        p_medium = float(
            artifact["clf"].predict_proba(artifact["vectorizer"].transform([prompt]))[
                0
            ][artifact["medium_idx"]]
        )
        level = "medium" if p_medium >= _threshold() else "low"
        # ACTIVATION RATE is the one number that tells a working router from a
        # dead one. Its absence is why the 2026-07-17 flattening went unnoticed
        # for nine days: "decided low" and "cannot decide anything" log
        # identically per call, and only the RATE separates them. Emitted as a
        # running tally so a single grep of any run answers "was the router
        # actually routing?" — see dev/ADAPTIVE_THINKING_STATUS.md §9.
        _decisions[level] += 1
        total = _decisions["low"] + _decisions["medium"]
        logger.info(
            "reasoning_router: step=%s p_medium=%.3f -> %s (effort %d) "
            "[activation %d/%d = %.1f%%]",
            step_name,
            p_medium,
            level,
            LEGACY_NAMES[level],
            _decisions["medium"],
            total,
            100.0 * _decisions["medium"] / total,
        )
        # The artifact's classes are level NAMES (it was trained on them);
        # the request is the name's place on the line by the fixed table.
        return LEGACY_NAMES[level]

    return None
