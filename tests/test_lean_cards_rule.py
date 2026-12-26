"""The rule of dev/moe_stream/runtime_lean/lean_cards.py `verdict`, by which the cards say whether a session that spans routing leans is
harmed, on movements of known size: written before any reading on the cards (2026-12-25).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = (
    Path(__file__).resolve().parent.parent / "dev/moe_stream/runtime_lean/lean_cards.py"
)
_SPEC = importlib.util.spec_from_file_location("lean_cards", _PATH)
lean_cards = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lean_cards)

NO_HARM, HARM, CANNOT_SAY = 0, 1, 3


def _span(el, le, fall=0.005, grow=1.0, surprises=0, n=768):
    """Positions whose exact token over the leaned past (EL) lies about ``el`` nats from the reference, a leaned one over
    the exact past (LE) ``le``, and staying at the lean 0.05."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        kl = {
            k: float(m * rng.lognormal(0, 0.6))
            for k, m in (("EL", el), ("LL", 0.05), ("LE", le), ("EE'", 0.002), ("LL'", 0.05))  # fmt: skip
        }
        kl["EL"] *= 1 + (grow - 1) * i / n
        ee = float(np.log(rng.uniform(0.2, 0.9)))
        lost = {"EE": 0.0, "EE'": 0.0, "EL": fall, "LL": 0.02, "LE": 0.02, "LL'": 0.02}
        written = {k: ee - v + (rng.normal(0, 0.1) if v else 0) for k, v in lost.items()}  # fmt: skip
        if i < surprises:
            written["EL"] = ee - 6
        rows.append({"pos": i, "top": 0.6, "written": written, "kl": kl})
    return {"complete": True, "rows": rows}


@pytest.mark.parametrize(
    "span, word",
    [
        (_span(0.02, 0.04), NO_HARM),
        (_span(0.10, 0.04), HARM),
        (_span(0.02, 0.10), HARM),
        (_span(0.02, 0.04, surprises=9), HARM),
        (_span(0.02, 0.04, grow=5), CANNOT_SAY),
        (_span(0.02, 0.04, fall=0.08), CANNOT_SAY),
        (_span(0.02, 0.04, n=60), CANNOT_SAY),
        ({**_span(0.02, 0.04), "complete": False}, CANNOT_SAY),
    ],
    ids=["closer than staying", "farther than staying", "a step up that is farther", "surprises of its own",
         "it grows", "the written words fall", "too few positions", "not finished"],
)  # fmt: skip
def test_the_rule_reads_a_movement_of_known_size(span, word):
    assert lean_cards.verdict(span, say=lambda *_: None) == word
