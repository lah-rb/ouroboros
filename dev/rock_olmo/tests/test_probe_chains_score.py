"""probe_chains.score("name"): a species named with a parenthesis must be able to HIT (2026-10-20).

The scorer cut the answer at "(" before comparing, so "Monazite-(Ce)" written exactly read as NEAR:
5 of p23 s2a's 6 T-60 bands->name "misses" and all 97 NEARs per cue in the 1,666-species cue set."""

import pytest

pc = pytest.importorskip("probe_chains")

G = {"name": "Monazite-(Ce)"}


@pytest.mark.parametrize(
    "ans, want",
    [
        ("Monazite-(Ce)", "HIT"),
        ("monazite-(ce)", "HIT"),
        ('Monazite-(Ce)" formula', "HIT"),
        ("Monazite-(Ce). It is", "HIT"),
        ("Monazite-(Nd)", "MISS"),
        ("a Monazite-(Ce) grain", "NEAR"),
    ],
)
def test_a_parenthesised_name_scores_on_the_whole_name(ans, want):
    assert pc.score("name", ans, G) == want


@pytest.mark.parametrize(
    "ans, want",
    [("Calcite", "HIT"), ("Calcite (CaCO3)", "HIT"), ("Calcite.", "HIT"), ("Calcite-like", "NEAR"), ("Aragonite", "MISS")],
)
def test_plain_names_score_as_before(ans, want):
    assert pc.score("name", ans, {"name": "Calcite"}) == want
