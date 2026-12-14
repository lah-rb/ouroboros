"""Canned scholarly-API answers shared by the discovery tests
(tests/test_scholarly_actions.py, tests/test_query_ledger.py): one search
hit per source, all the same work, and the canned search endpoints."""

from __future__ import annotations

from agent.effects.protocol import HttpResult

_S2_HIT = {
    "paperId": "s2abc",
    "title": "GB segregation in CoCrFeNi",
    "abstract": "We study grain boundary segregation in a high entropy alloy.",
    "year": 2024,
    "venue": "Acta Mat",
    "authors": [{"name": "A. Smith"}],
    "externalIds": {"DOI": "10.1000/hea.1"},
    "openAccessPdf": {"url": "https://oa.org/hea1.pdf"},
}

_OPENALEX_HIT = {
    "id": "https://openalex.org/W1",
    "doi": "https://doi.org/10.1000/hea.1",
    "title": "GB segregation in CoCrFeNi",
    "abstract_inverted_index": {"Grain": [0], "boundary": [1], "study": [2]},
    "publication_year": 2024,
    "primary_location": {"source": {"display_name": "Acta Mat"}},
    "authorships": [{"author": {"display_name": "A. Smith"}}],
    "best_oa_location": {"pdf_url": "", "license": "cc-by"},
    "ids": {"openalex": "W1"},
    "language": "en",
}


_CORE_HIT = {
    "title": "GB segregation in CoCrFeNi",
    "abstract": "Repository copy of the same work.",
    "yearPublished": 2024,
    "publisher": "Acta Mat",
    "authors": [{"name": "A. Smith"}],
    "doi": "10.1000/hea.1",
    "downloadUrl": "https://core.ac.uk/download/999.pdf",
    "language": {"code": "en"},
}


def _http(s2_hits=None, oa_hits=None, core_hits=None):
    return {
        "https://api.semanticscholar.org/graph/v1/paper/search": HttpResult(
            status=200, url="s2", json_data={"data": s2_hits or []}
        ),
        "https://api.openalex.org/works": HttpResult(
            status=200, url="oa", json_data={"results": oa_hits or []}
        ),
        "https://api.core.ac.uk/v3/search/works": HttpResult(
            status=200, url="core", json_data={"results": core_hits or []}
        ),
    }
