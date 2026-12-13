"""tools/benchchem_refs.py: hub parsing, the mineral filter and link -> work resolution."""

from pathlib import Path

import tools.benchchem_refs as br


def test_links_resolve_to_dois_titles_and_ids():
    c = br.classify
    assert c("https://www.mdpi.com/2075-163X/11/4/367") == (
        "doi",
        "10.3390/min11040367",
    )
    assert c("https://www.mdpi.com/2073-4352/12/12/1746") == (
        "doi",
        "10.3390/cryst12121746",
    )
    assert c("https://www.mdpi.com/2075-163X/9/1/23/pdf") == (
        "doi",
        "10.3390/min9010023",
    )
    assert c("https://pubs.rsc.org/en/content/articlepdf/2025/ra/d5ra02029h?page=search") == (
        "doi", "10.1039/d5ra02029h")  # fmt: skip
    assert c("https://link.springer.com/article/10.1007/s00269-010-0365-4") == (
        "doi", "10.1007/s00269-010-0365-4")  # fmt: skip
    assert c("https://onlinelibrary.wiley.com/doi/full/10.1002/jrs.5504") == (
        "doi",
        "10.1002/jrs.5504",
    )
    assert c("https://arxiv.org/abs/1803.08207v2") == (
        "doi",
        "10.48550/arxiv.1803.08207",
    )
    kind, t = c(
        "https://www.researchgate.net/publication/350524656_Chemical_Analysis_of_Thermoluminescent_"
        "Colorless_Topaz_Crystal_Using_Laser-Induced_Breakdown_Spectroscopy"
    )
    assert kind == "title" and t.startswith(
        "chemical analysis of thermoluminescent colorless topaz"
    )
    assert "laser induced breakdown" in t
    assert c("https://pmc.ncbi.nlm.nih.gov/articles/PMC6022865/") == (
        "pmcid",
        "PMC6022865",
    )
    assert c("https://pubmed.ncbi.nlm.nih.gov/12953446/") == ("pmid", "12953446")
    assert c(
        "https://pubs.geoscienceworld.org/msa/ammin/article-abstract/93/5-6/765/44689/"
        "Quantitative-absorbance-spectroscopy-with"
    ) == ("prefix", "quantitative absorbance spectroscopy with")
    assert c("https://www.mccrone.com/mm/topaz/") == ("web", "")


def test_the_crawler_follows_minerals_and_one_hop_through_a_mineral_class():
    names = br.mineral_names(Path("/nonexistent")) | {"topaz", "kyanite", "orthoclase"}
    assert br.is_mineral("Topaz", names) and br.is_mineral("kyanite (Al2SiO5)", names)
    assert br.is_mineral("lapis lazuli", names) and not br.is_mineral(
        "isopropanol", names
    )
    assert br.BRIDGE.match("aluminosilicate") and br.BRIDGE.match("silica")
    assert not br.BRIDGE.match("acetone")


def test_a_hub_page_yields_its_name_related_products_and_outside_links():
    page = (
        "<html><head><title>Topaz Documentation Hub | BenchChem</title></head><body>"
        '<a href="/product/b1169500">Topaz (B1169500)</a>'
        '<a href="https://www.benchchem.com/product/b1234781/docs">kyanite <span>(B1234781)</span></a>'
        '<a href="/product/b130326">isopropanol (B130326)</a>'
        '<a href="https://www.mdpi.com/2075-163X/11/4/367">mdpi.com</a>'
        '<a href="https://www.mdpi.com/2075-163X/11/4/367">again</a>'
        '<a href="https://fonts.googleapis.com/css">font</a>'
        '<a href="https://www.benchchem.com/contactus">contact</a>'
        '<a href="https://example.org/a?x=1&amp;y=2">web</a>'
        "</body></html>"
    )
    hub = br.parse_hub(page)
    assert hub["name"] == "Topaz"
    assert hub["related"] == {
        "b1169500": "topaz",
        "b1234781": "kyanite",
        "b130326": "isopropanol",
    }
    assert hub["links"] == [
        "https://www.mdpi.com/2075-163X/11/4/367",
        "https://example.org/a?x=1&y=2",
    ]


def _work(oa_status, pdf=None, landing=None):
    loc = {"is_oa": oa_status != "closed", "pdf_url": pdf, "landing_page_url": landing}
    return {
        "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/x", "title": "Raman of olivine",
        "publication_year": 2020, "open_access": {"oa_status": oa_status},
        "best_oa_location": loc if oa_status != "closed" else None,
        "locations": [loc, {"is_oa": True, "pdf_url": None, "landing_page_url": "https://doi.org/10.1/x"}],
    }  # fmt: skip


def test_an_open_lead_books_for_the_recovery_lanes_tier_zero():
    w = {"doi": "10.1/x", "hubs": ["Olivine"], "label": "core", "form": "research", "reason": "r",
         "oa_url": "https://repo.example/handle/1/2"}  # fmt: skip
    rec = br.book_record(_work("green", pdf="https://repo.example/x.pdf"), w, "now")
    assert rec["status"] == "cataloged" and rec["access_status"] == "oa_unresolved"
    assert rec["oa_new_leads"] == [
        "https://repo.example/x.pdf",
        "https://repo.example/handle/1/2",
    ]
    assert rec["oa_pdf_url"] == "https://repo.example/x.pdf"
    assert not any(
        "doi.org" in u for u in rec["oa_new_leads"]
    ), "a DOI landing is no lead"
    assert rec["discovery_method"] == "benchchem_refs" and rec["benchchem"]["hubs"] == [
        "Olivine"
    ]
    assert rec["paper_key"] == "doi_10.1_x"


def test_a_closed_lead_books_closed_and_an_open_one_without_a_location_unresolved():
    w = {"doi": "10.1/x", "label": "relevant"}
    rec = br.book_record(_work("closed"), w, "now")
    assert rec["access_status"] == "closed" and not rec.get("oa_new_leads")
    rec = br.book_record(_work("bronze"), w, "now")
    assert rec["access_status"] == "oa_unresolved" and not rec.get("oa_new_leads")


def test_catalogue_names_match_minerals_but_not_reagents():
    names = {"talc", "kaolin", "lead", "copper", "hematite", "lapis lazuli", "quartz"}
    m = br.is_mineral
    assert (
        m("Talc powder", names)
        and m("Kaolin, washed", names)
        and m("Hematite (Fe2O3)", names)
    )
    assert m("Quartz sand 50-70 mesh", names) and m("Lapis lazuli", names)
    assert not m("Lead(II) acetate", names) and not m("Copper sulfate", names)
    assert not m("Talcum-free lotion", names)


def test_the_name_index_page_yields_products():
    page = (
        '<a href="https://www.benchchem.com/product/b1662879">Almitrine</a>'
        '<a href="/product/b1169984"> Topaz </a><a href="/product/b1/docs">docs</a>'
    )
    assert br.parse_index(page) == [("b1662879", "Almitrine"), ("b1169984", "Topaz")]


def test_cas_style_names_of_reagents_are_not_minerals():
    names = {"acetamide", "urea", "kaolin"}
    assert not br.is_mineral(
        "Acetamide, N-(4-methoxyphenyl)-2-[[4-phenyl]thio]-", names
    )
    assert not br.is_mineral("Acetamide", names) and not br.is_mineral("Urea", names)
    assert br.is_mineral("Kaolin, washed", names)


class _Page:
    """A urlopen() answer: a 200 with the given body."""

    status = 200

    def __init__(self, body: str):
        self._body = body.encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


_CHECK_PAGE = "<html><head><title>Verifying browser</title></head><body></body></html>"


def test_the_browser_check_page_is_a_block_and_no_cookie_is_sent(monkeypatch):
    """The site's "Verifying browser" interstitial arrives as HTTP 200. It is
    its own status, never a hub with zero links, and the request carries no
    cookie that would preset the check."""
    seen = []

    def urlopen(req, timeout=None):
        seen.append(req)
        return _Page(_CHECK_PAGE)

    monkeypatch.setattr(br.urllib.request, "urlopen", urlopen)
    assert br.fetch("https://www.benchchem.com/product/b1169984/docs") == (
        br.BROWSER_CHECK,
        "",
    )
    assert seen[0].get_header("Cookie") is None
    assert "Ouroboros-corpus-builder" in seen[0].get_header("User-agent")
    monkeypatch.setattr(br.urllib.request, "urlopen", lambda req, timeout=None: _Page(
        "<html><head><title>Topaz Documentation Hub | BenchChem</title></head></html>"
    ))  # fmt: skip
    status, page = br.fetch("https://www.benchchem.com/product/b1169500/docs")
    assert status == 200 and "Topaz" in page


def test_a_crawl_stops_at_the_browser_check_and_books_nothing(
    monkeypatch, tmp_path, capsys
):
    import argparse

    monkeypatch.setattr(
        br.urllib.request, "urlopen", lambda req, timeout=None: _Page(_CHECK_PAGE)
    )
    monkeypatch.setattr(br, "DELAY_S", 0.0)
    # Not the operator's mineral list under ~/corpora (read until 2026-12-13).
    monkeypatch.setattr(br, "IMA", tmp_path / "minerals_ima.jsonl")
    args = argparse.Namespace(
        out=str(tmp_path),
        seed=["b1169984"],
        from_index=False,
        max_hubs=1,
        max_fetches=3,
    )
    assert br.cmd_crawl(args) == 2
    assert "full browser environment" in capsys.readouterr().out
    log = tmp_path / "crawl.jsonl"
    assert not log.exists() or log.read_text() == ""
    assert not list((tmp_path / "hubs").glob("*.html.gz"))
