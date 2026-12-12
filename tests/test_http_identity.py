"""Who the agent and its host tools are on the wire: one contact address, one User-Agent, one pacer.

- contact_email(): the knob, else ~/.ouroboros_contact, else the placeholder (warned once per process).
- user_agent(): the one string every request sends (API calls, pages, downloads; the agent and the tools),
  with the contact as `mailto`, without it while only the placeholder is available. Pinned on the header a
  fake transport (or a stubbed urlopen) receives.
- polite_request's request budget is the caller's named choice: the mission's lanes read the knob, a host
  tool passes NO_REQUEST_BUDGET and is never refused.

The address used here is made up; the real one never enters a test.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.request

import httpx
import pytest

from agent import credentials
from agent.actions import scholarly_actions as sa
from agent.actions.http_pacer import HostPacer
from agent.effects.local import LocalEffects

CONTACT = "someone@example.org"
UA = f"Ouroboros-corpus-builder/1.0 (research corpus; mailto:{CONTACT})"
PDF = b"%PDF-1.4 x\ntrailer\n%%EOF\n"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home without a contact file and no knob: the placeholder case."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OUROBOROS_CONTACT_EMAIL", raising=False)
    credentials.contact_email.cache_clear()
    yield tmp_path
    credentials.contact_email.cache_clear()


@pytest.fixture
def contact(home, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONTACT_EMAIL", CONTACT)
    credentials.contact_email.cache_clear()
    return CONTACT


@pytest.fixture
def pacer(monkeypatch):
    """A pacer that never sleeps (the hosts' spacing is not under test)."""
    p = HostPacer(default_interval=0.0, intervals={})
    monkeypatch.setattr(sa, "_pacer_singleton", p)
    return p


def _recording_effects(tmp_path, seen: list, respond=None):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if respond:
            return respond(request)
        if request.url.path.endswith(".pdf"):
            return httpx.Response(
                200, content=PDF, headers={"content-type": "application/pdf"}
            )
        return httpx.Response(200, json={"results": [], "records": []})

    return LocalEffects(str(tmp_path), http_transport=httpx.MockTransport(handler))


# ── the contact address ──────────────────────────────────────────────


def test_contact_comes_from_the_knob_first(home, monkeypatch):
    (home / ".ouroboros_contact").write_text("file@example.org\n")
    monkeypatch.setenv("OUROBOROS_CONTACT_EMAIL", CONTACT)
    assert credentials.contact_email() == CONTACT


def test_contact_comes_from_the_file_when_the_knob_is_unset(home):
    (home / ".ouroboros_contact").write_text("  file@example.org\n")
    assert credentials.contact_email() == "file@example.org"
    assert credentials.user_agent() == (
        "Ouroboros-corpus-builder/1.0 (research corpus; mailto:file@example.org)"
    )


def test_the_placeholder_is_warned_once_and_left_out_of_the_user_agent(home, caplog):
    with caplog.at_level(logging.WARNING, logger="agent.credentials"):
        assert credentials.contact_email() == credentials.PLACEHOLDER_CONTACT
        credentials.contact_email()
        ua = credentials.user_agent()
    warned = [r for r in caplog.records if r.name == "agent.credentials"]
    assert (
        len(warned) == 1 and str(home / ".ouroboros_contact") in warned[0].getMessage()
    )
    assert ua == "Ouroboros-corpus-builder/1.0 (research corpus)"


# ── one User-Agent on every request ──────────────────────────────────


def test_a_content_download_and_an_api_call_send_the_one_user_agent(
    tmp_path, contact, pacer
):
    seen: list[httpx.Request] = []
    fx = _recording_effects(tmp_path, seen)

    async def go():
        dl = await fx.http_download("https://hal.science/hal-1/document.pdf", "p.pdf")
        api = await sa.polite_request(
            fx,
            "GET",
            f"{sa._OPENALEX_BASE}/works",
            params={"mailto": credentials.contact_email()},
        )
        page = await sa.polite_request(fx, "GET", "https://publisher.example/article/1")
        return dl, api, page

    dl, api, page = asyncio.run(go())
    assert dl.success and api.status == 200 and page.status == 200
    assert [r.headers["user-agent"] for r in seen] == [UA, UA, UA]
    assert seen[0].headers["accept"] == "application/pdf,text/html;q=0.9,*/*;q=0.8"
    assert seen[1].url.params["mailto"] == CONTACT
    assert not any("Mozilla" in r.headers["user-agent"] for r in seen)


def test_the_stdlib_retry_of_a_download_sends_the_same_user_agent(
    tmp_path, contact, monkeypatch
):
    seen: list[urllib.request.Request] = []

    class _Resp:
        status = 200
        headers = {"content-type": "application/pdf"}

        def read(self, n):
            return PDF

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen.append(req)
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    fx = _recording_effects(
        tmp_path,
        [],
        respond=lambda r: httpx.Response(
            200, text="<html>", headers={"content-type": "text/html"}
        ),
    )
    dl = asyncio.run(fx.http_download("https://link.example/x.pdf", "x.pdf"))
    assert dl.success
    assert seen and seen[0].get_header("User-agent") == UA


def test_the_tools_send_the_one_user_agent(tmp_path, contact, pacer, monkeypatch):
    """benchchem's crawl and API calls, publisher_supplements' page + download, pmc_acquire's listing +
    download, s2_mirror's API call, metadata_fill's Crossref call."""
    import tools.benchchem_refs as br
    import tools.metadata_fill as mf
    import tools.pmc_acquire as pmc
    import tools.publisher_supplements as ps
    import tools.s2_mirror as s2

    seen: list[httpx.Request] = []

    def respond(request):
        if request.url.host == "doi.org":
            html = '<a href="https://static.example/esm/MOESM1_ESM.pdf">ESM</a>'
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if request.url.path.endswith(".pdf"):
            return httpx.Response(
                200, content=PDF, headers={"content-type": "application/pdf"}
            )
        if request.url.host.startswith("pmc-oa-opendata"):
            xml = ('<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                   "<Contents><Key>PMC1.1/PMC1.1.pdf</Key></Contents></ListBucketResult>")  # fmt: skip
            return httpx.Response(
                200, text=xml, headers={"content-type": "application/xml"}
            )
        return httpx.Response(200, json={"results": [], "records": [], "message": {}})

    fx = _recording_effects(tmp_path, seen, respond)
    monkeypatch.setattr(br, "_effects", lambda out: fx)

    async def go():
        await br.openalex_works(fx, ["10.1/x"], "id,doi")
        await br.ncbi_dois(fx, ["PMC1"])
        await ps.fetch_for(fx, "k", "10.1038/x", "Nature", apply=True)
        await pmc.fetch_one(fx, {"key": "k2", "pmc": "PMC1.1", "rec": {}}, str(tmp_path),
                            apply=True, sem=asyncio.Semaphore(1))  # fmt: skip
        await mf.crossref_by_doi(fx, "10.1/x")

    asyncio.run(go())
    hosts = {r.url.host for r in seen}
    assert {"api.openalex.org", "pmc.ncbi.nlm.nih.gov", "doi.org", "static.example",
            "pmc-oa-opendata.s3.amazonaws.com", "api.crossref.org"} <= hosts  # fmt: skip
    assert {r.headers["user-agent"] for r in seen} == {UA}

    sent: list[urllib.request.Request] = []

    class _Resp:
        status = 200

        def read(self):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        sent.append(req)
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    br.fetch("https://www.benchchem.com/product/b1/docs")
    monkeypatch.setattr(s2.json, "load", lambda r: json.loads(r.read()))
    s2.api_get("latest", "key")
    assert [r.get_header("User-agent") for r in sent] == [UA, UA]


# ── the request budget is the caller's choice ────────────────────────


def test_a_tool_run_is_never_refused_by_the_missions_budget(
    tmp_path, contact, pacer, monkeypatch
):
    monkeypatch.setenv("OUROBOROS_SCRAPER_HTTP_BUDGET", "1")
    fx = _recording_effects(tmp_path, [])
    url = f"{sa._OPENALEX_BASE}/works"

    async def go():
        first = await sa.polite_request(fx, "GET", url)
        refused = await sa.polite_request(fx, "GET", url)
        tool = await sa.polite_request(fx, "GET", url, budget=sa.NO_REQUEST_BUDGET)
        return first, refused, tool

    first, refused, tool = asyncio.run(go())
    assert first.status == 200
    assert refused.status == 0 and "budget" in refused.error
    assert tool.status == 200


# ── one pacer: publisher_supplements and the downloads ───────────────


def test_publisher_supplements_paces_pages_and_downloads_through_the_agents_pacer(
    tmp_path, contact, pacer
):
    import tools.publisher_supplements as ps

    def respond(request):
        if request.url.host == "doi.org":
            html = '<a href="https://static.example/esm/MOESM1_ESM.pdf">ESM</a>'
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(
            200, content=PDF, headers={"content-type": "application/pdf"}
        )

    fx = _recording_effects(tmp_path, [], respond)
    res = asyncio.run(ps.fetch_for(fx, "k", "10.1038/x", "Nature", apply=True))
    assert [f["name"] for f in res["files"]] == ["MOESM1_ESM.pdf"]
    stats = pacer.stats()
    assert (
        stats["doi.org"]["requests"] == 1 and stats["static.example"]["requests"] == 1
    )


def test_a_throttled_download_widens_its_hosts_interval(tmp_path, contact, monkeypatch):
    p = HostPacer(default_interval=0.01, intervals={})
    monkeypatch.setattr(sa, "_pacer_singleton", p)
    fx = _recording_effects(tmp_path, [], respond=lambda r: httpx.Response(429))
    dl = asyncio.run(sa.polite_download(fx, "https://cdn.example/a.pdf", "a.pdf"))
    assert dl.status == 429 and not dl.success
    assert p.stats()["cdn.example"]["interval"] > 0.01
