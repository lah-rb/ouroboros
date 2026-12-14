"""First-class HTTP effects (http_request / http_download).

The scraper's scholarly APIs (Semantic Scholar, OpenAlex, Unpaywall) are
plain JSON REST — a first-class effect (httpx in LocalEffects, canned in
MockEffects) instead of an MCP server. Contract pins: never raises
(transport errors -> status=0 + error), JSON parsed only for JSON
content-types, downloads are sandbox-guarded, reject text/html (paywall
redirect pages masquerading as PDFs), and cap body size.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects
from agent.effects.protocol import DownloadRefusal, DownloadResult, HttpResult


def _local(tmp_path, handler) -> LocalEffects:
    return LocalEffects(
        working_directory=str(tmp_path),
        http_transport=httpx.MockTransport(handler),
    )


# ── LocalEffects.http_request ─────────────────────────────────────────


def test_json_response_parsed(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"data": [1, 2]})

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_request("GET", "https://api.example.org/x"))
    assert r.status == 200
    assert r.json_data == {"data": [1, 2]}
    assert r.error is None


def test_non_json_response_keeps_text_only(tmp_path):
    def handler(request):
        return httpx.Response(200, text="plain", headers={"content-type": "text/plain"})

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_request("GET", "https://api.example.org/x"))
    assert r.json_data is None
    assert r.text == "plain"


def test_transport_error_is_fail_soft(tmp_path):
    def handler(request):
        raise httpx.ConnectError("boom")

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_request("GET", "https://api.example.org/x"))
    assert r.status == 0
    assert "boom" in (r.error or "")


def test_params_forwarded(tmp_path):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={})

    fx = _local(tmp_path, handler)
    asyncio.run(
        fx.http_request("GET", "https://api.example.org/x", params={"q": "hea"})
    )
    assert "q=hea" in seen["url"]


# ── LocalEffects.http_download ────────────────────────────────────────


#: A COMPLETE little PDF: magic head and the %%EOF trailer a reader needs to
#: know the file is whole. The fixture used to be b"%PDF-1.4 body", which is
#: exactly the shape of a truncated download.
_WHOLE_PDF = b"%PDF-1.4 body\ntrailer\n%%EOF\n"


def test_download_streams_bytes_to_workspace(tmp_path):
    def handler(request):
        return httpx.Response(
            200, content=_WHOLE_PDF, headers={"content-type": "application/pdf"}
        )

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_download("https://example.org/p.pdf", "pdfs/p.pdf"))
    assert r.success is True
    assert (tmp_path / "pdfs" / "p.pdf").read_bytes() == _WHOLE_PDF


def test_download_rejects_a_truncated_pdf_and_leaves_no_file(tmp_path):
    """The 2026-08-25 defect. A severed tail passes every head-based check —
    magic, status, content-type — because they all look at the front. 27 of
    3,134 PDFs were booked this way, then frozen forever: once a record has
    a pdf_path, action_download_papers skips it and nothing re-fetches."""

    def handler(request):
        return httpx.Response(
            200,
            content=b"%PDF-1.4 body without a trailer",
            headers={"content-type": "application/pdf"},
        )

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_download("https://example.org/p.pdf", "pdfs/p.pdf"))
    assert r.success is False
    assert "truncated" in (r.error or "")
    # And nothing is left behind for later logic to adopt.
    assert not (tmp_path / "pdfs" / "p.pdf").exists()


def test_a_trailer_anywhere_in_the_last_4k_counts(tmp_path):
    """Real PDFs carry %%EOF then incremental-update padding; the check must
    look at a window, not the final bytes."""

    def handler(request):
        return httpx.Response(
            200,
            content=b"%PDF-1.4 " + b"x" * 2000 + b"%%EOF" + b"\n" * 40,
            headers={"content-type": "application/pdf"},
        )

    fx = _local(tmp_path, handler)
    assert asyncio.run(
        fx.http_download("https://example.org/p.pdf", "pdfs/p.pdf")
    ).success


def test_a_non_pdf_destination_is_not_trailer_checked(tmp_path):
    """The rule keys off the DECLARED destination, like the magic check —
    an .html or .json download has no trailer and must not be rejected."""

    def handler(request):
        return httpx.Response(
            200, content=b'{"a": 1}', headers={"content-type": "application/json"}
        )

    fx = _local(tmp_path, handler)
    assert asyncio.run(fx.http_download("https://example.org/d.json", "d.json")).success


def test_download_rejects_path_traversal(tmp_path):
    fx = _local(tmp_path, lambda request: httpx.Response(200))
    r = asyncio.run(fx.http_download("https://example.org/p.pdf", "../escape.pdf"))
    assert r.success is False
    assert not (tmp_path.parent / "escape.pdf").exists()


def test_download_non_200_fails(tmp_path):
    fx = _local(tmp_path, lambda request: httpx.Response(403))
    r = asyncio.run(fx.http_download("https://example.org/p.pdf", "pdfs/p.pdf"))
    assert r.success is False
    assert r.status == 403
    assert r.refused is None  # the server refused; no body was judged


@pytest.mark.parametrize(
    "body,ctype,max_bytes,refused",
    [
        (b"<html>login</html>", "text/html", 50_000_000, DownloadRefusal.HTML),
        (b"\xff\xd8\xff\xe0 jpeg", "image/jpeg", 50_000_000, DownloadRefusal.NOT_PDF),
        (
            b"%PDF-1.4 cut short",
            "application/pdf",
            50_000_000,
            DownloadRefusal.TRUNCATED,
        ),
        (_WHOLE_PDF * 100, "application/pdf", 1024, DownloadRefusal.OVERSIZE),
    ],
    ids=["html", "not_pdf", "truncated", "oversize"],
)
def test_each_refused_200_names_its_refusal(
    tmp_path, monkeypatch, body, ctype, max_bytes, refused
):
    """Which body check refused a 200 is typed on the result: a cut transfer
    and an oversize body are not "not the paper"."""
    monkeypatch.setenv("OUROBOROS_DOWNLOAD_FALLBACK", "0")  # no stdlib re-ask

    def handler(request):
        return httpx.Response(200, content=body, headers={"content-type": ctype})

    fx = _local(tmp_path, handler)
    r = asyncio.run(
        fx.http_download("https://example.org/p.pdf", "pdfs/p.pdf", max_bytes=max_bytes)
    )
    assert (r.success, r.status, r.refused) == (False, 200, refused)
    assert not (tmp_path / "pdfs" / "p.pdf").exists(), "a refused body leaves no file"


def test_a_download_that_lands_carries_no_refusal(tmp_path):
    def handler(request):
        return httpx.Response(
            200, content=_WHOLE_PDF, headers={"content-type": "application/pdf"}
        )

    r = asyncio.run(
        _local(tmp_path, handler).http_download(
            "https://example.org/p.pdf", "pdfs/p.pdf"
        )
    )
    assert r.success is True and r.refused is None


def test_a_body_that_fails_mid_stream_leaves_no_file(tmp_path):
    """A ReadTimeout part-way through the body left a partial PDF on disk,
    which later existence checks adopted as the paper (the incident recorded
    in http_download's except branch). The other two unlinking refusals are
    in the table above; this one is the transport failing, not a refusal."""

    class _Severed(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"%PDF-1.4 the first part of the body"
            raise httpx.ReadTimeout("the server went quiet")

    def handler(request):
        return httpx.Response(
            200, stream=_Severed(), headers={"content-type": "application/pdf"}
        )

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_download("https://example.org/p.pdf", "pdfs/p.pdf"))
    assert r.success is False and r.error
    assert not (tmp_path / "pdfs" / "p.pdf").exists()


# ── MockEffects canning ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_mock_exact_and_prefix_match():
    fx = MockEffects(
        http_responses={
            "https://api.example.net/a": HttpResult(status=200, url="a", text="exact"),
            "https://api.example.net/": HttpResult(status=200, url="p", text="prefix"),
        }
    )
    assert (await fx.http_request("GET", "https://api.example.net/a")).text == "exact"
    assert (await fx.http_request("GET", "https://api.example.net/b")).text == "prefix"


@pytest.mark.asyncio
async def test_mock_list_pops_in_order_and_unmatched_fails_soft():
    fx = MockEffects(
        http_responses={
            "https://api.example.net/q": [
                HttpResult(status=200, url="q", text="first"),
                HttpResult(status=429, url="q", text="second"),
            ]
        }
    )
    assert (await fx.http_request("GET", "https://api.example.net/q")).text == "first"
    assert (await fx.http_request("GET", "https://api.example.net/q")).status == 429
    unmatched = await fx.http_request("GET", "https://other.example/")
    assert unmatched.status == 0 and unmatched.error


@pytest.mark.asyncio
async def test_mock_download_default_writes_file_and_canned_failure():
    fx = MockEffects(
        http_downloads={
            "https://example.org/closed.pdf": DownloadResult(
                success=False,
                url="https://example.org/closed.pdf",
                path="p",
                error="403",
            )
        }
    )
    ok = await fx.http_download("https://example.org/open.pdf", "pdfs/open.pdf")
    assert ok.success is True
    assert "pdfs/open.pdf" in fx._files
    bad = await fx.http_download("https://example.org/closed.pdf", "pdfs/closed.pdf")
    assert bad.success is False
    assert fx.call_count("http_download") == 2


def test_download_rejects_non_pdf_magic_for_pdf_target(tmp_path):
    """Content-type lies happen: an OA 'PDF' URL serving a JPEG passed
    the html check and became a vacuously-verified corpus paper (live).
    A .pdf destination declares intent — magic bytes are enforced."""

    def handler(request):
        return httpx.Response(
            200,
            content=b"\xff\xd8\xff\xe0 jpeg bytes",
            headers={"content-type": "image/jpeg"},
        )

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_download("https://example.org/fig.pdf", "pdfs/p.pdf"))
    assert r.success is False
    assert "not a PDF" in (r.error or "")
    assert not (tmp_path / "pdfs" / "p.pdf").exists()


def test_download_magic_check_only_for_pdf_targets(tmp_path):
    def handler(request):
        return httpx.Response(
            200,
            content=b"plain data",
            headers={"content-type": "application/octet-stream"},
        )

    fx = _local(tmp_path, handler)
    r = asyncio.run(fx.http_download("https://example.org/data.bin", "data/blob.bin"))
    assert r.success is True
