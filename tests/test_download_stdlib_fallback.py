"""The second-transport retry on a document that came back as HTML.

WHY IT EXISTS. Measured 2026-08-13, same URL and same headers, five Springer
open-access PDFs: urllib returned the PDF 5/5, httpx returned a 3,036-byte
interstitial 5/5. Across a mixed sample of failed records 6/14 (43%) were
recoverable purely by changing client. It is not the headers — HTTP/2 off,
ALPN stripped, `Accept-Encoding: identity` and `Connection: close` all still
return HTML — the discriminator is the TLS handshake.

The risk this file guards is not "does it work". It is that a fallback which
fires too eagerly, or believes a bad answer, quietly poisons the corpus with
HTML saved as .pdf. Every test below is about the fallback DECLINING.
"""

from __future__ import annotations

import asyncio
import os
import urllib.request

import httpx
import pytest

from agent.effects.local import LocalEffects
from agent.effects.protocol import DownloadRefusal

#: A COMPLETE little PDF. The old fixture was b"%PDF-1.4 x", which is
#: exactly the shape of a truncated download and is now rejected.
_WHOLE_PDF = b"%PDF-1.4 x\ntrailer\n%%EOF\n"


@pytest.fixture
def fx(tmp_path):
    """The effects as the agent builds them, their client answering every
    download with a publisher's HTML interstitial (the case the second
    transport exists for)."""
    interstitial = httpx.MockTransport(
        lambda request: httpx.Response(
            200, text="<html>interstitial</html>", headers={"content-type": "text/html"}
        )
    )
    return LocalEffects(working_directory=str(tmp_path), http_transport=interstitial)


def _stdlib_answers(
    monkeypatch, *, status=200, ctype="application/pdf", body=_WHOLE_PDF, error=None
):
    """The second transport (urllib) answers with this; returns its requests."""
    sent: list = []

    class _Resp:
        def __init__(self):
            self.status, self.headers = status, {"content-type": ctype}

        def read(self, n):
            return body[:n]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        sent.append(req)
        if error is not None:
            raise error
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return sent


def _download(fx, path="pdfs/a.pdf", **kw):
    return asyncio.run(fx.http_download("https://pub.example/x", path, **kw))


def test_recovers_a_real_pdf(fx, monkeypatch):
    _stdlib_answers(monkeypatch)
    out = _download(fx)
    assert out.success and out.bytes_written == len(_WHOLE_PDF)
    assert (
        open(os.path.join(fx.working_directory, "pdfs/a.pdf"), "rb").read()
        == _WHOLE_PDF
    )


@pytest.mark.parametrize(
    "answer",
    [
        # the common case: stdlib gets the HTML too
        {"ctype": "text/html; charset=utf-8", "body": b"<html>nope</html>"},
        {"status": 403},
        # a JPEG served at a .pdf URL passed every earlier check once and
        # became a vacuously-verified 1-page paper: the same magic rule (this
        # one even ends like a PDF, so only the magic rule refuses it)
        {"body": b"\xff\xd8\xff\xe0 jpeg\n%%EOF\n"},
        # the primary path's truncation rule, or a severed body routes around it
        {"body": b"%PDF-1.4 head with no trailer"},
        {"body": b"%PDF-" + b"x" * 200},  # over max_bytes=100
        {"error": OSError("connection reset")},
    ],
    ids=[
        "html_again",
        "non_200",
        "jpeg_magic",
        "truncated",
        "over_max_bytes",
        "network_error",
    ],
)
def test_a_declined_retry_returns_the_original_html_refusal(fx, monkeypatch, answer):
    """Whatever the second transport gets wrong, the result is the refusal
    httpx already gave (HTML), never a failure that masks it, and no file."""
    sent = _stdlib_answers(monkeypatch, **answer)
    out = _download(fx, max_bytes=100)
    assert (out.success, out.refused) == (False, DownloadRefusal.HTML)
    assert len(sent) == 1, "one extra request, no retry storm"
    assert not os.path.exists(os.path.join(fx.working_directory, "pdfs/a.pdf"))


def test_kill_switch(fx, monkeypatch):
    """One env var turns the second transport off entirely."""
    monkeypatch.setenv("OUROBOROS_DOWNLOAD_FALLBACK", "0")
    sent = _stdlib_answers(monkeypatch)
    out = _download(fx)
    assert out.refused == DownloadRefusal.HTML
    assert sent == [], "kill switch must prevent the request, not just the write"


def test_non_pdf_destination_skips_the_magic_rule(fx, monkeypatch):
    """The magic check keys off the DESTINATION, so a non-.pdf download is
    still allowed to be something else."""
    _stdlib_answers(monkeypatch, ctype="application/xml", body=b"<root/>")
    out = _download(fx, path="data/a.xml")
    assert out.success
