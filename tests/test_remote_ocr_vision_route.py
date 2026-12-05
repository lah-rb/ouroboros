"""The ocr lane routed to another box (2026-09-29: the 3060 at 192.168.1.76).

Vision calls follow the lane's domain the way text calls always did; the pre-OCR
triage reads the page on the lane's paddle and asks the DEFAULT server for the
verdict; a server on another host gets the image inline, since it cannot open
this host's paths. Before this, the routed lane's vision call fell through to
the local server and would have hot-loaded paddle beside tensor-split muse.
"""

from __future__ import annotations

import base64
import types

import pytest

from agent.actions import preocr_triage as pt
from agent.effects.child import DEFAULT_DOMAIN, ChildEffects
from agent.effects.inference import _image_part
from agent.effects.local import LocalEffects


class _Recorder:
    """Parent effects that records which domain each call carried."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.efforts: list[int | None] = []
        self.working_directory = "/tmp"

    async def run_vision(
        self,
        prompt,
        image_path,
        model=None,
        max_tokens=None,
        temperature=None,
        domain="",
        effort=None,
    ):
        self.calls.append(("vision", domain))
        self.efforts.append(effort)
        return types.SimpleNamespace(
            text="Raman spectra of calcite and aragonite. " * 10, error=None
        )

    async def run_inference(
        self, prompt, config_overrides=None, static_prefix=None, flow_key=None
    ):
        self.calls.append(("text", (config_overrides or {}).get("domain", "")))
        return types.SimpleNamespace(
            text='{"bin": "raman", "priority": 1, "geology": true}', error=None
        )


@pytest.mark.asyncio
async def test_child_effects_stamp_the_lane_domain_on_vision():
    parent = _Recorder()
    await ChildEffects(parent, "ocr", inference_domain="ocr").run_vision("p", "/x.png")
    await ChildEffects(parent, "ocr", inference_domain="ocr").run_vision(
        "p", "/x.png", domain="other"
    )
    assert parent.calls == [("vision", "ocr"), ("vision", "other")]


@pytest.mark.asyncio
async def test_an_unrouted_lane_calls_vision_exactly_as_before():
    seen = {}

    class _Strict:
        async def run_vision(
            self, prompt, image_path, model=None, max_tokens=None, temperature=None
        ):
            seen["ok"] = True  # no `domain` kwarg reaches a parent that never had one

    await ChildEffects(_Strict(), "figtext").run_vision("p", "/x.png")
    assert seen == {"ok": True}


@pytest.mark.asyncio
async def test_triage_reads_on_the_lane_and_judges_on_the_default(monkeypatch):
    async def _rendered(effects, pdf_rel, out_rel):
        return True, ""

    monkeypatch.setattr(pt, "render_first_page", _rendered)
    parent = _Recorder()
    await pt.triage_one(
        ChildEffects(parent, "ocr", inference_domain="ocr"), "k1", "pdfs/k1.pdf"
    )
    assert parent.calls == [("vision", "ocr"), ("text", DEFAULT_DOMAIN)]
    # the page read DECLARES no thinking (D1, 2026-12-04): absent would be the
    # serving config's default_effort now
    assert parent.efforts == [0]


@pytest.mark.asyncio
async def test_the_vl_triage_judge_declares_effort_zero(monkeypatch, tmp_path):
    """triage_page_vl's five short lines ride a 300-token cap: it asks for no
    thinking (muse: the content channel forced) instead of relying on absence,
    which is the serving config's default_effort since 2026-12-04."""

    async def _rendered(effects, pdf_rel, out_rel, dpi=None):
        return True, ""

    monkeypatch.setattr(pt, "render_first_page", _rendered)
    parent = _Recorder()
    parent.working_directory = str(tmp_path)
    await pt.triage_page_vl(
        ChildEffects(parent, "triage_vl"), "k1", "pdfs/k1.pdf", model="m", charter=""
    )
    assert parent.efforts == [pt.VL_TRIAGE_EFFORT] == [0]


class _ModelRecorder(_Recorder):
    """Records the model each vision call named; answers like a server that
    holds only `served` hot."""

    def __init__(self, served):
        super().__init__()
        self.served = served
        self.models: list[str | None] = []

    async def run_vision(self, prompt, image_path, model=None, **kw):
        self.models.append(model)
        if model != self.served:
            return types.SimpleNamespace(
                text="", error=f"model '{model}' is a local config but is not hot"
            )
        return types.SimpleNamespace(
            text="Raman spectra of calcite and aragonite. " * 10, error=None
        )

    async def run_inference(self, prompt, config_overrides=None, **kw):
        return types.SimpleNamespace(
            text="TYPE: research\nTECHNIQUE: raman\nGEOLOGICAL: yes", error=None
        )


@pytest.mark.asyncio
async def test_triage_reads_on_the_paddle_the_ocr_route_names(monkeypatch):
    """The 3060 serves paddle as "paddle-ocr-vl-3060"; triage asked it for the
    local name, got "not hot" twice, and booked every paper `unknown`."""

    async def _rendered(effects, pdf_rel, out_rel):
        return True, ""

    monkeypatch.setattr(pt, "render_first_page", _rendered)
    monkeypatch.setattr(pt, "_OCR_MODEL_ENV", "")
    parent = _ModelRecorder("paddle-ocr-vl-3060")
    parent._llmvp_domains = {
        "ocr": {
            "endpoint": "http://192.168.1.76:8008/graphql",
            "model": "paddle-ocr-vl-3060",
        }
    }
    v = await pt.triage_one(
        ChildEffects(parent, "ocr", inference_domain="ocr"), "k1", "pdfs/k1.pdf"
    )
    assert parent.models == ["paddle-ocr-vl-3060"]
    assert v["verdict"] == "ok"
    # an unrouted lane keeps the default server's name
    unrouted = _ModelRecorder("paddle-ocr-vl")
    unrouted._llmvp_domains = parent._llmvp_domains
    await pt.triage_one(ChildEffects(unrouted, "ocr2"), "k2", "pdfs/k2.pdf")
    assert unrouted.models == ["paddle-ocr-vl"]


@pytest.mark.asyncio
async def test_a_failed_page_read_is_named_not_called_short(monkeypatch):
    async def _rendered(effects, pdf_rel, out_rel):
        return True, ""

    monkeypatch.setattr(pt, "render_first_page", _rendered)
    monkeypatch.setattr(pt, "_OCR_MODEL_ENV", "")
    parent = _ModelRecorder("nothing-is-hot")
    v = await pt.triage_one(ChildEffects(parent, "ocr"), "k1", "pdfs/k1.pdf")
    assert v["verdict"] == "unknown"
    assert v["reason"].startswith("ocr error (paddle-ocr-vl): ")
    assert len(parent.models) == 2, "a cold model is retried once"


def test_default_domain_resolves_to_the_default_client(tmp_path):
    fx = LocalEffects(
        str(tmp_path),
        llmvp_endpoint="http://localhost:8008/graphql",
        llmvp_domains={
            "ocr": {
                "endpoint": "http://192.168.1.76:8008/graphql",
                "model": "paddle-ocr-vl",
            }
        },
    )
    assert fx._get_inference(DEFAULT_DOMAIN) is fx._get_inference("")
    assert fx._get_inference("ocr")._endpoint == "http://192.168.1.76:8008/graphql"


def test_a_remote_server_gets_the_image_inline(tmp_path):
    img = tmp_path / "page.png"
    img.write_bytes(b"\x89PNG fake")
    assert _image_part("http://localhost:8008/graphql", str(img)) == {"path": str(img)}
    assert _image_part("http://127.0.0.1:8008/graphql", str(img)) == {"path": str(img)}
    part = _image_part("http://192.168.1.76:8008/graphql", str(img))
    assert part == {
        "url": "data:image/png;base64," + base64.b64encode(b"\x89PNG fake").decode()
    }


def test_a_remote_paddle_restart_mid_request_is_a_toolchain_fault():
    """The ocr lane's server restarting mid-crop must send the paper back to
    pending, not down the quality ladder."""
    from agent.actions.extraction_actions import is_toolchain_fault

    assert is_toolchain_fault(
        "RemoteDisconnected: Remote end closed connection without response"
    )
    assert is_toolchain_fault("Server disconnected without sending a response.")
    assert not is_toolchain_fault("below quality threshold (numeric=0.73)")


@pytest.mark.asyncio
async def test_run_vision_sends_an_effort_only_when_asked(tmp_path):
    """A level opens the model's thinking channel server-side (LLMVP,
    2026-10-02); without one the request is byte-identical to before. The
    level is an `effort` since 2026-12-04, and 0 is a request too."""
    from agent.effects.inference import InferenceEffect, InferenceResult

    img = tmp_path / "p.png"
    img.write_bytes(b"png")
    fx = InferenceEffect(endpoint="http://127.0.0.1:8008/graphql")
    sent = []

    async def _client():
        return None

    async def _send(client, body, response_key="completion", **kw):
        sent.append(body["variables"]["request"])
        return InferenceResult(text="ok", tokens_generated=1, finished=True)

    fx._get_client = _client  # type: ignore[method-assign]
    fx._request_with_health_watchdog = _send  # type: ignore[method-assign]
    await fx.run_vision("judge", str(img), effort=50)
    await fx.run_vision("describe", str(img))
    await fx.run_vision("no thinking", str(img), effort=0)
    assert sent[0]["effort"] == 50 and "reasoning" not in sent[0]
    assert "effort" not in sent[1] and "reasoning" not in sent[1]
    assert sent[2]["effort"] == 0
