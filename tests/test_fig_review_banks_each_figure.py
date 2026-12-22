"""fig_review banks every figure as it lands (2026-10-01).

The bank used to be written only after the paper's loop, so one failed or timed-out
figure discarded every reading of the run: in run v50g, 30-40 minute figtext rounds
banked nothing. Now each reading is saved at once and the report still carries the
progress, so the next round resumes where this one stopped.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

_TOOL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "tools",
    "fig_review",
    "fig_review.py",
)


def _load():
    spec = importlib.util.spec_from_file_location("_fig_review_bank_test", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_M = _load()
_LLMVPError = _M.llmvp_wire.LLMVPError


def _busy():
    return _LLMVPError("All inference instances are busy [vision]", {"code": "BUSY"})


def _paper(tmp_path, n=3):
    figs = tmp_path / "figures" / "k1"
    figs.mkdir(parents=True)
    for i in range(n):
        (figs / f"fig_{i}.png").write_bytes(b"png")
    md = tmp_path / "markdown"
    md.mkdir()
    (md / "k1.md").write_text("Raman bands at 1086 and 282 cm-1.")
    return str(tmp_path / "figures"), str(md), str(tmp_path / "out")


def test_a_failure_mid_paper_keeps_the_figures_already_read(tmp_path, monkeypatch):
    figures_root, md_dir, out_dir = _paper(tmp_path)
    calls = []

    def chat(endpoint, model, image_path, caption, send_model):
        calls.append(os.path.basename(image_path))
        if len(calls) == 3:
            raise _busy()
        return f"reading of {calls[-1]}", "muse"

    monkeypatch.setattr(_M, "_chat_figure", chat)
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert "busy" in rep["error"] and rep["error_kind"] == "toolchain"
    assert rep["described"] == 2 and rep["remaining"] == 1 and rep["figs"] == 2
    bank = json.load(open(os.path.join(out_dir, "k1.json")))
    assert [e["fig"] for e in bank["figs"]] == ["fig_0.png", "fig_1.png"]

    # The next round resumes: only the missing figure is asked for.
    calls.clear()
    monkeypatch.setattr(_M, "_chat_figure", lambda *a: ("third", "muse"))
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert rep["error"] == "" and rep["described"] == 3 and rep["remaining"] == 0


def test_the_fleet_request_outlasts_the_server_seat_wait():
    import inspect

    timeout = inspect.signature(_M._graphql_vision).parameters["timeout"].default
    assert timeout > 900  # LLMVP queues a vision stream up to 900 s for a seat


def test_a_figure_that_loops_twice_is_unreadable_and_the_paper_finishes(
    tmp_path, monkeypatch
):
    """2026-10-11: a table whose column truly repeats tripped the loop guard on every read; the error read as a
    transport fault and the paper was retried every round, forever. A loop abort is re-asked once, warmer; a
    second abort is a verdict on that figure: banked apart from the readings, counted as handled, never read
    again."""
    figures_root, md_dir, out_dir = _paper(tmp_path)
    calls = []

    def chat(endpoint, model, image_path, caption, send_model, temperature=0.2):
        calls.append((os.path.basename(image_path), temperature))
        if calls[-1][0] == "fig_1.png":
            raise _LLMVPError(
                "cycle period 4 x 12 (aborted after 142 generated tokens)",
                {"code": "DEGENERATE", "reason": "cycle period 4 x 12"},
            )
        return f"reading of {calls[-1][0]}", "muse"

    monkeypatch.setattr(_M, "_chat_figure", chat)
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert calls == [
        ("fig_0.png", 0.2),
        ("fig_1.png", 0.2),
        ("fig_1.png", 0.8),
        ("fig_2.png", 0.2),
    ]
    assert not rep["error"] and rep["remaining"] == 0 and rep["unreadable"] == 1
    bank = json.load(open(os.path.join(out_dir, "k1.json")))
    assert [e["fig"] for e in bank["figs"]] == ["fig_0.png", "fig_2.png"]
    bad = bank["unreadable"][0]
    assert (
        bad["fig"] == "fig_1.png"
        and "cycle period" in bad["reason"]
        and bad["retried_at"] == 0.8
    )
    calls.clear()
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert (
        calls == [] and rep["remaining"] == 0
    ), "an unreadable figure is never read again"


def test_a_sampling_accident_clears_on_the_warm_re_ask(tmp_path, monkeypatch):
    figures_root, md_dir, out_dir = _paper(tmp_path, n=1)

    def chat(endpoint, model, image_path, caption, send_model, temperature=0.2):
        if temperature < 0.5:
            raise _LLMVPError(
                "long-cycle repetition: 12/2048 distinct (aborted after 900 generated tokens)",
                {"code": "DEGENERATE"},
            )
        return "a clean reading", "muse"

    monkeypatch.setattr(_M, "_chat_figure", chat)
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert rep["remaining"] == 0 and rep["unreadable"] == 0
    bank = json.load(open(os.path.join(out_dir, "k1.json")))
    assert (
        bank["figs"][0]["figtext"] == "a clean reading"
        and bank["figs"][0]["temperature"] == 0.8
    )
    assert "unreadable" not in bank


def test_an_image_the_server_refuses_is_unreadable_without_a_re_ask(
    tmp_path, monkeypatch
):
    figures_root, md_dir, out_dir = _paper(tmp_path, n=2)
    calls = []

    def chat(endpoint, model, image_path, caption, send_model, temperature=0.2):
        calls.append(os.path.basename(image_path))
        if calls[-1] == "fig_0.png":
            raise _LLMVPError(
                "image rejected: image is empty", {"code": "IMAGE_REFUSED"}
            )
        return "fine", "muse"

    monkeypatch.setattr(_M, "_chat_figure", chat)
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert (
        calls == ["fig_0.png", "fig_1.png"]
        and rep["unreadable"] == 1
        and rep["remaining"] == 0
    )


def test_a_transport_fault_still_stops_the_paper_for_a_retry(tmp_path, monkeypatch):
    figures_root, md_dir, out_dir = _paper(tmp_path)

    def chat(endpoint, model, image_path, caption, send_model, temperature=0.2):
        raise _busy()

    monkeypatch.setattr(_M, "_chat_figure", chat)
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert "busy" in rep["error"] and rep["error_kind"] == "toolchain"
    assert not os.path.exists(
        os.path.join(out_dir, "k1.json")
    ) or "unreadable" not in json.load(open(os.path.join(out_dir, "k1.json")))


def test_a_failure_the_message_names_a_loop_is_not_a_verdict_without_the_code(
    tmp_path, monkeypatch
):
    """The code decides, not the wording: an uncoded error stops the paper."""
    figures_root, md_dir, out_dir = _paper(tmp_path, n=1)

    def chat(endpoint, model, image_path, caption, send_model, temperature=0.2):
        raise _LLMVPError("cycle period 4 x 12 (aborted after 142 generated tokens)")

    monkeypatch.setattr(_M, "_chat_figure", chat)
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert rep["error"] and rep["error_kind"] == "other"
    assert not rep.get("unreadable")


def test_error_kind_names_the_wire_and_the_server_as_the_toolchain():
    """NARROWER than the OCR tool's: a GraphQL error is a RuntimeError whatever
    it says, and reading the class deferred a paper whose figure the model
    could not read forever (doi_10.2475_09.2009.02, 2026-10-11). Only the wire
    and a refusal the server names as its own state are the toolchain's."""
    import http.client
    import urllib.error

    def http_error(code):
        return urllib.error.HTTPError("http://x", code, "status", {}, None)

    assert _M.error_kind(ConnectionRefusedError(111, "refused")) == "toolchain"
    assert _M.error_kind(urllib.error.URLError("refused")) == "toolchain"
    assert _M.error_kind(TimeoutError("timed out")) == "toolchain"
    assert _M.error_kind(http.client.RemoteDisconnected("closed")) == "toolchain"
    assert _M.error_kind(http_error(500)) == "toolchain"
    assert _M.error_kind(http_error(404)) == "other"
    assert _M.error_kind(_LLMVPError("loop", {"code": "DEGENERATE"})) == "other"
    assert _M.error_kind(_LLMVPError("bad", {"code": "IMAGE_REFUSED"})) == "other"
    assert _M.error_kind(_LLMVPError("engine shut down", {"code": "RETRIABLE"})) == (
        "toolchain"
    )
    assert _M.error_kind(_LLMVPError("not hot", {"code": "MODEL_NOT_LOADED"})) == (
        "toolchain"
    )
    assert _M.error_kind(_LLMVPError("unloaded", {"code": "MODEL_UNLOADED"})) == (
        "toolchain"
    )
    assert _M.error_kind(_LLMVPError("too big", {"code": "OVERSIZE"})) == "other"
    assert _M.error_kind(RuntimeError("vision: not served")) == "other"


# ── the figure budget of one call (found 2026-12-13 by the test-suite audit) ──
#
# --max-figures is a pool across the papers of one call. It was handed to
# each paper as a number in which 0 meant "no limit", so the paper after the
# one that spent the pool was read in full: a round sized for 3 figures read
# 3 + every figure of the next paper.


def _papers(tmp_path, counts):
    for key, n in counts.items():
        figs = tmp_path / "figures" / key
        figs.mkdir(parents=True)
        for i in range(n):
            (figs / f"fig_{i}.png").write_bytes(b"png")
    md = tmp_path / "markdown"
    md.mkdir()
    for key in counts:
        (md / f"{key}.md").write_text("Raman bands at 1086 and 282 cm-1.")
    return str(tmp_path / "figures"), str(md), str(tmp_path / "out")


def test_a_paper_with_no_budget_left_reads_nothing_and_says_what_remains(
    tmp_path, monkeypatch
):
    figures_root, md_dir, out_dir = _papers(tmp_path, {"k1": 3})
    calls = []
    monkeypatch.setattr(
        _M, "_chat_figure", lambda *a: (calls.append(a) or "reading", "muse")
    )
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir, max_figures=0
    )
    assert calls == []
    assert rep["error"] == "" and rep["figs"] == 0
    assert rep["figs_total"] == 3 and rep["remaining"] == 3  # the drain books "pending"


def test_no_budget_given_reads_every_figure(tmp_path, monkeypatch):
    figures_root, md_dir, out_dir = _papers(tmp_path, {"k1": 3})
    monkeypatch.setattr(_M, "_chat_figure", lambda *a: ("reading", "muse"))
    rep = _M.review_paper(
        "http://x/graphql", "muse", "k1", figures_root, md_dir, out_dir
    )
    assert rep["described"] == 3 and rep["remaining"] == 0


def test_the_pool_is_not_exceeded_when_a_paper_spends_it(tmp_path, monkeypatch, capsys):
    """Three papers of three figures and a pool of four: three, then one,
    then none. Every paper still gets its report, so the drain books the
    unread ones as pending and not as "no report from tool"."""
    figures_root, md_dir, out_dir = _papers(tmp_path, {"k1": 3, "k2": 3, "k3": 3})
    calls = []
    monkeypatch.setattr(
        _M, "_chat_figure", lambda *a: (calls.append(a) or "reading", "muse")
    )
    monkeypatch.setattr(_M, "_llmvp_ready", lambda url: True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["fig_review.py", "--keys", "k1", "k2", "k3", "--figures-root", figures_root,
         "--markdown-dir", md_dir, "--out-dir", out_dir, "--vl-backend", "llmvp",
         "--max-figures", "4"],
    )  # fmt: skip
    assert _M.main() == 0
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(r["paper_key"], r["figs"], r["remaining"]) for r in reports] == [
        ("k1", 3, 0),
        ("k2", 1, 2),
        ("k3", 0, 3),
    ]
    assert len(calls) == 4
