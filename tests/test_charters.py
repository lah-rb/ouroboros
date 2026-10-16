"""Charter-mode curation (operator, 2026-10-10): agent/actions/charters.py + curation_actions._review_with_charters."""

import json
from pathlib import Path

import pytest

from agent.actions import charters as ch
from agent.actions import curation_actions as ca
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult

ROOT = Path(__file__).resolve().parent.parent
SPECTRA = (ROOT / "missions" / "charters" / "spectra.yaml").read_text()


def _mini(**over) -> str:
    charters = over.pop("charters", None) or [
        {"id": "alpha", "aspect": "Aspect A", "title": "Alpha", "data_bar": "measured",
         "scope": "alpha scope", "transfer": "alpha transfer", "out": "alpha out"},
        {"id": "beta", "aspect": "Aspect B", "title": "Beta", "data_bar": "measured",
         "scope": "beta scope", "transfer": "beta transfer", "out": "beta out"},
        {"id": "gamma", "aspect": "Aspect C", "title": "Gamma", "data_bar": "foundations",
         "scope": "gamma scope", "transfer": "gamma transfer", "out": "gamma out"},
    ]  # fmt: skip
    import yaml

    d = {"schema": "charters/v1", "mission": "mini", "corpus": "A test corpus.", "shared_rules": "RULES-TEXT",
         "transfer_definition": "TRANSFER-TEXT", "charters": charters, **over}  # fmt: skip
    return yaml.safe_dump(d, sort_keys=False)


# ── the file ─────────────────────────────────────────────────────────


def test_spectra_charter_file_is_valid_and_owns_every_plan_aspect():
    cs = ch.parse_charter_text(SPECTRA)
    assert [c.id for c in cs.charters] == ["libs", "vibrational", "xrd", "electronic", "elemental", "paired",
                                          "physics", "mineralogy"]  # fmt: skip
    assert {c.data_bar for c in cs.charters if c.id in ("physics", "mineralogy")} == {
        "foundations"
    }
    assert (
        cs.milestones["accepted_total"] == 4000
        and cs.milestones["on_complete"] == "stop_intake"
    )
    # No milestone number may leak into prompt text (a bare count outranks prose qualifiers).
    prompt_text = (
        cs.shared_rules
        + cs.transfer_definition
        + "".join(c.scope + c.transfer + c.out for c in cs.charters)
    )
    assert "4000" not in prompt_text and "250" not in prompt_text


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda d: d.update(schema="charters/v0"), "schema"),
        (lambda d: d.update(shared_rules=""), "shared_rules"),
        (lambda d: d["charters"][1].update(id="alpha"), "duplicated"),
        (lambda d: d["charters"][0].update(data_bar="loose"), "data_bar"),
        (lambda d: d["charters"][2].pop("scope"), "missing scope"),
    ],
)
def test_invalid_charter_files_name_the_problem(mutate, needle):
    import yaml

    d = yaml.safe_load(_mini())
    mutate(d)
    with pytest.raises(ch.CharterFileError, match=needle):
        ch.parse_charter_text(yaml.safe_dump(d))


def test_version_follows_content():
    a, b = ch.parse_charter_text(_mini()), ch.parse_charter_text(
        _mini(corpus="Another corpus.")
    )
    assert (
        a.version != b.version and a.version == ch.parse_charter_text(_mini()).version
    )


# ── order ────────────────────────────────────────────────────────────


def test_discovery_charter_resolution():
    cs = ch.parse_charter_text(_mini())
    assert (
        ch.discovery_charter(cs, {"source_aspects": ["Unknown", "Aspect B"]}, {})
        == "beta"
    )
    bank = {
        "p1": {"charter_review": {"accepted_by": "gamma"}},
        "p2": {
            "tags": [
                {"aspect": "Aspect A", "relevance": "adjacent"},
                {"aspect": "Aspect B", "relevance": "close"},
            ]
        },
    }
    assert ch.discovery_charter(cs, {"cited_by_accepted": ["p1"]}, bank) == "gamma"
    assert (
        ch.discovery_charter(cs, {"cited_by_accepted": ["missing", "p2"]}, bank)
        == "beta"
    )
    assert ch.discovery_charter(cs, {"benchchem": {"hub": "b1"}}, bank) == ""
    # the biblio lane stamps a COUNT: the parents come from the accepted papers' reference lists
    bank = {
        "p1": {"review_status": "accepted", "reference_dois": ["10.1/X"], "charter_review": {"accepted_by": "gamma"}},
        "p0": {"review_status": "denied", "reference_dois": ["10.1/x"], "charter_review": {"accepted_by": "beta"}},
    }  # fmt: skip
    lead = {
        "doi": "10.1/x",
        "discovery_method": "biblio_snowball",
        "cited_by_accepted": 2,
    }
    assert ch.discovery_charter(cs, lead, bank) == "gamma"
    assert ch.discovery_charter(cs, {"cited_by_accepted": 3}, bank) == ""
    assert [c.id for c in ch.charter_order(cs, "gamma")] == ["gamma", "alpha", "beta"]
    assert [c.id for c in ch.charter_order(cs, "")] == ["alpha", "beta", "gamma"]


# ── decisions ────────────────────────────────────────────────────────


def _data(values="in_text", verdict="usable", form="article", cat=""):
    return {"verdict": verdict, "values": values, "document_form": form, "deny_category": cat,
            "summary": "S", "issues": ["i1"]}  # fmt: skip


def _row(cid, fit, met=True, reason="r"):
    return {
        "charter": cid,
        "fit": fit,
        "evidence": "",
        "reason": f"{cid} {reason}",
        "data_bar_met": met,
    }


def test_decide_accepts_on_first_fit_with_its_data_bar():
    cs = ch.parse_charter_text(_mini())
    r = ch.decide(_data(), [_row("alpha", "none"), _row("beta", "transfer")], cs)
    assert (r["status"], r["accepted_by"], r["fit"], r["deny_category"]) == (
        "accepted",
        "beta",
        "transfer",
        "",
    )


def test_decide_subject_fit_without_values_is_a_data_denial():
    cs = ch.parse_charter_text(_mini())
    tried = [
        _row("alpha", "core", met=False),
        _row("beta", "none"),
        _row("gamma", "none"),
    ]
    assert (
        ch.decide(_data("graphical_only"), tried, cs)["deny_category"]
        == "data_not_in_text"
    )
    assert ch.decide(_data("none"), tried, cs)["deny_category"] == "no_usable_data"


def test_decide_no_fit_is_corpus_fit_with_every_reason():
    cs = ch.parse_charter_text(_mini())
    r = ch.decide(_data(), [_row(c, "none") for c in ("alpha", "beta", "gamma")], cs)
    assert r["status"] == "denied" and r["deny_category"] == "corpus_fit"
    assert r["issues"][0] == "i1" and "gamma r" in r["issues"][-1]


def test_pre_charter_denials():
    assert (
        ch.pre_charter_denial(_data(form="newsletter"), ca.NON_PAPER_FORMS)[
            "deny_category"
        ]
        == "corpus_fit"
    )
    assert ch.pre_charter_denial(_data(verdict="unusable", cat="implausible"), ca.NON_PAPER_FORMS) == {
        "deny_category": "implausible", "issue": ""}  # fmt: skip
    assert ch.pre_charter_denial(
        _data(verdict="unusable", cat="weird"), ca.NON_PAPER_FORMS
    )["deny_category"] == ("extraction_damage")
    assert ch.pre_charter_denial(_data("none"), ca.NON_PAPER_FORMS) is None


def test_parsers_reject_non_verdicts():
    assert (
        ch.parse_charter_verdict({"fit": "Core ", "evidence": "x", "reason": "y"})[
            "fit"
        ]
        == "core"
    )
    assert (
        ch.parse_charter_verdict({"fit": "maybe"}) is None
        and ch.parse_charter_verdict("core") is None
    )
    d = ch.parse_data_review(
        {"verdict": "usable", "values": "lots", "document_form": "Book Chapter"}
    )
    assert d["values"] == "in_text" and d["document_form"] == "book_chapter"
    assert ch.parse_data_review({"verdict": "accept"}) is None


def test_grounded_evidence():
    doc = "Raman bands at 1086 and 712 cm-1 were assigned to calcite in the marble samples."
    assert ch.grounded("bands at 1086 and 712 cm-1 assigned to calcite", doc)
    assert not ch.grounded("olivine forsterite fayalite solid solution series", doc)
    assert not ch.grounded("", doc)


# ── prompts ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_prompts_render_the_charter_text():
    cs = ch.parse_charter_text(_mini())
    first = await ca._render_prompt("curator/review_data", cs.review_context())
    assert "RULES-TEXT" in first and "TRANSFER-TEXT" in first and "- Gamma" in first
    assert "{context." not in first
    gamma = cs.by_id("gamma")
    turn = await ca._render_prompt(
        "curator/charter_check", ch.charter_turn_context(gamma, 3, 3)
    )
    assert (
        "CHARTER 3 of 3: Gamma" in turn
        and "gamma scope" in turn
        and "FOUNDATIONS" in turn
    )
    alpha = await ca._render_prompt(
        "curator/charter_check", ch.charter_turn_context(cs.by_id("alpha"), 1, 3)
    )
    assert "FOUNDATIONS" not in alpha and "{context." not in alpha


# ── the session loop ─────────────────────────────────────────────────


class _Fx(MockEffects):
    """MockEffects with turn ids, a scriptable rewind and a prompt log."""

    def __init__(self, responses, rewind_ok=True, files=None):
        super().__init__(files=files or {"databank/papers.jsonl": ""})
        self._responses = list(responses)
        self.prompts, self.rewinds, self.ended = [], [], []
        self._turn, self._rewind_ok = 0, rewind_ok

    async def start_inference_session(self, config=None, **kw):
        return "s1"

    async def session_inference(self, session_id, prompt, config_overrides=None):
        self._turn += 1
        self.prompts.append(prompt)
        return InferenceResult(
            text=self._responses.pop(0), tokens_generated=5, session_turn_id=self._turn
        )

    async def rewind_inference_session_turn(self, session_id, turn_id):
        self.rewinds.append(turn_id)
        return {"ok": self._rewind_ok, "reason": "" if self._rewind_ok else "refused"}

    async def end_inference_session(self, session_id):
        self.ended.append(session_id)
        return True


def _j(obj) -> str:
    return "```json\n" + json.dumps(obj) + "\n```"


DATA_OK = _j(
    {
        "verdict": "usable",
        "document_form": "article",
        "values": "in_text",
        "summary": "S",
        "issues": [],
    }
)
DOC = "Calcite bands at 1086 cm-1 measured on marble."


@pytest.mark.asyncio
async def test_loop_rewinds_each_charter_and_stops_at_the_first_accept():
    cs = ch.parse_charter_text(_mini())
    fx = _Fx([DATA_OK, _j({"fit": "none", "reason": "no"}),
              _j({"fit": "core", "evidence": "Calcite bands at 1086 cm-1", "reason": "fits"})])  # fmt: skip
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert r["status"] == "accepted"
    cr = r["charter_review"]
    assert (cr["accepted_by"], cr["fit"], cr["mode"], cr["version"]) == (
        "beta",
        "core",
        "rewind",
        cs.version,
    )
    assert [t["charter"] for t in cr["tried"]] == ["alpha", "beta"] and cr["tried"][1][
        "grounded"
    ] is True
    assert fx.rewinds == [2, 3], "every charter turn is taken back"
    assert DOC in fx.prompts[0] and "RULES-TEXT" in fx.prompts[0]
    assert DOC not in fx.prompts[1], "a charter turn carries only the charter"
    assert fx.ended == ["s1"]


@pytest.mark.asyncio
async def test_discovery_charter_runs_first():
    cs = ch.parse_charter_text(_mini())
    fx = _Fx([DATA_OK, _j({"fit": "transfer", "evidence": "", "reason": "fits"})])
    r = await ca._review_with_charters(
        fx, "p", DOC, {"source_aspects": ["Aspect C"]}, cs
    )
    assert (
        r["charter_review"]["discovery"] == "gamma"
        and r["charter_review"]["accepted_by"] == "gamma"
    )
    assert "Gamma" in fx.prompts[1]


@pytest.mark.asyncio
async def test_refused_rewind_runs_the_rest_as_successive_turns():
    cs = ch.parse_charter_text(_mini())
    fx = _Fx(
        [DATA_OK] + [_j({"fit": "none", "reason": f"no {i}"}) for i in range(3)],
        rewind_ok=False,
    )
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert r["status"] == "denied" and r["deny_category"] == "corpus_fit"
    assert r["charter_review"]["mode"] == "sequential"
    assert fx.rewinds == [2], "after the first refusal no rewind is attempted"
    assert not fx.prompts[1].startswith("Set aside") and fx.prompts[2].startswith(
        "Set aside"
    )


@pytest.mark.asyncio
async def test_unparseable_charter_gets_one_nudge_then_counts_as_none():
    cs = ch.parse_charter_text(_mini())
    fx = _Fx([DATA_OK, "no json here", _j({"fit": "none", "reason": "no"}), "junk", "junk",
              _j({"fit": "none", "reason": "no"})])  # fmt: skip
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    tried = r["charter_review"]["tried"]
    assert [t["parsed"] for t in tried] == [True, False, True]
    assert (
        tried[1]["reason"] == "unparseable verdict"
        and r["deny_category"] == "corpus_fit"
    )


@pytest.mark.asyncio
async def test_all_unparseable_is_review_failed():
    cs = ch.parse_charter_text(_mini())
    fx = _Fx([DATA_OK] + ["junk"] * 6)
    assert (await ca._review_with_charters(fx, "p", DOC, {}, cs))[
        "status"
    ] == "review_failed"


@pytest.mark.asyncio
async def test_non_paper_form_is_denied_before_any_charter():
    cs = ch.parse_charter_text(_mini())
    fx = _Fx(
        [
            _j(
                {
                    "verdict": "usable",
                    "document_form": "newsletter",
                    "values": "in_text",
                    "summary": "N",
                }
            )
        ]
    )
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert (
        r["status"] == "denied" and r["charter_review"]["decided_by"] == "data_review"
    )
    assert len(fx.prompts) == 1


# ── the two-review rule (operator, 2026-10-15) ───────────────────────


class _Sessions(_Fx):
    """Each session gets its own id; every prompt is logged with its session."""

    def __init__(self, responses, **kw):
        super().__init__(responses, **kw)
        self._n, self.by_session = 0, []

    async def start_inference_session(self, config=None, **kw):
        self._n += 1
        return f"s{self._n}"

    async def session_inference(self, session_id, prompt, config_overrides=None):
        self.by_session.append(session_id)
        return await super().session_inference(session_id, prompt, config_overrides)


DATA_DAMAGED = _j({"verdict": "unusable", "deny_category": "extraction_damage", "document_form": "article",
                   "values": "in_text", "summary": "elided entries", "issues": ["truncated"]})  # fmt: skip


@pytest.mark.asyncio
async def test_extraction_damage_needs_a_second_review_that_agrees():
    cs = ch.parse_charter_text(_mini())
    fx = _Sessions([DATA_DAMAGED, DATA_DAMAGED])
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert r["status"] == "denied" and r["deny_category"] == "extraction_damage"
    two = r["charter_review"]["two_review"]
    assert two["agreed"] and two["first"]["summary"] == "elided entries"
    assert fx.by_session == ["s1", "s2"] and sorted(fx.ended) == ["s1", "s2"]
    assert DOC in fx.prompts[1], "the second review reads the whole document afresh"


@pytest.mark.asyncio
async def test_a_second_review_that_reads_it_usable_carries_the_paper_on():
    cs = ch.parse_charter_text(_mini())
    fx = _Sessions([DATA_DAMAGED, DATA_OK, _j({"fit": "none", "reason": "no"}),
                    _j({"fit": "core", "evidence": "Calcite bands at 1086 cm-1", "reason": "fits"})])  # fmt: skip
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert r["status"] == "accepted"
    assert r["charter_review"]["two_review"]["agreed"] is False
    # the charters are asked in the SECOND session, never after the "unusable" reading
    assert fx.by_session == ["s1", "s2", "s2", "s2"]
    assert sorted(fx.ended) == ["s1", "s2"]


@pytest.mark.asyncio
async def test_an_unparseable_second_review_denies_nothing():
    cs = ch.parse_charter_text(_mini())
    fx = _Sessions([DATA_DAMAGED, "junk", "junk"])
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert r["status"] == "review_failed" and "second data review" in r["issues"][-1]
    assert sorted(fx.ended) == ["s1", "s2"]


@pytest.mark.asyncio
async def test_other_integrity_denials_take_one_review():
    cs = ch.parse_charter_text(_mini())
    fx = _Sessions([_j({"verdict": "unusable", "deny_category": "implausible", "document_form": "article",
                        "values": "in_text", "summary": "contradictions", "issues": []})])  # fmt: skip
    r = await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert (
        r["deny_category"] == "implausible" and "two_review" not in r["charter_review"]
    )
    assert fx.by_session == ["s1"]


@pytest.mark.asyncio
async def test_transport_fault_raises_and_ends_the_session():
    cs = ch.parse_charter_text(_mini())

    class _Faulty(_Fx):
        async def session_inference(self, session_id, prompt, config_overrides=None):
            return InferenceResult(
                text="", tokens_generated=0, error="All inference instances are busy"
            )

    fx = _Faulty([])
    with pytest.raises(ca._CurateTransportFault):
        await ca._review_with_charters(fx, "p", DOC, {}, cs)
    assert fx.ended == ["s1"]


# ── the drain hook ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_drain_uses_charters_when_the_file_is_active():
    files = {"databank/papers.jsonl": "", ch.CHARTERS_PATH: _mini()}
    fx = _Fx([DATA_OK] + [_j({"fit": "none", "reason": "no"})] * 3, files=files)
    state = await ca._curate_stateless(fx, "p", DOC, rec={})
    assert state["review"]["status"] == "denied" and "pack" not in state
    assert state["review"]["charter_review"]["decided_by"] == "charters"


@pytest.mark.asyncio
async def test_invalid_charter_file_declines_the_round():
    fx = _Fx(
        [], files={"databank/papers.jsonl": "", ch.CHARTERS_PATH: "schema: nope\n"}
    )
    with pytest.raises(ca._CurateTransportFault, match="charters invalid"):
        await ca._curate_stateless(fx, "p", DOC, rec={})
