"""The model registry (operator, 2026-10-14): names read chronology, corpus and family at a glance,
models.json is the one source, MODELS.md is rendered from it, and a bad row is refused.
"""

import copy

import pytest

import registry as R


def test_names_parse_into_their_fields():
    f = R.parse("p22l-c6-xml1-s2")
    assert f == {"section": "22l", "corpus": "c6", "family": "xml", "attempt": 1, "stage": "s2",
                 "epoch": None, "smoke": False}  # fmt: skip
    assert R.parse("p19-c4-cpt1-s1-e093")["epoch"] == 0.93
    assert R.parse("p22a-c6-xml1-s0a")["stage"] == "s0a"
    assert R.parse("p22-c5-xml1-smoke")["smoke"] is True
    assert R.parse("p20-c4-inv1")["stage"] is None
    for bad in (
        "v3_stage2l",
        "p22l-v6-xml1-s2",
        "p22l-c6-xml-s2",
        "p22l-c6-xml1-stage2",
        "P22-c6-xml1",
    ):
        with pytest.raises(ValueError):
            R.parse(bad)


def test_the_live_registry_is_sound_and_its_page_current():
    reg = R.load()
    assert R.problems(reg) == []
    assert R.MODELS_MD.read_text(encoding="utf-8") == R.render(
        reg
    ), "run registry.py render"


def test_old_names_resolve_to_the_same_checkpoint():
    reg = R.load()
    new = R.resolve(reg, "p22l-c6-xml1-s2")
    assert R.resolve(reg, "v3l") == new and R.resolve(reg, "v3_s2l_final") == new
    assert R.resolve(reg, "v4_s2_final") == R.resolve(reg, "p19-c4-cpt1-s2")
    assert R.resolve(reg, "p22l-c6-xml1-s2", "fp32").endswith("final_fp32")
    with pytest.raises(KeyError):
        R.resolve(reg, "v9_nothing")


def test_a_new_row_must_follow_the_scheme_and_its_lineage():
    reg = R.load()
    ok = R.add(reg, name="p23-c6-cpt2-s1", parent="base", result="smoke")
    assert ok["models"][-1]["path"].endswith("/p23-c6-cpt2-s1/final")
    with pytest.raises(ValueError, match="does not follow"):
        R.add(reg, name="v5_stage1", parent="base")
    with pytest.raises(ValueError, match="duplicate"):
        R.add(reg, name="p22l-c6-xml1-s2", parent="p22j-c6-xml1-s2")
    with pytest.raises(ValueError, match="parent"):
        R.add(reg, name="p23-c6-cpt2-s2", parent="p23-c6-cpt2-s1")  # not registered yet
    with pytest.raises(ValueError, match="corpus"):
        R.add(reg, name="p23-c9-cpt2-s1", parent="base")
    with pytest.raises(ValueError, match="family"):
        R.add(reg, name="p23-c6-zzz1-s1", parent="base")


def test_links_never_touch_a_real_directory(tmp_path):
    reg = copy.deepcopy(R.load())
    reg["link_root"] = str(tmp_path / "links")
    reg["corpus_root"] = str(tmp_path / "corpora")
    reg["models"] = [
        m
        for m in reg["models"]
        if m["name"] in ("p19-c4-cpt1-s1-e093", "p19-c4-cpt1-s1")
    ]
    (tmp_path / "links" / "p19-c4-cpt1-s1").mkdir(parents=True)  # a real dir in the way
    done = R.link(reg)
    assert any(d.startswith("SKIP") and d.endswith("not a symlink") for d in done)
    assert (tmp_path / "links" / "p19-c4-cpt1-s1-e093").is_symlink()
    assert not (
        tmp_path / "links" / "runs" / "p19-c4-cpt1-s1-e093"
    ).exists(), "an epoch shares its run"
    assert (tmp_path / "corpora" / "c4").is_symlink()
    assert R.link(reg) == [
        "SKIP "
        + str(tmp_path / "links" / "p19-c4-cpt1-s1")
        + ": exists and is not a symlink"
    ]
