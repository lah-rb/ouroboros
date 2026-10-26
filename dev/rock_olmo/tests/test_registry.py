"""The model registry (operator, 2026-10-14; revised 2026-10-25): names read chronology, corpus, the family's
system version and the run at a glance, models.json is the one source, MODELS.md is rendered from it, a bad row
is refused, and every earlier name still resolves.
"""

import copy
import os

import pytest

import registry as R


def test_names_parse_into_their_fields():
    f = R.parse("p22l-c6-xml1-r1-s2")
    assert f == {"section": "22l", "corpus": "c6", "family": "xml", "version": 1, "run": 1, "stage": "s2",
                 "epoch": None, "smoke": False}  # fmt: skip
    assert R.parse("p23f-c7-xml1-r2-s2a")["run"] == 2 and R.parse("p23f-c7-xml1-r2-s2a")["stage"] == "s2a"
    assert R.parse("p19-c4-cpt1-r1-s1-e093")["epoch"] == 0.93
    assert R.parse("p22-c5-xml1-r1-smoke")["smoke"] is True
    assert R.parse("p20-c4-inv1-r1")["stage"] is None
    assert R.parse("p26-c7-xml2-r2-s2")["version"] == 2
    for bad in (
        "v3_stage2l",
        "p22l-c6-xml1-s2",  # the 2026-10-14 scheme: no run field
        "p22l-v6-xml1-r1-s2",
        "p22l-c6-xml-r1-s2",
        "p22l-c6-xml1-r-s2",
        "p22l-c6-xml1-r1-stage2",
        "P22-c6-xml1-r1",
    ):
        with pytest.raises(ValueError):
            R.parse(bad)


def test_the_live_registry_is_sound_and_its_page_current():
    reg = R.load()
    assert R.problems(reg) == []
    assert R.MODELS_MD.read_text(encoding="utf-8") == R.render(reg), "run registry.py render"


def test_every_earlier_name_resolves_to_the_same_checkpoint():
    reg = R.load()
    new = R.resolve(reg, "p22l-c6-xml1-r1-s2")
    assert R.resolve(reg, "v3l") == new and R.resolve(reg, "v3_s2l_final") == new
    assert R.resolve(reg, "p22l-c6-xml1-s2") == new  # the 2026-10-14 name
    assert R.resolve(reg, "v4_s2_final") == R.resolve(reg, "p19-c4-cpt1-r1-s2")
    assert R.resolve(reg, "p22l-c6-xml1-r1-s2", "fp32").endswith("final_fp32")
    assert R.current(reg, "p23f-c7-xml2-s2a") == "p23f-c7-xml1-r2-s2a"
    assert R.current(reg, "p24k-c6-xml13-s0a-e021") == "p24k-c6-xml1-r13-s0a-e021"
    assert R.current(reg, "base") == "base"
    with pytest.raises(KeyError):
        R.resolve(reg, "v9_nothing")


def test_a_new_row_must_follow_the_scheme_its_lineage_and_its_declarations():
    reg = R.load()
    ok = R.add(reg, name="p23-c6-cpt1-r1-s1", parent="base", result="smoke")
    assert ok["models"][-1]["path"].endswith("/p23-c6-cpt1-r1-s1/final")
    with pytest.raises(ValueError, match="does not follow"):
        R.add(reg, name="v5_stage1", parent="base")
    with pytest.raises(ValueError, match="does not follow"):
        R.add(reg, name="p23-c6-cpt2-s1", parent="base")  # the old scheme
    with pytest.raises(ValueError, match="duplicate"):
        R.add(reg, name="p22l-c6-xml1-r1-s2", parent="p22j-c6-xml1-r1-s2")
    with pytest.raises(ValueError, match="parent"):
        R.add(reg, name="p23-c6-cpt1-r1-s2", parent="p23-c6-cpt1-r1-s1")  # not registered yet
    with pytest.raises(ValueError, match="corpus"):
        R.add(reg, name="p23-c9-cpt1-r1-s1", parent="base")
    with pytest.raises(ValueError, match="family"):
        R.add(reg, name="p23-c6-zzz1-r1-s1", parent="base")
    with pytest.raises(ValueError, match="by hand"):
        R.add(reg, name="p26-c7-xml9-r2-s2", parent="p23-c7-xml1-r2-s1")  # a version nobody declared
    issued = reg["runs_issued"]["xml"]
    with pytest.raises(ValueError, match="runs_issued"):
        R.add(reg, name=f"p26-c7-xml2-r{issued + 1}-s2", parent="p23-c7-xml1-r2-s1")
    assert R.add(reg, name="p27-c7-xml2-r2-s2", parent="p23-c7-xml1-r2-s1")["models"][-1]["name"] == "p27-c7-xml2-r2-s2"  # a declared version, a free name


def test_links_never_touch_a_real_directory_and_keep_old_names(tmp_path):
    reg = copy.deepcopy(R.load())
    reg["link_root"] = str(tmp_path / "links")
    reg["corpus_root"] = str(tmp_path / "corpora")
    reg["models"] = [m for m in reg["models"] if m["name"] in ("p19-c4-cpt1-r1-s1-e093", "p19-c4-cpt1-r1-s1")]
    (tmp_path / "links" / "p19-c4-cpt1-r1-s1").mkdir(parents=True)  # a real dir in the way
    done = R.link(reg)
    assert any(d.startswith("SKIP") and d.endswith("not a symlink") for d in done)
    assert (tmp_path / "links" / "p19-c4-cpt1-r1-s1-e093").is_symlink()
    assert not (tmp_path / "links" / "runs" / "p19-c4-cpt1-r1-s1-e093").exists(), "an epoch shares its run"
    assert os.readlink(tmp_path / "links" / "p19-c4-cpt1-s1-e093") == "p19-c4-cpt1-r1-s1-e093"  # the old name
    assert not (tmp_path / "links" / "v4_s1_e093").exists()  # pre-registry aliases get no link
    assert (tmp_path / "corpora" / "c4").is_symlink()
    assert R.link(reg) == ["SKIP " + str(tmp_path / "links" / "p19-c4-cpt1-r1-s1") + ": exists and is not a symlink"]


def test_a_run_trained_into_its_own_name_never_links_to_itself(tmp_path):
    root = tmp_path / "links"
    elsewhere = tmp_path / "runs-disk" / "p24d-c6-xml1-r7-s0"
    (elsewhere / "final").mkdir(parents=True)
    reg = copy.deepcopy(R.load())
    reg["link_root"], reg["corpus_root"], reg["corpora"] = str(root), str(tmp_path / "corpora"), {}
    row = {"name": "p24d-c6-xml1-r7-s0", "parent": "base", "path": f"{root}/p24d-c6-xml1-r7-s0/final",
           "run_dir": str(elsewhere), "old": ["p24d-c6-xml7-s0"]}  # fmt: skip
    trained_here = {"name": "p23f-c7-xml1-r2-s2a", "parent": "base", "path": f"{root}/p23f-c7-xml1-r2-s2a/final",
                    "run_dir": f"{root}/p23f-c7-xml1-r2-s2a"}  # fmt: skip
    reg["models"] = [row, trained_here]
    R.link(reg)
    assert os.readlink(root / "p24d-c6-xml1-r7-s0") == str(elsewhere)  # the run directory, not a loop
    assert (root / "p24d-c6-xml1-r7-s0" / "final").is_dir() and (root / "p24d-c6-xml7-s0" / "final").is_dir()
    assert not (root / "p23f-c7-xml1-r2-s2a").exists()  # its directory is created by training, never linked
