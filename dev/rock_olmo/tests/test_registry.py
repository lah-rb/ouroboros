"""The model registry (operator, 2026-10-14; revised 2026-10-25 and 2026-10-26): names read chronology, corpus,
the family's system version and the training attempt at a glance, models.json is the one source, MODELS.md is
rendered from it, a bad row is refused, the `runs` ledger numbers every launch once, and every earlier name
still resolves.
"""

import copy
import os

import pytest

import registry as R


def test_names_parse_into_their_fields():
    f = R.parse("p22l-c6-xml1-r16-s2")
    assert f == {"section": "22l", "corpus": "c6", "family": "xml", "version": 1, "run": 16, "stage": "s2",
                 "epoch": None, "smoke": False}  # fmt: skip
    assert R.parse("p23f-c7-xml1-r21-s2a")["run"] == 21 and R.parse("p23f-c7-xml1-r21-s2a")["stage"] == "s2a"
    assert R.parse("p19-c4-cpt1-r3-s1-e093")["epoch"] == 0.93
    assert R.parse("p22-c5-xml1-r7-smoke")["smoke"] is True
    assert R.parse("p20-c4-inv1-r4")["stage"] is None
    assert R.parse("p26-c7-xml2-r38-s2")["version"] == 2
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


def test_the_run_counter_is_one_sequence_across_every_family():
    """The 2026-10-26 ruling: r counts launches from LoRA run 1; a trunk's arms no longer share a number."""
    reg = R.load()
    runs = reg["runs"]
    assert [r["r"] for r in runs] == list(range(1, len(runs) + 1))
    assert runs[0]["models"] == [] and "LoRA run 1" in runs[0]["design"]  # the first attempt kept no checkpoint
    assert runs[1]["models"] == ["p17-c3-lora1-r2"]
    arms = ("p23c-c7-xml1-r18-s2a", "p23d-c7-xml1-r19-s2a", "p23e-c7-xml1-r20-s2a", "p23f-c7-xml1-r21-s2a",
            "p23g-c7-xml1-r36-s2a", "p23h-c7-xml1-r37-s2a")  # fmt: skip
    assert len({R.parse(a)["run"] for a in arms}) == len(arms)
    assert R.parse("p23f-c7-xml1-r21-s2")["run"] == R.parse("p23f-c7-xml1-r21-s2a")["run"]  # a pipeline's stages share
    assert R.parse("p24k-c6-xml1-r32-s0a-e021")["run"] == R.parse("p24k-c6-xml1-r32-s0a")["run"]  # kept checkpoints share
    listed = {n for r in runs for n in r["models"]}
    assert listed == {m["name"] for m in reg["models"]}
    assert runs[37]["models"] == ["p26-c7-xml2-r38-s2", "p26-c7-xml2-r38-s2a"]  # r38: a pipeline's two stages
    assert runs[-1]["models"] and all(R.parse(n)["run"] == len(runs) for n in runs[-1]["models"])  # the latest launch


def test_every_earlier_name_resolves_to_the_same_checkpoint():
    reg = R.load()
    new = R.resolve(reg, "p22l-c6-xml1-r16-s2")
    assert R.resolve(reg, "v3l") == new and R.resolve(reg, "v3_s2l_final") == new
    assert R.resolve(reg, "p22l-c6-xml1-s2") == new  # the 2026-10-14 name
    assert R.resolve(reg, "p22l-c6-xml1-r1-s2") == new  # the 2026-10-25 name
    assert R.resolve(reg, "v4_s2_final") == R.resolve(reg, "p19-c4-cpt1-r3-s2")
    assert R.resolve(reg, "p22l-c6-xml1-r16-s2", "fp32").endswith("final_fp32")
    assert R.current(reg, "p23f-c7-xml2-s2a") == "p23f-c7-xml1-r21-s2a"
    assert R.current(reg, "p23f-c7-xml1-r2-s2a") == "p23f-c7-xml1-r21-s2a"
    assert R.current(reg, "p24k-c6-xml13-s0a-e021") == "p24k-c6-xml1-r32-s0a-e021"
    assert R.current(reg, "p26-c7-xml2-r2-s2a") == "p26-c7-xml2-r38-s2a"
    assert R.current(reg, "base") == "base"
    with pytest.raises(KeyError):
        R.resolve(reg, "v9_nothing")


def test_a_new_row_must_follow_the_scheme_its_lineage_and_its_declarations():
    reg = R.load()
    nxt = len(reg["runs"]) + 1
    ok = R.add(reg, name=f"p23-c6-cpt1-r{nxt}-s1", parent="base", result="smoke")
    assert ok["models"][-1]["path"].endswith(f"/p23-c6-cpt1-r{nxt}-s1/final")
    assert ok["runs"][-1] == {"r": nxt, "launched": ok["models"][-1]["date"], "section": "23", "design": "smoke",
                              "models": [f"p23-c6-cpt1-r{nxt}-s1"]}  # a new launch opens a ledger row  # fmt: skip
    assert len(reg["runs"]) == nxt - 1  # the live registry is untouched
    with pytest.raises(ValueError, match="does not follow"):
        R.add(reg, name="v5_stage1", parent="base")
    with pytest.raises(ValueError, match="does not follow"):
        R.add(reg, name="p23-c6-cpt2-s1", parent="base")  # the old scheme
    with pytest.raises(ValueError, match="duplicate"):
        R.add(reg, name="p22l-c6-xml1-r16-s2", parent="p22j-c6-xml1-r14-s2")
    with pytest.raises(ValueError, match="parent"):
        R.add(reg, name=f"p23-c6-cpt1-r{nxt}-s2", parent=f"p23-c6-cpt1-r{nxt}-s1")  # not registered yet
    with pytest.raises(ValueError, match="corpus"):
        R.add(reg, name=f"p23-c9-cpt1-r{nxt}-s1", parent="base")
    with pytest.raises(ValueError, match="family"):
        R.add(reg, name=f"p23-c6-zzz1-r{nxt}-s1", parent="base")
    with pytest.raises(ValueError, match="by hand"):
        R.add(reg, name=f"p26-c7-xml99-r{nxt}-s2", parent="p23-c7-xml1-r17-s1")  # a version nobody declared (xml9 is p31's since 2026-11-09)
    with pytest.raises(ValueError, match="next launch takes"):
        R.add(reg, name=f"p27-c7-xml2-r{nxt + 1}-s2", parent="p23-c7-xml1-r17-s1")  # skips a number
    with pytest.raises(ValueError, match="next launch takes"):
        R.add(reg, name="p27-c7-xml2-r0-s2", parent="p23-c7-xml1-r17-s1")
    cont = R.add(reg, name="p26-c7-xml2-r38-s2-smoke", parent="p23f-c7-xml1-r21-s2a")  # a smoke of an existing run
    assert cont["runs"][37]["models"][-1] == "p26-c7-xml2-r38-s2-smoke" and len(cont["runs"]) == nxt - 1


def test_links_never_touch_a_real_directory_and_keep_old_names(tmp_path):
    reg = copy.deepcopy(R.load())
    reg["link_root"] = str(tmp_path / "links")
    reg["corpus_root"] = str(tmp_path / "corpora")
    reg["models"] = [m for m in reg["models"] if m["name"] in ("p19-c4-cpt1-r3-s1-e093", "p19-c4-cpt1-r3-s1")]
    (tmp_path / "links" / "p19-c4-cpt1-r3-s1").mkdir(parents=True)  # a real dir in the way
    done = R.link(reg)
    assert any(d.startswith("SKIP") and d.endswith("not a symlink") for d in done)
    assert (tmp_path / "links" / "p19-c4-cpt1-r3-s1-e093").is_symlink()
    assert not (tmp_path / "links" / "runs" / "p19-c4-cpt1-r3-s1-e093").exists(), "an epoch shares its run"
    assert os.readlink(tmp_path / "links" / "p19-c4-cpt1-s1-e093") == "p19-c4-cpt1-r3-s1-e093"  # the 2026-10-14 name
    assert os.readlink(tmp_path / "links" / "p19-c4-cpt1-r1-s1-e093") == "p19-c4-cpt1-r3-s1-e093"  # the 2026-10-25 name
    assert not (tmp_path / "links" / "v4_s1_e093").exists()  # pre-registry aliases get no link
    assert (tmp_path / "corpora" / "c4").is_symlink()
    assert R.link(reg) == ["SKIP " + str(tmp_path / "links" / "p19-c4-cpt1-r3-s1") + ": exists and is not a symlink"]


def test_a_run_trained_into_its_own_name_never_links_to_itself(tmp_path):
    root = tmp_path / "links"
    elsewhere = tmp_path / "runs-disk" / "p24d-c6-xml1-r28-s0"
    (elsewhere / "final").mkdir(parents=True)
    reg = copy.deepcopy(R.load())
    reg["link_root"], reg["corpus_root"], reg["corpora"] = str(root), str(tmp_path / "corpora"), {}
    row = {"name": "p24d-c6-xml1-r28-s0", "parent": "base", "path": f"{root}/p24d-c6-xml1-r28-s0/final",
           "run_dir": str(elsewhere), "old": ["p24d-c6-xml1-r7-s0", "p24d-c6-xml7-s0"]}  # fmt: skip
    trained_here = {"name": "p23f-c7-xml1-r21-s2a", "parent": "base", "path": f"{root}/p23f-c7-xml1-r21-s2a/final",
                    "run_dir": f"{root}/p23f-c7-xml1-r21-s2a"}  # fmt: skip
    reg["models"] = [row, trained_here]
    R.link(reg)
    assert os.readlink(root / "p24d-c6-xml1-r28-s0") == str(elsewhere)  # the run directory, not a loop
    assert (root / "p24d-c6-xml1-r28-s0" / "final").is_dir() and (root / "p24d-c6-xml7-s0" / "final").is_dir()
    assert (root / "p24d-c6-xml1-r7-s0" / "final").is_dir()
    assert not (root / "p23f-c7-xml1-r21-s2a").exists()  # its directory is created by training, never linked


def test_a_deleted_row_keeps_its_place_without_paths(tmp_path):
    """The 2026-11-01 cleanup: a run whose artefacts were removed on purpose stays in the lineage and the ledger,
    marked `deleted`, with no path to check or link; without the mark a pathless row is still refused."""
    reg = copy.deepcopy(R.load())
    row = next(m for m in reg["models"] if m["name"] == "p27-c7-xml4-r43-s1")
    assert row["deleted"] == "2026-11-01" and row["path"] is None and row["fp32"] is None and row["run_dir"] is None
    assert R.problems(reg, paths=True) == [] or all("p27-c7-xml4-r43-s1" not in p for p in R.problems(reg, paths=True))
    with pytest.raises(KeyError, match="has no path"):
        R.resolve(reg, "p27-c7-xml4-r43-s1")
    undone = copy.deepcopy(reg)
    del next(m for m in undone["models"] if m["name"] == "p27-c7-xml4-r43-s1")["deleted"]
    assert "p27-c7-xml4-r43-s1: no path" in R.problems(undone)
    half = copy.deepcopy(reg)
    next(m for m in half["models"] if m["name"] == "p27-c7-xml4-r43-s1")["run_dir"] = "~/models/rock-olmo/p27-c7-xml4-r43-s1"
    assert any(p.startswith("p27-c7-xml4-r43-s1: deleted 2026-11-01 but still carries") for p in R.problems(half))
    reg["link_root"], reg["corpus_root"], reg["corpora"] = str(tmp_path / "links"), str(tmp_path / "corpora"), {}
    reg["models"] = [row]
    assert R.link(reg) == [] and not (tmp_path / "links").exists()  # nothing to point at, nothing created
