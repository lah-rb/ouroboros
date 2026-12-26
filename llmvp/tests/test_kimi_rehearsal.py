"""dev/moe_stream/kimi_shape/rehearsal_cards.py: what a card window's table stands on. The window itself is rehearsed on a small model
(`rehearse`); here are the parts whose fault would only show in the figures.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.config as C

TOOL = Path(__file__).resolve().parents[2] / "dev/moe_stream/kimi_shape/rehearsal_cards.py"  # fmt: skip


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("rehearsal_cards", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def test_every_arm_has_a_registered_speed_and_every_registered_arm_runs(tool):
    runs = set()
    for name, load in tool.LOADS.items():
        runs |= {f"{name}.{arm}" for _, arm in load.arms if not arm.startswith("exact.")}  # fmt: skip
        runs |= {f"{name}.prompt.{arm}" for *_, arm in load.prompts}
    want = tool.expected()
    speeds = {arm for arm, what in want if what in ("tok/s", "tok/s, %")}
    assert set(tool.LOADS["chunk512"].env) == {"LLAMA_MOE_STREAM_READ_CHUNK_KB"}
    assert (
        speeds | {"tiers.prompt.4096.2"} == runs
    )  # the repeat is read against its first
    assert {arm for arm, _ in want} <= runs
    # a top speed and no quality (the operator, 2026-12-26)
    assert {what for arm, what in want if arm.endswith(".resident")} == {"tok/s"}
    assert "follows" not in tool.FIRST and set(tool.FIRST) < set(tool.LOADS)
    assert all(low <= mid <= high for low, mid, high in want.values())


def test_the_loads_are_the_catalogs_configs_in_the_proportions_of_the_design(tool):
    tiers = C.load_named_config(tool.LOADS["tiers"].config).model
    assert (tiers.moe_stream_slots, tiers.moe_stream_prompt_slots) == (2, 16)
    # 27 slots a layer of 69 layers, 20,054,016 bytes an expert
    assert int(tiers.moe_stream_host_gib * 1024**3 // (69 * 20_054_016)) == 27
    held = json.loads(tiers.split.placement.read_text())["members"][0]["experts"]
    assert held == 25 * 69
    today = C.load_named_config(tool.LOADS["today"].config).model
    assert today.path == tiers.path, "the reference must be the same weights"
    assert max(u for u, *_ in tool.PROMPTS) == tiers.n_ubatch


def test_the_distance_is_from_the_reference_to_the_arm(tool, tmp_path):
    ref = np.log(np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]]))
    ours = np.log(np.array([[0.2, 0.7, 0.1], [0.1, 0.8, 0.1]]))
    for name, x in (("a", ref), ("b", ours)):
        (x + 7).astype(np.float16).tofile(tmp_path / name)  # logits know no level
    got = tool.distance(tmp_path / "a", tmp_path / "b", 3, [1, 1])
    # 0.430; the other way round it would be 0.446
    want = 0.5 * np.log(0.5 / 0.2) + 0.25 * np.log(0.25 / 0.7) + 0.25 * np.log(0.25 / 0.1)  # fmt: skip
    assert got["kld"] == pytest.approx([want, 0], abs=5e-3)
    assert got["same"] == [False, True]
    assert got["nats"] == pytest.approx([np.log(0.7 / 0.25), 0], abs=5e-3)
    with pytest.raises(tool.Stop, match="rows"):
        tool.distance(tmp_path / "a", tmp_path / "b", 3, [1])


def _load(
    root: Path,
    name: str,
    shas: tuple,
    rows: np.ndarray,
    *,
    names=("exact", "exact.2"),
    counted=None,
    ms=(500.0, 500.0),
    swaps=0,
    last=None,
    **more,
) -> None:
    (root / name).mkdir(parents=True)
    arms = []
    for arm, sha in zip(names, shas):
        rows.astype(np.float16).tofile(root / name / f"t.{arm}.f16")
        arms.append({"text": "t", "arm": arm, "sha256": sha, "ms": list(ms), "tok_s": 2.0, "counted": counted or {}, "written": [0, 1],
                     "split": {"before": {}, "after": {"follow": {"swaps": swaps}}}, "rows": f"t.{arm}.f16", "n_vocab": 3})  # fmt: skip
    if last is not None:
        arms[-1]["counted"] = last
    doc = {
        "arms": arms,
        "prompts": [],
        "complete": True,
        "job": {"registered": True},
        **more,
    }
    (root / name / "load.json").write_text(json.dumps(doc))


@pytest.mark.parametrize(
    "shas, complete, fails", [(("x", "x"), True, 0), (("x", "y"), True, 1), (("x", "x"), False, 1)]
)  # fmt: skip
def test_the_table_fails_on_a_check_and_only_says_a_band_was_missed(
    tool, tmp_path, capsys, shas, complete, fails
):
    rows = np.array([[3.0, 1, 0], [0, 2.0, 1]])
    _load(tmp_path / "w", "today", ("x", "x"), rows)
    _load(tmp_path / "w", "tiers", shas, rows, complete=complete)
    assert tool.table(SimpleNamespace(out=tmp_path, tag="w", reference=None)) == fails
    said = capsys.readouterr().out
    assert "| today.exact | tok/s | 2 | 5.1 (4.6 to 5.6) | UNDER |" in said
    assert "| tiers.exact | tok/s | 2 | 2.1 (1.6 to 2.6) | in the band |" in said
    assert "| tiers.exact | first | 100 |" in said


def test_a_later_window_is_read_against_an_earlier_ones_reference(
    tool, tmp_path, capsys
):
    rows = np.array([[3.0, 1, 0], [0, 2.0, 1]])
    _load(tmp_path / "one", "today", ("x", "x"), rows)
    _load(tmp_path / "two", "tiers", ("x", "x"), rows[:, ::-1])
    a = SimpleNamespace(out=tmp_path, tag="two", reference=None)
    assert tool.table(a) == 0
    assert (
        "| tiers.exact | kld |" not in capsys.readouterr().out
    )  # nothing to be far from
    a.reference = "one"
    assert tool.table(a) == 0
    assert "| tiers.exact | first | 50 |" in capsys.readouterr().out
    a.reference = "none"
    with pytest.raises(tool.Stop, match="--reference"):
        tool.table(a)


def test_the_following_set_is_read_against_the_first_windows_fixed_one(
    tool, tmp_path, capsys
):
    rows = np.array([[3.0, 1, 0], [0, 2.0, 1]])
    _load(tmp_path / "one", "today", ("x", "x"), rows)
    # its third exact arm found a warm store: `follows` has none, so it does not count
    # its third exact arm found a warm store: `follows` has none, so it does not count
    _load(tmp_path / "one", "tiers", ("x", "x", "x"), rows, names=("exact", "exact.2", "exact.3"), counted={"misses": 200}, last={"misses": 20})  # fmt: skip
    _load(tmp_path / "two", "follows", ("x", "x"), rows, counted={"misses": 190}, ms=[250.0, 250.0], swaps=3)  # fmt: skip
    assert tool.table(SimpleNamespace(out=tmp_path, tag="one", reference=None)) == 0
    assert tool.table(SimpleNamespace(out=tmp_path, tag="two", reference="one")) == 0
    said = capsys.readouterr().out
    assert "| follows.exact | misses, % | -5 | -1 (-8 to 2) | in the band |" in said
    assert "| follows.exact | tok/s, % | 100 | 1 (-5 to 8) | OVER |" in said


def test_what_resident_does_to_the_text_is_recorded_and_not_judged(
    tool, tmp_path, capsys
):
    rows = np.array([[3.0, 1, 0], [0, 2.0, 1]])
    _load(tmp_path / "w", "today", ("x", "x"), rows)
    _load(tmp_path / "w", "tiers", ("x", "y"), rows[:, ::-1], names=("exact", "resident"))  # fmt: skip
    assert tool.table(SimpleNamespace(out=tmp_path, tag="w", reference=None)) == 0
    said = capsys.readouterr().out
    assert "| tiers.resident | tok/s | 2 | 5.8 (4.3 to 7.5) | UNDER |" in said
    assert "| tiers.resident | first | 50 | recorded, not judged | |" in said


def _waits(*kinds) -> list:
    """Five kinds of visit: (visits, load_us a visit, stall_us a visit)."""
    out = []
    for n, load, stall in kinds:
        hist = [0] * 128
        hist[min(127, load // 100)] = n
        out.append(
            {"visits": n, "load_us": n * load, "stall_us": n * stall, "hist": hist}
        )
    return out


NONE = (0, 0, 0)


def test_the_waits_between_two_readings_are_their_difference(tool):
    a, b = _waits((10, 0, 0), (2, 2500, 900), NONE, NONE, NONE), _waits((30, 0, 0), (6, 2500, 900), NONE, NONE, (1, 7000, 5000))  # fmt: skip
    got = tool.layer_waits(a, b)
    assert got[1]["visits"] == 4 and got[1]["load_us"] == 10_000
    assert got[1]["hist"][25] == 4 and sum(got[4]["hist"]) == 1
    assert tool.layer_waits(None, None) is None
    assert tool.layer_waits(None, b)[0]["visits"] == 30


@pytest.mark.parametrize(
    "stall, saved_ms",
    [
        (900, 90),
        (2400, 130),
    ],  # no more than the layer stood still; no more than the load is slower than a raw one
)
def test_a_lone_miss_is_priced_by_what_the_layer_stood_still_for_it(
    tool, stall, saved_ms
):
    arm = {
        "ms": [200.0, 200.0],
        "waits": _waits((50, 0, 0), (100, 2500, stall), (50, 3700, 3000), NONE, NONE),
    }
    got = tool.priced([arm])
    assert got["tok/s, lone miss raw"] == pytest.approx(2000 / (400 - saved_ms))
    assert got["share"] == [0.25, 0.5, 0.25, 0, 0]
    assert got["load ms"][:3] == [0, 2.5, 3.7] and got["load ms"][3] is None
    assert got["load ms p50"][1] == pytest.approx(2.55)
    assert tool.priced([arm, {"ms": [1.0], "waits": None}]) is None


def test_a_loader_that_does_not_count_the_waits_is_said_to(tool, tmp_path, capsys):
    rows = np.array([[3.0, 1, 0], [0, 2.0, 1]])
    _load(tmp_path / "w", "tiers", ("x", "x"), rows)
    assert tool.table(SimpleNamespace(out=tmp_path, tag="w", reference=None)) == 0
    assert "NOT PRICED" in capsys.readouterr().out
