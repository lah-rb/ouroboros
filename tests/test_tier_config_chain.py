"""An arm's league is read through its llmvp config's `extends:` chain, and its
config is resolved the way LLMVP resolves it.

Until 2026-12-20 agent/tier/runner.py read the named file alone, found its
names by a whole-tree glob, and answered "grinder" for a league that was
missing, misspelt or unreadable. Fourteen live variants of contemplator
configs (qwen3.8-27b-nothink, laguna-xs-2.1-nothink, ...) state no league of
their own, so each read as a grinder: its arm would have run under the
grinder's wall with no cycle cap. The operator approved the fix that day: the
reader follows `extends:`, the nearest file that states `tier.league` decides,
and an arm with no league to read is refused.

The agent keeps its own copy of LLMVP's resolver (runner.py says why it cannot
import llmvp/core/config.py), so these tests hold the copy to LLMVP's own
functions: on every live config, and on a catalog built to split the two.
LLMVP's module is loaded here by its path; its resolver functions take the
catalog root as a parameter. Importing it also runs LLMVP's init_config(),
which reads the machine's active_config.txt and fails, logged and swallowed,
in this venv (it validates through LLMVP's top-level `formats` package).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from agent.tier import runner
from agent.tier.runner import TierRun

_REPO = Path(__file__).resolve().parents[1]
CONFIGS = _REPO / "llmvp" / "configs"
_LLMVP_CONFIG_PY = _REPO / "llmvp" / "core" / "config.py"


@pytest.fixture(scope="module")
def llmvp():
    """LLMVP's llmvp/core/config.py, loaded by its path under a private name."""
    name = "_llmvp_core_config_for_tier_tests"
    spec = importlib.util.spec_from_file_location(name, _LLMVP_CONFIG_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # pydantic resolves the models by module name
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def live() -> list[Path]:
    """Every live config: all of llmvp/configs/ but archive/ (and hidden
    paths, which LLMVP's catalog skips). The agent under test must read this
    same checkout's catalog."""
    ours = (runner.ROOT / "llmvp" / "configs").resolve()
    assert (
        ours == CONFIGS.resolve()
    ), f"agent.tier.runner reads {ours}, not this checkout"
    out = []
    for path in sorted(CONFIGS.rglob("*.yaml")):
        parts = path.relative_to(CONFIGS).parts
        if parts[0] == "archive" or any(p.startswith(".") for p in parts):
            continue
        out.append(path)
    assert out, "no live configs found"
    return out


def _name_forms(path: Path, root: Path) -> set[str]:
    """Every way a config can be named: its stem, its path in the catalog
    (with and without `.yaml`), its path inside its kind, and its folder (a
    family name)."""
    rel = path.relative_to(root)
    forms = {path.stem, str(rel.with_suffix("")), str(rel)}
    if rel.parts[0] in ("boss", "experiments") and len(rel.parts) > 1:
        forms.add(str(Path(*rel.parts[1:]).with_suffix("")))
    if path.parent != root:
        forms.add(str(path.parent.relative_to(root)))
    return forms


def _llmvp_file(llmvp, root: Path, name: str):
    """LLMVP's answer to a name: a resolved path, None, or "refused"."""
    try:
        found = llmvp.resolve_config_path(name, root)
    except ValueError:
        return "refused"
    return None if found is None else found.resolve()


def _agent_file(name: str):
    """The agent's answer to a name, in the same three shapes."""
    try:
        found = runner.llmvp_config_file(name)
    except runner.ConfigUnresolved:
        return "refused"
    return None if found is None else found.resolve()


def _llmvp_chain(llmvp, root: Path, name: str):
    """LLMVP's chain for a name, as resolved paths, or "refused"."""
    try:
        path = llmvp.resolve_config_path(name, root)
        if path is None:
            return "refused"
        return [p.resolve() for p, _ in llmvp.config_chain(path, root)]
    except (ValueError, OSError, yaml.YAMLError):
        return "refused"


def _agent_chain(name: str):
    try:
        return [p.resolve() for p, _ in runner.llmvp_config_chain(name)]
    except runner.ConfigUnresolved:
        return "refused"


def _stated(chain: list) -> tuple:
    """(league, file) for the nearest file in a chain that states
    `tier.league` (the operator's rule, 2026-12-20); (None, None) if none."""
    for path, raw in chain:
        tier = raw.get("tier")
        if isinstance(tier, dict) and "league" in tier:
            return tier["league"], path
    return None, None


# ── the copy agrees with LLMVP ───────────────────────────────────────


def test_the_copy_keeps_llmvps_search_order_kinds_and_depth(llmvp):
    assert runner._SEARCH_KINDS == llmvp.SEARCH_DIRS
    assert runner._KIND_DIRS == llmvp._KIND_DIRS
    assert runner.MAX_EXTENDS_DEPTH == llmvp.MAX_EXTENDS_DEPTH


def test_every_live_name_resolves_as_llmvp_resolves_it(llmvp, live):
    names = set().union(*(_name_forms(p, CONFIGS) for p in live))
    differ = {
        n: (_agent_file(n), _llmvp_file(llmvp, CONFIGS, n))
        for n in sorted(names)
        if _agent_file(n) != _llmvp_file(llmvp, CONFIGS, n)
    }
    assert not differ, differ


def test_every_live_chain_is_llmvps_chain(llmvp, live):
    differ = {}
    for path in live:
        name = str(path.relative_to(CONFIGS).with_suffix(""))
        ours, theirs = _agent_chain(name), _llmvp_chain(llmvp, CONFIGS, name)
        if ours != theirs or ours == "refused":
            differ[name] = (ours, theirs)
    assert not differ, differ


@pytest.fixture
def split(tmp_path, monkeypatch):
    """A catalog built where a simpler resolver and LLMVP's part ways. The
    runner reads it as its catalog; the root is returned for LLMVP's side."""
    root = tmp_path / "llmvp" / "configs"

    def put(rel: str, body: str) -> None:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body)

    # The root kind shadows a variant in experiments/ with the same stem.
    put("m.yaml", "tier:\n  league: grinder\n")
    put("experiments/m.yaml", "extends: m\n")
    # One name in both boss/ and experiments/, and twice in the root kind.
    put("boss/dup.yaml", "x: 1\n")
    put("experiments/dup.yaml", "x: 1\n")
    put("fam1/twin.yaml", "x: 1\n")
    put("fam2/twin.yaml", "x: 1\n")
    # A family, its base found by the family's name.
    put("fam/fam.yaml", "tier:\n  league: contemplator\n")
    put("fam/fam-big.yaml", "extends: fam\n")
    # A parent in the child's own folder comes before the catalog's.
    put("base2.yaml", "tier:\n  league: grinder\n")
    put("experiments/fam/base2.yaml", "tier:\n  league: contemplator\n")
    put("experiments/fam/fam-probe.yaml", "extends: base2\n")
    # Hidden paths are not in the catalog.
    put(".hidden/h.yaml", "x: 1\n")
    # Chains that do not resolve.
    put("loop-a.yaml", "extends: loop-b\n")
    put("loop-b.yaml", "extends: loop-a\n")
    put("orphan.yaml", "extends: gone\n")
    put("not-a-map.yaml", "- a\n- b\n")
    for i in range(6):
        put(f"d{i}.yaml", f"extends: d{i + 1}\n" if i < 5 else "x: 1\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    return root


_SPLIT_NAMES = [
    "m", "m.yaml", "experiments/m", "dup", "boss/dup", "experiments/dup",
    "twin", "fam1/twin", "fam", "fam/fam", "fam-big", "fam/fam-big",
    "experiments/fam/fam-probe", "experiments/fam-probe", "fam-probe",
    "base2", "experiments/base2", "h", ".hidden/h", "loop-a", "orphan",
    "not-a-map", "d0", "d1", "d2", "nope", "boss/nope", "",
]  # fmt: skip


@pytest.mark.parametrize("name", _SPLIT_NAMES)
def test_names_resolve_as_llmvp_resolves_them(llmvp, split, name):
    assert _agent_file(name) == _llmvp_file(llmvp, split, name)


@pytest.mark.parametrize("name", _SPLIT_NAMES)
def test_chains_are_llmvps_chains(llmvp, split, name):
    assert _agent_chain(name) == _llmvp_chain(llmvp, split, name)


def test_the_cases_above_are_the_ones_a_whole_tree_glob_gets_wrong(llmvp, split):
    """The catalog is not vacuous: LLMVP answers these where a glob over the
    whole tree saw two files (the reader before 2026-12-20) and answered None."""
    assert _llmvp_file(llmvp, split, "m") == (split / "m.yaml").resolve()
    probe = _llmvp_chain(llmvp, split, "fam-probe")
    assert probe[-1] == (split / "experiments" / "fam" / "base2.yaml").resolve()
    assert runner.config_league("fam-probe") == "contemplator"
    assert runner.config_base("m") == (split / "m.yaml").resolve()


def test_archive_never_resolves(llmvp, split):
    """A retired config is not in service. LLMVP resolves an explicit
    `archive/...` path; the tier runner refuses it, and refuses a chain that
    reaches into archive/ the same way."""
    (split / "archive").mkdir()
    (split / "archive" / "old.yaml").write_text("tier:\n  league: contemplator\n")
    (split / "revived.yaml").write_text("extends: archive/old\n")
    assert _llmvp_file(llmvp, split, "archive/old") == (split / "archive/old.yaml")
    assert _llmvp_file(llmvp, split, "old") is None
    with pytest.raises(runner.ConfigUnresolved, match="archived: not in service"):
        runner.llmvp_config_file("archive/old")
    assert runner.llmvp_config_file("old") is None
    reaches = "^revived: revived.yaml extends 'archive/old': .*archived"
    with pytest.raises(runner.ConfigUnresolved, match=reaches):
        runner.config_league("revived")


# ── the league through the chain ─────────────────────────────────────


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """A catalog of chains, each named for what it shows."""
    root = tmp_path / "llmvp" / "configs"
    root.mkdir(parents=True)
    files = {
        "base": "tier:\n  league: contemplator\n",
        "kid": "extends: base\n",  # states none: inherits
        "grandkid": "extends: kid\n",  # two hops from the statement
        "own": "extends: base\ntier:\n  league: grinder\n",  # its own wins
        "stub": "extends: base\ntier:\n  status: not_yet_run\n",  # no league in it
        "null": "extends: base\ntier:\n  league:\n",  # states one: null
        "flat": "extends: base\ntier: contemplator\n",  # a tier that is no mapping
        "silent": "model:\n  name: x\n",
        "silent-kid": "extends: silent\n",
        "lost": "extends: nowhere\ntier:\n  league: grinder\n",
    }
    for name, body in files.items():
        (root / f"{name}.yaml").write_text(body)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    return root


@pytest.mark.parametrize(
    "name, league",
    [
        ("base", "contemplator"),
        ("kid", "contemplator"),
        ("grandkid", "contemplator"),
        ("own", "grinder"),
        ("stub", "contemplator"),
    ],
)
def test_the_nearest_file_that_states_a_league_decides(chain, name, league):
    assert runner.config_league(name) == league


@pytest.mark.parametrize(
    "name, verdict, says",
    [
        ("null", "bad_league", "null.yaml states tier.league: None"),
        ("flat", "bad_league", "flat.yaml states tier: 'contemplator'"),
        (
            "silent-kid",
            "no_league",
            r"no file in its chain \(silent-kid.yaml -> silent.yaml\) states",
        ),
        ("lost", "no_config", "lost.yaml extends 'nowhere', which does not resolve"),
        ("gone", "no_config", "no llmvp config by that name"),
    ],
)
def test_a_chain_with_no_league_to_read_is_refused(chain, name, verdict, says):
    """Never a default: each refusal names the config, and the file or link
    at fault, and carries its verdict (ConfigRefusal subclasses, one per
    verdict). A config whose own parent is lost is refused even though it
    states a league itself: LLMVP cannot load it, so no arm can boot it."""
    with pytest.raises(runner.ConfigRefusal, match=f"^{name}: .*{says}") as refused:
        runner.config_league(name)
    assert refused.value.verdict == verdict
    kind = {
        "no_config": runner.ConfigUnresolved,
        "no_league": runner.LeagueMissing,
        "bad_league": runner.LeagueUnknown,
    }[verdict]
    assert type(refused.value) is kind


def test_a_refused_config_is_refused_once_per_batch(chain):
    refusals = runner.batch_refusals(["kid", "gone[c]", "gone[g]", "null", "own"])
    assert [(r.config, r.verdict) for r in refusals] == [
        ("gone", "no_config"),
        ("null", "bad_league"),
    ]


# ── the live catalog ─────────────────────────────────────────────────


def test_every_live_config_with_a_tier_block_reads_a_league(llmvp, live):
    """Every live config whose chain carries a `tier:` block is meant for tier
    arms, and must resolve a league in the vocabulary. The rest (boss entries,
    OCR models, the reference) are never tier arms and are not read."""
    refused, read = [], 0
    for path in live:
        if not any("tier" in raw for _, raw in llmvp.config_chain(path, CONFIGS)):
            continue
        try:
            league = runner.config_league(path.stem)
        except runner.ConfigRefusal as why:
            refused.append(str(why))
            continue
        assert league in runner.LEAGUES, (path, league)
        read += 1
    assert not refused, "\n".join(refused)
    assert read, "no live config carries a tier block: nothing was checked"


def test_variants_that_inherit_their_league_read_what_their_chain_states(llmvp, live):
    """The configs whose own file states no league but whose chain does,
    found from the catalog: each reads the league its chain states. On
    2026-12-20 there were 29: 15 inherit grinder, which the old default gave
    them by luck, and 14 inherit contemplator and read as grinders."""
    inherit = {}
    for path in live:
        chain = llmvp.config_chain(path, CONFIGS)
        league, source = _stated(chain)
        if league is not None and source != chain[0][0]:
            inherit[path.stem] = league
    assert inherit, "no live config inherits its league: nothing was checked"
    assert {name: runner.config_league(name) for name in inherit} == inherit


# ── the protocol an arm runs under ───────────────────────────────────


class _AtTheAgent(Exception):
    """Raised where the arm would start its agent: the arm got that far."""


def test_a_variant_runs_under_its_bases_contemplator_protocol(tmp_path, monkeypatch):
    """The bug's cost, end to end: a variant that states no league of its own
    starts its agent with its base's contemplator cycle cap and wall."""
    configs = tmp_path / "llmvp" / "configs"
    configs.mkdir(parents=True)
    (configs / "base.yaml").write_text("tier:\n  league: contemplator\n")
    (configs / "base-nothink.yaml").write_text("extends: base\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "TIER_WORK_ROOT", tmp_path / "tier_work")
    base = tmp_path / "tier_run"
    base.mkdir()
    (base / "base-nothink_server.log").write_text("")
    arm = TierRun(arms=["base-nothink"], base=base)
    monkeypatch.setattr(arm, "_stop_server", lambda: True)
    monkeypatch.setattr(arm, "_boot_server", lambda serve, slog: "")
    monkeypatch.setattr(arm, "_read_machine", lambda: ("rig", ""))
    started: list[list[str]] = []

    def popen(cmd, **kw):
        started.append(list(cmd))
        raise _AtTheAgent()

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    with pytest.raises(_AtTheAgent):
        arm._run_arm(1, "base-nothink")

    (argv,) = started
    assert argv[argv.index("--max-cycles") + 1] == str(runner.CONTEMPLATOR_CYCLES)
    log = (base / "batch.log").read_text()
    assert "league=contemplator" in log
    assert f"wall {runner.CONTEMPLATOR_WALL} = first inspection" in log
