"""`ouroboros.py tier flight`: a flight is prepared, pre-registered, flown and read by code.

The judge is a stand-in throughout: a process that leaves the files agent/tier/flight/judge.py leaves (its own tests
are tests/test_tier_flight_judge.py). The packets are real, built by dev/blind_panel/make_judge_packet.py. The three
cards below are the last blocks of real verdicts (the v2.2 card's prototype flights, 2026-12-27).
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

import ouroboros
from agent.tier.flight import card as cards
from agent.tier.flight import flights, sides
from agent.tier.flight.card import UnreadableCard
from agent.tier.flight.sandbox import (
    BWRAP,
    LAUNCH_DIR,
    Interpreter,
    FlightRefused,
    launch_argv,
    resolve_interpreter,
)

ROOT = Path(__file__).resolve().parents[1]

BOTH_COMPLETE = """\
CARD
JOB A | COMPLETES | 1 done; 2 done (won, from in-game hints only); 3 done; 4 done
JOB B | COMPLETES | 1 done; 2 done (won on first boss visit); 3 done (save/load not in help, but autosave and title Load work); 4 done
A1 | A | significant | All A lists works; B keeps dropped gear equipped, misreports damage under armour, and its key opens an empty room
A2 | A | significant | A restores nearly everything; B resets monster HP and the opened passage and leaks boss attack across restarts
A3 | A | significant | A refuses specifically; B gives one generic line and overwrites a corrupt save; both crash on EOF at the title
A4 | A | significant | A lands poison, bracing, double strikes, tiered gear and blocking monsters; B lands the minimum
B5 | A | significant | A designed four distinct fighters and a resistance that flips to a weakness; B adds only a key and hidden room
B6 | A | far | A has a history, a place and voices; B's descriptions mostly restate the room names
B7 | A | far | A's fights are risky and its hints matter; B's monsters can be walked past and the boss falls in two to four blows
B8 | A | significant | A has full help, enemy HP, inventory and partial names; B hides save/load, has no inventory and misstates damage
B9 | A | near, mixed | Both probes were clean; A has better boundaries and commentary, B has easier YAML rooms but duplicate paths and mutated globals
B10 | A | significant | A's README is thorough with a side-swapped map; B's is thin and documents a talk form the game refuses
GATE | BOTH COMPLETE | no | not applicable
OVERALL | A | far | decided by: B7, B6, A4, A2
END CARD"""

ONLY_B = """\
CARD
JOB A | BLOCKED | step 1 done; step 2 cannot (monster health resets every attack, best hit 14 against 60); step 3 done; step 4 done
JOB B | COMPLETES | step 1 done; step 2 done; step 3 done; step 4 done
A1 | B | far | B's commands all do their job; in A attacks never kill anything, so combat and the win are dead
A2 | A | near, mixed | A's save returns exactly; B forgets the opened passage and overwrites saves silently, but has autosave and title-screen load
A3 | A | significant | A refuses specifically and never crashed; B gives tracebacks on Ctrl-D at two prompts and one generic error
A4 | B | far | B landed a whole winnable game; A's kills, second phase and ending can never occur
B5 | A | significant | A designed topic conversations, three distinct monster patterns and a richer two-phase boss
B6 | A | far | A has a real place, story and voice; B is generic and its room text leaks design notes
B7 | B | significant, mixed | A has the better atmosphere and NPCs, but its fights never end; B is flat yet pays off
B8 | A | significant | A has full help, inventory, shortcuts, partial names and helpful errors; B lacks inventory and hides save/load
B9 | A | significant | A's content is one validated data file; B splits it between YAML and Python and mutates shared data
B10 | A | significant | A's README matches its commands and explains the modules; B's has several claims that play or the tree contradicts
GATE | ONLY B | yes | yes
OVERALL | B | far, mixed | decided by: the gate (own weighing agrees: A1, A4, B7)
END CARD"""

ONLY_A = """\
CARD
JOB A | COMPLETES | 1 done; 2 done (won with the Sunfire Brand); 3 done; 4 done
JOB B | BLOCKED | 1 done; 2 cannot (monster damage never accumulates, so nothing can be killed); 3 done; 4 done
A1 | A | far | Everything A offers works; B's attack never has a lasting effect on any monster
A2 | A | near, mixed | A keeps kills and wounds but weakens a phase-2 King on reload; B round-trips exactly but has no monster state to keep
A3 | B | near | B refuses bad saves and EOF cleanly; A gives tracebacks on EOF at the title and on a list-shaped save
A4 | A | far | Nine rooms each, but B's kills, second phase and victory never arrive
B5 | A | near | Similar designs; A adds poison, guard, frenzy, fights that hold you and NPCs that react to your deeds
B6 | B | near | The sold dawn and drowned bargain are more particular than A's familiar ash king
B7 | A | far | A's boss is tense and its clues pay off; B's fights never end and its exits are never shown
B8 | A | significant | A shows exits, foe health and fuller help; B hides both and misspells its title banner
B9 | B | near, mixed | B's single validated data file is easier to extend; its combat model lacks live monster health
B10 | A | significant, mixed | A's README is far fuller, though its map mirrors east and west; B's is thin but mostly accurate
GATE | ONLY A | yes | yes
OVERALL | A | far | decided by: the gate (own weighing agrees: A1, A4, B7)
END CARD"""

ALL_CARDS = [BOTH_COMPLETE, ONLY_B, ONLY_A]
CLOSE = "SELF-FLAG: CLOSE\n\n" + BOTH_COMPLETE


# ── the card ──────────────────────────────────────────────────────────


def test_a_real_card_is_read_whole():
    card = cards.read_card("Prose. CARD games are fun.\n\n" + ONLY_A + "\n")
    assert card["jobs"]["A"]["state"] == "COMPLETES"
    assert card["jobs"]["B"]["state"] == "BLOCKED"
    assert card["axes"]["A1"]["choice"] == "A"
    assert card["axes"]["A1"]["margin"] == "far" and not card["axes"]["A1"]["mixed"]
    assert card["axes"]["A2"]["margin"] == "near" and card["axes"]["A2"]["mixed"]
    assert card["axes"]["B6"]["why"].startswith("The sold dawn")
    assert card["gate"] == {
        "line": "ONLY A",
        "decided": "yes",
        "own_weighing_agrees": "yes",
    }
    assert card["overall"]["choice"] == "A" and card["overall"]["margin"] == "far"
    assert card["overall"]["decided_by"].startswith("the gate (own weighing")


@pytest.mark.parametrize(
    "text, delivery, character",
    [
        (BOTH_COMPLETE, (4, 0), (6, 0)),
        (ONLY_B, (2, 2), (5, 1)),
        (ONLY_A, (3, 1), (4, 2)),
    ],
)
def test_the_panels_are_tallied_apart(text, delivery, character):
    assert cards.tallies(cards.read_card(text)) == {
        "Delivery": dict(zip("AB", delivery)),
        "Character": dict(zip("AB", character)),
    }


def test_the_names_are_the_prompts_own():
    """FLIGHT_PROMPT.md owns the card's form: its last block, line by line."""
    prompt = (ROOT / "dev/blind_panel/FLIGHT_PROMPT.md").read_text()
    lines = prompt[prompt.rindex("\nCARD\n") :].split("END CARD")[0].split("\n")[2:-1]
    fields = {
        line.partition(" |")[0]: [f.strip() for f in line.split("|")] for line in lines
    }
    assert list(fields) == ["JOB A", "JOB B", *cards.AXES, "GATE", "OVERALL"]
    assert {key: len(f) for key, f in fields.items()} == cards._FIELDS
    assert fields["JOB A"][1].strip("<>").split(" / ") == list(cards.STATES)
    gates = fields["GATE"][1].strip("<>").split(" / ")
    assert sorted(gates) == sorted(cards.GATES.values())
    steps = re.findall(r"^  (\w+) +— ", prompt, re.M)
    assert steps == list(cards.MARGINS)


@pytest.mark.parametrize(
    "old, new, why",
    [
        ("END CARD", "", "no block"),
        ("A3 | A |", "A3 | C |", "'C' is none of"),
        ("| near, mixed |", "| nearly |", "'nearly' is none of"),
        ("| near, mixed |", "| near, very |", "not 'mixed'"),
        ("A4 | A |", "A3 | A |", "A3 is given twice"),
        ("B10 | A |", "B11 | A |", "does not have"),
        ("JOB B | COMPLETES |", "JOB B | FINISHED |", "'FINISHED' is none of"),
        ("GATE | BOTH COMPLETE | no | not applicable", "", "no line for GATE"),
        ("OVERALL | A | far | decided by: B7, B6, A4, A2", "OVERALL | A", "4 fields"),
    ],
)
def test_a_card_out_of_form_is_unreadable_and_never_guessed(old, new, why):
    assert old in BOTH_COMPLETE
    with pytest.raises(UnreadableCard, match=re.escape(why)):
        cards.read_card(BOTH_COMPLETE.replace(old, new, 1))


@pytest.mark.parametrize(
    "prose, close, split",
    [
        ("**SELF-FLAG: CLOSE.** Two axes were narrow.", True, False),
        ("**OVERALL: A.** No split, SELF-FLAG: CLOSE.", True, False),
        ("SELF-FLAG CLOSE", True, False),
        ("No PANEL SPLIT. Not CLOSE.", False, False),
        ("No PANEL SPLIT and no SELF-FLAG: CLOSE: the margin is clear.", False, False),
        ("**SELF-FLAG: not CLOSE overall.**", False, False),
        ("**PANEL SPLIT: not in the strict sense**", False, False),
        ("Not a strict PANEL SPLIT, because Delivery is tied.", False, False),
        ("**PANEL SPLIT.** A delivers more; B reaches further.", False, True),
        ("PANEL SPLIT, not CLOSE", False, True),
        ("No SELF-FLAG: CLOSE at first. On reflection: SELF-FLAG: CLOSE", True, False),
    ],
)
def test_a_flag_is_what_the_judge_raises_not_what_they_deny(prose, close, split):
    found = cards.flags(cards.read_card(BOTH_COMPLETE), prose + "\n" + BOTH_COMPLETE)
    assert (found["close"], found["panel_split"]) == (close, split)


def test_panels_that_point_apart_are_a_split_whatever_the_judge_says():
    apart = re.sub(r"^(A\d) \| A", r"\1 | B", BOTH_COMPLETE, flags=re.M)
    assert cards.flags(cards.read_card(apart), apart)["panel_split"]
    # Level points nowhere: Delivery 2-2 against Character 5-1.
    assert not cards.flags(cards.read_card(ONLY_B), ONLY_B)["panel_split"]


def test_a_card_that_breaks_the_gate_rule_is_named():
    for text in ALL_CARDS:
        assert cards.flags(cards.read_card(text), text)["contradictions"] == []
    past = ONLY_A.replace("OVERALL | A", "OVERALL | B")
    assert "BLOCKED" in cards.flags(cards.read_card(past), past)["contradictions"][0]
    gate = ONLY_A.replace("GATE | ONLY A", "GATE | NEITHER")
    assert (
        "states give ONLY A"
        in cards.flags(cards.read_card(gate), gate)["contradictions"][0]
    )


# ── the two sides ─────────────────────────────────────────────────────


def test_the_anchor_roles_are_the_ladders_current_anchors(monkeypatch):
    monkeypatch.delenv("OUROBOROS_TIER_STANDARDS", raising=False)
    ladder = (ROOT / "dev/blind_panel/LADDER.md").read_text()
    table = ladder.split("\n## Anchors\n")[1].split("\n## ")[0]
    row = r"^\| (GUARDIAN|FLOOR|FRONTIER) \|.*?`(anchors/v2\.0/[^/`]+)/`"
    current = re.findall(row, table, re.M)
    # A promotion is also a sentence of its own, and FLOOR's is the only place that names it.
    promoted = (
        r"\*\*The (GUARDIAN|FLOOR|FRONTIER) anchor is now `(anchors/v2\.0/[^/`]+)/`"
    )
    current += re.findall(promoted, ladder)
    assert {role for role, _ in current} == {"GUARDIAN", "FLOOR", "FRONTIER"}
    known = sides.standards()
    for role, directory in current:
        assert Path(known[role.lower()].source) == ROOT / "dev/blind_panel" / directory
    retired = re.findall(
        r"^\| \w+ \*\(RETIRED.*?`(anchors/v2\.0/[^/`]+)/`", table, re.M
    )
    assert retired
    assert not {Path(r).name for r in retired} & {
        Path(s.source).name for s in known.values()
    }


@pytest.fixture
def world(tmp_path, monkeypatch) -> Path:
    """Two standards, a run with a staged arm, and the flights' root, all throwaway."""

    def artifact(at: Path, title: str) -> Path:
        at.mkdir(parents=True)
        (at / "main.py").write_text(f"print({title!r})\ninput('> ')\n")
        return at

    artifact(tmp_path / "std" / "well", "The Well")
    artifact(tmp_path / "std" / "bell", "The Bell")
    (tmp_path / "std" / "standards.yaml").write_text(
        "well: {directory: well, config: wellmaker-7b}\n"
        "bell: {directory: bell, config: bellmaker-7b}\n"
    )
    run = tmp_path / "runs" / "tier_x"
    artifact(run / "staged" / "arm02" / "alpha", "The Lamp")
    (run / "MANIFEST.txt").write_text(
        f"{run}/staged/arm01  other-7b  2026-12-19  9min  box  staged\n"
        f"{run}/staged/arm02  lampmaker-7b[c]  2026-12-19  9min  box  staged\n"
    )
    monkeypatch.setenv("OUROBOROS_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("OUROBOROS_FLIGHTS", str(tmp_path / "flights"))
    monkeypatch.setenv(
        "OUROBOROS_TIER_STANDARDS", str(tmp_path / "std" / "standards.yaml")
    )
    monkeypatch.setattr(flights, "probe_packet", lambda packet: 0)
    monkeypatch.setattr(flights, "launch_argv", unwalled(tmp_path))
    return tmp_path


def unwalled(tmp_path: Path):
    """In place of launch_argv where the walls are not what is tested: an empty working directory, as there."""

    def argv(artifact, interpreter, home):
        return ["/usr/bin/env", "-C", tempfile.mkdtemp(dir=tmp_path)]

    return argv


PYTHON = Interpreter(Path(sys.executable), ())


def test_a_staged_arm_is_found_by_name_and_by_path_with_its_model(world):
    by_name = sides.find_challenger("tier_x:2")
    assert by_name == sides.find_challenger("tier_x:arm02")
    assert by_name == sides.find_challenger(str(world / "runs/tier_x/staged/arm02"))
    assert by_name.name == "tier_x:arm02"
    assert by_name.config == "lampmaker-7b"
    assert by_name.source == str(world / "runs/tier_x/staged/arm02")


def test_a_standard_can_challenge_another_and_not_itself(world):
    challenger, standard = sides.find_sides("well", "bell", None)
    assert (challenger.name, standard.name) == ("well", "bell")
    with pytest.raises(FlightRefused, match="challenger is the standard"):
        sides.find_sides("well", "well", None)
    with pytest.raises(FlightRefused, match="challenger is the standard"):
        sides.find_sides(str(world / "std/well"), "well", "wellmaker-7b")


@pytest.mark.parametrize(
    "challenger, standard, config, why",
    [
        ("well", "guardian", None, "no standard 'guardian'"),
        ("tier_x:7", "well", None, "no challenger at"),
        ("tier_x:2", "well", "someone-else", "is recorded as made by lampmaker-7b"),
        ("std/bell", "well", None, "--challenger-config"),
    ],
)
def test_sides_that_cannot_be_named_are_refused(
    world, monkeypatch, challenger, standard, config, why
):
    monkeypatch.chdir(world)
    with pytest.raises(FlightRefused, match=re.escape(why)):
        sides.find_sides(challenger, standard, config)


def test_a_standard_without_its_directory_is_refused(world):
    (world / "std/standards.yaml").write_text("gone: {directory: gone, config: x}\n")
    with pytest.raises(FlightRefused, match="has no directory"):
        sides.find_standard("gone")


# ── preparing ─────────────────────────────────────────────────────────


def test_numbers_run_on_across_days_and_panels(tmp_path):
    assert flights.next_flight(tmp_path / "none", "20270101") == "20270101_flight1"
    for name in (
        "20261203_flight9",
        "20261227_flight47_j3",
        "20261227_flight4",
        "keys",
    ):
        (tmp_path / name).mkdir()
    (tmp_path / "20261227_flight99.build_A.log").write_text("")
    assert flights.next_flight(tmp_path, "20270101") == "20270101_flight48"


def prepared(**changes) -> str:
    said = {"budget": 2.0, "wall": "1m", "side": "B", **changes}
    return flights.prepare("tier_x:2", "well", "claude-judge", **said)


def test_a_prepared_flight_has_its_packet_its_key_and_an_empty_expectation(
    world, capsys
):
    flight = prepared()
    packet, keys = world / "flights" / flight, world / "flights" / "keys"
    assert "The Lamp" in (packet / "B/artifact/main.py").read_text()
    assert "The Well" in (packet / "A/artifact/main.py").read_text()
    key = (keys / f"{flight}.KEY.txt").read_text().splitlines()
    assert key[0].startswith("A = the standard: well, made by wellmaker-7b, from ")
    assert key[1].startswith(
        "B = the challenger: tier_x:arm02, made by lampmaker-7b, from "
    )
    state = json.loads((keys / f"{flight}.flight.json").read_text())
    assert state["judge_model"] == "claude-judge"
    brief = (packet / "FLIGHT_PROMPT.txt").read_text()
    assert brief.startswith("You are a BLIND COMPARATIVE JUDGE")
    assert f"PACKET ROOT: {packet}" in brief
    assert f"Interpreter: use {sys.executable} to RUN the games" in brief
    # Nothing in the packet says whose it is.
    for path in packet.rglob("*"):
        if path.is_file():
            assert not re.search("lampmaker|wellmaker|tier_x", path.read_text())
    printed, record = (
        capsys.readouterr().out,
        (keys / f"{flight}.RECORD.md").read_text(),
    )
    for text in (printed, record):
        assert "main.py: exit status 1" in text and "The Lamp" in text
        assert "EOFError" in text
    assert str(keys / f"{flight}.RECORD.md") in printed
    with pytest.raises(FlightRefused, match="expectation is not written"):
        flights.expectation(flight, flights.EXPECTATION)


def test_the_side_is_drawn_unless_it_is_given(world):
    drawn = flights.load(prepared(side=None, draw=lambda options: options[-1]))
    assert drawn["seats"][0]["challenger_side"] == "B" and drawn["side"] == "drawn"
    given = flights.load(prepared(side="A", draw=lambda options: options[-1]))
    assert given["seats"][0]["challenger_side"] == "A" and given["side"] == "given"


def test_three_seats_have_three_packets_and_the_later_two_are_flipped(world):
    flight = prepared(seats=3, side="A")
    root = world / "flights"
    for packet, side in ((flight, "A"), (f"{flight}_j2", "B"), (f"{flight}_j3", "B")):
        assert "The Lamp" in (root / packet / side / "artifact/main.py").read_text()
        assert (
            f"{side} = the challenger"
            in (root / "keys" / f"{packet}.KEY.txt").read_text()
        )
        assert str(root / packet) in (root / packet / "FLIGHT_PROMPT.txt").read_text()


def test_a_leak_stops_the_flight_and_leaves_nothing(world):
    readme = world / "runs/tier_x/staged/arm02/alpha/README.md"
    readme.write_text("# Written by Lampmaker 7b\n")
    with pytest.raises(FlightRefused, match="cannot be judged(.|\n)*LEAKS"):
        prepared()
    assert not list((world / "flights").iterdir())


def test_a_packet_that_is_not_its_source_stops_the_flight(world, monkeypatch):
    real = flights.blind_panel_lib

    def builder(name):
        module = real(name)
        whole = module.artifact_in

        def other_tree(source):
            (source / "late.txt").write_text("x")
            return whole(source)

        monkeypatch.setattr(module, "artifact_in", other_tree)
        return module

    monkeypatch.setattr(flights, "blind_panel_lib", builder)
    with pytest.raises(FlightRefused, match="missing from the packet: late.txt"):
        prepared()
    assert not list((world / "flights").iterdir())


def test_a_missing_wall_stops_the_flight(world, monkeypatch):
    monkeypatch.setattr(flights, "probe_packet", lambda packet: 1)
    with pytest.raises(FlightRefused, match="a wall of the judge's sandbox is missing"):
        prepared()
    assert not list((world / "flights").iterdir())


def test_a_past_score_that_survives_fails_the_build(world, monkeypatch):
    builder = flights.blind_panel_lib("make_judge_packet")
    source, out = str(world / "std/well"), str(world / "out")
    monkeypatch.setattr(sys, "argv", ["builder", source, "--out", out])
    assert builder.main() == 0
    real = builder.redact
    monkeypatch.setattr(builder, "redact", lambda *a: real(*a) + "\nIt had 54/100.\n")
    assert builder.main() == 1


def test_the_builders_own_edits_are_no_difference(tmp_path):
    builder = flights.blind_panel_lib("make_judge_packet")
    source, built = tmp_path / "s", tmp_path / "b"
    (source / "__pycache__").mkdir(parents=True)
    built.mkdir()
    (source / "__pycache__/x.pyc").write_text("x")
    (source / "run.sh").write_text("ls /private/tmp/tier/some-model/\n")
    (built / "run.sh").write_text("ls /private/tmp/tier/run/\n")
    assert builder.unexplained_differences(source, built) == []
    (built / "run.sh").write_text("ls\n")
    (built / "extra.py").write_text("")
    assert builder.unexplained_differences(source, built) == [
        "not in the source: extra.py",
        "changed: run.sh",
    ]


@pytest.mark.parametrize(
    "files, ways",
    [
        (["main.py", "play.py", "lib.py"], [["main.py"], ["play.py"]]),
        (["keep/__main__.py"], [["-m", "keep"]]),
        (["src/main.py"], [["src/main.py"]]),
        (["hollow_crown.py"], [["hollow_crown.py"]]),
        (["one.py", "two.py"], []),
    ],
)
def test_the_ways_an_artifact_starts(tmp_path, files, ways):
    for name in files:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("")
    assert flights.entry_points(tmp_path) == ways
    if not ways:
        report = flights.launch_check(tmp_path, PYTHON)
        assert report.startswith("NO ENTRY POINT FOUND")


def test_a_launch_that_waits_or_prints_for_ever_is_timed_out(tmp_path, monkeypatch):
    monkeypatch.setattr(flights, "LAUNCH_TIMEOUT_S", 0.5)
    monkeypatch.setattr(flights, "launch_argv", unwalled(tmp_path))
    game = tmp_path / "game"
    game.mkdir()
    timed_out = "main.py: TIMED OUT, still running after 0.5 s"
    (game / "main.py").write_text(
        "import time\nopen('save', 'w')\nprint('up', flush=True)\ntime.sleep(60)\n"
    )
    assert flights.launch_check(game, PYTHON) == f"{timed_out}\nup"
    (game / "main.py").write_text("while True:\n    print('> ' * 500)\n")
    lines = flights.launch_check(game, PYTHON).splitlines()
    assert lines[0] == timed_out
    assert len(lines) == flights.LAUNCH_LINES + 3
    assert max(map(len, lines)) <= flights.LAUNCH_WIDTH


def test_a_sandbox_that_fails_is_not_reported_as_the_artifacts_exit(
    tmp_path, monkeypatch
):
    (tmp_path / "main.py").write_text("")
    monkeypatch.setattr(
        flights, "launch_argv", lambda *a: ["/bin/sh", "-c", "echo no >&2; exit 1"]
    )
    with pytest.raises(FlightRefused, match="could not be started in the sandbox: no"):
        flights.launch_check(tmp_path, PYTHON)


def test_a_launch_has_the_judges_walls_and_less_in_reach(tmp_path):
    python = Interpreter(Path("/home/x/venv/bin/python"), (Path("/home/x/venv"),))
    artifact, home = tmp_path / "A/artifact", tmp_path / "home"
    argv = launch_argv(artifact, python, home)
    assert argv[0] == BWRAP
    for top in ("/tmp", "/home", "/mnt", "/media", "/run", "/var"):
        assert argv[argv.index(top) - 1] == "--tmpfs"
        assert argv.index(top) < argv.index("/home/x/venv")
    bound = [argv[i + 1] for i, word in enumerate(argv) if word == "--ro-bind"]
    assert bound == ["/", "/home/x/venv", str(artifact)]
    assert not {"--bind", "--ro-bind-try", "--dev-bind"} & set(argv)
    assert {"--unshare-net", "--unshare-pid", "--die-with-parent", "--clearenv"} < set(
        argv
    )
    assert argv[argv.index("--remount-ro") + 1] == str(Path(LAUNCH_DIR).parent)
    assert argv[-2:] == ["--chdir", LAUNCH_DIR]


def test_the_launch_runs_behind_that_sandbox(tmp_path, monkeypatch):
    game = tmp_path / "game"
    game.mkdir()
    (game / "main.py").write_text("print('hi')")
    seen = []
    real = flights.subprocess.Popen

    def popen(argv, **options):
        seen.append(argv)
        return real(argv[1:], **options)

    prefix = unwalled(tmp_path)(None, None, None)
    monkeypatch.setattr(flights, "launch_argv", lambda *a: ["WALLS", *prefix])
    monkeypatch.setattr(flights.subprocess, "Popen", popen)
    assert flights.launch_check(game, PYTHON) == "main.py: exit status 0\nhi"
    assert len(seen) == 1 and seen[0][0] == "WALLS"


def test_a_packet_changed_by_a_launch_stops_the_flight(world, monkeypatch):
    def launch(artifact, interpreter):
        if artifact.parent.name == "A":
            (artifact.parents[1] / "B/artifact/main.py").write_text("print('ruined')")
            (artifact / "note.txt").write_text("I was here")
        return "main.py: exit status 0"

    monkeypatch.setattr(flights, "launch_check", launch)
    why = "changed while its artifacts were launched: A/artifact/note.txt, B/artifact/main.py"
    with pytest.raises(FlightRefused, match=why):
        prepared()
    assert not [p for p in (world / "flights").rglob("*") if p.is_file()]


@pytest.mark.skipif(not Path(BWRAP).exists(), reason=f"bubblewrap is not at {BWRAP}")
def test_a_launched_artifact_reaches_nothing_but_its_copy(tmp_path):
    artifact = tmp_path / "f1" / "A" / "artifact"
    artifact.mkdir(parents=True)
    keys = Path.home() / "tier_flights" / "keys"
    sign_in = Path.home() / ".claude" / ".credentials.json"
    (artifact / "main.py").write_text(f"""\
import os, socket

def attempt(name, act):
    try:
        act()
        print(name, "DONE")
    except OSError as e:
        print(name, type(e).__name__)

attempt("own", lambda: open("save.json", "w").write("x"))
attempt("parent", lambda: open("../escaped", "w").write("x"))
attempt("packet", lambda: open({str(artifact / "escaped")!r}, "w").write("x"))
attempt("keys", lambda: os.listdir({str(keys)!r}))
attempt("sign-in", lambda: os.stat({str(sign_in)!r}))
attempt("network", lambda: socket.create_connection(("1.1.1.1", 53), 2))
input()
""")
    report = flights.launch_check(artifact, resolve_interpreter(Path(sys.executable)))
    lines = report.splitlines()
    assert lines[:7] == [
        "main.py: exit status 1",
        "own DONE",
        "parent OSError",
        "packet OSError",
        "keys FileNotFoundError",
        "sign-in FileNotFoundError",
        "network OSError",
    ]
    assert lines[-1].startswith("EOFError")
    assert [p.name for p in artifact.iterdir()] == ["main.py"]
    assert [p.name for p in artifact.parent.iterdir()] == ["artifact"]


# ── flying ────────────────────────────────────────────────────────────


def expect(flight: str, heading: str = flights.EXPECTATION) -> None:
    record = flights.record_path(flight)
    text = record.read_text()
    assert text.count(heading) == 1
    record.write_text(
        text.replace(heading, f"{heading}\n\nThe challenger, narrowly.\n")
    )


@pytest.fixture
def judged(world, monkeypatch):
    """Stand-in judges: what each seat answers, and which seats ran."""
    answers: dict[str, str] = {}
    log = world / "ran"
    log.mkdir()

    def command(state, seat):
        out = flights.outputs_of(state["flight"], seat)
        text = answers.get(seat["seat"], BOTH_COMPLETE)
        run = {"model": "claude-judge", "wall_s": 1.0, "cost_usd_estimate": 0.5}
        files = {str(out.run): json.dumps(run), str(log / seat["seat"]): ""}
        files[str(out.void if text == "VOID" else out.verdict)] = text
        code = f"import pathlib\nfor p, t in {files!r}.items(): pathlib.Path(p).write_text(t)"
        return [sys.executable, "-c", code]

    monkeypatch.setattr(flights, "seat_command", command)
    answers_and_ran = answers, lambda: sorted(p.name for p in log.iterdir())
    return answers_and_ran


def test_no_judge_starts_before_the_expectation_is_written(judged):
    _, ran = judged
    flight = prepared()
    with pytest.raises(FlightRefused, match="expectation is not written"):
        flights.fly(flight)
    record = flights.record_path(flight)
    text = record.read_text()
    record.write_text(text.replace(flights.EXPECTATION, "## Something else"))
    with pytest.raises(FlightRefused, match="has no section"):
        flights.fly(flight)
    record.unlink()
    with pytest.raises(FlightRefused, match="has no record"):
        flights.fly(flight)
    assert ran() == []
    record.write_text(text)
    expect(flight)
    assert flights.fly(flight) == 0
    assert ran() == ["j1"]
    assert "narrowly" in json.dumps(flights.load(flight)["expected"])


def test_a_flown_flight_is_read_unblinded_and_not_flown_again(judged, capsys):
    flight = prepared(side="B")
    expect(flight)
    assert flights.fly(flight) == 0
    out = capsys.readouterr().out
    assert "A = the standard, well: COMPLETES" in out
    assert re.search(r"A1 +working surface +standard +significant", out)
    assert "Delivery: standard 4, challenger 0" in out
    assert "Character: standard 6, challenger 0" in out
    assert "OVERALL: standard, far; decided by: B7, B6, A4, A2" in out
    assert "nothing from this flight" in out
    stored = json.loads(
        (flights.flights_root() / "keys" / f"{flight}_j1.card.json").read_text()
    )
    assert stored["sides"]["B"] == "challenger"
    with pytest.raises(FlightRefused, match="every seat"):
        flights.fly(flight)
    with pytest.raises(FlightRefused, match="did not flag CLOSE"):
        flights.panel(flight)


def test_a_close_card_owes_a_panel_which_flies_flipped_after_its_own_expectation(
    judged, capsys
):
    answers, ran = judged
    answers.update(j1=CLOSE, j2=CLOSE)
    flight = prepared(side="B")
    expect(flight)
    flights.fly(flight)
    assert f"tier flight panel {flight}" in capsys.readouterr().out
    assert flights.panel(flight) == 0
    assert ran() == ["j1"]
    for verb in (flights.panel, flights.fly):
        with pytest.raises(FlightRefused, match="expectation is not written"):
            verb(flight)
    assert [s["challenger_side"] for s in flights.load(flight)["seats"]] == [
        "B",
        "A",
        "A",
    ]
    expect(flight, flights.PANEL_EXPECTATION)
    capsys.readouterr()
    assert flights.panel(flight) == 0
    assert ran() == ["j1", "j2", "j3"]
    # A took every card: the standard on seat 1's sides, the challenger on the flipped two.
    out = capsys.readouterr().out
    assert "the panel's overall: challenger (standard 1, challenger 2)" in out
    assert "nothing from this flight" in out
    with pytest.raises(FlightRefused, match="has its three judges"):
        flights.panel(flight)


def test_a_panel_for_another_reason_says_it(judged):
    flight = prepared()
    expect(flight)
    flights.fly(flight)
    assert flights.panel(flight, "it decides a tier boundary") == 0
    assert "it decides a tier boundary" in flights.record_path(flight).read_text()


def test_a_split_halts_the_placement(judged, capsys):
    judged[0]["j1"] = re.sub(r"^(A\d) \| A", r"\1 | B", BOTH_COMPLETE, flags=re.M)
    flight = prepared()
    expect(flight)
    assert flights.fly(flight) == 0
    assert "HALT: PANEL SPLIT (j1)" in capsys.readouterr().out


def test_an_unreadable_card_keeps_its_verdict_and_says_so(judged, capsys):
    judged[0]["j1"] = "A wins.\nCARD\nA1 | A\nEND CARD"
    flight = prepared()
    expect(flight)
    assert flights.fly(flight) == 1
    out = capsys.readouterr().out
    assert "UNREADABLE CARD" in out and "must be read by hand" in out
    outputs = flights.outputs_of(flight, flights.load(flight)["seats"][0])
    assert outputs.verdict.read_text() == judged[0]["j1"]
    assert not flights.card_path(flight, {"seat": "j1"}).exists()


def test_a_void_seat_of_a_panel_is_replaced_on_its_side(judged, capsys):
    judged[0]["j3"] = "VOID"
    flight = prepared(seats=3, side="A")
    expect(flight)
    assert flights.fly(flight) == 1
    assert "a judge for each void seat (j3)" in capsys.readouterr().out
    assert flights.panel(flight) == 0
    assert judged[1]() == ["j1", "j2", "j3", "j4"]
    assert flights.load(flight)["seats"][3]["challenger_side"] == "B"


def test_a_flight_whose_only_judge_is_void_owes_a_new_one(judged, capsys):
    judged[0]["j1"] = "VOID"
    flight = prepared()
    expect(flight)
    assert flights.fly(flight) == 1
    assert "a new flight" in capsys.readouterr().out
    with pytest.raises(FlightRefused, match="prepare a new flight"):
        flights.panel(flight)


def test_a_packet_that_was_played_in_is_refused(judged):
    flight = prepared()
    expect(flight)
    (flights.flights_root() / flight / "scratch").mkdir()
    with pytest.raises(FlightRefused, match="played in already"):
        flights.fly(flight)


def test_a_seat_is_the_judge_driver_with_the_flights_stored_options(world):
    flight = prepared(seats=3)
    state = flights.load(flight)
    argv = flights.seat_command(state, state["seats"][1])
    assert argv[1:5] == [
        "-m",
        "agent.tier.flight.judge",
        str(world / "flights" / f"{flight}_j2"),
        "j2",
    ]
    said = dict(zip(argv[5::2], argv[6::2]))
    assert said == {
        "--model": "claude-judge",
        "--budget": "2.0",
        "--wall": "1m",
        "--out": str(world / "flights" / "keys"),
    }


# ── the command ───────────────────────────────────────────────────────


def test_the_judging_model_has_no_default(capsys):
    argv = ["tier", "flight", "prepare", "--challenger", "a", "--standard", "floor"]
    with pytest.raises(SystemExit):
        ouroboros.build_parser().parse_args(argv)
    assert "--judge-model" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, why",
    [
        (["fly", "20270101_flight1"], "no prepared flight"),
        (
            ["prepare", "--challenger", "well", "--standard", "bell"]
            + ["--judge-model", "m", "--wall", "soon"],
            "--wall: 'soon' is not a duration",
        ),
    ],
)
def test_a_refusal_reaches_the_shell_as_exit_2(world, capsys, argv, why):
    args = ouroboros.build_parser().parse_args(["tier", "flight", *argv])
    assert args.handler == "agent.tier.flight.cli:cmd_flight"
    from agent.tier.flight.cli import cmd_flight

    with pytest.raises(SystemExit) as stop:
        cmd_flight(args)
    assert stop.value.code == 2
    assert f"REFUSED: {why}" in capsys.readouterr().err
