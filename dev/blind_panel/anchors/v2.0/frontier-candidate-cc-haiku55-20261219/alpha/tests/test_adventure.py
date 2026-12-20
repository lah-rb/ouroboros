"""Tests for the adventure. Run from the project directory with: python -m unittest"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest

from adventure.battle import FLED, Battle
from adventure.game import Game
from adventure.model import QuitGame, SaveError
from adventure.parser import find, parse
from adventure.world import build_world, new_game_state

WALKTHROUGH = [
    "1",                                   # new game
    "west", "take all", "equip dagger", "equip jerkin",            # gardens: skulk, loot
    "east", "east",                                                 # armoury
    "talk to dorrin", "1", "1", "2", "1", "2",                      # hint (hurt), then gift
    "take chain vest", "equip vest",
    "south", "take all", "equip sword",                             # barracks: ogre, sword and key
    "north", "west", "north", "west",                               # armoury, courtyard, great hall, kitchen
    "take all",                                                     # kitchen: bog hag, bread
    "east", "east", "north", "take sunstone",                       # chapel (auto-unlock), reliquary
    "south", "west", "north",                                       # back to the library
    "talk to anselm", "2", "3",                                     # learn the weakness
    "north",                                                        # the Ashen Throne: the final fight
    "n", "4",                                                       # decline a rematch, quit from title
]


class Harness:
    """Drives a Game with scripted lines. During a fight the bot plays, unless `bot` is False."""

    def __init__(self, script, seed=1, save_path=os.devnull, bot=True):
        self.lines = list(script)
        self.out: list[str] = []
        self.bot = bot
        self.fight_inputs = 0
        self.game = Game(input_fn=self._read, output_fn=self.out.append, save_path=save_path, seed=seed)

    def _read(self, prompt: str) -> str:
        if self.game.battle is not None and self.bot:
            self.fight_inputs += 1
            if self.fight_inputs > 400:
                raise EOFError  # the bot is stuck; stop instead of looping forever
            return self._fight_move()
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)

    def _fight_move(self) -> str:
        state = self.game.state
        battle = self.game.battle
        if state.player.hp <= 15 and "healing_tonic" in state.inventory:
            return "use tonic"
        if state.player.hp <= 10 and "bread" in state.inventory:
            return "use bread"
        if battle.monster.final and battle.hp <= battle.monster.max_hp // 2 and "sunstone" in state.inventory:
            return "use sunstone"
        return "attack"

    def text(self) -> str:
        return "\n".join(self.out)


class ParserTests(unittest.TestCase):
    def test_directions(self):
        for line in ("n", "north", "go n", "Go North", "walk to the north"):
            cmd = parse(line)
            self.assertEqual((cmd.verb, cmd.target), ("go", "north"), line)

    def test_objects_are_extracted_without_filler(self):
        self.assertEqual(parse("take the Iron Sword").target, "iron sword")
        self.assertEqual(parse("pick up rusty dagger").verb, "take")
        self.assertEqual(parse("pick up rusty dagger").target, "rusty dagger")
        self.assertEqual(parse("talk to Dorrin").target, "dorrin")
        self.assertEqual(parse("look at chain vest").verb, "look")
        self.assertEqual(parse("use key on door").target, "key")

    def test_blank_and_unknown_input(self):
        self.assertEqual(parse("   ").verb, "")
        self.assertEqual(parse("dance wildly").verb, "unknown")
        self.assertEqual(parse("?").verb, "help")

    def test_name_matching_uses_keywords(self):
        items = build_world().items.values()
        self.assertEqual(find("sword", items).id, "iron_sword")
        self.assertEqual(find("honey bread", items).id, "bread")
        self.assertEqual(find("dragon", items), None)


class TitleAndQuitTests(unittest.TestCase):
    def test_quit_from_title(self):
        harness = Harness(["4"])
        harness.game.run()
        self.assertIn("Farewell", harness.text())

    def test_how_to_play_lists_real_commands(self):
        harness = Harness(["3", "4"])
        harness.game.run()
        text = harness.text()
        for command in ("talk to <person>", "equip <item>", "flee", "save [file]"):
            self.assertIn(command, text)


class WalkthroughTests(unittest.TestCase):
    def test_the_demo_is_winnable_by_following_the_npcs(self):
        harness = Harness(WALKTHROUGH)
        harness.game.run()
        text = harness.text()
        self.assertIn("T H E   V E I L   I S   B R O K E N", text)
        self.assertIn("Farewell", text)
        state = harness.game.state
        self.assertEqual(state.defeated, set(build_world().monsters))
        self.assertIn("knows_weakness", state.flags)


class BattleTests(unittest.TestCase):
    def test_flee_success_returns_to_previous_room(self):
        harness = Harness(["flee"], bot=False)
        game = harness.game
        game.state = new_game_state(game.world)
        game.state.room = "gardens"
        game.state.previous_room = "courtyard"
        game.rng = StubRandom(0.0)
        outcome = Battle(game, game.world.monsters["gutter_skulk"], "gardens").run()
        self.assertEqual(outcome, FLED)
        self.assertEqual(game.state.room, "courtyard")

    def test_flee_failure_costs_a_turn(self):
        harness = Harness(["flee"], bot=False)
        game = harness.game
        game.state = new_game_state(game.world)
        game.state.room = "gardens"
        game.state.previous_room = "courtyard"
        game.rng = StubRandom(0.99)
        hp_before = game.state.player.hp
        with self.assertRaises(QuitGame):  # the scripted input runs out mid-fight
            Battle(game, game.world.monsters["gutter_skulk"], "gardens").run()
        self.assertIn("cannot get clear", harness.text())
        self.assertLess(game.state.player.hp, hp_before)

    def test_death_offers_restart_and_decline_returns_to_title(self):
        harness = Harness(["1", "east", "south", "n", "4"])
        harness.game.run()
        text = harness.text()
        self.assertIn("Y O U   D I E D", text)
        self.assertIn("slain by the Ogre Warden", text)
        self.assertIn("Farewell", text)

    def test_restart_after_death_begins_a_fresh_game(self):
        harness = Harness(["1", "east", "south", "y", "quit", "y"])
        harness.game.run()
        self.assertEqual(harness.game.state.room, "courtyard")
        self.assertEqual(harness.game.state.player.hp, harness.game.state.player.max_hp)
        self.assertGreaterEqual(harness.text().count("=== Cracked Courtyard ==="), 2)


class DialogueAndWorldTests(unittest.TestCase):
    def test_dialogue_branches_and_remembers_progress(self):
        harness = Harness(["1", "east", "talk to dorrin", "2", "1", "2", "talk to dorrin", "2"])
        harness.game.run()
        state = harness.game.state
        self.assertIn("gave_tonic", state.flags)
        self.assertIn("healing_tonic", state.inventory)
        self.assertIn("Back again", harness.text())
        # The second visit hides the gift, and the Sunstone reply is hidden until the weakness is known.
        self.assertNotIn("Have you anything for the road?", harness.text().split("Back again")[1])
        self.assertNotIn("Brother Anselm told me", harness.text())

    def test_sunstone_reply_appears_once_weakness_is_known(self):
        harness = Harness(["1", "1"], bot=False)  # pick the Sunstone reply, then end the talk
        game = harness.game
        game.state = new_game_state(game.world)
        game.state.room = "armory"
        game.state.npcs_met.add("dorrin")
        game.state.flags.add("knows_weakness")
        game.run_command("talk to dorrin")
        self.assertIn("Brother Anselm told me", harness.text())
        self.assertIn("Then you know more than I did", harness.text())

    def test_locked_door_needs_the_key(self):
        harness = Harness([], bot=False)
        game = harness.game
        game.state = new_game_state(game.world)
        game.state.room = "chapel"
        game.move("north")
        self.assertEqual(game.state.room, "chapel")
        self.assertIn("locked", harness.text())
        game.state.inventory.append("brass_key")
        game.move("north")
        self.assertEqual(game.state.room, "reliquary")
        self.assertIn("chapel:north", game.state.unlocked)


class SaveLoadTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "save.json")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_save_then_load_restores_everything(self):
        harness = Harness(["1", "west", "take all", f"save {self.path}", "quit", "y"])
        harness.game.run()
        saved = harness.game.state.to_dict()
        with open(self.path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["state"], saved)

        other = Harness(["1", f"load {self.path}", "quit", "y"])
        other.game.run()
        self.assertEqual(other.game.state.to_dict(), saved)
        self.assertIn("Loaded", other.text())
        self.assertIn("rusty_dagger", other.game.state.inventory)

    def test_corrupt_or_foreign_saves_are_rejected(self):
        game = Harness([]).game
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        with self.assertRaises(SaveError):
            game.read_save(self.path)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "state": {"room": "courtyard"}}, handle)
        with self.assertRaises(SaveError):
            game.read_save(self.path)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"version": 99, "state": {}}, handle)
        with self.assertRaises(SaveError):
            game.read_save(self.path)


class StubRandom:
    """Stands in for the game's random number generator so a test can force outcomes."""

    def __init__(self, value: float):
        self.value = value

    def random(self) -> float:
        return self.value

    def randint(self, low: int, high: int) -> int:
        return 0


if __name__ == "__main__":
    unittest.main()
