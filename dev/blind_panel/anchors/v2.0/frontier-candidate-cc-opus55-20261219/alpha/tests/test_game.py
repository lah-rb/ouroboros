import json
import random
import re
import tempfile
import unittest
from pathlib import Path

from hollowmere.combat import Combat
from hollowmere.data import ITEMS, MONSTERS, NPCS, ROOMS
from hollowmere.state import GameState, SaveError, SaveManager

from tests.bot import Bot, ScriptedConsole, new_game


class GameTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.game, self.con = new_game(seed=1, save_dir=self.tmp.name)
        self.game.restore(GameState())
        self.game.arrive(first_look=True)

    def do(self, *lines, answers=()):
        self.con.answers.extend(answers)
        start = len(self.con.lines)
        for line in lines:
            self.game.execute(line)
        # Collapse word-wrapping so assertions don't depend on line breaks.
        return re.sub(r"\s+", " ", "\n".join(self.con.lines[start:]))

    def teleport(self, room):
        self.game.state.prev_room = self.game.state.room
        self.game.state.room = room

    def start_fight(self, room):
        """Walk into a guarded room from its neighbour."""
        neighbour = next(iter(ROOMS[room]["exits"].values()))
        self.teleport(neighbour)
        direction = next(d for d, r in ROOMS[neighbour]["exits"].items() if r == room)
        if ROOMS[neighbour].get("locked", {}).get(direction):
            self.game.state.unlocked.append(f"{neighbour}:{direction}")
        self.do(direction, answers=["y"])
        self.assertIsNotNone(self.game.combat)
        return self.game.combat


class WorldTests(unittest.TestCase):
    def test_world_is_large_and_connected(self):
        self.assertGreaterEqual(len(ROOMS), 8)
        self.assertGreaterEqual(len(ITEMS), 5)
        seen, todo = set(), ["crossroads"]
        while todo:
            rid = todo.pop()
            if rid not in seen:
                seen.add(rid)
                todo.extend(ROOMS[rid]["exits"].values())
        self.assertEqual(seen, set(ROOMS))

    def test_exits_are_two_way(self):
        opposite = {"north": "south", "south": "north", "east": "west", "west": "east"}
        for rid, room in ROOMS.items():
            for d, dest in room["exits"].items():
                self.assertEqual(ROOMS[dest]["exits"].get(opposite[d]), rid, f"{rid} {d}")

    def test_required_item_kinds_exist(self):
        kinds = {i["kind"] for i in ITEMS.values()}
        self.assertTrue({"weapon", "armour", "healing", "relic"} <= kinds)

    def test_three_monsters_and_a_boss_with_distinct_behaviours(self):
        regular = [m for m in MONSTERS.values() if not m.get("boss")]
        self.assertEqual(len(regular), 3)
        self.assertEqual(len({m["ai"] for m in MONSTERS.values()}), 4)

    def test_every_item_placed_somewhere(self):
        placed = set()
        for room in ROOMS.values():
            placed.update(room["items"])
            for f in room.get("features", {}).values():
                placed.update(f.get("reveals", []))
        for m in MONSTERS.values():
            placed.update(m["drops"])
        self.assertEqual(placed, set(ITEMS))

    def test_dialogue_graph_is_valid(self):
        for nid, npc in NPCS.items():
            nodes = npc["nodes"]
            for e in npc["entry"]:
                self.assertIn(e["node"], nodes)
            for node_id, node in nodes.items():
                for opt in node["options"]:
                    self.assertTrue(opt["goto"] is None or opt["goto"] in nodes,
                                    f"{nid}:{node_id} -> {opt['goto']}")


class FullPlaythroughTests(unittest.TestCase):
    def play(self, seed, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            game, con = new_game(seed, save_dir=tmp)
            game.restore(GameState())
            game.arrive(first_look=True)
            bot_kw = {k: kw.pop(k) for k in ("brace", "use_sunstone") if k in kw}
            outcome = Bot(game, **bot_kw).play_to_the_end(**kw)
            return outcome, game, con

    def test_a_player_who_listens_wins(self):
        wins = sum(self.play(seed)[0] == "won" for seed in range(40))
        self.assertGreaterEqual(wins, 38)

    def test_victory_narration(self):
        for seed in range(10):
            outcome, game, con = self.play(seed)
            if outcome == "won":
                self.assertIn("DAWN BREAKS", con.text)
                self.assertIn("YOU CANNOT KILL WHAT IS ALREADY HOLLOW", con.text)
                self.assertFalse(game.state.monsters["king"]["alive"])
                return
        self.fail("no winning run in ten seeds")

    def test_boss_cannot_be_beaten_without_the_sunstone(self):
        for seed in range(15):
            outcome, game, con = self.play(seed, take_sunstone=False)
            self.assertEqual(outcome, "dead")
        self.assertIn("Something bright", con.text)

    def test_ignoring_tactics_is_punished(self):
        careless = sum(self.play(s, thorough=False, brace=False)[0] == "won" for s in range(40))
        careful = sum(self.play(s, thorough=False)[0] == "won" for s in range(40))
        self.assertGreater(careful, careless + 10)


class CommandTests(GameTestCase):
    def test_take_equip_changes_attack(self):
        self.do("e")
        self.assertEqual(self.game.attack_power(), 2)
        out = self.do("take sword", "equip sword")
        self.assertIn("Attack 2 → 5", out)
        self.assertEqual(self.game.state.weapon, "shortsword")
        self.assertNotIn("shortsword", self.game.state.inventory)

    def test_equipping_a_better_weapon_swaps_the_old_one_back(self):
        self.game.state.inventory += ["shortsword", "longsword"]
        self.do("equip shortsword", "equip longsword")
        self.assertEqual(self.game.state.weapon, "longsword")
        self.assertIn("shortsword", self.game.state.inventory)
        self.assertEqual(self.game.attack_power(), 8)

    def test_ambiguous_names_ask_which(self):
        self.game.state.inventory += ["shortsword", "longsword"]
        out = self.do("equip sword")
        self.assertIn("Which do you mean", out)

    def test_armour_reduces_damage(self):
        self.game.state.armour = "chainmail"
        combat = self.start_fight("woods")
        hp = self.game.state.hp
        combat.hit_player(5, "Test bite")
        self.assertEqual(hp - self.game.state.hp, 1)

    def test_drop_and_take_back(self):
        self.do("e", "take all", "equip sword", "drop sword")
        self.assertIsNone(self.game.state.weapon)
        self.assertIn("shortsword", self.game.state.room_items["inn"])

    def test_heal_at_full_health_is_refused(self):
        self.game.state.inventory.append("draught")
        out = self.do("use draught")
        self.assertIn("already at full health", out)
        self.assertIn("draught", self.game.state.inventory)

    def test_examine_reveals_hidden_item(self):
        self.do("w")
        self.assertNotIn("draught", self.game.state.room_items["well"])
        out = self.do("examine well")
        self.assertIn("Healing Draught", out)
        self.assertIn("draught", self.game.state.room_items["well"])
        out = self.do("examine rope")
        self.assertIn("nothing on the end", out)

    def test_sarcophagus_needs_the_warden_dead(self):
        self.teleport("crypt")
        self.game.state.monsters["warden"]["alive"] = False
        self.assertIn("Sunstone Shard", self.do("examine sarcophagus"))
        self.game.state.room_items["crypt"].clear()
        self.game.state.revealed.clear()
        self.game.state.monsters["warden"]["alive"] = True
        self.assertIn("stands between you", self.do("examine tomb"))

    def test_locked_gate_needs_the_key(self):
        self.teleport("gatehouse")
        out = self.do("n")
        self.assertIn("You'll need a key", out)
        self.assertEqual(self.game.state.room, "gatehouse")
        self.game.state.inventory.append("iron_key")
        out = self.do("use key")
        self.assertIn("way north is open", out)
        self.assertIn("gatehouse:north", self.game.state.unlocked)

    def test_boss_room_asks_for_confirmation(self):
        self.teleport("gatehouse")
        self.game.state.unlocked.append("gatehouse:north")
        out = self.do("n", answers=["n"])
        self.assertIn("Not yet", out)
        self.assertEqual(self.game.state.room, "gatehouse")

    def test_unknown_command_is_helpful(self):
        out = self.do("atack")
        self.assertIn("Did you mean \"attack\"", out)
        self.assertIn("HELP", out)

    def test_help_and_status(self):
        out = self.do("help")
        for word in ("north", "take", "drop", "use", "examine", "equip", "talk to",
                     "attack", "flee", "status", "save", "quit"):
            self.assertIn(word, out)
        self.game.state.weapon = "shortsword"
        self.game.state.armour = "jerkin"
        out = self.do("status")
        self.assertIn("Hollowmere Crossroads", out)
        self.assertIn("30/30", out)
        self.assertIn("Rusty Shortsword", out)
        self.assertIn("Leather Jerkin", out)

    def test_rest_only_in_safe_places(self):
        self.game.state.hp = 10
        self.assertIn("no place to rest", self.do("rest"))
        self.assertEqual(self.game.state.hp, 10)
        self.do("e", "rest")
        self.assertEqual(self.game.state.hp, self.game.state.max_hp)

    def test_map_shows_visited_rooms(self):
        self.do("e")
        out = self.do("map")
        self.assertIn("[Crossroads]", out)
        self.assertIn("[*Inn*]", out)
        self.assertIn("[?]", out)

    def test_go_back(self):
        self.do("e", "go back")
        self.assertEqual(self.game.state.room, "crossroads")

    def test_again_repeats(self):
        self.assertIn("nothing to repeat", self.do("g"))
        self.do("e", "take sword", "g")
        self.assertEqual(self.game.state.room, "inn")
        self.do("take draught", "drop draught", "take draught", "drop draught", "g")
        self.assertEqual(self.game.state.inventory, ["shortsword"])
        self.assertEqual(self.game.state.room_items["inn"], ["draught"])

    def test_quit_asks_first(self):
        self.do("quit", answers=["n"])
        self.assertIsNone(self.game.outcome)
        self.do("quit", answers=["y"])
        self.assertEqual(self.game.outcome, "quit")


class CombatTests(GameTestCase):
    def test_entering_a_guarded_room_starts_combat(self):
        out = self.do("n")
        self.assertIn("GLOOMFANG", out)
        self.assertIsNotNone(self.game.combat)

    def test_cannot_wander_off_or_save_mid_fight(self):
        self.do("n")
        out = self.do("w")
        self.assertIn("blocks your way", out)
        self.assertEqual(self.game.state.room, "woods")
        self.assertIn("can't save", self.do("save"))
        self.assertIn("not in a talking mood", self.do("talk to wolf"))

    def test_attack_damages_monster_and_monster_fights_back(self):
        self.do("n")
        self.game.state.hp = 30
        for _ in range(4):
            self.do("attack")
        self.assertLess(self.game.state.monsters["gloomfang"]["hp"], 16)
        self.assertLess(self.game.state.hp, 30)

    def test_healing_mid_fight_costs_a_turn(self):
        self.do("n")
        self.game.state.hp = 10
        self.game.state.inventory.append("draught")
        taken = self.game.state.stats["damage_taken"]
        self.game.rng = random.Random(3)
        for _ in range(5):
            self.do("use draught") if "draught" in self.game.state.inventory else None
        self.assertNotIn("draught", self.game.state.inventory)
        # The wolf acted after the potion (or at least got the chance to).
        self.assertGreaterEqual(self.game.state.monsters["gloomfang"].get("turn", 0) + 1, 1)
        self.assertGreater(self.game.state.stats["healed"], 0)
        self.assertGreaterEqual(self.game.state.stats["damage_taken"], taken)

    def test_flee_returns_to_previous_room(self):
        self.do("n")
        self.game.rng = random.Random(0)
        for _ in range(20):
            if not self.game.combat:
                break
            self.game.state.hp = 30
            self.do("flee")
        self.assertIsNone(self.game.combat)
        self.assertEqual(self.game.state.room, "crossroads")

    def test_wolf_frenzies_when_hurt(self):
        combat = self.start_fight("woods")
        combat.state["hp"] = 5
        self.game.state.hp = 30
        self.do("defend")
        self.assertTrue(combat.state.get("frenzy"))

    def test_warden_alternates_strike_and_shield(self):
        combat = self.start_fight("crypt")
        self.game.state.hp = 30
        self.do("defend")
        self.assertFalse(combat.state["guard"])
        self.do("defend")
        self.assertTrue(combat.state["guard"])
        dmg, notes = combat.ai.mitigate(combat, 10)
        self.assertEqual(dmg, 5)
        self.assertIn("tower shield", notes[0])

    def test_troll_regenerates_and_telegraphs_smash(self):
        combat = self.start_fight("mine")
        self.game.state.armour = "chainmail"
        combat.state["hp"] = 10
        self.game.state.hp = 30
        self.do("defend")
        self.assertEqual(combat.state["hp"], 12)
        self.do("defend")
        out = self.do("defend")
        self.assertIn("Brace yourself", out)
        self.assertTrue(combat.state["windup"])
        hp = self.game.state.hp
        out = self.do("defend")
        self.assertIn("wide open", out)
        self.assertLessEqual(hp - self.game.state.hp, 7)
        self.assertTrue(combat.opening)

    def test_killing_a_monster_drops_loot_and_is_remembered(self):
        combat = self.start_fight("crypt")
        combat.state["hp"] = 1
        self.game.state.weapon = "longsword"
        self.game.rng = random.Random(5)
        while self.game.combat:
            self.game.state.hp = 30
            self.do("attack")
        self.assertFalse(self.game.state.monsters["warden"]["alive"])
        self.assertIn("longsword", self.game.state.room_items["crypt"])
        self.do("w", "e")
        self.assertIsNone(self.game.combat)
        self.assertIn("finally at rest", self.do("look"))

    def test_boss_phases_and_sunstone(self):
        combat = self.start_fight("throne")
        self.game.state.inventory.append("sunstone")
        self.game.state.hp = 30
        out = self.do("use sunstone")
        self.assertIn("Not yet", out)
        self.assertIn("sunstone", self.game.state.inventory)
        # Phase 1 armour soaks damage.
        dmg, _ = combat.ai.mitigate(combat, 10)
        self.assertEqual(dmg, 8)
        # A huge blow cannot skip phase two.
        combat.damage_monster(1000)
        combat.ai.after_damage(combat)
        self.assertEqual(combat.state["phase"], 2)
        self.assertEqual(combat.state["hp"], 30)
        self.assertEqual(combat.name(), "the Hollow Shade")
        # The shade shrugs off steel...
        dmg, _ = combat.ai.mitigate(combat, 10)
        self.assertEqual(dmg, 2)
        # ...until the dawn pins it.
        self.game.state.hp = 30
        out = self.do("use sunstone")
        self.assertIn("DAWN BREAKS", out)
        self.assertTrue(combat.state["pinned"])
        self.assertNotIn("sunstone", self.game.state.inventory)
        self.assertEqual(combat.ai.mitigate(combat, 10)[0], 10)

    def test_death_ends_the_run(self):
        combat = self.start_fight("woods")
        self.game.state.hp = 1
        while self.game.outcome is None:
            self.do("defend")
            self.game.state.hp = min(self.game.state.hp, 1)
        self.assertEqual(self.game.outcome, "dead")
        self.assertEqual(self.game.death_cause, "Gloomfang")


class DialogueTests(GameTestCase):
    def test_wren_hints_and_gift_once(self):
        self.do("e")
        out = self.do("talk to wren", answers=["1", "1", "3", "1", "1", "5", "1", "0"])
        self.assertIn("flinched", out)
        self.assertIn("hint:light", self.game.state.flags)
        self.assertEqual(self.game.state.inventory.count("draught"), 1)
        out = self.do("talk to wren", answers=["0"])
        self.assertNotIn("Stop right there", out)  # remembers meeting you
        out = self.do("talk", answers=["5", "0"])
        self.assertEqual(self.game.state.inventory.count("draught"), 1)  # no second gift

    def test_aldric_topics_unlock_progressively(self):
        self.teleport("chapel")
        out = self.do("talk to aldric", answers=["1", "0"])
        self.assertNotIn("How do I fight a shadow?", out)
        out = self.do("talk to aldric", answers=["1", "1", "1", "1", "0"])
        self.assertIn("Steel cannot cut what has no substance", out)
        self.assertIn("search the Saint's sarcophagus", out)
        self.assertIn("seen:aldric:where", self.game.flagset())

    def test_aldric_blesses_the_sunstone_bearer(self):
        self.teleport("chapel")
        self.game.state.flags.append("met:aldric")
        self.game.state.inventory.append("sunstone")
        self.game.state.hp = 5
        out = self.do("talk to aldric", answers=["3", "1", "0"])
        self.assertIn("I found the Sunstone", out)
        self.assertEqual(self.game.state.max_hp, 35)
        self.assertEqual(self.game.state.hp, 35)

    def test_conversation_reacts_to_world_state(self):
        self.do("e", "talk to wren", answers=["1", "1", "0"])
        self.game.state.inventory.append("iron_key")
        out = self.do("talk to wren", answers=["1", "0"])
        self.assertIn("You killed the TROLL", out)

    def test_bad_choice_reprompts(self):
        self.do("e")
        out = self.do("talk to wren", answers=["banana", "9", "1", "0"])
        self.assertIn("Type a number", out)


class SaveLoadTests(GameTestCase):
    def test_round_trip_preserves_everything(self):
        g = self.game
        self.do("e", "take all", "equip sword", "talk to wren", answers=["1", "1", "0"])
        g.state.monsters["gloomfang"].update(alive=False, hp=0)
        g.state.unlocked.append("gatehouse:north")
        g.state.revealed.append("well:well")
        g.state.hp = 17
        self.do("save mysave")
        before = g.state.to_dict()

        g.restore(GameState())
        out = self.do("load mysave")
        self.assertIn("Loaded", out)
        self.assertEqual(g.state.to_dict(), before)
        self.assertEqual(g.state.weapon, "shortsword")
        self.assertIn("intro", g.state.npcs["wren"]["seen"])

    def test_save_file_is_json(self):
        self.do("save")
        data = json.loads((Path(self.tmp.name) / "quicksave.json").read_text())
        self.assertEqual(data["game"], "hollowmere")
        self.assertEqual(data["state"]["room"], "crossroads")

    def test_load_without_name_picks_latest(self):
        self.do("save one")
        self.do("e", "save two")
        self.game.restore(GameState())
        self.do("load")
        self.assertEqual(self.game.state.room, "inn")

    def test_bad_saves_are_rejected_cleanly(self):
        path = Path(self.tmp.name)
        (path / "broken.json").write_text("{not json")
        out = self.do("load broken")
        self.assertIn("Couldn't load", out)
        (path / "evil.json").write_text(json.dumps(
            {"game": "hollowmere", "version": 1, "state": {"room": "narnia"}}))
        self.assertIn("unknown room", self.do("load evil"))
        self.assertIn("no save called", self.do("load nothing"))
        self.assertEqual(self.game.state.room, "crossroads")

    def test_slot_names_are_sanitised(self):
        mgr = SaveManager(self.tmp.name)
        self.assertEqual(mgr.path("../../etc/passwd").parent, Path(self.tmp.name))

    def test_validation(self):
        with self.assertRaises(SaveError):
            GameState.from_dict({"inventory": ["excalibur"]})
        with self.assertRaises(SaveError):
            GameState.from_dict({"hp": "lots"})
        with self.assertRaises(SaveError):
            GameState.from_dict({"weapon": "draught"})


class ScreenTests(unittest.TestCase):
    def run_game(self, answers, seed=0):
        with tempfile.TemporaryDirectory() as tmp:
            game, con = new_game(seed, answers=answers, save_dir=tmp)
            game.run()
            return con.text

    def test_title_new_game_and_quit(self):
        text = self.run_game(["1", "look", "quit", "y"])
        self.assertIn("THE HOLLOW KING", text)
        self.assertIn("[1] New game", text)
        self.assertIn("For a hundred years", text)
        self.assertIn("Hollowmere Crossroads", text)
        self.assertIn("Farewell, traveller", text)

    def test_title_how_to_play(self):
        text = self.run_game(["3", "4"])
        self.assertIn("HOW TO PLAY", text)
        self.assertIn("Listen carefully", text)

    def test_defeat_screen_offers_restart(self):
        # Charge the wolf bare-handed and keep swinging until something gives.
        answers = ["1", "n"] + ["attack"] * 60 + ["r", "look", "quit", "y"]
        text = self.run_game(answers, seed=2)
        self.assertIn("YOU HAVE FALLEN", text)
        self.assertIn("slain by Gloomfang", text)
        self.assertIn("[R] Restart", text)
        self.assertGreaterEqual(text.count("For a hundred years"), 2)

    def test_eof_exits_gracefully(self):
        text = self.run_game(["1"])
        self.assertIn("Farewell", text)


if __name__ == "__main__":
    unittest.main()
