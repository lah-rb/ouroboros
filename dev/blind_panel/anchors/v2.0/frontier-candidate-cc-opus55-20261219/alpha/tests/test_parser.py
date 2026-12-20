import unittest

from hollowmere.parser import parse


class ParserTests(unittest.TestCase):
    def check(self, text, verb, noun=None, target=None):
        cmd = parse(text)
        self.assertEqual((cmd.verb, cmd.noun, cmd.target), (verb, noun, target), text)

    def test_movement(self):
        self.check("n", "go", "north")
        self.check("north", "go", "north")
        self.check("go south", "go", "south")
        self.check("Walk to the EAST", "go", "east")
        self.check("run west", "go", "west")
        self.check("go back", "go", "back")
        self.check("go to the chapel", "go", "chapel")

    def test_items(self):
        self.check("take sword", "take", "sword")
        self.check("pick up the rusty sword", "take", "rusty sword")
        self.check("grab all", "take", "all")
        self.check("drop the potion", "drop", "potion")
        self.check("put down potion", "drop", "potion")
        self.check("drink healing draught", "use", "healing draught")
        self.check("eat berries", "use", "berries")
        self.check("use key on gate", "use", "key", "gate")
        self.check("use the sunstone against the king", "use", "sunstone", "king")
        self.check("wield longsword", "equip", "longsword")
        self.check("wear jerkin", "equip", "jerkin")
        self.check("take off jerkin", "unequip", "jerkin")
        self.check("i", "inventory")

    def test_looking(self):
        self.check("look", "look")
        self.check("l", "look")
        self.check("look around", "look")
        self.check("look at signpost", "examine", "signpost")
        self.check("x sarcophagus", "examine", "sarcophagus")
        self.check("examine knight's longsword", "examine", "knight's longsword")

    def test_talk_and_combat(self):
        self.check("talk to wren", "talk", "wren")
        self.check("speak with brother aldric", "talk", "brother aldric")
        self.check("ask aldric about the king", "talk", "aldric", "king")
        self.check("attack", "attack")
        self.check("hit the wolf", "attack", "wolf")
        self.check("a", "attack")
        self.check("defend", "defend")
        self.check("block", "defend")
        self.check("flee", "flee")
        self.check("run", "flee")
        self.check("run away", "flee")

    def test_utilities(self):
        for text, verb in [("status", "status"), ("st", "status"), ("help", "help"),
                           ("?", "help"), ("quit", "quit"), ("q", "quit"), ("map", "map"),
                           ("rest", "rest"), ("g", "again")]:
            self.check(text, verb)
        self.check("save slot2", "save", "slot2")
        self.check("load", "load")

    def test_unknown_word_suggests_a_verb(self):
        cmd = parse("atack")
        self.assertIsNone(cmd.verb)
        self.assertEqual(cmd.unknown, "atack")
        self.assertEqual(cmd.suggestion(), "attack")

    def test_blank_input(self):
        cmd = parse("   ")
        self.assertIsNone(cmd.verb)
        self.assertIsNone(cmd.unknown)


if __name__ == "__main__":
    unittest.main()
