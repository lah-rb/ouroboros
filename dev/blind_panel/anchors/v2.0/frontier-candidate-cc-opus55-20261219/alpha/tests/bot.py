"""A scripted player used by the tests to play Hollowmere end to end.

It plays the way a player who listened to Wren and Aldric would: braces for
telegraphed blows, heals while the Warden's shield is up, and saves the
Sunstone until the King's shadow shows.
"""

import random

from hollowmere.game import Game
from hollowmere.ui import Console


class ScriptedConsole(Console):
    def __init__(self, answers=()):
        self.lines = []
        self.answers = list(answers)
        super().__init__(input_fn=self._answer, output_fn=self.lines.append, color=False,
                         width=78, interactive=False)

    def _answer(self, prompt):
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    @property
    def text(self):
        return "\n".join(self.lines)


def new_game(seed=0, answers=(), save_dir=None):
    con = ScriptedConsole(answers)
    game = Game(console=con, rng=random.Random(seed), save_dir=save_dir or "saves-test")
    return game, con


class Bot:
    def __init__(self, game, use_sunstone=True, brace=True):
        self.game = game
        self.use_sunstone = use_sunstone
        self.brace = brace

    def do(self, line, answers=()):
        self.game.con.answers.extend(answers)
        self.game.execute(line)
        return self.game.outcome

    def heal_item(self):
        inv = self.game.state.inventory
        for item in ("moonberries", "draught"):
            if item in inv:
                return item
        return None

    def fight(self, max_rounds=80):
        g = self.game
        for _ in range(max_rounds):
            if not g.combat or g.outcome:
                return g.outcome
            c = g.combat
            st = c.state
            hp, mx = g.state.hp, g.state.max_hp
            heal = self.heal_item()
            missing = mx - hp
            if c.mid == "king" and st.get("phase", 1) == 2 and not st.get("pinned") \
                    and self.use_sunstone and g.has("sunstone"):
                self.do("use sunstone")
            elif self.brace and st.get("windup"):
                self.do("defend")
            elif c.mid == "warden" and st.get("guard"):
                if heal and missing >= 10:
                    self.do(f"use {heal}")
                else:
                    self.do("attack")
            elif heal and hp <= (14 if c.mid == "king" else 10) and missing >= 8:
                self.do(f"use {heal}")
            else:
                self.do("attack")
        return g.outcome

    def walk(self, *moves):
        for m in moves:
            self.do(m)
            if self.game.combat:
                self.fight()
            if self.game.outcome:
                return self.game.outcome
        return None

    def play_to_the_end(self, take_sunstone=True, thorough=True, rest=True):
        """The intended route through the game. Returns the outcome.

        thorough=False skips the optional extras: Wren's gift, the potion hidden
        in the well, and Aldric's blessing. rest=False never rests at the chapel.
        """
        wren = ["1", "1", "3", "1", "1", "5", "1", "0"] if thorough else ["1", "1", "3", "1", "1", "0"]
        rest_step = [("rest", None)] if rest else []
        steps = [
            ("e", None), ("take all", None), ("equip sword", None),
            ("talk to wren", wren),
            ("w", None), ("s", None), ("take jerkin", None), ("equip jerkin", None),
            ("n", None), ("w", None), ("examine well" if thorough else "look", None),
            ("take all", None),
            ("e", None), ("n", None),          # Gloomfang
            ("n", None), ("take all", None),
            ("talk to aldric", ["1", "2", "1", "1", "1", "6", "1", "0"]),
            *rest_step,
            ("e", None),                       # Bone Warden
            ("take longsword", None), ("equip longsword", None),
        ]
        if take_sunstone:
            steps += [("examine sarcophagus", None), ("take sunstone", None)]
        steps += [("w", None)]
        if take_sunstone and thorough:
            steps += [("talk to aldric", ["1", "7", "1", "0"])]
        steps += [
            *rest_step,
            ("s", None), ("w", None),          # Mire Troll
            ("take all", None), ("equip chainmail", None),
            ("e", None), ("n", None),
            *rest_step,
            ("n", None), ("take all", None),
        ]
        for line, answers in steps:
            self.do(line, answers or ())
            if self.game.combat:
                self.fight()
            if self.game.outcome:
                return self.game.outcome
        self.do("n", ["y"])
        return self.fight(200) or self.game.outcome
