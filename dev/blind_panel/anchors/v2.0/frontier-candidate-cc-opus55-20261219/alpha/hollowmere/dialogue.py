"""Branching NPC conversations driven by the node graphs in data.NPCS."""

from .data import ITEMS, NPCS

LEAVE_WORDS = {"0", "bye", "leave", "goodbye", "q", "quit", "exit"}


class Conversation:
    def __init__(self, game, npc_id):
        self.game = game
        self.npc_id = npc_id
        self.npc = NPCS[npc_id]
        self.memory = game.state.npcs[npc_id]

    def passes(self, rule, flags):
        if any(f not in flags for f in rule.get("requires", [])):
            return False
        if rule.get("requires_any") and not any(f in flags for f in rule["requires_any"]):
            return False
        if any(f in flags for f in rule.get("excludes", [])):
            return False
        return True

    def entry_node(self):
        flags = self.game.flagset()
        for entry in self.npc["entry"]:
            if self.passes(entry, flags):
                return entry["node"]
        return None

    def run(self):
        con = self.game.con
        colour = self.npc.get("colour", "cyan")
        self.memory["talks"] = self.memory.get("talks", 0) + 1
        con.raw()
        con.rule(self.npc["name"], colour)

        node_id = self.entry_node()
        while node_id:
            node = self.npc["nodes"][node_id]
            first_visit = node_id not in self.memory["seen"]
            if first_visit:
                self.memory["seen"].append(node_id)
                for flag in node.get("sets", []):
                    self.game.set_flag(flag)
            con.say(node["text"], colour)
            if first_visit and node.get("action"):
                self.perform(node["action"])

            flags = self.game.flagset()
            options = [o for o in node.get("options", []) if self.passes(o, flags)]
            if not options:
                break
            con.raw()
            for i, opt in enumerate(options, 1):
                heard = opt.get("goto") in self.memory["seen"] and opt.get("goto") != "hub"
                label = f"  {i}. {opt['text']}"
                con.raw(label, "dim" if heard else "bold")
            choice = self.choose(len(options))
            if choice is None:
                break
            opt = options[choice]
            con.raw()
            con.say(f"You: \"{opt['text']}\"", "dim")
            con.raw()
            for flag in opt.get("sets", []):
                self.game.set_flag(flag)
            node_id = opt.get("goto")

        con.raw()
        con.say(self.npc["farewell"], colour)
        con.rule()

    def choose(self, count):
        con = self.game.con
        while True:
            answer = con.ask(f"Choose 1-{count} (0 to leave) > ").strip().lower()
            if answer in LEAVE_WORDS:
                return None
            if answer.isdigit() and 1 <= int(answer) <= count:
                return int(answer) - 1
            con.say(f"Type a number from 1 to {count}, or 0 to end the conversation.", "dim")

    def perform(self, action):
        game = self.game
        con = game.con
        if action.startswith("give:"):
            item = action.split(":", 1)[1]
            game.state.inventory.append(item)
            con.say(f"(You receive: {ITEMS[item]['name']}.)", "green")
        elif action == "bless":
            game.state.max_hp += 5
            game.state.hp = game.state.max_hp
            con.say(f"(Your maximum health rises to {game.state.max_hp}, and you are fully "
                    "healed.)", "green")
