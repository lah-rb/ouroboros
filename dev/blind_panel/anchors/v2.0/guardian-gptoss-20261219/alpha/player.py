from typing import List, Optional
from world import Item

class Player:
    def __init__(self, health: int = 100, base_attack: int = 5):
        self.health: int = health
        self.base_attack: int = base_attack
        self.equipped_weapon: Optional[Item] = None
        self.equipped_armor: Optional[Item] = None
        self.inventory: List[Item] = []

    def attack_power(self) -> int:
        """Calculate total attack power including equipped weapon."""
        bonus = self.equipped_weapon.attack_bonus if self.equipped_weapon else 0
        return self.base_attack + bonus

    def defense(self) -> int:
        """Calculate total defense from equipped armor."""
        return self.equipped_armor.defense_bonus if self.equipped_armor else 0

    def take_damage(self, damage: int) -> None:
        """Apply incoming damage after accounting for defense."""
        net = max(0, damage - self.defense())
        self.health -= net

    def heal(self, amount: int) -> None:
        """Heal the player, capping at 100 health."""
        self.health = min(100, self.health + amount)

    def is_alive(self) -> bool:
        return self.health > 0

    def add_item(self, item: Item) -> None:
        self.inventory.append(item)

    def remove_item_by_id(self, item_id: str) -> Optional[Item]:
        for i, it in enumerate(self.inventory):
            if it.id == item_id:
                return self.inventory.pop(i)
        return None

    def get_item_by_id(self, item_id: str) -> Optional[Item]:
        for it in self.inventory:
            if it.id == item_id:
                return it
        return None

    def equip(self, item_id: str) -> str:
        """Equip a weapon or armor from inventory."""
        item = self.get_item_by_id(item_id)
        if not item:
            return f"You don't have that item."
        if item.type == "weapon":
            self.equipped_weapon = item
            return f"You equipped the {item.name}."
        elif item.type == "armor":
            self.equipped_armor = item
            return f"You equipped the {item.name}."
        else:
            return f"The {item.name} cannot be equipped."
