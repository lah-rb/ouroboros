import os

from parser import parse_input, Command
from engine import GameEngine
from state import load_game, save_game, GameState

SAVE_PATH = "savegame.json"

def main() -> None:
    print("=== The Ancient Temple ===")
    print("Welcome to the adventure!")

    # Title‑screen menu
    while True:
        print("\nPlease choose an option:")
        print("1) New Game")
        print("2) Load Game")
        choice = input("> ").strip()
        if choice == "1":
            engine = GameEngine()
            break
        elif choice == "2":
            if os.path.exists(SAVE_PATH):
                try:
                    state: GameState = load_game(SAVE_PATH)
                    engine = GameEngine(state=state)
                    print("Game loaded.")
                except Exception as e:
                    print(f"Failed to load save: {e}")
                    engine = GameEngine()
                break
            else:
                print("No saved game found. Starting a new game.")
                engine = GameEngine()
                break
        else:
            print("Invalid selection. Please enter 1 or 2.")

    # Show initial room description
    print(engine.run_command(Command(type="look", args=[])))

    while True:
        try:
            raw = input("> ")
        except EOFError:
            break

        command = parse_input(raw)
        output = engine.run_command(command)
        print(output)

        if engine.game_over:
            # Offer restart without deleting the save file
            again = input("Play again? (y/n): ").strip().lower()
            if again == "y":
                engine = GameEngine()
                print(engine.run_command(Command(type="look", args=[])))
                continue
            else:
                break

        # Auto‑save after each turn
        try:
            state = engine.get_state()
            save_game(state, SAVE_PATH)
        except Exception as e:
            print(f"Failed to save game: {e}")

if __name__ == "__main__":
    main()
