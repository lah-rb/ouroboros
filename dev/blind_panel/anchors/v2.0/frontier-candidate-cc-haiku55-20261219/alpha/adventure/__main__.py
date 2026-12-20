"""Command-line entry point: python -m adventure"""

from __future__ import annotations

import argparse

from .game import DEFAULT_SAVE, Game


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m adventure", description="The Ashen Throne, a text adventure.")
    parser.add_argument("--save", default=DEFAULT_SAVE,
                        help="save file used by 'save', 'load' and the title screen (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed the random number generator, for repeatable fights")
    args = parser.parse_args(argv)
    try:
        Game(save_path=args.save, seed=args.seed).run()
    except KeyboardInterrupt:
        print("\nFarewell, traveller.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
