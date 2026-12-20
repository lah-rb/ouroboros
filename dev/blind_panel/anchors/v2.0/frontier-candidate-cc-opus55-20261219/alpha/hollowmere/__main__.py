"""Command-line entry point: python -m hollowmere"""

import argparse
import os
import random
import sys

from . import __version__
from .game import Game
from .ui import Console


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hollowmere",
                                     description="Hollowmere: The Hollow King, a text adventure.")
    parser.add_argument("--no-color", action="store_true", help="disable coloured output")
    parser.add_argument("--save-dir", default=os.environ.get("HOLLOWMERE_SAVE_DIR", "saves"),
                        help="where save files are kept (default: ./saves)")
    parser.add_argument("--seed", type=int, help="fix the random seed (for reproducible runs)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    # Never crash on a terminal that can't print box-drawing characters.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        import readline  # noqa: F401  (gives arrow-key history where available)
    except ImportError:
        pass

    console = Console(color=False if args.no_color else None)
    Game(console=console, rng=random.Random(args.seed), save_dir=args.save_dir).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
