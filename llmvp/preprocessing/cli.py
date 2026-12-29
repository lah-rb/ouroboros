#!/usr/bin/env python3
"""
Static Context Builder CLI

Builds the static token prefix using the format schema renderer.
The renderer produces the system block + developer block from the
model family schema, persona file, and optional tools file.

Usage:
    uv run python preprocessing/cli.py
    uv run llmvp.py --prep
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

# Run as a script (`python preprocessing/cli.py`), the project root is not on
# sys.path: put it there. ONLY then: imported (the preprocessing package imports
# this module), this inserted a second copy of llmvp/ at sys.path[0] for the
# life of the process, and a caller that had put llmvp/ there for its imports
# and took it off again left the copy behind, so the repository's `tools`
# package resolved to llmvp/tools (the agent suite, 2026-12-21).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))

# Local imports (sys.path modified above to allow repo-relative imports)
from core.config import (  # noqa: E402
    NoActiveConfig,
    init_config,
    load_config,
    refused,
)
from preprocessing.builder import build_and_write  # noqa: E402


def main(config_path: Optional[Path] = None) -> int:
    """Main CLI entry point. Builds + writes the per-model token cache, of the
    config at ``config_path`` or else of the active one. (Until 2026-12-29 the
    active config replaced the one ``--config`` had loaded.)

    The build itself (render, tokenize, budget-check, write) lives in
    ``preprocessing.builder`` so the backend can run the same path on
    demand when the cache is missing or stale; this CLI is the explicit
    front door plus the prefix breakdown.
    """
    try:
        config = load_config(config_path) if config_path else init_config()

        build_and_write(config, emit=print)

        # Report what's in the prefix.
        from formats.registry import get_renderer

        renderer = get_renderer(config.model.family)
        print("\n📊 Prefix breakdown:")
        print(f"   Stop tokens: {renderer.stop_tokens()}")
        print(f"   Delimiter:   {renderer.delimiter_pattern()!r}")
        print("\n🚀 Assets ready. Launch with: uv run llmvp.py --backend")

    except NoActiveConfig as why:
        return refused(why)
    except Exception as exc:
        print(f"❌ Error during processing: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build static token prefix from format schema + persona"
    )
    parser.add_argument(
        "--config",
        help="Path to configuration file (default: the one llmvp/active_config.txt names)",
    )
    args = parser.parse_args()

    sys.exit(main(Path(args.config) if args.config else None))
