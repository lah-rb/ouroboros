"""Where the host tools find the open corpus and the local OpenAlex mirror (stdlib only).

Every tool that works on the open corpus defaults its root (a module constant or its
--root / --working-dir / --workspace / --workdir flag) to DEFAULT_CORPUS.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CORPUS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
#: The local OpenAlex mirrors (dev/OPENALEX_MIRROR_2026-09-03.md).
OPENALEX_META_DB = Path(os.path.expanduser("~/corpora/openalex_meta.duckdb"))
OPENALEX_IDENTITY_DB = Path(os.path.expanduser("~/corpora/openalex_identity.duckdb"))
