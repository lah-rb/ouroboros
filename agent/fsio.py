"""Atomic file writes (stdlib only, so tools/ can import it too).

Each writes a temp file beside the target under a unique name and
os.replace()s it into place: a reader sees the old file or the new one,
never a partial one, and two writers of one file cannot interleave on a
shared temp name. The temp is created the way open() creates a file (the
umask applies), chmod'ed when ``mode`` is given, and removed on failure.
"""

from __future__ import annotations

import json
import os
import uuid
from contextlib import contextmanager
from typing import Any, Iterator


@contextmanager
def atomic_path(path: str, *, mode: int | None = None) -> Iterator[str]:
    """A temp path beside ``path`` for a writer that creates its own file
    (a parquet writer): on a clean exit it is chmod'ed (``mode``) and
    os.replace()d onto ``path``; on an exception it is removed. Creates the
    directory."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.{uuid.uuid4().hex[:12]}.tmp"
    try:
        yield tmp
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_bytes(path: str, data: bytes, *, mode: int | None = None) -> None:
    """Write ``data`` to ``path`` atomically, creating its directory."""
    with atomic_path(path, mode=mode) as tmp:
        with open(tmp, "xb") as f:
            f.write(data)


def atomic_write_text(
    path: str, text: str, *, mode: int | None = None, encoding: str = "utf-8"
) -> None:
    """Write ``text`` to ``path`` atomically."""
    atomic_write_bytes(path, text.encode(encoding), mode=mode)


def atomic_write_json(
    path: str, obj: Any, *, indent: int | None = 1, mode: int | None = None, **dump_kw
) -> None:
    """Write ``obj`` as JSON (``json.dumps(obj, indent=indent, **dump_kw)``)
    to ``path`` atomically."""
    atomic_write_text(path, json.dumps(obj, indent=indent, **dump_kw), mode=mode)
