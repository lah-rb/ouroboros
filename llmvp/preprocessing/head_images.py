"""Images in the static head: the ``<!-- vision -->`` comment tag.

A persona (knowledge) file may mark an image for a model that can see:

    ![motive diagram](images/motives.png)<!-- vision -->
        the Markdown image the tag follows, on the same line

    <!-- vision: images/me.png -->
        the image named in the tag, anywhere

    <!-- vision: images/me.png
    This is you, as you appear on the chat button.
    -->
        lines after the path are a caption, shown just before the image

A path is relative to the file the tag is in (``~`` is expanded). The image
is read by the projector (mtmd, which decodes with stb_image: PNG, JPEG,
BMP, GIF and the like; not JPEG XL, WebP or SVG). An alpha channel is
dropped, not laid over a background, so give it an opaque image.

With ``knowledge.images: true`` (a model with ``model.mmproj_path``, under
``decode_mode: batched``) each tag becomes its caption and its image, and
the image is evaluated into the pinned head once at warmup: every seat
forks a head that already holds it. Otherwise the tags are removed, caption
and all, and the head is the text it would be without them; a tag alone on
its line goes with its line.

In the token list written to ``knowledge.tokens_bin`` an image is one
IMAGE_SLOT id (a value no vocabulary reaches). The backend replaces it when
it pins the head (inference/vision_head.py): with the image's wrapper
tokens and one MEDIA_SENTINEL per position the image takes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

#: An image's place in a static token list (u32 max: outside every vocab).
IMAGE_SLOT = 0xFFFFFFFF
#: An image's place in rendered text, between marking and tokenizing.
IMAGE_CHAR = ""

_TAG_RE = re.compile(
    r"<!--[ \t]*vision(?:[ \t]*:[ \t]*(?P<src>[^\s>]+)|(?=\s|-->))"
    r"(?P<caption>(?:(?!-->).)*)-->",
    re.S,
)
# A Markdown image ending right where a bare tag begins (spaces between).
_MD_IMAGE_BEFORE_RE = re.compile(
    r"!\[[^\]\n]*\]\((?P<src><[^>\n]+>|[^)\s]+)(?:[ \t]+\"[^\"\n]*\")?\)[ \t]*\Z"
)


@dataclass(frozen=True)
class VisionTag:
    """One tag: its span in the text, the image it names and its caption.
    ``line_span`` is the span of its whole line(s), newline included, when
    the tag stands alone there (None otherwise)."""

    start: int
    end: int
    src: str
    caption: str
    line_span: Optional[Tuple[int, int]]


def find_tags(text: str) -> List[VisionTag]:
    """Every vision tag in ``text``, in order. A bare tag that does not follow
    a Markdown image is an error: it names nothing."""
    tags: List[VisionTag] = []
    for m in _TAG_RE.finditer(text):
        src = m.group("src")
        if src is None:
            before = _MD_IMAGE_BEFORE_RE.search(text, 0, m.start())
            if before is None:
                line = text.count("\n", 0, m.start()) + 1
                raise ValueError(
                    f"line {line}: <!-- vision --> must follow a Markdown image "
                    "on the same line, or name one (<!-- vision: path -->)"
                )
            src = before.group("src").strip("<>")
        line_from = text.rfind("\n", 0, m.start()) + 1
        nl = text.find("\n", m.end())
        line_to = len(text) if nl < 0 else nl + 1
        alone = (
            not text[line_from : m.start()].strip()
            and not text[m.end() : line_to].strip()
        )
        tags.append(
            VisionTag(
                start=m.start(),
                end=m.end(),
                src=src,
                caption=m.group("caption").strip(),
                line_span=(line_from, line_to) if alone else None,
            )
        )
    return tags


def _resolve(src: str, base_dir: Path) -> Path:
    p = Path(src).expanduser()
    return (p if p.is_absolute() else base_dir / p).resolve()


def strip_tags(text: str) -> str:
    """The text without its vision tags (a model that cannot see)."""
    out, at = [], 0
    for tag in find_tags(text):
        start, end = tag.line_span or (tag.start, tag.end)
        out.append(text[at:start])
        at = end
    out.append(text[at:])
    return "".join(out)


def mark_tags(text: str, base_dir: Path) -> Tuple[str, List[Path]]:
    """Each tag replaced by its caption and IMAGE_CHAR; returns the text and
    the images in order. Every image must exist."""
    if IMAGE_CHAR in text:
        raise ValueError("the persona already holds U+E000, the image placeholder")
    out, images, at = [], [], 0
    for tag in find_tags(text):
        path = _resolve(tag.src, base_dir)
        if not path.is_file():
            raise ValueError(f"<!-- vision --> image not found: {tag.src} ({path})")
        images.append(path)
        out.append(text[at : tag.start])
        out.append(f"{tag.caption}\n{IMAGE_CHAR}" if tag.caption else IMAGE_CHAR)
        at = tag.end
    out.append(text[at:])
    return "".join(out), images


def image_paths(text: str, base_dir: Path) -> List[Path]:
    """The images the tags name, resolved (whether or not they exist)."""
    try:
        return [_resolve(t.src, base_dir) for t in find_tags(text)]
    except ValueError:
        return []


def images_enabled(config) -> bool:
    return bool(getattr(getattr(config, "knowledge", None), "images", False))


def persona_images(persona_file) -> List[Path]:
    """The images a persona file's tags name, in head order (the pin's list)."""
    path = Path(persona_file).expanduser().resolve()
    _, images = mark_tags(path.read_text(encoding="utf-8"), path.parent)
    return images


def tokenize_with_images(
    tokenize_segments: Callable, tokenizer, segments: list, add_bos: bool
) -> List[int]:
    """tokenize_segments over the rendered segments, with IMAGE_SLOT where
    an IMAGE_CHAR stood. The text on each side of an image is tokenized
    apart, as the projector's own tokenizer does."""
    ids: List[int] = []
    run: list = []

    def flush() -> None:
        if run:
            ids.extend(tokenize_segments(tokenizer, run, add_bos=add_bos and not ids))
            run.clear()

    for text, is_framing in segments:
        if IMAGE_CHAR not in text:
            run.append((text, is_framing))
            continue
        if is_framing:
            raise ValueError("an image placeholder in framing text")
        for i, part in enumerate(text.split(IMAGE_CHAR)):
            if i:
                flush()
                ids.append(IMAGE_SLOT)
            run.append((part, is_framing))
    flush()
    return ids
