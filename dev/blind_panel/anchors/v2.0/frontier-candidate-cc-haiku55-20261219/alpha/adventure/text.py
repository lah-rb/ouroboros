"""Presentation helpers shared by the game and the battle screen."""

from __future__ import annotations

import textwrap

WIDTH = 78


def wrap(text: str, width: int = WIDTH) -> str:
    """Wrap each paragraph of `text` to the terminal width, keeping the paragraph breaks."""
    return "\n".join(textwrap.fill(line, width) for line in text.split("\n"))


def health_bar(value: int, maximum: int, width: int = 10) -> str:
    maximum = max(1, maximum)
    filled = max(0, min(width, round(width * value / maximum)))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def boxed(lines: list[str], inner: int = 44) -> str:
    """Centre each line inside an ASCII box."""
    border = "+" + "-" * inner + "+"
    body = ["|" + line.center(inner) + "|" for line in lines]
    return "\n".join([border, *body, border])


TITLE_BANNER = boxed(
    [
        "",
        "T H E   A S H E N",
        "T H R O N E",
        "",
        "a text adventure in ash",
        "",
    ]
)
