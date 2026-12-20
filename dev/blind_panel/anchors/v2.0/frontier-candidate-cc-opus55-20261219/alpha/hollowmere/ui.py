"""Terminal output: word-wrapping, optional ANSI colour, health bars."""

import os
import shutil
import sys
import textwrap

_CODES = {
    "bold": "1", "dim": "2", "italic": "3",
    "red": "31", "green": "32", "yellow": "33", "blue": "34",
    "magenta": "35", "cyan": "36", "white": "37",
}


class Console:
    """All game I/O goes through here, so tests can script input and capture output."""

    def __init__(self, input_fn=None, output_fn=None, color=None, width=None, interactive=None):
        self._input = input_fn or input
        self._output = output_fn or print
        scripted = input_fn is not None or output_fn is not None
        if color is None:
            color = (not scripted and sys.stdout.isatty()
                     and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb")
        self.color = color
        # Interactive consoles pause for Enter between story beats; scripted ones don't.
        if interactive is None:
            interactive = not scripted and sys.stdin.isatty()
        self.interactive = interactive
        if width is None:
            width = min(shutil.get_terminal_size((80, 24)).columns, 80) - 2
        self.width = max(40, width)

    def paint(self, text, *styles):
        if not self.color or not styles:
            return text
        codes = ";".join(_CODES[s] for s in styles if s)
        return f"\033[{codes}m{text}\033[0m" if codes else text

    def say(self, text="", *styles, indent=0):
        """Print text, wrapping each paragraph to the console width."""
        pad = " " * indent
        for para in text.split("\n"):
            if not para.strip():
                self._output("")
                continue
            for line in textwrap.wrap(para, width=self.width, initial_indent=pad,
                                      subsequent_indent=pad):
                self._output(self.paint(line, *styles))

    def raw(self, text="", *styles):
        """Print a line exactly as given (for art, tables and bars)."""
        self._output(self.paint(text, *styles))

    def rule(self, title="", style="dim"):
        if title:
            line = f"── {title} " + "─" * max(0, self.width - len(title) - 4)
        else:
            line = "─" * self.width
        self.raw(line, style)

    def ask(self, prompt="> "):
        if self.color:
            if "readline" in sys.modules:
                # \001/\002 tell readline the escape codes take up no screen space.
                prompt = f"\001\033[1m\002{prompt}\001\033[0m\002"
            else:
                prompt = f"\033[1m{prompt}\033[0m"
        return self._input(prompt)

    def pause(self, message="[Press Enter to continue]"):
        if self.interactive:
            self.ask(message)


def bar(current, maximum, width=20):
    """A text health bar plus the style that suits how full it is."""
    current = max(0, current)
    filled = round(width * current / maximum) if maximum else 0
    if current > 0:
        filled = max(1, filled)
    ratio = current / maximum if maximum else 0
    style = "green" if ratio > 0.5 else "yellow" if ratio > 0.25 else "red"
    return "█" * filled + "░" * (width - filled), style
