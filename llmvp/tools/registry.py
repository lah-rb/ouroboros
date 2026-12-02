"""
Tool Registry

Generic, domain-agnostic tool registration and dispatch system.
Tools register themselves by calling ``get_registry().register(tool)``.
The registry provides:
  - lookup / listing for tool metadata
  - synchronous dispatch by name
  - a helper that renders all registered tools as a system-prompt fragment
    so an LLM can decide when to call them
  - notes on the question: one line a tool may add to the user's turn about
    what it sees in the question (``register_note``, ``question_notes``)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("llm-mvp")


# ------------------------------------------------------------------
# Tool dataclass
# ------------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    """
    A single callable tool.

    Attributes:
        name:        Machine-readable identifier (e.g. ``keal_damage_bonus``).
        description: Human-readable explanation shown to the LLM.
        parameters:  JSON-Schema-style dict describing accepted params.
        execute:     ``(params: dict) -> str`` — runs the tool and returns
                     a string result suitable for injection into an LLM
                     context window.
        notice:      ``(params: dict) -> str``, optional — what the tool is
                     doing, in a few words for the person waiting on the
                     answer ("Looking up Hilbert..."). Never shown to the
                     model. A public streaming caller is sent it while the
                     tool runs and the model reads its result
                     (api/public_face.py).
    """

    name: str
    description: str
    parameters: Dict[str, Any]
    execute: Callable[[Dict[str, Any]], str]
    notice: Optional[Callable[[Dict[str, Any]], str]] = None


# ------------------------------------------------------------------
# Registry singleton
# ------------------------------------------------------------------
class ToolRegistry:
    """Thread-safe (GIL-safe) registry of available tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self._notes: Dict[str, Callable[[str], Optional[str]]] = {}

    # ---- mutation ----

    def register(self, tool: Tool) -> None:
        """Register a tool.  Overwrites silently if name already exists."""
        self._tools[tool.name] = tool
        log.info("🔧 Tool registered: %s", tool.name)

    def unregister(self, name: str) -> bool:
        """Remove a tool by name.  Returns True if it existed."""
        return self._tools.pop(name, None) is not None

    # ---- query ----

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        return list(self._tools.values())

    def tool_names(self) -> List[str]:
        return list(self._tools.keys())

    # ---- dispatch ----

    def execute(self, name: str, params: Dict[str, Any]) -> str:
        """
        Look up *name* and call its execute function with *params*.

        Returns the string result on success.
        Raises ``KeyError`` if the tool is not registered,
        and propagates any exception the tool itself raises.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Tool not found: {name!r}")
        return tool.execute(params)

    def notice_for(self, name: str, params: Dict[str, Any]) -> str:
        """What the tool *name* says it is doing with *params* (Tool.notice),
        "" when it is not registered, says nothing, or fails to say: a call
        is never held up by its notice."""
        tool = self._tools.get(name)
        if tool is None or tool.notice is None:
            return ""
        try:
            return str(tool.notice(params if isinstance(params, dict) else {}) or "")
        except Exception:  # noqa: BLE001
            log.debug("🔧 notice of %s failed", name, exc_info=True)
            return ""

    # ---- notes on the question ----

    def register_note(self, name: str, note: Callable[[str], Optional[str]]) -> None:
        """Register something a tool can say of a question BEFORE the model
        reads it: ``note(question)`` gives one line, or None when it has
        nothing to say. What a tool can see at a glance (a card's name written
        out in the question) the model then need not work out for itself.
        The lines are added to the user's turn only where the config asks for
        them (tools.question_notes, core/inference.py)."""
        self._notes[name] = note

    def question_notes(self, question: str) -> List[str]:
        """Every registered note's line on ``question``, those with nothing
        to say left out. A note that fails says nothing: a question is never
        refused over one."""
        lines: List[str] = []
        for name, note in self._notes.items():
            try:
                line = note(question)
            except Exception:  # noqa: BLE001
                log.exception("🔧 question note %s failed", name)
                continue
            if line:
                lines.append(line)
        return lines

    # ---- LLM helpers ----

    def tools_system_prompt(self) -> str:
        """
        Render a system-prompt fragment that describes every registered
        tool so the LLM knows what is available.

        The format is intentionally simple Markdown so small models
        can parse it without fine-tuning on a function-calling schema.
        """
        if not self._tools:
            return ""

        lines = ["## Available Tools", ""]
        for tool in self._tools.values():
            lines.append(f"### {tool.name}")
            lines.append(tool.description)
            lines.append("")
            lines.append("**Parameters (JSON):**")
            lines.append(f"```json\n{json.dumps(tool.parameters, indent=2)}\n```")
            lines.append("")
        return "\n".join(lines)


# ------------------------------------------------------------------
# Module-level singleton accessor
# ------------------------------------------------------------------
_registry: Optional[ToolRegistry] = None


def get_registry() -> ToolRegistry:
    """Return the global ToolRegistry, creating it on first call."""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry
