"""Trace-derived server-health classifiers — the stub-emission signal.

The generate_rewrite stub-emission rate is the primary in-process
server-souring signal (2026-06 staleness investigation: soured LLMVP emitted
agentic action-stubs instead of file rewrites on 80% of hard prompts while
vanilla llama.cpp on the same machine emitted 0%). ``is_stub`` is the single
source of truth for that shape; the operational monitor (dev/contam_monitor.py)
imports it from here.
"""


def is_stub(response: str | None) -> bool:
    """True if a model response is an agentic action-stub, not real content."""
    r = (response or "").strip()
    if not r:
        return False
    return (
        ('"action"' in r or '"choice"' in r or "list_files" in r) and len(r) < 200
    ) or (r.startswith("```json") and len(r) < 200)
