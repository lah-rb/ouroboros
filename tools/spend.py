"""The opt-in for host-tool commands that call a paid model (Claude through `claude -p`).

Such a command calls the model only when given --spend. Without it, it prints what it would
call and how many calls that is, and exits; --apply keeps meaning only "book the results".
agent/actions/cloud_escalation.py escalate_agent's per-purpose daily caps still apply.
Used by tools/ocr_loop_fallback.py (repair with the judge, restore, arbitrate, denial-check),
tools/translation_rebank.py (fill-gaps) and tools/cjk_injection.py (vision).
"""

from __future__ import annotations

import argparse

SPEND_HELP = (
    "make the paid model calls (without it: print what would be called and how "
    "many calls, and exit)"
)


def add_spend_flag(p: argparse.ArgumentParser, **kw) -> None:
    """Register --spend on a command's parser."""
    p.add_argument("--spend", action="store_true", help=SPEND_HELP, **kw)


def spend_refused(spend: bool, model: str, calls: int, per: str) -> bool:
    """False when `spend` allows the calls. Otherwise print what would be
    called (`model`, `calls` of them, one per `per`) and return True: the
    command stops there."""
    if spend:
        return False
    print(
        f"would call {model}: {calls} call(s), one per {per}. Nothing was called; "
        "pass --spend to make them (--apply books the results)."
    )
    return True
