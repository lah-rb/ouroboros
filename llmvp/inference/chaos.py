"""Fault injection for live tests of the batched engine's seat handling.

Off unless an environment variable gives a count: each fault then fires that
many times and never again. For a test server only; nothing here runs on a
server started without these variables.

  LLMVP_CHAOS_RACE_REAP=N
      While a seat that served a stream is being released, the seat reaper
      sweeps with that seat's strikes already at one, so the sweep is its
      second. This is the 2026-12-04 incident: strike two landed 17 ms after
      seat 15's stream retired, while its consumer's release was waiting on
      the seat's clear, and the seat went back into the pool twice.
  LLMVP_CHAOS_LEAK_SEAT=N
      A consumer's release is skipped, as if the consumer had vanished
      without releasing: the lease is left for the reaper to reclaim (a
      rightful reap).
  LLMVP_CHAOS_SEAT_CONFLICT=N
      A decoding stream's position is put three ahead of its seat's KV, as
      when seat 15's prefill was lost on 2026-12-04 ("KV ends at 39010 but
      stream starts at 39041"): the engine fails that stream alone,
      retriably, as it does when a seat really disagrees with the cache.
      (Cutting the KV back instead does not work on a hybrid model, whose
      memory may refuse a partial cut: tried on Qwen 3.8 27B, 2026-12-04.)

Each firing is logged at WARNING with "🧪 chaos:".
"""

import logging
import os
import threading

log = logging.getLogger("llm-mvp")

NAMES = ("race_reap", "leak_seat", "seat_conflict")

_lock = threading.Lock()


def _count(name: str) -> int:
    raw = os.environ.get(f"LLMVP_CHAOS_{name.upper()}", "") or "0"
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


# What is left of each fault. Tests may set these directly.
left = {name: _count(name) for name in NAMES}


def armed(name: str) -> bool:
    """Whether the fault has firings left (a cheap check, no lock)."""
    return left.get(name, 0) > 0


def take(name: str, what: str = "") -> bool:
    """Use one firing of the fault; False when none is left."""
    with _lock:
        if left.get(name, 0) <= 0:
            return False
        left[name] -= 1
        remaining = left[name]
    log.warning(
        "🧪 chaos: %s%s (%d left)", name, f" -- {what}" if what else "", remaining
    )
    return True
