"""Quiet period before a proactive context refresh (context_refresh_quiet_s).

With 0 (the default) the two triggers fire as they always have: the timed
cap as soon as it is due and a request has come in, the request count as
soon as the pool is idle. With a quiet period neither fires until no request
has arrived and the pool has not been seen busy for that long. The real
backend with no model, as in test_refresh_drain.py.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.backends.llama_cpp_backend import LlamaCppBackend  # noqa: E402
from conftest import schema_config  # noqa: E402


def _backend(quiet_s=0.0, interval=75, seconds=1800) -> LlamaCppBackend:
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=2,
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family="",
            context_refresh_interval=interval,
            context_refresh_seconds=seconds,
            context_refresh_drain_s=0.0,
            context_refresh_quiet_s=quiet_s,
        ),
    )
    be = LlamaCppBackend(schema_config(config))
    be._checked_out = 0
    be._active_generations = 0
    return be


def test_default_has_no_quiet_period():
    be = _backend()
    assert be._refresh_quiet_s == 0.0


#: The proactive refresh's decision (_refresh_decision) from the pool's state.
#: Columns: seats out, generations live, requests since the last refresh,
#: seconds since it, the interval and cap, the drain window, the quiet period,
#: seconds since the last request -> the decision and the deferred count.
#: BOTH triggers need no seat out: a pinned session between turns would have
#: its context rebuilt to static-only under it, silently vanishing its prior
#: turns (refresh_context drains generations, not sessions).
DECISIONS = {
    # quiet 0 (the default): the triggers fire as they always have
    "timed-cap-right-after-a-request": (0, 0, 1, 1801, 75, 1800, 0, 0, 0, "proactive-timed", 0),
    "interval-when-idle": (0, 0, 3, 0, 3, 1800, 0, 0, 0, "proactive-interval", 0),
    "interval-needs-no-seat-out": (1, 0, 6, 1, 5, 10**9, 0, 0, 0, None, 0),
    "timed-cap-defers-under-a-pinned-session": (1, 0, 10, 500, 75, 100, 0, 0, 0, None, 1),
    "timed-cap-fires-once-the-session-ends": (0, 0, 10, 500, 75, 100, 0, 0, 0, "proactive-timed", 0),
    # drain enabled: the timed cap fires under load (the 2026-07-16 souring:
    # two arms kept the pool busy 8.5 h and every refresh deferred)
    "timed-drain-fires-under-load": (2, 0, 5, 10, 75, 0, 300, 0, 0, "proactive-timed-drain", 0),
    "drain-disabled-defers-under-load": (2, 0, 5, 10, 75, 0, 0, 0, 0, None, 1),
    # a quiet period: nothing fires until no request came in for that long
    "quiet-holds-the-timed-cap-after-a-request": (0, 0, 1, 90000, 75, 1800, 0, 600, 5, None, 0),
    "quiet-lets-the-timed-cap-fire-in-a-lull": (0, 0, 4, 90000, 75, 1800, 0, 600, 601, "proactive-timed", 0),
    "quiet-holds-the-interval-too": (0, 0, 5, 0, 3, 1800, 0, 600, 30, None, 0),
    "quiet-lets-the-interval-fire-in-a-lull": (0, 0, 5, 0, 3, 1800, 0, 600, 700, "proactive-interval", 0),
    "no-request-since-the-refresh-never-fires": (0, 0, 0, 90000, 75, 1800, 0, 600, None, None, 0),
}  # fmt: skip


@pytest.mark.parametrize("row", DECISIONS.values(), ids=DECISIONS.keys())
def test_the_proactive_refresh_decision(row):
    out, live, since, ago, interval, seconds, drain, quiet, req_ago, want, deferred = (
        row
    )
    be = _backend(quiet_s=quiet, interval=interval, seconds=seconds)
    be._refresh_drain_s = float(drain)
    be._checked_out, be._active_generations = out, live
    now = time.monotonic()
    be._last_refresh_monotonic = now - ago
    be._h_requests_since_refresh = since
    be._last_request_monotonic = None if req_ago is None else now - req_ago
    assert be._refresh_decision() == want
    assert be._h_refresh_deferred == deferred


def test_quiet_period_never_fires_while_busy_and_counts_busy_as_activity():
    be = _backend(quiet_s=600)
    now = time.monotonic()
    be._last_refresh_monotonic = now - 90000
    be._h_requests_since_refresh = 2
    be._last_request_monotonic = now - 5000  # the request started long ago...
    be._active_generations = 1  # ...and is still being answered
    assert be._refresh_decision() is None
    # Done now: the quiet period runs from when it was last seen busy.
    be._active_generations = 0
    assert be._refresh_decision() is None
    be._last_busy_monotonic = time.monotonic() - 601
    assert be._refresh_decision() == "proactive-timed"
