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


def test_without_quiet_period_timed_cap_fires_right_after_a_request():
    be = _backend(quiet_s=0.0)
    now = time.monotonic()
    be._last_refresh_monotonic = now - 1801  # the cap is due
    be._h_requests_since_refresh = 1
    be._last_request_monotonic = now  # a question just came in
    assert be._refresh_decision() == "proactive-timed"


def test_without_quiet_period_interval_fires_when_idle():
    be = _backend(quiet_s=0.0, interval=3)
    be._last_refresh_monotonic = time.monotonic()
    be._h_requests_since_refresh = 3
    be._last_request_monotonic = time.monotonic()
    assert be._refresh_decision() == "proactive-interval"


def test_quiet_period_holds_the_timed_cap_after_a_fresh_request():
    be = _backend(quiet_s=600)
    now = time.monotonic()
    be._last_refresh_monotonic = now - 90000
    be._h_requests_since_refresh = 1
    be._last_request_monotonic = now - 5  # the first question of a session
    assert be._refresh_decision() is None


def test_quiet_period_lets_the_timed_cap_fire_in_a_lull():
    be = _backend(quiet_s=600)
    now = time.monotonic()
    be._last_refresh_monotonic = now - 90000
    be._h_requests_since_refresh = 4
    be._last_request_monotonic = now - 601
    assert be._refresh_decision() == "proactive-timed"


def test_quiet_period_holds_the_interval_trigger_too():
    be = _backend(quiet_s=600, interval=3)
    now = time.monotonic()
    be._last_refresh_monotonic = now
    be._h_requests_since_refresh = 5
    be._last_request_monotonic = now - 30
    assert be._refresh_decision() is None
    be._last_request_monotonic = now - 700
    assert be._refresh_decision() == "proactive-interval"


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


def test_no_request_since_the_last_refresh_never_fires_the_timed_cap():
    be = _backend(quiet_s=600)
    be._last_refresh_monotonic = time.monotonic() - 90000
    be._h_requests_since_refresh = 0
    assert be._refresh_decision() is None
