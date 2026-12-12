"""rawCompletion must honor the effort (`reasoning`, its deprecated alias)
and report `finished` honestly.

Both were silent no-ops until 2026-07-26, and the first one cost a 2.5-hour,
4,107-request corpus regeneration:

* `reasoning` was DROPPED. The GraphQL CompletionRequest advertises the field
  and the raw resolver accepted it, so a caller driving level comparisons
  through rawCompletion got N identical generations while believing it had N
  levels. Measured symptom in the adaptive_thinking counterfactual corpus:
  mean CoT of 764 / 779 / 781 chars for low / medium / high — pure noise,
  because every request ran on the default head.

* `finished` was hardcoded True. Consumers use it as a truncation flag, so a
  constant True asserts "no request has ever been truncated". Worse than
  absent: an absent field is visibly missing, a constant one looks measured.

Both are the same failure shape as the seam gate and the dead router — an
input accepted and ignored, output identical to the working case.

Since the effort line (2026-12-04) the backend kwarg is `effort` (an int,
0-100); a legacy level arrives mapped through LEGACY_NAMES, and the GATE
renders at it too (the raw path built its generation prompt at the default
until then).
"""

from __future__ import annotations

import pytest

import core.inference as inference


class _RecordingBackend:
    """Captures the kwargs generate_async actually receives."""

    async def acquire_instance(self, persona=None):
        return self  # the double is its own seat

    async def release_instance(self, instance):
        pass

    def __init__(self, produced: int = 5):
        self.calls: list[dict] = []
        self.produced = produced

    async def generate_async(self, **kwargs):
        self.calls.append(kwargs)
        return "x " * self.produced


@pytest.fixture
def backend(monkeypatch):
    b = _RecordingBackend()

    async def _get_backend():
        return b

    monkeypatch.setattr(inference, "_get_backend", _get_backend)
    # Signature carries `prepopulated` since the prompt+generation clamp; this
    # double ignores it (these tests are about reasoning kwargs, not budgets).
    monkeypatch.setattr(
        inference, "resolve_max_tokens", lambda v, prepopulated=0: v or 128
    )
    monkeypatch.setattr(inference, "resolve_temperature", lambda v: v or 0.7)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1, 2, 3]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: object())
    b.prompt_builds: list[dict] = []

    def _build(p, t, **k):
        b.prompt_builds.append(k)
        return [4, 5, 6]

    monkeypatch.setattr(inference, "build_full_prompt", _build)
    return b


@pytest.mark.asyncio
async def test_reasoning_reaches_the_backend(backend):
    """THE regression: an effort passed in must arrive at generate_async."""
    await inference.run_raw_completion(prompt="hi", effort=37)
    assert backend.calls, "generate_async was never called"
    assert backend.calls[0].get("effort") == 37, (
        "rawCompletion dropped the effort — comparisons driven through this "
        "path silently compare identical generations"
    )
    # ... and reaches the think GATE in the same request's prompt build, as
    # the point resolved against the serving backend's config (D14)
    assert backend.prompt_builds[0].get("effort").requested == 37


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "level,effort", [("low", 10), ("medium", 50), ("high", 75), ("xhigh", 100)]
)
async def test_every_legacy_level_is_forwarded_distinctly(backend, level, effort):
    """DEPRECATED alias: the old names map through LEGACY_NAMES."""
    await inference.run_raw_completion(prompt="hi", reasoning=level)
    assert backend.calls[0]["effort"] == effort


@pytest.mark.asyncio
async def test_effort_zero_is_a_request_not_an_absence(backend):
    """0 asks for no thinking — a falsy-int check would drop it and serve
    the default head instead."""
    await inference.run_raw_completion(prompt="hi", effort=0)
    assert backend.calls[0]["effort"] == 0


@pytest.mark.asyncio
async def test_effort_wins_over_the_alias(backend):
    await inference.run_raw_completion(prompt="hi", effort=5, reasoning="high")
    assert backend.calls[0]["effort"] == 5


@pytest.mark.asyncio
async def test_an_invalid_effort_is_refused_before_the_backend(backend):
    for bad in (dict(effort=101), dict(reasoning="ultra"), dict(effort=-1)):
        with pytest.raises(ValueError):
            await inference.run_raw_completion(prompt="hi", **bad)
    assert backend.calls == []


@pytest.mark.asyncio
async def test_absent_reasoning_sends_no_kwarg(backend):
    """None must not become the string 'None' — the default head is the
    correct behavior when no effort is requested."""
    await inference.run_raw_completion(prompt="hi")
    assert "effort" not in backend.calls[0]
    assert "reasoning" not in backend.calls[0]


@pytest.mark.asyncio
async def test_grammar_and_reasoning_coexist(backend):
    await inference.run_raw_completion(prompt="hi", grammar="root ::= .", effort=10)
    call = backend.calls[0]
    assert call["grammar"] == "root ::= ."
    assert call["effort"] == 10
