"""What a request without a setting gets, and what a request's own setting
becomes, on every path (core/inference.py resolve_temperature /
resolve_max_tokens; api/graphql_api.py's session resolvers; the secondary
vision path).

One rule, None-checked: the request's value when it sent one (0.0 is greedy,
not "unset"), else the serving config's generation default (a configured 0.0
included), else the code's fallback: 0.7, and for the budget the window
(trained_window; test_output_default_window.py).
"""

from __future__ import annotations

import pytest

from conftest import make_config
from core.config import get_config, set_config


@pytest.fixture
def installed():
    """Install a config for the block; restore the previous one after."""
    prev = getattr(get_config, "_config", None)

    def install(**generation):
        cfg = make_config(generation_extra=generation)
        set_config(cfg)
        return cfg

    yield install
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


# ── the resolution itself ──────────────────────────────────────────────


def test_a_configured_zero_temperature_is_served_as_zero(installed):
    import core.inference as ci

    installed(temperature_default=0.0)
    assert ci.resolve_temperature(None) == 0.0


def test_an_explicit_zero_temperature_survives(installed):
    import core.inference as ci

    installed(temperature_default=0.9)
    assert ci.resolve_temperature(0.0) == 0.0
    assert ci.resolve_temperature(None) == 0.9


def test_the_fallbacks_apply_only_when_nothing_is_configured(installed):
    import core.inference as ci

    installed()
    assert ci.resolve_temperature(None) == 0.7
    assert ci.resolve_max_tokens(None) == 4096  # the window: make_config's n_ctx


def test_a_generation_block_can_be_named(installed):
    """A secondary's own generation block, not the active config's."""
    import core.inference as ci

    installed(temperature_default=0.9, max_tokens_default=512)
    other = make_config(
        generation_extra={"temperature_default": 0.0, "max_tokens_default": 64}
    ).generation
    assert ci.resolve_temperature(None, gen_cfg=other) == 0.0
    assert ci.resolve_max_tokens(None, gen_cfg=other) == 64
    bare = make_config(model_extra={"model_max_context": 8192}).generation
    assert ci.resolve_temperature(None, gen_cfg=bare) == 0.7
    assert ci.resolve_max_tokens(None, gen_cfg=bare) == 8192  # that model's window


# ── the GraphQL session resolvers ──────────────────────────────────────


class _SessionManager:
    def __init__(self):
        self.calls: list = []

    async def session_turn_complete(self, **kwargs):
        self.calls.append(kwargs)
        return "text", 1, {}

    async def session_turn(self, **kwargs):
        self.calls.append(kwargs)
        yield "chunk"

    def last_token_record(self, session_id):
        return None

    def last_lean(self, session_id):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested,configured,expected", [(0.0, 0.9, 0.0), (None, 0.3, 0.3)]
)
async def test_a_session_turn_takes_the_one_temperature_rule(
    installed, monkeypatch, requested, configured, expected
):
    """Both session resolvers hand the session manager the request's own
    temperature (0.0 included) or the config's default; the session floors
    apply in the session manager on top."""
    import api.graphql_api as gql

    installed(temperature_default=configured)
    mgr = _SessionManager()
    monkeypatch.setattr(gql, "_get_session_manager", lambda: mgr)
    req = gql.SessionTurnRequest(session_id="s", prompt="p", temperature=requested)
    await gql.Query().session_completion(request=req)
    async for _ in gql.Subscription().session_turn(request=req):
        pass
    assert [c["temperature"] for c in mgr.calls] == [expected, expected]


# ── the secondary vision path ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_secondary_vision_request_takes_its_own_defaults(
    installed, monkeypatch
):
    """A hot secondary's generation block decides a request's defaults, with
    the same None-checked rule (no TypeError when the secondary configures
    no max_tokens_default: its own window, not the primary's 512)."""
    import core.inference as ci

    installed(temperature_default=0.9, max_tokens_default=512)
    secondary = make_config(
        model_extra={
            "name": "sec",
            "mmproj_path": "/x/mmproj.gguf",
            "model_max_context": 16384,
        },
        generation_extra={"temperature_default": 0.0},
    )
    seen = {}

    class _Backend:
        config = secondary
        vision_paths_served: set = set()

    backend = _Backend()

    async def _get_backend(model=None):
        return backend

    async def _batched(
        backend,
        mcfg,
        messages,
        effort,
        stops,
        resolved_max,
        resolved_temp,
        *,
        fsm,
        lean=None,
    ):
        seen.update(max=resolved_max, temp=resolved_temp)
        return ci.VisionOutcome(text="ok")

    monkeypatch.setattr(ci, "_get_backend", _get_backend)
    monkeypatch.setattr(ci, "_run_vision_batched", _batched)
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "read"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                },
            ],
        }
    ]
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"x"
    )
    out = await ci.run_vision_completion(msgs, model="sec")
    assert out.text == "ok"
    assert seen == {"max": 16384, "temp": 0.0}
