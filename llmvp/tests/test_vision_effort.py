"""Vision's effort resolution (D1, operator 2026-12-04).

"Ideally we have the callers set the effort they expect and leave
default_effort the global default." Until then vision resolved an ABSENT
effort at 0 and forced muse's content channel, and an explicit 0 meant the
family's 0 point in thinking mode (muse: low, thinking in its own channel).
Now:

* absent = the serving config's default_effort, exactly as on text;
* 0 = no thinking wherever the PATH can switch it off: muse's content
  channel is forced (its own 0 point, low, thinks), a gate family's off point
  closes the gate;
* ONE resolution (inference.vision_batched.resolve_vision_effort) serves the
  head, the gate / forced channel, the reply's FSM split and the response's
  served point.
"""

from __future__ import annotations

import contextlib
import dataclasses
from types import SimpleNamespace

import pytest

MUSE_BARE = (
    "<|start|>user<|message|>see <m><|eot|><|start|>assistant to=user<|message|>"
)
GEMMA_CLOSED = "<|turn>model\n<|channel>thought\n<channel|>"


def _cfg(**kw):
    base = dict(thinking="per_request", thinking_available=True, default_effort=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _render(family, effort=None, cfg=None, system=""):
    from inference.vision_batched import render_vision_prompt

    return render_vision_prompt(
        family, system, "see <m>", "<m>", 1, effort=effort, model_cfg=cfg or _cfg()
    )


# ── the resolution ────────────────────────────────────────────────────


def test_an_absent_effort_is_default_effort_like_text():
    from inference.vision_batched import resolve_vision_effort

    cfg = _cfg(default_effort=50)
    vis = resolve_vision_effort("muse-glimmer", None, cfg)
    assert vis.resolved.requested is None
    assert (vis.resolved.effort, vis.point) == (50, 50)
    assert vis.think and not vis.force_content
    prompt = _render("muse-glimmer", None, cfg)
    assert "Reasoning strength: medium" in prompt
    assert prompt.endswith("<|start|>assistant"), "the channel is open"
    # exactly the prompt the default asked for explicitly would get
    assert prompt == _render("muse-glimmer", 50, cfg)


def test_an_absent_effort_with_no_default_is_zero_and_keeps_the_bare_shape():
    assert _render("muse-glimmer", None, _cfg()) == MUSE_BARE


def test_zero_on_muse_forces_the_content_channel_whatever_the_default():
    from inference.vision_batched import resolve_vision_effort

    cfg = _cfg(default_effort=75)
    vis = resolve_vision_effort("muse-glimmer", 0, cfg)
    # the family's own 0 (low) thinks; the vision PATH switches it off
    assert vis.resolved.think and vis.resolved.at == 10
    assert vis.force_content and not vis.think
    assert vis.point == 0, "served with no thinking, not at low"
    assert _render("muse-glimmer", 0, cfg) == MUSE_BARE
    # harmony is a channel family too
    assert _render("harmony", 0, cfg).endswith("<|channel|>final<|message|>")


def test_zero_on_gemma_closes_the_gate():
    from inference.vision_batched import resolve_vision_effort

    cfg = _cfg(default_effort=100)  # gemma-4-31b rests at 100
    vis = resolve_vision_effort("gemma", 0, cfg)
    assert not vis.think and not vis.force_content and vis.point == 0
    closed = _render("gemma", 0, cfg)
    assert closed.endswith(GEMMA_CLOSED)
    assert "<|think|>" not in closed and "system" not in closed
    # and absent serves the default: the gate opens, the head says <|think|>
    opened = _render("gemma", None, cfg)
    assert "<|think|>" in opened and opened.endswith("<|turn>model\n")


def test_a_policy_off_config_is_no_thinking_on_muse_too():
    from inference.vision_batched import resolve_vision_effort

    vis = resolve_vision_effort("muse-glimmer", 75, _cfg(thinking="off"))
    assert vis.force_content and not vis.think
    assert _render("muse-glimmer", 75, _cfg(thinking="off")) == MUSE_BARE


def test_a_family_that_cannot_think_is_untouched():
    """paddle: thinking unavailable, no channel, no head -- every effort renders
    the same bare prompt."""
    cfg = _cfg(thinking="off", thinking_available=False)
    bare = "<|begin_of_sentence|>User: see <m>\nAssistant:\n"
    for effort in (None, 0, 50, 100):
        assert _render("paddleocr", effort, cfg) == bare


def test_the_prompt_reads_the_one_resolution_it_is_handed():
    """A caller that resolved once hands the SAME object to every site: the
    prompt must honour it rather than resolve again (here a deliberately
    contradictory object proves which one the prompt read)."""
    from inference.vision_batched import resolve_vision_effort

    vis = resolve_vision_effort("muse-glimmer", 50, _cfg())
    assert resolve_vision_effort("muse-glimmer", vis, _cfg()) is vis
    forced = dataclasses.replace(vis, think=False, force_content=True)
    assert _render("muse-glimmer", forced, _cfg()).endswith("to=user<|message|>")


# ── run_vision_completion: one resolution, handed down and reported ────


def _backend(mcfg, *, inst=None):
    class _Gen:
        max_tokens_default = 64
        temperature_default = 0.0

    class _Backend:
        config = SimpleNamespace(
            model=mcfg,
            generation=_Gen(),
            prompt=SimpleNamespace(persona_file="", tools_file=""),
        )

        @contextlib.asynccontextmanager
        async def acquire_vision_instance(self):
            yield inst

        @contextlib.asynccontextmanager
        async def generation_guard(self):
            yield

    return _Backend()


def _muse_cfg(**kw):
    base = dict(
        family="muse-glimmer",
        name="muse",
        mmproj_path="/x/mmproj.gguf",
        vision_image_roots=[],
        vision_max_image_bytes=1024,
        thinking="per_request",
        thinking_available=True,
        default_effort=10,
    )
    base.update(kw)
    return SimpleNamespace(**base)


_MSGS = [{"role": "user", "content": [
    {"type": "text", "text": "Read this figure."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
]}]  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "effort, think, force, point", [(None, True, False, 10), (0, False, True, 0)]
)
async def test_the_batched_path_gets_the_resolution_and_the_response_reports_it(
    monkeypatch, effort, think, force, point
):
    from core import inference as ci
    from inference.vision_batched import VisionEffort

    be = _backend(_muse_cfg(vision_batched=True))
    seen = []

    async def _gb(model=None):
        return be

    async def _batched(backend, mcfg, messages, mt, temp, eff, *rest):
        seen.append(eff)
        return ci.VisionOutcome(text="ok", vision_model="muse", handler="batched")

    monkeypatch.setattr(ci, "_get_backend", _gb)
    monkeypatch.setattr(ci, "_run_vision_batched", _batched)
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    out = await ci.run_vision_completion(messages=_MSGS, effort=effort)
    (vis,) = seen
    assert isinstance(vis, VisionEffort), "resolved once, handed down"
    assert (vis.think, vis.force_content) == (think, force)
    assert (out.requested_effort, out.effort_point) == (effort, point)


@pytest.mark.asyncio
async def test_the_handler_path_injects_the_default_and_leaves_zero_bare(monkeypatch):
    """The fork's mtmd handler builds its prompt from the GGUF template, so the
    effort arrives as a system message: the default's line when absent, and
    nothing at 0 (muse's template closes the channel itself), with the FSM
    split following the same resolution."""
    from core import inference as ci

    sent = []
    replies = iter(
        [
            " to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>"
            "VERDICT: ok<|eot|>",
            "Figure 2: XRD pattern of quartz.<|eot|>",
        ]
    )

    class _Inst:
        chat_handler = None

        def create_chat_completion(self, messages, **kw):
            sent.append(messages)
            return {
                "choices": [{"message": {"content": next(replies)}}],
                "usage": {"completion_tokens": 5, "prompt_tokens": 9},
            }

    be = _backend(_muse_cfg(vision_path="handler"), inst=_Inst())

    async def _gb(model=None):
        return be

    monkeypatch.setattr(ci, "_get_backend", _gb)
    monkeypatch.setattr("inference.llama_compat.is_ouro", lambda: False)
    monkeypatch.setattr(ci, "_get_delimiter", lambda: "x")
    monkeypatch.setattr(ci, "_get_fsm_family", lambda: "muse-glimmer")
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )

    absent = await ci.run_vision_completion(messages=_MSGS)
    assert sent[0][0]["role"] == "system"
    assert "Reasoning strength: low" in sent[0][0]["content"]
    assert absent.text == "VERDICT: ok"
    assert (absent.requested_effort, absent.effort_point) == (None, 10)

    zero = await ci.run_vision_completion(messages=_MSGS, effort=0)
    assert [m["role"] for m in sent[1]] == ["user"], "no system block at 0"
    assert zero.text == "Figure 2: XRD pattern of quartz."
    assert (zero.requested_effort, zero.effort_point) == (0, 0)
