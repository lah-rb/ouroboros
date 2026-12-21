"""The vision path — separation, safety, and inertness.

Three properties matter more than the feature working:

1. A vision install touches its own seat and nothing else of the text
   path's context (the fork's MTMDChatHandler, until 2026-12-11, was
   hard-coded to seq_id=0 and called memory_clear(True) on a prefix mismatch,
   clearing EVERY sequence: on a shared context that destroys every pinned
   head and band, and the text path keeps running afterwards producing wrong
   output with no error at all). Until 2026-12-21 the private path kept to
   seq 0 of a single-sequence context of its own; since it went, the batched
   install's own guards pin this (test_vision_batched_install.py).
2. Vision is INERT until called. A config that declares a projector must not
   change one byte of the text path.
3. Image intake is a SECURITY boundary, not a convenience.
"""

from __future__ import annotations

import base64
import os

import pytest

from inference.vision_images import (
    ImageIntakeError,
    resolve_image_part,
    to_data_uri,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"payload" * 20


# ── image intake: the security boundary ───────────────────────────────


def test_base64_data_uri_round_trips():
    part = {"type": "image_url", "image_url": {"url": to_data_uri(PNG)}}
    assert resolve_image_part(part, [], 10_000) == PNG


def _part(door: str, path) -> dict:
    """A local path through either door: the image_path part, or a bare path
    in an image_url's url (tolerated, and held to the same allowlist)."""
    if door == "image_path":
        return {"type": "image_path", "path": str(path)}
    return {"type": "image_url", "image_url": {"url": str(path)}}


DOORS = pytest.mark.parametrize("door", ["image_path", "image_url"])


@DOORS
def test_path_inside_an_allowed_root_is_read(tmp_path, door):
    p = tmp_path / "fig.png"
    p.write_bytes(PNG)
    assert resolve_image_part(_part(door, p), [str(tmp_path)], 10_000) == PNG


@DOORS
def test_paths_are_refused_entirely_when_no_root_is_configured(tmp_path, door):
    """Empty allowlist must mean DISABLED, not 'allow everything'."""
    p = tmp_path / "fig.png"
    p.write_bytes(PNG)
    with pytest.raises(ImageIntakeError, match="disabled"):
        resolve_image_part(_part(door, p), [], 10_000)


@DOORS
def test_path_outside_every_root_is_rejected(tmp_path, door):
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    with pytest.raises(ImageIntakeError, match="outside"):
        resolve_image_part(_part(door, outside), [str(allowed)], 10_000)


@DOORS
def test_dot_dot_traversal_is_rejected(tmp_path, door):
    """Checked on the RESOLVED path — a string check would pass this."""
    secret = tmp_path / "secret.png"
    secret.write_bytes(PNG)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    sneaky = os.path.join(str(allowed), "..", "secret.png")
    with pytest.raises(ImageIntakeError, match="outside"):
        resolve_image_part(_part(door, sneaky), [str(allowed)], 10_000)


@DOORS
def test_symlink_escaping_the_root_is_rejected(tmp_path, door):
    """The reason resolution happens before the check."""
    secret = tmp_path / "secret.png"
    secret.write_bytes(PNG)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    link = allowed / "innocent.png"
    os.symlink(secret, link)
    with pytest.raises(ImageIntakeError, match="outside"):
        resolve_image_part(_part(door, link), [str(allowed)], 10_000)


def test_a_home_relative_url_is_held_to_the_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "fig.png").write_bytes(PNG)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    with pytest.raises(ImageIntakeError, match="outside"):
        resolve_image_part(_part("image_url", "~/fig.png"), [str(allowed)], 10_000)
    assert (
        resolve_image_part(_part("image_url", "~/fig.png"), [str(tmp_path)], 10_000)
        == PNG
    )


@pytest.mark.parametrize(
    "part, refusal",
    [
        ({"type": "image_url", "image_url": {"url": "data:image/png"}}, "no comma"),
        ({"type": "image_url", "image_url": {"url": "data:text/plain,eA=="}}, "base64"),
        ({"type": "image_url", "image_url": {}}, "has no url"),
        ({"type": "image_file", "path": "/x.png"}, "unsupported image part type"),
    ],
    ids=["no-comma", "not-base64", "no-url", "unknown-type"],
)
def test_each_malformed_part_is_refused_by_name(part, refusal):
    with pytest.raises(ImageIntakeError, match=refusal):
        resolve_image_part(part, [], 10_000)


@DOORS
def test_a_directory_inside_the_root_is_not_a_file(tmp_path, door):
    (tmp_path / "figs").mkdir()
    with pytest.raises(ImageIntakeError, match="not a file"):
        resolve_image_part(_part(door, tmp_path / "figs"), [str(tmp_path)], 10_000)


def test_remote_urls_are_refused_rather_than_fetched():
    """Fetching caller-supplied URLs would be an SSRF primitive."""
    part = {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}
    with pytest.raises(ImageIntakeError, match="not fetched"):
        resolve_image_part(part, [], 10_000)


def test_oversize_is_rejected_before_the_model_sees_it(tmp_path):
    p = tmp_path / "big.png"
    p.write_bytes(PNG * 100)
    with pytest.raises(ImageIntakeError, match="limit"):
        resolve_image_part({"type": "image_path", "path": str(p)}, [str(tmp_path)], 64)


def test_malformed_base64_is_a_clean_error_not_a_crash():
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!!"}}
    with pytest.raises(ImageIntakeError, match="base64"):
        resolve_image_part(part, [], 10_000)


def test_empty_image_is_rejected():
    part = {"type": "image_url", "image_url": {"url": to_data_uri(b"")}}
    with pytest.raises(ImageIntakeError, match="empty"):
        resolve_image_part(part, [], 10_000)


def test_base64_decode_is_strict():
    """Non-strict decoding silently accepts garbage, which would reach mtmd."""
    raw = base64.b64encode(PNG).decode()[:-2] + "@@"
    with pytest.raises(ImageIntakeError):
        resolve_image_part(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{raw}"}},
            [],
            10_000,
        )


# ── vision must be INERT until called ─────────────────────────────────


def test_text_prompt_tokens_are_identical_with_and_without_a_projector():
    """THE golden. Declaring a projector must not move one token of the text
    path.

    The text path renders through formats/*.yaml into list[int]; the vision
    path never touches that machinery. If adding mmproj_path ever changed a
    rendered prompt, every cached static prefix and every probe-verified
    ceiling in the fleet would silently be measuring something else.
    """
    from inference.tokenizer import tokenize_segments
    from formats.registry import get_renderer

    class _Tok:
        """Deterministic stand-in — we are comparing two renderings, not
        exercising a real vocabulary."""

        def tokenize(self, text, add_special=False, parse_special=False):
            return [len(text), sum(text) % 251]

    from core.config import get_config, set_config
    from conftest import make_config

    def _render_under(cfg) -> list:
        """Render a fixed conversation through the ACTIVE config's renderer."""
        prev = getattr(get_config, "_config", None)
        set_config(cfg)
        try:
            renderer = get_renderer(get_config().model.family)
            segments = renderer.render_system_segments(
                persona="You are a careful engineer.", effort=75, tools=""
            ) + renderer.render_user_segments("Describe the KV cache.")
            return tokenize_segments(_Tok(), segments, add_bos=True)
        finally:
            if prev is not None:
                set_config(prev)
            else:
                get_config._config = None

    plain = _render_under(make_config())
    with_vision = _render_under(
        make_config(
            model_extra={
                "mmproj_path": "/nonexistent/mmproj.gguf",
                "vision_batched": True,
                "vision_image_roots": ["/tmp"],
            }
        )
    )

    assert plain == with_vision, (
        "declaring a projector changed the TEXT path's tokens — every cached "
        "static prefix and probe-verified ceiling in the fleet would silently "
        "be measuring something else"
    )
    assert plain, "the fixture rendered nothing; the comparison proved nothing"
