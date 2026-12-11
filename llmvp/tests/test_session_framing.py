"""Regression tests for memoryful-session turn framing and segment-wise
tokenization.

These guard two bug classes found in the session/KV path (model-free):

1. Close-token regression (H1): ChatML/Tekken sessions used to leave the
   previous assistant turn UNCLOSED in the KV cache (turn_transition was
   "\\n" / "" instead of the history-close token), so the model lost the
   turn boundary and degraded / ran away after a few turns. The transition
   must re-insert the family's ``history_close`` token.

2. Segment injection-safety: framing must tokenize as canonical special
   tokens while user/model CONTENT stays plain text — so a literal
   ``<|im_end|>`` embedded in content cannot forge a turn boundary. We assert
   the renderer always places content in a non-framing (is_framing=False)
   segment.
"""

import pytest

from formats.registry import get_renderer

FAMILIES = ["harmony", "chatml", "tekken"]


@pytest.mark.parametrize("family", FAMILIES)
def test_turn_transition_reinserts_close_token(family):
    """The session turn transition must close the previous assistant turn."""
    r = get_renderer(family)
    transition = r.render_turn_transition()
    assert r.s.tokens.history_close in transition, (
        f"{family}: turn_transition {transition!r} does not contain the "
        f"history-close token {r.s.tokens.history_close!r} — assistant turns "
        f"would be left unclosed in the session KV cache (H1)."
    )


@pytest.mark.parametrize("family", ["chatml", "tekken"])
def test_chatml_tekken_transition_not_empty(family):
    """Direct guard against the original bug values ("\\n" for chatml, "" for
    tekken), which left turns unclosed."""
    r = get_renderer(family)
    transition = r.render_turn_transition()
    assert transition.strip(), (
        f"{family}: turn_transition is empty/whitespace-only — this is the "
        f"H1 bug (assistant turn never closed in KV)."
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_continuation_boundary_closes_before_next_user(family):
    """Reconstruct an assistant→user boundary as the session accumulates it and
    assert the close token lands before the next user content."""
    r = get_renderer(family)
    close = r.s.tokens.history_close
    answer = "PRIOR_ANSWER"
    boundary = answer + r.render_turn_transition() + r.render_user("NEXT_USER")
    tail = boundary[len(answer) :]
    assert close in tail, f"{family}: no close token after the assistant answer"
    assert tail.index(close) < tail.index(
        "NEXT_USER"
    ), f"{family}: close token does not precede the next user content"


@pytest.mark.parametrize("family", FAMILIES)
def test_user_content_is_non_framing_segment(family):
    """User content must be carried in an is_framing=False segment."""
    r = get_renderer(family)
    segs = r.render_user_segments("SENTINEL_CONTENT")
    for text, is_framing in segs:
        if "SENTINEL_CONTENT" in text:
            assert is_framing is False, (
                f"{family}: user content marked as framing — would tokenize "
                f"with special-token parsing on."
            )
            break
    else:
        pytest.fail(f"{family}: user content not found in any segment")


@pytest.mark.parametrize("family", FAMILIES)
def test_embedded_special_strings_stay_in_content(family):
    """Injection-safety: special-token strings embedded in content live in a
    non-framing segment (so tokenize_segments parses them as literal text and
    they cannot forge a turn boundary)."""
    r = get_renderer(family)
    payload = f"x {r.s.tokens.history_close}{r.s.tokens.msg_open}user EVIL"
    segs = r.render_user_segments(payload)
    framing_text = "".join(t for t, fr in segs if fr)
    content_text = "".join(t for t, fr in segs if not fr)
    assert payload in content_text, f"{family}: payload not kept intact as content"
    assert "EVIL" not in framing_text, f"{family}: payload leaked into framing"


@pytest.mark.parametrize("family", FAMILIES)
def test_segments_join_matches_string_render(family):
    """The segment forms must flatten to exactly the string forms."""
    from formats.renderer import join_segments

    r = get_renderer(family)
    assert join_segments(r.render_user_segments("hi")) == r.render_user("hi")
    assert join_segments(
        r.render_assistant_history_segments("ans")
    ) == r.render_assistant_history("ans")
    assert (
        join_segments(r.render_turn_transition_segments()) == r.render_turn_transition()
    )
