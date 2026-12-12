"""A GraphQL error that quotes the request value (graphql-core's variable-coercion
message) must not carry a whole prompt or image into the logs and results."""

from agent.effects.inference import _join_errors


def test_a_short_message_is_kept_whole():
    assert _join_errors([{"message": "engine shut down"}]) == "engine shut down"


def test_an_echoed_request_value_is_cut_but_both_ends_survive():
    image = "iVBORw0KGgo" + "A" * 200_000
    msg = (
        "Variable '$input' got invalid value {'prompt': 'x', 'image': '"
        + image
        + "'}; Field 'effortPoint' is not defined by type 'VisionInput'."
    )
    out = _join_errors([{"message": msg}])
    assert len(out) < 700
    assert out.startswith("Variable '$input' got invalid value")
    assert out.endswith("Field 'effortPoint' is not defined by type 'VisionInput'.")
    assert "chars cut" in out


def test_every_message_of_several_is_bounded():
    out = _join_errors([{"message": "a" * 5000}, {"message": "short"}])
    assert out.endswith("; short")
    assert len(out) < 700
