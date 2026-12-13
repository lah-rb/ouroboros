"""Fields whose value never varied are not in the schema: decodeMode (health
and capacity: always "batched"), flowFallbacks (always 0), turnCommitted (a
session turn's: always true), instanceIndex (a new session's: always 0),
activeInstances and jitEnabled (both API faces: 1 and false).

A client from another commit that still names one is refused by GraphQL's
own validation, before anything runs: the loud failure, never a misread.
"""

from __future__ import annotations

import pytest

REMOVED = [
    ("{ health { status decodeMode } }", "decodeMode", "HealthStatus"),
    ("{ health { capacity { decodeMode } } }", "decodeMode", "Capacity"),
    ("{ health { status flowFallbacks } }", "flowFallbacks", "HealthStatus"),
    ("{ health { status activeInstances } }", "activeInstances", "HealthStatus"),
    ("{ health { status jitEnabled } }", "jitEnabled", "HealthStatus"),
    (
        '{ sessionCompletion(request: {sessionId: "s", prompt: "p"})'
        " { text turnCommitted } }",
        "turnCommitted",
        "CompletionResponse",
    ),
    (
        "mutation { startSession { sessionId instanceIndex } }",
        "instanceIndex",
        "SessionInfoGQL",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("query, field, type_name", REMOVED, ids=lambda v: v)
async def test_a_query_naming_a_removed_field_is_refused(
    installed_config, query, field, type_name
):
    import api.graphql_api as gql

    result = await gql.schema.execute(query)
    assert result.data is None
    refusal = f"Cannot query field '{field}' on type '{type_name}'."
    assert any(e.message.startswith(refusal) for e in result.errors or ())
