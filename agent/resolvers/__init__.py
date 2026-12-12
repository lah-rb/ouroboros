"""Resolver dispatch: a step's resolver definition picks its next step.

The one resolver type is "rule" (agent/resolvers/rule.py). Menu turns
route through their own `turn.transitions` in the runtime instead.
"""

from __future__ import annotations

from typing import Any

from agent.resolvers.rule import resolve_rule


class ResolverError(Exception):
    """Raised when a resolver fails to determine a transition."""

    pass


def resolve(
    resolver_def: dict,
    step_output: Any,
    context: dict,
    meta: dict,
) -> str:
    """Return the name of the next step for a resolver definition.

    Args:
        resolver_def: The resolver definition from the step (type, rules).
        step_output: The output from the step's action.
        context: The current context accumulator.
        meta: Flow execution metadata.

    Raises:
        ResolverError: If the resolver type is not "rule".
    """
    resolver_type = resolver_def.get("type")
    if resolver_type != "rule":
        raise ResolverError(
            f"Unknown resolver type: {resolver_type!r}. Available: ['rule']"
        )
    return resolve_rule(resolver_def, step_output, context, meta)
