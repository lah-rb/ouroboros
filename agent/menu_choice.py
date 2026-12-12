"""Menu-choice extraction: the option a model's JSON reply names.

A menu turn (turn_renderer's menu_single / menu_compound) and the chat
boss ask for one JSON object with a "choice" key. extract_choice parses
the reply with parse_llm_json and matches the choice against the valid
option keys (case and separator tolerant). Anything else is rejected
with None: no substring matching, no fuzzy heuristics. The caller's
retry loop and its no-answer route handle a rejection.
"""

from __future__ import annotations


def extract_choice(response: str, valid_options: list[str]) -> str | None:
    """Extract a choice from a model response against known option names.

    JSON-only extraction: parses the response as JSON (with minor repair
    for common LLM quirks like trailing commas or missing quotes), then
    looks for a "choice" key whose value matches a valid option.

    If the model did not produce a valid JSON object with a "choice" key,
    returns None.

    Args:
        response: The model's response text (already FSM-stripped).
        valid_options: List of valid option names/keys.

    Returns:
        The matched option name, or None if no match found.
    """
    if not response or not valid_options:
        return None

    from agent.llm_json import parse_llm_json

    data = parse_llm_json(response)
    if not isinstance(data, dict):
        return None

    choice = data.get("choice")
    if not choice:
        return None

    return _match_option(str(choice), valid_options)


def _match_option(candidate: str, valid_options: list[str]) -> str | None:
    """Try to match a candidate string against valid options.

    Handles case differences and underscore/space/hyphen normalization.
    Normalizes both candidate and option for comparison.
    """
    candidate_clean = candidate.strip().lower()
    # Try raw match first (preserves hyphens, dots, slashes in IDs/paths)
    for opt in valid_options:
        if candidate_clean == opt.lower():
            return opt

    # Normalize separators and try again
    candidate_norm = candidate_clean.replace(" ", "_").replace("-", "_")
    for opt in valid_options:
        opt_norm = opt.lower().replace(" ", "_").replace("-", "_")
        if candidate_norm == opt_norm:
            return opt
        # Also try without separators for "file ops" → "fileops" → "file_ops"
        if candidate_norm.replace("_", "") == opt_norm.replace("_", ""):
            return opt
    return None
