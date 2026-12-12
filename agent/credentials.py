"""Who the agent and its host tools are to outside services: the API keys, the
contact address and the User-Agent built from it. One resolver each.

A key comes from its environment variable when set, else from its key file in
the home directory (which keeps it out of shell history and harness scripts),
else "" (the service is then called without a key). The contact address
resolves the same way (knob, then file), else a placeholder. Resolved once per
process.

Standard library only (the host tools import it).
"""

from __future__ import annotations

import functools
import logging
import os

from agent.knobs import knob

logger = logging.getLogger(__name__)

#: The key files, home-relative.
S2_KEY_FILE = "~/.s2_key"
CORE_KEY_FILE = "~/.coreacuk_key"
EXA_KEY_FILE = "~/.exa_key"
#: The contact address file, home-relative: one line, the address the
#: scholarly APIs' polite pools see.
CONTACT_FILE = "~/.ouroboros_contact"
#: The contact sent when neither the knob nor the file gives one. Its domain
#: cannot exist, so an API's logs show an unconfigured client, never a guess.
PLACEHOLDER_CONTACT = "ouroboros-agent@invalid.local"


def _from_file(key_file: str) -> str:
    # Sanctioned raw read: a host-level key file OUTSIDE any workspace root --
    # the workspace-scoped effects seam cannot reach it by design.
    try:
        with open(os.path.expanduser(key_file), encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


@functools.cache
def s2_key() -> str:
    """Semantic Scholar: SEMANTIC_SCHOLAR_API_KEY, else ~/.s2_key, else ''.

    The unauthenticated shared pool 429s under contention (31 bounces in
    three discovery cycles, live); a key moves requests to a dedicated
    quota."""
    return os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip() or _from_file(
        S2_KEY_FILE
    )


@functools.cache
def core_key() -> str:
    """CORE: the knob OUROBOROS_CORE_API_KEY, else ~/.coreacuk_key, else ''."""
    return str(knob("OUROBOROS_CORE_API_KEY")) or _from_file(CORE_KEY_FILE)


def exa_key_file() -> str:
    """The Exa key file's path (the Exa MCP server reads it; its absence turns
    web search off)."""
    return os.path.expanduser(EXA_KEY_FILE)


@functools.cache
def contact_email() -> str:
    """The contact address the scholarly APIs see (OpenAlex / Crossref
    `mailto`, Unpaywall `email`, the User-Agent): the knob
    OUROBOROS_CONTACT_EMAIL, else ~/.ouroboros_contact, else
    PLACEHOLDER_CONTACT with one warning per process naming the file."""
    contact = str(knob("OUROBOROS_CONTACT_EMAIL")) or _from_file(CONTACT_FILE)
    if contact:
        return contact
    logger.warning(
        "no contact address: the scholarly APIs see the placeholder %s; write "
        "your address to %s (one line) or set OUROBOROS_CONTACT_EMAIL",
        PLACEHOLDER_CONTACT,
        os.path.expanduser(CONTACT_FILE),
    )
    return PLACEHOLDER_CONTACT


def user_agent() -> str:
    """The one User-Agent the agent and its host tools send on every request
    (API calls, pages, downloads): the project and the contact address, or
    the project alone while only the placeholder contact is available."""
    contact = contact_email()
    if contact == PLACEHOLDER_CONTACT:
        return "Ouroboros-corpus-builder/1.0 (research corpus)"
    return f"Ouroboros-corpus-builder/1.0 (research corpus; mailto:{contact})"
