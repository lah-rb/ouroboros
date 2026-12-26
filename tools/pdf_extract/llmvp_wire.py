"""LLMVP's GraphQL wire for the host tools that cannot import the agent package: stdlib only.

The OCR tool (this directory, its own venv), the figure reader (tools/fig_review, its own
venv), the caption pass (tools/figtext_caption_vision.py) and the figure digitizer's axis
read (tools/figure_digitizer/graphmeta.py) post to LLMVP through this module, so the vision
request and the server's base URL (``llmvp_base``) are written once. Each tool puts this directory on sys.path
and imports it as ``llmvp_wire``.

``VISION_MUTATION`` is also the agent's (agent/effects/inference.py loads this file by path
for it): the selected fields are what LLMVP's VisionCompletionResponse offers, and
``visionModel`` names the model that answered. A caller declares the effort it expects (0-100, the effort line).

A GraphQL error is raised as ``LLMVPError``: the server's message, and the ``code`` (with
its numbers) LLMVP sends in the error's ``extensions`` (llmvp/core/errors.py). A tool
decides on the code, never on the message; ``wire_fault`` is the shared test for "the
wire or the server failed, not the request".
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

#: The repository root, so a tool in its own venv reads its knobs from the one
#: registry (agent/knobs.py, standard library only).
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.append(_REPO)
from agent.knobs import knob  # noqa: E402


def llmvp_base() -> str:
    """The base URL (scheme://host:port) of the LLMVP server the host tools call:
    the machine knob OUROBOROS_LLMVP_URL."""
    return str(knob("OUROBOROS_LLMVP_URL")).rstrip("/")


#: LLMVP's codes for a refusal that names the server's state, not the request: no free
#: seat, a fault a retry may cure (an engine stall or rebuild, a model swap), a model it
#: does not serve now, a model a deliberate unloadModel took down (MODEL_UNLOADED,
#: 2026-12-21: never loaded back by a tool), a session it does not hold. The agent's
#: FailureKind.server_side (agent/effects/protocol.py) is the same set.
SERVER_SIDE_CODES = frozenset(
    {"BUSY", "RETRIABLE", "MODEL_NOT_LOADED", "MODEL_UNLOADED", "SESSION_GONE"}
)
#: LLMVP's other codes: a refusal of the request itself. Every code LLMVP sends is in
#: exactly one of the two sets (tests/test_llmvp_code_readers.py), so a new code is
#: placed here or above, never read by default.
REQUEST_SIDE_CODES = frozenset(
    {"OVERSIZE", "DEGENERATE", "IMAGE_REFUSED", "LEAN_REFUSED"}
)


class LLMVPError(RuntimeError):
    """A GraphQL error from LLMVP: its message, and ``code`` and ``extensions`` (the
    numbers beside the code; ``code`` "" when the server sent none)."""

    def __init__(self, message: str, extensions: dict | None = None) -> None:
        super().__init__(message)
        self.extensions = dict(extensions) if isinstance(extensions, dict) else {}
        self.code = str(self.extensions.get("code") or "")


#: A registry entry's residency as LLMVP's models query gives it (llmvp/core/
#: resident_models.py STATES, the source; tests/test_llmvp_code_readers.py keeps the two
#: equal): the primary, a hot secondary, a secondary a deliberate unloadModel took down
#: (2026-12-22), any other config.
MODEL_STATES = ("active", "hot", "unloaded", "cold")
MODELS_QUERY = "{ models { name state } }"


class UnloadedOnPurpose(RuntimeError):
    """``model`` was unloaded on purpose (unloadModel) and no loadModel has named it
    since: a client that loads models on its own initiative must not load it back
    (2026-12-22). The server's state, not the request's fault (wire_fault)."""

    def __init__(self, model: str) -> None:
        super().__init__(f"{model} was unloaded on purpose; loadModel it to resume")
        self.model = model


def servable_action(model: str, states: dict) -> str:
    """What a client that makes ``model`` servable ON ITS OWN INITIATIVE does, from the
    models query's ``{name: state}``: "ready" (active or hot) or "load" (cold). Raises
    UnloadedOnPurpose for an unloaded model, KeyError for a name the registry lacks,
    ValueError for a state not in MODEL_STATES. The one rule for every such client: the
    OCR batch's preflight and the recognizer's reload (tools/pdf_extract/extract_batch.py),
    ocr_loops' reader (agent/actions/ocr_loop_actions.py) and the fleet's swaps
    (agent/scheduler/fleet_supervisor.py)."""
    if model not in states:
        known = ", ".join(sorted(states)) or "(none)"
        raise KeyError(f"unknown model {model!r}; registry has: {known}")
    state = states[model]
    if state in ("active", "hot"):
        return "ready"
    if state == "unloaded":
        raise UnloadedOnPurpose(model)
    if state == "cold":
        return "load"
    raise ValueError(f"{model!r} is in a state LLMVP does not send: {state!r}")


def wire_fault(exc: BaseException) -> bool:
    """The wire or the server failed, not the request: a connection refused, reset, lost
    or timed out, an HTTP 5xx, an LLMVP refusal whose code names the server's state, or a
    model unloaded on purpose.
    """
    if isinstance(exc, UnloadedOnPurpose):
        return True
    if isinstance(exc, LLMVPError):
        return exc.code in SERVER_SIDE_CODES
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    return isinstance(
        exc,
        (
            ConnectionError,
            TimeoutError,
            urllib.error.URLError,
            http.client.HTTPException,
        ),
    )


VISION_MUTATION = """
mutation VisionCompletion($request: VisionCompletionRequest!) {
    visionCompletion(request: $request) {
        text
        generatedTokens
        promptTokens
        imageCount
        visionModel
        decodeMs
        lean
        tokenRecord { path sha256 tokens }
        noTokenRecord
    }
}
"""


def graphql_url(base_url: str) -> str:
    """The GraphQL endpoint of a server's base URL (scheme://host:port)."""
    return f"{base_url.rstrip('/')}/graphql"


def post_graphql(
    url: str, query: str, variables: dict | None = None, timeout: float = 30.0
) -> dict:
    """One GraphQL POST to the endpoint ``url``; returns the response's `data` object.

    A GraphQL error is raised as LLMVPError (the first error's message and extensions).
    Transport errors propagate as they are.
    """
    body: dict = {"query": query}
    if variables is not None:
        body["variables"] = variables
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    errors = out.get("errors") if isinstance(out, dict) else None
    if errors:
        first = errors[0] if isinstance(errors, list) and errors else errors
        if isinstance(first, dict):
            raise LLMVPError(
                str(first.get("message") or "GraphQL error"), first.get("extensions")
            )
        raise LLMVPError(str(first or "GraphQL error"))
    return (out.get("data") or {}) if isinstance(out, dict) else {}


def vision_completion(
    url: str, request: dict, *, effort: int | None, timeout: float
) -> dict:
    """One `visionCompletion` at the endpoint ``url``; returns the visionCompletion object.

    ``request`` is a VisionCompletionRequest (prompt, images, maxTokens, temperature, model
    when given); ``effort``, when given, is sent with it. Errors as post_graphql.
    """
    if effort is not None:
        request = {**request, "effort": effort}
    data = post_graphql(url, VISION_MUTATION, {"request": request}, timeout)
    return data.get("visionCompletion") or {}


def free_port() -> int:
    """A free local TCP port for a server this tool spawns."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_health(port: int, timeout: float) -> bool:
    """Readiness of a SPAWNED server (llama-server / mlx_vlm.server) on its /health route.

    Not for LLMVP: its health is on GraphQL (`{ health { status } }`) and /health is a 404.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
            return True
        except Exception:
            time.sleep(2)
    return False
