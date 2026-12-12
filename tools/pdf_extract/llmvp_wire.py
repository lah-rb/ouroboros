"""LLMVP's GraphQL wire for the host tools that cannot import the agent package: stdlib only.

The OCR tool (this directory, its own venv), the figure reader (tools/fig_review, its own
venv), the caption pass (tools/figtext_caption_vision.py) and the figure digitizer's axis
read (tools/figure_digitizer/graphmeta.py) post to LLMVP through this module, so the vision
request is written once. Each tool puts this directory on sys.path
and imports it as ``llmvp_wire``.

``VISION_MUTATION`` is the agent's own (agent/effects/inference.py VISION_MUTATION): the
selected fields are what LLMVP's VisionCompletionResponse offers, and ``visionModel`` names
the model that answered. A caller declares the effort it expects (0-100, the effort line).
"""

from __future__ import annotations

import json
import socket
import time
import urllib.request

VISION_MUTATION = """
mutation VisionCompletion($request: VisionCompletionRequest!) {
    visionCompletion(request: $request) {
        text
        generatedTokens
        promptTokens
        imageCount
        visionModel
        decodeMs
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

    A GraphQL error is raised as a RuntimeError carrying the server's message verbatim:
    the message IS the verdict ("model 'x' is a local config but is not hot", "unknown
    model 'y'") and callers branch on it. Transport errors propagate as they are.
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
        msg = first.get("message") if isinstance(first, dict) else str(first)
        raise RuntimeError(str(msg or "GraphQL error"))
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
