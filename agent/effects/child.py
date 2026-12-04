"""ChildEffects — the effects surface a parallel branch runs behind.

The ownership contract (mission-state study → parallel step, 2026-08-15):
branches are share-nothing workers. They may read everything, do HTTP /
inference / file work, and append through merge-safe paths — but the
mission document has ONE owner, the parent flow. Concretely:

  RAISE   save_mission / push_event / clear_events — whole-document writes.
          Loud and at the offending step: a branch that needs them is a
          design error, not a race to paper over.
  REWRITE push_note → mission_apply([NoteAppendOp]) — the commonest
          child-side mission write, made safe instead of forbidden
          (appends commute; this is exactly what the ops layer is for).
          Intercepted HERE because push_note books load→mutate→save
          internally: delegating it would bypass the save_mission block.
  PASS    mission_apply — typed ops are merge-safe by construction.
  STAMP   emit_trace — every child event carries the branch name.
  DELEGATE everything else, untouched, to the parent effects.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from agent.errors import FlowRuntimeError
from agent.trace import branch_context

logger = logging.getLogger(__name__)

_BLOCKED = ("save_mission", "push_event", "clear_events")

#: HOST-SCOPED reads (symmetric lanes P1, 2026-10-08). These fell through to
#: the parent WITHOUT the lane's domain, so a routed lane's liveness probe,
#: health read, thinking fetch, capacity read and session open all asked the
#: LOCAL server. __getattr__ stamps the lane's domain on them -- only when the
#: parent has the method and its signature takes `domain` (a parent without
#: it is called exactly as before, and a missing method stays missing, so
#: `getattr(effects, name, None)` probes keep their meaning).
_HOST_SCOPED = frozenset({
    "cache_health", "inference_pool_health", "capacity_snapshot", "fetch_thinking",
    "fetch_runaway_capture", "start_inference_session", "purge_inference_snapshot",
})  # fmt: skip

_ACCEPTS_DOMAIN: dict[tuple[type, str], bool] = {}


def _accepts_domain(owner: Any, name: str, method: Any) -> bool:
    key = (type(owner), name)
    if key not in _ACCEPTS_DOMAIN:
        try:
            params = inspect.signature(method).parameters.values()
            _ACCEPTS_DOMAIN[key] = any(
                p.name == "domain" or p.kind is p.VAR_KEYWORD for p in params
            )
        except (TypeError, ValueError):
            _ACCEPTS_DOMAIN[key] = False
    return _ACCEPTS_DOMAIN[key]


#: Names the mission's DEFAULT endpoint explicitly. A lane's domain is stamped
#: only on calls that name none, so a call inside a routed lane that must stay
#: on the default server passes this (the pre-OCR triage's text step: its page
#: read goes to the ocr lane's paddle, its verdict to the local text model).
DEFAULT_DOMAIN = "default"


class ChildEffects:
    """Delegating proxy around the parent effects for one parallel branch."""

    def __init__(self, parent: Any, branch: str, inference_domain: str = ""):
        self._parent = parent
        self._branch = branch
        # Which inference DOMAIN this branch's work runs on. Set by the
        # worker pool from the lane definition, so routing is a property of
        # the LANE rather than of the action: the same curate_drain flow is
        # local on one lane and remote on another, and neither the flow nor
        # the action needs to know which.
        self._inference_domain = inference_domain

    def __getattr__(self, name: str) -> Any:
        if name in _BLOCKED:
            branch = self._branch

            async def _blocked(*_a: Any, **_k: Any) -> Any:
                raise FlowRuntimeError(
                    f"mission ownership: {name}() inside parallel branch "
                    f"{branch!r} — whole-document mission writes are "
                    f"parent-only; use mission_apply with typed ops, or move "
                    f"the write to the parent flow"
                )

            return _blocked
        attr = getattr(self._parent, name)
        domain = self._inference_domain
        if (
            name in _HOST_SCOPED
            and domain
            and callable(attr)
            and _accepts_domain(self._parent, name, attr)
        ):

            async def _stamped(*a: Any, **kw: Any) -> Any:
                if not kw.get("domain"):  # an explicit domain wins
                    kw["domain"] = domain
                return await attr(*a, **kw)

            return _stamped
        return attr

    async def run_inference(
        self,
        prompt: str,
        config_overrides: dict | None = None,
        static_prefix: str | None = None,
        flow_key: str | None = None,
    ):
        """Delegate, stamping this branch's inference domain.

        An explicit `domain` from the caller WINS — a lane default must
        never override a call that deliberately picked a server. Absent
        both, this is byte-for-byte the parent's behaviour.
        """
        if self._inference_domain and not (config_overrides or {}).get("domain"):
            config_overrides = dict(config_overrides or {})
            config_overrides["domain"] = self._inference_domain
        # The PARENT effect records the turn; name the branch it ran for
        # (ChildEffects.emit_trace only stamps events the runtime emits).
        with branch_context(self._branch):
            return await self._parent.run_inference(
                prompt,
                config_overrides,
                static_prefix=static_prefix,
                flow_key=flow_key,
            )

    async def session_inference(
        self,
        session_id: str,
        prompt: str,
        config_overrides: dict | None = None,
    ):
        """Delegate under this branch's name (see run_inference)."""
        with branch_context(self._branch):
            return await self._parent.session_inference(
                session_id, prompt, config_overrides
            )

    async def token_count(
        self, texts: list[str], model: str = "", domain: str = ""
    ) -> list[int]:
        """Delegate, stamping this branch's domain: a routed lane's sizing
        must use ITS server's tokenizer (see LocalEffects.token_count). A
        parent without the ``domain`` keyword is called exactly as before."""
        domain = domain or self._inference_domain
        if not domain:
            return await self._parent.token_count(texts, model)
        try:
            return await self._parent.token_count(texts, model, domain=domain)
        except TypeError:
            return await self._parent.token_count(texts, model)

    async def run_vision(
        self,
        prompt: str,
        image_path: str,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        domain: str = "",
        effort: int | None = None,
    ):
        """Delegate, stamping this branch's domain like run_inference does.

        Without this a routed lane's vision calls fell through __getattr__ to
        the default server (2026-09-29: the ocr lane routed to the 3060 box
        would have hot-loaded paddle on THIS box, the in-process pairing that
        wedges tensor-split muse). An explicit `domain` wins; absent both, the
        parent call is byte-for-byte unchanged.
        """
        kw = dict(model=model, max_tokens=max_tokens, temperature=temperature)
        domain = domain or self._inference_domain
        if domain:
            kw["domain"] = domain
        # A reasoning level (2026-10-03, the table-triage lanes; an `effort`
        # 0-100 since 2026-12-04) passes through only when asked for, so every
        # other caller's call is unchanged. Its absence here made every
        # table_triage round raise TypeError live. `is not None`: 0 is a request.
        if effort is not None:
            kw["effort"] = effort
        return await self._parent.run_vision(prompt, image_path, **kw)

    async def push_note(
        self,
        content: str,
        category: str = "general",
        tags: list[str] | None = None,
        source_flow: str = "unknown",
    ) -> bool:
        """Branch-safe note booking: rewritten as a commutative append op."""
        from agent.persistence.models import NoteAppendOp, NoteRecord

        apply = getattr(self._parent, "mission_apply", None)
        if apply is None:
            logger.warning(
                "branch %r push_note dropped: parent effects has no " "mission_apply",
                self._branch,
            )
            return False
        entry = NoteRecord(
            content=content,
            category=category,
            tags=list(tags or []),
            source_flow=source_flow,
        ).model_dump()
        applied = await apply([NoteAppendOp(entry=entry)])
        return applied is not None

    async def emit_trace(self, event: Any) -> None:
        """Stamp the branch onto the event, then delegate."""
        try:
            event.branch = self._branch
        except Exception:  # noqa: BLE001 — frozen/foreign event shapes
            pass
        await self._parent.emit_trace(event)
