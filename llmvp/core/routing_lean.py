"""The routing lean of a streamed mixture-of-experts model: what a request may state, who else shares it, and which lean
each cell of the context was written at.

A streamed model (model.moe_stream) keeps some experts on the cards and loads the rest. Under a lean of d the router
favours the experts at hand by d logits: faster, and not the model's exact routing. Until 2026-12-25 the lean was the
config's alone, read once at the load.

A REQUEST STATES ITS OWN (the operator, 2026-12-25: "I think per request is more inline with our current options"), as
it states its effort. Unstated, it takes the config's (model.moe_stream_lean). model.moe_stream_lean_max turns this on
and is the most a request may state: a number of logits, or "resident".

RESIDENT ONLY ("resident", held here as infinity, so it orders above every number): the router chooses among the experts
at hand alone, and nothing is loaded. It is a mode of the loader's (the streaming tree's
llama_moe_stream::resident_only): no finite lean promises it, because the bonus goes on the router's logit, and the gate
behind it flattens a large one. The experts at hand then never change: it goes on with what the text before it loaded.

ONE LEAN A PASS. The lean is a constant of the model's graph, so streams that generate together share it. A request with
another lean waits until they have ended, and nothing that arrives behind it goes ahead of it (BatchedEngine._join,
_drain_waiting). A decode that no request asked for (a head pinned or read, an image installed) runs at the config's
lean while nothing generates, and at the lean in force otherwise.

A SESSION MAY SPAN LEANS (the operator, 2026-12-25: "If it does not harm the session (which I suspect it would not) then
I would allow it"): a change rebuilds nothing, and the cells keep what they were written at. ``CellLeans`` knows which:
health and the token record say it.

This module imports nothing of LLMVP but its errors: the config reads its types from here.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple, Union

from core.errors import LeanRefused

RESIDENT = math.inf
RESIDENT_WORD = "resident"

#: A bundle's capability to change the lean of a loaded model (the shim's OURO_CAP_MOE_STREAM_LEAN).
CAPABILITY = "moe_stream_lean"


def parse_lean(value: Any) -> Optional[float]:
    """A lean as a config, a request or a command line states it: a number of logits, 0 (exact) or more, or "resident".
    None is no statement. Anything else is a ValueError."""
    if value is None:
        return None
    if value == RESIDENT_WORD:
        return RESIDENT
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"a routing lean is a number of logits or {RESIDENT_WORD!r}, got {value!r}"
        )
    if not value >= 0:  # a NaN too
        raise ValueError(f"a routing lean must be 0 or more, got {value!r}")
    return float(value)


def lean_word(lean: Optional[float]) -> Union[None, float, str]:
    """``lean`` as JSON says it: the inverse of parse_lean."""
    return RESIDENT_WORD if lean == RESIDENT else lean


class LeanRun(NamedTuple):
    """So many cells in a row written at one lean; None: not known."""

    tokens: int
    lean: Optional[float]

    def as_dict(self) -> dict:
        return {"tokens": self.tokens, "lean": lean_word(self.lean)}


class CellLeans:
    """The lean every cell of a context was written at, by sequence and position.

    It stands beside the context's own calls (``attach``, as the drafter's mirror does): every decode writes its rows'
    positions at the lean in force, and every copy, cut and shift of a sequence is repeated here. So a head, a snapshot
    or a checkpoint copied onto a seat brings its leans along, whoever copied it. A position written past these calls (an
    image decoded by mtmd's own helper) is not known, and says so."""

    _OPS = (
        "memory_seq_rm",
        "memory_seq_cp",
        "memory_seq_add",
        "memory_seq_keep",
        "memory_clear",
    )

    def __init__(self) -> None:
        self.lean: float = 0.0  # in force: what the next decode writes at
        # health reads from another thread
        self._lock = threading.Lock()
        # seq -> [start, end, lean], in order, apart
        self._runs: Dict[int, List[Tuple[int, float, float]]] = {}

    def attach(self, ctx: Any) -> None:
        """Follow ``ctx`` from here on, a new context: nothing is written yet."""
        with self._lock:
            self._runs.clear()
        decode = ctx.decode

        def decoded(batch: Any) -> int:
            ret = decode(batch)
            if ret == 0:
                self._wrote(batch)
            return ret

        ctx.decode = decoded
        for name in self._OPS:
            op = getattr(ctx, name, None)
            if op is not None:
                setattr(ctx, name, self._followed(op, getattr(self, "_" + name)))

    def _followed(self, op: Any, mirror: Any) -> Any:
        def call(*args: Any) -> Any:
            result = op(*args)
            if result is not False:  # a refused cut cuts nothing
                with self._lock:
                    mirror(*args)
            return result

        return call

    def runs(self, seq: int, tokens: int) -> List[LeanRun]:
        """Positions [0, ``tokens``) of ``seq``, as runs of one lean."""
        out: List[LeanRun] = []

        def add(n: int, lean: Optional[float]) -> None:
            if n > 0 and out and out[-1].lean == lean:
                out[-1] = LeanRun(out[-1].tokens + n, lean)
            elif n > 0:
                out.append(LeanRun(n, lean))

        with self._lock:
            held = list(self._runs.get(int(seq), ()))
        at = 0
        for start, end, lean in held:
            start, end = max(start, at), min(int(tokens), end)
            if end > start:
                add(start - at, None)
                add(int(end) - start, lean)
                at = int(end)
        add(int(tokens) - at, None)
        return out

    # -- the context's calls ----------------------------------------------

    def _wrote(self, batch: Any) -> None:
        pos, n_seq, seqs = batch.rows()
        ends: Dict[int, List[int]] = {}
        for p, n, row in zip(pos, n_seq, seqs):
            for seq in row[: int(n)]:
                span = ends.setdefault(int(seq), [int(p), int(p)])
                span[0], span[1] = min(span[0], int(p)), max(span[1], int(p))
        with self._lock:
            for seq, (first, last) in ends.items():
                self._put(seq, [(first, last + 1, self.lean)])

    def _put(
        self, seq: int, new: Iterable[Tuple[int, float, float]], cut: bool = True
    ) -> None:
        new = list(new)
        if cut:
            for start, end, _ in new:
                self._memory_seq_rm(seq, start, end)
        joined: List[Tuple[int, float, float]] = []
        for start, end, lean in sorted([*self._runs.get(seq, ()), *new]):
            if joined and joined[-1][1] == start and joined[-1][2] == lean:
                joined[-1] = (joined[-1][0], end, lean)
            else:
                joined.append((start, end, lean))
        self._runs[seq] = joined

    @staticmethod
    def _range(p0: int, p1: int) -> Tuple[int, float]:
        return max(0, int(p0)), math.inf if int(p1) < 0 else int(p1)

    def _memory_seq_rm(self, seq: int, p0: int, p1: float) -> None:
        lo, hi = max(0, p0), math.inf if p1 < 0 else p1
        for s in [seq] if seq >= 0 else list(self._runs):
            kept = []
            for start, end, lean in self._runs.get(s, ()):
                kept += [
                    (a, b, lean)
                    for a, b in ((start, min(end, lo)), (max(start, hi), end))
                    if b > a
                ]
            self._runs[s] = kept

    def _memory_seq_cp(self, src: int, dst: int, p0: int, p1: int) -> None:
        lo, hi = self._range(p0, p1)
        self._put(
            dst,
            [
                (max(start, lo), min(end, hi), lean)
                for start, end, lean in self._runs.get(src, ())
                if min(end, hi) > max(start, lo)
            ],
        )

    def _memory_seq_add(self, seq: int, p0: int, p1: int, delta: int) -> None:
        lo, hi = self._range(p0, p1)
        moved = [
            (max(start, lo) + delta, min(end, hi) + delta, lean)
            for start, end, lean in self._runs.get(seq, ())
            if min(end, hi) > max(start, lo)
        ]
        self._memory_seq_rm(seq, lo, hi)
        self._put(seq, moved)

    def _memory_seq_keep(self, seq: int) -> None:
        self._runs = {seq: self._runs.get(seq, [])}

    def _memory_clear(self, *_: Any) -> None:
        self._runs.clear()


class RoutingLean:
    """The lean of one loaded streamed model: the config's, the most a request may state, and the one in force.

    ``model``: ouro_llama's Model. ``can_change``: its bundle has the capability. ``use`` runs on the decode thread,
    between two decodes (or before there is one)."""

    def __init__(
        self,
        name: str,
        model: Any,
        config: Optional[float],
        maximum: Optional[float],
        can_change: bool,
    ) -> None:
        self.name = name
        self.config = config or 0.0
        self.maximum = maximum
        self.can_change = can_change
        self.changes = 0
        self.cells = CellLeans()
        self.cells.lean = self.config  # the load took it from the environment
        self._lock = threading.Lock()
        self._model = model

    def detach(self) -> None:
        """Before the model is freed: health reads it from another thread."""
        with self._lock:
            self._model = None

    @property
    def now(self) -> float:
        return self.cells.lean

    def resolve(self, asked: Optional[float]) -> float:
        """The lean a request is served at, or LeanRefused."""
        if asked is None or asked == self.config:
            return self.config
        said = f"{self.name}: the request asks for a routing lean of {lean_word(asked)}"
        if self.maximum is None:
            raise LeanRefused(
                f"{said}, and this config serves {lean_word(self.config)} alone: "
                "model.moe_stream_lean_max states what a request may ask for, and "
                "needs a bundle that can change the lean of a loaded model "
                f"(capability {CAPABILITY}; this one {'has' if self.can_change else 'lacks'} it)"
            )
        if asked > self.maximum:
            raise LeanRefused(
                f"{said}, above model.moe_stream_lean_max {lean_word(self.maximum)}"
            )
        return asked

    def use(self, lean: float) -> None:
        """Decode at ``lean`` from here on."""
        if lean == self.now:
            return
        self._model.moe_stream_set_lean(lean)
        self.cells.lean = lean
        self.changes += 1

    def counters(self) -> dict:
        with self._lock:
            if self._model is None or not self.can_change:
                return {}
            return self._model.moe_stream_counters()

    def health(self) -> dict:
        """What is in force, for the health status; the seats' cells are the engine's to add (its seats)."""
        c = self.counters()
        return {
            "now": self.now,
            "config": self.config,
            "maximum": self.maximum,
            "changes": self.changes,
            # experts loaded since the model was: a layer's own (one made ahead and then asked for counts once), those
            # made ahead, and the waves'
            "loads": (
                c["misses"] - c["ahead_used"] + c["ahead"] + c["preloads"]
                if c
                else None
            ),
            "favours_member": c.get("lean_favours_member"),
        }


def refuse_a_bundle_that_cannot(
    name: str, lean: Optional[float], maximum: Optional[float], bundle: Any
) -> None:
    """A config whose requests may state a lean, or that is served resident only, needs a bundle that can: refused at
    boot, by name, before the weights load. (An older loader reads "inf" as a number and routes by NaNs.)
    """
    why = (
        f"model.moe_stream_lean_max {lean_word(maximum)}"
        if maximum is not None
        else f"model.moe_stream_lean {lean_word(lean)}" if lean == RESIDENT else None
    )
    if why is None or bundle.has(CAPABILITY):
        return
    from ouro_llama import UnsupportedOption

    man = getattr(bundle, "manifest", None) or {}
    raise UnsupportedOption(
        f"{name}: {why} needs a bundle that can change the lean of a loaded model "
        f"(capability {CAPABILITY}, the shim's OURO_CAP_MOE_STREAM_LEAN), and this "
        f"process's bundle {getattr(getattr(bundle, 'path', None), 'name', '?')} "
        f"({man.get('tree', '?')} @ {str(man.get('commit', '?'))[:12]}) does not have "
        "it. Name one built with it (model.ouro_bundle), or leave the key out"
    )
