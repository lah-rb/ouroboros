"""A split streamed model's members, seen from the machine that serves it (model.moe_stream_split; core/config.py THE
SPLIT): the boot's preflight, and the live view the engine and health read afterwards.

THE MEMBER DIALS, THIS MACHINE LISTENS (the operator, 2026-12-22). The preflight listens on model.moe_stream_split_listen,
takes a connection from the member's configured address only, and runs the protocol's handshake on it
(inference/split_wire.py) before the model loads, so a member that is absent or does not match costs seconds and not a
model load. A refusal names the check.

THE HANDOVER TO THE LOADER. The streaming tree listens and shakes hands again on a connection of its own, which it
keeps for the run. So the preflight ends its session with BYE and waits for the member to close, and its listener is
gone before the loader binds the same address and port. A member with no connection keeps dialling: refused by the
kernel until the loader listens, then taken. A member that does not close after BYE would answer the loader BUSY or not
dial at all, so that too refuses the boot. Nothing is passed from one connection to the other: a member holds no
session state, and the loader checks everything again.

A MEMBER THAT IS THERE AND NOT READY IS WAITED FOR, up to READY_WAIT_S (the coordinator for the operator, 2026-12-23):
it is loading its experts, or reading the placement's back after a session that moved them, and either ends by itself. It
is present, so the rule that every member must be keeps. Nothing else is waited for: an absent member has its deadline to
dial, and a mismatch does not mend.

`llmvp.py --split-check --config <config>` asks once and says how it stands, without that wait.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from core.config import (
    SPLIT_FIXED_REMEDY,
    SPLIT_FOLLOWS,
    Config,
    Split,
    SplitMember,
)
from inference import gguf_sizes, split_placement, split_wire
from inference.split_wire import Check

log = logging.getLogger("llm-mvp")

#: The most rows an EVAL carries: the tree's version 1 sends one token's row.
MAX_ROWS = 1

#: How long a boot waits for a member that answers NOT_READY. MiMo's member loads its 96 GiB in about 20 s, and reads
#: back a whole moved set in 15.
READY_WAIT_S = 30.0
#: Between two questions to it.
READY_ASK_S = 0.5


class SplitBootRefused(RuntimeError):
    """A split model does not boot. ``check`` is the handshake check that failed, by the protocol's name, whichever
    machine found it; None for what is no check of the protocol's (this machine cannot listen, a placement file that
    does not read, a member that broke the protocol)."""

    def __init__(self, model: str, detail: str, check: Optional[Check] = None) -> None:
        self.check = check
        super().__init__(f"{model}: split boot refused: {detail}")


@dataclass(frozen=True)
class MemberAnswer:
    """One member's READY to the preflight."""

    member: SplitMember
    ready: split_wire.Ready
    dialled_ms: float  # how long this machine listened before the member's dial
    handshake_ms: float

    def line(self) -> str:
        r = self.ready
        return (
            f"split member {self.member.address} READY: {r.experts_resident} experts "
            f"resident, {r.bytes_wired / 2**30:.1f} GiB, build {r.build_id!r}, device "
            f"{r.device!r} (dialled in after {self.dialled_ms:.0f} ms, handshake "
            f"{self.handshake_ms:.1f} ms)"
        )


def bundle_with_the_split(model: Any) -> Any:
    """The process's bundle, which must have the split (capability moe_split, the shim's OURO_CAP_MOE_SPLIT), and, for
    a config whose member's set follows the session (every split that does not state otherwise), that too (moe_split_follow, OURO_CAP_MOE_SPLIT_FOLLOW). Any other
    is refused naming the capability, so a split config never runs unsplit, nor on a fixed set it did not ask for.
    """
    from inference.llama_compat import ouro_module
    from ouro_llama import UnsupportedOption

    bundle = ouro_module().loaded()
    man = getattr(bundle, "manifest", None) or {}
    lacks = (
        f"this process's bundle {getattr(getattr(bundle, 'path', None), 'name', '?')} "
        f"({man.get('tree', '?')} @ {str(man.get('commit', '?'))[:12]}) does not have it"
    )
    if bundle.has("moe_split"):
        if model.split.follow and not bundle.has("moe_split_follow"):
            raise UnsupportedOption(
                f"{model.name}: {SPLIT_FOLLOWS}, which needs a bundle "
                "whose split can move the member's set (capability "
                "moe_split_follow, the shim's OURO_CAP_MOE_SPLIT_FOLLOW), and "
                f"{lacks}. Name a bundle built with it (model.ouro_bundle), or "
                f"{SPLIT_FIXED_REMEDY}"
            )
        return bundle
    raise UnsupportedOption(
        f"{model.name}: model.moe_stream_split {model.moe_stream_split!r} needs a "
        "bundle with the split (capability moe_split, the shim's "
        f"OURO_CAP_MOE_SPLIT), and {lacks}. "
        "A split config never runs unsplit: name a bundle "
        "built with the split (model.ouro_bundle), or serve the base this "
        "config extends"
    )


def _raw(name: str, digest: str) -> bytes:
    kind, _, digits = digest.partition(":")
    try:
        raw = bytes.fromhex(digits)
    except ValueError:
        raw = b""
    if kind != "sha256" or len(raw) != 32:
        raise split_placement.PlacementUnreadable(
            f"the split placement's {name} {digest!r} is not sha256:<64 hex digits>"
        )
    return raw


def _hello(config: Config, split: Split, bundle: Any) -> tuple[split_wire.Hello, int]:
    """What this machine states about itself, each part checked here first, and the experts the placement gives the
    member. Raises SplitBootRefused."""
    model = config.model
    commit, dirty = bundle.split_tree_commit()
    if len(commit) != 40 or dirty:
        why = (
            f"was built from uncommitted changes on {commit}"
            if commit
            else "does not know its streaming tree's commit"
        )
        raise SplitBootRefused(
            model.name,
            f"{Check.TREE_COMMIT.name}: this machine's bundle {why}, so no commit "
            "names it for a member to match: commit the tree and rebuild the bundle",
            Check.TREE_COMMIT,
        )
    try:
        placement = split_placement.read_placement(split.placement)
        placement_hash = _raw("hash", placement.hash)
        fingerprint = _raw("model fingerprint", placement.model_fingerprint)
    except split_placement.PlacementHashWrong as exc:
        raise SplitBootRefused(
            model.name, f"{Check.PLACEMENT_HASH.name}: {exc}", Check.PLACEMENT_HASH
        ) from exc
    except split_placement.PlacementUnreadable as exc:
        raise SplitBootRefused(model.name, str(exc)) from exc
    if placement.mode != split.mode:
        raise SplitBootRefused(
            model.name,
            f"{Check.MODE.name}: the split placement {split.placement} was made for "
            f"{placement.mode!r} and model.moe_stream_split is {split.mode!r}",
            Check.MODE,
        )
    if len(placement.member_experts) != len(split.members):
        raise SplitBootRefused(
            model.name,
            f"the split placement {split.placement} names "
            f"{len(placement.member_experts)} member(s) and "
            f"model.moe_stream_split_members {len(split.members)}",
        )
    try:
        mine = split_placement.model_fingerprint(
            model.path, model.ouro_env.get("LLAMA_MOE_STREAM_PACKED")
        )
    except Exception as exc:  # the reader raises what a damaged file makes it raise
        raise SplitBootRefused(
            model.name, f"cannot fingerprint {model.path}: {exc}"
        ) from exc
    if mine != placement.model_fingerprint:
        raise SplitBootRefused(
            model.name,
            f"{Check.MODEL_FINGERPRINT.name}: the split placement {split.placement} is "
            f"for {placement.model_fingerprint} and this machine's model "
            f"{model.path} is {mine}",
            Check.MODEL_FINGERPRINT,
        )
    if placement.file_experts is None:
        for member in split.members:
            if member.runs_from_a_member_file:
                raise SplitBootRefused(
                    model.name,
                    f"split member {member.address} runs from a member file, "
                    f"{member.model}, and the split placement {split.placement} does "
                    "not say what it holds, so this machine could ask for an expert "
                    "that is not in it: name the placement the file was made for",
                )
    if split.follow:
        if placement.file_experts == placement.member_experts:
            raise SplitBootRefused(
                model.name,
                f"{SPLIT_FOLLOWS}, and by the placement {split.placement} the member's "
                "file holds its set and no other expert, so the set could never move. "
                "Make a file that holds more (placement.py --with-file, a larger "
                f"--file-mib), or {SPLIT_FIXED_REMEDY}",
            )
        _follow_prior(config, split)
    hello = split_wire.Hello(
        tree_commit=bytes.fromhex(commit),
        model_fingerprint=fingerprint,
        placement_hash=placement_hash,
        n_embd=placement.n_embd,
        k_max=placement.n_expert_used,
        max_rows=MAX_ROWS,
        deadline_ms=split.deadline_ms,
        client_id=f"llmvp preflight pid {os.getpid()}",
    )
    return hello, placement.member_experts[0]


def _follow_prior(config: Config, split: Split) -> None:
    """model.moe_stream_split_follow's table in the placement file, held to the expert count of the model's own header
    (the file's own count is outside its hash). Raises SplitBootRefused."""
    model = config.model
    needs = f"{SPLIT_FOLLOWS}, and the placement {split.placement}"
    n_expert = gguf_sizes.header(str(model.path))["expert_count"]
    if not n_expert:
        raise SplitBootRefused(
            model.name, f"{needs}: the model {model.path} states no expert count"
        )
    try:
        split_placement.read_follow_prior(split.placement, int(n_expert))
    except split_placement.FollowPriorInvalid as exc:
        raise SplitBootRefused(
            model.name, f"{needs}: {exc}. Make the table, or {SPLIT_FIXED_REMEDY}"
        ) from exc


def _ready_member(
    split: Split,
    address: str,
    hello: split_wire.Hello,
    experts: int,
    wait_s: float,
) -> tuple[split_wire.MemberSession, float, float]:
    """The member's session once it says READY, with how long it took to dial and to answer (ms). Raises what
    split_wire raises: a NOT_READY of the member's own only after ``wait_s``, with the time waited in its reason.
    """
    began = time.perf_counter()
    waiting = ""
    while True:
        started = time.perf_counter()
        sock = split_wire.accept_from(split.listen, address, wait_ms=split.deadline_ms)
        dialled = time.perf_counter()
        try:
            session = split_wire.attach_on(
                sock, address, hello, expected_resident=experts, spin=False
            )
        except split_wire.SplitRefused as exc:
            # ``expected`` is set where READY counted other experts than the placement's: no wait mends that
            if exc.check is not Check.NOT_READY or exc.expected:
                raise
            waited = time.perf_counter() - began
            if waited + READY_ASK_S > wait_s:
                if not waiting:
                    raise
                raise split_wire.SplitRefused(
                    address,
                    Check.NOT_READY,
                    reason=f"{exc.reason} (waited {waited:.0f} s for it)",
                ) from exc
            if not waiting:
                log.info(
                    "split member %s is not ready: %s. Waiting up to %.0f s",
                    address,
                    exc.reason,
                    wait_s,
                )
            waiting = exc.reason
            time.sleep(READY_ASK_S)
            continue
        if waiting:
            log.info(
                "split member %s is ready after %.1f s (it was: %s)",
                address,
                time.perf_counter() - began,
                waiting,
            )
        return (
            session,
            (dialled - started) * 1e3,
            (time.perf_counter() - dialled) * 1e3,
        )


def preflight(
    config: Config, bundle: Any, *, wait_s: Optional[float] = None
) -> MemberAnswer:
    """Every member of ``config``'s split present and matching, or SplitBootRefused naming what is not (the module
    docstring). A member has the deadline to dial, then the deadline to answer; one that is there and not ready is
    asked again for ``wait_s`` (READY_WAIT_S unless stated)."""
    split = config.model.split
    # one member is what is built (core.config.SPLIT_MEMBERS_BUILT)
    (member,) = split.members
    hello, experts = _hello(config, split, bundle)
    name = config.model.name
    address = str(member.address)
    try:
        here = split_wire.address_towards(address)
        if here != str(split.listen_address):
            # the loader binds the routing table's answer, the member dials the config's
            raise split_wire.CannotListen(
                f"cannot listen on {split.listen} for the split member {address}: "
                f"this machine reaches it from {here}, so the listen address must be "
                f"{here}"
            )
        session, dialled_ms, handshake_ms = _ready_member(
            split, address, hello, experts, READY_WAIT_S if wait_s is None else wait_s
        )
    except split_wire.SplitRefused as exc:
        raise SplitBootRefused(name, str(exc), exc.check) from exc
    except split_wire.ProtocolViolation as exc:
        raise SplitBootRefused(name, f"split member {address}: {exc}") from exc
    except split_wire.CannotListen as exc:
        raise SplitBootRefused(name, str(exc)) from exc
    answer = MemberAnswer(member, session.ready, dialled_ms, handshake_ms)
    if not session.close():
        raise SplitBootRefused(
            name,
            f"split member {address} answered READY and did not close the preflight's "
            f"connection within {split.deadline_ms} ms of BYE, so it would not dial "
            "the loader",
        )
    return answer


#: The report's ``follow`` block as health shows it (dev/moe_stream/split/FOLLOW.md, Health), in its order.
FOLLOW_HEALTH = (
    "every",
    "prior_sha256",
    "sequence",
    "tokens",
    "moved_now",
    "swaps",
    "commits",
    "starts",
    "switches",
    "rewinds",
    "wait_ms_total",
    "wait_ms_max",
    "member_read_ms",
)


class SplitWatch:
    """The live split of a loaded model, for the engine (``lost``, ``why``, ``follow_start``) and health (``health``), from any
    thread. ``detach`` before the model is freed: after it nothing here touches the model.
    """

    def __init__(self, model: Any, split: Split) -> None:
        self._model = model  # ouro_llama's Model
        self._split = split
        self._lock = threading.Lock()

    def detach(self) -> None:
        with self._lock:
            self._model = None

    def lost(self) -> bool:
        with self._lock:
            return self._model is not None and self._model.split_lost()

    def follow_start(self, seq: int) -> None:
        """Sequence ``seq`` has a new owner (BatchedEngine.issue_seat): a member's set that follows the session starts
        from the placement again. Nothing for a fixed set, whose bundle may have no such call.
        """
        if not self._split.follow:
            return
        with self._lock:
            if self._model is not None:
                self._model.split_follow_start(seq)

    def _report(self) -> dict:
        with self._lock:
            return self._model.split_report() if self._model is not None else {}

    def why(self) -> str:
        """The loss in the tree's words: the member, the kind, during what, after how long."""
        failure = self._report().get("failure") or {}
        return failure.get("text") or "a split member was lost (no reason reported)"

    def health(self) -> dict:
        """The split block of the health status. One member is what is built, so the tree's counters are its."""
        r = self._report()
        round_trip = r.get("t_remote_ms") or {}
        (member,) = self._split.members
        follow = None
        if self._split.follow and r:  # nothing is reported once detached
            follow = {key: r["follow"][key] for key in FOLLOW_HEALTH}
        return {
            "follow": follow,
            "mode": self._split.mode,
            "listen": self._split.listen,
            "deadline_ms": self._split.deadline_ms,
            "placement_hash": r.get("placement_hash", ""),
            "members": [
                {
                    "address": str(member.address),
                    "state": r.get("state", "detached"),
                    "failure": (r.get("failure") or {}).get("text"),
                    "round_trip_p50_ms": round_trip.get("p50"),
                    "round_trip_p99_ms": round_trip.get("p99"),
                    "requests": int(r.get("requests", 0)),
                    "timeouts": int(r.get("timeouts", 0)),
                    "near_deadline": int(r.get("near_deadline", 0)),
                    "experts": int(r.get("experts_resident", 0)),
                    "build": r.get("member_build", ""),
                    "device": r.get("member_device", ""),
                }
            ],
        }


def main(argv: Optional[list[str]] = None) -> int:
    """``--split-check``: 0 when every member is present and matches, 1 with the refusal, 2 for a config without a
    split."""
    ap = argparse.ArgumentParser(
        description=(
            "Run a split config's boot preflight alone: listen for its member, shake hands, and say what it "
            "answered. Loads the config's bundle and no model. Not while the split is being served: the "
            "server holds the member. Exits 1 when a member is not there, does not match or is not ready yet: "
            "a boot would wait for the last."
        )
    )
    ap.add_argument("--config", required=True, help="a split config (a configs/ name)")
    args = ap.parse_args(argv)
    from core.config import load_named_config, set_config

    config = load_named_config(args.config)
    split = config.model.split
    if split is None:
        print(f"{args.config} is no split config: model.moe_stream_split is unset")
        return 2
    set_config(config)  # the process's bundle is its model.ouro_bundle
    from ouro_llama import OuroError

    try:
        answer = preflight(config, bundle_with_the_split(config.model), wait_s=0)
    except (SplitBootRefused, OuroError) as exc:
        print(exc)
        return 1
    print(answer.line())
    print(f"split check passed: {split.mode}, placement {split.placement}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
