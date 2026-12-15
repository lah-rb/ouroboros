"""Multiple local models HOT and addressable at once (Phase 2b, un-parked).

WHY THIS EXISTS NOW, AND WHY IT DID NOT BEFORE.

MULTI_MODEL_PLAN.md parked local co-residency on the P0.b verdict of
2026-07-16: two models decoding in one process produced concurrent wall ==
solo SUM (Metal serialized the kernels) plus one greedy divergence, so the
plan concluded "true parallelism = cross-process" and shipped the
``openai_compat`` adapter as the escape hatch.

Both halves of that verdict were re-measured on 2026-08-13 against the
current build (b10243) and BOTH fell:

  * The divergence was a PROBE ARTIFACT. ``generate_stream_sync`` runs
    ``Llama.generate(reset=False)`` by design, and the probe reused one
    instance across every arm without restoring it, so dynamic context
    accumulated and the same prompt decoded at a different depth picked
    differently. With a per-decode restore the divergence vanishes
    entirely and serialization tightens from a 0.20-1.09 scatter to
    0.61-0.62. Nothing was ever corrupted by concurrency.
  * Topology is NOT the variable. Same pair, same questions, same arm
    protocol: in-process 0.619, cross-process 0.575 — a gap of 0.044, and
    the probe biases AGAINST cross-process. Two models in one process cost
    essentially nothing versus two processes.

  (serialization = (t_concurrent - max(legs)) / (sum(legs) - max(legs));
   0.0 = free overlap, 1.0 = fully serialized.)

So this module ships WITHOUT the global cross-backend decode lock Phase 2
settled on. That lock existed to contain a hazard that does not exist. The
evidence (measured 2026-08-13) is in dev/PARALLEL_LANES_2026-08-13.md §7d;
measure the same before re-adding one.

WHAT ACTUALLY GOVERNS THROUGHPUT is the pair of WORKLOAD SHAPES, not the
process boundary. Measured the same day: OCR (compute-bound) against text
decode (bandwidth-bound) overlaps at 0.342, two text decoders at ~0.6, two
prefill-heavy tenants at 0.524. Complementary shapes interleave; identical
ones contend. A scheduler above this module should pair on that basis.

WHAT THIS MODULE OWNS. Secondary models only. The PRIMARY stays exactly
where it was — ``factory._backend_instance``, reached by ``get_backend()``
— because the swap machinery, the drain lifecycle and the session manager
are all built on that single reference, and moving it would rewrite
``swapModel`` for no benefit. This registry sits BESIDE it.

THE MEMORY GOVERNOR IS THE LOAD-BEARING PART. Three hard reboots
(2026-07-24) came from allocating KV that could not fit, and P0.a added the
rule that makes the arithmetic honest: a hot model stays FULLY wired until
explicitly unloaded — gpt-oss did not idle-unwire across 15+ quiet minutes,
so "it will shrink when idle" is not an assumption admission may make.
Every resident entry is therefore counted at full weight + full KV.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

log = logging.getLogger("llm-mvp")

# Headroom the governor never spends on UNIFIED memory. The OS, the page cache
# and every non-LLMVP process live in the same pool; a governor that admits
# right up to the iogpu limit hands the machine a hard reboot rather than a
# refusal. Apple's own guidance for recommendedMaxWorkingSetSize is to leave
# 8-16 GB, and three hard reboots (2026-07-24) are why this is 8 and not 4.
HEADROOM_BYTES = 8 * 1024**3

# Headroom on a DISCRETE card, where VRAM is the GPU's alone. Nothing else on
# the machine competes for it, so the reserve only has to cover allocator
# fragmentation and the compute buffers ggml sizes after admission. Applying
# the unified figure here would sterilise 8 of the 3060's 12 GB — the reserve
# would be larger than most of what we want to put on it.
DISCRETE_HEADROOM_BYTES = 1 * 1024**3

# Fallback when sysctl cannot be read. This machine runs
# iogpu.wired_limit_mb=116000; the fallback is deliberately the same number
# so a sysctl failure does not silently widen the budget.
DEFAULT_WIRED_LIMIT_BYTES = 116_000 * 1024**2

# Sentinel device for anything held in host RAM rather than on a card, so a
# CPU-offloaded projector is still PRICED without being charged against a
# GPU's budget. Never an index into gpu_devices().
_CPU_DEVICE = -1

# The image encoder's compute buffer for a model whose config declares no
# measured vision_first_request_bytes: what its first vision request allocates
# on the projector's device beyond the projector and vision contexts the formula
# prices. Muse's encoder took 1,256 MiB for a 3,185-token figure (2026-12-12,
# ~/tmp/editing_pass/gpu/layer); this is that, rounded up. A guess for
# any other model, which is why a measured figure in the config replaces it.
UNMEASURED_ENCODER_BYTES = 1536 * 1024**2


def wired_limit_bytes() -> int:
    """The GPU wired ceiling, from sysctl, else the documented default."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        mb = int((out.stdout or "").strip())
        if mb > 0:
            return mb * 1024**2
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    log.warning(
        "resident: could not read iogpu.wired_limit_mb — assuming %d MB",
        DEFAULT_WIRED_LIMIT_BYTES // 1024**2,
    )
    return DEFAULT_WIRED_LIMIT_BYTES


def is_unified_memory() -> bool:
    """One pool shared with the whole machine, rather than private VRAM.

    Decides which headroom applies and whether the sysctl ceiling is
    meaningful. Apple silicon is the only unified target we run on; a
    discrete card's VRAM belongs to the GPU alone.
    """
    return sys.platform == "darwin"


def gpu_devices() -> list[dict]:
    """Every GPU ggml can see, in ``main_gpu`` order, with its memory now:
    the loaded bundle's enumeration (ouro_llama Bundle.gpu_devices). By type,
    not by name, so Metal, CUDA, ROCm and Vulkan read alike; the list is what
    llama.cpp's ``main_gpu`` indexes — a config saying ``main_gpu: 1`` means
    the second GPU, not the second ggml device (the CPU device is in ggml's
    table too).

    Empty when the bundle cannot enumerate, which callers must read as
    "cannot size devices" and fall back, never as "no memory".
    """
    try:
        from inference.llama_compat import ouro_module

        return ouro_module().loaded().gpu_devices()
    except Exception as exc:  # noqa: BLE001 — any failure means "cannot size"
        log.warning("resident: could not enumerate ggml devices (%s)", exc)
        return []


def machine_report() -> dict:
    """The machine this server serves on: its host name, whether its memory is
    unified, the host's memory, and every GPU ggml sees (gpu_devices: name,
    product, memory).

    For the record, not for sizing (2026-12-15): a tier arm runs for a fixed
    wall, so the machine decides how much work a model gets done, and each
    arm's result names the machine its server reported (TIER_RUBRIC v2 §2).
    The SERVER is asked because it sees the cards it was given (a card hidden
    by CUDA_VISIBLE_DEVICES or dropped by the driver is not in its table), so
    the rig with one 3090 reads differently from the rig with two. An empty
    GPU table means "could not enumerate", never "no GPU"."""
    import socket

    import psutil

    return {
        "host": socket.gethostname(),
        "unified_memory": is_unified_memory(),
        "host_memory_bytes": int(psutil.virtual_memory().total),
        "gpus": gpu_devices(),
    }


def headroom_bytes(device: int = 0) -> int:
    """Memory the governor refuses to spend on ``device``.

    Unified and discrete are different physics, not different tunings of one
    number. On unified memory the reserve protects the OS and every other
    process sharing the pool, and over-admitting reboots the machine. On a
    discrete card nothing else is in the pool, so the reserve only covers
    fragmentation and the compute buffers ggml sizes after admission.
    """
    return HEADROOM_BYTES if is_unified_memory() else DISCRETE_HEADROOM_BYTES


def device_capacity_bytes(device: int = 0) -> int:
    """Total memory of ``device``, before headroom.

    TOTAL, not free, because the caller tracks what it has already admitted —
    charging against free memory would count the resident primary twice.

    ON METAL THIS IS THE SAME CEILING THE SYSCTL REPORTS. ggml's Metal device
    reports recommendedMaxWorkingSetSize, and that value is itself raised by
    iogpu.wired_limit_mb — so switching to the device API is not a widening of
    the M1's budget. The sysctl is kept as a clamp because Apple documents
    recommendedMaxWorkingSetSize as "an approximation ... without affecting
    runtime performance" rather than a hard ceiling, and the lower of the two
    is the honest number.
    """
    devices = gpu_devices()
    if not devices:
        # No GPU table: the pre-2026-08 behaviour, one pool sized by sysctl.
        return wired_limit_bytes()
    idx = min(max(int(device), 0), len(devices) - 1)
    total = devices[idx]["total_bytes"]
    if is_unified_memory():
        return min(total, wired_limit_bytes())
    return total


def model_device(config: Any) -> int:
    """The GPU this config's weights and KV land on when it is pinned to one
    device (``main_gpu``)."""
    return config.model.main_gpu


def split_shares(config: Any) -> Optional[dict]:
    """``{device: fraction}`` for a model spread over several cards, else None
    (on one device: ``model_device``).

    Spread: ``split_mode`` layer (the schema's default, llama.cpp's own) or
    tensor, on a host with more than one GPU. On one device: split_mode none,
    or a host with at most one GPU visible, where every split mode places the
    whole model on that GPU (with none visible, in the one pool the governor
    then sizes: device_capacity_bytes).

    The fractions are ``tensor_split`` normalised. Without one, llama.cpp
    splits in proportion to each card's free memory at load, which is not
    knowable in advance; total capacity stands in for it (equal cards split
    evenly either way).
    """
    if config.model.split_mode == "none":
        return None
    devices = gpu_devices()
    if len(devices) <= 1:
        return None
    ts = config.model.tensor_split
    if ts:
        weights = [float(x) for x in ts]
    else:
        weights = [float(d["total_bytes"]) for d in devices]
    total = sum(weights)
    if total <= 0:
        raise ValueError(f"{config.model.name}: tensor_split {ts!r} sums to zero")
    return {i: w / total for i, w in enumerate(weights) if w > 0}


def footprint_by_device(config: Any) -> dict:
    """Bytes this config will claim, keyed by the device that actually pays:
    what loading it allocates and what its vision paths allocate, as priced
    (_priced_by_device).

    Weights and KV follow ``main_gpu`` — or, for a model split over several
    cards (``split_mode`` layer / tensor), spread in ``split_shares``
    proportions. THE PROJECTOR DOES NOT, and that split is the whole reason
    this returns a mapping instead of a number.

    THE SPLIT CASE IS HOW THE PRIMARY IS PRICED on the two-3090 host
    (2026-09-29: muse runs tensor-split over both cards). Charging a split
    primary to main_gpu put all ~34 GB of muse on CUDA0 and next to nothing
    on CUDA1, so admission refused paddle on the card that had room and
    would have admitted it on the one that was full.

    ``_create_vision_instance`` builds its context from the primary's model
    (placed correctly), but the projector goes where mtmd puts it: the device
    ``vision_projector_device`` names (the shim's mtmd "device" option), else
    mtmd's default, the first GPU (device 0), whatever main_gpu says. Charging
    the projector to the model's device would under-count the device it
    really lands on by exactly the amount that will fail to allocate there.
    Live: paddle pinned to CUDA1 was admitted against a budget that never saw
    its 840.90 MiB projector, which then tried to land on CUDA0 beside muse
    and killed the server with cudaMalloc OOM. projector_device() resolves
    where it will really go.

    On a single-GPU host every term keys to 0 and this is the old arithmetic.
    """
    load, vision = _priced_by_device(config)
    return _merge_devices(load, *vision.values())


@dataclass(frozen=True)
class VisionCopies:
    """The vision copies a config builds, counted where each is made.

    ``at_load``: projector copies made while loading: the head-image encoder
    (knowledge.images; backend ``_head_image_encoder``), kept for re-pins. It
    is not one of the pool's: its image budget is knowledge.image_max_tokens.
    ``lazy``: projector copies the first vision request makes: the model's
    one encoder pool (``vision_encoders`` copies; backend ``vision_encoders``),
    which the private contexts and batched vision share.
    ``contexts``: the private vision contexts, ``vision_n_ctx`` cells of KV
    each (backend ``_build_vision_pool`` builds them all at the first private
    request).

    Worst case on purpose, because an under-count is what fails: a primary
    with ``vision_batched`` builds the private contexts as well once an
    install fails or every seat is busy, or whenever it serves as a secondary
    (batched vision is the primary's only). Every split mode builds them.

    Not counted, because nothing on disk says how big they are: the encoders'
    compute buffers (UNMEASURED_ENCODER_BYTES each stands in for them in the
    measured check, need_by_device)."""

    at_load: int
    lazy: int
    contexts: int


def vision_copies(config: Any) -> VisionCopies:
    """What ``config``'s vision path builds (VisionCopies); none without a
    projector."""
    mcfg = config.model
    if not mcfg.mmproj_path:
        return VisionCopies(at_load=0, lazy=0, contexts=0)
    return VisionCopies(
        at_load=1 if config.knowledge.images else 0,
        lazy=mcfg.vision_encoders,
        contexts=mcfg.vision_pool_size,
    )


@dataclass(frozen=True)
class VisionCost:
    """Bytes of every vision copy ``config`` builds (vision_copies), by when
    it is made: projector copies (the projector file's size each, on the
    projector's device) and the private contexts' KV (where the weights are).
    THE one price of the vision path: the memory governor places it per
    device (_priced_by_device), the backend's KV preflight takes the total."""

    projector_at_load: int
    projector_lazy: int
    contexts_lazy: int

    @property
    def total(self) -> int:
        return self.projector_at_load + self.projector_lazy + self.contexts_lazy


def vision_cost(config: Any, per_tok: int) -> VisionCost:
    """The vision path's price for ``config`` at ``per_tok`` bytes of KV a
    token (the text context's figure: a vision context is built on the same
    model). An unreadable projector is not counted (a warning; its load fails
    anyway)."""
    copies = vision_copies(config)
    projector = 0
    if copies.at_load or copies.lazy:
        try:
            projector = os.path.getsize(str(config.model.mmproj_path))
        except OSError:
            log.warning(
                "resident: mmproj %s unreadable — not counted",
                config.model.mmproj_path,
            )
    return VisionCost(
        projector_at_load=projector * copies.at_load,
        projector_lazy=projector * copies.lazy,
        contexts_lazy=int(per_tok) * config.model.vision_n_ctx * copies.contexts,
    )


def _charge(by_dev: dict, device: int, amount: int) -> None:
    if amount:
        by_dev[device] = by_dev.get(device, 0) + int(amount)


def _place(config: Any, by_dev: dict, amount: int) -> None:
    """Weights and KV: the pinned card (model_device), or every card of a split
    in split_shares proportions (the remainder to the last card)."""
    shares = split_shares(config)
    if not shares:
        _charge(by_dev, model_device(config), amount)
        return
    items = sorted(shares.items())
    left = int(amount)
    for i, (d, frac) in enumerate(items):
        part = left if i == len(items) - 1 else int(amount * frac)
        _charge(by_dev, d, part)
        left -= part


def _priced_by_device(config: Any) -> tuple[dict, dict]:
    """(what loading ``config`` allocates, keyed by device; what the first
    request on each of its vision paths allocates, ``{path: {device:
    bytes}}``), as priced: weights + text KV + the projector copies made at
    load; the encoder pool's projector copies on the first path the model
    serves (a request tries it first, and either path's first request builds
    the pool) and the private vision contexts on the private path
    (vision_cost). The second is empty for a model without a projector. See
    footprint_by_device for where each term is charged."""
    from inference import gguf_sizes

    mcfg = config.model
    load: dict = {}
    vision: dict = {}

    # probe_verified_weights_bytes, when the config declares it, is a MEASURED
    # figure and beats the file-size upper bound.
    verified = mcfg.probe_verified_weights_bytes
    if verified:
        _place(config, load, int(verified))
    else:
        try:
            _place(config, load, gguf_sizes.weights_bytes_total(str(mcfg.path)))
        except OSError as exc:
            raise ValueError(f"cannot size weights at {mcfg.path}: {exc}") from exc

    from core.context_probe import kv_bytes_per_token

    try:
        # kv_bytes_per_token_measured is the config schema's MEASURED figure
        # (the context probe and the backend's KV guard read it). This read
        # `probe_verified_kv_bytes_per_token`, which is no config field and in
        # no config, so every model was priced by the full-size header formula:
        # gemma-4-12b-3060 (sliding-window layers, measured 26,624 B/token) came
        # out at 42.5 GB on a 12 GB card, and the governor refused a 2.3 GB
        # secondary beside it (2026-10-16).
        per_tok = kv_bytes_per_token(str(mcfg.path), mcfg.kv_bytes_per_token_measured)
    except Exception as exc:  # noqa: BLE001 — header shapes vary by arch
        raise ValueError(
            f"cannot compute KV geometry for {mcfg.name}: {exc} — "
            "declare kv_bytes_per_token_measured or run --probe-context"
        ) from exc
    _place(config, load, per_tok * int(mcfg.n_ctx))

    # The projector is counted SEPARATELY from the weights on purpose:
    # weights_bytes_total deliberately excludes a sibling mmproj-*.gguf, and
    # probe_verified_weights_bytes was measured without it too. Each copy is
    # charged to the device the projector will actually land on (see
    # projector_device and footprint_by_device). THE VISION CONTEXTS ARE REAL
    # KV and are priced too — paddle at vision_n_ctx 32768 x 4 is 2.25 GB,
    # larger than its weights and projector combined — whether or not vision
    # has been used yet: the pool is built on first request and never
    # released, so "not yet allocated" is a timing detail, not a saving. They
    # follow the weights (main_gpu, or the split): they are built from the
    # primary's model with ordinary context params, and only the mtmd
    # projector escapes placement.
    paths = mcfg.vision_paths
    if paths:
        cost = vision_cost(config, per_tok)
        where = projector_device(config)
        _charge(load, where, cost.projector_at_load)
        vision = {path: {} for path in paths}
        _charge(vision[paths[0]], where, cost.projector_lazy)
        _place(config, vision["private"], cost.contexts_lazy)
    return load, vision


def first_vision_by_device(config: Any, paths: Optional[Iterable] = None) -> dict:
    """What the first request on each of ``paths`` allocates, summed, keyed by
    device; ``paths`` None: every vision path the model serves
    (ModelConfig.vision_paths). A path's figure is the config's measured
    ``vision_first_request_bytes[path]``, else its price (_priced_by_device)
    plus, on the first path the model serves, UNMEASURED_ENCODER_BYTES for
    each encoder of the pool on the projector's device (host RAM for a CPU
    projector: no card charge). Empty for a model without a projector. Lazy
    memory: a device's free memory shows none of it until that path's first
    request has run."""
    served = config.model.vision_paths
    paths = served if paths is None else tuple(paths)
    measured = config.model.vision_first_request_bytes or {}
    parts = [measured[path] for path in paths if path in measured]
    priced = [path for path in paths if path not in measured]
    if priced:
        _, vision = _priced_by_device(config)
        encoders = _unmeasured_encoders(config, vision_copies(config).lazy)
        parts += [vision[path] for path in priced]
        if served[0] in priced:
            parts.append(encoders)
    return _merge_devices(*parts)


def _unmeasured_encoders(config: Any, copies: int) -> dict:
    """UNMEASURED_ENCODER_BYTES for each of ``copies`` encoders, on the
    projector's device; nothing for a CPU projector (its encoder runs in host
    RAM). The allowance is the one measured on muse's encoder (a guess for any
    other model): one encoder's compute buffer, and every copy is an encoder
    of its own."""
    dev = projector_device(config)
    if dev == _CPU_DEVICE or not copies:
        return {}
    return {dev: UNMEASURED_ENCODER_BYTES * copies}


def need_by_device(config: Any) -> dict:
    """What loading ``config`` and the first request on each of its vision
    paths allocate, keyed by device: the priced load (with the encoders made
    at load and their compute allowance) and first_vision_by_device (each
    path's measured figure, or its price). The compute buffers loading
    reserves for the text context are not in it; the headroom covers them
    (headroom_bytes)."""
    mcfg = config.model
    if not mcfg.mmproj_path:
        return footprint_by_device(config)
    load, _ = _priced_by_device(config)
    at_load = _unmeasured_encoders(config, vision_copies(config).at_load)
    return _merge_devices(load, at_load, first_vision_by_device(config))


def projector_on_gpu(config: Any) -> bool:
    """Whether the mtmd projector is offloaded (config ``vision_projector_gpu``)."""
    return bool(config.model.vision_projector_gpu)


def projector_device(config: Any) -> int:
    """The device index the projector will actually land on.

    ``vision_projector_device`` names a ggml device ("CUDA1", matched
    case-insensitively as ggml does), which the backend hands to mtmd, so the
    projector goes there; unset means mtmd's default, device 0. A name that
    is none of this host's GPUs raises ValueError (the backend refuses such a
    model at load; admission refuses it here). Only when no GPU could be
    enumerated is a name charged to device 0, with a warning.
    """
    if not projector_on_gpu(config):
        return _CPU_DEVICE
    name = config.model.vision_projector_device
    if name:
        gpus = gpu_devices()
        for dev in gpus:
            if dev["name"].lower() == str(name).lower():
                return dev["index"]
        if gpus:
            raise ValueError(
                f"{config.model.name}: vision_projector_device {name!r} is not "
                f"a GPU on this host ({', '.join(d['name'] for d in gpus)})"
            )
        log.warning(
            "resident: no GPU enumerated to resolve vision_projector_device %r "
            "— charged to device 0",
            name,
        )
    return 0


def estimate_footprint_bytes(config: Any) -> int:
    """Upper-bound resident cost of one model: weights + projector + KV.

    Every term is an over-estimate on purpose. ``weights_bytes_total`` is
    FILE size (an MoE under mmap pages in only what it routes to), and KV is
    computed full-size because ``swa_full`` configs hold both caches. A
    governor that guesses low reboots the machine; one that guesses high
    refuses a load that might have fit, and the operator can lower n_ctx.

    The scalar TOTAL across every device, kept for reporting (``footprintGb``)
    and for the single-pool fallback. Admission uses ``footprint_by_device``.
    """
    return sum(footprint_by_device(config).values())


@dataclass
class ResidentEntry:
    """One hot secondary model."""

    name: str
    backend: Any
    config: Any
    footprint_bytes: int
    # What this entry costs EACH device (footprint_by_device, recorded by
    # load()), so admission charges the right pool.
    footprint_by_device: dict
    loaded_at: float = 0.0
    requests: int = 0


@dataclass
class _Registry:
    entries: dict = field(default_factory=dict)
    # Per-name teardown latch, mirroring factory._teardown_failed. A failed
    # unload may have orphaned C contexts holding wired GPU memory, and the
    # entry is the only handle that can reach them — so the name is BURNED
    # for this process rather than allowed to stack a second copy on top.
    burned: set = field(default_factory=set)
    lock: Optional[asyncio.Lock] = None

    def get_lock(self) -> asyncio.Lock:
        if self.lock is None:
            self.lock = asyncio.Lock()
        return self.lock


_registry = _Registry()


def get_resident(name: str) -> Optional[Any]:
    """The live backend for ``name``, or None if it is not hot here.

    Does NOT consider the primary — callers resolve that through
    ``factory.get_backend()`` first, since it is reached differently.
    """
    entry = _registry.entries.get(name)
    if entry is None:
        return None
    entry.requests += 1
    return entry.backend


def is_resident(name: str) -> bool:
    return name in _registry.entries


def list_resident() -> list:
    """Snapshot for the ``models`` query / telemetry."""
    return [
        {
            "name": e.name,
            "footprintBytes": e.footprint_bytes,
            "loadedAt": e.loaded_at,
            "requests": e.requests,
        }
        for e in _registry.entries.values()
    ]


def resident_bytes() -> int:
    """What this registry currently holds — secondaries only."""
    return sum(e.footprint_bytes for e in _registry.entries.values())


def resident_bytes_by_device() -> dict:
    """Registry footprint keyed by device."""
    return _merge_devices(*(e.footprint_by_device for e in _registry.entries.values()))


def _merge_devices(*maps: dict) -> dict:
    out: dict = {}
    for m in maps:
        for dev, amount in (m or {}).items():
            out[dev] = out.get(dev, 0) + int(amount)
    return out


def admission_check(config: Any) -> tuple[bool, str, dict]:
    """May ``config`` be loaded alongside what is already hot?

    TWO CHECKS PER DEVICE, both must pass.

    PRICED: what is hot (by footprint_by_device) plus what ``config`` will
    claim, against the device's capacity less headroom. Counts the PRIMARY
    too: it is the largest resident model in every realistic deployment, and a
    governor that ignored it would admit a second model into memory the
    primary already owns.

    MEASURED (2026-12-12): what ``config`` needs (need_by_device: its load and
    the first request of each of its vision paths) plus what every loaded
    model still needs for the first request of each vision path it has not
    served yet (first_vision_by_device: lazy, so free memory does not show
    it), plus headroom, against the
    device's free memory NOW (gpu_devices: ggml_backend_dev_memory). The price
    misses what nothing prices: compute buffers, a drafter, the CUDA context, a
    projector that landed elsewhere, other processes. Measured on the 2x3090
    box: muse at boot left CUDA0 3,370 MiB free where the price saw 4.7 GB;
    after muse's first vision request 620 MiB, and ovis-ocr2 (2.3 GB priced)
    passed the priced check and died in the loader with a CUDA OOM; loaded
    first, it left too little for either model's first vision request.

    PER DEVICE, because memory is not one pool. This box has two 24 GB
    3090s (a 3090 + 12 GB 3060 until 2026-09-28); a model declares which it
    wants via ``main_gpu``, and a split primary is priced on every card it
    spans (split_shares). Summing the cards into a single ceiling admits a
    load that cannot fit anywhere. On a single-GPU host — every Metal machine — there
    is one device, every term keys to 0, and the arithmetic below is
    byte-identical to what it replaced.

    The two checks are cards_check's, which the primary's KV preflight runs
    too (the backend's _kv_preflight, on discrete cards); this adds the split
    refusal a secondary needs.
    """
    name = config.model.name
    try:
        spread = split_shares(config) is not None
    except ValueError as exc:
        return False, str(exc), {}
    if spread:
        # A layer/tensor split spreads one model over every card, so there is no
        # single device to charge and the per-device question is malformed.
        # Refused rather than guessed: silently charging it to main_gpu would
        # under-count every other device. split_mode's default is layer, so a
        # secondary on a multi-GPU host states split_mode none.
        return (
            False,
            f"{name} declares split_mode "
            f"{config.model.split_mode!r}: the memory governor "
            f"can only size a model pinned to one device (split_mode: none). "
            f"Pin it, or load it as the primary where no admission runs.",
            {},
        )
    return cards_check(config)


def host_side_bytes(config: Any) -> int:
    """Bytes of ``config``'s priced footprint (footprint_by_device) that sit in
    host RAM rather than on a card: a projector kept on the CPU
    (``vision_projector_gpu: false``). Weights and KV are priced on the cards."""
    return footprint_by_device(config).get(_CPU_DEVICE, 0)


def cards_check(config: Any) -> tuple[bool, str, dict]:
    """May ``config`` be loaded on its cards beside what is hot? The two checks
    admission_check describes, per card: PRICED (what is hot by price plus
    what ``config`` will claim, against the card's capacity less headroom) and
    MEASURED (what ``config`` needs plus what loaded models still owe their
    first vision requests, plus headroom, against the card's free memory now).

    What is hot: the primary (``factory.get_backend()``) and every secondary.
    At the primary's own load nothing is published yet (the factory publishes
    the primary after its initialize returns, and a swap tears the old one
    down first), so the primary is checked against the secondaries alone and
    against what other processes hold, which free memory shows (the desktop
    keeps a few hundred MiB of the rig's card 0). Every split mode is sized
    here (split_shares); host RAM (a CPU projector) is reported, not gated.
    Returns (ok, why, facts) as admission_check does."""
    from inference.backends import factory

    name = config.model.name
    try:
        want_by_dev = footprint_by_device(config)
    except ValueError as exc:
        return False, str(exc), {}

    primary_by_dev: dict = {}
    primary = factory.get_backend()
    if primary is not None:
        try:
            primary_by_dev = footprint_by_device(primary.config)
        except (ValueError, AttributeError) as exc:
            # Unknown primary cost is not a licence to guess zero.
            return (
                False,
                f"cannot size the resident primary ({exc}) — refusing to admit "
                f"{name} against an unknown budget",
                {},
            )

    used_by_dev = _merge_devices(primary_by_dev, resident_bytes_by_device())
    gb = 1024**3
    facts = {
        "primaryBytes": sum(primary_by_dev.values()),
        "residentBytes": resident_bytes(),
        "requestedBytes": sum(want_by_dev.values()),
        "perDevice": {},
    }

    try:
        need_by_dev = need_by_device(config)
        owed_by_dev, owers = _owed_first_vision(primary)
    except ValueError as exc:
        return False, str(exc), facts
    devices = gpu_devices()
    free_by_dev = {int(d["index"]): int(d["free_bytes"]) for d in devices}

    for dev in sorted(set(want_by_dev) | set(need_by_dev)):
        want = want_by_dev.get(dev, 0)
        if dev == _CPU_DEVICE:
            # Host RAM. Priced in the report so the figure reconciles, but not
            # gated: a CPU-offloaded projector competes with the page cache,
            # not with a card, and this governor exists to protect cards.
            facts["perDevice"]["cpu"] = {"requestedBytes": want}
            continue
        label = devices[dev]["name"] if dev < len(devices) else f"device {dev}"
        capacity = device_capacity_bytes(dev)
        headroom = headroom_bytes(dev)
        budget = capacity - headroom
        used = used_by_dev.get(dev, 0)
        need = need_by_dev.get(dev, 0)
        owed = owed_by_dev.get(dev, 0)
        free = free_by_dev.get(dev)
        facts["perDevice"][str(dev)] = {
            "capacityBytes": capacity,
            "headroomBytes": headroom,
            "budgetBytes": budget,
            "usedBytes": used,
            "requestedBytes": want,
            "needBytes": need,
            "owedBytes": owed,
            "freeBytes": free,
        }
        if used + want > budget:
            return (
                False,
                (
                    f"{name} needs {want / gb:.1f} GB on {label}; "
                    f"{used / gb:.1f} GB already hot there against a "
                    f"{budget / gb:.1f} GB budget "
                    f"({capacity / gb:.1f} GB capacity − {headroom / gb:.1f} GB "
                    f"headroom). Unload something on that device, lower its "
                    f"n_ctx or vision_pool_size, or pin it elsewhere with "
                    f"main_gpu."
                ),
                facts,
            )
        if free is None:
            log.warning(
                "resident: no free-memory reading for %s — admitting %s on the "
                "priced check alone",
                label,
                name,
            )
            continue
        if need + owed + headroom > free:
            held = ", ".join(
                f"{who} {amount / gb:.1f} GB" for who, amount in owers.get(dev, [])
            )
            return (
                False,
                (
                    f"{name} needs {need / gb:.1f} GB on {label} (loading it "
                    f"and its first vision request); {label} has "
                    f"{free / gb:.1f} GB free now"
                    + (
                        f", {owed / gb:.1f} GB of which is held for the first "
                        f"vision request of a model already loaded ({held})"
                        if owed
                        else ""
                    )
                    + f", and keeps {headroom / gb:.1f} GB of headroom. "
                    f"Unload something on that device, lower its n_ctx or "
                    f"vision_pool_size, or pin it elsewhere with main_gpu."
                ),
                facts,
            )
    return True, "", facts


def _owed_first_vision(primary: Any) -> tuple[dict, dict]:
    """What the loaded models (``primary`` and every hot secondary) still need
    for the first requests of their vision paths, keyed by device, and who
    needs it (``{device: [(name, bytes), ...]}``): for each model, the paths
    it serves and has not served yet (``backend.vision_paths_served``). A
    path that has served owes nothing: its buffers exist, and free memory
    shows them."""
    loaded = [primary] if primary is not None else []
    loaded += [e.backend for e in _registry.entries.values()]
    owed: dict = {}
    owers: dict = {}
    for backend in loaded:
        unserved = [
            path
            for path in backend.config.model.vision_paths
            if path not in backend.vision_paths_served
        ]
        first = first_vision_by_device(backend.config, unserved)
        if not first:
            continue
        for dev, amount in first.items():
            owed[dev] = owed.get(dev, 0) + int(amount)
            owers.setdefault(dev, []).append((backend.config.model.name, int(amount)))
    return owed, owers


async def load(name: str) -> Any:
    """Make ``name`` hot as a secondary, or return it if it already is.

    Never loads the active primary — that model is already served, and a
    second copy of it is exactly the memory bomb the governor exists to
    prevent.
    """
    import time

    from core import model_registry
    from core.config import load_named_config
    from inference.backends.factory import create_backend

    if name in _registry.burned:
        raise RuntimeError(
            f"{name!r} previously failed to unload — its C contexts and wired "
            f"memory may still be allocated, and loading again would stack a "
            f"second copy on top. Restart the process."
        )

    async with _registry.get_lock():
        existing = _registry.entries.get(name)
        if existing is not None:
            return existing.backend

        if name == model_registry.active_name():
            raise ValueError(
                f"{name!r} is the active primary — it is already served; "
                f"loading it here would allocate a second copy"
            )

        # THE SAME LOADER AS BOOT (extends:, LLMVP_MODELS_ROOT). A raw
        # yaml.safe_load here is what made the second machine's loadModel
        # fail at the first machine's absolute weights path.
        cfg = load_named_config(name)

        ok, why, facts = admission_check(cfg)
        if not ok:
            raise MemoryError(why)

        # PER DEVICE, because one aggregate number is what let this go wrong:
        # "77.5 GB budget free" was reported on a box whose largest pool is
        # 24 GB, and the load it green-lit killed the process.
        gb = 1024**3

        def _device(k: str, v: dict) -> str:
            if k == "cpu":
                return f"cpu {v['requestedBytes'] / gb:.1f}GB"
            free = v["freeBytes"]
            return (
                f"dev{k} {v['requestedBytes'] / gb:.1f}GB of "
                f"{(v['budgetBytes'] - v['usedBytes']) / gb:.1f}GB priced free, "
                f"{v['needBytes'] / gb:.1f}GB with its first vision request of "
                + ("unread" if free is None else f"{free / gb:.1f}GB measured free")
            )

        where = ", ".join(
            _device(k, v) for k, v in sorted(facts.get("perDevice", {}).items())
        )
        log.info(
            "🔥 resident load %s (%.1f GB est — %s)",
            name,
            facts["requestedBytes"] / gb,
            where or "no device breakdown",
        )
        backend = create_backend(cfg)
        try:
            await backend.initialize()
        except Exception:
            # Init failed — best-effort teardown so a retry is not stacking.
            try:
                await backend.shutdown()
            except Exception as texc:  # noqa: BLE001
                _registry.burned.add(name)
                log.error(
                    "resident %s: init failed AND teardown failed (%s) — name "
                    "burned for this process",
                    name,
                    texc,
                )
            raise

        _registry.entries[name] = ResidentEntry(
            name=name,
            backend=backend,
            config=cfg,
            footprint_bytes=facts["requestedBytes"],
            loaded_at=time.time(),
            # Recomputed rather than lifted from `facts`, whose perDevice map
            # is display-shaped (string keys, cpu bucket). The next admission
            # charges against THIS, so it has to be the real breakdown.
            footprint_by_device=footprint_by_device(cfg),
        )
        return backend


async def unload(name: str) -> None:
    """Tear one secondary down and free its wired memory."""
    async with _registry.get_lock():
        entry = _registry.entries.pop(name, None)
        if entry is None:
            raise KeyError(f"{name!r} is not resident")
        try:
            await entry.backend.shutdown()
        except Exception as exc:  # noqa: BLE001 — the latch is the whole point
            _registry.burned.add(name)
            log.error(
                "❌ resident %s: shutdown FAILED (%s) — wired memory may be "
                "orphaned; the name is burned for this process",
                name,
                exc,
            )
            raise
        log.info("resident unload %s (%.1f GB)", name, entry.footprint_bytes / 1024**3)


async def shutdown_all() -> None:
    """Free every secondary. Called from the server's shutdown path BEFORE
    the primary goes down, so a failure here is visible while there is still
    a process to report it."""
    for name in list(_registry.entries):
        try:
            await unload(name)
        except Exception as exc:  # noqa: BLE001 — keep freeing the rest
            log.error("resident shutdown_all: %s failed (%s)", name, exc)


def _reset_for_tests() -> None:
    """Drop all state without touching backends. Tests only."""
    _registry.entries.clear()
    _registry.burned.clear()
    _registry.lock = None
