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
import contextlib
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
# on the projector's device beyond the projector copies the formula prices. Muse's encoder took 1,256 MiB for a 3,185-token figure (2026-12-12,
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

    The projector goes where mtmd puts it: the device
    ``vision_projector_device`` names (the shim's mtmd "device" option), else
    mtmd's default, the first GPU (device 0), whatever main_gpu says. Charging
    the projector to the model's device would under-count the device it
    really lands on by exactly the amount that will fail to allocate there.
    Live: paddle pinned to CUDA1 was admitted against a budget that never saw
    its 840.90 MiB projector, which then tried to land on CUDA0 beside muse
    and killed the server with cudaMalloc OOM. projector_device() resolves
    where it will really go.

    A tensor-split model with a DFlash2 drafter also claims what the meta
    backend's gather of its logits allocates, on the cards it lands on
    (gather_by_device).

    On a single-GPU host every term keys to 0 and this is the old arithmetic.
    """
    load, vision = _priced_by_device(config)
    return _merge_devices(load, *vision.values(), gather_by_device(config))


@dataclass(frozen=True)
class VisionCopies:
    """The projector copies a config builds, counted where each is made.

    ``at_load``: projector copies made while loading: the head-image encoder
    (knowledge.images; backend ``_head_image_encoder``), kept for re-pins. It
    is not one of the pool's: its image budget is knowledge.image_max_tokens.
    ``lazy``: projector copies the first vision request makes: the model's
    one encoder pool (``vision_encoders`` copies; backend ``vision_encoders``),
    which batched vision leases from. Every model with a projector serves
    vision requests (since 2026-12-21), so every one builds it.

    An image's cells live in the text pool (n_ctx), so the vision path adds no
    KV of its own. (Until 2026-12-21 the private path's single-sequence
    contexts were a third term, ``vision_n_ctx`` cells each.)

    Not counted, because nothing on disk says how big they are: the encoders'
    compute buffers (UNMEASURED_ENCODER_BYTES each stands in for them in the
    measured check, need_by_device)."""

    at_load: int
    lazy: int


def vision_copies(config: Any) -> VisionCopies:
    """What ``config``'s vision path builds (VisionCopies); none without a
    projector."""
    mcfg = config.model
    if not mcfg.mmproj_path:
        return VisionCopies(at_load=0, lazy=0)
    return VisionCopies(
        at_load=1 if config.knowledge.images else 0,
        lazy=mcfg.vision_encoders,
    )


@dataclass(frozen=True)
class VisionCost:
    """Bytes of every projector copy ``config`` builds (vision_copies), by
    when it is made: the projector file's size each, on the projector's
    device. THE one price of the vision path: the memory governor places it
    per device (_priced_by_device), the backend's KV preflight takes the
    total."""

    projector_at_load: int
    projector_lazy: int

    @property
    def total(self) -> int:
        return self.projector_at_load + self.projector_lazy


def vision_cost(config: Any) -> VisionCost:
    """The vision path's price for ``config``. An unreadable projector is not
    counted (a warning; its load fails anyway)."""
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
    load; the encoder pool's projector copies on the vision path
    (vision_cost). The second is empty for a model that serves no vision
    request. See footprint_by_device for where each term is charged."""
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
    # projector_device and footprint_by_device), whether or not vision has
    # been used yet: the pool is built on first request and never released,
    # so "not yet allocated" is a timing detail, not a saving. An image's
    # cells are the text KV above. (Until 2026-12-21 the private path's
    # vision contexts were priced here too, following the weights: paddle at
    # vision_n_ctx 32768 x 4 was 2.25 GB, more than its weights and projector
    # together.)
    cost = vision_cost(config)
    where = projector_device(config) if mcfg.mmproj_path else _CPU_DEVICE
    _charge(load, where, cost.projector_at_load)
    paths = mcfg.vision_paths
    if paths:
        vision = {path: {} for path in paths}
        _charge(vision[paths[0]], where, cost.projector_lazy)
    return load, vision


def first_vision_by_device(config: Any, paths: Optional[Iterable] = None) -> dict:
    """What the first request on each of ``paths`` allocates, summed, keyed by
    device; ``paths`` None: every vision path the model serves
    (ModelConfig.vision_paths). A path's figure is the config's measured
    ``vision_first_request_bytes[path]``, else its price (_priced_by_device)
    plus, on the first path the model serves, UNMEASURED_ENCODER_BYTES for
    each encoder of the pool on the projector's device (host RAM for a CPU
    projector: no card charge). Empty for a model that serves no vision
    request. Lazy memory: a device's free memory shows none of it until that
    path's first request has run."""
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
    """What loading ``config``, the first request on each of its vision
    paths and its largest draft allocate, keyed by device: the priced load
    (with the encoders made at load and their compute allowance),
    first_vision_by_device (each path's measured figure, or its price) and
    gather_by_device. The compute buffers loading reserves for the text
    context are not in it; the headroom covers them (headroom_bytes)."""
    mcfg = config.model
    if not mcfg.mmproj_path:
        return footprint_by_device(config)
    load, _ = _priced_by_device(config)
    at_load = _unmeasured_encoders(config, vision_copies(config).at_load)
    return _merge_devices(
        load, at_load, first_vision_by_device(config), gather_by_device(config)
    )


# ── The meta backend's gather: tensor split and a DFlash2 drafter ────────
# A DFlash2 (selector) drafter takes the TOP_K of its vocabulary logits and
# reads their values by GET_ROWS (llama.cpp src/models/dflash.cpp:497-500).
# Tensor split leaves those logits split by vocabulary across the cards, and
# the meta backend's fix (dev/llama_bindings/meta_gather, bundle
# fork-b11372-gather) gathers them onto one card, computes both nodes there
# and sends the small results to the others. What that allocates comes at the
# first draft, grows with the rows of a draft and stays while the drafter's
# context lives, and a card that cannot give it aborts the process
# (ggml-backend-meta.cpp:2340-2341 GGML_ASSERT(buf); the CUDA pool's
# CU_CHECK). File:line below is fork-b11372-gather (e0f0e17ca) and the CUB of
# the rig's CUDA 12.4 (CCCL 2.5, /usr/include/cub).

#: CUDA's buffer alignment (ggml-cuda.cu:897-901), to which the gather pads
#: every tensor it places (ggml-backend-meta.cpp:2265-2270).
_CUDA_BUFFER_ALIGN = 128
#: What the CUDA VMM pool rounds each allocation up to (ggml-cuda.cu:565-566).
_CUDA_POOL_ALIGN = 128
#: CUB's alignment of each part of its temporary storage; it adds
#: _CUB_ALIGN - 1 bytes for the base (cub/util_temporary_storage.cuh:78-90).
_CUB_ALIGN = 256
#: The bytes of rows one CUB argsort sorts at once (argsort.cu:32-43).
_SORT_CHUNK_BYTES = 1 << 26


def _pad(nbytes: int, align: int) -> int:
    return -(-int(nbytes) // align) * align


@dataclass(frozen=True)
class MetaGather:
    """What a config's drafter gathers under tensor split (meta_gather).

    ``n_vocab``: rows of the head that scores the vocabulary; ``top_k``: the
    selector's candidates a row; ``slices``: the head's rows on each card, as
    llama.cpp splits it (_head_slices); ``device``: the gather card, the one
    with the largest slice, the lowest index on a tie
    (ggml-backend-meta.cpp:2211-2219); ``rows``: the most rows one draft graph
    holds; ``rows_below``: the most below that (0: none), the draft the
    scratch last grew from before its largest (by_device)."""

    n_vocab: int
    top_k: int
    slices: tuple
    device: int
    rows: int
    rows_below: int

    def arena(self, rows: int) -> dict:
        """The meta backend's gather memory for a draft of ``rows`` rows
        (bufs_gather, ggml-backend-meta.cpp:2262-2348), by card. On the
        gather card a copy of every other card's slice of the logits
        (:2287-2295) and the CONCATs that join the slices in card order,
        each a tensor of its own (:2296-2306): 1.5 x the logits on two even
        cards. The GET_ROWS reads the bytes the TOP_K gathered (an alias,
        :2148-2177, :2241) and adds nothing. On every other card the two
        results it receives: the TOP_K's ids and the GET_ROWS's values
        (:2311-2325). Every tensor 4 bytes an element (F32 logits and values,
        I32 ids) and padded to the buffer alignment."""
        out = dict.fromkeys(range(len(self.slices)), 0)
        joined = 0  # rows of the slices joined so far
        for j, n in enumerate(self.slices):
            if n:
                if j != self.device:
                    out[self.device] += _pad(4 * n * rows, _CUDA_BUFFER_ALIGN)
                if joined:
                    out[self.device] += _pad(
                        4 * (joined + n) * rows, _CUDA_BUFFER_ALIGN
                    )
                joined += n
            if j != self.device:
                out[j] += 2 * _pad(4 * self.top_k * rows, _CUDA_BUFFER_ALIGN)
        return out

    def sort(self, rows: int) -> int:
        """The gather card's CUDA pool at its peak while the TOP_K of a draft
        of ``rows`` rows runs there. Without CUB's DeviceTopK (CCCL below
        3.4.3) a TOP_K this wide is a full descending argsort of up to 64 MiB
        of rows at a time and a copy of the first k (top-k.cu:238-263): the
        sorted ids of a chunk (:247), and inside the sort its ids, its keys,
        the sorted keys, the segment offsets and CUB's temporary storage, all
        live together (argsort.cu:52-125). That storage is a keys and a
        values buffer the size of the chunk, for DeviceSegmentedSort and for
        DeviceSegmentedRadixSort under graph capture alike
        (dispatch_segmented_sort.cuh:1188-1252, no partition buffers below
        300 rows; dispatch_radix_sort.cuh:3062-3073). The VMM pool rounds
        each allocation to 128 bytes and keeps its peak mapped
        (ggml-cuda.cu:560-640)."""
        chunk = min(rows, max(_SORT_CHUNK_BYTES // (4 * self.n_vocab), 1))
        plane = 4 * self.n_vocab * chunk
        cub = 2 * _pad(plane, _CUB_ALIGN) + _CUB_ALIGN - 1
        return (
            4 * _pad(plane, _CUDA_POOL_ALIGN)
            + _pad(4 * (chunk + 1), _CUDA_POOL_ALIGN)
            + _pad(cub, _CUDA_POOL_ALIGN)
        )

    @property
    def by_device(self) -> dict:
        """The charge, by card. The arena only grows, and it grows by
        allocating the larger one before the smaller is freed
        (std::unique_ptr::reset, ggml-backend-meta.cpp:2340) while the pool
        still holds the sort of the draft before. So the gather card peaks at
        arena(rows) + max(sort(rows), sort(rows_below) + arena(rows_below)),
        and every other card at arena(rows) + arena(rows_below)."""
        top = self.arena(self.rows)
        below = self.arena(self.rows_below) if self.rows_below else {}
        out = {}
        for j, held in top.items():
            grown_from = below.get(j, 0)
            if j == self.device:
                growing = (
                    self.sort(self.rows_below) + grown_from if self.rows_below else 0
                )
                out[j] = held + max(self.sort(self.rows), growing)
            else:
                out[j] = held + grown_from
        return {j: b for j, b in out.items() if b}


def meta_gather(config: Any) -> Optional[MetaGather]:
    """What ``config``'s drafter gathers under tensor split (MetaGather), or
    None when it gathers nothing, each from what the files and the config
    say: no drafter; not a tensor split over several cards (split_shares; a
    layer split computes the head whole on one card); a first-kind DFlash
    drafter, whose file states no selector (speculative_dflash
    .selector_in_metadata) and whose rows are read on the host; a head that
    tensor split does not divide (_split_head); a scheme that never drafts.
    A drafter file that cannot be read is warned and gathers nothing: the
    backend then serves without the drafter (_make_drafter)."""
    from inference import gguf_sizes
    from inference.speculative_dflash import drafter_n_max, selector_in_metadata

    mcfg = config.model
    if mcfg.speculative_type != "dflash":
        return None
    if mcfg.split_mode != "tensor" or split_shares(config) is None:
        return None
    draft = str(mcfg.speculative_draft_model)
    try:
        meta, own = gguf_sizes.head(draft)
    except (OSError, ValueError) as exc:
        log.warning(
            "resident: drafter %s unreadable (%s) — its gather not counted",
            draft,
            exc,
        )
        return None
    top_k = selector_in_metadata(meta)
    if top_k <= 0:
        return None
    head = _split_head(draft, meta, own, str(mcfg.path))
    if head is None:
        return None
    n_vocab, n_layer = head
    n_max, _ = drafter_n_max(mcfg.speculative_n_max, meta)
    rows = _draft_rows(config, n_max)
    if not rows:
        return None
    slices = _head_slices(n_vocab, mcfg.tensor_split, len(gpu_devices()), n_layer)
    return MetaGather(
        n_vocab=n_vocab,
        top_k=top_k,
        slices=slices,
        device=max(range(len(slices)), key=lambda j: (slices[j], -j)),
        rows=rows[-1],
        rows_below=rows[-2] if len(rows) > 1 else 0,
    )


def gather_by_device(config: Any) -> dict:
    """The memory governor's charge for ``config``'s gather under tensor split
    (MetaGather.by_device), keyed by device; empty when it gathers nothing."""
    plan = meta_gather(config)
    return plan.by_device if plan is not None else {}


def _split_head(draft: str, meta: dict, own: dict, target: str) -> Optional[tuple]:
    """(rows, its model's layer count) of the head whose logits the drafter at
    ``draft`` scores, when tensor split divides it by vocabulary, else None;
    ``meta`` and ``own`` are the drafter's header keys and head tensors
    (gguf_sizes.head). The drafter's own output.weight if its file has one,
    else its own token_embd (tied), else the target's head, which it borrows
    (dflash.cpp:169-172, :803-813): the target's output.weight, or its
    token_embd when the target ties them. Tensor split divides an
    output.weight by its rows (llama-model.cpp:593-597) except a
    DeepSeek-V4 model's (:383-384, :594-596), and mirrors a token_embd (the
    rule for everything else, :605-606). The layer count (block_count less
    the nextn layers, llama-hparams.cpp:348-350) sets the rounding's rotation
    (_head_slices). An unreadable target raises ValueError, as its weights do
    (_priced_by_device)."""
    from inference import gguf_sizes

    if "output.weight" in own:
        keys, rows = meta, own["output.weight"]
    elif own:
        return None
    else:
        try:
            keys, borrowed = gguf_sizes.head(target)
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read the head of {target}: {exc}") from exc
        if "output.weight" not in borrowed:
            return None
        rows = borrowed["output.weight"]
    facts = gguf_sizes.header_from_kv(keys)
    arch = facts["architecture"]
    if arch == "deepseek4" or (
        arch == "dflash" and int(keys.get("dflash.hyper_connection.count") or 0) > 0
    ):
        return None
    n_layer = int(facts["block_count"] or 0) - int(facts["nextn_predict_layers"] or 0)
    return rows, n_layer


def _head_slices(
    rows: int, tensor_split: Optional[list], n_devices: int, n_layer: int
) -> tuple:
    """The head's rows on each of the ``n_devices`` cards of a tensor split,
    as llama.cpp splits a tensor outside the blocks
    (llama_meta_device_get_split_state, llama-model.cpp:836-864): each card
    the share tensor_split gives it, in float32 and rounded down, the
    remainder to card (n_devices - 1 + r) % n_devices with r = n_layer %
    n_devices (:468-470); granularity 1 for output.weight (:826-828). With no
    tensor_split the shim passes none (ouro_llama.cpp:534-539), and each card
    gets an equal share in integers."""
    import numpy as np

    f32 = np.float32
    rot = n_layer % n_devices
    shares = [float(x) for x in (tensor_split or [])] + [0.0] * n_devices
    scan, acc = [], f32(0)
    for j in range(n_devices):
        acc = f32(acc + f32(shares[(j + rot) % n_devices]))
        scan.append(acc)
    out = [0] * n_devices
    low = 0
    for j in range(n_devices - 1):
        if scan[-1] == 0:
            high = rows * (j + 1) // n_devices
        else:
            high = int(f32(rows) * scan[j] / scan[-1])
        out[(j + rot) % n_devices] = high - low
        low = high
    out[(n_devices - 1 + rot) % n_devices] = rows - low
    return tuple(out)


def _draft_rows(config: Any, n_max: int) -> list:
    """Every row count one draft graph of ``config``'s selector drafter can
    hold, ascending, for a drafter that takes ``n_max`` drafts a block. A
    draft batch is, for each stream drafting, its last token and a block of
    masks, every block as long as the longest one asked for
    (speculative_dflash.py DFlashDrafter.draft, :735-758). With i streams
    writing, n of them draft (the others are not covered, or have no budget
    left) and the longest block is 1 to draft_block(i): n x (block + 1)
    rows. A stream whose block no longer fits the drafter's n_batch is left
    out (:745), and llama.cpp computes a batch past n_ubatch as graphs of
    n_ubatch rows and the rest (split_simple on a unified cache,
    llama-kv-cache-iswa.cpp:162-181, llama-kv-cache.cpp:713); both are the
    target's, at most DRAFT_BATCH (create_ctx)."""
    from inference.batched_engine import draft_block
    from inference.load_options import context_options
    from inference.speculative_dflash import DRAFT_BATCH

    mcfg = config.model
    co = context_options(mcfg)
    n_batch = min(int(co["n_batch"]), DRAFT_BATCH)
    n_ubatch = min(int(co["n_ubatch"]), DRAFT_BATCH)
    widest: dict = {}  # a block -> the most streams writing that may draft it
    for writing in range(1, config.working_seats + 1):
        blocks = draft_block(
            writing, n_max, mcfg.speculative_scheme, mcfg.speculative_max_streams
        )
        for block in range(1, blocks + 1):
            widest[block] = writing
    rows: set = set()
    for block, streams in widest.items():
        for n in range(1, min(streams, n_batch // (block + 1)) + 1):
            batch = n * (block + 1)
            rows.add(min(batch, n_ubatch))
            if batch > n_ubatch and batch % n_ubatch:
                rows.add(batch % n_ubatch)
    return sorted(rows)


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
    # Names a deliberate unload (unloadModel) took down in this process and no
    # loadModel has named since (2026-12-21). Their work in flight, and every
    # request naming them afterwards, is refused MODEL_UNLOADED, never
    # MODEL_NOT_LOADED, which a client reads as "cold after a restart" and
    # loads back: the unload sticks. A restart forgets them (a fresh process
    # holds no secondary, and its cold models are MODEL_NOT_LOADED again).
    unloaded: set = field(default_factory=set)
    # Names whose load is running (inside the registry lock, from its swap
    # check to its end): a swap is refused meanwhile (refuse_as_primary).
    loading: set = field(default_factory=set)
    lock: Optional[asyncio.Lock] = None

    def get_lock(self) -> asyncio.Lock:
        if self.lock is None:
            self.lock = asyncio.Lock()
        return self.lock


_registry = _Registry()


class NameBurned(RuntimeError):
    """``name`` failed to unload in this process: its C contexts and wired
    memory may still be allocated, and the entry was the only handle that
    could reach them. Loading it again, as a secondary (load) or as the
    primary (swapModel), would stack a second copy on top of the orphans."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"{name!r} previously failed to unload — its C contexts and wired "
            f"memory may still be allocated, and loading again would stack a "
            f"second copy on top. Restart the process."
        )
        self.model = name


class HeldAsSecondary(ValueError):
    """swapModel named a model this process holds hot as a secondary. A swap
    loads its target afresh as the primary, so the secondary's copy would
    stay beside it: two copies of one model (load refuses the mirror case,
    the primary's own name). A swap does not promote the secondary."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"{name!r} is hot as a secondary: swapping to it would load a second "
            f"copy beside that one. Unload it first (unloadModel({name!r})), "
            "then swap"
        )
        self.model = name


def refuse_as_primary(name: str) -> None:
    """swapModel's check, before any drain or teardown: raise NameBurned for a
    name that failed to unload here, HeldAsSecondary for one hot as a
    secondary, LoadInProgress while any loadModel runs; return otherwise."""
    if name in _registry.burned:
        raise NameBurned(name)
    if name in _registry.entries:
        raise HeldAsSecondary(name)
    if _registry.loading:
        from core.model_swap import LoadInProgress

        raise LoadInProgress(sorted(_registry.loading))


@contextlib.asynccontextmanager
async def _loading(name: str):
    """A load's span, entered with the registry lock held: refused while a
    swap runs, any swap (2026-12-22). During a swap the primary is being torn
    down and re-made, and between the two factory.get_backend() is None: the
    governor (cards_check) would price this load against the secondaries
    alone and admit it into memory the incoming primary is about to claim; a
    load of the name being swapped in would be a second copy of it. Retry
    after the swap (RETRIABLE). Checked and marked with no await between, as
    the swap's own check of a running load is, so neither can slip past the
    other."""
    from core import model_swap

    running = model_swap.swap_running()
    if running is not None:
        phase, target = running
        raise model_swap.ModelSwapInProgress(
            f"loadModel({name!r}) refused: a swap to {target!r} is running "
            f"({phase}); load after it"
        )
    _registry.loading.add(name)
    try:
        yield
    finally:
        _registry.loading.discard(name)


def was_unloaded(name: str) -> bool:
    """Whether a deliberate unload took ``name`` down in this process and no
    loadModel has named it since (_Registry.unloaded)."""
    return name in _registry.unloaded


def unloaded_names() -> list:
    """The names a deliberate unload took down and no loadModel has named
    since, sorted (health's unloadedModels)."""
    return sorted(_registry.unloaded)


#: A registry entry's residency, as the models query gives it (residency()):
#: the primary; a hot secondary; a secondary a deliberate unloadModel took down
#: in this process, which clients that load models on their own initiative must
#: not load back (2026-12-22); any other config. tools/pdf_extract/llmvp_wire.py
#: MODEL_STATES is the clients' copy (tests/test_llmvp_code_readers.py).
STATES = ("active", "hot", "unloaded", "cold")


def residency(name: str, *, active: bool) -> str:
    """``name``'s state in STATES; ``active``: it is the primary."""
    if active:
        return "active"
    if name in _registry.entries:
        return "hot"
    if name in _registry.unloaded:
        return "unloaded"
    return "cold"


def gone_error(name: str) -> Exception:
    """What a request on the secondary ``name`` gets once its engine is gone:
    ModelUnloaded (MODEL_UNLOADED) after a deliberate unload, else
    ModelStopped (MODEL_NOT_LOADED: the server stopping, or a load that
    failed). The one source for the engine's answer to its own work
    (batched_engine.shutdown_error) and the backend's to a request that
    reaches it later (LlamaCppBackend.no_engine_error)."""
    from core.errors import ModelStopped, ModelUnloaded

    return ModelUnloaded(name) if name in _registry.unloaded else ModelStopped(name)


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


def resident_backends() -> list:
    """(registry name, backend) of every hot secondary, in load order: the
    health query's residentCapacity. Unlike get_resident it counts no request."""
    return [(e.name, e.backend) for e in _registry.entries.values()]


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

    MEASURED (2026-12-12): what ``config`` needs (need_by_device: its load,
    the first request of each of its vision paths and its largest draft)
    plus what every loaded model still needs for the first request of each
    vision path it has not served yet (first_vision_by_device) and for its
    drafter's gather until it has drafted its largest batch (gather_by_device;
    both lazy, so free memory does not show them), plus headroom, against the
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
    first vision requests and their drafters' gathers, plus headroom, against
    the card's free memory now).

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
        gather_owed_by_dev, gather_owers = _owed_gather(primary)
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
        gather_owed = gather_owed_by_dev.get(dev, 0)
        free = free_by_dev.get(dev)
        facts["perDevice"][str(dev)] = {
            "capacityBytes": capacity,
            "headroomBytes": headroom,
            "budgetBytes": budget,
            "usedBytes": used,
            "requestedBytes": want,
            "needBytes": need,
            "owedBytes": owed + gather_owed,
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
                    f"n_ctx or vision_encoders, or pin it elsewhere with "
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
        if need + owed + gather_owed + headroom > free:

            def held(by: dict, digits: int) -> str:
                return ", ".join(
                    f"{who} {amount / gb:.{digits}f} GB"
                    for who, amount in by.get(dev, [])
                )

            return (
                False,
                (
                    f"{name} needs {need / gb:.1f} GB on {label} (loading it, "
                    f"its first vision request and its largest draft); {label} "
                    f"has {free / gb:.1f} GB free now"
                    + (
                        f", {owed / gb:.1f} GB of which is held for the first "
                        f"vision request of a model already loaded "
                        f"({held(owers, 1)})"
                        if owed
                        else ""
                    )
                    + (
                        f", {gather_owed / gb:.2f} GB for the drafter's gather of "
                        f"a model already loaded ({held(gather_owers, 2)})"
                        if gather_owed
                        else ""
                    )
                    + f", and keeps {headroom / gb:.1f} GB of headroom. "
                    f"Unload something on that device, lower its n_ctx or "
                    f"vision_encoders, or pin it elsewhere with main_gpu."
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


def _owed_gather(primary: Any) -> tuple[dict, dict]:
    """What the loaded models' drafters still need for their gathers under
    tensor split (gather_by_device), keyed by device, and who needs it, as
    _owed_first_vision returns it: each model whose drafter has not yet
    drafted its largest batch (``backend.drafter_rows()`` below
    MetaGather.rows; a batch reaches the largest graph exactly when its rows
    do, since a longer one is computed as graphs of n_ubatch rows). One that
    has owes nothing: its scratch exists, and free memory shows it; so does
    one whose drafter will not draft again (None)."""
    loaded = [primary] if primary is not None else []
    loaded += [e.backend for e in _registry.entries.values()]
    owed: dict = {}
    owers: dict = {}
    for backend in loaded:
        plan = meta_gather(backend.config)
        if plan is None:
            continue
        rows = backend.drafter_rows()
        if rows is None or rows >= plan.rows:
            continue
        for dev, amount in plan.by_device.items():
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
        raise NameBurned(name)

    async with _registry.get_lock(), _loading(name):
        # A loadModel naming it ends a deliberate unload, whatever comes of
        # the load itself.
        _registry.unloaded.discard(name)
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
        # Under the name it is loaded by: its engine's capacity is published
        # under it (inference/capacity.py, rule 5).
        backend = create_backend(cfg, resident_name=name)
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
    """Tear one secondary down and free its wired memory: a DELIBERATE unload
    (the unloadModel mutation). The name is marked unloaded before its engine
    shuts down, so the work in flight on it fails MODEL_UNLOADED, as does
    every request naming it until a loadModel does (_Registry.unloaded)."""
    await _take_down(name, deliberate=True)


async def _take_down(name: str, *, deliberate: bool) -> None:
    """Tear the secondary ``name`` down. ``deliberate``: an unloadModel (the
    name stays unloaded); not: the server stopping (shutdown_all), whose
    secondaries are merely cold after the restart."""
    async with _registry.get_lock():
        entry = _registry.entries.pop(name, None)
        if entry is None:
            raise KeyError(f"{name!r} is not resident")
        if deliberate:
            _registry.unloaded.add(name)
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
            # not deliberate: its work in flight is MODEL_NOT_LOADED (cold
            # after the restart), never MODEL_UNLOADED
            await _take_down(name, deliberate=False)
        except Exception as exc:  # noqa: BLE001 — keep freeing the rest
            log.error("resident shutdown_all: %s failed (%s)", name, exc)


def _reset_for_tests() -> None:
    """Drop all state without touching backends. Tests only."""
    _registry.entries.clear()
    _registry.burned.clear()
    _registry.unloaded.clear()
    _registry.loading.clear()
    _registry.lock = None
