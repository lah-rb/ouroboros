#!/usr/bin/env python3
"""What vision costs in memory for ONE LLMVP config, measured on this machine, with every byte accounted for.

WHY (operator, 2026-12-20): "I would like to see measurements made today that declare the cost then I will want to
full account for that cost before proceeding. Most of these seem too expensive for the size of the adapters." A held
change would size every private vision context at the model's per-stream window instead of model.vision_n_ctx; its
arithmetic priced large vision costs. This tool measures what the first vision request on each path really takes,
and splits it into the parts llama.cpp and mtmd log.

WHAT ONE RUN DOES (one config, the normal boot):
  1. Prices the config the governor's way, in a short-lived subprocess BEFORE the boot (it has to load the
     bundle to enumerate the cards, so it must not live beside the measured server): core/resident_models.py's
     vision_cost and first_vision_by_device, as they stand, the recorded vision_first_request_bytes, and the
     same functions with vision_n_ctx at the per-stream window (the held change's price).
  2. Points llmvp/active_config.txt at the config and boots it with `llmvp.py --backend` (the pointer is put back
     afterwards, or removed if there was none). The server's pid is recorded; only that pid is ever signalled.
  3. Keeps every seat decoding text: all seats for the private path; all but one for the batched path (the vision
     stream takes the last seat, so every seat is decoding when it runs). Waits until the server's own memory is
     steady, then records it.
  4. Sends vision requests at the largest image the model reads (a 4096 x 4096 PNG by default: larger than every
     projector's pixel cap, so the projector shrinks it to its own maximum): the batched path first (no model
     named), then the private path (the config named). One request more than the copies a path round-robins
     (vision_encoders projector copies, vision_pool_size private contexts), so the last one should add nothing.
     Memory is recorded after each. A request that does not answer within --vision-timeout ends the run: the
     server is read as it stands (health, the cards' utilisation, its busiest threads) and stopped.
  5. Harvests, from the server log segment of the boot and of each request: model buffers, KV buffers of the main
     and of each private context, recurrent state, compute buffers, output buffers, the tensor-split all-reduce
     staging, the projector (clip) load size and the encoder's reserved compute buffer.
  6. Stops the server (SIGTERM to its pid, SIGKILL after 60 s). Then, with the cards free again:
     a. one projector copy alone, in a process of its own (the text model vocab-only): the projector's load and
        how far its encoder's compute buffer grows at the test image, which no release build logs;
     b. llama.cpp's own sizing of a private context, the model loaded no_alloc (nothing is allocated), at
        vision_n_ctx (checked against the logged allocation), twice that, and the per-stream window (the held
        change); for a sliding-window model that keeps a full-size window cache (swa_full), also with a windowed
        one.
  7. Writes one JSON record: <out-dir>/<stem>.json, appended to <out-dir>/records.jsonl; the server log segment
     goes beside it.

MEMORY SOURCES
  CUDA  nvidia-smi --query-gpu (index, memory.used, memory.total) per card, and --query-compute-apps for the
        server process's OWN use per card. Deltas are taken on the process's own use: a desktop on card 0 moves
        by a few hundred MiB on its own.
  Metal (unified memory; no sudo): `footprint -f bytes <pid>` (the process's phys_footprint, which counts its
        Metal buffers), `ps -o rss=`, `vm_stat` (wired pages), `ioreg -r -d 1 -w 0 -c IOAccelerator` (the GPU
        driver's "In use system memory" / "Alloc system memory"), and the server's own health fields. Deltas are
        taken on phys_footprint; the others are recorded beside it. NOT TESTED on a Mac when written (2026-12-20,
        written on the CUDA rig): every reader keeps its raw output in the record so a wrong parse can be redone.

    cd <repo>/llmvp && <llmvp python> ../dev/vision_cost/measure_vision_cost.py <config> [--out-dir DIR]

See README.md beside this file.
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import json
import os
import platform
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_LLMVP = REPO / "llmvp"
MiB = 1024 * 1024

# The handler names the server reports for each path (core/inference.py VisionOutcome.handler).
PATH_HANDLER = {"batched": "batched-engine", "private": "private-renderer"}

TEXT_PROMPT = (
    "Write a very long, detailed technical essay on the geology of the European Alps: plate tectonics, nappe "
    "stacking, metamorphic facies, the main rock types and their minerals, glaciation and erosion, and the history "
    "of the science. Use many sections and keep writing in full detail; do not summarise and do not stop early."
)
VISION_PROMPT = "Read all the text in this image."


def say(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── the image ──────────────────────────────────────────────────────────────────────────────────────────────────────


# A 5 x 7 bitmap font (stdlib only, no Pillow on these machines' LLMVP interpreter): the test image carries lines of
# printed text so that an OCR model reads something and every model writes tokens (a decode that writes nothing never
# exercises the private context's generation step).
_FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    " ": ("00000",) * 7,
}
_LINES = (
    "QUARTZ 2.65 CALCITE 2.71 DOLOMITE 2.85",
    "OLIVINE 3.32 GARNET 3.95 ZIRCON 4.65",
    "HEMATITE 5.26 MAGNETITE 5.18 PYRITE 5.01",
    "GYPSUM 2.32 BARITE 4.48 FELDSPAR 2.56",
)


def make_png(width: int, height: int) -> bytes:
    """A deterministic RGB PNG (stdlib only): black lines of printed text on white, ~40 text lines down the page. Only
    its pixel count matters to memory: the projector resizes every image to at most its own pixel cap.
    """
    scale = max(
        1, width // 330
    )  # a 38-character line spans about 230 glyph columns, scaled to ~70 % of the width
    glyph_h, line_h = 7 * scale, 10 * scale
    rows: list = []
    white = b"\xff" * (width * 3)
    n_lines = max(1, (height - line_h) // line_h)
    y = 0
    for li in range(n_lines):
        text = _LINES[li % len(_LINES)]
        for gy in range(7):
            line = bytearray(white)
            x = scale * 4
            for ch in text:
                bits = _FONT.get(ch, _FONT[" "])[gy]
                for b in bits:
                    if b == "1" and x + scale <= width:
                        line[x * 3 : (x + scale) * 3] = b"\x00" * (3 * scale)
                    x += scale
                x += scale  # one blank column between glyphs
            for _ in range(scale):
                if y < height:
                    rows.append(b"\x00" + bytes(line))
                    y += 1
        for _ in range(line_h - glyph_h):
            if y < height:
                rows.append(b"\x00" + white)
                y += 1
    while y < height:
        rows.append(b"\x00" + white)
        y += 1
    raw = b"".join(rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


# ── memory readers ─────────────────────────────────────────────────────────────────────────────────────────────────


def _run(cmd: list, timeout: float = 20) -> str:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    ).stdout


def is_metal() -> bool:
    return sys.platform == "darwin"


def cuda_snapshot(pid: Optional[int]) -> dict:
    """Per card: used and total MiB; per card: the pid's own MiB (compute apps), and every other compute app."""
    gpus = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    cards, by_uuid = {}, {}
    for line in gpus.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        idx = int(parts[0])
        by_uuid[parts[1]] = idx
        cards[str(idx)] = {"used_mib": int(parts[2]), "total_mib": int(parts[3])}
    apps = _run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    own: dict = {}
    others: list = []
    for line in apps.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or parts[1] not in by_uuid:
            continue
        try:
            p, mib = int(parts[0]), int(parts[2])
        except ValueError:
            continue
        idx = str(by_uuid[parts[1]])
        if pid is not None and p == pid:
            own[idx] = own.get(idx, 0) + mib
        else:
            others.append({"pid": p, "card": int(idx), "mib": mib})
    return {
        "t": round(time.time(), 2),
        "cards": cards,
        "process_mib": own,
        "others": others,
    }


_FOOT = re.compile(r"Footprint:\s*([\d,.]+)\s*(B|KB|MB|GB)\b", re.I)
_PHYS = re.compile(r"phys_footprint:\s*([\d,.]+)\s*(B|KB|MB|GB)?", re.I)
_UNITS = {"B": 1, "KB": 1024, "MB": MiB, "GB": 1024 * MiB, None: 1}


def _footprint_bytes(pid: int) -> tuple[Optional[int], str]:
    """phys_footprint of ``pid`` in bytes via macOS `footprint` (no sudo for one's own processes), and the raw text."""
    raw = ""
    for cmd in (["footprint", "-f", "bytes", str(pid)], ["footprint", str(pid)]):
        try:
            raw = _run(cmd, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        for rx in (_FOOT, _PHYS):
            m = rx.search(raw)
            if m:
                num = float(m.group(1).replace(",", ""))
                unit = (m.group(2) or "B").upper()
                return int(num * _UNITS.get(unit, 1)), raw[:2000]
    return None, raw[:2000]


def metal_snapshot(pid: Optional[int]) -> dict:
    """Unified memory: the process's phys_footprint (device "0"), its RSS, the machine's wired memory and the GPU
    driver's own allocation figures. Raw outputs are kept for a re-parse."""
    snap: dict = {"t": round(time.time(), 2), "process_mib": {}, "cards": {}, "raw": {}}
    if pid is not None:
        fp, raw = _footprint_bytes(pid)
        snap["raw"]["footprint"] = raw
        if fp is not None:
            snap["process_mib"]["0"] = round(fp / MiB)
        try:
            rss = int(_run(["ps", "-o", "rss=", "-p", str(pid)]).strip() or 0)
            snap["rss_mib"] = round(rss / 1024)
        except (ValueError, OSError):
            pass
    try:
        vm = _run(["vm_stat"])
        snap["raw"]["vm_stat"] = vm[:1500]
        page = re.search(r"page size of (\d+) bytes", vm)
        wired = re.search(r"Pages wired down:\s*(\d+)", vm)
        if page and wired:
            snap["wired_mib"] = round(int(wired.group(1)) * int(page.group(1)) / MiB)
    except OSError:
        pass
    try:
        io = _run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        for key in (
            "In use system memory",
            "Alloc system memory",
            "In use system memory (driver)",
        ):
            m = re.search(r'"%s"=(\d+)' % re.escape(key), io)
            if m:
                snap.setdefault("gpu_driver_mib", {})[key] = round(
                    int(m.group(1)) / MiB
                )
    except OSError:
        pass
    return snap


def snapshot(pid: Optional[int]) -> dict:
    return metal_snapshot(pid) if is_metal() else cuda_snapshot(pid)


def own_by_dev(snap: dict) -> dict:
    return {k: int(v) for k, v in (snap.get("process_mib") or {}).items()}


def delta(after: dict, before: dict) -> dict:
    """Per device: the process's own MiB after minus before (Metal: phys_footprint, device "0")."""
    a, b = own_by_dev(after), own_by_dev(before)
    out = {d: a.get(d, 0) - b.get(d, 0) for d in sorted(set(a) | set(b))}
    if is_metal():
        for key in ("wired_mib", "rss_mib"):
            if key in after and key in before:
                out[key] = after[key] - before[key]
        ga, gb = after.get("gpu_driver_mib") or {}, before.get("gpu_driver_mib") or {}
        for key in ga:
            if key in gb:
                out[f"gpu_driver:{key}"] = ga[key] - gb[key]
    else:
        ca, cb = after.get("cards") or {}, before.get("cards") or {}
        for d in ca:
            if d in cb:
                out[f"card_used:{d}"] = ca[d]["used_mib"] - cb[d]["used_mib"]
    return out


# ── the server log ─────────────────────────────────────────────────────────────────────────────────────────────────

_RX = {
    "ctx_start": re.compile(r"llama_context: constructing llama_context"),
    "ctx_param": re.compile(
        r"llama_context: (n_seq_max|n_ctx|n_ctx_seq|n_batch|n_ubatch|flash_attn|kv_unified|n_rs_seq|"
        r"n_outputs_max|swa_full)\s*=\s*(\S+)"
    ),
    "output_buf": re.compile(
        r"llama_context:\s+(\S+)\s+output buffer size =\s*([\d.]+) MiB"
    ),
    "kv_buf": re.compile(r"llama_kv_cache:\s+(\S+) KV buffer size =\s*([\d.]+) MiB"),
    "kv_size": re.compile(
        r"llama_kv_cache: size =\s*([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers,\s*(\d+)/(\d+) seqs\)"
    ),
    "kv_swa": re.compile(
        r"llama_kv_cache_iswa: creating\s+(non-SWA|SWA) KV cache, size = (\d+) cells"
    ),
    "rs_buf": re.compile(
        r"llama_memory_recurrent:\s+(\S+) RS buffer size =\s*([\d.]+) MiB"
    ),
    "rs_size": re.compile(r"llama_memory_recurrent: size =\s*([\d.]+) MiB"),
    "compute_buf": re.compile(
        r"(?:sched_reserve|llama_context):\s+(\S+) compute buffer size =\s*([\d.]+) MiB"
    ),
    "ar_pipe": re.compile(
        r"AllReduce pipeline: (\d+) GPUs, (\d+) KB chunked kernel staging \+ (\d+) MB copy-engine staging per GPU"
    ),
    "model_buf": re.compile(
        r"load_tensors:\s+(\S+) model buffer size =\s*([\d.]+) MiB"
    ),
    "clip_backend": re.compile(r"CLIP using (\S+) backend"),
    "clip_model": re.compile(r"load_hparams: model size:\s*([\d.]+) MiB"),
    "clip_compute": re.compile(
        r"(?:reserve_compute_meta|alloc_compute_meta):\s+(\S+) compute buffer size =\s*([\d.]+) MiB"
    ),
    "clip_warmup": re.compile(r"warmup with image size = (\d+) x (\d+)"),
    "clip_hparam": re.compile(
        r"load_hparams: (image_max_pixels|image_min_pixels|patch_size|n_merge|image_size|projector):\s+(\S+)"
    ),
    "mtmd_ready": re.compile(r"mtmd context ready \(projector=([^,)]+)"),
    "encoder_pool": re.compile(r"vision encoder pool ready: (\d+) projector copies"),
    "vision_instance": re.compile(
        r"Vision instance ready — private context n_ctx=(\d+)"
    ),
    "vision_pool": re.compile(r"vision pool ready: (\d+) context\(s\) @ n_ctx (\d+)"),
    "vision_phases": re.compile(r"vision phases: (.*)"),
    "image_tokens": re.compile(r"image tokens (\d+)"),
    "image_batch": re.compile(r"decoding image batch \d+/\d+, n_tokens_batch = (\d+)"),
    "image_input": re.compile(
        r"clip_encode: copying image \d+/\d+ to input buffer \(nx=(\d+), ny=(\d+)\)"
    ),
    "realloc": re.compile(
        r"reallocating (\S+) buffer from size\s*([\d.]+) MiB to\s*([\d.]+) MiB"
    ),
    "bundle": re.compile(r"llama\.cpp binding: ouro_llama, bundle (.*)"),
    "preflight": re.compile(r"KV preflight: (.*)"),
    "error": re.compile(
        r"\b(ERROR|CRITICAL)\b|out of memory|Traceback|cudaMalloc failed|failed to allocate",
        re.I,
    ),
}


def device_of(name: str, split_devices: list) -> list:
    """The device keys a buffer named ``name`` occupies: "CUDA1" -> ["1"], "MTL0" -> ["0"], a tensor-split meta
    buffer ("Meta(...)": llama.cpp reports the LARGEST per-device part) -> every split device, host buffers ->
    ["host"]."""
    if name.startswith("Meta("):
        return [str(d) for d in split_devices] or ["0"]
    m = re.match(r"^(CUDA|MTL|ROCm|Vulkan|SYCL)(\d+)$", name)
    if m:
        return [m.group(2)]
    return ["host"]


def parse_log(text: str, split_devices: list) -> dict:
    """Every buffer the segment logs, grouped: llama contexts (each with its params, KV / RS / compute / output
    buffers by device), model loads, projector (clip) loads, and LLMVP's own vision lines.
    """
    out: dict = {
        "contexts": [],
        "model_buffers": [],
        "clips": [],
        "vision": {},
        "image_tokens": [],
        "bundle": None,
        "preflight": [],
        "errors": [],
    }
    ctx: Optional[dict] = None
    clip: Optional[dict] = None
    for line in text.splitlines():
        if _RX["ctx_start"].search(line):
            ctx = {
                "params": {},
                "kv": {},
                "kv_lines": [],
                "rs": {},
                "compute": {},
                "output": {},
                "ar_staging_mib": 0.0,
            }
            out["contexts"].append(ctx)
            continue
        m = _RX["ctx_param"].search(line)
        if m and ctx is not None:
            ctx["params"][m.group(1)] = m.group(2)
            continue
        for key, slot in (
            ("kv_buf", "kv"),
            ("rs_buf", "rs"),
            ("compute_buf", "compute"),
            ("output_buf", "output"),
        ):
            m = _RX[key].search(line)
            if m:
                if ctx is None:
                    ctx = {
                        "params": {},
                        "kv": {},
                        "kv_lines": [],
                        "rs": {},
                        "compute": {},
                        "output": {},
                        "ar_staging_mib": 0.0,
                    }
                    out["contexts"].append(ctx)
                for dev in device_of(m.group(1), split_devices):
                    ctx[slot][dev] = round(
                        ctx[slot].get(dev, 0.0) + float(m.group(2)), 2
                    )
                ctx.setdefault("buffer_names", []).append(m.group(1))
                break
        else:
            m = _RX["kv_size"].search(line)
            if m and ctx is not None:
                ctx["kv_lines"].append(
                    {
                        "mib": float(m.group(1)),
                        "cells": int(m.group(2)),
                        "layers": int(m.group(3)),
                        "seqs": f"{m.group(4)}/{m.group(5)}",
                    }
                )
            m = _RX["rs_size"].search(line)
            if m and ctx is not None:
                ctx["rs_total_mib"] = float(m.group(1))
            m = _RX["ar_pipe"].search(line)
            if m and ctx is not None:
                ctx["ar_staging_mib"] = round(
                    int(m.group(2)) / 1024 + int(m.group(3)), 2
                )
                ctx["ar_gpus"] = int(m.group(1))
            m = _RX["model_buf"].search(line)
            if m:
                out["model_buffers"].append(
                    {
                        "buffer": m.group(1),
                        "mib": float(m.group(2)),
                        "devices": device_of(m.group(1), split_devices),
                    }
                )
            m = _RX["clip_backend"].search(line)
            if m:
                clip = {
                    "backend": m.group(1),
                    "device": device_of(m.group(1), split_devices)[0],
                    "compute": {},
                    "hparams": {},
                }
                out["clips"].append(clip)
            m = _RX["clip_model"].search(line)
            if m and clip is not None:
                clip["model_mib"] = float(m.group(1))
            m = _RX["clip_compute"].search(line)
            if m and clip is not None:
                for dev in device_of(m.group(1), split_devices):
                    clip["compute"][dev] = round(
                        clip["compute"].get(dev, 0.0) + float(m.group(2)), 2
                    )
            m = _RX["clip_warmup"].search(line)
            if m and clip is not None:
                clip["warmup_image"] = f"{m.group(1)}x{m.group(2)}"
            m = _RX["clip_hparam"].search(line)
            if m and clip is not None:
                clip["hparams"][m.group(1)] = m.group(2)
            for key in ("mtmd_ready", "encoder_pool", "vision_instance", "vision_pool"):
                m = _RX[key].search(line)
                if m:
                    out["vision"].setdefault(key, []).append(m.groups())
            m = _RX["vision_phases"].search(line)
            if m:
                out["vision"].setdefault("phases", []).append(m.group(1).strip())
                t = _RX["image_tokens"].search(line)
                if t:
                    out["image_tokens"].append(int(t.group(1)))
            m = _RX["image_batch"].search(line)
            if m:
                out.setdefault("image_batches", []).append(int(m.group(1)))
            m = _RX["image_input"].search(line)
            if m:
                out.setdefault("image_inputs", []).append(f"{m.group(1)}x{m.group(2)}")
            m = _RX["realloc"].search(line)
            if m:
                out.setdefault("reallocs", []).append(
                    {
                        "buffer": m.group(1),
                        "from_mib": float(m.group(2)),
                        "to_mib": float(m.group(3)),
                    }
                )
            m = _RX["bundle"].search(line)
            if m:
                out["bundle"] = m.group(1).strip()
            m = _RX["preflight"].search(line)
            if m:
                out["preflight"].append(m.group(1).strip()[:600])
            if _RX["error"].search(line) and "ERROR_" not in line:
                out["errors"].append(line.strip()[:400])
    return out


def components_by_device(parsed: dict, metal: bool) -> dict:
    """What a log segment allocates, by device and by kind (MiB). On unified memory every buffer, host ones too,
    is the same memory: they all go to device "0"."""
    comp: dict = {}

    def add(dev: str, kind: str, mib: float) -> None:
        if metal:
            dev = "0"
        comp.setdefault(dev, {})
        comp[dev][kind] = round(comp[dev].get(kind, 0.0) + mib, 2)

    for i, c in enumerate(parsed["contexts"]):
        tag = f"ctx{i}(n_ctx={c['params'].get('n_ctx', '?')},seqs={c['params'].get('n_seq_max', '?')})"
        for slot, kind in (
            ("kv", "kv"),
            ("rs", "recurrent_state"),
            ("compute", "compute"),
            ("output", "output"),
        ):
            for dev, mib in c[slot].items():
                add(dev, f"{kind}:{tag}", mib)
        if c.get("ar_staging_mib"):
            for dev in {d for s in ("kv", "compute") for d in c[s] if d != "host"}:
                add(dev, f"allreduce_staging:{tag}", c["ar_staging_mib"])
    for i, cl in enumerate(parsed["clips"]):
        if "model_mib" in cl:
            add(cl["device"], f"projector_weights:clip{i}", cl["model_mib"])
        for dev, mib in cl["compute"].items():
            add(dev, f"encoder_compute_reserved:clip{i}", mib)
    for mb in parsed["model_buffers"]:
        for dev in mb["devices"]:
            add(dev, f"model:{mb['buffer']}", mb["mib"])
    return comp


def sums(comp: dict) -> dict:
    return {dev: round(sum(v.values()), 2) for dev, v in comp.items()}


# ── GraphQL ────────────────────────────────────────────────────────────────────────────────────────────────────────


class Server:
    def __init__(self, host: str, port: int):
        self.url = f"http://{host}:{port}/graphql"

    def gql(
        self, query: str, variables: Optional[dict] = None, timeout: float = 1800
    ) -> dict:
        body = json.dumps({"query": query, "variables": variables or {}}).encode()
        req = urllib.request.Request(
            self.url, data=body, headers={"content-type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def health(self) -> dict:
        try:
            r = self.gql(
                "{ health { status poolSize availableInstances inFlight engineActiveStreams checkedOut "
                "memProcessRssMb memSystemWiredMb decodeFailures } }",
                timeout=15,
            )
            return (r.get("data") or {}).get("health") or {"errors": r.get("errors")}
        except Exception as exc:  # noqa: BLE001
            return {"error": repr(exc)[:200]}

    def answers(self) -> bool:
        try:
            return (self.health() or {}).get("status") == "ok"
        except Exception:  # noqa: BLE001
            return False


VISION_Q = (
    "mutation($r: VisionCompletionRequest!){ visionCompletion(request:$r){ text generatedTokens promptTokens "
    "imageCount visionModel handler decodeMs } }"
)
TEXT_Q = "query($r: CompletionRequest!){ completion(request:$r){ tokensGenerated finished truncated } }"


class TextLoad:
    """``n`` client threads that each keep one seat decoding: a completion asked for a long essay, sent again as
    soon as one ends, until stopped."""

    def __init__(self, server: Server, max_tokens: int):
        self.server, self.max_tokens = server, max_tokens
        self.stop_event = threading.Event()
        self.threads: list = []
        self.done: list = []
        self.errors: list = []
        self.refused = 0

    def _worker(self, i: int) -> None:
        n = 0
        while not self.stop_event.is_set():
            try:
                r = self.server.gql(
                    TEXT_Q,
                    {
                        "r": {
                            "prompt": f"[{i}.{n}] {TEXT_PROMPT}",
                            "maxTokens": self.max_tokens,
                            "temperature": 0.8,
                        }
                    },
                    timeout=3600,
                )
                c = (r.get("data") or {}).get("completion")
                if c:
                    self.done.append(int(c.get("tokensGenerated") or 0))
                else:
                    # an answer the server refused (a degenerate decode it cut, say): the seat is free again at
                    # once, so ask again at once; only a transport failure waits
                    self.errors.append(str(r.get("errors"))[:300])
                    self.refused += 1
            except Exception as exc:  # noqa: BLE001
                self.errors.append(repr(exc)[:300])
                time.sleep(2)
            n += 1

    def grow_to(self, n: int) -> None:
        while len(self.threads) < n:
            t = threading.Thread(
                target=self._worker, args=(len(self.threads),), daemon=True
            )
            t.start()
            self.threads.append(t)

    def stop(self, wait: float) -> int:
        self.stop_event.set()
        end = time.time() + wait
        for t in self.threads:
            t.join(timeout=max(0.1, end - time.time()))
        return sum(1 for t in self.threads if t.is_alive())


class Sampler:
    """Health and memory every ``period`` seconds, for the record and for peaks during a request."""

    def __init__(self, server: Server, pid: int, period: float = 2.0):
        self.server, self.pid, self.period = server, pid, period
        self.series: list = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            h = self.server.health()
            s = snapshot(self.pid)
            self.series.append(
                {
                    "t": s["t"],
                    "own": own_by_dev(s),
                    "active_streams": h.get("engineActiveStreams"),
                    "in_flight": h.get("inFlight"),
                    "available": h.get("availableInstances"),
                }
            )
            self._stop.wait(self.period)

    def start(self) -> "Sampler":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=30)

    def window(self, t0: float, t1: float) -> dict:
        pts = [p for p in self.series if t0 <= p["t"] <= t1]
        if not pts:
            return {}
        devs = sorted({d for p in pts for d in p["own"]})
        streams = [
            p["active_streams"] for p in pts if isinstance(p["active_streams"], int)
        ]
        return {
            "samples": len(pts),
            "peak_own_mib": {d: max(p["own"].get(d, 0) for p in pts) for d in devs},
            "active_streams_min": min(streams) if streams else None,
            "active_streams_max": max(streams) if streams else None,
        }


# ── the run ────────────────────────────────────────────────────────────────────────────────────────────────────────


def llmvp_env(llmvp: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(llmvp) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def internal(python: str, llmvp: Path, args: list, timeout: float = 900) -> dict:
    """Run this script's internal mode in a subprocess inside the llmvp tree, and return its JSON (last line)."""
    p = subprocess.run(
        [python, "-u", str(Path(__file__).resolve()), *args],
        cwd=str(llmvp),
        env=llmvp_env(llmvp),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        return {
            "error": f"exit {p.returncode}",
            "stderr_tail": p.stderr[-3000:],
            "stdout_tail": p.stdout[-2000:],
        }
    out = json.loads(lines[-1])
    # mtmd's clip loader writes to stderr itself (not through the log callback): keep it, without its tensor dump
    err = "\n".join(ln for ln in p.stderr.splitlines() if "tensor[" not in ln)
    out["stderr_tail"] = err[-20000:]
    out["stderr_log"] = parse_log(err, [])
    return out


def wait_steady(
    pid: int,
    server: Server,
    want_streams: int,
    min_wait: float,
    max_wait: float,
    tol_mib: int = 4,
) -> dict:
    """Wait until ``want_streams`` engine streams are live and the process's own memory has not moved by more than
    ``tol_mib`` on any device over the last 5 readings (2 s apart), after at least ``min_wait`` seconds.
    """
    t0 = time.time()
    hist: list = []
    streams = None
    while True:
        h = server.health()
        streams = h.get("engineActiveStreams")
        s = snapshot(pid)
        hist.append(own_by_dev(s))
        hist = hist[-5:]
        steady = len(hist) == 5 and all(
            max(x.get(d, 0) for x in hist) - min(x.get(d, 0) for x in hist) <= tol_mib
            for d in hist[-1]
        )
        live = isinstance(streams, int) and streams >= want_streams
        el = time.time() - t0
        if (steady and live and el >= min_wait) or el >= max_wait:
            return {
                "steady": steady,
                "streams_live": streams,
                "waited_s": round(el, 1),
                "snapshot": s,
            }
        time.sleep(2)


def vision_request(
    server: Server,
    uri: str,
    model: Optional[str],
    max_tokens: int,
    prompt: str,
    timeout: float,
) -> dict:
    req: dict = {
        "prompt": prompt,
        "images": [{"url": uri}],
        "maxTokens": max_tokens,
        "temperature": 0.0,
    }
    if model:
        req["model"] = model
    t0 = time.time()
    try:
        r = server.gql(VISION_Q, {"r": req}, timeout=timeout)
        v = (r.get("data") or {}).get("visionCompletion")
        out = (
            dict(v)
            if v
            else {
                "errors": [
                    str(e.get("message", ""))[:400] for e in r.get("errors") or []
                ]
            }
        )
    except Exception as exc:  # noqa: BLE001
        out = {"errors": [repr(exc)[:400]]}
    out["seconds"] = round(time.time() - t0, 1)
    out["t0"], out["t1"] = round(t0, 2), round(time.time(), 2)
    if "text" in out:
        out["text"] = (out["text"] or "")[:200]
    return out


def stall_evidence(server: Server, pid: int) -> dict:
    """What a server that stopped answering is doing: its health, the cards' utilisation and power, and its busiest
    threads."""
    ev: dict = {"health": server.health()}
    if not is_metal():
        ev["gpus"] = (
            _run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader",
                ]
            )
            .strip()
            .splitlines()
        )
    try:
        if is_metal():  # macOS ps lists a process's threads with -M, in its own layout
            ev["threads"] = _run(["ps", "-M", "-p", str(pid)]).strip().splitlines()[:12]
        else:
            ps = (
                _run(["ps", "-L", "-o", "tid=,pcpu=,stat=", "-p", str(pid)])
                .strip()
                .splitlines()
            )
            ev["busiest_threads"] = sorted(
                ps, key=lambda ln: -float((ln.split() + ["0", "0"])[1])
            )[:5]
    except (OSError, ValueError):
        pass
    return ev


def gpu_busy_reason(max_idle_mib: int, max_app_mib: int) -> Optional[str]:
    if is_metal():
        return None
    s = cuda_snapshot(None)
    for d, c in s["cards"].items():
        if c["used_mib"] > max_idle_mib:
            return f"card {d} has {c['used_mib']} MiB in use (> {max_idle_mib}); compute apps: {s['others']}"
    big = [a for a in s["others"] if a["mib"] > max_app_mib]
    if big:
        return f"other processes hold GPU memory: {big}"
    return None


def port_busy(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_pid(pid: int, wait: float = 60) -> str:
    """SIGTERM the server's own pid, SIGKILL after ``wait`` seconds. Nothing else is signalled."""
    if not pid_alive(pid):
        return "already gone"
    os.kill(pid, signal.SIGTERM)
    end = time.time() + wait
    while time.time() < end:
        if not pid_alive(pid):
            return "stopped (SIGTERM)"
        time.sleep(0.5)
    os.kill(pid, signal.SIGKILL)
    time.sleep(2)
    return "killed (SIGKILL)" if not pid_alive(pid) else "STILL RUNNING"


def measure(a: argparse.Namespace) -> int:
    llmvp = Path(a.llmvp_dir).resolve()
    python = a.python or sys.executable
    stem = a.config.rsplit("/", 1)[-1].removesuffix(".yaml")
    host = socket.gethostname().split(".")[0]
    out_dir = Path(
        a.out_dir or (HERE / f"results_{host}_{_dt.date.today():%Y%m%d}")
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rec: dict = {
        "schema": "vision_cost/1",
        "config": stem,
        "config_arg": a.config,
        "host": host,
        "platform": platform.platform(),
        "memory_kind": "unified (Metal)" if is_metal() else "discrete (CUDA)",
        "started": _dt.datetime.now().isoformat(timespec="seconds"),
        "repo_head": _run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).strip(),
        "units": "MiB unless a key says bytes",
        "notes": [],
    }

    # 1. the governor's price, before anything is loaded (the pricing process enumerates the cards and exits)
    say(f"[{stem}] pricing the config the governor's way")
    held = ["--held-window", str(a.held_window)] if a.held_window else []
    price = internal(python, llmvp, ["--internal-price", a.config, *held], timeout=600)
    rec["governor"] = price
    if "error" in price:
        say("pricing failed:", price.get("error"), price.get("stderr_tail", "")[-800:])
        rec["outcome"] = "pricing failed"
        return write(rec, out_dir, stem)
    facts = price["config"]
    rec["config_facts"] = facts
    if not facts.get("mmproj_path"):
        rec["outcome"] = "no projector: nothing to measure"
        return write(rec, out_dir, stem)
    for p in (facts["path"], facts["mmproj_path"]):
        if not os.path.exists(p):
            rec["outcome"] = f"skipped: {p} is not on this machine"
            say(rec["outcome"])
            return write(rec, out_dir, stem)
    rec["adapter"] = {
        "mmproj_path": facts["mmproj_path"],
        "file_mib": round(os.path.getsize(facts["mmproj_path"]) / MiB, 2),
    }
    split_devices = facts.get("split_devices") or [facts.get("main_gpu", 0)]

    srv = Server(facts["host"], facts["port"])
    if port_busy(facts["host"], facts["port"]):
        rec["outcome"] = (
            f"refused: something already listens on {facts['host']}:{facts['port']}"
        )
        say(rec["outcome"])
        return write(rec, out_dir, stem)
    busy = gpu_busy_reason(a.max_idle_mib, a.max_app_mib)
    if busy:
        rec["outcome"] = f"refused: {busy}"
        say(rec["outcome"])
        return write(rec, out_dir, stem)

    png = make_png(a.image_side, a.image_side)
    rec["image"] = {
        "width": a.image_side,
        "height": a.image_side,
        "png_bytes": len(png),
        "vision_max_image_bytes": facts["vision_max_image_bytes"],
    }
    if len(png) > facts["vision_max_image_bytes"]:
        rec["outcome"] = "refused: the test image is larger than vision_max_image_bytes"
        return write(rec, out_dir, stem)
    uri = "data:image/png;base64," + base64.b64encode(png).decode()

    # 2. boot the normal way
    pointer = llmvp / "active_config.txt"
    had_pointer = pointer.exists()
    old_pointer = pointer.read_text() if had_pointer else None
    for d in ("data", "logs"):
        p = llmvp / d
        if p.is_symlink():
            rec["outcome"] = f"refused: {p} is a symlink"
            return write(rec, out_dir, stem)
        p.mkdir(exist_ok=True)
    log_path = llmvp / "logs" / "llmvp_server.log"
    log_start = log_path.stat().st_size if log_path.exists() else 0
    pid: Optional[int] = None
    sampler: Optional[Sampler] = None
    load: Optional[TextLoad] = None
    offsets: dict = {}

    def log_segment(start: int, end: Optional[int] = None) -> str:
        with open(log_path, "rb") as fh:
            fh.seek(start)
            data = fh.read() if end is None else fh.read(max(0, end - start))
        return data.decode("utf-8", errors="replace")

    def log_size() -> int:
        return log_path.stat().st_size if log_path.exists() else 0

    interrupted = {"sig": None}

    def on_signal(sig, _frm):  # noqa: ANN001
        interrupted["sig"] = sig
        raise KeyboardInterrupt

    old_handlers = {
        s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        rec["memory"] = {"pre_boot": snapshot(None)}
        pointer.write_text(a.config + "\n")
        say(f"[{stem}] booting (llmvp.py --backend)")
        t_boot = time.time()
        boot = subprocess.run(
            [python, "-u", "llmvp.py", "--backend"],
            cwd=str(llmvp),
            env=llmvp_env(llmvp),
            capture_output=True,
            text=True,
            timeout=max(3600, a.boot_timeout + 60),
            check=False,
        )
        m = re.search(r"Server started in background \(PID: (\d+)\)", boot.stdout)
        rec["boot"] = {
            "stdout_tail": boot.stdout[-1500:],
            "stderr_tail": boot.stderr[-1500:],
            "returncode": boot.returncode,
        }
        if not m:
            rec["outcome"] = "boot failed: no server pid in the launcher's output"
            say(rec["outcome"], boot.stdout[-600:], boot.stderr[-600:])
            return write(rec, out_dir, stem)
        pid = int(m.group(1))
        rec["boot"]["pid"] = pid
        say(f"[{stem}] server pid {pid}; waiting for health ok")
        while not srv.answers():
            if not pid_alive(pid):
                rec["outcome"] = "boot failed: the server exited"
                rec["boot"]["log_tail"] = log_segment(log_start)[-4000:]
                say(rec["outcome"])
                return write(rec, out_dir, stem)
            if time.time() - t_boot > a.boot_timeout:
                rec["outcome"] = "boot failed: not ready in time"
                return write(rec, out_dir, stem)
            time.sleep(2)
        rec["boot"]["seconds"] = round(time.time() - t_boot, 1)
        time.sleep(3)
        offsets["boot"] = (log_start, log_size())
        h = srv.health()
        rec["boot"]["health"] = h
        seats = int(h.get("poolSize") or facts["seats"])
        rec["boot"]["seats"] = seats
        rec["memory"]["idle"] = snapshot(pid)
        boot_parsed = parse_log(log_segment(*offsets["boot"]), split_devices)
        rec["boot"]["log"] = boot_parsed
        rec["boot"]["components"] = components_by_device(boot_parsed, is_metal())
        say(
            f"[{stem}] up in {rec['boot']['seconds']} s, {seats} seats; own memory {own_by_dev(rec['memory']['idle'])}"
        )

        sampler = Sampler(srv, pid).start()
        load = TextLoad(srv, a.text_max_tokens)
        paths = list(facts["vision_paths"])
        if a.paths:
            wanted = [p.strip() for p in a.paths.split(",") if p.strip()]
            paths = [p for p in paths if p in wanted]
            rec["notes"].append(f"paths limited to {paths} (--paths {a.paths})")
        rec["paths"] = {}
        failed = None
        for path in paths:
            n_text = seats - 1 if path == "batched" else seats
            if a.text_streams is not None:
                n_text = min(a.text_streams, n_text)
            load.grow_to(n_text)
            say(
                f"[{stem}] {path}: {n_text} text stream(s) decoding; waiting for steady memory"
            )
            st = wait_steady(pid, srv, min(n_text, seats), a.min_settle, a.max_settle)
            pr: dict = {
                "text_streams": n_text,
                "settle": {k: v for k, v in st.items() if k != "snapshot"},
                "before": st["snapshot"],
                "requests": [],
            }
            rec["paths"][path] = pr
            n_req = (
                max(
                    facts["vision_encoders"],
                    facts["vision_pool_size"] if path == "private" else 1,
                )
                + 1
            )
            before = st["snapshot"]
            prev = before
            for i in range(n_req):
                off0 = log_size()
                h0 = srv.health()
                r = vision_request(
                    srv,
                    uri,
                    stem if path == "private" else None,
                    a.vision_max_tokens,
                    a.vision_prompt,
                    a.vision_timeout,
                )
                if r.get("errors"):
                    # a server that does not answer within the timeout is read as it stands, then the run ends
                    r["stall_evidence"] = stall_evidence(srv, pid)
                    failed = f"{path} request {i + 1}: {r['errors'][0][:200]}"
                elif r.get("handler") != PATH_HANDLER[path]:
                    rec["notes"].append(
                        f"{path} request {i + 1} was served by {r.get('handler')!r}, not {PATH_HANDLER[path]!r}: "
                        "the path fell back (see the server log); its figures are the serving path's"
                    )
                elif not r.get("generatedTokens"):
                    rec["notes"].append(
                        f"{path} request {i + 1} wrote no tokens: its generation step was not exercised"
                    )
                time.sleep(a.after_wait)
                snap = snapshot(pid)
                h1 = srv.health()
                off1 = log_size()
                parsed = parse_log(log_segment(off0, off1), split_devices)
                comp = components_by_device(parsed, is_metal())
                entry = {
                    "i": i + 1,
                    "response": r,
                    "handler_ok": r.get("handler") == PATH_HANDLER[path],
                    "streams_live_before": h0.get("engineActiveStreams"),
                    "streams_live_after": h1.get("engineActiveStreams"),
                    "during": sampler.window(r["t0"], r["t1"] + a.after_wait),
                    "after": snap,
                    "delta_vs_previous": delta(snap, prev),
                    "delta_vs_path_before": delta(snap, before),
                    "log": parsed,
                    "components": comp,
                    "components_sum": sums(comp),
                }
                pr["requests"].append(entry)
                prev = snap
                say(
                    f"[{stem}] {path} request {i + 1}/{n_req}: handler {r.get('handler')} "
                    f"{r.get('seconds')} s, image tokens {parsed['image_tokens']}, delta {entry['delta_vs_previous']}, "
                    f"logged {entry['components_sum']}"
                )
                if r.get("errors"):
                    say(
                        f"[{stem}]   errors: {r['errors']}; evidence {r.get('stall_evidence')}"
                    )
                    break
            pr["first"] = account(pr["requests"][0])
            pr["all_copies"] = {
                "delta": delta(pr["requests"][-1]["after"], before),
                "components_sum": sums(
                    merge_components([q["components"] for q in pr["requests"]])
                ),
            }
            if failed:
                break
        rec["text_load"] = {
            "completions": len(load.done),
            "tokens": sum(load.done),
            "refused": load.refused,
            "errors": load.errors[:10],
        }
        say(f"[{stem}] stopping the text load")
        left = load.stop(
            wait=5 if failed else a.text_stop_wait
        )  # a stalled server finishes nothing
        rec["text_load"]["threads_left"] = left
        sampler.stop()
        rec["memory"]["end"] = snapshot(pid)
        rec["samples"] = sampler.series
        rec["outcome"] = f"vision request failed: {failed}" if failed else "measured"
    except KeyboardInterrupt:
        rec["outcome"] = f"interrupted (signal {interrupted['sig']})"
        say(rec["outcome"])
    except Exception as exc:  # noqa: BLE001
        rec["outcome"] = f"failed: {exc!r}"
        rec["traceback"] = traceback.format_exc()[-4000:]
        say(rec["outcome"])
    finally:
        if load is not None:
            load.stop_event.set()
        if sampler is not None:
            sampler.stop()
        if pid is not None:
            say(f"[{stem}] stopping server pid {pid}")
            rec.setdefault("boot", {})["stop"] = stop_pid(pid)
            # the pid file names a dead process only if the server could not remove it itself
            pid_file = Path("/tmp/llmvp.pid")
            try:
                if pid_file.read_text().strip() == str(pid) and not pid_alive(pid):
                    pid_file.unlink()
            except OSError:
                pass
        if had_pointer:
            pointer.write_text(old_pointer or "")
        elif pointer.exists():
            pointer.unlink()
        try:
            (out_dir / f"{stem}.server.log").write_text(log_segment(log_start))
        except OSError:
            pass
        for s, hnd in old_handlers.items():
            signal.signal(s, hnd)
        time.sleep(3)
        rec.setdefault("memory", {})["after_stop"] = snapshot(None)

    # 6a. one projector copy alone, in its own process: its weights and its encoder's buffers at the test image
    booted = bool(rec.get("boot", {}).get("pid"))
    if booted and not a.no_encoder:
        say(
            f"[{stem}] one projector copy alone: load and encode the test image in a process of its own"
        )
        rec["encoder_alone"] = internal(
            python,
            llmvp,
            ["--internal-encoder", a.config, "--image-side", str(a.image_side)],
            timeout=1800,
        )
        enc_stages = rec["encoder_alone"].get("stages") or {}
        steps = list(enc_stages)
        rec["encoder_alone"]["deltas"] = {
            f"{steps[i]}->{steps[i + 1]}": delta(
                enc_stages[steps[i + 1]], enc_stages[steps[i]]
            )
            for i in range(len(steps) - 1)
        }
    # 6b. llama.cpp's own sizing of a private context at vision_n_ctx and at the window (no_alloc: nothing allocated)
    if booted and not a.no_dry:
        rec["context_sizing"] = dry_sizing(
            python, llmvp, a.config, rec, facts, split_devices
        )
    rec["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
    return write(rec, out_dir, stem)


def merge_components(comps: list) -> dict:
    out: dict = {}
    for c in comps:
        for dev, kinds in c.items():
            for k, v in kinds.items():
                out.setdefault(dev, {})
                out[dev][k] = round(out[dev].get(k, 0.0) + v, 2)
    return out


def account(entry: dict) -> dict:
    """A path's first request: measured delta per device against what its log segment allocates, and the rest."""
    meas = {
        d: v
        for d, v in entry["delta_vs_path_before"].items()
        if re.fullmatch(r"\d+", d)
    }
    logged = entry["components_sum"]
    devs = sorted(set(meas) | {d for d in logged if d != "host"})
    return {
        "measured_delta_mib": meas,
        "logged_mib": logged,
        "unexplained_mib": {
            d: round(meas.get(d, 0) - logged.get(d, 0.0), 1) for d in devs
        },
        "components": entry["components"],
    }


def dry_sizing(
    python: str, llmvp: Path, config: str, rec: dict, facts: dict, split_devices: list
) -> dict:
    """llama.cpp's reserve for one private context at vision_n_ctx (checked against the logged allocation) and at
    the per-stream window, the held change's size."""
    # the private context the server built: on the private path's first request, or on a batched request that fell
    # back to the private path
    real = None
    for pr in rec.get("paths", {}).values():
        for q in pr.get("requests", []):
            for c in q["log"]["contexts"]:
                if c["params"].get("n_seq_max") == "1" and real is None:
                    real = c
    n_rs = int((real or {}).get("params", {}).get("n_rs_seq", 0) or 0)
    out: dict = {"real_private_context": real, "n_rs_seq": n_rs}
    window = int(rec["governor"]["held_change"]["vision_n_ctx"])
    # vision_n_ctx (checked against the logged allocation), the held change's window, and twice vision_n_ctx: three
    # points show which buffers grow with the context and how
    sizes = sorted({facts["vision_n_ctx"], 2 * facts["vision_n_ctx"], window})
    for n in sizes:
        say(
            f"[{facts['name']}] llama.cpp no_alloc sizing of a private context at n_ctx {n}"
        )
        r = internal(
            python,
            llmvp,
            ["--internal-dry", config, "--n-ctx", str(n), "--n-rs-seq", str(n_rs)],
            timeout=1800,
        )
        out[str(n)] = r
    # A sliding-window model whose private context inherits swa_full (a full-size cache for its window layers too):
    # what the same context would take with a windowed cache, the context the private path could use instead (not a
    # setting LLMVP offers; sized for the record)
    if facts.get("swa_full") and real and len(real.get("kv_lines") or []) >= 2:
        for n in sorted({facts["vision_n_ctx"], window}):
            say(
                f"[{facts['name']}] llama.cpp no_alloc sizing at n_ctx {n} with a windowed sliding-window cache"
            )
            r = internal(
                python,
                llmvp,
                [
                    "--internal-dry",
                    config,
                    "--n-ctx",
                    str(n),
                    "--n-rs-seq",
                    str(n_rs),
                    "--swa-window",
                ],
                timeout=1800,
            )
            out[f"{n}_swa_window"] = r
    return out


def write(rec: dict, out_dir: Path, stem: str) -> int:
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(rec, indent=1, default=str))
    with open(out_dir / "records.jsonl", "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    say(f"[{stem}] record: {path} ({rec.get('outcome')})")
    return 0 if rec.get("outcome") == "measured" else 1


# ── internal modes (run inside the llmvp tree, in their own process) ───────────────────────────────────────────────


def _jsonable(d: Any) -> Any:
    if isinstance(d, dict):
        return {str(k): _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    if isinstance(d, Path):
        return str(d)
    return d


def internal_price(name: str, held_window: Optional[int] = None) -> None:
    """The governor's price for ``name`` (core/resident_models.py, called, not re-implemented) and the config facts
    the measurement needs."""
    import dataclasses
    import logging

    sys.path.insert(0, os.getcwd())
    logging.basicConfig(level=logging.WARNING)
    from core.config import load_named_config, set_config, resolve_working_seats

    cfg = load_named_config(name)
    set_config(cfg)
    from core import resident_models as rm
    from core.context_probe import kv_bytes_per_token

    m = cfg.model
    per_tok = kv_bytes_per_token(str(m.path), m.kv_bytes_per_token_measured)
    shares = rm.split_shares(cfg)
    out: dict = {
        "config": {
            "name": m.name,
            "path": str(m.path),
            "mmproj_path": str(m.mmproj_path) if m.mmproj_path else None,
            "n_ctx": m.n_ctx,
            "model_max_context": m.model_max_context,
            "stream_context_limit": m.stream_context_limit,
            "vision_n_ctx": m.vision_n_ctx,
            "vision_pool_size": m.vision_pool_size,
            "vision_encoders": m.vision_encoders,
            "vision_batched": m.vision_batched,
            "vision_paths": list(m.vision_paths),
            "vision_image_max_tokens": m.vision_image_max_tokens,
            "vision_max_image_bytes": m.vision_max_image_bytes,
            "vision_projector_gpu": m.vision_projector_gpu,
            "vision_projector_device": m.vision_projector_device,
            "vision_first_request_bytes": m.vision_first_request_bytes,
            "split_mode": m.split_mode,
            "tensor_split": m.tensor_split,
            "main_gpu": m.main_gpu,
            "split_devices": (
                sorted(int(k) for k in shares) if shares else [int(m.main_gpu)]
            ),
            "n_batch": m.n_batch,
            "n_ubatch": m.n_ubatch,
            "flash_attn_type": m.flash_attn_type,
            "swa_full": m.swa_full,
            "kv_bytes_per_token_measured": m.kv_bytes_per_token_measured,
            "cache_strategy": cfg.cache_strategy,
            "seats": resolve_working_seats(cfg.resources),
            "speculative_type": getattr(m, "speculative_type", None),
            "host": cfg.app.host,
            "port": cfg.app.port,
            "knowledge_images": bool(cfg.knowledge.images),
        },
        "gpu_devices": rm.gpu_devices(),
        "kv_bytes_per_token_priced": per_tok,
        "projector_device": rm.projector_device(cfg),
        "vision_copies": dataclasses.asdict(rm.vision_copies(cfg)),
        "unmeasured_encoder_bytes": rm.UNMEASURED_ENCODER_BYTES,
    }
    cost = rm.vision_cost(cfg, per_tok)
    out["vision_cost_bytes"] = {**dataclasses.asdict(cost), "total": cost.total}
    paths = list(m.vision_paths)
    # what the governor holds today: the recorded figure where there is one, else the formula
    out["governor_first_request_bytes"] = {
        p: rm.first_vision_by_device(cfg, [p]) for p in paths
    }
    out["governor_first_request_all_paths_bytes"] = rm.first_vision_by_device(cfg)
    out["need_by_device_bytes"] = rm.need_by_device(cfg)
    # the formula alone (the recorded figure set aside): the same functions on a copy without it
    formula = cfg.model_copy(deep=True)
    formula.model.vision_first_request_bytes = None
    out["formula_first_request_bytes"] = {
        p: rm.first_vision_by_device(formula, [p]) for p in paths
    }
    # the held change: every private vision context at the per-stream window (--held-window: the window the
    # held change's own config gives, where it also moves n_ctx)
    window = int(held_window or m.stream_context_limit)
    held = formula.model_copy(deep=True)
    held.model.vision_n_ctx = window
    hcost = rm.vision_cost(held, per_tok)
    out["held_change"] = {
        "vision_n_ctx": window,
        "window_source": "--held-window" if held_window else "stream_context_limit",
        "vision_cost_bytes": {**dataclasses.asdict(hcost), "total": hcost.total},
        "formula_first_request_bytes": {
            p: rm.first_vision_by_device(held, [p]) for p in paths
        },
    }
    print(json.dumps(_jsonable(out)))


def internal_encoder(name: str, side: int) -> None:
    """One projector copy alone, in a process of its own: what it costs on its device, and what its encoder's compute
    buffer grows to at the test image. The text model is loaded vocab-only (no weights: mtmd binds the model only for
    its shape), the projector copy is made the way the server makes one (inference/vision_batched.MtmdEncoder, the
    config's device and token budget), then the image is encoded twice. ggml's DEBUG lines are captured too: they
    hold the allocator's "reallocating <dev> buffer from size X MiB to Y MiB", which the server's INFO log drops.
    """
    import logging

    sys.path.insert(0, os.getcwd())
    logging.basicConfig(level=logging.WARNING)
    from core.config import load_named_config, set_config

    cfg = load_named_config(name)
    set_config(cfg)
    m = cfg.model
    from inference.llama_compat import llama_class, ouro_module
    from inference.load_options import model_options
    from inference.vision_batched import MediaChunk, MtmdEncoder

    bundle = ouro_module().loaded()
    lines: list = []
    buf = {"s": ""}

    def cb(level: int, text: str) -> None:
        buf["s"] += text
        while "\n" in buf["s"]:
            ln, buf["s"] = buf["s"].split("\n", 1)
            lines.append(ln)

    bundle.set_log(cb)
    pid = os.getpid()
    stages: dict = {"start": snapshot(pid)}
    out: dict = {"image_side": side, "stages": stages}
    try:
        llama = llama_class()(
            str(m.path), model_options(m, vocab_only=True), None, seed=0
        )
        stages["model_vocab_only"] = snapshot(pid)
        enc = MtmdEncoder(
            str(m.mmproj_path),
            projector_device=m.vision_projector_device,
            use_gpu=bool(m.vision_projector_gpu),
            image_max_tokens=m.vision_image_max_tokens,
        )
        enc.ensure(llama._model)
        time.sleep(1)
        stages["projector_loaded"] = snapshot(pid)
        n_embd_inp = int(llama._model.int("n_embd_inp"))
        png = make_png(side, side)
        for k in (1, 2):
            segs = enc.tokenize_chunks(
                enc.marker + "\nDescribe this image.", [png], add_special=True
            )
            media = [x for x in segs if isinstance(x, MediaChunk)]
            for seg in media:
                emb = enc.encode(seg, n_embd_inp)
                out.setdefault("image_tokens", []).append(int(seg.n_tokens))
                out["embedding_floats"] = int(getattr(emb, "size", 0))
            for seg in media:
                try:
                    seg.free()
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(1)
            stages[f"after_encode_{k}"] = snapshot(pid)
        enc.close()
        time.sleep(1)
        stages["projector_closed"] = snapshot(pid)
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)[:600]
        out["traceback"] = traceback.format_exc()[-2000:]
    text = "\n".join(lines)
    out["log"] = parse_log(text, [])
    out["log_excerpt"] = [
        ln
        for ln in lines
        if re.search(
            r"realloc|compute buffer|model size|CLIP using|warmup|image_max_pixels|n_tokens_batch|input buffer",
            ln,
        )
    ][:60]
    print(json.dumps(_jsonable(out)))


def internal_dry(
    name: str, n_ctx: int, n_rs_seq: int, swa_window: bool = False
) -> None:
    """llama.cpp's sizing of one private vision context of ``n_ctx`` cells on ``name``'s model: the model loaded
    with no_alloc (no weights, KV or compute buffer is allocated) and a context built from the config's context
    options the way the private path's sibling is (n_seq_max 1, n_ctx replaced, the primary's n_rs_seq); every
    llama.cpp log line is captured and parsed."""
    import logging

    sys.path.insert(0, os.getcwd())
    logging.basicConfig(level=logging.WARNING)
    from core.config import load_named_config, set_config

    cfg = load_named_config(name)
    set_config(cfg)
    m = cfg.model
    if m.ouro_env:
        os.environ.update({str(k): str(v) for k, v in dict(m.ouro_env).items()})
    from inference.llama_compat import llama_class, ouro_module
    from inference.load_options import context_options, model_options

    bundle = ouro_module().loaded()
    lines: list = []
    buf = {"s": ""}

    def cb(level: int, text: str) -> None:
        buf["s"] += text
        while "\n" in buf["s"]:
            ln, buf["s"] = buf["s"].split("\n", 1)
            lines.append(ln)

    bundle.set_log(cb)
    mo = model_options(m)
    # no_alloc places every tensor without allocating it; llama.cpp asserts against no_alloc with mmap, and nothing is
    # read, so the file is not mapped either
    mo["no_alloc"] = True
    mo["load_mode"] = "none"
    co = context_options(
        m, n_seq_max=1, n_threads=cfg.resources.cpu_threads, n_rs_seq=n_rs_seq
    )
    co = dict(co, n_ctx=int(n_ctx), n_seq_max=1)
    if swa_window:
        co["swa_full"] = False
    err = None
    try:
        Llama = llama_class()
        inst = Llama(str(m.path), mo, co, seed=0, verbose=False)
        inst.close()
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)[:600]
    text = "\n".join(lines)
    shares = None
    try:
        from core import resident_models as rm

        shares = rm.split_shares(cfg)
    except Exception:  # noqa: BLE001
        pass
    split_devices = sorted(int(k) for k in shares) if shares else [int(m.main_gpu)]
    parsed = parse_log(text, split_devices)
    out = {
        "n_ctx": n_ctx,
        "n_rs_seq": n_rs_seq,
        "context_options": co,
        "error": err,
        "contexts": parsed["contexts"],
        "log_excerpt": [
            ln
            for ln in lines
            if re.search(
                r"llama_context|llama_kv_cache|llama_memory|sched_reserve|compute buffer|KV buffer|RS buffer|no_alloc",
                ln,
            )
        ][:80],
    }
    print(json.dumps(_jsonable(out)))


# ── command line ───────────────────────────────────────────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "config", nargs="?", help="LLMVP config name (a file stem, or family/stem)"
    )
    ap.add_argument(
        "--llmvp-dir",
        default=str(DEFAULT_LLMVP),
        help="the llmvp/ directory to boot (default: this repo's)",
    )
    ap.add_argument(
        "--python",
        default=None,
        help="interpreter that runs LLMVP (default: the one running this)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="where records go (default: dev/vision_cost/results_<host>_<date>/)",
    )
    ap.add_argument(
        "--image-side",
        type=int,
        default=4096,
        help="test image side in pixels (default 4096)",
    )
    ap.add_argument(
        "--vision-max-tokens",
        type=int,
        default=64,
        help="answer budget of each vision request",
    )
    ap.add_argument(
        "--vision-prompt",
        default=VISION_PROMPT,
        help="the vision request's text (PaddleOCR: 'OCR:')",
    )
    ap.add_argument(
        "--vision-timeout",
        type=float,
        default=600,
        help="seconds a vision request may take; past it the server is read as stalled and the run ends",
    )
    ap.add_argument(
        "--paths",
        default=None,
        help="comma list of the paths to measure, in the config's order (default: every path the config serves)",
    )
    ap.add_argument(
        "--text-streams",
        type=int,
        default=None,
        help="cap the text streams of the load (default: every seat; the batched path: every seat but one). "
        "0 measures vision on an idle server",
    )
    ap.add_argument(
        "--text-max-tokens",
        type=int,
        default=1536,
        help="budget of each text completion of the load",
    )
    ap.add_argument(
        "--min-settle",
        type=float,
        default=20,
        help="seconds of text load before 'before' is read",
    )
    ap.add_argument(
        "--max-settle",
        type=float,
        default=240,
        help="give up waiting for steady memory after this",
    )
    ap.add_argument(
        "--after-wait",
        type=float,
        default=3,
        help="seconds after a response before memory is read",
    )
    ap.add_argument(
        "--text-stop-wait",
        type=float,
        default=600,
        help="seconds to let text completions finish",
    )
    ap.add_argument(
        "--boot-timeout", type=float, default=2400, help="seconds to wait for health ok"
    )
    ap.add_argument(
        "--max-idle-mib",
        type=int,
        default=1024,
        help="refuse when a card already uses more (CUDA)",
    )
    ap.add_argument(
        "--max-app-mib",
        type=int,
        default=512,
        help="refuse when another process holds more (CUDA)",
    )
    ap.add_argument(
        "--no-dry",
        action="store_true",
        help="skip llama.cpp's no_alloc sizing at the window",
    )
    ap.add_argument(
        "--held-window",
        type=int,
        default=None,
        help="the private context size the held change gives (default: the config's per-stream window, "
        "stream_context_limit); for a config the held change also moves n_ctx on, its new window",
    )
    ap.add_argument("--internal-price", metavar="CONFIG", help=argparse.SUPPRESS)
    ap.add_argument(
        "--no-encoder", action="store_true", help="skip the projector-alone measurement"
    )
    ap.add_argument("--internal-dry", metavar="CONFIG", help=argparse.SUPPRESS)
    ap.add_argument("--internal-encoder", metavar="CONFIG", help=argparse.SUPPRESS)
    ap.add_argument("--n-ctx", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--n-rs-seq", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--swa-window", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.internal_price:
        internal_price(a.internal_price, a.held_window)
        return 0
    if a.internal_dry:
        internal_dry(a.internal_dry, a.n_ctx, a.n_rs_seq, a.swa_window)
        return 0
    if a.internal_encoder:
        internal_encoder(a.internal_encoder, a.image_side)
        return 0
    if not a.config:
        ap.error("name a config")
    return measure(a)


if __name__ == "__main__":
    sys.exit(main())
