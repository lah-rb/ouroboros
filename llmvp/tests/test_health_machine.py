"""Health names the machine the server serves on (2026-12-15).

WHY. A tier arm runs for a fixed wall of time, so the machine decides how
much work a model gets done, and records made on different machines are not
like for like (operator, 2026-12-15: "tiers now need the machine noted in the
recorded write up"). The tier runner asks the server it booted, because the
server sees the cards it was given: the rig with one 3090 must read
differently from the rig with two, and both from the Mac.

Pinned:
  - ``health { machine }`` carries the host, the memory kind, the host's
    memory and each GPU's ggml name, product and memory (MiB);
  - the Mac reads as unified memory with the host's memory;
  - a health poll that does not name the field never reads the GPU table;
  - the public face does not offer it (no host name to the public).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

GIB = 2**30

RIG = [
    {
        "index": i,
        "name": f"CUDA{i}",
        "description": "NVIDIA GeForce RTX 3090",
        "free_bytes": 3 * GIB,
        "total_bytes": 24 * GIB,
    }
    for i in range(2)
]
MAC = [
    {
        "index": 0,
        "name": "MTL0",
        "description": "Apple M1 Ultra",
        "free_bytes": 100 * GIB,
        "total_bytes": 113 * GIB,
    }
]

_MACHINE = (
    "{ health { machine { host unifiedMemory hostMemoryMib"
    " gpus { name description totalMib } } } }"
)


@pytest.fixture
def host(monkeypatch):
    """The server's host: its name, memory kind, memory and GPU table, and a
    count of the GPU-table reads."""
    import socket

    import psutil

    import api.graphql_api as gql
    from core import resident_models

    reads: list[int] = []
    box = SimpleNamespace(name="rig", unified=False, ram=128 * GIB, gpus=RIG)

    def gpus():
        reads.append(1)
        return list(box.gpus)

    monkeypatch.setattr(resident_models, "gpu_devices", gpus)
    monkeypatch.setattr(resident_models, "is_unified_memory", lambda: box.unified)
    monkeypatch.setattr(socket, "gethostname", lambda: box.name)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(total=box.ram)
    )
    monkeypatch.setattr(
        gql,
        "get_health_status",
        lambda: {"status": "ok", "pool_size": 2, "available_instances": 2},
    )
    box.reads = reads
    return box


def _health(query: str) -> dict:
    import api.graphql_api as gql

    result = asyncio.run(gql.schema.execute(query))
    assert result.errors is None, result.errors
    return result.data["health"]


def test_health_names_the_rig_and_both_its_cards(host):
    assert _health(_MACHINE)["machine"] == {
        "host": "rig",
        "unifiedMemory": False,
        "hostMemoryMib": 131072,
        "gpus": [
            {
                "name": f"CUDA{i}",
                "description": "NVIDIA GeForce RTX 3090",
                "totalMib": 24576,
            }
            for i in range(2)
        ],
    }


def test_the_rig_with_one_card_reads_differently(host):
    host.gpus = RIG[:1]
    assert [g["name"] for g in _health(_MACHINE)["machine"]["gpus"]] == ["CUDA0"]


def test_the_mac_reads_as_unified_memory(host):
    host.name, host.unified, host.gpus = "mac", True, MAC
    machine = _health(_MACHINE)["machine"]
    assert (machine["host"], machine["unifiedMemory"], machine["hostMemoryMib"]) == (
        "mac",
        True,
        131072,
    )
    assert machine["gpus"] == [
        {"name": "MTL0", "description": "Apple M1 Ultra", "totalMib": 113 * 1024}
    ]


def test_a_health_poll_that_does_not_ask_never_reads_the_gpu_table(host):
    """The 30-second polls (the tier runner's, the agent watchdog's) name
    other fields; the GPU table is read only for a query that names it."""
    assert _health("{ health { status poolSize } }") == {
        "status": "ok",
        "poolSize": 2,
    }
    assert host.reads == []
    _health(_MACHINE)
    assert host.reads == [1]


@pytest.mark.asyncio
async def test_the_public_face_does_not_offer_it(installed_config, host):
    from api import public_face

    schema = public_face.build_schema(installed_config.graphql)
    result = await schema.execute("{ health { status machine { host } } }")
    assert result.data is None
    refusal = "Cannot query field 'machine' on type 'HealthStatus'."
    assert any(e.message.startswith(refusal) for e in result.errors or ())
    assert host.reads == []
