"""Remote OCR: the layout model served beside a remote paddle (layout_server.py),
selected by the mission's ocr route, and the layout wire format.
"""

from __future__ import annotations

import importlib.util
import os
import types

import numpy as np

from agent.actions.extraction_actions import _ocr_route_argv

REMOTE = {
    "ocr": {"endpoint": "http://192.168.1.76:8008/graphql", "model": "paddle-ocr-vl"}
}

_WIRE = os.path.join(
    os.path.dirname(__file__), "..", "tools", "pdf_extract", "layout_wire.py"
)
_spec = importlib.util.spec_from_file_location("_layout_wire", _WIRE)
wire = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wire)


def test_the_route_hands_the_tool_its_layout_server():
    fx = types.SimpleNamespace(
        _inference_domain="ocr",
        _llmvp_domains={
            "ocr": {**REMOTE["ocr"], "layout_endpoint": "http://192.168.1.76:8010/"}
        },
    )
    assert _ocr_route_argv(fx) == [
        "--llmvp-url", "http://192.168.1.76:8008",
        "--model", "paddle-ocr-vl",
        "--layout-url", "http://192.168.1.76:8010",
    ]  # fmt: skip
    fx._llmvp_domains = REMOTE
    assert "--layout-url" not in _ocr_route_argv(fx)


def test_the_wire_is_lossless_for_what_the_pipeline_sends():
    img = (np.arange(2 * 3 * 3) % 256).astype(np.uint8).reshape(2, 3, 3)
    assert np.array_equal(wire.decode_image(wire.encode_image(img)), img)
    kw = {
        "threshold": {0: 0.3, 7: 0.5},
        "layout_unclip_ratio": (1.0, 1.2),
        "layout_nms": True,
        "boxes": [
            {"score": np.float32(0.9), "polygon_points": np.ones((4, 2), np.float32)}
        ],
    }
    back = wire.decode_value(wire.encode_value(kw))
    assert back["threshold"] == {0: 0.3, 7: 0.5} and back["layout_unclip_ratio"] == (
        1.0,
        1.2,
    )
    pp = back["boxes"][0]["polygon_points"]
    assert pp.dtype == np.float32 and np.array_equal(pp, np.ones((4, 2)))
