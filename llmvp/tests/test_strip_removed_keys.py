"""The integration script that strips the keys vision step 5 removed
(dev/vision_step45/strip_removed_keys.py, 2026-12-21).

The config branches of step 4 were written while vision_batched, vision_n_ctx,
vision_pool_size and the private first-request figure were live; once the
removal branch is merged the loader refuses each by name. The script strips them
from the merged configs and must keep every other comment: a removed key's
attached comment goes only when it is one of the blocks known to explain nothing
but that key. These pin that on files shaped like the branches' own; the last
test runs it over a file and loads the result through LLMVP's loader.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "dev"
    / "vision_step45"
    / "strip_removed_keys.py"
)


@pytest.fixture(scope="module")
def strip():
    spec = importlib.util.spec_from_file_location("strip_removed_keys", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def _run(strip, tmp_path, text: str):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    lines, report = strip.strip(path)
    return "\n".join(lines) + "\n", report


# The vision-configs-mac shape: a long block above `vision_batched: true` that
# explains the gating and the seats (it stays), the window line under the
# projector, a flow figure with both members.
MAC = """\
# header: vision_n_ctx serves the private fallback (a top-level comment stays)
extends: qwen3.8-27b
model:
  # the projector's notes
  mmproj_path: /m/mmproj-F16.gguf
  vision_n_ctx: 8192
  # ON THE BATCHED PATH since 2026-12-21 (reference.yaml, V2): gated on the Mac,
  # one seat shared with text.
  vision_batched: true
  vision_batched_max_streams: 1  # the seats (V2: seats >= vision streams)
  # THE BATCHED PATH'S, measured there 2026-12-21.
  vision_first_request_bytes: {batched: {0: 1411383296}, private: {0: 2713714688}}
  vision_image_roots:
    - "~/corpora"
generation:
  vision_n_ctx_note: kept  # not the model section, never touched
"""


def test_the_removed_keys_go_and_every_other_comment_stays(strip, tmp_path):
    out, report = _run(strip, tmp_path, MAC)
    assert out == MAC.replace("  vision_n_ctx: 8192\n", "").replace(
        "  vision_batched: true\n", ""
    ).replace(
        "{batched: {0: 1411383296}, private: {0: 2713714688}}",
        "{batched: {0: 1411383296}}",
    )
    assert [c.line for c in report.changes] == [6, 9, 12]
    # the gating block above vision_batched is not known to be key-only: kept
    assert report.kept_comments == [
        (
            "vision_batched",
            7,
            "# ON THE BATCHED PATH since 2026-12-21 (reference.yaml, V2): gated on the Mac,",
        )
    ]
    assert yaml.safe_load(out)["model"]["vision_batched_max_streams"] == 1


def test_a_key_only_comment_goes_with_its_key(strip, tmp_path):
    """qwen3.8-27b-cuda on vision-configs-mac: the block says only why it
    stated vision_batched: false."""
    first = next(iter(strip.KEY_ONLY_COMMENTS))
    text = (
        "extends: qwen3.8-27b\n"
        "model:\n"
        "  mmproj_path: null\n"
        "  # Nor the base's first vision request figure: refused without a projector.\n"
        "  vision_first_request_bytes: null\n"
        f"  {first}\n"
        "  # and the batched engine would still seat an empty vision head for it.\n"
        "  vision_batched: false\n"
        "  n_ctx: 262144\n"
    )
    out, report = _run(strip, tmp_path, text)
    assert out == (
        "extends: qwen3.8-27b\n"
        "model:\n"
        "  mmproj_path: null\n"
        "  # Nor the base's first vision request figure: refused without a projector.\n"
        "  vision_first_request_bytes: null\n"
        "  n_ctx: 262144\n"
    )
    assert report.kept_comments == []


@pytest.mark.parametrize(
    "line, want",
    [
        ("{private: {0: 7797211136}}", "null"),
        ("{private: {0: 1}, batched: {0: 2, 1: 3}}", "{batched: {0: 2, 1: 3}}"),
        ("{batched: {0: 2}}  # measured", "{batched: {0: 2}}  # measured"),
        ("null", "null"),
    ],
    ids=["private-only-is-null", "batched-kept", "untouched", "null"],
)
def test_the_figure_loses_its_private_member(strip, tmp_path, line, want):
    """A figure left with no member becomes null, not absent: a variant keeps
    overriding its parent's figure (absent, it would inherit another
    machine's)."""
    text = f"model:\n  vision_first_request_bytes: {line}\n"
    out, _ = _run(strip, tmp_path, text)
    assert out == f"model:\n  vision_first_request_bytes: {want}\n"


def test_the_block_form_figure(strip, tmp_path):
    text = (
        "model:\n"
        "  vision_first_request_bytes:\n"
        "    batched: {0: 4194304, 1: 3661627392}\n"
        "    private: {0: 1201668096, 1: 1199570944}\n"
        "  vision_image_roots: []\n"
    )
    out, _ = _run(strip, tmp_path, text)
    assert out == (
        "model:\n"
        "  vision_first_request_bytes:\n"
        "    batched: {0: 4194304, 1: 3661627392}\n"
        "  vision_image_roots: []\n"
    )
    only_private = (
        "model:\n"
        "  vision_first_request_bytes:\n"
        "    private:\n"
        "      0: 3917479936\n"
        "  n_ctx: 4096\n"
    )
    out, _ = _run(strip, tmp_path, only_private)
    assert out == "model:\n  vision_first_request_bytes: null\n  n_ctx: 4096\n"


def test_the_3060_shape_keeps_its_projector_notes(strip, tmp_path):
    """vision-configs-3060 (work in progress 2026-12-21): V1 notes above
    vision_batched, the pool size under the stream cap."""
    text = (
        "extends: paddle-ocr-vl\n"
        "model:\n"
        "  name: paddle-ocr-vl-3060\n"
        "  # V1 (the projector's header, 2026-12-21): the largest image is 980 x 980 px.\n"
        "  vision_batched: true\n"
        "  # THE POOL (2026-12-21)\n"
        "  n_ctx: 34304\n"
        "  vision_batched_max_streams: 6\n"
        "  vision_pool_size: 4\n"
        "  # TWO COPIES (4 until 2026-12-21). The private path's four contexts share them.\n"
        "  vision_encoders: 2\n"
        "\n"
        "resources:\n"
        "  max_concurrent_requests: 6\n"
    )
    out, report = _run(strip, tmp_path, text)
    assert out == text.replace("  vision_batched: true\n", "").replace(
        "  vision_pool_size: 4\n", ""
    )
    assert [k for k, _, _ in report.kept_comments] == ["vision_batched"]
    # the prose that became history is listed for a person to read
    assert any("private path" in line for _, line in report.mentions)


def test_a_second_run_changes_nothing(strip, tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(MAC)
    assert strip.main([str(path)]) == 0
    once = path.read_text()
    assert strip.main([str(path), "--check"]) == 0, "nothing left to strip"
    assert path.read_text() == once


def test_check_writes_nothing_and_says_so(strip, tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(MAC)
    assert strip.main([str(path), "--check"]) == 1
    assert path.read_text() == MAC


def test_a_stripped_config_loads(strip, tmp_path):
    """The result is a config LLMVP's loader accepts: no removed key is left
    for it to refuse."""
    from conftest import make_config

    import core.config as C

    raw = make_config().model_dump(mode="json", exclude_none=True)
    raw["model"].update(
        {
            "mmproj_path": "/m/mmproj.gguf",
            "vision_n_ctx": 8192,
            "vision_pool_size": 2,
            "vision_batched": True,
            "vision_first_request_bytes": {"batched": {0: 5}, "private": {0: 6}},
        }
    )
    with pytest.raises(ValueError, match="went with the private vision path"):
        C.Config(**raw)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw, default_flow_style=False, sort_keys=False))
    assert strip.main([str(path)]) == 0
    stripped = yaml.safe_load(path.read_text())
    cfg = C.Config(**stripped)
    assert cfg.model.vision_first_request_bytes == {"batched": {0: 5}}
    assert cfg.model.vision_paths == ("batched",)
