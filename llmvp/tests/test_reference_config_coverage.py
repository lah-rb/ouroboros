"""reference.yaml must document every schema field.

README.LLM.md makes the pydantic schema the source of truth and requires
config.py changes to be mirrored here — but nothing enforced it, and the
2026-07-30 audit found **22 of 122 fields undocumented**, including the whole
memory-budget group (`kv_preflight_gb`, `model_max_context`,
`probe_verified_n_ctx`, `probe_verified_weights_bytes`,
`kv_bytes_per_token_measured`) that the context probe writes back and that the
new-model procedure depends on.

A reference that silently drifts is worse than no reference: it reads as
complete.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import BaseModel

import core.config as C

REFERENCE = Path(__file__).resolve().parents[1] / "configs" / "reference.yaml"


def _schema_fields() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name in dir(C):
        obj = getattr(C, name)
        if (
            isinstance(obj, type)
            and issubclass(obj, BaseModel)
            and obj is not BaseModel
        ):
            for field in obj.model_fields:
                out.append((obj.__name__, field))
    return sorted(set(out))


@pytest.mark.parametrize("model_name,field", _schema_fields(), ids=lambda v: str(v))
def test_every_schema_field_is_documented(model_name, field):
    text = REFERENCE.read_text()
    assert re.search(rf"(^|[\s#]){re.escape(field)}\s*:", text, re.M), (
        f"{model_name}.{field} is missing from configs/reference.yaml — "
        "README.LLM.md requires config.py changes to be mirrored there"
    )


def test_every_tool_the_new_model_guide_runs_is_an_llmvp_flag():
    """The guide at the top of reference.yaml is a procedure: its steps run
    `llmvp.py --<tool>` commands. A step naming a flag that llmvp.py no
    longer has goes stale silently, so each one must be a tool flag
    (llmvp.TOOL_FLAGS)."""
    import llmvp

    text = REFERENCE.read_text()
    guide = text[: text.index("\nmodel:")]
    named = set(re.findall(r"llmvp\.py (--[a-z][a-z-]*)", guide))
    assert named, "the guide names no llmvp.py tool"
    assert named <= set(llmvp.TOOL_FLAGS), sorted(named - set(llmvp.TOOL_FLAGS))
