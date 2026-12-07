"""The framework names no tool: load_tools imports the tool modules the
package holds, and skips its own modules."""

import sys

import tools


def test_a_module_placed_in_the_package_is_loaded_and_the_framework_is_not(
    tmp_path, monkeypatch
):
    (tmp_path / "placed_tool.py").write_text("LOADED = True\n", encoding="utf-8")
    (tmp_path / "_private.py").write_text("raise RuntimeError\n", encoding="utf-8")
    monkeypatch.setattr(tools, "__path__", [*tools.__path__, str(tmp_path)])
    monkeypatch.delitem(sys.modules, "tools.placed_tool", raising=False)
    try:
        loaded = tools.load_tools()
        assert "placed_tool" in loaded
        assert sys.modules["tools.placed_tool"].LOADED
        assert "_private" not in loaded
        assert not {"registry", "protocol"} & set(loaded)
    finally:
        sys.modules.pop("tools.placed_tool", None)
