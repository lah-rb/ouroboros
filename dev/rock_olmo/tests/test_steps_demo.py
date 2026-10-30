"""The step demo's page builder (steps_demo/build_page.py): the data goes in once, unable to close its script tag."""

from __future__ import annotations

import importlib.util
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("steps_build_page", os.path.join(HERE, "steps_demo", "build_page.py"))
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def test_build_inlines_the_fonts_and_escapes_closing_tags_in_the_data():
    row = {"type": "sample", "prompt": "<sample>\n<phase><species>Calcite</species></phase>\n</sample></script>"}
    page = bp.build("<title>t</title><!--@@FONTS@@--><script id=\"steps-data\" type=\"application/json\">@@DATA@@</script>", json.dumps(row))
    data = page.split('type="application/json">', 1)[1].rsplit("</script>", 1)[0]
    assert "</" not in data and json.loads(data)["prompt"] == row["prompt"]
    assert "@font-face" in page and "@@" not in page


def test_the_template_carries_each_token_once():
    t = open(os.path.join(HERE, "steps_demo", "template.html"), encoding="utf-8").read()
    assert t.count("<!--@@FONTS@@-->") == 1 and t.count("@@DATA@@") == 1 and t.lstrip().startswith("<title>")
