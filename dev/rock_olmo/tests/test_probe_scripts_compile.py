"""Every probe script and the demo's precompute must compile. The §26b pipeline (2026-10-27) lost its first readouts to a
SyntaxError in probe_xml2.main (a `global` placed after the name's first use) that nothing in the suite imported; the
three probes that import probe_xml2 died with it. Compiling catches that class without running or importing anything."""

import glob
import os

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = sorted(glob.glob(os.path.join(HERE, "probe_*.py"))) + [os.path.join(HERE, "candle_demo", "precompute.py")]


@pytest.mark.parametrize("path", SCRIPTS, ids=os.path.basename)
def test_the_script_compiles(path):
    with open(path, encoding="utf-8") as fh:
        compile(fh.read(), path, "exec")


def test_the_list_covers_the_pipeline_probes():
    names = {os.path.basename(p) for p in SCRIPTS}
    assert {"probe_xml2.py", "probe_sort.py", "probe_modality.py", "probe_resolution.py", "precompute.py"} <= names
