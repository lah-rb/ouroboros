"""The curator doc's in-process state has one owner, agent/actions/curate_doc.py:
the claims, the size cache and its in-flight measurements, the script and
engine-floor maps and the doc forms. Every lane that reads them (curation,
the oversize cut, the balancer, translation, the pack windows) reaches the
module's own objects; none keeps a copy."""

import sys

import agent.actions.curate_doc as cd
import agent.actions.curation_actions as ca
import agent.actions.oversize_cut  # noqa: F401 -- loaded so a copy it made would show
import agent.actions.pack_windows  # noqa: F401
import agent.actions.translation_actions  # noqa: F401
import agent.scheduler.balancer  # noqa: F401

STATE = (
    "CURATE_CLAIMS",
    "DOC_SIZE_CACHE",
    "_SIZE_INFLIGHT",
    "SCRIPT_DENSE",
    "_ENGINE_FLOOR",
    "DOC_FORMS",
)
#: The names the same state had while it lived in curation_actions.
FORMER = (
    "_CURATE_CLAIMS",
    "_CURATE_DOC_CACHE",
    "_SIZE_INFLIGHT",
    "_SCRIPT_DENSE",
    "_ENGINE_FLOOR",
    "_DOC_FORMS",
)


def _agent_modules():
    return [
        (name, mod)
        for name, mod in list(sys.modules.items())
        if mod is not None and name.startswith(("agent.", "tools."))
    ]


def test_no_other_module_binds_or_copies_the_state():
    for name in STATE:
        obj = getattr(cd, name)
        assert isinstance(obj, (set, dict))
        for mod_name, mod in _agent_modules():
            if mod is cd:
                continue
            attrs = vars(mod)
            assert not any(v is obj for v in attrs.values()), (name, mod_name)
            assert name not in attrs and FORMER[STATE.index(name)] not in attrs, (
                name,
                mod_name,
            )


def test_curation_works_on_the_owners_objects():
    cd.CURATE_CLAIMS.update({"k1", "k2"})
    try:
        ca.release_curate_keys(["k1"])
        assert "k1" not in cd.CURATE_CLAIMS and "k2" in cd.CURATE_CLAIMS
    finally:
        cd.CURATE_CLAIMS.difference_update({"k1", "k2"})
