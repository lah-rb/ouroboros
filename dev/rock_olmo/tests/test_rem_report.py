"""rem_report (§31e, r60): the registered rules and the clean-remainder read on planted chains."""

from __future__ import annotations

import rem_report as R


def test_the_registered_rules():
    assert R.pays(0.52, 0.39) == "THE ROW PAYS" and R.pays(0.45, 0.39) == "THE ROW DOES NOT PAY TEN POINTS" and R.pays(None, 0.39) == "no read"
    assert R.within(0.90, 0.914, 0.03) == "WITHIN" and R.within(0.85, 0.914, 0.03) == "OUTSIDE" and R.within(0.93, 0.90, 0.03) == "WITHIN"
    assert R.within(None, 0.9, 0.03) == "no read"


def test_the_second_name_is_read_on_clean_remainders_only():
    cs = [{"first": True, "left": R.fr.CLEAN, "end": "the second name right"}, {"first": True, "left": R.fr.CLEAN, "end": "the second name wrong"},
          {"first": True, "left": "first-phase bands still in it", "end": "the second name right"}, {"first": False, "end": "the first name wrong"}]
    assert len(R.clean(cs)) == 2 and R.second(cs) == 0.5 and R.second([]) is None
