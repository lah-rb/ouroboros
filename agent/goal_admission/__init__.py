"""Goal admission: what a proposed goal is to the goals a mission already has.

    contract.py     THE SCHEMA, in this one place: the replies the step accepts and
                    every cause for refusing one, and what each verdict obliges the
                    caller to do
    proposal.py     what is being admitted, and what is known of an existing goal
    view.py         what the step is shown
    step.py         the two turns: name the closest goals, then decide
    obligations.py  each verdict carried out on a mission

THE FAULT IT ANSWERS (qwen3.8's open polish arm, December 2026). A mission's goals
grew from 41 to 153. Read one by one, 42 of the 112 added were new; the others
repeated, extended or reversed an earlier goal. The steps that proposed them were
shown the goals and mostly saw the overlap, but their replies could only add.

NOT WIRED YET. The three places that append goals (action_harvest_polish_findings,
action_derive_directive_goals, action_harvest_quality_findings) do not call it;
dev/goal_admission/ measures it on that mission first.
"""
