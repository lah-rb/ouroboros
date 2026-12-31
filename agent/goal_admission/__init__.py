"""Goal admission: what a proposed goal is to the goals a mission already has.

    contract.py     THE SCHEMA, in this one place: the replies the step accepts and
                    every cause for refusing one, and what each verdict obliges the
                    caller to do
    ledger.py       the mission's record of proposals and decisions, and its only
                    writer
    proposal.py     which goals a proposal can be matched to
    view.py         what the step is shown
    step.py         the two turns: name the closest goals, then decide
    obligations.py  each verdict carried out on a mission

THE FAULT IT ANSWERS (qwen3.8's open polish arm, December 2026). A mission's goals
grew from 41 to 153. Read one by one, 42 of the 112 added were new; the others
repeated, extended or reversed an earlier goal. The steps that proposed them were
shown the goals and mostly saw the overlap, but their replies could only add.

IN A MISSION. The polish harvest, the directive planner and the quality harvest propose
goals; the phase ladder's ``admission`` rule sends the mission to the one step that
admits them (agent/actions/admission_actions.py). A reversal goes on to the design pass
(replan.cue, rule_on_reversal). dev/goal_admission/ measures the step on the mission
above.

A FIELD ADDED TO ONE VERDICT is a change in contract.py, prompts/goal_admission/
decide.yaml and obligations.py: the ledger keeps the reply whole, whatever its fields.
"""
