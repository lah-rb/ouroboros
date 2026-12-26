"""``ouroboros.py mission clean``: the one command that removes a mission's state
(the operator, 2026-12-25: "The deletion shape looks good and the decision
suggestion you made I would like to take.").

  model.py      what every part speaks: the subject, items, states, refusals
  holders.py    THE REGISTRY: each store that keeps something for a mission, and
                the stores of the same places that cannot say whose a thing is
  citations.py  what else names the mission: tier batches, keys, written records
  receipts.py   the append-only log of what was archived or deleted
  engine.py     the inventory, the refusals, and the archive or the deletion
  cli.py        the command

A store that keeps new state for a mission registers it in holders.py;
tests/test_mission_clean_registry.py fails until it does.
"""
