# output_contract: what enforcing a step's `publishes` would find

The runtime merges every context update an action returns, whether or not the step's `publishes` names it. The
proposal is to refuse an unnamed one and to require each named one on every success path. This is the dry run that
prices it (2026-12-30). It refuses nothing, and `ouroboros.py lint-flows` does not run it.

- `returns.py` reads an action's source and says, for each return path, which keys it always carries, which it may
  carry, and what it could not read. It follows helpers, `**` merges, literal loops, in-place writes and step params.
- `findings.py` compares that with every compiled step and names who could read the key afterwards, following only
  the routes that return can take.
- `observer.py` records the same at run time, through `agent.runtime.observe_merges` (None in a served mission).
- `readings.tsv` holds the verdicts given by reading the code; one that matches no finding any more stops the tool.

Run from the repository root:

    python -m dev.output_contract smoke SMOKE.json
    python -m pytest -q tests -p dev.output_contract.pytest_plugin --output-contract TESTS.json
    python -m dev.output_contract worklist OUT_DIR --observed SMOKE.json TESTS.json

`cli-smoke` executes no flow step, so there is nothing for the observer to see there.

Kinds: `undeclared` (returned, not named), `missing` (named, absent on some return that does not report a failure),
`never` (named, returned on no path), `dynamic` (keys taken from data at run time).
Classes: (a) declare it, for `missing` as an output that may be absent; (b) stop returning it, or drop the
declaration; (c) likely a defect; (d) not decided without reading.

Limits: a branch the walk cannot rule out counts as possible, so a `missing` row may be infeasible (`has_next` false
exactly when the key is absent); keys a parent reads through a child's `returns` are followed one level up; a flow
that runs in a subprocess is not observed.
