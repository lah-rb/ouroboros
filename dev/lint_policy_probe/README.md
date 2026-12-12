# Lint-policy probe

What the model and the framework do with each ruff code the write gate can hand over, so the owner can set
each code's row in `flows/shared/check_policy.cue` (blocks until fixed / one pass / note) from data.

- `cases.py`: 73 cases over 35 codes. Each is a four-module inventory program (`main.py`, `store.py`,
  `util.py`, `feature.py`) seeded with one finding, with its ground truth stated (smoke crash, crash on the
  other path, behaviour change, or nothing) and checked by running it. The codes are ruff 0.15.10's default
  selection (E4, E7, E9, F) as the gate runs it (`ruff format -q`, then `ruff check --fix`), minus those the
  gate fixes itself or that only arrive as a syntax failure (`--validate` lists them).
- `probe.py`: per case, a scratch workspace and mission; the real batch gate finds the finding (every lint
  code forced to block until fixed); the mission dispatches the fix as the structural sweep does, for at most
  3 work cycles. One JSONL row per case, and a summary table per code (`summary.md`).

```
uv run python dev/lint_policy_probe/probe.py --validate            # cases only, no model
uv run python dev/lint_policy_probe/probe.py --endpoint http://localhost:8008/graphql \
    --work-dir ~/tmp/lint_probe --run live1 --jobs 4                # live; rerun the same line to resume
uv run python dev/lint_policy_probe/probe.py --work-dir ~/tmp/lint_probe --run live1 --summary
uv run python dev/lint_policy_probe/probe.py --mock --work-dir <scratch> --run mock1 --cases 'F821-*'
```
