"""The real command line with a listener: ``python -m dev.seam_checks.child FAULTS start ...``

The loop and the runtime turn an error of a flow into a failed cycle or a failed sub-flow
and say so in the log, with the exception itself as an argument. The listener writes each
one to FAULTS, a line of JSON, with its type, which the history does not keep."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

from agent.errors import FlowRuntimeError, MaxStepsExceeded, ProjectionError

#: FlowRuntimeErrors that say nothing of a declaration. The bare class is a formatter or
#: a resolver that failed.
NO_CONTRACT = (MaxStepsExceeded, ProjectionError)


def is_contract(error: BaseException) -> bool:
    """Whether a flow or a step broke what it declares. A new error of that kind counts
    by being a FlowRuntimeError of its own class."""
    return (
        isinstance(error, FlowRuntimeError)
        and type(error) is not FlowRuntimeError
        and not isinstance(error, NO_CONTRACT)
    )


class Listener(logging.Handler):
    def __init__(self, faults: Path):
        super().__init__(logging.WARNING)
        self.faults = faults

    def emit(self, record: logging.LogRecord) -> None:
        args = record.args if isinstance(record.args, tuple) else ()
        errors = [a for a in args if isinstance(a, BaseException)]
        if not errors:
            return
        error = errors[0]
        named = re.search(r"[Ss]tep '([^']+)'", str(error))
        fault = {
            "ends": "the cycle" if record.name == "agent.loop" else "a sub-flow",
            "flow": str(getattr(error, "flow", "") or args[0]),
            "step": str(getattr(error, "step", "") or (named[1] if named else "")),
            "type": type(error).__name__,
            "contract": is_contract(error),
            "message": str(error)[:2000],
        }
        with self.faults.open("a") as f:
            f.write(json.dumps(fault) + "\n")


def main(argv: list[str]) -> None:
    import ouroboros

    listener = Listener(Path(argv[0]))
    for name in ("agent.loop", "agent.runtime"):
        logging.getLogger(name).addHandler(listener)
    sys.argv = ["ouroboros.py", *argv[1:]]
    ouroboros.main()


if __name__ == "__main__":
    main(sys.argv[1:])
