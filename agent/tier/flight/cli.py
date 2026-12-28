"""`ouroboros.py tier flight` — prepare, fly and read a blind flight.

    tier flight prepare --challenger <run>:<arm> --standard guardian --judge-model <id>
    tier flight fly <flight>
    tier flight panel <flight>
    tier flight show <flight>

Exit codes: 0 done, 1 a judge is void or its card does not read, 2 refused with nothing started.
"""

from __future__ import annotations

import sys

from agent.tier.flight.sandbox import FlightRefused


def cmd_flight(args) -> None:
    from agent.tier.flight import flights

    verb = args.flight_command
    try:
        if verb == "prepare":
            flights.prepare(
                args.challenger,
                args.standard,
                args.judge_model,
                config=args.challenger_config,
                side=args.side,
                seats=args.seats,
                budget=args.budget,
                wall=args.wall,
            )
            raise SystemExit(0)
        if verb == "fly":
            raise SystemExit(flights.fly(args.flight))
        if verb == "panel":
            raise SystemExit(flights.panel(args.flight, args.because))
        raise SystemExit(flights.show(args.flight))
    except FlightRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        raise SystemExit(2) from e
