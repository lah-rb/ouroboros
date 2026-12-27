"""Blind flights: two anonymous artifacts, judged by a process that sees only its packet.

flights.py prepares, flies and reads a flight, sides.py finds the two artifacts, card.py reads a judge's card,
judge.py runs one judge in the sandbox of sandbox.py, cli.py is `ouroboros.py tier flight`. README.md beside this
file is the description. The package imports nothing, so the command parser loads none of it.
"""

#: One judge's limits when none are named. Flight 47, the first through this driver, took 132 s and 1.28 USD.
DEFAULT_BUDGET_USD = 20.0
DEFAULT_WALL = "3h"
