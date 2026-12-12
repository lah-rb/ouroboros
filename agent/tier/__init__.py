"""Tier batch orchestration: serial model arms scored under TIER_RUBRIC v2.

runner.py runs the batch, inspection.py inspects an arm past its wall,
stage.py stages an arm's artifact for blind judging, cli.py is `ouroboros.py
tier`. The package imports nothing, so the command parser can read
inspection.JUDGEMENTS without loading the runner.
"""
