"""Turn published spectrum plots into peak sets.

A plotted spectrum is the universal intake form for this data — papers that
dump raw spectra are rare, papers that print a figure are everywhere. Read as
a single-pass vision consumable, a plot loses an unbounded amount of what it
carries. Read as a MATRIX, the loss concentrates in the data-to-pixels
rasterisation step, which is bounded and measurable, plus an axis calibration
term that is bounded only by refusal.

The core (source/axes/curve/peaks) is technique-agnostic and must never name a
unit; a thin adapter maps positions to a reference catalogue. LIBS ships
first, XRD and Raman drop in beside it.

STATUS: a parked research prototype, of interest but lower priority. Only phase
1a runs as a tool: digitize.py (with source, schema and graphmeta's figtext
hints) sources the plots into databank/figdata. Phases 1b-1d (axes, curve,
peaks, confidence, synth, adapters/) are reached only from the tests and the
dev/figdig_*.py drivers; the record is dev/FIGURE_DIGITIZER_2026-08-30.md.
"""
