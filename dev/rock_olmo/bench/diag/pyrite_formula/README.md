# Why formula → name misses pyrite (2026-10-20)

p23 s2a answered "Ferronordite-(Fe)" (an invented species) and v3l "Foitite" for the prompt
`<mineral species="▢" formula="Fe(S2)">`. `trace.py` records greedy top-5 per step and teacher-forced
candidate scores; `trace2.py` scores whole names to EOS under three notations and tries beam search.

## What the probes show (p23 s2a; v3l is the same story)

| formula in the prompt | P(first "Py") | P(first "F") | whole-name P to EOS | greedy |
|---|---|---|---|---|
| `Fe(S2)` (the record's mindat notation) | 0.106 | 0.369 | Foitite 0.114, **Pyrite 0.105**, Fenaksite 0.083, Ferronordite-(Fe) 0.038 | Foitite / Ferronordite-(Fe) |
| `FeS2` (how papers write it) | 0.043 | 0.018 | **Marcasite 0.149**, Pyrite 0.041 | Mackinawite |
| `FeS₂` | 0.005 | 0.046 | Marcasite 0.124, Pyrite 0.004 | Mackinawite |

- **Greedy loses pyrite at the first token.**
  - As a whole name, pyrite is effectively tied for first under `Fe(S2)`; v3l ranks it first, 0.089 against 0.084.
  - The pooled "F" (Foitite + Fenaksite + Ferr…) outweighs "Py" ~3.5 : 1.
  - Given "Py", the model is 99 % sure of "rite".
  - HF beam search does not rescue it: its length normalisation favours long names.
- **The first-token prior.** Over the 271,898 stage-2 name completions, "F" starts 2.5 % of them and "Py" 0.84 %.
- **The notation splits the knowledge.**
  - Stage-1 papers mention pyrite 10,439 times (foitite 38, ferronordite 19) and write its formula FeS₂ 290 / FeS2 62 / **Fe(S2) 0** times.
  - `Fe(S2)` appears only in reference frames (116) and the stage-2 rows.
  - So pyrite's real-world prominence is attached to a notation the record never uses.
  - Marcasite's record formula IS `FeS2`, which is why the textbook notation now reads as marcasite.
- **Stage 2 is frequency-flat.** Pyrite gets the same name-target rows as Foitite or Fenaksite: 8 + 4 formula → name, plus 16-21 full-record species fills.

## Levers (not yet tried)

1. **Notation variants in the stage-2 formula rows:** mindat, simplified (`Fe(S2)` → `FeS2`) and Unicode subscripts, so the key matches how formulas are written.
2. **Prevalence-weighted exposure:** more name-target rows for species the corpus mentions often (log mention count).
3. **Whole-name decoding:** rank complete names by probability over a trie of the 1,785 record species. It stops invented names; on its own it would still pick Foitite here (0.114 against 0.105).
