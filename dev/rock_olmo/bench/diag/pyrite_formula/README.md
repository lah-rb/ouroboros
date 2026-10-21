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

## Operator rulings (2026-10-20)

1. **Notation variants: yes, as a relatively SMALL stage-2 mix** covering the many formula forms seen across our datasets (mindat, papers, RRUFF, HOM, webmineral, Unicode subscripts, valence marks). It is to be pre-registered as a stage-2 arm.
2. **Prevalence-weighted exposure: TABLED.** It is a production move, not training research, and it costs the identification of rare minerals.
3. **Whole-name decoding: tried now** across the full demo set on the 3090s (`candle_demo/whole_name.py`).

## Whole-name decoding, the full demo set (2026-10-20; `candle_demo/whole_name.py`, `compare_wholename.py`)

- **The method.** Every one of the 1,785 record species names is scored as the blank's completion: its tokens plus `<|endoftext|>`. The answer is the most probable name.
- **The run.** 3,422 name-target probes per model: 30 canned, the T-60 bands→name set and the 3,332-probe cue set. bf16, on the two 3090s, ~47 min per model.
- **Scoring.** % = (HIT + NEAR/2) / n under the demo's scoring.

| model | set / pair | greedy | whole-name |
|---|---|---|---|
| p23 s2 | T-60 bands→name | 59/60 | 59/60 |
| p23 s2 | canned bands→name, bands+lines→name | 10/10, 10/10 | 10/10, 10/10 |
| p23 s2 | canned formula→name | 7 HIT + 2 NEAR (80 %) | 6 HIT + 3 NEAR (75 %): Rutile → Brookite, a polymorph |
| p23 s2 | cue bands / bands + lines (1,666 each) | 1,633 / 1,614 | 1,634 / **1,621** |
| p23 s2 | cue: LIBS rescues / LIBS hurts | 6 / 25 | 5 / **18** |
| v3l | canned formula→name | 6 HIT + 3 NEAR (75 %) | 7 HIT + 3 NEAR (85 %): **Pyrite** |
| v3l | T-60 bands→name | 59/60 | 59/60 |
| base, p23 s1 | everything | 0 | ~0 (the top name is a corpus-frequency prior: Pyrite, Quartz, Diopside) |

**Reading.**
- On the stage-2 models whole-name decoding changes little.
- It never invents a name.
- It removes some of the first-token traps that the LIBS cue sets: hurts 25 → 18, and bands + lines +7.
- It does NOT reliably fix pyrite on p23 s2. There the whole names are tied: Foitite 0.113 against Pyrite 0.104 at batch 512, the reverse (0.099 against 0.104) at batch 32, so bf16 noise decides.
- The robust fix is the notation (lever 1).
- Stage 1 under whole-name decoding is at chance. Its single "hits" (Pyrite, Quartz) are the corpus's most-mentioned names acting as a prior, not record knowledge.

## Outcome (2026-10-21, PROCEDURE §23d / §23e)

- **The root cause was a normalization gap, not the model.** IMA brackets pyrite's persulfide, `Fe²⁺(S₂)²⁻` → `Fe(S2)`, while marcasite's IMA formula is plain `FeS2`. The textbook `FeS2` therefore keyed marcasite.
  - `formula_norm` now unwraps lone dumbbell anions, so both minerals read `FeS2`, a polymorph pair like calcite and aragonite.
  - The same trace found 702 records carrying flattened charges (`Fe3+2O3`) and other gaps (99790d50).
- **p23d (stage 2 rebuilt on the fixed spellings):** `FeS2` → **Pyrite**, P 0.588 against Marcasite 0.041. Hematite flips from Magnetite to a HIT as well.
- **p23e (plus the 1.7 % notation mix):** **Pyrite** under `FeS2` (0.804), `FeS₂` (0.393), `Fe²⁺(S₂)²⁻` (0.107) and `Fe S2` (0.776).
  - The mix's robustness does not transfer to species without notation rows, so input normalization stays the defense.
- Lever 2 (prevalence weighting) is still tabled; it was not needed for pyrite.
