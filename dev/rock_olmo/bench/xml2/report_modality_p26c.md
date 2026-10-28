### predictions from real data: Raman alone, LIBS alone, both

Set A: 100 held-out real re-measurements; the LIBS block is MODELLED (NIST lines, measured form, drawn T). Untrained shapes: xml2 libs (no raman block), xml1 elements (no bands).

The matcher column is probe_resolution's zero-parameter peak matcher on the same inputs: bands on the records' key (strongest four) or the canonical-eight key (strongest eight); +lines sums the modelled LIBS lines against the records' four strongest lines; +elements restricts the candidates to the species with the true LIBS element set (ties split). Other matcher rows: lines 0.15, bands8+lines 0.71, bands8+lines+elements 0.90.

| set A | p26c | p26b | matcher |
|---|---|---|---|
| xml2 · raman | 0.06 (n=100) | 0.29 (n=100) | 0.44 (bands8) |
| xml2 · libs | 0.65 (n=100) | 0.70 (n=100) | 0.65 (elements) |
| xml2 · both | 0.70 (n=100) | 0.86 (n=100) | 0.90 (bands8+elements) |
| xml1 · bands | 0.04 (n=100) | 0.25 (n=100) | 0.33 (bands4) |
| xml1 · bands+lines | 0.00 (n=100) | 0.27 (n=100) | 0.61 (bands4+lines) |
| xml1 · elements | 0.00 (n=100) | 0.60 (n=100) | 0.65 (elements) |
| xml1 · bands+elements | 0.13 (n=100) | 0.72 (n=100) | 0.90 (bands4+elements) |
| xml1 · chained | 0.14 (n=100) | 0.72 (n=100) | 0.90 (bands4+elements) |
| xml1 · chained, step 1 element set exact | 1.00 | 1.00 |

Set B: 16 real pack samples with Raman peaks and LIBS lines on one sample id (no intensities; LIBS lines unverified). Any of the sample's phases named:

| set B (xml2) | p26c | p26b |
|---|---|---|
| raman | 0.12 (n=16; phases written 1.0) | 0.38 (n=16; phases written 0.9) |
| libs | 0.00 (n=16; phases written 1.1) | 0.00 (n=16; phases written 1.0) |
| both | 0.00 (n=16; phases written 1.0) | 0.00 (n=16; phases written 0.9) |
