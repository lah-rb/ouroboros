### Species geometry along the lineage (419 trained species, 87,571 pairs; `probe_species_geometry.py`)

**The reserved rows** (input-embedding norm; lm_head row's cosine to the shared never-trained head row, <|extra_id_5|>):

| model | ordinary emb / head norm | <|fim_prefix|> | <|fim_middle|> | <|fim_suffix|> | <|extra_id_0|> (stop) |
|---|---|---|---|---|---|
| root s2i3-17000 | 9.89 / 1.15 | 0.90 / head·untrained 1.000 | 0.89 / head·untrained 1.000 | 0.89 / head·untrained 1.000 | 0.87 / head·untrained 1.000 |
| p27b-s1 (stage 1) | 9.89 / 1.05 | 0.91 / head·untrained 0.864 | 0.90 / head·untrained 0.843 | 0.90 / head·untrained 0.842 | 0.87 / head·untrained 1.000 |
| p27b-s2a (xml4) | 9.89 / 1.00 | 0.90 / head·untrained 0.816 | 0.90 / head·untrained 0.773 | 0.90 / head·untrained 0.774 | 0.87 / head·untrained 1.000 |
| p28-s2a (xml5) | 9.89 / 0.99 | 0.91 / head·untrained 0.809 | 0.90 / head·untrained 0.760 | 0.91 / head·untrained 0.765 | 0.87 / head·untrained 1.000 |
| p28b-s2a (xml5) | 9.89 / 0.99 | 0.91 / head·untrained 0.805 | 0.90 / head·untrained 0.757 | 0.91 / head·untrained 0.762 | 0.87 / head·untrained 1.000 |
| p28c-s2a (xml6) | 9.89 / 0.95 | 0.91 / head·untrained 0.737 | 0.91 / head·untrained 0.679 | 0.91 / head·untrained 0.688 | 0.87 / head·untrained 1.000 |
| p28d-s2a (xml7) | 9.89 / 1.00 | 0.91 / head·untrained 0.811 | 0.90 / head·untrained 0.765 | 0.91 / head·untrained 0.769 | 0.87 / head·untrained 0.944 |

**Layer 8: what the species geometry tracks** (Spearman over every pair, centred cosines):

| model | element sets | Raman bands | spelling |
|---|---|---|---|
| root s2i3-17000 | +0.015 | -0.000 | +0.158 |
| p27b-s1 (stage 1) | +0.087 | +0.009 | +0.230 |
| p27b-s2a (xml4) | +0.092 | +0.038 | +0.200 |
| p28-s2a (xml5) | +0.106 | +0.030 | +0.202 |
| p28b-s2a (xml5) | +0.100 | +0.029 | +0.187 |
| p28c-s2a (xml6) | +0.168 | +0.038 | +0.182 |
| p28d-s2a (xml7) | +0.174 | +0.033 | +0.182 |

**Layer 16: what the species geometry tracks** (Spearman over every pair, centred cosines):

| model | element sets | Raman bands | spelling |
|---|---|---|---|
| root s2i3-17000 | +0.008 | -0.003 | +0.142 |
| p27b-s1 (stage 1) | +0.096 | +0.004 | +0.279 |
| p27b-s2a (xml4) | +0.086 | +0.035 | +0.216 |
| p28-s2a (xml5) | +0.100 | +0.032 | +0.225 |
| p28b-s2a (xml5) | +0.101 | +0.032 | +0.217 |
| p28c-s2a (xml6) | +0.165 | +0.033 | +0.231 |
| p28d-s2a (xml7) | +0.230 | +0.033 | +0.200 |

**Chosen pairs, layer 16** (centred cosine; 0 = the average pair):

| pair | kind | root s2i3-17000 | p27b-s1 (stage 1) | p27b-s2a (xml4) | p28-s2a (xml5) | p28b-s2a (xml5) | p28c-s2a (xml6) | p28d-s2a (xml7) |
|---|---|---|---|---|---|---|---|---|
| Calcite / Aragonite | CaCO3 polymorphs | +0.20 | +0.27 | +0.20 | +0.18 | +0.26 | +0.25 | +0.35 |
| Pyrite / Marcasite | FeS2 polymorphs | -0.17 | +0.14 | +0.06 | +0.08 | +0.06 | +0.18 | +0.20 |
| Quartz / Cristobalite | SiO2 polymorphs | +0.14 | +0.37 | +0.13 | +0.11 | +0.11 | +0.18 | +0.19 |
| Rutile / Anatase | TiO2 polymorphs | +0.64 | +0.64 | +0.25 | +0.31 | +0.29 | +0.45 | +0.29 |
| Calcite / Dolomite | carbonates | +0.54 | +0.55 | +0.23 | +0.22 | +0.23 | +0.34 | +0.27 |
| Calcite / Magnesite | carbonates | +0.47 | +0.39 | +0.14 | +0.20 | +0.13 | +0.35 | +0.29 |
| Gypsum / Anhydrite | Ca sulfates | +0.28 | +0.41 | +0.17 | +0.16 | +0.18 | +0.25 | +0.25 |
| Anhydrite / Celestine | sulfates | -0.33 | +0.13 | +0.07 | +0.07 | +0.05 | +0.10 | +0.09 |
| Hematite / Goethite | Fe oxides | +0.31 | +0.42 | +0.33 | +0.38 | +0.29 | +0.39 | +0.43 |
| Albite / Orthoclase | feldspars | +0.26 | +0.49 | +0.14 | +0.18 | +0.16 | +0.23 | +0.25 |
| Kleinite / Mackinawite | unrelated (the Kleinite case) | -0.49 | -0.02 | -0.08 | -0.02 | -0.05 | -0.17 | -0.02 |
| Calcite / Quartz | unrelated | +0.31 | +0.53 | +0.20 | +0.17 | +0.24 | +0.28 | +0.28 |
| Pyrite / Gypsum | unrelated | +0.17 | +0.18 | +0.12 | +0.08 | +0.06 | +0.13 | +0.09 |

**Nearest neighbours, layer 16** (of the 419):

- Calcite: root s2i3-17000: Alunite, Cristobalite, Gerstmannite, Pyrite, Goethite; p28d-s2a (xml7): Aragonite, Magnesite, Graphite, Quartz, Dolomite
- Pyrite: root s2i3-17000: Argentopyrite, Calcite, Magnetite, Goethite, Miargyrite; p28d-s2a (xml7): Realgar, Stannite, Argentopyrite, Chalcocite, Hematite
- Quartz: root s2i3-17000: Gypsum, Graphite, Calcite, Orthoclase, Pyrite; p28d-s2a (xml7): Calcite, Orthoclase, Hematite, Graphite, Pyrite
- Kleinite: root s2i3-17000: Ehrleite, Gustavite, Tephroite, Ermeloite, Likasite; p28d-s2a (xml7): Allantoin, Sincosite, Cabrerite, Anhydrite, Meitnerite
