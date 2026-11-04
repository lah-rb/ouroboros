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
| root s2i3-17000 | +0.009 | -0.003 | +0.126 |
| p27b-s1 (stage 1) | +0.074 | +0.013 | +0.189 |
| p27b-s2a (xml4) | +0.089 | +0.046 | +0.161 |
| p28-s2a (xml5) | +0.096 | +0.032 | +0.158 |
| p28b-s2a (xml5) | +0.089 | +0.030 | +0.149 |
| p28c-s2a (xml6) | +0.155 | +0.043 | +0.151 |
| p28d-s2a (xml7) | +0.168 | +0.039 | +0.148 |

**Layer 16: what the species geometry tracks** (Spearman over every pair, centred cosines):

| model | element sets | Raman bands | spelling |
|---|---|---|---|
| root s2i3-17000 | +0.001 | -0.004 | +0.102 |
| p27b-s1 (stage 1) | +0.093 | +0.013 | +0.218 |
| p27b-s2a (xml4) | +0.089 | +0.042 | +0.158 |
| p28-s2a (xml5) | +0.094 | +0.030 | +0.167 |
| p28b-s2a (xml5) | +0.100 | +0.031 | +0.164 |
| p28c-s2a (xml6) | +0.160 | +0.041 | +0.178 |
| p28d-s2a (xml7) | +0.233 | +0.048 | +0.148 |

**Chosen pairs, layer 16** (centred cosine; 0 = the average pair):

| pair | kind | root s2i3-17000 | p27b-s1 (stage 1) | p27b-s2a (xml4) | p28-s2a (xml5) | p28b-s2a (xml5) | p28c-s2a (xml6) | p28d-s2a (xml7) |
|---|---|---|---|---|---|---|---|---|
| Calcite / Aragonite | CaCO3 polymorphs | +0.19 | +0.26 | +0.19 | +0.18 | +0.25 | +0.25 | +0.35 |
| Pyrite / Marcasite | FeS2 polymorphs | -0.19 | +0.12 | +0.06 | +0.07 | +0.05 | +0.17 | +0.19 |
| Quartz / Cristobalite | SiO2 polymorphs | +0.12 | +0.36 | +0.12 | +0.11 | +0.10 | +0.18 | +0.19 |
| Rutile / Anatase | TiO2 polymorphs | +0.64 | +0.64 | +0.25 | +0.31 | +0.30 | +0.45 | +0.29 |
| Calcite / Dolomite | carbonates | +0.52 | +0.54 | +0.23 | +0.22 | +0.23 | +0.34 | +0.26 |
| Calcite / Magnesite | carbonates | +0.43 | +0.37 | +0.13 | +0.20 | +0.12 | +0.35 | +0.29 |
| Gypsum / Anhydrite | Ca sulfates | +0.26 | +0.41 | +0.17 | +0.16 | +0.17 | +0.25 | +0.25 |
| Anhydrite / Celestine | sulfates | -0.33 | +0.13 | +0.07 | +0.07 | +0.05 | +0.10 | +0.10 |
| Hematite / Goethite | Fe oxides | +0.28 | +0.42 | +0.33 | +0.38 | +0.28 | +0.39 | +0.43 |
| Albite / Orthoclase | feldspars | +0.25 | +0.49 | +0.14 | +0.17 | +0.16 | +0.23 | +0.24 |
| Kleinite / Mackinawite | unrelated (the Kleinite case) | -0.49 | -0.03 | -0.08 | -0.03 | -0.05 | -0.17 | -0.03 |
| Calcite / Quartz | unrelated | +0.30 | +0.51 | +0.20 | +0.17 | +0.24 | +0.27 | +0.28 |
| Pyrite / Gypsum | unrelated | +0.15 | +0.17 | +0.12 | +0.09 | +0.06 | +0.13 | +0.08 |

**Nearest neighbours, layer 16** (of the 419):

- Calcite: root s2i3-17000: Alumohydrocalcite, Olivenite, Cristobalite, Brushite, Dolomite; p28d-s2a (xml7): Alumohydrocalcite, Aragonite, Magnesite, Graphite, Quartz
- Pyrite: root s2i3-17000: Chalcopyrite, Arsenopyrite, Calcite, Goethite, Olivenite; p28d-s2a (xml7): Chalcopyrite, Arsenopyrite, Chalcocite, Hematite, Sulphur
- Quartz: root s2i3-17000: Gypsum, Diamond, Graphite, Calcite, Corundum; p28d-s2a (xml7): Opal, Calcite, Microcline, Orthoclase, Hematite
- Kleinite: root s2i3-17000: Cumengeite, Gustavite, Ribbeite, Ruizite, Tephroite; p28d-s2a (xml7): Mosesite, Sincosite, Pleysteinite, Rubicline, Cancrinite
