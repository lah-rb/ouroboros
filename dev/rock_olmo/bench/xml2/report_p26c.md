### xml2 probe: the model writes the phases

#### p26c

| condition | n | first phase right | every gold phase named | exact set | phases written (mean) | extra phases (mean) |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.117 | 0.117 | 0.117 | 1.03 | 0.92 |
| single · exact·k6·rel | 60 | 0.167 | 0.167 | 0.167 | 1.00 | 0.83 |
| single · varied·rel | 240 | 0.062 | 0.062 | 0.058 | 1.10 | 1.04 |
| lookup · exact·k6·rel | 60 | 0.300 | 0.300 | 0.300 | 1.00 | 0.70 |
| recall · name -> bands | 60 | 0.017 | 0.017 | 0.017 | 1.00 | 0.00 |
| mixture · raman · minor share 0.00 | 356 | 0.258 | 0.000 | 0.000 | 1.02 | 0.76 |
| mixture · raman · minor share 0.10 | 356 | 0.225 | 0.000 | 0.000 | 1.07 | 0.83 |
| mixture · raman · minor share 0.25 | 356 | 0.180 | 0.000 | 0.000 | 1.09 | 0.88 |
| mixture · raman · minor share 0.50 | 178 | 0.067 | 0.000 | 0.000 | 1.20 | 1.07 |
| mixture · raman+libs · minor share 0.50 | 178 | 0.112 | 0.067 | 0.045 | 2.09 | 1.57 |
| real · k4·rel | 100 | 0.070 | 0.070 | 0.070 | 1.00 | 0.93 |
| real · k6·rel | 100 | 0.070 | 0.070 | 0.070 | 1.00 | 0.93 |
| real · k8·norel | 100 | 0.070 | 0.070 | 0.070 | 1.04 | 0.97 |
| real · k8·rel | 100 | 0.060 | 0.060 | 0.060 | 1.04 | 0.98 |
| realmix · pack | 269 | 0.253 | 0.000 | 0.000 | 1.11 | 0.71 |

mixtures (Raman only, minor share 0.10-0.50), by how many of the eight shown bands carry the minor phase

| minor bands shown | n | major named | minor named | both | major first |
|---|---|---|---|---|---|
| 0 | 133 | 0.211 | 0.000 | 0.000 | 0.211 |
| 1 | 224 | 0.254 | 0.000 | 0.000 | 0.254 |
| 2 | 178 | 0.208 | 0.011 | 0.000 | 0.202 |
| 3 | 127 | 0.150 | 0.031 | 0.000 | 0.150 |
| 4 | 91 | 0.099 | 0.055 | 0.000 | 0.099 |
| 5+ | 137 | 0.058 | 0.073 | 0.000 | 0.051 |

open set (real samples naming a phase outside the records; Sonnet-classed names)

| phase kind | phases | named (its species / an alias target / a group member) |
|---|---|---|
| record | 1164 | 0.079 |
| alias | 62 | 0.065 |
| group | 290 | 0.031 |
| unlisted | 303 | (no target) |
| non_mineral | 219 | (no target) |

samples whose phases are all unlisted / non-mineral: 77; phases written per sample 1.16; most written: Graphite 16%, Calcite 14%, Topaz 8%, Chalcophanite 5%, Chrysotile 4%

real re-measurements, by whether training showed real spectra of the species (other samples or lasers)

| condition | real spectra in training: n / first right | none: n / first right |
|---|---|---|
| real · k4·rel | 89 / 0.079 | 11 / 0.000 |
| real · k6·rel | 89 / 0.079 | 11 / 0.000 |
| real · k8·norel | 89 / 0.079 | 11 / 0.000 |
| real · k8·rel | 89 / 0.067 | 11 / 0.000 |

