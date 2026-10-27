### xml2 probe: the model writes the phases

#### p26b

| condition | n | first phase right | every gold phase named | exact set | phases written (mean) | extra phases (mean) |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.550 | 0.550 | 0.550 | 1.00 | 0.45 |
| single · exact·k6·rel | 60 | 0.717 | 0.717 | 0.700 | 1.02 | 0.30 |
| single · varied·rel | 240 | 0.321 | 0.321 | 0.308 | 1.04 | 0.72 |
| mixture · raman · minor share 0.00 | 356 | 0.789 | 0.000 | 0.000 | 1.00 | 0.21 |
| mixture · raman · minor share 0.10 | 356 | 0.716 | 0.003 | 0.003 | 1.01 | 0.29 |
| mixture · raman · minor share 0.25 | 356 | 0.576 | 0.003 | 0.003 | 1.01 | 0.42 |
| mixture · raman · minor share 0.50 | 178 | 0.258 | 0.000 | 0.000 | 1.02 | 0.63 |
| mixture · raman+libs · minor share 0.50 | 178 | 0.185 | 0.090 | 0.084 | 1.61 | 1.01 |
| real · k4·rel | 100 | 0.260 | 0.260 | 0.260 | 1.00 | 0.74 |
| real · k6·rel | 100 | 0.270 | 0.270 | 0.270 | 1.01 | 0.74 |
| real · k8·norel | 100 | 0.250 | 0.250 | 0.250 | 1.00 | 0.75 |
| real · k8·rel | 100 | 0.270 | 0.270 | 0.260 | 1.01 | 0.74 |
| realmix · pack | 269 | 0.372 | 0.000 | 0.000 | 1.01 | 0.50 |

mixtures (Raman only, minor share 0.10-0.50), by how many of the eight shown bands carry the minor phase

| minor bands shown | n | major named | minor named | both | major first |
|---|---|---|---|---|---|
| 0 | 133 | 0.774 | 0.000 | 0.000 | 0.774 |
| 1 | 224 | 0.754 | 0.004 | 0.000 | 0.754 |
| 2 | 178 | 0.663 | 0.000 | 0.000 | 0.663 |
| 3 | 127 | 0.496 | 0.024 | 0.000 | 0.496 |
| 4 | 91 | 0.319 | 0.077 | 0.022 | 0.319 |
| 5+ | 137 | 0.175 | 0.161 | 0.000 | 0.175 |

open set (real samples naming a phase outside the records; Sonnet-classed names)

| phase kind | phases | named (its species / an alias target / a group member) |
|---|---|---|
| record | 1164 | 0.072 |
| alias | 62 | 0.081 |
| group | 290 | 0.066 |
| unlisted | 303 | (no target) |
| non_mineral | 219 | (no target) |

samples whose phases are all unlisted / non-mineral: 77; phases written per sample 0.99; most written: Graphite 10%, Fluorcalciobritholite 5%, Talc 4%, Quartz 4%, Whewellite 4%

real re-measurements, by whether training showed real spectra of the species (other samples or lasers)

| condition | real spectra in training: n / first right | none: n / first right |
|---|---|---|
| real · k4·rel | 89 / 0.225 | 11 / 0.545 |
| real · k6·rel | 89 / 0.258 | 11 / 0.364 |
| real · k8·norel | 89 / 0.247 | 11 / 0.273 |
| real · k8·rel | 89 / 0.270 | 11 / 0.273 |

