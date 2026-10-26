### xml2 probe: the model writes the phases

#### p26

| condition | n | first phase right | every gold phase named | exact set | phases written (mean) | extra phases (mean) |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.583 | 0.583 | 0.583 | 1.00 | 0.42 |
| single · exact·k6·rel | 60 | 0.617 | 0.617 | 0.617 | 1.00 | 0.38 |
| single · varied·rel | 240 | 0.275 | 0.275 | 0.258 | 1.05 | 0.78 |
| mixture · raman · minor share 0.00 | 356 | 0.722 | 0.000 | 0.000 | 1.01 | 0.28 |
| mixture · raman · minor share 0.10 | 356 | 0.624 | 0.000 | 0.000 | 1.06 | 0.43 |
| mixture · raman · minor share 0.25 | 356 | 0.492 | 0.006 | 0.006 | 1.06 | 0.54 |
| mixture · raman · minor share 0.50 | 178 | 0.197 | 0.000 | 0.000 | 1.07 | 0.69 |
| mixture · raman+libs · minor share 0.50 | 178 | 0.191 | 0.079 | 0.079 | 1.47 | 0.86 |
| real · k4·rel | 100 | 0.250 | 0.250 | 0.250 | 1.00 | 0.75 |
| real · k6·rel | 100 | 0.290 | 0.290 | 0.290 | 1.00 | 0.71 |
| real · k8·norel | 100 | 0.230 | 0.230 | 0.230 | 1.01 | 0.78 |
| real · k8·rel | 100 | 0.300 | 0.300 | 0.300 | 1.03 | 0.73 |
| realmix · pack | 240 | 0.358 | 0.000 | 0.000 | 0.98 | 0.49 |

mixtures (Raman only, minor share 0.10-0.50), by how many of the eight shown bands carry the minor phase

| minor bands shown | n | major named | minor named | both | major first |
|---|---|---|---|---|---|
| 0 | 133 | 0.684 | 0.000 | 0.000 | 0.684 |
| 1 | 224 | 0.638 | 0.009 | 0.000 | 0.638 |
| 2 | 178 | 0.607 | 0.011 | 0.011 | 0.607 |
| 3 | 127 | 0.402 | 0.008 | 0.000 | 0.402 |
| 4 | 91 | 0.242 | 0.066 | 0.000 | 0.231 |
| 5+ | 137 | 0.139 | 0.226 | 0.000 | 0.131 |

open set (real samples naming a phase outside the records; Sonnet-classed names)

| phase kind | phases | named (its species / an alias target / a group member) |
|---|---|---|
| record | 1142 | 0.065 |
| alias | 199 | 0.236 |
| group | 290 | 0.090 |
| unlisted | 303 | (no target) |
| non_mineral | 219 | (no target) |

samples whose phases are all unlisted / non-mineral: 77; phases written per sample 0.99; most written: Graphite 10%, Topaz 5%, Anorthite 5%, Chalcomenite 4%, Quartz 4%

real re-measurements, by whether training showed real spectra of the species (other samples or lasers)

| condition | real spectra in training: n / first right | none: n / first right |
|---|---|---|
| real · k4·rel | 89 / 0.225 | 11 / 0.455 |
| real · k6·rel | 89 / 0.281 | 11 / 0.364 |
| real · k8·norel | 89 / 0.225 | 11 / 0.273 |
| real · k8·rel | 89 / 0.281 | 11 / 0.455 |

