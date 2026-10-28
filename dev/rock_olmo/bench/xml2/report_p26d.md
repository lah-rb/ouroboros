### xml2 probe: the model writes the phases

#### p26d

| condition | n | first phase right | every gold phase named | exact set | phases written (mean) | extra phases (mean) |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.450 | 0.450 | 0.450 | 1.00 | 0.55 |
| single · exact·k6·rel | 60 | 0.583 | 0.583 | 0.583 | 1.00 | 0.42 |
| single · varied·rel | 240 | 0.233 | 0.233 | 0.217 | 1.07 | 0.84 |
| lookup · exact·k6·rel | 60 | 0.983 | 0.983 | 0.983 | 1.00 | 0.02 |
| recall · name -> bands | 60 | 0.900 | 0.900 | 0.900 | 1.00 | 0.00 |
| mixture · raman · minor share 0.00 | 356 | 0.663 | 0.000 | 0.000 | 1.01 | 0.34 |
| mixture · raman · minor share 0.10 | 356 | 0.598 | 0.003 | 0.003 | 1.04 | 0.42 |
| mixture · raman · minor share 0.25 | 356 | 0.463 | 0.000 | 0.000 | 1.03 | 0.53 |
| mixture · raman · minor share 0.50 | 178 | 0.180 | 0.006 | 0.006 | 1.11 | 0.80 |
| mixture · raman+libs · minor share 0.50 | 178 | 0.219 | 0.073 | 0.073 | 2.08 | 1.51 |
| real · k4·rel | 100 | 0.190 | 0.190 | 0.190 | 1.00 | 0.81 |
| real · k6·rel | 100 | 0.250 | 0.250 | 0.250 | 1.00 | 0.75 |
| real · k8·norel | 100 | 0.150 | 0.150 | 0.150 | 1.08 | 0.93 |
| real · k8·rel | 100 | 0.250 | 0.250 | 0.250 | 1.02 | 0.77 |
| realmix · pack | 269 | 0.342 | 0.000 | 0.000 | 1.12 | 0.61 |

mixtures (Raman only, minor share 0.10-0.50), by how many of the eight shown bands carry the minor phase

| minor bands shown | n | major named | minor named | both | major first |
|---|---|---|---|---|---|
| 0 | 133 | 0.579 | 0.008 | 0.000 | 0.579 |
| 1 | 224 | 0.661 | 0.004 | 0.000 | 0.661 |
| 2 | 178 | 0.579 | 0.000 | 0.000 | 0.579 |
| 3 | 127 | 0.402 | 0.039 | 0.000 | 0.402 |
| 4 | 91 | 0.242 | 0.099 | 0.022 | 0.242 |
| 5+ | 137 | 0.066 | 0.190 | 0.000 | 0.066 |

open set (real samples naming a phase outside the records; Sonnet-classed names)

| phase kind | phases | named (its species / an alias target / a group member) |
|---|---|---|
| record | 1164 | 0.082 |
| alias | 62 | 0.065 |
| group | 290 | 0.066 |
| unlisted | 303 | (no target) |
| non_mineral | 219 | (no target) |

samples whose phases are all unlisted / non-mineral: 77; phases written per sample 1.08; most written: Graphite 18%, Fluorcalciomicrolite 5%, Weddellite 4%, Topaz 4%, Chrysotile 3%

real re-measurements, by whether training showed real spectra of the species (other samples or lasers)

| condition | real spectra in training: n / first right | none: n / first right |
|---|---|---|
| real · k4·rel | 89 / 0.169 | 11 / 0.364 |
| real · k6·rel | 89 / 0.236 | 11 / 0.364 |
| real · k8·norel | 89 / 0.135 | 11 / 0.273 |
| real · k8·rel | 89 / 0.236 | 11 / 0.364 |

