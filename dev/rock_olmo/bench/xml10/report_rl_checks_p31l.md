# Before the adaptor stage: what r61 samples on each row family (p31l-s2a, §31g)

100 of the §31f probe tuples, samples of 2 – 7 minerals at 8 bands a mineral; bf16, the greedy answer and 8 samples at temperature 1.0. A group with mixed rewards is one GRPO can learn from. Rates in %.

## with LIBS: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 71.8 | 57.1 | **83.5** | **51.2** | 0.0 / 57.1 / 0.0 / 42.9 |
| declared: a mineral due | 2100 | 21.7 | 16.2 | **28.5** | **20.7** | 54.2 / 16.2 / 0.1 / 29.5 |
| stop: every mineral declared | 600 | 99.8 | 97.7 | **100.0** | **12.2** | 97.7 / 0.0 / 0.5 / 1.8 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 500 | 94.2 | 89.2 | **96.8** | **21.6** | 86.4 / 0.0 / 0.6 / 10.2 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 86.2 | 80.7 | **90.4** | **23.0** | 80.7 / 0.0 / 3.1 / 16.1 |
| remainder: a mineral due (fresh) | 2051 | 67.7 | 51.8 | **79.7** | **51.5** | 0.0 / 51.8 / 0.0 / 48.2 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.2 | **1.4** | **1.4** | 0.2 / 0.0 / 0.2 / 99.7 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.2 | **1.5** | **1.5** | 0.2 / 0.0 / 0.4 / 99.4 |

## with LIBS: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 2 | 100 | 72.0 | 53.5 | **84.0** | **66.0** | 39.6 / 13.9 / 1.9 / 44.6 |
| 3 | 100 | 100.0 | 99.9 | **100.0** | **1.0** | 99.9 / 0.0 / 0.1 / 0.0 |
| 4 | 100 | 100.0 | 98.2 | **100.0** | **13.0** | 98.2 / 0.0 / 0.1 / 1.6 |
| 5 | 100 | 100.0 | 98.9 | **100.0** | **8.0** | 98.9 / 0.0 / 0.0 / 1.1 |
| 6 | 100 | 99.0 | 95.5 | **100.0** | **20.0** | 95.5 / 0.0 / 1.0 / 3.5 |
| all | 500 | 94.2 | 89.2 | **96.8** | **21.6** | 86.4 / 2.8 / 0.6 / 10.2 |

## with LIBS: the impurity stop by whether the dilute mineral's elements show on the line

| declared | the dilute mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | adds an element (unexplained on the line) | 97 | 71.1 | 52.7 | **83.5** | **67.0** | 38.4 / 14.3 / 1.7 / 45.6 |
| 2 | adds none | 3 | 100.0 | 79.2 | **100.0** | **33.3** | 79.2 / 0.0 / 8.3 / 12.5 |
| 3+ | adds an element (unexplained on the line) | 347 | 99.7 | 98.1 | **100.0** | **10.7** | 98.1 / 0.0 / 0.4 / 1.6 |
| 3+ | adds none | 53 | 100.0 | 98.6 | **100.0** | **9.4** | 98.6 / 0.0 / 0.0 / 1.4 |

## with LIBS: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 25.0 | 15.8 | **48.0** | **47.0** | 15.8 / 0.0 / 15.4 / 68.9 |
| 1 | a real mineral (its name due) | 100 | 95.0 | 93.4 | **100.0** | **21.0** | 0.0 / 93.4 / 0.1 / 6.5 |
| 2 | junk (the stop due) | 92 | 98.9 | 82.6 | **98.9** | **52.2** | 82.6 / 0.0 / 1.2 / 16.2 |
| 2 | a real mineral (its name due) | 100 | 41.0 | 31.0 | **53.0** | **37.0** | 42.0 / 31.0 / 0.4 / 26.6 |
| 3 | junk (the stop due) | 92 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 3 | a real mineral (its name due) | 100 | 0.0 | 0.4 | **1.0** | **1.0** | 99.5 / 0.4 / 0.0 / 0.1 |
| 4 | junk (the stop due) | 92 | 100.0 | 99.5 | **100.0** | **3.3** | 99.5 / 0.0 / 0.0 / 0.5 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.4 | **1.0** | **1.0** | 98.2 / 0.4 / 0.1 / 1.2 |
| 5 | junk (the stop due) | 89 | 100.0 | 98.3 | **100.0** | **9.0** | 98.3 / 0.0 / 0.3 / 1.4 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 98.1 / 0.0 / 0.1 / 1.8 |
| 6 | junk (the stop due) | 87 | 100.0 | 95.3 | **100.0** | **24.1** | 95.3 / 0.0 / 0.7 / 4.0 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 95.6 / 0.1 / 0.2 / 4.0 |

## with LIBS: the sibling (one mineral missing) by whether it adds an element to the line

| declared | the missing mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element | 100 | 95.0 | 93.4 | **100.0** | **21.0** | 0.0 / 93.4 / 0.1 / 6.5 |
| 2 | adds an element | 96 | 41.7 | 31.2 | **54.2** | **38.5** | 40.8 / 31.2 / 0.4 / 27.6 |
| 2 | adds none (the line cannot tell it from junk) | 4 | 25.0 | 25.0 | **25.0** | **0.0** | 71.9 / 25.0 / 0.0 / 3.1 |
| 3 | adds an element | 92 | 0.0 | 0.4 | **1.1** | **1.1** | 99.5 / 0.4 / 0.0 / 0.1 |
| 3 | adds none (the line cannot tell it from junk) | 8 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | adds an element | 90 | 0.0 | 0.4 | **1.1** | **1.1** | 98.3 / 0.4 / 0.1 / 1.1 |
| 4 | adds none (the line cannot tell it from junk) | 10 | 0.0 | 0.0 | **0.0** | **0.0** | 97.5 / 0.0 / 0.0 / 2.5 |
| 5 | adds an element | 89 | 0.0 | 0.0 | **0.0** | **0.0** | 98.0 / 0.0 / 0.1 / 1.8 |
| 5 | adds none (the line cannot tell it from junk) | 11 | 0.0 | 0.0 | **0.0** | **0.0** | 98.9 / 0.0 / 0.0 / 1.1 |
| 6 | adds an element | 88 | 0.0 | 0.0 | **0.0** | **0.0** | 95.9 / 0.0 / 0.3 / 3.8 |
| 6 | adds none (the line cannot tell it from junk) | 12 | 0.0 | 1.0 | **8.3** | **8.3** | 93.8 / 1.0 / 0.0 / 5.2 |

## with LIBS: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 95.0 | 93.4 | **100.0** | **21.0** | 0.0 / 93.4 / 0.1 / 6.5 |
| 3 | 1 | 100 | 84.0 | 65.2 | **93.0** | **61.0** | 0.0 / 65.2 / 0.1 / 34.6 |
| 3 | 2 | 100 | 41.0 | 31.0 | **53.0** | **37.0** | 42.0 / 31.0 / 0.4 / 26.6 |
| 4 | 1 | 100 | 51.0 | 33.9 | **69.0** | **58.0** | 0.0 / 33.9 / 0.1 / 66.0 |
| 4 | 2 | 100 | 39.0 | 24.1 | **49.0** | **42.0** | 28.0 / 24.1 / 0.4 / 47.5 |
| 4 | 3+ | 100 | 0.0 | 0.4 | **1.0** | **1.0** | 99.5 / 0.4 / 0.0 / 0.1 |
| 5 | 1 | 100 | 33.0 | 21.5 | **48.0** | **42.0** | 0.2 / 21.5 / 0.0 / 78.2 |
| 5 | 2 | 100 | 26.0 | 15.8 | **37.0** | **35.0** | 27.1 / 15.8 / 0.2 / 56.9 |
| 5 | 3+ | 200 | 0.5 | 0.5 | **1.5** | **1.5** | 98.8 / 0.5 / 0.1 / 0.6 |
| 6 | 1 | 100 | 30.0 | 17.0 | **39.0** | **34.0** | 0.1 / 17.0 / 0.0 / 82.9 |
| 6 | 2 | 100 | 14.0 | 10.0 | **28.0** | **25.0** | 31.1 / 10.0 / 0.0 / 58.9 |
| 6 | 3+ | 300 | 0.0 | 0.4 | **1.7** | **1.7** | 98.5 / 0.4 / 0.0 / 1.0 |
| 7 | 1 | 100 | 27.0 | 14.8 | **42.0** | **39.0** | 0.1 / 14.8 / 0.1 / 85.0 |
| 7 | 2 | 100 | 14.0 | 9.4 | **26.0** | **26.0** | 26.6 / 9.4 / 0.1 / 63.9 |
| 7 | 3+ | 400 | 0.0 | 0.2 | **1.2** | **1.2** | 97.4 / 0.2 / 0.1 / 2.2 |

## with LIBS: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 99.0 | 95.5 | **99.0** | **13.0** | 0.0 / 95.5 / 0.0 / 4.5 |
| 3 | 1 | 100 | 87.0 | 70.6 | **98.0** | **71.0** | 0.0 / 70.6 / 0.0 / 29.4 |
| 3 | 2 | 92 | 93.5 | 91.4 | **97.8** | **18.5** | 0.0 / 91.4 / 0.0 / 8.6 |
| 4 | 1 | 100 | 78.0 | 44.2 | **90.0** | **84.0** | 0.0 / 44.2 / 0.0 / 55.8 |
| 4 | 2 | 100 | 79.0 | 66.8 | **90.0** | **60.0** | 0.0 / 66.8 / 0.0 / 33.2 |
| 4 | 3+ | 92 | 90.2 | 85.9 | **96.7** | **22.8** | 0.0 / 85.9 / 0.0 / 14.1 |
| 5 | 1 | 100 | 53.0 | 27.6 | **69.0** | **65.0** | 0.0 / 27.6 / 0.0 / 72.4 |
| 5 | 2 | 100 | 54.0 | 36.2 | **80.0** | **72.0** | 0.1 / 36.2 / 0.0 / 63.6 |
| 5 | 3+ | 192 | 85.9 | 73.8 | **92.2** | **38.0** | 0.0 / 73.8 / 0.0 / 26.2 |
| 6 | 1 | 100 | 42.0 | 20.8 | **55.0** | **53.0** | 0.0 / 20.8 / 0.0 / 79.2 |
| 6 | 2 | 100 | 47.0 | 25.8 | **75.0** | **73.0** | 0.0 / 25.8 / 0.0 / 74.2 |
| 6 | 3+ | 289 | 72.7 | 57.1 | **82.7** | **52.9** | 0.1 / 57.1 / 0.0 / 42.8 |
| 7 | 1 | 100 | 29.0 | 11.5 | **40.0** | **39.0** | 0.0 / 11.5 / 0.0 / 88.4 |
| 7 | 2 | 100 | 36.0 | 16.0 | **57.0** | **57.0** | 0.0 / 16.0 / 0.0 / 84.0 |
| 7 | 3+ | 386 | 62.4 | 45.9 | **74.4** | **53.1** | 0.0 / 45.9 / 0.0 / 54.1 |

## with LIBS: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 100.0 | 94.6 | **100.0** | **23.0** | 0.0 / 94.6 / 0.0 / 5.4 |
| first | 3 | 100 | 96.0 | 84.6 | **99.0** | **46.0** | 0.0 / 84.6 / 0.0 / 15.4 |
| first | 4 | 100 | 83.0 | 66.2 | **92.0** | **59.0** | 0.0 / 66.2 / 0.0 / 33.8 |
| first | 5 | 100 | 71.0 | 48.5 | **88.0** | **72.0** | 0.0 / 48.5 / 0.0 / 51.5 |
| first | 6 | 100 | 50.0 | 29.9 | **69.0** | **59.0** | 0.0 / 29.9 / 0.0 / 70.1 |
| first | 7 | 100 | 31.0 | 18.8 | **53.0** | **48.0** | 0.0 / 18.8 / 0.0 / 81.2 |
| junk_stop | 2 | 100 | 25.0 | 15.8 | **48.0** | **47.0** | 15.8 / 0.0 / 15.4 / 68.9 |
| junk_stop | 3 | 92 | 98.9 | 82.6 | **98.9** | **52.2** | 82.6 / 0.0 / 1.2 / 16.2 |
| junk_stop | 4 | 92 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| junk_stop | 5 | 92 | 100.0 | 99.5 | **100.0** | **3.3** | 99.5 / 0.0 / 0.0 / 0.5 |
| junk_stop | 6 | 89 | 100.0 | 98.3 | **100.0** | **9.0** | 98.3 / 0.0 / 0.3 / 1.4 |
| junk_stop | 7 | 87 | 100.0 | 95.3 | **100.0** | **24.1** | 95.3 / 0.0 / 0.7 / 4.0 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.0 / 99.8 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.0 / 99.9 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.3 | **2.2** | **2.2** | 0.3 / 0.0 / 0.0 / 99.7 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.3 | **2.2** | **2.2** | 0.3 / 0.0 / 0.3 / 99.4 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.7 / 99.1 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.5 | **4.0** | **4.0** | 0.5 / 0.0 / 0.4 / 99.0 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 1.0 / 98.9 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.0 / 99.8 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.4 / 99.5 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.4 / 99.6 |

## Raman only: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 66.7 | 50.6 | **75.2** | **49.5** | 0.0 / 50.6 / 0.0 / 49.4 |
| declared: a mineral due | 2100 | 15.3 | 11.5 | **22.1** | **17.5** | 60.2 / 11.5 / 0.1 / 28.2 |
| stop: every mineral declared | 600 | 100.0 | 98.7 | **100.0** | **7.0** | 98.7 / 0.0 / 0.2 / 1.0 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 500 | 100.0 | 98.0 | **100.0** | **10.8** | 98.0 / 0.0 / 0.2 / 1.8 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 81.5 | 77.6 | **81.7** | **13.6** | 77.6 / 0.0 / 0.3 / 22.1 |
| remainder: a mineral due (fresh) | 2051 | 60.7 | 45.8 | **74.6** | **51.1** | 0.0 / 45.8 / 0.0 / 54.2 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.2 | **1.3** | **1.3** | 0.2 / 0.0 / 0.1 / 99.7 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.2 | **1.7** | **1.7** | 0.2 / 0.0 / 0.3 / 99.5 |

## Raman only: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 2 | 100 | 100.0 | 94.2 | **100.0** | **27.0** | 94.2 / 0.0 / 0.1 / 5.6 |
| 3 | 100 | 100.0 | 99.8 | **100.0** | **2.0** | 99.8 / 0.0 / 0.0 / 0.2 |
| 4 | 100 | 100.0 | 99.1 | **100.0** | **6.0** | 99.1 / 0.0 / 0.0 / 0.9 |
| 5 | 100 | 100.0 | 98.8 | **100.0** | **7.0** | 98.8 / 0.0 / 0.2 / 1.0 |
| 6 | 100 | 100.0 | 98.0 | **100.0** | **12.0** | 98.0 / 0.0 / 0.5 / 1.5 |
| all | 500 | 100.0 | 98.0 | **100.0** | **10.8** | 98.0 / 0.0 / 0.2 / 1.8 |

## Raman only: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 0.0 | 0.4 | **2.0** | **2.0** | 0.4 / 0.0 / 1.1 / 98.4 |
| 1 | a real mineral (its name due) | 100 | 82.0 | 71.1 | **90.0** | **46.0** | 0.1 / 71.1 / 1.0 / 27.8 |
| 2 | junk (the stop due) | 92 | 97.8 | 77.0 | **96.7** | **58.7** | 77.0 / 0.0 / 0.3 / 22.7 |
| 2 | a real mineral (its name due) | 100 | 13.0 | 11.4 | **24.0** | **20.0** | 67.4 / 11.4 / 0.8 / 20.5 |
| 3 | junk (the stop due) | 92 | 100.0 | 99.7 | **100.0** | **2.2** | 99.7 / 0.0 / 0.0 / 0.3 |
| 3 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | junk (the stop due) | 92 | 100.0 | 98.9 | **100.0** | **8.7** | 98.9 / 0.0 / 0.0 / 1.1 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 5 | junk (the stop due) | 89 | 100.0 | 99.4 | **100.0** | **4.5** | 99.4 / 0.0 / 0.0 / 0.6 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 99.4 / 0.0 / 0.1 / 0.5 |
| 6 | junk (the stop due) | 87 | 100.0 | 98.6 | **100.0** | **5.7** | 98.6 / 0.0 / 0.1 / 1.3 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 98.5 / 0.0 / 0.1 / 1.4 |

## Raman only: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 82.0 | 71.1 | **90.0** | **46.0** | 0.1 / 71.1 / 1.0 / 27.8 |
| 3 | 1 | 100 | 70.0 | 49.9 | **79.0** | **59.0** | 0.0 / 49.9 / 0.0 / 50.0 |
| 3 | 2 | 100 | 13.0 | 11.4 | **24.0** | **20.0** | 67.4 / 11.4 / 0.8 / 20.5 |
| 4 | 1 | 100 | 41.0 | 28.5 | **62.0** | **55.0** | 0.0 / 28.5 / 0.4 / 71.1 |
| 4 | 2 | 100 | 16.0 | 12.8 | **33.0** | **30.0** | 54.8 / 12.8 / 0.0 / 32.5 |
| 4 | 3+ | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 5 | 1 | 100 | 30.0 | 19.1 | **43.0** | **38.0** | 0.1 / 19.1 / 0.0 / 80.6 |
| 5 | 2 | 100 | 12.0 | 9.5 | **22.0** | **18.0** | 49.4 / 9.5 / 0.0 / 41.1 |
| 5 | 3+ | 200 | 0.0 | 0.1 | **0.5** | **0.5** | 99.8 / 0.1 / 0.0 / 0.1 |
| 6 | 1 | 100 | 26.0 | 16.4 | **37.0** | **32.0** | 0.0 / 16.4 / 0.0 / 83.6 |
| 6 | 2 | 100 | 5.0 | 6.0 | **14.0** | **12.0** | 52.8 / 6.0 / 0.0 / 41.2 |
| 6 | 3+ | 300 | 0.0 | 0.0 | **0.0** | **0.0** | 99.7 / 0.0 / 0.0 / 0.3 |
| 7 | 1 | 100 | 19.0 | 11.2 | **36.0** | **33.0** | 0.2 / 11.2 / 0.1 / 88.4 |
| 7 | 2 | 100 | 8.0 | 5.2 | **19.0** | **19.0** | 45.1 / 5.2 / 0.0 / 49.6 |
| 7 | 3+ | 400 | 0.0 | 0.2 | **1.0** | **1.0** | 98.8 / 0.2 / 0.0 / 1.0 |

## Raman only: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 95.0 | 89.8 | **100.0** | **29.0** | 0.0 / 89.8 / 0.0 / 10.2 |
| 3 | 1 | 100 | 84.0 | 67.6 | **93.0** | **58.0** | 0.0 / 67.6 / 0.0 / 32.4 |
| 3 | 2 | 92 | 88.0 | 84.0 | **92.4** | **22.8** | 0.0 / 84.0 / 0.0 / 16.0 |
| 4 | 1 | 100 | 62.0 | 38.6 | **76.0** | **71.0** | 0.0 / 38.6 / 0.0 / 61.4 |
| 4 | 2 | 100 | 74.0 | 58.8 | **89.0** | **53.0** | 0.0 / 58.8 / 0.0 / 41.1 |
| 4 | 3+ | 92 | 81.5 | 75.5 | **92.4** | **34.8** | 0.0 / 75.5 / 0.0 / 24.5 |
| 5 | 1 | 100 | 52.0 | 25.8 | **62.0** | **61.0** | 0.0 / 25.8 / 0.0 / 74.2 |
| 5 | 2 | 100 | 51.0 | 31.6 | **73.0** | **66.0** | 0.0 / 31.6 / 0.1 / 68.2 |
| 5 | 3+ | 192 | 74.0 | 62.4 | **85.4** | **45.8** | 0.0 / 62.4 / 0.0 / 37.6 |
| 6 | 1 | 100 | 30.0 | 17.4 | **48.0** | **45.0** | 0.0 / 17.4 / 0.0 / 82.6 |
| 6 | 2 | 100 | 39.0 | 20.8 | **61.0** | **60.0** | 0.0 / 20.8 / 0.0 / 79.2 |
| 6 | 3+ | 289 | 61.9 | 48.0 | **78.9** | **54.0** | 0.0 / 48.0 / 0.0 / 52.0 |
| 7 | 1 | 100 | 23.0 | 11.4 | **43.0** | **43.0** | 0.0 / 11.4 / 0.0 / 88.6 |
| 7 | 2 | 100 | 36.0 | 16.5 | **50.0** | **50.0** | 0.0 / 16.5 / 0.0 / 83.5 |
| 7 | 3+ | 386 | 57.3 | 40.4 | **71.0** | **55.7** | 0.1 / 40.4 / 0.1 / 59.5 |

## Raman only: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 96.0 | 85.8 | **98.0** | **40.0** | 0.0 / 85.8 / 0.0 / 14.2 |
| first | 3 | 100 | 88.0 | 72.4 | **92.0** | **49.0** | 0.0 / 72.4 / 0.0 / 27.6 |
| first | 4 | 100 | 73.0 | 57.2 | **83.0** | **56.0** | 0.0 / 57.2 / 0.0 / 42.8 |
| first | 5 | 100 | 64.0 | 41.2 | **67.0** | **54.0** | 0.0 / 41.2 / 0.0 / 58.8 |
| first | 6 | 100 | 48.0 | 27.6 | **62.0** | **53.0** | 0.0 / 27.6 / 0.0 / 72.2 |
| first | 7 | 100 | 31.0 | 19.1 | **49.0** | **45.0** | 0.0 / 19.1 / 0.0 / 80.9 |
| junk_stop | 2 | 100 | 0.0 | 0.4 | **2.0** | **2.0** | 0.4 / 0.0 / 1.1 / 98.4 |
| junk_stop | 3 | 92 | 97.8 | 77.0 | **96.7** | **58.7** | 77.0 / 0.0 / 0.3 / 22.7 |
| junk_stop | 4 | 92 | 100.0 | 99.7 | **100.0** | **2.2** | 99.7 / 0.0 / 0.0 / 0.3 |
| junk_stop | 5 | 92 | 100.0 | 98.9 | **100.0** | **8.7** | 98.9 / 0.0 / 0.0 / 1.1 |
| junk_stop | 6 | 89 | 100.0 | 99.4 | **100.0** | **4.5** | 99.4 / 0.0 / 0.0 / 0.6 |
| junk_stop | 7 | 87 | 100.0 | 98.6 | **100.0** | **5.7** | 98.6 / 0.0 / 0.1 / 1.3 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.0 / 99.8 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.0 / 99.9 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.1 / 99.7 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.4 | **3.4** | **3.4** | 0.4 / 0.0 / 0.0 / 99.4 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.3 / 99.6 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.2 / 99.6 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.4 | **3.0** | **3.0** | 0.4 / 0.0 / 0.0 / 99.6 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 1.2 / 98.6 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.2 / 99.5 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.0 / 99.8 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |

