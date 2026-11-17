# Before the adaptor stage: what r61 samples on each row family (p31g-s2a, §31g)

100 of the §31f probe tuples, samples of 2 – 7 minerals at 8 bands a mineral; bf16, the greedy answer and 8 samples at temperature 1.0. A group with mixed rewards is one GRPO can learn from. Rates in %.

## with LIBS: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 75.2 | 56.8 | **84.5** | **53.3** | 0.0 / 56.8 / 0.0 / 43.2 |
| declared: a mineral due | 2100 | 22.5 | 16.1 | **29.8** | **23.0** | 52.1 / 16.1 / 0.2 / 31.6 |
| stop: every mineral declared | 600 | 100.0 | 97.9 | **100.0** | **11.0** | 97.9 / 0.0 / 0.3 / 1.8 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 600 | 88.8 | 83.0 | **93.7** | **25.0** | 73.4 / 0.0 / 0.3 / 16.7 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 84.4 | 80.5 | **88.9** | **18.1** | 80.5 / 0.0 / 3.8 / 15.8 |
| remainder: a mineral due (fresh) | 2051 | 69.8 | 51.5 | **81.7** | **54.4** | 0.0 / 51.5 / 0.0 / 48.4 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.0 | **0.2** | **0.2** | 0.0 / 0.0 / 0.1 / 99.9 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.1 | **0.7** | **0.7** | 0.1 / 0.0 / 0.3 / 99.6 |

## with LIBS: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 1 | 100 | 60.0 | 52.5 | **77.0** | **49.0** | 4.1 / 48.4 / 0.1 / 47.4 |
| 2 | 100 | 73.0 | 50.5 | **85.0** | **72.0** | 41.0 / 9.5 / 1.0 / 48.4 |
| 3 | 100 | 100.0 | 99.9 | **100.0** | **1.0** | 99.9 / 0.0 / 0.0 / 0.1 |
| 4 | 100 | 100.0 | 98.6 | **100.0** | **5.0** | 98.6 / 0.0 / 0.2 / 1.1 |
| 5 | 100 | 100.0 | 98.2 | **100.0** | **12.0** | 98.2 / 0.0 / 0.1 / 1.6 |
| 6 | 100 | 100.0 | 98.4 | **100.0** | **11.0** | 98.4 / 0.0 / 0.1 / 1.5 |
| all | 600 | 88.8 | 83.0 | **93.7** | **25.0** | 73.4 / 9.6 / 0.3 / 16.7 |

## with LIBS: the impurity stop by whether the dilute mineral's elements show on the line

| declared | the dilute mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element (unexplained on the line) | 100 | 60.0 | 52.5 | **77.0** | **49.0** | 4.1 / 48.4 / 0.1 / 47.4 |
| 2 | adds an element (unexplained on the line) | 97 | 72.2 | 50.3 | **84.5** | **71.1** | 40.5 / 9.8 / 0.9 / 48.7 |
| 2 | adds none | 3 | 100.0 | 58.3 | **100.0** | **100.0** | 58.3 / 0.0 / 4.2 / 37.5 |
| 3+ | adds an element (unexplained on the line) | 347 | 100.0 | 98.7 | **100.0** | **7.5** | 98.7 / 0.0 / 0.1 / 1.2 |
| 3+ | adds none | 53 | 100.0 | 99.3 | **100.0** | **5.7** | 99.3 / 0.0 / 0.2 / 0.5 |

## with LIBS: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 20.0 | 12.1 | **41.0** | **39.0** | 12.1 / 0.0 / 19.0 / 68.9 |
| 1 | a real mineral (its name due) | 100 | 97.0 | 93.6 | **98.0** | **21.0** | 0.0 / 93.6 / 0.4 / 6.0 |
| 2 | junk (the stop due) | 92 | 93.5 | 80.4 | **97.8** | **50.0** | 80.4 / 0.0 / 1.9 / 17.7 |
| 2 | a real mineral (its name due) | 100 | 42.0 | 33.6 | **60.0** | **46.0** | 35.6 / 33.6 / 0.6 / 30.1 |
| 3 | junk (the stop due) | 92 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 3 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | junk (the stop due) | 92 | 100.0 | 99.7 | **100.0** | **2.2** | 99.7 / 0.0 / 0.0 / 0.3 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 99.1 / 0.0 / 0.0 / 0.9 |
| 5 | junk (the stop due) | 89 | 100.0 | 99.2 | **100.0** | **5.6** | 99.2 / 0.0 / 0.0 / 0.8 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 98.5 / 0.0 / 0.0 / 1.5 |
| 6 | junk (the stop due) | 87 | 100.0 | 98.9 | **100.0** | **9.2** | 98.9 / 0.0 / 0.0 / 1.1 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 98.5 / 0.0 / 0.1 / 1.4 |

## with LIBS: the sibling (one mineral missing) by whether it adds an element to the line

| declared | the missing mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element | 100 | 97.0 | 93.6 | **98.0** | **21.0** | 0.0 / 93.6 / 0.4 / 6.0 |
| 2 | adds an element | 96 | 42.7 | 33.9 | **60.4** | **46.9** | 34.5 / 33.9 / 0.7 / 31.0 |
| 2 | adds none (the line cannot tell it from junk) | 4 | 25.0 | 28.1 | **50.0** | **25.0** | 62.5 / 28.1 / 0.0 / 9.4 |
| 3 | adds an element | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 3 | adds none (the line cannot tell it from junk) | 8 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | adds an element | 90 | 0.0 | 0.0 | **0.0** | **0.0** | 99.2 / 0.0 / 0.0 / 0.8 |
| 4 | adds none (the line cannot tell it from junk) | 10 | 0.0 | 0.0 | **0.0** | **0.0** | 98.8 / 0.0 / 0.0 / 1.2 |
| 5 | adds an element | 89 | 0.0 | 0.0 | **0.0** | **0.0** | 98.5 / 0.0 / 0.0 / 1.5 |
| 5 | adds none (the line cannot tell it from junk) | 11 | 0.0 | 0.0 | **0.0** | **0.0** | 98.9 / 0.0 / 0.0 / 1.1 |
| 6 | adds an element | 88 | 0.0 | 0.0 | **0.0** | **0.0** | 98.4 / 0.0 / 0.1 / 1.4 |
| 6 | adds none (the line cannot tell it from junk) | 12 | 0.0 | 0.0 | **0.0** | **0.0** | 99.0 / 0.0 / 0.0 / 1.0 |

## with LIBS: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 97.0 | 93.6 | **98.0** | **21.0** | 0.0 / 93.6 / 0.4 / 6.0 |
| 3 | 1 | 100 | 88.0 | 65.9 | **98.0** | **73.0** | 0.0 / 65.9 / 0.1 / 34.0 |
| 3 | 2 | 100 | 42.0 | 33.6 | **60.0** | **46.0** | 35.6 / 33.6 / 0.6 / 30.1 |
| 4 | 1 | 100 | 59.0 | 33.5 | **70.0** | **60.0** | 0.0 / 33.5 / 0.4 / 66.1 |
| 4 | 2 | 100 | 41.0 | 27.9 | **62.0** | **55.0** | 20.6 / 27.9 / 1.0 / 50.5 |
| 4 | 3+ | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 5 | 1 | 100 | 35.0 | 20.5 | **53.0** | **50.0** | 0.0 / 20.5 / 0.1 / 79.4 |
| 5 | 2 | 100 | 27.0 | 14.6 | **39.0** | **36.0** | 17.4 / 14.6 / 0.6 / 67.4 |
| 5 | 3+ | 200 | 0.0 | 0.1 | **0.5** | **0.5** | 99.2 / 0.1 / 0.0 / 0.7 |
| 6 | 1 | 100 | 25.0 | 15.0 | **39.0** | **38.0** | 0.0 / 15.0 / 0.0 / 85.0 |
| 6 | 2 | 100 | 18.0 | 10.6 | **30.0** | **28.0** | 18.5 / 10.6 / 0.1 / 70.8 |
| 6 | 3+ | 300 | 0.0 | 0.1 | **1.0** | **1.0** | 98.8 / 0.1 / 0.0 / 1.1 |
| 7 | 1 | 100 | 25.0 | 13.1 | **41.0** | **40.0** | 0.0 / 13.1 / 0.0 / 86.9 |
| 7 | 2 | 100 | 16.0 | 9.2 | **28.0** | **28.0** | 16.2 / 9.2 / 0.0 / 74.5 |
| 7 | 3+ | 400 | 0.0 | 0.2 | **0.8** | **0.8** | 97.8 / 0.2 / 0.0 / 1.9 |

## with LIBS: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 97.0 | 95.6 | **100.0** | **8.0** | 0.0 / 95.6 / 0.0 / 4.4 |
| 3 | 1 | 100 | 86.0 | 69.6 | **96.0** | **71.0** | 0.1 / 69.6 / 0.0 / 30.2 |
| 3 | 2 | 92 | 97.8 | 93.6 | **100.0** | **19.6** | 0.0 / 93.6 / 0.0 / 6.4 |
| 4 | 1 | 100 | 75.0 | 40.5 | **90.0** | **84.0** | 0.0 / 40.5 / 0.0 / 59.5 |
| 4 | 2 | 100 | 88.0 | 67.5 | **94.0** | **60.0** | 0.0 / 67.5 / 0.0 / 32.5 |
| 4 | 3+ | 92 | 90.2 | 87.8 | **95.7** | **18.5** | 0.0 / 87.8 / 0.0 / 12.2 |
| 5 | 1 | 100 | 61.0 | 30.8 | **80.0** | **74.0** | 0.0 / 30.8 / 0.0 / 69.2 |
| 5 | 2 | 100 | 58.0 | 35.8 | **78.0** | **75.0** | 0.1 / 35.8 / 0.0 / 64.1 |
| 5 | 3+ | 192 | 85.4 | 73.1 | **91.7** | **46.9** | 0.0 / 73.1 / 0.0 / 26.9 |
| 6 | 1 | 100 | 38.0 | 15.4 | **55.0** | **55.0** | 0.0 / 15.4 / 0.0 / 84.6 |
| 6 | 2 | 100 | 58.0 | 25.2 | **73.0** | **71.0** | 0.0 / 25.2 / 0.1 / 74.6 |
| 6 | 3+ | 289 | 74.7 | 57.8 | **84.8** | **56.7** | 0.0 / 57.8 / 0.0 / 42.2 |
| 7 | 1 | 100 | 29.0 | 11.8 | **45.0** | **45.0** | 0.1 / 11.8 / 0.0 / 88.1 |
| 7 | 2 | 100 | 42.0 | 15.5 | **63.0** | **63.0** | 0.0 / 15.5 / 0.0 / 84.5 |
| 7 | 3+ | 386 | 64.0 | 45.3 | **77.7** | **57.3** | 0.1 / 45.3 / 0.0 / 54.6 |

## with LIBS: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 99.0 | 95.0 | **100.0** | **21.0** | 0.0 / 95.0 / 0.0 / 5.0 |
| first | 3 | 100 | 97.0 | 85.4 | **100.0** | **46.0** | 0.0 / 85.4 / 0.0 / 14.6 |
| first | 4 | 100 | 85.0 | 63.6 | **92.0** | **66.0** | 0.0 / 63.6 / 0.0 / 36.4 |
| first | 5 | 100 | 75.0 | 44.6 | **81.0** | **69.0** | 0.0 / 44.6 / 0.0 / 55.4 |
| first | 6 | 100 | 56.0 | 29.6 | **68.0** | **59.0** | 0.0 / 29.6 / 0.0 / 70.4 |
| first | 7 | 100 | 39.0 | 22.6 | **66.0** | **59.0** | 0.1 / 22.6 / 0.0 / 77.2 |
| junk_stop | 2 | 100 | 20.0 | 12.1 | **41.0** | **39.0** | 12.1 / 0.0 / 19.0 / 68.9 |
| junk_stop | 3 | 92 | 93.5 | 80.4 | **97.8** | **50.0** | 80.4 / 0.0 / 1.9 / 17.7 |
| junk_stop | 4 | 92 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| junk_stop | 5 | 92 | 100.0 | 99.7 | **100.0** | **2.2** | 99.7 / 0.0 / 0.0 / 0.3 |
| junk_stop | 6 | 89 | 100.0 | 99.2 | **100.0** | **5.6** | 99.2 / 0.0 / 0.0 / 0.8 |
| junk_stop | 7 | 87 | 100.0 | 98.9 | **100.0** | **9.2** | 98.9 / 0.0 / 0.0 / 1.1 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.0 / 99.9 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.3 / 99.7 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.1 / 99.9 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.1 / 99.9 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.0 / 99.8 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.5 / 99.5 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.4 / 99.5 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.6 / 99.4 |

## Raman only: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 71.2 | 52.2 | **80.7** | **54.2** | 0.0 / 52.2 / 0.0 / 47.8 |
| declared: a mineral due | 2100 | 15.7 | 11.2 | **22.5** | **18.2** | 58.4 / 11.2 / 0.2 / 30.2 |
| stop: every mineral declared | 600 | 100.0 | 98.5 | **100.0** | **8.5** | 98.5 / 0.0 / 0.1 / 1.5 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 600 | 94.8 | 89.0 | **97.5** | **21.7** | 88.8 / 0.0 / 0.1 / 11.0 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 80.8 | 77.3 | **81.3** | **13.9** | 77.3 / 0.0 / 0.6 / 22.1 |
| remainder: a mineral due (fresh) | 2051 | 61.5 | 44.0 | **74.2** | **53.0** | 0.0 / 44.0 / 0.0 / 56.0 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.1 | **0.5** | **0.5** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.1 | **0.5** | **0.5** | 0.1 / 0.0 / 0.4 / 99.6 |

## Raman only: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 1 | 100 | 70.0 | 46.1 | **85.0** | **71.0** | 44.9 / 1.2 / 0.2 / 53.6 |
| 2 | 100 | 99.0 | 89.9 | **100.0** | **41.0** | 89.9 / 0.0 / 0.1 / 10.0 |
| 3 | 100 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | 100 | 100.0 | 99.5 | **100.0** | **4.0** | 99.5 / 0.0 / 0.0 / 0.5 |
| 5 | 100 | 100.0 | 99.4 | **100.0** | **5.0** | 99.4 / 0.0 / 0.0 / 0.6 |
| 6 | 100 | 100.0 | 98.9 | **100.0** | **9.0** | 98.9 / 0.0 / 0.1 / 1.0 |
| all | 600 | 94.8 | 89.0 | **97.5** | **21.7** | 88.8 / 0.2 / 0.1 / 11.0 |

## Raman only: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 0.0 | 0.4 | **2.0** | **2.0** | 0.4 / 0.0 / 2.9 / 96.8 |
| 1 | a real mineral (its name due) | 100 | 80.0 | 66.4 | **91.0** | **53.0** | 0.1 / 66.4 / 1.0 / 32.5 |
| 2 | junk (the stop due) | 92 | 93.5 | 74.3 | **94.6** | **65.2** | 74.3 / 0.0 / 0.5 / 25.1 |
| 2 | a real mineral (its name due) | 100 | 16.0 | 11.9 | **29.0** | **26.0** | 63.2 / 11.9 / 0.4 / 24.5 |
| 3 | junk (the stop due) | 92 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 3 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | junk (the stop due) | 92 | 100.0 | 99.5 | **100.0** | **4.3** | 99.5 / 0.0 / 0.0 / 0.5 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 98.4 / 0.2 / 0.1 / 1.2 |
| 5 | junk (the stop due) | 89 | 100.0 | 99.0 | **100.0** | **6.7** | 99.0 / 0.0 / 0.0 / 1.0 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 99.4 / 0.0 / 0.0 / 0.6 |
| 6 | junk (the stop due) | 87 | 100.0 | 99.3 | **100.0** | **5.7** | 99.3 / 0.0 / 0.0 / 0.7 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 98.0 / 0.0 / 0.0 / 2.0 |

## Raman only: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 80.0 | 66.4 | **91.0** | **53.0** | 0.1 / 66.4 / 1.0 / 32.5 |
| 3 | 1 | 100 | 66.0 | 51.1 | **79.0** | **55.0** | 0.0 / 51.1 / 0.0 / 48.9 |
| 3 | 2 | 100 | 16.0 | 11.9 | **29.0** | **26.0** | 63.2 / 11.9 / 0.4 / 24.5 |
| 4 | 1 | 100 | 54.0 | 27.3 | **60.0** | **53.0** | 0.0 / 27.3 / 1.4 / 71.4 |
| 4 | 2 | 100 | 21.0 | 15.0 | **30.0** | **27.0** | 43.5 / 15.0 / 0.0 / 41.5 |
| 4 | 3+ | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 5 | 1 | 100 | 30.0 | 18.8 | **41.0** | **36.0** | 0.0 / 18.8 / 0.2 / 81.0 |
| 5 | 2 | 100 | 9.0 | 7.8 | **24.0** | **22.0** | 42.0 / 7.8 / 0.1 / 50.1 |
| 5 | 3+ | 200 | 0.0 | 0.2 | **1.5** | **1.5** | 99.1 / 0.2 / 0.1 / 0.6 |
| 6 | 1 | 100 | 21.0 | 14.6 | **38.0** | **35.0** | 0.1 / 14.6 / 0.0 / 85.2 |
| 6 | 2 | 100 | 6.0 | 6.4 | **20.0** | **18.0** | 43.4 / 6.4 / 0.0 / 50.2 |
| 6 | 3+ | 300 | 0.0 | 0.0 | **0.3** | **0.3** | 99.5 / 0.0 / 0.0 / 0.5 |
| 7 | 1 | 100 | 16.0 | 9.6 | **32.0** | **31.0** | 0.0 / 9.6 / 0.1 / 90.2 |
| 7 | 2 | 100 | 10.0 | 6.2 | **23.0** | **22.0** | 41.1 / 6.2 / 0.0 / 52.6 |
| 7 | 3+ | 400 | 0.0 | 0.0 | **0.2** | **0.2** | 98.9 / 0.0 / 0.0 / 1.0 |

## Raman only: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 96.0 | 90.0 | **100.0** | **31.0** | 0.0 / 90.0 / 0.0 / 10.0 |
| 3 | 1 | 100 | 82.0 | 66.9 | **95.0** | **64.0** | 0.0 / 66.9 / 0.0 / 33.1 |
| 3 | 2 | 92 | 90.2 | 82.2 | **95.7** | **30.4** | 0.0 / 82.2 / 0.0 / 17.8 |
| 4 | 1 | 100 | 70.0 | 35.5 | **77.0** | **71.0** | 0.0 / 35.5 / 0.1 / 64.4 |
| 4 | 2 | 100 | 74.0 | 54.8 | **81.0** | **56.0** | 0.0 / 54.8 / 0.1 / 45.1 |
| 4 | 3+ | 92 | 80.4 | 73.1 | **89.1** | **35.9** | 0.0 / 73.1 / 0.0 / 26.9 |
| 5 | 1 | 100 | 57.0 | 24.4 | **75.0** | **72.0** | 0.0 / 24.4 / 0.0 / 75.6 |
| 5 | 2 | 100 | 51.0 | 30.5 | **68.0** | **61.0** | 0.0 / 30.5 / 0.0 / 69.5 |
| 5 | 3+ | 192 | 74.5 | 61.7 | **83.9** | **48.4** | 0.0 / 61.7 / 0.1 / 38.3 |
| 6 | 1 | 100 | 30.0 | 13.6 | **58.0** | **58.0** | 0.0 / 13.6 / 0.0 / 86.4 |
| 6 | 2 | 100 | 46.0 | 17.9 | **58.0** | **57.0** | 0.0 / 17.9 / 0.0 / 82.1 |
| 6 | 3+ | 289 | 63.0 | 47.8 | **78.5** | **57.4** | 0.0 / 47.8 / 0.0 / 52.2 |
| 7 | 1 | 100 | 24.0 | 9.8 | **37.0** | **37.0** | 0.0 / 9.8 / 0.0 / 90.2 |
| 7 | 2 | 100 | 32.0 | 13.1 | **44.0** | **44.0** | 0.0 / 13.1 / 0.1 / 86.8 |
| 7 | 3+ | 386 | 56.2 | 37.8 | **69.9** | **56.2** | 0.1 / 37.8 / 0.0 / 62.0 |

## Raman only: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 95.0 | 86.2 | **98.0** | **38.0** | 0.0 / 86.2 / 0.0 / 13.8 |
| first | 3 | 100 | 86.0 | 75.8 | **92.0** | **43.0** | 0.0 / 75.8 / 0.0 / 24.2 |
| first | 4 | 100 | 78.0 | 59.4 | **87.0** | **60.0** | 0.0 / 59.4 / 0.0 / 40.6 |
| first | 5 | 100 | 72.0 | 42.6 | **82.0** | **71.0** | 0.0 / 42.6 / 0.0 / 57.4 |
| first | 6 | 100 | 55.0 | 29.0 | **69.0** | **62.0** | 0.0 / 29.0 / 0.0 / 71.0 |
| first | 7 | 100 | 41.0 | 20.2 | **56.0** | **51.0** | 0.0 / 20.2 / 0.0 / 79.8 |
| junk_stop | 2 | 100 | 0.0 | 0.4 | **2.0** | **2.0** | 0.4 / 0.0 / 2.9 / 96.8 |
| junk_stop | 3 | 92 | 93.5 | 74.3 | **94.6** | **65.2** | 74.3 / 0.0 / 0.5 / 25.1 |
| junk_stop | 4 | 92 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| junk_stop | 5 | 92 | 100.0 | 99.5 | **100.0** | **4.3** | 99.5 / 0.0 / 0.0 / 0.5 |
| junk_stop | 6 | 89 | 100.0 | 99.0 | **100.0** | **6.7** | 99.0 / 0.0 / 0.0 / 1.0 |
| junk_stop | 7 | 87 | 100.0 | 99.3 | **100.0** | **5.7** | 99.3 / 0.0 / 0.0 / 0.7 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.1 / 99.9 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.4 / 99.5 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.1 / 99.7 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.1 / 99.7 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.4 / 99.6 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.8 / 99.1 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.5 / 99.5 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.4 / 99.6 |

