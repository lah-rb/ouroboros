# Before the adaptor stage: what r61 samples on each row family (p31i-s3, §31g)

100 of the §31f probe tuples, samples of 2 – 7 minerals at 8 bands a mineral; bf16, the greedy answer and 8 samples at temperature 1.0. A group with mixed rewards is one GRPO can learn from. Rates in %.

## with LIBS: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 68.7 | 58.1 | **78.2** | **40.3** | 0.0 / 58.1 / 0.0 / 41.9 |
| declared: a mineral due | 2100 | 39.8 | 31.3 | **50.2** | **33.8** | 5.0 / 31.3 / 1.1 / 62.6 |
| stop: every mineral declared | 600 | 93.2 | 89.9 | **96.8** | **16.3** | 89.9 / 0.0 / 0.8 / 9.3 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 600 | 88.0 | 83.5 | **93.2** | **23.3** | 83.3 / 0.0 / 1.3 / 15.2 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 27.7 | 21.7 | **40.0** | **27.2** | 21.7 / 0.0 / 3.8 / 74.4 |
| remainder: a mineral due (fresh) | 2051 | 74.2 | 63.1 | **82.7** | **40.8** | 0.1 / 63.1 / 0.0 / 36.8 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 9.6 | 6.7 | **16.5** | **13.6** | 6.7 / 0.0 / 0.0 / 93.3 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 92.8 | 87.7 | **96.2** | **23.0** | 87.7 / 0.0 / 0.2 / 12.1 |

## with LIBS: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 1 | 100 | 99.0 | 98.4 | **100.0** | **3.0** | 97.9 / 0.5 / 0.0 / 1.6 |
| 2 | 100 | 97.0 | 93.5 | **98.0** | **15.0** | 93.4 / 0.1 / 0.1 / 6.4 |
| 3 | 100 | 81.0 | 71.2 | **88.0** | **40.0** | 71.0 / 0.2 / 2.0 / 26.8 |
| 4 | 100 | 66.0 | 61.9 | **83.0** | **42.0** | 61.9 / 0.0 / 4.2 / 33.9 |
| 5 | 100 | 85.0 | 78.1 | **90.0** | **33.0** | 78.1 / 0.0 / 1.5 / 20.4 |
| 6 | 100 | 100.0 | 97.8 | **100.0** | **7.0** | 97.8 / 0.0 / 0.1 / 2.1 |
| all | 600 | 88.0 | 83.5 | **93.2** | **23.3** | 83.3 / 0.1 / 1.3 / 15.2 |

## with LIBS: the impurity stop by whether the dilute mineral's elements show on the line

| declared | the dilute mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element (unexplained on the line) | 100 | 99.0 | 98.4 | **100.0** | **3.0** | 97.9 / 0.5 / 0.0 / 1.6 |
| 2 | adds an element (unexplained on the line) | 97 | 96.9 | 93.3 | **97.9** | **15.5** | 93.2 / 0.1 / 0.1 / 6.6 |
| 2 | adds none | 3 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 3+ | adds an element (unexplained on the line) | 347 | 81.6 | 75.6 | **88.8** | **30.8** | 75.5 / 0.1 / 2.1 / 22.3 |
| 3+ | adds none | 53 | 92.5 | 88.0 | **100.0** | **28.3** | 88.0 / 0.0 / 1.4 / 10.6 |

## with LIBS: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 12.0 | 7.4 | **22.0** | **21.0** | 7.4 / 0.0 / 3.4 / 89.2 |
| 1 | a real mineral (its name due) | 100 | 97.0 | 90.0 | **97.0** | **24.0** | 0.0 / 90.0 / 0.0 / 10.0 |
| 2 | junk (the stop due) | 92 | 9.8 | 3.8 | **18.5** | **18.5** | 3.8 / 0.0 / 7.5 / 88.6 |
| 2 | a real mineral (its name due) | 100 | 68.0 | 58.8 | **75.0** | **37.0** | 1.4 / 58.8 / 2.2 / 37.6 |
| 3 | junk (the stop due) | 92 | 13.0 | 7.5 | **23.9** | **21.7** | 7.5 / 0.0 / 3.1 / 89.3 |
| 3 | a real mineral (its name due) | 100 | 36.0 | 29.9 | **47.0** | **33.0** | 5.5 / 29.9 / 3.2 / 61.4 |
| 4 | junk (the stop due) | 92 | 26.1 | 13.9 | **33.7** | **29.3** | 13.9 / 0.0 / 3.4 / 82.7 |
| 4 | a real mineral (its name due) | 100 | 21.0 | 16.5 | **27.0** | **19.0** | 9.9 / 16.5 / 2.6 / 71.0 |
| 5 | junk (the stop due) | 89 | 36.0 | 31.7 | **59.6** | **42.7** | 31.7 / 0.0 / 1.7 / 66.6 |
| 5 | a real mineral (its name due) | 100 | 11.0 | 8.9 | **17.0** | **14.0** | 22.9 / 8.9 / 2.9 / 65.4 |
| 6 | junk (the stop due) | 87 | 73.6 | 70.4 | **87.4** | **31.0** | 70.4 / 0.0 / 3.7 / 25.9 |
| 6 | a real mineral (its name due) | 100 | 5.0 | 5.2 | **8.0** | **4.0** | 61.6 / 5.2 / 2.6 / 30.5 |

## with LIBS: the sibling (one mineral missing) by whether it adds an element to the line

| declared | the missing mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element | 100 | 97.0 | 90.0 | **97.0** | **24.0** | 0.0 / 90.0 / 0.0 / 10.0 |
| 2 | adds an element | 96 | 67.7 | 58.1 | **75.0** | **38.5** | 1.4 / 58.1 / 2.3 / 38.2 |
| 2 | adds none (the line cannot tell it from junk) | 4 | 75.0 | 75.0 | **75.0** | **0.0** | 0.0 / 75.0 / 0.0 / 25.0 |
| 3 | adds an element | 92 | 33.7 | 28.3 | **44.6** | **31.5** | 6.0 / 28.3 / 3.5 / 62.2 |
| 3 | adds none (the line cannot tell it from junk) | 8 | 62.5 | 48.4 | **75.0** | **50.0** | 0.0 / 48.4 / 0.0 / 51.6 |
| 4 | adds an element | 90 | 18.9 | 14.9 | **25.6** | **18.9** | 10.0 / 14.9 / 2.6 / 72.5 |
| 4 | adds none (the line cannot tell it from junk) | 10 | 40.0 | 31.2 | **40.0** | **20.0** | 8.8 / 31.2 / 2.5 / 57.5 |
| 5 | adds an element | 89 | 9.0 | 6.6 | **15.7** | **15.7** | 24.9 / 6.6 / 3.2 / 65.3 |
| 5 | adds none (the line cannot tell it from junk) | 11 | 27.3 | 27.3 | **27.3** | **0.0** | 6.8 / 27.3 / 0.0 / 65.9 |
| 6 | adds an element | 88 | 4.5 | 4.8 | **8.0** | **4.5** | 61.2 / 4.8 / 3.0 / 31.0 |
| 6 | adds none (the line cannot tell it from junk) | 12 | 8.3 | 8.3 | **8.3** | **0.0** | 64.6 / 8.3 / 0.0 / 27.1 |

## with LIBS: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 97.0 | 90.0 | **97.0** | **24.0** | 0.0 / 90.0 / 0.0 / 10.0 |
| 3 | 1 | 100 | 81.0 | 70.2 | **94.0** | **52.0** | 0.0 / 70.2 / 0.0 / 29.8 |
| 3 | 2 | 100 | 68.0 | 58.8 | **75.0** | **37.0** | 1.4 / 58.8 / 2.2 / 37.6 |
| 4 | 1 | 100 | 54.0 | 46.8 | **71.0** | **48.0** | 0.0 / 46.8 / 0.1 / 53.1 |
| 4 | 2 | 100 | 59.0 | 44.9 | **64.0** | **38.0** | 0.0 / 44.9 / 1.1 / 54.0 |
| 4 | 3+ | 100 | 36.0 | 29.9 | **47.0** | **33.0** | 5.5 / 29.9 / 3.2 / 61.4 |
| 5 | 1 | 100 | 50.0 | 35.2 | **64.0** | **51.0** | 0.0 / 35.2 / 0.0 / 64.8 |
| 5 | 2 | 100 | 45.0 | 34.2 | **56.0** | **43.0** | 0.0 / 34.2 / 0.4 / 65.4 |
| 5 | 3+ | 200 | 31.5 | 22.1 | **40.5** | **31.0** | 5.1 / 22.1 / 1.6 / 71.1 |
| 6 | 1 | 100 | 41.0 | 28.7 | **58.0** | **46.0** | 0.0 / 28.7 / 0.0 / 71.2 |
| 6 | 2 | 100 | 39.0 | 26.0 | **50.0** | **37.0** | 0.1 / 26.0 / 1.0 / 72.9 |
| 6 | 3+ | 300 | 21.0 | 15.8 | **30.7** | **24.0** | 7.8 / 15.8 / 1.8 / 74.6 |
| 7 | 1 | 100 | 34.0 | 22.8 | **46.0** | **38.0** | 0.0 / 22.8 / 0.0 / 77.2 |
| 7 | 2 | 100 | 34.0 | 22.4 | **44.0** | **37.0** | 0.0 / 22.4 / 1.0 / 76.6 |
| 7 | 3+ | 400 | 18.0 | 14.0 | **28.7** | **22.8** | 16.0 / 14.0 / 1.6 / 68.5 |

## with LIBS: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 100.0 | 97.9 | **100.0** | **9.0** | 0.0 / 97.9 / 0.0 / 2.1 |
| 3 | 1 | 100 | 87.0 | 77.8 | **94.0** | **39.0** | 0.0 / 77.8 / 0.0 / 22.2 |
| 3 | 2 | 92 | 95.7 | 93.2 | **98.9** | **12.0** | 0.0 / 93.2 / 0.0 / 6.8 |
| 4 | 1 | 100 | 75.0 | 61.8 | **80.0** | **40.0** | 0.0 / 61.8 / 0.0 / 38.2 |
| 4 | 2 | 100 | 82.0 | 74.2 | **90.0** | **41.0** | 0.0 / 74.2 / 0.0 / 25.8 |
| 4 | 3+ | 92 | 88.0 | 86.3 | **94.6** | **20.7** | 0.3 / 86.3 / 0.0 / 13.5 |
| 5 | 1 | 100 | 69.0 | 51.4 | **83.0** | **66.0** | 0.0 / 51.4 / 0.0 / 48.6 |
| 5 | 2 | 100 | 72.0 | 53.0 | **83.0** | **55.0** | 0.0 / 53.0 / 0.0 / 47.0 |
| 5 | 3+ | 192 | 83.9 | 76.8 | **88.5** | **28.1** | 0.5 / 76.8 / 0.1 / 22.7 |
| 6 | 1 | 100 | 51.0 | 37.5 | **69.0** | **54.0** | 0.0 / 37.5 / 0.0 / 62.5 |
| 6 | 2 | 100 | 58.0 | 41.6 | **67.0** | **49.0** | 0.0 / 41.6 / 0.0 / 58.4 |
| 6 | 3+ | 289 | 77.2 | 66.3 | **83.4** | **42.6** | 0.4 / 66.3 / 0.0 / 33.3 |
| 7 | 1 | 100 | 46.0 | 32.6 | **61.0** | **50.0** | 0.0 / 32.6 / 0.0 / 67.4 |
| 7 | 2 | 100 | 58.0 | 38.2 | **70.0** | **56.0** | 0.0 / 38.2 / 0.0 / 61.8 |
| 7 | 3+ | 386 | 69.9 | 58.0 | **80.3** | **44.0** | 0.0 / 58.0 / 0.0 / 41.9 |

## with LIBS: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 95.0 | 92.6 | **99.0** | **20.0** | 0.0 / 92.6 / 0.0 / 7.4 |
| first | 3 | 100 | 88.0 | 80.1 | **94.0** | **37.0** | 0.0 / 80.1 / 0.0 / 19.9 |
| first | 4 | 100 | 76.0 | 63.0 | **84.0** | **43.0** | 0.0 / 63.0 / 0.0 / 37.0 |
| first | 5 | 100 | 65.0 | 52.1 | **81.0** | **55.0** | 0.0 / 52.1 / 0.0 / 47.9 |
| first | 6 | 100 | 50.0 | 33.9 | **59.0** | **44.0** | 0.0 / 33.9 / 0.0 / 66.1 |
| first | 7 | 100 | 38.0 | 27.0 | **52.0** | **43.0** | 0.0 / 27.0 / 0.0 / 73.0 |
| junk_stop | 2 | 100 | 12.0 | 7.4 | **22.0** | **21.0** | 7.4 / 0.0 / 3.4 / 89.2 |
| junk_stop | 3 | 92 | 9.8 | 3.8 | **18.5** | **18.5** | 3.8 / 0.0 / 7.5 / 88.6 |
| junk_stop | 4 | 92 | 13.0 | 7.5 | **23.9** | **21.7** | 7.5 / 0.0 / 3.1 / 89.3 |
| junk_stop | 5 | 92 | 26.1 | 13.9 | **33.7** | **29.3** | 13.9 / 0.0 / 3.4 / 82.7 |
| junk_stop | 6 | 89 | 36.0 | 31.7 | **59.6** | **42.7** | 31.7 / 0.0 / 1.7 / 66.6 |
| junk_stop | 7 | 87 | 73.6 | 70.4 | **87.4** | **31.0** | 70.4 / 0.0 / 3.7 / 25.9 |
| rem_junk · imp | 2 | 100 | 1.0 | 1.1 | **5.0** | **5.0** | 1.1 / 0.0 / 0.0 / 98.9 |
| rem_junk · imp | 3 | 92 | 7.6 | 5.2 | **10.9** | **7.6** | 5.2 / 0.0 / 0.1 / 94.7 |
| rem_junk · imp | 4 | 92 | 9.8 | 5.2 | **18.5** | **17.4** | 5.2 / 0.0 / 0.0 / 94.8 |
| rem_junk · imp | 5 | 92 | 12.0 | 8.6 | **23.9** | **21.7** | 8.6 / 0.0 / 0.0 / 91.3 |
| rem_junk · imp | 6 | 89 | 18.0 | 11.7 | **21.3** | **15.7** | 11.7 / 0.0 / 0.0 / 88.3 |
| rem_junk · imp | 7 | 87 | 10.3 | 9.2 | **20.7** | **14.9** | 9.2 / 0.0 / 0.0 / 90.8 |
| rem_junk · strag | 2 | 100 | 83.0 | 71.6 | **91.0** | **44.0** | 71.6 / 0.0 / 0.0 / 28.4 |
| rem_junk · strag | 3 | 100 | 84.0 | 79.9 | **92.0** | **30.0** | 79.9 / 0.0 / 1.1 / 19.0 |
| rem_junk · strag | 4 | 100 | 95.0 | 91.0 | **97.0** | **19.0** | 91.0 / 0.0 / 0.1 / 8.9 |
| rem_junk · strag | 5 | 100 | 99.0 | 94.2 | **99.0** | **17.0** | 94.2 / 0.0 / 0.0 / 5.8 |
| rem_junk · strag | 6 | 100 | 98.0 | 95.9 | **99.0** | **10.0** | 95.9 / 0.0 / 0.0 / 4.1 |
| rem_junk · strag | 7 | 100 | 98.0 | 93.5 | **99.0** | **18.0** | 93.5 / 0.0 / 0.0 / 6.5 |

## Raman only: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 63.0 | 51.5 | **73.2** | **41.2** | 0.0 / 51.5 / 0.0 / 48.5 |
| declared: a mineral due | 2100 | 31.2 | 24.2 | **41.9** | **30.4** | 5.6 / 24.2 / 1.0 / 69.2 |
| stop: every mineral declared | 600 | 92.7 | 89.9 | **97.2** | **16.7** | 89.9 / 0.0 / 0.5 / 9.6 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 600 | 89.7 | 85.7 | **93.7** | **19.7** | 85.6 / 0.0 / 0.7 / 13.6 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 25.4 | 20.5 | **36.4** | **25.4** | 20.5 / 0.0 / 2.0 / 77.4 |
| remainder: a mineral due (fresh) | 2051 | 64.5 | 52.1 | **74.9** | **43.6** | 1.4 / 52.1 / 0.0 / 46.5 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 9.4 | 6.6 | **15.9** | **13.4** | 6.6 / 0.0 / 0.1 / 93.3 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 92.8 | 87.5 | **96.0** | **24.2** | 87.5 / 0.0 / 0.2 / 12.3 |

## Raman only: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 1 | 100 | 100.0 | 99.6 | **100.0** | **1.0** | 99.5 / 0.1 / 0.0 / 0.4 |
| 2 | 100 | 97.0 | 96.0 | **99.0** | **10.0** | 96.0 / 0.0 / 0.0 / 4.0 |
| 3 | 100 | 81.0 | 74.9 | **88.0** | **31.0** | 74.9 / 0.0 / 2.1 / 22.9 |
| 4 | 100 | 73.0 | 64.0 | **82.0** | **38.0** | 63.9 / 0.1 / 1.6 / 34.2 |
| 5 | 100 | 87.0 | 82.1 | **93.0** | **27.0** | 82.1 / 0.0 / 0.4 / 17.5 |
| 6 | 100 | 100.0 | 97.4 | **100.0** | **11.0** | 97.4 / 0.0 / 0.0 / 2.6 |
| all | 600 | 89.7 | 85.7 | **93.7** | **19.7** | 85.6 / 0.0 / 0.7 / 13.6 |

## Raman only: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 3.0 | 1.9 | **7.0** | **7.0** | 1.9 / 0.0 / 1.4 / 96.8 |
| 1 | a real mineral (its name due) | 100 | 75.0 | 67.1 | **83.0** | **33.0** | 0.5 / 67.1 / 0.2 / 32.1 |
| 2 | junk (the stop due) | 92 | 7.6 | 4.8 | **20.7** | **20.7** | 4.8 / 0.0 / 4.5 / 90.8 |
| 2 | a real mineral (its name due) | 100 | 39.0 | 33.9 | **50.0** | **33.0** | 3.1 / 33.9 / 2.2 / 60.8 |
| 3 | junk (the stop due) | 92 | 13.0 | 7.6 | **25.0** | **23.9** | 7.6 / 0.0 / 2.2 / 90.2 |
| 3 | a real mineral (its name due) | 100 | 22.0 | 20.1 | **31.0** | **19.0** | 8.2 / 20.1 / 1.9 / 69.8 |
| 4 | junk (the stop due) | 92 | 21.7 | 14.5 | **37.0** | **32.6** | 14.5 / 0.0 / 1.8 / 83.7 |
| 4 | a real mineral (its name due) | 100 | 11.0 | 11.5 | **26.0** | **22.0** | 14.2 / 11.5 / 2.1 / 72.1 |
| 5 | junk (the stop due) | 89 | 36.0 | 29.5 | **49.4** | **38.2** | 29.5 / 0.0 / 1.1 / 69.2 |
| 5 | a real mineral (its name due) | 100 | 8.0 | 6.8 | **12.0** | **9.0** | 24.4 / 6.8 / 1.1 / 67.6 |
| 6 | junk (the stop due) | 87 | 75.9 | 69.5 | **85.1** | **32.2** | 69.5 / 0.0 / 1.0 / 29.5 |
| 6 | a real mineral (its name due) | 100 | 4.0 | 4.4 | **8.0** | **5.0** | 65.0 / 4.4 / 1.2 / 29.4 |

## Raman only: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 75.0 | 67.1 | **83.0** | **33.0** | 0.5 / 67.1 / 0.2 / 32.1 |
| 3 | 1 | 100 | 70.0 | 55.9 | **76.0** | **44.0** | 0.1 / 55.9 / 0.0 / 44.0 |
| 3 | 2 | 100 | 39.0 | 33.9 | **50.0** | **33.0** | 3.1 / 33.9 / 2.2 / 60.8 |
| 4 | 1 | 100 | 49.0 | 40.2 | **68.0** | **49.0** | 0.0 / 40.2 / 0.1 / 59.6 |
| 4 | 2 | 100 | 44.0 | 35.9 | **58.0** | **37.0** | 0.2 / 35.9 / 1.1 / 62.7 |
| 4 | 3+ | 100 | 22.0 | 20.1 | **31.0** | **19.0** | 8.2 / 20.1 / 1.9 / 69.8 |
| 5 | 1 | 100 | 43.0 | 30.8 | **58.0** | **48.0** | 0.0 / 30.8 / 0.1 / 69.1 |
| 5 | 2 | 100 | 37.0 | 26.9 | **47.0** | **36.0** | 0.0 / 26.9 / 0.2 / 72.9 |
| 5 | 3+ | 200 | 17.0 | 14.1 | **30.5** | **25.5** | 7.2 / 14.1 / 1.8 / 76.9 |
| 6 | 1 | 100 | 40.0 | 25.0 | **55.0** | **44.0** | 0.0 / 25.0 / 0.0 / 75.0 |
| 6 | 2 | 100 | 30.0 | 21.6 | **37.0** | **29.0** | 0.0 / 21.6 / 1.0 / 77.4 |
| 6 | 3+ | 300 | 16.7 | 12.5 | **23.3** | **18.0** | 8.2 / 12.5 / 1.4 / 77.8 |
| 7 | 1 | 100 | 33.0 | 19.6 | **45.0** | **43.0** | 0.0 / 19.6 / 0.0 / 80.4 |
| 7 | 2 | 100 | 31.0 | 20.4 | **42.0** | **35.0** | 0.0 / 20.4 / 1.0 / 78.6 |
| 7 | 3+ | 400 | 14.8 | 11.1 | **24.5** | **20.8** | 16.8 / 11.1 / 1.4 / 70.7 |

## Raman only: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 95.0 | 90.8 | **100.0** | **27.0** | 0.0 / 90.8 / 0.0 / 9.2 |
| 3 | 1 | 100 | 74.0 | 65.2 | **89.0** | **45.0** | 0.0 / 65.2 / 0.0 / 34.8 |
| 3 | 2 | 92 | 84.8 | 79.6 | **90.2** | **27.2** | 2.2 / 79.6 / 0.0 / 18.2 |
| 4 | 1 | 100 | 68.0 | 51.2 | **76.0** | **52.0** | 0.0 / 51.2 / 0.0 / 48.8 |
| 4 | 2 | 100 | 67.0 | 58.5 | **80.0** | **46.0** | 0.0 / 58.5 / 0.0 / 41.5 |
| 4 | 3+ | 92 | 78.3 | 72.8 | **85.9** | **22.8** | 3.4 / 72.8 / 0.0 / 23.8 |
| 5 | 1 | 100 | 60.0 | 38.5 | **71.0** | **58.0** | 0.0 / 38.5 / 0.0 / 61.5 |
| 5 | 2 | 100 | 60.0 | 46.0 | **76.0** | **55.0** | 0.2 / 46.0 / 0.0 / 53.8 |
| 5 | 3+ | 192 | 74.0 | 63.1 | **80.2** | **39.1** | 2.9 / 63.1 / 0.0 / 34.0 |
| 6 | 1 | 100 | 49.0 | 34.1 | **63.0** | **51.0** | 0.1 / 34.1 / 0.0 / 65.8 |
| 6 | 2 | 100 | 53.0 | 35.9 | **66.0** | **54.0** | 0.0 / 35.9 / 0.0 / 64.1 |
| 6 | 3+ | 289 | 63.0 | 51.0 | **71.6** | **40.8** | 3.2 / 51.0 / 0.0 / 45.8 |
| 7 | 1 | 100 | 46.0 | 28.1 | **54.0** | **42.0** | 0.0 / 28.1 / 0.0 / 71.9 |
| 7 | 2 | 100 | 51.0 | 33.4 | **67.0** | **56.0** | 0.0 / 33.4 / 0.0 / 66.6 |
| 7 | 3+ | 386 | 58.5 | 46.1 | **70.2** | **44.0** | 2.1 / 46.1 / 0.0 / 51.7 |

## Raman only: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 91.0 | 82.5 | **92.0** | **27.0** | 0.0 / 82.5 / 0.0 / 17.5 |
| first | 3 | 100 | 83.0 | 70.0 | **90.0** | **44.0** | 0.0 / 70.0 / 0.0 / 30.0 |
| first | 4 | 100 | 71.0 | 57.8 | **82.0** | **45.0** | 0.0 / 57.8 / 0.0 / 42.2 |
| first | 5 | 100 | 58.0 | 46.1 | **73.0** | **51.0** | 0.0 / 46.1 / 0.0 / 53.9 |
| first | 6 | 100 | 43.0 | 27.9 | **53.0** | **40.0** | 0.0 / 27.9 / 0.0 / 72.1 |
| first | 7 | 100 | 32.0 | 24.8 | **49.0** | **40.0** | 0.0 / 24.8 / 0.0 / 75.2 |
| junk_stop | 2 | 100 | 3.0 | 1.9 | **7.0** | **7.0** | 1.9 / 0.0 / 1.4 / 96.8 |
| junk_stop | 3 | 92 | 7.6 | 4.8 | **20.7** | **20.7** | 4.8 / 0.0 / 4.5 / 90.8 |
| junk_stop | 4 | 92 | 13.0 | 7.6 | **25.0** | **23.9** | 7.6 / 0.0 / 2.2 / 90.2 |
| junk_stop | 5 | 92 | 21.7 | 14.5 | **37.0** | **32.6** | 14.5 / 0.0 / 1.8 / 83.7 |
| junk_stop | 6 | 89 | 36.0 | 29.5 | **49.4** | **38.2** | 29.5 / 0.0 / 1.1 / 69.2 |
| junk_stop | 7 | 87 | 75.9 | 69.5 | **85.1** | **32.2** | 69.5 / 0.0 / 1.0 / 29.5 |
| rem_junk · imp | 2 | 100 | 1.0 | 1.0 | **6.0** | **6.0** | 1.0 / 0.0 / 0.0 / 99.0 |
| rem_junk · imp | 3 | 92 | 7.6 | 5.7 | **13.0** | **10.9** | 5.7 / 0.0 / 0.3 / 94.0 |
| rem_junk · imp | 4 | 92 | 9.8 | 3.9 | **10.9** | **9.8** | 3.9 / 0.0 / 0.0 / 96.1 |
| rem_junk · imp | 5 | 92 | 12.0 | 7.9 | **23.9** | **21.7** | 7.9 / 0.0 / 0.1 / 92.0 |
| rem_junk · imp | 6 | 89 | 16.9 | 12.2 | **22.5** | **15.7** | 12.2 / 0.0 / 0.3 / 87.5 |
| rem_junk · imp | 7 | 87 | 10.3 | 9.5 | **20.7** | **17.2** | 9.5 / 0.0 / 0.0 / 90.4 |
| rem_junk · strag | 2 | 100 | 83.0 | 70.6 | **90.0** | **47.0** | 70.6 / 0.0 / 0.0 / 29.4 |
| rem_junk · strag | 3 | 100 | 84.0 | 79.4 | **92.0** | **34.0** | 79.4 / 0.0 / 1.1 / 19.5 |
| rem_junk · strag | 4 | 100 | 95.0 | 90.8 | **98.0** | **19.0** | 90.8 / 0.0 / 0.2 / 9.0 |
| rem_junk · strag | 5 | 100 | 99.0 | 93.6 | **99.0** | **18.0** | 93.6 / 0.0 / 0.1 / 6.2 |
| rem_junk · strag | 6 | 100 | 98.0 | 94.9 | **98.0** | **13.0** | 94.9 / 0.0 / 0.0 / 5.1 |
| rem_junk · strag | 7 | 100 | 98.0 | 95.5 | **99.0** | **14.0** | 95.5 / 0.0 / 0.0 / 4.5 |

