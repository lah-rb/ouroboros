# Before the adaptor stage: what r61 samples on each row family (p31h-s3, §31g)

100 of the §31f probe tuples, samples of 2 – 7 minerals at 8 bands a mineral; bf16, the greedy answer and 8 samples at temperature 1.0. A group with mixed rewards is one GRPO can learn from. Rates in %.

## with LIBS: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 75.0 | 62.2 | **82.8** | **40.8** | 0.0 / 62.2 / 0.0 / 37.8 |
| declared: a mineral due | 2100 | 39.0 | 29.6 | **47.9** | **33.8** | 5.6 / 29.6 / 1.0 / 63.8 |
| stop: every mineral declared | 600 | 97.3 | 95.3 | **99.0** | **10.5** | 95.3 / 0.0 / 0.4 / 4.3 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 600 | 93.8 | 88.4 | **97.2** | **24.7** | 88.2 / 0.0 / 0.6 / 11.0 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 27.5 | 21.2 | **40.2** | **29.5** | 21.2 / 0.0 / 2.9 / 75.9 |
| remainder: a mineral due (fresh) | 2051 | 74.5 | 62.4 | **82.7** | **41.9** | 0.3 / 62.4 / 0.0 / 37.3 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 18.1 | 15.1 | **27.9** | **21.2** | 15.1 / 0.0 / 0.1 / 84.8 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 96.2 | 91.8 | **98.5** | **24.5** | 91.8 / 0.0 / 0.1 / 8.1 |

## with LIBS: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 1 | 100 | 99.0 | 98.4 | **100.0** | **7.0** | 97.8 / 0.6 / 0.0 / 1.6 |
| 2 | 100 | 97.0 | 94.9 | **99.0** | **14.0** | 94.9 / 0.0 / 0.0 / 5.1 |
| 3 | 100 | 92.0 | 81.2 | **95.0** | **44.0** | 80.9 / 0.4 / 0.5 / 18.1 |
| 4 | 100 | 85.0 | 74.2 | **95.0** | **43.0** | 74.1 / 0.1 / 1.6 / 24.1 |
| 5 | 100 | 90.0 | 83.0 | **94.0** | **31.0** | 83.0 / 0.0 / 1.4 / 15.6 |
| 6 | 100 | 100.0 | 98.8 | **100.0** | **9.0** | 98.5 / 0.2 / 0.0 / 1.2 |
| all | 600 | 93.8 | 88.4 | **97.2** | **24.7** | 88.2 / 0.2 / 0.6 / 11.0 |

## with LIBS: the impurity stop by whether the dilute mineral's elements show on the line

| declared | the dilute mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element (unexplained on the line) | 100 | 99.0 | 98.4 | **100.0** | **7.0** | 97.8 / 0.6 / 0.0 / 1.6 |
| 2 | adds an element (unexplained on the line) | 97 | 96.9 | 94.7 | **99.0** | **14.4** | 94.7 / 0.0 / 0.0 / 5.3 |
| 2 | adds none | 3 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 3+ | adds an element (unexplained on the line) | 347 | 91.6 | 83.7 | **95.4** | **31.1** | 83.5 / 0.2 / 0.9 / 15.4 |
| 3+ | adds none | 53 | 92.5 | 88.2 | **100.0** | **35.8** | 88.2 / 0.0 / 0.9 / 10.8 |

## with LIBS: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 10.0 | 8.1 | **25.0** | **24.0** | 8.1 / 0.0 / 3.8 / 88.1 |
| 1 | a real mineral (its name due) | 100 | 93.0 | 86.6 | **97.0** | **23.0** | 0.0 / 86.6 / 0.1 / 13.2 |
| 2 | junk (the stop due) | 92 | 7.6 | 4.6 | **18.5** | **18.5** | 4.6 / 0.0 / 5.8 / 89.5 |
| 2 | a real mineral (its name due) | 100 | 61.0 | 48.0 | **65.0** | **38.0** | 1.5 / 48.0 / 3.9 / 46.6 |
| 3 | junk (the stop due) | 92 | 12.0 | 5.4 | **22.8** | **21.7** | 5.4 / 0.0 / 2.0 / 92.4 |
| 3 | a real mineral (its name due) | 100 | 29.0 | 22.0 | **40.0** | **32.0** | 5.8 / 22.0 / 2.2 / 70.0 |
| 4 | junk (the stop due) | 92 | 21.7 | 10.3 | **31.5** | **29.3** | 10.3 / 0.0 / 2.0 / 87.6 |
| 4 | a real mineral (its name due) | 100 | 14.0 | 14.2 | **28.0** | **19.0** | 9.1 / 14.2 / 3.0 / 73.6 |
| 5 | junk (the stop due) | 89 | 29.2 | 18.8 | **50.6** | **47.2** | 18.8 / 0.0 / 2.1 / 79.1 |
| 5 | a real mineral (its name due) | 100 | 12.0 | 8.4 | **16.0** | **15.0** | 14.8 / 8.4 / 1.9 / 75.0 |
| 6 | junk (the stop due) | 87 | 89.7 | 84.1 | **97.7** | **37.9** | 84.1 / 0.0 / 1.4 / 14.5 |
| 6 | a real mineral (its name due) | 100 | 5.0 | 3.8 | **6.0** | **4.0** | 82.6 / 3.8 / 1.4 / 12.2 |

## with LIBS: the sibling (one mineral missing) by whether it adds an element to the line

| declared | the missing mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element | 100 | 93.0 | 86.6 | **97.0** | **23.0** | 0.0 / 86.6 / 0.1 / 13.2 |
| 2 | adds an element | 96 | 60.4 | 47.5 | **64.6** | **38.5** | 1.6 / 47.5 / 4.0 / 46.9 |
| 2 | adds none (the line cannot tell it from junk) | 4 | 75.0 | 59.4 | **75.0** | **25.0** | 0.0 / 59.4 / 0.0 / 40.6 |
| 3 | adds an element | 92 | 28.3 | 20.9 | **40.2** | **33.7** | 6.0 / 20.9 / 2.4 / 70.7 |
| 3 | adds none (the line cannot tell it from junk) | 8 | 37.5 | 34.4 | **37.5** | **12.5** | 3.1 / 34.4 / 0.0 / 62.5 |
| 4 | adds an element | 90 | 13.3 | 12.2 | **26.7** | **18.9** | 8.9 / 12.2 / 2.9 / 76.0 |
| 4 | adds none (the line cannot tell it from junk) | 10 | 20.0 | 32.5 | **40.0** | **20.0** | 11.2 / 32.5 / 3.8 / 52.5 |
| 5 | adds an element | 89 | 9.0 | 6.3 | **12.4** | **12.4** | 15.6 / 6.3 / 2.1 / 76.0 |
| 5 | adds none (the line cannot tell it from junk) | 11 | 36.4 | 25.0 | **45.5** | **36.4** | 8.0 / 25.0 / 0.0 / 67.0 |
| 6 | adds an element | 88 | 4.5 | 3.1 | **5.7** | **4.5** | 82.5 / 3.1 / 1.4 / 12.9 |
| 6 | adds none (the line cannot tell it from junk) | 12 | 8.3 | 8.3 | **8.3** | **0.0** | 83.3 / 8.3 / 1.0 / 7.3 |

## with LIBS: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 93.0 | 86.6 | **97.0** | **23.0** | 0.0 / 86.6 / 0.1 / 13.2 |
| 3 | 1 | 100 | 78.0 | 67.5 | **88.0** | **47.0** | 0.0 / 67.5 / 0.0 / 32.5 |
| 3 | 2 | 100 | 61.0 | 48.0 | **65.0** | **38.0** | 1.5 / 48.0 / 3.9 / 46.6 |
| 4 | 1 | 100 | 67.0 | 49.1 | **76.0** | **55.0** | 0.0 / 49.1 / 0.0 / 50.7 |
| 4 | 2 | 100 | 54.0 | 41.5 | **64.0** | **43.0** | 0.4 / 41.5 / 0.9 / 57.2 |
| 4 | 3+ | 100 | 29.0 | 22.0 | **40.0** | **32.0** | 5.8 / 22.0 / 2.2 / 70.0 |
| 5 | 1 | 100 | 51.0 | 36.1 | **66.0** | **56.0** | 0.0 / 36.1 / 0.1 / 63.7 |
| 5 | 2 | 100 | 46.0 | 32.9 | **61.0** | **50.0** | 0.0 / 32.9 / 0.5 / 66.6 |
| 5 | 3+ | 200 | 25.5 | 20.9 | **37.0** | **28.0** | 4.9 / 20.9 / 2.1 / 72.1 |
| 6 | 1 | 100 | 40.0 | 27.4 | **51.0** | **40.0** | 0.0 / 27.4 / 0.0 / 72.6 |
| 6 | 2 | 100 | 41.0 | 28.0 | **49.0** | **37.0** | 0.0 / 28.0 / 1.0 / 71.0 |
| 6 | 3+ | 300 | 23.7 | 15.5 | **30.3** | **26.3** | 5.1 / 15.5 / 1.0 / 78.4 |
| 7 | 1 | 100 | 30.0 | 23.4 | **44.0** | **32.0** | 0.0 / 23.4 / 0.0 / 76.6 |
| 7 | 2 | 100 | 30.0 | 20.2 | **39.0** | **34.0** | 0.0 / 20.2 / 0.6 / 79.1 |
| 7 | 3+ | 400 | 19.2 | 12.3 | **25.2** | **21.8** | 21.3 / 12.3 / 1.2 / 65.2 |

## with LIBS: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 100.0 | 98.5 | **100.0** | **7.0** | 0.0 / 98.5 / 0.0 / 1.5 |
| 3 | 1 | 100 | 88.0 | 79.6 | **94.0** | **39.0** | 0.0 / 79.6 / 0.0 / 20.4 |
| 3 | 2 | 92 | 94.6 | 92.5 | **96.7** | **14.1** | 0.0 / 92.5 / 0.0 / 7.5 |
| 4 | 1 | 100 | 77.0 | 63.1 | **86.0** | **52.0** | 0.0 / 63.1 / 0.0 / 36.9 |
| 4 | 2 | 100 | 86.0 | 72.4 | **91.0** | **44.0** | 0.0 / 72.4 / 0.0 / 27.6 |
| 4 | 3+ | 92 | 84.8 | 84.4 | **96.7** | **27.2** | 0.3 / 84.4 / 0.0 / 15.4 |
| 5 | 1 | 100 | 73.0 | 48.8 | **75.0** | **51.0** | 0.0 / 48.8 / 0.0 / 51.2 |
| 5 | 2 | 100 | 72.0 | 53.2 | **84.0** | **61.0** | 0.0 / 53.2 / 0.0 / 46.8 |
| 5 | 3+ | 192 | 83.9 | 76.6 | **90.1** | **32.8** | 0.4 / 76.6 / 0.0 / 23.0 |
| 6 | 1 | 100 | 50.0 | 39.9 | **64.0** | **49.0** | 0.0 / 39.9 / 0.0 / 60.1 |
| 6 | 2 | 100 | 59.0 | 40.8 | **77.0** | **61.0** | 0.0 / 40.8 / 0.1 / 59.1 |
| 6 | 3+ | 289 | 76.8 | 65.9 | **85.8** | **41.9** | 0.8 / 65.9 / 0.0 / 33.2 |
| 7 | 1 | 100 | 52.0 | 31.4 | **65.0** | **54.0** | 0.1 / 31.4 / 0.0 / 68.5 |
| 7 | 2 | 100 | 55.0 | 38.9 | **63.0** | **47.0** | 0.0 / 38.9 / 0.0 / 61.1 |
| 7 | 3+ | 386 | 69.4 | 55.1 | **77.2** | **44.8** | 0.5 / 55.1 / 0.0 / 44.3 |

## with LIBS: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 98.0 | 91.2 | **97.0** | **17.0** | 0.0 / 91.2 / 0.0 / 8.8 |
| first | 3 | 100 | 90.0 | 79.0 | **95.0** | **36.0** | 0.0 / 79.0 / 0.0 / 21.0 |
| first | 4 | 100 | 81.0 | 68.5 | **87.0** | **42.0** | 0.0 / 68.5 / 0.0 / 31.5 |
| first | 5 | 100 | 73.0 | 56.9 | **85.0** | **55.0** | 0.1 / 56.9 / 0.0 / 43.0 |
| first | 6 | 100 | 58.0 | 44.5 | **73.0** | **49.0** | 0.0 / 44.5 / 0.0 / 55.5 |
| first | 7 | 100 | 50.0 | 33.1 | **60.0** | **46.0** | 0.1 / 33.1 / 0.0 / 66.8 |
| junk_stop | 2 | 100 | 10.0 | 8.1 | **25.0** | **24.0** | 8.1 / 0.0 / 3.8 / 88.1 |
| junk_stop | 3 | 92 | 7.6 | 4.6 | **18.5** | **18.5** | 4.6 / 0.0 / 5.8 / 89.5 |
| junk_stop | 4 | 92 | 12.0 | 5.4 | **22.8** | **21.7** | 5.4 / 0.0 / 2.0 / 92.4 |
| junk_stop | 5 | 92 | 21.7 | 10.3 | **31.5** | **29.3** | 10.3 / 0.0 / 2.0 / 87.6 |
| junk_stop | 6 | 89 | 29.2 | 18.8 | **50.6** | **47.2** | 18.8 / 0.0 / 2.1 / 79.1 |
| junk_stop | 7 | 87 | 89.7 | 84.1 | **97.7** | **37.9** | 84.1 / 0.0 / 1.4 / 14.5 |
| rem_junk · imp | 2 | 100 | 3.0 | 3.4 | **11.0** | **11.0** | 3.4 / 0.0 / 0.1 / 96.4 |
| rem_junk · imp | 3 | 92 | 21.7 | 14.5 | **29.3** | **23.9** | 14.5 / 0.0 / 0.0 / 85.3 |
| rem_junk · imp | 4 | 92 | 22.8 | 17.7 | **29.3** | **22.8** | 17.7 / 0.0 / 0.0 / 82.3 |
| rem_junk · imp | 5 | 92 | 16.3 | 15.5 | **29.3** | **21.7** | 15.5 / 0.0 / 0.3 / 84.2 |
| rem_junk · imp | 6 | 89 | 23.6 | 21.9 | **37.1** | **25.8** | 21.9 / 0.0 / 0.1 / 77.9 |
| rem_junk · imp | 7 | 87 | 23.0 | 19.1 | **33.3** | **23.0** | 19.1 / 0.0 / 0.0 / 80.9 |
| rem_junk · strag | 2 | 100 | 89.0 | 82.1 | **93.0** | **32.0** | 82.1 / 0.0 / 0.0 / 17.9 |
| rem_junk · strag | 3 | 100 | 92.0 | 88.0 | **99.0** | **31.0** | 88.0 / 0.0 / 0.6 / 11.4 |
| rem_junk · strag | 4 | 100 | 99.0 | 93.9 | **99.0** | **21.0** | 93.9 / 0.0 / 0.2 / 5.9 |
| rem_junk · strag | 5 | 100 | 98.0 | 95.4 | **100.0** | **18.0** | 95.4 / 0.0 / 0.0 / 4.6 |
| rem_junk · strag | 6 | 100 | 100.0 | 95.5 | **100.0** | **24.0** | 95.5 / 0.0 / 0.0 / 4.5 |
| rem_junk · strag | 7 | 100 | 99.0 | 95.6 | **100.0** | **21.0** | 95.6 / 0.0 / 0.0 / 4.4 |

## Raman only: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 67.3 | 55.9 | **74.8** | **40.0** | 0.0 / 55.9 / 0.0 / 44.1 |
| declared: a mineral due | 2100 | 31.5 | 22.6 | **39.5** | **29.3** | 5.2 / 22.6 / 0.8 / 71.4 |
| stop: every mineral declared | 600 | 95.7 | 92.3 | **97.2** | **12.7** | 92.3 / 0.0 / 0.3 / 7.4 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 600 | 92.0 | 86.4 | **95.7** | **25.7** | 86.3 / 0.0 / 0.3 / 13.3 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 23.4 | 18.4 | **33.0** | **23.2** | 18.4 / 0.0 / 1.3 / 80.3 |
| remainder: a mineral due (fresh) | 2051 | 61.8 | 51.1 | **73.1** | **42.6** | 1.9 / 51.1 / 0.0 / 46.9 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 17.9 | 13.9 | **24.3** | **18.5** | 13.9 / 0.0 / 0.0 / 86.0 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 96.2 | 91.8 | **98.8** | **24.0** | 91.8 / 0.0 / 0.1 / 8.1 |

## Raman only: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 1 | 100 | 100.0 | 99.6 | **100.0** | **3.0** | 99.5 / 0.1 / 0.0 / 0.4 |
| 2 | 100 | 98.0 | 95.5 | **99.0** | **16.0** | 95.5 / 0.0 / 0.0 / 4.5 |
| 3 | 100 | 90.0 | 79.4 | **95.0** | **43.0** | 79.1 / 0.2 / 0.5 / 20.1 |
| 4 | 100 | 79.0 | 67.9 | **87.0** | **47.0** | 67.8 / 0.1 / 0.5 / 31.6 |
| 5 | 100 | 85.0 | 77.9 | **93.0** | **35.0** | 77.9 / 0.0 / 1.0 / 21.1 |
| 6 | 100 | 100.0 | 98.1 | **100.0** | **10.0** | 98.1 / 0.0 / 0.0 / 1.9 |
| all | 600 | 92.0 | 86.4 | **95.7** | **25.7** | 86.3 / 0.1 / 0.3 / 13.3 |

## Raman only: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 7.0 | 3.1 | **15.0** | **14.0** | 3.1 / 0.0 / 1.0 / 95.9 |
| 1 | a real mineral (its name due) | 100 | 73.0 | 62.3 | **83.0** | **40.0** | 0.4 / 62.3 / 0.2 / 37.1 |
| 2 | junk (the stop due) | 92 | 6.5 | 3.7 | **12.0** | **12.0** | 3.7 / 0.0 / 2.2 / 94.2 |
| 2 | a real mineral (its name due) | 100 | 40.0 | 30.9 | **49.0** | **35.0** | 2.6 / 30.9 / 3.2 / 63.2 |
| 3 | junk (the stop due) | 92 | 6.5 | 2.9 | **12.0** | **12.0** | 2.9 / 0.0 / 1.0 / 96.1 |
| 3 | a real mineral (its name due) | 100 | 19.0 | 12.9 | **27.0** | **23.0** | 4.0 / 12.9 / 1.0 / 82.1 |
| 4 | junk (the stop due) | 92 | 15.2 | 6.9 | **27.2** | **27.2** | 6.9 / 0.0 / 1.1 / 92.0 |
| 4 | a real mineral (its name due) | 100 | 13.0 | 10.1 | **15.0** | **11.0** | 7.9 / 10.1 / 2.0 / 80.0 |
| 5 | junk (the stop due) | 89 | 21.3 | 16.3 | **42.7** | **39.3** | 16.3 / 0.0 / 1.4 / 82.3 |
| 5 | a real mineral (its name due) | 100 | 10.0 | 6.9 | **17.0** | **16.0** | 13.6 / 6.9 / 1.6 / 77.9 |
| 6 | junk (the stop due) | 87 | 88.5 | 82.0 | **94.3** | **36.8** | 82.0 / 0.0 / 1.1 / 16.8 |
| 6 | a real mineral (its name due) | 100 | 6.0 | 4.4 | **7.0** | **5.0** | 77.9 / 4.4 / 0.9 / 16.9 |

## Raman only: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 73.0 | 62.3 | **83.0** | **40.0** | 0.4 / 62.3 / 0.2 / 37.1 |
| 3 | 1 | 100 | 72.0 | 59.8 | **77.0** | **40.0** | 0.1 / 59.8 / 0.0 / 40.1 |
| 3 | 2 | 100 | 40.0 | 30.9 | **49.0** | **35.0** | 2.6 / 30.9 / 3.2 / 63.2 |
| 4 | 1 | 100 | 52.0 | 39.4 | **63.0** | **43.0** | 0.0 / 39.4 / 0.4 / 60.2 |
| 4 | 2 | 100 | 44.0 | 31.6 | **55.0** | **39.0** | 0.0 / 31.6 / 0.9 / 67.5 |
| 4 | 3+ | 100 | 19.0 | 12.9 | **27.0** | **23.0** | 4.0 / 12.9 / 1.0 / 82.1 |
| 5 | 1 | 100 | 39.0 | 26.5 | **48.0** | **38.0** | 0.1 / 26.5 / 0.0 / 73.4 |
| 5 | 2 | 100 | 32.0 | 23.4 | **46.0** | **37.0** | 0.2 / 23.4 / 0.2 / 76.1 |
| 5 | 3+ | 200 | 21.0 | 15.1 | **26.0** | **21.5** | 4.2 / 15.1 / 1.7 / 79.0 |
| 6 | 1 | 100 | 34.0 | 22.5 | **41.0** | **34.0** | 0.0 / 22.5 / 0.0 / 77.5 |
| 6 | 2 | 100 | 34.0 | 20.6 | **43.0** | **33.0** | 0.0 / 20.6 / 0.8 / 78.6 |
| 6 | 3+ | 300 | 20.7 | 12.7 | **28.7** | **26.0** | 4.7 / 12.7 / 1.0 / 81.6 |
| 7 | 1 | 100 | 32.0 | 21.9 | **46.0** | **37.0** | 0.0 / 21.9 / 0.0 / 78.1 |
| 7 | 2 | 100 | 24.0 | 16.6 | **33.0** | **26.0** | 0.0 / 16.6 / 0.9 / 82.5 |
| 7 | 3+ | 400 | 15.5 | 9.6 | **20.2** | **17.5** | 19.9 / 9.6 / 0.8 / 69.8 |

## Raman only: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 94.0 | 90.0 | **99.0** | **24.0** | 0.1 / 90.0 / 0.0 / 9.9 |
| 3 | 1 | 100 | 73.0 | 65.8 | **86.0** | **45.0** | 0.1 / 65.8 / 0.0 / 34.1 |
| 3 | 2 | 92 | 82.6 | 78.8 | **89.1** | **23.9** | 3.3 / 78.8 / 0.0 / 17.9 |
| 4 | 1 | 100 | 69.0 | 48.8 | **76.0** | **51.0** | 0.0 / 48.8 / 0.0 / 51.2 |
| 4 | 2 | 100 | 62.0 | 56.6 | **84.0** | **48.0** | 0.0 / 56.6 / 0.0 / 43.4 |
| 4 | 3+ | 92 | 72.8 | 68.8 | **83.7** | **28.3** | 6.7 / 68.8 / 0.1 / 24.5 |
| 5 | 1 | 100 | 57.0 | 42.0 | **70.0** | **55.0** | 0.0 / 42.0 / 0.0 / 58.0 |
| 5 | 2 | 100 | 60.0 | 46.4 | **68.0** | **44.0** | 0.0 / 46.4 / 0.0 / 53.6 |
| 5 | 3+ | 192 | 70.3 | 60.7 | **80.7** | **41.1** | 3.5 / 60.7 / 0.1 / 35.7 |
| 6 | 1 | 100 | 44.0 | 33.4 | **61.0** | **51.0** | 0.1 / 33.4 / 0.0 / 66.5 |
| 6 | 2 | 100 | 56.0 | 37.5 | **62.0** | **47.0** | 0.1 / 37.5 / 0.0 / 62.4 |
| 6 | 3+ | 289 | 61.2 | 51.0 | **71.6** | **42.2** | 4.1 / 51.0 / 0.0 / 45.0 |
| 7 | 1 | 100 | 37.0 | 26.4 | **56.0** | **46.0** | 0.0 / 26.4 / 0.0 / 73.6 |
| 7 | 2 | 100 | 48.0 | 32.6 | **65.0** | **58.0** | 0.0 / 32.6 / 0.0 / 67.4 |
| 7 | 3+ | 386 | 54.9 | 44.0 | **65.0** | **40.2** | 2.9 / 44.0 / 0.1 / 53.0 |

## Raman only: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 90.0 | 83.9 | **91.0** | **24.0** | 0.0 / 83.9 / 0.0 / 16.1 |
| first | 3 | 100 | 86.0 | 72.5 | **89.0** | **41.0** | 0.0 / 72.5 / 0.0 / 27.5 |
| first | 4 | 100 | 76.0 | 60.6 | **83.0** | **47.0** | 0.0 / 60.6 / 0.0 / 39.4 |
| first | 5 | 100 | 65.0 | 50.9 | **72.0** | **44.0** | 0.0 / 50.9 / 0.0 / 49.1 |
| first | 6 | 100 | 48.0 | 37.4 | **62.0** | **44.0** | 0.0 / 37.4 / 0.0 / 62.6 |
| first | 7 | 100 | 39.0 | 30.0 | **52.0** | **40.0** | 0.0 / 30.0 / 0.0 / 70.0 |
| junk_stop | 2 | 100 | 7.0 | 3.1 | **15.0** | **14.0** | 3.1 / 0.0 / 1.0 / 95.9 |
| junk_stop | 3 | 92 | 6.5 | 3.7 | **12.0** | **12.0** | 3.7 / 0.0 / 2.2 / 94.2 |
| junk_stop | 4 | 92 | 6.5 | 2.9 | **12.0** | **12.0** | 2.9 / 0.0 / 1.0 / 96.1 |
| junk_stop | 5 | 92 | 15.2 | 6.9 | **27.2** | **27.2** | 6.9 / 0.0 / 1.1 / 92.0 |
| junk_stop | 6 | 89 | 21.3 | 16.3 | **42.7** | **39.3** | 16.3 / 0.0 / 1.4 / 82.3 |
| junk_stop | 7 | 87 | 88.5 | 82.0 | **94.3** | **36.8** | 82.0 / 0.0 / 1.1 / 16.8 |
| rem_junk · imp | 2 | 100 | 3.0 | 2.1 | **7.0** | **6.0** | 2.1 / 0.0 / 0.0 / 97.9 |
| rem_junk · imp | 3 | 92 | 21.7 | 15.4 | **28.3** | **22.8** | 15.4 / 0.0 / 0.1 / 84.4 |
| rem_junk · imp | 4 | 92 | 21.7 | 15.9 | **30.4** | **26.1** | 15.9 / 0.0 / 0.0 / 84.1 |
| rem_junk · imp | 5 | 92 | 16.3 | 13.9 | **22.8** | **16.3** | 13.9 / 0.0 / 0.0 / 86.1 |
| rem_junk · imp | 6 | 89 | 23.6 | 20.5 | **32.6** | **22.5** | 20.5 / 0.0 / 0.0 / 79.5 |
| rem_junk · imp | 7 | 87 | 23.0 | 17.2 | **26.4** | **18.4** | 17.2 / 0.0 / 0.1 / 82.6 |
| rem_junk · strag | 2 | 100 | 89.0 | 80.6 | **94.0** | **39.0** | 80.6 / 0.0 / 0.0 / 19.4 |
| rem_junk · strag | 3 | 100 | 92.0 | 88.4 | **99.0** | **28.0** | 88.4 / 0.0 / 0.8 / 10.9 |
| rem_junk · strag | 4 | 100 | 99.0 | 93.5 | **100.0** | **28.0** | 93.5 / 0.0 / 0.1 / 6.4 |
| rem_junk · strag | 5 | 100 | 98.0 | 95.2 | **100.0** | **18.0** | 95.2 / 0.0 / 0.0 / 4.8 |
| rem_junk · strag | 6 | 100 | 100.0 | 96.5 | **100.0** | **16.0** | 96.5 / 0.0 / 0.0 / 3.5 |
| rem_junk · strag | 7 | 100 | 99.0 | 96.4 | **100.0** | **15.0** | 96.4 / 0.0 / 0.0 / 3.6 |

