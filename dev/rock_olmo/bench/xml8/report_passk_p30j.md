**p30b-s2a: pass@8 of the slot-2 decision at temperature 1.0 (n = 5468 prompts)**

| pool / set | n | greedy right | mean sample right | pass@k | samples: stop | repeat | other | nothing |
|---|---|---|---|---|---|---|---|---|
| plus · libs pairs | 1516 | 36.9 | 24.9 | 50.9 | 3.3 | 1.1 | 70.7 | 0.0 |
| plus · raman pairs | 1516 | 11.3 | 6.0 | 16.8 | 1.7 | 3.4 | 88.9 | 0.0 |
| twins · pair | 1218 | 37.9 | 25.6 | 51.9 | 1.0 | 1.1 | 72.4 | 0.0 |
| twins · twin | 1218 | 16.4 | 13.5 | 34.7 | 0.0 | 8.8 | 77.7 | 0.0 |
|   plus · mixture · raman · 0.10 | 538 | 5.2 | 2.3 | 8.6 | 3.9 | 3.2 | 90.6 | 0.0 |
|   plus · mixture · raman · 0.25 | 650 | 15.5 | 8.9 | 22.3 | 0.6 | 3.5 | 87.1 | 0.0 |
|   plus · mixture · raman · 0.50 | 328 | 13.1 | 6.4 | 19.5 | 0.2 | 3.5 | 89.8 | 0.0 |
|   plus · mixture · raman+libs · 0.10 | 538 | 30.9 | 20.6 | 45.9 | 6.1 | 1.1 | 72.3 | 0.0 |
|   plus · mixture · raman+libs · 0.25 | 650 | 40.8 | 27.0 | 53.8 | 2.1 | 0.9 | 70.0 | 0.0 |
|   plus · mixture · raman+libs · 0.50 | 328 | 39.3 | 27.8 | 53.4 | 1.0 | 1.5 | 69.7 | 0.0 |
|   twins · pair · raman+line · 0.10 | 307 | 33.6 | 20.7 | 47.6 | 1.5 | 1.1 | 76.6 | 0.0 |
|   twins · pair · raman+line · 0.25 | 586 | 39.4 | 26.9 | 54.8 | 0.8 | 0.9 | 71.4 | 0.0 |
|   twins · pair · raman+line · 0.50 | 325 | 39.4 | 27.6 | 50.8 | 0.8 | 1.4 | 70.1 | 0.0 |
|   twins · twin · raman+line · 0.10 | 307 | 23.1 | 20.4 | 42.7 | 0.0 | 8.3 | 71.2 | 0.1 |
|   twins · twin · raman+line · 0.25 | 586 | 14.0 | 11.2 | 32.1 | 0.0 | 8.2 | 80.5 | 0.0 |
|   twins · twin · raman+line · 0.50 | 325 | 14.5 | 11.1 | 32.0 | 0.0 | 10.2 | 78.7 | 0.0 |

**p30i-s3: pass@8 of the slot-2 decision at temperature 1.0 (n = 5468 prompts)**

| pool / set | n | greedy right | mean sample right | pass@k | samples: stop | repeat | other | nothing |
|---|---|---|---|---|---|---|---|---|
| plus · libs pairs | 1516 | 37.5 | 30.5 | 49.3 | 12.2 | 0.6 | 56.7 | 0.0 |
| plus · raman pairs | 1516 | 14.1 | 10.8 | 18.7 | 6.4 | 8.2 | 74.5 | 0.0 |
| twins · pair | 1218 | 38.4 | 31.1 | 51.1 | 10.5 | 0.5 | 57.8 | 0.0 |
| twins · twin | 1218 | 99.8 | 98.5 | 99.8 | 0.0 | 0.1 | 1.4 | 0.0 |
|   plus · mixture · raman · 0.10 | 538 | 6.1 | 4.5 | 9.3 | 15.2 | 9.3 | 70.9 | 0.0 |
|   plus · mixture · raman · 0.25 | 650 | 19.4 | 15.9 | 26.2 | 1.9 | 7.2 | 75.0 | 0.0 |
|   plus · mixture · raman · 0.50 | 328 | 16.5 | 10.8 | 19.2 | 1.2 | 8.5 | 79.5 | 0.0 |
|   plus · mixture · raman+libs · 0.10 | 538 | 32.3 | 25.6 | 44.2 | 12.6 | 0.7 | 61.1 | 0.0 |
|   plus · mixture · raman+libs · 0.25 | 650 | 41.5 | 33.5 | 52.5 | 11.2 | 0.6 | 54.7 | 0.0 |
|   plus · mixture · raman+libs · 0.50 | 328 | 37.8 | 32.6 | 51.2 | 13.5 | 0.6 | 53.2 | 0.0 |
|   twins · pair · raman+line · 0.10 | 307 | 33.6 | 24.5 | 44.6 | 9.7 | 0.3 | 65.4 | 0.0 |
|   twins · pair · raman+line · 0.25 | 586 | 41.1 | 33.2 | 53.2 | 9.2 | 0.5 | 57.1 | 0.0 |
|   twins · pair · raman+line · 0.50 | 325 | 38.2 | 33.7 | 53.5 | 13.5 | 0.7 | 52.0 | 0.0 |
|   twins · twin · raman+line · 0.10 | 307 | 99.7 | 99.0 | 99.7 | 0.0 | 0.1 | 0.9 | 0.0 |
|   twins · twin · raman+line · 0.25 | 586 | 99.7 | 98.2 | 99.8 | 0.0 | 0.1 | 1.7 | 0.0 |
|   twins · twin · raman+line · 0.50 | 325 | 100.0 | 98.7 | 100.0 | 0.0 | 0.1 | 1.2 | 0.0 |

**p30j-s3: pass@8 of the slot-2 decision at temperature 1.0 (n = 5468 prompts)**

| pool / set | n | greedy right | mean sample right | pass@k | samples: stop | repeat | other | nothing |
|---|---|---|---|---|---|---|---|---|
| plus · libs pairs | 1516 | 42.9 | 34.5 | 54.9 | 1.9 | 1.7 | 61.9 | 0.0 |
| plus · raman pairs | 1516 | 14.9 | 11.8 | 21.4 | 2.6 | 9.6 | 75.9 | 0.0 |
| twins · pair | 1218 | 43.8 | 34.1 | 54.7 | 0.4 | 1.6 | 63.9 | 0.0 |
| twins · twin | 1218 | 8.3 | 6.8 | 14.9 | 0.0 | 15.8 | 77.4 | 0.0 |
|   plus · mixture · raman · 0.10 | 538 | 7.1 | 6.1 | 13.8 | 6.4 | 10.5 | 77.0 | 0.0 |
|   plus · mixture · raman · 0.25 | 650 | 20.8 | 16.5 | 26.8 | 0.6 | 8.6 | 74.3 | 0.0 |
|   plus · mixture · raman · 0.50 | 328 | 16.2 | 11.8 | 23.2 | 0.5 | 10.3 | 77.5 | 0.0 |
|   plus · mixture · raman+libs · 0.10 | 538 | 36.8 | 28.4 | 48.7 | 3.5 | 1.6 | 66.4 | 0.0 |
|   plus · mixture · raman+libs · 0.25 | 650 | 47.2 | 39.0 | 60.3 | 1.4 | 1.4 | 58.3 | 0.0 |
|   plus · mixture · raman+libs · 0.50 | 328 | 44.2 | 35.6 | 54.6 | 0.4 | 2.3 | 61.6 | 0.0 |
|   twins · pair · raman+line · 0.10 | 307 | 39.4 | 28.3 | 49.5 | 0.9 | 1.5 | 69.3 | 0.0 |
|   twins · pair · raman+line · 0.25 | 586 | 45.7 | 36.1 | 56.3 | 0.4 | 1.6 | 61.9 | 0.0 |
|   twins · pair · raman+line · 0.50 | 325 | 44.3 | 35.8 | 56.6 | 0.0 | 1.7 | 62.4 | 0.0 |
|   twins · twin · raman+line · 0.10 | 307 | 13.4 | 11.3 | 22.8 | 0.0 | 14.8 | 73.9 | 0.0 |
|   twins · twin · raman+line · 0.25 | 586 | 6.5 | 5.2 | 12.5 | 0.0 | 15.3 | 79.5 | 0.0 |
|   twins · twin · raman+line · 0.50 | 325 | 6.8 | 5.2 | 12.0 | 0.0 | 17.7 | 77.1 | 0.0 |

