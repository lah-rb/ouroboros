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

**p30g-s3: pass@8 of the slot-2 decision at temperature 1.0 (n = 5468 prompts)**

| pool / set | n | greedy right | mean sample right | pass@k | samples: stop | repeat | other | nothing |
|---|---|---|---|---|---|---|---|---|
| plus · libs pairs | 1516 | 37.7 | 29.3 | 50.3 | 16.3 | 0.5 | 54.0 | 0.0 |
| plus · raman pairs | 1516 | 0.9 | 1.1 | 3.2 | 95.6 | 0.1 | 3.2 | 0.0 |
| twins · pair | 1218 | 37.9 | 29.6 | 52.4 | 14.7 | 0.4 | 55.3 | 0.0 |
| twins · twin | 1218 | 100.0 | 97.9 | 100.0 | 0.0 | 0.1 | 2.0 | 0.0 |
|   plus · mixture · raman · 0.10 | 538 | 0.6 | 0.7 | 2.6 | 95.8 | 0.1 | 3.4 | 0.0 |
|   plus · mixture · raman · 0.25 | 650 | 1.5 | 1.8 | 4.2 | 95.0 | 0.1 | 3.2 | 0.0 |
|   plus · mixture · raman · 0.50 | 328 | 0.3 | 0.6 | 2.1 | 96.5 | 0.0 | 2.9 | 0.0 |
|   plus · mixture · raman+libs · 0.10 | 538 | 34.0 | 24.2 | 44.4 | 16.2 | 0.4 | 59.2 | 0.0 |
|   plus · mixture · raman+libs · 0.25 | 650 | 40.8 | 32.8 | 55.4 | 15.0 | 0.5 | 51.7 | 0.0 |
|   plus · mixture · raman+libs · 0.50 | 328 | 37.5 | 30.6 | 49.7 | 18.9 | 0.6 | 49.9 | 0.0 |
|   twins · pair · raman+line · 0.10 | 307 | 35.2 | 24.4 | 49.2 | 13.7 | 0.4 | 61.6 | 0.0 |
|   twins · pair · raman+line · 0.25 | 586 | 39.6 | 32.3 | 54.4 | 13.5 | 0.3 | 53.9 | 0.0 |
|   twins · pair · raman+line · 0.50 | 325 | 37.5 | 29.9 | 51.7 | 17.7 | 0.5 | 51.9 | 0.0 |
|   twins · twin · raman+line · 0.10 | 307 | 100.0 | 98.5 | 100.0 | 0.0 | 0.0 | 1.5 | 0.0 |
|   twins · twin · raman+line · 0.25 | 586 | 100.0 | 97.5 | 100.0 | 0.0 | 0.0 | 2.4 | 0.0 |
|   twins · twin · raman+line · 0.50 | 325 | 100.0 | 98.0 | 100.0 | 0.0 | 0.2 | 1.8 | 0.0 |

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

