### sort test: which bands does the group claim?

#### p26d

| condition | n | named the phase | claims every band | precision | recall | strongest-2 recall | other-band recall |
|---|---|---|---|---|---|---|---|
| single with impurities | 168 | 0.089 | 0.720 | 0.751 | 0.970 | 0.991 | 0.756 |
| mixture free · minor share 0.25 | 356 | 0.500 | 0.514 | 0.786 | 0.960 | 0.976 | 0.931 |
| mixture free · minor share 0.50 | 178 | 0.298 | 0.624 | 0.577 | 0.937 | 0.955 | 0.803 |
| mixture forced · minor share 0.25 | 356 | 0.110 | 0.000 | 0.843 | 0.745 | 0.708 | 0.381 |
| mixture forced · minor share 0.50 | 178 | 0.264 | 0.000 | 0.960 | 0.811 | 0.792 | 0.657 |
| mixture free · minor share 0.25 · one impurity | 356 | 0.435 | 0.216 | 0.722 | 0.944 | 0.969 | 0.901 |
| mixture free · minor share 0.50 · one impurity | 178 | 0.253 | 0.135 | 0.536 | 0.909 | 0.913 | 0.789 |
| mixture forced · minor share 0.25 · one impurity | 356 | 0.079 | 0.000 | 0.599 | 0.702 | 0.669 | 0.369 |
| mixture forced · minor share 0.50 · one impurity | 178 | 0.225 | 0.000 | 0.872 | 0.827 | 0.803 | 0.689 |

| second group, exact | n | forced (first phase given) | name given (select) | forced: the minor named |
|---|---|---|---|---|
| its own bands, >= 2 | 488 | 0.436 | 0.471 | 0.162 |
| a band shared with the first | 404 | 0.020 | 0.015 | 0.176 |
| one band | 176 | 0.523 | 0.591 | 0.023 |

first phase, its name given (select): exact 0.126, claims every band 0.334, precision 0.691, recall 0.951 (n=1068)

singles: impurities left out of the group 0.119 (impurity bands per sample 1.30; claimed 1.12)

preference at the first phase of a 50 / 50 mixture (178 pairs): prefers the major's group 0.090, the minor's 0.034, every band 0.876; median log-odds major vs all -5.1, major vs minor +2.7

