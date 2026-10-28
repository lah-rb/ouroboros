### sort test: which bands does the group claim?

#### p26c

| condition | n | named the phase | claims every band | precision | recall | strongest-2 recall | other-band recall |
|---|---|---|---|---|---|---|---|
| single with impurities | 168 | 0.018 | 0.726 | 0.748 | 0.962 | 0.985 | 0.747 |
| mixture free · minor share 0.25 | 356 | 0.194 | 0.565 | 0.774 | 0.956 | 0.971 | 0.921 |
| mixture free · minor share 0.50 | 178 | 0.118 | 0.584 | 0.543 | 0.918 | 0.921 | 0.771 |
| mixture forced · minor share 0.25 | 356 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mixture forced · minor share 0.50 | 178 | 0.000 | 0.000 | 0.006 | 0.004 | 0.003 | 0.006 |
| mixture free · minor share 0.25 · one impurity | 356 | 0.171 | 0.199 | 0.715 | 0.936 | 0.958 | 0.896 |
| mixture free · minor share 0.50 · one impurity | 178 | 0.112 | 0.124 | 0.516 | 0.904 | 0.902 | 0.770 |
| mixture forced · minor share 0.25 · one impurity | 356 | 0.000 | 0.000 | 0.005 | 0.007 | 0.007 | 0.003 |
| mixture forced · minor share 0.50 · one impurity | 178 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

| second group, exact | n | forced (first phase given) | name given (select) | forced: the minor named |
|---|---|---|---|---|
| its own bands, >= 2 | 488 | 0.072 | 0.141 | 0.000 |
| a band shared with the first | 404 | 0.000 | 0.007 | 0.000 |
| one band | 176 | 0.000 | 0.085 | 0.000 |

first phase, its name given (select): exact 0.008, claims every band 0.016, precision 0.035, recall 0.041 (n=1068)

singles: impurities left out of the group 0.125 (impurity bands per sample 1.30; claimed 1.14)

preference at the first phase of a 50 / 50 mixture (178 pairs): prefers the major's group 0.124, the minor's 0.045, every band 0.831; median log-odds major vs all -4.2, major vs minor +2.7

