### sort test: which bands does the group claim?

#### p26c

| condition | n | named the phase | claims every band | precision | recall | strongest-2 recall | other-band recall |
|---|---|---|---|---|---|---|---|
| single with impurities | 168 | 0.018 | 0.726 | 0.748 | 0.962 | 0.985 | 0.747 |
| mixture free · minor share 0.25 | 356 | 0.197 | 0.562 | 0.772 | 0.953 | 0.968 | 0.920 |
| mixture free · minor share 0.50 | 178 | 0.118 | 0.596 | 0.538 | 0.917 | 0.919 | 0.773 |
| mixture forced · minor share 0.25 | 356 | 0.062 | 0.000 | 0.842 | 0.746 | 0.712 | 0.375 |
| mixture forced · minor share 0.50 | 178 | 0.084 | 0.000 | 0.994 | 0.813 | 0.812 | 0.652 |
| mixture free · minor share 0.25 · one impurity | 356 | 0.171 | 0.199 | 0.718 | 0.938 | 0.959 | 0.900 |
| mixture free · minor share 0.50 · one impurity | 178 | 0.118 | 0.107 | 0.518 | 0.896 | 0.899 | 0.773 |
| mixture forced · minor share 0.25 · one impurity | 356 | 0.051 | 0.000 | 0.577 | 0.694 | 0.650 | 0.370 |
| mixture forced · minor share 0.50 · one impurity | 178 | 0.062 | 0.000 | 0.884 | 0.811 | 0.801 | 0.667 |

| second group, exact | n | forced (first phase given) | name given (select) | forced: the minor named |
|---|---|---|---|---|
| its own bands, >= 2 | 488 | 0.430 | 0.459 | 0.090 |
| a band shared with the first | 404 | 0.020 | 0.025 | 0.040 |
| one band | 176 | 0.545 | 0.562 | 0.034 |

first phase, its name given (select): exact 0.119, claims every band 0.366, precision 0.683, recall 0.953 (n=1068)

singles: impurities left out of the group 0.125 (impurity bands per sample 1.30; claimed 1.14)

preference at the first phase of a 50 / 50 mixture (178 pairs): prefers the major's group 0.124, the minor's 0.045, every band 0.831; median log-odds major vs all -4.2, major vs minor +2.7

