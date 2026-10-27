### sort test: which bands does the group claim?

#### p26b

| condition | n | named the phase | claims every band | precision | recall | strongest-2 recall | other-band recall |
|---|---|---|---|---|---|---|---|
| single with impurities | 168 | 0.095 | 0.911 | 0.742 | 0.999 | 0.997 | 0.810 |
| mixture free · minor share 0.25 | 356 | 0.598 | 0.857 | 0.755 | 0.990 | 0.994 | 0.960 |
| mixture free · minor share 0.50 | 178 | 0.421 | 0.882 | 0.590 | 0.982 | 0.989 | 0.869 |
| mixture forced · minor share 0.25 | 356 | 0.000 | 0.000 | 0.720 | 0.792 | 0.760 | 0.397 |
| mixture forced · minor share 0.50 | 178 | 0.000 | 0.006 | 0.927 | 0.878 | 0.837 | 0.735 |

singles: impurities left out of the group 0.065 (impurity bands per sample 1.30; claimed 1.22)

| naming the forced second phase | minor share 0.25 | minor share 0.50 | own groups at precision >= 0.9 / below |
|---|---|---|---|
| from the own group | 0.306 (n=356) | 0.590 (n=178) | 0.573 / 0.141 |
| from the gold group | 0.340 (n=356) | 0.674 (n=178) | — |
(the major named again: 0.010; rel in the group lines: True)

preference at the first phase of a 50 / 50 mixture (178 pairs): prefers the major's group 0.034, the minor's 0.067, every band 0.899; median log-odds major vs all -5.6, major vs minor +0.0

