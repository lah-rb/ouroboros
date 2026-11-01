### the whitespace A/B: the first fill on gold inputs, the prompt terse (as trained), one element a line, and nested

#### p28b-s2a

| set | arm | n | exact | precision | recall | claims every band | well-formed | out tokens | prompt tokens |
|---|---|---|---|---|---|---|---|---|---|
| singles (one phase) | terse | 360 | 0.761 | 0.954 | 0.983 | 0.889 | 1.000 | 76.5 | 105 |
| singles (one phase) | lines | 360 | 0.781 | 0.953 | 0.986 | 0.906 | 1.000 | 81.7 | 113 |
| singles (one phase) | nested | 360 | 0.806 | 0.952 | 0.993 | 0.950 | 0.994 | 82.8 | 122 |
| mixture one phase left | terse | 489 | 0.845 | 1.000 | 0.979 | 0.845 | 1.000 | 106.9 | 136 |
| mixture one phase left | lines | 489 | 0.943 | 1.000 | 0.992 | 0.943 | 1.000 | 115.2 | 146 |
| mixture one phase left | nested | 489 | 0.969 | 1.000 | 0.995 | 0.969 | 0.996 | 115.3 | 157 |
| mixture two-phase · minor 0.10 | terse | 241 | 0.071 | 0.916 | 0.730 | 0.058 | 1.000 | 78.5 | 140 |
| mixture two-phase · minor 0.10 | lines | 241 | 0.124 | 0.890 | 0.818 | 0.129 | 0.971 | 95.4 | 150 |
| mixture two-phase · minor 0.10 | nested | 241 | 0.286 | 0.866 | 0.963 | 0.697 | 0.324 | 132.3 | 162 |
| mixture two-phase · minor 0.25 | terse | 338 | 0.059 | 0.812 | 0.741 | 0.065 | 1.000 | 79.4 | 139 |
| mixture two-phase · minor 0.25 | lines | 338 | 0.107 | 0.797 | 0.836 | 0.092 | 0.997 | 96.5 | 149 |
| mixture two-phase · minor 0.25 | nested | 338 | 0.127 | 0.773 | 0.976 | 0.698 | 0.352 | 130.4 | 161 |
| mixture two-phase · minor 0.50 | terse | 356 | 0.045 | 0.703 | 0.747 | 0.067 | 1.000 | 83.6 | 139 |
| mixture two-phase · minor 0.50 | lines | 356 | 0.062 | 0.717 | 0.818 | 0.135 | 0.994 | 95.5 | 149 |
| mixture two-phase · minor 0.50 | nested | 356 | 0.039 | 0.703 | 0.952 | 0.669 | 0.416 | 127.3 | 161 |
| sortmix one phase left | terse | 18 | 0.278 | 0.920 | 1.000 | 0.722 | 1.000 | 121.2 | 152 |
| sortmix one phase left | lines | 18 | 0.167 | 0.908 | 1.000 | 0.833 | 1.000 | 130.4 | 163 |
| sortmix one phase left | nested | 18 | 0.167 | 0.908 | 1.000 | 0.833 | 1.000 | 130.4 | 176 |
| sortmix two-phase · minor 0.25 | terse | 338 | 0.053 | 0.746 | 0.782 | 0.033 | 1.000 | 90.8 | 153 |
| sortmix two-phase · minor 0.25 | lines | 338 | 0.065 | 0.722 | 0.871 | 0.112 | 0.994 | 109.8 | 164 |
| sortmix two-phase · minor 0.25 | nested | 338 | 0.047 | 0.693 | 0.982 | 0.654 | 0.370 | 144.2 | 177 |
| sortmix two-phase · minor 0.50 | terse | 178 | 0.028 | 0.685 | 0.808 | 0.017 | 1.000 | 92.8 | 152 |
| sortmix two-phase · minor 0.50 | lines | 178 | 0.051 | 0.659 | 0.853 | 0.112 | 0.989 | 107.9 | 163 |
| sortmix two-phase · minor 0.50 | nested | 178 | 0.028 | 0.635 | 0.969 | 0.635 | 0.404 | 141.7 | 176 |

| two-phase samples pooled | arm | n | exact | precision | recall | claims every band | well-formed | one raman / closed |
|---|---|---|---|---|---|---|---|---|
| pooled | terse | 1451 | 0.052 | 0.771 | 0.758 | 0.051 | 1.000 | 1.000 / 1.000 |
| pooled | lines | 1451 | 0.082 | 0.759 | 0.839 | 0.116 | 0.990 | 0.999 / 0.991 |
| pooled | nested | 1451 | 0.101 | 0.736 | 0.969 | 0.673 | 0.374 | 0.385 / 0.975 |

| two-phase, well-formed outputs only | arm | n | exact | precision | recall | claims every band |
|---|---|---|---|---|---|---|
| pooled | terse | 1451 | 0.052 | 0.771 | 0.758 | 0.051 |
| pooled | lines | 1437 | 0.082 | 0.759 | 0.841 | 0.116 |
| pooled | nested | 542 | 0.159 | 0.760 | 0.952 | 0.470 |

| paired against terse (the same item) | n | exact: both | terse only | arm only | neither | claimed set identical |
|---|---|---|---|---|---|---|
| lines | 2318 | 702 | 75 | 162 | 1379 | 0.475 |
| nested | 2318 | 690 | 87 | 224 | 1317 | 0.328 |

#### p27b

| set | arm | n | exact | precision | recall | claims every band | well-formed | out tokens | prompt tokens |
|---|---|---|---|---|---|---|---|---|---|
| singles (one phase) | terse | 360 | 0.772 | 0.952 | 0.984 | 0.900 | 1.000 | 76.8 | 105 |
| singles (one phase) | lines | 360 | 0.797 | 0.952 | 0.988 | 0.933 | 1.000 | 80.7 | 113 |
| singles (one phase) | nested | 360 | 0.800 | 0.952 | 0.989 | 0.944 | 1.000 | 77.5 | 122 |
| mixture one phase left | terse | 489 | 0.869 | 1.000 | 0.983 | 0.869 | 1.000 | 107.2 | 136 |
| mixture one phase left | lines | 489 | 0.914 | 1.000 | 0.988 | 0.914 | 1.000 | 112.5 | 146 |
| mixture one phase left | nested | 489 | 0.922 | 1.000 | 0.990 | 0.922 | 1.000 | 108.0 | 157 |
| mixture two-phase · minor 0.10 | terse | 241 | 0.187 | 0.894 | 0.904 | 0.212 | 1.000 | 97.9 | 140 |
| mixture two-phase · minor 0.10 | lines | 241 | 0.270 | 0.877 | 0.951 | 0.539 | 1.000 | 111.3 | 150 |
| mixture two-phase · minor 0.10 | nested | 241 | 0.282 | 0.877 | 0.955 | 0.581 | 0.635 | 116.8 | 162 |
| mixture two-phase · minor 0.25 | terse | 338 | 0.145 | 0.791 | 0.896 | 0.112 | 1.000 | 96.9 | 139 |
| mixture two-phase · minor 0.25 | lines | 338 | 0.175 | 0.784 | 0.958 | 0.488 | 1.000 | 110.6 | 149 |
| mixture two-phase · minor 0.25 | nested | 338 | 0.172 | 0.783 | 0.966 | 0.547 | 0.598 | 118.0 | 161 |
| mixture two-phase · minor 0.50 | terse | 356 | 0.051 | 0.712 | 0.909 | 0.242 | 1.000 | 100.1 | 139 |
| mixture two-phase · minor 0.50 | lines | 356 | 0.056 | 0.702 | 0.959 | 0.646 | 1.000 | 113.1 | 149 |
| mixture two-phase · minor 0.50 | nested | 356 | 0.034 | 0.699 | 0.950 | 0.607 | 0.730 | 114.3 | 161 |
| sortmix one phase left | terse | 18 | 0.444 | 0.938 | 1.000 | 0.556 | 1.000 | 119.0 | 152 |
| sortmix one phase left | lines | 18 | 0.500 | 0.945 | 1.000 | 0.500 | 1.000 | 120.9 | 163 |
| sortmix one phase left | nested | 18 | 0.500 | 0.945 | 1.000 | 0.500 | 1.000 | 118.3 | 176 |
| sortmix two-phase · minor 0.25 | terse | 338 | 0.059 | 0.708 | 0.904 | 0.044 | 1.000 | 108.6 | 153 |
| sortmix two-phase · minor 0.25 | lines | 338 | 0.047 | 0.701 | 0.964 | 0.462 | 1.000 | 124.0 | 164 |
| sortmix two-phase · minor 0.25 | nested | 338 | 0.036 | 0.697 | 0.969 | 0.512 | 0.533 | 133.4 | 177 |
| sortmix two-phase · minor 0.50 | terse | 178 | 0.034 | 0.650 | 0.911 | 0.028 | 1.000 | 109.4 | 152 |
| sortmix two-phase · minor 0.50 | lines | 178 | 0.017 | 0.643 | 0.964 | 0.449 | 1.000 | 123.5 | 163 |
| sortmix two-phase · minor 0.50 | nested | 178 | 0.022 | 0.645 | 0.963 | 0.421 | 0.646 | 128.0 | 176 |

| two-phase samples pooled | arm | n | exact | precision | recall | claims every band | well-formed | one raman / closed |
|---|---|---|---|---|---|---|---|---|
| pooled | terse | 1451 | 0.095 | 0.752 | 0.904 | 0.134 | 1.000 | 1.000 / 1.000 |
| pooled | lines | 1451 | 0.112 | 0.743 | 0.959 | 0.524 | 1.000 | 1.000 / 1.000 |
| pooled | nested | 1451 | 0.106 | 0.741 | 0.961 | 0.544 | 0.627 | 0.627 / 1.000 |

| two-phase, well-formed outputs only | arm | n | exact | precision | recall | claims every band |
|---|---|---|---|---|---|---|
| pooled | terse | 1451 | 0.095 | 0.752 | 0.904 | 0.134 |
| pooled | lines | 1451 | 0.112 | 0.743 | 0.959 | 0.524 |
| pooled | nested | 910 | 0.122 | 0.747 | 0.960 | 0.519 |

| paired against terse (the same item) | n | exact: both | terse only | arm only | neither | claimed set identical |
|---|---|---|---|---|---|---|
| lines | 2318 | 766 | 87 | 140 | 1325 | 0.565 |
| nested | 2318 | 759 | 94 | 143 | 1322 | 0.543 |

