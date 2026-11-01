### the attention-spectral diagnostic: spectral clustering of the band-level attention, k = 2, per-band accuracy after matching

#### p28b-s2a-heads · the fill prompt (n = 1451 two-phase samples; 4 + 4 of the demo's floor: 158)

**all** (n 1451): majority share 0.761, random labels 0.665, band-position adjacency 0.694

| affinity | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | L13 | L14 | L15 | best layer | per-sample oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| icc | 0.67 | 0.68 | 0.67 | 0.67 | 0.67 | 0.67 | 0.68 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | L1 0.680 | 0.751 |
| plain | 0.67 | 0.68 | 0.69 | 0.69 | 0.69 | 0.69 | 0.68 | 0.68 | 0.68 | 0.68 | 0.67 | 0.68 | 0.68 | 0.67 | 0.68 | 0.67 | L2 0.689 | 0.757 |

Every head on its own (mean over the set per layer and head; the best single head is one of 256, so a near-chance field puts its maximum a few points above the mean):

| affinity | mean over heads | worst head | best head | top five (layer.head: acc) |
|---|---|---|---|---|
| icc | 0.676 | 0.661 | 0.730 | L5.h0: 0.730, L4.h12: 0.720, L3.h5: 0.716, L2.h15: 0.716, L8.h9: 0.711 |
| plain | 0.681 | 0.665 | 0.718 | L6.h3: 0.718, L2.h9: 0.708, L2.h15: 0.708, L5.h2: 0.703, L4.h12: 0.702 |

**4 + 4 (the demo's floor)** (n 158): majority share 0.537, random labels 0.660, band-position adjacency 0.727

| affinity | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | L13 | L14 | L15 | best layer | per-sample oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| icc | 0.72 | 0.73 | 0.71 | 0.72 | 0.72 | 0.72 | 0.72 | 0.73 | 0.73 | 0.72 | 0.73 | 0.72 | 0.72 | 0.71 | 0.72 | 0.72 | L10 0.730 | 0.824 |
| plain | 0.72 | 0.73 | 0.73 | 0.74 | 0.74 | 0.74 | 0.73 | 0.74 | 0.74 | 0.74 | 0.74 | 0.74 | 0.73 | 0.73 | 0.73 | 0.73 | L8 0.742 | 0.812 |

Every head on its own (mean over the set per layer and head; the best single head is one of 256, so a near-chance field puts its maximum a few points above the mean):

| affinity | mean over heads | worst head | best head | top five (layer.head: acc) |
|---|---|---|---|---|
| icc | 0.709 | 0.628 | 0.743 | L9.h15: 0.743, L6.h0: 0.741, L5.h4: 0.741, L2.h11: 0.739, L11.h7: 0.737 |
| plain | 0.726 | 0.642 | 0.747 | L15.h9: 0.747, L11.h13: 0.747, L1.h5: 0.747, L12.h0: 0.744, L9.h0: 0.744 |

**a phase below the floor** (n 1293): majority share 0.789, random labels 0.666, band-position adjacency 0.690

| affinity | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | L13 | L14 | L15 | best layer | per-sample oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| icc | 0.67 | 0.67 | 0.67 | 0.67 | 0.66 | 0.66 | 0.67 | 0.66 | 0.66 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | L1 0.674 | 0.742 |
| plain | 0.67 | 0.67 | 0.68 | 0.68 | 0.68 | 0.68 | 0.67 | 0.68 | 0.67 | 0.68 | 0.67 | 0.67 | 0.67 | 0.66 | 0.67 | 0.67 | L2 0.683 | 0.751 |

Every head on its own (mean over the set per layer and head; the best single head is one of 256, so a near-chance field puts its maximum a few points above the mean):

| affinity | mean over heads | worst head | best head | top five (layer.head: acc) |
|---|---|---|---|---|
| icc | 0.672 | 0.654 | 0.741 | L5.h0: 0.741, L4.h12: 0.728, L3.h5: 0.726, L6.h3: 0.721, L2.h15: 0.721 |
| plain | 0.675 | 0.658 | 0.724 | L6.h3: 0.724, L2.h9: 0.709, L5.h2: 0.708, L2.h15: 0.706, L4.h12: 0.700 |

