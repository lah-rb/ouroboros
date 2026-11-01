arm  config                          s/step tok/h e2e           peak GiB  status
a    as it runs                        5.08    13.39M {'cuda:0': 20.94, 'cuda:1': 20.94}  DONE
a2   as it runs, again                 5.11    13.30M {'cuda:0': 20.94, 'cuda:1': 20.94}  DONE
b    --liger                           4.81    14.74M {'cuda:0': 18.44, 'cuda:1': 18.44}  DONE
c    --liger --no-grad-checkpoint         –         –               None  [rank0]: Traceback (most recent call last):
d    --liger --micro-batch 2           3.79    16.93M {'cuda:0': 18.53, 'cuda:1': 18.53}  DONE
d2   --liger --micro-batch 2, again       –         –               None  no log
e    --liger --micro-batch 4           3.31    18.19M {'cuda:0': 14.96, 'cuda:1': 14.96}  DONE
e2   --liger --micro-batch 4, again    3.31    18.21M {'cuda:0': 14.96, 'cuda:1': 14.96}  DONE

eval losses (step 0 | step 100):
set                            a                a2                 b                 c                 d                d2                 e                e2
fim              2.2990 | 2.3170   2.2990 | 2.3170   2.2990 | 2.3230      2.2990 | nan   2.2990 | 2.3260         nan | nan   2.2990 | 2.3250   2.2990 | 2.3250
paper_markdown   1.2890 | 1.3140   1.2890 | 1.3150   1.2890 | 1.3130      1.2890 | nan   1.2890 | 1.3150         nan | nan   1.2890 | 1.3150   1.2890 | 1.3150
reference        0.4702 | 0.5518   0.4702 | 0.5512   0.4701 | 0.5503      0.4701 | nan   0.4701 | 0.5537         nan | nan   0.4701 | 0.5576   0.4701 | 0.5514
replay           2.1920 | 2.2100   2.1920 | 2.2100   2.1920 | 2.2100      2.1920 | nan   2.1920 | 2.2130         nan | nan   2.1920 | 2.2120   2.1920 | 2.2120
xml_fim          1.0250 | 0.7536   1.0250 | 0.7596   1.0260 | 0.7574      1.0260 | nan   1.0260 | 0.7557         nan | nan   1.0260 | 0.7656   1.0260 | 0.7597
xml_plain        0.4910 | 0.2639   0.4910 | 0.2641   0.4911 | 0.2640      0.4911 | nan   0.4911 | 0.2642         nan | nan   0.4911 | 0.2647   0.4911 | 0.2639

training loss rows (every 10 steps):
 step        a       a2        b        c        d       d2        e       e2
   10   1.1870   1.1870   1.1860      nan   1.1870      nan   1.1870   1.1870
   20   1.2380   1.2380   1.2370      nan   1.2380      nan   1.2380   1.2380
   30   1.2250   1.2260   1.2240      nan   1.2260      nan   1.2250   1.2250
   40   1.1720   1.1730   1.1710      nan   1.1730      nan   1.1720   1.1720
   50   1.3470   1.3480   1.3460      nan   1.3480      nan   1.3480   1.3480
   60   1.1240   1.1240   1.1230      nan   1.1240      nan   1.1240   1.1240
   70   1.1340   1.1340   1.1330      nan   1.1340      nan   1.1340   1.1340
   80   1.2910   1.2910   1.2890      nan   1.2910      nan   1.2900   1.2910
   90   1.2270   1.2270   1.2250      nan   1.2280      nan   1.2280   1.2270
  100   1.1600   1.1600   1.1580      nan   1.1600      nan   1.1600   1.1600

against arm a: the step-100 eval differences per set, and the loss rows (mean, max |Δ|):
  a2  as it runs, again                fim +0.0000 paper_markdown +0.0010 reference -0.0006 replay +0.0000 xml_fim +0.0060 xml_plain +0.0002  | rows mean +0.0003 max 0.0010
  b   --liger                          fim +0.0060 paper_markdown -0.0010 reference -0.0015 replay +0.0000 xml_fim +0.0038 xml_plain +0.0001  | rows mean -0.0013 max 0.0020
  d   --liger --micro-batch 2          fim +0.0090 paper_markdown +0.0010 reference +0.0019 replay +0.0030 xml_fim +0.0021 xml_plain +0.0003  | rows mean +0.0004 max 0.0010
  e   --liger --micro-batch 4          fim +0.0080 paper_markdown +0.0010 reference +0.0058 replay +0.0020 xml_fim +0.0120 xml_plain +0.0008  | rows mean +0.0001 max 0.0010
  e2  --liger --micro-batch 4, again   fim +0.0080 paper_markdown +0.0010 reference -0.0004 replay +0.0020 xml_fim +0.0061 xml_plain +0.0000  | rows mean +0.0001 max 0.0010
