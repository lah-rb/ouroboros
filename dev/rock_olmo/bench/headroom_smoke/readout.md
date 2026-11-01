arm  config                                    s/step tok/step eval round s tok/h e2e           peak GiB  status
e    --liger --micro-batch 4 (on file)           3.31    32768      98 / 98    18.19M {'cuda:0': 14.96, 'cuda:1': 14.96}  DONE
f2   + --eval-batch 2                            3.29    32768      89 / 89    18.97M {'cuda:0': 14.96, 'cuda:1': 14.96}  DONE
f4   + --eval-batch 4                            3.30    32768      86 / 87    19.25M {'cuda:0': 15.97, 'cuda:1': 15.97}  DONE
g    --micro-batch 8 --accum 16 (2x batch)       6.23    65536      98 / 98    18.79M {'cuda:0': 18.9, 'cuda:1': 18.9}  DONE

eval losses at the same tokens (step 0 | 100 x 32k tokens):
set                            e                f2                f4                 g
fim              2.2990 | 2.3250   2.2990 | 2.3250   2.2990 | 2.3180   2.2990 | 2.3120
paper_markdown   1.2890 | 1.3150   1.2900 | 1.3150   1.2890 | 1.3140   1.2890 | 1.3040
reference        0.4701 | 0.5576   0.4702 | 0.5527   0.4701 | 0.5501   0.4701 | 0.5720
replay           2.1920 | 2.2120   2.1920 | 2.2120   2.1920 | 2.2100   2.1920 | 2.2000
xml_fim          1.0260 | 0.7656   1.0260 | 0.7522   1.0260 | 0.7749   1.0260 | 0.7435
xml_plain        0.4911 | 0.2647   0.4912 | 0.2648   0.4911 | 0.2642   0.4911 | 0.2715

against arm e at 100 x 32k tokens: the eval differences per set (f arms must agree to the eval's own floor; g is a different batch):
  f2  + --eval-batch 2                         fim +0.0000 paper_markdown +0.0000 reference -0.0049 replay +0.0000 xml_fim -0.0134 xml_plain +0.0001
  f4  + --eval-batch 4                         fim -0.0070 paper_markdown -0.0010 reference -0.0075 replay -0.0020 xml_fim +0.0093 xml_plain -0.0005
  g   --micro-batch 8 --accum 16 (2x batch)    fim -0.0130 paper_markdown -0.0110 reference +0.0144 replay -0.0120 xml_fim -0.0221 xml_plain +0.0068
