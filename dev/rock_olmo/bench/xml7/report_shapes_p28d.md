### The xml7 probe (`probe_xml7.py`)

#### p28d-s2a

**The trained shapes on gold inputs.**

| shape | set | right, % |
|---|---|---|
| lines -> elements | mixture · raman+libs · 0.10 | 98.0 (n=898) |
| lines -> elements | mixture · raman+libs · 0.25 | 97.4 (n=1743) |
| lines -> elements | mixture · raman+libs · 0.50 | 97.6 (n=972) |
| lines -> elements | modality · both | 100.0 (n=600) |
| lines -> elements | modality · libs | 100.0 (n=600) |
| bands -> elements | impsingle · varied, impurities | 6.2 (n=665) |
| bands -> elements | mixture · raman | 47.4 (n=1968) |
| bands -> elements | mixture · raman · 0.10 | 0.9 (n=898) |
| bands -> elements | mixture · raman · 0.25 | 0.9 (n=1743) |
| bands -> elements | mixture · raman · 0.50 | 2.6 (n=972) |
| bands -> elements | mixture · raman+libs · 0.10 | 0.9 (n=898) |
| bands -> elements | mixture · raman+libs · 0.25 | 0.9 (n=1743) |
| bands -> elements | mixture · raman+libs · 0.50 | 2.5 (n=972) |
| bands -> elements | modality · both | 20.3 (n=600) |
| bands -> elements | modality · raman | 20.7 (n=600) |
| bands -> elements | real · k4·rel | 12.8 (n=600) |
| bands -> elements | real · k6·rel | 18.3 (n=600) |
| bands -> elements | real · k8·norel | 16.8 (n=600) |
| bands -> elements | real · k8·rel | 20.5 (n=600) |
| bands -> elements | single · exact·k6·norel | 16.7 (n=360) |
| bands -> elements | single · exact·k6·rel | 17.8 (n=360) |
| bands -> elements | single · varied·rel | 11.1 (n=1197) |
| bands -> elements | sortmix · one impurity · 0.25 | 0.7 (n=1743) |
| bands -> elements | sortmix · one impurity · 0.50 | 1.4 (n=972) |
| slot 1 (bands -> species) | impsingle · varied, impurities | 20.2 (n=665) |
| slot 1 (bands -> species) | mixture · raman | 99.9 (n=1968) |
| slot 1 (bands -> species) | mixture · raman · 0.10 | 81.4 (n=898) |
| slot 1 (bands -> species) | mixture · raman · 0.25 | 60.0 (n=1743) |
| slot 1 (bands -> species) | mixture · raman · 0.50 | 56.3 (n=972) |
| slot 1 (bands -> species) | mixture · raman+libs · 0.10 | 81.8 (n=898) |
| slot 1 (bands -> species) | mixture · raman+libs · 0.25 | 60.1 (n=1743) |
| slot 1 (bands -> species) | mixture · raman+libs · 0.50 | 57.2 (n=972) |
| slot 1 (bands -> species) | modality · both | 38.7 (n=600) |
| slot 1 (bands -> species) | modality · raman | 38.5 (n=600) |
| slot 1 (bands -> species) | real · k4·rel | 20.0 (n=600) |
| slot 1 (bands -> species) | real · k6·rel | 33.0 (n=600) |
| slot 1 (bands -> species) | real · k8·norel | 37.2 (n=600) |
| slot 1 (bands -> species) | real · k8·rel | 38.5 (n=600) |
| slot 1 (bands -> species) | realmix · pack | 48.7 (n=462) |
| slot 1 (bands -> species) | single · exact·k6·norel | 60.8 (n=360) |
| slot 1 (bands -> species) | single · exact·k6·rel | 66.9 (n=360) |
| slot 1 (bands -> species) | single · varied·rel | 43.8 (n=1197) |
| slot 1 (bands -> species) | sortmix · one impurity · 0.25 | 54.2 (n=1743) |
| slot 1 (bands -> species) | sortmix · one impurity · 0.50 | 51.2 (n=972) |
| slot 2 given the gold first | mixture · raman · 0.10 | 0.3 (n=898) |
| slot 2 given the gold first | mixture · raman · 0.25 | 3.6 (n=1743) |
| slot 2 given the gold first | mixture · raman · 0.50 | 2.5 (n=972) |
| slot 2 given the gold first | mixture · raman+libs · 0.10 | 0.3 (n=898) |
| slot 2 given the gold first | mixture · raman+libs · 0.25 | 3.4 (n=1743) |
| slot 2 given the gold first | mixture · raman+libs · 0.50 | 2.4 (n=972) |
| slot 2 given the gold first | realmix · pack | 3.6 (n=84) |
| slot 2 given the gold first | sortmix · one impurity · 0.25 | 3.6 (n=1743) |
| slot 2 given the gold first | sortmix · one impurity · 0.50 | 3.1 (n=972) |
| slot 3 given two | realmix · pack | 0.0 (n=12) |
| the stop after the gold names | impsingle · varied, impurities | 100.0 (n=665) |
| the stop after the gold names | mixture · raman | 98.1 (n=1968) |
| the stop after the gold names | mixture · raman · 0.10 | 100.0 (n=898) |
| the stop after the gold names | mixture · raman · 0.25 | 100.0 (n=1743) |
| the stop after the gold names | mixture · raman · 0.50 | 100.0 (n=972) |
| the stop after the gold names | mixture · raman+libs · 0.10 | 100.0 (n=898) |
| the stop after the gold names | mixture · raman+libs · 0.25 | 100.0 (n=1743) |
| the stop after the gold names | mixture · raman+libs · 0.50 | 100.0 (n=972) |
| the stop after the gold names | modality · both | 100.0 (n=600) |
| the stop after the gold names | modality · raman | 100.0 (n=600) |
| the stop after the gold names | real · k4·rel | 100.0 (n=600) |
| the stop after the gold names | real · k6·rel | 100.0 (n=600) |
| the stop after the gold names | real · k8·norel | 100.0 (n=600) |
| the stop after the gold names | real · k8·rel | 100.0 (n=600) |
| the stop after the gold names | realmix · pack | 98.3 (n=462) |
| the stop after the gold names | single · exact·k6·norel | 100.0 (n=360) |
| the stop after the gold names | single · exact·k6·rel | 100.0 (n=360) |
| the stop after the gold names | single · varied·rel | 100.0 (n=1197) |
| the stop after the gold names | sortmix · one impurity · 0.25 | 100.0 (n=1743) |
| the stop after the gold names | sortmix · one impurity · 0.50 | 100.0 (n=972) |
| a later slot answered with the stop (early stop) | every set | 61.4 (n=10043) |
| a later slot repeating an earlier name | every set | 22.4 (n=10043) |
| the clean key (T group, k6) | lookup | 66.7 (n=360) |
| species -> bands (T group) | lookup | 99.2 (n=360) |
| elements -> bands, any species with the set | T group | 96.1 (n=360) |
| elements -> bands, the species itself | T group | 66.4 (n=360) |
| elements -> bands, a set of one species | T group | 97.3 (n=182) |
| species -> formula | trained | 98.9 (n=4995) |
| species -> formula | val | 78.9 (n=57) |
| species -> formula | untouched | 71.7 (n=300) |
| species -> elements | trained | 98.4 (n=4995) |
| species -> elements | val | 24.6 (n=57) |
| species -> elements | untouched | 13.0 (n=300) |
| formula -> elements | trained | 99.9 (n=4995) |
| formula -> elements | val | 94.7 (n=57) |
| formula -> elements | untouched | 91.3 (n=300) |
| formula -> elements | substituted | 21.8 (n=5352) |
| element -> lines, the block exact | 67 elements x 9 temperatures | 50.0 (n=1809) |
| element -> lines, the four positions exact | | 97.8 (n=1809) |
| element -> lines, a reference line within 0.05 nm | | 99.6 (n=1809) |

**The "+" asks (no xml7 row trains them).**

| ask | set | right, % | the trained shape without the +, % |
|---|---|---|---|
| slot 1 with the element line | mixture · raman+libs · 0.10 | 83.1 (n=307) | 83.4 (n=307) |
| slot 1 with the element line | mixture · raman+libs · 0.25 | 59.2 (n=586) | 61.1 (n=586) |
| slot 1 with the element line | mixture · raman+libs · 0.50 | 54.5 (n=325) | 56.6 (n=325) |
| slot 1 with the element line | modality · both | 37.5 (n=200) | 38.5 (n=200) |
| slot 2 with the element line | mixture · raman+libs · 0.10 | 0.0 (n=307) | 0.0 (n=307) |
| slot 2 with the element line | mixture · raman+libs · 0.25 | 2.4 (n=586) | 3.2 (n=586) |
| slot 2 with the element line | mixture · raman+libs · 0.50 | 2.2 (n=325) | 3.4 (n=325) |
| slot 2 with the element line | modality · both | 100.0 (n=200) | 100.0 (n=200) |
| lines -> species (LIBS alone) | | 0.5 (n=200) | |
| elements -> species (the species itself) | | 0.0 (n=400) | |
| triad: species + formula -> elements | | 99.2 (n=400) | |
| triad: species + elements -> formula | | 7.8 (n=400) | |
| triad: formula + elements -> species | | 0.0 (n=400) | |
| xml5's count, two-phase mixtures | | 0.0 (n=2129) | |
| xml5's first fill, two-phase mixtures | | 0.0 (n=2129) | |
| elements -> species (a species with that set) | | 0.0 (n=400) | |

