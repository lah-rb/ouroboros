# The RL Base Demo

A page for the start of the RL stage (PROCEDURE §30, §30b): every activity the RL base (`p30b-c7-xml8-r51`, xml8) was trained on, beside the nearest trained form in each earlier lineage — p30 (xml8 at replay 12 %), p28e and p28d (xml7), p28b (xml5), p27b (xml4) — on the same samples, each model asked in its own format byte for byte. It sits beside `xml7_demo/` (p28d's chain), `xml6_demo/` and `steps_demo/`. Local only: open **`rl-base.html`** in a browser. One self-contained file with the fonts and data inside; it works offline.

## What it shows

- **Findings.** The RL base against the best earlier lineage on the two-phase activity (the second species with the first name given, the second from the remainder, the phase count, the chain alone), the lineage table activity by activity (best in a row marked, the base's column shaded), what counts as the same activity in each format, and the models.
- **One tab per activity:** the second phase (the first name given — xml7 / xml8 only — and from the remainder, which every lineage trained), the first species, the read, how many phases (the stop or the count, read as one decision), the facts (xml7 / xml8's one-field pairs beside xml5's triad; xml4 never trained one and is flagged), the chain alone. Each tab has the rates by set across the models and cards: the spectrum (the remainder outlined), the gold, and a model × ask grid with each model's answer and its prompt with the answer in the blank.
- **Sample by sample:** a rail of the cards by group; every ask × every model for one sample; a two-mineral card links to its LIBS twin.

The rates are on the mf2 seed-1 sets (`probe_steps.build` floored, minor floor 2, scale 2, every LIBS twin; 7,084 samples); the chain rows are the readouts on file (seeds 1–3 where they exist). The cards are a fixed draw from those sets (`cards.json`), their prompts and outputs kept by the matrix runs.

## Rebuild

```sh
cd dev/rock_olmo
./.venv/bin/python rl_base_demo/curate.py                                    # cards.json: the draw, before any run
./.venv/bin/python probe_lineage.py --model p30b-c7-xml8-r51-s2a --label p30b-s2a --format xml8 --device 0 \
    --seed 1 --scale 2 --floor --minor-floor 2 --libs-all --cards rl_base_demo/cards.json \
    --out bench/lineage/matrix_p30b-s2a_s1.jsonl                             # ~8 min a model on one card; one run a model
./.venv/bin/python rl_base_demo/precompute.py                                # joins the matrix files and the chains on file
python3 rl_base_demo/build_page.py
chromium --headless=new --disable-gpu --dump-dom "file://$PWD/rl_base_demo/rl-base.html#smoke" | grep -o "<title>[^<]*"   # every tab and sample rendered
```

`~/tmp/rl_base_matrix.sh` ran the seven matrices and the two chains not on file (p30b-s2 in xml8; p27b-s2a through xml5's shapes). The pattern functions are tested in `tests/test_rl_base_demo.py`.

- 2026-11-07: the `p30e-s3` column (r52, the RL endpoint; its chain files are the `.s1prose` rows, the model-alone reads are form-independent); `p30b-s2a` stays featured.
- 2026-11-07: the `p30f-s3` column (§30f: r52's adapter grafted onto p30-s2a, no training — read it against `p30-s2a` as `p30e-s3` reads against `p30b-s2a`).
- 2026-11-08: the `p30g-s3` column (§30g: r53, GRPO over the base's own pairs with corpus-pair stop twins; the twins' stop became two shortcuts — the elements line in the LIBS form, a blanket stop in the Raman form — so the Raman two-phase chain is near zero; read it against `p30b-s2a`).
- 2026-11-08: the `p30i-s3` column (§30i: r54, the third RL iteration — same-element LIBS twins only, no Raman twins, the Raman pair rows twice an epoch, unanimous groups out of the update, two epochs; the Raman + row 29.5 → 45.2 on its own pairs, the same-element LIBS pairs collapsed to the stop; read it against `p30b-s2a`).
- 2026-11-09: the `p30j-s3` column (§30j: r55, the p30 series' last RL iteration — no twins, the Raman pair rows twice an epoch, unanimous groups out of the update, two epochs; the + row on its own pairs Raman 30 → 47 and LIBS 58 → 69, the chain alone on LIBS pairs 27 → 35; read it against `p30b-s2a`).
