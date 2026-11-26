# The training XML, as RELAX NG

Every stage-2 corpus since §22 is XML that the model fills one blank at a time. These grammars are the written contract for each format the model has been trained on, so a prompt, a probe, a demo or the next corpus can be checked against the format instead of against memory. They were started on 2026-10-30, after the demo set turned out to ask p27b in formats its stage 2 never trained (PROCEDURE §27b).

The `.rng` files are the single source of truth. They use RELAX NG's XML syntax, which lxml (in the rock venv) and `xmllint --relaxng` validate with no extra dependency. The compact syntax would need `trang` or `rnc2rng`.

| file | what it is |
|---|---|
| `common.rng` | the shared datatypes and blocks: digit-spaced numbers, `<band>`, `<peak>`, the observed and group Raman blocks, `<libs>`, `<elements>`, `<species>` |
| `xml1.rng` | the single-mineral record, `<mineral>` (§22–§23) |
| `xml2.rng` | the multi-phase sample, group then name (§26) |
| `xml3.rng`, `xml3-cut.rng` | the name-first sample with `<rest>` lines (§26c), and the grammar for its cut rows |
| `xml4.rng` | the stepwise sample: count, fill, lookup, recall, read (§26f, §27) |
| `examples/` | one real document per row kind, from the built corpora, each with a comment naming its source row and its blank; `examples/bad/` holds broken documents with their expected verdicts |
| `../schema_check.py` | the validator and the corpus audit |
| `../tests/test_schema.py` | the grammars compile; the examples pass and the broken ones fail; the live emitters' rows are valid |

## From a training row to a document

A row is a FIM-wrapped document with one blank:

```
<|fim_prefix|>PREFIX<|fim_suffix|>SUFFIX<|fim_middle|>MIDDLE      (psm)
<|fim_suffix|>SUFFIX<|fim_prefix|>PREFIX<|fim_middle|>MIDDLE      (spm)
```

`PREFIX + MIDDLE + SUFFIX` is the whole document the row was cut from (`schema_check.rebuild`, built on `fim_transform.fim_unwrap`). That document must be valid in its format. The blank can be:
- an element's content, such as a species name or a fill's group;
- an attribute's value, such as a count's `num` or an xml1 record's `formula`;
- a pair of attributes, as in xml1's `identity` rows.

**Cut rows** stop mid-document on purpose, right after the element they ask for. Today only xml3's `x2:name` rows do this. The validator closes their open elements, innermost first, and checks the result against the cut grammar.

## Conventions every format shares

- **Digit spacing.** A number the model reads or writes is spaced one digit a token, because OLMo's tokenizer merges digit runs. A band is `<band>1 0 8 6</band>` and a LIBS line is `<peak>2 1 3 . 8 0</peak>`. Attributes the model never writes a digit at a time are plain: `rel`, `resolution_cm1`, `temperature_k`, `num`. xml1 is the exception. Its full records write positions whole (`<top>1086</top>`), and its granular rows space them.
- **Band order.** Bands are position-sorted wherever a block is observed or claimed, in xml2, xml3 and xml4. xml1 is the exception: it lists bands strongest first (`<top>` then `<next>`).
- **`rel`** is the relative intensity, with the strongest band at 100. It is present when the row shows intensities.
- **Element sets** are space-separated symbols in alphabetical order (`C Ca O`). The grammar checks the spelling; the order is the emitters' rule.

## The formats

| version | PROCEDURE | emitter | root | row kinds (the blank) | corpora | trained |
|---|---|---|---|---|---|---|
| xml1 | §22–§23 | `corpus_xml.py` and its arms (`corpus_xml_granular.py`, `_resolution`, `_anneal`) | `<mineral>` | full rows: species, formula, system, raman, top, libs, identity; granular `g:` rows: bands → name, bands + lines → name, formula → name, name → formula, lines → elements, bands + elements → name, bands → reference, lines (+ elements) → composition, bands + composition → name | v7/stage2, 2b, 2f, 2fb/fl, 2gb/gl, 2hb/hl, 2l, 2n, 2nb/nl/nm | p19 – p23f; kept at 15 % in xml2's corpora |
| xml2 | §26 | `corpus_xml2.py` | `<sample>` | `x2:chain` (every phase), `x2:group` (one phase's bands), `x2:name` (one phase's name), `x2:lookup` (a group's name) | v7/stage2sb/sl, tb/tl | p26, p26b (the demo's model) |
| xml3 | §26c | `corpus_xml2.py`, name-first flag | `<sample>` | `x2:chain`, `x2:lookup`, `x2:recall` (a named phase's group), `x2:name` (cut) | v7/stage2ub/ul, vb/vl | p26c, p26d |
| xml4 | §26f, §27 | `corpus_xml4.py` | `<sample>` | `x4:count` (`num`), `x4:fill` (the next phase's group), `x4:lookup` (a group's name), `x4:recall` (a name's group), `x4:read` (LIBS lines → element set, §27) | v7/stage2xb/xl (p26f, no read step), yb/yl | p26f, p27, p27b |
| xml5 | §28, §28b | `corpus_xml5.py` | `<sample>` | xml4's kinds under `x5:`, a phase's group four bands or more (the floor); `x5:fact`: species, formula and elements, one of the three the blank | v7/stage2zb/zl, aab/aal | p28, p28b |
| xml6 | §28c | `corpus_xml6.py` | `<sample>` | the sample declares its phases, then labels its bands: `x6:count` (`num`), `x6:slot` (phase i's species, the earlier phases named and the later ones absent — the lookup on a mixed block), `x6:label` (one band's `phase` id, 0 for no phase; the other bands unlabelled, or the earlier ones theirs in the revealed arm), `x6:recall` (a declared phase's bands), `x6:read`, `x6:fact` (the species with ONE fact, elements or formula — never the formula beside the elements) | v7/stage2abb/abl | p28c (r47) |
| xml7 | §28d | `corpus_xml7.py` | `<sample>` | the basics, one field in and one field out: `x7:read` (LIBS lines → the element set of every phase whose lines are there, a floor-demoted one included), `x7:lines` (one element's reference lines at a stated temperature), `x7:slot` (phase i's species, the earlier phases named and the later ones absent; the slot after the last phase answers the reserved `<|extra_id_0|>`, read as `<stop/>`; a rendered tie or a block without rel leaves the order open), `x7:recall`, `x7:b2e` (a block → its phases' elements), `x7:e2b` (one phase's elements → its bands), `x7:fact` (species → formula, species → elements, formula → elements); no `num`, no labelled band, no worked examples | v7/stage2acb/acl | p28d (r48), pending go |
| xml8 | §30 | `corpus_xml8.py` | `<sample>` | the CPT stage before RL, the prediction line LAST in every row that fills from another line: `x8:read` (xml7's), `x8:elslot` (the element set, the block, then the phases declared up to i — the earlier ones named, the later ones absent; the blank is phase i's species or the reserved `<|extra_id_0|>` after the last phase; every slot of a sample WITH LIBS, lookups included), `x8:slot` (the same without the elements line: a sample without LIBS), `x8:fact` (xml7's three pairs); no `b2e`, `recall`, `e2b` or `lines`; the slot order rule is xml7's | v7/stage2aeb/ael | p30 (r50), pending go |
| xml9 | §31a | `corpus_xml9.py` | `<sample>` | xml8's rows plus the assign row (p31, r56): `x9:assign` — the elements line when the sample has LIBS, the block of the bands not yet assigned to an earlier phase, the phases declared up to k, then `<assign id="k" content="bands">` filled with one 0 / 1 a band in block order (1 = phase k's band); a shared band to its first owner, impurities 0; schema_check counts the digits against the bands |
| xml10 | §31b | `corpus_xml10.py` | `<sample>` | xml9 byte for byte except the assign row's blank, written out as the bands (form 3 as fill-by-recall, the A/B against xml9's mask; p31b, r57): `<band>1 8 6</band><band>2 0 2</band>…`, phase k's bands of the block above in block order, the position only; schema_check checks each written band is the block's, in order, none twice |
| xml11 | §31k | `corpus_diff.py` | `<sample>` | xml10 byte for byte plus the diff row (r64): `x11:diff` — the sample's whole element set, the block of the bands not assigned to any declared phase, the phases declared so far (all named), then `<left>` filled with the elements of the line above that the block still holds (those of the minerals not yet named), in the line's order, or the reserved `<|extra_id_0|>` when it holds none; its answer is the `<elements>` line the next name is asked with. schema_check checks each written element is the line's, in order, none twice |
| xml12 | §31n | `corpus_absent.py` | `<sample>` | xml10 byte for byte plus the check of a name against the block (r67; NOT xml11's diff row — the lineage is r61's): `x12:absent` — the elements line when the sample has LIBS, the whole block, ONE declared phase (a candidate name, right or wrong), then `<absent id="1" content="bands">` filled with those of the species' three strongest reference bands the block does not show within the instrument's tolerance (`corpus_absent.TOL` by the grid; a band under the unit's reach is not judged), in position order on the block's grid — or the stop; with `content="elements"`, the species' elements the line does not hold, or the stop. The row reports and does not judge; `schema_check` checks that a written band is not one of the block's and a written element is not on the line |

v7/stage2wb/wl (§26e) was built and shelved before training. Its `x2:group` rows are cut after the group, a cut no trained format uses, so no grammar defines it.

**Formula** appears in xml1 and, since xml5, in the fact row (§26f's "option a" closed there); no xml2, xml3 or xml4 row carries one. xml6 keeps it only in the species → formula row: the composition probe (§28b) showed the three-field row taught formula → elements as a shortcut and no direct species → elements leg. A format that moves a field changes the `.rng`, or starts a new version, before its emitter does. xml7 trains it in two pairs, species → formula and formula → elements, and never beside a species and its elements together (§28d: no row gives two fields).

## Validating

```sh
cd dev/rock_olmo
./.venv/bin/python schema_check.py --corpus ~/corpora/rock-olmo-training/v7/stage2yb          # every row and bundle
./.venv/bin/python schema_check.py --corpus ~/corpora/rock-olmo-training/v7/stage2* --per-kind 2000
./.venv/bin/python schema_check.py --doc prompt.xml --version xml4                              # one document
./.venv/bin/python -m pytest tests/test_schema.py
```

## Audit of the built corpora (2026-10-30, every row)

6,339,427 rows and bundles in 28 corpora. The table leaves out the 500,406 rows of §26e's shelved corpus: 67,731 of them are its cut group rows, which no grammar defines.

| format | part | checked | valid | invalid | not well-formed |
|---|---|---|---|---|---|
| xml1 | record rows | 3,117,894 | 3,116,838 | 832 | 224 |
| xml1 | bundles | 17,808 | 17,724 | 84 | 0 |
| xml2 | sample rows | 403,122 | 403,122 | 0 | 0 |
| xml2 | kept record rows | 155,372 | 155,328 | 28 | 16 |
| xml2 | bundles | 8,320 | 8,296 | 24 | 0 |
| xml3 | sample rows (trained corpora) | 735,605 | 735,605 | 0 | 0 |
| xml4 | sample rows | 1,392,790 | 1,392,790 | 0 | 0 |
| xml3, xml4 | bundles | 8,110 | 8,110 | 0 | 0 |

Every sample row of every trained corpus is valid. Two data defects remain, both in xml1 records (including the copies xml2's corpora kept):
- **Kazanskyite's record writes `laser_nm="532 nm"`,** with the unit inside the value. It accounts for all 968 invalid rows and bundles: every row cut from that record, in every corpus that carried it. The grammar stays strict: the record should be fixed, not the type widened.
- **240 `g:name>formula` rows are not well-formed.** Their formula carries a record's `<` raw, either `(0<=x<=0.4)` or HTML such as `<sub><i>x</i></sub>`. The full records escape the same formulas correctly, so this is an escaping gap in the granular arm's formula rows, in the anneal corpora that carry name → formula.
