# The content brief and the design: what three repairs do (2026-12-30 and 12-31)

**The seam.** A mission's design names the data files a program ships. A later step writes a CONTENT BRIEF for each: what
the file should hold, written from the objective and the file's structure alone. Later prompts frame the brief as canon
beside the design, so an author can be handed two accounts of one thing. The harness here (`routes.py`) runs that step
as a mission sends it and with repairs, on the same saved designs, and has blind judges read the results.

**The arms.**

| arm | what it changes |
|---|---|
| `today` | nothing: the brief as a mission writes it |
| `route_a`, the qualified brief | the brief is shown the design; the design fixes identifiers, mechanics, numbers and state; the brief owns what a user reads; ideas that need a design change go to a proposals list |
| `route_b`, brief first | a concept is written before any design; the design is built on it and says what it kept and declined |
| `route_c`, concept then a reconciling brief | route B's concept and design, then a brief written with both in view under route A's frame |
| `route_a2`, identifiers fixed | route A plus a table of the design's identifiers copied out by code; a new entry goes by its display name, and an identifier of its own is a proposal |

**The runs.** Two models: Qwen 3.8 27B on the rig (it reasons for thousands of tokens on a brief) and gpt-oss 120b on the
Mac (a few dozen). Three objectives: two written for the test in domains no benchmark here touches, and the tier mission's.
Four samples of each. Qwen's designs for the mission's objective declared no data file in two of four samples, so no brief
was due there, as in a mission. The judges are Opus agents who see one item at a time with no arm, model or sample named;
the key stays outside the pack. One judge an item.

## First run: today, A and B (156 items, eight judges)

**Richness**, which of two descriptions gives an author more to build (pairs won; length was named as no merit):

| pair | gpt-oss 120b | Qwen 3.8 27B |
|---|---|---|
| B's concept against today's brief | 12–0 | 10–0 |
| B's concept against A's brief | 12–0 | 9–1 |
| A's brief against today's | 8–4 (39 to 86 % of the decided, 95 % interval) | 5–5 (24 to 76 %) |

**Design**, B's design against today's: 6–6 on gpt-oss, 3–7 on Qwen.

**Consistency**, inconsistencies between content and design a sample, contradictions plus content with no owner in the
design (LOWER IS BETTER; in brackets the difference from today's on the same samples, 95 % interval):

| arm | gpt-oss 120b | Qwen 3.8 27B |
|---|---|---|
| today | 2.17 (1.00 + 1.17) | 1.50 (1.30 + 0.20) |
| A | 2.67 (2.00 + 0.67) [+0.50, −0.70 to +1.70] | 0.40 (0.40 + 0) [−1.10, −2.83 to +0.63] |
| B | 4.75 (1.25 + 3.50) [+2.58, +0.64 to +4.53] | 1.00 (0.83 + 0.17) [−0.80, −1.74 to +0.14] |

- **The qualified brief is not poorer than today's.** The worry that a brief asked to conform would be confined is not
  borne out at this size.
- **Writing the brief first gives the richest content and no better design,** and on the model that barely reasons the
  design leaves 3.5 items of the concept a sample with no home.
- **The qualified brief removes contradictions where the model reads what it is shown.** On the mission's objective
  Qwen's briefs contradicted the design ten times in two samples as a mission writes them, and not once when qualified.
  gpt-oss, shown the design, still renamed its identifiers, so its contradictions doubled while its unowned content
  halved.
- Content length: today 299 and 381 words (gpt-oss, Qwen), A 381 and 531, B's concept 938 and 1,047.

The operator, shown this: "I would like to see all paths covered, so I lean towards 3 when the machines are free to
test." Hence routes C and A2.

## Second run: C and A2 (132 new items, seven judges; the first run's verdicts stand)

Route C reuses route B's saved concept and design and adds one call; route A2 adds one call on today's saved design. gpt-oss
made its 24 calls; Qwen made 21 of 22: one reconciling brief was stopped by the server's loop guard after 10,240 tokens, so
route C has eleven of Qwen's twelve samples.

**Richness** (pairs won):

| pair | gpt-oss 120b | Qwen 3.8 27B |
|---|---|---|
| C's brief against today's | 12–0 | 9–0 |
| C's brief against A's | 12–0 | 9–0 |
| C's brief against B's concept | 0–12 | 8–3 |
| A2's brief against A's | 3–9 | 3–7 |

**Consistency**, inconsistencies a sample (LOWER IS BETTER; contradictions + unowned; the difference from today's on the same
samples in brackets):

| arm | gpt-oss 120b | Qwen 3.8 27B |
|---|---|---|
| today | 2.17 (1.00 + 1.17) | 1.50 (1.30 + 0.20) |
| A | 2.67 (2.00 + 0.67) | 0.40 (0.40 + 0) |
| **A2** | **1.33** (0.75 + 0.58) [−0.83, −2.13 to +0.46] | **0.30** (0.30 + 0) [−1.20, −2.54 to +0.14] |
| B | 4.75 (1.25 + 3.50) | 1.00 (0.83 + 0.17) |
| C | 4.00 (1.25 + 2.75) [+1.83, −0.12 to +3.78] | 1.45 (1.45 + 0) [−0.44, −1.84 to +0.95] |

- **Handing the brief the design's identifiers as a table is the repair that holds on both models.** On gpt-oss the
  contradictions of the qualified brief fall from 2.00 a sample to 0.75, below today's; on Qwen it is the lowest arm.
  Against route A its briefs were judged less rich in 16 of 22 pairs: a new entry may no longer bring an identifier of
  its own, and that is the likeliest reason, not measured.
- **A reconciling brief keeps the concept's richness and not the design's consistency.** It beat today's brief and the
  qualified one in every pair, 21 of 21 each. But on gpt-oss it still leaves 2.75 items a sample without a home in the
  design, and on Qwen it contradicts the design as often as today's brief does. It does not close the seam route B opens.
- **No arm is both the richest and the most consistent.** A2 is the consistent one at about today's richness; B and C
  are the rich ones at today's consistency or worse.
- Content length: A2 359 and 531 words (gpt-oss, Qwen), C 643 and 1,160.

**What was not measured.** Whether an author writes a better data file from any of these briefs: the judges read briefs
and designs, not files. A2 against today's brief directly on richness. More than one judge an item. Ten to twelve samples
a model and three objectives decide the large effects above and leave the small ones open.

## Third run: the files an author writes (288 items, eight judges; 2026-12-31)

The first two runs judged briefs and designs. Nobody meets those: a user meets the data file an author wrote from
them. `authored.py` takes the saved designs, briefs and concepts of those runs and has the model that made them write
every data file with production's own prompt for one file, under six arrangements: the five arms above, and
`route_b_framed`, route B's design and concept under a new frame (`texts.ROUTE_B_FRAME`: the concept is the source of
what a user reads, the design decides what the program depends on, and the ideas the design declined are listed as not
part of it). The frame needs no further model call, and it was the repair proposed after the second run.

gpt-oss 120b wrote its files on the serving that made its designs. Qwen's were written by another serving of the same
model (on the Mac, Q8_0, many seats) than the one that made its designs (the rig, UD-IQ4_XS): the same for all six
arrangements, so arrangements compare; what the rig's quantisation would have written is not known. Eight Opus judges,
one an item, each with a scratch directory of its own: 137 audits of an arrangement's files against its own design, and
151 pairs of two arrangements of one cell on which gives the richer, more engaging content. Nine arrangement cells were
left out (a design with no data file, a reply that held no such file, a brief that could not be read).

**Richness of the files** (pairs won of those decided; higher is better for the first):

| pair | gpt-oss 120b | Qwen 3.8 27B | both |
|---|---|---|---|
| B over today | 9 of 11 | 7 of 10 | 16 of 21 (76 %) |
| C over today | 8 of 12 | 5 of 9 | 13 of 21 (62 %) |
| B framed over today | 8 of 11 | 5 of 10 | 13 of 21 (62 %) |
| A over today | 4 of 12 | 4 of 10 | 8 of 22 (36 %) |
| A2 over today | 3 of 12 | 1 of 10 (p = 0.021) | 4 of 22 (18 %) |
| B framed over B | 6 of 11 | 2 of 12 (p = 0.039) | 8 of 23 (35 %) |
| B framed over A | 9 of 11 | 6 of 10 | 15 of 21 (71 %) |

**Inconsistencies of the files with their own design**, a sample's files added up (LOWER IS BETTER; the difference from
today's on the same samples in brackets):

| arrangement | gpt-oss 120b | Qwen 3.8 27B |
|---|---|---|
| today | 1.75 | 3.40 |
| A | 2.33 [+0.58, −0.86 to +2.03] | 0.70 [−2.70, −5.16 to −0.24] |
| A2 | 0.83 [−0.92, −1.95 to +0.11] | 0.20 [−3.20, −5.65 to −0.75] |
| B | 3.17 [+1.42, −0.26 to +3.10] | 1.83 [−1.90, −3.91 to +0.11] |
| C | 2.17 [+0.42, −1.15 to +1.98] | 0.91 [−2.22, −4.71 to +0.26] |
| B framed | 3.42 [+1.67, −0.37 to +3.70] | 0.83 [−2.50, −4.59 to −0.41] |

- **What the briefs showed carries to the files.** Content written first gives the richer files on both models (16 of
  21 pairs against today's), and the arms that hand the brief the design (A, A2) give the poorer ones.
- **On Qwen every repair leaves fewer inconsistencies than today's arrangement; on gpt-oss only A2 does**, and the
  concept-first arrangements leave more.
- **The new frame is withdrawn.** It was to keep B's richness and cut its inconsistencies. On Qwen it cut them (1.83 to
  0.83) and cost richness against B in 10 of 12 pairs; on gpt-oss it cut nothing (3.42 against 3.17). Two of the three
  results written beforehand as changing the recommendation occurred: framed inconsistencies on gpt-oss not below
  B's, and framed against B under 40 % of pairs.
- **No arrangement is both the richest and the most consistent**, as with the briefs. A2 is the consistent one and the
  least rich; B is the rich one.

Against the expectation written before any file existed (11:43): B over today at 70 % or more, held (76 %); framed over
today at 70 % or more, not met (62 %); framed about even with B, wrong (35 %); framed with fewer inconsistencies than B
on both models, held on Qwen only; A about even with today, below (36 %); framed over A at 65 % or more with A the more
consistent, held (71 %); C ahead of today and A2 behind A, held (62 % and 18 %).

**What was not measured.** One judge an item; ten to twelve samples a model; data files only, each written on its own
in one round, where a mission writes all files in a batch first. Whether a richer data file makes a better program.

**Where it went.** The operator, 2026-12-31, after this run: "Agreed, the content brief as a step of its own is the
next place to go with this". It is planned, not built: `dev/flow_contract/PLAN.md`, the stage that declares model calls.
