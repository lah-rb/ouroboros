# Corpus-relevance labelling brief

You are sorting candidate papers for a research corpus by how relevant they are to it. The papers
cannot be fetched automatically. A person will fetch them by hand, best first, so your labels decide
the order. Read `charter.md` in this folder first. It is the corpus curator's own statement of what
the corpus collects.

You judge each paper from its title, venue, year and abstract only. Do not use the web. Some
abstracts are missing; judge those from the title and venue, and lean one category lower when the
title alone is ambiguous.

## Labels (exactly one per paper)

- **core**: the charter's techniques applied to named materials, with the instrument's measured
  output plausibly reported (spectra, diffractograms, peak/band tables, emission lines,
  compositions from XRF/EDS). These are papers a curator would almost certainly accept, and they are
  data-rich. Typical cases: minerals, rocks, meteorites, regolith; pigments and cultural-heritage
  materials; several techniques on the same samples.
- **relevant**: in scope and probably acceptable, but thinner. Examples: a method or instrument
  paper with some measurements on named materials; a material class lower in the charter's
  priority (engineered oxides, alloys, biological samples) with real spectra; one technique, few
  samples.
- **peripheral**: adjacent, likely denied or of little data value. Examples: the technique is
  incidental; theory or simulation without measured spectra of named materials; instrumentation or
  chemometrics with no material named; an application-domain review; medical or food work where
  spectroscopy is marginal.
- **off-topic**: outside the charter.

## Form (exactly one)

`research` | `review` | `thesis` | `conference` (abstract or short proceedings) | `erratum`
(corrigendum, erratum, retraction, editorial note) | `other`

An erratum is never core or relevant: label it `peripheral` at best.

## Rules for this pass (an earlier pass broke them and was discarded)

- Do NOT write or run any code (no Bash, no Python, no scripts). Use only the Read tool to read the
  batch and the Write tool to write your output.
- Judge EVERY paper yourself from its FULL abstract -- no default labels, no keyword rules, no
  shortcuts for "obviously off-topic" groups.
- Every `reason` names something specific to THAT paper (its material, technique or subject).
  Two papers sharing a reason word for word is a sign of a default.
- Outputs are audited for repeated or generic reasons; a batch that fails is discarded and re-run.

## Output

Write one JSON object per input paper, one per line (JSON Lines), to the output path you were given:

    {"id": "i0123", "label": "core", "form": "research", "reason": "Raman+XRD of olivine basalts, band table"}

- `reason`: at most 12 words, naming what drove the label.
- Every input `id` exactly once; no other lines.
- When you finish, re-read your output file and check that the line count equals the number of
  input items and that every line parses. Fix any problem before you report.

Report back only: the number of items labelled and the count per label.
