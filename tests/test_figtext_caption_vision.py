"""tools/figtext_caption_vision.py: the strict gate on a caption read off a
figure crop. A wrong caption is worse than an empty one: what passes is
written into the figure records the curator reads, as
caption_repaired="vision-transcription"."""

from __future__ import annotations

import pytest

from tools.figtext_caption_vision import extract_caption

CAPTION = "FIGURE 1 Thin section of the basalt under crossed polars, showing olivine phenocrysts"


@pytest.mark.parametrize(
    "reply, caption",
    [
        (CAPTION, CAPTION),
        # wrapped in the model's prose (live, 2026-08-22): found anywhere, and
        # the first closing quote ends it, whatever deliberation follows
        (f'The image shows a caption at bottom: "{CAPTION}" The instruction says to reply only?', CAPTION),
        # the seal defect: the prompt echoed back
        ("This image is a figure cropped from a scientific paper. Figure 3. Raman spectra of the samples", ""),
        ("NO_CAPTION", ""),
        ("I cannot see a caption here, but Figure 2 shows a spectrum of quartz.", ""),
        # a bare label is not a caption body
        ("Figure 7", ""),
        ('Figure 7" at the top left, then a plot of intensity against Raman shift', ""),
        # deliberation, not transcription
        ("Figure 4. Is this the Raman spectrum of calcite or of aragonite?", ""),
        ("Figure 5. " + "Raman spectrum of the sample. " * 60, ""),
        ("A plot of intensity against wavenumber with no label anywhere", ""),
    ],
    ids=["plain", "wrapped", "prompt_echo", "no_caption", "refusal", "bare_label", "quoted_label",
         "question", "over_1500_chars", "no_prefix"],
)  # fmt: skip
def test_only_a_transcribed_caption_passes(reply, caption):
    assert extract_caption(reply) == caption
