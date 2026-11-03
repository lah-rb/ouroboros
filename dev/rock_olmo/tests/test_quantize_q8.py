"""The Q8 step: the GGUF lands beside its source, the conversion is llama.cpp's q8_0, llama-tokenize's id line parses,
and the reserved tokens the check needs are the training text's (the FIM sentinels and xml7's stop)."""

from __future__ import annotations

import corpus_xml7 as x7
import quantize_q8 as q
import schema_check as sc


def test_the_gguf_sits_beside_its_source_and_the_conversion_is_q8_0():
    assert str(q.gguf_path("/m/rock-olmo/p28c-c7-xml6-r47-s2a/final")) == "/m/rock-olmo/p28c-c7-xml6-r47-s2a/final-q8_0.gguf"
    cmd = q.convert_cmd("/m/x/final", q.gguf_path("/m/x/final").with_suffix(".tmp"))
    assert cmd[1].endswith("convert_hf_to_gguf.py") and cmd[3:7] == ["--outtype", "q8_0", "--outfile", "/m/x/final-q8_0.tmp"]


def test_the_id_line_parses_and_the_check_covers_the_reserved_tokens():
    assert q.parse_ids("load info\n[100258, 27, 43590]\n") == [100258, 27, 43590]
    assert x7.STOP in q.CHECK_TEXT and set(sc.RESERVED) <= {x7.STOP}
    for tok in ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"):
        assert tok in q.CHECK_TEXT
    assert 100256 in q.RESERVED_IDS and len(q.RESERVED_IDS) == 4
