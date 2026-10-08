"""The language detectors: is this text English, and where is it not.

One module, dependency-free (re + agent.bibliography), so every consumer
derives from the same tests: the translation drain and its gates, the curate
accept and pack-only paths, the re-bank audits, and the training-corpus
builders under dev/rock_olmo (whose venv carries no agent dependencies).
Moved out of agent/actions/translation_actions.py and extraction_actions.py
on 2026-10-08 (leak scan); those modules re-export every name.
"""

from __future__ import annotations

import re

_LATIN_STOPWORDS = {
    "de": {
        "und",
        "der",
        "die",
        "das",
        "nicht",
        "wurde",
        "werden",
        "durch",
        "mit",
        "für",
        "eine",
        "ist",
    },
    "fr": {
        "les",
        "des",
        "dans",
        "une",
        "est",
        "être",
        "avec",
        "pour",
        "sont",
        "cette",
        "par",
        "nous",
    },
    "es": {
        "los",
        "las",
        "una",
        "está",
        "como",
        "para",
        "por",
        "con",
        "del",
        "han",
        "más",
        "entre",
    },
    "pt": {
        "não",
        "uma",
        "são",
        "com",
        "para",
        "dos",
        "das",
        "foi",
        "como",
        "mais",
        "pela",
    },
    "it": {
        "della",
        "delle",
        "sono",
        "con",
        "per",
        "una",
        "più",
        "anche",
        "come",
        "nel",
        "alla",
    },
    "en": {
        "the",
        "and",
        "with",
        "were",
        "was",
        "from",
        "this",
        "that",
        "which",
        "have",
        "been",
    },
}


#: PADDLE'S CELL DECORATION (2026-10-02). Every OCR'd table cell carries the
#: same ``style='text-align: center; word-wrap: break-word;'``: 22.3 % of the
#: untranslated queue's characters (5.5 M of 24.5 M, 58 of 63 documents).
#: Sent verbatim, muse re-typed it cell by cell, and a big sparse table's
#: faithful translation fell under the long-cycle guard's n-gram diversity
#: floor: 13 aborted chunks in under three hours, each after 2-3k tokens.
#: The style carries nothing (pack and figtext read cell text), so it is
#: stripped before prompting -- the collapse precedent: chunks change, the
#: parts binding (n, len(src)) stays on the original.
_CELL_STYLE_RE = re.compile(
    r"""(<(?:table|thead|tbody|tr|td|th)\b[^>]*?)\s+style=(['"])[^'"]*\2""",
    re.IGNORECASE,
)


def strip_table_decoration(text: str) -> str:
    """Drop style attributes from table tags (see _CELL_STYLE_RE)."""
    return _CELL_STYLE_RE.sub(r"\1", text)


_EN_FUNCTION_WORDS = frozenset(
    "the and of to in is for with that this from were was are which by an be as on at "
    "or these have has not also can between".split()
)
TRANSLATE_MIN_EN_RATIO = (
    0.05  # calibrated on 1,890 English packs: p1 of true English ~0.07
)
_LATIN_WORD_RE = re.compile(r"[a-zA-Z]+")
#: WORDS (3+ letters) in the alphabets _output_language_problem does not
#: count by character. Words, because English science writes single Greek
#: letters everywhere (μm, 2θ, α-quartz, Δν) but never Greek words; a table
#: of "12 μm" cells is half Greek by character.
_GREEK_WORD_RE = re.compile("[Ͱ-Ͽἀ-῿]{3,}")  # + polytonic
_OTHER_SCRIPT_WORD_RE = (
    re.compile(  # Hebrew, Arabic, Devanagari, Thai, Georgian, Armenian
        "[֐-׿؀-ۿݐ-ݿऀ-ॿ" "฀-๿Ⴀ-ჿ԰-֏]{3,}"
    )
)


_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)


def _strip_img_tags(text: str) -> str:
    """Image tags carry the paper KEY in their path; a Cyrillic or kanji key
    counted as letters made clean chunks read 6–10 % 'not English'
    (2026-09-19, the NdF3 Raman paper). Language is judged on prose."""
    return _IMG_TAG_RE.sub(" ", text)


_TABLE_BLOCK_RE = re.compile(r"<table\b.*?</table\s*>", re.IGNORECASE | re.DOTALL)


def foreign_passage(text: str) -> str:
    """'' or why `text` still carries a source-language PASSAGE (foreign_blocks):
    the whole-span test reads a 1,000-char untranslated paragraph in an 11k
    chunk as noise -- 153 finished translations kept such passages (leak scan
    2026-10-08)."""
    runs = foreign_blocks(text)
    if not runs:
        return ""
    s, e, lang = max(runs, key=lambda r: r[1] - r[0])
    return f"output not English: a {lang} passage of {e - s} chars"


def _script_letters(text: str) -> dict[str, int]:
    """Letters of each non-Latin script in `text`. CJK, Cyrillic and Hangul
    count by character; Greek and the other alphabets by WORD
    (_OTHER_SCRIPT_WORD_RE): a Greek thesis (doi_10.12681_eadd_49863, 63 %
    Greek letters) read as English on 2026-10-08 -- no script matched, and
    the function-word ratio reads Latin words only, i.e. its references."""
    return {
        "CJK": sum(1 for ch in text if "぀" <= ch <= "ヿ" or "一" <= ch <= "鿿"),
        "Cyrillic": sum(1 for ch in text if "Ѐ" <= ch <= "ӿ"),
        "Hangul": sum(1 for ch in text if "가" <= ch <= "힯"),
        "Greek": sum(len(w) for w in _GREEK_WORD_RE.findall(text)),
        "non-Latin script": sum(len(w) for w in _OTHER_SCRIPT_WORD_RE.findall(text)),
    }


def _output_language_problem(out: str) -> str:
    """'' when the translation reads as English; otherwise why not.

    The SCRIPT share is judged on everything -- table cells included, so a
    table whose Japanese labels came back untranslated still fails. The
    FUNCTION-WORD ratio is judged on PROSE only, tables (and their pre-
    2026-10-02 cell style) removed: a correct English table of sample ids or
    isotope ratios has almost none, and the 2026-10-05 bench failed every
    table-only chunk on it, for both translators (the re-bank's unit check
    had already learned this; operator: apply the same rule to the drain)."""
    letters = sum(1 for ch in out if ch.isalpha()) or 1
    for name, n in _script_letters(out).items():
        if n / letters >= 0.15:
            return f"output not English: {name} is {n / letters:.0%} of letters"
    prose = _TABLE_BLOCK_RE.sub(" ", strip_table_decoration(out))
    words = _LATIN_WORD_RE.findall(prose)
    if len(words) < 200:
        return ""  # too short to judge by function words
    tokens = re.findall(r"\S+", prose)
    digit_tokens = sum(1 for t in tokens if any(ch.isdigit() for ch in t))
    if tokens and digit_tokens / len(tokens) > 0.5:
        return ""  # a table; function words are legitimately scarce
    ratio = sum(1 for w in words if w.lower() in _EN_FUNCTION_WORDS) / len(words)
    if ratio < TRANSLATE_MIN_EN_RATIO:
        return f"output not English: function-word ratio {ratio:.3f} < {TRANSLATE_MIN_EN_RATIO}"
    return ""


#: Distinctive function words for the BLOCK judge (foreign_blocks), beyond the
#: extraction-side vote's five (extraction_actions._LATIN_STOPWORDS): the
#: languages the 2026-10-08 leak scan found packed or translated untouched --
#: Croatian, Czech/Slovak, Indonesian, Hungarian, Vietnamese -- and their
#: neighbours. None is an English word or a common lab abbreviation (se=SE
#: images, sa=surface area, din=DIN, van=van der, care, pre-, az=azimuth).
_BLOCK_STOPWORDS = {
    "hr": set("je su za od kao koji koja koje što nije bio biti ili kod nakon "
              "između uzorka uzoraka".split()),
    "cs": set("pro jako které který která byl byla jsou nebo při této podle však "
              "aby jsme ktoré bol alebo podľa ako".split()),
    "id": set("dan yang dengan untuk pada ini dari dalam tidak adalah oleh akan "
              "sebagai dapat".split()),
    "hu": set("és hogy egy nem volt vagy által között után minta".split()),
    "vi": set("và của các là trong được cho với này những một có".split()),
    "pl": set("się jest nie oraz przez dla które który przy może".split()),
    "ro": set("și este pentru sunt prin fost acest această".split()),
    "tr": set("ve bir bu ile için olarak olan daha gibi kadar".split()),
    "nl": set("het een zijn niet wordt worden voor ook deze".split()),
}  # fmt: skip
#: Latin-script words with the diacritics of those languages (ASCII-only
#: _LATIN_WORD_RE splits "của" and "između").
_LATIN_ANY_WORD_RE = re.compile(r"[a-zA-ZÀ-ɏḀ-ỿ]+")
_BLOCK_RE = re.compile(r"\S.*?(?=\n[ \t]*\n|\Z)", re.S)
#: A reference entry ("[12] A. Name, J. Chem. 41 (2010) 1-10."): neutral, a
#: Russian paper's citations stay Cyrillic in any faithful translation.
_CITATION_LINE_RE = re.compile(
    r"^\s*(?:\[\d+\]|\d{1,3}[.)]\s|[•\-*]\s|[^\W\d_][\w\-']*,\s*[^\W\d_]\.)"
    r".*\b(?:1[89]|20)\d\d\b",
    re.S,
)
#: A foreign RUN shorter than this is a byline, a title line or an address --
#: furniture, not a section; an abstract or an untranslated chunk is longer.
FOREIGN_BLOCK_MIN_CHARS = 400


def _block_language(block: str) -> str:
    """The language a prose block is written in when it is NOT English
    (a script name or a language code), '' for English or undecidable."""
    letters = sum(1 for ch in block if ch.isalpha())
    if letters < 40:
        return ""
    name, n = max(_script_letters(block).items(), key=lambda kv: kv[1])
    if n / letters >= 0.5:
        return name
    words = [w.lower() for w in _LATIN_ANY_WORD_RE.findall(block)]
    if len(words) < 25:
        return ""
    en = sum(1 for w in words if w in _EN_FUNCTION_WORDS)
    tables = {k: v for k, v in _LATIN_STOPWORDS.items() if k != "en"}
    tables.update(_BLOCK_STOPWORDS)
    best, hits = max(
        ((lang, sum(1 for w in words if w in ws and w not in _EN_FUNCTION_WORDS))
         for lang, ws in tables.items()),
        key=lambda kv: kv[1],
    )  # fmt: skip
    if hits >= 5 and hits > 2 * en:
        return best
    return ""


def foreign_blocks(
    md: str, *, min_chars: int = FOREIGN_BLOCK_MIN_CHARS
) -> list[tuple[int, int, str]]:
    """Spans (start, end, language) of the non-English RUNS in a mostly
    English markdown: blank-line blocks judged one by one (_block_language),
    consecutive foreign blocks joined, neutral blocks (tables, images,
    citations, bibliography sections, short furniture) neither breaking nor
    adding to a run, an English block ending it. A run counts when its
    foreign blocks hold at least `min_chars` characters.

    WHY (leak scan 2026-10-08): the document-level test reads a foreign
    abstract or an untranslated chunk as noise in an English whole -- 40
    finished translations kept ~600k chars of source-language text and ~29
    English papers carried foreign sections into packs and training."""
    from agent.bibliography import bibliography_spans

    bib = bibliography_spans(md)
    runs: list[tuple[int, int, str]] = []
    cur: list = []  # [start, end, foreign_chars, Counter]

    def close():
        if cur and cur[2] >= min_chars:
            lang = max(cur[3], key=cur[3].get)
            runs.append((cur[0], cur[1], lang))
        cur.clear()

    from collections import Counter

    for m in _BLOCK_RE.finditer(md or ""):
        s, e, block = m.start(), m.end(), m.group(0)
        if any(bs <= s < be for bs, be in bib):
            continue  # neutral: a reference section
        if "<table" in block.lower() or (
            len(block) < 600 and _CITATION_LINE_RE.match(block)
        ):
            continue  # neutral: a table, a reference entry
        prose = _strip_img_tags(re.sub(r"<[^>]+>", " ", block))
        lang = _block_language(prose)
        if not lang:
            if sum(1 for ch in prose if ch.isalpha()) >= 40:
                close()  # an English block ends the run
            continue
        if not cur:
            cur.extend([s, e, 0, Counter()])
        cur[1] = e
        cur[2] += e - s
        cur[3][lang] += e - s
    close()
    return runs


#: Words that mark a TABLE as written in another language: distinctive ones only.
#: Short words that are also English, element symbols, exponents or "et al."
#: (e, as, do, os, et, il, com, de, la) gave ~100 false hits over 1,518 accepted
#: papers; one repeated place name ("Las Pilas") or an OCR split ("pow der")
#: must not count either, hence the distinct-word floor below.
_LABEL_WORDS = {
    "de": set(
        "und der mit für oder nicht eine einer eines zwischen probe proben gehalt "
        "mittelwert elementarzelle raumgruppe farbe fundort härte dichte glanz "
        "strich spaltbarkeit bildbreite kristallsystem formel vorkommen "
        "begleitminerale ausbildung".split()
    ),
    "pt": set(
        "amostra amostras média teor aquecidas ambiente com dos para não são também "
        "através análise análises espectro espectros composição química valores "
        "região temperatura suas".split()
    ),
    "es": set(
        "muestra muestras promedio contenido para los las análisis espectro "
        "composición química valores región temperatura sus también".split()
    ),
    "fr": set(
        "avec pour échantillon échantillons moyenne teneur couleur dureté mesure "
        "mesures valeurs analyse analyses spectre spectres région également "
        "température".split()
    ),
    "it": set(
        "campione campioni della delle degli contenuto durezza valori analisi "
        "spettro composizione chimica regione temperatura".split()
    ),
}
LABEL_MIN_DISTINCT, LABEL_MIN_HITS = 4, 10


def foreign_label_problem(
    doc: str, min_distinct: int = LABEL_MIN_DISTINCT, min_hits: int = LABEL_MIN_HITS
) -> str:
    """'' unless the document's TABLES are labelled in another language.

    _output_language_problem judges function words on prose only, so a paper
    with English prose (or long English reference lists) and German or
    Portuguese table headers, row labels and captions passed it -- and the
    labels are what a model trains on (operator ruling 2026-10-07: "we will
    need to translate the label for effective training on OLMo"). Seen on the
    Poellmann Halle Beiheft 50 binder volume (Elementarzelle, Raumgruppe,
    Bildbreite) and a USP thesis (Portuguese captions). Calibrated over 3,982
    accepted documents: at 4 distinct words and 10 hits, no English original
    and no other untranslated paper fires."""
    tables = " ".join(m.group(0) for m in _TABLE_BLOCK_RE.finditer(doc))
    if not tables:
        return ""
    text = re.sub(r"\$[^$]*\$", " ", re.sub(r"<[^>]+>", " ", tables))
    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+", text)]
    best = (0, 0, "")
    for lang, vocab in _LABEL_WORDS.items():
        hits = [w for w in words if w in vocab]
        best = max(best, (len(set(hits)), len(hits), lang))
    distinct, hits, lang = best
    if distinct >= min_distinct and hits >= min_hits:
        return f"table labels not English: {hits} {lang} words ({distinct} distinct)"
    return ""


def non_english_reason(doc: str) -> str:
    """Why a document cannot be packed or trained on as it is: its prose is
    not English, or its TABLES are labelled in another language ('' when
    neither). The second test exists because the first reads prose only
    (operator ruling 2026-10-07: labels must be translated for training too)."""
    return _output_language_problem(doc) or foreign_label_problem(doc)
