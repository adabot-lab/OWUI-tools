"""Regression tests: __ABBR_*__ placeholder artifacts (F2) + sentence-coherent
chunk boundaries (F3).

Run in isolation (never against production):
    cd RAG/01_My_Little_RAG_Ingestion
    python3 -m pytest test_chunking_quality.py -v

Pure unit tests: no network, no Qdrant, no embeddings.
"""
import sys
from pathlib import Path

import pytest

SERVICE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SERVICE_DIR))

import chunking  # noqa: E402

ABBRS = chunking.LEGAL_ABBREVIATIONS


def assert_clean(sentences):
    for s in sentences:
        assert "__ABBR" not in s, f"placeholder leaked: {s!r}"
        assert "\x00" not in s, f"sentinel leaked: {s!r}"


# ---------------------------------------------------------------------------
# F2: no placeholder leakage, for every abbreviation, in every position
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("abbr", ABBRS)
def test_no_leak_sentence_initial(abbr):
    text = f"{abbr}. 5 der Anlage gilt. Weiteres folgt."
    assert_clean(chunking.split_sentences_respecting_bounds(text))


@pytest.mark.parametrize("abbr", ABBRS)
def test_no_leak_mid_sentence(abbr):
    text = (
        f"Die Voraussetzungen nach {abbr}. 2 der Vorschrift liegen vor. "
        "Die Klage ist abgewiesen."
    )
    assert_clean(chunking.split_sentences_respecting_bounds(text))


@pytest.mark.parametrize("abbr", ABBRS)
def test_no_leak_sentence_final(abbr):
    # The observed artifact shape: abbreviation at the very end of a
    # sentence -- the old splitter consumed its period and failed to
    # restore the placeholder ("vgl. S. 5 ff. Weitere ..." -> __ABBR_6__).
    text = f"Siehe die Fundstelle {abbr}. 119. Die Klage ist abgewiesen."
    out = chunking.split_sentences_respecting_bounds(text)
    assert_clean(out)
    joined = " ".join(out)
    assert f"{abbr}." in joined, f"abbreviation lost: {out!r}"


@pytest.mark.parametrize("abbr", ABBRS)
def test_no_leak_only_abbreviation(abbr):
    assert_clean(chunking.split_sentences_respecting_bounds(f"{abbr}. 119"))


def test_no_placeholder_in_longest_first_collision():
    """'S' must not shadow longer forms containing it ('i.S.v', 'g.g.A')."""
    text = "Auslegung nach Art. 4 Abs. 1 i.S.v. Art. 24 GG. Die Norm gilt weiterhin."
    out = chunking.split_sentences_respecting_bounds(text)
    assert_clean(out)
    joined = " ".join(out)
    assert "i.S.v." in joined, joined


def test_realworld_german_legal_passage_clean():
    """F2 end-to-end: the exact artifact shapes observed in the live collection
    (research note 261113, F2) must not reappear."""
    passage = (
        "Gefordert wird ein konkretes und ernsthaftes Interesse. "
        "§ 132 Abs. 2 Satz 1 GWB i.V.m. § 101 GWB haelt dem nicht stand. "
        "Die Kosten des Verfahrens traegt die Antragsgegnerin "
        "(BT-Drs. 18/6281, S. 119). Die Kammer weist das Begehren zurueck."
    )
    out = chunking.split_sentences_respecting_bounds(passage)
    assert_clean(out)
    joined = " ".join(out)
    assert "S. 119" in joined
    assert "§ 132 Abs. 2 Satz 1 GWB" in joined


def test_splitter_preserves_all_text():
    """Re-joining the returned sentences with ' ' reproduces the input modulo
    whitespace -- the splitter must not consume or drop characters."""
    passage = (
        "Die Kosten des Verfahrens traegt die Antragsgegnerin "
        "(BT-Drs. 18/6281, S. 119). Die Klage ist abgewiesen. "
        "Dies ergibt sich aus Nr. 3 der Anlage."
    )
    out = chunking.split_sentences_respecting_bounds(passage)
    rejoined = " ".join(s.strip() for s in out)

    def norm(t):
        return " ".join(t.split())

    assert norm(rejoined) == norm(passage), (rejoined, passage)


# ---------------------------------------------------------------------------
# F3: chunk boundaries respect sentence structure
# ---------------------------------------------------------------------------

def _long_german_paragraph(n_sentences=40):
    """Build an oversized paragraph (> chunk token cap) with distinct sentences."""
    tmpl = ("Die Voraussetzungen des Anspruchs nach § {i} Abs. 2 Satz 1 GWB liegen "
            "nicht vor, weil das Verfahren bereits abgeschlossen war.")
    return " ".join(tmpl.format(i=i) for i in range(1, n_sentences + 1))


def test_pack_sentences_no_mid_sentence_chunk_ends():
    sentences = chunking.split_sentences_respecting_bounds(
        _long_german_paragraph()
    )
    assert len(sentences) > 1
    chunks = chunking.pack_sentences_by_token_budget(sentences, max_tokens=50)
    assert len(chunks) > 1
    for c in chunks:
        # Every chunk must end with terminal punctuation (sentence boundary).
        assert c.rstrip().endswith((".", "!", "?")), f"mid-sentence cut: {c[-40:]!r}"


def test_pack_sentences_respects_token_cap():
    sentences = chunking.split_sentences_respecting_bounds(
        _long_german_paragraph()
    )
    chunks = chunking.pack_sentences_by_token_budget(sentences, max_tokens=120)
    for c in chunks:
        assert chunking.estimate_token_count(c) <= 120


def test_pack_sentences_no_text_loss():
    sentences = chunking.split_sentences_respecting_bounds(
        _long_german_paragraph(20)
    )
    chunks = chunking.pack_sentences_by_token_budget(sentences, max_tokens=80)
    rejoined = " ".join(c.strip() for c in chunks)
    original = " ".join(sentences)
    assert " ".join(rejoined.split()) == " ".join(original.split())


def test_pack_sentences_oversized_sentence_word_split():
    """A single sentence longer than the cap is word-split (unbreakable unit)."""
    huge = "Wort " * 200 + "Ende."
    sentences = chunking.split_sentences_respecting_bounds(huge)
    chunks = chunking.pack_sentences_by_token_budget(sentences, max_tokens=50)
    assert len(chunks) > 1
    assert " ".join(chunks).split() == huge.split()


def test_chunk_document_no_mid_sentence_ends_oversized_paragraph():
    """chunk_document on an oversized paragraph: no chunk ends mid-sentence."""
    doc = {
        "doc_id": 1,
        "text": _long_german_paragraph(30),
        "source": "test/decision.md",
        "collection_name": "test",
    }
    chunks = chunking.chunk_document(doc)
    assert len(chunks) > 1
    for c in chunks:
        text = c["text"].rstrip()
        assert text.endswith((".", "!", "?")), f"mid-sentence cut: {text[-40:]!r}"
        assert "__ABBR" not in text


def test_chunk_document_realworld_legal_passage_clean():
    """F2+F3 end-to-end through chunk_document with observed artifact shapes."""
    doc = {
        "doc_id": 7,
        "text": (
            "Gefordert wird ein konkretes und ernsthaftes Interesse. "
            "§ 132 Abs. 2 Satz 1 GWB i.V.m. § 101 GWB haelt dem nicht stand. "
            "Die Kosten des Verfahrens traegt die Antragsgegnerin "
            "(BT-Drs. 18/6281, S. 119). "
        ) * 12,  # force multiple oversized paragraphs
        "source": "test/bt.md",
        "collection_name": "test",
    }
    chunks = chunking.chunk_document(doc)
    assert chunks
    for c in chunks:
        t = c["text"]
        assert "__ABBR" not in t, f"artifact: {t[:120]!r}"
        assert "\x00" not in t
        assert t.rstrip().endswith((".", "!", "?")), f"mid-sentence: {t[-40:]!r}"


# ---------------------------------------------------------------------------
# Behavior preserved: abbreviation protection still prevents false splits
# ---------------------------------------------------------------------------

def test_abbreviation_not_split_as_sentence_end():
    text = "Siehe § 3 Abs. 2 der Regelung. Die Regelung gilt fort."
    out = chunking.split_sentences_respecting_bounds(text)
    assert out == ["Siehe § 3 Abs. 2 der Regelung.", "Die Regelung gilt fort."]


def test_actual_sentence_boundary_still_split():
    text = "Die Klage ist abgewiesen. Die Kosten tragen die Beteiligten."
    out = chunking.split_sentences_respecting_bounds(text)
    assert len(out) == 2


# ---------------------------------------------------------------------------
# Plan 261216: base64 data-URI stripping (preprocessing)
# ---------------------------------------------------------------------------

def test_strip_data_uris_placeholder_with_alt():
    """Alt text (the image filename in the real corpus) becomes provenance."""
    text = "Siehe ![diagram](data:image/png;base64,AAAA) Ende."
    assert chunking.strip_data_uris(text) == "Siehe `[Bild: diagram]` Ende."


def test_strip_data_uris_placeholder_without_alt():
    """Empty (or whitespace-only) alt text -> bare `[Bild]` placeholder."""
    assert chunking.strip_data_uris("x ![](data:image/png;base64,AAAA) y") == "x `[Bild]` y"
    assert chunking.strip_data_uris("x ![   ](data:image/png;base64,AAAA) y") == "x `[Bild]` y"


def test_strip_data_uris_markdown_table_row_survives():
    """A data-URI image inside a table cell keeps the row/pipe structure."""
    row = (
        "| Bild | Titel |\n"
        "|---|---|\n"
        "| ![f1](data:image/png;base64,AAA) | Eins |"
    )
    out = chunking.strip_data_uris(row)
    assert out.count("|") == row.count("|")
    assert "| `[Bild: f1]` | Eins |" in out


def test_strip_data_uris_leaves_non_data_uris_untouched():
    """HTTPS and relative-path images are NOT matched."""
    text = "![remote](https://example.com/bild.png) und ![rel](./bilder/bild.jpg)"
    assert chunking.strip_data_uris(text) == text


def test_strip_data_uris_noop_on_clean_text():
    """Text without base64 data-URIs is returned byte-identical."""
    text = "Ganz normaler Text mit ![alt](bild.png) und Klammern (wie hier)."
    assert chunking.strip_data_uris(text) == text


def test_strip_data_uris_replaces_all_occurrences():
    """re.sub without count: every data-URI image in one text is replaced."""
    text = (
        "![a](data:image/png;base64,AAAA) mitte "
        "![b](data:image/jpeg;base64,BBBB) und "
        "![c](data:image/png;base64,CCCC)"
    )
    out = chunking.strip_data_uris(text)
    assert "data:" not in out
    assert "[Bild: a]" in out
    assert "[Bild: b]" in out
    assert "[Bild: c]" in out


# ---------------------------------------------------------------------------
# Plan 261216: unbreakable-unit char-split (no chunk exceeds the caps)
# ---------------------------------------------------------------------------

def _base64_unit(n_chars=109_139):
    """Whitespace-free base64-alphabet token of ~109k chars (real corpus shape)."""
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    return (alphabet * (n_chars // len(alphabet) + 1))[:n_chars]


def test_chunk_document_base64_line_under_caps_and_lossless():
    """The 109k-char data-URI payload shape driven through chunk_document:
    every chunk under both caps, re-join lossless."""
    unit = _base64_unit()
    doc = {
        "doc_id": 3,
        "text": unit,
        "source": "test/base64.md",
        "collection_name": "test",
    }
    chunks = chunking.chunk_document(doc)
    assert len(chunks) > 1
    for c in chunks:
        assert chunking.estimate_token_count(c["text"]) <= chunking.MAX_CHUNK_SIZE
        assert len(c["text"]) <= chunking.EMBED_MAX_TEXT_CHARS
    assert "".join(c["text"] for c in chunks) == unit


def test_char_split_fires_on_final_flush_single_word():
    """Single-word text: the final-flush branch char-splits the unit."""
    unit = "A" * 50_000
    chunks = chunking._split_words_by_token_budget(unit.split(), max_tokens=600)
    assert len(chunks) > 1
    for c in chunks:
        assert chunking.estimate_token_count(c) <= 600
        assert len(c) <= chunking.EMBED_MAX_TEXT_CHARS
    assert "".join(chunks) == unit


def test_char_split_fires_on_flush_path_two_unbreakable_words():
    """Two whitespace-free words: the mid-loop flush branch also char-splits."""
    w1, w2 = "A" * 30_000, "B" * 30_000
    chunks = chunking._split_words_by_token_budget([w1, w2], max_tokens=600)
    assert len(chunks) > 1
    for c in chunks:
        assert chunking.estimate_token_count(c) <= 600
        assert len(c) <= chunking.EMBED_MAX_TEXT_CHARS
    assert "".join(chunks) == w1 + w2


def test_normal_multi_word_text_still_chunks_normally():
    """Regression: ordinary multi-word text chunks as before, no char-split."""
    text = " ".join(f"Wort{i}" for i in range(500))
    chunks = chunking._split_words_by_token_budget(text.split(), max_tokens=600)
    assert len(chunks) >= 1
    for c in chunks:
        assert chunking.estimate_token_count(c) <= 600
    assert " ".join(chunks).split() == text.split()


def test_char_split_honors_tiny_char_cap_and_stays_lossless(monkeypatch):
    """Tiny EMBED_MAX_TEXT_CHARS: pieces honor the cap, join stays lossless."""
    unit = "A" * 200
    monkeypatch.setattr(chunking, "EMBED_MAX_TEXT_CHARS", 8)
    pieces = chunking._char_split_unbreakable(unit, 600)
    assert pieces
    for p in pieces:
        assert len(p) <= 8
        assert chunking.estimate_token_count(p) <= 600
    assert "".join(pieces) == unit


def test_char_split_drops_impossible_piece_with_error(monkeypatch):
    """Backstop: a piece violating the char cap even at minimum size is
    dropped with a structured ERROR naming source and doc_id."""
    monkeypatch.setattr(chunking, "EMBED_MAX_TEXT_CHARS", 0)
    pieces = chunking._char_split_unbreakable(
        "A" * 20, 600, source="test/src.md", doc_id=42
    )
    assert pieces == []  # every 1-char piece violated the cap -> dropped
    errors = "".join(chunking.logger.errors)
    assert "source=test/src.md" in errors
    assert "doc_id=42" in errors
    assert "EMBED_MAX_TEXT_CHARS" in errors


def test_whitespace_only_word_list_respects_caps_and_lossless():
    """Direct-call contract for a whitespace-only word list (unreachable via
    repo callers — .split() never yields whitespace-only units; pins the
    behavior after the emit-as-is branch removal): the flush path must never
    emit an over-cap chunk, and the join stays lossless."""
    unit = " " * 3000
    chunks = chunking._split_words_by_token_budget([unit], max_tokens=10)
    assert chunks
    for c in chunks:
        assert chunking.estimate_token_count(c) <= 10, f"over-cap chunk: {len(c)} chars"
        assert len(c) <= chunking.EMBED_MAX_TEXT_CHARS
    assert "".join(chunks) == unit
