import pytest

from app.chunking import chunk_words


def words(start: int, count: int) -> list[str]:
    return [f"w{i}" for i in range(start, start + count)]


def test_short_text_is_one_chunk():
    assert chunk_words("Build Python APIs.\n\nShip often.") == ["Build Python APIs. Ship often."]


def test_empty_text_has_no_chunks():
    assert chunk_words("  \n\n \n") == []


def test_long_paragraph_is_windowed_with_overlap():
    text = " ".join(words(0, 1000))
    chunks = [c.split() for c in chunk_words(text)]
    assert chunks == [words(0, 400), words(350, 400), words(700, 300)]


def test_paragraphs_are_kept_whole_and_overlap_carries_over():
    first, second = words(0, 300), words(300, 300)
    text = " ".join(first) + "\n\n" + " ".join(second)
    chunks = [c.split() for c in chunk_words(text)]
    assert chunks == [first, first[-50:] + second]


def test_small_paragraphs_are_packed_together():
    text = "\n\n".join(" ".join(words(i * 100, 100)) for i in range(3))
    assert [c.split() for c in chunk_words(text)] == [words(0, 300)]


def test_blank_lines_with_whitespace_split_paragraphs():
    text = " ".join(words(0, 300)) + "\n   \n\n" + " ".join(words(300, 300))
    assert len(chunk_words(text)) == 2


def test_no_chunk_is_only_overlap():
    # Exactly 400 words: one chunk, not a trailing 50-word overlap-only chunk.
    assert len(chunk_words(" ".join(words(0, 400)))) == 1


def test_custom_size_and_overlap():
    text = " ".join(words(0, 10))
    assert [c.split() for c in chunk_words(text, size=4, overlap=1)] == [
        words(0, 4),
        words(3, 4),
        words(6, 4),
    ]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("text", size=size, overlap=overlap)
