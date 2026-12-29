"""Split a description into overlapping word chunks for embedding."""

import re

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def chunk_words(text: str, size: int = 400, overlap: int = 50) -> list[str]:
    """Pack whole paragraphs into chunks of at most `size` words.

    A paragraph longer than `size` is cut into word windows. Each chunk after the
    first starts with the last `overlap` words of the previous one, so a sentence
    cut at a boundary still appears whole in one of the two chunks.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    paragraphs = [p.split() for p in _PARAGRAPH_BREAK.split(text)]
    chunks: list[list[str]] = []
    current: list[str] = []
    fresh = 0  # words in `current` that are not carried-over overlap

    for words in paragraphs:
        if not words:
            continue
        if fresh and len(current) + len(words) > size:
            chunks.append(current)
            current = current[-overlap:] if overlap else []
            fresh = 0
        current = current + words
        fresh += len(words)
        while len(current) > size:
            chunks.append(current[:size])
            current = current[size - overlap :]
            fresh = len(current) - overlap

    if fresh:
        chunks.append(current)
    return [" ".join(chunk) for chunk in chunks]
