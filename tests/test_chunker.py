import pytest
from src.chunker import chunk_document


def test_chunk_document_with_overlap():
    text = "Python is fun and useful for building apps"

    result = chunk_document(text, chunk_size=4, overlap=1)

    assert result == [
        "Python is fun and",
        "and useful for building",
        "building apps"
    ]


def test_chunk_document_without_overlap():
    text = "Python is fun and useful for building apps"

    result = chunk_document(text, chunk_size=3, overlap=0)

    assert result == [
        "Python is fun",
        "and useful for",
        "building apps"
    ]


def test_chunk_empty_document():
    result = chunk_document("", chunk_size=4, overlap=1)

    assert result == []


def test_chunk_whitespace_only_document():
    result = chunk_document("   \n  \t ", chunk_size=4, overlap=1)

    assert result == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_document("Python is fun", chunk_size=0, overlap=0)

    with pytest.raises(ValueError):
        chunk_document("Python is fun", chunk_size=-1, overlap=0)


def test_negative_overlap():
    with pytest.raises(ValueError):
        chunk_document("Python is fun", chunk_size=4, overlap=-1)


def test_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError):
        chunk_document("Python is fun", chunk_size=4, overlap=4)


def test_overlap_greater_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_document("Python is fun", chunk_size=4, overlap=5)


def test_merges_small_final_chunk():
    words = [f"word{i}" for i in range(37)]
    text = " ".join(words)

    chunks = chunk_document(text, chunk_size=30, overlap=0)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_keeps_final_chunk_when_large_enough():
    words = [f"word{i}" for i in range(38)]
    text = " ".join(words)

    chunks = chunk_document(text, chunk_size=30, overlap=0)

    assert len(chunks) == 2
    assert len(chunks[0].split()) == 30
    assert len(chunks[1].split()) == 8
