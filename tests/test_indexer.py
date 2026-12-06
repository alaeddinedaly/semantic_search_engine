
from pathlib import Path

import pytest
from unittest.mock import Mock
from src import indexer

from src.indexer import index_documents


def test_index_multiple_documents(tmp_path):
    (tmp_path / "python.txt").write_text(
        "Python is a programming language.",
        encoding="utf-8"
    )
    (tmp_path / "ai.txt").write_text(
        "Artificial intelligence.",
        encoding="utf-8"
    )

    results = index_documents(str(tmp_path))

    assert len(results) == 2
    assert results[0] == (
        tmp_path / "ai.txt",
        "Artificial intelligence."
    )
    assert results[1] == (
        tmp_path / "python.txt",
        "Python is a programming language."
    )


def test_index_empty_folder(tmp_path):
    results = index_documents(str(tmp_path))

    assert results == []


def test_ignore_non_text_files(tmp_path):
    (tmp_path / "python.txt").write_text(
        "Python",
        encoding="utf-8"
    )
    (tmp_path / "image.png").write_text(
        "not an image",
        encoding="utf-8"
    )

    results = index_documents(str(tmp_path))

    assert len(results) == 1
    assert results[0][0].name == "python.txt"


def test_skip_document_that_cannot_be_loaded(tmp_path, monkeypatch):
    (tmp_path / "python.txt").write_text(
        "Python",
        encoding="utf-8"
    )
    (tmp_path / "ai.txt").write_text(
        "AI",
        encoding="utf-8"
    )

    def mock_load_document(file_path):
        if file_path.name == "python.txt":
            return None
        return "AI"

    monkeypatch.setattr(
        "src.indexer.load_document",
        mock_load_document
    )

    results = index_documents(str(tmp_path))

    assert len(results) == 1
    assert results[0] == (tmp_path / "ai.txt", "AI")


def test_ignore_subdirectories(tmp_path):
    subdirectory = tmp_path / "nested.txt"
    subdirectory.mkdir()

    results = index_documents(str(tmp_path))

    assert results == []


from src.indexer import process_documents



def test_process_multiple_documents(tmp_path):
    (tmp_path / "python.txt").write_text(
        "Python is a programming language",
        encoding="utf-8"
    )
    (tmp_path / "ai.txt").write_text(
        "Artificial intelligence is fascinating",
        encoding="utf-8"
    )

    results = process_documents(str(tmp_path))

    assert len(results) == 4

    assert results == [
        {
            "text": "Artificial intelligence is fascinating",
            "chunk_id": 0,
            "source": "ai.txt"
        },
        {
            "text": "fascinating",
            "chunk_id": 1,
            "source": "ai.txt"
        },
        {
            "text": "Python is a programming language",
            "chunk_id": 0,
            "source": "python.txt"
        },
        {
            "text": "programming language",
            "chunk_id": 1,
            "source": "python.txt"
        }
    ]


def test_process_empty_folder(tmp_path):
    results = process_documents(str(tmp_path))

    assert results == []


def test_process_preserves_chunk_ids_per_document(tmp_path):
    (tmp_path / "first.txt").write_text(
        "one two three four five six",
        encoding="utf-8"
    )
    (tmp_path / "second.txt").write_text(
        "seven eight nine ten eleven twelve",
        encoding="utf-8"
    )

    results = process_documents(str(tmp_path))

    first_chunks = [
        item for item in results
        if item["source"] == "first.txt"
    ]
    second_chunks = [
        item for item in results
        if item["source"] == "second.txt"
    ]

    assert [item["chunk_id"] for item in first_chunks] == [0, 1]
    assert [item["chunk_id"] for item in second_chunks] == [0, 1]



def test_build_index_creates_vector_store(tmp_path, monkeypatch):
    (tmp_path / "python.txt").write_text(
        "Python is a programming language",
        encoding="utf-8"
    )

    expected_embeddings = [
        [0.1] * 768,
        [0.2] * 768
    ]
    mock_embed = Mock(return_value=expected_embeddings)

    monkeypatch.setattr(indexer, "embed_texts", mock_embed)

    store = indexer.build_index(str(tmp_path))

    assert store.index.ntotal == 2
    assert len(store.metadata) == 2

    assert store.metadata[0] == {
        "text": "Python is a programming language",
        "chunk_id": 0,
        "source": "python.txt"
    }

    assert store.metadata[1] == {
        "text": "programming language",
        "chunk_id": 1,
        "source": "python.txt"
    }

    mock_embed.assert_called_once_with([
        "Python is a programming language",
        "programming language"
    ])



def test_build_index_with_empty_folder(tmp_path, monkeypatch):
    mock_embed = Mock(return_value=[])

    monkeypatch.setattr(indexer, "embed_texts", mock_embed)

    store = indexer.build_index(str(tmp_path))

    assert store.index.ntotal == 0
    assert store.metadata == []

    mock_embed.assert_called_once_with([])
