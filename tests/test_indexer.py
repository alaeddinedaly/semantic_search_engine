
from pathlib import Path

import pytest
from unittest.mock import Mock
from src import indexer

from src.indexer import index_documents, create_metadata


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
    from src.indexer import hash_document

    python_content = "Python is a programming language"
    ai_content = "Artificial intelligence is fascinating"

    (tmp_path / "python.txt").write_text(
        python_content, encoding="utf-8"
    )
    (tmp_path / "ai.txt").write_text(
        ai_content, encoding="utf-8"
    )

    results = process_documents(str(tmp_path))

    assert results == [
        {
            "text": ai_content,
            "chunk_id": 0,
            "source": "ai.txt",
            "document_hash": hash_document(ai_content)
        },
        {
            "text": python_content,
            "chunk_id": 0,
            "source": "python.txt",
            "document_hash": hash_document(python_content)
        }
    ]


def test_process_empty_folder(tmp_path):
    results = process_documents(str(tmp_path))

    assert results == []



def test_process_preserves_chunk_ids_per_document(tmp_path):
    first_text = " ".join(f"first{i}" for i in range(38))
    second_text = " ".join(f"second{i}" for i in range(38))

    (tmp_path / "first.txt").write_text(
        first_text,
        encoding="utf-8"
    )
    (tmp_path / "second.txt").write_text(
        second_text,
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
    text = " ".join(f"word{i}" for i in range(38))

    (tmp_path / "python.txt").write_text(
        text,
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

    assert store.metadata[0]["chunk_id"] == 0
    assert store.metadata[0]["source"] == "python.txt"
    assert len(store.metadata[0]["text"].split()) == 30

    assert store.metadata[1]["chunk_id"] == 1
    assert store.metadata[1]["source"] == "python.txt"
    assert len(store.metadata[1]["text"].split()) == 8

    mock_embed.assert_called_once_with([
        store.metadata[0]["text"],
        store.metadata[1]["text"]
    ])



def test_build_index_with_empty_folder(tmp_path, monkeypatch):
    mock_embed = Mock(return_value=[])

    monkeypatch.setattr(indexer, "embed_texts", mock_embed)

    store = indexer.build_index(str(tmp_path))

    assert store.index.ntotal == 0
    assert store.metadata == []

    mock_embed.assert_called_once_with([])

def test_create_metadata_includes_document_hash(tmp_path):
    file_path = tmp_path / "example.txt"
    chunks = ["First chunk", "Second chunk"]
    document_hash = "abc123"

    metadata = create_metadata(file_path, chunks, document_hash)

    assert metadata == [
        {
            "text": "First chunk",
            "chunk_id": 0,
            "source": "example.txt",
            "document_hash": "abc123"
        },
        {
            "text": "Second chunk",
            "chunk_id": 1,
            "source": "example.txt",
            "document_hash": "abc123"
        }
    ]


def test_create_metadata_with_empty_chunks(tmp_path):
    metadata = create_metadata(tmp_path / "empty.txt", [], "abc123")

    assert metadata == []


def test_process_documents_includes_document_hash(tmp_path):
    from src.indexer import process_documents, hash_document

    file_path = tmp_path / "example.txt"
    content = "This is a test document."
    file_path.write_text(content, encoding="utf-8")

    metadata = process_documents(tmp_path)

    expected_hash = hash_document(content)

    assert len(metadata) == 1
    assert metadata[0]["document_hash"] == expected_hash


def test_get_changed_documents_skips_unchanged(tmp_path):
    from src.indexer import get_changed_documents, hash_document

    content = "Python is great"
    file_path = tmp_path / "python.txt"

    documents = [(file_path, content)]
    existing_metadata = [{
        "source": "python.txt",
        "document_hash": hash_document(content)
    }]

    assert get_changed_documents(documents, existing_metadata) == []


def test_get_changed_documents_detects_modified(tmp_path):
    from src.indexer import get_changed_documents, hash_document

    file_path = tmp_path / "python.txt"
    documents = [(file_path, "Python is powerful")]

    existing_metadata = [{
        "source": "python.txt",
        "document_hash": hash_document("Python is great")
    }]

    assert get_changed_documents(documents, existing_metadata) == documents


def test_get_changed_documents_detects_new_file(tmp_path):
    from src.indexer import get_changed_documents

    file_path = tmp_path / "new.txt"
    documents = [(file_path, "New document")]

    assert get_changed_documents(documents, []) == documents


def test_get_deleted_documents_detects_deleted_file(tmp_path):
    from src.indexer import get_deleted_documents

    existing_metadata = [
        {"source": "python.txt"},
        {"source": "ai.txt"}
    ]

    documents = [
        (tmp_path / "python.txt", "Python is great")
    ]

    assert get_deleted_documents(
        documents, existing_metadata
    ) == {"ai.txt"}


def test_get_deleted_documents_returns_empty_when_nothing_deleted(tmp_path):
    from src.indexer import get_deleted_documents

    existing_metadata = [
        {"source": "python.txt"}
    ]

    documents = [
        (tmp_path / "python.txt", "Python is great")
    ]

    assert get_deleted_documents(
        documents, existing_metadata
    ) == set()


import numpy as np
from src.vector_store import VectorStore
from src.indexer import update_index, hash_document, create_metadata


def test_update_index_reuses_unchanged_and_handles_all_changes(
    tmp_path, monkeypatch
):
    import src.indexer as indexer

    # Initial documents
    unchanged = "Python is a programming language"
    modified_old = "Artificial intelligence is fascinating"

    (tmp_path / "python.txt").write_text(unchanged, encoding="utf-8")
    (tmp_path / "ai.txt").write_text(modified_old, encoding="utf-8")
    (tmp_path / "deleted.txt").write_text("This will be deleted", encoding="utf-8")

    embedder = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    store = VectorStore(3, embedder)

    initial_metadata = []
    for name, content in [
        ("python.txt", unchanged),
        ("ai.txt", modified_old),
        ("deleted.txt", "This will be deleted")
    ]:
        initial_metadata.extend(
            create_metadata(
                tmp_path / name,
                [content],
                hash_document(content)
            )
        )

    store.add(
        [[1.0, 0.0, 0.0] for _ in initial_metadata],
        initial_metadata
    )

    # Modify one document, add another, delete one
    modified_new = "Artificial intelligence is evolving rapidly"
    new_content = "Machine learning powers modern applications"

    (tmp_path / "ai.txt").write_text(modified_new, encoding="utf-8")
    (tmp_path / "new.txt").write_text(new_content, encoding="utf-8")
    (tmp_path / "deleted.txt").unlink()

    embedded_batches = []

    def fake_embedder(texts):
        embedded_batches.append(texts)
        return [[0.0, 1.0, 0.0] for _ in texts]

    store.embedder = fake_embedder

    updated = update_index(str(tmp_path), store)

    # Only modified and new content should be embedded
    assert embedded_batches == [[modified_new, new_content]]

    # All current documents are represented
    assert {item["source"] for item in updated.metadata} == {
        "python.txt",
        "ai.txt",
        "new.txt"
    }

    # No stale document remains
    assert updated.index.ntotal == len(updated.metadata) == 3

    # Hashes correspond to current content
    hashes = {
        item["source"]: item["document_hash"]
        for item in updated.metadata
    }
    assert hashes["python.txt"] == hash_document(unchanged)
    assert hashes["ai.txt"] == hash_document(modified_new)
    assert hashes["new.txt"] == hash_document(new_content)

    # Original store remains unchanged
    assert store.index.ntotal == 3