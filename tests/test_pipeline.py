
from unittest.mock import Mock
from src import pipeline


def test_build_and_save_calls_build_index():
    mock_store = Mock()
    pipeline.build_index = Mock(return_value=mock_store)

    pipeline.build_and_save(
        "documents",
        "vectors.faiss",
        "metadata.json"
    )

    pipeline.build_index.assert_called_once_with("documents")


def test_build_and_save_calls_save_with_correct_paths():
    mock_store = Mock()
    pipeline.build_index = Mock(return_value=mock_store)

    pipeline.build_and_save(
        "documents",
        "vectors.faiss",
        "metadata.json"
    )

    mock_store.save.assert_called_once_with(
        "vectors.faiss",
        "metadata.json"
    )


def test_build_and_save_returns_none():
    mock_store = Mock()
    pipeline.build_index = Mock(return_value=mock_store)

    result = pipeline.build_and_save(
        "documents",
        "vectors.faiss",
        "metadata.json"
    )

    assert result is None


from unittest.mock import Mock
from src import pipeline


def test_load_store_calls_vector_store_load(monkeypatch):
    mock_store = Mock()
    mock_load = Mock(return_value=mock_store)

    monkeypatch.setattr(pipeline.VectorStore, "load", mock_load)

    result = pipeline.load_store("vectors.faiss", "metadata.json")

    mock_load.assert_called_once_with(
        "vectors.faiss",
        "metadata.json",
        pipeline.embed_texts
    )
    assert result is mock_store


from unittest.mock import Mock
from src import main


def test_search_calls_search_documents():
    mock_store = Mock()
    expected_results = [{"text": "Python is a programming language.", "score": 0.95}]
    mock_store.search_documents.return_value = expected_results

    results = main.search(mock_store, "What is Python?", 3)

    mock_store.search_documents.assert_called_once_with(
        "What is Python?",
        3,
        0.0
    )
    assert results == expected_results


def test_update_and_save(monkeypatch, tmp_path):
    import src.pipeline as pipeline

    calls = []

    class FakeStore:
        def save(self, index_path, metadata_path):
            calls.append(("save", index_path, metadata_path))

    existing_store = object()
    updated_store = FakeStore()

    monkeypatch.setattr(
        pipeline, "load_store",
        lambda index_path, metadata_path: existing_store
    )

    def fake_update(folder_path, store):
        calls.append(("update", folder_path, store))
        return updated_store

    monkeypatch.setattr(pipeline, "update_index", fake_update)

    pipeline.update_and_save(
        "documents", "vectors.faiss", "metadata.json"
    )

    assert calls == [
        ("update", "documents", existing_store),
        ("save", "vectors.faiss", "metadata.json")
    ]