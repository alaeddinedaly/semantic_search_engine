
import numpy as np
import pytest
import faiss
from unittest.mock import Mock

from src.vector_store import create_index, add_embeddings, VectorStore
from src.vector_search import search_index


def dummy_embedder(texts):
    return [[1.0, 0.0, 0.0] for _ in texts]


def make_store(dimension=3):
    return VectorStore(dimension, dummy_embedder)


def test_create_index():
    index = create_index(768)

    assert isinstance(index, faiss.IndexFlatIP)
    assert index.d == 768
    assert index.ntotal == 0


def test_add_embeddings():
    index = create_index(3)

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ]

    add_embeddings(index, embeddings)

    assert index.ntotal == 3


def test_embeddings_are_normalized():
    index = create_index(3)

    embeddings = [
        [3.0, 0.0, 0.0],
        [0.0, 4.0, 0.0]
    ]

    add_embeddings(index, embeddings)

    query = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    distances, indices = index.search(query, 2)

    assert np.isclose(distances[0][0], 1.0)
    assert np.isclose(distances[0][1], 0.0)


def test_search_returns_most_similar_embedding():
    index = create_index(3)

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ]

    add_embeddings(index, embeddings)

    distances, indices = search_index(
        index,
        query_embedding=[0.0, 5.0, 0.0],
        top_k=2
    )

    assert indices[0][0] == 1
    assert np.isclose(distances[0][0], 1.0)


def test_search_returns_correct_shapes():
    index = create_index(3)

    add_embeddings(index, [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])

    distances, indices = search_index(
        index,
        query_embedding=[1.0, 0.0, 0.0],
        top_k=2
    )

    assert distances.shape == (1, 2)
    assert indices.shape == (1, 2)


def test_add_multiple_embeddings():
    index = create_index(2)

    embeddings = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0]
    ]

    add_embeddings(index, embeddings)

    assert index.ntotal == 4


def test_vector_store_initialization():
    store = make_store()

    assert store.index.d == 3
    assert store.index.ntotal == 0
    assert store.metadata == []


def test_add_embeddings_and_metadata():
    store = make_store()

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ]

    metadata = [
        {"text": "Python is a programming language", "source": "python.txt"},
        {"text": "Neural networks learn patterns", "source": "ai.txt"}
    ]

    store.add(embeddings, metadata)

    assert store.index.ntotal == 2
    assert store.metadata == metadata


def test_add_multiple_batches():
    store = make_store()

    first_metadata = [
        {"text": "First chunk", "source": "first.txt"}
    ]

    second_metadata = [
        {"text": "Second chunk", "source": "second.txt"}
    ]

    store.add([[1.0, 0.0, 0.0]], first_metadata)
    store.add([[0.0, 1.0, 0.0]], second_metadata)

    assert store.index.ntotal == 2
    assert store.metadata == first_metadata + second_metadata


def test_add_mismatched_embeddings_and_metadata():
    store = make_store()

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ]

    metadata = [
        {"text": "Only one chunk", "source": "test.txt"}
    ]

    with pytest.raises(ValueError):
        store.add(embeddings, metadata)

    assert store.index.ntotal == 0
    assert store.metadata == []


def test_search_returns_matching_metadata_and_scores():
    store = make_store()

    metadata = [
        {"text": "X axis", "source": "x.txt"},
        {"text": "Y axis", "source": "y.txt"},
        {"text": "Z axis", "source": "z.txt"}
    ]

    store.add(
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        metadata=metadata
    )

    results = store.search(
        query_embedding=[0.8, 0.6, 0.0],
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["text"] == "X axis"
    assert results[0]["source"] == "x.txt"
    assert np.isclose(results[0]["score"], 0.8)
    assert results[1]["text"] == "Y axis"
    assert np.isclose(results[1]["score"], 0.6)


def test_search_with_top_k_larger_than_index():
    store = make_store()

    store.add(
        embeddings=[[1.0, 0.0, 0.0]],
        metadata=[{"text": "Python", "source": "python.txt"}]
    )

    results = store.search([1.0, 0.0, 0.0], top_k=5)

    assert len(results) == 1
    assert results[0]["text"] == "Python"


def test_search_empty_vector_store():
    store = make_store()

    results = store.search([1.0, 0.0, 0.0], top_k=3)

    assert results == []


def test_search_documents_embeds_query():
    mock_embedder = Mock(return_value=[[0.0, 1.0, 0.0]])
    store = VectorStore(3, mock_embedder)

    store.add(
        [[0.0, 1.0, 0.0]],
        [{"text": "Neural networks", "source": "ai.txt"}]
    )

    results = store.search_documents("How do neural networks work?", 1)

    mock_embedder.assert_called_once_with(["How do neural networks work?"])
    assert len(results) == 1
    assert results[0]["text"] == "Neural networks"
    assert np.isclose(results[0]["score"], 1.0)


def test_save_creates_both_files(tmp_path):
    store = make_store()

    store.add(
        [[1.0, 0.0, 0.0]],
        [{"text": "Python", "source": "python.txt"}]
    )

    index_path = str(tmp_path / "vectors.faiss")
    metadata_path = str(tmp_path / "metadata.json")

    store.save(index_path, metadata_path)

    assert (tmp_path / "vectors.faiss").exists()
    assert (tmp_path / "metadata.json").exists()


def test_load_restores_index_and_metadata(tmp_path):
    store = make_store()

    metadata = [
        {"text": "Python", "source": "python.txt"},
        {"text": "Neural networks", "source": "ai.txt"}
    ]

    store.add(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ],
        metadata
    )

    index_path = str(tmp_path / "vectors.faiss")
    metadata_path = str(tmp_path / "metadata.json")

    store.save(index_path, metadata_path)

    loaded_store = VectorStore.load(
        index_path, metadata_path, dummy_embedder
    )

    assert loaded_store.index.ntotal == 2
    assert loaded_store.index.d == 3
    assert loaded_store.metadata == metadata


def test_loaded_store_can_search(tmp_path):
    store = make_store()

    store.add(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ],
        [
            {"text": "Python", "source": "python.txt"},
            {"text": "AI", "source": "ai.txt"}
        ]
    )

    index_path = str(tmp_path / "vectors.faiss")
    metadata_path = str(tmp_path / "metadata.json")

    store.save(index_path, metadata_path)

    loaded_store = VectorStore.load(
        index_path, metadata_path, dummy_embedder
    )

    results = loaded_store.search([0.0, 1.0, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0]["text"] == "AI"
    assert results[0]["source"] == "ai.txt"
    assert np.isclose(results[0]["score"], 1.0)


def test_loaded_store_preserves_metadata_order(tmp_path):
    store = make_store()

    metadata = [
        {"text": "First", "source": "first.txt"},
        {"text": "Second", "source": "second.txt"},
        {"text": "Third", "source": "third.txt"}
    ]

    store.add(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        metadata
    )

    index_path = str(tmp_path / "vectors.faiss")
    metadata_path = str(tmp_path / "metadata.json")

    store.save(index_path, metadata_path)

    loaded_store = VectorStore.load(
        index_path, metadata_path, dummy_embedder
    )

    assert loaded_store.metadata == metadata
