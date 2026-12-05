import numpy as np
import pytest
import faiss

from src.vector_store import create_index, add_embeddings, VectorStore
from src.search import search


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

    distances, indices = search(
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

    distances, indices = search(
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
    store = VectorStore(dimension=3)

    assert store.index.d == 3
    assert store.index.ntotal == 0
    assert store.metadata == []


def test_add_embeddings_and_metadata():
    store = VectorStore(dimension=3)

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
    store = VectorStore(dimension=3)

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
    store = VectorStore(dimension=3)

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