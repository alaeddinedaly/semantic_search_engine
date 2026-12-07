
import numpy as np
import pytest
import faiss
import json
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

def test_add_embeddings_rejects_one_dimensional_input():
    index = faiss.IndexFlatIP(3)

    with pytest.raises(ValueError, match="2D"):
        add_embeddings(index, [1.0, 2.0, 3.0])


def test_add_embeddings_rejects_wrong_dimensions():
    index = faiss.IndexFlatIP(3)

    embeddings = [
        [0.1, 0.2],
        [0.3, 0.4]
    ]

    with pytest.raises(ValueError, match="dimension"):
        add_embeddings(index, embeddings)

@pytest.mark.parametrize("invalid_value", [
    float("nan"),
    float("inf"),
    float("-inf")
])
def test_add_embeddings_rejects_non_finite_values(invalid_value):
    index = faiss.IndexFlatIP(3)

    embeddings = [[invalid_value, 0.2, 0.3]]

    with pytest.raises(ValueError, match="finite"):
        add_embeddings(index, embeddings)

def test_add_embeddings_rejects_zero_vectors():
    index = faiss.IndexFlatIP(3)

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.0, 0.0, 0.0]
    ]

    with pytest.raises(ValueError, match="zero vectors"):
        add_embeddings(index, embeddings)

def test_add_embeddings_handles_empty_batch():
    index = faiss.IndexFlatIP(3)

    add_embeddings(index, [])

    assert index.ntotal == 0


def test_add_embeddings_rejects_boolean_values():
    index = faiss.IndexFlatIP(3)

    embeddings = [[True, False, True]]

    with pytest.raises(ValueError, match="boolean"):
        add_embeddings(index, embeddings)

    assert index.ntotal == 0


def test_add_embeddings_does_not_modify_index_on_invalid_batch():
    index = faiss.IndexFlatIP(3)

    # Add one valid embedding first.
    add_embeddings(index, [[0.1, 0.2, 0.3]])

    original_count = index.ntotal

    # Try adding an invalid batch.
    invalid_embeddings = [
        [0.4, 0.5, 0.6],
        [float("nan"), 0.2, 0.3]
    ]

    with pytest.raises(ValueError, match="finite"):
        add_embeddings(index, invalid_embeddings)

    assert index.ntotal == original_count


def test_add_does_not_modify_metadata_when_embeddings_are_invalid():
    store = VectorStore(3, Mock())

    existing_metadata = {
        "text": "Existing document",
        "chunk_id": 0
    }

    store.add(
        [[0.1, 0.2, 0.3]],
        [existing_metadata]
    )

    invalid_embeddings = [
        [0.4, 0.5, 0.6],
        [float("nan"), 0.2, 0.3]
    ]

    new_metadata = [
        {"text": "Valid chunk"},
        {"text": "Invalid chunk"}
    ]

    with pytest.raises(ValueError, match="finite"):
        store.add(invalid_embeddings, new_metadata)

    assert len(store.metadata) == 1
    assert store.metadata == [existing_metadata]
    assert store.index.ntotal == 1

@pytest.mark.parametrize("query", [
    "",
    "   ",
    None,
    123
])
def test_search_documents_rejects_invalid_query(query):
    store = VectorStore(3, Mock())

    with pytest.raises(ValueError, match="non-empty"):
        store.search_documents(query, top_k=5)


def test_search_documents_rejects_empty_embedding_response():
    embedder = Mock(return_value=[])
    store = VectorStore(3, embedder)

    with pytest.raises(ValueError, match="no embeddings"):
        store.search_documents("Python programming", top_k=5)

def test_search_documents_rejects_multiple_embeddings():
    embedder = Mock(return_value=[
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ])
    store = VectorStore(3, embedder)

    with pytest.raises(ValueError, match="exactly one"):
        store.search_documents("Python programming", top_k=5)


def test_search_rejects_inconsistent_metadata():
    store = VectorStore(3, lambda texts: [])

    store.add(
        [[1.0, 0.0, 0.0]],
        [{"text": "Example document"}]
    )

    store.metadata.clear()

    with pytest.raises(RuntimeError, match="Vector index and metadata are inconsistent"):
        store.search([1.0, 0.0, 0.0], 1)

def test_load_restores_index_and_metadata(tmp_path):
    store = VectorStore(3, lambda texts: [])
    store.add(
        [[1.0, 0.0, 0.0]],
        [{"text": "Example", "source": "example.txt"}]
    )

    index_path = tmp_path / "index.faiss"
    metadata_path = tmp_path / "metadata.json"

    store.save(str(index_path), str(metadata_path))

    loaded = VectorStore.load(
        str(index_path),
        str(metadata_path),
        lambda texts: []
    )

    assert loaded.index.ntotal == 1
    assert loaded.metadata == store.metadata
    assert loaded.index.d == 3

def test_load_rejects_mismatched_metadata(tmp_path):
    store = VectorStore(3, lambda texts: [])
    store.add(
        [[1.0, 0.0, 0.0]],
        [{"text": "Example"}]
    )

    index_path = tmp_path / "index.faiss"
    metadata_path = tmp_path / "metadata.json"

    store.save(str(index_path), str(metadata_path))
    metadata_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="Index and metadata sizes do not match"):
        VectorStore.load(
            str(index_path),
            str(metadata_path),
            lambda texts: []
        )

@pytest.mark.parametrize("dimension", [0, -1, -100])
def test_vector_store_rejects_non_positive_dimension(dimension):
    with pytest.raises(ValueError, match="positive integer"):
        VectorStore(dimension, dummy_embedder)


@pytest.mark.parametrize("dimension", [True, False, 3.5, "768"])
def test_vector_store_rejects_invalid_dimension_type(dimension):
    with pytest.raises(ValueError, match="positive integer"):
        VectorStore(dimension, dummy_embedder)

def test_search_documents_validates_top_k_before_embedding():
    embedder = Mock()
    store = VectorStore(3, embedder)

    with pytest.raises(ValueError, match="positive integer"):
        store.search_documents("Python programming", 0)

    embedder.assert_not_called()


def test_save_writes_metadata_correctly(tmp_path):
    store = make_store()
    metadata = [{"text": "Python", "source": "python.txt"}]
    store.add([[1.0, 0.0, 0.0]], metadata)

    index_path = tmp_path / "index.faiss"
    metadata_path = tmp_path / "metadata.json"

    store.save(str(index_path), str(metadata_path))

    with open(metadata_path, encoding="utf-8") as file:
        assert json.load(file) == metadata

def test_save_removes_temporary_metadata_file(tmp_path):
    store = make_store()
    store.add([[1.0, 0.0, 0.0]], [{"text": "Python"}])

    metadata_path = tmp_path / "metadata.json"

    store.save(str(tmp_path / "index.faiss"), str(metadata_path))

    assert not (tmp_path / "metadata.json.tmp").exists()

def test_save_preserves_existing_metadata_on_write_failure(tmp_path, monkeypatch):
    store = make_store()
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text('[{"text": "Old data"}]', encoding="utf-8")

    def failing_dump(*args, **kwargs):
        raise OSError("Simulated write failure")

    monkeypatch.setattr("src.vector_store.json.dump", failing_dump)

    with pytest.raises(OSError, match="Simulated write failure"):
        store.save(str(tmp_path / "index.faiss"), str(metadata_path))

    assert json.loads(metadata_path.read_text(encoding="utf-8")) == [
        {"text": "Old data"}
    ]
    assert not (tmp_path / "metadata.json.tmp").exists()


def test_save_and_load_preserves_search_results(tmp_path):
    embedder = Mock(return_value=[[1.0, 0.0, 0.0]])

    store = VectorStore(3, embedder)

    metadata = [
        {"text": "Python programming", "source": "python.txt"},
        {"text": "Cooking coffee", "source": "coffee.txt"}
    ]

    store.add(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ],
        metadata
    )

    index_path = tmp_path / "vectors.faiss"
    metadata_path = tmp_path / "metadata.json"

    store.save(str(index_path), str(metadata_path))

    loaded_store = VectorStore.load(
        str(index_path),
        str(metadata_path),
        embedder
    )

    results = loaded_store.search(
        [1.0, 0.0, 0.0],
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["text"] == "Python programming"
    assert results[0]["source"] == "python.txt"
    assert results[0]["score"] == pytest.approx(1.0)


def test_load_raises_error_for_corrupted_metadata(tmp_path):
    index = create_index(3)
    add_embeddings(index, [[1.0, 0.0, 0.0]])

    index_path = tmp_path / "vectors.faiss"
    metadata_path = tmp_path / "metadata.json"

    faiss.write_index(index, str(index_path))
    metadata_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        VectorStore.load(
            str(index_path),
            str(metadata_path),
            Mock()
        )

@pytest.mark.parametrize("invalid_metadata", [
    "null",
    '"invalid"',
    "[1, 2, 3]",
    '[{"text": "valid"}, null]'
])
def test_load_rejects_invalid_metadata_structure(
    tmp_path, invalid_metadata
):
    index = create_index(3)
    add_embeddings(index, [[1.0, 0.0, 0.0]])

    index_path = tmp_path / "vectors.faiss"
    metadata_path = tmp_path / "metadata.json"

    faiss.write_index(index, str(index_path))
    metadata_path.write_text(invalid_metadata, encoding="utf-8")

    with pytest.raises(ValueError, match="metadata"):
        VectorStore.load(str(index_path), str(metadata_path), Mock())

def test_load_rejects_metadata_count_mismatch(tmp_path):
    index = create_index(3)
    add_embeddings(index, [[1.0, 0.0, 0.0]])

    index_path = tmp_path / "vectors.faiss"
    metadata_path = tmp_path / "metadata.json"

    faiss.write_index(index, str(index_path))

    metadata_path.write_text(
        '[{"text": "Python"}, {"text": "Java"}]',
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="sizes do not match"):
        VectorStore.load(str(index_path), str(metadata_path), Mock())


def test_search_filters_results_below_min_score():
    store = VectorStore(3, Mock())

    store.metadata = [
        {"text": "Relevant result", "source": "a.txt"},
        {"text": "Weak result", "source": "b.txt"}
    ]

    store.index.add(np.array([
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0]
    ], dtype=np.float32))

    results = store.search(
        [1.0, 0.0, 0.0],
        top_k=2,
        min_score=0.9
    )

    assert len(results) == 1
    assert results[0]["text"] == "Relevant result"


def test_search_keeps_result_equal_to_min_score():
    store = VectorStore(3, Mock())

    store.metadata = [
        {"text": "Boundary result", "source": "a.txt"}
    ]

    store.index.add(np.array([
        [1.0, 0.0, 0.0]
    ], dtype=np.float32))

    results = store.search(
        [1.0, 0.0, 0.0],
        top_k=1,
        min_score=1.0
    )

    assert len(results) == 1
    assert results[0]["score"] == pytest.approx(1.0)


def test_search_documents_passes_min_score_to_search(monkeypatch):
    embedder = Mock(return_value=[[1.0, 0.0, 0.0]])
    store = VectorStore(3, embedder)

    mock_search = Mock(return_value=[])
    monkeypatch.setattr(store, "search", mock_search)

    store.search_documents(
        "laptop return policy",
        top_k=5,
        min_score=0.75
    )

    mock_search.assert_called_once_with(
        [1.0, 0.0, 0.0],
        5,
        0.75
    )
