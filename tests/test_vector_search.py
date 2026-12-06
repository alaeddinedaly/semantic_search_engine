
import pytest
import faiss

from src.vector_search import search_index


@pytest.mark.parametrize("top_k", [0, -1, -10, True, 1.5, "2"])
def test_search_index_rejects_invalid_top_k(top_k):
    index = faiss.IndexFlatIP(3)

    with pytest.raises(ValueError):
        search_index(index, [1.0, 0.0, 0.0], top_k)


@pytest.mark.parametrize("query_embedding", [
    [1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0]
])
def test_search_index_rejects_wrong_embedding_dimension(query_embedding):
    index = faiss.IndexFlatIP(3)

    with pytest.raises(ValueError, match="dimension"):
        search_index(index, query_embedding, 1)


def test_search_index_rejects_empty_embedding():
    index = faiss.IndexFlatIP(3)

    with pytest.raises(ValueError, match="cannot be empty"):
        search_index(index, [], 1)



@pytest.mark.parametrize("query_embedding", [
    [float("nan"), 0.0, 0.0],
    [float("inf"), 0.0, 0.0],
    [float("-inf"), 0.0, 0.0]
])
def test_search_index_rejects_non_finite_embeddings(query_embedding):
    index = faiss.IndexFlatIP(3)

    with pytest.raises(ValueError, match="finite"):
        search_index(index, query_embedding, 1)


def test_search_index_rejects_zero_vector():
    index = faiss.IndexFlatIP(3)

    with pytest.raises(ValueError, match="zero vector"):
        search_index(index, [0.0, 0.0, 0.0], 1)