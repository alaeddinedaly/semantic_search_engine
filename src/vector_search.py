import faiss
import numpy as np


def search_index(
    index: faiss.Index,
    query_embedding: list[float],
    top_k: int
):
    validate_top_k(top_k)
    
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    
    query_vector = np.asarray(query_embedding, dtype=np.float32)

    if query_vector.size == 0:
        raise ValueError("Query embedding cannot be empty")

    if not np.all(np.isfinite(query_vector)):
        raise ValueError("Query embedding must contain only finite values")

    if query_vector.size != index.d:
        raise ValueError(
            f"Query embedding dimension ({query_vector.size}) "
            f"does not match index dimension ({index.d})"
        )

    if np.linalg.norm(query_vector) == 0:
        raise ValueError("Query embedding cannot be a zero vector")
        
    query_vector = query_vector.reshape(1, -1)
    faiss.normalize_L2(query_vector)

    distances, indices = index.search(query_vector, top_k)

    return distances, indices

def validate_top_k(top_k: int) -> None:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")