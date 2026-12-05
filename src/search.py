import faiss
import numpy as np

def search_index(
    index: faiss.Index,
    query_embedding: list[float],
    top_k: int
):
    query_vector = np.asarray(query_embedding, dtype = np.float32)
    query_vector = query_vector.reshape(1, -1)
    faiss.normalize_L2(query_vector)
    distances, indices = index.search(query_vector, top_k)

    return distances, indices