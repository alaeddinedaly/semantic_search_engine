import faiss
import json
import numpy as np
from src.vector_search import search_index, validate_top_k
from typing import Callable
from pathlib import Path

Embedder = Callable[[list[str]], list[list[float]]]


def create_index(d: int) -> faiss.Index:
    return faiss.IndexFlatIP(d)


def add_embeddings(index: faiss.Index, embeddings: list[list[float]]) -> None:
    raw_array = np.asarray(embeddings)

    if np.issubdtype(raw_array.dtype, np.bool_):
        raise ValueError("Embeddings cannot contain boolean values")

    float_array = raw_array.astype(np.float32)

    if float_array.size == 0:
        return

    if float_array.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")

    if float_array.shape[1] != index.d:
        raise ValueError(
            f"Embedding dimension ({float_array.shape[1]}) "
            f"does not match index dimension ({index.d})"
        )

    if not np.all(np.isfinite(float_array)):
        raise ValueError("Embeddings must contain only finite values")   

    if np.any(np.linalg.norm(float_array, axis=1) == 0):
        raise ValueError("Embeddings cannot contain zero vectors")

    faiss.normalize_L2(float_array)
    index.add(float_array)


class VectorStore: 
    def __init__(self, dimension: int, embedder: Embedder):
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
            raise ValueError("Dimension must be a positive integer")
        self.index = create_index(dimension)
        self.metadata = []
        self.embedder = embedder

    def add(
            self,
            embeddings: list[list[float]],
            metadata: list[dict]
    ) -> None:
        if len(embeddings) != len(metadata): 
            raise ValueError("Number of embeddings and metadata entries must match")
        if not embeddings:
            return
        add_embeddings(self.index, embeddings)
        self.metadata.extend(metadata)

    def search_documents(self, query: str, top_k: int, min_score: float = 0.0) -> list[dict]:

        validate_top_k(top_k)
        
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        
        query_embedding = self.embedder([query])
        
        if not query_embedding:
            raise ValueError("Embedder returned no embeddings")

        if len(query_embedding) != 1:
            raise ValueError("Embedder must return exactly one embedding for a query")
        
        return self.search(query_embedding[0], top_k, min_score)
    
    def search(
            self,
            query_embedding: list[float],
            top_k: int,
            min_score: float = 0.0
    ) -> list[dict]:
        results = []
        distances, indices = search_index(self.index, query_embedding, top_k)
        for i in range(len(indices[0])):
            vector_index = int(indices[0][i])

            if vector_index == -1:
                continue

            if vector_index >= len(self.metadata):
                raise RuntimeError("Vector index and metadata are inconsistent")
            metadata = self.metadata[vector_index]
            score = float(distances[0][i])

            if score < min_score:
                continue

            results.append({**metadata, "score": score})

        return results

    def save(self, index_path: str, metadata_path: str) -> None:
        faiss.write_index(self.index, index_path)

        metadata_path = Path(metadata_path)
        temp_path = metadata_path.with_suffix(
            metadata_path.suffix + ".tmp"
        )

        try:
            with open(temp_path, "w", encoding="utf-8") as file:
                json.dump(self.metadata, file)

            temp_path.replace(metadata_path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

    @classmethod
    def load(cls, index_path: str, metadata_path: str, embedder: Embedder) -> VectorStore:
        index = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding = "utf-8") as file:
            metadata = json.load(file)

        if not isinstance(metadata, list):
            raise ValueError("Invalid metadata: expected a list")

        if not all(isinstance(item, dict) for item in metadata):
            raise ValueError("Invalid metadata: every entry must be a dictionary")

        if len(metadata) != index.ntotal:
            raise ValueError("Index and metadata sizes do not match")

        if len(metadata) != index.ntotal:
            raise ValueError("Index and metadata sizes do not match")

        store = cls(index.d, embedder)
        store.index = index
        store.metadata = metadata

        return store