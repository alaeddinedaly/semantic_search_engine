import faiss
import json
import numpy as np

from src.search import search_index

def create_index(d: int) -> faiss.Index:
    return faiss.IndexFlatIP(d)


def add_embeddings(index: faiss.Index, embeddings: list[list[float]]) -> None:
    float_array = np.asarray(embeddings, dtype = np.float32)
    faiss.normalize_L2(float_array)
    index.add(float_array)


class VectorStore: 
    def __init__(self, dimension: int):
        self.index = create_index(dimension)
        self.metadata = []

    def add(
            self,
            embeddings: list[list[float]],
            metadata: list[dict]
    ) -> None:
        if len(embeddings) != len(metadata): 
            raise ValueError("Number of embeddings and metadata entries must match")

        add_embeddings(self.index, embeddings)
        self.metadata.extend(metadata)

    def search(
            self,
            query_embedding: list[float],
            top_k: int
    ) -> list[dict]:
        results = []
        distances, indices = search_index(self.index, query_embedding, top_k)
        for i in range(len(indices[0])):
            vector_index = int(indices[0][i])
            if vector_index == -1:
                continue
            metadata = self.metadata[vector_index]
            score = float(distances[0][i])
            results.append({**metadata, "score": score})

        return results

    def save(self, index_path: str, metadata_path: str) -> None:
        faiss.write_index(self.index, index_path)

        with open(metadata_path, "w", encoding = "utf-8") as file:
            json.dump(self.metadata, file)

    @classmethod
    def load(cls, index_path: str, metadata_path: str):
        index = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding = "utf-8") as file:
            metadata = json.load(file)

        store = cls(index.d)
        store.index = index
        store.metadata = metadata

        return store