from src.indexer import build_index, update_index
from src.vector_store import VectorStore
from src.embedder import embed_texts


def build_and_save(
    folder_path: str,
    index_path: str,
    metadata_path: str
) -> None:
    vector_store = build_index(folder_path)
    vector_store.save(index_path, metadata_path)

def load_store(
    index_path: str,
    metadata_path: str,
) -> VectorStore:
    return VectorStore.load(index_path, metadata_path, embed_texts)


def update_and_save(
    folder_path: str,
    index_path: str,
    metadata_path: str
) -> None:
    vector_store = load_store(index_path, metadata_path)
    updated_store = update_index(folder_path, vector_store)
    updated_store.save(index_path, metadata_path)