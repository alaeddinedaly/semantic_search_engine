from pathlib import Path
import hashlib
from src.chunker import chunk_document
from src.document_loader import load_document
from src.vector_store import VectorStore
from src.embedder import embed_texts

def index_documents(folder_path: str) -> list[tuple[Path, str]]:
    folder = Path(folder_path)
    files = sorted(folder.glob("*.txt"))

    documents = []
    for file in files:
        if file.is_file() :
            document = load_document(file)
            if document is None:
                continue
            documents.append((file, document))

    return documents


def create_metadata(
    file_path: Path,
    chunks: list[str],
    document_hash: str
) -> list[dict]:
    return [
        {
            "text": chunk_text,
            "chunk_id": chunk_id,
            "source": file_path.name,
            "document_hash": document_hash
        }
        for chunk_id, chunk_text in enumerate(chunks)
    ]

def process_documents(folder_path: str) -> list[dict]:
    documents = index_documents(folder_path)
    metadata_entries = []
    for file_path, document_text in documents:
        chunks = chunk_document(document_text, 30, 0)
        document_hash = hash_document(document_text)
        file_metadata = create_metadata(file_path, chunks, document_hash)
        metadata_entries.extend(file_metadata)
    return metadata_entries

def build_index(folder_path: str) -> VectorStore:
    metadata = process_documents(folder_path)
    chunks = [item["text"] for item in metadata]
    embeddings = embed_texts(chunks)
    vector_store = VectorStore(768, embed_texts)
    
    vector_store.add(embeddings, metadata)
    return vector_store


def hash_document(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_changed_documents(
    documents: list[tuple[Path, str]],
    existing_metadata: list[dict]
) -> list[tuple[Path, str]]:
    existing_hashes = {
        item["source"]: item["document_hash"]
        for item in existing_metadata
    }

    changed = []

    for file_path, content in documents:
        current_hash = hash_document(content)

        if existing_hashes.get(file_path.name) != current_hash:
            changed.append((file_path, content))

    return changed


def get_deleted_documents(
    documents: list[tuple[Path, str]],
    existing_metadata: list[dict]
) -> set[str]:
    current_sources = {
        file_path.name for file_path, _ in documents
    }

    existing_sources = {
        item["source"] for item in existing_metadata
    }

    return existing_sources - current_sources


def update_index(folder_path: str, existing_store: VectorStore) -> VectorStore:
    documents = index_documents(folder_path)

    existing_by_source = {}
    for i, metadata in enumerate(existing_store.metadata):
        existing_by_source.setdefault(metadata["source"], []).append(
            (i, metadata)
        )

    parts = []
    changed_chunks = []

    for file_path, content in documents:
        document_hash = hash_document(content)
        old_chunks = existing_by_source.get(file_path.name, [])

        if (
            old_chunks
            and old_chunks[0][1]["document_hash"] == document_hash
        ):
            parts.append(("cached", old_chunks))
        else:
            chunks = chunk_document(content, 30, 0)
            metadata = create_metadata(file_path, chunks, document_hash)

            start = len(changed_chunks)
            changed_chunks.extend(chunks)
            parts.append(("new", (start, len(chunks), metadata)))

    changed_embeddings = (
        existing_store.embedder(changed_chunks)
        if changed_chunks
        else []
    )

    embeddings = []
    metadata_entries = []

    for kind, data in parts:
        if kind == "cached":
            for vector_index, metadata in data:
                embeddings.append(
                    existing_store.index.reconstruct(vector_index)
                )
                metadata_entries.append(metadata)
        else:
            start, count, metadata = data
            embeddings.extend(changed_embeddings[start:start + count])
            metadata_entries.extend(metadata)

    updated_store = VectorStore(
        existing_store.index.d,
        existing_store.embedder
    )
    updated_store.add(embeddings, metadata_entries)

    return updated_store