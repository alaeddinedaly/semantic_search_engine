from pathlib import Path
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


def create_metadata(file_path: Path, chunks: list[str]) -> list[dict]:
    metadata = []
    for chunk_id, chunk_text in enumerate(chunks) :
        metadata.append({
            "text": chunk_text,
            "chunk_id": chunk_id,
            "source": file_path.name
        })

    return metadata

def process_documents(folder_path: str) -> list[dict]:
    documents = index_documents(folder_path)
    metadata_entries = []
    for file_path, document_text in documents:
        chunks = chunk_document(document_text, 30, 0)
        file_metadata = create_metadata(file_path, chunks)
        metadata_entries.extend(file_metadata)
    return metadata_entries

def build_index(folder_path: str) -> VectorStore:
    metadata = process_documents(folder_path)
    chunks = [item["text"] for item in metadata]
    embeddings = embed_texts(chunks)
    vector_store = VectorStore(768, embed_texts)
    
    vector_store.add(embeddings, metadata)
    return vector_store