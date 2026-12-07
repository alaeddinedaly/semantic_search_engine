from src.pipeline import load_store
from src.vector_store import VectorStore

INDEX_PATH = "data/processed/vectors.faiss"
METADATA_PATH = "data/processed/metadata.json"
TOP_K = 5
MIN_SCORE = 0.50

def main() -> None:
    vector_store = load_store(INDEX_PATH, METADATA_PATH)

    query = input("What are you looking for? ")

    results = search(vector_store, query, TOP_K, MIN_SCORE)

    display_results(results)


def search(
    vector_store: VectorStore,
    query: str,
    top_k: int,
    min_score: float = 0.0
) -> list[dict]:
    return vector_store.search_documents(query, top_k, min_score)

def display_results(results: list[dict]) -> None:

    if not results:
        print("No results found.")
        return

    for item in results:
        print(f"\nSource: {item['source']}")
        print(f"Chunk ID: {item['chunk_id']}")
        print(f"Score: {item['score']:.4f}")
        print(f"Text: {item['text']}")
        print("-" * 50)

if __name__ == "__main__":
    main()