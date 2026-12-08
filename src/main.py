from src.pipeline import load_store, build_and_save, update_and_save

INDEX_PATH = "data/processed/vectors.faiss"
METADATA_PATH = "data/processed/metadata.json"
DOCUMENTS_PATH = "data/documents"

TOP_K = 5
MIN_SCORE = 0.50


def main() -> None:
    while True:
        command = input("\nCommand (search/build/update/exit): ").strip().lower()

        if command == "exit":
            break

        elif command == "build":
            build_and_save(
                DOCUMENTS_PATH,
                INDEX_PATH,
                METADATA_PATH
            )
            print("Index built successfully.")

        elif command == "update":
            update_and_save(
                DOCUMENTS_PATH,
                INDEX_PATH,
                METADATA_PATH
            )
            print("Index updated successfully.")

        elif command == "search":
            vector_store = load_store(INDEX_PATH, METADATA_PATH)
            query = input("What are you looking for? ")
            results = search(vector_store, query, TOP_K, MIN_SCORE)
            display_results(results)

        else:
            print("Unknown command.")


def search(vector_store, query, top_k, min_score=0.0):
    return vector_store.search_documents(query, top_k, min_score)


def display_results(results):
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