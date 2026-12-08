# Semantic Search Engine

A local semantic search engine built with Python, FAISS, and sentence embeddings. It retrieves relevant document chunks based on meaning rather than exact keyword matches.

## Features

- **Semantic retrieval:** Find relevant content using natural-language queries.
- **Document chunking:** Split text documents into smaller chunks for retrieval.
- **Batch embeddings:** Generate embeddings for multiple chunks in a single API request.
- **Vector similarity search:** Use FAISS with normalized vectors and inner-product similarity (equivalent to cosine similarity).
- **Persistent storage:** Save and reload FAISS indexes and their associated metadata.
- **Incremental indexing:** Detect modified, new, unchanged, and deleted documents using SHA-256 content hashes.
- **Vector reuse:** Preserve embeddings for unchanged documents instead of recomputing them.
- **Automated testing:** Unit and integration tests using pytest.

## Architecture

The application is organized into separate components:

```text
Documents
    |
    v
Document Loader
    |
    v
Text Chunker
    |
    v
Embedding Model (LM Studio)
    |
    v
FAISS Vector Index  <---->  Metadata
    |
    v
Similarity Search
    |
    v
Ranked Results
```

### Main components

| Module               | Responsibility                                         |
| -------------------- | ------------------------------------------------------ |
| `document_loader.py` | Reads text documents                                   |
| `chunker.py`         | Splits documents into chunks                           |
| `embedder.py`        | Generates embeddings through the OpenAI-compatible API |
| `vector_search.py`   | Validates queries and performs FAISS searches          |
| `vector_store.py`    | Manages vectors, metadata, persistence, and retrieval  |
| `indexer.py`         | Builds indexes and performs incremental updates        |
| `pipeline.py`        | Coordinates indexing and persistence                   |
| `main.py`            | Provides the command-line interface                    |

## Technology Stack

- Python
- FAISS (`faiss-cpu`)
- NumPy
- OpenAI Python SDK
- LM Studio
- Nomic Embed Text v1.5
- pytest

## How It Works

### 1. Document processing

Text files are loaded and divided into chunks. Each chunk is associated with metadata, including its source filename, chunk ID, and document hash.

### 2. Embedding generation

The Nomic Embed Text v1.5 model generates 768-dimensional embeddings through LM Studio's local OpenAI-compatible API.

Document embeddings are generated in batches and stored for future searches.

### 3. Vector indexing

FAISS uses `IndexFlatIP` to perform exact nearest-neighbor searches.

Vectors are L2-normalized before insertion and querying. This makes inner-product similarity equivalent to cosine similarity.

### 4. Incremental indexing

The engine calculates SHA-256 hashes to detect document changes.

- Unchanged documents reuse their existing vectors.
- Modified documents are reprocessed and re-embedded.
- New documents are embedded and indexed.
- Deleted documents are removed from the rebuilt index.

Only modified and new document chunks require new embeddings.

### 5. Search

A natural-language query is embedded using the same model. FAISS retrieves the nearest vectors, and the application returns their corresponding metadata and similarity scores.

## Requirements

- Python 3.14 (tested)
- LM Studio
- Nomic Embed Text v1.5 embedding model
- Dependencies listed in `requirements.txt`

## Installation

Clone the repository:

```bash
git clone https://github.com/alaeddinedaly/semantic_search_engine.git
cd semantic_search_engine
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Embedding Model Setup

1. Install and launch LM Studio.
2. Download `nomic-ai/nomic-embed-text-v1.5`.
3. Load the model.
4. Start the local server on port `1234`.

The application connects to:

```text
http://localhost:1234/v1
```

The embedding model identifier used by the application is:

```text
text-embedding-nomic-embed-text-v1.5
```

## Usage

The application provides four commands:

```bash
python -m src.main
```

| Command  | Description                              |
| -------- | ---------------------------------------- |
| `build`  | Creates a new index from all documents   |
| `update` | Incrementally updates the existing index |
| `search` | Searches indexed documents               |
| `exit`   | Exits the application                    |

Place `.txt` documents inside `data/documents/`.

Run `build` the first time. Use `update` after adding, modifying, or deleting documents.

## Testing

Run the test suite:

```bash
python -m pytest
```

The project includes unit and integration tests covering document loading, chunking, embedding behavior, vector operations, persistence, indexing, incremental updates, and command-line behavior.

## Current Limitations

- Supports plain `.txt` documents.
- Uses fixed-size word-based chunking.
- Uses exact FAISS search (`IndexFlatIP`), which scans the indexed vectors and may become expensive at large scale.
- Embeddings are generated locally through LM Studio.
- Incremental updates rebuild the FAISS index while reusing unchanged vectors.
- Search relevance depends on the embedding model, chunking strategy, and similarity threshold.

## Future Improvements

- Support PDF and other document formats.
- Implement tokenizer-aware or sentence-aware chunking.
- Benchmark approximate nearest-neighbor indexes for larger datasets.
- Add retrieval evaluation metrics and benchmark datasets.
- Improve metadata and document version management.

## License

Add a license before distributing or accepting contributions.
