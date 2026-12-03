
from pathlib import Path
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

VECTOR_DIR = Path("vector_store")
EMBEDDINGS_PATH = VECTOR_DIR / "embeddings.npy"
METADATA_PATH = VECTOR_DIR / "metadata.json"
INDEX_PATH = VECTOR_DIR / "faiss.index"


def load_data():
    """Load embeddings and their corresponding metadata."""

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError("embeddings.npy not found.")

    if not METADATA_PATH.exists():
        raise FileNotFoundError("metadata.json not found.")

    embeddings = np.load(EMBEDDINGS_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if len(embeddings) != len(metadata):
        raise ValueError("Embedding and metadata counts do not match.")

    if len(embeddings) == 0:
        raise ValueError("No embeddings available.")

    return embeddings.astype("float32"), metadata


def build_faiss_index(embeddings):
    """Build a FAISS index using cosine similarity."""

    dimension = embeddings.shape[1]

    # Inner product on normalized vectors = cosine similarity.
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


def save_index(index):
    """Save the FAISS index to disk."""

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))

    print(f"FAISS index saved: {INDEX_PATH}")


def load_index():
    """Load an existing FAISS index."""

    if not INDEX_PATH.exists():
        raise FileNotFoundError("FAISS index not found.")

    return faiss.read_index(str(INDEX_PATH))


def search_documents(query, top_k=3):
    """Find the most relevant document chunks for a query."""

    embeddings, metadata = load_data()
    index = load_index()

    model = SentenceTransformer(MODEL_NAME)

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    top_k = min(top_k, len(metadata))

    scores, indices = index.search(query_vector, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        results.append({
            "score": float(score),
            "text": metadata[idx]["text"],
            "source": metadata[idx]["source"],
            "page": metadata[idx]["page"]
        })

    return results


if __name__ == "__main__":
    embeddings, metadata = load_data()

    print("Building FAISS index...")

    index = build_faiss_index(embeddings)
    save_index(index)

    print("\nFAISS INDEX REPORT")
    print("=" * 50)
    print(f"Total vectors: {index.ntotal}")
    print(f"Vector dimensions: {index.d}")
    print(f"Index type: {type(index).__name__}")

    question = "Who approves planned leave?"

    print(f"\nTest query: {question}")

    results = search_documents(question, top_k=3)

    print("\nSEARCH RESULTS")
    print("=" * 50)

    for result in results:
        print(f"Similarity score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Text: {result['text']}")
        print("-" * 50)
