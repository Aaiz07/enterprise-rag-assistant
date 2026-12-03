
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer

from chunking import process_documents


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def generate_embeddings(chunks):
    if not chunks:
        raise ValueError("No text chunks available for embedding.")

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings


def save_embeddings(chunks, embeddings):
    output_dir = Path("vector_store")
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "embeddings.npy", embeddings)

    with open(
        output_dir / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("\nEmbeddings and metadata saved successfully.")


if __name__ == "__main__":
    chunks = process_documents()

    embeddings = generate_embeddings(chunks)

    save_embeddings(chunks, embeddings)

    print("\nEMBEDDING REPORT")
    print("=" * 50)
    print(f"Total chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print(f"Data type: {embeddings.dtype}")
