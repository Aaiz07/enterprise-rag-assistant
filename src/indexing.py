
import hashlib
import json
import os
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .chunking import chunk_text
from .ingestion import ingest_document


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = BASE_DIR / "data" / "documents"
VECTOR_DIR = BASE_DIR / "vector_store"

EMBEDDINGS_PATH = VECTOR_DIR / "embeddings.npy"
METADATA_PATH = VECTOR_DIR / "metadata.json"
INDEX_PATH = VECTOR_DIR / "faiss.index"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def calculate_file_hash(file_path):
    """Calculate SHA-256 hash of a document."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def load_existing_store():
    """Load and validate the existing vector store."""

    required_files = [
        EMBEDDINGS_PATH,
        METADATA_PATH,
        INDEX_PATH
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required vector store file missing: {path}"
            )

    embeddings = np.load(EMBEDDINGS_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    index = faiss.read_index(str(INDEX_PATH))

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if len(embeddings) != len(metadata):
        raise ValueError("Embedding and metadata counts do not match.")

    if index.ntotal != len(metadata):
        raise ValueError("FAISS and metadata counts do not match.")

    if index.d != embeddings.shape[1]:
        raise ValueError("FAISS and embedding dimensions do not match.")

    return embeddings.astype("float32"), metadata


def save_store(embeddings, metadata):
    """Save the combined vector store using temporary files."""

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    temp_embeddings = VECTOR_DIR / "embeddings.tmp.npy"
    temp_metadata = VECTOR_DIR / "metadata.tmp.json"
    temp_index = VECTOR_DIR / "faiss.tmp.index"

    try:
        with open(temp_embeddings, "wb") as file:
            np.save(file, embeddings)

        with open(temp_metadata, "w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        faiss.write_index(index, str(temp_index))

        # Replace existing files only after all temporary files
        # have been created successfully.
        os.replace(temp_embeddings, EMBEDDINGS_PATH)
        os.replace(temp_metadata, METADATA_PATH)
        os.replace(temp_index, INDEX_PATH)

    finally:
        for path in [temp_embeddings, temp_metadata, temp_index]:
            if path.exists():
                path.unlink()

    print("Vector store saved successfully.")

    return index


# --------------------------------------------------
# Incremental indexing
# --------------------------------------------------

def index_new_documents():
    """Index only documents that are not already in FAISS."""

    if not DOCUMENT_DIR.exists():
        raise FileNotFoundError(
            f"Document directory not found: {DOCUMENT_DIR}"
        )

    embeddings, metadata = load_existing_store()

    print("\nExisting vector count:", len(embeddings))

    # Identify already indexed documents.
    indexed_hashes = {
        item["document_hash"]
        for item in metadata
        if item.get("document_hash")
    }

    # Backfill hashes for older metadata records where possible.
    # This helps preserve compatibility with the existing index.
    for item in metadata:
        if item.get("document_hash"):
            continue

        source = item.get("source")

        if source:
            existing_file = DOCUMENT_DIR / source

            if existing_file.is_file():
                file_hash = calculate_file_hash(existing_file)
                item["document_hash"] = file_hash
                indexed_hashes.add(file_hash)

    supported_extensions = {".pdf", ".docx", ".txt"}

    document_paths = sorted(
        path for path in DOCUMENT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_extensions
    )

    new_chunks = []

    for document_path in document_paths:

        file_hash = calculate_file_hash(document_path)

        if file_hash in indexed_hashes:
            print(
                f"Skipping already indexed document: "
                f"{document_path.name}"
            )
            continue

        print(f"\nProcessing new document: {document_path.name}")

        extracted_documents = ingest_document(document_path)

        document_chunks = []

        for extracted in extracted_documents:

            chunks = chunk_text(extracted["text"])

            for chunk in chunks:
                document_chunks.append({
                    "text": chunk,
                    "source": extracted["source"],
                    "page": extracted["page"]
                })

        if not document_chunks:
            print("No text found. Skipping document.")
            continue

        for chunk_index, chunk in enumerate(document_chunks):

            new_chunks.append({
                "chunk_id": len(metadata) + len(new_chunks),
                "document_chunk_index": chunk_index,
                "document_hash": file_hash,
                "document_id": file_hash,
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"]
            })

        indexed_hashes.add(file_hash)

        print(
            f"Generated {len(document_chunks)} new chunks."
        )

    if not new_chunks:

        print("\nNo new documents to index.")
        print("Existing knowledge base remains unchanged.")

        # Save metadata if legacy hashes were backfilled.
        save_store(embeddings, metadata)

        return {
            "new_documents": 0,
            "new_chunks": 0,
            "total_vectors": len(embeddings)
        }

    # Generate embeddings only for new chunks.
    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in new_chunks]

    print("Generating embeddings for new chunks...")

    new_embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype("float32")

    if new_embeddings.shape[1] != embeddings.shape[1]:
        raise ValueError(
            "New embedding dimensions do not match existing embeddings."
        )

    # Append vectors and metadata.
    combined_embeddings = np.concatenate(
        [embeddings, new_embeddings],
        axis=0
    )

    combined_metadata = metadata + new_chunks

    if len(combined_embeddings) != len(combined_metadata):
        raise ValueError(
            "Final embedding and metadata counts do not match."
        )

    # Save combined knowledge base.
    index = save_store(
        combined_embeddings,
        combined_metadata
    )

    print("\n" + "=" * 55)
    print("INCREMENTAL INDEXING REPORT")
    print("=" * 55)
    print("New chunks indexed:", len(new_chunks))
    print("Total vectors:", index.ntotal)
    print("Vector dimensions:", index.d)
    print("Metadata records:", len(combined_metadata))
    print("Index type:", type(index).__name__)
    print("=" * 55)

    return {
        "new_documents": len({
            chunk["document_hash"] for chunk in new_chunks
        }),
        "new_chunks": len(new_chunks),
        "total_vectors": index.ntotal
    }


if __name__ == "__main__":
    result = index_new_documents()
    print("\nFinal result:", result)
