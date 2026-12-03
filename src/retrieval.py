
from pathlib import Path
import json

import faiss
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "vector_store"

INDEX_PATH = VECTOR_DIR / "faiss.index"
METADATA_PATH = VECTOR_DIR / "metadata.json"


class RetrievalEngine:

    def __init__(self):
        """Load embedding model and vector store."""

        print("Loading retrieval engine...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.index = None
        self.metadata = []

        self.reload()

        print("Retrieval engine loaded successfully.")

    def reload(self):
        """
        Refresh FAISS index and metadata
        without reloading the embedding model.
        """

        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_PATH}"
            )

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {METADATA_PATH}"
            )

        new_index = faiss.read_index(str(INDEX_PATH))

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            new_metadata = json.load(file)

        if not isinstance(new_metadata, list):
            raise ValueError(
                "Metadata must contain a JSON list."
            )

        if new_index.ntotal != len(new_metadata):
            raise ValueError(
                "FAISS index and metadata counts do not match."
            )

        expected_dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        if new_index.d != expected_dimension:
            raise ValueError(
                "FAISS index dimension does not match "
                "the embedding model."
            )

        # Update only after validation succeeds.
        self.index = new_index
        self.metadata = new_metadata

        print(
            f"Retrieval store refreshed. "
            f"Vectors: {self.index.ntotal}"
        )

        return {
            "total_vectors": self.index.ntotal,
            "dimensions": self.index.d
        }

    def search(self, query, top_k=3):
        """Retrieve relevant document chunks."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        # Keep consistent references during a search.
        current_index = self.index
        current_metadata = self.metadata

        if current_index is None:
            raise RuntimeError(
                "Retrieval index has not been loaded."
            )

        if current_index.ntotal == 0:
            return []

        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        if query_vector.shape[1] != current_index.d:
            raise ValueError(
                "Query and index dimensions do not match."
            )

        number_of_results = min(
            top_k,
            current_index.ntotal
        )

        scores, indices = current_index.search(
            query_vector,
            number_of_results
        )

        results = []

        for score, index_position in zip(
            scores[0],
            indices[0]
        ):

            if index_position == -1:
                continue

            document = current_metadata[index_position]

            results.append({
                "score": float(score),
                "text": document["text"],
                "source": document["source"],
                "page": document.get("page")
            })

        return results


if __name__ == "__main__":

    engine = RetrievalEngine()

    test_questions = [
        "Who approves planned leave?",
        "What should employees do before taking leave?",
        "How should unplanned absences be reported?"
    ]

    for question in test_questions:

        print("\n" + "=" * 60)
        print(f"QUESTION: {question}")
        print("=" * 60)

        results = engine.search(question, top_k=3)

        for result in results:

            print(f"\nSimilarity: {result['score']:.4f}")
            print(f"Source: {result['source']}")
            print(f"Page: {result['page']}")
            print(f"Retrieved text:\n{result['text']}")
