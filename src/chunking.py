
from pathlib import Path

# Support both package-based and direct execution
try:
    from .ingestion import ingest_document
except ImportError:
    from ingestion import ingest_document


def chunk_text(text, chunk_size=500, overlap=100):
    """
    Split text into overlapping chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    if not text or not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def process_documents(folder_path="data/documents"):
    """
    Read supported documents and generate metadata-rich chunks.

    Supported formats:
        PDF, DOCX, TXT
    """

    all_chunks = []
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, received: {folder}"
        )

    supported_extensions = {".pdf", ".docx", ".txt"}

    file_paths = sorted(
        file_path
        for file_path in folder.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in supported_extensions
    )

    if not file_paths:
        print("No supported documents found.")

    for file_path in file_paths:

        print(f"\nProcessing document: {file_path.name}")

        try:
            documents = ingest_document(file_path)

            document_chunk_count = 0

            for document in documents:

                text = document.get("text", "")

                chunks = chunk_text(text)

                for index, chunk in enumerate(chunks):

                    all_chunks.append({
                        "chunk_id": len(all_chunks),
                        "document_chunk_index": index,
                        "text": chunk,
                        "source": document.get(
                            "source",
                            file_path.name
                        ),
                        "page": document.get("page")
                    })

                    document_chunk_count += 1

            print(
                f"Successfully generated "
                f"{document_chunk_count} chunks."
            )

        except Exception as error:

            print(
                f"Error processing {file_path.name}: {error}"
            )

    return all_chunks


if __name__ == "__main__":

    chunks = process_documents()

    print("\n" + "=" * 60)
    print("DOCUMENT CHUNKING REPORT")
    print("=" * 60)

    print(f"Total chunks generated: {len(chunks)}")

    for chunk in chunks:

        print(f"\nChunk ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page']}")
        print(f"Text: {chunk['text']}")

        print("-" * 60)
