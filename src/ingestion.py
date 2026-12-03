
from pathlib import Path
import pymupdf
from docx import Document


SUPPORTED_FORMATS = {".pdf", ".docx", ".txt"}


def extract_pdf(file_path):
    """Extract text from a PDF page by page."""
    pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "text": text,
                    "page": page_number
                })

    return pages


def extract_docx(file_path):
    """Extract text from a Word document."""
    document = Document(file_path)

    text = "\n".join(
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    return [{"text": text, "page": None}] if text else []


def extract_txt(file_path):
    """Extract text from a TXT file."""
    text = Path(file_path).read_text(
        encoding="utf-8",
        errors="replace"
    ).strip()

    return [{"text": text, "page": None}] if text else []


def ingest_document(file_path):
    """Extract text and preserve document metadata."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported file format: {extension}")

    if extension == ".pdf":
        extracted = extract_pdf(path)

    elif extension == ".docx":
        extracted = extract_docx(path)

    else:
        extracted = extract_txt(path)

    documents = []

    for item in extracted:
        documents.append({
            "text": item["text"],
            "source": path.name,
            "page": item["page"]
        })

    return documents


if __name__ == "__main__":

    documents_folder = Path("data/documents")

    if not documents_folder.exists():
        print("Documents folder not found!")
    else:
        for file_path in documents_folder.iterdir():

            if not file_path.is_file():
                continue

            try:
                results = ingest_document(file_path)

                print(f"\nFile: {file_path.name}")
                print(f"Extracted sections: {len(results)}")

                for result in results[:2]:
                    print("\nText preview:")
                    print(result["text"][:300])
                    print("-" * 50)

            except Exception as error:
                print(f"Error processing {file_path.name}: {error}")
