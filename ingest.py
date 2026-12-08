from pathlib import Path
from pypdf import PdfReader

DATA_DIR = Path("data")


def load_documents():
    documents = []

    for pdf_path in DATA_DIR.glob("*.pdf"):
        reader = PdfReader(pdf_path)

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number
                    }
                })

    return documents


if __name__ == "__main__":
    documents = load_documents()

    print(f"Loaded {len(documents)} pages")

    for document in documents:
        metadata = document["metadata"]
        print(
            f"\nSource: {metadata['source']} "
            f"| Page: {metadata['page']}"
        )
        print(document["text"][:300])
