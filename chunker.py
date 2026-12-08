from tiktoken import get_encoding
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingest import load_documents


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

encoding = get_encoding("cl100k_base")


def count_tokens(text):
    return len(encoding.encode(text))


def create_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for document in documents:
        text_chunks = splitter.split_text(document["text"])

        for index, chunk_text in enumerate(text_chunks):
            source = document["metadata"]["source"]
            page = document["metadata"]["page"]

            chunks.append({
                "id": f"{source}_p{page}_c{index}",
                "text": chunk_text,
                "metadata": {
                    **document["metadata"],
                    "chunk_index": index,
                    "token_count": count_tokens(chunk_text),
                },
            })

    return chunks


if __name__ == "__main__":
    documents = load_documents()
    chunks = create_chunks(documents)

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")

    for chunk in chunks:
        print("\n" + "=" * 50)
        print(f"ID: {chunk['id']}")
        print(f"Metadata: {chunk['metadata']}")
        print(f"Text: {chunk['text']}")
