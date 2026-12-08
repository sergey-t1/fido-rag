import json
from pathlib import Path

import faiss
import numpy as np
import requests

from chunker import create_chunks
from ingest import load_documents


OLLAMA_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text"
BATCH_SIZE = 32

INDEX_DIR = Path("storage")
INDEX_DIR.mkdir(exist_ok=True)


def generate_embeddings(texts):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": EMBEDDING_MODEL,
            "input": texts
        },
        timeout=120
    )
    response.raise_for_status()

    return response.json()["embeddings"]


def build_index(chunks):
    all_embeddings = []

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]

        embeddings = generate_embeddings(texts)
        all_embeddings.extend(embeddings)

        print(
            f"Embedded {min(start + len(batch), len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    vectors = np.array(all_embeddings, dtype="float32")

    # Normalize vectors so inner product equals cosine similarity.
    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    faiss.write_index(index, str(INDEX_DIR / "index.faiss"))

    with open(INDEX_DIR / "chunks.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print("\nIndex successfully built!")
    print(f"Vectors: {index.ntotal}")
    print(f"Dimensions: {dimension}")


if __name__ == "__main__":
    documents = load_documents()
    chunks = create_chunks(documents)

    if not chunks:
        raise ValueError("No chunks found. Check your PDF documents.")

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")

    build_index(chunks)
