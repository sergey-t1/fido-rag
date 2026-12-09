import json
from pathlib import Path

import faiss
import numpy as np


OLLAMA_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text"
TOP_K = 3

INDEX_DIR = Path("storage")


def generate_embedding(text):
    import requests

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": EMBEDDING_MODEL,
            "input": text,
        },
        timeout=120,
    )
    response.raise_for_status()

    embedding = response.json()["embeddings"][0]
    return np.array([embedding], dtype="float32")


def load_index():
    index_path = INDEX_DIR / "index.faiss"
    chunks_path = INDEX_DIR / "chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            "Index files not found. Run python build_index.py first."
        )

    index = faiss.read_index(str(index_path))

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            f"Index contains {index.ntotal} vectors, "
            f"but chunks.json contains {len(chunks)} chunks."
        )

    return index, chunks


def search(query, index, chunks, top_k=TOP_K):
    query_vector = generate_embedding(query)

    if query_vector.shape[1] != index.d:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"query={query_vector.shape[1]}, index={index.d}"
        )

    faiss.normalize_L2(query_vector)

    k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vector, k)

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index == -1:
            continue

        chunk = chunks[int(chunk_index)]

        results.append({
            "score": float(score),
            "chunk": chunk,
        })

    return results


def main():
    index, chunks = load_index()

    print(f"Index loaded: {index.ntotal} vectors")
    print(f"Embedding dimensions: {index.d}")
    print("\nEnter a question (type 'exit' to quit).")

    while True:
        query = input("\nQuestion: ").strip()

        if query.lower() in {"exit", "quit", "q"}:
            break

        if not query:
            continue

        results = search(query, index, chunks)

        print(f"\nFound {len(results)} results:")

        for rank, result in enumerate(results, start=1):
            chunk = result["chunk"]
            metadata = chunk["metadata"]

            print("\n" + "=" * 60)
            print(f"Rank: {rank}")
            print(f"Similarity score: {result['score']:.4f}")
            print(f"Source: {metadata['source']}")
            print(f"Page: {metadata['page']}")
            print(f"Chunk ID: {chunk['id']}")
            print(f"Text:\n{chunk['text']}")


if __name__ == "__main__":
    main()
