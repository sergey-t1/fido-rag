"""Retrieval over the FAISS index: dense, keyword (BM25) or hybrid search.

The index directory holds three files written by build_index.py:
index.faiss (normalised chunk embeddings), chunks.json (chunk text and
metadata) and index_meta.json (how the embeddings were made). Queries are
embedded the same way as the documents, so the manifest is the single place
that says whether task prefixes are used.
"""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys

import numpy as np

from keyword_search import BM25Index
from ollama_api import OLLAMA_URL


EMBED_URL = f"{OLLAMA_URL}/api/embed"
EMBEDDING_MODEL = "nomic-embed-text"
# nomic-embed-text is trained with task prefixes. Documents and queries must
# use matching prefixes; without them the model works in an untrained mode.
TASK_PREFIXES = {"document": "search_document: ", "query": "search_query: "}

INDEX_DIR = Path("storage")
INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "index_meta.json"

# Chosen by the judged comparison of 2026-12-16 (PROJECT_PROGRESS.md, decision 21).
TOP_K = 5
SEARCH_MODES = ("vector", "keyword", "hybrid")
DEFAULT_MODE = "hybrid"
# Hybrid search fuses this many candidates from each method.
HYBRID_CANDIDATES = 20
# Standard reciprocal rank fusion constant; damps the weight of the top ranks.
RRF_K = 60


def embed_texts(texts, kind, task_prefixes=True, post=None, model=EMBEDDING_MODEL):
    """Embed texts as "document" or "query" and return L2-normalised float32 rows."""
    if kind not in TASK_PREFIXES:
        raise ValueError(f"kind must be one of {sorted(TASK_PREFIXES)}, not {kind!r}")
    if post is None:
        import requests

        post = requests.post
    prefix = TASK_PREFIXES[kind] if task_prefixes else ""
    response = post(
        EMBED_URL,
        json={"model": model, "input": [prefix + text for text in texts]},
        timeout=120,
    )
    response.raise_for_status()
    vectors = np.array(response.json()["embeddings"], dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    # Normalised vectors make inner product equal to cosine similarity.
    return vectors / norms


def reciprocal_rank_fusion(rankings, k=RRF_K):
    """Fuse ranked lists of positions into (position, score) pairs, best first."""
    scores = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] = scores.get(position, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def check_manifest(manifest, chunk_count, dimension):
    """Refuse an index whose embeddings do not match the code or the chunk file."""
    model = manifest.get("embedding_model")
    if model != EMBEDDING_MODEL:
        raise ValueError(
            f"Index was built with {model!r}, but queries use {EMBEDDING_MODEL!r}. "
            "Rebuild it with python build_index.py."
        )
    expected_count = manifest.get("chunk_count")
    if expected_count is not None and expected_count != chunk_count:
        raise ValueError(
            f"index_meta.json lists {expected_count} chunks, chunks.json has {chunk_count}."
        )
    expected_dimension = manifest.get("dimension")
    if expected_dimension is not None and expected_dimension != dimension:
        raise ValueError(
            f"index_meta.json lists dimension {expected_dimension}, the index has {dimension}."
        )


def read_manifest(index_dir):
    path = Path(index_dir) / MANIFEST_FILE
    if not path.exists():
        print(
            f"Warning: {path} not found. This index predates task prefixes, so queries "
            "are embedded without them. Rebuild with python build_index.py.",
            file=sys.stderr,
        )
        return {"embedding_model": EMBEDDING_MODEL, "task_prefixes": False, "legacy": True}
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Retriever:
    """Search one index by dense vectors, BM25 keywords or both."""

    vectors: object  # faiss index: .search(matrix, k), .d, .ntotal
    chunks: list
    manifest: dict
    embed: object = embed_texts
    keyword_index: BM25Index = field(init=False, repr=False)

    def __post_init__(self):
        if self.vectors.ntotal != len(self.chunks):
            raise ValueError(
                f"Index contains {self.vectors.ntotal} vectors, "
                f"but chunks.json contains {len(self.chunks)} chunks."
            )
        check_manifest(self.manifest, len(self.chunks), self.vectors.d)
        self.keyword_index = BM25Index([chunk["text"] for chunk in self.chunks])

    @property
    def task_prefixes(self):
        return bool(self.manifest.get("task_prefixes"))

    def vector_ranking(self, query, k):
        vector = self.embed([query], "query", task_prefixes=self.task_prefixes)
        if vector.shape[1] != self.vectors.d:
            raise ValueError(
                f"Embedding dimension mismatch: query={vector.shape[1]}, index={self.vectors.d}"
            )
        scores, positions = self.vectors.search(vector, min(k, self.vectors.ntotal))
        return [
            (int(position), float(score))
            for score, position in zip(scores[0], positions[0])
            if position != -1
        ]

    def keyword_ranking(self, query, k):
        return self.keyword_index.top(query, k)

    def search(self, query, top_k=TOP_K, mode=DEFAULT_MODE):
        """Return [{"score", "chunk"}] best first; the score's meaning depends on the mode."""
        if mode == "vector":
            ranked = self.vector_ranking(query, top_k)
        elif mode == "keyword":
            ranked = self.keyword_ranking(query, top_k)
        elif mode == "hybrid":
            depth = max(HYBRID_CANDIDATES, top_k)
            ranked = reciprocal_rank_fusion([
                [position for position, _ in self.vector_ranking(query, depth)],
                [position for position, _ in self.keyword_ranking(query, depth)],
            ])[:top_k]
        else:
            raise ValueError(f"mode must be one of {SEARCH_MODES}, not {mode!r}")
        return [{"score": score, "chunk": self.chunks[position]} for position, score in ranked]


def load_retriever(index_dir=INDEX_DIR, embed=embed_texts):
    index_dir = Path(index_dir)
    index_path = index_dir / INDEX_FILE
    chunks_path = index_dir / CHUNKS_FILE
    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Index files not found in {index_dir}. Run python build_index.py first."
        )

    import faiss

    vectors = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    return Retriever(vectors, chunks, read_manifest(index_dir), embed=embed)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search the index interactively.")
    parser.add_argument("--mode", choices=SEARCH_MODES, default=DEFAULT_MODE)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    args = parser.parse_args(argv)

    retriever = load_retriever(args.index_dir)
    print(f"Index loaded: {retriever.vectors.ntotal} vectors, dimension {retriever.vectors.d}")
    print(f"Mode: {args.mode}, task prefixes: {'on' if retriever.task_prefixes else 'off'}")
    print("\nEnter a question (type 'exit' to quit).")

    while True:
        query = input("\nQuestion: ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            break
        if not query:
            continue

        results = retriever.search(query, top_k=args.top_k, mode=args.mode)
        print(f"\nFound {len(results)} results:")
        for rank, result in enumerate(results, start=1):
            chunk = result["chunk"]
            metadata = chunk["metadata"]
            print("\n" + "=" * 60)
            print(f"Rank: {rank}")
            print(f"Score: {result['score']:.4f}")
            print(f"Source: {metadata['source']}")
            print(f"Page: {metadata['page']}")
            print(f"Chunk ID: {chunk['id']}")
            print(f"Text:\n{chunk['text']}")


if __name__ == "__main__":
    main()
