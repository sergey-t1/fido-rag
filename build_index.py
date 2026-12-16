"""Chunk the PDFs in data/, embed the chunks and write the search index."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from chunker import CHUNK_OVERLAP, CHUNK_SIZE, create_chunks
from ingest import load_documents
from retrieval import (
    CHUNKS_FILE,
    EMBEDDING_MODEL,
    INDEX_DIR,
    INDEX_FILE,
    MANIFEST_FILE,
    embed_texts,
)


BATCH_SIZE = 32


def embed_chunks(chunks, task_prefixes=True, embed=embed_texts, progress=print):
    """Embed chunk texts in batches; returns one normalised row per chunk."""
    import numpy as np

    batches = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        batches.append(embed([chunk["text"] for chunk in batch], "document", task_prefixes=task_prefixes))
        progress(f"Embedded {start + len(batch)}/{len(chunks)} chunks")
    return np.vstack(batches)


def build_manifest(chunks, dimension, task_prefixes, now=None):
    """Describe how the index was made, so queries can be embedded the same way."""
    now = now or datetime.now(timezone.utc)
    return {
        "embedding_model": EMBEDDING_MODEL,
        "task_prefixes": task_prefixes,
        "dimension": dimension,
        "chunk_count": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "built_at": now.isoformat(timespec="seconds"),
    }


def write_index(vectors, chunks, manifest, index_dir=INDEX_DIR):
    import faiss

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(index_dir / INDEX_FILE))
    (index_dir / CHUNKS_FILE).write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    (index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument(
        "--no-prefixes",
        action="store_true",
        help="embed without nomic task prefixes (the pre-2026-12-16 index, for comparison)",
    )
    args = parser.parse_args(argv)

    documents = load_documents()
    chunks = create_chunks(documents)
    if not chunks:
        raise ValueError("No chunks found. Check your PDF documents.")
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")

    task_prefixes = not args.no_prefixes
    vectors = embed_chunks(chunks, task_prefixes=task_prefixes)
    manifest = build_manifest(chunks, vectors.shape[1], task_prefixes)
    index = write_index(vectors, chunks, manifest, args.index_dir)

    print(f"\nIndex written to {args.index_dir}")
    print(f"Vectors: {index.ntotal}, dimensions: {vectors.shape[1]}, task prefixes: {'on' if task_prefixes else 'off'}")


if __name__ == "__main__":
    main()
