"""Append one JSON line per answered question, for tracing what the assistant did.

Each record holds the question, the retrieval settings and the retrieved chunk
ids, pages and scores, the generation settings, token counts, latency, the
citation check and the answer. Chunk text is not stored: the log points at the
index instead of copying the source documents. The log lives in logs/, which
git ignores.
"""

from datetime import datetime, timezone
import json
from pathlib import Path


LOG_PATH = Path("logs") / "queries.jsonl"


def build_record(question, results, mode, generation=None, citations=None, error=None, now=None):
    """JSON-ready trace of one question; `generation` and `citations` may be None on failure."""
    now = now or datetime.now(timezone.utc)
    record = {
        "timestamp": now.isoformat(timespec="seconds"),
        "question": question,
        "retrieval": {
            "mode": mode,
            "chunks": [
                {
                    "chunk_id": result["chunk"].get("id"),
                    "source": result["chunk"].get("metadata", {}).get("source"),
                    "page": result["chunk"].get("metadata", {}).get("page"),
                    "score": result["score"],
                }
                for result in results
            ],
        },
    }
    if generation is not None:
        record["generation"] = {
            "model": generation.model,
            "options": generation.options,
            "answer_format": getattr(generation, "answer_format", "text"),
            "prompt_tokens": generation.prompt_tokens,
            "completion_tokens": generation.completion_tokens,
            "duration_ms": generation.duration_ms,
            "done_reason": generation.done_reason,
            "format_error": getattr(generation, "format_error", None),
            "answer": generation.answer,
        }
    if citations is not None:
        record["citations"] = {
            "status": citations["status"],
            "cited_pages": [list(pair) for pair in citations["cited_pages"]],
            "invalid_references": citations["invalid_references"],
        }
    if error is not None:
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def append(record, path=LOG_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
