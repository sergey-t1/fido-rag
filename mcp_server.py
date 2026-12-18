"""MCP server that gives AI agents cited search and answers over the indexed documents.

Tools:
- search_documentation: hybrid search; returns chunks with source, page and score.
- answer_question: the full RAG pipeline; returns an answer with page citations,
  or the abstention message when the documents do not cover the question.

Run over stdio (the default transport for local MCP clients):

    python mcp_server.py

Both tools run locally: Ollama serves the models and nothing leaves the machine.
Every answer_question call is traced to logs/queries.jsonl like the CLI.
"""

import os
from pathlib import Path

from citation_validation import is_abstention
from generation import generate_answer, serving_generate
import rag
from retrieval import DEFAULT_MODE, TOP_K, load_retriever


SERVER_NAME = "fido-rag"
SERVER_VERSION = "1.0.0"
MAX_TOP_K = 10
INSTRUCTIONS = (
    "Search and answer questions over the indexed technical documentation. "
    "Prefer answer_question for a direct answer with page citations; use search_documentation "
    "to read the source passages yourself. Answers come only from the documents; when they do "
    "not cover a question, answer_question says so instead of guessing."
)


def _clean_question(text):
    text = (text or "").strip()
    if not text:
        raise ValueError("The question must not be empty.")
    return text


def search_passages(retriever, query, top_k=TOP_K, mode=DEFAULT_MODE):
    """Return the best chunks for `query`, best first, with their source and page."""
    query = _clean_question(query)
    top_k = max(1, min(int(top_k), MAX_TOP_K))
    return [
        {
            "rank": rank,
            "source": result["chunk"]["metadata"].get("source"),
            "page": result["chunk"]["metadata"].get("page"),
            "chunk_id": result["chunk"].get("id"),
            "score": round(float(result["score"]), 6),
            "text": result["chunk"]["text"],
        }
        for rank, result in enumerate(retriever.search(query, top_k=top_k, mode=mode), start=1)
    ]


def grounded_answer(retriever, question, generate=generate_answer, log=None):
    """Answer from the documents; returns the answer, the cited pages and the check status."""
    question = _clean_question(question)
    kwargs = {"generate": generate} if log is None else {"generate": generate, "log": log}
    outcome = rag.answer(question, retriever, **kwargs)
    if outcome.generation is None:
        return {"answer": None, "abstained": True, "citation_status": "no_context", "sources": []}
    return {
        "answer": outcome.generation.answer,
        "abstained": is_abstention(outcome.generation.raw_answer),
        "citation_status": outcome.citations["status"],
        "sources": [{"source": source, "page": page} for source, page in outcome.citations["cited_pages"]],
    }


def build_server(retriever, generate=generate_answer):
    """Register the tools on an MCP server (MCP Python SDK 2.x) bound to `retriever` and `generate`."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(SERVER_NAME, version=SERVER_VERSION, instructions=INSTRUCTIONS)

    @server.tool()
    def search_documentation(query: str, top_k: int = TOP_K) -> list[dict]:
        """Find passages in the documentation. Returns up to top_k (1-10) chunks with source file,
        page number, relevance score and text, best match first."""
        return search_passages(retriever, query, top_k)

    @server.tool()
    def answer_question(question: str) -> dict:
        """Answer a question using only the documentation. Returns the answer with page citations,
        whether the assistant declined (documents do not cover the question), the citation check
        status and the cited pages."""
        return grounded_answer(retriever, question, generate=generate)

    return server


def main():
    # MCP clients start servers from their own working directory; the index and logs
    # are relative to the repository.
    os.chdir(Path(__file__).resolve().parent)
    build_server(load_retriever(), generate=serving_generate()).run(transport="stdio")


if __name__ == "__main__":
    main()
