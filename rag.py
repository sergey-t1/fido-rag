"""Ask questions about the indexed documents from the terminal.

Every question is traced to logs/queries.jsonl (see query_log.py).
"""

import argparse
from dataclasses import dataclass, field

from citation_validation import check_citations
from generation import ANSWER_FORMATS, DEFAULT_ANSWER_FORMAT, generate_answer
import query_log
from retrieval import DEFAULT_MODE, SEARCH_MODES, TOP_K, load_retriever


@dataclass
class RagResult:
    results: list = field(default_factory=list)
    generation: object = None  # None when nothing was retrieved
    citations: dict | None = None


def answer(question, retriever, mode=DEFAULT_MODE, top_k=TOP_K, answer_format=DEFAULT_ANSWER_FORMAT,
           generate=generate_answer, log=query_log.append):
    """Retrieve, generate, check citations and trace one question."""
    results = []
    try:
        results = retriever.search(question, top_k=top_k, mode=mode)
        if not results:
            log(query_log.build_record(question, results, mode))
            return RagResult(results)
        generation = generate(question, results, answer_format=answer_format)
    except Exception as error:
        log(query_log.build_record(question, results, mode, error=error))
        raise
    citations = check_citations(generation.raw_answer, results)
    log(query_log.build_record(question, results, mode, generation=generation, citations=citations))
    return RagResult(results, generation, citations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=SEARCH_MODES, default=DEFAULT_MODE)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--answer-format", choices=ANSWER_FORMATS, default=DEFAULT_ANSWER_FORMAT)
    args = parser.parse_args(argv)

    retriever = load_retriever()
    print(f"RAG Assistant ready: {retriever.vectors.ntotal} chunks, {args.mode} search, top {args.top_k}.")
    print("Enter a question (type 'exit' to quit).")

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        outcome = answer(question, retriever, args.mode, args.top_k, args.answer_format)
        if outcome.generation is None:
            print("No relevant context found.")
            continue
        print("\nAnswer:")
        print(outcome.generation.answer)


if __name__ == "__main__":
    main()
