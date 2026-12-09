"""Run generation Golden Set cases and report answers for manual quality review."""

import json
from pathlib import Path

from citation_validation import is_abstention, validate_citations


GOLDEN_SET_PATH = Path(__file__).resolve().parent / "generation_golden_set.json"


def load_generation_golden_set(path=GOLDEN_SET_PATH):
    with Path(path).open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    cases = dataset.get("test_cases") if isinstance(dataset, dict) else dataset
    if not isinstance(cases, list):
        raise ValueError("Generation Golden Set must contain a list of test cases.")

    required = {
        "id", "question", "expected_facts", "expected_source",
        "expected_pages", "answerable",
    }
    for position, case in enumerate(cases, start=1):
        if not isinstance(case, dict) or not required.issubset(case):
            raise ValueError(f"Generation case {position} is missing required fields.")
        if not isinstance(case["expected_facts"], list):
            raise ValueError(f"Generation case {case.get('id')} expected_facts must be a list.")
        if not isinstance(case["expected_pages"], list):
            raise ValueError(f"Generation case {case.get('id')} expected_pages must be a list.")
        if not isinstance(case["answerable"], bool):
            raise ValueError(f"Generation case {case.get('id')} answerable must be boolean.")
    return cases


def evaluate_cases(test_cases, index, chunks, search_fn, generate_fn, top_k):
    evaluations = []
    for case in test_cases:
        results = search_fn(case["question"], index, chunks, top_k=top_k)
        generation = generate_fn(case["question"], results)
        answer = generation.answer
        citations = validate_citations(answer, results)
        abstained = is_abstention(answer)
        evaluations.append({
            "test_case": case,
            "retrieved": results,
            "answer": answer,
            "generation": generation,
            "abstained": abstained,
            "abstention_match": abstained == (not case["answerable"]),
            "citation_validation": citations,
        })
    return evaluations


def _format_options(options):
    return ", ".join(f"{key}={value}" for key, value in sorted(options.items()))


def _print_generation_details(generation):
    if generation.raw_answer.strip() != generation.answer.strip():
        print("Raw model output (before citation rendering):")
        print(generation.raw_answer)
    print(
        f"Tokens: prompt={generation.prompt_tokens}, "
        f"completion={generation.completion_tokens}, "
        f"done_reason={generation.done_reason}"
    )
    if generation.duration_ms is not None:
        print(f"Latency: {generation.duration_ms:.0f} ms")
    if generation.context_limit_reached:
        print("WARNING: prompt filled the context window; context may have been truncated.")


def print_report(evaluations, top_k):
    print(f"Generation Evaluation (retrieval K={top_k})")
    if evaluations:
        generation = evaluations[0]["generation"]
        print(f"Model: {generation.model} ({_format_options(generation.options)})")
    print("Factual correctness and completeness require manual review.")
    print("Citation validation checks traceability only; it does not prove correctness.")
    print("Fallback citations list retrieved sources; they do not establish claim-level support.")
    print("Abstention matching is a phrase-based signal, not a semantic correctness score.")

    for evaluation in evaluations:
        case = evaluation["test_case"]
        citation_result = evaluation["citation_validation"]
        print("\n" + "=" * 72)
        print(f"Question ID: {case['id']}")
        print(f"Answerable: {'Yes' if case['answerable'] else 'No'}")
        print(f"Abstention detected: {'Yes' if evaluation['abstained'] else 'No'}")
        print(f"Expected abstention behavior matched: {'Yes' if evaluation['abstention_match'] else 'No'}")
        print(f"Question: {case['question']}")
        print("Expected facts for manual review:")
        for fact in case["expected_facts"]:
            print(f"- {fact}")
        expected_source = case.get("expected_source")
        expected_pages = case.get("expected_pages", [])
        if expected_source:
            print(f"Expected source: {expected_source}")
        if expected_pages:
            print(f"Expected pages: {', '.join(map(str, expected_pages))}")

        print(f"Retrieved chunks: {len(evaluation['retrieved'])}")
        for rank, result in enumerate(evaluation["retrieved"], start=1):
            chunk = result["chunk"]
            metadata = chunk["metadata"]
            print(
                f"  Rank {rank}: {metadata.get('source')} / "
                f"page {metadata.get('page')} (score={result.get('score', 0.0):.6f})"
            )
            print(f"    {chunk.get('text', '')}")

        print("Generated answer:")
        print(evaluation["answer"])
        _print_generation_details(evaluation["generation"])
        print("Citation validation:")
        if not citation_result["required"]:
            print("- Status: Not required (model abstained)")
        else:
            print(f"- Status: {'Passed' if citation_result['passed'] else 'Failed'}")
        print(f"- Missing citations: {'Yes' if citation_result['missing'] else 'No'}")
        print(f"- Malformed citations: {'Yes' if citation_result['malformed'] else 'No'}")
        if citation_result["citations"]:
            for citation in citation_result["citations"]:
                status = "present in retrieved context" if citation["supported"] else "NOT in retrieved context"
                print(f"- {citation['source']} / page {citation['page']}: {status}")
        else:
            print("- No source/page citations parsed.")
        if citation_result["invalid_references"]:
            print(f"- Invalid chunk references: {citation_result['invalid_references']}")
        if citation_result["unsupported"]:
            print("- Unsupported citations are listed above.")


def main():
    # Import runtime dependencies lazily so unit tests do not require FAISS or Ollama.
    from generation import generate_answer
    from rag import TOP_K
    from retrieval import load_index, search

    index, chunks = load_index()
    cases = load_generation_golden_set()
    evaluations = evaluate_cases(
        cases,
        index=index,
        chunks=chunks,
        search_fn=search,
        generate_fn=generate_answer,
        top_k=TOP_K,
    )
    print_report(evaluations, top_k=TOP_K)


if __name__ == "__main__":
    main()
