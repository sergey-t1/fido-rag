"""Evaluate retrieval against page-annotated cases in golden_set.json.

Metrics are averaged per annotated question. Hit Rate@K is the fraction of
questions with at least one relevant retrieved chunk. Precision@K is the
fraction of retrieved chunks matching both expected source and page. Recall@K
is the fraction of unique expected pages represented by at least one relevant
retrieved chunk. MRR@K is the mean reciprocal rank of the first relevant chunk.
Cases without expected pages are reported as not annotated and excluded from
all page-based metrics.
"""

import json
from pathlib import Path
import re


GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_set.json"


def load_golden_set(path=GOLDEN_SET_PATH):
    with Path(path).open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    test_cases = dataset.get("test_cases") if isinstance(dataset, dict) else dataset
    if not isinstance(test_cases, list):
        raise ValueError("Golden set must contain a list of test cases.")

    required_fields = {
        "id",
        "question",
        "expected_source",
        "expected_pages",
        "evaluation_status",
    }
    for position, test_case in enumerate(test_cases, start=1):
        if not isinstance(test_case, dict) or not required_fields.issubset(test_case):
            raise ValueError(f"Golden set case {position} is missing required fields.")
        if not isinstance(test_case["expected_pages"], list):
            raise ValueError(
                f"Golden set case {test_case['id']} expected_pages must be a list."
            )
    return test_cases


def score_case(test_case, results):
    expected_pages = set(test_case["expected_pages"])
    if not expected_pages:
        return {
            "test_case": test_case,
            "annotated": False,
            "retrieved": [],
            "relevant_chunk_count": None,
            "relevant_pages_found": set(),
            "hit": None,
            "precision": None,
            "recall": None,
            "reciprocal_rank": None,
        }

    expected_source = test_case["expected_source"]
    retrieved = []
    diagnostics = retrieval_diagnostics(results)
    relevant_chunk_count = 0
    relevant_pages_found = set()
    first_relevant_rank = None

    for rank, result in enumerate(results, start=1):
        chunk = result["chunk"]
        metadata = chunk.get("metadata", {})
        source = metadata.get("source")
        page = metadata.get("page")
        relevant = source == expected_source and page in expected_pages
        retrieved.append({
            "rank": rank,
            "source": source,
            "page": page,
            "score": result["score"],
            "chunk_id": chunk.get("id"),
            "token_count": metadata.get("token_count"),
            "text": chunk.get("text", ""),
            "relevant": relevant,
        })

        if relevant:
            relevant_chunk_count += 1
            relevant_pages_found.add(page)
            if first_relevant_rank is None:
                first_relevant_rank = rank

    return {
        "test_case": test_case,
        "annotated": True,
        "retrieved": retrieved,
        "retrieval_diagnostics": diagnostics,
        "relevant_chunk_count": relevant_chunk_count,
        "relevant_pages_found": relevant_pages_found,
        "hit": first_relevant_rank is not None,
        "precision": relevant_chunk_count / len(retrieved) if retrieved else 0.0,
        "recall": len(relevant_pages_found) / len(expected_pages),
        "reciprocal_rank": 1 / first_relevant_rank if first_relevant_rank else 0.0,
    }


def retrieval_diagnostics(results):
    """Summarize result count, unique source/pages, and exact text duplicates."""
    source_pages = set()
    normalized_texts = []

    for result in results:
        chunk = result["chunk"]
        metadata = chunk.get("metadata", {})
        source_pages.add((metadata.get("source"), metadata.get("page")))
        text = chunk.get("text", "")
        normalized_texts.append(re.sub(r"\s+", " ", text.strip()).casefold())

    return {
        "retrieved_chunk_count": len(results),
        "unique_source_page_count": len(source_pages),
        "has_exact_duplicate_text": len(normalized_texts) != len(set(normalized_texts)),
    }


def evaluate_cases(test_cases, index, chunks, search_fn, top_k):
    evaluations = []
    for test_case in test_cases:
        if not test_case["expected_pages"]:
            evaluations.append(score_case(test_case, []))
            continue

        results = search_fn(test_case["question"], index, chunks, top_k=top_k)
        evaluations.append(score_case(test_case, results))
    return evaluations


def aggregate_metrics(evaluations):
    annotated = [evaluation for evaluation in evaluations if evaluation["annotated"]]
    if not annotated:
        return {
            "evaluated_questions": 0,
            "unannotated_questions": len(evaluations),
            "hit_rate": None,
            "precision": None,
            "recall": None,
            "mrr": None,
        }

    count = len(annotated)
    return {
        "evaluated_questions": count,
        "unannotated_questions": len(evaluations) - count,
        "hit_rate": sum(evaluation["hit"] for evaluation in annotated) / count,
        "precision": sum(evaluation["precision"] for evaluation in annotated) / count,
        "recall": sum(evaluation["recall"] for evaluation in annotated) / count,
        "mrr": sum(evaluation["reciprocal_rank"] for evaluation in annotated) / count,
    }


def print_report(evaluations, metrics, top_k):
    for evaluation in evaluations:
        test_case = evaluation["test_case"]
        expected_pages = test_case["expected_pages"]
        print(f"\n{'=' * 72}")
        print(f"Question ID: {test_case['id']}")
        print(f"Question: {test_case['question']}")
        print(f"Expected source: {test_case['expected_source']}")
        print(f"Expected pages: {', '.join(map(str, expected_pages)) if expected_pages else 'Not annotated'}")
        print(f"Evaluation status: {test_case['evaluation_status']}")

        if not evaluation["annotated"]:
            print("Retrieved: Not run (page annotation required)")
            print("Relevant result found: Not assessed")
            print("Reciprocal rank: Not assessed")
            continue

        diagnostics = evaluation["retrieval_diagnostics"]
        print(f"Retrieved chunk count: {diagnostics['retrieved_chunk_count']}")
        print(
            "Unique source/page combinations: "
            f"{diagnostics['unique_source_page_count']}"
        )
        print(
            "Identical normalized chunk text found: "
            f"{'Yes' if diagnostics['has_exact_duplicate_text'] else 'No'}"
        )
        print("Retrieved results:")
        if evaluation["retrieved"]:
            for item in evaluation["retrieved"]:
                print(
                    f"  Rank {item['rank']}: source={item['source']}, "
                    f"page={item['page']}, score={item['score']:.6f}"
                )
                print(f"    Chunk ID: {item['chunk_id'] or 'N/A'}")
                token_count = item["token_count"]
                print(f"    Token count: {token_count if token_count is not None else 'N/A'}")
                print("    Full chunk text:")
                print(item["text"])
        else:
            print("  No chunks retrieved")
        print(f"Relevant result found: {'Yes' if evaluation['hit'] else 'No'}")
        print(f"Reciprocal rank: {evaluation['reciprocal_rank']:.6f}")

    print(f"\n{'=' * 72}\nAggregate retrieval metrics (K={top_k})")
    print(
        "Hit Rate@K: fraction of annotated questions with at least one relevant chunk."
    )
    print("Precision@K: relevant retrieved chunks divided by all retrieved chunks.")
    print(
        "Recall@K: unique expected pages retrieved divided by unique expected pages."
    )
    print("MRR@K: mean reciprocal rank of the first relevant retrieved chunk.")
    print("Unannotated cases are excluded from all page-based aggregate metrics.")
    print(f"Page-annotated questions evaluated: {metrics['evaluated_questions']}")
    print(f"Unannotated questions skipped: {metrics['unannotated_questions']}")

    for label, key in (
        ("Hit Rate@K", "hit_rate"),
        ("Precision@K", "precision"),
        ("Recall@K", "recall"),
    ):
        value = metrics[key]
        print(f"{label}: {'N/A' if value is None else f'{value:.2%}'}")
    value = metrics["mrr"]
    print(f"MRR@K: {'N/A' if value is None else f'{value:.4f}'}")


def main():
    # Import lazily so unit tests do not require FAISS or an Ollama connection.
    from retrieval import TOP_K, load_index, search

    index, chunks = load_index()
    test_cases = load_golden_set()
    evaluations = evaluate_cases(test_cases, index, chunks, search, top_k=TOP_K)
    metrics = aggregate_metrics(evaluations)
    print_report(evaluations, metrics, top_k=TOP_K)


if __name__ == "__main__":
    main()
