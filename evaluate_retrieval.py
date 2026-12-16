"""Evaluate retrieval alone against the expected pages of the golden set.

No generation or judge is involved, so a full comparison of search modes takes
seconds. Each annotated case (an answerable question with expected pages) is
searched once at the largest K and scored for every requested K:

- Hit Rate@K: share of cases with at least one chunk from an expected page.
- Recall@K: share of a case's expected pages that appear, averaged per case.
- MRR@K: mean reciprocal rank of the first chunk from an expected page.
- Precision@K: share of retrieved chunks that come from an expected page.
- Unique pages@K: distinct pages among the K chunks (overlapping chunks of one
  page take more than one slot).
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
GOLDEN_SET_PATH = ROOT / "generation_golden_set.json"
RESULTS_DIR = ROOT / "eval_results"
DEFAULT_KS = (1, 3, 5, 10)
METRICS = ("hit_rate", "recall", "mrr", "precision", "unique_pages")


def load_golden_set(path=GOLDEN_SET_PATH):
    with Path(path).open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    test_cases = dataset.get("test_cases") if isinstance(dataset, dict) else dataset
    if not isinstance(test_cases, list):
        raise ValueError("Golden set must contain a list of test cases.")

    required_fields = {"id", "question", "expected_source", "expected_pages"}
    for position, test_case in enumerate(test_cases, start=1):
        if not isinstance(test_case, dict) or not required_fields.issubset(test_case):
            raise ValueError(f"Golden set case {position} is missing required fields.")
        if not isinstance(test_case["expected_pages"], list):
            raise ValueError(f"Golden set case {test_case['id']} expected_pages must be a list.")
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
        "retrieval_diagnostics": retrieval_diagnostics(results),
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


def evaluate_cases(test_cases, search_fn, ks=DEFAULT_KS):
    """Search each annotated case once at max(ks); return {k: [evaluation per case]}."""
    ks = sorted(set(ks))
    by_k = {k: [] for k in ks}
    for test_case in test_cases:
        results = search_fn(test_case["question"], top_k=max(ks)) if test_case["expected_pages"] else []
        for k in ks:
            by_k[k].append(score_case(test_case, results[:k]))
    return by_k


def aggregate_metrics(evaluations):
    annotated = [evaluation for evaluation in evaluations if evaluation["annotated"]]
    if not annotated:
        return {
            "evaluated_questions": 0,
            "unannotated_questions": len(evaluations),
            **{metric: None for metric in METRICS},
        }

    count = len(annotated)
    return {
        "evaluated_questions": count,
        "unannotated_questions": len(evaluations) - count,
        "hit_rate": sum(evaluation["hit"] for evaluation in annotated) / count,
        "precision": sum(evaluation["precision"] for evaluation in annotated) / count,
        "recall": sum(evaluation["recall"] for evaluation in annotated) / count,
        "mrr": sum(evaluation["reciprocal_rank"] for evaluation in annotated) / count,
        "unique_pages": sum(
            evaluation["retrieval_diagnostics"]["unique_source_page_count"] for evaluation in annotated
        ) / count,
    }


def misses(evaluations):
    """Ids of annotated cases with no chunk from an expected page."""
    return [e["test_case"]["id"] for e in evaluations if e["annotated"] and not e["hit"]]


def print_report(by_mode, focus_k=None):
    """by_mode: {mode: {k: [evaluations]}}."""
    first = next(iter(by_mode.values()))
    ks = sorted(first)
    metrics = aggregate_metrics(first[ks[0]])
    print(
        f"Retrieval evaluation: {metrics['evaluated_questions']} cases with expected pages "
        f"({metrics['unannotated_questions']} without, skipped)\n"
    )
    print(f"{'Mode':<8} {'K':>3} {'Hit':>7} {'Recall':>7} {'MRR':>6} {'Prec.':>6} {'Pages':>6}")
    for mode, by_k in by_mode.items():
        for k in ks:
            m = aggregate_metrics(by_k[k])
            print(
                f"{mode:<8} {k:>3} {m['hit_rate']:>7.0%} {m['recall']:>7.0%} "
                f"{m['mrr']:>6.2f} {m['precision']:>6.0%} {m['unique_pages']:>6.1f}"
            )
    focus_k = focus_k if focus_k in ks else ks[0]
    print(f"\nCases with no expected page in the top {focus_k}:")
    for mode, by_k in by_mode.items():
        print(f"  {mode}: {', '.join(misses(by_k[focus_k])) or 'none'}")


def build_record(by_mode, config):
    """JSON-ready record: metrics per mode and K, ranked pages per case (no chunk text)."""
    record = {"config": config, "modes": {}}
    for mode, by_k in by_mode.items():
        deepest = by_k[max(by_k)]
        record["modes"][mode] = {
            "metrics": {str(k): aggregate_metrics(evaluations) for k, evaluations in by_k.items()},
            "cases": [
                {
                    "id": evaluation["test_case"]["id"],
                    "expected_pages": evaluation["test_case"]["expected_pages"],
                    "retrieved": evaluation["retrieved"],
                }
                for evaluation in deepest
                if evaluation["annotated"]
            ],
        }
    return record


def default_output_path(now=None):
    now = now or datetime.now(timezone.utc)
    return RESULTS_DIR / f"retrieval_{now.strftime('%Y%m%dT%H%M%SZ')}.json"


def parse_args(argv=None):
    from retrieval import INDEX_DIR, SEARCH_MODES, TOP_K

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", choices=SEARCH_MODES, default=list(SEARCH_MODES))
    parser.add_argument("--k", nargs="+", type=int, default=list(DEFAULT_KS), dest="ks")
    parser.add_argument("--focus-k", type=int, default=TOP_K, help="K for the list of misses")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--output", type=Path, help="run record path (default: eval_results/)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # Import lazily so unit tests do not require FAISS or an Ollama connection.
    from retrieval import load_retriever

    retriever = load_retriever(args.index_dir)
    test_cases = load_golden_set()
    by_mode = {}
    for mode in args.modes:
        by_mode[mode] = evaluate_cases(
            test_cases,
            lambda question, top_k, mode=mode: retriever.search(question, top_k=top_k, mode=mode),
            args.ks,
        )
    print_report(by_mode, focus_k=args.focus_k)

    config = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "index_dir": str(args.index_dir),
        "index_manifest": retriever.manifest,
        "ks": sorted(set(args.ks)),
    }
    output = args.output or default_output_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_record(by_mode, config), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRun record written to {output}")


if __name__ == "__main__":
    main()
