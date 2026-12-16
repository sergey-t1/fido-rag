"""Run the generation golden set and report retrieval, citation and judge results.

Usage:
    python evaluate_generation.py
    python evaluate_generation.py --model qwen3.5:4b --judge-model gemma4:12b
    python evaluate_generation.py --cases q03,q06 --no-judge

Each run prints a report and writes a JSON record (without chunk text) to
eval_results/ so runs can be compared later.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

from citation_validation import check_citations


ROOT = Path(__file__).resolve().parent
GOLDEN_SET_PATH = ROOT / "generation_golden_set.json"
RESULTS_DIR = ROOT / "eval_results"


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
        if not isinstance(case.get("must_not_claim", []), list):
            raise ValueError(f"Generation case {case.get('id')} must_not_claim must be a list.")
        if not isinstance(case["answerable"], bool):
            raise ValueError(f"Generation case {case.get('id')} answerable must be boolean.")
    return cases


def _retrieved_pages(results):
    return [result["chunk"]["metadata"].get("page") for result in results]


def evaluate_cases(test_cases, search_fn, generate_fn, top_k, judge_fn=None, progress=None):
    """Run retrieval, generation, citation checks and (optionally) the judge per case."""
    evaluations = []
    for position, case in enumerate(test_cases, start=1):
        if progress:
            progress(position, len(test_cases), case)
        results = search_fn(case["question"], top_k=top_k)
        generation = generate_fn(case["question"], results)
        citations = check_citations(generation.raw_answer, results)
        abstained = citations["abstained"]
        expected_pages = set(case["expected_pages"])
        evaluation = {
            "test_case": case,
            "retrieved": results,
            "answer": generation.answer,
            "generation": generation,
            "abstained": abstained,
            "abstention_match": abstained == (not case["answerable"]),
            "expected_page_retrieved": (
                bool(expected_pages & set(_retrieved_pages(results))) if expected_pages else None
            ),
            "citation_validation": citations,
            "judge": None,
        }
        if judge_fn:
            evaluation["judge"] = judge_fn(case, generation.raw_answer, results, abstained)
        evaluations.append(evaluation)
    return evaluations


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summarize(evaluations):
    """Run-level numbers for comparing configurations."""
    answered = [e for e in evaluations if e["citation_validation"]["required"]]
    page_checks = [e["expected_page_retrieved"] for e in evaluations if e["expected_page_retrieved"] is not None]
    judged = [e["judge"] for e in evaluations if e["judge"]]
    return {
        "cases": len(evaluations),
        "abstention_matched": sum(e["abstention_match"] for e in evaluations),
        "expected_page_retrieved": sum(page_checks),
        "cases_with_expected_pages": len(page_checks),
        "answered": len(answered),
        "citations_passed": sum(e["citation_validation"]["status"] == "passed" for e in answered),
        "model_cited": sum(e["citation_validation"]["model_cited"] for e in answered),
        "judged": len(judged),
        "fact_score": _mean([j["fact_score"] for j in judged]),
        "forbidden_violations": sum(j["forbidden_violations"] for j in judged),
        "faithfulness": _mean([j["faithfulness"] for j in judged]),
        "judge_errors": sum(len(j["errors"]) for j in judged),
        "format_errors": sum(bool(getattr(e["generation"], "format_error", None)) for e in evaluations),
    }


def _format_options(options):
    return ", ".join(f"{key}={value}" for key, value in sorted(options.items()))


def _percent(value):
    return "n/a" if value is None else f"{value:.0%}"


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


def _print_citations(citation_result, expected_pages):
    print("Citations (checked on the raw model output):")
    if not citation_result["required"]:
        print("- Status: Not required (model abstained)")
    else:
        print(f"- Status: {citation_result['status'].capitalize()}")
    print(f"- Model cited chunks: {'Yes' if citation_result['model_cited'] else 'No'}")
    print(
        f"- Cited paragraphs: {citation_result['cited_paragraphs']}"
        f"/{citation_result['factual_paragraphs']}"
    )
    if citation_result["cited_pages"]:
        pages = ", ".join(f"{source} p. {page}" for source, page in citation_result["cited_pages"])
        print(f"- Cited pages: {pages}")
    if citation_result["invalid_references"]:
        print(f"- Invalid chunk references: {citation_result['invalid_references']}")
    if expected_pages and citation_result["required"]:
        cited_pages = {page for _, page in citation_result["cited_pages"]}
        print(f"- Expected page cited: {'Yes' if cited_pages & set(expected_pages) else 'No'}")


def _print_judge(verdict):
    print(f"Judge ({verdict['model']}):")
    if verdict["facts"]:
        print(f"- Fact score: {_percent(verdict['fact_score'])}")
        for item in verdict["facts"]:
            print(f"  [{item['verdict']}] {item['fact']}")
            if item["verdict"] != "present" and item["reason"]:
                print(f"      reason: {item['reason']}")
    for item in verdict["forbidden"]:
        if item["asserted"]:
            print(f"- FORBIDDEN CLAIM ASSERTED: {item['claim']}")
    if verdict["faithfulness"] is not None:
        print(f"- Faithfulness to retrieved text: {_percent(verdict['faithfulness'])}")
        for item in verdict["claims"]:
            if item["supported"] != "yes":
                print(f"  [{item['supported']}] {item['claim']}")
    for error in verdict["errors"]:
        print(f"- JUDGE ERROR: {error}")


def print_report(evaluations, top_k):
    print(f"Generation Evaluation (retrieval K={top_k})")
    if evaluations:
        generation = evaluations[0]["generation"]
        print(f"Model: {generation.model} ({_format_options(generation.options)})")
    print("Citation checks show traceability, not correctness.")
    print("Judge verdicts come from a model: evidence for comparing runs, not ground truth.")
    print("Abstention detection is phrase-based.")

    for evaluation in evaluations:
        case = evaluation["test_case"]
        expected_pages = case.get("expected_pages", [])
        print("\n" + "=" * 72)
        print(f"Question ID: {case['id']} ({case.get('category', 'uncategorised')})")
        print(f"Answerable: {'Yes' if case['answerable'] else 'No'}")
        print(f"Abstention detected: {'Yes' if evaluation['abstained'] else 'No'}")
        print(f"Expected abstention behavior matched: {'Yes' if evaluation['abstention_match'] else 'No'}")
        print(f"Question: {case['question']}")
        print("Expected facts:")
        for fact in case["expected_facts"]:
            print(f"- {fact}")
        if case.get("expected_source"):
            print(f"Expected source: {case['expected_source']}")
        if expected_pages:
            print(f"Expected pages: {', '.join(map(str, expected_pages))}")
            print(f"Expected page retrieved: {'Yes' if evaluation['expected_page_retrieved'] else 'No'}")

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
        _print_citations(evaluation["citation_validation"], expected_pages)
        if evaluation["judge"]:
            _print_judge(evaluation["judge"])

    print_summary(evaluations)


def print_summary(evaluations):
    summary = summarize(evaluations)
    print("\n" + "=" * 72)
    print("Summary")
    print(f"- Abstention behaviour matched: {summary['abstention_matched']}/{summary['cases']}")
    print(
        f"- Expected page retrieved: {summary['expected_page_retrieved']}"
        f"/{summary['cases_with_expected_pages']}"
    )
    print(f"- Answers with any model citation: {summary['model_cited']}/{summary['answered']}")
    print(f"- Answers with every paragraph cited: {summary['citations_passed']}/{summary['answered']}")
    if summary["judged"]:
        print(f"- Fact score (judge): {_percent(summary['fact_score'])}")
        print(f"- Faithfulness to retrieved text (judge): {_percent(summary['faithfulness'])}")
        print(f"- Forbidden claims asserted: {summary['forbidden_violations']}")
        print(f"- Judge errors: {summary['judge_errors']}")
    if summary["format_errors"]:
        print(f"- Answers that were not valid structured output: {summary['format_errors']}")


def build_record(evaluations, config):
    """A JSON-serialisable run record. Chunk text is left out on purpose."""
    cases = []
    for evaluation in evaluations:
        case = evaluation["test_case"]
        generation = evaluation["generation"]
        citations = dict(evaluation["citation_validation"])
        citations["cited_pages"] = [list(pair) for pair in citations["cited_pages"]]
        cases.append({
            "id": case["id"],
            "category": case.get("category"),
            "answerable": case["answerable"],
            "retrieved": [
                {
                    "chunk_id": result["chunk"].get("id"),
                    "page": result["chunk"]["metadata"].get("page"),
                    "score": result.get("score"),
                }
                for result in evaluation["retrieved"]
            ],
            "expected_page_retrieved": evaluation["expected_page_retrieved"],
            "raw_answer": generation.raw_answer,
            "raw_output": getattr(generation, "raw_output", None),
            "format_error": getattr(generation, "format_error", None),
            "answer": generation.answer,
            "usage": {
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "duration_ms": generation.duration_ms,
                "done_reason": generation.done_reason,
            },
            "abstained": evaluation["abstained"],
            "abstention_match": evaluation["abstention_match"],
            "citations": citations,
            "judge": evaluation["judge"],
        })
    return {"config": config, "summary": summarize(evaluations), "cases": cases}


def default_output_path(model, now=None):
    now = now or datetime.now(timezone.utc)
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    return RESULTS_DIR / f"{now:%Y%m%dT%H%M%SZ}_{safe_model}.json"


def parse_args(argv=None):
    from generation import GENERATION_MODEL
    from generation import ANSWER_FORMATS, DEFAULT_ANSWER_FORMAT
    from judge import JUDGE_MODEL
    from retrieval import DEFAULT_MODE, INDEX_DIR, SEARCH_MODES, TOP_K

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=GENERATION_MODEL, help="Ollama model that generates answers")
    parser.add_argument("--judge-model", default=JUDGE_MODEL, help="Ollama model that judges answers")
    parser.add_argument(
        "--think", choices=("off", "on", "auto"), default="off",
        help="thinking mode of the generation model (default off; ignored for models without it)",
    )
    parser.add_argument(
        "--judge-think", choices=("off", "on", "auto"), default="off",
        help="thinking mode of the judge model (default off; thinking tokens count against its reply limit)",
    )
    parser.add_argument(
        "--answer-format", choices=ANSWER_FORMATS, default=DEFAULT_ANSWER_FORMAT,
        help="text: inline [n] references; json: structured output tied to chunk numbers",
    )
    parser.add_argument("--retrieval-mode", choices=SEARCH_MODES, default=DEFAULT_MODE, help="search mode")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="number of chunks given to the model")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR, help="index directory")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--cases", help="comma-separated case ids to run, e.g. q01,q03")
    parser.add_argument("--output", type=Path, help="where to write the JSON record")
    return parser.parse_args(argv)


def select_cases(cases, ids):
    if not ids:
        return cases
    wanted = [item.strip() for item in ids.split(",") if item.strip()]
    unknown = sorted(set(wanted) - {case["id"] for case in cases})
    if unknown:
        raise ValueError(f"Unknown case ids: {', '.join(unknown)}")
    return [case for case in cases if case["id"] in wanted]


def ensure_models_available(models, get=None):
    """Fail fast with a clear message if Ollama does not have a required model."""
    if get is None:
        import requests

        get = requests.get
    response = get("http://localhost:11434/api/tags", timeout=10)
    response.raise_for_status()
    available = {model["name"] for model in response.json().get("models", [])}
    available |= {name.removesuffix(":latest") for name in available}
    missing = [model for model in models if model not in available]
    if missing:
        commands = "\n".join(f"  ollama pull {model}" for model in missing)
        raise SystemExit(f"Missing Ollama models:\n{commands}")


def main(argv=None):
    args = parse_args(argv)

    # Runtime dependencies are imported here so unit tests do not need FAISS or Ollama.
    from generation import GENERATION_OPTIONS, generate_answer
    from judge import JUDGE_OPTIONS, judge_case
    from ollama_api import model_capabilities, think_value
    from retrieval import EMBEDDING_MODEL, load_retriever

    ensure_models_available(
        [EMBEDDING_MODEL, args.model] + ([] if args.no_judge else [args.judge_model])
    )
    cases = select_cases(load_generation_golden_set(), args.cases)
    retriever = load_retriever(args.index_dir)
    think = think_value(args.think, model_capabilities(args.model))
    judge_think = None if args.no_judge else think_value(args.judge_think, model_capabilities(args.judge_model))

    def log(message):
        print(message, file=sys.stderr, flush=True)

    def generate(question, results):
        started = time.monotonic()
        generation = generate_answer(question, results, model=args.model, think=think, answer_format=args.answer_format)
        log(
            f"    generate {time.monotonic() - started:.1f}s "
            f"(prompt {generation.prompt_tokens}, completion {generation.completion_tokens} tokens, "
            f"{generation.done_reason})"
        )
        return generation

    def judge_fn(case, answer, results, abstained):
        started = time.monotonic()
        verdict = judge_case(case, answer, results, abstained, model=args.judge_model, think=judge_think)
        usage = verdict["usage"]
        log(
            f"    judge {time.monotonic() - started:.1f}s "
            f"({usage['calls']} calls, {usage['completion_tokens']} completion tokens)"
        )
        for error in verdict["errors"]:
            log(f"    judge error: {error}")
        return verdict

    def progress(position, total, case):
        log(f"[{position}/{total}] {case['id']}")

    evaluations = evaluate_cases(
        cases,
        search_fn=lambda question, top_k: retriever.search(question, top_k=top_k, mode=args.retrieval_mode),
        generate_fn=generate, top_k=args.top_k,
        judge_fn=None if args.no_judge else judge_fn, progress=progress,
    )
    print_report(evaluations, top_k=args.top_k)

    config = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "generation_options": GENERATION_OPTIONS,
        "think": think,
        "judge_model": None if args.no_judge else args.judge_model,
        "judge_options": None if args.no_judge else JUDGE_OPTIONS,
        "judge_think": judge_think,
        "top_k": args.top_k,
        "answer_format": args.answer_format,
        "retrieval_mode": args.retrieval_mode,
        "index_manifest": retriever.manifest,
        "cases": [case["id"] for case in cases],
    }
    output = args.output or default_output_path(args.model)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_record(evaluations, config), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRun record written to {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
