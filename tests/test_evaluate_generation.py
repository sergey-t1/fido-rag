import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import evaluate_generation
from generation import GENERATION_OPTIONS, Generation


ABSTENTION = "I do not have enough information in the provided documents to answer this question."


def make_case(answerable=True, case_id="q01", pages=(63,)):
    return {
        "id": case_id,
        "category": "addressing",
        "question": "What does the zone identify?",
        "expected_facts": ["A broad geographic area."] if answerable else [],
        "must_not_claim": [],
        "expected_source": "book.pdf" if answerable else None,
        "expected_pages": list(pages) if answerable else [],
        "answerable": answerable,
    }


def make_result(page=63):
    return {
        "score": 0.9,
        "chunk": {
            "id": f"book.pdf_p{page}_c0",
            "text": "The zone represents a vast geographic area.",
            "metadata": {"source": "book.pdf", "page": page},
        },
    }


def make_generation(raw_answer, answer=None, **usage):
    return Generation(
        answer=answer if answer is not None else raw_answer,
        raw_answer=raw_answer,
        model="qwen2.5:3b",
        options=dict(GENERATION_OPTIONS),
        **usage,
    )


def make_verdict(fact_score=1.0, faithfulness=1.0, forbidden=0, errors=()):
    return {
        "model": "judge-model",
        "facts": [{"fact": "A broad geographic area.", "verdict": "present", "reason": ""}],
        "fact_score": fact_score,
        "forbidden": [],
        "forbidden_violations": forbidden,
        "claims": [{"claim": "Zone is vast.", "supported": "no"}],
        "faithfulness": faithfulness,
        "errors": list(errors),
    }


def run(cases, generations, results=None, judge_fn=None):
    return evaluate_generation.evaluate_cases(
        cases,
        Mock(return_value=results if results is not None else [make_result()]),
        Mock(side_effect=generations),
        top_k=3,
        judge_fn=judge_fn,
    )


def report(evaluations):
    output = io.StringIO()
    with redirect_stdout(output):
        evaluate_generation.print_report(evaluations, top_k=3)
    return output.getvalue()


class EvaluateCasesTests(unittest.TestCase):
    def test_answerable_case_runs_retrieval_generation_and_citation_check(self):
        search = Mock(return_value=[make_result()])
        generate = Mock(return_value=make_generation("A broad geographic area [1]."))

        evaluation = evaluate_generation.evaluate_cases(
            [make_case()], search, generate, top_k=3
        )[0]

        generate.assert_called_once_with(make_case()["question"], [make_result()])
        self.assertEqual(evaluation["citation_validation"]["status"], "passed")
        self.assertFalse(evaluation["abstained"])
        self.assertTrue(evaluation["abstention_match"])
        self.assertTrue(evaluation["expected_page_retrieved"])
        self.assertIsNone(evaluation["judge"])

    def test_unanswerable_case_expects_abstention(self):
        evaluation = run([make_case(answerable=False)], [make_generation(ABSTENTION)])[0]

        self.assertTrue(evaluation["abstained"])
        self.assertTrue(evaluation["abstention_match"])
        self.assertEqual(evaluation["citation_validation"]["status"], "not_required")
        self.assertIsNone(evaluation["expected_page_retrieved"])

    def test_unanswerable_case_flags_failure_to_abstain(self):
        evaluation = run([make_case(answerable=False)], [make_generation("A zone is an area.")])[0]

        self.assertFalse(evaluation["abstention_match"])

    def test_missing_expected_page_is_reported(self):
        evaluation = run([make_case(pages=(69,))], [make_generation("Answer [1].")])[0]

        self.assertFalse(evaluation["expected_page_retrieved"])

    def test_judge_receives_raw_answer_retrieval_and_abstention(self):
        judge_fn = Mock(return_value=make_verdict())
        evaluation = run(
            [make_case()],
            [make_generation("Zone [1].", answer="Zone.\n(Sources: book.pdf, p. 63)")],
            judge_fn=judge_fn,
        )[0]

        judge_fn.assert_called_once_with(make_case(), "Zone [1].", [make_result()], False)
        self.assertEqual(evaluation["judge"], make_verdict())


class SummaryTests(unittest.TestCase):
    def test_summary_counts_model_citations_not_fallback_sources(self):
        evaluations = run(
            [make_case(), make_case(), make_case(answerable=False)],
            [
                make_generation("A broad geographic area [1]."),
                make_generation("A broad geographic area."),
                make_generation(ABSTENTION),
            ],
        )
        summary = evaluate_generation.summarize(evaluations)

        self.assertEqual(summary["abstention_matched"], 3)
        self.assertEqual(summary["answered"], 2)
        self.assertEqual(summary["citations_passed"], 1)
        self.assertEqual(summary["model_cited"], 1)
        self.assertEqual((summary["expected_page_retrieved"], summary["cases_with_expected_pages"]), (2, 2))
        self.assertEqual(summary["judged"], 0)
        self.assertIsNone(summary["fact_score"])

    def test_summary_counts_invalid_structured_answers(self):
        evaluations = run(
            [make_case(case_id="q01"), make_case(case_id="q02")],
            [make_generation("A broad geographic area [1]."), make_generation("{", format_error="not valid JSON")],
        )

        summary = evaluate_generation.summarize(evaluations)
        record = evaluate_generation.build_record(evaluations, {})

        self.assertEqual(summary["format_errors"], 1)
        self.assertEqual(record["cases"][1]["format_error"], "not valid JSON")

    def test_summary_averages_judge_scores_and_ignores_missing_ones(self):
        verdicts = [
            make_verdict(fact_score=1.0, faithfulness=0.5, forbidden=1),
            make_verdict(fact_score=0.5, faithfulness=None, errors=["faithfulness: boom"]),
        ]
        evaluations = run(
            [make_case(), make_case()],
            [make_generation("A [1]."), make_generation("B [1].")],
            judge_fn=Mock(side_effect=verdicts),
        )
        summary = evaluate_generation.summarize(evaluations)

        self.assertEqual(summary["judged"], 2)
        self.assertEqual(summary["fact_score"], 0.75)
        self.assertEqual(summary["faithfulness"], 0.5)
        self.assertEqual(summary["forbidden_violations"], 1)
        self.assertEqual(summary["judge_errors"], 1)


class ReportTests(unittest.TestCase):
    def test_report_shows_retrieval_citations_and_summary(self):
        text = report(run([make_case()], [make_generation("A broad geographic area [1].")]))

        self.assertIn("Question ID: q01 (addressing)", text)
        self.assertIn("Expected page retrieved: Yes", text)
        self.assertIn("book.pdf / page 63", text)
        self.assertIn("The zone represents a vast geographic area.", text)
        self.assertIn("Citations (checked on the raw model output):", text)
        self.assertIn("Status: Passed", text)
        self.assertIn("Expected page cited: Yes", text)
        self.assertIn("Summary", text)
        self.assertIn("Answers with every paragraph cited: 1/1", text)
        self.assertNotIn("Judge (", text)

    def test_report_marks_citations_not_required_for_abstention(self):
        text = report(run([make_case(answerable=False)], [make_generation(ABSTENTION)]))

        self.assertIn("Status: Not required (model abstained)", text)

    def test_report_shows_configuration_usage_and_raw_output(self):
        generation = make_generation(
            "A broad geographic area [1].",
            answer="A broad geographic area.\n(Sources: book.pdf, p. 63)",
            prompt_tokens=GENERATION_OPTIONS["num_ctx"],
            completion_tokens=12,
            duration_ms=1234.4,
            done_reason="stop",
        )
        text = report(run([make_case()], [generation]))

        options = ", ".join(f"{key}={value}" for key, value in sorted(GENERATION_OPTIONS.items()))
        self.assertIn(f"Model: qwen2.5:3b ({options})", text)
        self.assertIn("Raw model output (before citation rendering):\nA broad geographic area [1].", text)
        self.assertIn("Tokens: prompt=8192, completion=12, done_reason=stop", text)
        self.assertIn("Latency: 1234 ms", text)
        self.assertIn("context may have been truncated", text)

    def test_report_shows_judge_verdicts_and_problems(self):
        verdict = make_verdict(fact_score=0.5, faithfulness=0.0, errors=["fact check: boom"])
        verdict["facts"][0]["verdict"] = "partial"
        verdict["facts"][0]["reason"] = "Only says area."
        verdict["forbidden"] = [{"claim": "Zones are cities.", "asserted": True}]
        verdict["forbidden_violations"] = 1
        text = report(run([make_case()], [make_generation("Zone [1].")], judge_fn=Mock(return_value=verdict)))

        self.assertIn("Judge (judge-model):", text)
        self.assertIn("Fact score: 50%", text)
        self.assertIn("[partial] A broad geographic area.", text)
        self.assertIn("reason: Only says area.", text)
        self.assertIn("FORBIDDEN CLAIM ASSERTED: Zones are cities.", text)
        self.assertIn("[no] Zone is vast.", text)
        self.assertIn("JUDGE ERROR: fact check: boom", text)
        self.assertIn("Fact score (judge): 50%", text)


class RecordTests(unittest.TestCase):
    def test_record_is_json_serialisable_and_leaves_out_chunk_text(self):
        evaluations = run(
            [make_case()], [make_generation("Zone [1].", prompt_tokens=10)],
            judge_fn=Mock(return_value=make_verdict()),
        )
        record = evaluate_generation.build_record(evaluations, {"model": "qwen2.5:3b"})
        text = json.dumps(record)

        self.assertNotIn("vast geographic area", text)
        case = record["cases"][0]
        self.assertEqual(case["retrieved"], [{"chunk_id": "book.pdf_p63_c0", "page": 63, "score": 0.9}])
        self.assertEqual(case["raw_answer"], "Zone [1].")
        self.assertEqual(case["citations"]["cited_pages"], [["book.pdf", 63]])
        self.assertEqual(case["usage"]["prompt_tokens"], 10)
        self.assertEqual(record["summary"]["judged"], 1)
        self.assertEqual(record["config"], {"model": "qwen2.5:3b"})

    def test_default_output_path_is_timestamped_and_file_safe(self):
        path = evaluate_generation.default_output_path(
            "hf.co/org/model:Q4", now=datetime(2026, 12, 9, 16, 30, tzinfo=timezone.utc)
        )

        self.assertEqual(path.name, "20261209T163000Z_hf.co-org-model-Q4.json")
        self.assertEqual(path.parent.name, "eval_results")


class CommandLineTests(unittest.TestCase):
    def test_arguments_default_to_configured_models(self):
        from generation import GENERATION_MODEL
        from judge import JUDGE_MODEL

        args = evaluate_generation.parse_args([])

        self.assertEqual((args.model, args.judge_model), (GENERATION_MODEL, JUDGE_MODEL))
        self.assertFalse(args.no_judge)
        self.assertEqual((args.think, args.judge_think), ("off", "off"))

    def test_case_selection_keeps_golden_set_order_and_rejects_unknown_ids(self):
        cases = [make_case(case_id=case_id) for case_id in ("q01", "q02", "q03")]

        selected = evaluate_generation.select_cases(cases, "q03, q01")
        self.assertEqual([case["id"] for case in selected], ["q01", "q03"])
        with self.assertRaises(ValueError):
            evaluate_generation.select_cases(cases, "q99")

    def test_missing_models_stop_the_run_with_pull_commands(self):
        response = Mock()
        response.json.return_value = {"models": [{"name": "qwen2.5:3b"}, {"name": "nomic-embed-text:latest"}]}
        get = Mock(return_value=response)

        evaluate_generation.ensure_models_available(["qwen2.5:3b", "nomic-embed-text"], get=get)
        with self.assertRaises(SystemExit) as raised:
            evaluate_generation.ensure_models_available(["qwen2.5:3b", "qwen3.5:27b"], get=get)
        self.assertIn("ollama pull qwen3.5:27b", str(raised.exception))


class GoldenSetLoaderTests(unittest.TestCase):
    def test_loader_validates_and_loads_cases(self):
        payload = {"test_cases": [make_case(), make_case(answerable=False)]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "golden.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = evaluate_generation.load_generation_golden_set(path)

        self.assertEqual(len(loaded), 2)
        self.assertFalse(loaded[1]["answerable"])

    def test_repository_golden_set_is_valid(self):
        cases = evaluate_generation.load_generation_golden_set()

        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        for case in cases:
            with self.subTest(case=case["id"]):
                if case["answerable"]:
                    self.assertTrue(case["expected_facts"])
                    self.assertTrue(case["expected_pages"])
                else:
                    self.assertFalse(case["expected_facts"])


if __name__ == "__main__":
    unittest.main()
