from datetime import datetime, timezone
import json
import tempfile
import unittest
from pathlib import Path

import query_log
from generation import GENERATION_OPTIONS, Generation


def make_results():
    return [{"score": 0.9, "chunk": {"id": "c1", "text": "Secret page text.", "metadata": {"source": "book.pdf", "page": 63}}}]


def make_generation():
    return Generation(answer="A zone.\n(Sources: book.pdf, p. 63)", raw_answer="A zone [1].", model="m",
                      options=dict(GENERATION_OPTIONS), prompt_tokens=100, completion_tokens=5,
                      duration_ms=1200.0, done_reason="stop")


class BuildRecordTests(unittest.TestCase):
    def test_record_traces_retrieval_generation_and_citations_without_chunk_text(self):
        citations = {"status": "passed", "cited_pages": [("book.pdf", 63)], "invalid_references": []}
        record = query_log.build_record(
            "What is a zone?", make_results(), "hybrid", generation=make_generation(), citations=citations,
            now=datetime(2026, 12, 17, tzinfo=timezone.utc),
        )

        self.assertEqual(record["timestamp"], "2026-12-17T00:00:00+00:00")
        self.assertEqual(record["retrieval"]["chunks"][0], {"chunk_id": "c1", "source": "book.pdf", "page": 63, "score": 0.9})
        self.assertEqual(record["generation"]["completion_tokens"], 5)
        self.assertEqual(record["citations"]["cited_pages"], [["book.pdf", 63]])
        self.assertNotIn("Secret page text.", json.dumps(record))

    def test_failure_is_recorded_with_the_error(self):
        record = query_log.build_record("q", [], "vector", error=TimeoutError("slow"))

        self.assertEqual(record["error"], "TimeoutError: slow")
        self.assertNotIn("generation", record)


class AppendTests(unittest.TestCase):
    def test_records_are_appended_as_json_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logs" / "queries.jsonl"
            query_log.append({"question": "a"}, path)
            query_log.append({"question": "b"}, path)

            lines = path.read_text(encoding="utf-8").splitlines()

        self.assertEqual([json.loads(line)["question"] for line in lines], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
