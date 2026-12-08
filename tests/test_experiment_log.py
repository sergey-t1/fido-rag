import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment_log


class CitationDetectionTests(unittest.TestCase):
    def test_source_page_format_with_slash_and_colon(self):
        answer = "The answer. Source: filename.pdf / Page: 87"
        self.assertEqual(
            experiment_log._citation_spans(answer),
            ["Source: filename.pdf / Page: 87"],
        )

    def test_source_and_page_on_separate_lines(self):
        answer = "The answer.\nSource: filename.pdf\nPage: 87"
        self.assertEqual(
            experiment_log._citation_spans(answer),
            ["Source: filename.pdf\nPage: 87"],
        )

    def test_filename_then_page(self):
        self.assertEqual(
            experiment_log._citation_spans("The answer. filename.pdf, page 87"),
            ["filename.pdf, page 87"],
        )

    def test_page_then_filename(self):
        self.assertEqual(
            experiment_log._citation_spans("The answer. Page 87, filename.pdf"),
            ["Page 87, filename.pdf"],
        )

    def test_answer_without_citations(self):
        self.assertEqual(
            experiment_log._citation_spans("This answer has no source citation."),
            [],
        )


class ExperimentLogTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.log_path = self.root / "RAG_EXPERIMENT_LOG.md"
        self.chunks_path = self.root / "storage" / "chunks.json"

    def write_chunks(self, chunks):
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

    def test_new_experiment_is_appended_and_history_is_preserved(self):
        self.log_path.write_text(
            """# Test Log

<!-- AUTO_STATUS_START -->
Old status
<!-- AUTO_STATUS_END -->

<!-- EXPERIMENT_ENTRIES_START -->
### Existing experiment — keep this
<!-- EXPERIMENT_ENTRIES_END -->

<!-- AUTO_NEXT_STEPS_START -->
Old next steps
<!-- AUTO_NEXT_STEPS_END -->
""",
            encoding="utf-8",
        )
        self.write_chunks([
            {"metadata": {"source": "alpha.pdf"}},
            {"metadata": {"source": "beta.pdf"}},
        ])
        results = [{
            "score": 0.75,
            "chunk": {
                "id": "alpha-p1-c0",
                "text": "Retrieved test text.",
                "metadata": {"source": "alpha.pdf", "page": 1},
            },
        }]

        with (
            patch.object(experiment_log, "LOG_PATH", self.log_path),
            patch.object(experiment_log, "CHUNKS_PATH", self.chunks_path),
        ):
            experiment_log.record_experiment(
                "Test question",
                results,
                generation_status="Yes",
                answer="Answer. alpha.pdf, page 1",
                timestamp="2026-01-02T03:04:05+00:00",
            )

        content = self.log_path.read_text(encoding="utf-8")
        self.assertIn("### Existing experiment — keep this", content)
        self.assertIn("### Query — 2026-01-02T03:04:05+00:00", content)
        self.assertLess(
            content.index("### Existing experiment — keep this"),
            content.index("### Query — 2026-01-02T03:04:05+00:00"),
        )
        self.assertIn("Current index metadata: 2 chunks", content)
        self.assertIn("source files: alpha.pdf, beta.pdf", content)

    def test_status_uses_actual_chunk_metadata(self):
        self.write_chunks([
            {"metadata": {"source": "zeta.pdf"}},
            {"metadata": {"source": "alpha.pdf"}},
            {"metadata": {"source": "zeta.pdf"}},
        ])

        status = experiment_log._status_text(
            "2026-01-02T03:04:05+00:00",
            "question",
            [],
            "Not run",
            [],
            chunks_path=self.chunks_path,
        )

        self.assertIn("Current index metadata: 3 chunks", status)
        self.assertIn("source files: alpha.pdf, zeta.pdf", status)
        self.assertNotIn("191", status)
        self.assertNotIn("FIDO-THE-BOOK_ocr.pdf", status)

    def test_missing_index_metadata_reports_unknown(self):
        status = experiment_log._status_text(
            "2026-01-02T03:04:05+00:00",
            "question",
            [],
            "Not run",
            [],
            chunks_path=self.chunks_path,
        )

        self.assertIn("Index status is unknown", status)
        self.assertNotIn("191", status)
        self.assertNotIn("FIDO-THE-BOOK_ocr.pdf", status)


if __name__ == "__main__":
    unittest.main()
