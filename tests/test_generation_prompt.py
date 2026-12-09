import unittest
from pathlib import Path


class GenerationPromptTests(unittest.TestCase):
    def test_prompt_enforces_grounding_terminology_abstention_and_evidence_references(self):
        source = (Path(__file__).resolve().parents[1] / "rag.py").read_text(
            encoding="utf-8"
        )

        required_instructions = (
            "Use only information explicitly supported by the retrieved document chunks",
            "Never use outside knowledge or invent missing facts",
            "explicitly say",
            "Preserve technical terminology",
            "exact address formats",
            "Preserve relationships between entities exactly as described",
            "preserve that exact mapping",
            "HOST defines a NET host and ZONE defines a ZONE host",
            "never substitute one for the other",
            "Do not treat assumptions or technical terms in the user's question as evidence",
            "does not explicitly establish",
            "verify that the retrieved context directly",
            "conflicting information",
            "After every factual",
            "Use only reference numbers present in the context",
            "Do not write source filenames or page numbers yourself",
        )
        for instruction in required_instructions:
            with self.subTest(instruction=instruction):
                self.assertIn(instruction, source)

    def test_context_assigns_stable_one_based_references_to_retrieved_chunks(self):
        from generation_context import build_context

        results = [
            {
                "chunk": {
                    "text": "First chunk",
                    "metadata": {"source": "book.pdf", "page": 63},
                }
            },
            {
                "chunk": {
                    "text": "Second chunk",
                    "metadata": {"source": "book.pdf", "page": 69},
                }
            },
        ]

        context = build_context(results)
        self.assertIn("[1] Source: book.pdf\nPage: 63", context)
        self.assertIn("[2] Source: book.pdf\nPage: 69", context)

    def test_prompt_does_not_contain_hardcoded_fidonet_answers(self):
        source = (Path(__file__).resolve().parents[1] / "rag.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("Zone 1, Net 125", source)
        self.assertNotIn("1:125/111", source)


if __name__ == "__main__":
    unittest.main()
