import unittest
from pathlib import Path


class GenerationPromptTests(unittest.TestCase):
    def test_prompt_enforces_grounding_terminology_abstention_and_citations(self):
        source = (Path(__file__).resolve().parents[1] / "rag.py").read_text(
            encoding="utf-8"
        )

        required_instructions = (
            "exclusively from the retrieved document context",
            "Never use outside knowledge or invent missing facts",
            "explicitly say",
            "Preserve technical terminology",
            "exact address formats",
            "Preserve relationships between entities exactly as described",
            "associate each label only with the definition explicitly attached to it",
            "verify that the retrieved context directly supports that statement",
            "conflicting information",
            "exact source filename and",
            "Never cite a source or page that is not present",
        )
        for instruction in required_instructions:
            with self.subTest(instruction=instruction):
                self.assertIn(instruction, source)

    def test_prompt_does_not_contain_hardcoded_fidonet_answers(self):
        source = (Path(__file__).resolve().parents[1] / "rag.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("Zone 1, Net 125", source)
        self.assertNotIn("1:125/111", source)


if __name__ == "__main__":
    unittest.main()
