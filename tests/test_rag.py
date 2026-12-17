import unittest
from unittest.mock import Mock

import rag
from test_query_log import make_generation, make_results


class AnswerTests(unittest.TestCase):
    def test_answer_is_generated_checked_and_logged(self):
        retriever = Mock()
        retriever.search.return_value = make_results()
        generate = Mock(return_value=make_generation())
        log = Mock()

        outcome = rag.answer("What is a zone?", retriever, mode="hybrid", top_k=5, generate=generate, log=log)

        retriever.search.assert_called_once_with("What is a zone?", top_k=5, mode="hybrid")
        self.assertEqual(outcome.citations["status"], "passed")
        self.assertEqual(log.call_args.args[0]["citations"]["status"], "passed")

    def test_no_context_skips_generation_but_is_logged(self):
        retriever = Mock()
        retriever.search.return_value = []
        generate, log = Mock(), Mock()

        outcome = rag.answer("q", retriever, generate=generate, log=log)

        self.assertIsNone(outcome.generation)
        generate.assert_not_called()
        log.assert_called_once()

    def test_generation_error_is_logged_and_raised(self):
        retriever = Mock()
        retriever.search.return_value = make_results()
        log = Mock()

        with self.assertRaises(TimeoutError):
            rag.answer("q", retriever, generate=Mock(side_effect=TimeoutError("slow")), log=log)
        self.assertEqual(log.call_args.args[0]["error"], "TimeoutError: slow")


if __name__ == "__main__":
    unittest.main()
