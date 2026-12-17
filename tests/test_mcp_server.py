from dataclasses import replace
import unittest
from unittest.mock import Mock

import mcp_server
from generation_context import ABSTENTION_MESSAGE
from test_query_log import make_generation, make_results


def retriever_returning(results):
    retriever = Mock()
    retriever.search.return_value = results
    return retriever


class SearchToolTests(unittest.TestCase):
    def test_returns_ranked_chunks_with_source_page_and_text(self):
        hits = mcp_server.search_passages(retriever_returning(make_results()), "zone", top_k=3)

        self.assertEqual(hits, [{"rank": 1, "source": "book.pdf", "page": 63, "chunk_id": "c1", "score": 0.9,
                                 "text": "Secret page text."}])

    def test_top_k_is_kept_within_limits(self):
        retriever = retriever_returning([])

        mcp_server.search_passages(retriever, "zone", top_k=500)
        mcp_server.search_passages(retriever, "zone", top_k=0)

        self.assertEqual([call.kwargs["top_k"] for call in retriever.search.call_args_list], [mcp_server.MAX_TOP_K, 1])

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            mcp_server.search_passages(retriever_returning([]), "   ")


class AnswerToolTests(unittest.TestCase):
    def test_answer_comes_with_cited_pages(self):
        reply = mcp_server.grounded_answer(
            retriever_returning(make_results()), "What is a zone?", generate=Mock(return_value=make_generation()), log=Mock())

        self.assertEqual(reply["sources"], [{"source": "book.pdf", "page": 63}])
        self.assertEqual(reply["citation_status"], "passed")
        self.assertFalse(reply["abstained"])

    def test_abstention_is_reported(self):
        generation = replace(make_generation(), raw_answer=ABSTENTION_MESSAGE, answer=ABSTENTION_MESSAGE)

        reply = mcp_server.grounded_answer(
            retriever_returning(make_results()), "Who founded IFNA?", generate=Mock(return_value=generation), log=Mock())

        self.assertTrue(reply["abstained"])
        self.assertEqual(reply["sources"], [])

    def test_no_context_is_an_abstention(self):
        reply = mcp_server.grounded_answer(retriever_returning([]), "q", generate=Mock(), log=Mock())

        self.assertEqual(reply["citation_status"], "no_context")


class BuildServerTests(unittest.TestCase):
    def test_tools_register_on_the_installed_sdk(self):
        try:
            import mcp.server.mcpserver  # noqa: F401
        except ImportError:
            self.skipTest("mcp>=2 is not installed")

        server = mcp_server.build_server(retriever_returning([]))

        self.assertEqual(type(server).__name__, "MCPServer")


if __name__ == "__main__":
    unittest.main()
