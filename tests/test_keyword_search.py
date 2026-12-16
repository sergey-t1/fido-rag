import unittest

from keyword_search import BM25Index, tokenize


class TokenizeTests(unittest.TestCase):
    def test_lower_cases_splits_on_punctuation_and_drops_stop_words(self):
        self.assertEqual(tokenize("What is the NODELIST.BBS file?"), ["nodelist", "bbs", "file"])

    def test_empty_text_has_no_tokens(self):
        self.assertEqual(tokenize(None), [])


class BM25IndexTests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index([
            "The host routes mail between nets.",
            "A zone is a large geographic area.",
            "The nodelist lists every node; the nodelist is weekly.",
        ])

    def test_document_with_the_query_term_ranks_first(self):
        self.assertEqual(self.index.top("nodelist", 3)[0][0], 2)

    def test_documents_without_any_query_term_are_left_out(self):
        self.assertEqual([position for position, _ in self.index.top("zone", 3)], [1])

    def test_rare_terms_weigh_more_than_common_ones(self):
        index = BM25Index(["mail host", "mail zone", "mail net"])

        self.assertGreater(index.scores("host mail")[0], index.scores("host mail")[1])

    def test_repeated_terms_score_higher_with_saturation(self):
        index = BM25Index(["zone", "zone zone zone zone", "net"])
        scores = index.scores("zone")

        self.assertGreater(scores[1], scores[0])
        self.assertLess(scores[1], 4 * scores[0])

    def test_unknown_query_scores_zero(self):
        self.assertEqual(self.index.top("kermit", 3), [])

    def test_ties_keep_document_order(self):
        index = BM25Index(["net", "net"])

        self.assertEqual([position for position, _ in index.top("net", 2)], [0, 1])


if __name__ == "__main__":
    unittest.main()
