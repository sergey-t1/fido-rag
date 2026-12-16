import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import Mock

import numpy as np

import retrieval
from retrieval import (
    EMBEDDING_MODEL,
    Retriever,
    check_manifest,
    embed_texts,
    read_manifest,
    reciprocal_rank_fusion,
)


def make_chunk(position, page, text):
    return {"id": f"c{position}", "text": text, "metadata": {"source": "book.pdf", "page": page}}


class FakeVectors:
    """Stands in for a FAISS IndexFlatIP over fixed unit vectors."""

    def __init__(self, matrix):
        self.matrix = np.array(matrix, dtype="float32")
        self.d = self.matrix.shape[1]
        self.ntotal = self.matrix.shape[0]

    def search(self, query, k):
        scores = self.matrix @ query[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return np.array([scores[order]]), np.array([order])


def manifest(**overrides):
    return {"embedding_model": EMBEDDING_MODEL, "task_prefixes": True, **overrides}


def make_retriever(query_vector=(1.0, 0.0), task_prefixes=True):
    chunks = [
        make_chunk(0, 10, "zone geographic area"),
        make_chunk(1, 11, "host routes mail between nets"),
        make_chunk(2, 12, "nodelist weekly update"),
    ]
    vectors = FakeVectors([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    embed = Mock(return_value=np.array([query_vector], dtype="float32"))
    return Retriever(vectors, chunks, manifest(task_prefixes=task_prefixes), embed=embed), embed


class EmbedTextsTests(unittest.TestCase):
    def post_returning(self, embeddings):
        response = Mock()
        response.json.return_value = {"embeddings": embeddings}
        return Mock(return_value=response)

    def test_documents_and_queries_get_their_task_prefixes(self):
        post = self.post_returning([[1.0, 0.0]])

        embed_texts(["Zone"], "document", post=post)
        embed_texts(["What is a zone?"], "query", post=post)

        sent = [call.kwargs["json"]["input"] for call in post.call_args_list]
        self.assertEqual(sent, [["search_document: Zone"], ["search_query: What is a zone?"]])

    def test_prefixes_can_be_turned_off_for_a_legacy_index(self):
        post = self.post_returning([[1.0, 0.0]])

        embed_texts(["Zone"], "query", task_prefixes=False, post=post)

        self.assertEqual(post.call_args.kwargs["json"]["input"], ["Zone"])

    def test_rows_are_normalised(self):
        vectors = embed_texts(["a", "b"], "document", post=self.post_returning([[3.0, 4.0], [0.0, 0.0]]))

        np.testing.assert_allclose(vectors[0], [0.6, 0.8])
        np.testing.assert_allclose(vectors[1], [0.0, 0.0])
        self.assertEqual(vectors.dtype, np.float32)

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            embed_texts(["a"], "passage", post=Mock())


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_item_ranked_well_by_both_lists_wins(self):
        fused = reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1]], k=60)

        self.assertEqual([position for position, _ in fused], [2, 1, 3])

    def test_item_found_by_one_list_is_kept(self):
        fused = dict(reciprocal_rank_fusion([[1], [2]], k=60))

        self.assertEqual(set(fused), {1, 2})
        self.assertAlmostEqual(fused[1], 1 / 61)


class ManifestTests(unittest.TestCase):
    def test_matching_manifest_passes(self):
        check_manifest(manifest(chunk_count=3, dimension=2), chunk_count=3, dimension=2)

    def test_other_embedding_model_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            check_manifest(manifest(embedding_model="mxbai-embed-large"), 3, 2)

    def test_chunk_count_and_dimension_must_match(self):
        with self.assertRaises(ValueError):
            check_manifest(manifest(chunk_count=4), 3, 2)
        with self.assertRaises(ValueError):
            check_manifest(manifest(dimension=768), 3, 2)

    def test_index_without_manifest_is_read_as_legacy_without_prefixes(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()) as stderr:
            loaded = read_manifest(directory)

        self.assertFalse(loaded["task_prefixes"])
        self.assertIn("Rebuild", stderr.getvalue())

    def test_manifest_file_is_read(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, retrieval.MANIFEST_FILE).write_text(json.dumps(manifest(chunk_count=3)))

            self.assertEqual(read_manifest(directory)["chunk_count"], 3)


class RetrieverTests(unittest.TestCase):
    def test_vector_search_embeds_the_query_with_the_index_prefix_setting(self):
        retriever, embed = make_retriever(task_prefixes=False)

        results = retriever.search("zone", top_k=2, mode="vector")

        embed.assert_called_once_with(["zone"], "query", task_prefixes=False)
        self.assertEqual([r["chunk"]["id"] for r in results], ["c0", "c1"])
        self.assertAlmostEqual(results[0]["score"], 1.0)

    def test_keyword_search_does_not_call_the_embedding_model(self):
        retriever, embed = make_retriever()

        results = retriever.search("nodelist", top_k=3, mode="keyword")

        embed.assert_not_called()
        self.assertEqual([r["chunk"]["id"] for r in results], ["c2"])

    def test_hybrid_search_fuses_both_rankings(self):
        # The query vector points at chunk 0; the keywords point at chunk 2.
        retriever, _ = make_retriever(query_vector=(1.0, 0.0))

        results = retriever.search("nodelist weekly", top_k=3, mode="hybrid")
        ids = [r["chunk"]["id"] for r in results]

        self.assertEqual(ids[0], "c2")  # first for keywords, third for vectors
        self.assertEqual(set(ids), {"c0", "c1", "c2"})

    def test_unknown_mode_is_rejected(self):
        retriever, _ = make_retriever()

        with self.assertRaises(ValueError):
            retriever.search("zone", mode="sparse")

    def test_query_dimension_must_match_the_index(self):
        retriever, _ = make_retriever(query_vector=(1.0, 0.0, 0.0))

        with self.assertRaisesRegex(ValueError, "dimension"):
            retriever.search("zone", mode="vector")

    def test_vector_count_must_match_chunks(self):
        with self.assertRaises(ValueError):
            Retriever(FakeVectors([[1.0, 0.0]]), [make_chunk(0, 1, "a"), make_chunk(1, 2, "b")], manifest())


class DefaultsTests(unittest.TestCase):
    def test_default_mode_is_a_known_mode(self):
        self.assertIn(retrieval.DEFAULT_MODE, retrieval.SEARCH_MODES)

    def test_default_context_fits_the_generation_window(self):
        from chunker import CHUNK_SIZE
        from generation import GENERATION_OPTIONS

        reserved = GENERATION_OPTIONS["num_predict"] + 1500  # answer + system prompt and question
        self.assertLessEqual(retrieval.TOP_K * CHUNK_SIZE + reserved, GENERATION_OPTIONS["num_ctx"])


if __name__ == "__main__":
    unittest.main()
