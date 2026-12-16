from datetime import datetime, timezone
import unittest
from unittest.mock import Mock

import numpy as np

import build_index
from retrieval import EMBEDDING_MODEL


def chunks(count):
    return [{"id": f"c{n}", "text": f"text {n}", "metadata": {"page": n}} for n in range(count)]


class EmbedChunksTests(unittest.TestCase):
    def test_chunks_are_embedded_as_documents_in_batches(self):
        embed = Mock(side_effect=lambda texts, kind, task_prefixes: np.ones((len(texts), 2), dtype="float32"))

        vectors = build_index.embed_chunks(chunks(40), task_prefixes=True, embed=embed, progress=Mock())

        self.assertEqual(vectors.shape, (40, 2))
        self.assertEqual([len(call.args[0]) for call in embed.call_args_list], [32, 8])
        self.assertTrue(all(call.args[1] == "document" for call in embed.call_args_list))
        self.assertTrue(all(call.kwargs["task_prefixes"] for call in embed.call_args_list))


class ManifestTests(unittest.TestCase):
    def test_manifest_records_how_the_index_was_made(self):
        now = datetime(2026, 12, 16, tzinfo=timezone.utc)

        manifest = build_index.build_manifest(chunks(3), 768, task_prefixes=False, now=now)

        self.assertEqual(manifest["embedding_model"], EMBEDDING_MODEL)
        self.assertFalse(manifest["task_prefixes"])
        self.assertEqual(manifest["dimension"], 768)
        self.assertEqual(manifest["chunk_count"], 3)
        self.assertEqual(manifest["chunk_size"], 500)
        self.assertEqual(manifest["chunk_overlap"], 100)
        self.assertEqual(manifest["built_at"], "2026-12-16T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
