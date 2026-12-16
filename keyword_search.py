"""BM25 keyword search over chunk texts.

The corpus is small (about 200 chunks), so the index is built in memory when
the retriever loads; there is nothing to persist. Exact terms such as HOST,
NODELIST or ARCmail are where keyword search helps dense embeddings most.
"""

from collections import Counter
import math
import re


STOP_WORDS = frozenset(
    """
    a an and are as at be by can could did do does for from had has have he her his how i if in
    into is it its me my no not of on or our she should than that the their them then there they
    this to was we were what when where which who why will with would you your
    """.split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lower-case alphanumeric words without common English stop words."""
    return [word for word in _TOKEN.findall((text or "").lower()) if word not in STOP_WORDS]


class BM25Index:
    """Okapi BM25 with the usual defaults (k1=1.5, b=0.75)."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.size = len(texts)
        self.average_length = (sum(self.lengths) / self.size) if self.size else 0.0
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {
            term: math.log(1 + (self.size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def scores(self, query):
        """BM25 score of every document for the query, in document order."""
        terms = [term for term in tokenize(query) if term in self.idf]
        scores = []
        for counts, length in zip(self.term_counts, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.average_length) if self.average_length else self.k1
            score = 0.0
            for term in terms:
                frequency = counts.get(term)
                if frequency:
                    score += self.idf[term] * frequency * (self.k1 + 1) / (frequency + norm)
            scores.append(score)
        return scores

    def top(self, query, k):
        """(position, score) pairs of the k best documents with a positive score."""
        scores = self.scores(query)
        ranked = sorted(range(self.size), key=lambda position: (-scores[position], position))
        return [(position, scores[position]) for position in ranked[:k] if scores[position] > 0]
