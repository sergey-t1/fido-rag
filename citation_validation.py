"""Validate source/page citations against the context supplied to the generator."""

import re


_CITATION_PATTERN = re.compile(
    r"Source:\s*(?P<source>[^\n,;|]+?\.pdf)\s*"
    r"(?:[,/|;]\s*|\n\s*)"
    r"Page:\s*(?P<page>\d+)\b",
    re.IGNORECASE,
)
_SOURCE_LINE_PATTERN = re.compile(r"^\s*Source:\s*.*?\.pdf\s*$", re.IGNORECASE | re.MULTILINE)
_ABSTENTION_PATTERN = re.compile(
    r"\b(?:i do not have enough information|"
    r"the provided context does not contain|"
    r"cannot answer from the provided context|"
    r"not enough information in the provided documents)\b",
    re.IGNORECASE,
)


def _context_source_pages(results):
    return {
        (result["chunk"]["metadata"].get("source"), result["chunk"]["metadata"].get("page"))
        for result in results
    }


def validate_citations(answer, results):
    """Return parsed citations and structural/support checks.

    This validates citation traceability only; it does not assess factual correctness.
    """
    answer = answer or ""
    available = _context_source_pages(results)
    citations = []
    matched_spans = []

    for match in _CITATION_PATTERN.finditer(answer):
        source = match.group("source").strip()
        page = int(match.group("page"))
        pair = (source, page)
        citations.append({
            "source": source,
            "page": page,
            "supported": pair in available,
        })
        matched_spans.append(match.span())

    remainder = answer
    for start, end in reversed(matched_spans):
        remainder = remainder[:start] + (" " * (end - start)) + remainder[end:]

    malformed = bool(_SOURCE_LINE_PATTERN.search(remainder))
    has_document_claim = bool(answer.strip()) and not _ABSTENTION_PATTERN.search(answer)
    missing = has_document_claim and not citations

    return {
        "citations": citations,
        "missing": missing,
        "malformed": malformed,
        "unsupported": [
            citation for citation in citations if not citation["supported"]
        ],
        "passed": bool(citations) and not missing and not malformed
        and all(citation["supported"] for citation in citations),
    }
