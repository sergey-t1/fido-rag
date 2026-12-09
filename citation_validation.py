"""Validate and render citations against the context supplied to the generator."""

import re


_CITATION_PATTERN = re.compile(
    r"Source:\s*(?P<source>[^\n,;|]+?\.pdf)\s*"
    r"(?:[,/|;]\s*|\n\s*)"
    r"Page:\s*(?P<page>\d+)\b",
    re.IGNORECASE,
)
_SOURCE_LINE_PATTERN = re.compile(r"^\s*Source:\s*.*?\.pdf\s*$", re.IGNORECASE | re.MULTILINE)
_REFERENCE_PATTERN = re.compile(r"\[(?P<reference>\d+)\]")
_ABSTENTION_PATTERN = re.compile(
    r"\b(?:i do not have enough information|"
    r"the provided context does not contain|"
    r"cannot answer from the provided context|"
    r"not enough information in the provided documents)\b",
    re.IGNORECASE,
)


def is_abstention(answer):
    """Phrase-based signal that the model declined to answer; not a semantic check."""
    return bool(_ABSTENTION_PATTERN.search(answer or ""))


def _context_source_pages(results):
    """Return unique source/page pairs in retrieval order."""
    pairs = []
    seen = set()
    for result in results:
        metadata = result["chunk"]["metadata"]
        pair = (metadata.get("source"), metadata.get("page"))
        if pair[0] and pair[1] is not None and pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def render_evidence_references(answer, results):
    """Render model-selected chunk references using application-owned metadata.

    If the model omits references entirely, append a clearly labelled list of
    retrieved sources. This guarantees traceability without pretending that
    the model selected claim-level citations. Invalid model references remain
    visible and are rejected by validate_citations.
    """
    answer = (answer or "").strip()
    if not answer or is_abstention(answer):
        return answer

    references = list(_REFERENCE_PATTERN.finditer(answer))
    if not references:
        pairs = _context_source_pages(results)
        if not pairs:
            return answer
        source_lines = "\n".join(
            f"Source: {source}\nPage: {page}" for source, page in pairs
        )
        return f"{answer}\n\nRetrieved sources:\n{source_lines}"

    def replace_reference(match):
        reference = int(match.group("reference"))
        if reference < 1 or reference > len(results):
            return match.group(0)

        metadata = results[reference - 1]["chunk"]["metadata"]
        source = metadata.get("source")
        page = metadata.get("page")
        if not source or page is None:
            return match.group(0)

        return f"\nSource: {source}\nPage: {page}"

    rendered = _REFERENCE_PATTERN.sub(replace_reference, answer)
    rendered = rendered.replace(" \nSource:", "\nSource:")
    return rendered.strip()


def validate_citations(answer, results):
    """Check citation traceability, not whether each claim is factually supported."""
    answer = answer or ""
    available = set(_context_source_pages(results))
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
    invalid_references = [
        int(match.group("reference"))
        for match in _REFERENCE_PATTERN.finditer(answer)
        if int(match.group("reference")) < 1
        or int(match.group("reference")) > len(results)
    ]
    abstained = is_abstention(answer)
    has_document_claim = bool(answer.strip()) and not abstained
    missing = has_document_claim and not citations
    required = has_document_claim
    passed = (
        bool(citations)
        and not missing
        and not malformed
        and not invalid_references
        and all(citation["supported"] for citation in citations)
    ) if required else None

    return {
        "citations": citations,
        "required": required,
        "status": ("passed" if passed else "failed") if required else "not_required",
        "missing": missing,
        "malformed": malformed,
        "unsupported": [
            citation for citation in citations if not citation["supported"]
        ],
        "invalid_references": invalid_references,
        "passed": passed,
    }
