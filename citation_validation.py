"""Chunk-reference citations: checking what the model cited, and rendering it.

The model is asked to cite retrieved chunks by number, e.g. ``[1]`` or ``[1, 2]``.
Two separate concerns live here:

* ``check_citations`` inspects the *raw* model output. It measures what the model
  itself cited, so text the application adds afterwards can never make a check pass.
* ``render_evidence_references`` turns valid references into source/page citations
  for display. When the model cited nothing, it lists the retrieved sources and
  labels them as not cited by the model.

Both checks are about traceability, not about whether a cited chunk actually
supports the claim.
"""

import re


# One or more adjacent reference groups: "[1]", "[1, 2]", "[1][2]", "[1] [2]".
_REFERENCE_RUN = re.compile(r"[ \t]*(?:\[\s*\d+(?:\s*,\s*\d+)*\s*\][ \t]*)+")
_NUMBER = re.compile(r"\d+")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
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


def _paragraphs(text):
    return [part.strip() for part in _PARAGRAPH_BREAK.split(text or "") if part.strip()]


def _references(text):
    """All reference numbers in order of appearance."""
    return [
        int(number)
        for run in _REFERENCE_RUN.finditer(text)
        for number in _NUMBER.findall(run.group(0))
    ]


def _is_reference_only(paragraph):
    return bool(_references(paragraph)) and not _REFERENCE_RUN.sub("", paragraph).strip()


def _is_valid(reference, results):
    if not 1 <= reference <= len(results):
        return False
    metadata = results[reference - 1]["chunk"]["metadata"]
    return bool(metadata.get("source")) and metadata.get("page") is not None


def _source_page(reference, results):
    metadata = results[reference - 1]["chunk"]["metadata"]
    return metadata["source"], metadata["page"]


def _unique(items):
    return list(dict.fromkeys(items))


def check_citations(raw_answer, results):
    """Check the chunk references the model wrote in its raw answer.

    A paragraph counts as cited when it contains at least one valid reference, or
    when a line holding only references follows it before any other citation.
    Paragraphs that only decline to answer need no reference. The check passes
    when every other paragraph is cited and no reference is out of range.
    """
    paragraphs = _paragraphs(raw_answer)
    all_references = _references(raw_answer or "")
    valid = [ref for ref in all_references if _is_valid(ref, results)]
    invalid = _unique(ref for ref in all_references if not _is_valid(ref, results))

    factual, cited = [], []
    uncited_run = []  # factual paragraphs since the last one that carried a valid reference
    for paragraph in paragraphs:
        has_valid = any(_is_valid(ref, results) for ref in _references(paragraph))
        if _is_reference_only(paragraph):
            # A line holding only references (e.g. "[1] [2]" after a list) cites the
            # paragraphs written since the previous citation.
            if has_valid:
                cited.extend(uncited_run)
                uncited_run = []
            continue
        if is_abstention(paragraph) and not _references(paragraph):
            continue
        factual.append(paragraph)
        if has_valid:
            cited.append(paragraph)
            uncited_run = []
        else:
            uncited_run.append(paragraph)

    abstained = bool(paragraphs) and not factual
    required = bool(factual)
    if not required:
        status = "not_required"
    elif len(cited) == len(factual) and not invalid:
        status = "passed"
    else:
        status = "failed"

    return {
        "status": status,
        "required": required,
        "abstained": abstained,
        "model_cited": bool(valid),
        "factual_paragraphs": len(factual),
        "cited_paragraphs": len(cited),
        "cited_pages": _unique(_source_page(ref, results) for ref in valid),
        "invalid_references": invalid,
    }


def _format_pages(pairs):
    by_source = {}
    for source, page in pairs:
        by_source.setdefault(source, []).append(str(page))
    return "; ".join(f"{source}, p. {', '.join(pages)}" for source, pages in by_source.items())


def _retrieved_pages(results):
    return _unique(
        _source_page(reference, results)
        for reference in range(1, len(results) + 1)
        if _is_valid(reference, results)
    )


def render_evidence_references(raw_answer, results):
    """Move valid references to the end of their paragraph as source/page citations.

    Out-of-range references stay visible in the text so they are not hidden.
    """
    answer = (raw_answer or "").strip()
    if not answer:
        return answer

    if not any(_is_valid(ref, results) for ref in _references(answer)):
        pairs = _retrieved_pages(results)
        if is_abstention(answer) or not pairs:
            return answer
        return f"{answer}\n\nRetrieved sources (not cited by the model): {_format_pages(pairs)}"

    rendered = []
    for paragraph in _paragraphs(answer):
        valid_pairs = []

        def strip_valid(match):
            numbers = [int(number) for number in _NUMBER.findall(match.group(0))]
            invalid = [number for number in numbers if not _is_valid(number, results)]
            valid_pairs.extend(
                _source_page(number, results)
                for number in numbers if _is_valid(number, results)
            )
            if invalid:
                return " [" + ", ".join(map(str, invalid)) + "] "
            return " "

        text = _REFERENCE_RUN.sub(strip_valid, paragraph)
        text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = "\n".join(line.strip() for line in text.splitlines()).strip()
        if valid_pairs:
            text += f"\n(Sources: {_format_pages(_unique(valid_pairs))})"
        rendered.append(text)

    return "\n\n".join(rendered)
