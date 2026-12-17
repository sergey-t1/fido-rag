"""Structured answers: the model returns JSON that ties every paragraph to its chunks.

With Ollama's `format` set to the JSON schema below, constrained decoding makes
the model return valid JSON in which every paragraph lists at least one chunk
number and only numbers that exist. The answer is then rendered as text with
`[n]` references, so citation checks, page rendering and the judge work the same
way for both answer formats.
"""

import json
import re

from generation_context import ABSTENTION_MESSAGE


STRUCTURED_SYSTEM_PROMPT = """You are a documentation assistant.
Answer the user's question only from the retrieved document chunks, numbered [1], [2] and so on.

Return a JSON object:
- "answerable": true when the chunks contain information that answers the question, including
  information that shows an assumption in the question is wrong. false only when the chunks say nothing
  relevant; then "paragraphs" is empty.
- "paragraphs": the answer, one item per paragraph or list item. Each item gives facts from the chunks
  in "text" and the numbers of the chunks that support it in "sources". A paragraph explains one point
  completely, usually in two to four sentences, with the conditions, exceptions, numbers and examples
  the chunks give. Do not write introductions, summaries or remarks about the documents; every item
  must state facts.
- "conflicts": when chunks give different values or statements for the same thing, one item that
  describes the difference, with the numbers of all chunks involved in "sources". Otherwise empty.

Rules:
1. Use only facts stated in the chunks. Never use outside knowledge or invent missing facts.
2. Keep technical terms, names, numbers and formats exactly as written in the chunks.
3. Answer every part of the question. Include the relevant details from every chunk that bears on
   the question, not only from the first one.
4. Do not treat assumptions in the question as evidence. If the question assumes something that the
   chunks contradict, answer by stating what the chunks say instead.
5. Do not write chunk numbers, file names or page numbers inside "text"; put chunk numbers in "sources".
"""

STRUCTURED_USER_INSTRUCTION = "Answer with the JSON object described in the instructions."

_INLINE_REFERENCES = re.compile(r"\s*\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


class AnswerFormatError(ValueError):
    """The model output is not a valid structured answer."""


def answer_schema(chunk_count):
    """JSON schema for a structured answer over `chunk_count` numbered chunks."""
    reference = {"type": "integer"}
    if chunk_count:
        reference["enum"] = list(range(1, chunk_count + 1))
    return {
        "type": "object",
        "properties": {
            "answerable": {"type": "boolean"},
            "paragraphs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "sources": {"type": "array", "items": reference, "minItems": 1},
                    },
                    "required": ["text", "sources"],
                },
            },
            "conflicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "sources": {"type": "array", "items": reference, "minItems": 2},
                    },
                    "required": ["description", "sources"],
                },
            },
        },
        "required": ["answerable", "paragraphs", "conflicts"],
    }


def _sources(item, chunk_count):
    sources = item.get("sources")
    if not isinstance(sources, list) or not sources:
        raise AnswerFormatError("an item has no sources")
    if any(not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= chunk_count for n in sources):
        raise AnswerFormatError(f"sources {sources} are outside 1..{chunk_count}")
    return sorted(set(sources))


def parse_structured(content, chunk_count):
    """Parse and validate model output; returns {"answerable", "paragraphs", "conflicts"}."""
    try:
        data = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise AnswerFormatError(f"not valid JSON: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("answerable"), bool):
        raise AnswerFormatError("missing boolean 'answerable'")

    paragraphs = []
    for item in data.get("paragraphs") or []:
        text = _INLINE_REFERENCES.sub("", str(item.get("text", ""))).strip() if isinstance(item, dict) else ""
        if text:
            paragraphs.append({"text": text, "sources": _sources(item, chunk_count)})

    conflicts = []
    for item in data.get("conflicts") or []:
        description = str(item.get("description", "")).strip() if isinstance(item, dict) else ""
        if description:
            conflicts.append({"description": description, "sources": _sources(item, chunk_count)})

    return {"answerable": data["answerable"], "paragraphs": paragraphs, "conflicts": conflicts}


def _references(sources):
    return "".join(f"[{n}]" for n in sources)


def to_reference_text(answer):
    """Render a parsed answer as text with [n] references after each block.

    Consecutive list items with the same sources form one block, so the page
    citation is written once after the list rather than after every item.
    """
    if not answer["answerable"] or not answer["paragraphs"]:
        return ABSTENTION_MESSAGE

    blocks = []  # [lines, sources, is_list]
    for paragraph in answer["paragraphs"]:
        is_list = bool(_LIST_ITEM.match(paragraph["text"]))
        if blocks and is_list and blocks[-1][2] and blocks[-1][1] == paragraph["sources"]:
            blocks[-1][0].append(paragraph["text"])
        else:
            blocks.append([[paragraph["text"]], paragraph["sources"], is_list])

    parts = [f"{chr(10).join(lines)} {_references(sources)}" for lines, sources, _ in blocks]
    for conflict in answer["conflicts"]:
        parts.append(f"The documents disagree: {conflict['description']} {_references(conflict['sources'])}")
    return "\n\n".join(parts)
