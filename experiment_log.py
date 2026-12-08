from datetime import datetime
import json
from pathlib import Path
import re


LOG_PATH = Path(__file__).resolve().parent / "RAG_EXPERIMENT_LOG.md"
CHUNKS_PATH = Path(__file__).resolve().parent / "storage" / "chunks.json"
STATUS_START = "<!-- AUTO_STATUS_START -->"
STATUS_END = "<!-- AUTO_STATUS_END -->"
NEXT_STEPS_START = "<!-- AUTO_NEXT_STEPS_START -->"
NEXT_STEPS_END = "<!-- AUTO_NEXT_STEPS_END -->"
ENTRIES_START = "<!-- EXPERIMENT_ENTRIES_START -->"
ENTRIES_END = "<!-- EXPERIMENT_ENTRIES_END -->"


def _code_fence(text):
    longest_run = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest_run + 1)


def _replace_marked_section(content, start_marker, end_marker, replacement):
    start = content.index(start_marker) + len(start_marker)
    end = content.index(end_marker, start)
    return content[:start] + "\n" + replacement.rstrip() + "\n" + content[end:]


def _citation_spans(answer):
    if not answer:
        return []

    source_labeled = re.compile(
        r"source\s*:\s*[\w][\w .-]*?\.pdf\s*[,/|;]?\s*"
        r"(?:page|p\.?)\s*[:#]?\s*\d+",
        re.IGNORECASE,
    )
    source_first = re.compile(
        r"[\w.-]+\.pdf\s*[,/|;]?\s*(?:page|p\.?)\s*[:#]?\s*\d+",
        re.IGNORECASE,
    )
    page_first = re.compile(
        r"(?:page|p\.?)\s*[:#]?\s*\d+\s*[,/|;]?\s*"
        r"[\w.-]+\.pdf",
        re.IGNORECASE,
    )

    matches = [
        match
        for pattern in (source_labeled, source_first, page_first)
        for match in pattern.finditer(answer)
    ]
    matches.sort(key=lambda match: (match.start(), -(match.end() - match.start())))
    citations = []
    last_end = -1
    for match in matches:
        if match.start() < last_end:
            continue
        citations.append(match.group(0).strip())
        last_end = match.end()
    return list(dict.fromkeys(citations))


def _format_experiment(timestamp, question, results, generation_status, answer, errors):
    lines = [
        f"### Query — {timestamp}",
        "",
        "#### Query Details",
        "",
        "**Exact user question:**",
        "",
    ]
    fence = _code_fence(question)
    lines.extend([fence, question, fence, "", f"**Generation completed successfully:** {generation_status}", ""])

    if errors:
        lines.extend(["**Execution errors:**", ""])
        lines.extend(f"- `{error}`" for error in errors)
        lines.append("")
    else:
        lines.extend(["**Execution errors:** None", ""])

    lines.extend(["#### Retrieved Chunks", ""])
    if results:
        for rank, result in enumerate(results, start=1):
            chunk = result["chunk"]
            metadata = chunk["metadata"]
            lines.extend([
                f"##### Rank {rank}",
                "",
                f"- **Similarity score:** `{result['score']:.6f}`",
                f"- **Source filename:** `{metadata['source']}`",
                f"- **Original PDF page:** {metadata['page']}",
                f"- **Chunk ID:** `{chunk.get('id', 'unknown')}`",
                "",
                "**Full retrieved chunk text:**",
                "",
            ])
            text_fence = _code_fence(chunk["text"])
            lines.extend([text_fence, chunk["text"], text_fence, ""])
    else:
        lines.extend(["No chunks were retrieved.", ""])

    lines.extend(["#### Generation Result", ""])
    if answer is not None:
        citations = _citation_spans(answer)
        lines.append("**Source citations detected in the answer:**")
        lines.append("")
        if citations:
            lines.extend(f"- {citation}" for citation in citations)
        else:
            lines.append("No source/page citation pattern detected; see the verbatim answer below.")
        lines.extend(["", "**Generated answer (verbatim):", ""])
        answer_fence = _code_fence(answer)
        lines.extend([answer_fence, answer, answer_fence, ""])
    else:
        lines.extend(["No generated answer was available.", ""])

    return "\n".join(lines).rstrip() + "\n"


def _index_status(chunks_path=None):
    chunks_path = chunks_path or CHUNKS_PATH
    try:
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return "Index status is unknown (chunks.json is unavailable or invalid)."

    if not isinstance(chunks, list):
        return "Index status is unknown (chunks.json has an invalid structure)."

    sources = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        metadata = chunk.get("metadata")
        if not isinstance(metadata, dict):
            continue
        source = metadata.get("source")
        if isinstance(source, str) and source.strip():
            sources.add(source)
    sources = sorted(sources)
    source_text = ", ".join(sources) if sources else "no source filenames recorded"
    return f"Current index metadata: {len(chunks)} chunks; source files: {source_text}."


def _status_text(timestamp, question, results, generation_status, errors, chunks_path=None):
    if errors:
        outcome = "latest query encountered an execution error"
    elif not results:
        outcome = "latest query retrieved no chunks"
    elif generation_status == "Yes":
        outcome = "latest query retrieved chunks and generation completed"
    else:
        outcome = "latest query retrieved chunks; generation did not complete"

    return (
        f"Retrieval experiment logging is active. {_index_status(chunks_path)} "
        f"Latest run: {timestamp}; {outcome}."
    )


def _next_steps(results, generation_status, errors):
    if errors:
        first = "Inspect the execution error recorded in the latest experiment and resolve its cause."
    elif not results:
        first = "Inspect why the latest query retrieved no chunks before evaluating generation."
    else:
        first = "Review the latest retrieved chunks against the relevant expected facts in `rag_golden_set.md`."

    if generation_status == "Yes":
        second = "Manually assess the generated answer and source/page citations; record conclusions only after review."
    else:
        second = "Run or repair generation for queries with retrieved chunks, then review answer citations manually."

    return "\n".join([
        f"1. {first}",
        f"2. {second}",
        "3. Run the remaining Golden Set questions and continue appending results without overwriting prior entries.",
    ])


def record_experiment(question, results, generation_status, answer=None, errors=None, timestamp=None):
    timestamp = timestamp or datetime.now().astimezone().isoformat(timespec="seconds")
    errors = errors or []
    content = LOG_PATH.read_text(encoding="utf-8")
    entry = _format_experiment(timestamp, question, results, generation_status, answer, errors)

    entries_start = content.index(ENTRIES_START) + len(ENTRIES_START)
    entries_end = content.index(ENTRIES_END, entries_start)
    existing_entries = content[entries_start:entries_end].strip()
    separator = "\n\n" if existing_entries else "\n"
    content = (
        content[:entries_end]
        + separator
        + entry.rstrip()
        + "\n"
        + content[entries_end:]
    )

    content = _replace_marked_section(
        content,
        STATUS_START,
        STATUS_END,
        _status_text(timestamp, question, results, generation_status, errors),
    )
    content = _replace_marked_section(
        content,
        NEXT_STEPS_START,
        NEXT_STEPS_END,
        _next_steps(results, generation_status, errors),
    )
    LOG_PATH.write_text(content, encoding="utf-8")

