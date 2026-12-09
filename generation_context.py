def build_context(results):
    """Format retrieved chunks with stable one-based evidence references."""
    context_parts = []

    for reference, result in enumerate(results, start=1):
        chunk = result["chunk"]
        metadata = chunk["metadata"]

        context_parts.append(
            f"[{reference}] Source: {metadata['source']}\n"
            f"Page: {metadata['page']}\n"
            f"Content:\n{chunk['text']}"
        )

    return "\n\n---\n\n".join(context_parts)
