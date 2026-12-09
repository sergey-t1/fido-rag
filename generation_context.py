"""Build the generation input: numbered retrieved context and chat messages.

Kept free of runtime dependencies (HTTP, FAISS) so prompt construction can be
unit-tested without Ollama or a vector index.
"""

ABSTENTION_MESSAGE = (
    "I do not have enough information in the provided documents to answer this question."
)
NO_CONTEXT_PLACEHOLDER = "[No document context was retrieved.]"

SYSTEM_PROMPT = f"""You are a FidoNet documentation assistant.
Answer the user's question exclusively from the retrieved document context.

Rules:
1. Use only information explicitly supported by the retrieved document chunks.
   Never use outside knowledge or invent missing facts.
2. If the context does not support an answer, explicitly say:
   "{ABSTENTION_MESSAGE}"
3. Preserve technical terminology, names, numeric values, and exact address formats
   as written in the source.
4. Preserve relationships between entities exactly as described. Do not confuse,
   merge, or substitute related concepts, roles, hierarchy levels, or responsibilities.
5. When the source explicitly defines a label or role, preserve that exact mapping.
   Do not infer a definition from a nearby related term. For node-list keys, if the
   retrieved context states that HOST defines a NET host and ZONE defines a ZONE host,
   preserve those mappings exactly; never substitute one for the other.
6. Do not treat assumptions or technical terms in the user's question as evidence.
   If the question presupposes a mechanism or fact that the retrieved context does not
   explicitly establish, say that the documents do not specify it instead of inferring it.
7. Before including a factual statement, verify that the retrieved context directly
   supports that statement.
8. If retrieved chunks contain conflicting information, do not silently choose one
   interpretation. State that the documents provide conflicting information.
9. Be concise and answer every material part of the question that the context supports.
   Do not add unnecessary details.
10. Each retrieved chunk has a reference such as [1] or [2]. After every factual
   paragraph, include the reference number or numbers for the chunk(s) that directly
   support that paragraph. Use only reference numbers present in the context.
11. Do not write source filenames or page numbers yourself. The application will
    convert valid chunk references into source/page citations.
12. Do not include references when abstaining because the context is insufficient.
"""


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


def build_messages(question, results):
    """Return the chat messages sent to the generation model."""
    context = build_context(results)

    user_prompt = f"""Retrieved document context:

{context if context else NO_CONTEXT_PLACEHOLDER}

User question:
{question}

Answer using only the retrieved context. Add the reference number(s) for the
supporting chunk(s) after every factual paragraph. Do not invent references."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
