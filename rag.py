from datetime import datetime


from citation_validation import render_evidence_references
from generation_context import build_context
from experiment_log import record_experiment
from retrieval import load_index, search


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
GENERATION_MODEL = "qwen2.5:3b"
TOP_K = 3

SYSTEM_PROMPT = """You are a FidoNet documentation assistant.
Answer the user's question exclusively from the retrieved document context.

Rules:
1. Use only information explicitly supported by the retrieved document chunks.
   Never use outside knowledge or invent missing facts.
2. If the context does not support an answer, explicitly say:
   "I do not have enough information in the provided documents to answer this question."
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


def generate_answer(question, results):
    import requests

    context = build_context(results)

    user_prompt = f"""Retrieved document context:

{context if context else "[No document context was retrieved.]"}

User question:
{question}

Answer using only the retrieved context. Add the reference number(s) for the
supporting chunk(s) after every factual paragraph. Do not invent references."""

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": GENERATION_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        },
        timeout=180,
    )
    response.raise_for_status()

    raw_answer = response.json()["message"]["content"]
    return render_evidence_references(raw_answer, results)


def main():
    index, chunks = load_index()

    print(f"RAG Assistant ready. Loaded {index.ntotal} vectors.")
    print("Enter a question (type 'exit' to quit).")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            break

        if not question:
            continue

        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            results = search(question, index, chunks, top_k=TOP_K)
        except Exception as error:
            record_experiment(
                question,
                [],
                generation_status="Not completed (retrieval failed)",
                errors=[f"{type(error).__name__}: {error}"],
                timestamp=timestamp,
            )
            raise

        if not results:
            record_experiment(
                question,
                results,
                generation_status="Not run (no retrieved chunks)",
                timestamp=timestamp,
            )
            print("No relevant context found.")
            continue

        try:
            answer = generate_answer(question, results)
        except Exception as error:
            record_experiment(
                question,
                results,
                generation_status="No",
                errors=[f"{type(error).__name__}: {error}"],
                timestamp=timestamp,
            )
            raise

        record_experiment(
            question,
            results,
            generation_status="Yes",
            answer=answer,
            timestamp=timestamp,
        )

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
