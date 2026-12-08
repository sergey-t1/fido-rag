from datetime import datetime

import requests

from experiment_log import record_experiment
from retrieval import load_index, search


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
GENERATION_MODEL = "qwen2.5:3b"
TOP_K = 3


def generate_answer(question, results):
    context_parts = []

    for result in results:
        chunk = result["chunk"]
        metadata = chunk["metadata"]

        context_parts.append(
            f"Source: {metadata['source']}\n"
            f"Page: {metadata['page']}\n"
            f"Content:\n{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    system_prompt = """You are a corporate AI Knowledge Assistant.
Answer the user's questions exclusively based on the provided context.

Rules:
1. Do not invent facts or use external knowledge.
2. If the answer is not available in the context, clearly state that you do not have enough information to answer.
3. Always respond in English, regardless of the language of the user's question.
4. Be concise, specific, and avoid unnecessary information.
5. When using information from a document, always cite its source and page number.
"""

    user_prompt = f"""Context from documents:

{context}

User question:
{question}

Answer the question using only the provided context. Include the source and page number."""

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": GENERATION_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        },
        timeout=180,
    )
    response.raise_for_status()

    return response.json()["message"]["content"]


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
