from datetime import datetime


from citation_validation import render_evidence_references
from generation_context import build_messages
from experiment_log import record_experiment
from retrieval import load_index, search


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
GENERATION_MODEL = "qwen2.5:3b"
TOP_K = 3


def generate_answer(question, results):
    import requests

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": GENERATION_MODEL,
            "messages": build_messages(question, results),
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
