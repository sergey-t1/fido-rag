from datetime import datetime

from experiment_log import record_experiment
from generation import generate_answer
from retrieval import DEFAULT_MODE, TOP_K, load_retriever


def main():
    retriever = load_retriever()

    print(f"RAG Assistant ready. Loaded {retriever.vectors.ntotal} vectors, {DEFAULT_MODE} search.")
    print("Enter a question (type 'exit' to quit).")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            break

        if not question:
            continue

        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            results = retriever.search(question, top_k=TOP_K)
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
            generation = generate_answer(question, results)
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
            answer=generation.answer,
            timestamp=timestamp,
        )

        print("\nAnswer:")
        print(generation.answer)


if __name__ == "__main__":
    main()
