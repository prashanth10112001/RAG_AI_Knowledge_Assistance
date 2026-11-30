import sys
import json
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    generate_query_embedding,
    retrieve_chunks,
    build_prompt,
    generate_answer,
    validate_citations,
    REFUSAL_MESSAGE,
    SIMILARITY_THRESHOLD,
)

TOP_K_VALUES = [3, 5]


def evaluate_top_k(dataset, chunks, query_embeddings, top_k):

    results = []

    for item in dataset:
        print(f"\nQuestion: {item['question']}")

        start = time.perf_counter()

        retrieved = retrieve_chunks(chunks, query_embeddings[item["id"]], top_k=top_k)

        context_chars = 0

        if not retrieved or retrieved[0]["score"] < SIMILARITY_THRESHOLD:
            answer = REFUSAL_MESSAGE
            sources = []

        else:
            context_chars = sum(len(chunk["text"]) for chunk in retrieved)

            prompt = build_prompt(item["question"], retrieved)

            answer = generate_answer(prompt)

            answer, sources = validate_citations(answer, retrieved)

        latency_ms = (time.perf_counter() - start) * 1000

        refused = answer.strip() == REFUSAL_MESSAGE

        print("Expected:", item["gold_answer"])
        print("Answer:", answer)
        print("Context characters:", context_chars)
        print(f"Latency: {latency_ms:.2f} ms")

        if not item["answerable"]:
            correct = int(refused)

        elif refused:
            correct = 0

        else:
            while True:
                score = input("Correct? (1/0): ").strip()

                if score in {"0", "1"}:
                    correct = int(score)
                    break

        results.append(
            {
                "id": item["id"],
                "answerable": item["answerable"],
                "answer": answer,
                "sources": sources,
                "correct": correct,
                "refused": refused,
                "context_chars": context_chars,
                "latency_ms": latency_ms,
            }
        )

    answerable = [r for r in results if r["answerable"]]

    unanswerable = [r for r in results if not r["answerable"]]

    metrics = {
        "top_k": top_k,
        "answer_correctness": (sum(r["correct"] for r in answerable) / len(answerable)),
        "refusal_accuracy": (
            sum(r["refused"] for r in unanswerable) / len(unanswerable)
        ),
        "average_context_chars": (
            sum(r["context_chars"] for r in results) / len(results)
        ),
        "average_latency_ms": (sum(r["latency_ms"] for r in results) / len(results)),
        "question_results": results,
    }

    return metrics


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset.json"
    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = load_or_create_embeddings(document_path, chunk_size=500, chunk_overlap=100)

    print("Preparing query embeddings...")

    query_embeddings = {
        item["id"]: generate_query_embedding(item["question"]) for item in dataset
    }

    all_results = []

    results_path = ROOT_DIR / "eval" / "results" / "top_k_results.json"

    results_path.parent.mkdir(parents=True, exist_ok=True)

    for top_k in TOP_K_VALUES:
        print(f"\n--- Evaluating Top-K = {top_k} ---")

        metrics = evaluate_top_k(dataset, chunks, query_embeddings, top_k)

        all_results.append(metrics)

        print(f"\n--- Top-K {top_k} Results ---")
        print(f"Correctness: {metrics['answer_correctness']:.2%}")
        print(f"Refusal accuracy: {metrics['refusal_accuracy']:.2%}")
        print(f"Average context: {metrics['average_context_chars']:.2f} characters")
        print(f"Average latency: {metrics['average_latency_ms']:.2f} ms")

        with results_path.open("w", encoding="utf-8") as file:
            json.dump(all_results, file, indent=4)

    print("\nResults saved:", results_path)
