import sys
import json
from pathlib import Path

import time

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    generate_query_embedding,
    retrieve_chunks,
    answer_question,
    REFUSAL_MESSAGE,
)


def evaluate_retrieval(dataset, chunks):

    answerable_count = 0
    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks = []

    for item in dataset:
        if not item["answerable"]:
            continue

        answerable_count += 1

        query_embedding = generate_query_embedding(item["question"])

        results = retrieve_chunks(chunks, query_embedding, top_k=5)

        retrieved_pages = [chunk["page"] for chunk in results]

        gold_pages = set(item["gold_pages"])

        # Calculate hit-rate at different K values
        for k in hits:
            if gold_pages.intersection(retrieved_pages[:k]):
                hits[k] += 1

        # Calculate reciprocal rank
        reciprocal_rank = 0.0

        for rank, page in enumerate(retrieved_pages, start=1):
            if page in gold_pages:
                reciprocal_rank = 1 / rank
                break

        reciprocal_ranks.append(reciprocal_rank)

        print(f"\nQuestion ID: {item['id']}")
        print(f"Question: {item['question']}")
        print(f"Gold pages: {item['gold_pages']}")
        print(f"Retrieved pages: {retrieved_pages}")
        print(f"Top score: {results[0]['score']:.4f}")
        print(f"Hit@5: {int(reciprocal_rank > 0)}")
        print(f"Reciprocal rank: {reciprocal_rank:.4f}")

    print("\n--- Retrieval Evaluation Results ---")
    print("Answerable questions:", answerable_count)

    for k, count in hits.items():
        hit_rate = count / answerable_count
        print(f"Hit-rate@{k}: {hit_rate:.2%}")

    mrr = sum(reciprocal_ranks) / answerable_count

    print(f"MRR@5: {mrr:.4f}")


def evaluate_answers(dataset, chunks):

    results = []

    for item in dataset:
        print(f"\nQuestion ID: {item['id']}")
        print(f"Question: {item['question']}")

        start = time.perf_counter()

        answer, sources = answer_question(item["question"], chunks)

        latency_ms = (time.perf_counter() - start) * 1000

        refused = answer.strip() == REFUSAL_MESSAGE

        citation_valid = bool(sources) if not refused else None

        print("\nExpected answer:", item["gold_answer"])
        print("Generated answer:", answer)
        print("Refused:", refused)
        print("Citation valid:", citation_valid)
        print(f"Latency: {latency_ms:.2f} ms")

        if not item["answerable"]:
            correct = int(refused)

        elif refused:
            correct = 0

        else:
            while True:
                score = input("Is the answer correct? (1/0): ").strip()

                if score in {"0", "1"}:
                    correct = int(score)
                    break

                print("Enter only 1 or 0.")

        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "gold_answer": item["gold_answer"],
                "answer": answer,
                "sources": sources,
                "correct": correct,
                "refused": refused,
                "citation_valid": citation_valid,
                "latency_ms": latency_ms,
            }
        )

    answerable = [r for r in results if r["answerable"]]

    unanswerable = [r for r in results if not r["answerable"]]

    generated = [r for r in results if not r["refused"]]

    accuracy = sum(r["correct"] for r in answerable) / len(answerable)

    refusal_accuracy = sum(r["refused"] for r in unanswerable) / len(unanswerable)

    false_refusal_rate = sum(r["refused"] for r in answerable) / len(answerable)

    citation_rate = (
        sum(r["citation_valid"] for r in generated) / len(generated)
        if generated
        else None
    )

    average_latency = sum(r["latency_ms"] for r in results) / len(results)

    print("\n--- Answer Evaluation Results ---")
    print(f"Answer correctness: {accuracy:.2%}")
    print(f"Refusal accuracy: {refusal_accuracy:.2%}")
    print(f"False refusal rate: {false_refusal_rate:.2%}")

    if citation_rate is not None:
        print(f"Citation validity: {citation_rate:.2%}")
    else:
        print("Citation validity: N/A")

    print(f"Average latency: {average_latency:.2f} ms")

    return results


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = load_or_create_embeddings(document_path)

    evaluate_answers(dataset, chunks)
