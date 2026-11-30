import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    generate_query_embedding,
    retrieve_chunks,
    SIMILARITY_THRESHOLD,
)


def collect_similarity_scores(dataset, chunks):

    results = []

    for item in dataset:
        query_embedding = generate_query_embedding(item["question"])

        retrieved = retrieve_chunks(chunks, query_embedding, top_k=1)

        top_score = retrieved[0]["score"] if retrieved else 0.0

        passed = top_score >= SIMILARITY_THRESHOLD

        correct = passed == item["answerable"]

        result = {
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "category": item["category"],
            "top_score": top_score,
            "passed": passed,
            "correct": correct,
        }

        results.append(result)

        print(
            f"{item['id']} | "
            f"Score: {top_score:.4f} | "
            f"Answerable: {item['answerable']} | "
            f"Passed: {passed} | "
            f"{'CORRECT' if correct else 'INCORRECT'}"
        )

    return results


def evaluate_threshold(results, threshold):

    tp = tn = fp = fn = 0

    for item in results:
        actual = item["answerable"]
        predicted = item["top_score"] >= threshold

        if actual and predicted:
            tp += 1
        elif not actual and not predicted:
            tn += 1
        elif not actual and predicted:
            fp += 1
        else:
            fn += 1

    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / len(results),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "false_refusal_rate": fn / (tp + fn),
        "unanswerable_pass_rate": fp / (tn + fp),
    }


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset_v2.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = load_or_create_embeddings(document_path)

    print("\n--- Collecting Similarity Scores ---")

    results = collect_similarity_scores(dataset, chunks)

    current_metrics = evaluate_threshold(results, SIMILARITY_THRESHOLD)

    print("\n--- Current Threshold Results ---")

    for key, value in current_metrics.items():
        print(f"{key}: {value}")

    print("\n--- Threshold Sweep ---")

    threshold_results = []

    for value in range(50, 81):
        threshold = value / 100

        metrics = evaluate_threshold(results, threshold)

        threshold_results.append(metrics)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {metrics['accuracy']:.2%} | "
            f"FP: {metrics['false_positives']} | "
            f"FN: {metrics['false_negatives']}"
        )

    print("\n--- False Refusals ---")

    for item in results:
        if item["answerable"] and not item["passed"]:
            print(f"{item['id']} | {item['top_score']:.4f} | {item['question']}")

    print("\n--- Unanswerable Questions Passing ---")

    for item in results:
        if not item["answerable"] and item["passed"]:
            print(f"{item['id']} | {item['top_score']:.4f} | {item['question']}")

    output = {
        "dataset": "dataset_v2.json",
        "current_threshold_metrics": current_metrics,
        "threshold_sweep": threshold_results,
        "question_results": results,
    }

    results_path = ROOT_DIR / "eval" / "results" / "guardrail_results.json"

    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nResults saved:", results_path)
