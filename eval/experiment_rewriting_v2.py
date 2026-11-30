import sys
import json
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    build_keyword_index,
    rewrite_query,
    SIMILARITY_THRESHOLD,
)

from experiment_query_rewriting import evaluate_query

TEST_IDS = {"q011", "q013", "q014", "q015", "q018"}

DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset_v2.json"

    previous_path = ROOT_DIR / "eval" / "results" / "query_rewriting_results.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    with previous_path.open(encoding="utf-8") as file:
        previous = json.load(file)

    previous_results = {item["id"]: item for item in previous["question_results"]}

    chunks = load_or_create_embeddings(document_path)

    keyword_index = build_keyword_index(chunks)

    results = []

    for item in dataset:
        if item["id"] not in TEST_IDS:
            continue

        question = item["question"]

        old = previous_results[item["id"]]

        start = time.perf_counter()

        rewritten = rewrite_query(question, document_hint=DOCUMENT_HINT)

        rewrite_latency_ms = (time.perf_counter() - start) * 1000

        if rewritten == question:
            current = old["original"].copy()

        else:
            current = evaluate_query(rewritten, item, chunks, keyword_index)

        current["rewrite_latency_ms"] = rewrite_latency_ms

        print("\n" + "=" * 50)

        print("Question ID:", item["id"])
        print("Original:", question)
        print("Previous rewrite:", old["rewritten"]["query"])
        print("New rewrite:", rewritten)

        for label, result in [
            ("Original", old["original"]),
            ("Rewrite V1", old["rewritten"]),
            ("Rewrite V2", current),
        ]:
            print(f"\n{label}")
            print(f"Similarity: {result['top_score']:.4f}")
            print("Gold-page rank:", result["first_correct_rank"])
            print("Guardrail passed:", result["guardrail_passed"])
            print("Retrieved pages:", result["retrieved_pages"])

        print(f"\nRewrite latency: {rewrite_latency_ms:.2f} ms")

        results.append(
            {
                "id": item["id"],
                "answerable": item["answerable"],
                "original": old["original"],
                "rewrite_v1": old["rewritten"],
                "rewrite_v2": current,
            }
        )

    output = {
        "document_hint": DOCUMENT_HINT,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "question_results": results,
    }

    results_path = ROOT_DIR / "eval" / "results" / "query_rewriting_results_v2.json"

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nResults saved:", results_path)
