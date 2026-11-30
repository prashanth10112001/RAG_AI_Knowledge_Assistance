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
    build_keyword_index,
    hybrid_search,
    rewrite_query,
    SIMILARITY_THRESHOLD,
)


def evaluate_query(query, item, chunks, keyword_index):

    start = time.perf_counter()

    query_embedding = generate_query_embedding(query)

    vector_results = retrieve_chunks(chunks, query_embedding, top_k=1)

    top_score = vector_results[0]["score"] if vector_results else 0.0

    retrieved = hybrid_search(query, chunks, query_embedding, keyword_index, top_k=5)

    latency_ms = (time.perf_counter() - start) * 1000

    retrieved_pages = [chunk["page"] for chunk in retrieved]

    gold_pages = set(item["gold_pages"])

    first_correct_rank = None

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in gold_pages:
            first_correct_rank = rank
            break

    return {
        "query": query,
        "top_score": top_score,
        "guardrail_passed": (top_score >= SIMILARITY_THRESHOLD),
        "retrieved_pages": retrieved_pages,
        "first_correct_rank": first_correct_rank,
        "reciprocal_rank": (1 / first_correct_rank if first_correct_rank else 0.0),
        "latency_ms": latency_ms,
    }


def calculate_metrics(results, mode):

    answerable = [r[mode] for r in results if r["answerable"]]

    unanswerable = [r[mode] for r in results if not r["answerable"]]

    hits = {}

    for k in [1, 3, 5]:
        hits[k] = sum(
            r["first_correct_rank"] is not None and r["first_correct_rank"] <= k
            for r in answerable
        )

    false_negatives = sum(not r["guardrail_passed"] for r in answerable)

    false_positives = sum(r["guardrail_passed"] for r in unanswerable)

    return {
        "hit_rate_at_1": hits[1] / len(answerable),
        "hit_rate_at_3": hits[3] / len(answerable),
        "hit_rate_at_5": hits[5] / len(answerable),
        "mrr_at_5": (sum(r["reciprocal_rank"] for r in answerable) / len(answerable)),
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "false_refusal_rate": (false_negatives / len(answerable)),
        "guardrail_accuracy": (
            (len(results) - false_negatives - false_positives) / len(results)
        ),
        "average_latency_ms": (
            sum(r[mode]["latency_ms"] for r in results) / len(results)
        ),
    }


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset_v2.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = load_or_create_embeddings(document_path)

    keyword_index = build_keyword_index(chunks)

    results = []

    results_path = ROOT_DIR / "eval" / "results" / "query_rewriting_results.json"

    results_path.parent.mkdir(parents=True, exist_ok=True)

    for item in dataset:
        question = item["question"]

        print("\n" + "=" * 50)
        print("Question ID:", item["id"])
        print("Original:", question)

        original_result = evaluate_query(question, item, chunks, keyword_index)

        rewrite_start = time.perf_counter()

        rewritten = rewrite_query(question)

        rewrite_latency_ms = (time.perf_counter() - rewrite_start) * 1000

        print("Rewritten:", rewritten)

        rewritten_result = evaluate_query(rewritten, item, chunks, keyword_index)

        rewritten_result["rewrite_latency_ms"] = rewrite_latency_ms

        rewritten_result["latency_ms"] += rewrite_latency_ms

        results.append(
            {
                "id": item["id"],
                "answerable": item["answerable"],
                "category": item["category"],
                "query_changed": rewritten != question,
                "original": original_result,
                "rewritten": rewritten_result,
            }
        )

        print("Original rank:", original_result["first_correct_rank"])

        print("Rewritten rank:", rewritten_result["first_correct_rank"])

        print(f"Original similarity: {original_result['top_score']:.4f}")

        print(f"Rewritten similarity: {rewritten_result['top_score']:.4f}")

        print(f"Rewrite latency: {rewrite_latency_ms:.2f} ms")

        # Save completed questions during execution
        with results_path.open("w", encoding="utf-8") as file:
            json.dump({"question_results": results}, file, indent=4)

    original_metrics = calculate_metrics(results, "original")

    rewritten_metrics = calculate_metrics(results, "rewritten")

    for mode, metrics in [
        ("Original", original_metrics),
        ("Rewritten", rewritten_metrics),
    ]:
        print(f"\n--- {mode} Query Results ---")

        print(f"Hit@1: {metrics['hit_rate_at_1']:.2%}")
        print(f"Hit@3: {metrics['hit_rate_at_3']:.2%}")
        print(f"Hit@5: {metrics['hit_rate_at_5']:.2%}")
        print(f"MRR@5: {metrics['mrr_at_5']:.4f}")
        print("False negatives:", metrics["false_negatives"])
        print("False positives:", metrics["false_positives"])
        print(f"False refusal rate: {metrics['false_refusal_rate']:.2%}")
        print(f"Guardrail accuracy: {metrics['guardrail_accuracy']:.2%}")
        print(f"Average latency: {metrics['average_latency_ms']:.2f} ms")

    output = {
        "dataset": "dataset_v2.json",
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "original_metrics": original_metrics,
        "rewritten_metrics": rewritten_metrics,
        "question_results": results,
    }

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nResults saved:", results_path)
