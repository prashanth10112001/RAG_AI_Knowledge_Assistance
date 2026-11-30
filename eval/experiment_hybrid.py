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
    keyword_search,
    hybrid_search,
)

SEARCH_MODES = ["vector", "keyword", "hybrid"]


def evaluate_search(dataset, chunks, query_embeddings, keyword_index, search_mode):

    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks = []
    retrieval_times = []
    question_metrics = []

    for item in dataset:
        if not item["answerable"]:
            continue

        question = item["question"]
        query_embedding = query_embeddings[item["id"]]

        start = time.perf_counter()

        if search_mode == "vector":
            results = retrieve_chunks(chunks, query_embedding, top_k=5)

        elif search_mode == "keyword":
            results = keyword_search(question, chunks, keyword_index, top_k=5)

            results = [chunk for chunk in results if chunk["keyword_score"] > 0]

        else:
            results = hybrid_search(
                question, chunks, query_embedding, keyword_index, top_k=5
            )

        latency_ms = (time.perf_counter() - start) * 1000

        retrieval_times.append(latency_ms)

        retrieved_pages = [chunk["page"] for chunk in results]

        gold_pages = set(item["gold_pages"])

        for k in hits:
            if gold_pages.intersection(retrieved_pages[:k]):
                hits[k] += 1

        reciprocal_rank = 0.0
        first_correct_rank = None

        for rank, page in enumerate(retrieved_pages, start=1):
            if page in gold_pages:
                reciprocal_rank = 1 / rank
                first_correct_rank = rank
                break

        reciprocal_ranks.append(reciprocal_rank)

        question_metrics.append(
            {
                "id": item["id"],
                "gold_pages": item["gold_pages"],
                "retrieved_pages": retrieved_pages,
                "first_correct_rank": first_correct_rank,
                "reciprocal_rank": reciprocal_rank,
                "retrieval_ms": latency_ms,
            }
        )

        print(
            f"{item['id']} | "
            f"Gold: {item['gold_pages']} | "
            f"Retrieved: {retrieved_pages} | "
            f"First hit: {first_correct_rank}"
        )

    count = len(reciprocal_ranks)

    return {
        "search_mode": search_mode,
        "hit_rate_at_1": hits[1] / count,
        "hit_rate_at_3": hits[3] / count,
        "hit_rate_at_5": hits[5] / count,
        "mrr_at_5": sum(reciprocal_ranks) / count,
        "average_retrieval_ms": (sum(retrieval_times) / len(retrieval_times)),
        "question_metrics": question_metrics,
    }


if __name__ == "__main__":
    # dataset_path = ROOT_DIR / "eval" / "dataset.json"
    dataset_path = ROOT_DIR / "eval" / "dataset_v2.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = load_or_create_embeddings(document_path)

    keyword_index = build_keyword_index(chunks)

    print("Preparing query embeddings...")

    query_embeddings = {
        item["id"]: generate_query_embedding(item["question"])
        for item in dataset
        if item["answerable"]
    }

    all_results = []

    for search_mode in SEARCH_MODES:
        print("\n" + "=" * 50)
        print("Search mode:", search_mode)

        metrics = evaluate_search(
            dataset, chunks, query_embeddings, keyword_index, search_mode
        )

        all_results.append(metrics)

        print(f"\nHit@1: {metrics['hit_rate_at_1']:.2%}")
        print(f"Hit@3: {metrics['hit_rate_at_3']:.2%}")
        print(f"Hit@5: {metrics['hit_rate_at_5']:.2%}")
        print(f"MRR@5: {metrics['mrr_at_5']:.4f}")
        print(f"Retrieval latency: {metrics['average_retrieval_ms']:.4f} ms")

    # results_path = ROOT_DIR / "eval" / "results" / "hybrid_results.json"
    results_path = ROOT_DIR / "eval" / "results" / "hybrid_results_v2.json"

    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\nResults saved:", results_path)
