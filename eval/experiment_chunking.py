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
)

CONFIGURATIONS = [
    (800, 100),
    (500, 100),
    (1000, 150),
]


def prepare_query_embeddings(dataset):

    query_embeddings = {}

    for item in dataset:
        print(f"Embedding question: {item['id']}")

        query_embeddings[item["id"]] = generate_query_embedding(item["question"])

    return query_embeddings


def evaluate_configuration(dataset, chunks, query_embeddings):

    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks = []
    retrieval_times = []
    question_metrics = []

    for item in dataset:
        query_embedding = query_embeddings[item["id"]]

        start = time.perf_counter()

        results = retrieve_chunks(chunks, query_embedding, top_k=5)

        latency_ms = (time.perf_counter() - start) * 1000

        retrieval_times.append(latency_ms)

        retrieved_pages = [chunk["page"] for chunk in results]

        question_metrics.append(
            {
                "id": item["id"],
                "answerable": item["answerable"],
                "top_score": results[0]["score"] if results else 0.0,
                "retrieved_pages": retrieved_pages,
            }
        )

        if not item["answerable"]:
            continue

        gold_pages = set(item["gold_pages"])

        for k in hits:
            if gold_pages.intersection(retrieved_pages[:k]):
                hits[k] += 1

        reciprocal_rank = 0.0

        for rank, page in enumerate(retrieved_pages, start=1):
            if page in gold_pages:
                reciprocal_rank = 1 / rank
                break

        reciprocal_ranks.append(reciprocal_rank)

    count = len(reciprocal_ranks)

    return {
        "total_chunks": len(chunks),
        "hit_rate_at_1": hits[1] / count,
        "hit_rate_at_3": hits[3] / count,
        "hit_rate_at_5": hits[5] / count,
        "mrr_at_5": sum(reciprocal_ranks) / count,
        "average_retrieval_ms": (sum(retrieval_times) / len(retrieval_times)),
        "question_metrics": question_metrics,
    }


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    print("Preparing query embeddings...")

    query_embeddings = prepare_query_embeddings(dataset)

    all_results = []

    results_path = ROOT_DIR / "eval" / "results" / "chunking_results.json"

    results_path.parent.mkdir(parents=True, exist_ok=True)

    for chunk_size, overlap in CONFIGURATIONS:
        print("\n" + "=" * 50)
        print(f"Chunk size: {chunk_size}")
        print(f"Overlap: {overlap}")

        chunks = load_or_create_embeddings(
            document_path, chunk_size=chunk_size, chunk_overlap=overlap
        )

        metrics = evaluate_configuration(dataset, chunks, query_embeddings)

        result = {"chunk_size": chunk_size, "chunk_overlap": overlap, **metrics}

        all_results.append(result)

        print("Total chunks:", metrics["total_chunks"])
        print(f"Hit@1: {metrics['hit_rate_at_1']:.2%}")
        print(f"Hit@3: {metrics['hit_rate_at_3']:.2%}")
        print(f"Hit@5: {metrics['hit_rate_at_5']:.2%}")
        print(f"MRR@5: {metrics['mrr_at_5']:.4f}")
        print(f"Retrieval latency: {metrics['average_retrieval_ms']:.4f} ms")

        with results_path.open("w", encoding="utf-8") as file:
            json.dump(all_results, file, indent=4)

    print("\nExperiment results saved:", results_path)
