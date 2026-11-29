import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from rag import (
    load_or_create_embeddings,
    generate_query_embedding,
    retrieve_chunks,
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


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = load_or_create_embeddings(document_path)

    evaluate_retrieval(dataset, chunks)
