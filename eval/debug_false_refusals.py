import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    build_keyword_index,
    generate_query_embedding,
    retrieve_chunks,
    hybrid_search,
    keyword_search,
    cosine_similarity,
    rewrite_query,
    SIMILARITY_THRESHOLD,
    CANDIDATE_K,
)

TEST_IDS = {"q011", "q013", "q016"}

DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"


def display_chunks(label, retrieved):

    print("\n" + "-" * 60)
    print(label)
    print("-" * 60)

    for rank, chunk in enumerate(retrieved, start=1):
        print(
            f"\nRank: {rank}"
            f" | Page: {chunk['page']}"
            f" | Chunk: {chunk['chunk_index']}"
            f" | Similarity: {chunk['score']:.4f}"
        )

        print(chunk["text"])


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset_v2.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    chunks = load_or_create_embeddings(document_path)

    keyword_index = build_keyword_index(chunks)

    results = []

    for item in dataset:
        if item["id"] not in TEST_IDS:
            continue

        question = item["question"]

        print("\n" + "=" * 60)
        print("Question ID:", item["id"])
        print("Question:", question)
        print("Expected:", item["gold_answer"])

        query_embedding = generate_query_embedding(question)

        vector_results = retrieve_chunks(chunks, query_embedding, top_k=CANDIDATE_K)

        original_score = vector_results[0]["score"]

        print(f"Original similarity: {original_score:.4f}")

        # Configuration A and B
        hybrid_results = hybrid_search(
            question,
            chunks,
            query_embedding,
            keyword_index,
            top_k=5,
            vector_results=vector_results,
        )

        display_chunks("A — Hybrid Top-3", hybrid_results[:3])

        display_chunks("B — Hybrid additional chunks (rank 4-5)", hybrid_results[3:5])

        # Configuration C
        keyword_results = keyword_search(question, chunks, keyword_index, top_k=3)

        keyword_results = [
            chunk for chunk in keyword_results if chunk["keyword_score"] > 0
        ]

        for chunk in keyword_results:
            chunk["score"] = cosine_similarity(query_embedding, chunk["embedding"])

        display_chunks("C — Keyword Top-3", keyword_results)

        # Configuration D
        rewritten_query = question
        rewritten_score = original_score
        rewritten_selected = False
        rewritten_results = hybrid_results[:3]

        if original_score < 0.74:
            rewritten_query = rewrite_query(question, document_hint=DOCUMENT_HINT)

            print("\nRewritten query:", rewritten_query)

            if rewritten_query != question:
                rewritten_embedding = generate_query_embedding(rewritten_query)

                rewritten_vector = retrieve_chunks(
                    chunks, rewritten_embedding, top_k=CANDIDATE_K
                )

                rewritten_score = rewritten_vector[0]["score"]

                if (
                    rewritten_score > original_score
                    and rewritten_score >= SIMILARITY_THRESHOLD
                ):
                    rewritten_selected = True

                    rewritten_results = hybrid_search(
                        rewritten_query,
                        chunks,
                        rewritten_embedding,
                        keyword_index,
                        top_k=3,
                        vector_results=rewritten_vector,
                    )

        print(f"Rewritten similarity: {rewritten_score:.4f}")
        print("Rewrite selected:", rewritten_selected)

        display_chunks("D — Conditional rewriting at 0.74", rewritten_results)

        def clean_chunks(retrieved):

            return [
                {key: value for key, value in chunk.items() if key != "embedding"}
                for chunk in retrieved
            ]

        results.append(
            {
                "id": item["id"],
                "question": question,
                "gold_answer": item["gold_answer"],
                "gold_pages": item["gold_pages"],
                "original_score": original_score,
                "rewritten_query": rewritten_query,
                "rewritten_score": rewritten_score,
                "rewritten_selected": rewritten_selected,
                "hybrid_top_3": clean_chunks(hybrid_results[:3]),
                "hybrid_top_5": clean_chunks(hybrid_results),
                "keyword_top_3": clean_chunks(keyword_results),
                "rewritten_top_3": clean_chunks(rewritten_results),
            }
        )

    results_path = ROOT_DIR / "eval" / "results" / "false_refusal_debug.json"

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nResults saved:", results_path)
