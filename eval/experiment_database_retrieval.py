import json
import sys
import time

from pathlib import Path
from statistics import mean


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from legacy.rag import (
    load_or_create_embeddings,
    generate_query_embedding,
    retrieve_chunks,
    build_keyword_index,
    hybrid_search as memory_hybrid_search,
    TOP_K,
    CANDIDATE_K,
    SIMILARITY_THRESHOLD,
)

from legacy.retrieval import vector_search, hybrid_search as database_hybrid_search


DATASET_PATH = ROOT_DIR / "eval" / "dataset_v2.json"

RESULT_PATH = ROOT_DIR / "eval" / "results" / "database_retrieval_results.json"

DOCUMENT_PATH = ROOT_DIR / "backend" / "data" / "sample.pdf"


def timed_search(search_function):

    start = time.perf_counter()

    results = search_function()

    latency_ms = (time.perf_counter() - start) * 1000

    return results, latency_ms


def chunk_identity(chunk):

    return (chunk["filename"], chunk["page"], chunk["chunk_index"])


def calculate_retrieval_metrics(results, relevant_pages):

    first_relevant_rank = None

    for rank, chunk in enumerate(results, start=1):
        if chunk["page"] in relevant_pages:
            first_relevant_rank = rank

            break

    return {
        "hit_at_1": int(first_relevant_rank == 1),
        "hit_at_3": int(first_relevant_rank is not None and first_relevant_rank <= 3),
        "hit_at_5": int(first_relevant_rank is not None and first_relevant_rank <= 5),
        "reciprocal_rank": (1 / first_relevant_rank if first_relevant_rank else 0.0),
        "first_relevant_rank": first_relevant_rank,
    }


def serialize_chunks(chunks):

    return [
        {
            "filename": chunk["filename"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "score": float(chunk["score"]),
            "keyword_score": (
                float(chunk["keyword_score"]) if "keyword_score" in chunk else None
            ),
            "rrf_score": (float(chunk["rrf_score"]) if "rrf_score" in chunk else None),
        }
        for chunk in chunks
    ]


def evaluate():

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    # Support either a question list or a dataset wrapper.
    if isinstance(dataset, dict):
        dataset = dataset["questions"]

    chunks = load_or_create_embeddings(DOCUMENT_PATH)

    keyword_index = build_keyword_index(chunks)

    methods = ["memory_vector", "memory_hybrid", "database_vector", "database_hybrid"]

    records = []

    print("Questions:", len(dataset))
    print("Document chunks:", len(chunks))

    for index, item in enumerate(dataset, start=1):
        question = item["question"]

        answerable = item["answerable"]

        relevant_pages = item.get(
            "relevant_pages", item.get("gold_pages", item.get("expected_pages", []))
        )

        if answerable and not relevant_pages:
            raise ValueError(f"Missing relevant pages for: {question}")

        print("\n" + "=" * 70)

        print(f"Question {index}/{len(dataset)}")

        print(question)

        # Generate one embedding shared by all methods.
        query_embedding = generate_query_embedding(question)

        memory_vectors, memory_vector_ms = timed_search(
            lambda: retrieve_chunks(chunks, query_embedding, top_k=CANDIDATE_K)
        )

        database_vectors, database_vector_ms = timed_search(
            lambda: vector_search(query_embedding, top_k=CANDIDATE_K)
        )

        memory_hybrid, memory_fusion_ms = timed_search(
            lambda: memory_hybrid_search(
                question,
                chunks,
                query_embedding,
                keyword_index,
                top_k=TOP_K,
                vector_results=memory_vectors,
            )
        )

        database_hybrid, database_fusion_ms = timed_search(
            lambda: database_hybrid_search(
                question, query_embedding, top_k=TOP_K, vector_results=database_vectors
            )
        )

        results = {
            "memory_vector": (memory_vectors[:TOP_K], memory_vector_ms),
            "memory_hybrid": (memory_hybrid, memory_vector_ms + memory_fusion_ms),
            "database_vector": (database_vectors[:TOP_K], database_vector_ms),
            "database_hybrid": (
                database_hybrid,
                database_vector_ms + database_fusion_ms,
            ),
        }

        memory_top_score = float(memory_vectors[0]["score"]) if memory_vectors else 0.0

        database_top_score = (
            float(database_vectors[0]["score"]) if database_vectors else 0.0
        )

        memory_guardrail_pass = bool(
            memory_vectors and memory_top_score >= SIMILARITY_THRESHOLD
        )

        database_guardrail_pass = bool(
            database_vectors and database_top_score >= SIMILARITY_THRESHOLD
        )

        record = {
            "id": item.get("id", index),
            "question": question,
            "answerable": answerable,
            "relevant_pages": relevant_pages,
            "memory_top_score": memory_top_score,
            "database_top_score": database_top_score,
            "memory_guardrail_pass": memory_guardrail_pass,
            "database_guardrail_pass": database_guardrail_pass,
            "vector_ranking_match": (
                [chunk_identity(chunk) for chunk in memory_vectors[:TOP_K]]
                == [chunk_identity(chunk) for chunk in database_vectors[:TOP_K]]
            ),
            "methods": {},
        }

        for method in methods:
            retrieved, latency = results[method]

            metrics = (
                calculate_retrieval_metrics(retrieved, relevant_pages)
                if answerable
                else None
            )

            record["methods"][method] = {
                "latency_ms": latency,
                "metrics": metrics,
                "chunks": serialize_chunks(retrieved),
            }

            print(f"\n{method}: {latency:.2f} ms")

            if metrics is not None:
                print("First relevant rank:", metrics["first_relevant_rank"])

                print("Hit@5:", metrics["hit_at_5"])

        print("\nVector ranking match:", record["vector_ranking_match"])

        records.append(record)

        # Preserve completed records after every question.
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

        RESULT_PATH.write_text(
            json.dumps({"records": records}, indent=2), encoding="utf-8"
        )

    answerable_records = [record for record in records if record["answerable"]]

    summary = {}

    for method in methods:
        method_metrics = [
            record["methods"][method]["metrics"] for record in answerable_records
        ]

        summary[method] = {
            "hit_rate_at_1": mean(m["hit_at_1"] for m in method_metrics),
            "hit_rate_at_3": mean(m["hit_at_3"] for m in method_metrics),
            "hit_rate_at_5": mean(m["hit_at_5"] for m in method_metrics),
            "mrr_at_5": mean(m["reciprocal_rank"] for m in method_metrics),
            "average_latency_ms": mean(
                record["methods"][method]["latency_ms"] for record in records
            ),
        }

    guardrail_summary = {}

    for backend in ["memory", "database"]:
        decisions = [
            (record["answerable"], record[f"{backend}_guardrail_pass"])
            for record in records
        ]

        guardrail_summary[backend] = {
            "true_positives": sum(
                actual and predicted for actual, predicted in decisions
            ),
            "true_negatives": sum(
                not actual and not predicted for actual, predicted in decisions
            ),
            "false_positives": sum(
                not actual and predicted for actual, predicted in decisions
            ),
            "false_negatives": sum(
                actual and not predicted for actual, predicted in decisions
            ),
            "accuracy": mean(actual == predicted for actual, predicted in decisions),
        }

    final_results = {
        "configuration": {
            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "query_rewriting": False,
        },
        "total_questions": len(records),
        "answerable_questions": len(answerable_records),
        "vector_ranking_matches": sum(
            record["vector_ranking_match"] for record in records
        ),
        "summary": summary,
        "guardrail_summary": guardrail_summary,
        "records": records,
    }

    RESULT_PATH.write_text(json.dumps(final_results, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)

    print("FINAL RETRIEVAL EVALUATION")

    print(json.dumps(summary, indent=2))

    print("\nGuardrail evaluation:")

    print(json.dumps(guardrail_summary, indent=2))

    print(
        "\nVector ranking matches:",
        final_results["vector_ranking_matches"],
        "/",
        len(records),
    )

    print("\nResults saved:", RESULT_PATH)


if __name__ == "__main__":
    evaluate()
