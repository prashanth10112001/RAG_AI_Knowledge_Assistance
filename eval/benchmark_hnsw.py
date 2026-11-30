import json
import sys
import time

from pathlib import Path
from statistics import mean, median

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from legacy.database import get_connection

from legacy.rag import generate_query_embedding, TOP_K, CANDIDATE_K


DATASET_PATH = ROOT_DIR / "eval" / "dataset_v2.json"

RESULT_PATH = ROOT_DIR / "eval" / "results" / "hnsw_benchmark.json"

EF_SEARCH_VALUES = [10, 20, 40, 80]

WARMUP_RUNS = 2

BENCHMARK_RUNS = 5

SEARCH_K = CANDIDATE_K


SEARCH_SQL = """
    SELECT
        id,
        1 - (embedding <=> %s) AS score
    FROM chunks
    ORDER BY embedding <=> %s
    LIMIT %s;
"""


def configure_search(cursor, mode, ef_search=40):

    if mode == "exact":
        cursor.execute("SET LOCAL enable_seqscan = on;")

        cursor.execute("SET LOCAL enable_indexscan = off;")

        cursor.execute("SET LOCAL enable_bitmapscan = off;")

        cursor.execute("SET LOCAL enable_indexonlyscan = off;")

    elif mode == "hnsw":
        cursor.execute("SET LOCAL enable_seqscan = off;")

        cursor.execute("SET LOCAL enable_indexscan = on;")

        cursor.execute("SET LOCAL enable_bitmapscan = on;")

        cursor.execute("SET LOCAL enable_indexonlyscan = on;")

        cursor.execute(
            """
            SELECT set_config(
                'hnsw.ef_search',
                %s,
                true
            );
        """,
            (str(ef_search),),
        )

    else:
        raise ValueError(f"Invalid search mode: {mode}")


def verify_execution_plan(cursor, query_vector, mode):

    cursor.execute("EXPLAIN " + SEARCH_SQL, (query_vector, query_vector, SEARCH_K))

    plan = "\n".join(row[0] for row in cursor.fetchall())

    if mode == "exact":
        if "Seq Scan" not in plan or "idx_chunks_embedding_hnsw" in plan:
            raise RuntimeError("Expected exact sequential scan:\n" + plan)

    elif mode == "hnsw":
        if "Index Scan using idx_chunks_embedding_hnsw" not in plan:
            raise RuntimeError("Expected HNSW index scan:\n" + plan)

    return plan


def execute_search(cursor, query_vector):

    cursor.execute(SEARCH_SQL, (query_vector, query_vector, SEARCH_K))

    return cursor.fetchall()


def benchmark_search(connection, query_vector, mode, ef_search=40):

    latencies = []

    with connection.transaction():
        with connection.cursor() as cursor:
            configure_search(cursor, mode, ef_search)

            plan = verify_execution_plan(cursor, query_vector, mode)

            # Warm up before recording latency.
            for _ in range(WARMUP_RUNS):
                execute_search(cursor, query_vector)

            for _ in range(BENCHMARK_RUNS):
                start = time.perf_counter()

                results = execute_search(cursor, query_vector)

                latency_ms = (time.perf_counter() - start) * 1000

                latencies.append(latency_ms)

    return {
        "chunk_ids": [row[0] for row in results],
        "scores": [float(row[1]) for row in results],
        "latencies_ms": latencies,
        "average_latency_ms": mean(latencies),
        "execution_plan": plan,
    }


def recall_at_k(exact_ids, approximate_ids, k):

    exact_top_k = set(exact_ids[:k])

    approximate_top_k = set(approximate_ids[:k])

    if not exact_top_k:
        return None

    return len(exact_top_k & approximate_top_k) / len(exact_top_k)


def benchmark():

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if isinstance(dataset, dict):
        dataset = dataset["questions"]

    records = []

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    query_vectors = []

    # Generate embeddings outside the timed benchmark.
    for index, item in enumerate(dataset, start=1):
        print(f"Embedding question {index}/{len(dataset)}")

        embedding = generate_query_embedding(item["question"])

        query_vector = np.asarray(embedding, dtype=np.float32)

        query_vectors.append(query_vector)

    with get_connection() as connection:
        # Each benchmark controls its own transaction.
        connection.autocommit = True

        with connection.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM chunks;")

            total_chunks = cursor.fetchone()[0]

        print("\nTotal chunks:", total_chunks)

        if total_chunks < SEARCH_K:
            raise RuntimeError("Not enough chunks for benchmark")

        for item, query_vector in zip(dataset, query_vectors):
            print("\n" + "=" * 70)

            print("Question:", item["question"])

            exact = benchmark_search(connection, query_vector, mode="exact")

            print("Exact search latency:", f"{exact['average_latency_ms']:.4f} ms")

            record = {
                "id": item.get("id"),
                "question": item["question"],
                "exact": exact,
                "hnsw": {},
            }

            for ef_search in EF_SEARCH_VALUES:
                approximate = benchmark_search(
                    connection, query_vector, mode="hnsw", ef_search=ef_search
                )

                exact_ids = exact["chunk_ids"]

                approximate_ids = approximate["chunk_ids"]

                approximate["recall_at_5"] = recall_at_k(
                    exact_ids, approximate_ids, TOP_K
                )

                approximate["recall_at_10"] = recall_at_k(
                    exact_ids, approximate_ids, SEARCH_K
                )

                approximate["ranking_match_at_10"] = exact_ids == approximate_ids

                record["hnsw"][str(ef_search)] = approximate

                print(
                    f"HNSW ef_search={ef_search}"
                    f" | Recall@5: "
                    f"{approximate['recall_at_5']:.2%}"
                    f" | Recall@10: "
                    f"{approximate['recall_at_10']:.2%}"
                    f" | Latency: "
                    f"{approximate['average_latency_ms']:.4f} ms"
                )

            records.append(record)

            RESULT_PATH.write_text(
                json.dumps({"records": records}, indent=2), encoding="utf-8"
            )

    exact_latencies = [
        latency for record in records for latency in record["exact"]["latencies_ms"]
    ]

    summary = {
        "exact": {
            "average_latency_ms": mean(exact_latencies),
            "median_latency_ms": median(exact_latencies),
            "p95_latency_ms": float(np.percentile(exact_latencies, 95)),
        },
        "hnsw": {},
    }

    for ef_search in EF_SEARCH_VALUES:
        key = str(ef_search)

        results = [record["hnsw"][key] for record in records]

        latencies = [
            latency for result in results for latency in result["latencies_ms"]
        ]

        average_latency = mean(latencies)

        summary["hnsw"][key] = {
            "average_recall_at_5": mean(result["recall_at_5"] for result in results),
            "average_recall_at_10": mean(result["recall_at_10"] for result in results),
            "ranking_matches_at_10": sum(
                result["ranking_match_at_10"] for result in results
            ),
            "average_latency_ms": average_latency,
            "median_latency_ms": median(latencies),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "speedup": (mean(exact_latencies) / average_latency),
        }

    final_results = {
        "configuration": {
            "total_chunks": total_chunks,
            "total_questions": len(records),
            "top_k": TOP_K,
            "candidate_k": SEARCH_K,
            "ef_search_values": EF_SEARCH_VALUES,
            "warmup_runs": WARMUP_RUNS,
            "benchmark_runs": BENCHMARK_RUNS,
        },
        "summary": summary,
        "records": records,
    }

    RESULT_PATH.write_text(json.dumps(final_results, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)

    print("FINAL HNSW BENCHMARK")

    print(json.dumps(summary, indent=2))

    print("\nResults saved:", RESULT_PATH)


if __name__ == "__main__":
    benchmark()
