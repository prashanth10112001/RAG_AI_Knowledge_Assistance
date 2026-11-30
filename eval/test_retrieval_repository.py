import sys
import time

from pathlib import Path
from statistics import mean
from uuid import uuid4

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository

from app.repositories.retrieval_repository import RetrievalRepository

from legacy.rag import generate_query_embedding

from legacy.retrieval import (
    vector_search as raw_vector_search,
    keyword_search as raw_keyword_search,
    populate_missing_vector_scores as raw_populate_scores,
)


QUESTIONS = [
    "How many layers are in the Transformer encoder?",
    "What is the value of dmodel?",
    "Which GPU hardware was used to train the large Transformer model?",
    "How many identical blocks process the input sequence?",
    "How does the output-generating component access information produced by the input-processing component?",
    "How do I prepare chicken biryani?",
]


KEYWORD_TESTS = [
    "encoder layers",
    "How many layers are in the Transformer encoder?",
    "P100",
    "dmodel",
    '"multi-head attention"',
    "encoder OR decoder",
    "encoder -decoder",
    "the and is",
    "chicken biryani",
    "",
]


TOLERANCE = 1e-6

BENCHMARK_RUNS = 5


def get_chunk_ids(results):

    return [row["chunk_id"] for row in results]


def compare_results(old_results, new_results, score_key):

    old_ids = get_chunk_ids(old_results)

    new_ids = get_chunk_ids(new_results)

    assert old_ids == new_ids, f"Ranking mismatch:\nRaw: {old_ids}\nORM: {new_ids}"

    differences = []

    for old, new in zip(old_results, new_results):
        for field in [
            "chunk_id",
            "document_id",
            "filename",
            "page",
            "chunk_index",
            "text",
        ]:
            assert old[field] == new[field], f"Field mismatch: {field}"

        differences.append(abs(old[score_key] - new[score_key]))

    maximum_difference = max(differences, default=0.0)

    assert maximum_difference <= TOLERANCE

    return maximum_difference


def pooled_vector_search(query_vector, top_k, document_id=None):

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        return repository.vector_search(
            query_vector, top_k=top_k, document_id=document_id
        )


def pooled_keyword_search(question, top_k, document_id=None):

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        return repository.keyword_search(question, top_k=top_k, document_id=document_id)


def timed_call(operation):

    start = time.perf_counter()

    result = operation()

    elapsed_ms = (time.perf_counter() - start) * 1000

    return result, elapsed_ms


def test_vector_parity(query_vectors):

    print("\n1. Vector retrieval parity")

    for question, vector in query_vectors:
        old_results = raw_vector_search(vector, top_k=settings.candidate_k)

        new_results = pooled_vector_search(vector, top_k=settings.candidate_k)

        difference = compare_results(old_results, new_results, "score")

        assert len(new_results) == (settings.candidate_k)

        print("\nQuestion:", question)

        print("Raw IDs:", get_chunk_ids(old_results))

        print("ORM IDs:", get_chunk_ids(new_results))

        print("Maximum score difference:", difference)

        print("Ranking parity: PASSED")


def test_keyword_parity():

    print("\n2. Keyword retrieval parity")

    for question in KEYWORD_TESTS:
        print("\nQuery:", repr(question))

        old_results = raw_keyword_search(question, top_k=settings.candidate_k)

        new_results = pooled_keyword_search(question, top_k=settings.candidate_k)

        difference = compare_results(old_results, new_results, "keyword_score")

        print("Raw IDs:", get_chunk_ids(old_results))

        print("ORM IDs:", get_chunk_ids(new_results))

        print("Maximum score difference:", difference)

        print("Keyword parity: PASSED")


def test_document_filtering(document_id, query_vector):

    print("\n3. Document filtering")

    old_results = raw_vector_search(
        query_vector, top_k=settings.top_k, document_id=document_id
    )

    new_results = pooled_vector_search(
        query_vector, top_k=settings.top_k, document_id=document_id
    )

    compare_results(old_results, new_results, "score")

    assert len(new_results) == settings.top_k

    assert all(row["document_id"] == document_id for row in new_results)

    old_keywords = raw_keyword_search(
        "encoder layers", top_k=settings.top_k, document_id=document_id
    )

    new_keywords = pooled_keyword_search(
        "encoder layers", top_k=settings.top_k, document_id=document_id
    )

    compare_results(old_keywords, new_keywords, "keyword_score")

    assert new_keywords

    assert all(row["document_id"] == document_id for row in new_keywords)

    nonexistent_document = uuid4()

    assert (
        pooled_vector_search(
            query_vector, top_k=settings.top_k, document_id=nonexistent_document
        )
        == []
    )

    assert (
        pooled_keyword_search(
            "encoder layers", top_k=settings.top_k, document_id=nonexistent_document
        )
        == []
    )

    print("Vector document filter: PASSED")

    print("Keyword document filter: PASSED")

    print("Missing document filter: PASSED")


def test_missing_vector_scores(query_vector, document_id):

    print("\n4. Missing vector scores")

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        keyword_results = repository.keyword_search(
            "encoder layers", top_k=settings.top_k, document_id=document_id
        )

        assert keyword_results

        assert all("score" not in row for row in keyword_results)

        raw_results = raw_populate_scores(
            [dict(row) for row in keyword_results], query_vector
        )

        new_results = repository.populate_missing_vector_scores(
            [dict(row) for row in keyword_results],
            query_vector,
            document_id=document_id,
        )

        difference = compare_results(raw_results, new_results, "score")

        compare_results(raw_results, new_results, "keyword_score")

        for row in new_results:
            print(f"Chunk {row['chunk_id']} | Cosine: {row['score']:.6f}")

        print("Maximum score difference:", difference)

        # Existing scores must remain unchanged.

        original_scores = [row["score"] for row in new_results]

        repository.populate_missing_vector_scores(
            new_results, query_vector, document_id=document_id
        )

        assert original_scores == [row["score"] for row in new_results]

        # Missing chunk IDs must be rejected.

        try:
            repository.populate_missing_vector_scores([{"chunk_id": -1}], query_vector)

        except RuntimeError:
            print("Missing chunk rejection: PASSED")

        else:
            raise AssertionError("Missing chunk was not rejected")

    print("Missing vector scores: PASSED")


def test_validation():

    print("\n5. Query validation")

    invalid_vectors = [
        [1.0, 2.0, 3.0],
        np.zeros(settings.embedding_dimensions),
        np.full(settings.embedding_dimensions, np.nan),
        np.full(settings.embedding_dimensions, np.inf),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for vector in invalid_vectors:
            try:
                repository.vector_search(vector)

            except ValueError as error:
                print("Rejected:", error)

            else:
                raise AssertionError("Invalid query vector accepted")

        assert repository.keyword_search("   ") == []

        try:
            repository.keyword_search("encoder", top_k=0)

        except ValueError:
            print("Invalid Top-K rejected")

        else:
            raise AssertionError("Invalid Top-K accepted")

    print("Query validation: PASSED")


def benchmark_search_pair(raw_operation, pooled_operation, runs=BENCHMARK_RUNS):

    raw_times = []

    pooled_times = []

    # Warm up both implementations.

    raw_operation()

    pooled_operation()

    for index in range(runs):
        if index % 2 == 0:
            _, raw_ms = timed_call(raw_operation)

            _, pooled_ms = timed_call(pooled_operation)

        else:
            _, pooled_ms = timed_call(pooled_operation)

            _, raw_ms = timed_call(raw_operation)

        raw_times.append(raw_ms)

        pooled_times.append(pooled_ms)

    return raw_times, pooled_times


def print_benchmark(name, raw_times, pooled_times):

    raw_average = mean(raw_times)

    pooled_average = mean(pooled_times)

    print(f"\n{name}")

    print("Measured runs per implementation:", len(raw_times))

    print(f"Raw Psycopg average: {raw_average:.4f} ms")

    print(f"Pooled SQLAlchemy average: {pooled_average:.4f} ms")

    print(f"Observed speedup: {raw_average / pooled_average:.2f}x")


def benchmark_retrieval(query_vectors):

    print("\n6. Retrieval latency benchmark")

    raw_vector_times = []

    pooled_vector_times = []

    raw_keyword_times = []

    pooled_keyword_times = []

    for question, vector in query_vectors:
        raw_times, pooled_times = benchmark_search_pair(
            lambda: raw_vector_search(vector, top_k=settings.candidate_k),
            lambda: pooled_vector_search(vector, top_k=settings.candidate_k),
        )

        raw_vector_times.extend(raw_times)

        pooled_vector_times.extend(pooled_times)

        raw_times, pooled_times = benchmark_search_pair(
            lambda: raw_keyword_search(question, top_k=settings.candidate_k),
            lambda: pooled_keyword_search(question, top_k=settings.candidate_k),
        )

        raw_keyword_times.extend(raw_times)

        pooled_keyword_times.extend(pooled_times)

    print_benchmark("VECTOR SEARCH", raw_vector_times, pooled_vector_times)

    print_benchmark("KEYWORD SEARCH", raw_keyword_times, pooled_keyword_times)


def main():

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        assert documents.count_documents() == 1

        document = documents.list_documents()[0]

        assert document.filename == "sample.pdf"

        document_id = document.id

    query_vectors = []

    print("Generating query embeddings")

    for index, question in enumerate(QUESTIONS, start=1):
        print(f"Embedding {index}/{len(QUESTIONS)}")

        embedding = generate_query_embedding(question)

        query_vectors.append((question, np.asarray(embedding, dtype=np.float32)))

    test_vector_parity(query_vectors)

    test_keyword_parity()

    test_document_filtering(document_id, query_vectors[0][1])

    test_missing_vector_scores(query_vectors[0][1], document_id)

    test_validation()

    benchmark_retrieval(query_vectors)

    assert engine.pool.checkedout() == 0

    print("\nAll connections returned to pool")

    print("\n" + "=" * 60)

    print("ALL RETRIEVAL REPOSITORY TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
