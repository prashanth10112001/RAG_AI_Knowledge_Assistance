import argparse
import sys
import time

from pathlib import Path
from statistics import mean
from uuid import UUID, uuid4

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.repositories.retrieval_repository import RetrievalRepository

from app.services.embedding_service import EmbeddingService

from test_ingestion_service import temporary_workspace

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


def pooled_vector_search(
    query_vector,
    top_k,
    document_id=None,
    *,
    workspace_id: UUID,
):

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        return repository.vector_search(
            query_vector,
            top_k=top_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )


def pooled_keyword_search(
    question,
    top_k,
    document_id=None,
    *,
    workspace_id: UUID,
):

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        return repository.keyword_search(
            question,
            top_k=top_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )


def timed_call(operation):

    start = time.perf_counter()

    result = operation()

    elapsed_ms = (time.perf_counter() - start) * 1000

    return result, elapsed_ms


def test_vector_parity(
    query_vectors,
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    print("\n1. Vector retrieval parity")

    for question, vector in query_vectors:
        old_results = raw_vector_search(
            vector,
            top_k=settings.candidate_k,
            document_id=document_id,
        )

        new_results = pooled_vector_search(
            vector,
            top_k=settings.candidate_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        difference = compare_results(
            old_results,
            new_results,
            "score",
        )

        assert len(new_results) == settings.candidate_k

        assert all(row["document_id"] == document_id for row in new_results)

        # Workspace-wide retrieval must produce
        # equivalent results because the evaluation
        # workspace contains exactly one document.

        workspace_results = pooled_vector_search(
            vector,
            top_k=settings.candidate_k,
            workspace_id=workspace_id,
        )

        compare_results(
            new_results,
            workspace_results,
            "score",
        )

        print("\nQuestion:", question)

        print("Raw IDs:", get_chunk_ids(old_results))

        print("ORM IDs:", get_chunk_ids(new_results))

        print(
            "Maximum score difference:",
            difference,
        )

        print("Ranking parity: PASSED")

        print("Workspace-wide parity: PASSED")


def test_keyword_parity(
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    print("\n2. Keyword retrieval parity")

    for question in KEYWORD_TESTS:
        print("\nQuery:", repr(question))

        old_results = raw_keyword_search(
            question,
            top_k=settings.candidate_k,
            document_id=document_id,
        )

        new_results = pooled_keyword_search(
            question,
            top_k=settings.candidate_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        difference = compare_results(
            old_results,
            new_results,
            "keyword_score",
        )

        assert all(row["document_id"] == document_id for row in new_results)

        workspace_results = pooled_keyword_search(
            question,
            top_k=settings.candidate_k,
            workspace_id=workspace_id,
        )

        compare_results(
            new_results,
            workspace_results,
            "keyword_score",
        )

        print("Raw IDs:", get_chunk_ids(old_results))

        print("ORM IDs:", get_chunk_ids(new_results))

        print(
            "Maximum score difference:",
            difference,
        )

        print("Keyword parity: PASSED")

        print("Workspace-wide parity: PASSED")


def test_document_filtering(
    document_id: UUID,
    query_vector,
    *,
    workspace_id: UUID,
):

    print("\n3. Document filtering")

    old_results = raw_vector_search(
        query_vector,
        top_k=settings.top_k,
        document_id=document_id,
    )

    new_results = pooled_vector_search(
        query_vector,
        top_k=settings.top_k,
        document_id=document_id,
        workspace_id=workspace_id,
    )

    compare_results(
        old_results,
        new_results,
        "score",
    )

    assert len(new_results) == settings.top_k

    assert all(row["document_id"] == document_id for row in new_results)

    old_keywords = raw_keyword_search(
        "encoder layers",
        top_k=settings.top_k,
        document_id=document_id,
    )

    new_keywords = pooled_keyword_search(
        "encoder layers",
        top_k=settings.top_k,
        document_id=document_id,
        workspace_id=workspace_id,
    )

    compare_results(
        old_keywords,
        new_keywords,
        "keyword_score",
    )

    assert new_keywords

    assert all(row["document_id"] == document_id for row in new_keywords)

    nonexistent_document = uuid4()

    assert (
        pooled_vector_search(
            query_vector,
            top_k=settings.top_k,
            document_id=nonexistent_document,
            workspace_id=workspace_id,
        )
        == []
    )

    assert (
        pooled_keyword_search(
            "encoder layers",
            top_k=settings.top_k,
            document_id=nonexistent_document,
            workspace_id=workspace_id,
        )
        == []
    )

    print("Vector document filter: PASSED")

    print("Keyword document filter: PASSED")

    print("Missing document filter: PASSED")


def test_missing_vector_scores(
    query_vector,
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    print("\n4. Missing vector scores")

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        keyword_results = repository.keyword_search(
            "encoder layers",
            top_k=settings.top_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        assert keyword_results

        assert all("score" not in row for row in keyword_results)

        raw_results = raw_populate_scores(
            [dict(row) for row in keyword_results],
            query_vector,
        )

        new_results = repository.populate_missing_vector_scores(
            [dict(row) for row in keyword_results],
            query_vector,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        difference = compare_results(
            raw_results,
            new_results,
            "score",
        )

        compare_results(
            raw_results,
            new_results,
            "keyword_score",
        )

        for row in new_results:
            print(f"Chunk {row['chunk_id']} | Cosine: {row['score']:.6f}")

        print(
            "Maximum score difference:",
            difference,
        )

        # Existing scores must remain unchanged.

        original_scores = [row["score"] for row in new_results]

        repository.populate_missing_vector_scores(
            new_results,
            query_vector,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        assert original_scores == [row["score"] for row in new_results]

        print("Existing scores preserved: PASSED")

        # Direct score retrieval.

        chunk_ids = get_chunk_ids(new_results)

        score_map = repository.get_vector_scores(
            chunk_ids,
            query_vector,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        assert set(score_map) == set(chunk_ids)

        for row in new_results:
            assert abs(score_map[row["chunk_id"]] - row["score"]) <= TOLERANCE

        print("Direct vector score retrieval: PASSED")

        # Empty input handling.

        assert (
            repository.get_vector_scores(
                [],
                query_vector,
                workspace_id=workspace_id,
            )
            == {}
        )

        assert (
            repository.populate_missing_vector_scores(
                [],
                query_vector,
                workspace_id=workspace_id,
            )
            == []
        )

        print("Empty score input: PASSED")

        # Missing chunk IDs must be rejected,
        # including IDs that already have a score.

        invalid_results = [
            {"chunk_id": -1},
            {"chunk_id": -1, "score": 0.99},
        ]

        for invalid_chunk in invalid_results:
            try:
                repository.populate_missing_vector_scores(
                    [invalid_chunk],
                    query_vector,
                    document_id=document_id,
                    workspace_id=workspace_id,
                )

            except RuntimeError:
                print("Missing chunk rejection: PASSED")

            else:
                raise AssertionError("Missing chunk was not rejected")

    print("Missing vector scores: PASSED")


def test_validation(*, workspace_id: UUID):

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
                repository.vector_search(
                    vector,
                    workspace_id=workspace_id,
                )

            except ValueError as error:
                print("Rejected:", error)

            else:
                raise AssertionError("Invalid query vector accepted")

        assert (
            repository.keyword_search(
                "   ",
                workspace_id=workspace_id,
            )
            == []
        )

        try:
            repository.keyword_search(
                "encoder",
                top_k=0,
                workspace_id=workspace_id,
            )

        except ValueError:
            print("Invalid keyword Top-K rejected")

        else:
            raise AssertionError("Invalid keyword Top-K accepted")

        valid_vector = np.zeros(
            settings.embedding_dimensions,
            dtype=np.float32,
        )

        valid_vector[0] = 1.0

        try:
            repository.vector_search(
                valid_vector,
                top_k=0,
                workspace_id=workspace_id,
            )

        except ValueError:
            print("Invalid vector Top-K rejected")

        else:
            raise AssertionError("Invalid vector Top-K accepted")

        # Workspace ownership must be explicit.

        unscoped_operations = [
            lambda: repository.vector_search(valid_vector),
            lambda: repository.keyword_search("encoder"),
            lambda: repository.get_vector_scores(
                [],
                valid_vector,
            ),
            lambda: repository.populate_missing_vector_scores(
                [],
                valid_vector,
            ),
        ]

        for operation in unscoped_operations:
            try:
                operation()

            except TypeError:
                print("Missing workspace ID rejected")

            else:
                raise AssertionError("Unscoped retrieval was accepted")

    print("Query validation: PASSED")


def test_workspace_isolation(
    document_id: UUID,
    query_vector,
    *,
    workspace_id: UUID,
):

    print("\n6. Workspace isolation")

    original_results = pooled_vector_search(
        query_vector,
        top_k=settings.top_k,
        document_id=document_id,
        workspace_id=workspace_id,
    )

    assert original_results

    original_chunk_ids = get_chunk_ids(original_results)

    with temporary_workspace() as test_workspace_id:
        # The temporary workspace contains no documents.

        assert (
            pooled_vector_search(
                query_vector,
                top_k=settings.top_k,
                workspace_id=test_workspace_id,
            )
            == []
        )

        assert (
            pooled_vector_search(
                query_vector,
                top_k=settings.top_k,
                document_id=document_id,
                workspace_id=test_workspace_id,
            )
            == []
        )

        print("Cross-workspace vector search: PASSED")

        # Check strict and fallback keyword searches.

        keyword_queries = [
            "encoder layers",
            "encoder nonexistenttokenxyz",
            '"multi-head attention"',
            "encoder OR decoder",
        ]

        for question in keyword_queries:
            assert (
                pooled_keyword_search(
                    question,
                    top_k=settings.top_k,
                    workspace_id=test_workspace_id,
                )
                == []
            )

            assert (
                pooled_keyword_search(
                    question,
                    top_k=settings.top_k,
                    document_id=document_id,
                    workspace_id=test_workspace_id,
                )
                == []
            )

        print("Cross-workspace keyword search: PASSED")

        with SessionLocal() as session:
            repository = RetrievalRepository(session)

            assert (
                repository.get_vector_scores(
                    original_chunk_ids,
                    query_vector,
                    workspace_id=test_workspace_id,
                )
                == {}
            )

            assert (
                repository.get_vector_scores(
                    original_chunk_ids,
                    query_vector,
                    document_id=document_id,
                    workspace_id=test_workspace_id,
                )
                == {}
            )

            print("Cross-workspace vector scores: PASSED")

            # Reject foreign chunks with missing scores
            # and foreign chunks with existing scores.

            invalid_candidates = [
                {
                    "chunk_id": original_chunk_ids[0],
                },
                dict(original_results[0]),
            ]

            for candidate in invalid_candidates:
                try:
                    repository.populate_missing_vector_scores(
                        [candidate],
                        query_vector,
                        workspace_id=test_workspace_id,
                    )

                except RuntimeError:
                    print("Cross-workspace enrichment rejected")

                else:
                    raise AssertionError("Foreign workspace chunk was accepted")

        # Verify the original workspace is unaffected.

        current_results = pooled_vector_search(
            query_vector,
            top_k=settings.top_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        compare_results(
            original_results,
            current_results,
            "score",
        )

    # Nonexistent workspace must not return evidence.

    nonexistent_workspace = uuid4()

    assert (
        pooled_vector_search(
            query_vector,
            top_k=settings.top_k,
            workspace_id=nonexistent_workspace,
        )
        == []
    )

    assert (
        pooled_keyword_search(
            "encoder layers",
            top_k=settings.top_k,
            workspace_id=nonexistent_workspace,
        )
        == []
    )

    print("Nonexistent workspace isolation: PASSED")

    print("Workspace isolation: PASSED")


def benchmark_search_pair(
    raw_operation,
    pooled_operation,
    runs=BENCHMARK_RUNS,
):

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


def print_benchmark(
    name,
    raw_times,
    pooled_times,
):

    raw_average = mean(raw_times)

    pooled_average = mean(pooled_times)

    print(f"\n{name}")

    print(
        "Measured runs per implementation:",
        len(raw_times),
    )

    print(f"Raw Psycopg average: {raw_average:.4f} ms")

    print(f"Pooled SQLAlchemy average: {pooled_average:.4f} ms")

    print(f"Observed speedup: {raw_average / pooled_average:.2f}x")


def benchmark_retrieval(
    query_vectors,
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    print("\n7. Retrieval latency benchmark")

    raw_vector_times = []

    pooled_vector_times = []

    raw_keyword_times = []

    pooled_keyword_times = []

    for question, vector in query_vectors:
        raw_times, pooled_times = benchmark_search_pair(
            lambda: raw_vector_search(
                vector,
                top_k=settings.candidate_k,
                document_id=document_id,
            ),
            lambda: pooled_vector_search(
                vector,
                top_k=settings.candidate_k,
                document_id=document_id,
                workspace_id=workspace_id,
            ),
        )

        raw_vector_times.extend(raw_times)

        pooled_vector_times.extend(pooled_times)

        raw_times, pooled_times = benchmark_search_pair(
            lambda: raw_keyword_search(
                question,
                top_k=settings.candidate_k,
                document_id=document_id,
            ),
            lambda: pooled_keyword_search(
                question,
                top_k=settings.candidate_k,
                document_id=document_id,
                workspace_id=workspace_id,
            ),
        )

        raw_keyword_times.extend(raw_times)

        pooled_keyword_times.extend(pooled_times)

    print_benchmark(
        "VECTOR SEARCH",
        raw_vector_times,
        pooled_vector_times,
    )

    print_benchmark(
        "KEYWORD SEARCH",
        raw_keyword_times,
        pooled_keyword_times,
    )


def get_database_state(*, workspace_id: UUID):

    with SessionLocal() as session:
        workspaces = WorkspaceRepository(session)

        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        assert workspaces.get_by_id(workspace_id) is not None

        document_count = documents.count_documents(
            workspace_id=workspace_id,
        )

        assert document_count == 1

        document = documents.list_documents(
            workspace_id=workspace_id,
        )[0]

        assert document.filename == "sample.pdf"

        assert document.workspace_id == workspace_id

        chunk_count = chunks.count_chunks(
            workspace_id=workspace_id,
        )

        assert chunk_count == 86

        return {
            "workspace_id": workspace_id,
            "document_id": document.id,
            "file_hash": document.file_hash,
            "documents": document_count,
            "chunks": chunk_count,
        }


def main():

    parser = argparse.ArgumentParser(
        description=("Workspace-scoped retrieval repository regression")
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the original research workspace",
    )

    args = parser.parse_args()

    workspace_id = args.workspace_id

    print("WORKSPACE-SCOPED RETRIEVAL REGRESSION")

    print("Workspace ID:", workspace_id)

    initial_state = get_database_state(
        workspace_id=workspace_id,
    )

    document_id = initial_state["document_id"]

    print("Document ID:", document_id)

    query_vectors = []

    print("\nGenerating query embeddings")

    with EmbeddingService() as embedding_service:
        for index, question in enumerate(
            QUESTIONS,
            start=1,
        ):
            assert engine.pool.checkedout() == 0

            print(f"Embedding {index}/{len(QUESTIONS)}")

            embedding = embedding_service.embed_query(question)

            query_vectors.append(
                (
                    question,
                    np.asarray(
                        embedding,
                        dtype=np.float32,
                    ),
                )
            )

    test_vector_parity(
        query_vectors,
        document_id,
        workspace_id=workspace_id,
    )

    test_keyword_parity(
        document_id,
        workspace_id=workspace_id,
    )

    test_document_filtering(
        document_id,
        query_vectors[0][1],
        workspace_id=workspace_id,
    )

    test_missing_vector_scores(
        query_vectors[0][1],
        document_id,
        workspace_id=workspace_id,
    )

    test_validation(
        workspace_id=workspace_id,
    )

    test_workspace_isolation(
        document_id,
        query_vectors[0][1],
        workspace_id=workspace_id,
    )

    benchmark_retrieval(
        query_vectors,
        document_id,
        workspace_id=workspace_id,
    )

    print("\n8. Final database integrity")

    final_state = get_database_state(
        workspace_id=workspace_id,
    )

    assert final_state == initial_state

    print("Documents:", final_state["documents"])

    print("Chunks:", final_state["chunks"])

    print("Database integrity: PASSED")

    assert engine.pool.checkedout() == 0

    print("\nAll connections returned to pool")

    print("\n" + "=" * 60)

    print("ALL RETRIEVAL REPOSITORY TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
