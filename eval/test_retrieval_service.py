import sys
import time

from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.integrations.gemini import GeminiClient

from app.repositories.document_repository import DocumentRepository

from app.repositories.chunk_repository import ChunkRepository

from app.services.embedding_service import EmbeddingService

from app.services.query_rewriting_service import QueryRewritingService

from app.services.retrieval_service import RetrievalService

from legacy.retrieval import hybrid_search as original_hybrid_search


DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"

ORIGINAL_QUESTION = "How many identical blocks process the input sequence?"

REWRITTEN_QUESTION = "Transformer encoder identical layers"


def get_chunk_ids(results):

    return [chunk["chunk_id"] for chunk in results]


def create_fake_vector(value):

    vector = np.zeros(settings.embedding_dimensions, dtype=np.float32)

    vector[0] = value

    return vector.tolist()


def create_mock_service():

    embedding_service = Mock(spec=EmbeddingService)

    rewriting_service = Mock(spec=QueryRewritingService)

    original_vector = create_fake_vector(1.0)

    rewritten_vector = create_fake_vector(2.0)

    embedding_service.embed_query.side_effect = [original_vector, rewritten_vector]

    rewriting_service.rewrite_query.return_value = REWRITTEN_QUESTION

    service = RetrievalService(embedding_service, rewriting_service)

    return (
        service,
        embedding_service,
        rewriting_service,
        original_vector,
        rewritten_vector,
    )


def test_rewriting_decisions():

    print("\n1. Adaptive rewriting decisions")

    cases = [
        {
            "name": "High original similarity",
            "original": 0.78,
            "rewritten": None,
            "enabled": True,
            "rewrite_calls": 0,
            "accepted": False,
        },
        {
            "name": "Exact rewrite threshold",
            "original": 0.67,
            "rewritten": None,
            "enabled": True,
            "rewrite_calls": 0,
            "accepted": False,
        },
        {
            "name": "Improved and above threshold",
            "original": 0.62,
            "rewritten": 0.71,
            "enabled": True,
            "rewrite_calls": 1,
            "accepted": True,
        },
        {
            "name": "Exact similarity threshold",
            "original": 0.62,
            "rewritten": 0.65,
            "enabled": True,
            "rewrite_calls": 1,
            "accepted": True,
        },
        {
            "name": "Improved but below threshold",
            "original": 0.62,
            "rewritten": 0.64,
            "enabled": True,
            "rewrite_calls": 1,
            "accepted": False,
        },
        {
            "name": "Rewritten score decreased",
            "original": 0.66,
            "rewritten": 0.65,
            "enabled": True,
            "rewrite_calls": 1,
            "accepted": False,
        },
        {
            "name": "Equal similarity",
            "original": 0.66,
            "rewritten": 0.66,
            "enabled": True,
            "rewrite_calls": 1,
            "accepted": False,
        },
        {
            "name": "Rewriting disabled",
            "original": 0.51,
            "rewritten": None,
            "enabled": False,
            "rewrite_calls": 0,
            "accepted": False,
        },
    ]

    for case in cases:
        (service, embeddings, rewriting, original_vector, rewritten_vector) = (
            create_mock_service()
        )

        original_results = [{"chunk_id": 20, "score": case["original"]}]

        responses = [original_results]

        rewritten_results = None

        if case["rewritten"] is not None:
            rewritten_results = [{"chunk_id": 22, "score": case["rewritten"]}]

            responses.append(rewritten_results)

        print("\nCase:", case["name"])

        with patch.object(
            service, "vector_search", side_effect=responses
        ) as vector_search:
            (query, vector, results) = service.select_search_query(
                ORIGINAL_QUESTION,
                document_hint=DOCUMENT_HINT,
                rewriting_enabled=case["enabled"],
            )

        if case["accepted"]:
            assert query == REWRITTEN_QUESTION

            assert vector == rewritten_vector

            assert results == rewritten_results

        else:
            assert query == ORIGINAL_QUESTION

            assert vector == original_vector

            assert results == original_results

        expected_searches = 1 + case["rewrite_calls"]

        assert rewriting.rewrite_query.call_count == (case["rewrite_calls"])

        assert embeddings.embed_query.call_count == (expected_searches)

        assert vector_search.call_count == (expected_searches)

        print("Decision: PASSED")

    print("\nAdaptive rewriting decisions: PASSED")


def test_unchanged_query():

    print("\n2. Unchanged rewritten query")

    (service, embeddings, rewriting, original_vector, _) = create_mock_service()

    rewriting.rewrite_query.return_value = ORIGINAL_QUESTION

    original_results = [{"chunk_id": 20, "score": 0.62}]

    with patch.object(
        service, "vector_search", return_value=original_results
    ) as vector_search:
        query, vector, results = service.select_search_query(ORIGINAL_QUESTION)

    assert query == ORIGINAL_QUESTION

    assert vector == original_vector

    assert results == original_results

    assert embeddings.embed_query.call_count == 1

    assert vector_search.call_count == 1

    assert rewriting.rewrite_query.call_count == 1

    print("Additional embedding calls: 0")

    print("Additional vector searches: 0")

    print("Unchanged query: PASSED")


def test_rewritten_retrieval_failure():

    print("\n3. Rewritten retrieval failure")

    (service, embeddings, rewriting, original_vector, _) = create_mock_service()

    original_results = [{"chunk_id": 20, "score": 0.66}]

    with patch.object(
        service,
        "vector_search",
        side_effect=[original_results, RuntimeError("Simulated retrieval failure")],
    ):
        query, vector, results = service.select_search_query(ORIGINAL_QUESTION)

    assert query == ORIGINAL_QUESTION

    assert vector == original_vector

    assert results == original_results

    print("Original retrieval results retained")

    print("Rewritten retrieval failure: PASSED")


def test_empty_vector_results():

    print("\n4. Empty vector results")

    (service, embeddings, rewriting, _, _) = create_mock_service()

    with patch.object(service, "vector_search", return_value=[]):
        with patch.object(service, "hybrid_search") as hybrid:
            results = service.retrieve_with_guardrail(ORIGINAL_QUESTION)

    assert results == []

    rewriting.rewrite_query.assert_not_called()

    hybrid.assert_not_called()

    assert embeddings.embed_query.call_count == 1

    print("Rewriting skipped")

    print("Hybrid retrieval skipped")

    print("Empty vector results: PASSED")


def test_guardrail():

    print("\n5. Similarity guardrail")

    (service, _, _, vector, _) = create_mock_service()

    for score, expected_pass in [(0.64, False), (0.65, True), (0.66, True)]:
        vector_results = [{"chunk_id": 20, "score": score}]

        expected_chunks = [{"chunk_id": 20, "score": score, "rrf_score": 0.03}]

        with patch.object(
            service,
            "select_search_query",
            return_value=(ORIGINAL_QUESTION, vector, vector_results),
        ):
            with patch.object(
                service, "hybrid_search", return_value=expected_chunks
            ) as hybrid:
                results = service.retrieve_with_guardrail(ORIGINAL_QUESTION)

        if expected_pass:
            assert results == expected_chunks

            hybrid.assert_called_once()

        else:
            assert results == []

            hybrid.assert_not_called()

        print(f"Similarity {score:.2f}: PASSED")

    print("Similarity guardrail: PASSED")


def test_candidate_reuse():

    print("\n6. Vector candidate reuse")

    (service, _, _, vector, _) = create_mock_service()

    vector_results = [{"chunk_id": 20, "score": 0.78}]

    fake_repository = Mock()

    fake_repository.keyword_search.return_value = [
        {"chunk_id": 20, "keyword_score": 0.08},
        {"chunk_id": 22, "keyword_score": 0.0},
    ]

    fake_repository.populate_missing_vector_scores.side_effect = (
        lambda chunks, *args, **kwargs: chunks
    )

    with patch("app.services.retrieval_service.SessionLocal"):
        with patch(
            "app.services.retrieval_service.RetrievalRepository",
            return_value=fake_repository,
        ):
            results = service.hybrid_search(
                "encoder layers", vector, vector_results=vector_results
            )

    fake_repository.vector_search.assert_not_called()

    fake_repository.keyword_search.assert_called_once()

    assert get_chunk_ids(results) == [20]

    assert results[0]["keyword_score"] == 0.08

    assert "rrf_score" in results[0]

    print("Redundant vector searches: 0")

    print("Zero-score keyword candidate excluded")

    print("Vector candidate reuse: PASSED")


def test_validation():

    print("\n7. Input validation")

    (service, embeddings, rewriting, _, _) = create_mock_service()

    cases = [
        ("", {}),
        ("   ", {}),
        ("Test question", {"top_k": 0}),
        ("Test question", {"similarity_threshold": -0.1}),
        ("Test question", {"similarity_threshold": 1.1}),
    ]

    for question, kwargs in cases:
        try:
            service.retrieve_with_guardrail(question, **kwargs)

        except ValueError as error:
            print("Rejected:", error)

        else:
            raise AssertionError("Invalid input accepted")

    embeddings.embed_query.assert_not_called()

    rewriting.rewrite_query.assert_not_called()

    print("Input validation: PASSED")


class ConnectionCheckingGeminiClient(GeminiClient):
    def __init__(self):

        super().__init__()

        self.embedding_calls = 0

        self.rewriting_calls = 0

    def embed(self, texts, task_type):

        assert engine.pool.checkedout() == 0

        self.embedding_calls += 1

        return super().embed(texts, task_type)

    def generate(self, prompt):

        assert engine.pool.checkedout() == 0

        self.rewriting_calls += 1

        return super().generate(prompt)


def get_document_id():

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        assert documents.count_documents() == 1

        document = documents.list_documents()[0]

        assert document.filename == "sample.pdf"

        return document.id


def test_real_hybrid_parity(service, document_id):

    print("\n8. Real hybrid retrieval parity")

    questions = [
        "How many layers are in the Transformer encoder?",
        "What is the value of dmodel?",
        "Which GPU hardware was used to train the large Transformer model?",
    ]

    for question in questions:
        print("\nQuestion:", question)

        # Reuse the exact same query embedding
        # for both implementations.

        vector = service.embedding_service.embed_query(question)

        old = original_hybrid_search(
            question, vector, top_k=settings.top_k, document_id=document_id
        )

        new = service.hybrid_search(
            question, vector, top_k=settings.top_k, document_id=document_id
        )

        assert get_chunk_ids(old) == (get_chunk_ids(new))

        assert len(new) == settings.top_k

        for old_chunk, new_chunk in zip(old, new, strict=True):
            for field in [
                "chunk_id",
                "document_id",
                "filename",
                "page",
                "chunk_index",
                "text",
            ]:
                assert old_chunk[field] == (new_chunk[field])

            for field in ["score", "rrf_score"]:
                assert np.isclose(old_chunk[field], new_chunk[field], atol=1e-6, rtol=0)

            assert ("keyword_score" in old_chunk) == ("keyword_score" in new_chunk)

            if "keyword_score" in old_chunk:
                assert np.isclose(
                    old_chunk["keyword_score"],
                    new_chunk["keyword_score"],
                    atol=1e-6,
                    rtol=0,
                )

        print("Original IDs:", get_chunk_ids(old))

        print("Modular IDs:", get_chunk_ids(new))

        print("Hybrid retrieval parity: PASSED")

    print("\nAll hybrid parity cases: PASSED")


def test_real_adaptive_retrieval(service, document_id):

    print("\n9. Real adaptive retrieval")

    cases = [
        ("How many layers are in the Transformer encoder?", True),
        ("What is the value of dmodel?", True),
        ("How do I prepare chicken biryani?", False),
    ]

    for question, expect_results in cases:
        print("\nQuestion:", question)

        start = time.perf_counter()

        results = service.retrieve_with_guardrail(
            question, document_id=document_id, document_hint=DOCUMENT_HINT
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

        if expect_results:
            assert len(results) == settings.top_k

            assert all(chunk["document_id"] == document_id for chunk in results)

            assert all("score" in chunk and "rrf_score" in chunk for chunk in results)

            for rank, chunk in enumerate(results, start=1):
                print(
                    f"Rank {rank}"
                    f" | Chunk {chunk['chunk_id']}"
                    f" | Page {chunk['page']}"
                    f" | Cosine {chunk['score']:.6f}"
                    f" | RRF {chunk['rrf_score']:.8f}"
                )

        else:
            assert results == []

            print("Unrelated question refused")

        print(f"Retrieval pipeline latency: {elapsed_ms:.2f} ms")

        assert engine.pool.checkedout() == 0

        print("Adaptive retrieval case: PASSED")

    print("\nReal adaptive retrieval: PASSED")


def test_missing_document(service):

    print("\n10. Missing document scope")

    results = service.retrieve_with_guardrail(
        "What is the Transformer?", document_id=uuid4()
    )

    assert results == []

    assert engine.pool.checkedout() == 0

    print("Missing document scope: PASSED")


def test_final_integrity():

    print("\n11. Final database integrity")

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        document_count = documents.count_documents()

        chunk_count = chunks.count_chunks()

        assert document_count == 1

        assert chunk_count == 86

    assert engine.pool.checkedout() == 0

    print("Documents:", document_count)

    print("Chunks:", chunk_count)

    print("Checked-out connections: 0")

    print("Database integrity: PASSED")


def main():

    test_rewriting_decisions()

    test_unchanged_query()

    test_rewritten_retrieval_failure()

    test_empty_vector_results()

    test_guardrail()

    test_candidate_reuse()

    test_validation()

    document_id = get_document_id()

    gemini = ConnectionCheckingGeminiClient()

    try:
        with (
            EmbeddingService(gemini) as embeddings,
            QueryRewritingService(gemini) as rewriting,
        ):
            service = RetrievalService(
                embedding_service=embeddings, rewriting_service=rewriting
            )

            test_real_hybrid_parity(service, document_id)

            test_real_adaptive_retrieval(service, document_id)

            test_missing_document(service)

        print("\nGemini usage")

        print("Embedding calls:", gemini.embedding_calls)

        print("Rewriting calls:", gemini.rewriting_calls)

    finally:
        gemini.close()

        print("Shared Gemini client closed")

    test_final_integrity()

    print("\n" + "=" * 60)

    print("ALL RETRIEVAL SERVICE TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
