import argparse
import sys
import re
import time
import statistics

from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np

from test_legacy_independence import is_legacy_import


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.core.constants import REFUSAL_MESSAGE

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.workspace_repository import WorkspaceRepository

from app.integrations.gemini import GeminiClient

from app.services.rag_service import RAGService


DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"


TEST_CASES = [
    {
        "id": "T1",
        "question": ("How many layers are in the Transformer encoder?"),
        "answerable": True,
        "answer_pattern": r"\b(six|6)\b",
    },
    {
        "id": "T2",
        "question": "What is the value of dmodel?",
        "answerable": True,
        "answer_pattern": r"\b512\b",
    },
    {
        "id": "T3",
        "question": (
            "Which GPU hardware was used to train the large Transformer model?"
        ),
        "answerable": True,
        "answer_pattern": r"\bP100\b",
    },
    {
        "id": "T4",
        "question": (
            "What BLEU score did the big Transformer "
            "achieve on English-to-German translation?"
        ),
        "answerable": True,
        "answer_pattern": r"\b28\.4\b",
    },
    {
        "id": "T5",
        "question": "How do I prepare chicken biryani?",
        "answerable": False,
        "answer_pattern": None,
    },
    {
        "id": "T6",
        "question": ("What was the Transformer training cost in US dollars?"),
        "answerable": False,
        "answer_pattern": None,
    },
    {
        "id": "T7",
        "question": "What is the Transformer?",
        "answerable": False,
        "answer_pattern": None,
        "missing_document": True,
    },
    {
        "id": "T8",
        "question": ("How many layers are in the Transformer encoder?"),
        "answerable": True,
        "answer_pattern": r"\b(six|6)\b",
        "rewriting_enabled": False,
    },
]


class TrackingGeminiClient(GeminiClient):
    def __init__(self):

        super().__init__()

        self.embedding_calls = 0

        self.rewriting_calls = 0

        self.answer_generation_calls = 0

        self.close_calls = 0

    def embed(self, texts, task_type):

        assert engine.pool.checkedout() == 0, (
            "Database connection held during embedding generation"
        )

        self.embedding_calls += 1

        return super().embed(texts, task_type)

    def generate(self, prompt):

        assert engine.pool.checkedout() == 0, (
            "Database connection held during text generation"
        )

        if prompt.startswith("You are a search query optimization assistant"):
            self.rewriting_calls += 1

        elif prompt.startswith("You are an AI knowledge assistant"):
            self.answer_generation_calls += 1

        else:
            raise AssertionError("Unexpected generation prompt type")

        return super().generate(prompt)

    def close(self):

        self.close_calls += 1

        super().close()

    def usage_snapshot(self):

        return {
            "embedding": self.embedding_calls,
            "rewriting": self.rewriting_calls,
            "generation": self.answer_generation_calls,
        }


def get_database_state(*, workspace_id: UUID):

    with SessionLocal() as session:
        workspaces = WorkspaceRepository(session)

        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        workspace = workspaces.get_by_id(workspace_id)

        assert workspace is not None

        document_count = documents.count_documents(
            workspace_id=workspace_id,
        )

        assert document_count == 1

        records = documents.list_documents(
            workspace_id=workspace_id,
        )

        assert len(records) == 1

        document = records[0]

        assert document.filename == "sample.pdf"

        assert document.workspace_id == workspace_id

        chunk_count = chunks.count_chunks(
            workspace_id=workspace_id,
        )

        assert chunk_count == 86

        assert (
            chunks.count_by_document(
                document.id,
                workspace_id=workspace_id,
            )
            == chunk_count
        )

        return {
            "workspace_id": workspace_id,
            "document_id": document.id,
            "file_hash": document.file_hash,
            "documents": document_count,
            "chunks": chunk_count,
            "total_pages": document.total_pages,
            "chunk_size": document.chunk_size,
            "chunk_overlap": document.chunk_overlap,
            "embedding_model": document.embedding_model,
        }


def verify_retrieved_chunk_scope(
    retrieved_chunks,
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        # An empty result does not require an
        # existing document.

        if retrieved_chunks:
            document = documents.get_by_id(
                document_id,
                workspace_id=workspace_id,
            )

            assert document is not None

            assert document.workspace_id == workspace_id

            for source in retrieved_chunks:
                assert source["document_id"] == document_id

                assert source["filename"] == document.filename

                stored_chunk = chunks.get_by_id(
                    source["chunk_id"],
                    workspace_id=workspace_id,
                )

                assert stored_chunk is not None

                assert stored_chunk.document_id == document_id

                assert stored_chunk.page_number == source["page"]

                assert stored_chunk.chunk_index == source["chunk_index"]

                assert stored_chunk.content == source["text"]

                assert np.isfinite(source["score"])

                assert -1.000001 <= source["score"] <= 1.000001

    assert engine.pool.checkedout() == 0

    print("Retrieved chunk ownership: VERIFIED")


def verify_citations(
    answer,
    citations,
    retrieved_chunks,
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    inline_references = {
        int(number)
        for number in re.findall(
            r"\[(\d+)\]",
            answer,
        )
    }

    metadata_references = {citation["citation"] for citation in citations}

    assert inline_references == metadata_references

    assert len(citations) == len(metadata_references)

    assert all(1 <= number <= len(retrieved_chunks) for number in inline_references)

    assert len(retrieved_chunks) <= settings.top_k

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        for citation in citations:
            citation_number = citation["citation"]

            source = retrieved_chunks[citation_number - 1]

            assert source["document_id"] == document_id

            stored_chunk = repository.get_by_id(
                source["chunk_id"],
                workspace_id=workspace_id,
            )

            assert stored_chunk is not None, (
                "Cited database chunk not found in the selected workspace"
            )

            assert stored_chunk.document_id == document_id

            assert citation["filename"] == source["filename"] == "sample.pdf"

            assert citation["page"] == source["page"] == stored_chunk.page_number

            assert (
                citation["chunk_index"]
                == source["chunk_index"]
                == stored_chunk.chunk_index
            )

            assert citation["text"] == source["text"] == stored_chunk.content

            assert np.isfinite(citation["score"])

            assert -1.000001 <= citation["score"] <= 1.000001

            assert np.isclose(
                citation["score"],
                source["score"],
                atol=1e-6,
                rtol=0,
            )

    assert engine.pool.checkedout() == 0

    print("Citation database integrity: PASSED")

    print("Citation workspace ownership: VERIFIED")


def run_test_case(
    service,
    gemini,
    case,
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    print("\n" + "-" * 60)

    print("Test:", case["id"])

    print("Question:", case["question"])

    scoped_document_id = uuid4() if case.get("missing_document", False) else document_id

    rewriting_enabled = case.get(
        "rewriting_enabled",
        settings.query_rewriting_enabled,
    )

    print("Workspace ID:", workspace_id)

    print("Document scope:", scoped_document_id)

    print("Rewriting enabled:", rewriting_enabled)

    captured = {
        "retrieved_chunks": [],
    }

    original_retrieve = service.retrieval_service.retrieve_with_guardrail

    original_generate = service.generation_service.generate_answer

    def capture_retrieval(*args, **kwargs):

        # Ensure RAGService forwards the exact
        # workspace and document scope.

        assert kwargs["workspace_id"] == workspace_id

        assert kwargs["document_id"] == scoped_document_id

        retrieved_chunks = original_retrieve(
            *args,
            **kwargs,
        )

        captured["retrieved_chunks"] = [dict(chunk) for chunk in retrieved_chunks]

        return retrieved_chunks

    def capture_generation(question, context):

        # Generation must receive the original question
        # and the same context returned by retrieval.

        assert question == case["question"].strip()

        assert context == captured["retrieved_chunks"]

        assert engine.pool.checkedout() == 0

        return original_generate(
            question,
            context,
        )

    before = gemini.usage_snapshot()

    start = time.perf_counter()

    # Execute the real modular RAG pipeline.
    # The wrappers observe the actual execution
    # without replacing retrieval or generation.

    with (
        patch.object(
            service.retrieval_service,
            "retrieve_with_guardrail",
            side_effect=capture_retrieval,
        ) as retrieval_call,
        patch.object(
            service.generation_service,
            "generate_answer",
            side_effect=capture_generation,
        ) as generation_call,
    ):
        answer, citations = service.answer_question(
            case["question"],
            top_k=settings.top_k,
            document_id=scoped_document_id,
            document_hint=DOCUMENT_HINT,
            rewriting_enabled=rewriting_enabled,
            similarity_threshold=settings.similarity_threshold,
            workspace_id=workspace_id,
        )

    latency_ms = (time.perf_counter() - start) * 1000

    retrieval_call.assert_called_once()

    retrieval_call.assert_called_once_with(
        case["question"].strip(),
        top_k=settings.top_k,
        document_id=scoped_document_id,
        document_hint=DOCUMENT_HINT,
        rewriting_enabled=rewriting_enabled,
        similarity_threshold=settings.similarity_threshold,
        workspace_id=workspace_id,
    )

    retrieved_chunks = captured["retrieved_chunks"]

    assert len(retrieved_chunks) <= settings.top_k

    # Ownership verification is outside the
    # measured RAG execution time.

    verify_retrieved_chunk_scope(
        retrieved_chunks,
        scoped_document_id,
        workspace_id=workspace_id,
    )

    after = gemini.usage_snapshot()

    usage = {key: after[key] - before[key] for key in before}

    print("\nFinal answer:", answer)

    print("Retrieved chunks:", len(retrieved_chunks))

    print("Valid citations:", len(citations))

    for citation in citations:
        print(
            f"[{citation['citation']}] "
            f"{citation['filename']}"
            f" | Page {citation['page']}"
            f" | Chunk {citation['chunk_index']}"
            f" | Cosine {citation['score']:.6f}"
        )

        print(
            "Evidence:",
            citation["text"].replace("\n", " ")[:250],
        )

    # Validate answer behavior.

    if case["answerable"]:
        assert answer != REFUSAL_MESSAGE, f"False refusal for {case['id']}"

        assert re.search(
            case["answer_pattern"],
            answer,
            re.IGNORECASE,
        ), f"Expected answer pattern missing for {case['id']}"

        assert retrieved_chunks

        assert citations, "Answer has no valid citations"

        assert usage["generation"] == 1

        generation_call.assert_called_once()

        verify_citations(
            answer,
            citations,
            retrieved_chunks,
            scoped_document_id,
            workspace_id=workspace_id,
        )

        print("Expected answer pattern: VERIFIED")

    else:
        assert answer == REFUSAL_MESSAGE, f"Expected refusal for {case['id']}"

        assert citations == []

        print("Refusal behavior: PASSED")

    # Verify expected execution paths.

    assert 1 <= usage["embedding"] <= 2

    assert 0 <= usage["rewriting"] <= 1

    assert 0 <= usage["generation"] <= 1

    if not retrieved_chunks:
        generation_call.assert_not_called()

        assert usage["generation"] == 0

        print("No evidence — generation skipped: VERIFIED")

    if not rewriting_enabled:
        assert usage["rewriting"] == 0

        assert usage["embedding"] == 1

        print("Rewriting disabled: VERIFIED")

    if case.get("missing_document", False):
        assert retrieved_chunks == []

        assert usage["rewriting"] == 0

        assert usage["generation"] == 0

        assert usage["embedding"] == 1

        generation_call.assert_not_called()

        print("Missing document isolation: VERIFIED")

    assert engine.pool.checkedout() == 0

    print("Workspace propagation: VERIFIED")

    print("Document propagation: VERIFIED")

    print("\nProvider usage")

    print("Embedding calls:", usage["embedding"])

    print("Rewriting calls:", usage["rewriting"])

    print("Answer generation calls:", usage["generation"])

    print(f"End-to-end latency: {latency_ms:.2f} ms")

    print(f"{case['id']}: PASSED")

    return {
        "id": case["id"],
        "answerable": case["answerable"],
        "latency_ms": latency_ms,
        "retrieved_chunk_count": len(retrieved_chunks),
        "citation_count": len(citations),
        "usage": usage,
    }


def verify_legacy_independence():

    print("\nLegacy independence verification")

    loaded = sorted(name for name in sys.modules if is_legacy_import(name))

    assert not loaded, f"Legacy modules loaded: {loaded}"

    print("Legacy modules loaded:", len(loaded))

    print("Legacy independence: PASSED")


def print_summary(results, gemini):

    print("\n" + "=" * 60)

    print("MODULAR RAG INTEGRATION SUMMARY")

    answerable_results = [result for result in results if result["answerable"]]

    refusal_results = [result for result in results if not result["answerable"]]

    latencies = [result["latency_ms"] for result in results]

    citation_count = sum(result["citation_count"] for result in results)

    retrieved_chunk_count = sum(result["retrieved_chunk_count"] for result in results)

    assert len(answerable_results) == 5

    assert len(refusal_results) == 3

    assert len(results) == 8

    print(
        "Answerable tests passed:",
        f"{len(answerable_results)}/5",
    )

    print(
        "Refusal tests passed:",
        f"{len(refusal_results)}/3",
    )

    print(
        "Total tests passed:",
        f"{len(results)}/8",
    )

    print(
        "Validated retrieved chunk entries:",
        retrieved_chunk_count,
    )

    print(
        "Validated citation entries:",
        citation_count,
    )

    print(f"Average latency: {statistics.mean(latencies):.2f} ms")

    print(f"Median latency: {statistics.median(latencies):.2f} ms")

    print(f"Minimum latency: {min(latencies):.2f} ms")

    print(f"Maximum latency: {max(latencies):.2f} ms")

    usage = gemini.usage_snapshot()

    # Verify per-question usage matches the
    # cumulative Gemini client counters.

    for key in usage:
        assert usage[key] == sum(result["usage"][key] for result in results)

    print("\nTotal provider operations")

    print("Embedding calls:", usage["embedding"])

    print("Rewriting calls:", usage["rewriting"])

    print("Answer generation calls:", usage["generation"])

    print(
        "Total logical provider calls:",
        sum(usage.values()),
    )


def main():

    parser = argparse.ArgumentParser(
        description=("Workspace-scoped modular RAG integration regression")
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the original research workspace",
    )

    args = parser.parse_args()

    workspace_id = args.workspace_id

    print("FULL WORKSPACE-SCOPED RAG INTEGRATION")

    initial_state = get_database_state(
        workspace_id=workspace_id,
    )

    document_id = initial_state["document_id"]

    assert initial_state["documents"] == 1

    assert initial_state["chunks"] == 86

    assert initial_state["total_pages"] == 11

    assert initial_state["embedding_model"] == settings.embedding_model

    assert initial_state["chunk_size"] == settings.chunk_size

    assert initial_state["chunk_overlap"] == settings.chunk_overlap

    print("Workspace ID:", workspace_id)

    print("Document ID:", document_id)

    print("Embedding model:", settings.embedding_model)

    print("Generation model:", settings.generation_model)

    print("Top-K:", settings.top_k)

    print("Candidate-K:", settings.candidate_k)

    print("RRF constant:", settings.rrf_k)

    print(
        "Similarity threshold:",
        settings.similarity_threshold,
    )

    print(
        "Rewrite threshold:",
        settings.rewrite_threshold,
    )

    results = []

    gemini = TrackingGeminiClient()

    try:
        with RAGService(gemini) as service:
            for case in TEST_CASES:
                result = run_test_case(
                    service,
                    gemini,
                    case,
                    document_id,
                    workspace_id=workspace_id,
                )

                results.append(result)

        assert gemini.close_calls == 0, (
            "RAGService closed an externally owned Gemini client"
        )

        print("\nExternal client ownership: PASSED")

        print_summary(results, gemini)

        verify_legacy_independence()

    finally:
        gemini.close()

        print("\nShared Gemini client closed")

    assert gemini.close_calls == 1

    print("Client cleanup: PASSED")

    # Verify original database integrity.

    print("\nFinal database integrity")

    final_state = get_database_state(
        workspace_id=workspace_id,
    )

    assert final_state == initial_state

    assert engine.pool.checkedout() == 0

    print("Documents:", final_state["documents"])

    print("Chunks:", final_state["chunks"])

    print("Original workspace ID preserved")

    print("Original document ID preserved")

    print("Original file hash preserved")

    print("Checked-out connections: 0")

    print("Database integrity: PASSED")

    assert len(results) == 8

    print("\n" + "=" * 60)

    print("ALL MODULAR RAG INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
