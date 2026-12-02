import argparse
import sys
import re
import time

from pathlib import Path
from uuid import UUID

import numpy as np

from test_legacy_independence import is_legacy_import


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.core.constants import REFUSAL_MESSAGE

from app.db.session import engine, SessionLocal

from app.integrations.gemini import GeminiClient

from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.repositories.retrieval_repository import RetrievalRepository

from app.services.embedding_service import EmbeddingService
from app.services.generation_service import GenerationService
from app.services.citation_service import CitationService


TEST_CASES = [
    {
        "id": "T1",
        "question": ("How many layers are in the Transformer encoder?"),
        "answer_pattern": r"\b(six|6)\b",
        "answerable": True,
    },
    {
        "id": "T2",
        "question": "What is the value of dmodel?",
        "answer_pattern": r"\b512\b",
        "answerable": True,
    },
    {
        "id": "T3",
        "question": (
            "Which GPU hardware was used to train the large Transformer model?"
        ),
        "answer_pattern": r"\bP100\b",
        "answerable": True,
    },
    {
        "id": "T4",
        "question": "How do I prepare chicken biryani?",
        "answer_pattern": None,
        "answerable": False,
    },
]


class CountingGeminiClient(GeminiClient):
    def __init__(self):

        super().__init__()

        self.embedding_calls = 0

        self.generation_calls = 0

    def embed(self, texts, task_type):

        assert engine.pool.checkedout() == 0, (
            "Database connection held during embedding generation"
        )

        self.embedding_calls += 1

        return super().embed(
            texts,
            task_type,
        )

    def generate(self, prompt):

        assert engine.pool.checkedout() == 0, (
            "Database connection held during answer generation"
        )

        self.generation_calls += 1

        return super().generate(prompt)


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
            "embedding_model": document.embedding_model,
            "chunk_size": document.chunk_size,
            "chunk_overlap": document.chunk_overlap,
        }


def verify_retrieved_chunk_scope(
    retrieved_chunks,
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        for source in retrieved_chunks:
            assert source["document_id"] == document_id

            stored = repository.get_by_id(
                source["chunk_id"],
                workspace_id=workspace_id,
            )

            assert stored is not None

            assert stored.document_id == document_id

            assert stored.content == source["text"]

            assert stored.page_number == source["page"]

            assert stored.chunk_index == source["chunk_index"]

    assert engine.pool.checkedout() == 0

    print("Retrieved chunk ownership: VERIFIED")


def verify_citation_integrity(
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

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        for citation in citations:
            citation_number = citation["citation"]

            assert 1 <= citation_number <= len(retrieved_chunks)

            source = retrieved_chunks[citation_number - 1]

            assert source["document_id"] == document_id

            stored = repository.get_by_id(
                source["chunk_id"],
                workspace_id=workspace_id,
            )

            assert stored is not None

            assert stored.document_id == document_id

            assert citation["filename"] == source["filename"]

            assert citation["page"] == stored.page_number == source["page"]

            assert (
                citation["chunk_index"] == stored.chunk_index == source["chunk_index"]
            )

            assert citation["text"] == stored.content == source["text"]

            assert np.isclose(
                citation["score"],
                source["score"],
                rtol=0,
                atol=1e-6,
            )

    print("Citation database integrity: PASSED")

    print("Citation workspace ownership: VERIFIED")


def run_test_case(
    case,
    document_id: UUID,
    embedding_service,
    generation_service,
    gemini,
    *,
    workspace_id: UUID,
):

    print("\n" + "-" * 60)

    print("Test:", case["id"])

    print("Question:", case["question"])

    total_start = time.perf_counter()

    generation_calls_before = gemini.generation_calls

    # Step 1: Generate query embedding.

    start = time.perf_counter()

    query_embedding = embedding_service.embed_query(case["question"])

    embedding_ms = (time.perf_counter() - start) * 1000

    assert len(query_embedding) == (settings.embedding_dimensions)

    assert np.all(np.isfinite(query_embedding))

    assert np.any(query_embedding)

    # Step 2: Retrieve relevant database chunks
    # within the selected workspace and document.

    start = time.perf_counter()

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        retrieved_chunks = repository.vector_search(
            query_embedding,
            top_k=settings.top_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

    retrieval_ms = (time.perf_counter() - start) * 1000

    assert engine.pool.checkedout() == 0

    assert len(retrieved_chunks) == settings.top_k

    assert all(chunk["document_id"] == document_id for chunk in retrieved_chunks)

    # Verify the ownership and content of every
    # retrieved chunk before answer generation.

    verification_start = time.perf_counter()

    verify_retrieved_chunk_scope(
        retrieved_chunks,
        document_id,
        workspace_id=workspace_id,
    )

    verification_seconds = time.perf_counter() - verification_start

    top_score = retrieved_chunks[0]["score"]

    print("Retrieved chunks:", len(retrieved_chunks))

    print(f"Top similarity: {top_score:.6f}")

    print(
        "Similarity threshold:",
        settings.similarity_threshold,
    )

    # Step 3: Apply similarity guardrail.

    generation_ms = 0.0

    if top_score < settings.similarity_threshold:
        print("Similarity guardrail: REFUSED")

        raw_answer = REFUSAL_MESSAGE

        answer, citations = CitationService.validate_citations(
            raw_answer,
            [],
        )

        assert gemini.generation_calls == (generation_calls_before)

    else:
        print("Similarity guardrail: PASSED")

        # Step 4: Generate grounded answer.

        start = time.perf_counter()

        raw_answer = generation_service.generate_answer(
            case["question"],
            retrieved_chunks,
        )

        generation_ms = (time.perf_counter() - start) * 1000

        # Step 5: Normalize and validate citations.

        answer, citations = CitationService.validate_citations(
            raw_answer,
            retrieved_chunks,
        )

        assert gemini.generation_calls == (generation_calls_before + 1)

    # Exclude the additional test-only ownership
    # verification from the pipeline latency.

    total_ms = (time.perf_counter() - total_start - verification_seconds) * 1000

    print("\nRaw answer:", raw_answer)

    print("Final answer:", answer)

    print("Valid citations:", len(citations))

    for citation in citations:
        print(
            f"[{citation['citation']}] "
            f"{citation['filename']}"
            f" | Page {citation['page']}"
            f" | Score {citation['score']:.6f}"
        )

    # Step 6: Verify expected behavior.

    if case["answerable"]:
        assert answer != REFUSAL_MESSAGE, f"False refusal for {case['id']}"

        assert re.search(
            case["answer_pattern"],
            answer,
            re.IGNORECASE,
        ), f"Expected answer pattern missing for {case['id']}"

        assert citations

        verify_citation_integrity(
            answer,
            citations,
            retrieved_chunks,
            document_id,
            workspace_id=workspace_id,
        )

        print("Expected answer pattern: VERIFIED")

    else:
        assert answer == REFUSAL_MESSAGE

        assert citations == []

        print("Refusal behavior: PASSED")

    print("\nLatency breakdown")

    print(f"Embedding: {embedding_ms:.2f} ms")

    print(f"Retrieval: {retrieval_ms:.2f} ms")

    print(f"Generation: {generation_ms:.2f} ms")

    print(f"Pipeline total: {total_ms:.2f} ms")

    print(f"Test-only ownership verification: {verification_seconds * 1000:.2f} ms")

    assert engine.pool.checkedout() == 0

    print(f"{case['id']}: PASSED")

    return total_ms


def test_empty_context(generation_service, gemini):

    print("\n" + "-" * 60)

    print("T5. Empty-context refusal")

    calls_before = gemini.generation_calls

    raw_answer = generation_service.generate_answer(
        "What is the Transformer?",
        [],
    )

    answer, citations = CitationService.validate_citations(
        raw_answer,
        [],
    )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    assert gemini.generation_calls == calls_before

    print("Answer:", answer)

    print("Additional generation calls: 0")

    print("T5: PASSED")


def test_legacy_independence():

    print("\nLegacy dependency verification")

    loaded_legacy_modules = sorted(
        name for name in sys.modules if is_legacy_import(name)
    )

    assert not loaded_legacy_modules, f"Legacy modules loaded: {loaded_legacy_modules}"

    print("Legacy modules loaded: 0")

    print("Legacy independence: PASSED")


def main():

    parser = argparse.ArgumentParser(
        description="Workspace-scoped AI service regression"
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the original research workspace",
    )

    args = parser.parse_args()

    workspace_id = args.workspace_id

    initial_state = get_database_state(
        workspace_id=workspace_id,
    )

    document_id = initial_state["document_id"]

    assert initial_state["documents"] == 1

    assert initial_state["chunks"] == 86

    assert initial_state["embedding_model"] == settings.embedding_model

    assert initial_state["chunk_size"] == settings.chunk_size

    assert initial_state["chunk_overlap"] == settings.chunk_overlap

    print("WORKSPACE-SCOPED AI SERVICE REGRESSION")

    print("Workspace ID:", workspace_id)

    print("Document ID:", document_id)

    print("Embedding model:", settings.embedding_model)

    print("Generation model:", settings.generation_model)

    print("Top-K:", settings.top_k)

    latencies = []

    gemini = CountingGeminiClient()

    try:
        with (
            EmbeddingService(gemini) as embedding_service,
            GenerationService(gemini) as generation_service,
        ):
            assert embedding_service.gemini is gemini

            assert generation_service.gemini is gemini

            print("Shared Gemini client: VERIFIED")

            for case in TEST_CASES:
                latency = run_test_case(
                    case,
                    document_id,
                    embedding_service,
                    generation_service,
                    gemini,
                    workspace_id=workspace_id,
                )

                latencies.append(latency)

            test_empty_context(
                generation_service,
                gemini,
            )

        print("\n" + "=" * 60)

        print("REGRESSION SUMMARY")

        print("Answerable tests passed: 3/3")

        print("Refusal tests passed: 2/2")

        print("Total tests passed: 5/5")

        print("Embedding calls:", gemini.embedding_calls)

        print("Generation calls:", gemini.generation_calls)

        assert gemini.embedding_calls == 4

        assert 3 <= gemini.generation_calls <= 4

        print(f"Average pipeline latency: {np.mean(latencies):.2f} ms")

        test_legacy_independence()

    finally:
        gemini.close()

        print("\nShared Gemini client closed")

    print("\nFinal database integrity")

    final_state = get_database_state(
        workspace_id=workspace_id,
    )

    assert final_state == initial_state

    assert engine.pool.checkedout() == 0

    print("Documents:", final_state["documents"])

    print("Chunks:", final_state["chunks"])

    print("Checked-out connections: 0")

    print("Database integrity: PASSED")

    print("\n" + "=" * 60)

    print("ALL AI SERVICE REGRESSION TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
