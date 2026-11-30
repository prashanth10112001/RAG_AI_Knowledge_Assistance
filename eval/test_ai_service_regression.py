import sys
import re
import time

from pathlib import Path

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
        "question": ("What is the value of dmodel?"),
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
        "question": ("How do I prepare chicken biryani?"),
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

        return super().embed(texts, task_type)

    def generate(self, prompt):

        assert engine.pool.checkedout() == 0, (
            "Database connection held during answer generation"
        )

        self.generation_calls += 1

        return super().generate(prompt)


def get_database_counts():

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        return (documents.count_documents(), chunks.count_chunks())


def get_document_id():

    with SessionLocal() as session:
        repository = DocumentRepository(session)

        assert repository.count_documents() == 1

        document = repository.list_documents()[0]

        assert document.filename == "sample.pdf"

        return document.id


def verify_citation_integrity(answer, citations, retrieved_chunks, document_id):

    inline_references = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}

    metadata_references = {citation["citation"] for citation in citations}

    assert inline_references == (metadata_references)

    assert len(citations) == len(metadata_references)

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        for citation in citations:
            citation_number = citation["citation"]

            assert 1 <= citation_number <= len(retrieved_chunks)

            source = retrieved_chunks[citation_number - 1]

            stored = repository.get_by_id(source["chunk_id"])

            assert stored is not None

            assert stored.document_id == document_id

            assert citation["filename"] == (source["filename"])

            assert citation["page"] == (stored.page_number)

            assert citation["chunk_index"] == (stored.chunk_index)

            assert citation["text"] == (stored.content)

            assert np.isclose(citation["score"], source["score"], rtol=0, atol=1e-6)

    print("Citation database integrity: PASSED")


def run_test_case(case, document_id, embedding_service, generation_service, gemini):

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

    # Step 2: Retrieve relevant database chunks.

    start = time.perf_counter()

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        retrieved_chunks = repository.vector_search(
            query_embedding, top_k=settings.top_k, document_id=document_id
        )

    retrieval_ms = (time.perf_counter() - start) * 1000

    assert engine.pool.checkedout() == 0

    assert len(retrieved_chunks) == settings.top_k

    assert all(chunk["document_id"] == document_id for chunk in retrieved_chunks)

    top_score = retrieved_chunks[0]["score"]

    print("Retrieved chunks:", len(retrieved_chunks))

    print(f"Top similarity: {top_score:.6f}")

    print("Similarity threshold:", settings.similarity_threshold)

    # Step 3: Apply similarity guardrail.

    generation_ms = 0.0

    if top_score < settings.similarity_threshold:
        print("Similarity guardrail: REFUSED")

        raw_answer = REFUSAL_MESSAGE

        answer, citations = CitationService.validate_citations(raw_answer, [])

        assert gemini.generation_calls == (generation_calls_before)

    else:
        print("Similarity guardrail: PASSED")

        # Step 4: Generate grounded answer.

        start = time.perf_counter()

        raw_answer = generation_service.generate_answer(
            case["question"], retrieved_chunks
        )

        generation_ms = (time.perf_counter() - start) * 1000

        # Step 5: Normalize and validate citations.

        answer, citations = CitationService.validate_citations(
            raw_answer, retrieved_chunks
        )

    total_ms = (time.perf_counter() - total_start) * 1000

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

        assert re.search(case["answer_pattern"], answer, re.IGNORECASE), (
            f"Expected answer pattern missing for {case['id']}"
        )

        assert citations

        verify_citation_integrity(answer, citations, retrieved_chunks, document_id)

    else:
        assert answer == REFUSAL_MESSAGE

        assert citations == []

        print("Refusal behavior: PASSED")

    print("\nLatency breakdown")

    print(f"Embedding: {embedding_ms:.2f} ms")

    print(f"Retrieval: {retrieval_ms:.2f} ms")

    print(f"Generation: {generation_ms:.2f} ms")

    print(f"Pipeline total: {total_ms:.2f} ms")

    assert engine.pool.checkedout() == 0

    print(f"{case['id']}: PASSED")

    return total_ms


def test_empty_context(generation_service, gemini):

    print("\n" + "-" * 60)

    print("T5. Empty-context refusal")

    calls_before = gemini.generation_calls

    raw_answer = generation_service.generate_answer("What is the Transformer?", [])

    answer, citations = CitationService.validate_citations(raw_answer, [])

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

    initial_counts = get_database_counts()

    assert initial_counts == (1, 86)

    document_id = get_document_id()

    print("AI service integration regression")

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
                    case, document_id, embedding_service, generation_service, gemini
                )

                latencies.append(latency)

            test_empty_context(generation_service, gemini)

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

    final_counts = get_database_counts()

    assert final_counts == initial_counts

    assert engine.pool.checkedout() == 0

    print("Documents:", final_counts[0])

    print("Chunks:", final_counts[1])

    print("Checked-out connections: 0")

    print("Database integrity: PASSED")

    print("\n" + "=" * 60)

    print("ALL AI SERVICE REGRESSION TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
