import sys
import re
import time
import statistics

from pathlib import Path
from uuid import uuid4

import numpy as np

from sqlalchemy import select

from test_legacy_independence import is_legacy_import


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.core.constants import REFUSAL_MESSAGE

from app.db.session import engine, SessionLocal

from app.models.chunk import Chunk

from app.repositories.document_repository import DocumentRepository

from app.repositories.chunk_repository import ChunkRepository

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
        "question": ("What is the value of dmodel?"),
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
        "question": ("How do I prepare chicken biryani?"),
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
        "question": ("What is the Transformer?"),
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


def get_database_state():

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        document_count = documents.count_documents()

        chunk_count = chunks.count_chunks()

        assert document_count == 1

        document = documents.list_documents()[0]

        assert document.filename == "sample.pdf"

        return (document.id, document_count, chunk_count)


def verify_citations(answer, citations, document_id):

    inline_references = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}

    metadata_references = {citation["citation"] for citation in citations}

    assert inline_references == metadata_references

    assert len(citations) == len(metadata_references)

    assert all(1 <= number <= settings.top_k for number in inline_references)

    with SessionLocal() as session:
        for citation in citations:
            statement = select(Chunk).where(
                Chunk.document_id == document_id,
                Chunk.page_number == citation["page"],
                Chunk.chunk_index == (citation["chunk_index"]),
            )

            stored_chunk = session.execute(statement).scalar_one_or_none()

            assert stored_chunk is not None, "Cited database chunk not found"

            assert stored_chunk.content == (citation["text"])

            assert citation["filename"] == "sample.pdf"

            assert np.isfinite(citation["score"])

            assert -1.000001 <= citation["score"] <= 1.000001

    assert engine.pool.checkedout() == 0

    print("Citation database integrity: PASSED")


def run_test_case(service, gemini, case, document_id):

    print("\n" + "-" * 60)

    print("Test:", case["id"])

    print("Question:", case["question"])

    scoped_document_id = uuid4() if case.get("missing_document", False) else document_id

    rewriting_enabled = case.get("rewriting_enabled", settings.query_rewriting_enabled)

    print("Rewriting enabled:", rewriting_enabled)

    before = gemini.usage_snapshot()

    start = time.perf_counter()

    # Execute the complete modular RAG pipeline.

    answer, citations = service.answer_question(
        case["question"],
        top_k=settings.top_k,
        document_id=scoped_document_id,
        document_hint=DOCUMENT_HINT,
        rewriting_enabled=rewriting_enabled,
        similarity_threshold=(settings.similarity_threshold),
    )

    latency_ms = (time.perf_counter() - start) * 1000

    after = gemini.usage_snapshot()

    usage = {key: after[key] - before[key] for key in before}

    print("\nFinal answer:", answer)

    print("Valid citations:", len(citations))

    for citation in citations:
        print(
            f"[{citation['citation']}] "
            f"{citation['filename']}"
            f" | Page {citation['page']}"
            f" | Chunk {citation['chunk_index']}"
            f" | Cosine {citation['score']:.6f}"
        )

        print("Evidence:", citation["text"].replace("\n", " ")[:250])

    # Validate answer behavior.

    if case["answerable"]:
        assert answer != REFUSAL_MESSAGE, f"False refusal for {case['id']}"

        assert re.search(case["answer_pattern"], answer, re.IGNORECASE), (
            f"Expected answer pattern missing for {case['id']}"
        )

        assert citations, "Answer has no valid citations"

        assert usage["generation"] == 1

        verify_citations(answer, citations, document_id)

    else:
        assert answer == REFUSAL_MESSAGE, f"Expected refusal for {case['id']}"

        assert citations == []

        print("Refusal behavior: PASSED")

    # Verify expected execution paths.

    assert 1 <= usage["embedding"] <= 2

    assert 0 <= usage["rewriting"] <= 1

    assert 0 <= usage["generation"] <= 1

    if not rewriting_enabled:
        assert usage["rewriting"] == 0

        assert usage["embedding"] == 1

        print("Rewriting disabled: VERIFIED")

    if case.get("missing_document", False):
        assert usage["rewriting"] == 0

        assert usage["generation"] == 0

        assert usage["embedding"] == 1

        print("Missing document isolation: VERIFIED")

    assert engine.pool.checkedout() == 0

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

    print("Answerable tests passed:", f"{len(answerable_results)}/5")

    print("Refusal tests passed:", f"{len(refusal_results)}/3")

    print("Total tests passed:", f"{len(results)}/8")

    print("Validated citation entries:", citation_count)

    print(f"Average latency: {statistics.mean(latencies):.2f} ms")

    print(f"Median latency: {statistics.median(latencies):.2f} ms")

    print(f"Minimum latency: {min(latencies):.2f} ms")

    print(f"Maximum latency: {max(latencies):.2f} ms")

    usage = gemini.usage_snapshot()

    print("\nTotal provider operations")

    print("Embedding calls:", usage["embedding"])

    print("Rewriting calls:", usage["rewriting"])

    print("Answer generation calls:", usage["generation"])

    print("Total logical provider calls:", sum(usage.values()))


def main():

    print("Full modular RAG integration verification")

    initial_state = get_database_state()

    document_id, document_count, chunk_count = initial_state

    assert document_count == 1

    assert chunk_count == 86

    print("Document ID:", document_id)

    print("Embedding model:", settings.embedding_model)

    print("Generation model:", settings.generation_model)

    print("Top-K:", settings.top_k)

    print("Candidate-K:", settings.candidate_k)

    print("RRF constant:", settings.rrf_k)

    print("Similarity threshold:", settings.similarity_threshold)

    print("Rewrite threshold:", settings.rewrite_threshold)

    results = []

    gemini = TrackingGeminiClient()

    try:
        with RAGService(gemini) as service:
            for case in TEST_CASES:
                result = run_test_case(service, gemini, case, document_id)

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

    final_state = get_database_state()

    assert final_state == initial_state

    assert engine.pool.checkedout() == 0

    print("Documents:", final_state[1])

    print("Chunks:", final_state[2])

    print("Original document ID preserved")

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
