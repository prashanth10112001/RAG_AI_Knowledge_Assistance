import sys
import time

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pymupdf


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository

from app.repositories.chunk_repository import ChunkRepository

from app.repositories.retrieval_repository import RetrievalRepository

from app.services.ingestion_service import IngestionService, generate_embedded_chunks

from legacy.rag import generate_query_embedding


class CountingEmbeddingGenerator:
    def __init__(self):

        self.calls = 0

    def __call__(self, chunks):

        self.calls += 1

        assert engine.pool.checkedout() == 0

        return generate_embedded_chunks(chunks)


def get_database_counts():

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        return (documents.count_documents(), chunks.count_chunks())


def create_regression_pdf(path):

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text((72, 72), "PostgreSQL Database Transactions", fontsize=14)

        page.insert_text(
            (72, 105),
            (
                "A database transaction groups operations "
                "into a single atomic unit.\n"
                "COMMIT permanently saves successful changes.\n"
                "ROLLBACK reverses uncommitted changes "
                "when an operation fails.\n"
                "Atomicity ensures that all operations succeed "
                "or none are applied."
            ),
            fontsize=11,
        )

        page = document.new_page()

        page.insert_text(
            (72, 72), "Transformer Neural Network Architecture", fontsize=14
        )

        page.insert_text(
            (72, 105),
            (
                "The Transformer uses attention mechanisms "
                "to process sequences.\n"
                "Self-attention captures relationships "
                "between tokens.\n"
                "The encoder builds contextual representations.\n"
                "The decoder uses encoder-decoder attention "
                "to access input information."
            ),
            fontsize=11,
        )

        document.set_metadata({"title": f"Ingestion regression {uuid4().hex}"})

        document.save(path)


def verify_persisted_embeddings(document_id):

    print("\n2. Persisted real embeddings")

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        document = documents.get_by_id(document_id)

        assert document is not None

        assert document.embedding_model == (settings.embedding_model)

        stored_chunks = chunks.list_by_document(document_id)

        assert len(stored_chunks) == 2

        vectors = []

        for chunk in stored_chunks:
            vector = (
                chunk.embedding.to_numpy()
                if hasattr(chunk.embedding, "to_numpy")
                else np.asarray(chunk.embedding, dtype=np.float32)
            )

            assert vector.shape == (settings.embedding_dimensions,)

            assert np.all(np.isfinite(vector))

            assert np.any(vector)

            assert chunk.search_vector

            vectors.append(vector)

            print(
                f"Chunk {chunk.id}"
                f" | Page {chunk.page_number}"
                f" | Dimensions: {len(vector)}"
                f" | Norm: {np.linalg.norm(vector):.6f}"
            )

        assert not np.allclose(vectors[0], vectors[1])

        print("Distinct semantic embeddings: VERIFIED")

    print("Persisted embeddings: PASSED")


def verify_semantic_retrieval(document_id):

    print("\n3. Semantic retrieval")

    questions = [
        ("How can uncommitted database changes be reversed?", 1),
        ("How does the Transformer capture relationships between tokens?", 2),
    ]

    for question, expected_page in questions:
        assert engine.pool.checkedout() == 0

        query_embedding = generate_query_embedding(question)

        with SessionLocal() as session:
            repository = RetrievalRepository(session)

            results = repository.vector_search(
                query_embedding, top_k=2, document_id=document_id
            )

        assert len(results) == 2

        assert all(result["document_id"] == document_id for result in results)

        print("\nQuestion:", question)

        for rank, result in enumerate(results, start=1):
            print(
                f"Rank {rank}"
                f" | Page {result['page']}"
                f" | Similarity: "
                f"{result['score']:.6f}"
            )

        assert results[0]["page"] == expected_page, (
            f"Expected page {expected_page}, received page {results[0]['page']}"
        )

        assert results[0]["score"] > results[1]["score"]

        print("Semantic ranking: PASSED")

    print("\nSemantic retrieval: PASSED")


def main():

    initial_counts = get_database_counts()

    assert initial_counts == (1, 86)

    generator = CountingEmbeddingGenerator()

    service = IngestionService(embedding_generator=generator)

    with TemporaryDirectory() as directory:
        path = Path(directory) / "ingestion_regression.pdf"

        create_regression_pdf(path)

        file_hash = service.calculate_file_hash(path)

        # Ensure cleanup can never delete
        # a pre-existing document.

        assert service.find_existing_document(file_hash) is None

        try:
            print("\n1. Real Gemini document ingestion")

            start = time.perf_counter()

            result = service.ingest_document(path)

            elapsed_ms = (time.perf_counter() - start) * 1000

            assert result.already_exists is False

            assert result.total_pages == 2

            assert result.total_chunks == 2

            assert generator.calls == 1

            assert get_database_counts() == (2, 88)

            print("Document ID:", result.document_id)

            print("Pages:", result.total_pages)

            print("Chunks:", result.total_chunks)

            print(f"Ingestion latency: {elapsed_ms:.2f} ms")

            print("Real ingestion: PASSED")

            verify_persisted_embeddings(result.document_id)

            verify_semantic_retrieval(result.document_id)

            print("\n4. Real ingestion deduplication")

            duplicate = service.ingest_document(path)

            assert duplicate.already_exists is True

            assert duplicate.document_id == result.document_id

            assert generator.calls == 1

            assert get_database_counts() == (2, 88)

            print("Same document ID returned")

            print("Additional embedding generation: 0")

            print("Deduplication: PASSED")

        finally:
            print("\n5. Temporary document cleanup")

            with SessionLocal.begin() as session:
                documents = DocumentRepository(session)

                temporary = documents.get_by_file_hash(file_hash)

                if temporary is not None:
                    documents.delete(temporary.id)

            assert get_database_counts() == (initial_counts)

            print("Temporary document removed")

            print("Cleanup: PASSED")

    print("\n6. Final database integrity")

    document_count, chunk_count = get_database_counts()

    print("Documents:", document_count)

    print("Chunks:", chunk_count)

    print("Checked-out connections:", engine.pool.checkedout())

    assert document_count == 1

    assert chunk_count == 86

    assert engine.pool.checkedout() == 0

    print("Final integrity: PASSED")

    print("\n" + "=" * 60)

    print("ALL INGESTION REGRESSION TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
