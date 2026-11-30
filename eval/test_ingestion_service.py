import sys
import hashlib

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

from app.services.ingestion_service import IngestionService


PDF_PATH = ROOT_DIR / "backend" / "data" / "sample.pdf"


class FakeEmbeddingGenerator:
    def __init__(self):

        self.calls = 0

    def __call__(self, chunks):

        self.calls += 1

        # Confirm no database connection is
        # held while generating embeddings.
        assert engine.pool.checkedout() == 0

        results = []

        for index, chunk in enumerate(chunks):
            vector = np.zeros(settings.embedding_dimensions, dtype=np.float32)

            vector[index % settings.embedding_dimensions] = 1.0

            results.append({**chunk, "embedding": vector.tolist()})

        return results


def invalid_embedding_generator(chunks):

    return [{**chunk, "embedding": [1.0, 2.0, 3.0]} for chunk in chunks]


def create_test_pdf(path):

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text((72, 72), "Synthetic ingestion test document.")

        page.insert_text((72, 100), f"Unique reference: {uuid4().hex}")

        page = document.new_page()

        page.insert_text((72, 72), "The encoder contains attention layers.")

        document.save(path)


def get_database_counts():

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        return (documents.count_documents(), chunks.count_chunks())


def test_file_hash():

    print("\n1. File hash parity")

    service = IngestionService()

    original_hash = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()

    new_hash = service.calculate_file_hash(PDF_PATH)

    assert original_hash == new_hash

    print("SHA-256:", new_hash)

    print("File hash parity: PASSED")


def test_existing_document():

    print("\n2. Existing document deduplication")

    generator = FakeEmbeddingGenerator()

    service = IngestionService(embedding_generator=generator)

    result = service.ingest_document(PDF_PATH)

    assert result.already_exists is True

    assert result.total_pages == 11

    assert result.total_chunks == 86

    assert generator.calls == 0

    print("Document ID:", result.document_id)

    print("Already exists:", result.already_exists)

    print("Embedding calls:", generator.calls)

    print("Existing deduplication: PASSED")


def test_new_ingestion():

    print("\n3. New document ingestion")

    generator = FakeEmbeddingGenerator()

    service = IngestionService(embedding_generator=generator)

    initial_counts = get_database_counts()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "ingestion_test.pdf"

        create_test_pdf(path)

        file_hash = service.calculate_file_hash(path)

        try:
            result = service.ingest_document(path)

            assert result.already_exists is False

            assert result.total_pages == 2

            assert result.total_chunks == 2

            assert generator.calls == 1

            assert get_database_counts() == (
                initial_counts[0] + 1,
                initial_counts[1] + 2,
            )

            print("Document ID:", result.document_id)

            print("Total pages:", result.total_pages)

            print("Total chunks:", result.total_chunks)

            print("Embedding calls:", generator.calls)

            print("New ingestion: PASSED")

            print("\n4. Persisted document verification")

            with SessionLocal() as session:
                documents = DocumentRepository(session)

                chunks = ChunkRepository(session)

                stored = documents.get_by_id(result.document_id)

                assert stored is not None

                assert stored.file_hash == file_hash

                assert stored.total_pages == 2

                assert stored.chunk_size == (settings.chunk_size)

                assert stored.chunk_overlap == (settings.chunk_overlap)

                stored_chunks = chunks.list_by_document(result.document_id)

                assert len(stored_chunks) == 2

                for index, chunk in enumerate(stored_chunks):
                    vector = np.asarray(chunk.embedding, dtype=np.float32)

                    assert vector.shape == (settings.embedding_dimensions,)

                    assert vector[index] == 1.0

                    assert np.count_nonzero(vector) == 1

                    assert chunk.search_vector

                    assert chunk.page_number == (index + 1)

            print("Persisted document: PASSED")

            print("\n5. Repeated ingestion")

            duplicate = service.ingest_document(path)

            assert duplicate.already_exists is True

            assert duplicate.document_id == result.document_id

            assert generator.calls == 1

            assert get_database_counts() == (
                initial_counts[0] + 1,
                initial_counts[1] + 2,
            )

            print("Same document ID returned")

            print("Total embedding calls:", generator.calls)

            print("Repeated ingestion: PASSED")

        finally:
            # Remove only the synthetic test
            # document, identified by its hash.

            with SessionLocal.begin() as session:
                documents = DocumentRepository(session)

                document = documents.get_by_file_hash(file_hash)

                if document is not None:
                    documents.delete(document.id)

            print("\nTemporary document cleaned up")

    assert get_database_counts() == initial_counts

    print("Cleanup verification: PASSED")


def test_transaction_rollback():

    print("\n6. Failed ingestion rollback")

    service = IngestionService(embedding_generator=(invalid_embedding_generator))

    initial_counts = get_database_counts()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "rollback_test.pdf"

        create_test_pdf(path)

        file_hash = service.calculate_file_hash(path)

        try:
            service.ingest_document(path)

        except ValueError as error:
            assert "Invalid embedding dimensions" in str(error)

            print("Expected failure:", error)

        else:
            raise AssertionError("Invalid ingestion was accepted")

        with SessionLocal() as session:
            documents = DocumentRepository(session)

            assert documents.get_by_file_hash(file_hash) is None

    assert get_database_counts() == initial_counts

    print("No partial document persisted")

    print("Transaction rollback: PASSED")


def test_missing_file():

    print("\n7. Missing file handling")

    service = IngestionService()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "missing.pdf"

        try:
            service.ingest_document(path)

        except FileNotFoundError:
            print("Missing file rejected")

        else:
            raise AssertionError("Missing file accepted")

    print("Missing file handling: PASSED")


def test_final_integrity():

    print("\n8. Final database integrity")

    document_count, chunk_count = get_database_counts()

    print("Documents:", document_count)

    print("Chunks:", chunk_count)

    assert document_count == 1

    assert chunk_count == 86

    assert engine.pool.checkedout() == 0

    print("Connections checked out: 0")

    print("Final integrity: PASSED")


if __name__ == "__main__":
    try:
        assert get_database_counts() == (1, 86)

        test_file_hash()

        test_existing_document()

        test_new_ingestion()

        test_transaction_rollback()

        test_missing_file()

        test_final_integrity()

        print("\n" + "=" * 60)

        print("ALL INGESTION SERVICE TESTS PASSED")

    finally:
        engine.dispose()
