import sys

from pathlib import Path
from uuid import uuid4

import numpy as np

from sqlalchemy.exc import IntegrityError


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository

from app.repositories.chunk_repository import ChunkRepository


def create_test_document(repository):

    return repository.create(
        filename="chunk_repository_test.pdf",
        file_hash=uuid4().hex,
        total_pages=2,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        embedding_model=settings.embedding_model,
    )


def create_test_chunks():

    chunks = []

    for index in range(3):
        embedding = np.zeros(settings.embedding_dimensions, dtype=np.float32)

        embedding[index] = 1.0

        chunks.append(
            {
                "page": 1 if index < 2 else 2,
                "chunk_index": (index if index < 2 else 0),
                "text": (f"Test chunk {index}. The encoder contains attention layers."),
                "embedding": embedding.tolist(),
            }
        )

    return chunks


def expect_value_error(operation, test_name):

    try:
        operation()

    except ValueError as error:
        print(f"{test_name}: PASSED")

        print("Rejected:", error)

    else:
        raise AssertionError(f"{test_name} should have failed")


def test_repository():

    temporary_document_id = None

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        try:
            print("\n1. Existing chunk retrieval")

            original = documents.list_documents()[0]

            assert original.filename == "sample.pdf"

            original_count = chunks.count_by_document(original.id)

            assert original_count == 86

            assert chunks.count_chunks() == 86

            existing = chunks.list_by_document(original.id, limit=5)

            assert len(existing) == 5

            assert existing[0].page_number == 1

            assert existing[0].chunk_index == 0

            print("Original chunks:", original_count)

            print("Retrieved chunks:", len(existing))

            print("Existing retrieval: PASSED")

            print("\n2. Retrieve chunk by ID")

            first_chunk = chunks.get_by_id(existing[0].id)

            assert first_chunk is not None

            assert first_chunk.id == existing[0].id

            assert chunks.get_by_id(-1) is None

            print("Chunk ID:", first_chunk.id)

            print("Get by ID: PASSED")

            print("\n3. Bulk chunk insertion")

            test_document = create_test_document(documents)

            temporary_document_id = test_document.id

            test_chunks = create_test_chunks()

            inserted_count = chunks.bulk_create(test_document.id, test_chunks)

            assert inserted_count == 3

            assert chunks.count_by_document(test_document.id) == 3

            assert chunks.count_chunks() == 89

            print("Inserted chunks:", inserted_count)

            print("Temporary total chunks:", chunks.count_chunks())

            print("Bulk insertion: PASSED")

            print("\n4. Stored embedding and FTS verification")

            stored_chunks = chunks.list_by_document(test_document.id)

            for stored, expected in zip(stored_chunks, test_chunks):
                embedding = np.asarray(stored.embedding, dtype=np.float32)

                assert embedding.shape == (settings.embedding_dimensions,)

                assert np.allclose(embedding, expected["embedding"])

                assert stored.content == expected["text"]

                assert stored.search_vector

                assert "attent" in str(stored.search_vector)

            print("Verified embeddings:", len(stored_chunks))

            print("Generated search vector:", stored_chunks[0].search_vector)

            print("Embedding and FTS: PASSED")

            print("\n5. Invalid embedding validation")

            expect_value_error(
                lambda: chunks.validate_embedding([1.0, 2.0, 3.0]), "Invalid dimensions"
            )

            expect_value_error(
                lambda: chunks.validate_embedding(
                    np.zeros(settings.embedding_dimensions)
                ),
                "Zero embedding",
            )

            expect_value_error(
                lambda: chunks.validate_embedding(
                    np.full(settings.embedding_dimensions, np.nan)
                ),
                "NaN embedding",
            )

            expect_value_error(
                lambda: chunks.validate_embedding(
                    np.full(settings.embedding_dimensions, np.inf)
                ),
                "Infinite embedding",
            )

            print("\n6. Invalid chunk validation")

            expect_value_error(
                lambda: chunks.bulk_create(test_document.id, []), "Empty chunk list"
            )

            invalid_chunk = {**test_chunks[0], "text": "   "}

            expect_value_error(
                lambda: chunks.bulk_create(test_document.id, [invalid_chunk]),
                "Empty chunk content",
            )

            invalid_chunk = {**test_chunks[0], "page": 0}

            expect_value_error(
                lambda: chunks.bulk_create(test_document.id, [invalid_chunk]),
                "Invalid page",
            )

            invalid_chunk = {**test_chunks[0], "chunk_index": -1}

            expect_value_error(
                lambda: chunks.bulk_create(test_document.id, [invalid_chunk]),
                "Invalid chunk index",
            )

            expect_value_error(
                lambda: chunks.bulk_create(
                    test_document.id, [test_chunks[0], test_chunks[0]]
                ),
                "Duplicate chunk identity",
            )

            assert chunks.count_by_document(test_document.id) == 3

            print("\n7. Pagination")

            page = chunks.list_by_document(test_document.id, limit=2, offset=0)

            assert len(page) == 2

            page = chunks.list_by_document(test_document.id, limit=2, offset=2)

            assert len(page) == 1

            assert page[0].page_number == 2

            print("Pagination: PASSED")

            print("\n8. Database uniqueness constraint")

            try:
                with session.begin_nested():
                    chunks.bulk_create(test_document.id, [test_chunks[0]])

            except IntegrityError:
                print("Duplicate database chunk rejected")

            else:
                raise AssertionError("Expected unique constraint failure")

            assert chunks.count_by_document(test_document.id) == 3

            print("Unique constraint: PASSED")

            print("\n9. Foreign key constraint")

            try:
                with session.begin_nested():
                    chunks.bulk_create(uuid4(), [test_chunks[0]])

            except IntegrityError:
                print("Invalid parent document rejected")

            else:
                raise AssertionError("Expected foreign key failure")

            print("Foreign key constraint: PASSED")

            print("\n10. Delete chunks by document")

            delete_document = create_test_document(documents)

            chunks.bulk_create(delete_document.id, create_test_chunks())

            deleted_count = chunks.delete_by_document(delete_document.id)

            assert deleted_count == 3

            assert chunks.count_by_document(delete_document.id) == 0

            assert documents.get_by_id(delete_document.id) is not None

            print("Deleted chunks:", deleted_count)

            print("Bulk deletion: PASSED")

            print("\n11. Cascade deletion")

            cascade_document = create_test_document(documents)

            cascade_document_id = cascade_document.id

            chunks.bulk_create(cascade_document_id, create_test_chunks())

            assert chunks.count_by_document(cascade_document_id) == 3

            assert documents.delete(cascade_document_id) is True

            assert chunks.count_by_document(cascade_document_id) == 0

            print("Parent and associated chunks deleted")

            print("Cascade deletion: PASSED")

        finally:
            session.rollback()

            print("\nTest transaction rolled back")

    print("\n12. Verify rollback and data integrity")

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        assert temporary_document_id is not None

        assert documents.get_by_id(temporary_document_id) is None

        assert chunks.count_by_document(temporary_document_id) == 0

        document_count = documents.count_documents()

        chunk_count = chunks.count_chunks()

        assert document_count == 1

        assert chunk_count == 86

        print("Documents:", document_count)

        print("Chunks:", chunk_count)

        print("Data integrity: PASSED")

    assert engine.pool.checkedout() == 0

    print("\nAll connections returned to pool")

    print("\n" + "=" * 60)

    print("ALL CHUNK REPOSITORY TESTS PASSED")


if __name__ == "__main__":
    try:
        test_repository()

    finally:
        engine.dispose()
