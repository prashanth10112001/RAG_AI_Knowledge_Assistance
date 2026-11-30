import sys

from pathlib import Path
from uuid import uuid4


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from sqlalchemy import select, func

from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.models import Chunk

from app.repositories.document_repository import DocumentRepository


def document_values(file_hash):

    return {
        "filename": "repository_test.pdf",
        "file_hash": file_hash,
        "total_pages": 1,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": settings.embedding_model,
    }


def test_repository():

    test_hash = uuid4().hex

    test_id = None

    with SessionLocal() as session:
        repository = DocumentRepository(session)

        try:
            print("\n1. List and count documents")

            documents = repository.list_documents()

            initial_count = repository.count_documents()

            print("Documents:", initial_count)

            assert initial_count == 1

            assert len(documents) == 1

            original = documents[0]

            assert original.filename == "sample.pdf"

            print("List and count: PASSED")

            print("\n2. Get document by ID")

            found = repository.get_by_id(original.id)

            assert found is not None

            assert found.id == original.id

            print("Document ID:", found.id)

            print("Get by ID: PASSED")

            print("\n3. Get document by file hash")

            found = repository.get_by_file_hash(original.file_hash)

            assert found is not None

            assert found.id == original.id

            print("Get by file hash: PASSED")

            print("\n4. Missing document lookup")

            assert repository.get_by_id(uuid4()) is None

            assert repository.get_by_file_hash(uuid4().hex) is None

            print("Missing document lookup: PASSED")

            print("\n5. Create document")

            created = repository.create(**document_values(test_hash))

            test_id = created.id

            assert test_id is not None

            assert repository.count_documents() == (initial_count + 1)

            print("Created ID:", test_id)

            print("Temporary document count:", repository.count_documents())

            print("Create document: PASSED")

            print("\n6. Conflict-safe deduplication")

            duplicate_id = repository.create_if_absent(**document_values(test_hash))

            assert duplicate_id is None

            assert repository.count_documents() == (initial_count + 1)

            print("Duplicate insertion skipped")

            new_hash = uuid4().hex

            new_id = repository.create_if_absent(**document_values(new_hash))

            assert new_id is not None

            assert repository.count_documents() == (initial_count + 2)

            print("New document ID:", new_id)

            print("Deduplication: PASSED")

            print("\n7. Delete temporary document")

            deleted = repository.delete(new_id)

            assert deleted is True

            assert repository.get_by_id(new_id) is None

            assert repository.delete(uuid4()) is False

            assert repository.count_documents() == (initial_count + 1)

            print("Delete document: PASSED")

            print("\n8. Pagination")

            page = repository.list_documents(limit=1, offset=0)

            assert len(page) == 1

            page = repository.list_documents(limit=1, offset=100)

            assert len(page) == 0

            print("Pagination: PASSED")

        finally:
            # Never persist temporary test records.
            session.rollback()

            print("\nTest transaction rolled back")

    print("\n9. Verify rollback and data integrity")

    with SessionLocal() as session:
        repository = DocumentRepository(session)

        assert test_id is not None

        assert repository.get_by_id(test_id) is None

        assert repository.get_by_file_hash(test_hash) is None

        document_count = repository.count_documents()

        chunk_count = session.execute(
            select(func.count()).select_from(Chunk)
        ).scalar_one()

        assert document_count == 1

        assert chunk_count == 86

        print("Documents:", document_count)

        print("Chunks:", chunk_count)

        print("Rollback and data integrity: PASSED")

    assert engine.pool.checkedout() == 0

    print("\nAll connections returned to pool")

    print("\n" + "=" * 60)

    print("ALL DOCUMENT REPOSITORY TESTS PASSED")


if __name__ == "__main__":
    try:
        test_repository()

    finally:
        engine.dispose()
