import argparse
import hashlib
import sys

from pathlib import Path
from uuid import UUID, uuid4

import numpy as np

from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.models import Chunk

from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.repositories.user_repository import UserRepository


def create_test_document(repository, *, workspace_id: UUID):

    return repository.create(
        workspace_id=workspace_id,
        filename="chunk_repository_test.pdf",
        file_hash=hashlib.sha256(uuid4().bytes).hexdigest(),
        total_pages=2,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        embedding_model=settings.embedding_model,
    )


def create_test_chunks():

    chunks = []

    for index in range(3):
        embedding = np.zeros(
            settings.embedding_dimensions,
            dtype=np.float32,
        )

        embedding[index] = 1.0

        chunks.append(
            {
                "page": 1 if index < 2 else 2,
                "chunk_index": index if index < 2 else 0,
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


def test_repository(workspace_id: UUID):

    temporary_document_id = None

    test_workspace_id = None

    test_user_id = None

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        workspaces = WorkspaceRepository(session)

        users = UserRepository(session)

        try:
            print("\n1. Existing chunk retrieval")

            assert workspaces.get_by_id(workspace_id) is not None

            records = documents.list_documents(
                workspace_id=workspace_id,
            )

            assert len(records) == 1

            original = records[0]

            assert original.filename == "sample.pdf"

            original_id = original.id

            original_count = chunks.count_by_document(
                original_id,
                workspace_id=workspace_id,
            )

            assert original_count == 86

            assert (
                chunks.count_chunks(
                    workspace_id=workspace_id,
                )
                == 86
            )

            existing = chunks.list_by_document(
                original_id,
                workspace_id=workspace_id,
                limit=5,
            )

            assert len(existing) == 5

            assert existing[0].page_number == 1

            assert existing[0].chunk_index == 0

            print("Original chunks:", original_count)

            print("Retrieved chunks:", len(existing))

            print("Existing retrieval: PASSED")

            print("\n2. Retrieve chunk by ID")

            first_chunk = chunks.get_by_id(
                existing[0].id,
                workspace_id=workspace_id,
            )

            assert first_chunk is not None

            assert first_chunk.id == existing[0].id

            assert (
                chunks.get_by_id(
                    -1,
                    workspace_id=workspace_id,
                )
                is None
            )

            original_chunk_id = first_chunk.id

            print("Chunk ID:", first_chunk.id)

            print("Get by ID: PASSED")

            # Create isolated test ownership.

            test_user = users.create(
                email=f"regression-{uuid4().hex}@example.com",
                password_hash="placeholder-test-hash",
            )

            test_user_id = test_user.id

            test_workspace = workspaces.create(
                owner_id=test_user_id,
                name="Chunk Repository Regression",
            )

            test_workspace_id = test_workspace.id

            assert (
                chunks.count_chunks(
                    workspace_id=test_workspace_id,
                )
                == 0
            )

            print("\n3. Bulk chunk insertion")

            test_document = create_test_document(
                documents,
                workspace_id=test_workspace_id,
            )

            temporary_document_id = test_document.id

            test_chunks = create_test_chunks()

            inserted_count = chunks.bulk_create(
                test_document.id,
                test_chunks,
                workspace_id=test_workspace_id,
            )

            assert inserted_count == 3

            assert (
                chunks.count_by_document(
                    test_document.id,
                    workspace_id=test_workspace_id,
                )
                == 3
            )

            assert (
                chunks.count_chunks(
                    workspace_id=test_workspace_id,
                )
                == 3
            )

            assert (
                chunks.count_chunks(
                    workspace_id=workspace_id,
                )
                == 86
            )

            print("Inserted chunks:", inserted_count)

            print("Bulk insertion: PASSED")

            print("\n4. Stored embedding and FTS verification")

            stored_chunks = chunks.list_by_document(
                test_document.id,
                workspace_id=test_workspace_id,
            )

            assert len(stored_chunks) == len(test_chunks)

            for stored, expected in zip(
                stored_chunks,
                test_chunks,
            ):
                embedding = np.asarray(
                    stored.embedding,
                    dtype=np.float32,
                )

                assert embedding.shape == (settings.embedding_dimensions,)

                assert np.allclose(
                    embedding,
                    expected["embedding"],
                )

                assert stored.content == expected["text"]

                assert stored.page_number == expected["page"]

                assert stored.chunk_index == expected["chunk_index"]

                assert stored.search_vector

                assert "attent" in str(stored.search_vector)

            print("Verified embeddings:", len(stored_chunks))

            print(
                "Generated search vector:",
                stored_chunks[0].search_vector,
            )

            print("Embedding and FTS: PASSED")

            print("\n5. Invalid embedding validation")

            expect_value_error(
                lambda: chunks.validate_embedding([1.0, 2.0, 3.0]),
                "Invalid dimensions",
            )

            expect_value_error(
                lambda: chunks.validate_embedding(
                    np.zeros(settings.embedding_dimensions)
                ),
                "Zero embedding",
            )

            expect_value_error(
                lambda: chunks.validate_embedding(
                    np.full(
                        settings.embedding_dimensions,
                        np.nan,
                    )
                ),
                "NaN embedding",
            )

            expect_value_error(
                lambda: chunks.validate_embedding(
                    np.full(
                        settings.embedding_dimensions,
                        np.inf,
                    )
                ),
                "Infinite embedding",
            )

            print("\n6. Invalid chunk validation")

            expect_value_error(
                lambda: chunks.bulk_create(
                    test_document.id,
                    [],
                    workspace_id=test_workspace_id,
                ),
                "Empty chunk list",
            )

            invalid_chunk = {
                **test_chunks[0],
                "text": "   ",
            }

            expect_value_error(
                lambda: chunks.bulk_create(
                    test_document.id,
                    [invalid_chunk],
                    workspace_id=test_workspace_id,
                ),
                "Empty chunk content",
            )

            invalid_chunk = {
                **test_chunks[0],
                "page": 0,
            }

            expect_value_error(
                lambda: chunks.bulk_create(
                    test_document.id,
                    [invalid_chunk],
                    workspace_id=test_workspace_id,
                ),
                "Invalid page",
            )

            invalid_chunk = {
                **test_chunks[0],
                "chunk_index": -1,
            }

            expect_value_error(
                lambda: chunks.bulk_create(
                    test_document.id,
                    [invalid_chunk],
                    workspace_id=test_workspace_id,
                ),
                "Invalid chunk index",
            )

            expect_value_error(
                lambda: chunks.bulk_create(
                    test_document.id,
                    [test_chunks[0], test_chunks[0]],
                    workspace_id=test_workspace_id,
                ),
                "Duplicate chunk identity",
            )

            assert (
                chunks.count_by_document(
                    test_document.id,
                    workspace_id=test_workspace_id,
                )
                == 3
            )

            print("\n7. Pagination")

            page = chunks.list_by_document(
                test_document.id,
                workspace_id=test_workspace_id,
                limit=2,
                offset=0,
            )

            assert len(page) == 2

            page = chunks.list_by_document(
                test_document.id,
                workspace_id=test_workspace_id,
                limit=2,
                offset=2,
            )

            assert len(page) == 1

            assert page[0].page_number == 2

            print("Pagination: PASSED")

            print("\n8. Database uniqueness constraint")

            try:
                with session.begin_nested():
                    chunks.bulk_create(
                        test_document.id,
                        [test_chunks[0]],
                        workspace_id=test_workspace_id,
                    )

            except IntegrityError:
                print("Duplicate database chunk rejected")

            else:
                raise AssertionError("Expected unique constraint failure")

            assert (
                chunks.count_by_document(
                    test_document.id,
                    workspace_id=test_workspace_id,
                )
                == 3
            )

            print("Unique constraint: PASSED")

            print("\n9. Parent document validation")

            expect_value_error(
                lambda: chunks.bulk_create(
                    uuid4(),
                    [test_chunks[0]],
                    workspace_id=test_workspace_id,
                ),
                "Invalid parent document",
            )

            print("\n10. Database foreign key constraint")

            # Bypass repository validation intentionally
            # to verify the actual database constraint.

            try:
                with session.begin_nested():
                    invalid_parent_chunk = Chunk(
                        document_id=uuid4(),
                        page_number=1,
                        chunk_index=0,
                        content=test_chunks[0]["text"],
                        embedding=test_chunks[0]["embedding"],
                    )

                    session.add(invalid_parent_chunk)

                    session.flush()

            except IntegrityError as error:
                assert error.orig.sqlstate == "23503"

                print("Invalid parent document rejected by PostgreSQL")

            else:
                raise AssertionError("Expected foreign key failure")

            print("Foreign key constraint: PASSED")

            print("\n11. Delete chunks by document")

            delete_document = create_test_document(
                documents,
                workspace_id=test_workspace_id,
            )

            chunks.bulk_create(
                delete_document.id,
                create_test_chunks(),
                workspace_id=test_workspace_id,
            )

            deleted_count = chunks.delete_by_document(
                delete_document.id,
                workspace_id=test_workspace_id,
            )

            assert deleted_count == 3

            assert (
                chunks.count_by_document(
                    delete_document.id,
                    workspace_id=test_workspace_id,
                )
                == 0
            )

            assert (
                documents.get_by_id(
                    delete_document.id,
                    workspace_id=test_workspace_id,
                )
                is not None
            )

            print("Deleted chunks:", deleted_count)

            print("Bulk deletion: PASSED")

            print("\n12. Cascade deletion")

            cascade_document = create_test_document(
                documents,
                workspace_id=test_workspace_id,
            )

            cascade_document_id = cascade_document.id

            chunks.bulk_create(
                cascade_document_id,
                create_test_chunks(),
                workspace_id=test_workspace_id,
            )

            assert (
                chunks.count_by_document(
                    cascade_document_id,
                    workspace_id=test_workspace_id,
                )
                == 3
            )

            assert (
                documents.delete(
                    cascade_document_id,
                    workspace_id=test_workspace_id,
                )
                is True
            )

            assert (
                documents.get_by_id(
                    cascade_document_id,
                    workspace_id=test_workspace_id,
                )
                is None
            )

            # Verify actual chunk deletion, not just
            # invisibility through a workspace join.

            remaining_chunks = session.scalar(
                select(func.count(Chunk.id)).where(
                    Chunk.document_id == cascade_document_id
                )
            )

            assert remaining_chunks == 0

            print("Parent and associated chunks deleted")

            print("Cascade deletion: PASSED")

            print("\n13. Cross-workspace isolation")

            assert (
                chunks.get_by_id(
                    original_chunk_id,
                    workspace_id=test_workspace_id,
                )
                is None
            )

            assert (
                chunks.get_by_id(
                    stored_chunks[0].id,
                    workspace_id=workspace_id,
                )
                is None
            )

            assert (
                chunks.list_by_document(
                    original_id,
                    workspace_id=test_workspace_id,
                )
                == []
            )

            assert (
                chunks.count_by_document(
                    original_id,
                    workspace_id=test_workspace_id,
                )
                == 0
            )

            assert (
                chunks.delete_by_document(
                    original_id,
                    workspace_id=test_workspace_id,
                )
                == 0
            )

            expect_value_error(
                lambda: chunks.bulk_create(
                    original_id,
                    test_chunks,
                    workspace_id=test_workspace_id,
                ),
                "Cross-workspace chunk insertion",
            )

            assert (
                chunks.count_by_document(
                    original_id,
                    workspace_id=workspace_id,
                )
                == 86
            )

            assert (
                chunks.count_chunks(
                    workspace_id=test_workspace_id,
                )
                == 3
            )

            print("Workspace isolation: PASSED")

        finally:
            session.rollback()

            print("\nTest transaction rolled back")

    print("\n14. Verify rollback and data integrity")

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        workspaces = WorkspaceRepository(session)

        users = UserRepository(session)

        assert temporary_document_id is not None

        assert test_workspace_id is not None

        assert test_user_id is not None

        assert (
            documents.get_by_id(
                temporary_document_id,
                workspace_id=test_workspace_id,
            )
            is None
        )

        remaining_chunks = session.scalar(
            select(func.count(Chunk.id)).where(
                Chunk.document_id == temporary_document_id
            )
        )

        assert remaining_chunks == 0

        assert workspaces.get_by_id(test_workspace_id) is None

        assert users.get_by_id(test_user_id) is None

        document_count = documents.count_documents(
            workspace_id=workspace_id,
        )

        chunk_count = chunks.count_chunks(
            workspace_id=workspace_id,
        )

        assert document_count == 1

        assert chunk_count == 86

        assert (
            chunks.count_by_document(
                original_id,
                workspace_id=workspace_id,
            )
            == 86
        )

        print("Documents:", document_count)

        print("Chunks:", chunk_count)

        print("Data integrity: PASSED")

    assert engine.pool.checkedout() == 0

    print("\nAll connections returned to pool")

    print("\n" + "=" * 60)

    print("ALL CHUNK REPOSITORY TESTS PASSED")


def main():

    parser = argparse.ArgumentParser(
        description="Workspace-scoped chunk repository regression"
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the original research workspace",
    )

    args = parser.parse_args()

    test_repository(
        workspace_id=args.workspace_id,
    )


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
