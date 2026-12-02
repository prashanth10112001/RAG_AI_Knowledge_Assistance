import argparse
import hashlib
import sys

from pathlib import Path
from uuid import UUID, uuid4


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.repositories.user_repository import UserRepository


def generate_test_hash():

    return hashlib.sha256(uuid4().bytes).hexdigest()


def document_values(file_hash):

    return {
        "filename": "repository_test.pdf",
        "file_hash": file_hash,
        "total_pages": 1,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": settings.embedding_model,
    }


def test_repository(workspace_id: UUID):

    test_hash = generate_test_hash()

    test_id = None

    test_workspace_id = None

    test_user_id = None

    with SessionLocal() as session:
        repository = DocumentRepository(session)

        chunks = ChunkRepository(session)

        workspaces = WorkspaceRepository(session)

        users = UserRepository(session)

        try:
            print("\n1. List and count original documents")

            assert workspaces.get_by_id(workspace_id) is not None

            documents = repository.list_documents(
                workspace_id=workspace_id,
            )

            initial_count = repository.count_documents(
                workspace_id=workspace_id,
            )

            assert initial_count == 1

            assert len(documents) == 1

            original = documents[0]

            assert original.filename == "sample.pdf"

            assert (
                chunks.count_chunks(
                    workspace_id=workspace_id,
                )
                == 86
            )

            original_id = original.id

            original_hash = original.file_hash

            print("List and count: PASSED")

            print("\n2. Get document by ID")

            found = repository.get_by_id(
                original_id,
                workspace_id=workspace_id,
            )

            assert found is not None

            assert found.id == original_id

            print("Get by ID: PASSED")

            print("\n3. Get document by file hash")

            found = repository.get_by_file_hash(
                original_hash,
                workspace_id=workspace_id,
            )

            assert found is not None

            assert found.id == original_id

            print("Get by file hash: PASSED")

            print("\n4. Missing document lookup")

            assert (
                repository.get_by_id(
                    uuid4(),
                    workspace_id=workspace_id,
                )
                is None
            )

            assert (
                repository.get_by_file_hash(
                    generate_test_hash(),
                    workspace_id=workspace_id,
                )
                is None
            )

            print("Missing document lookup: PASSED")

            # Create an isolated test workspace.
            # All temporary records will be rolled back.

            test_user = users.create(
                email=f"regression-{uuid4().hex}@example.com",
                password_hash="placeholder-test-hash",
            )

            test_user_id = test_user.id

            test_workspace = workspaces.create(
                owner_id=test_user_id,
                name="Document Repository Regression",
            )

            test_workspace_id = test_workspace.id

            assert (
                repository.count_documents(
                    workspace_id=test_workspace_id,
                )
                == 0
            )

            print("\n5. Create document")

            created = repository.create(
                workspace_id=test_workspace_id,
                **document_values(test_hash),
            )

            test_id = created.id

            assert test_id is not None

            assert created.workspace_id == test_workspace_id

            assert (
                repository.count_documents(
                    workspace_id=test_workspace_id,
                )
                == 1
            )

            print("Create document: PASSED")

            print("\n6. Conflict-safe deduplication")

            duplicate_id = repository.create_if_absent(
                workspace_id=test_workspace_id,
                **document_values(test_hash),
            )

            assert duplicate_id is None

            assert (
                repository.count_documents(
                    workspace_id=test_workspace_id,
                )
                == 1
            )

            new_hash = generate_test_hash()

            new_id = repository.create_if_absent(
                workspace_id=test_workspace_id,
                **document_values(new_hash),
            )

            assert new_id is not None

            assert (
                repository.count_documents(
                    workspace_id=test_workspace_id,
                )
                == 2
            )

            print("Deduplication: PASSED")

            print("\n7. Delete temporary document")

            deleted = repository.delete(
                new_id,
                workspace_id=test_workspace_id,
            )

            assert deleted is True

            assert (
                repository.get_by_id(
                    new_id,
                    workspace_id=test_workspace_id,
                )
                is None
            )

            assert (
                repository.delete(
                    uuid4(),
                    workspace_id=test_workspace_id,
                )
                is False
            )

            assert (
                repository.count_documents(
                    workspace_id=test_workspace_id,
                )
                == 1
            )

            print("Delete document: PASSED")

            print("\n8. Pagination")

            page = repository.list_documents(
                workspace_id=test_workspace_id,
                limit=1,
                offset=0,
            )

            assert len(page) == 1

            page = repository.list_documents(
                workspace_id=test_workspace_id,
                limit=1,
                offset=100,
            )

            assert len(page) == 0

            print("Pagination: PASSED")

            print("\n9. Cross-workspace isolation")

            assert (
                repository.get_by_id(
                    original_id,
                    workspace_id=test_workspace_id,
                )
                is None
            )

            assert (
                repository.get_by_id(
                    test_id,
                    workspace_id=workspace_id,
                )
                is None
            )

            assert (
                repository.get_by_file_hash(
                    original_hash,
                    workspace_id=test_workspace_id,
                )
                is None
            )

            assert (
                repository.delete(
                    original_id,
                    workspace_id=test_workspace_id,
                )
                is False
            )

            assert (
                repository.count_documents(
                    workspace_id=workspace_id,
                )
                == initial_count
            )

            print("Workspace isolation: PASSED")

        finally:
            # Never persist temporary test records.

            session.rollback()

            print("\nTest transaction rolled back")

    print("\n10. Verify rollback and data integrity")

    with SessionLocal() as session:
        repository = DocumentRepository(session)

        chunks = ChunkRepository(session)

        workspaces = WorkspaceRepository(session)

        users = UserRepository(session)

        assert test_id is not None

        assert test_workspace_id is not None

        assert test_user_id is not None

        # Verify temporary records were rolled back.

        assert (
            repository.get_by_id(
                test_id,
                workspace_id=test_workspace_id,
            )
            is None
        )

        assert (
            repository.get_by_file_hash(
                test_hash,
                workspace_id=test_workspace_id,
            )
            is None
        )

        assert workspaces.get_by_id(test_workspace_id) is None

        assert users.get_by_id(test_user_id) is None

        # Verify original document is preserved.

        original = repository.get_by_id(
            original_id,
            workspace_id=workspace_id,
        )

        assert original is not None

        assert original.file_hash == original_hash

        document_count = repository.count_documents(
            workspace_id=workspace_id,
        )

        chunk_count = chunks.count_chunks(
            workspace_id=workspace_id,
        )

        assert document_count == 1

        assert chunk_count == 86

        print("Documents:", document_count)

        print("Chunks:", chunk_count)

        print("Rollback and data integrity: PASSED")

    assert engine.pool.checkedout() == 0

    print("\nAll connections returned to pool")

    print("\n" + "=" * 60)

    print("ALL DOCUMENT REPOSITORY TESTS PASSED")


def main():

    parser = argparse.ArgumentParser(
        description="Workspace-scoped document repository regression"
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
