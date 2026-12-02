import hashlib

from uuid import uuid4

import pytest

from sqlalchemy.exc import IntegrityError

from app.db.session import SessionLocal

from app.repositories.user_repository import UserRepository

from app.repositories.workspace_repository import WorkspaceRepository

from app.repositories.document_repository import DocumentRepository


@pytest.fixture
def session():

    with SessionLocal() as db:
        try:
            yield db
        finally:
            db.rollback()


@pytest.fixture
def workspaces(session):

    users = UserRepository(session)

    repository = WorkspaceRepository(session)

    owner_a = users.create(
        email=f"test-{uuid4().hex}@example.com", password_hash="placeholder-test-hash"
    )

    owner_b = users.create(
        email=f"test-{uuid4().hex}@example.com", password_hash="placeholder-test-hash"
    )

    workspace_a = repository.create(owner_id=owner_a.id, name="Workspace A")

    workspace_b = repository.create(owner_id=owner_b.id, name="Workspace B")

    return workspace_a, workspace_b


@pytest.fixture
def repository(session):

    return DocumentRepository(session)


@pytest.fixture
def document_data():

    return {
        "filename": "research.pdf",
        "file_hash": hashlib.sha256(uuid4().bytes).hexdigest(),
        "total_pages": 10,
        "chunk_size": 500,
        "chunk_overlap": 100,
        "embedding_model": "gemini-embedding-001",
    }


@pytest.fixture
def document(repository, workspaces, document_data):

    return repository.create(workspace_id=workspaces[0].id, **document_data)


def test_create_document(repository, workspaces, document_data):

    document = repository.create(workspace_id=workspaces[0].id, **document_data)

    assert document.id is not None

    assert document.workspace_id == workspaces[0].id

    assert document.filename == document_data["filename"]

    assert document.file_hash == document_data["file_hash"]


def test_get_document_by_id(repository, workspaces, document):

    result = repository.get_by_id(document.id, workspace_id=workspaces[0].id)

    assert result is not None

    assert result.id == document.id


def test_cross_workspace_document_lookup(repository, workspaces, document):

    result = repository.get_by_id(document.id, workspace_id=workspaces[1].id)

    assert result is None


def test_missing_document(repository, workspaces):

    assert repository.get_by_id(uuid4(), workspace_id=workspaces[0].id) is None


def test_get_by_file_hash(repository, workspaces, document):

    result = repository.get_by_file_hash(
        document.file_hash, workspace_id=workspaces[0].id
    )

    assert result is not None

    assert result.id == document.id


def test_cross_workspace_hash_lookup(repository, workspaces, document):

    result = repository.get_by_file_hash(
        document.file_hash, workspace_id=workspaces[1].id
    )

    assert result is None


def test_create_if_absent(repository, workspaces, document_data):

    document_id = repository.create_if_absent(
        workspace_id=workspaces[0].id, **document_data
    )

    assert document_id is not None

    result = repository.get_by_id(document_id, workspace_id=workspaces[0].id)

    assert result is not None


def test_duplicate_in_same_workspace(repository, workspaces, document_data):

    first = repository.create_if_absent(workspace_id=workspaces[0].id, **document_data)

    second = repository.create_if_absent(workspace_id=workspaces[0].id, **document_data)

    assert first is not None

    assert second is None

    assert repository.count_documents(workspace_id=workspaces[0].id) == 1


def test_same_hash_allowed_in_different_workspaces(
    repository, workspaces, document_data
):

    first = repository.create_if_absent(workspace_id=workspaces[0].id, **document_data)

    second = repository.create_if_absent(workspace_id=workspaces[1].id, **document_data)

    assert first is not None

    assert second is not None

    assert first != second

    for workspace, expected_id in zip(workspaces, [first, second]):
        result = repository.get_by_file_hash(
            document_data["file_hash"], workspace_id=workspace.id
        )

        assert result.id == expected_id


def test_database_rejects_duplicate_hash(
    repository, session, workspaces, document_data
):

    repository.create(workspace_id=workspaces[0].id, **document_data)

    with pytest.raises(IntegrityError):
        with session.begin_nested():
            repository.create(workspace_id=workspaces[0].id, **document_data)

    assert repository.count_documents(workspace_id=workspaces[0].id) == 1


def test_list_documents_is_workspace_scoped(repository, workspaces, document_data):

    first = repository.create(workspace_id=workspaces[0].id, **document_data)

    second = repository.create(workspace_id=workspaces[1].id, **document_data)

    documents_a = repository.list_documents(workspace_id=workspaces[0].id)

    documents_b = repository.list_documents(workspace_id=workspaces[1].id)

    assert {item.id for item in documents_a} == {first.id}

    assert {item.id for item in documents_b} == {second.id}


def test_count_documents_is_workspace_scoped(repository, workspaces, document):

    assert repository.count_documents(workspace_id=workspaces[0].id) == 1

    assert repository.count_documents(workspace_id=workspaces[1].id) == 0


def test_document_pagination(repository, workspaces, document_data):

    for _ in range(3):
        repository.create(
            workspace_id=workspaces[0].id,
            **{**document_data, "file_hash": hashlib.sha256(uuid4().bytes).hexdigest()},
        )

    first = repository.list_documents(workspace_id=workspaces[0].id, limit=2, offset=0)

    second = repository.list_documents(workspace_id=workspaces[0].id, limit=2, offset=2)

    assert len(first) == 2

    assert len(second) == 1

    assert not ({item.id for item in first} & {item.id for item in second})


@pytest.mark.parametrize("limit, offset", [(0, 0), (101, 0), (20, -1)])
def test_invalid_document_pagination(repository, workspaces, limit, offset):

    with pytest.raises(ValueError):
        repository.list_documents(
            workspace_id=workspaces[0].id, limit=limit, offset=offset
        )


def test_delete_document(repository, workspaces, document):

    document_id = document.id

    assert repository.delete(document_id, workspace_id=workspaces[0].id)

    assert repository.get_by_id(document_id, workspace_id=workspaces[0].id) is None


def test_cross_workspace_delete_rejected(repository, workspaces, document):

    assert not repository.delete(document.id, workspace_id=workspaces[1].id)

    assert repository.get_by_id(document.id, workspace_id=workspaces[0].id) is not None


def test_delete_missing_document(repository, workspaces):

    assert not repository.delete(uuid4(), workspace_id=workspaces[0].id)


def test_delete_does_not_affect_other_workspace(repository, workspaces, document_data):

    first = repository.create(workspace_id=workspaces[0].id, **document_data)

    second = repository.create(workspace_id=workspaces[1].id, **document_data)

    assert repository.delete(first.id, workspace_id=workspaces[0].id)

    assert repository.get_by_id(second.id, workspace_id=workspaces[1].id) is not None


def test_invalid_workspace_foreign_key(repository, session, document_data):

    with pytest.raises(IntegrityError):
        with session.begin_nested():
            repository.create(workspace_id=uuid4(), **document_data)


def test_workspace_id_is_mandatory(repository, document):

    with pytest.raises(TypeError):
        repository.get_by_id(document.id)
