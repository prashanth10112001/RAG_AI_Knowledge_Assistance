from uuid import uuid4
from unittest.mock import Mock, patch

import pymupdf
import pytest

from sqlalchemy import delete, select, func

from app.core.config import settings
from app.core.exceptions import NotFoundError

from app.db.session import SessionLocal

from app.models.user import User
from app.models.workspace import Workspace
from app.models.document import Document
from app.models.chunk import Chunk

from app.repositories.user_repository import UserRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository

from app.services.ingestion_service import IngestionService


@pytest.fixture
def workspaces():

    user_ids = []
    workspace_ids = []

    try:
        with SessionLocal.begin() as session:
            users = UserRepository(session)

            repository = WorkspaceRepository(session)

            for index in range(2):
                user = users.create(
                    email=f"ingestion-test-{uuid4().hex}@example.com",
                    password_hash="placeholder-test-hash",
                )

                user_ids.append(user.id)

                workspace = repository.create(
                    owner_id=user.id, name=f"Ingestion Test Workspace {index}"
                )

                workspace_ids.append(workspace.id)

        yield workspace_ids

    finally:
        with SessionLocal.begin() as session:
            if workspace_ids:
                session.execute(
                    delete(Workspace).where(Workspace.id.in_(workspace_ids))
                )

            if user_ids:
                session.execute(delete(User).where(User.id.in_(user_ids)))


@pytest.fixture
def pdf_file(tmp_path):

    file_path = tmp_path / "research.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Retrieval Augmented Generation combines "
            "document retrieval with language models. "
            "Retrieved documents provide supporting "
            "context for generating grounded answers.",
        )

        document.save(file_path)

    return file_path


def fake_embedding_generator(chunks):

    embedding = [1.0] + [0.0] * (settings.embedding_dimensions - 1)

    return [{**chunk, "embedding": embedding.copy()} for chunk in chunks]


@pytest.fixture
def embedding_generator():

    return Mock(side_effect=fake_embedding_generator)


@pytest.fixture
def service(embedding_generator):

    return IngestionService(embedding_generator=embedding_generator)


def count_workspace_records(workspace_id):

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        return (
            documents.count_documents(workspace_id=workspace_id),
            chunks.count_chunks(workspace_id=workspace_id),
        )


def test_first_ingestion(service, pdf_file, workspaces, embedding_generator):

    result = service.ingest_document(pdf_file, workspace_id=workspaces[0])

    assert result.workspace_id == workspaces[0]
    assert result.document_id is not None
    assert result.filename == pdf_file.name
    assert result.total_pages == 1
    assert result.total_chunks > 0
    assert result.already_exists is False

    embedding_generator.assert_called_once()

    document_count, chunk_count = count_workspace_records(workspaces[0])

    assert document_count == 1
    assert chunk_count == result.total_chunks


def test_duplicate_in_same_workspace(
    service, pdf_file, workspaces, embedding_generator
):

    first = service.ingest_document(pdf_file, workspace_id=workspaces[0])

    second = service.ingest_document(pdf_file, workspace_id=workspaces[0])

    assert first.already_exists is False
    assert second.already_exists is True

    assert first.document_id == second.document_id
    assert first.workspace_id == second.workspace_id
    assert first.total_chunks == second.total_chunks

    embedding_generator.assert_called_once()

    assert count_workspace_records(workspaces[0]) == (1, first.total_chunks)


def test_same_file_in_different_workspaces(
    service, pdf_file, workspaces, embedding_generator
):

    first = service.ingest_document(pdf_file, workspace_id=workspaces[0])

    second = service.ingest_document(pdf_file, workspace_id=workspaces[1])

    assert first.already_exists is False
    assert second.already_exists is False

    assert first.document_id != second.document_id
    assert first.workspace_id != second.workspace_id

    assert embedding_generator.call_count == 2

    assert count_workspace_records(workspaces[0]) == (1, first.total_chunks)

    assert count_workspace_records(workspaces[1]) == (1, second.total_chunks)


def test_duplicate_lookup_is_workspace_scoped(service, pdf_file, workspaces):

    first = service.ingest_document(pdf_file, workspace_id=workspaces[0])

    file_hash = service.calculate_file_hash(pdf_file)

    existing = service.find_existing_document(file_hash, workspace_id=workspaces[0])

    unrelated = service.find_existing_document(file_hash, workspace_id=workspaces[1])

    assert existing is not None
    assert existing.document_id == first.document_id
    assert existing.already_exists is True

    assert unrelated is None


def test_duplicate_skips_parsing_and_chunking(
    service, pdf_file, workspaces, embedding_generator
):

    first = service.ingest_document(pdf_file, workspace_id=workspaces[0])

    with (
        patch.object(service.parser, "parse") as parser,
        patch.object(service.chunking_service, "chunk_documents") as chunker,
    ):
        second = service.ingest_document(pdf_file, workspace_id=workspaces[0])

        parser.assert_not_called()
        chunker.assert_not_called()

    assert second.document_id == first.document_id
    assert second.already_exists is True

    embedding_generator.assert_called_once()


def test_nonexistent_workspace(service, pdf_file, embedding_generator):

    with pytest.raises(NotFoundError, match="Workspace not found"):
        service.ingest_document(pdf_file, workspace_id=uuid4())

    embedding_generator.assert_not_called()


def test_workspace_id_is_required(service, pdf_file, embedding_generator):

    with pytest.raises(TypeError):
        service.ingest_document(pdf_file)

    embedding_generator.assert_not_called()


def test_embedding_failure_does_not_persist_document(
    service, pdf_file, workspaces, embedding_generator
):

    embedding_generator.side_effect = RuntimeError("Simulated embedding failure")

    with pytest.raises(RuntimeError, match="Simulated embedding failure"):
        service.ingest_document(pdf_file, workspace_id=workspaces[0])

    assert count_workspace_records(workspaces[0]) == (0, 0)


def test_empty_embeddings_rejected(service, pdf_file, workspaces, embedding_generator):

    embedding_generator.side_effect = None
    embedding_generator.return_value = []

    with pytest.raises(ValueError, match="No embedded chunks generated"):
        service.ingest_document(pdf_file, workspace_id=workspaces[0])

    assert count_workspace_records(workspaces[0]) == (0, 0)


def test_chunk_insertion_failure_rolls_back(service, pdf_file, workspaces):

    original_bulk_create = ChunkRepository.bulk_create

    def failing_bulk_create(
        repository,
        document_id,
        chunks,
        *,
        workspace_id,
    ):

        original_bulk_create(
            repository,
            document_id,
            chunks,
            workspace_id=workspace_id,
        )

        raise RuntimeError("Simulated chunk insertion failure")

    with patch.object(ChunkRepository, "bulk_create", new=failing_bulk_create):
        with pytest.raises(RuntimeError, match="Simulated chunk insertion failure"):
            service.ingest_document(pdf_file, workspace_id=workspaces[0])

    assert count_workspace_records(workspaces[0]) == (0, 0)


def test_workspace_deleted_during_embedding(
    service, pdf_file, workspaces, embedding_generator
):

    workspace_id = workspaces[0]

    def delete_workspace_during_embedding(chunks):

        with SessionLocal.begin() as session:
            repository = WorkspaceRepository(session)

            repository.delete(workspace_id)

        return fake_embedding_generator(chunks)

    embedding_generator.side_effect = delete_workspace_during_embedding

    with pytest.raises(NotFoundError, match="Workspace not found"):
        service.ingest_document(pdf_file, workspace_id=workspace_id)

    embedding_generator.assert_called_once()

    assert count_workspace_records(workspace_id) == (0, 0)


def test_workspace_deletion_cascades_documents_and_chunks(
    service, pdf_file, workspaces
):

    first = service.ingest_document(pdf_file, workspace_id=workspaces[0])

    second = service.ingest_document(pdf_file, workspace_id=workspaces[1])

    with SessionLocal.begin() as session:
        repository = WorkspaceRepository(session)

        assert repository.delete(workspaces[0])

    with SessionLocal() as session:
        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        assert (
            documents.get_by_id(first.document_id, workspace_id=workspaces[0]) is None
        )

        assert (
            chunks.count_by_document(
                first.document_id,
                workspace_id=workspaces[0],
            )
            == 0
        )

        assert (
            documents.get_by_id(second.document_id, workspace_id=workspaces[1])
            is not None
        )

        assert (
            chunks.count_by_document(
                second.document_id,
                workspace_id=workspaces[1],
            )
            == second.total_chunks
        )


def test_chunk_read_isolation(
    service,
    pdf_file,
    workspaces,
):

    result = service.ingest_document(
        pdf_file,
        workspace_id=workspaces[0],
    )

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        chunks = repository.list_by_document(
            result.document_id,
            workspace_id=workspaces[0],
        )

        assert len(chunks) > 0

        chunk_id = chunks[0].id

        assert (
            repository.get_by_id(
                chunk_id,
                workspace_id=workspaces[0],
            )
            is not None
        )

        assert (
            repository.get_by_id(
                chunk_id,
                workspace_id=workspaces[1],
            )
            is None
        )

        assert (
            repository.list_by_document(
                result.document_id,
                workspace_id=workspaces[1],
            )
            == []
        )

        assert (
            repository.count_by_document(
                result.document_id,
                workspace_id=workspaces[1],
            )
            == 0
        )


def test_cross_workspace_chunk_deletion(
    service,
    pdf_file,
    workspaces,
):

    result = service.ingest_document(
        pdf_file,
        workspace_id=workspaces[0],
    )

    with SessionLocal.begin() as session:
        repository = ChunkRepository(session)

        deleted = repository.delete_by_document(
            result.document_id,
            workspace_id=workspaces[1],
        )

        assert deleted == 0

        assert (
            repository.count_by_document(
                result.document_id,
                workspace_id=workspaces[0],
            )
            == result.total_chunks
        )


def test_cross_workspace_chunk_insertion(
    service,
    pdf_file,
    workspaces,
):

    result = service.ingest_document(
        pdf_file,
        workspace_id=workspaces[0],
    )

    parsed = service.parser.parse(pdf_file)

    chunks = service.chunking_service.chunk_documents(parsed.pages)

    embedded_chunks = fake_embedding_generator(chunks)

    with SessionLocal.begin() as session:
        repository = ChunkRepository(session)

        with pytest.raises(
            ValueError,
            match="Document not found in workspace",
        ):
            repository.bulk_create(
                result.document_id,
                embedded_chunks,
                workspace_id=workspaces[1],
            )

        assert (
            repository.count_by_document(
                result.document_id,
                workspace_id=workspaces[0],
            )
            == result.total_chunks
        )
