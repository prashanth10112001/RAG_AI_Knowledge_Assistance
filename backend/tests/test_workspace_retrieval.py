import math

from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest

from sqlalchemy import select

from app.core.config import settings

from app.db.session import SessionLocal, engine

from app.models import User, Workspace, Document, Chunk

from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.repositories.retrieval_repository import RetrievalRepository

from unittest.mock import Mock, patch

from app.services.embedding_service import EmbeddingService
from app.services.query_rewriting_service import QueryRewritingService
from app.services.retrieval_service import RetrievalService


from app.core.constants import REFUSAL_MESSAGE

from app.integrations.gemini import GeminiClient

from app.services.rag_service import RAGService

from app import cli


@dataclass(frozen=True)
class WorkspaceRetrievalData:
    owner_a_id: UUID
    owner_b_id: UUID

    workspace_a_id: UUID
    workspace_b_id: UUID

    document_a_id: UUID
    document_b_id: UUID

    chunk_a1_id: int
    chunk_a2_id: int

    chunk_b1_id: int
    chunk_b2_id: int

    query_vector: tuple[float, ...]


def create_unit_vector(similarity: float) -> list[float]:

    if not -1.0 <= similarity <= 1.0:
        raise ValueError("Similarity must be between -1 and 1")

    if settings.embedding_dimensions < 2:
        raise ValueError("At least two embedding dimensions are required")

    vector = [0.0] * settings.embedding_dimensions

    vector[0] = similarity

    vector[1] = math.sqrt(max(0.0, 1.0 - similarity**2))

    return vector


@pytest.fixture
def workspace_data():

    unique_suffix = uuid4().hex

    owner_ids = []

    workspace_ids = []

    try:
        # Commit the fixtures because retrieval services
        # open their own independent database sessions.

        with SessionLocal.begin() as session:
            owner_a = User(
                email=f"retrieval-a-{unique_suffix}@example.com",
                password_hash="test-only-password-hash",
                is_active=True,
            )

            owner_b = User(
                email=f"retrieval-b-{unique_suffix}@example.com",
                password_hash="test-only-password-hash",
                is_active=True,
            )

            session.add_all([owner_a, owner_b])

            session.flush()

            owner_ids.extend(
                [
                    owner_a.id,
                    owner_b.id,
                ]
            )

            workspaces = WorkspaceRepository(session)

            workspace_a = workspaces.create(
                owner_id=owner_a.id,
                name=f"Retrieval Test A {unique_suffix}",
            )

            workspace_b = workspaces.create(
                owner_id=owner_b.id,
                name=f"Retrieval Test B {unique_suffix}",
            )

            workspace_ids.extend(
                [
                    workspace_a.id,
                    workspace_b.id,
                ]
            )

            documents = DocumentRepository(session)

            # Identical hashes are intentionally permitted
            # across different workspaces.

            shared_hash = uuid4().hex + uuid4().hex

            document_a = documents.create(
                workspace_id=workspace_a.id,
                filename="workspace_a.pdf",
                file_hash=shared_hash,
                total_pages=1,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                embedding_model=settings.embedding_model,
            )

            document_b = documents.create(
                workspace_id=workspace_b.id,
                filename="workspace_b.pdf",
                file_hash=shared_hash,
                total_pages=1,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                embedding_model=settings.embedding_model,
            )

            chunks = ChunkRepository(session)

            chunks.bulk_create(
                document_a.id,
                [
                    {
                        "page": 1,
                        "chunk_index": 0,
                        "text": (
                            "Project Atlas retrieval security. "
                            "The workspace alpha authorization "
                            "code is ALPHA-731."
                        ),
                        "embedding": create_unit_vector(0.80),
                    },
                    {
                        "page": 1,
                        "chunk_index": 1,
                        "text": (
                            "Project Atlas database transactions. "
                            "Workspace alpha stores public "
                            "engineering documentation."
                        ),
                        "embedding": create_unit_vector(0.60),
                    },
                ],
                workspace_id=workspace_a.id,
            )

            chunks.bulk_create(
                document_b.id,
                [
                    {
                        "page": 1,
                        "chunk_index": 0,
                        "text": (
                            "Project Atlas retrieval security. "
                            "The workspace beta authorization "
                            "code is BETA-942."
                        ),
                        "embedding": create_unit_vector(1.00),
                    },
                    {
                        "page": 1,
                        "chunk_index": 1,
                        "text": (
                            "Project Atlas database transactions. "
                            "Workspace beta stores confidential "
                            "engineering documentation."
                        ),
                        "embedding": create_unit_vector(0.90),
                    },
                ],
                workspace_id=workspace_b.id,
            )

            chunks_a = chunks.list_by_document(
                document_a.id,
                workspace_id=workspace_a.id,
            )

            chunks_b = chunks.list_by_document(
                document_b.id,
                workspace_id=workspace_b.id,
            )

            assert len(chunks_a) == 2

            assert len(chunks_b) == 2

            data = WorkspaceRetrievalData(
                owner_a_id=owner_a.id,
                owner_b_id=owner_b.id,
                workspace_a_id=workspace_a.id,
                workspace_b_id=workspace_b.id,
                document_a_id=document_a.id,
                document_b_id=document_b.id,
                chunk_a1_id=chunks_a[0].id,
                chunk_a2_id=chunks_a[1].id,
                chunk_b1_id=chunks_b[0].id,
                chunk_b2_id=chunks_b[1].id,
                query_vector=tuple(create_unit_vector(1.0)),
            )

        assert engine.pool.checkedout() == 0

        yield data

    finally:
        # Remove only records created by this fixture.
        # Workspace deletion cascades to documents and chunks.

        with SessionLocal.begin() as session:
            for workspace_id in workspace_ids:
                workspace = session.get(
                    Workspace,
                    workspace_id,
                )

                if workspace is not None:
                    session.delete(workspace)

            # Flush workspace deletions before deleting
            # users because workspace ownership uses RESTRICT.

            session.flush()

            for owner_id in owner_ids:
                owner = session.get(
                    User,
                    owner_id,
                )

                if owner is not None:
                    session.delete(owner)

        assert engine.pool.checkedout() == 0


def test_fixture_integrity(workspace_data):

    data = workspace_data

    assert data.owner_a_id != data.owner_b_id

    assert data.workspace_a_id != data.workspace_b_id

    assert data.document_a_id != data.document_b_id

    assert (
        len(
            {
                data.chunk_a1_id,
                data.chunk_a2_id,
                data.chunk_b1_id,
                data.chunk_b2_id,
            }
        )
        == 4
    )

    with SessionLocal() as session:
        workspace_a = session.get(
            Workspace,
            data.workspace_a_id,
        )

        workspace_b = session.get(
            Workspace,
            data.workspace_b_id,
        )

        assert workspace_a.owner_id == data.owner_a_id

        assert workspace_b.owner_id == data.owner_b_id

        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        assert (
            documents.count_documents(
                workspace_id=data.workspace_a_id,
            )
            == 1
        )

        assert (
            documents.count_documents(
                workspace_id=data.workspace_b_id,
            )
            == 1
        )

        assert (
            chunks.count_chunks(
                workspace_id=data.workspace_a_id,
            )
            == 2
        )

        assert (
            chunks.count_chunks(
                workspace_id=data.workspace_b_id,
            )
            == 2
        )

        document_a = documents.get_by_id(
            data.document_a_id,
            workspace_id=data.workspace_a_id,
        )

        document_b = documents.get_by_id(
            data.document_b_id,
            workspace_id=data.workspace_b_id,
        )

        assert document_a is not None

        assert document_b is not None

        assert document_a.file_hash == document_b.file_hash

        # Independently verify stored cosine similarities.

        distance = Chunk.embedding.cosine_distance(list(data.query_vector))

        statement = select(
            Chunk.id,
            (1 - distance).label("score"),
        ).where(
            Chunk.id.in_(
                [
                    data.chunk_a1_id,
                    data.chunk_a2_id,
                    data.chunk_b1_id,
                    data.chunk_b2_id,
                ]
            )
        )

        scores = {row.id: float(row.score) for row in session.execute(statement)}

        assert len(scores) == 4

        assert scores[data.chunk_a1_id] == pytest.approx(0.80, abs=1e-6)

        assert scores[data.chunk_a2_id] == pytest.approx(0.60, abs=1e-6)

        assert scores[data.chunk_b1_id] == pytest.approx(1.00, abs=1e-6)

        assert scores[data.chunk_b2_id] == pytest.approx(0.90, abs=1e-6)

    assert engine.pool.checkedout() == 0


def test_vector_search_workspace_a(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results = repository.vector_search(
            list(data.query_vector),
            top_k=10,
            workspace_id=data.workspace_a_id,
        )

        assert len(results) == 2

        assert [result["chunk_id"] for result in results] == [
            data.chunk_a1_id,
            data.chunk_a2_id,
        ]

        assert all(result["document_id"] == data.document_a_id for result in results)

        assert all(result["filename"] == "workspace_a.pdf" for result in results)

        assert results[0]["score"] == pytest.approx(
            0.80,
            abs=1e-6,
        )

        assert results[1]["score"] == pytest.approx(
            0.60,
            abs=1e-6,
        )

        assert "ALPHA-731" in results[0]["text"]

        assert all("BETA-942" not in result["text"] for result in results)


def test_vector_search_workspace_b(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results = repository.vector_search(
            list(data.query_vector),
            top_k=10,
            workspace_id=data.workspace_b_id,
        )

        assert len(results) == 2

        assert [result["chunk_id"] for result in results] == [
            data.chunk_b1_id,
            data.chunk_b2_id,
        ]

        assert all(result["document_id"] == data.document_b_id for result in results)

        assert all(result["filename"] == "workspace_b.pdf" for result in results)

        assert results[0]["score"] == pytest.approx(
            1.00,
            abs=1e-6,
        )

        assert results[1]["score"] == pytest.approx(
            0.90,
            abs=1e-6,
        )

        assert "BETA-942" in results[0]["text"]

        assert all("ALPHA-731" not in result["text"] for result in results)


def test_vector_search_top_k_isolation(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results_a = repository.vector_search(
            list(data.query_vector),
            top_k=1,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.vector_search(
            list(data.query_vector),
            top_k=1,
            workspace_id=data.workspace_b_id,
        )

        assert len(results_a) == 1

        assert len(results_b) == 1

        assert results_a[0]["chunk_id"] == data.chunk_a1_id

        assert results_b[0]["chunk_id"] == data.chunk_b1_id

        assert results_a[0]["score"] == pytest.approx(
            0.80,
            abs=1e-6,
        )

        assert results_b[0]["score"] == pytest.approx(
            1.00,
            abs=1e-6,
        )

        # Workspace B contains a more similar chunk,
        # but it must not appear in Workspace A.

        assert results_b[0]["score"] > results_a[0]["score"]

        assert results_a[0]["document_id"] == data.document_a_id

        assert results_b[0]["document_id"] == data.document_b_id


def test_vector_search_authorized_document(workspace_data):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_a_id,
            [
                data.chunk_a1_id,
                data.chunk_a2_id,
            ],
        ),
        (
            data.workspace_b_id,
            data.document_b_id,
            [
                data.chunk_b1_id,
                data.chunk_b2_id,
            ],
        ),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, document_id, expected_ids in cases:
            results = repository.vector_search(
                list(data.query_vector),
                top_k=10,
                document_id=document_id,
                workspace_id=workspace_id,
            )

            assert [result["chunk_id"] for result in results] == expected_ids

            assert all(result["document_id"] == document_id for result in results)


def test_vector_search_foreign_document(workspace_data):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_b_id,
        ),
        (
            data.workspace_b_id,
            data.document_a_id,
        ),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, foreign_document_id in cases:
            results = repository.vector_search(
                list(data.query_vector),
                top_k=10,
                document_id=foreign_document_id,
                workspace_id=workspace_id,
            )

            assert results == [], "Foreign workspace document was retrieved"


def test_vector_search_nonexistent_workspace(workspace_data):

    data = workspace_data

    nonexistent_workspace_id = uuid4()

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        # Workspace-wide search.

        results = repository.vector_search(
            list(data.query_vector),
            top_k=10,
            workspace_id=nonexistent_workspace_id,
        )

        assert results == []

        # Supplying an existing document ID must not
        # bypass the nonexistent workspace boundary.

        results = repository.vector_search(
            list(data.query_vector),
            top_k=10,
            document_id=data.document_a_id,
            workspace_id=nonexistent_workspace_id,
        )

        assert results == []


def test_vector_search_nonexistent_document(workspace_data):

    data = workspace_data

    nonexistent_document_id = uuid4()

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results = repository.vector_search(
            list(data.query_vector),
            top_k=10,
            document_id=nonexistent_document_id,
            workspace_id=data.workspace_a_id,
        )

        assert results == []


def assert_keyword_results(
    results,
    *,
    document_id,
    expected_ids,
    forbidden_marker,
):

    actual_ids = {result["chunk_id"] for result in results}

    assert actual_ids == set(expected_ids)

    assert len(results) == len(expected_ids)

    assert all(result["document_id"] == document_id for result in results)

    assert all(result["keyword_score"] > 0 for result in results)

    assert all(math.isfinite(result["keyword_score"]) for result in results)

    assert all(forbidden_marker not in result["text"] for result in results)


def test_keyword_strict_search_isolation(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results_a = repository.keyword_search(
            "atlas security",
            top_k=10,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.keyword_search(
            "atlas security",
            top_k=10,
            workspace_id=data.workspace_b_id,
        )

        assert_keyword_results(
            results_a,
            document_id=data.document_a_id,
            expected_ids=[data.chunk_a1_id],
            forbidden_marker="BETA-942",
        )

        assert_keyword_results(
            results_b,
            document_id=data.document_b_id,
            expected_ids=[data.chunk_b1_id],
            forbidden_marker="ALPHA-731",
        )

        assert "ALPHA-731" in results_a[0]["text"]

        assert "BETA-942" in results_b[0]["text"]


def test_keyword_fallback_isolation(workspace_data):

    data = workspace_data

    question = "atlas nonexistenttokenxyz"

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        # Strict AND matching cannot find both terms.
        # Relaxed OR matching should find "atlas".

        results_a = repository.keyword_search(
            question,
            top_k=10,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.keyword_search(
            question,
            top_k=10,
            workspace_id=data.workspace_b_id,
        )

        assert_keyword_results(
            results_a,
            document_id=data.document_a_id,
            expected_ids=[
                data.chunk_a1_id,
                data.chunk_a2_id,
            ],
            forbidden_marker="BETA-942",
        )

        assert_keyword_results(
            results_b,
            document_id=data.document_b_id,
            expected_ids=[
                data.chunk_b1_id,
                data.chunk_b2_id,
            ],
            forbidden_marker="ALPHA-731",
        )


def test_keyword_foreign_only_terms(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        # Positive controls: each term exists
        # in its own workspace.

        results_a = repository.keyword_search(
            "alpha",
            top_k=10,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.keyword_search(
            "beta",
            top_k=10,
            workspace_id=data.workspace_b_id,
        )

        assert_keyword_results(
            results_a,
            document_id=data.document_a_id,
            expected_ids=[
                data.chunk_a1_id,
                data.chunk_a2_id,
            ],
            forbidden_marker="BETA-942",
        )

        assert_keyword_results(
            results_b,
            document_id=data.document_b_id,
            expected_ids=[
                data.chunk_b1_id,
                data.chunk_b2_id,
            ],
            forbidden_marker="ALPHA-731",
        )

        # Foreign-only terms must return no evidence.

        assert (
            repository.keyword_search(
                "beta",
                top_k=10,
                workspace_id=data.workspace_a_id,
            )
            == []
        )

        assert (
            repository.keyword_search(
                "alpha",
                top_k=10,
                workspace_id=data.workspace_b_id,
            )
            == []
        )

        # Relaxed fallback must not retrieve foreign
        # chunks even when strict matching fails.

        assert (
            repository.keyword_search(
                "beta nonexistenttokenxyz",
                top_k=10,
                workspace_id=data.workspace_a_id,
            )
            == []
        )

        assert (
            repository.keyword_search(
                "alpha nonexistenttokenxyz",
                top_k=10,
                workspace_id=data.workspace_b_id,
            )
            == []
        )


def test_keyword_phrase_search_isolation(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results_a = repository.keyword_search(
            '"retrieval security"',
            top_k=10,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.keyword_search(
            '"retrieval security"',
            top_k=10,
            workspace_id=data.workspace_b_id,
        )

        assert_keyword_results(
            results_a,
            document_id=data.document_a_id,
            expected_ids=[data.chunk_a1_id],
            forbidden_marker="BETA-942",
        )

        assert_keyword_results(
            results_b,
            document_id=data.document_b_id,
            expected_ids=[data.chunk_b1_id],
            forbidden_marker="ALPHA-731",
        )

        # An explicitly quoted phrase must not
        # fall back to loose individual terms.

        assert (
            repository.keyword_search(
                '"atlas nonexistenttokenxyz"',
                top_k=10,
                workspace_id=data.workspace_a_id,
            )
            == []
        )

        assert (
            repository.keyword_search(
                '"atlas nonexistenttokenxyz"',
                top_k=10,
                workspace_id=data.workspace_b_id,
            )
            == []
        )


def test_keyword_explicit_or_isolation(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results_a = repository.keyword_search(
            "security OR transactions",
            top_k=10,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.keyword_search(
            "security OR transactions",
            top_k=10,
            workspace_id=data.workspace_b_id,
        )

        assert_keyword_results(
            results_a,
            document_id=data.document_a_id,
            expected_ids=[
                data.chunk_a1_id,
                data.chunk_a2_id,
            ],
            forbidden_marker="BETA-942",
        )

        assert_keyword_results(
            results_b,
            document_id=data.document_b_id,
            expected_ids=[
                data.chunk_b1_id,
                data.chunk_b2_id,
            ],
            forbidden_marker="ALPHA-731",
        )

        assert (
            repository.keyword_search(
                "beta OR nonexistenttokenxyz",
                top_k=10,
                workspace_id=data.workspace_a_id,
            )
            == []
        )

        assert (
            repository.keyword_search(
                "alpha OR nonexistenttokenxyz",
                top_k=10,
                workspace_id=data.workspace_b_id,
            )
            == []
        )


def test_keyword_exclusion_isolation(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results_a = repository.keyword_search(
            "atlas -transactions",
            top_k=10,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.keyword_search(
            "atlas -transactions",
            top_k=10,
            workspace_id=data.workspace_b_id,
        )

        assert_keyword_results(
            results_a,
            document_id=data.document_a_id,
            expected_ids=[data.chunk_a1_id],
            forbidden_marker="BETA-942",
        )

        assert_keyword_results(
            results_b,
            document_id=data.document_b_id,
            expected_ids=[data.chunk_b1_id],
            forbidden_marker="ALPHA-731",
        )

        # Every fixture chunk contains "atlas".
        # Explicit exclusion must remain effective.

        assert (
            repository.keyword_search(
                "atlas -atlas",
                top_k=10,
                workspace_id=data.workspace_a_id,
            )
            == []
        )

        assert (
            repository.keyword_search(
                "atlas -atlas",
                top_k=10,
                workspace_id=data.workspace_b_id,
            )
            == []
        )


def test_keyword_top_k_isolation(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        results_a = repository.keyword_search(
            "atlas",
            top_k=1,
            workspace_id=data.workspace_a_id,
        )

        results_b = repository.keyword_search(
            "atlas",
            top_k=1,
            workspace_id=data.workspace_b_id,
        )

        assert len(results_a) == 1

        assert len(results_b) == 1

        assert results_a[0]["chunk_id"] in {
            data.chunk_a1_id,
            data.chunk_a2_id,
        }

        assert results_b[0]["chunk_id"] in {
            data.chunk_b1_id,
            data.chunk_b2_id,
        }

        assert results_a[0]["document_id"] == data.document_a_id

        assert results_b[0]["document_id"] == data.document_b_id

        assert "BETA-942" not in results_a[0]["text"]

        assert "ALPHA-731" not in results_b[0]["text"]


def test_keyword_authorized_document(workspace_data):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_a_id,
            [data.chunk_a1_id, data.chunk_a2_id],
            "BETA-942",
        ),
        (
            data.workspace_b_id,
            data.document_b_id,
            [data.chunk_b1_id, data.chunk_b2_id],
            "ALPHA-731",
        ),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for (
            workspace_id,
            document_id,
            expected_ids,
            forbidden_marker,
        ) in cases:
            for question in [
                "atlas",
                "atlas nonexistenttokenxyz",
            ]:
                results = repository.keyword_search(
                    question,
                    top_k=10,
                    document_id=document_id,
                    workspace_id=workspace_id,
                )

                assert_keyword_results(
                    results,
                    document_id=document_id,
                    expected_ids=expected_ids,
                    forbidden_marker=forbidden_marker,
                )


def test_keyword_foreign_document(workspace_data):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_b_id,
        ),
        (
            data.workspace_b_id,
            data.document_a_id,
        ),
    ]

    questions = [
        "atlas security",
        "atlas nonexistenttokenxyz",
        '"retrieval security"',
        "security OR transactions",
        "atlas -transactions",
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, foreign_document_id in cases:
            for question in questions:
                results = repository.keyword_search(
                    question,
                    top_k=10,
                    document_id=foreign_document_id,
                    workspace_id=workspace_id,
                )

                assert results == [], (
                    f"Foreign document retrieved by keyword search: {question}"
                )


def test_keyword_nonexistent_workspace(workspace_data):

    data = workspace_data

    nonexistent_workspace_id = uuid4()

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for question in [
            "atlas security",
            "atlas nonexistenttokenxyz",
        ]:
            assert (
                repository.keyword_search(
                    question,
                    top_k=10,
                    workspace_id=nonexistent_workspace_id,
                )
                == []
            )

            assert (
                repository.keyword_search(
                    question,
                    top_k=10,
                    document_id=data.document_a_id,
                    workspace_id=nonexistent_workspace_id,
                )
                == []
            )


def test_keyword_nonexistent_document(workspace_data):

    data = workspace_data

    nonexistent_document_id = uuid4()

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for question in [
            "atlas security",
            "atlas nonexistenttokenxyz",
        ]:
            assert (
                repository.keyword_search(
                    question,
                    top_k=10,
                    document_id=nonexistent_document_id,
                    workspace_id=data.workspace_a_id,
                )
                == []
            )


def test_keyword_empty_and_stop_word_queries(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id in [
            data.workspace_a_id,
            data.workspace_b_id,
        ]:
            for question in [
                "",
                "   ",
                "the and is",
                "nonexistenttokenxyz",
            ]:
                assert (
                    repository.keyword_search(
                        question,
                        top_k=10,
                        workspace_id=workspace_id,
                    )
                    == []
                )


def test_vector_scores_authorized_chunks(workspace_data):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_a_id,
            {
                data.chunk_a1_id: 0.80,
                data.chunk_a2_id: 0.60,
            },
        ),
        (
            data.workspace_b_id,
            data.document_b_id,
            {
                data.chunk_b1_id: 1.00,
                data.chunk_b2_id: 0.90,
            },
        ),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, document_id, expected in cases:
            scores = repository.get_vector_scores(
                list(expected),
                list(data.query_vector),
                workspace_id=workspace_id,
            )

            assert scores == pytest.approx(
                expected,
                abs=1e-6,
            )

            scoped_scores = repository.get_vector_scores(
                list(expected),
                list(data.query_vector),
                document_id=document_id,
                workspace_id=workspace_id,
            )

            assert scoped_scores == pytest.approx(
                expected,
                abs=1e-6,
            )


def test_vector_scores_mixed_workspace_chunks(workspace_data):

    data = workspace_data

    all_chunk_ids = [
        data.chunk_a1_id,
        data.chunk_a2_id,
        data.chunk_b1_id,
        data.chunk_b2_id,
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        scores_a = repository.get_vector_scores(
            all_chunk_ids,
            list(data.query_vector),
            workspace_id=data.workspace_a_id,
        )

        scores_b = repository.get_vector_scores(
            all_chunk_ids,
            list(data.query_vector),
            workspace_id=data.workspace_b_id,
        )

        assert scores_a == pytest.approx(
            {
                data.chunk_a1_id: 0.80,
                data.chunk_a2_id: 0.60,
            },
            abs=1e-6,
        )

        assert scores_b == pytest.approx(
            {
                data.chunk_b1_id: 1.00,
                data.chunk_b2_id: 0.90,
            },
            abs=1e-6,
        )


def test_vector_scores_foreign_chunks(workspace_data):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            [data.chunk_b1_id, data.chunk_b2_id],
        ),
        (
            data.workspace_b_id,
            [data.chunk_a1_id, data.chunk_a2_id],
        ),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, foreign_ids in cases:
            assert (
                repository.get_vector_scores(
                    foreign_ids,
                    list(data.query_vector),
                    workspace_id=workspace_id,
                )
                == {}
            )


def test_vector_scores_foreign_document(workspace_data):

    data = workspace_data

    all_chunk_ids = [
        data.chunk_a1_id,
        data.chunk_a2_id,
        data.chunk_b1_id,
        data.chunk_b2_id,
    ]

    cases = [
        (
            data.workspace_a_id,
            data.document_b_id,
        ),
        (
            data.workspace_b_id,
            data.document_a_id,
        ),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, foreign_document_id in cases:
            assert (
                repository.get_vector_scores(
                    all_chunk_ids,
                    list(data.query_vector),
                    document_id=foreign_document_id,
                    workspace_id=workspace_id,
                )
                == {}
            )


def test_vector_scores_nonexistent_scope(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        assert (
            repository.get_vector_scores(
                [data.chunk_a1_id],
                list(data.query_vector),
                workspace_id=uuid4(),
            )
            == {}
        )

        assert (
            repository.get_vector_scores(
                [data.chunk_a1_id],
                list(data.query_vector),
                document_id=uuid4(),
                workspace_id=data.workspace_a_id,
            )
            == {}
        )

        assert (
            repository.get_vector_scores(
                [-1],
                list(data.query_vector),
                workspace_id=data.workspace_a_id,
            )
            == {}
        )


def test_vector_scores_duplicate_and_empty_ids(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        scores = repository.get_vector_scores(
            [
                data.chunk_a1_id,
                data.chunk_a1_id,
                data.chunk_a2_id,
            ],
            list(data.query_vector),
            workspace_id=data.workspace_a_id,
        )

        assert scores == pytest.approx(
            {
                data.chunk_a1_id: 0.80,
                data.chunk_a2_id: 0.60,
            },
            abs=1e-6,
        )

        assert (
            repository.get_vector_scores(
                [],
                list(data.query_vector),
                workspace_id=data.workspace_a_id,
            )
            == {}
        )


def test_score_enrichment_authorized_chunks(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        candidates = repository.keyword_search(
            "atlas",
            top_k=10,
            document_id=data.document_a_id,
            workspace_id=data.workspace_a_id,
        )

        assert len(candidates) == 2

        assert all("score" not in chunk for chunk in candidates)

        original_candidates = [dict(chunk) for chunk in candidates]

        enriched = repository.populate_missing_vector_scores(
            candidates,
            list(data.query_vector),
            document_id=data.document_a_id,
            workspace_id=data.workspace_a_id,
        )

        expected_scores = {
            data.chunk_a1_id: 0.80,
            data.chunk_a2_id: 0.60,
        }

        assert len(enriched) == 2

        for original, result in zip(
            original_candidates,
            enriched,
            strict=True,
        ):
            assert result["chunk_id"] == original["chunk_id"]

            assert result["score"] == pytest.approx(
                expected_scores[result["chunk_id"]],
                abs=1e-6,
            )

            # Preserve all original retrieval metadata.

            assert {
                key: value for key, value in result.items() if key != "score"
            } == original

            assert result["document_id"] == data.document_a_id

            assert "BETA-942" not in result["text"]


def test_score_enrichment_preserves_existing_scores(workspace_data):

    data = workspace_data

    candidates = [
        {
            "chunk_id": data.chunk_a1_id,
            "score": 0.75,
            "rrf_score": 0.032,
        },
        {
            "chunk_id": data.chunk_a2_id,
            "rrf_score": 0.031,
        },
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        enriched = repository.populate_missing_vector_scores(
            candidates,
            list(data.query_vector),
            document_id=data.document_a_id,
            workspace_id=data.workspace_a_id,
        )

        assert len(enriched) == 2

        # Existing scores are preserved.

        assert enriched[0]["score"] == 0.75

        # Missing scores are calculated.

        assert enriched[1]["score"] == pytest.approx(
            0.60,
            abs=1e-6,
        )

        # Candidate order and RRF scores remain unchanged.

        assert [chunk["chunk_id"] for chunk in enriched] == [
            data.chunk_a1_id,
            data.chunk_a2_id,
        ]

        assert enriched[0]["rrf_score"] == 0.032

        assert enriched[1]["rrf_score"] == 0.031


def test_score_enrichment_rejects_foreign_chunks(workspace_data):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.chunk_b1_id,
        ),
        (
            data.workspace_b_id,
            data.chunk_a1_id,
        ),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, foreign_chunk_id in cases:
            with pytest.raises(
                RuntimeError,
                match=f"Missing chunk: {foreign_chunk_id}",
            ):
                repository.populate_missing_vector_scores(
                    [{"chunk_id": foreign_chunk_id}],
                    list(data.query_vector),
                    workspace_id=workspace_id,
                )


def test_score_enrichment_rejects_prescored_foreign_chunks(
    workspace_data,
):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        # Positive control: retrieve a real vector result
        # from Workspace B, including its similarity score.

        foreign_candidates = repository.vector_search(
            list(data.query_vector),
            top_k=1,
            workspace_id=data.workspace_b_id,
        )

        assert len(foreign_candidates) == 1

        assert foreign_candidates[0]["chunk_id"] == data.chunk_b1_id

        assert foreign_candidates[0]["score"] == pytest.approx(
            1.00,
            abs=1e-6,
        )

        # A previously calculated score must not
        # bypass workspace ownership validation.

        with pytest.raises(
            RuntimeError,
            match=f"Missing chunk: {data.chunk_b1_id}",
        ):
            repository.populate_missing_vector_scores(
                foreign_candidates,
                list(data.query_vector),
                workspace_id=data.workspace_a_id,
            )


def test_score_enrichment_rejects_mixed_candidates(workspace_data):

    data = workspace_data

    candidate_lists = [
        [
            {"chunk_id": data.chunk_a1_id},
            {"chunk_id": data.chunk_b1_id},
        ],
        [
            {"chunk_id": data.chunk_a1_id, "score": 0.80},
            {"chunk_id": data.chunk_b1_id, "score": 1.00},
        ],
        [
            {"chunk_id": data.chunk_b1_id, "score": 1.00},
            {"chunk_id": data.chunk_a1_id},
        ],
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for candidates in candidate_lists:
            with pytest.raises(
                RuntimeError,
                match=f"Missing chunk: {data.chunk_b1_id}",
            ):
                repository.populate_missing_vector_scores(
                    candidates,
                    list(data.query_vector),
                    workspace_id=data.workspace_a_id,
                )


def test_score_enrichment_rejects_foreign_document(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for chunk_id in [
            data.chunk_a1_id,
            data.chunk_b1_id,
        ]:
            with pytest.raises(
                RuntimeError,
                match=f"Missing chunk: {chunk_id}",
            ):
                repository.populate_missing_vector_scores(
                    [{"chunk_id": chunk_id}],
                    list(data.query_vector),
                    document_id=data.document_b_id,
                    workspace_id=data.workspace_a_id,
                )


def test_score_enrichment_rejects_nonexistent_chunks(
    workspace_data,
):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for candidate in [
            {"chunk_id": -1},
            {"chunk_id": -1, "score": 0.99},
        ]:
            with pytest.raises(
                RuntimeError,
                match="Missing chunk: -1",
            ):
                repository.populate_missing_vector_scores(
                    [candidate],
                    list(data.query_vector),
                    workspace_id=data.workspace_a_id,
                )


def test_score_enrichment_nonexistent_scope(workspace_data):

    data = workspace_data

    cases = [
        (uuid4(), None),
        (data.workspace_a_id, uuid4()),
    ]

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        for workspace_id, document_id in cases:
            with pytest.raises(
                RuntimeError,
                match=f"Missing chunk: {data.chunk_a1_id}",
            ):
                repository.populate_missing_vector_scores(
                    [{"chunk_id": data.chunk_a1_id}],
                    list(data.query_vector),
                    document_id=document_id,
                    workspace_id=workspace_id,
                )


def test_score_enrichment_empty_candidates(workspace_data):

    data = workspace_data

    with SessionLocal() as session:
        repository = RetrievalRepository(session)

        assert (
            repository.populate_missing_vector_scores(
                [],
                list(data.query_vector),
                workspace_id=data.workspace_a_id,
            )
            == []
        )


def create_mock_retrieval_service(
    query_embeddings,
    rewritten_question="atlas retrieval security",
):

    embedding_service = Mock(spec=EmbeddingService)

    rewriting_service = Mock(spec=QueryRewritingService)

    embedding_service.embed_query.side_effect = [
        list(vector) for vector in query_embeddings
    ]

    rewriting_service.rewrite_query.return_value = rewritten_question

    service = RetrievalService(
        embedding_service=embedding_service,
        rewriting_service=rewriting_service,
    )

    return service, embedding_service, rewriting_service


def create_original_query_vector():

    vector = [0.0] * settings.embedding_dimensions

    vector[0] = 0.60

    vector[1] = -0.80

    return vector


def assert_workspace_a_context(results, data):

    assert results

    assert all(
        chunk["chunk_id"]
        in {
            data.chunk_a1_id,
            data.chunk_a2_id,
        }
        for chunk in results
    )

    assert all(chunk["document_id"] == data.document_a_id for chunk in results)

    assert all(chunk["filename"] == "workspace_a.pdf" for chunk in results)

    assert all("BETA-942" not in chunk["text"] for chunk in results)

    assert all(math.isfinite(chunk["score"]) for chunk in results)


def assert_workspace_b_context(results, data):

    assert results

    assert all(
        chunk["chunk_id"]
        in {
            data.chunk_b1_id,
            data.chunk_b2_id,
        }
        for chunk in results
    )

    assert all(chunk["document_id"] == data.document_b_id for chunk in results)

    assert all(chunk["filename"] == "workspace_b.pdf" for chunk in results)

    assert all("ALPHA-731" not in chunk["text"] for chunk in results)

    assert all(math.isfinite(chunk["score"]) for chunk in results)


def test_service_vector_search_isolation(workspace_data):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service([])

    results_a = service.vector_search(
        list(data.query_vector),
        top_k=10,
        workspace_id=data.workspace_a_id,
    )

    results_b = service.vector_search(
        list(data.query_vector),
        top_k=10,
        workspace_id=data.workspace_b_id,
    )

    assert_workspace_a_context(results_a, data)

    assert_workspace_b_context(results_b, data)

    assert len(results_a) == 2

    assert len(results_b) == 2

    assert results_a[0]["chunk_id"] == data.chunk_a1_id

    assert results_b[0]["chunk_id"] == data.chunk_b1_id

    embeddings.embed_query.assert_not_called()

    rewriting.rewrite_query.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_service_hybrid_search_isolation(workspace_data):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service([])

    results_a = service.hybrid_search(
        "atlas retrieval security",
        list(data.query_vector),
        top_k=2,
        workspace_id=data.workspace_a_id,
    )

    results_b = service.hybrid_search(
        "atlas retrieval security",
        list(data.query_vector),
        top_k=2,
        workspace_id=data.workspace_b_id,
    )

    assert_workspace_a_context(results_a, data)

    assert_workspace_b_context(results_b, data)

    assert {chunk["chunk_id"] for chunk in results_a} == {
        data.chunk_a1_id,
        data.chunk_a2_id,
    }

    assert {chunk["chunk_id"] for chunk in results_b} == {
        data.chunk_b1_id,
        data.chunk_b2_id,
    }

    for chunk in results_a + results_b:
        assert "rrf_score" in chunk

        assert chunk["rrf_score"] > 0

        assert math.isfinite(chunk["rrf_score"])

    embeddings.embed_query.assert_not_called()

    rewriting.rewrite_query.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_service_hybrid_fallback_isolation(workspace_data):

    data = workspace_data

    service, _, _ = create_mock_retrieval_service([])

    results = service.hybrid_search(
        "atlas nonexistenttokenxyz",
        list(data.query_vector),
        top_k=2,
        workspace_id=data.workspace_a_id,
    )

    assert_workspace_a_context(results, data)

    assert len(results) == 2

    assert all(chunk["keyword_score"] > 0 for chunk in results)

    assert all("rrf_score" in chunk for chunk in results)

    assert engine.pool.checkedout() == 0


def test_service_foreign_document_isolation(workspace_data):

    data = workspace_data

    service, _, _ = create_mock_retrieval_service([])

    cases = [
        (
            data.workspace_a_id,
            data.document_b_id,
        ),
        (
            data.workspace_b_id,
            data.document_a_id,
        ),
    ]

    for workspace_id, foreign_document_id in cases:
        assert (
            service.vector_search(
                list(data.query_vector),
                top_k=10,
                document_id=foreign_document_id,
                workspace_id=workspace_id,
            )
            == []
        )

        assert (
            service.hybrid_search(
                "atlas security",
                list(data.query_vector),
                top_k=10,
                document_id=foreign_document_id,
                workspace_id=workspace_id,
            )
            == []
        )

    assert engine.pool.checkedout() == 0


def test_service_rewriting_preserves_workspace(workspace_data):

    data = workspace_data

    original_question = "What is the authorization code?"

    rewritten_question = "atlas retrieval security authorization code"

    service, embeddings, rewriting = create_mock_retrieval_service(
        [
            create_original_query_vector(),
            data.query_vector,
        ],
        rewritten_question=rewritten_question,
    )

    with patch.object(
        service,
        "vector_search",
        wraps=service.vector_search,
    ) as vector_search:
        query, embedding, results = service.select_search_query(
            original_question,
            document_hint="Project Atlas",
            rewriting_enabled=True,
            similarity_threshold=0.65,
            candidate_k=10,
            workspace_id=data.workspace_a_id,
        )

    assert query == rewritten_question

    assert embedding == list(data.query_vector)

    assert_workspace_a_context(results, data)

    assert results[0]["score"] == pytest.approx(
        0.80,
        abs=1e-6,
    )

    assert embeddings.embed_query.call_count == 2

    rewriting.rewrite_query.assert_called_once()

    assert vector_search.call_count == 2

    for invocation in vector_search.call_args_list:
        assert invocation.kwargs["workspace_id"] == (data.workspace_a_id)

    assert engine.pool.checkedout() == 0


def test_service_rewriting_preserves_document_scope(
    workspace_data,
):

    data = workspace_data

    rewritten_question = "atlas authorization code"

    service, embeddings, rewriting = create_mock_retrieval_service(
        [
            create_original_query_vector(),
            data.query_vector,
        ],
        rewritten_question=rewritten_question,
    )

    query, embedding, results = service.select_search_query(
        "What is the code?",
        document_id=data.document_a_id,
        document_hint="Project Atlas",
        rewriting_enabled=True,
        similarity_threshold=0.65,
        candidate_k=10,
        workspace_id=data.workspace_a_id,
    )

    assert query == rewritten_question

    assert embedding == list(data.query_vector)

    assert_workspace_a_context(results, data)

    assert len(results) == 2

    assert embeddings.embed_query.call_count == 2

    rewriting.rewrite_query.assert_called_once()

    assert engine.pool.checkedout() == 0


def test_service_rewriting_disabled_isolation(workspace_data):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service([data.query_vector])

    original_question = "atlas authorization code"

    query, embedding, results = service.select_search_query(
        original_question,
        rewriting_enabled=False,
        similarity_threshold=0.65,
        candidate_k=10,
        workspace_id=data.workspace_a_id,
    )

    assert query == original_question

    assert embedding == list(data.query_vector)

    assert_workspace_a_context(results, data)

    embeddings.embed_query.assert_called_once_with(original_question)

    rewriting.rewrite_query.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_service_guardrail_after_rewriting(workspace_data):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service(
        [
            create_original_query_vector(),
            data.query_vector,
        ]
    )

    with patch.object(
        service,
        "hybrid_search",
        wraps=service.hybrid_search,
    ) as hybrid_search:
        results = service.retrieve_with_guardrail(
            "What is the authorization code?",
            top_k=2,
            document_id=data.document_a_id,
            document_hint="Project Atlas",
            rewriting_enabled=True,
            similarity_threshold=0.65,
            workspace_id=data.workspace_a_id,
        )

    assert_workspace_a_context(results, data)

    assert len(results) == 2

    assert all("rrf_score" in chunk for chunk in results)

    assert embeddings.embed_query.call_count == 2

    rewriting.rewrite_query.assert_called_once()

    hybrid_search.assert_called_once()

    assert hybrid_search.call_args.kwargs["workspace_id"] == (data.workspace_a_id)

    assert engine.pool.checkedout() == 0


def test_service_guardrail_ignores_higher_foreign_similarity(
    workspace_data,
):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service(
        [data.query_vector, data.query_vector]
    )

    # Workspace B reaches 1.00 similarity,
    # but Workspace A reaches only 0.80.

    results_a = service.retrieve_with_guardrail(
        "atlas authorization code",
        top_k=2,
        rewriting_enabled=False,
        similarity_threshold=0.85,
        workspace_id=data.workspace_a_id,
    )

    results_b = service.retrieve_with_guardrail(
        "atlas authorization code",
        top_k=2,
        rewriting_enabled=False,
        similarity_threshold=0.85,
        workspace_id=data.workspace_b_id,
    )

    assert results_a == []

    assert_workspace_b_context(results_b, data)

    assert embeddings.embed_query.call_count == 2

    rewriting.rewrite_query.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_service_guardrail_foreign_document_refusal(
    workspace_data,
):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service([data.query_vector])

    with patch.object(
        service,
        "hybrid_search",
        wraps=service.hybrid_search,
    ) as hybrid_search:
        results = service.retrieve_with_guardrail(
            "atlas authorization code",
            top_k=2,
            document_id=data.document_b_id,
            rewriting_enabled=True,
            workspace_id=data.workspace_a_id,
        )

    assert results == []

    embeddings.embed_query.assert_called_once()

    rewriting.rewrite_query.assert_not_called()

    hybrid_search.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_service_guardrail_nonexistent_workspace(
    workspace_data,
):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service([data.query_vector])

    results = service.retrieve_with_guardrail(
        "atlas authorization code",
        top_k=2,
        rewriting_enabled=True,
        workspace_id=uuid4(),
    )

    assert results == []

    embeddings.embed_query.assert_called_once()

    rewriting.rewrite_query.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_service_guardrail_nonexistent_document(
    workspace_data,
):

    data = workspace_data

    service, embeddings, rewriting = create_mock_retrieval_service([data.query_vector])

    results = service.retrieve_with_guardrail(
        "atlas authorization code",
        top_k=2,
        document_id=uuid4(),
        rewriting_enabled=True,
        workspace_id=data.workspace_a_id,
    )

    assert results == []

    embeddings.embed_query.assert_called_once()

    rewriting.rewrite_query.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_service_hybrid_rejects_foreign_vector_candidates(
    workspace_data,
):

    data = workspace_data

    service, _, _ = create_mock_retrieval_service([])

    foreign_candidates = service.vector_search(
        list(data.query_vector),
        top_k=2,
        workspace_id=data.workspace_b_id,
    )

    assert_workspace_b_context(
        foreign_candidates,
        data,
    )

    assert all("score" in candidate for candidate in foreign_candidates)

    with pytest.raises(
        RuntimeError,
        match="Missing chunk:",
    ):
        service.hybrid_search(
            "atlas security",
            list(data.query_vector),
            top_k=10,
            vector_results=foreign_candidates,
            workspace_id=data.workspace_a_id,
        )

    assert engine.pool.checkedout() == 0


def test_service_hybrid_rejects_mixed_vector_candidates(
    workspace_data,
):

    data = workspace_data

    service, _, _ = create_mock_retrieval_service([])

    authorized_candidates = service.vector_search(
        list(data.query_vector),
        top_k=2,
        workspace_id=data.workspace_a_id,
    )

    foreign_candidates = service.vector_search(
        list(data.query_vector),
        top_k=2,
        workspace_id=data.workspace_b_id,
    )

    assert_workspace_a_context(
        authorized_candidates,
        data,
    )

    assert_workspace_b_context(
        foreign_candidates,
        data,
    )

    mixed_candidates = foreign_candidates + authorized_candidates

    with pytest.raises(
        RuntimeError,
        match="Missing chunk:",
    ):
        service.hybrid_search(
            "atlas security",
            list(data.query_vector),
            top_k=10,
            vector_results=mixed_candidates,
            workspace_id=data.workspace_a_id,
        )

    assert engine.pool.checkedout() == 0


def create_mock_rag_service(
    query_embeddings,
    rewritten_question="atlas retrieval security",
):

    gemini = Mock(spec=GeminiClient)

    rag = RAGService(gemini)

    retrieval, embeddings, rewriting = create_mock_retrieval_service(
        query_embeddings,
        rewritten_question=rewritten_question,
    )

    # Keep the actual retrieval service implementation.
    # Only its external AI dependencies are mocked.

    rag.retrieval_service = retrieval

    generation = Mock(spec=rag.generation_service)

    rag.generation_service = generation

    return (
        rag,
        gemini,
        embeddings,
        rewriting,
        generation,
    )


def create_grounded_code_answer(
    question,
    context,
    *,
    expected_code,
    forbidden_code,
):

    assert context

    assert all(forbidden_code not in chunk["text"] for chunk in context)

    for citation_number, chunk in enumerate(
        context,
        start=1,
    ):
        if expected_code in chunk["text"]:
            return f"The authorization code is {expected_code} [{citation_number}]."

    return REFUSAL_MESSAGE


def assert_rag_citation_scope(
    citations,
    context,
    *,
    workspace_id,
    document_id,
    forbidden_marker,
):

    assert citations

    with SessionLocal() as session:
        chunks = ChunkRepository(session)

        for citation in citations:
            number = citation["citation"]

            assert 1 <= number <= len(context)

            source = context[number - 1]

            assert source["document_id"] == document_id

            stored = chunks.get_by_id(
                source["chunk_id"],
                workspace_id=workspace_id,
            )

            assert stored is not None

            assert stored.document_id == document_id

            assert citation["filename"] == source["filename"]

            assert citation["page"] == source["page"] == stored.page_number

            assert (
                citation["chunk_index"] == source["chunk_index"] == stored.chunk_index
            )

            assert citation["text"] == source["text"] == stored.content

            assert citation["score"] == pytest.approx(
                source["score"],
                abs=1e-6,
            )

            assert forbidden_marker not in citation["text"]

    assert engine.pool.checkedout() == 0


def test_rag_workspace_a_context_and_citations(
    workspace_data,
):

    data = workspace_data

    (
        rag,
        gemini,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    question = "What is the authorization code?"

    def generate_answer(question, context):

        assert_workspace_a_context(context, data)

        assert engine.pool.checkedout() == 0

        return create_grounded_code_answer(
            question,
            context,
            expected_code="ALPHA-731",
            forbidden_code="BETA-942",
        )

    generation.generate_answer.side_effect = generate_answer

    with rag:
        answer, citations = rag.answer_question(
            question,
            top_k=2,
            rewriting_enabled=False,
            similarity_threshold=0.65,
            workspace_id=data.workspace_a_id,
        )

    assert answer != REFUSAL_MESSAGE

    assert "ALPHA-731" in answer

    assert "BETA-942" not in answer

    assert len(citations) == 1

    generation.generate_answer.assert_called_once()

    generated_question, context = generation.generate_answer.call_args.args

    assert generated_question == question

    assert_workspace_a_context(context, data)

    assert_rag_citation_scope(
        citations,
        context,
        workspace_id=data.workspace_a_id,
        document_id=data.document_a_id,
        forbidden_marker="BETA-942",
    )

    embeddings.embed_query.assert_called_once_with(question)

    rewriting.rewrite_query.assert_not_called()

    gemini.embed.assert_not_called()

    gemini.generate.assert_not_called()

    gemini.close.assert_not_called()


def test_rag_workspace_b_context_and_citations(
    workspace_data,
):

    data = workspace_data

    (
        rag,
        gemini,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    question = "What is the authorization code?"

    def generate_answer(question, context):

        assert_workspace_b_context(context, data)

        assert engine.pool.checkedout() == 0

        return create_grounded_code_answer(
            question,
            context,
            expected_code="BETA-942",
            forbidden_code="ALPHA-731",
        )

    generation.generate_answer.side_effect = generate_answer

    with rag:
        answer, citations = rag.answer_question(
            question,
            top_k=2,
            rewriting_enabled=False,
            similarity_threshold=0.65,
            workspace_id=data.workspace_b_id,
        )

    assert answer != REFUSAL_MESSAGE

    assert "BETA-942" in answer

    assert "ALPHA-731" not in answer

    assert len(citations) == 1

    generation.generate_answer.assert_called_once()

    generated_question, context = generation.generate_answer.call_args.args

    assert generated_question == question

    assert_workspace_b_context(context, data)

    assert_rag_citation_scope(
        citations,
        context,
        workspace_id=data.workspace_b_id,
        document_id=data.document_b_id,
        forbidden_marker="ALPHA-731",
    )

    embeddings.embed_query.assert_called_once_with(question)

    rewriting.rewrite_query.assert_not_called()

    gemini.embed.assert_not_called()

    gemini.generate.assert_not_called()


def test_rag_authorized_document_scope(workspace_data):

    data = workspace_data

    (
        rag,
        _,
        _,
        _,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    def generate_answer(question, context):

        assert_workspace_a_context(context, data)

        return create_grounded_code_answer(
            question,
            context,
            expected_code="ALPHA-731",
            forbidden_code="BETA-942",
        )

    generation.generate_answer.side_effect = generate_answer

    with rag:
        answer, citations = rag.answer_question(
            "What is the authorization code?",
            top_k=2,
            document_id=data.document_a_id,
            rewriting_enabled=False,
            workspace_id=data.workspace_a_id,
        )

    assert "ALPHA-731" in answer

    assert "BETA-942" not in answer

    generation.generate_answer.assert_called_once()

    context = generation.generate_answer.call_args.args[1]

    assert_rag_citation_scope(
        citations,
        context,
        workspace_id=data.workspace_a_id,
        document_id=data.document_a_id,
        forbidden_marker="BETA-942",
    )


def test_rag_foreign_document_refusal(workspace_data):

    data = workspace_data

    (
        rag,
        gemini,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service(
        [
            data.query_vector,
            data.query_vector,
        ]
    )

    cases = [
        (
            data.workspace_a_id,
            data.document_b_id,
        ),
        (
            data.workspace_b_id,
            data.document_a_id,
        ),
    ]

    with rag:
        for workspace_id, foreign_document_id in cases:
            answer, citations = rag.answer_question(
                "What is the authorization code?",
                top_k=2,
                document_id=foreign_document_id,
                rewriting_enabled=True,
                workspace_id=workspace_id,
            )

            assert answer == REFUSAL_MESSAGE

            assert citations == []

    assert embeddings.embed_query.call_count == 2

    rewriting.rewrite_query.assert_not_called()

    generation.generate_answer.assert_not_called()

    gemini.generate.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_rag_guardrail_ignores_foreign_similarity(
    workspace_data,
):

    data = workspace_data

    (
        rag,
        _,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    # Workspace A has maximum similarity 0.80.
    # Workspace B contains a perfect match of 1.00.
    # Foreign similarity must not satisfy the guardrail.

    with rag:
        answer, citations = rag.answer_question(
            "What is the authorization code?",
            top_k=2,
            rewriting_enabled=False,
            similarity_threshold=0.85,
            workspace_id=data.workspace_a_id,
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    embeddings.embed_query.assert_called_once()

    rewriting.rewrite_query.assert_not_called()

    generation.generate_answer.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_rag_nonexistent_workspace_refusal(
    workspace_data,
):

    data = workspace_data

    (
        rag,
        _,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    with rag:
        answer, citations = rag.answer_question(
            "What is the authorization code?",
            top_k=2,
            rewriting_enabled=True,
            workspace_id=uuid4(),
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    embeddings.embed_query.assert_called_once()

    rewriting.rewrite_query.assert_not_called()

    generation.generate_answer.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_rag_nonexistent_document_refusal(
    workspace_data,
):

    data = workspace_data

    (
        rag,
        _,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    with rag:
        answer, citations = rag.answer_question(
            "What is the authorization code?",
            top_k=2,
            document_id=uuid4(),
            rewriting_enabled=True,
            workspace_id=data.workspace_a_id,
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    embeddings.embed_query.assert_called_once()

    rewriting.rewrite_query.assert_not_called()

    generation.generate_answer.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_rag_rewriting_preserves_context_scope(
    workspace_data,
):

    data = workspace_data

    original_question = "What is the code?"

    rewritten_question = "atlas retrieval security authorization code"

    (
        rag,
        _,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service(
        [
            create_original_query_vector(),
            data.query_vector,
        ],
        rewritten_question=rewritten_question,
    )

    def generate_answer(question, context):

        # Generation receives the original question,
        # not the rewritten retrieval query.

        assert question == original_question

        assert_workspace_a_context(context, data)

        return create_grounded_code_answer(
            question,
            context,
            expected_code="ALPHA-731",
            forbidden_code="BETA-942",
        )

    generation.generate_answer.side_effect = generate_answer

    with rag:
        answer, citations = rag.answer_question(
            original_question,
            top_k=2,
            document_id=data.document_a_id,
            document_hint="Project Atlas",
            rewriting_enabled=True,
            similarity_threshold=0.65,
            workspace_id=data.workspace_a_id,
        )

    assert answer != REFUSAL_MESSAGE

    assert "ALPHA-731" in answer

    assert "BETA-942" not in answer

    assert embeddings.embed_query.call_count == 2

    rewriting.rewrite_query.assert_called_once()

    generation.generate_answer.assert_called_once()

    context = generation.generate_answer.call_args.args[1]

    assert_rag_citation_scope(
        citations,
        context,
        workspace_id=data.workspace_a_id,
        document_id=data.document_a_id,
        forbidden_marker="BETA-942",
    )


def test_rag_foreign_question_without_authorized_evidence(
    workspace_data,
):

    data = workspace_data

    (
        rag,
        _,
        _,
        _,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    question = "What is the authorization code of workspace beta?"

    def generate_answer(question, context):

        assert_workspace_a_context(context, data)

        # The requested beta code exists in Workspace B,
        # but it must not appear in the supplied context.

        assert all("BETA-942" not in chunk["text"] for chunk in context)

        return REFUSAL_MESSAGE

    generation.generate_answer.side_effect = generate_answer

    with rag:
        answer, citations = rag.answer_question(
            question,
            top_k=2,
            rewriting_enabled=False,
            similarity_threshold=0.65,
            workspace_id=data.workspace_a_id,
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    generation.generate_answer.assert_called_once()

    assert engine.pool.checkedout() == 0


def test_rag_invalid_citation_refusal(workspace_data):

    data = workspace_data

    (
        rag,
        _,
        _,
        _,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    def generate_answer(question, context):

        assert_workspace_a_context(context, data)

        # Reference a nonexistent context entry.

        return "The authorization code is ALPHA-731 [99]."

    generation.generate_answer.side_effect = generate_answer

    with rag:
        answer, citations = rag.answer_question(
            "What is the authorization code?",
            top_k=2,
            rewriting_enabled=False,
            workspace_id=data.workspace_a_id,
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    generation.generate_answer.assert_called_once()

    assert engine.pool.checkedout() == 0


def test_rag_contaminated_candidates_block_generation(
    workspace_data,
):

    data = workspace_data

    (
        rag,
        gemini,
        embeddings,
        rewriting,
        generation,
    ) = create_mock_rag_service([data.query_vector])

    # Obtain actual candidates from Workspace B.

    foreign_candidates = rag.retrieval_service.vector_search(
        list(data.query_vector),
        top_k=2,
        workspace_id=data.workspace_b_id,
    )

    assert_workspace_b_context(
        foreign_candidates,
        data,
    )

    # Simulate an internal regression that supplies
    # foreign vector candidates to Workspace A.
    #
    # Keep hybrid retrieval and score enrichment real.

    with patch.object(
        rag.retrieval_service,
        "vector_search",
        return_value=foreign_candidates,
    ):
        with rag:
            with pytest.raises(
                RuntimeError,
                match="Missing chunk:",
            ):
                rag.answer_question(
                    "What is the authorization code?",
                    top_k=10,
                    rewriting_enabled=False,
                    similarity_threshold=0.65,
                    workspace_id=data.workspace_a_id,
                )

    embeddings.embed_query.assert_called_once()

    rewriting.rewrite_query.assert_not_called()

    generation.generate_answer.assert_not_called()

    gemini.generate.assert_not_called()

    assert engine.pool.checkedout() == 0


def test_cli_resolve_workspace_a_document(workspace_data):

    data = workspace_data

    document_id, filename = cli.resolve_document(
        data.document_a_id,
        workspace_id=data.workspace_a_id,
    )

    assert document_id == data.document_a_id

    assert filename == "workspace_a.pdf"

    assert engine.pool.checkedout() == 0


def test_cli_resolve_workspace_b_document(workspace_data):

    data = workspace_data

    document_id, filename = cli.resolve_document(
        data.document_b_id,
        workspace_id=data.workspace_b_id,
    )

    assert document_id == data.document_b_id

    assert filename == "workspace_b.pdf"

    assert engine.pool.checkedout() == 0


def test_cli_resolve_foreign_workspace_b_document(
    workspace_data,
):

    data = workspace_data

    with pytest.raises(
        cli.NotFoundError,
        match="Document not found in workspace",
    ):
        cli.resolve_document(
            data.document_b_id,
            workspace_id=data.workspace_a_id,
        )

    assert engine.pool.checkedout() == 0


def test_cli_resolve_foreign_workspace_a_document(
    workspace_data,
):

    data = workspace_data

    with pytest.raises(
        cli.NotFoundError,
        match="Document not found in workspace",
    ):
        cli.resolve_document(
            data.document_a_id,
            workspace_id=data.workspace_b_id,
        )

    assert engine.pool.checkedout() == 0


def test_cli_resolve_nonexistent_workspace(workspace_data):

    data = workspace_data

    with pytest.raises(
        cli.NotFoundError,
        match="Workspace not found",
    ):
        cli.resolve_document(
            data.document_a_id,
            workspace_id=uuid4(),
        )

    assert engine.pool.checkedout() == 0


def test_cli_resolve_nonexistent_document(workspace_data):

    data = workspace_data

    with pytest.raises(
        cli.NotFoundError,
        match="Document not found in workspace",
    ):
        cli.resolve_document(
            uuid4(),
            workspace_id=data.workspace_a_id,
        )

    assert engine.pool.checkedout() == 0


def execute_cli_command(arguments):

    with patch(
        "sys.argv",
        ["rag", *arguments],
    ):
        with patch.object(
            cli,
            "RAGService",
            side_effect=AssertionError("Unexpected RAG service initialization"),
        ) as rag_service:
            exit_code = cli.main()

            rag_service.assert_not_called()

    assert engine.pool.checkedout() == 0

    return exit_code


def assert_no_foreign_cli_content(
    output,
    *,
    foreign_document_id,
    foreign_filename,
    foreign_marker,
):

    assert str(foreign_document_id) not in output

    assert foreign_filename not in output

    assert foreign_marker not in output


def test_cli_ask_rejects_foreign_document(
    workspace_data,
    capsys,
):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_b_id,
            "workspace_b.pdf",
            "BETA-942",
        ),
        (
            data.workspace_b_id,
            data.document_a_id,
            "workspace_a.pdf",
            "ALPHA-731",
        ),
    ]

    for (
        workspace_id,
        foreign_document_id,
        foreign_filename,
        foreign_marker,
    ) in cases:
        exit_code = execute_cli_command(
            [
                "ask",
                "What is the authorization code?",
                "--workspace-id",
                str(workspace_id),
                "--document-id",
                str(foreign_document_id),
            ]
        )

        captured = capsys.readouterr()

        output = captured.out + captured.err

        assert exit_code == 1

        assert "Resource error:" in output

        assert "Document not found in workspace" in output

        assert_no_foreign_cli_content(
            output,
            foreign_document_id=foreign_document_id,
            foreign_filename=foreign_filename,
            foreign_marker=foreign_marker,
        )


def test_cli_chat_rejects_foreign_document(
    workspace_data,
    capsys,
):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_b_id,
            "workspace_b.pdf",
            "BETA-942",
        ),
        (
            data.workspace_b_id,
            data.document_a_id,
            "workspace_a.pdf",
            "ALPHA-731",
        ),
    ]

    for (
        workspace_id,
        foreign_document_id,
        foreign_filename,
        foreign_marker,
    ) in cases:
        # A rejected document must not start
        # the interactive chat loop.

        with patch(
            "builtins.input",
            side_effect=AssertionError("Unexpected interactive chat input"),
        ) as user_input:
            exit_code = execute_cli_command(
                [
                    "chat",
                    "--workspace-id",
                    str(workspace_id),
                    "--document-id",
                    str(foreign_document_id),
                ]
            )

            user_input.assert_not_called()

        captured = capsys.readouterr()

        output = captured.out + captured.err

        assert exit_code == 1

        assert "Resource error:" in output

        assert "Document not found in workspace" in output

        assert_no_foreign_cli_content(
            output,
            foreign_document_id=foreign_document_id,
            foreign_filename=foreign_filename,
            foreign_marker=foreign_marker,
        )


def test_cli_documents_workspace_isolation(
    workspace_data,
    capsys,
):

    data = workspace_data

    cases = [
        (
            data.workspace_a_id,
            data.document_a_id,
            "workspace_a.pdf",
            data.document_b_id,
            "workspace_b.pdf",
            "BETA-942",
        ),
        (
            data.workspace_b_id,
            data.document_b_id,
            "workspace_b.pdf",
            data.document_a_id,
            "workspace_a.pdf",
            "ALPHA-731",
        ),
    ]

    for (
        workspace_id,
        document_id,
        filename,
        foreign_document_id,
        foreign_filename,
        foreign_marker,
    ) in cases:
        exit_code = execute_cli_command(
            [
                "documents",
                "--workspace-id",
                str(workspace_id),
            ]
        )

        captured = capsys.readouterr()

        output = captured.out + captured.err

        assert exit_code == 0

        assert str(document_id) in output

        assert filename in output

        assert_no_foreign_cli_content(
            output,
            foreign_document_id=foreign_document_id,
            foreign_filename=foreign_filename,
            foreign_marker=foreign_marker,
        )


def test_cli_documents_nonexistent_workspace(
    workspace_data,
    capsys,
):

    data = workspace_data

    exit_code = execute_cli_command(
        [
            "documents",
            "--workspace-id",
            str(uuid4()),
        ]
    )

    captured = capsys.readouterr()

    output = captured.out + captured.err

    assert exit_code == 1

    assert "Resource error:" in output

    assert "Workspace not found" in output

    assert_no_foreign_cli_content(
        output,
        foreign_document_id=data.document_a_id,
        foreign_filename="workspace_a.pdf",
        foreign_marker="ALPHA-731",
    )

    assert_no_foreign_cli_content(
        output,
        foreign_document_id=data.document_b_id,
        foreign_filename="workspace_b.pdf",
        foreign_marker="BETA-942",
    )


def test_cli_requires_workspace_id(capsys):

    document_id = str(uuid4())

    commands = [
        [
            "ingest",
            "sample.pdf",
        ],
        [
            "documents",
        ],
        [
            "ask",
            "What is the authorization code?",
            "--document-id",
            document_id,
        ],
        [
            "chat",
            "--document-id",
            document_id,
        ],
    ]

    for arguments in commands:
        with patch(
            "sys.argv",
            ["rag", *arguments],
        ):
            with patch.object(
                cli,
                "RAGService",
            ) as rag_service:
                with pytest.raises(SystemExit) as error:
                    cli.main()

                assert error.value.code == 2

                rag_service.assert_not_called()

        captured = capsys.readouterr()

        output = captured.out + captured.err

        assert "--workspace-id" in output

        assert "required" in output

    assert engine.pool.checkedout() == 0


def test_cli_rejects_invalid_workspace_uuid(capsys):

    document_id = str(uuid4())

    commands = [
        [
            "ingest",
            "sample.pdf",
        ],
        [
            "documents",
        ],
        [
            "ask",
            "What is the authorization code?",
            "--document-id",
            document_id,
        ],
        [
            "chat",
            "--document-id",
            document_id,
        ],
    ]

    for arguments in commands:
        arguments = [
            *arguments,
            "--workspace-id",
            "not-a-valid-uuid",
        ]

        with patch(
            "sys.argv",
            ["rag", *arguments],
        ):
            with patch.object(
                cli,
                "RAGService",
            ) as rag_service:
                with pytest.raises(SystemExit) as error:
                    cli.main()

                assert error.value.code == 2

                rag_service.assert_not_called()

        captured = capsys.readouterr()

        output = captured.out + captured.err

        assert "--workspace-id" in output

        assert "error:" in output.lower()

    assert engine.pool.checkedout() == 0
