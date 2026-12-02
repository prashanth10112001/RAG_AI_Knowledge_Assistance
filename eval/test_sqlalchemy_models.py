import argparse

from uuid import UUID

import sys

from pathlib import Path

import numpy as np

from sqlalchemy import select, func, inspect


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.db.base import Base

from app.db.session import engine, SessionLocal

from app.models import (
    Document,
    Chunk,
    User,
    RefreshSession,
    Workspace,
    WorkspaceMember,
)

from app.core.config import settings


def test_metadata():

    print("\n1. ORM metadata")

    tables = sorted(Base.metadata.tables.keys())

    print("Registered tables:", tables)

    assert tables == [
        "chunks",
        "documents",
        "refresh_sessions",
        "users",
        "workspace_members",
        "workspaces",
    ]

    for table in Base.metadata.sorted_tables:
        print(f"\nTable: {table.name}")

        for column in table.columns:
            print(f"  {column.name}: {column.type}")

    print("\nORM metadata: PASSED")


def test_document(*, workspace_id: UUID):

    print("\n2. Document ORM retrieval")

    with SessionLocal() as session:
        document = session.scalars(
            select(Document).where(Document.workspace_id == workspace_id)
        ).one()

        print("Workspace ID:", document.workspace_id)
        print("Document ID:", document.id)
        print("Filename:", document.filename)
        print("Total pages:", document.total_pages)
        print("Chunk size:", document.chunk_size)
        print("Chunk overlap:", document.chunk_overlap)
        print("Embedding model:", document.embedding_model)

        assert document.workspace_id == workspace_id

        assert document.filename == "sample.pdf"

        assert document.total_pages == 11

        assert document.chunk_size == 500

        assert document.chunk_overlap == 100

    print("Document retrieval: PASSED")


def test_relationships(*, workspace_id: UUID):

    print("\n3. ORM relationships")

    with SessionLocal() as session:
        workspace = session.get(
            Workspace,
            workspace_id,
        )

        assert workspace is not None

        document = session.scalars(
            select(Document).where(Document.workspace_id == workspace_id)
        ).one()

        chunks = document.chunks

        print("Workspace:", workspace.name)

        print("Document:", document.filename)

        print("Associated chunks:", len(chunks))

        assert document.workspace_id == workspace.id

        assert len(chunks) == 86

        first_chunk = chunks[0]

        print(
            "Parent document:",
            first_chunk.document.filename,
        )

        assert first_chunk.document_id == document.id

        assert first_chunk.document.id == document.id

        assert first_chunk.document.workspace_id == workspace_id

    print("ORM relationships: PASSED")


def test_chunk_mapping(*, workspace_id: UUID):

    print("\n4. Chunk ORM mapping")

    with SessionLocal() as session:
        chunk = session.scalars(
            select(Chunk)
            .join(
                Document,
                Chunk.document_id == Document.id,
            )
            .where(Document.workspace_id == workspace_id)
            .order_by(Chunk.id)
            .limit(1)
        ).one()

        assert chunk.document.workspace_id == workspace_id

        embedding = (
            chunk.embedding.to_numpy()
            if hasattr(chunk.embedding, "to_numpy")
            else np.asarray(chunk.embedding, dtype=np.float32)
        )

        print("Chunk ID:", chunk.id)
        print("Page:", chunk.page_number)
        print("Chunk index:", chunk.chunk_index)

        print("Embedding type:", type(chunk.embedding))

        print("Embedding shape:", embedding.shape)

        print("Content:", chunk.content[:150])

        print("Search vector:", str(chunk.search_vector)[:150])

        assert embedding.shape == (settings.embedding_dimensions,)

        assert np.all(np.isfinite(embedding))

        assert chunk.content.strip()

        assert chunk.search_vector is not None

    print("Chunk mapping: PASSED")


def test_vector_search(*, workspace_id: UUID):

    print("\n5. ORM vector search")

    with SessionLocal() as session:
        source = session.scalars(
            select(Chunk)
            .join(
                Document,
                Chunk.document_id == Document.id,
            )
            .where(Document.workspace_id == workspace_id)
            .order_by(Chunk.id)
            .limit(1)
        ).one()

        query_vector = (
            source.embedding.to_numpy()
            if hasattr(source.embedding, "to_numpy")
            else np.asarray(
                source.embedding,
                dtype=np.float32,
            )
        )

        distance = Chunk.embedding.cosine_distance(query_vector)

        statement = (
            select(
                Chunk.id,
                Chunk.document_id,
                Document.workspace_id,
                Chunk.page_number,
                Chunk.chunk_index,
                (1 - distance).label("score"),
            )
            .join(
                Document,
                Chunk.document_id == Document.id,
            )
            .where(Document.workspace_id == workspace_id)
            .order_by(distance)
            .limit(5)
        )

        results = session.execute(statement).all()

        for rank, row in enumerate(results, start=1):
            print(
                f"Rank {rank}: "
                f"Chunk {row.id} "
                f"| Page {row.page_number} "
                f"| Score {row.score:.6f}"
            )

        assert len(results) == 5

        assert all(row.workspace_id == workspace_id for row in results)

        assert abs(results[0].score - 1.0) < 1e-6

        assert any(row.id == source.id for row in results)

    print("ORM vector search: PASSED")


def test_schema():

    print("\n6. Existing schema verification")

    inspector = inspect(engine)

    for model in [
        User,
        RefreshSession,
        Workspace,
        WorkspaceMember,
        Document,
        Chunk,
    ]:
        table = model.__table__

        database_columns = inspector.get_columns(table.name)

        actual_columns = {column["name"] for column in database_columns}

        model_columns = {column.name for column in table.columns}

        assert actual_columns == model_columns

        for column in database_columns:
            model_column = table.c[column["name"]]

            assert column["nullable"] == model_column.nullable, (
                f"Nullability mismatch: {table.name}.{column['name']}"
            )

        print(f"{table.name}: Columns and nullability match")

        print("\nCheck constraints:")

        for constraint in inspector.get_check_constraints(table.name):
            print(constraint["name"], constraint["sqltext"])

        print("\nUnique constraints:")

        for constraint in inspector.get_unique_constraints(table.name):
            print(constraint["name"], constraint["column_names"])

    indexes = inspector.get_indexes("chunks")

    index_names = {index["name"] for index in indexes}

    print("\nChunk indexes:")

    for index in indexes:
        print(index["name"])

    assert "idx_chunks_embedding_hnsw" in index_names

    assert "idx_chunks_search_vector" in index_names

    foreign_keys = inspector.get_foreign_keys("chunks")

    assert any(
        fk["constrained_columns"] == ["document_id"]
        and fk["referred_table"] == "documents"
        and fk["referred_columns"] == ["id"]
        and fk["options"].get("ondelete") == "CASCADE"
        for fk in foreign_keys
    )

    search_column = next(
        column
        for column in inspector.get_columns("chunks")
        if column["name"] == "search_vector"
    )

    assert search_column["computed"]["persisted"]

    print("Generated search vector: VERIFIED")

    print("Foreign key cascade: VERIFIED")

    print("\nDocument workspace ownership")

    document_columns = inspector.get_columns("documents")

    workspace_column = next(
        column for column in document_columns if column["name"] == "workspace_id"
    )

    assert workspace_column["nullable"] is False

    print("Mandatory workspace ownership: VERIFIED")

    document_foreign_keys = inspector.get_foreign_keys("documents")

    assert any(
        fk["constrained_columns"] == ["workspace_id"]
        and fk["referred_table"] == "workspaces"
        and fk["referred_columns"] == ["id"]
        and fk["options"].get("ondelete") == "CASCADE"
        for fk in document_foreign_keys
    )

    print("Workspace foreign key cascade: VERIFIED")

    document_constraints = inspector.get_unique_constraints("documents")

    assert any(
        constraint["name"] == "uq_documents_workspace_file_hash"
        and constraint["column_names"] == ["workspace_id", "file_hash"]
        for constraint in document_constraints
    )

    assert not any(
        constraint["column_names"] == ["file_hash"]
        for constraint in document_constraints
    )

    print("Workspace-scoped deduplication: VERIFIED")

    document_indexes = inspector.get_indexes("documents")

    assert any(
        index["name"] == "ix_documents_workspace_id"
        and index["column_names"] == ["workspace_id"]
        for index in document_indexes
    )

    print("Workspace ownership index: VERIFIED")

    print("Existing schema: PASSED")


def test_data_integrity(*, workspace_id: UUID):

    print("\n7. Data integrity")

    with SessionLocal() as session:
        workspace = session.get(
            Workspace,
            workspace_id,
        )

        assert workspace is not None

        document_count = session.scalar(
            select(func.count(Document.id)).where(Document.workspace_id == workspace_id)
        )

        chunk_count = session.scalar(
            select(func.count(Chunk.id))
            .join(
                Document,
                Chunk.document_id == Document.id,
            )
            .where(Document.workspace_id == workspace_id)
        )

        print("Workspace ID:", workspace_id)

        print("Documents:", document_count)

        print("Chunks:", chunk_count)

        assert document_count == 1

        assert chunk_count == 86

    assert engine.pool.checkedout() == 0

    print("Data integrity: PASSED")


def main():

    parser = argparse.ArgumentParser(
        description="Workspace-scoped ORM model regression"
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the original research workspace",
    )

    args = parser.parse_args()

    workspace_id = args.workspace_id

    test_metadata()

    test_document(
        workspace_id=workspace_id,
    )

    test_relationships(
        workspace_id=workspace_id,
    )

    test_chunk_mapping(
        workspace_id=workspace_id,
    )

    test_vector_search(
        workspace_id=workspace_id,
    )

    test_schema()

    test_data_integrity(
        workspace_id=workspace_id,
    )

    print("\n" + "=" * 60)

    print("ALL ORM MODEL TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
