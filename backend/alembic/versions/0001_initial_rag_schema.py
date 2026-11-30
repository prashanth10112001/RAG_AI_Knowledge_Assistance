"""Initial RAG schema.

Revision ID: 0001
Revises:
"""

from alembic import op

import sqlalchemy as sa

from sqlalchemy.dialects import postgresql

from pgvector.sqlalchemy import Vector


revision = "0001"

down_revision = None

branch_labels = None

depends_on = None


def upgrade():

    # Enable vector support before creating tables.

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # Documents table.

    op.create_table(
        "documents",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("file_hash", sa.Text(), nullable=False),
        sa.Column("total_pages", sa.Integer(), nullable=False),
        sa.Column("chunk_size", sa.Integer(), nullable=False),
        sa.Column("chunk_overlap", sa.Integer(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="documents_pkey"),
        sa.UniqueConstraint("file_hash", name="documents_file_hash_key"),
        sa.CheckConstraint("total_pages > 0", name="documents_total_pages_check"),
        sa.CheckConstraint("chunk_size > 0", name="documents_chunk_size_check"),
        sa.CheckConstraint(
            "chunk_overlap >= 0 AND chunk_overlap < chunk_size", name="documents_check"
        ),
    )

    # Chunks table.

    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', content)", persisted=True),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint("id", name="chunks_pkey"),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="chunks_document_id_fkey",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "document_id",
            "page_number",
            "chunk_index",
            name="chunks_document_id_page_number_chunk_index_key",
        ),
        sa.CheckConstraint("page_number > 0", name="chunks_page_number_check"),
        sa.CheckConstraint("chunk_index >= 0", name="chunks_chunk_index_check"),
        sa.CheckConstraint("length(trim(content)) > 0", name="chunks_content_check"),
    )

    # HNSW vector index.

    op.create_index(
        "idx_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
    )

    # GIN full-text search index.

    op.create_index(
        "idx_chunks_search_vector", "chunks", ["search_vector"], postgresql_using="gin"
    )


def downgrade():

    op.drop_index("idx_chunks_search_vector", table_name="chunks")

    op.drop_index("idx_chunks_embedding_hnsw", table_name="chunks")

    op.drop_table("chunks")

    op.drop_table("documents")

    # Preserve the vector extension because other
    # database objects might depend on it.
