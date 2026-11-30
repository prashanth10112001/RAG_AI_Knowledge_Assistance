from datetime import datetime
from uuid import UUID
from typing import TYPE_CHECKING

import numpy as np

from sqlalchemy import (
    BigInteger,
    Integer,
    Text,
    DateTime,
    ForeignKey,
    Identity,
    Computed,
    CheckConstraint,
    UniqueConstraint,
    Index,
    text,
)

from sqlalchemy.dialects.postgresql import UUID as PG_UUID, TSVECTOR

from sqlalchemy.orm import Mapped, mapped_column, relationship

from pgvector.sqlalchemy import Vector

from app.db.base import Base


if TYPE_CHECKING:
    from app.models.document import Document


class Chunk(Base):
    __tablename__ = "chunks"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "page_number",
            "chunk_index",
            name="chunks_document_id_page_number_chunk_index_key",
        ),
        CheckConstraint("page_number > 0", name="chunks_page_number_check"),
        CheckConstraint("chunk_index >= 0", name="chunks_chunk_index_check"),
        CheckConstraint("length(trim(content)) > 0", name="chunks_content_check"),
        Index(
            "idx_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
        Index("idx_chunks_search_vector", "search_vector", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)

    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", name="chunks_document_id_fkey", ondelete="CASCADE"),
        nullable=False,
    )

    page_number: Mapped[int] = mapped_column(Integer, nullable=False)

    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)

    embedding: Mapped[np.ndarray] = mapped_column(Vector(768), nullable=False)

    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', content)", persisted=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    document: Mapped["Document"] = relationship("Document", back_populates="chunks")
