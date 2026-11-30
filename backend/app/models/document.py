from datetime import datetime
from uuid import UUID
from typing import TYPE_CHECKING

from sqlalchemy import Text, Integer, DateTime, CheckConstraint, UniqueConstraint, text

from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


if TYPE_CHECKING:
    from app.models.chunk import Chunk


class Document(Base):
    __tablename__ = "documents"

    __table_args__ = (
        UniqueConstraint("file_hash", name="documents_file_hash_key"),
        CheckConstraint("total_pages > 0", name="documents_total_pages_check"),
        CheckConstraint("chunk_size > 0", name="documents_chunk_size_check"),
        CheckConstraint(
            "chunk_overlap >= 0 AND chunk_overlap < chunk_size", name="documents_check"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )

    filename: Mapped[str] = mapped_column(Text, nullable=False)

    file_hash: Mapped[str] = mapped_column(Text, nullable=False)

    total_pages: Mapped[int] = mapped_column(Integer, nullable=False)

    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False)

    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False)

    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        "Chunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
