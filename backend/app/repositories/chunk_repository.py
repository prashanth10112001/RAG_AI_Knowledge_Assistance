from uuid import UUID

import numpy as np

from sqlalchemy import select, insert, delete, func

from sqlalchemy.orm import Session

from app.core.config import settings

from app.models import Chunk


class ChunkRepository:
    def __init__(self, session: Session):

        self.session = session

    def get_by_id(self, chunk_id: int) -> Chunk | None:

        return self.session.get(Chunk, chunk_id)

    def list_by_document(
        self, document_id: UUID, limit: int = 100, offset: int = 0
    ) -> list[Chunk]:

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")

        if offset < 0:
            raise ValueError("offset cannot be negative")

        statement = (
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.page_number, Chunk.chunk_index)
            .limit(limit)
            .offset(offset)
        )

        return list(self.session.scalars(statement).all())

    def count_by_document(self, document_id: UUID) -> int:

        statement = (
            select(func.count())
            .select_from(Chunk)
            .where(Chunk.document_id == document_id)
        )

        return self.session.execute(statement).scalar_one()

    def count_chunks(self) -> int:

        statement = select(func.count()).select_from(Chunk)

        return self.session.execute(statement).scalar_one()

    def validate_embedding(self, embedding) -> np.ndarray:

        vector = np.asarray(embedding, dtype=np.float32)

        if vector.shape != (settings.embedding_dimensions,):
            raise ValueError(
                "Invalid embedding dimensions: "
                f"expected "
                f"{settings.embedding_dimensions}, "
                f"received {vector.shape}"
            )

        if not np.all(np.isfinite(vector)):
            raise ValueError("Embedding contains non-finite values")

        if not np.any(vector):
            raise ValueError("Zero embedding detected")

        return vector

    def bulk_create(self, document_id: UUID, chunks: list[dict]) -> int:

        if not chunks:
            raise ValueError("Cannot insert an empty chunk list")

        rows = []

        seen_chunks = set()

        for chunk in chunks:
            page_number = chunk["page"]

            chunk_index = chunk["chunk_index"]

            content = chunk["text"]

            if type(page_number) is not int or page_number <= 0:
                raise ValueError("Page number must be a positive integer")

            if type(chunk_index) is not int or chunk_index < 0:
                raise ValueError("Chunk index must be a non-negative integer")

            if not isinstance(content, str) or not content.strip():
                raise ValueError("Chunk content cannot be empty")

            chunk_identity = (page_number, chunk_index)

            if chunk_identity in seen_chunks:
                raise ValueError(f"Duplicate chunk identity: {chunk_identity}")

            seen_chunks.add(chunk_identity)

            embedding = self.validate_embedding(chunk["embedding"])

            rows.append(
                {
                    "document_id": document_id,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "content": content,
                    "embedding": embedding.tolist(),
                }
            )

        self.session.execute(insert(Chunk), rows)

        return len(rows)

    def delete_by_document(self, document_id: UUID) -> int:

        statement = delete(Chunk).where(Chunk.document_id == document_id)

        result = self.session.execute(statement)

        return result.rowcount
