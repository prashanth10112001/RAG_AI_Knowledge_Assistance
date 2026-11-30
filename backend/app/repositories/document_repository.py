from uuid import UUID

from sqlalchemy import select, func

from sqlalchemy.dialects.postgresql import insert

from sqlalchemy.orm import Session

from app.models import Document


class DocumentRepository:
    def __init__(self, session: Session):

        self.session = session

    def get_by_id(self, document_id: UUID) -> Document | None:

        return self.session.get(Document, document_id)

    def get_by_file_hash(self, file_hash: str) -> Document | None:

        statement = select(Document).where(Document.file_hash == file_hash)

        return self.session.scalars(statement).one_or_none()

    def list_documents(self, limit: int = 100, offset: int = 0) -> list[Document]:

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")

        if offset < 0:
            raise ValueError("offset cannot be negative")

        statement = (
            select(Document)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )

        return list(self.session.scalars(statement).all())

    def count_documents(self) -> int:

        statement = select(func.count()).select_from(Document)

        return self.session.execute(statement).scalar_one()

    def create(
        self,
        *,
        filename: str,
        file_hash: str,
        total_pages: int,
        chunk_size: int,
        chunk_overlap: int,
        embedding_model: str,
    ) -> Document:

        document = Document(
            filename=filename,
            file_hash=file_hash,
            total_pages=total_pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
        )

        self.session.add(document)

        self.session.flush()

        return document

    def create_if_absent(
        self,
        *,
        filename: str,
        file_hash: str,
        total_pages: int,
        chunk_size: int,
        chunk_overlap: int,
        embedding_model: str,
    ) -> UUID | None:

        statement = (
            insert(Document)
            .values(
                filename=filename,
                file_hash=file_hash,
                total_pages=total_pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embedding_model=embedding_model,
            )
            .on_conflict_do_nothing(index_elements=[Document.file_hash])
            .returning(Document.id)
        )

        return self.session.execute(statement).scalar_one_or_none()

    def delete(self, document_id: UUID) -> bool:

        document = self.get_by_id(document_id)

        if document is None:
            return False

        self.session.delete(document)

        self.session.flush()

        return True
