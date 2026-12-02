import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import UUID

from app.core.config import settings
from app.core.exceptions import NotFoundError

from app.db.session import SessionLocal

from app.repositories.document_repository import DocumentRepository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.workspace_repository import WorkspaceRepository

from app.services.document_parser import DocumentParser
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService


def generate_embedded_chunks(chunks: list[dict]) -> list[dict]:

    with EmbeddingService() as service:
        return service.embed_chunks(chunks)


@dataclass
class IngestionResult:
    workspace_id: UUID

    document_id: UUID

    filename: str

    total_pages: int

    total_chunks: int

    already_exists: bool


class IngestionService:
    def __init__(self, embedding_generator: Callable | None = None):

        self.parser = DocumentParser()

        self.chunking_service = ChunkingService()

        self.embedding_generator = (
            embedding_generator
            if embedding_generator is not None
            else generate_embedded_chunks
        )

    @staticmethod
    def calculate_file_hash(file_path: Path) -> str:

        sha256 = hashlib.sha256()

        with file_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(block)

        return sha256.hexdigest()

    def find_existing_document(
        self, file_hash: str, *, workspace_id: UUID
    ) -> IngestionResult | None:

        with SessionLocal() as session:
            workspaces = WorkspaceRepository(session)

            if workspaces.get_by_id(workspace_id) is None:
                raise NotFoundError("Workspace not found")

            documents = DocumentRepository(session)

            chunks = ChunkRepository(session)

            document = documents.get_by_file_hash(file_hash, workspace_id=workspace_id)

            if document is None:
                return None

            return IngestionResult(
                workspace_id=workspace_id,
                document_id=document.id,
                filename=document.filename,
                total_pages=document.total_pages,
                total_chunks=chunks.count_by_document(
                    document.id,
                    workspace_id=workspace_id,
                ),
                already_exists=True,
            )

    def ingest_document(
        self, file_path: str | Path, *, workspace_id: UUID
    ) -> IngestionResult:

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.suffix.lower() not in self.parser.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        # Step 1: Calculate document identity.

        file_hash = self.calculate_file_hash(file_path)

        # Step 2: Check for duplicate ingestion.

        existing = self.find_existing_document(file_hash, workspace_id=workspace_id)

        if existing is not None:
            print("Document already exists")

            return existing

        # Step 3: Parse the document.

        print("Parsing document...")

        parsed = self.parser.parse(file_path)

        # Step 4: Generate document chunks.

        print("Generating chunks...")

        chunks = self.chunking_service.chunk_documents(parsed.pages)

        print("Generated chunks:", len(chunks))

        # Step 5: Generate embeddings outside
        # the database write transaction.

        print("Generating embeddings...")

        embedded_chunks = self.embedding_generator(chunks)

        if not embedded_chunks:
            raise ValueError("No embedded chunks generated")

        if len(embedded_chunks) != len(chunks):
            raise ValueError("Embedding count mismatch")

        # Step 6: Persist document and chunks
        # in one atomic transaction.

        print("Persisting document and chunks...")

        with SessionLocal.begin() as session:
            workspaces = WorkspaceRepository(session)

            workspace = workspaces.get_by_id_for_update(workspace_id)

            if workspace is None:
                raise NotFoundError("Workspace not found")

            documents = DocumentRepository(session)

            chunk_repository = ChunkRepository(session)

            document_id = documents.create_if_absent(
                workspace_id=workspace_id,
                filename=parsed.filename,
                file_hash=file_hash,
                total_pages=parsed.total_pages,
                chunk_size=self.chunking_service.chunk_size,
                chunk_overlap=self.chunking_service.chunk_overlap,
                embedding_model=settings.embedding_model,
            )

            # Another worker may have inserted
            # the same document into this workspace
            # while embeddings were being generated.

            if document_id is None:
                document = documents.get_by_file_hash(
                    file_hash, workspace_id=workspace_id
                )

                if document is None:
                    raise RuntimeError("Conflicting document could not be retrieved")

                return IngestionResult(
                    workspace_id=workspace_id,
                    document_id=document.id,
                    filename=document.filename,
                    total_pages=document.total_pages,
                    total_chunks=chunk_repository.count_by_document(
                        document.id,
                        workspace_id=workspace_id,
                    ),
                    already_exists=True,
                )

            inserted_count = chunk_repository.bulk_create(
                document_id,
                embedded_chunks,
                workspace_id=workspace_id,
            )

            if inserted_count != len(chunks):
                raise RuntimeError("Inserted chunk count mismatch")

            result = IngestionResult(
                workspace_id=workspace_id,
                document_id=document_id,
                filename=parsed.filename,
                total_pages=parsed.total_pages,
                total_chunks=inserted_count,
                already_exists=False,
            )

        # Transaction has committed successfully.

        print("Document ingestion committed")

        return result
