import argparse

from uuid import UUID

import sys

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository

from app.repositories.workspace_repository import WorkspaceRepository


from app.repositories.chunk_repository import ChunkRepository

from app.services.document_parser import DocumentParser

from app.services.chunking_service import ChunkingService

from legacy.rag import extract_text, chunk_documents


PDF_PATH = ROOT_DIR / "backend" / "data" / "sample.pdf"


def test_configuration():

    print("\n1. Chunking configuration")

    service = ChunkingService()

    print("Chunk size:", service.chunk_size)

    print("Chunk overlap:", service.chunk_overlap)

    assert service.chunk_size == 500

    assert service.chunk_overlap == 100

    print("Configuration: PASSED")


def test_chunking():

    print("\n2. Modular document chunking")

    parser = DocumentParser()

    service = ChunkingService()

    parsed = parser.parse(PDF_PATH)

    chunks = service.chunk_documents(parsed.pages)

    print("Total pages:", parsed.total_pages)

    print("Total chunks:", len(chunks))

    assert len(chunks) == 86

    lengths = [len(chunk["text"]) for chunk in chunks]

    print("Minimum chunk length:", min(lengths))

    print("Maximum chunk length:", max(lengths))

    print("Average chunk length:", round(sum(lengths) / len(lengths), 2))

    assert all(chunk["text"].strip() for chunk in chunks)

    assert max(lengths) <= service.chunk_size

    print("Document chunking: PASSED")

    return chunks


def test_original_parity(new_chunks):

    print("\n3. Original chunking parity")

    original_pages = extract_text(PDF_PATH)

    original_chunks = chunk_documents(original_pages)

    assert len(original_chunks) == len(new_chunks)

    for old, new in zip(original_chunks, new_chunks):
        assert old == new, (
            f"Chunk mismatch on page {new['page']}, index {new['chunk_index']}"
        )

    print("Exactly matching chunks:", len(new_chunks))

    print("Original chunking parity: PASSED")


def test_database_parity(
    new_chunks,
    *,
    workspace_id: UUID,
):

    print("\n4. Persisted database chunk parity")

    with SessionLocal() as session:
        workspaces = WorkspaceRepository(session)

        assert workspaces.get_by_id(workspace_id) is not None

        documents = DocumentRepository(session)

        repository = ChunkRepository(session)

        records = documents.list_documents(
            workspace_id=workspace_id,
        )

        assert len(records) == 1

        document = records[0]

        assert document.filename == "sample.pdf"

        stored_chunks = repository.list_by_document(
            document.id,
            workspace_id=workspace_id,
            limit=100,
        )

        assert len(stored_chunks) == len(new_chunks)

        for stored, new in zip(stored_chunks, new_chunks):
            assert stored.page_number == new["page"]

            assert stored.chunk_index == new["chunk_index"]

            assert stored.content == new["text"], (
                f"Database content mismatch: chunk {stored.id}"
            )

            assert document.filename == new["filename"]

        print("Matching persisted chunks:", len(stored_chunks))

    print("Database chunk parity: PASSED")


def test_chunk_metadata(chunks):

    print("\n5. Chunk metadata and page distribution")

    page_counts = Counter(chunk["page"] for chunk in chunks)

    for page, count in sorted(page_counts.items()):
        page_chunks = [chunk for chunk in chunks if chunk["page"] == page]

        indexes = [chunk["chunk_index"] for chunk in page_chunks]

        assert indexes == list(range(count))

        assert all(chunk["filename"] == "sample.pdf" for chunk in page_chunks)

        print(f"Page {page}: {count} chunks")

    assert sorted(page_counts) == list(range(1, 12))

    print("Chunk metadata: PASSED")


def test_custom_configuration():

    print("\n6. Custom chunking configuration")

    parser = DocumentParser()

    parsed = parser.parse(PDF_PATH)

    service = ChunkingService(chunk_size=800, chunk_overlap=100)

    chunks = service.chunk_documents(parsed.pages)

    print("Custom chunk size:", service.chunk_size)

    print("Generated chunks:", len(chunks))

    original_chunks = chunk_documents(parsed.pages, chunk_size=800, chunk_overlap=100)

    assert chunks == original_chunks

    assert len(chunks) == 51

    assert settings.chunk_size == 500

    print("Custom configuration: PASSED")


def expect_value_error(operation, name):

    try:
        operation()

    except ValueError as error:
        print(f"{name}: PASSED")

        print("Rejected:", error)

    else:
        raise AssertionError(f"{name} should have failed")


def test_validation():

    print("\n7. Input validation")

    expect_value_error(lambda: ChunkingService(chunk_size=0), "Invalid chunk size")

    expect_value_error(
        lambda: ChunkingService(chunk_size=500, chunk_overlap=500),
        "Invalid chunk overlap",
    )

    expect_value_error(
        lambda: ChunkingService(chunk_overlap=-1), "Negative chunk overlap"
    )

    service = ChunkingService()

    expect_value_error(lambda: service.chunk_documents([]), "Empty page list")

    expect_value_error(
        lambda: service.chunk_documents(
            [{"filename": "empty.pdf", "page": 1, "text": "   "}]
        ),
        "Empty chunk generation",
    )

    print("Input validation: PASSED")


def test_page_boundary_preservation():

    print("\n8. Page boundary preservation")

    service = ChunkingService()

    pages = [
        {"filename": "test.pdf", "page": 1, "text": "First page content."},
        {"filename": "test.pdf", "page": 3, "text": "Third page content."},
    ]

    chunks = service.chunk_documents(pages)

    assert len(chunks) == 2

    assert [chunk["page"] for chunk in chunks] == [1, 3]

    assert [chunk["chunk_index"] for chunk in chunks] == [0, 0]

    print("Original page numbers: [1, 3]")

    print("Chunk indexes: [0, 0]")

    print("Page boundary preservation: PASSED")


def main():

    parser = argparse.ArgumentParser(
        description="Workspace-scoped chunking service regression"
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the original research workspace",
    )

    args = parser.parse_args()

    workspace_id = args.workspace_id

    test_configuration()

    chunks = test_chunking()

    test_original_parity(chunks)

    test_database_parity(
        chunks,
        workspace_id=workspace_id,
    )

    test_chunk_metadata(chunks)

    test_custom_configuration()

    test_validation()

    test_page_boundary_preservation()

    assert engine.pool.checkedout() == 0

    print("\n" + "=" * 60)

    print("ALL CHUNKING SERVICE TESTS PASSED")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
