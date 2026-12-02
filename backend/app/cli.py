import argparse
import sys
import time

from pathlib import Path
from uuid import UUID

from app.core.config import settings
from app.core.constants import REFUSAL_MESSAGE

from app.db.session import engine, SessionLocal

from app.repositories.document_repository import DocumentRepository

from app.repositories.chunk_repository import ChunkRepository

from app.services.ingestion_service import IngestionService

from app.services.rag_service import RAGService

from app.core.exceptions import NotFoundError

from app.repositories.workspace_repository import WorkspaceRepository


def positive_integer(value):

    try:
        number = int(value)

    except ValueError:
        raise argparse.ArgumentTypeError("Value must be an integer")

    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be positive")

    return number


def parse_document_id(value):

    try:
        return UUID(value)

    except ValueError:
        raise argparse.ArgumentTypeError("Invalid document UUID")


def parse_workspace_id(value):

    try:
        return UUID(value)

    except ValueError:
        raise argparse.ArgumentTypeError("Invalid workspace UUID")


def print_answer(answer, citations, latency_ms):

    print("\n" + "=" * 60)

    print("ANSWER")

    print("=" * 60)

    print(answer)

    if citations:
        print("\nSOURCES")

        print("-" * 60)

        for citation in citations:
            print(
                f"[{citation['citation']}] "
                f"{citation['filename']}"
                f" | Page {citation['page']}"
                f" | Chunk {citation['chunk_index']}"
            )

            print(f"Cosine similarity: {citation['score']:.6f}")

            print(citation["text"])

            print("-" * 60)

    elif answer == REFUSAL_MESSAGE:
        print("\nNo supporting sources returned.")

    print(f"\nLatency: {latency_ms:.2f} ms")


def resolve_document(
    document_id: UUID,
    *,
    workspace_id: UUID,
):

    with SessionLocal() as session:
        workspaces = WorkspaceRepository(session)

        if workspaces.get_by_id(workspace_id) is None:
            raise NotFoundError("Workspace not found")

        repository = DocumentRepository(session)

        document = repository.get_by_id(
            document_id,
            workspace_id=workspace_id,
        )

        if document is None:
            raise NotFoundError("Document not found in workspace")

        return document.id, document.filename


def handle_ingest(args):

    file_path = Path(args.file).expanduser().resolve()

    print("File:", file_path)

    print("Workspace ID:", args.workspace_id)

    start = time.perf_counter()

    service = IngestionService()

    result = service.ingest_document(
        file_path,
        workspace_id=args.workspace_id,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    print("\nINGESTION RESULT")

    print("-" * 60)

    print("Workspace ID:", result.workspace_id)

    print("Document ID:", result.document_id)

    print("Filename:", result.filename)

    print("Total pages:", result.total_pages)

    print("Total chunks:", result.total_chunks)

    print("Already exists:", result.already_exists)

    print(f"Latency: {elapsed_ms:.2f} ms")


def handle_documents(args):

    with SessionLocal() as session:
        workspaces = WorkspaceRepository(session)

        workspace = workspaces.get_by_id(args.workspace_id)

        if workspace is None:
            raise NotFoundError("Workspace not found")

        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        total_documents = documents.count_documents(workspace_id=args.workspace_id)

        total_chunks = chunks.count_chunks(
            workspace_id=args.workspace_id,
        )

        records = documents.list_documents(
            workspace_id=args.workspace_id,
            limit=args.limit,
            offset=args.offset,
        )

        print("\nDOCUMENT COLLECTION")

        print("=" * 60)

        print("Workspace:", workspace.name)

        print("Workspace ID:", workspace.id)

        print("Total documents:", total_documents)

        print("Total chunks:", total_chunks)

        print("Documents displayed:", len(records))

        for document in records:
            print("\n" + "-" * 60)

            print("Document ID:", document.id)

            print("Filename:", document.filename)

            print("Pages:", document.total_pages)

            print(
                "Chunks:",
                chunks.count_by_document(
                    document.id,
                    workspace_id=args.workspace_id,
                ),
            )

            print("Embedding model:", document.embedding_model)

            print("Chunk size:", document.chunk_size)

            print("Chunk overlap:", document.chunk_overlap)

            print("Created at:", document.created_at)


def execute_question(service, question, args):

    start = time.perf_counter()

    answer, citations = service.answer_question(
        question,
        top_k=args.top_k,
        document_id=args.document_id,
        document_hint=args.document_hint,
        rewriting_enabled=(settings.query_rewriting_enabled and not args.no_rewrite),
        workspace_id=args.workspace_id,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    print_answer(answer, citations, elapsed_ms)


def handle_ask(args):

    document_id, filename = resolve_document(
        args.document_id,
        workspace_id=args.workspace_id,
    )

    print("Workspace ID:", args.workspace_id)

    print("Document:", filename)

    print("Document ID:", document_id)

    print("Question:", args.question)

    with RAGService() as service:
        execute_question(
            service,
            args.question,
            args,
        )


def handle_chat(args):

    document_id, filename = resolve_document(
        args.document_id,
        workspace_id=args.workspace_id,
    )

    print("\n" + "=" * 60)

    print(settings.app_name)

    print("Interactive RAG session")

    print("=" * 60)

    print("Workspace ID:", args.workspace_id)

    print("Document:", filename)

    print("Document ID:", document_id)

    print("Top-K:", args.top_k)

    print("Query rewriting:", settings.query_rewriting_enabled and not args.no_rewrite)

    print("\nType 'exit' or 'quit' to leave.")

    print("Each question is processed independently.")

    with RAGService() as service:
        while True:
            try:
                question = input("\nQuestion: ").strip()

            except EOFError:
                break

            if question.lower() in {"exit", "quit"}:
                break

            if not question:
                continue

            execute_question(service, question, args)

    print("\nSession closed.")


def add_retrieval_arguments(parser):

    parser.add_argument(
        "--workspace-id",
        type=parse_workspace_id,
        required=True,
        help="UUID of the workspace to search",
    )

    parser.add_argument(
        "--document-id",
        type=parse_document_id,
        required=True,
        help="UUID of the document to search",
    )

    parser.add_argument(
        "--top-k",
        type=positive_integer,
        default=settings.top_k,
        help="Number of retrieved context chunks",
    )

    parser.add_argument(
        "--document-hint",
        default="",
        help="Optional document topic for query rewriting",
    )

    parser.add_argument(
        "--no-rewrite", action="store_true", help="Disable adaptive query rewriting"
    )


def build_parser():

    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description=("AI Knowledge Assistant - Modular RAG CLI"),
    )

    commands = parser.add_subparsers(dest="command", required=True)

    # Ingest a document.

    ingest = commands.add_parser("ingest", help="Ingest a PDF document")

    ingest.add_argument("file", help="Path to the PDF file")

    ingest.add_argument(
        "--workspace-id",
        type=parse_workspace_id,
        required=True,
        help="UUID of the workspace that will own the document",
    )

    ingest.set_defaults(handler=handle_ingest)

    # List stored documents.

    documents = commands.add_parser("documents", help="List stored documents")

    documents.add_argument(
        "--workspace-id",
        type=parse_workspace_id,
        required=True,
        help="UUID of the workspace whose documents will be listed",
    )

    documents.add_argument("--limit", type=positive_integer, default=100)

    documents.add_argument("--offset", type=int, default=0)

    documents.set_defaults(handler=handle_documents)

    # Ask one question.

    ask = commands.add_parser("ask", help="Ask a single question")

    ask.add_argument("question", help="Question to answer")

    add_retrieval_arguments(ask)

    ask.set_defaults(handler=handle_ask)

    # Interactive question-answer session.

    chat = commands.add_parser("chat", help="Start an interactive RAG session")

    add_retrieval_arguments(chat)

    chat.set_defaults(handler=handle_chat)

    return parser


def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    try:
        args.handler(args)

        return 0

    except KeyboardInterrupt:
        print("\nOperation interrupted.")

        return 130

    except NotFoundError as error:
        print(f"\nResource error: {error}", file=sys.stderr)

        return 1

    except ValueError as error:
        print(f"\nInput error: {error}", file=sys.stderr)

        return 2

    except Exception as error:
        print(f"\nOperation failed: {type(error).__name__}", file=sys.stderr)

        return 1

    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
