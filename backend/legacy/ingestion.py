import hashlib
from pathlib import Path

import numpy as np
import pymupdf

from .database import get_connection

from .rag import (
    load_or_create_embeddings,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
)


def calculate_file_hash(file_path):

    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def find_existing_document(file_hash):

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, filename
                FROM documents
                WHERE file_hash = %s;
            """,
                (file_hash,),
            )

            return cursor.fetchone()


def ingest_document(file_path):

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    file_hash = calculate_file_hash(file_path)

    print("Document:", file_path.name)
    print("File hash:", file_hash)

    existing = find_existing_document(file_hash)

    if existing:
        document_id, filename = existing

        print("Document already exists:", filename)
        print("Document ID:", document_id)
        print("Ingestion: SKIPPED")

        return document_id

    with pymupdf.open(file_path) as document:
        total_pages = len(document)

    chunks = load_or_create_embeddings(
        file_path, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    if not chunks:
        raise ValueError("No chunks available")

    print("Total pages:", total_pages)
    print("Total chunks:", len(chunks))

    # Validate embeddings before database insertion.
    chunk_rows = []

    for chunk in chunks:
        embedding = np.asarray(chunk["embedding"], dtype=np.float32)

        if embedding.shape != (EMBEDDING_DIMENSIONS,):
            raise ValueError("Invalid embedding dimensions")

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Embedding contains invalid values")

        if not np.any(embedding):
            raise ValueError("Zero embedding detected")

        chunk_rows.append(
            (chunk["page"], chunk["chunk_index"], chunk["text"], embedding)
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO documents (
                    filename,
                    file_hash,
                    total_pages,
                    chunk_size,
                    chunk_overlap,
                    embedding_model
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (file_hash) DO NOTHING
                RETURNING id;
            """,
                (
                    file_path.name,
                    file_hash,
                    total_pages,
                    CHUNK_SIZE,
                    CHUNK_OVERLAP,
                    EMBEDDING_MODEL,
                ),
            )

            result = cursor.fetchone()

            if result is None:
                cursor.execute(
                    """
                    SELECT id
                    FROM documents
                    WHERE file_hash = %s;
                """,
                    (file_hash,),
                )

                document_id = cursor.fetchone()[0]

                print("Document already ingested")
                print("Ingestion: SKIPPED")

                return document_id

            document_id = result[0]

            rows = [(document_id, *row) for row in chunk_rows]

            cursor.executemany(
                """
                INSERT INTO chunks (
                    document_id,
                    page_number,
                    chunk_index,
                    content,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s);
            """,
                rows,
            )

    print("\nDocument ingestion successful")
    print("Document ID:", document_id)
    print("Chunks inserted:", len(chunks))
    print("Embedding dimensions:", EMBEDDING_DIMENSIONS)
    print("Transaction: COMMITTED")

    return document_id


if __name__ == "__main__":
    file_path = Path(__file__).resolve().parents[1] / "data" / "sample.pdf"

    ingest_document(file_path)
