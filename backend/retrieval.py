import numpy as np

from psycopg.rows import dict_row

from database import get_connection

from rag import generate_query_embedding, EMBEDDING_DIMENSIONS, TOP_K


def vector_search(query_embedding, top_k=TOP_K, document_id=None):

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    query_vector = np.asarray(query_embedding, dtype=np.float32)

    if query_vector.shape != (EMBEDDING_DIMENSIONS,):
        raise ValueError("Invalid query embedding dimensions")

    if not np.all(np.isfinite(query_vector)):
        raise ValueError("Invalid query embedding values")

    if not np.any(query_vector):
        raise ValueError("Zero query embedding detected")

    sql = """
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.filename,
            c.page_number AS page,
            c.chunk_index,
            c.content AS text,
            1 - (c.embedding <=> %s) AS score

        FROM chunks c

        JOIN documents d
            ON c.document_id = d.id

        WHERE TRUE
    """

    params = [query_vector]

    if document_id is not None:
        sql += """
            AND c.document_id = %s
        """

        params.append(document_id)

    sql += """
        ORDER BY c.embedding <=> %s
        LIMIT %s;
    """

    params.extend([query_vector, top_k])

    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(sql, params)

            return cursor.fetchall()


if __name__ == "__main__":
    question = input("Enter your question: ").strip()

    if not question:
        raise ValueError("Question cannot be empty")

    query_embedding = generate_query_embedding(question)

    results = vector_search(query_embedding)

    print("\nDatabase vector search results")
    print("Retrieved chunks:", len(results))

    for rank, chunk in enumerate(results, start=1):
        print("\n" + "-" * 60)

        print("Rank:", rank)
        print("Chunk ID:", chunk["chunk_id"])
        print("Document:", chunk["filename"])
        print("Page:", chunk["page"])
        print("Chunk index:", chunk["chunk_index"])
        print(f"Similarity: {chunk['score']:.4f}")

        print("\nContent:")
        print(chunk["text"])
