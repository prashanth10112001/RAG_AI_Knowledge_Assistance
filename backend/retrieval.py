import numpy as np

from psycopg.rows import dict_row

from database import get_connection

from rag import (
    generate_query_embedding,
    EMBEDDING_DIMENSIONS,
    TOP_K,
    CANDIDATE_K,
    RRF_K,
)

import re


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


def keyword_search(question, top_k=TOP_K, document_id=None):

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    question = question.strip()

    if not question:
        return []

    explicit_search = (
        '"' in question
        or re.search(r"\bOR\b", question, re.IGNORECASE)
        or re.search(r"(^|\s)-\S", question)
    )

    strict_query = """
        SELECT websearch_to_tsquery(
            'english',
            %s
        ) AS query
    """

    relaxed_query = """
        SELECT COALESCE(
            string_agg(
                quote_literal(lexeme),
                ' | ' ORDER BY lexeme
            ),
            ''
        )::tsquery AS query
        FROM unnest(
            tsvector_to_array(
                to_tsvector('english', %s)
            )
        ) AS terms(lexeme)
    """

    def execute_search(cursor, query_sql):

        sql = f"""
            WITH search_query AS (
                {query_sql}
            )

            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.page_number AS page,
                c.chunk_index,
                c.content AS text,

                ts_rank_cd(
                    c.search_vector,
                    sq.query
                ) AS keyword_score

            FROM chunks c

            JOIN documents d
                ON c.document_id = d.id

            CROSS JOIN search_query sq

            WHERE c.search_vector @@ sq.query
        """

        params = [question]

        if document_id is not None:
            sql += """
                AND c.document_id = %s
            """

            params.append(document_id)

        sql += """
            ORDER BY keyword_score DESC, c.id
            LIMIT %s;
        """

        params.append(top_k)

        cursor.execute(sql, params)

        return cursor.fetchall()

    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            results = execute_search(cursor, strict_query)

            if results:
                print("Keyword search mode: STRICT")

                return results

            if explicit_search:
                print("Keyword search mode: EXPLICIT")

                return []

            print("Keyword search mode: OR FALLBACK")

            return execute_search(cursor, relaxed_query)


# if __name__ == "__main__":
#     question = input("Enter your question: ").strip()

#     if not question:
#         raise ValueError("Question cannot be empty")

#     query_embedding = generate_query_embedding(question)

#     results = vector_search(query_embedding)

#     print("\nDatabase vector search results")
#     print("Retrieved chunks:", len(results))

#     for rank, chunk in enumerate(results, start=1):
#         print("\n" + "-" * 60)

#         print("Rank:", rank)
#         print("Chunk ID:", chunk["chunk_id"])
#         print("Document:", chunk["filename"])
#         print("Page:", chunk["page"])
#         print("Chunk index:", chunk["chunk_index"])
#         print(f"Similarity: {chunk['score']:.4f}")

#         print("\nContent:")
#         print(chunk["text"])


if __name__ == "__main__":
    question = input("Enter your keyword query: ").strip()

    results = keyword_search(question)

    print("\nDatabase keyword search results")
    print("Retrieved chunks:", len(results))

    for rank, chunk in enumerate(results, start=1):
        print("\n" + "-" * 60)

        print("Rank:", rank)
        print("Chunk ID:", chunk["chunk_id"])
        print("Document:", chunk["filename"])
        print("Page:", chunk["page"])
        print("Chunk index:", chunk["chunk_index"])

        print(f"Keyword score: {chunk['keyword_score']:.6f}")

        print("\nContent:")
        print(chunk["text"])
