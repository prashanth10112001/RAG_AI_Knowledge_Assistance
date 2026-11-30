import numpy as np

from psycopg.rows import dict_row

from .database import get_connection

from .rag import (
    generate_query_embedding,
    rewrite_query,
    EMBEDDING_DIMENSIONS,
    TOP_K,
    CANDIDATE_K,
    RRF_K,
    SIMILARITY_THRESHOLD,
    REWRITE_THRESHOLD,
    QUERY_REWRITING_ENABLED,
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


def reciprocal_rank_fusion(rank_lists, k=RRF_K):

    scores = {}
    chunk_map = {}

    for ranked_chunks in rank_lists:
        for rank, chunk in enumerate(ranked_chunks, start=1):
            chunk_id = chunk["chunk_id"]

            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)

            chunk_map.setdefault(chunk_id, {}).update(chunk)

    ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))

    return [
        {**chunk_map[chunk_id], "rrf_score": scores[chunk_id]}
        for chunk_id in ranked_ids
    ]


def populate_missing_vector_scores(chunks, query_embedding):

    missing_ids = [chunk["chunk_id"] for chunk in chunks if "score" not in chunk]

    if not missing_ids:
        return chunks

    query_vector = np.asarray(query_embedding, dtype=np.float32)

    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                """
                SELECT
                    id AS chunk_id,
                    1 - (embedding <=> %s) AS score
                FROM chunks
                WHERE id = ANY(%s);
            """,
                (query_vector, missing_ids),
            )

            rows = cursor.fetchall()

    score_map = {row["chunk_id"]: row["score"] for row in rows}

    for chunk in chunks:
        if "score" not in chunk:
            chunk_id = chunk["chunk_id"]

            if chunk_id not in score_map:
                raise RuntimeError(f"Missing chunk: {chunk_id}")

            chunk["score"] = score_map[chunk_id]

    return chunks


def hybrid_search(
    question, query_embedding, top_k=TOP_K, document_id=None, vector_results=None
):

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    candidate_k = max(CANDIDATE_K, top_k)

    if vector_results is None:
        vector_results = vector_search(
            query_embedding, top_k=candidate_k, document_id=document_id
        )

    keyword_results = keyword_search(
        question, top_k=candidate_k, document_id=document_id
    )

    keyword_results = [chunk for chunk in keyword_results if chunk["keyword_score"] > 0]

    print("Vector candidates:", len(vector_results))

    print("Keyword candidates:", len(keyword_results))

    fused_results = reciprocal_rank_fusion([vector_results, keyword_results])

    print("Unique fused candidates:", len(fused_results))

    final_results = fused_results[:top_k]

    return populate_missing_vector_scores(final_results, query_embedding)


def select_search_query(
    question,
    document_id=None,
    document_hint="",
    rewriting_enabled=QUERY_REWRITING_ENABLED,
    similarity_threshold=SIMILARITY_THRESHOLD,
    candidate_k=CANDIDATE_K,
):

    query_embedding = generate_query_embedding(question)

    vector_results = vector_search(
        query_embedding, top_k=candidate_k, document_id=document_id
    )

    original_score = vector_results[0]["score"] if vector_results else 0.0

    print(f"Original similarity: {original_score:.4f}")

    if (
        not rewriting_enabled
        or not vector_results
        or original_score >= REWRITE_THRESHOLD
    ):
        print("Query rewriting: SKIPPED")

        return (question, query_embedding, vector_results)

    print("Query rewriting: EXECUTING")

    rewritten = rewrite_query(question, document_hint=document_hint)

    print("Rewritten query:", rewritten)

    if rewritten == question:
        print("Query unchanged")

        return (question, query_embedding, vector_results)

    try:
        rewritten_embedding = generate_query_embedding(rewritten)

        rewritten_results = vector_search(
            rewritten_embedding, top_k=candidate_k, document_id=document_id
        )

        rewritten_score = rewritten_results[0]["score"] if rewritten_results else 0.0

        print(f"Rewritten similarity: {rewritten_score:.4f}")

        if (
            rewritten_results
            and rewritten_score > original_score
            and rewritten_score >= similarity_threshold
        ):
            print("Query rewriting: ACCEPTED")

            return (rewritten, rewritten_embedding, rewritten_results)

    except Exception as error:
        print("Rewritten retrieval failed:", error)

    print("Query rewriting: ORIGINAL QUERY RETAINED")

    return (question, query_embedding, vector_results)


def retrieve_with_guardrail(
    question,
    top_k=TOP_K,
    document_id=None,
    document_hint="",
    rewriting_enabled=QUERY_REWRITING_ENABLED,
    similarity_threshold=SIMILARITY_THRESHOLD,
):

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    search_query, query_embedding, vector_results = select_search_query(
        question,
        document_id=document_id,
        document_hint=document_hint,
        rewriting_enabled=rewriting_enabled,
        similarity_threshold=similarity_threshold,
        candidate_k=max(CANDIDATE_K, top_k),
    )

    top_score = vector_results[0]["score"] if vector_results else 0.0

    print("\nSelected search query:", search_query)

    print(f"Top vector similarity: {top_score:.4f}")

    print(f"Similarity threshold: {similarity_threshold:.4f}")

    if not vector_results or top_score < similarity_threshold:
        print("Similarity guardrail: REFUSED")

        print("Hybrid retrieval: SKIPPED")

        return []

    print("Similarity guardrail: PASSED")

    results = hybrid_search(
        search_query,
        query_embedding,
        top_k=top_k,
        document_id=document_id,
        vector_results=vector_results,
    )

    return results


if __name__ == "__main__":
    question = input("Enter your question: ").strip()

    document_hint = (
        "Attention Is All You Need — Transformer neural network architecture"
    )

    results = retrieve_with_guardrail(question, document_hint=document_hint)

    if not results:
        print("\nNo sufficient retrieval results.")

    else:
        print("\nGuarded hybrid search results")

        print("Retrieved chunks:", len(results))

        for rank, chunk in enumerate(results, start=1):
            print("\n" + "-" * 60)

            print("Rank:", rank)

            print("Chunk ID:", chunk["chunk_id"])

            print("Document:", chunk["filename"])

            print("Page:", chunk["page"])

            print("Chunk index:", chunk["chunk_index"])

            print(f"Cosine similarity: {chunk['score']:.6f}")

            print(f"Keyword score: {chunk.get('keyword_score', 0.0):.6f}")

            print(f"RRF score: {chunk['rrf_score']:.6f}")

            print("\nContent:")

            print(chunk["text"])
