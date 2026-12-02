import re

from uuid import UUID

import numpy as np

from sqlalchemy import select, text

from sqlalchemy.orm import Session

from app.core.config import settings

from app.models import Document, Chunk


class RetrievalRepository:
    def __init__(self, session: Session):

        self.session = session

    def validate_query_embedding(self, query_embedding) -> np.ndarray:

        vector = np.asarray(query_embedding, dtype=np.float32)

        if vector.shape != (settings.embedding_dimensions,):
            raise ValueError("Invalid query embedding dimensions")

        if not np.all(np.isfinite(vector)):
            raise ValueError("Invalid query embedding values")

        if not np.any(vector):
            raise ValueError("Zero query embedding detected")

        return vector

    def vector_search(
        self,
        query_embedding,
        top_k: int = settings.top_k,
        document_id: UUID | None = None,
        *,
        workspace_id: UUID,
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_vector = self.validate_query_embedding(query_embedding)

        distance = Chunk.embedding.cosine_distance(query_vector)

        statement = (
            select(
                Chunk.id.label("chunk_id"),
                Chunk.document_id,
                Document.filename,
                Chunk.page_number.label("page"),
                Chunk.chunk_index,
                Chunk.content.label("text"),
                (1 - distance).label("score"),
            )
            .join(Document, Chunk.document_id == Document.id)
            .where(Document.workspace_id == workspace_id)
        )

        if document_id is not None:
            statement = statement.where(Chunk.document_id == document_id)

        statement = statement.order_by(distance).limit(top_k)

        results = self.session.execute(statement).mappings().all()

        return [dict(row) for row in results]

    def keyword_search(
        self,
        question: str,
        top_k: int = settings.top_k,
        document_id: UUID | None = None,
        *,
        workspace_id: UUID,
    ) -> list[dict]:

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
                :question
            ) AS query
        """

        relaxed_query = """
            SELECT COALESCE(
                string_agg(
                    quote_literal(lexeme),
                    ' | '
                    ORDER BY lexeme
                ),
                ''
            )::tsquery AS query

            FROM unnest(
                tsvector_to_array(
                    to_tsvector(
                        'english',
                        :question
                    )
                )
            ) AS terms(lexeme)
        """

        def execute_search(query_sql):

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

                WHERE
                    c.search_vector @@ sq.query
                    AND d.workspace_id = :workspace_id
            """

            params = {
                "question": question,
                "top_k": top_k,
                "workspace_id": workspace_id,
            }

            if document_id is not None:
                sql += """
                    AND c.document_id = :document_id
                """

                params["document_id"] = document_id

            sql += """
                ORDER BY
                    keyword_score DESC,
                    c.id

                LIMIT :top_k;
            """

            results = self.session.execute(text(sql), params).mappings().all()

            return [dict(row) for row in results]

        results = execute_search(strict_query)

        if results:
            print("Keyword search mode: STRICT")

            return results

        if explicit_search:
            print("Keyword search mode: EXPLICIT")

            return []

        print("Keyword search mode: OR FALLBACK")

        return execute_search(relaxed_query)

    def get_vector_scores(
        self,
        chunk_ids: list[int],
        query_embedding,
        document_id: UUID | None = None,
        *,
        workspace_id: UUID,
    ) -> dict[int, float]:

        if not chunk_ids:
            return {}

        query_vector = self.validate_query_embedding(query_embedding)

        distance = Chunk.embedding.cosine_distance(query_vector)

        statement = (
            select(
                Chunk.id.label("chunk_id"),
                (1 - distance).label("score"),
            )
            .join(
                Document,
                Chunk.document_id == Document.id,
            )
            .where(
                Chunk.id.in_(chunk_ids),
                Document.workspace_id == workspace_id,
            )
        )

        if document_id is not None:
            statement = statement.where(Chunk.document_id == document_id)

        results = self.session.execute(statement).mappings().all()

        return {row["chunk_id"]: float(row["score"]) for row in results}

    def populate_missing_vector_scores(
        self,
        chunks: list[dict],
        query_embedding,
        document_id: UUID | None = None,
        *,
        workspace_id: UUID,
    ) -> list[dict]:

        if not chunks:
            return chunks

        chunk_ids = list(dict.fromkeys(chunk["chunk_id"] for chunk in chunks))

        score_map = self.get_vector_scores(
            chunk_ids,
            query_embedding,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        for chunk_id in chunk_ids:
            if chunk_id not in score_map:
                raise RuntimeError(f"Missing chunk: {chunk_id}")

        for chunk in chunks:
            if "score" not in chunk:
                chunk["score"] = score_map[chunk["chunk_id"]]

        return chunks
