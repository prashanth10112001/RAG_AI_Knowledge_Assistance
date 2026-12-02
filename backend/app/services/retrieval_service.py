from uuid import UUID

from app.core.config import settings

from app.db.session import SessionLocal

from app.repositories.retrieval_repository import RetrievalRepository

from app.services.embedding_service import EmbeddingService

from app.services.query_rewriting_service import QueryRewritingService

from app.services.rank_fusion_service import RankFusionService


class RetrievalService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        rewriting_service: QueryRewritingService,
    ):

        self.embedding_service = embedding_service

        self.rewriting_service = rewriting_service

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = settings.top_k,
        document_id: UUID | None = None,
        *,
        workspace_id: UUID,
    ) -> list[dict]:

        with SessionLocal() as session:
            repository = RetrievalRepository(session)

            return repository.vector_search(
                query_embedding,
                top_k=top_k,
                document_id=document_id,
                workspace_id=workspace_id,
            )

    def select_search_query(
        self,
        question: str,
        document_id: UUID | None = None,
        document_hint: str = "",
        rewriting_enabled: bool = (settings.query_rewriting_enabled),
        similarity_threshold: float = (settings.similarity_threshold),
        candidate_k: int = settings.candidate_k,
        *,
        workspace_id: UUID,
    ) -> tuple[str, list[float], list[dict]]:

        # Generate the original query embedding
        # without holding a database connection.

        query_embedding = self.embedding_service.embed_query(question)

        vector_results = self.vector_search(
            query_embedding,
            top_k=candidate_k,
            document_id=document_id,
            workspace_id=workspace_id,
        )

        original_score = vector_results[0]["score"] if vector_results else 0.0

        print(f"Original similarity: {original_score:.4f}")

        # Skip rewriting when unnecessary.

        if (
            not rewriting_enabled
            or not vector_results
            or original_score >= settings.rewrite_threshold
        ):
            print("Query rewriting: SKIPPED")

            return (question, query_embedding, vector_results)

        # Generate a candidate rewritten query.

        print("Query rewriting: EXECUTING")

        rewritten_query = self.rewriting_service.rewrite_query(
            question, document_hint=document_hint
        )

        print("Rewritten query:", rewritten_query)

        if rewritten_query == question:
            print("Query unchanged")

            return (question, query_embedding, vector_results)

        # Evaluate the rewritten query.

        try:
            rewritten_embedding = self.embedding_service.embed_query(rewritten_query)

            rewritten_results = self.vector_search(
                rewritten_embedding,
                top_k=candidate_k,
                document_id=document_id,
                workspace_id=workspace_id,
            )

            rewritten_score = (
                rewritten_results[0]["score"] if rewritten_results else 0.0
            )

            print(f"Rewritten similarity: {rewritten_score:.4f}")

            # Accept only if both conditions hold:
            # 1. Similarity strictly improves.
            # 2. Minimum threshold is satisfied.

            if (
                rewritten_results
                and rewritten_score > original_score
                and rewritten_score >= similarity_threshold
            ):
                print("Query rewriting: ACCEPTED")

                return (rewritten_query, rewritten_embedding, rewritten_results)

        except Exception as error:
            print("Rewritten retrieval failed:", type(error).__name__)

        print("Query rewriting: ORIGINAL QUERY RETAINED")

        return (question, query_embedding, vector_results)

    def hybrid_search(
        self,
        question: str,
        query_embedding: list[float],
        top_k: int = settings.top_k,
        document_id: UUID | None = None,
        vector_results: list[dict] | None = None,
        *,
        workspace_id: UUID,
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        candidate_k = max(settings.candidate_k, top_k)

        # All operations below are database or
        # in-memory operations, not Gemini calls.

        with SessionLocal() as session:
            repository = RetrievalRepository(session)

            # Reuse vector candidates from query
            # selection whenever available.

            if vector_results is None:
                vector_results = repository.vector_search(
                    query_embedding,
                    top_k=candidate_k,
                    document_id=document_id,
                    workspace_id=workspace_id,
                )

            keyword_results = repository.keyword_search(
                question,
                top_k=candidate_k,
                document_id=document_id,
                workspace_id=workspace_id,
            )

            keyword_results = [
                chunk for chunk in keyword_results if chunk["keyword_score"] > 0
            ]

            print("Vector candidates:", len(vector_results))

            print("Keyword candidates:", len(keyword_results))

            # Combine both ranked lists.

            fused_results = RankFusionService.reciprocal_rank_fusion(
                [vector_results, keyword_results], k=settings.rrf_k
            )

            print("Unique fused candidates:", len(fused_results))

            # Select final evidence and calculate
            # missing cosine scores.

            top_chunks = fused_results[:top_k]

            return repository.populate_missing_vector_scores(
                top_chunks,
                query_embedding,
                document_id=document_id,
                workspace_id=workspace_id,
            )

    def retrieve_with_guardrail(
        self,
        question: str,
        top_k: int = settings.top_k,
        document_id: UUID | None = None,
        document_hint: str = "",
        rewriting_enabled: bool = (settings.query_rewriting_enabled),
        similarity_threshold: float = (settings.similarity_threshold),
        *,
        workspace_id: UUID,
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty")

        if not 0 <= similarity_threshold <= 1:
            raise ValueError("Similarity threshold must be between 0 and 1")

        question = question.strip()

        candidate_k = max(settings.candidate_k, top_k)

        # Select original or rewritten query.

        (search_query, query_embedding, vector_results) = self.select_search_query(
            question,
            document_id=document_id,
            document_hint=document_hint,
            rewriting_enabled=rewriting_enabled,
            similarity_threshold=similarity_threshold,
            candidate_k=candidate_k,
            workspace_id=workspace_id,
        )

        # Apply guardrail to vector similarity,
        # never to the RRF score.

        top_score = vector_results[0]["score"] if vector_results else 0.0

        print("\nSelected search query:", search_query)

        print(f"Top vector similarity: {top_score:.4f}")

        print(f"Similarity threshold: {similarity_threshold:.4f}")

        if not vector_results or top_score < similarity_threshold:
            print("Similarity guardrail: REFUSED")

            print("Hybrid retrieval: SKIPPED")

            return []

        print("Similarity guardrail: PASSED")

        # Reuse selected query embedding and
        # selected vector candidates.

        return self.hybrid_search(
            search_query,
            query_embedding,
            top_k=top_k,
            document_id=document_id,
            vector_results=vector_results,
            workspace_id=workspace_id,
        )
