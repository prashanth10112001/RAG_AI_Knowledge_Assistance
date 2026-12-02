from uuid import UUID

from app.core.config import settings

from app.core.constants import REFUSAL_MESSAGE

from app.integrations.gemini import GeminiClient

from app.services.embedding_service import EmbeddingService

from app.services.query_rewriting_service import QueryRewritingService

from app.services.retrieval_service import RetrievalService

from app.services.generation_service import GenerationService

from app.services.citation_service import CitationService


class RAGService:
    def __init__(self, gemini: GeminiClient | None = None):

        self.gemini = gemini if gemini is not None else GeminiClient()

        self._owns_client = gemini is None

        self._closed = False

        # All AI services share one client.

        self.embedding_service = EmbeddingService(self.gemini)

        self.rewriting_service = QueryRewritingService(self.gemini)

        self.generation_service = GenerationService(self.gemini)

        # Retrieval receives its dependencies
        # instead of creating additional clients.

        self.retrieval_service = RetrievalService(
            embedding_service=self.embedding_service,
            rewriting_service=self.rewriting_service,
        )

        self.citation_service = CitationService()

    def answer_question(
        self,
        question: str,
        top_k: int = settings.top_k,
        document_id: UUID | None = None,
        document_hint: str = "",
        rewriting_enabled: bool = (settings.query_rewriting_enabled),
        similarity_threshold: float = (settings.similarity_threshold),
        *,
        workspace_id: UUID,
    ) -> tuple[str, list[dict]]:

        if self._closed:
            raise RuntimeError("RAGService is closed")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if not 0 <= similarity_threshold <= 1:
            raise ValueError("Similarity threshold must be between 0 and 1")

        question = question.strip()

        # Step 1: Retrieve relevant evidence.

        retrieved_chunks = self.retrieval_service.retrieve_with_guardrail(
            question,
            top_k=top_k,
            document_id=document_id,
            document_hint=document_hint,
            rewriting_enabled=rewriting_enabled,
            similarity_threshold=similarity_threshold,
            workspace_id=workspace_id,
        )

        # Step 2: Refuse when retrieval does
        # not provide sufficient evidence.

        if not retrieved_chunks:
            return REFUSAL_MESSAGE, []

        # Step 3: Generate a grounded answer
        # using the original user question.

        raw_answer = self.generation_service.generate_answer(question, retrieved_chunks)

        # Step 4: Normalize and validate
        # citations against the exact context
        # provided to the generation service.

        answer, citations = self.citation_service.validate_citations(
            raw_answer, retrieved_chunks
        )

        return answer, citations

    def close(self):

        if self._closed:
            return

        self._closed = True

        if self._owns_client:
            self.gemini.close()

    def __enter__(self):

        if self._closed:
            raise RuntimeError("RAGService is closed")

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()
