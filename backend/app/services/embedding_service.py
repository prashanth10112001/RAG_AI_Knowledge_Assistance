import numpy as np

from app.core.config import settings

from app.integrations.gemini import GeminiClient


class EmbeddingService:
    def __init__(self, gemini: GeminiClient | None = None):

        self.gemini = gemini if gemini is not None else GeminiClient()

        self._owns_client = gemini is None

    @staticmethod
    def validate_embedding(embedding) -> list[float]:

        vector = np.asarray(embedding, dtype=np.float32)

        if vector.shape != (settings.embedding_dimensions,):
            raise ValueError(
                "Invalid embedding dimensions: "
                f"expected {settings.embedding_dimensions}, "
                f"received {vector.shape}"
            )

        if not np.all(np.isfinite(vector)):
            raise ValueError("Embedding contains non-finite values")

        if not np.any(vector):
            raise ValueError("Zero embedding detected")

        return vector.tolist()

    def embed_chunks(
        self, chunks: list[dict], batch_size: int = settings.embedding_batch_size
    ) -> list[dict]:

        if not chunks:
            raise ValueError("Cannot embed an empty chunk list")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        for chunk in chunks:
            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError("Chunk text cannot be empty")

        embedded_chunks = []

        total_chunks = len(chunks)

        for start in range(0, total_chunks, batch_size):
            batch = chunks[start : start + batch_size]

            texts = [chunk["text"] for chunk in batch]

            embeddings = self.gemini.embed(texts, task_type="RETRIEVAL_DOCUMENT")

            if len(embeddings) != len(batch):
                raise RuntimeError("Embedding count mismatch")

            for chunk, embedding in zip(batch, embeddings, strict=True):
                vector = self.validate_embedding(embedding)

                embedded_chunks.append({**chunk, "embedding": vector})

            print(f"Embedded {len(embedded_chunks)}/{total_chunks} chunks")

        return embedded_chunks

    def embed_query(self, question: str) -> list[float]:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty")

        embeddings = self.gemini.embed([question.strip()], task_type="RETRIEVAL_QUERY")

        if len(embeddings) != 1:
            raise RuntimeError("Expected exactly one query embedding")

        return self.validate_embedding(embeddings[0])

    def close(self):

        if self._owns_client:
            self.gemini.close()

    def __enter__(self):

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()
