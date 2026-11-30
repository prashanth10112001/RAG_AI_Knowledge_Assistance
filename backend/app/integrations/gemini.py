import random
import time

from typing import Callable, TypeVar

from google import genai

from google.genai import types, errors

from app.core.config import settings


T = TypeVar("T")


class GeminiClient:
    def __init__(self):

        self.client = genai.Client(
            api_key=(settings.gemini_api_key.get_secret_value()),
            http_options=types.HttpOptions(timeout=settings.gemini_timeout_ms),
        )

    def execute_with_retry(self, operation: Callable[[], T], max_retries: int) -> T:

        for attempt in range(max_retries + 1):
            try:
                return operation()

            except errors.APIError as error:
                status_code = error.code

                retryable = status_code == 429 or (
                    isinstance(status_code, int) and 500 <= status_code < 600
                )

                if not retryable or attempt >= max_retries:
                    raise

                delay = min(
                    settings.retry_initial_delay * (2**attempt),
                    settings.retry_max_delay,
                )

                # Add jitter to reduce synchronized
                # retries across multiple workers.
                delay += random.uniform(0, 1)

                print(
                    f"Gemini API error: {status_code}"
                    f" | Retry {attempt + 1}"
                    f"/{max_retries}"
                    f" | Waiting {delay:.2f}s"
                )

                time.sleep(delay)

        raise RuntimeError("Unexpected retry execution state")

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:

        if not texts:
            raise ValueError("Embedding input cannot be empty")

        if any(not isinstance(value, str) or not value.strip() for value in texts):
            raise ValueError("Embedding texts must be non-empty strings")

        if task_type not in {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}:
            raise ValueError(f"Unsupported task type: {task_type}")

        def operation():

            return self.client.models.embed_content(
                model=settings.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=(settings.embedding_dimensions),
                ),
            )

        response = self.execute_with_retry(
            operation, max_retries=(settings.embedding_max_retries)
        )

        embeddings = response.embeddings

        if not embeddings:
            raise RuntimeError("Gemini returned no embeddings")

        if len(embeddings) != len(texts):
            raise RuntimeError("Gemini embedding count mismatch")

        vectors = []

        for embedding in embeddings:
            values = embedding.values

            if values is None:
                raise RuntimeError("Gemini returned an empty vector")

            if len(values) != (settings.embedding_dimensions):
                raise RuntimeError("Gemini embedding dimension mismatch")

            vectors.append(list(values))

        return vectors

    def generate(self, prompt: str) -> str:

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Generation prompt cannot be empty")

        def operation():

            return self.client.models.generate_content(
                model=settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=(settings.generation_temperature),
                    max_output_tokens=(settings.generation_max_output_tokens),
                ),
            )

        response = self.execute_with_retry(
            operation, max_retries=(settings.generation_max_retries)
        )

        answer = response.text

        if not answer or not answer.strip():
            raise RuntimeError("Gemini returned no generated text")

        return answer.strip()

    def close(self):

        self.client.close()
