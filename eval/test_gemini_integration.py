import sys

from pathlib import Path
from unittest.mock import patch

import numpy as np

from google.genai import errors


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.integrations.gemini import GeminiClient


def test_configuration():

    print("\n1. Gemini configuration")

    print("Embedding model:", settings.embedding_model)

    print("Generation model:", settings.generation_model)

    print("Embedding dimensions:", settings.embedding_dimensions)

    print("API timeout:", settings.gemini_timeout_ms, "ms")

    print("Embedding batch size:", settings.embedding_batch_size)

    assert settings.embedding_dimensions == 768

    assert settings.embedding_batch_size == 20

    print("Configuration: PASSED")


def test_document_embeddings(gemini):

    print("\n2. Document embeddings")

    texts = [
        "PostgreSQL transactions support atomic commit and rollback operations.",
        "The Transformer architecture uses self-attention to process token sequences.",
    ]

    embeddings = gemini.embed(texts, task_type="RETRIEVAL_DOCUMENT")

    assert isinstance(embeddings, list)

    assert len(embeddings) == 2

    vectors = []

    for index, embedding in enumerate(embeddings, start=1):
        assert isinstance(embedding, list)

        vector = np.asarray(embedding, dtype=np.float32)

        assert vector.shape == (768,)

        assert np.all(np.isfinite(vector))

        assert np.any(vector)

        vectors.append(vector)

        print(
            f"Embedding {index}"
            f" | Dimensions: {len(vector)}"
            f" | Norm: "
            f"{np.linalg.norm(vector):.6f}"
        )

    assert not np.allclose(vectors[0], vectors[1])

    print("Document embeddings: PASSED")

    return vectors


def cosine_similarity(first, second):

    return float(
        np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    )


def test_query_embedding(gemini, document_vectors):

    print("\n3. Query embedding")

    question = "How can database transactions reverse uncommitted changes?"

    embeddings = gemini.embed([question], task_type="RETRIEVAL_QUERY")

    assert len(embeddings) == 1

    query_vector = np.asarray(embeddings[0], dtype=np.float32)

    assert query_vector.shape == (768,)

    assert np.all(np.isfinite(query_vector))

    assert np.any(query_vector)

    database_score = cosine_similarity(query_vector, document_vectors[0])

    transformer_score = cosine_similarity(query_vector, document_vectors[1])

    print("Database similarity:", round(database_score, 6))

    print("Transformer similarity:", round(transformer_score, 6))

    assert database_score > transformer_score

    print("Query embedding: PASSED")


def test_generation(gemini):

    print("\n4. Text generation")

    prompt = (
        "Return exactly the following text "
        "without quotation marks or extra words: "
        "GEMINI_OK"
    )

    answer = gemini.generate(prompt)

    print("Generated text:", answer)

    assert answer == "GEMINI_OK"

    print("Text generation: PASSED")


def test_retry_success(gemini):

    print("\n5. Retry recovery")

    attempts = 0

    def operation():

        nonlocal attempts

        attempts += 1

        if attempts < 3:
            raise errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Test rate limit",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )

        return "SUCCESS"

    with patch("app.integrations.gemini.time.sleep") as mock_sleep:
        with patch("app.integrations.gemini.random.uniform", return_value=0):
            result = gemini.execute_with_retry(operation, max_retries=5)

    assert result == "SUCCESS"

    assert attempts == 3

    assert mock_sleep.call_count == 2

    delays = [call.args[0] for call in mock_sleep.call_args_list]

    assert delays == [10.0, 20.0]

    print("Attempts:", attempts)

    print("Simulated retry delays:", delays)

    print("Retry recovery: PASSED")


def test_non_retryable_error(gemini):

    print("\n6. Non-retryable error")

    attempts = 0

    def operation():

        nonlocal attempts

        attempts += 1

        raise errors.APIError(
            400,
            {
                "error": {
                    "code": 400,
                    "message": "Test invalid request",
                    "status": "INVALID_ARGUMENT",
                }
            },
        )

    with patch("app.integrations.gemini.time.sleep") as mock_sleep:
        try:
            gemini.execute_with_retry(operation, max_retries=5)

        except errors.APIError as error:
            assert error.code == 400

        else:
            raise AssertionError("API error was not propagated")

    assert attempts == 1

    assert mock_sleep.call_count == 0

    print("Attempts:", attempts)

    print("Non-retryable error: PASSED")


def test_retry_exhaustion(gemini):

    print("\n7. Retry exhaustion")

    attempts = 0

    def operation():

        nonlocal attempts

        attempts += 1

        raise errors.APIError(
            503,
            {
                "error": {
                    "code": 503,
                    "message": "Test unavailable",
                    "status": "UNAVAILABLE",
                }
            },
        )

    with patch("app.integrations.gemini.time.sleep") as mock_sleep:
        try:
            gemini.execute_with_retry(operation, max_retries=3)

        except errors.APIError as error:
            assert error.code == 503

        else:
            raise AssertionError("Exhausted retries did not fail")

    assert attempts == 4

    assert mock_sleep.call_count == 3

    print("Total attempts:", attempts)

    print("Retries:", mock_sleep.call_count)

    print("Retry exhaustion: PASSED")


def expect_value_error(operation, name):

    try:
        operation()

    except ValueError as error:
        print(f"{name}: PASSED")

        print("Rejected:", error)

    else:
        raise AssertionError(f"{name} should have failed")


def test_validation(gemini):

    print("\n8. Input validation")

    expect_value_error(
        lambda: gemini.embed([], task_type="RETRIEVAL_DOCUMENT"),
        "Empty embedding batch",
    )

    expect_value_error(
        lambda: gemini.embed(["   "], task_type="RETRIEVAL_DOCUMENT"),
        "Empty embedding text",
    )

    expect_value_error(
        lambda: gemini.embed(["Test text"], task_type="INVALID_TASK"),
        "Invalid task type",
    )

    expect_value_error(lambda: gemini.generate("   "), "Empty generation prompt")

    print("Input validation: PASSED")


def main():

    test_configuration()

    gemini = GeminiClient()

    try:
        vectors = test_document_embeddings(gemini)

        test_query_embedding(gemini, vectors)

        test_generation(gemini)

        test_retry_success(gemini)

        test_non_retryable_error(gemini)

        test_retry_exhaustion(gemini)

        test_validation(gemini)

    finally:
        gemini.close()

        print("\nGemini client closed")

    print("\n" + "=" * 60)

    print("ALL GEMINI INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
