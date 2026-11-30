import sys

from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.services.embedding_service import EmbeddingService

from legacy.rag import generate_embeddings, generate_query_embedding


class FakeGeminiClient:
    def __init__(self):

        self.calls = []

        self.closed = False

    def embed(self, texts, task_type):

        self.calls.append({"texts": list(texts), "task_type": task_type})

        vectors = []

        for index, text in enumerate(texts):
            vector = np.zeros(settings.embedding_dimensions, dtype=np.float32)

            vector[index] = 1.0

            vectors.append(vector.tolist())

        return vectors

    def close(self):

        self.closed = True


def create_chunks(count):

    return [
        {
            "filename": "test.pdf",
            "page": 1,
            "chunk_index": index,
            "text": f"Test chunk number {index}.",
        }
        for index in range(count)
    ]


def expect_value_error(operation, name):

    try:
        operation()

    except ValueError as error:
        print(f"{name}: PASSED")

        print("Rejected:", error)

    else:
        raise AssertionError(f"{name} should have failed")


def test_batch_processing():

    print("\n1. Document embedding batch processing")

    gemini = FakeGeminiClient()

    service = EmbeddingService(gemini)

    chunks = create_chunks(45)

    embedded = service.embed_chunks(chunks, batch_size=20)

    batch_sizes = [len(call["texts"]) for call in gemini.calls]

    print("Total chunks:", len(embedded))

    print("Batch sizes:", batch_sizes)

    assert len(embedded) == 45

    assert batch_sizes == [20, 20, 5]

    assert all(call["task_type"] == "RETRIEVAL_DOCUMENT" for call in gemini.calls)

    assert all(len(chunk["embedding"]) == 768 for chunk in embedded)

    print("Batch processing: PASSED")


def test_chunk_contract():

    print("\n2. Embedded chunk data contract")

    gemini = FakeGeminiClient()

    service = EmbeddingService(gemini)

    chunks = create_chunks(3)

    embedded = service.embed_chunks(chunks)

    for original, result in zip(chunks, embedded, strict=True):
        assert "embedding" not in original

        for key, value in original.items():
            assert result[key] == value

        assert isinstance(result["embedding"], list)

        assert len(result["embedding"]) == 768

    print("Original metadata preserved")

    print("Original chunks not modified")

    print("Embedded chunk contract: PASSED")


def test_query_contract():

    print("\n3. Query embedding contract")

    gemini = FakeGeminiClient()

    service = EmbeddingService(gemini)

    embedding = service.embed_query("What is attention?")

    assert isinstance(embedding, list)

    assert len(embedding) == 768

    assert len(gemini.calls) == 1

    assert gemini.calls[0]["task_type"] == ("RETRIEVAL_QUERY")

    assert gemini.calls[0]["texts"] == ["What is attention?"]

    print("Query dimensions:", len(embedding))

    print("Query embedding contract: PASSED")


def test_vector_validation():

    print("\n4. Vector validation")

    expect_value_error(
        lambda: EmbeddingService.validate_embedding([1.0, 2.0, 3.0]),
        "Invalid dimensions",
    )

    expect_value_error(
        lambda: EmbeddingService.validate_embedding(np.zeros(768)), "Zero vector"
    )

    expect_value_error(
        lambda: EmbeddingService.validate_embedding(np.full(768, np.nan)), "NaN vector"
    )

    expect_value_error(
        lambda: EmbeddingService.validate_embedding(np.full(768, np.inf)),
        "Infinite vector",
    )

    print("Vector validation: PASSED")


def test_input_validation():

    print("\n5. Input validation")

    gemini = FakeGeminiClient()

    service = EmbeddingService(gemini)

    expect_value_error(lambda: service.embed_chunks([]), "Empty chunk list")

    expect_value_error(
        lambda: service.embed_chunks([{"text": "   "}]), "Empty chunk text"
    )

    expect_value_error(
        lambda: service.embed_chunks(create_chunks(1), batch_size=0),
        "Invalid batch size",
    )

    expect_value_error(lambda: service.embed_query("   "), "Empty question")

    assert gemini.calls == []

    print("No provider calls made")

    print("Input validation: PASSED")


def test_embedding_count_mismatch():

    print("\n6. Embedding count mismatch")

    class InvalidGeminiClient:
        def embed(self, texts, task_type):

            return []

    service = EmbeddingService(InvalidGeminiClient())

    try:
        service.embed_chunks(create_chunks(2))

    except RuntimeError as error:
        assert "Embedding count mismatch" in str(error)

        print("Rejected:", error)

    else:
        raise AssertionError("Embedding count mismatch accepted")

    print("Embedding count mismatch: PASSED")


def cosine_similarity(first, second):

    first = np.asarray(first, dtype=np.float32)

    second = np.asarray(second, dtype=np.float32)

    return float(
        np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    )


def test_real_embedding_parity():

    print("\n7. Real embedding parity")

    chunks = [
        {
            "filename": "parity_test.pdf",
            "page": 1,
            "chunk_index": 0,
            "text": ("The Transformer uses self-attention to process input sequences."),
        },
        {
            "filename": "parity_test.pdf",
            "page": 2,
            "chunk_index": 0,
            "text": ("PostgreSQL transactions support atomic commit and rollback."),
        },
    ]

    question = "How does the Transformer process sequences?"

    original_embeddings = generate_embeddings(chunks)

    original_query = generate_query_embedding(question)

    with EmbeddingService() as service:
        embedded_chunks = service.embed_chunks(chunks)

        new_query = service.embed_query(question)

    assert len(original_embeddings) == 2

    assert len(embedded_chunks) == 2

    for index, (old, new) in enumerate(
        zip(original_embeddings, embedded_chunks, strict=True), start=1
    ):
        similarity = cosine_similarity(old, new["embedding"])

        print(f"Document embedding {index} | Cosine parity: {similarity:.8f}")

        assert similarity >= 0.9999

    query_similarity = cosine_similarity(original_query, new_query)

    print(f"Query embedding parity: {query_similarity:.8f}")

    assert query_similarity >= 0.9999

    print("Real embedding parity: PASSED")


def test_client_ownership():

    print("\n8. Client ownership")

    gemini = FakeGeminiClient()

    with EmbeddingService(gemini) as service:
        service.embed_query("Test question")

    assert gemini.closed is False

    print("Externally supplied client preserved")

    gemini.close()

    assert gemini.closed is True

    print("Client ownership: PASSED")


if __name__ == "__main__":
    test_batch_processing()

    test_chunk_contract()

    test_query_contract()

    test_vector_validation()

    test_input_validation()

    test_embedding_count_mismatch()

    test_real_embedding_parity()

    test_client_ownership()

    print("\n" + "=" * 60)

    print("ALL EMBEDDING SERVICE TESTS PASSED")
