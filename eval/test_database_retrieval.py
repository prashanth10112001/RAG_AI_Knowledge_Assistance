import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    generate_query_embedding,
    retrieve_chunks,
    TOP_K,
)

from legacy.retrieval import vector_search


QUESTIONS = [
    "How many layers are in the Transformer encoder?",
    "What is the value of dmodel?",
    "Which GPU hardware was used to train the large Transformer model?",
    "How do I prepare chicken biryani?",
]

SCORE_TOLERANCE = 1e-6


def chunk_identity(chunk):

    return (chunk["filename"], chunk["page"], chunk["chunk_index"])


if __name__ == "__main__":
    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    chunks = load_or_create_embeddings(document_path)

    passed = 0

    for question in QUESTIONS:
        print("\n" + "=" * 70)
        print("Question:", question)

        query_embedding = generate_query_embedding(question)

        # Existing NumPy implementation
        start = time.perf_counter()

        python_results = retrieve_chunks(chunks, query_embedding, top_k=TOP_K)

        python_latency = (time.perf_counter() - start) * 1000

        # PostgreSQL implementation
        start = time.perf_counter()

        database_results = vector_search(query_embedding, top_k=TOP_K)

        database_latency = (time.perf_counter() - start) * 1000

        python_ids = [chunk_identity(chunk) for chunk in python_results]

        database_ids = [chunk_identity(chunk) for chunk in database_results]

        ranking_match = python_ids == database_ids

        print("\nPython results:")

        for chunk in python_results:
            print(
                f"Page: {chunk['page']}"
                f" | Chunk: {chunk['chunk_index']}"
                f" | Score: {chunk['score']:.8f}"
            )

        print("\nPostgreSQL results:")

        for chunk in database_results:
            print(
                f"Page: {chunk['page']}"
                f" | Chunk: {chunk['chunk_index']}"
                f" | Score: {chunk['score']:.8f}"
            )

        max_difference = None
        scores_match = False

        if ranking_match and python_results:
            max_difference = max(
                abs(float(python_chunk["score"]) - float(database_chunk["score"]))
                for python_chunk, database_chunk in zip(
                    python_results, database_results
                )
            )

            scores_match = max_difference <= SCORE_TOLERANCE

        print("\nRanking match:", ranking_match)
        print("Scores match:", scores_match)

        print("Maximum score difference:", max_difference)

        print(f"Python latency: {python_latency:.4f} ms")

        print(f"PostgreSQL latency: {database_latency:.4f} ms")

        test_passed = ranking_match and scores_match

        if test_passed:
            passed += 1

        print("Test:", "PASSED" if test_passed else "FAILED")

    print("\n" + "=" * 70)
    print("Retrieval parity tests")
    print(f"Passed: {passed}/{len(QUESTIONS)}")
