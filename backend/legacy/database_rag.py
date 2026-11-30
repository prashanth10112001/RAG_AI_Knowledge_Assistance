import time

from .rag import (
    build_prompt,
    generate_answer,
    validate_citations,
    REFUSAL_MESSAGE,
    TOP_K,
    SIMILARITY_THRESHOLD,
    QUERY_REWRITING_ENABLED,
)

from .retrieval import retrieve_with_guardrail


def answer_question(
    question,
    top_k=TOP_K,
    document_id=None,
    document_hint="",
    rewriting_enabled=QUERY_REWRITING_ENABLED,
    similarity_threshold=SIMILARITY_THRESHOLD,
):

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    retrieved_chunks = retrieve_with_guardrail(
        question,
        top_k=top_k,
        document_id=document_id,
        document_hint=document_hint,
        rewriting_enabled=rewriting_enabled,
        similarity_threshold=similarity_threshold,
    )

    if not retrieved_chunks:
        print("Answer generation: SKIPPED")

        return REFUSAL_MESSAGE, []

    print("\nRetrieved chunks:", len(retrieved_chunks))

    prompt = build_prompt(question, retrieved_chunks)

    print("Answer generation: EXECUTING")

    answer = generate_answer(prompt)

    answer, sources = validate_citations(answer, retrieved_chunks)

    return answer, sources


if __name__ == "__main__":
    document_hint = (
        "Attention Is All You Need — Transformer neural network architecture"
    )

    print("=" * 60)

    print("AI Knowledge Assistant")

    print("Retrieval backend: PostgreSQL")

    print("Search mode: Hybrid")

    print("Type 'exit' to quit")

    print("=" * 60)

    while True:
        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        start = time.perf_counter()

        answer, sources = answer_question(question, document_hint=document_hint)

        elapsed_ms = (time.perf_counter() - start) * 1000

        print("\nAnswer:")

        print(answer)

        if sources:
            print("\nSources:")

            for source in sources:
                print(
                    f"[{source['citation']}] "
                    f"{source['filename']}"
                    f" | Page: {source['page']}"
                    f" | Chunk: {source['chunk_index']}"
                    f" | Similarity: {source['score']:.4f}"
                )

        print(f"\nTotal latency: {elapsed_ms:.2f} ms")

        print("-" * 60)
