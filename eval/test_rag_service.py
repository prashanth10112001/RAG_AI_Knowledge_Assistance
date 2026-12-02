import sys

from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.core.constants import REFUSAL_MESSAGE

from app.integrations.gemini import GeminiClient

from app.services.rag_service import RAGService


QUESTION = "How many layers are in the Transformer encoder?"

DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"

MOCK_WORKSPACE_ID = uuid4()

MOCK_DOCUMENT_ID = uuid4()


def create_context():

    return [
        {
            "chunk_id": 20,
            "document_id": MOCK_DOCUMENT_ID,
            "filename": "sample.pdf",
            "page": 2,
            "chunk_index": 0,
            "text": ("The encoder consists of six identical layers."),
            "score": 0.789136,
            "rrf_score": 0.0325,
        },
        {
            "chunk_id": 22,
            "document_id": MOCK_DOCUMENT_ID,
            "filename": "sample.pdf",
            "page": 3,
            "chunk_index": 1,
            "text": ("Each encoder layer uses multi-head attention."),
            "score": 0.768693,
            "rrf_score": 0.0315,
        },
    ]


def create_mock_service():

    gemini = Mock(spec=GeminiClient)

    service = RAGService(gemini)

    service.retrieval_service = Mock()

    service.generation_service = Mock()

    return service, gemini


def assert_workspace_scope(service):

    retrieval = service.retrieval_service.retrieve_with_guardrail

    retrieval.assert_called_once()

    assert retrieval.call_args.kwargs["workspace_id"] == MOCK_WORKSPACE_ID


def test_dependency_composition():

    print("\n1. Dependency composition")

    gemini = Mock(spec=GeminiClient)

    with RAGService(gemini) as service:
        assert service.embedding_service.gemini is gemini

        assert service.rewriting_service.gemini is gemini

        assert service.generation_service.gemini is gemini

        assert service.retrieval_service.embedding_service is service.embedding_service

        assert service.retrieval_service.rewriting_service is service.rewriting_service

    gemini.close.assert_not_called()

    print("Shared Gemini client: VERIFIED")

    print("Retrieval dependencies: VERIFIED")

    print("Dependency composition: PASSED")


def test_successful_answer():

    print("\n2. Successful RAG answer")

    service, gemini = create_mock_service()

    context = create_context()

    service.retrieval_service.retrieve_with_guardrail.return_value = context

    service.generation_service.generate_answer.return_value = (
        "The encoder has six identical layers [1]."
    )

    with service:
        answer, citations = service.answer_question(
            QUESTION,
            document_id=MOCK_DOCUMENT_ID,
            workspace_id=MOCK_WORKSPACE_ID,
        )

    assert answer == ("The encoder has six identical layers [1].")

    assert len(citations) == 1

    assert citations[0]["citation"] == 1

    assert citations[0]["filename"] == "sample.pdf"

    assert citations[0]["page"] == 2

    assert citations[0]["chunk_index"] == context[0]["chunk_index"]

    assert citations[0]["text"] == context[0]["text"]

    assert citations[0]["score"] == context[0]["score"]

    assert_workspace_scope(service)

    retrieval_call = service.retrieval_service.retrieve_with_guardrail.call_args

    assert retrieval_call.kwargs["document_id"] == MOCK_DOCUMENT_ID

    service.generation_service.generate_answer.assert_called_once_with(
        QUESTION,
        context,
    )

    gemini.embed.assert_not_called()

    gemini.generate.assert_not_called()

    print("Answer:", answer)

    print("Valid citations:", len(citations))

    print("Workspace scope forwarded: VERIFIED")

    print("Document scope forwarded: VERIFIED")

    print("Successful answer: PASSED")


def test_retrieval_refusal():

    print("\n3. Retrieval guardrail refusal")

    service, gemini = create_mock_service()

    service.retrieval_service.retrieve_with_guardrail.return_value = []

    with service:
        answer, citations = service.answer_question(
            "How do I prepare chicken biryani?",
            workspace_id=MOCK_WORKSPACE_ID,
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    assert_workspace_scope(service)

    service.generation_service.generate_answer.assert_not_called()

    gemini.embed.assert_not_called()

    gemini.generate.assert_not_called()

    print("Answer:", answer)

    print("Generation calls: 0")

    print("Retrieval refusal: PASSED")


def test_generation_refusal():

    print("\n4. Generation refusal")

    service, _ = create_mock_service()

    context = create_context()

    question = "What is the training cost in USD?"

    service.retrieval_service.retrieve_with_guardrail.return_value = context

    service.generation_service.generate_answer.return_value = REFUSAL_MESSAGE

    with service:
        answer, citations = service.answer_question(
            question,
            workspace_id=MOCK_WORKSPACE_ID,
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    assert_workspace_scope(service)

    service.generation_service.generate_answer.assert_called_once_with(
        question,
        context,
    )

    print("Answer:", answer)

    print("Generation refusal: PASSED")


def test_invalid_citation_refusal():

    print("\n5. Invalid citation refusal")

    service, _ = create_mock_service()

    service.retrieval_service.retrieve_with_guardrail.return_value = create_context()

    service.generation_service.generate_answer.return_value = (
        "The encoder contains six layers [99]."
    )

    with service:
        answer, citations = service.answer_question(
            QUESTION,
            workspace_id=MOCK_WORKSPACE_ID,
        )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    assert_workspace_scope(service)

    print("Invalid generated citation rejected")

    print("Answer:", answer)

    print("Invalid citation refusal: PASSED")


def test_grouped_citations():

    print("\n6. Grouped citation normalization")

    service, _ = create_mock_service()

    context = create_context()

    service.retrieval_service.retrieve_with_guardrail.return_value = context

    service.generation_service.generate_answer.return_value = (
        "The encoder has six layers and uses multi-head attention [1, 2]."
    )

    with service:
        answer, citations = service.answer_question(
            QUESTION,
            workspace_id=MOCK_WORKSPACE_ID,
        )

    assert "[1][2]" in answer

    assert [citation["citation"] for citation in citations] == [1, 2]

    assert_workspace_scope(service)

    for citation, source in zip(
        citations,
        context,
        strict=True,
    ):
        assert citation["filename"] == source["filename"]

        assert citation["page"] == source["page"]

        assert citation["chunk_index"] == source["chunk_index"]

        assert citation["text"] == source["text"]

        assert citation["score"] == source["score"]

    print("Answer:", answer)

    print("Valid citations:", len(citations))

    print("Citation metadata preserved: VERIFIED")

    print("Grouped citations: PASSED")


def test_parameter_forwarding():

    print("\n7. Retrieval parameter forwarding")

    service, _ = create_mock_service()

    context = create_context()

    service.retrieval_service.retrieve_with_guardrail.return_value = context

    service.generation_service.generate_answer.return_value = (
        "Six identical layers [1]."
    )

    with service:
        service.answer_question(
            QUESTION,
            top_k=3,
            document_id=MOCK_DOCUMENT_ID,
            document_hint=DOCUMENT_HINT,
            rewriting_enabled=False,
            similarity_threshold=0.70,
            workspace_id=MOCK_WORKSPACE_ID,
        )

    service.retrieval_service.retrieve_with_guardrail.assert_called_once_with(
        QUESTION,
        top_k=3,
        document_id=MOCK_DOCUMENT_ID,
        document_hint=DOCUMENT_HINT,
        rewriting_enabled=False,
        similarity_threshold=0.70,
        workspace_id=MOCK_WORKSPACE_ID,
    )

    service.generation_service.generate_answer.assert_called_once_with(
        QUESTION,
        context,
    )

    print("Top-K forwarded")

    print("Workspace scope forwarded")

    print("Document scope forwarded")

    print("Document hint forwarded")

    print("Rewriting configuration forwarded")

    print("Similarity threshold forwarded")

    print("Parameter forwarding: PASSED")


def test_original_question_preserved():

    print("\n8. Original question preservation")

    service, _ = create_mock_service()

    question = "What is the width of its internal representation?"

    context = [
        {
            "chunk_id": 29,
            "document_id": MOCK_DOCUMENT_ID,
            "filename": "sample.pdf",
            "page": 4,
            "chunk_index": 0,
            "text": "The model dimension is 512.",
            "score": 0.74,
        }
    ]

    service.retrieval_service.retrieve_with_guardrail.return_value = context

    service.generation_service.generate_answer.return_value = (
        "The model dimension is 512 [1]."
    )

    with service:
        answer, citations = service.answer_question(
            f"  {question}  ",
            document_hint=DOCUMENT_HINT,
            workspace_id=MOCK_WORKSPACE_ID,
        )

    service.retrieval_service.retrieve_with_guardrail.assert_called_once_with(
        question,
        top_k=settings.top_k,
        document_id=None,
        document_hint=DOCUMENT_HINT,
        rewriting_enabled=settings.query_rewriting_enabled,
        similarity_threshold=settings.similarity_threshold,
        workspace_id=MOCK_WORKSPACE_ID,
    )

    service.generation_service.generate_answer.assert_called_once_with(
        question,
        context,
    )

    assert "512" in answer

    assert len(citations) == 1

    print("Original question passed to retrieval")

    print("Original question passed to generation")

    print("Original question preservation: PASSED")


def test_input_validation():

    print("\n9. Input validation")

    service, gemini = create_mock_service()

    cases = [
        ("", {}),
        ("   ", {}),
        (None, {}),
        (QUESTION, {"top_k": 0}),
        (QUESTION, {"top_k": -1}),
        (QUESTION, {"top_k": 2.5}),
        (QUESTION, {"top_k": True}),
        (
            QUESTION,
            {"similarity_threshold": -0.1},
        ),
        (
            QUESTION,
            {"similarity_threshold": 1.1},
        ),
    ]

    with service:
        for question, kwargs in cases:
            try:
                service.answer_question(
                    question,
                    workspace_id=MOCK_WORKSPACE_ID,
                    **kwargs,
                )

            except ValueError as error:
                print("Rejected:", error)

            else:
                raise AssertionError("Invalid input accepted")

    service.retrieval_service.retrieve_with_guardrail.assert_not_called()

    service.generation_service.generate_answer.assert_not_called()

    gemini.embed.assert_not_called()

    gemini.generate.assert_not_called()

    print("Retrieval calls: 0")

    print("Generation calls: 0")

    print("Input validation: PASSED")


def test_error_propagation():

    print("\n10. Operational error propagation")

    service, _ = create_mock_service()

    service.retrieval_service.retrieve_with_guardrail.side_effect = RuntimeError(
        "Simulated database failure"
    )

    with service:
        try:
            service.answer_question(
                QUESTION,
                workspace_id=MOCK_WORKSPACE_ID,
            )

        except RuntimeError as error:
            assert str(error) == ("Simulated database failure")

            print("Retrieval error propagated")

        else:
            raise AssertionError("Retrieval error was suppressed")

    assert_workspace_scope(service)

    service.generation_service.generate_answer.assert_not_called()

    service, _ = create_mock_service()

    service.retrieval_service.retrieve_with_guardrail.return_value = create_context()

    service.generation_service.generate_answer.side_effect = RuntimeError(
        "Simulated Gemini failure"
    )

    with service:
        try:
            service.answer_question(
                QUESTION,
                workspace_id=MOCK_WORKSPACE_ID,
            )

        except RuntimeError as error:
            assert str(error) == ("Simulated Gemini failure")

            print("Generation error propagated")

        else:
            raise AssertionError("Generation error was suppressed")

    assert_workspace_scope(service)

    service.generation_service.generate_answer.assert_called_once()

    print("Operational error propagation: PASSED")


def test_owned_client_cleanup():

    print("\n11. Owned client cleanup")

    gemini = Mock(spec=GeminiClient)

    with patch(
        "app.services.rag_service.GeminiClient",
        return_value=gemini,
    ) as factory:
        with RAGService() as service:
            assert service.gemini is gemini

            factory.assert_called_once()

        gemini.close.assert_called_once()

        service.close()

        service.close()

        gemini.close.assert_called_once()

    print("Owned client closed exactly once")

    print("Repeated close operations safe")

    print("Owned client cleanup: PASSED")


def test_external_client_ownership():

    print("\n12. External client ownership")

    gemini = Mock(spec=GeminiClient)

    with RAGService(gemini) as service:
        assert service.gemini is gemini

    service.close()

    gemini.close.assert_not_called()

    print("Externally supplied client preserved")

    print("External client ownership: PASSED")


def test_exception_cleanup():

    print("\n13. Exception cleanup")

    gemini = Mock(spec=GeminiClient)

    with patch(
        "app.services.rag_service.GeminiClient",
        return_value=gemini,
    ):
        try:
            with RAGService():
                raise RuntimeError("Simulated workflow failure")

        except RuntimeError as error:
            assert str(error) == ("Simulated workflow failure")

        else:
            raise AssertionError("Workflow exception suppressed")

    gemini.close.assert_called_once()

    print("Owned client closed after exception")

    print("Exception propagated")

    print("Exception cleanup: PASSED")


def test_closed_service():

    print("\n14. Closed service protection")

    service, gemini = create_mock_service()

    service.close()

    try:
        service.answer_question(
            QUESTION,
            workspace_id=MOCK_WORKSPACE_ID,
        )

    except RuntimeError as error:
        assert str(error) == ("RAGService is closed")

        print("Closed service rejected")

    else:
        raise AssertionError("Closed service accepted a request")

    service.retrieval_service.retrieve_with_guardrail.assert_not_called()

    service.generation_service.generate_answer.assert_not_called()

    gemini.embed.assert_not_called()

    gemini.generate.assert_not_called()

    print("Closed service protection: PASSED")


def test_mandatory_workspace_scope():

    print("\n15. Mandatory workspace scope")

    service, gemini = create_mock_service()

    with service:
        try:
            # Intentionally omit workspace_id.

            service.answer_question(
                QUESTION,
                document_id=MOCK_DOCUMENT_ID,
            )

        except TypeError as error:
            assert "workspace_id" in str(error)

            print("Missing workspace ID rejected")

        else:
            raise AssertionError("Unscoped RAG execution was accepted")

    service.retrieval_service.retrieve_with_guardrail.assert_not_called()

    service.generation_service.generate_answer.assert_not_called()

    gemini.embed.assert_not_called()

    gemini.generate.assert_not_called()

    print("Retrieval calls: 0")

    print("Generation calls: 0")

    print("Mandatory workspace scope: PASSED")


def main():

    print("WORKSPACE-SCOPED RAG SERVICE REGRESSION")

    test_dependency_composition()

    test_successful_answer()

    test_retrieval_refusal()

    test_generation_refusal()

    test_invalid_citation_refusal()

    test_grouped_citations()

    test_parameter_forwarding()

    test_original_question_preserved()

    test_input_validation()

    test_error_propagation()

    test_owned_client_cleanup()

    test_external_client_ownership()

    test_exception_cleanup()

    test_closed_service()

    test_mandatory_workspace_scope()

    print("\n" + "=" * 60)

    print("ALL RAG SERVICE TESTS PASSED")


if __name__ == "__main__":
    main()
