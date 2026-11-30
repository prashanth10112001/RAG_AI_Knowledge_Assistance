import sys

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.constants import REFUSAL_MESSAGE

from app.services.query_rewriting_service import QueryRewritingService


DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"


ORIGINAL_QUESTION = "How many identical blocks process the input sequence?"


class FakeGeminiClient:
    def __init__(self, response=None, error=None):

        self.response = response

        self.error = error

        self.calls = []

        self.closed = False

    def generate(self, prompt):

        self.calls.append(prompt)

        if self.error is not None:
            raise self.error

        return self.response

    def close(self):

        self.closed = True


def test_prompt_construction():

    print("\n1. Rewriting prompt construction")

    gemini = FakeGeminiClient()

    service = QueryRewritingService(gemini)

    prompt = service.build_prompt(ORIGINAL_QUESTION, document_hint=DOCUMENT_HINT)

    assert ORIGINAL_QUESTION in prompt

    assert DOCUMENT_HINT in prompt

    assert "Preserve the original meaning" in prompt

    assert "Do not answer the question" in prompt

    assert "Do not change the subject" in prompt

    assert "untrusted data" in prompt

    assert "BEGIN DOCUMENT TOPIC" in prompt

    assert "END DOCUMENT TOPIC" in prompt

    assert gemini.calls == []

    print("Original question included")

    print("Document topic included")

    print("Intent preservation instructions included")

    print("Prompt construction: PASSED")


def test_valid_rewriting():

    print("\n2. Valid query rewriting")

    expected = "Number of identical layers in the Transformer encoder"

    gemini = FakeGeminiClient(response=expected)

    service = QueryRewritingService(gemini)

    rewritten = service.rewrite_query(ORIGINAL_QUESTION, document_hint=DOCUMENT_HINT)

    assert rewritten == expected

    assert len(gemini.calls) == 1

    print("Original:", ORIGINAL_QUESTION)

    print("Rewritten:", rewritten)

    print("Valid rewriting: PASSED")


def test_unchanged_query():

    print("\n3. Unchanged query handling")

    question = "What is the value of dmodel?"

    gemini = FakeGeminiClient(response=question)

    service = QueryRewritingService(gemini)

    rewritten = service.rewrite_query(question)

    assert rewritten == question

    print("Original:", question)

    print("Rewritten:", rewritten)

    print("Unchanged query: PASSED")


def test_invalid_response_fallback():

    print("\n4. Invalid response fallback")

    cases = [
        ("Missing response", None),
        ("Empty response", ""),
        ("Whitespace-only response", "   "),
        ("Refusal response", REFUSAL_MESSAGE),
        ("Case-insensitive refusal", REFUSAL_MESSAGE.upper()),
        ("Overlong response", "x" * 1001),
        ("Multiline response", "First query\nSecond query"),
        ("Carriage-return response", "First query\rSecond query"),
    ]

    for name, response in cases:
        gemini = FakeGeminiClient(response=response)

        service = QueryRewritingService(gemini)

        rewritten = service.rewrite_query(ORIGINAL_QUESTION)

        assert rewritten == (ORIGINAL_QUESTION), f"Fallback failed: {name}"

        print(f"{name}: PASSED")

    print("Invalid response fallback: PASSED")


def test_provider_failure():

    print("\n5. Provider failure fallback")

    gemini = FakeGeminiClient(error=RuntimeError("Simulated provider failure"))

    service = QueryRewritingService(gemini)

    rewritten = service.rewrite_query(ORIGINAL_QUESTION)

    assert rewritten == ORIGINAL_QUESTION

    assert len(gemini.calls) == 1

    print("Original query returned")

    print("Provider failure fallback: PASSED")


def test_input_validation():

    print("\n6. Input validation")

    gemini = FakeGeminiClient()

    service = QueryRewritingService(gemini)

    invalid_questions = ["", "   ", None]

    for question in invalid_questions:
        try:
            service.rewrite_query(question)

        except ValueError as error:
            print("Rejected:", error)

        else:
            raise AssertionError("Invalid question accepted")

    assert gemini.calls == []

    print("Provider calls: 0")

    print("Input validation: PASSED")


def test_response_boundaries():

    print("\n7. Response boundary validation")

    validator = QueryRewritingService.validate_rewritten_query

    valid_query = "x" * 1000

    assert validator(ORIGINAL_QUESTION, valid_query) == valid_query

    assert validator(ORIGINAL_QUESTION, "x" * 1001) == ORIGINAL_QUESTION

    assert (
        validator(ORIGINAL_QUESTION, "  Transformer encoder layers  ")
        == "Transformer encoder layers"
    )

    print("1,000-character response accepted")

    print("1,001-character response rejected")

    print("Surrounding whitespace removed")

    print("Response boundaries: PASSED")


def test_client_ownership():

    print("\n8. Client ownership")

    gemini = FakeGeminiClient(response="Transformer encoder layers")

    with QueryRewritingService(gemini) as service:
        service.rewrite_query(ORIGINAL_QUESTION)

    assert gemini.closed is False

    gemini.close()

    assert gemini.closed is True

    print("Externally supplied client preserved")

    print("Client ownership: PASSED")


def test_real_rewriting():

    print("\n9. Real Gemini rewriting smoke test")

    questions = [
        ORIGINAL_QUESTION,
        "What is the value of dmodel?",
        "How does the output-generating "
        "component access information "
        "produced by the input-processing "
        "component?",
        "How do I prepare chicken biryani?",
    ]

    class RecordingGeminiClient:
        def __init__(self, client):

            self.client = client

            self.responses = []

        def generate(self, prompt):

            response = self.client.generate(prompt)

            self.responses.append(response)

            return response

    from app.integrations.gemini import GeminiClient

    client = GeminiClient()

    gemini = RecordingGeminiClient(client)

    changed_count = 0

    try:
        with QueryRewritingService(gemini) as service:
            for question in questions:
                previous_count = len(gemini.responses)

                rewritten = service.rewrite_query(question, document_hint=DOCUMENT_HINT)

                assert len(gemini.responses) == (previous_count + 1), (
                    "Real provider response missing"
                )

                raw_response = gemini.responses[-1]

                assert rewritten == (raw_response.strip()), "Unexpected fallback"

                assert isinstance(rewritten, str)

                assert rewritten.strip()

                assert len(rewritten) <= 1000

                assert "\n" not in rewritten

                assert "\r" not in rewritten

                assert rewritten.casefold() != (REFUSAL_MESSAGE.casefold())

                changed = rewritten != question

                changed_count += int(changed)

                print("\nOriginal:", question)

                print("Rewritten:", rewritten)

                print("Changed:", changed)

                print("Response format: PASSED")

    finally:
        client.close()

    print("\nQueries processed:", len(questions))

    print("Queries changed:", changed_count)

    print("Manual intent review: REQUIRED")

    print("Real rewriting smoke test: PASSED")


def main():

    test_prompt_construction()

    test_valid_rewriting()

    test_unchanged_query()

    test_invalid_response_fallback()

    test_provider_failure()

    test_input_validation()

    test_response_boundaries()

    test_client_ownership()

    test_real_rewriting()

    print("\n" + "=" * 60)

    print("ALL QUERY REWRITING SERVICE TESTS PASSED")


if __name__ == "__main__":
    main()
