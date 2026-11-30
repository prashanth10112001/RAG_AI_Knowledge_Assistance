import sys

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.constants import REFUSAL_MESSAGE

from app.services.citation_service import CitationService

from legacy.rag import (
    normalize_citations as original_normalize,
    validate_citations as original_validate,
)


def create_test_context():

    return [
        {
            "chunk_id": 20,
            "filename": "sample.pdf",
            "page": 2,
            "chunk_index": 0,
            "text": ("The encoder consists of six identical layers."),
            "score": 0.7891,
        },
        {
            "chunk_id": 22,
            "filename": "sample.pdf",
            "page": 3,
            "chunk_index": 1,
            "text": ("Each layer uses multi-head attention."),
            "score": 0.7687,
        },
        {
            "chunk_id": 34,
            "filename": "sample.pdf",
            "page": 5,
            "chunk_index": 2,
            "text": ("The model uses positional encoding."),
            "score": 0.7265,
        },
    ]


def test_normalization():

    print("\n1. Citation normalization")

    cases = [
        ("Answer [1].", "Answer [1]."),
        ("Answer [1,2].", "Answer [1][2]."),
        ("Answer [1, 2, 3].", "Answer [1][2][3]."),
        ("Answer [3, 1, 2].", "Answer [3][1][2]."),
        ("Answer [1, 1].", "Answer [1][1]."),
        ("Answer [1, 2] and [3, 2].", "Answer [1][2] and [3][2]."),
    ]

    for original, expected in cases:
        normalized = CitationService.normalize_citations(original)

        assert normalized == expected

        print(f"{original} -> {normalized}")

    print("Citation normalization: PASSED")


def test_valid_citations():

    print("\n2. Valid citation preservation")

    context = create_test_context()

    original_answer = "The encoder has six layers [1]. It uses attention [2]."

    answer, citations = CitationService.validate_citations(original_answer, context)

    assert answer == original_answer

    assert len(citations) == 2

    assert [citation["citation"] for citation in citations] == [1, 2]

    print("Answer:", answer)

    print("Valid citations:", len(citations))

    print("Valid citation preservation: PASSED")


def test_invalid_citation_removal():

    print("\n3. Invalid citation removal")

    answer, citations = CitationService.validate_citations(
        "The encoder has six layers [1, 99]. It uses attention [0, 2].",
        create_test_context(),
    )

    assert "[99]" not in answer

    assert "[0]" not in answer

    assert "[1]" in answer

    assert "[2]" in answer

    assert [citation["citation"] for citation in citations] == [1, 2]

    print("Cleaned answer:", answer)

    print("Invalid citation removal: PASSED")


def test_missing_citations():

    print("\n4. Missing citation refusal")

    answer, citations = CitationService.validate_citations(
        "The encoder has six layers.", create_test_context()
    )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    print("Answer:", answer)

    print("Missing citation refusal: PASSED")


def test_all_invalid_citations():

    print("\n5. All-invalid citation refusal")

    answer, citations = CitationService.validate_citations(
        "The encoder has six layers [0, 99, 100].", create_test_context()
    )

    assert answer == REFUSAL_MESSAGE

    assert citations == []

    print("Answer:", answer)

    print("All-invalid citation refusal: PASSED")


def test_duplicate_citations():

    print("\n6. Duplicate citation handling")

    answer, citations = CitationService.validate_citations(
        "Claim A [2]. Claim B [1]. Claim C [2]. Claim D [1].", create_test_context()
    )

    assert answer.count("[1]") == 2

    assert answer.count("[2]") == 2

    assert len(citations) == 2

    assert [citation["citation"] for citation in citations] == [1, 2]

    print("Inline references preserved")

    print("Source metadata deduplicated")

    print("Duplicate citation handling: PASSED")


def test_source_mapping():

    print("\n7. Citation source metadata")

    context = create_test_context()

    answer, citations = CitationService.validate_citations(
        "The model uses positional encoding [3].", context
    )

    assert len(citations) == 1

    citation = citations[0]

    expected = context[2]

    assert citation == {
        "citation": 3,
        "filename": expected["filename"],
        "page": expected["page"],
        "chunk_index": expected["chunk_index"],
        "text": expected["text"],
        "score": expected["score"],
    }

    print("Citation number:", citation["citation"])

    print("Filename:", citation["filename"])

    print("Page:", citation["page"])

    print("Chunk index:", citation["chunk_index"])

    print("Similarity:", citation["score"])

    print("Text:", citation["text"])

    print("Source metadata: PASSED")


def test_refusal_and_empty_inputs():

    print("\n8. Refusal and empty inputs")

    context = create_test_context()

    cases = [
        (REFUSAL_MESSAGE, context),
        ("", context),
        ("   ", context),
        ("Answer [1].", []),
        (REFUSAL_MESSAGE, []),
    ]

    for raw_answer, chunks in cases:
        answer, citations = CitationService.validate_citations(raw_answer, chunks)

        assert answer == REFUSAL_MESSAGE

        assert citations == []

    print("Explicit refusal preserved")

    print("Empty answers rejected")

    print("Empty context rejected")

    print("Refusal and empty inputs: PASSED")


def test_multiline_answer():

    print("\n9. Multiline answer preservation")

    original = (
        "The encoder architecture:\n\n"
        "- Six identical layers [1].\n"
        "- Multi-head attention [2]."
    )

    answer, citations = CitationService.validate_citations(
        original, create_test_context()
    )

    assert answer == original

    assert len(citations) == 2

    print(answer)

    print("Multiline preservation: PASSED")


def test_original_parity():

    print("\n10. Original citation behavior parity")

    context = create_test_context()

    normalization_cases = [
        "Answer [1].",
        "Answer [1, 2].",
        "Answer [3, 1, 2].",
        "Answer [1, 1].",
    ]

    for case in normalization_cases:
        old = original_normalize(case)

        new = CitationService.normalize_citations(case)

        assert old == new, f"Normalization mismatch:\nOld: {old}\nNew: {new}"

    print("Normalization comparisons:", len(normalization_cases))

    validation_cases = [
        "The encoder has six layers [1].",
        "The encoder uses attention [1, 2].",
        "Answer [2]. Another answer [1].",
        "Answer [1]. Another answer [1].",
        "Answer without citations.",
        "Invalid source [99].",
        REFUSAL_MESSAGE,
    ]

    for case in validation_cases:
        old_answer, old_citations = original_validate(case, context)

        new_answer, new_citations = CitationService.validate_citations(case, context)

        assert old_answer == new_answer, (
            f"Answer mismatch:\nOld: {old_answer}\nNew: {new_answer}"
        )

        assert old_citations == new_citations, "Citation metadata mismatch"

    print("Validation comparisons:", len(validation_cases))

    print("Original citation parity: PASSED")


def main():

    test_normalization()

    test_valid_citations()

    test_invalid_citation_removal()

    test_missing_citations()

    test_all_invalid_citations()

    test_duplicate_citations()

    test_source_mapping()

    test_refusal_and_empty_inputs()

    test_multiline_answer()

    test_original_parity()

    print("\n" + "=" * 60)

    print("ALL CITATION SERVICE TESTS PASSED")


if __name__ == "__main__":
    main()
