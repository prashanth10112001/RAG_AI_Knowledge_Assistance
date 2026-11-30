import re

from app.core.constants import REFUSAL_MESSAGE


class CitationService:
    GROUPED_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")

    CITATION_PATTERN = re.compile(r"\[(\d+)\]")

    @classmethod
    def normalize_citations(cls, answer: str) -> str:

        def replace_group(match):

            citation_numbers = match.group(1).split(",")

            return "".join(f"[{number.strip()}]" for number in citation_numbers)

        return cls.GROUPED_CITATION_PATTERN.sub(replace_group, answer)

    @classmethod
    def validate_citations(
        cls, answer: str, retrieved_chunks: list[dict]
    ) -> tuple[str, list[dict]]:

        if not isinstance(answer, str) or not answer.strip():
            return REFUSAL_MESSAGE, []

        answer = answer.strip()

        if answer == REFUSAL_MESSAGE:
            return REFUSAL_MESSAGE, []

        if not retrieved_chunks:
            return REFUSAL_MESSAGE, []

        # Step 1: Normalize grouped citations.

        answer = cls.normalize_citations(answer)

        # Step 2: Identify valid citation numbers.

        valid_citations = set()

        total_chunks = len(retrieved_chunks)

        def validate_reference(match):

            citation_number = int(match.group(1))

            if 1 <= citation_number <= total_chunks:
                valid_citations.add(citation_number)

                return f"[{citation_number}]"

            return ""

        # Step 3: Remove invalid references.

        answer = cls.CITATION_PATTERN.sub(validate_reference, answer)

        # Step 4: Clean whitespace left behind
        # after removing invalid references.

        answer = re.sub(r"[ \t]{2,}", " ", answer)

        answer = re.sub(r"[ \t]+([.,!?;:])", r"\1", answer)

        answer = answer.strip()

        # Step 5: Enforce citation requirement.

        if not valid_citations:
            return REFUSAL_MESSAGE, []

        # Step 6: Map citation numbers to
        # their corresponding retrieved chunks.

        citations = []

        for citation_number in sorted(valid_citations):
            chunk = retrieved_chunks[citation_number - 1]

            citations.append(
                {
                    "citation": citation_number,
                    "filename": chunk["filename"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"],
                    "score": float(chunk["score"]),
                }
            )

        return answer, citations
