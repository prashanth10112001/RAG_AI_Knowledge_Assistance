import argparse

from uuid import UUID
import sys
import re
import json
import time
import statistics

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sqlalchemy import select
from test_legacy_independence import is_legacy_import

from app.repositories.workspace_repository import WorkspaceRepository


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings
from app.core.constants import REFUSAL_MESSAGE

from app.db.session import engine, SessionLocal

from app.models.chunk import Chunk

from app.integrations.gemini import GeminiClient

from app.repositories.document_repository import DocumentRepository

from app.repositories.chunk_repository import ChunkRepository

from app.services.rag_service import RAGService


DATASET_PATH = ROOT_DIR / "eval" / "dataset_v2.json"

# RESULT_PATH = ROOT_DIR / "eval" / "results" / "final_modular.json"
RESULT_PATH = ROOT_DIR / "eval" / "results" / "final_workspace_scoped.json"

DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"


class EvaluationGeminiClient(GeminiClient):
    def __init__(self):

        super().__init__()

        self.calls = Counter({"embedding": 0, "rewriting": 0, "generation": 0})

    def embed(self, texts, task_type):

        assert engine.pool.checkedout() == 0

        self.calls["embedding"] += 1

        return super().embed(texts, task_type)

    def generate(self, prompt):

        assert engine.pool.checkedout() == 0

        if prompt.startswith("You are a search query optimization assistant"):
            self.calls["rewriting"] += 1

        elif prompt.startswith("You are an AI knowledge assistant"):
            self.calls["generation"] += 1

        else:
            raise AssertionError("Unexpected generation prompt type")

        return super().generate(prompt)


def load_dataset():

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if isinstance(dataset, dict):
        for key in ("questions", "test_cases", "dataset", "items"):
            if isinstance(dataset.get(key), list):
                dataset = dataset[key]

                break

    if not isinstance(dataset, list):
        raise ValueError("Unsupported dataset structure")

    assert len(dataset) == 18

    normalized = []

    for item in dataset:
        question_id = item.get("id")

        question = item.get("question")

        answerable = item.get("answerable", item.get("is_answerable"))

        if type(answerable) is not bool:
            raise ValueError(f"Missing answerability label: {item}")

        gold_answer = item.get(
            "expected_answer", item.get("gold_answer", item.get("answer"))
        )

        gold_pages = item.get(
            "expected_pages",
            item.get("gold_pages", item.get("relevant_pages", item.get("pages"))),
        )

        if not answerable and gold_pages is None:
            gold_pages = []

        if isinstance(gold_pages, int):
            gold_pages = [gold_pages]

        if not isinstance(question, str):
            raise ValueError(f"Invalid question: {item}")

        if not question.strip():
            raise ValueError(f"Empty question: {item}")

        if question_id is None:
            raise ValueError(f"Missing question ID: {item}")

        if answerable:
            if not gold_answer:
                raise ValueError(f"Missing gold answer: {item}")

            if not gold_pages:
                raise ValueError(f"Missing gold pages: {item}")

        if not isinstance(gold_pages, list):
            raise ValueError(f"Invalid gold pages: {item}")

        normalized.append(
            {
                "id": question_id,
                "question": question,
                "answerable": answerable,
                "gold_answer": gold_answer,
                "gold_pages": [int(page) for page in gold_pages],
            }
        )

    assert len({item["id"] for item in normalized}) == 18

    assert sum(item["answerable"] for item in normalized) == 13

    print("Dataset:", DATASET_PATH.name)

    print("Questions:", len(normalized))

    print("Answerable: 13")

    print("Unanswerable: 5")

    print("Dataset validation: PASSED")

    return normalized


def get_database_state(*, workspace_id: UUID):

    with SessionLocal() as session:
        workspaces = WorkspaceRepository(session)

        workspace = workspaces.get_by_id(workspace_id)

        if workspace is None:
            raise ValueError("Evaluation workspace not found")

        documents = DocumentRepository(session)

        chunks = ChunkRepository(session)

        document_count = documents.count_documents(workspace_id=workspace_id)

        assert document_count == 1

        document = documents.list_documents(workspace_id=workspace_id)[0]

        assert document.filename == "sample.pdf"

        return {
            "workspace_id": str(workspace_id),
            "document_id": str(document.id),
            "file_hash": document.file_hash,
            "documents": document_count,
            "chunks": chunks.count_chunks(workspace_id=workspace_id),
            "chunk_size": document.chunk_size,
            "chunk_overlap": document.chunk_overlap,
            "embedding_model": document.embedding_model,
        }


def serialize_chunk(chunk):

    result = dict(chunk)

    if "document_id" in result:
        result["document_id"] = str(result["document_id"])

    for field in ("score", "rrf_score", "keyword_score"):
        if field in result:
            result[field] = float(result[field])

    return result


def verify_citation_integrity(
    answer,
    citations,
    retrieved_chunks,
    document_id,
    *,
    workspace_id: UUID,
):

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        for source in retrieved_chunks:
            stored_chunk = repository.get_by_id(
                source["chunk_id"],
                workspace_id=workspace_id,
            )

            assert stored_chunk is not None

            assert stored_chunk.document_id == document_id

            assert stored_chunk.content == source["text"]

    if answer == REFUSAL_MESSAGE:
        assert citations == []

        return True

    assert citations

    inline_references = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}

    metadata_references = {citation["citation"] for citation in citations}

    assert inline_references == metadata_references

    assert len(citations) == len(metadata_references)

    with SessionLocal() as session:
        repository = ChunkRepository(session)
        for citation in citations:
            number = citation["citation"]

            assert 1 <= number <= len(retrieved_chunks)

            source = retrieved_chunks[number - 1]

            assert citation["filename"] == source["filename"]

            assert citation["page"] == source["page"]

            assert citation["chunk_index"] == source["chunk_index"]

            assert citation["text"] == source["text"]

            assert np.isclose(citation["score"], source["score"], atol=1e-6, rtol=0)

            stored_chunk = repository.get_by_id(
                source["chunk_id"],
                workspace_id=workspace_id,
            )

            assert stored_chunk is not None

            assert stored_chunk.document_id == document_id

            assert stored_chunk.page_number == citation["page"]

            assert stored_chunk.chunk_index == citation["chunk_index"]

            assert stored_chunk.content == citation["text"]

    return True


def calculate_retrieval_metrics(gold_pages, retrieved_chunks):

    retrieved_pages = [chunk["page"] for chunk in retrieved_chunks]

    if not gold_pages:
        return None, None

    gold_pages = set(gold_pages)

    hit = any(page in gold_pages for page in retrieved_pages)

    reciprocal_rank = 0.0

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in gold_pages:
            reciprocal_rank = 1 / rank

            break

    return int(hit), reciprocal_rank


def evaluate_question(
    service,
    gemini,
    item,
    document_id,
    *,
    workspace_id: UUID,
):

    print("\n" + "-" * 60)

    print("Question ID:", item["id"])

    print("Question:", item["question"])

    print("Answerable:", item["answerable"])

    print("Gold answer:", item["gold_answer"])

    print("Gold pages:", item["gold_pages"])

    captured = {
        "retrieved_chunks": [],
        "raw_answer": None,
        "selected_query": None,
        "top_vector_similarity": None,
    }

    original_select = service.retrieval_service.select_search_query

    original_retrieve = service.retrieval_service.retrieve_with_guardrail

    original_generate = service.generation_service.generate_answer

    def capture_selection(*args, **kwargs):

        query, embedding, results = original_select(*args, **kwargs)

        captured["selected_query"] = query

        captured["top_vector_similarity"] = (
            float(results[0]["score"]) if results else 0.0
        )

        return query, embedding, results

    def capture_retrieval(*args, **kwargs):

        chunks = original_retrieve(*args, **kwargs)

        captured["retrieved_chunks"] = chunks

        return chunks

    def capture_generation(*args, **kwargs):

        answer = original_generate(*args, **kwargs)

        captured["raw_answer"] = answer

        return answer

    calls_before = gemini.calls.copy()

    start = time.perf_counter()

    with (
        patch.object(
            service.retrieval_service,
            "select_search_query",
            side_effect=capture_selection,
        ),
        patch.object(
            service.retrieval_service,
            "retrieve_with_guardrail",
            side_effect=capture_retrieval,
        ),
        patch.object(
            service.generation_service,
            "generate_answer",
            side_effect=capture_generation,
        ),
    ):
        answer, citations = service.answer_question(
            item["question"],
            top_k=settings.top_k,
            document_id=document_id,
            document_hint=DOCUMENT_HINT,
            rewriting_enabled=(settings.query_rewriting_enabled),
            similarity_threshold=(settings.similarity_threshold),
            workspace_id=workspace_id,
        )

    latency_ms = (time.perf_counter() - start) * 1000

    usage = {key: gemini.calls[key] - calls_before[key] for key in gemini.calls}

    retrieved_chunks = captured["retrieved_chunks"]

    citation_integrity = verify_citation_integrity(
        answer,
        citations,
        retrieved_chunks,
        document_id,
        workspace_id=workspace_id,
    )

    hit, reciprocal_rank = calculate_retrieval_metrics(
        item["gold_pages"], retrieved_chunks
    )

    refused = answer == REFUSAL_MESSAGE

    if not refused:
        refusal_stage = None

    elif not retrieved_chunks:
        refusal_stage = "retrieval"

    elif captured["raw_answer"] == REFUSAL_MESSAGE:
        refusal_stage = "generation"

    else:
        refusal_stage = "citation_validation"

    result = {
        **item,
        "selected_query": captured["selected_query"],
        "query_rewritten": (captured["selected_query"] != item["question"].strip()),
        "top_vector_similarity": (captured["top_vector_similarity"]),
        "retrieved_chunks": [serialize_chunk(chunk) for chunk in retrieved_chunks],
        "retrieved_pages": [chunk["page"] for chunk in retrieved_chunks],
        "raw_answer": captured["raw_answer"],
        "answer": answer,
        "citations": citations,
        "refused": refused,
        "refusal_stage": refusal_stage,
        "false_refusal": (item["answerable"] and refused),
        "correct_refusal": (not item["answerable"] and refused),
        "citation_integrity": citation_integrity,
        "hit_at_k": hit,
        "reciprocal_rank": reciprocal_rank,
        "latency_ms": latency_ms,
        "provider_usage": usage,
        # Definitive refusal outcomes can be scored
        # automatically. Generated factual answers
        # require manual correctness review.
        "answer_correct": (
            not item["answerable"]
            if refused
            else (None if item["answerable"] else False)
        ),
        "faithful": None,
        "review_notes": "",
    }

    print("\nFinal answer:", answer)

    print("Retrieved pages:", result["retrieved_pages"])

    print("Valid citations:", len(citations))

    print("Refused:", refused)

    print("Refusal stage:", refusal_stage)

    print("Hit@K:", hit)

    print("Reciprocal rank:", reciprocal_rank)

    print(f"Latency: {latency_ms:.2f} ms")

    print("Provider usage:", usage)

    if item["answerable"] and not refused:
        print("Correctness: MANUAL REVIEW REQUIRED")

    for citation in citations:
        print(f"\n[{citation['citation']}] Page {citation['page']}")

        print("Evidence:", citation["text"])

    assert engine.pool.checkedout() == 0

    return result


def summarize_results(results):

    answerable = [result for result in results if result["answerable"]]

    unanswerable = [result for result in results if not result["answerable"]]

    answered = [result for result in results if not result["refused"]]

    latencies = [result["latency_ms"] for result in results]

    correct_refusals = sum(result["correct_refusal"] for result in unanswerable)

    false_refusals = sum(result["false_refusal"] for result in answerable)

    usage = Counter()

    for result in results:
        usage.update(result["provider_usage"])

    return {
        "total_questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "answerable_answered": (len(answerable) - false_refusals),
        "false_refusals": false_refusals,
        "false_refusal_rate": (false_refusals / len(answerable)),
        "correct_refusals": correct_refusals,
        "correct_refusal_rate": (correct_refusals / len(unanswerable)),
        "unsupported_answer_count": (len(unanswerable) - correct_refusals),
        "answers_returned": len(answered),
        "citation_integrity_passed": sum(
            result["citation_integrity"] for result in answered
        ),
        "citation_integrity_evaluated": len(answered),
        "hit_at_k": statistics.mean(result["hit_at_k"] for result in answerable),
        "mrr": statistics.mean(result["reciprocal_rank"] for result in answerable),
        "rewrites_accepted": sum(result["query_rewritten"] for result in results),
        "average_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "minimum_latency_ms": min(latencies),
        "maximum_latency_ms": max(latencies),
        "provider_usage": dict(usage),
        "total_logical_provider_calls": sum(usage.values()),
        "manual_reviews_pending": sum(
            result["answer_correct"] is None for result in results
        ),
        # Final semantic evaluation metrics
        # will be populated after manual review.
        "answerable_correctness": None,
        "overall_correctness": None,
        "faithfulness": None,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Workspace-scoped modular RAG evaluation"
    )

    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="UUID of the workspace to evaluate",
    )

    args = parser.parse_args()

    workspace_id = args.workspace_id

    print("FULL WORKSPACE-SCOPED RAG EVALUATION")

    print("Workspace ID:", workspace_id)

    dataset = load_dataset()

    initial_state = get_database_state(workspace_id=workspace_id)

    assert initial_state["documents"] == 1

    assert initial_state["chunks"] == 86

    assert initial_state["chunk_size"] == settings.chunk_size

    assert initial_state["chunk_overlap"] == settings.chunk_overlap

    assert initial_state["embedding_model"] == settings.embedding_model

    document_id = UUID(initial_state["document_id"])

    assert document_id == UUID("cb698452-18c2-4d36-bd30-c657a44917fa")

    assert initial_state["file_hash"] == (
        "d87d482d5ae7960e2e43d7dd6d21377e60e73e8fce1bf2a01aff7aca8a08c537"
    )

    results = []

    gemini = EvaluationGeminiClient()

    try:
        with RAGService(gemini) as service:
            for item in dataset:
                result = evaluate_question(
                    service, gemini, item, document_id, workspace_id=workspace_id
                )

                results.append(result)

    finally:
        gemini.close()

        print("\nGemini client closed")

    assert len(results) == 18

    final_state = get_database_state(workspace_id=workspace_id)

    assert final_state == initial_state

    assert engine.pool.checkedout() == 0

    loaded_legacy_modules = sorted(
        name for name in sys.modules if is_legacy_import(name)
    )

    assert not loaded_legacy_modules, f"Legacy modules loaded: {loaded_legacy_modules}"

    summary = summarize_results(results)

    report = {
        "evaluation": "workspace_scoped_postgresql_rag",
        "baseline": "final_modular.json",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET_PATH.name,
        "configuration": {
            "embedding_model": settings.embedding_model,
            "embedding_dimensions": settings.embedding_dimensions,
            "generation_model": settings.generation_model,
            "generation_temperature": settings.generation_temperature,
            "generation_max_output_tokens": (settings.generation_max_output_tokens),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "search_mode": "hybrid",
            "top_k": settings.top_k,
            "candidate_k": settings.candidate_k,
            "rrf_k": settings.rrf_k,
            "similarity_threshold": settings.similarity_threshold,
            "rewrite_threshold": settings.rewrite_threshold,
            "rewriting_enabled": settings.query_rewriting_enabled,
            "hnsw_ef_search": settings.hnsw_ef_search,
        },
        "database_state": final_state,
        "summary": summary,
        "results": results,
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 60)

    print("MODULAR RAG EVALUATION SUMMARY")

    print(json.dumps(summary, indent=2))

    print("\nDatabase integrity: PASSED")

    print("Legacy independence: PASSED")

    print("Checked-out connections: 0")

    print("Results saved:", RESULT_PATH)

    print("\nALL 18 QUESTIONS EVALUATED")

    print("MANUAL CORRECTNESS AND FAITHFULNESS REVIEW PENDING")


if __name__ == "__main__":
    try:
        main()

    finally:
        engine.dispose()
