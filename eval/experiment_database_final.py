import json
import sys
import time

from pathlib import Path
from statistics import mean, median


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from legacy.database_rag import answer_question

from legacy.rag import (
    TOP_K,
    CANDIDATE_K,
    RRF_K,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SIMILARITY_THRESHOLD,
    REWRITE_THRESHOLD,
    REFUSAL_MESSAGE,
)


DATASET_PATH = ROOT_DIR / "eval" / "dataset_v2.json"

RESULT_PATH = ROOT_DIR / "eval" / "results" / "final_database.json"

DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"


def get_manual_score(label):

    while True:
        value = input(f"{label} (1=yes, 0=no): ").strip()

        if value in {"0", "1"}:
            return int(value)

        print("Enter either 0 or 1.")


def safe_rate(numerator, denominator):

    if denominator == 0:
        return None

    return numerator / denominator


def evaluate():

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if isinstance(dataset, dict):
        dataset = dataset["questions"]

    configuration = {
        "retrieval_backend": "postgresql",
        "search_mode": "hybrid",
        "keyword_method": "postgresql_fts",
        "query_rewriting": True,
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "rrf_k": RRF_K,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "rewrite_threshold": REWRITE_THRESHOLD,
    }

    records = []

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(dataset, start=1):
        question = item["question"]

        answerable = item["answerable"]

        expected_answer = item.get(
            "expected_answer", item.get("gold_answer", item.get("answer", ""))
        )

        relevant_pages = item.get("relevant_pages", item.get("gold_pages", []))

        print("\n" + "=" * 70)

        print(f"Question {index}/{len(dataset)}")

        print("ID:", item.get("id", index))

        print("Question:", question)

        print("Answerable:", answerable)

        print("Expected answer:", expected_answer)

        print("Relevant pages:", relevant_pages)

        start = time.perf_counter()

        answer, sources = answer_question(question, document_hint=DOCUMENT_HINT)

        latency_ms = (time.perf_counter() - start) * 1000

        refused = answer.strip() == REFUSAL_MESSAGE

        print("\nGenerated answer:")

        print(answer)

        print(f"\nLatency: {latency_ms:.2f} ms")

        print("\nCited sources:")

        for source in sources:
            print("\n" + "-" * 50)

            print(f"Citation: [{source['citation']}]")

            print("Document:", source["filename"])

            print("Page:", source["page"])

            print("Chunk:", source["chunk_index"])

            print(f"Similarity: {source['score']:.6f}")

            print("\nSource content:")

            print(source["text"])

        correctness = None
        faithfulness = None
        citation_validity = None

        if answerable:
            if refused:
                correctness = 0

            else:
                correctness = get_manual_score("Answer correctness")

        if not refused:
            faithfulness = get_manual_score("Answer faithfulness")

            citation_validity = get_manual_score("Citation validity")

        overall_correct = correctness == 1 if answerable else refused

        record = {
            "id": item.get("id", index),
            "question": question,
            "answerable": answerable,
            "expected_answer": expected_answer,
            "relevant_pages": relevant_pages,
            "answer": answer,
            "sources": sources,
            "refused": refused,
            "correctness": correctness,
            "faithfulness": faithfulness,
            "citation_validity": citation_validity,
            "overall_correct": overall_correct,
            "latency_ms": latency_ms,
        }

        records.append(record)

        RESULT_PATH.write_text(
            json.dumps(
                {"configuration": configuration, "records": records},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("\nResult saved.")

    answerable_records = [r for r in records if r["answerable"]]

    unanswerable_records = [r for r in records if not r["answerable"]]

    generated_records = [r for r in records if not r["refused"]]

    correct_answers = sum(r["correctness"] == 1 for r in answerable_records)

    correct_refusals = sum(r["refused"] for r in unanswerable_records)

    false_refusals = sum(r["refused"] for r in answerable_records)

    faithful_answers = sum(r["faithfulness"] == 1 for r in generated_records)

    valid_citations = sum(r["citation_validity"] == 1 for r in generated_records)

    latencies = [r["latency_ms"] for r in records]

    summary = {
        "total_questions": len(records),
        "answerable_questions": len(answerable_records),
        "unanswerable_questions": len(unanswerable_records),
        "correct_answers": correct_answers,
        "answer_correctness": safe_rate(correct_answers, len(answerable_records)),
        "correct_refusals": correct_refusals,
        "refusal_accuracy": safe_rate(correct_refusals, len(unanswerable_records)),
        "false_refusals": false_refusals,
        "false_refusal_rate": safe_rate(false_refusals, len(answerable_records)),
        "overall_accuracy": safe_rate(
            sum(r["overall_correct"] for r in records), len(records)
        ),
        "faithfulness": safe_rate(faithful_answers, len(generated_records)),
        "citation_validity": safe_rate(valid_citations, len(generated_records)),
        "average_latency_ms": mean(latencies),
        "median_latency_ms": median(latencies),
        "minimum_latency_ms": min(latencies),
        "maximum_latency_ms": max(latencies),
    }

    final_results = {
        "configuration": configuration,
        "summary": summary,
        "records": records,
    }

    RESULT_PATH.write_text(
        json.dumps(final_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("FINAL DATABASE RAG EVALUATION")

    print(json.dumps(summary, indent=2))

    print("\nResults saved:", RESULT_PATH)


if __name__ == "__main__":
    evaluate()
