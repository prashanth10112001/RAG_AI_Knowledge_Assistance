import sys
import json
import time
from pathlib import Path
from statistics import mean, median

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    build_keyword_index,
    answer_question,
    REFUSAL_MESSAGE,
)

DOCUMENT_HINT = "Attention Is All You Need — Transformer neural network architecture"

CONFIGURATIONS = [
    {
        "name": "baseline",
        "chunk_size": 800,
        "chunk_overlap": 100,
        "top_k": 5,
        "search_mode": "vector",
        "similarity_threshold": 0.60,
        "rewriting_enabled": False,
    },
    {
        "name": "optimized",
        "chunk_size": 500,
        "chunk_overlap": 100,
        "top_k": 3,
        "search_mode": "hybrid",
        "similarity_threshold": 0.65,
        "rewriting_enabled": True,
    },
    {
        "name": "optimized_v2",
        "chunk_size": 500,
        "chunk_overlap": 100,
        "top_k": 5,
        "search_mode": "hybrid",
        "similarity_threshold": 0.65,
        "rewriting_enabled": True,
    },
]


def get_manual_score(prompt):

    while True:
        score = input(prompt).strip()

        if score in {"0", "1"}:
            return int(score)


def calculate_metrics(results):

    answerable = [r for r in results if r["answerable"]]

    unanswerable = [r for r in results if not r["answerable"]]

    generated_answers = [r for r in results if not r["refused"]]

    latencies = [r["latency_ms"] for r in results]

    return {
        "total_questions": len(results),
        "answer_correctness": (mean(r["correct"] for r in answerable)),
        "refusal_accuracy": (mean(r["refused"] for r in unanswerable)),
        "overall_accuracy": (mean(r["correct"] for r in results)),
        "false_refusal_rate": (mean(r["refused"] for r in answerable)),
        "faithfulness": (
            mean(r["faithful"] for r in generated_answers)
            if generated_answers
            else None
        ),
        "citation_validity": (
            mean(r["citation_valid"] for r in generated_answers)
            if generated_answers
            else None
        ),
        "average_latency_ms": mean(latencies),
        "median_latency_ms": median(latencies),
        "max_latency_ms": max(latencies),
    }


def evaluate_configuration(dataset, chunks, configuration, results_path):

    results = []

    keyword_index = None

    if configuration["search_mode"] != "vector":
        keyword_index = build_keyword_index(chunks)

    for item in dataset:
        print("\n" + "=" * 60)

        print("Configuration:", configuration["name"])
        print("Question ID:", item["id"])
        print("Question:", item["question"])
        print("Expected:", item["gold_answer"])

        start = time.perf_counter()

        answer, sources = answer_question(
            item["question"],
            chunks,
            top_k=configuration["top_k"],
            search_mode=configuration["search_mode"],
            keyword_index=keyword_index,
            document_hint=DOCUMENT_HINT,
            rewriting_enabled=configuration["rewriting_enabled"],
            similarity_threshold=configuration["similarity_threshold"],
        )

        latency_ms = (time.perf_counter() - start) * 1000

        refused = answer.strip() == REFUSAL_MESSAGE

        print("\nAnswer:")
        print(answer)

        print("\nCited evidence:")

        for source in sources:
            print(f"\nCitation: [{source['citation']}] | Page: {source['page']}")

            print(source["text"])

        print(f"\nLatency: {latency_ms:.2f} ms")

        if not item["answerable"]:
            correct = int(refused)

        elif refused:
            correct = 0

        else:
            correct = get_manual_score("Answer correct? (1/0): ")

        faithful = None
        citation_valid = None

        if not refused:
            faithful = get_manual_score(
                "All claims supported by cited evidence? (1/0): "
            )

            citation_valid = bool(sources)

        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "category": item["category"],
                "gold_answer": item["gold_answer"],
                "gold_pages": item["gold_pages"],
                "answer": answer,
                "sources": sources,
                "correct": correct,
                "faithful": faithful,
                "refused": refused,
                "citation_valid": citation_valid,
                "latency_ms": latency_ms,
            }
        )

        # Save progress after every question.
        with results_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "configuration": configuration,
                    "completed_questions": len(results),
                    "question_results": results,
                },
                file,
                indent=4,
            )

    metrics = calculate_metrics(results)

    output = {
        "dataset": "dataset_v2.json",
        "configuration": configuration,
        "metrics": metrics,
        "question_results": results,
    }

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n--- Final Metrics ---")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nResults saved:", results_path)


if __name__ == "__main__":
    dataset_path = ROOT_DIR / "eval" / "dataset_v2.json"

    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    results_dir = ROOT_DIR / "eval" / "results"

    results_dir.mkdir(parents=True, exist_ok=True)

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    # Select one experiment at a time.
    # experiment_name = input("Select experiment (baseline/optimized): ").strip().lower()
    experiment_name = (
        input("Select experiment (baseline/optimized/optimized_v2): ").strip().lower()
    )

    configuration = next(
        (config for config in CONFIGURATIONS if config["name"] == experiment_name), None
    )

    if configuration is None:
        raise ValueError("Invalid experiment name")

    chunks = load_or_create_embeddings(
        document_path,
        chunk_size=configuration["chunk_size"],
        chunk_overlap=configuration["chunk_overlap"],
    )

    results_path = results_dir / f"final_{experiment_name}.json"

    evaluate_configuration(dataset, chunks, configuration, results_path)
